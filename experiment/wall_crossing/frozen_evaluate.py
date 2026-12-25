"""
frozen_evaluate.py - one evaluation of the fused correction + density pass and of force on a saved state, without
advancing time, by the solver of a given checkout (claude/wall_store_report.md, the hydrostatic regression).

    .venv/Scripts/python.exe experiment/wall_crossing/frozen_evaluate.py --repo <checkout> --case <case.yaml> \
        --state <checkpoint.npz> --device 1 --out <evaluation.npz> [--drop-walls] [--sort-voxel-lists]

The checkout goes first on sys.path (start the script by its path). K = 1: the state's rows go to the own pids in
order (SphSimulatorV7.restart_init, voxel lists rebuilt), then one command buffer records correction_density_all and,
after a barrier, force_all (the pipelines the bootstrap records: the one-pipeline builds of both checkouts), and
the buffers are read back. Force reads the state's (rho_n, P_n) (no scratch -> primary copy), the same for every
checkout. --drop-walls removes the state's wall rows (the wall store keeps its walls out of the pool). Output per
row of the (possibly reduced) state: positions, the density rate (scratch - stored) / dt, acceleration, shift,
correction_inverse (8 floats), density gradient and kernel sum, and the row index into the input state.
"""
import argparse
import os
import pathlib
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--drop-walls", action="store_true")
    parser.add_argument("--sort-voxel-lists", action="store_true",
                        help="sort every voxel's particle list by pid after the rebuild (the atomic fill order varies "
                             "from run to run, and with it the summation order): a bit-reproducible evaluation")
    parser.add_argument("--split", action="store_true",
                        help="wall store round 3: record the two passes as the step does (SphSimulatorV7."
                             "_record_pass_dispatch), so a crossing slab that splits its passes runs its interior and "
                             "near-wall pipelines (and their EXPERIMENTAL builds, V7_FLUID_SEGMENT_FORCE_FACTORED / "
                             "V7_WALL_CROSSING_NEAR_WALL_LANES) instead of the one-pipeline builds")
    parser.add_argument("--fluid-inverse", action="store_true",
                        help="general geometry: also save wall_crossing_fluid_inverse (A_f^-1, the gradient guard's "
                             "condition estimate and the valid flag) of every row (zeroed before the evaluation)")
    parser.add_argument("--fused-only", action="store_true",
                        help="general geometry, the coverage check: record the fused pass only (no force); with "
                             "--fluid-inverse the rows the near-wall pipeline wrote show as non-zero A_f^-1")
    parser.add_argument("--micropolar-coupling", type=float, default=None,
                        help="micropolar terms (claude/micropolar_crossing_report.md; default off): evaluate with the "
                             "MICROPOLAR builds, c = this ratio x nu (0 = the Newtonian limit), l = --micropolar-length "
                             "dx, Theta = l^2; the state's angular_velocity / angular_acceleration when it has them, "
                             "else zero; the output gains angular_velocity, angular_acceleration (and readout)")
    parser.add_argument("--micropolar-length", type=float, default=5.0)
    parser.add_argument("--micropolar-wall-rule", choices=("body", "free"), default="body",
                        help="with --micropolar-coupling: free = physics.micropolar.wall_micro_rotation free and "
                             "xi = 0 (the MICROPOLAR_FREE_WALL builds)")
    parser.add_argument("--micropolar-readout", type=int, default=0)
    parser.add_argument("--epsilon-squared-factor", type=float, default=None,
                        help="replace the case's numerics.epsilon_squared_factor (eps_h_squared = this x h^2)")
    parser.add_argument("--micropolar-diagnostics", action="store_true",
                        help="a micropolar case: physics.micropolar.diagnostics on; the output gains curl_velocity "
                             "and laplacian_angular_velocity")
    parser.add_argument("--read-out", type=int, default=None,
                        help="a micropolar case: physics.micropolar.readout_bodies; the output gains readout_rows")
    parser.add_argument("--internal-parts", action="store_true",
                        help="a micropolar case: physics.micropolar.internal_parts on (the *_internal_parts builds of "
                             "force, claude/momentum_balance_report.md); the output gains internal_parts")
    arguments = parser.parse_args()
    repo = pathlib.Path(arguments.repo).resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
    import numpy as np
    from vulkan import (VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VkCommandBufferBeginInfo, vkBeginCommandBuffer,
                        vkCmdDispatch, vkEndCommandBuffer, vkFreeCommandBuffers)
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.partition_v7 import compute_chain_partition
    from experiment.v7.utils.simulator_v7 import SphSimulatorV7
    from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7

    # FROZEN_EVALUATE_CASE_CACHE=<directory> (phase 2 round 6: the coverage check calls this tool nine times per case, and
    # a mesh case's load takes minutes): the loaded case is pickled there once and read back by the later calls. The
    # evaluation is of the simulator on a frozen state; the particles of the load are not used (the state replaces
    # them), so a cached load changes nothing that is compared. Unset: every call loads the case (as before).
    case_cache = os.environ.get("FROZEN_EVALUATE_CASE_CACHE", "")
    case_path = pathlib.Path(arguments.case).resolve()
    cache_file = None
    case = None
    if case_cache:
        import hashlib
        import pickle
        pathlib.Path(case_cache).mkdir(parents=True, exist_ok=True)
        cache_file = pathlib.Path(case_cache) / (hashlib.sha256(str(case_path).encode("utf-8")).hexdigest()[:24] + ".pickle")
        if cache_file.exists():
            with open(cache_file, "rb") as handle:
                case = pickle.load(handle)
    if case is None:
        case = load_case_v7(case_path)
        if cache_file is not None:
            temporary = cache_file.with_suffix(f".{os.getpid()}.tmp")
            try:
                with open(temporary, "wb") as handle:
                    pickle.dump(case, handle, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, cache_file)
            except Exception as error:   # not picklable: keep loading every time
                print(f"[frozen_evaluate] case cache not written ({type(error).__name__}: {error})", flush=True)
    if arguments.micropolar_coupling is not None:
        from experiment.wall_crossing.micropolar_units import with_micropolar
        # the wall rule only when it is not the default: --repo may be an older checkout, whose with_micropolar has
        # no such parameter
        wall_rule = () if arguments.micropolar_wall_rule == "body" else (arguments.micropolar_wall_rule,)
        case = with_micropolar(case, arguments.micropolar_coupling, arguments.micropolar_length,
                               arguments.micropolar_readout, *wall_rule)
    if arguments.epsilon_squared_factor is not None:
        import dataclasses
        support = float(case.physics.smoothing_length)
        case = dataclasses.replace(case, numerics=dataclasses.replace(
            case.numerics, eps_h_squared=arguments.epsilon_squared_factor * support * support))
    # a case that is micropolar itself (physics.micropolar.enabled) is evaluated as it is, with the state's w and
    # dw/dt (claude/micropolar_mechanism_report.md); --micropolar-coupling turns a Newtonian case into one
    micropolar = arguments.micropolar_coupling is not None or bool(getattr(case.physics, "micropolar_enabled", False))
    if arguments.micropolar_diagnostics:
        import dataclasses
        case = dataclasses.replace(case, physics=dataclasses.replace(case.physics, micropolar_diagnostics=True))
    if arguments.read_out is not None:
        import dataclasses
        case = dataclasses.replace(case, physics=dataclasses.replace(case.physics,
                                                                     micropolar_readout_bodies=arguments.read_out))
    if arguments.internal_parts:
        import dataclasses
        case = dataclasses.replace(case, physics=dataclasses.replace(case.physics, micropolar_internal_parts=True))
    with np.load(arguments.state) as archive:
        # a checkpoint of micropolar_chapter.write_checkpoint names its arrays state_<field>
        state = {name.removeprefix("state_"): archive[name] for name in archive.files
                 if not name.startswith(("_", "extra_"))}
        stored_offset = float(archive["_stored_density_offset"])
    if micropolar:
        for name in ("angular_velocity", "angular_acceleration"):
            state.setdefault(name, np.zeros((state["position_voxel_id"].shape[0], 4), dtype=np.float32))
    else:
        state = {name: values for name, values in state.items()
                 if name not in ("angular_velocity", "angular_acceleration")}
    rows = np.arange(state["position_voxel_id"].shape[0])
    if arguments.drop_walls:
        kinds = np.asarray([material.kind for material in case.materials])
        rows = np.flatnonzero(kinds[state["material"].astype(np.int64)] != 1)
        state = {name: np.ascontiguousarray(values[rows]) for name, values in state.items()}
    slab = compute_chain_partition(case, [1.0], 1.2).slabs[0]
    context = VulkanContextV7.create(device_index=arguments.device, enable_validation=False,
                                     application_name="frozen_evaluate")
    simulator = SphSimulatorV7(context, slab, sync_scheme="per-direction")
    simulator.restart_init(state, stored_offset)
    if arguments.sort_voxel_lists:
        per_voxel = int(slab.capacities.max_particles_per_voxel)
        raw = simulator.readback_buffers_batch(["inside_particle_index", "inside_particle_count"])
        index = np.frombuffer(raw["inside_particle_index"], dtype=np.uint32).reshape(-1, per_voxel)
        counts = np.frombuffer(raw["inside_particle_count"], dtype=np.uint32)[:index.shape[0]].astype(np.int64)
        occupied = np.arange(per_voxel)[None, :] < counts[:, None]
        ordered = np.sort(np.where(occupied, index, np.uint32(0xFFFFFFFF)), axis=1)
        simulator._staging_upload(simulator.buffers["inside_particle_index"],
                                  np.ascontiguousarray(np.where(occupied, ordered, index)).tobytes())
    if arguments.fluid_inverse and "wall_crossing_fluid_inverse" in simulator.buffers:
        # zero the transient A_f^-1 buffer, so only this evaluation's near-wall rows are non-zero
        simulator._staging_upload(simulator.buffers["wall_crossing_fluid_inverse"],
                                  bytes(32 * slab.capacities.total_pool_capacity()))
    command = simulator._allocate_oneshot_cmd()
    vkBeginCommandBuffer(command, VkCommandBufferBeginInfo(flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
    groups = simulator._per_own_particle_dispatch_count()
    simulator._record_compute_barrier(command)
    if arguments.split:
        # the step's recording of a pass: the split pipelines where the slab splits, else the key's own pipeline
        simulator._record_pass_dispatch(command, "correction_density_all", groups)
        if not arguments.fused_only:
            simulator._record_compute_barrier(command)
            simulator._record_pass_dispatch(command, "force_all", groups)
    else:
        simulator._bind_pipeline_and_sets(command, "correction_density_all")
        vkCmdDispatch(command, groups, 1, 1)
        if not arguments.fused_only:
            simulator._record_compute_barrier(command)
            simulator._bind_pipeline_and_sets(command, "force_all")
            vkCmdDispatch(command, groups, 1, 1)
    simulator._record_compute_barrier(command)
    vkEndCommandBuffer(command)
    context.submit_and_wait(command)
    vkFreeCommandBuffers(context.device, context.command_pool, 1, [command])
    names = ["position_voxel_id", "density_pressure", "density_pressure_scratch", "acceleration", "shift",
             "correction_inverse", "density_gradient_kernel_sum", "velocity_mass", "material"]
    raw = simulator.readback_buffers_batch(names, density="stored")
    capacity = slab.capacities.total_pool_capacity()
    first = simulator.own_first_pid()
    count = rows.size

    def field(name, width, dtype=np.float32):
        values = np.frombuffer(raw[name], dtype=dtype)[:capacity * width]
        values = values.reshape(capacity, width) if width > 1 else values
        return np.array(values[first:first + count])

    stored = field("density_pressure", 2)
    scratch = field("density_pressure_scratch", 2)
    timestep = float(np.float32(case.physics.timestep))
    extra = {}
    if arguments.fluid_inverse and "wall_crossing_fluid_inverse" in simulator.buffers:
        # general geometry (claude/general_geometry_report.md): A_f^-1 of the near-wall particles as the fused pass
        # stored it (8 floats; [6] = the condition estimate of the gradient guard, [7] = valid), the rows of
        # particles not near a wall zeroed by the host before the evaluation are 0
        inverse = simulator.readback_buffers_batch(["wall_crossing_fluid_inverse"])["wall_crossing_fluid_inverse"]
        values = np.frombuffer(inverse, dtype=np.float32)[:capacity * 8].reshape(capacity, 8)
        extra["fluid_inverse"] = np.array(values[first:first + count])
    if micropolar:
        angular = simulator.readback_buffers_batch(["angular_velocity", "angular_acceleration"])
        for name in ("angular_velocity", "angular_acceleration"):
            values = np.frombuffer(angular[name], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)
            extra[name] = np.array(values[first:first + count, :3])
        if int(getattr(case.physics, "micropolar_readout_bodies", 0)) > 0:
            extra["readout"] = simulator.readback_micropolar_readout()
        for flag, name, output, width in (
                (arguments.read_out, "micropolar_readout", "readout_rows", 8 * (arguments.read_out or 0)),
                (arguments.internal_parts, "micropolar_internal_parts", "internal_parts", 12)):
            if flag:
                values = np.frombuffer(simulator.readback_buffers_batch([name])[name], dtype=np.float32)
                extra[output] = np.array(values[:capacity * width].reshape(capacity, width)[first:first + count])
        if arguments.micropolar_diagnostics:
            sums = simulator.readback_buffers_batch(["micropolar_diagnostics"])["micropolar_diagnostics"]
            sums = np.frombuffer(sums, dtype=np.float32)[:capacity * 8].reshape(capacity, 2, 4)
            extra["curl_velocity"] = np.array(sums[first:first + count, 0, :3])
            extra["laplacian_angular_velocity"] = np.array(sums[first:first + count, 1, :3])
    np.savez(arguments.out, state_rows=rows, positions=field("position_voxel_id", 4)[:, :3],
             density_rate=(scratch[:, 0].astype(np.float64) - stored[:, 0].astype(np.float64)) / timestep,
             acceleration=field("acceleration", 4)[:, :3], shift=field("shift", 4)[:, :3],
             correction_inverse=field("correction_inverse", 8),
             density_gradient_kernel_sum=field("density_gradient_kernel_sum", 4),
             material=field("material", 1, np.uint32), timestep=timestep, **extra)
    status = simulator.readback_global_status()
    print(f"[frozen_evaluate] {repo.name}: {count:,} rows evaluated, correction fallbacks "
          f"{status.get('correction_fallback_count')}, gradient fallbacks {status.get('wall_crossing_gradient_fallback_count')}"
          f" -> {arguments.out}")
    simulator.destroy()
    context.destroy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
