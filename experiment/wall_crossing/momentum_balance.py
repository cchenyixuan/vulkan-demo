"""
momentum_balance.py - the sum of the fluid's internal pair forces, the residual of momentum conservation
(claude/momentum_balance_report.md).

Every pair term of the scheme carries the correction matrix M_i of its own particle, so the force of j on i and that of
i on j are not equal and opposite. With a_i = a_i^ff + a_i^fw (fluid neighbours, wall records; no gravity here):

    F_int = sum_i m_i a_i^ff               = sum m a + sum_b F_b          (F_b = -sum m a_b, the read-out)
    T_int = sum_i m_i (r_i x a_i^ff)_z     = sum m (r x a)_z + sum_b T_b  (T_b = sum r_i x F_b,i about the same point)

a from the acceleration buffer, F_b per particle from the read-out of physics.micropolar.readout_bodies (force's wall
pairs by body, 2 bodies in every run here), positions, velocities and masses from the same readback: the state of the
last force pass (positions x^n, velocities v^(n-1/2) as the pass read them). r from the axis of the cylinders / the
centre of the cavity. All sums on the host in float64 over the alive own particles.

    run     one run with the original settings (case files of micropolar_couette.py / micropolar_cavity.py; the only
            change is readout_bodies 2 on the cavity, which writes a buffer nothing else reads). Couette: from rest over
            the original time, about 100 samples over the original window (the last tenth). Cavity: from the kept end
            state (positions, velocities, micro-rotation, density: the steady command's kind of start), SETTLE_TIME
            L / U unsampled for the statistics, then WINDOW_TIME L / U, a sample every SAMPLE_TIME L / U.
            Output: logs/momentum_balance/<name>/: samples.csv, summary.json, snapshot.npz (every array the force pass
            read at the last sample), final_state.npz (a full checkpoint)
            --parts (part 2): the *_internal_parts builds of force (physics.micropolar.internal_parts), which also write
            the fluid pairs' sums by term - pressure, viscous, c curl w - with M_i and with the raw kernel gradient;
            output logs/momentum_balance/<name>_parts/
            (frozen_evaluate.py --internal-parts checks that they leave the pass bit for bit the same)
            Every one of these sums also over four groups of the particles i (on the host): p_i >= 0 / p_i < 0, and
            farther than 2 h from every wall / within 2 h. The inputs of every sample are kept (inputs/).
    deep-pairs  part 2: the fluid pairs whose BOTH particles are farther than 2 h from every wall, summed on the host in
            float64 from the kept inputs of every sample (stored M_i, density, pressure): deep_pairs.csv
    verify  the snapshot's fluid pairs summed again on the host in float64 with the stored M_i, density and pressure:
            a_i^ff against a_i - (the read-out's wall part), particle by particle, and the sums' parts
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_cavity, micropolar_chapter as chapter, micropolar_couette  # noqa: E402

OUT_ROOT = REPOSITORY_ROOT / "logs" / "momentum_balance"
TABLES = REPOSITORY_ROOT / "claude" / "momentum_balance"
UUIDS = chapter.UUIDS
BODIES = 2
SETTLE_TIME, WINDOW_TIME, SAMPLE_TIME = 1.0, 2.0, 0.01          # cavity, L / U
COUETTE_SAMPLES = 100
CAVITY_STATES = chapter.LOGS / "cavity"
# name -> (kind, the run of the original tool, the kept end state)
RUNS = {
    "couette_n050_newtonian": ("couette", "n050_newtonian", None),
    "couette_n100_newtonian": ("couette", "n100_newtonian", None),
    "couette_n200_newtonian": ("couette", "n200_newtonian", None),
    "cavity_newtonian_n250": ("cavity", "newtonian_n250", "newtonian_n250_fields"),
    "cavity_newtonian_n500": ("cavity", "newtonian_n500", "newtonian_n500"),
    "cavity_newtonian_n1000": ("cavity", "newtonian_n1000", "newtonian_n1000_k2"),
    "cavity_mp_n250": ("cavity", "mp_n250", "mp_n250_fields"),
    "cavity_mp_n500": ("cavity", "mp_n500", "mp_n500"),
    "cavity_mp_n1000": ("cavity", "mp_n1000", "mp_n1000_k2"),
}
BODY_NAMES = {"couette": ("outer", "inner"), "cavity": ("walls", "lid")}          # body 0, body 1 of the case files
SAMPLE_BUFFERS = {"position_voxel_id": 4, "velocity_mass": 4, "acceleration": 4}
SNAPSHOT_BUFFERS = {"density_pressure": 2, "correction_inverse": 8, "density_gradient_kernel_sum": 4,
                    "angular_velocity": 4}


# ------------------------------------------------------------------------------------------------ readback
def read_rows(simulator, widths: dict) -> dict:
    """The alive own rows of float32 buffers, density as stored (rho - rho_ref). The copy of
    SphSimulatorV7.readback_buffers_batch with host-cached staging memory (reading the uncached one is ~40 MB/s)."""
    from vulkan import (VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VkBufferCopy, VkCommandBufferBeginInfo,
                        vkBeginCommandBuffer, vkCmdCopyBuffer, vkEndCommandBuffer, vkFreeCommandBuffers, vkMapMemory)
    cache = simulator.__dict__.setdefault("_momentum_balance_staging", {})
    for name in widths:
        if name not in cache:
            staging = simulator._allocate_buffer(
                size=simulator.buffers[name].size, usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                required_properties=(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                     | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
            cache[name] = (staging, vkMapMemory(simulator.ctx.device, staging.memory, 0, staging.size, 0))
    command = simulator._allocate_oneshot_cmd()
    vkBeginCommandBuffer(command, VkCommandBufferBeginInfo(flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
    for name in widths:
        source = simulator.buffers[name]
        vkCmdCopyBuffer(command, source.handle, cache[name][0].handle, 1,
                        [VkBufferCopy(srcOffset=0, dstOffset=0, size=source.size)])
    vkEndCommandBuffer(command)
    simulator.ctx.submit_and_wait(command)
    vkFreeCommandBuffers(simulator.ctx.device, simulator.ctx.command_pool, 1, [command])
    capacity = simulator.case.capacities.total_pool_capacity()
    first = simulator.own_first_pid()
    last = first + simulator.case.capacities.own_pool_size
    rows = {name: np.frombuffer(cache[name][1], dtype=np.float32, count=capacity * width)
            .reshape(capacity, width)[first:last] for name, width in widths.items()}
    alive = (rows["velocity_mass"][:, 3] > 0.0) & (rows["position_voxel_id"][:, 3] > 0.5)
    return {name: values[alive] for name, values in rows.items()}


def release_staging(simulators: list) -> None:
    from vulkan import vkDestroyBuffer, vkFreeMemory, vkUnmapMemory
    for simulator in simulators:
        for staging, _ in simulator.__dict__.pop("_momentum_balance_staging", {}).values():
            vkUnmapMemory(simulator.ctx.device, staging.memory)
            vkDestroyBuffer(simulator.ctx.device, staging.handle, None)
            vkFreeMemory(simulator.ctx.device, staging.memory, None)


def read_sample(simulators: list, snapshot: bool = False) -> dict:
    parts = "micropolar_internal_parts" in simulators[0].buffers
    widths = {**SAMPLE_BUFFERS, "micropolar_readout": BODIES * 8, **(SNAPSHOT_BUFFERS if snapshot else {}),
              **({"micropolar_internal_parts": 12, **SNAPSHOT_BUFFERS} if parts else {})}
    slabs = [read_rows(simulator, widths) for simulator in simulators]
    return {name: np.concatenate([slab[name] for slab in slabs]) for name in widths}


PART_TERMS = ("pressure", "viscous", "coupling")


GROUPS = ("pressure_nonnegative", "pressure_negative", "deep", "near_wall")
DEEP_DISTANCE = 2.0                          # in h: deep = farther than this from every wall


def wall_distance(kind: str, scales: dict, position: np.ndarray) -> np.ndarray:
    """The distance from the nearest wall surface (the cylinders; the four sides of the cavity)."""
    if kind == "couette":
        radius = np.hypot(position[:, 0], position[:, 1])
        return np.minimum(radius - micropolar_couette.INNER, micropolar_couette.OUTER - radius)
    return 0.5 * scales["side"] - np.abs(position[:, :2]).max(axis=1)


def parts_sums(rows: dict) -> dict:
    """Part 2: the sums of m times each fluid-pair term, corrected and raw: x, y, and the torque about the origin; over
    all particles and over the GROUPS (rows["_deep"]: the mask of the particles farther than 2 h from the walls)."""
    position = rows["position_voxel_id"][:, :2].astype(np.float64)
    mass = rows["velocity_mass"][:, 3].astype(np.float64)
    parts = rows["micropolar_internal_parts"].reshape(-1, 3, 2, 2).astype(np.float64)
    negative = rows["density_pressure"][:, 1] < 0.0
    masks = dict(zip(GROUPS, (~negative, negative, rows["_deep"], ~rows["_deep"])))
    out = {f"fraction_{group}": float(mask.mean()) for group, mask in masks.items()}
    for index, term in enumerate(PART_TERMS):
        for half, label in enumerate(("corrected", "raw")):
            force = mass[:, None] * parts[:, index, half]
            out[f"{term}_{label}_x"], out[f"{term}_{label}_y"] = (float(value) for value in force.sum(axis=0))
            moment = cross_z(position, force)
            out[f"{term}_{label}_torque"] = float(moment.sum())
            for group, mask in masks.items():
                out[f"{term}_{label}_x_{group}"], out[f"{term}_{label}_y_{group}"] = (
                    float(value) for value in force[mask].sum(axis=0))
                out[f"{term}_{label}_torque_{group}"] = float(moment[mask].sum())
    out["negative_pressure_fraction"] = float((rows["density_pressure"][:, 1] < 0.0).mean())
    return out


def cross_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def balance(rows: dict, names: tuple) -> dict:
    """The sums of one sample (float64, SI per unit depth), torques about the origin."""
    position = rows["position_voxel_id"][:, :2].astype(np.float64)
    velocity = rows["velocity_mass"][:, :2].astype(np.float64)
    mass = rows["velocity_mass"][:, 3].astype(np.float64)
    acceleration = rows["acceleration"][:, :2].astype(np.float64)
    readout = rows["micropolar_readout"].reshape(-1, BODIES, 2, 4).astype(np.float64)
    ma = mass[:, None] * acceleration
    force_x, force_y = ma.sum(axis=0)
    out = {"particles": int(mass.size), "mass": float(mass.sum()),
           "momentum_x": float((mass * velocity[:, 0]).sum()), "momentum_y": float((mass * velocity[:, 1]).sum()),
           "angular_momentum": float((mass * cross_z(position, velocity)).sum()),
           "sum_ma_x": float(force_x), "sum_ma_y": float(force_y),
           "sum_m_r_cross_a": float(cross_z(position, ma).sum())}
    internal = ma.copy()
    for body, name in enumerate(names):
        force = readout[:, body, 0, :2]
        moment = cross_z(position, force)
        internal += force
        out[f"force_{name}_x"], out[f"force_{name}_y"] = (float(value) for value in force.sum(axis=0))
        out[f"torque_{name}"] = float(moment.sum())                        # the wall pairs' forces about the origin
        out[f"torque_readout_{name}"] = float(readout[:, body, 1, 2].sum())    # with the pairs' couple of w
    out["internal_force_x"], out["internal_force_y"] = (float(value) for value in internal.sum(axis=0))
    out["internal_torque"] = float(cross_z(position, internal).sum())
    out["internal_force_absolute"] = float(np.hypot(internal[:, 0], internal[:, 1]).sum())
    if "_deep" in rows:
        out.update(parts_sums(rows))
    return out


# ------------------------------------------------------------------------------------------------ runs
def plan(name: str) -> dict:
    """The case, its scales and the sampling of a run."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    kind, original, state_name = RUNS[name]
    os.environ["V7_DELTA_DENSITY"] = "1"
    if kind == "couette":
        p = micropolar_couette.parameters(original)
        case = chapter.with_diagnostics(load_case_v7(micropolar_couette.case_directory(original) / "case.yaml"))
        timestep, cadence = float(case.physics.timestep), int(case.numerics.defrag_cadence)
        total_steps = int(math.ceil(2.0 / timestep / cadence)) * cadence          # the original: --time 2, --window 0.1
        source = json.loads((chapter.LOGS / "couette" / original / "summary.json").read_text(encoding="utf-8"))
        assert source["steps"] == total_steps, (source["steps"], total_steps)
        sample_steps = total_steps // 10 // COUETTE_SAMPLES
        start = total_steps - COUETTE_SAMPLES * sample_steps
        _, exact = micropolar_couette.closed_form(p)
        return {"kind": kind, "case": case, "parameters": p, "timestep": timestep, "total_steps": total_steps,
                "sample_steps": sample_steps, "window_start": start, "window_stop": total_steps, "exact_torque": exact,
                "time_unit": 1.0, "source": "from rest, the original time", "scales": {"radius": micropolar_couette.INNER}}
    p = micropolar_cavity.parameters(original)
    side = p["side"]
    case = load_case_v7(micropolar_cavity.case_directory(original) / "case.yaml")
    assert int(case.physics.micropolar_readout_bodies) == 0
    case = dataclasses.replace(case, physics=dataclasses.replace(case.physics, micropolar_readout_bodies=BODIES))
    timestep, cadence = float(case.physics.timestep), int(case.numerics.defrag_cadence)
    path = CAVITY_STATES / state_name / "state.npz"
    with np.load(path) as archive:
        state = {key: archive[key] for key in archive.files}
    count = case.initial.positions.shape[0]
    assert state["positions"].shape[0] == count, (state["positions"].shape, count)
    positions, velocities = np.zeros((count, 3), np.float32), np.zeros((count, 3), np.float32)
    positions[:, :2], velocities[:, :2] = state["positions"], state["velocities"]
    case.initial.positions, case.initial.velocities = positions, velocities
    case.initial.densities = state["density"].astype(np.float32)
    if p["kind"] == "micropolar":
        angular = np.zeros((count, 3), np.float32)
        angular[:, 2] = state["spin"]
        case.initial.angular_velocities = angular
    sample_steps = int(round(SAMPLE_TIME * side / timestep))
    settle = int(math.ceil(SETTLE_TIME * side / timestep / sample_steps))
    stop = (settle + int(round(WINDOW_TIME / SAMPLE_TIME))) * sample_steps
    return {"kind": kind, "case": case, "parameters": p, "timestep": timestep,
            "total_steps": int(math.ceil(stop / cadence)) * cadence, "sample_steps": sample_steps,
            "window_start": settle * sample_steps, "window_stop": stop, "exact_torque": None, "time_unit": side,
            "source": str(path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"), "scales": {"side": side},
            "start_kinetic_energy": float(0.5 * (velocities.astype(np.float64) ** 2).sum(axis=1).mean())}


def solver_constants(case) -> dict:
    """What verify needs of the case (the values the shader gets, as float32)."""
    fluid = case.materials[int(case.initial.material_group[0])]
    return {"support": float(np.float32(case.physics.smoothing_length)),
            "epsilon_squared": float(np.float32(case.numerics.eps_h_squared)),
            "viscosity": float(np.float32(fluid.viscosity)),
            "viscosity_transfer": float(np.float32(fluid.viscosity_transfer)),
            "rest_density": float(np.float32(fluid.rest_density))}


def with_parts(case):
    return dataclasses.replace(case, physics=dataclasses.replace(case.physics, micropolar_internal_parts=True))


def command_run(arguments) -> int:
    from experiment.wall_crossing.chain_runner import run_chain
    name = arguments.name
    setup = plan(name)
    if arguments.parts:
        setup["case"], arguments.suffix = with_parts(setup["case"]), "_parts" + arguments.suffix
    case, names = setup["case"], BODY_NAMES[setup["kind"]]
    out = OUT_ROOT / (name + arguments.suffix)                 # a repeat goes to its own directory
    out.mkdir(parents=True, exist_ok=True)
    if arguments.parts:
        (out / "inputs").mkdir(exist_ok=True)
        for old in [out / "setup.json", *(out / "inputs").glob("*.npy")]:
            old.unlink(missing_ok=True)
    device = int(arguments.device)
    rows, original_rows, seconds, stored_offset = [], [], [0.0], [0.0]
    began = time.perf_counter()

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        if step > setup["window_stop"] or (setup["kind"] == "couette" and step <= setup["window_start"]):
            return
        started = time.perf_counter()
        last = step == setup["window_stop"]
        sample = read_sample(simulators, snapshot=last)
        if arguments.parts:
            distance = wall_distance(setup["kind"], setup["scales"], sample["position_voxel_id"][:, :2].astype(np.float64))
            sample["_deep"] = distance > DEEP_DISTANCE * float(case.physics.smoothing_length)
            if step > setup["window_start"]:
                inverse = sample["correction_inverse"]
                if not (out / "setup.json").exists():               # what deep-pairs needs; it may follow the run
                    steps = list(range(setup["window_start"] + setup["sample_steps"], setup["window_stop"] + 1,
                                       setup["sample_steps"]))
                    write_whole(out / "setup.json", json.dumps({
                        "kind": setup["kind"], "scales": setup["scales"], "constants": solver_constants(case),
                        "support": float(case.physics.smoothing_length), "steps": steps,
                        "stored_density_offset": float(simulators[0].stored_density_offset())}).encode("utf-8"))
                partial = out / "inputs" / f"{step:08d}.partial.npy"
                np.save(partial, np.column_stack([
                    sample["position_voxel_id"][:, :2], sample["velocity_mass"][:, [0, 1, 3]], sample["density_pressure"],
                    inverse[:, [0, 1, 3]], sample["density_gradient_kernel_sum"][:, 3], sample["angular_velocity"][:, 2]]))
                os.replace(partial, out / "inputs" / f"{step:08d}.npy")
        row = {"step": step, "time": step * setup["timestep"] / setup["time_unit"],
               "window": int(step > setup["window_start"]), **balance(sample, names)}
        rows.append(row)
        if last:
            offset = stored_offset[0] = float(simulators[0].stored_density_offset())
            np.savez(out / "snapshot.npz", stored_density_offset=offset, step=step, **sample)
        seconds[0] += time.perf_counter() - started
        if len(rows) % 20 == 1 or last:
            print(f"[momentum_balance] {name} step {step} t = {row['time']:.4f}: F_int ({row['internal_force_x']:+.4e}, "
                  f"{row['internal_force_y']:+.4e}) T_int {row['internal_torque']:+.4e} ({row['particles']} particles, "
                  f"{time.perf_counter() - began:.0f} s, samples {seconds[0]:.1f} s)", flush=True)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        if setup["kind"] == "couette" and step * setup["timestep"] >= 0.9 * setup["total_steps"] * setup["timestep"] - 1e-12:
            original_rows.append({"step": step, **balance(read_sample(simulators), names)})      # the original samples
        if step == setup["total_steps"]:
            chapter.write_checkpoint(out / "final_state.npz", simulators, step)
            release_staging(simulators)

    outcome = run_chain(case, [device], setup["total_steps"],
                        int(case.numerics.defrag_cadence) * (10 if setup["kind"] == "cavity" else 1), on_sample,
                        expected_uuids=[UUIDS[device]], application_name="momentum_balance",
                        check_cadence=setup["sample_steps"], on_check=on_check)
    with open(out / "samples.csv", "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: (repr(value) if isinstance(value, float) else value) for key, value in row.items()}
                         for row in rows)
    summary = {"name": name, "kind": setup["kind"], "run": RUNS[name][1], "parameters": setup["parameters"],
               "constants": solver_constants(case), "source": setup["source"], "device": device,
               "uuid": outcome["device_uuids"][0], "particles": rows[-1]["particles"], "timestep": setup["timestep"],
               "steps": setup["total_steps"], "sample_steps": setup["sample_steps"],
               "window_steps": [setup["window_start"], setup["window_stop"]], "time_unit": setup["time_unit"],
               "exact_torque": setup["exact_torque"], "scales": setup["scales"],
               "start_kinetic_energy": setup.get("start_kinetic_energy"), "original_samples": original_rows,
               "steps_per_second": outcome["steps_per_second"], "sampling_seconds": seconds[0], "support": float(case.physics.smoothing_length),
               "stored_density_offset": stored_offset[0],
               "elapsed_seconds": time.perf_counter() - began}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[momentum_balance] {name}: {sum(row['window'] for row in rows)} samples in the window, "
          f"{outcome['steps_per_second']:.0f} steps/s, {summary['elapsed_seconds']:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the host's pair sums
def host_pairs(position: np.ndarray, support: float, strip_particles: int = 60_000):
    """Every pair within the support once, in strips of x of about strip_particles particles: index arrays."""
    from scipy.spatial import cKDTree
    edges = np.quantile(position[:, 0], np.linspace(0.0, 1.0, max(1, position.shape[0] // strip_particles) + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    for low, high in zip(edges[:-1], edges[1:]):
        chosen = np.flatnonzero((position[:, 0] >= low) & (position[:, 0] < high + support))
        pairs = chosen[cKDTree(position[chosen]).query_pairs(support, output_type="ndarray")]
        yield pairs[np.minimum(position[pairs[:, 0], 0], position[pairs[:, 1], 0]) < high]


def host_pair_sums(snapshot: dict, constants: dict) -> dict:
    """The fluid pairs' accelerations per particle in float64 from the snapshot, by term: pressure, viscous and c curl w,
    with the raw kernel gradient (_raw) and with M_i (_corrected); (n, 2) each. The expressions of force_lean.comp."""
    support, epsilon = constants["support"], constants["epsilon_squared"]
    gradient_coefficient = 9.0 / (math.pi * support ** 3)
    position = snapshot["position_voxel_id"][:, :2].astype(np.float64)
    velocity = snapshot["velocity_mass"][:, :2].astype(np.float64)
    mass = snapshot["velocity_mass"][:, 3].astype(np.float64)
    density = snapshot["density_pressure"][:, 0].astype(np.float64) + float(snapshot["stored_density_offset"])
    pressure = snapshot["density_pressure"][:, 1].astype(np.float64)
    spin = snapshot["angular_velocity"][:, 2].astype(np.float64)
    sum_form = (pressure > 0.0) | (snapshot["density_gradient_kernel_sum"][:, 3] < 0.75)
    coupling = constants["viscosity"] + constants["viscosity_transfer"]
    count = position.shape[0]
    pair_count = 0
    sums = {term: np.zeros((count, 2)) for term in ("pressure", "viscous", "coupling")}
    for pairs in host_pairs(position, support):
        pair_count += pairs.shape[0]
        first, second = pairs.T
        offset = position[first] - position[second]
        distance = np.sqrt((offset ** 2).sum(axis=1))
        q = distance / support
        scalar = gradient_coefficient * (1.0 - q) ** 5 * q * (-280.0 / 3.0 * q - 56.0 / 3.0) / distance
        morris = 8.0 * constants["viscosity"] * ((velocity[first] - velocity[second]) * offset).sum(axis=1) \
            / (distance ** 2 + epsilon)
        for own, other, sign in ((first, second, 1.0), (second, first, -1.0)):
            volume = mass[own] / density[other]
            combined = np.where(sum_form[own], pressure[other] + pressure[own], pressure[other] - pressure[own])
            weights = {"pressure": -volume * combined / density[own], "viscous": volume * morris,
                       "coupling": coupling * volume * (spin[own] - spin[other])}
            for term, weight in weights.items():
                for axis in range(2):
                    sums[term][:, axis] += np.bincount(own, weights=weight * scalar * sign * offset[:, axis],
                                                       minlength=count)
    inverse = snapshot["correction_inverse"].astype(np.float64)
    xx, yy, xy = inverse[:, 0], inverse[:, 1], inverse[:, 3]
    out = {}
    for term, raw in sums.items():
        corrected = np.column_stack([xx * raw[:, 0] + xy * raw[:, 1], xy * raw[:, 0] + yy * raw[:, 1]])
        for label, vector in (("raw", raw), ("corrected", corrected)):
            # c curl w: (w_i - w_j) z x G
            out[f"{term}_{label}"] = np.column_stack([-vector[:, 1], vector[:, 0]]) if term == "coupling" else vector
    out["pairs"] = pair_count
    return out


def write_whole(path: pathlib.Path, content: bytes) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    os.replace(partial, path)


def when_there(path: pathlib.Path) -> pathlib.Path:
    """The path once the run has written it (deep-pairs may work behind a run that is still going)."""
    waited = 0.0
    while not path.exists():
        time.sleep(1.0)
        waited += 1.0
        if waited > 1800.0:
            raise TimeoutError(f"{path} did not appear in 30 minutes")
    return path


def deep_pairs_of(job: tuple) -> dict:
    """One sample of deep-pairs: the sums over the pairs with both particles deep."""
    path, summary = job
    data = np.load(path)
    distance = wall_distance(summary["kind"], summary["scales"], data[:, :2].astype(np.float64))
    data = data[distance > DEEP_DISTANCE * summary["support"]]
    count = data.shape[0]
    inverse = np.zeros((count, 8), np.float32)
    inverse[:, [0, 1, 3]] = data[:, 7:10]
    velocity = np.zeros((count, 4), np.float32)
    velocity[:, [0, 1, 3]] = data[:, 2:5]
    kernel_sum, spin = np.zeros((count, 4), np.float32), np.zeros((count, 4), np.float32)
    kernel_sum[:, 3], spin[:, 2] = data[:, 10], data[:, 11]
    host = host_pair_sums({"position_voxel_id": data[:, :2], "velocity_mass": velocity, "density_pressure": data[:, 5:7],
                           "correction_inverse": inverse, "density_gradient_kernel_sum": kernel_sum,
                           "angular_velocity": spin, "stored_density_offset": summary["stored_density_offset"]},
                          summary["constants"])
    position, mass = data[:, :2].astype(np.float64), data[:, 4].astype(np.float64)
    row = {"step": int(path.stem), "particles": count, "pairs": host["pairs"]}
    for label in ("corrected", "raw"):
        total = np.zeros(3)
        for term in PART_TERMS:
            force = mass[:, None] * host[f"{term}_{label}"]
            values = np.array([*force.sum(axis=0), cross_z(position, force).sum()])
            total += values
            for axis, value in zip(("x", "y", "torque"), values):
                row[f"{term}_{label}_{axis}"] = float(value)
        for axis, value in zip(("x", "y", "torque"), total):
            row[f"total_{label}_{axis}"] = float(value)
    return row


def command_deep_pairs(arguments) -> int:
    import multiprocessing
    out = OUT_ROOT / f"{arguments.name}_parts"
    summary = json.loads(when_there(out / "setup.json").read_text(encoding="utf-8"))
    paths = [out / "inputs" / f"{step:08d}.npy" for step in summary["steps"]]
    began = time.perf_counter()
    with multiprocessing.Pool(arguments.workers) as pool:
        rows = []
        for row in pool.imap(deep_pairs_of, ((when_there(path), summary) for path in paths)):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"[momentum_balance] deep-pairs {arguments.name}: {len(rows)} of {len(paths)}, "
                      f"{time.perf_counter() - began:.0f} s", flush=True)
    with open(out / "deep_pairs.csv", "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: (repr(value) if isinstance(value, float) else value) for key, value in row.items()}
                         for row in rows)
    print(f"[momentum_balance] deep-pairs {arguments.name}: {len(rows)} samples, {time.perf_counter() - began:.0f} s", flush=True)
    return 0


def load_snapshot(name: str) -> tuple:
    out = OUT_ROOT / name
    with np.load(out / "snapshot.npz") as archive:
        snapshot = {key: archive[key] for key in archive.files}
    return snapshot, json.loads((out / "summary.json").read_text(encoding="utf-8"))


def command_verify(arguments) -> int:
    for name in arguments.names:
        snapshot, summary = load_snapshot(name)
        host = host_pair_sums(snapshot, summary["constants"])
        fluid = host["pressure_corrected"] + host["viscous_corrected"] + host["coupling_corrected"]
        position = snapshot["position_voxel_id"][:, :2].astype(np.float64)
        mass = snapshot["velocity_mass"][:, 3].astype(np.float64)
        readout = snapshot["micropolar_readout"].reshape(-1, BODIES, 2, 4).astype(np.float64)
        wall = -readout[:, :, 0, :2].sum(axis=1) / mass[:, None]
        total = snapshot["acceleration"][:, :2].astype(np.float64)
        difference = total - wall - fluid
        near = np.abs(readout[:, :, 0, :2]).sum(axis=(1, 2)) > 0.0
        magnitude = np.hypot(*difference.T)
        scale = np.maximum(np.hypot(*fluid.T), np.hypot(*wall.T))
        force_card, force_host = (mass[:, None] * (total - wall)).sum(axis=0), (mass[:, None] * fluid).sum(axis=0)
        torque_card = float((mass * cross_z(position, total - wall)).sum())
        torque_host = float((mass * cross_z(position, fluid)).sum())
        result = {"name": name, "particles": int(mass.size), "near_wall_particles": int(near.sum()), "pairs": host["pairs"],
                  "rms_wall_part": float(np.sqrt((wall[near] ** 2).sum(axis=1).mean())),
                  "rms_fluid_part_near_wall": float(np.sqrt((fluid[near] ** 2).sum(axis=1).mean())),
                  "rms_fluid_part_interior": float(np.sqrt((fluid[~near] ** 2).sum(axis=1).mean())),
                  "rms_difference_near_wall": float(np.sqrt((magnitude[near] ** 2).mean())),
                  "rms_difference_interior": float(np.sqrt((magnitude[~near] ** 2).mean())),
                  "largest_difference_near_wall": float(magnitude[near].max()),
                  "largest_relative_difference_near_wall": float((magnitude[near] / scale[near]).max()),
                  "force_card": force_card.tolist(), "force_host": force_host.tolist(),
                  "torque_card": torque_card, "torque_host": torque_host}
        for term in ("pressure", "viscous", "coupling"):
            for label in ("corrected", "raw"):
                vector = mass[:, None] * host[f"{term}_{label}"]
                result[f"{term}_{label}"] = [*vector.sum(axis=0).tolist(), float(cross_z(position, vector).sum())]
        density = snapshot["density_pressure"]
        result["negative_pressure_fraction"] = float((density[:, 1] < 0.0).mean())
        (OUT_ROOT / name / "verify.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps(result, indent=1), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(RUNS))
    run.add_argument("--device", default="1")
    run.add_argument("--suffix", default="", help="of the output directory, for a repeat (not in the table)")
    run.add_argument("--parts", action="store_true", help="part 2: the fluid pairs by term")
    deep = commands.add_parser("deep-pairs")
    deep.add_argument("--name", required=True, choices=sorted(RUNS))
    deep.add_argument("--workers", type=int, default=4)
    verify = commands.add_parser("verify")
    verify.add_argument("names", nargs="+", choices=sorted(RUNS))
    arguments = parser.parse_args()
    return {"run": command_run, "verify": command_verify, "deep-pairs": command_deep_pairs}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
