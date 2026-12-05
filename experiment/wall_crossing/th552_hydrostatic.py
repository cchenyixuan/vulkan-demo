"""
th552_hydrostatic.py - the hydrostatic box, second round (claude/hydrostatic_th552_report_20261205.md): the
adami wall leak at the lower-left corner (part 1) and the runs to a steady state (part 2). Tools only: the solver
is not changed by this file; the run path is th551_hydrostatic.py's (the production K = 1 chain), extended with
the orchestrator's drained check hook (ChainOrchestratorV7.run_pipelined check_cadence / on_check).

    # a run: th551's quantities per sample, plus the inside-only speeds / pressure error, the near-corner
    # deviations from the hydrostatic solution and, with --entry-check N, every fluid particle's first step
    # outside the box (checked every N steps: position, velocity, where) and the step it left the grid
    .venv/Scripts/python.exe -m experiment.wall_crossing.th552_hydrostatic run --case CASE --name th552_... \
        --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --time 10 [--entry-check 10] [--initial tait] \
        [--steady --time 200]
    # a queue (one card, in order; an entry with a summary.json is skipped); --env NAME=VALUE for every entry
    .venv/Scripts/python.exe -m experiment.wall_crossing.th552_hydrostatic queue --device 1 --uuid ... \
        --entry NAME=CASE ... [--env V7_ADAMI_WALL_DENSITY=eos] [run options]
    # the per-step tracker of the corner (adami): every step from --track-from on, the fluid particles near the
    # lower-left corner (and any fluid particle outside the box) with the host replica of force and density rate
    .venv/Scripts/python.exe -m experiment.wall_crossing.th552_hydrostatic track --case CASE --name th552_... \
        --device 1 --uuid ...
    .venv/Scripts/python.exe -m experiment.wall_crossing.th552_hydrostatic track-report --name th552_...

Per sample of a run (every --sample-time, rounded to the defrag cadence), th551_hydrostatic.py's quantities, and
  inside      rms speed and the level-free pressure error (rms, largest) over the particles inside the box, the
              level taken over them;
  near walls  (diagnostic for the leak) in the corner region (inside, within h of both lower walls) and in the
              bottom / left wall regions (within h of one lower wall, not the corner): mean(rho - rho_ref),
              mean(p - p_ref) and mean(p - p_ref) - level (rho_ref, p_ref the exact Tait hydrostatic state of
              th551_hydrostatic.tait_reference; level = the mean of p - p_ref over all fluid particles).
With --entry-check N (every N steps, drained, before a defrag): the fluid particles' positions; a particle seen
outside the box (phi < 0) for the first time gets an entries.csv row (step, time, position, phi / dx, the
distances behind / in front of the left and bottom planes, velocity, where: "corner" when within h of both lower
walls, else the wall it is behind); a particle that left the grid gets its step of disappearance.
With --steady: the online steady criterion of the report (part 2, item 1): after every sample at a multiple of
10 s from 30 s on, the means of rms speed and of the level-free pressure error rms over each 10 s window; the run
stops when the last three windows' max / min <= 1.10 (speed) and <= 1.05 (pressure) and the least-squares line of
the last 30 s of samples has |slope * 30 s / mean| <= 10 % (speed) and <= 5 % (pressure); otherwise at --time
("not steady"); summary.json gets T_s.
With --initial tait (D3): the fluid starts with the exact Tait hydrostatic density (the reference's s0, i.e. the
same total volume), positions and velocities unchanged (a host-side patch of the initial upload, as the global ids).

Output (LOG_ROOT = logs/wall_crossing): LOG_ROOT/hydrostatic/<name>/ series.csv, final.npz, summary.json,
entries.csv (with --entry-check); LOG_ROOT/th552_track/<name>/ for the tracker. One runs.jsonl record per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun                                      # noqa: E402
from experiment.wall_crossing.th551_hydrostatic import (GLOBAL_ID_LOW_BASE, LAYER_EDGES, LAYER_NAMES,  # noqa: E402
                                                       LOSS_LIMIT, install_global_ids, read_fluid_state_with_ids,
                                                       region_of, tait_reference)

STEADY_WINDOW = 10.0          # s
STEADY_WINDOWS = 3
STEADY_RATIO_SPEED = 1.10
STEADY_RATIO_PRESSURE = 1.05
STEADY_SLOPE_SPEED = 0.10
STEADY_SLOPE_PRESSURE = 0.05
SWITCH_PREFIXES = ("V7_", "V6_")


class StopRun(Exception):
    """Raised from a callback to end a run early (steady state reached, the tracker done)."""


# ------------------------------------------------------------------------------------------------ the slab
def run_slab(case, device: int, uuid: str | None, total_steps: int, sample_steps: int, on_sample,
             check_steps: int = 0, on_check=None, depth: int = 2, application_name: str = "wall_crossing_th552",
             on_ready=None, before_destroy=None) -> dict:
    """chain_runner.run_chain for K = 1, plus the orchestrator's drained check hook every check_steps steps
    (on_check(step, simulators, slab_cases), before a defrag on a step that is both). total_steps and sample_steps
    are multiples of the defrag cadence."""
    from experiment.v7.utils.orchestrator_v7 import ChainOrchestratorV7
    from experiment.v7.utils.partition_v7 import compute_chain_partition
    from experiment.v7.utils.simulator_v7 import SphSimulatorV7
    from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
    from experiment.wall_crossing.run_log import vulkan_device_uuid

    cadence = int(case.numerics.defrag_cadence)
    if total_steps % cadence or sample_steps % cadence:
        raise ValueError(f"total_steps {total_steps} / sample_steps {sample_steps}: multiples of {cadence}")
    chain = compute_chain_partition(case, [1.0], 1.2)
    contexts, simulators = [], []
    orchestrator = None
    try:
        contexts.append(VulkanContextV7.create(device_index=device, enable_validation=False,
                                               application_name=application_name))
        uuids = [vulkan_device_uuid(context) for context in contexts]
        if uuid is not None and uuids != [uuid.replace("-", "").lower()]:
            raise RuntimeError(f"device uuid {uuids} differs from the expected {uuid}")
        simulators.append(SphSimulatorV7(contexts[0], chain.slabs[0], sync_scheme="per-direction"))
        orchestrator = ChainOrchestratorV7(simulators, defrag_cadence=cadence)
        orchestrator.bootstrap_all()
        if on_ready is not None:
            on_ready(simulators, chain.slabs)

        def on_defrag(frame: int, report: list) -> None:
            for worker in orchestrator.workers:
                worker.timestamps.clear()
            if frame % sample_steps == 0 or frame == total_steps:
                on_sample(frame, simulators, chain.slabs)

        check = None
        if check_steps > 0 and on_check is not None:
            def check(frame: int) -> None:
                on_check(frame, simulators, chain.slabs)
        started = time.perf_counter()
        outcome = {"device_uuids": uuids}
        try:
            orchestrator.run_pipelined(total_steps, depth=depth, on_defrag=on_defrag, check_cadence=check_steps,
                                       on_check=check)
        finally:
            outcome["elapsed_seconds"] = time.perf_counter() - started
        return outcome
    finally:
        if before_destroy is not None and simulators:
            before_destroy(simulators)
        if orchestrator is not None:
            orchestrator.destroy()
        for simulator in simulators:
            simulator.destroy()
        for context in contexts:
            context.destroy()


def install_initial_density(densities_by_global_id: np.ndarray, global_positions: np.ndarray) -> None:
    """D3: the initial upload of every simulator built after this call carries density_pressure.x = the given
    density of each particle's row of the case (fluid rows; the walls keep theirs). Host-side patch of
    SphSimulatorV7._build_initial_data, as th551_hydrostatic.install_global_ids."""
    from experiment.v7.utils.simulator_v7 import SphSimulatorV7
    row_of = {row.tobytes(): index for index, row in enumerate(np.ascontiguousarray(global_positions))}
    original_build = SphSimulatorV7._build_initial_data

    def build_initial_data_with_density(self):
        data = original_build(self)
        positions = np.ascontiguousarray(self.case.initial.positions)
        ids = np.array([row_of[row.tobytes()] for row in positions], dtype=np.int64)
        density_pressure = np.frombuffer(data["density_pressure"], dtype=np.float32).reshape(-1, 2).copy()
        first = self.own_first_pid()
        wanted = densities_by_global_id[ids]
        rows = np.flatnonzero(np.isfinite(wanted))
        density_pressure[first + rows, 0] = (wanted[rows] - self.stored_density_offset()).astype(np.float32)
        data["density_pressure"] = density_pressure.tobytes()
        return data

    SphSimulatorV7._build_initial_data = build_initial_data_with_density


def switch_environment() -> dict:
    return {key: value for key, value in sorted(os.environ.items()) if key.startswith(SWITCH_PREFIXES)}


# ------------------------------------------------------------------------------------------------ geometry
def box_setup(case) -> dict:
    from experiment.wall_crossing.hydrostatic import initial_box
    lower, upper, radius, dimension = initial_box(case)
    gravity = np.asarray(case.physics.gravity, dtype=np.float64)
    gravity_norm = float(np.linalg.norm(gravity))
    fluid_material = next(material for material in case.materials if material.kind == 0)
    return {"lower": lower, "upper": upper, "radius": radius, "dimension": dimension, "spacing": 2.0 * radius,
            "centre": 0.5 * (lower + upper), "gravity": gravity, "gravity_norm": gravity_norm,
            "unit": gravity / gravity_norm, "smoothing_length": float(case.physics.smoothing_length),
            "rest_density": float(fluid_material.rest_density), "speed_of_sound": float(case.physics.speed_of_sound),
            "power": float(case.physics.power_parameter), "timestep": float(case.physics.timestep),
            "cadence": int(case.numerics.defrag_cadence), "fluid_material": fluid_material}


def tait_at(signed_coordinate: np.ndarray, level: float, box: dict) -> tuple:
    """(p_ref, rho_ref) of the Tait hydrostatic state with the reference coordinate level s0."""
    slope = (box["power"] - 1.0) * box["gravity_norm"] / box["speed_of_sound"] ** 2
    density = box["rest_density"] * (1.0 + slope * (signed_coordinate - level)) ** (1.0 / (box["power"] - 1.0))
    pressure = (box["rest_density"] * box["speed_of_sound"] ** 2 / box["power"]
                * ((density / box["rest_density"]) ** box["power"] - 1.0))
    return pressure, density


def wall_region(positions: np.ndarray, box: dict) -> np.ndarray:
    """Where a point is relative to the lower walls (2-D, 3-D: x and y): 'corner' within h of both the left
    (x-) and the bottom (y-) plane, 'bottom' / 'left' within h of that plane only, 'other' elsewhere (an upper
    wall or the interior)."""
    h = box["smoothing_length"]
    left = positions[:, 0] - box["lower"][0]
    bottom = positions[:, 1] - box["lower"][1]
    out = np.full(positions.shape[0], "other", dtype=object)
    out[(bottom < h) & (left >= h)] = "bottom"
    out[(left < h) & (bottom >= h)] = "left"
    out[(left < h) & (bottom < h)] = "corner"
    return out


# ------------------------------------------------------------------------------------------------ the run
def steady_boundary(previous_time: float, time_now: float) -> float | None:
    """The 10 s window boundary (>= 30 s) that the sample at time_now is the first sample at or after (the previous
    sample before it), or None. The samples need not fall on the boundaries (250^2: every 0.06 s)."""
    boundary = np.floor(time_now / STEADY_WINDOW + 1e-9) * STEADY_WINDOW
    if boundary < STEADY_WINDOWS * STEADY_WINDOW - 1e-9 or previous_time >= boundary - 1e-9:
        return None
    return float(boundary)


def steady_verdict(series: list, time_now: float) -> dict | None:
    """The report's criterion at the window boundary time_now (a multiple of 10 s, >= 30 s): the three 10 s windows
    and the least-squares line over the samples in (time_now - 30 s, time_now]. None before 30 s."""
    windows = int(round(time_now / STEADY_WINDOW))
    if windows < STEADY_WINDOWS or abs(windows * STEADY_WINDOW - time_now) > 1e-6:
        return None
    times = np.array([row["time"] for row in series])
    keep = times <= time_now + 1e-9
    series = [row for row, kept in zip(series, keep) if kept]
    times = times[keep]
    speed = np.array([row["speed_root_mean_square"] for row in series])
    pressure = np.array([row["pressure_error_root_mean_square"] for row in series])
    means_speed, means_pressure = [], []
    for index in range(windows - STEADY_WINDOWS, windows):
        mask = (times > index * STEADY_WINDOW + 1e-9) & (times <= (index + 1) * STEADY_WINDOW + 1e-9)
        means_speed.append(float(speed[mask].mean()))
        means_pressure.append(float(pressure[mask].mean()))
    last = times > time_now - STEADY_WINDOWS * STEADY_WINDOW + 1e-9
    span = STEADY_WINDOWS * STEADY_WINDOW
    slope_speed = float(np.polyfit(times[last], speed[last], 1)[0])
    slope_pressure = float(np.polyfit(times[last], pressure[last], 1)[0])
    verdict = {"time": time_now, "window_means_speed": means_speed, "window_means_pressure": means_pressure,
               "ratio_speed": max(means_speed) / min(means_speed),
               "ratio_pressure": max(means_pressure) / min(means_pressure),
               "relative_change_speed": abs(slope_speed * span / speed[last].mean()),
               "relative_change_pressure": abs(slope_pressure * span / pressure[last].mean())}
    verdict["steady"] = bool(verdict["ratio_speed"] <= STEADY_RATIO_SPEED
                             and verdict["ratio_pressure"] <= STEADY_RATIO_PRESSURE
                             and verdict["relative_change_speed"] <= STEADY_SLOPE_SPEED
                             and verdict["relative_change_pressure"] <= STEADY_SLOPE_PRESSURE)
    return verdict


def run_case(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall

    wall_clock_started = time.perf_counter()
    case_path = (REPOSITORY_ROOT / arguments.case).resolve()
    out = LOG_ROOT / "hydrostatic" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_path)
    if case.numerics.volume_constraint.enabled:
        constraint_log = out / "volume_constraint.jsonl"
        constraint_log.unlink(missing_ok=True)
        os.environ["SPH_VOLUME_CONSTRAINT_LOG"] = str(constraint_log)
    box = box_setup(case)
    lower, upper, dimension, spacing = box["lower"], box["upper"], box["dimension"], box["spacing"]
    gravity, unit, centre = box["gravity"], box["unit"], box["centre"]
    rest_density, timestep, cadence = box["rest_density"], box["timestep"], box["cadence"]
    edges = (upper - lower)[:dimension]
    side = float(edges.max())
    extent_along_gravity = float(np.abs(unit[:dimension] * edges).sum())
    total_steps = int(np.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    kinds = np.asarray([material.kind for material in case.materials])
    initial_fluid = kinds[case.initial.material_group] == KIND_FLUID
    expected_alive = int(case.initial.positions.shape[0])
    expected_fluid = int(initial_fluid.sum())
    global_positions = np.asarray(case.initial.positions)
    install_global_ids(global_positions)
    initial_note = None
    if arguments.initial == "tait":
        fluid_positions = global_positions[initial_fluid].astype(np.float64)
        masses = np.full(fluid_positions.shape[0], 1.0)
        _, density, level = tait_reference(fluid_positions @ unit, masses, rest_density, box["gravity_norm"],
                                           box["speed_of_sound"], box["power"], float(masses.sum() / rest_density))
        densities = np.full(global_positions.shape[0], np.nan)
        densities[initial_fluid] = density
        install_initial_density(densities, global_positions)
        initial_note = {"initial": "tait", "level_coordinate": level, "density_min": float(density.min()),
                        "density_max": float(density.max())}

    with LoggedRun(kind="th552_hydrostatic", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        run.extra["switches"] = switch_environment()
        series = []
        latest = {}
        ever_outside = set()
        losses = {}
        steady = {"verdicts": []}
        entries = {}
        alive_ids = {"set": None}
        readers = {}

        def close_readers(_simulators) -> None:
            for reader in readers.values():
                reader.close()
            readers.clear()

        def on_check(step: int, simulators: list, slab_cases: list) -> None:
            simulator, slab = simulators[0], slab_cases[0]
            if "entry" not in readers:
                readers["entry"] = PersistentReader(simulator, ["position_voxel_id", "velocity_mass", "material",
                                                                "extension_fields"])
            raw = readers["entry"].read()
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            position = np.frombuffer(raw["position_voxel_id"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            velocity = np.frombuffer(raw["velocity_mass"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            material = np.frombuffer(raw["material"], np.uint32)[:capacity][rows]
            extension = np.frombuffer(raw["extension_fields"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
            fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
            ids = extension[fluid, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[fluid, 3].astype(np.int64)
            positions = position[fluid, :3].astype(np.float64)
            distance = box_distance_to_wall(positions, lower, upper, dimension)
            for index in np.flatnonzero(distance < 0.0):
                identifier = int(ids[index])
                if identifier in entries:
                    continue
                where = wall_region(positions[index:index + 1], box)[0]
                if where == "other":
                    behind = [name for axis, name in ((0, "left"), (1, "bottom")) if positions[index, axis] < lower[axis]]
                    behind += [name for axis, name in ((0, "right"), (1, "top")) if positions[index, axis] > upper[axis]]
                    if dimension == 3:
                        behind += [name for name, test in (("back", positions[index, 2] < lower[2]),
                                                           ("front", positions[index, 2] > upper[2])) if test]
                    where = "+".join(behind) or "other"
                entries[identifier] = {"id": identifier, "step": step, "time": step * timestep,
                                       "x": positions[index, 0], "y": positions[index, 1], "z": positions[index, 2],
                                       "phi_over_dx": distance[index] / spacing,
                                       "left_over_dx": (positions[index, 0] - lower[0]) / spacing,
                                       "bottom_over_dx": (positions[index, 1] - lower[1]) / spacing,
                                       "vx": float(velocity[fluid][index, 0]), "vy": float(velocity[fluid][index, 1]),
                                       "vz": float(velocity[fluid][index, 2]), "where": where,
                                       "deleted_step": "", "deleted_time": ""}
            now = np.zeros(expected_alive, dtype=bool)
            now[ids] = True
            if alive_ids["set"] is not None:
                for identifier in np.flatnonzero(alive_ids["set"] & ~now).tolist():
                    entry = entries.get(identifier)
                    if entry is None:
                        entries[identifier] = entry = {"id": identifier, "step": "", "time": "", "where":
                                                       "not seen outside", "deleted_step": "", "deleted_time": ""}
                    entry["deleted_step"] = step
                    entry["deleted_time"] = step * timestep
            alive_ids["set"] = now

        def on_sample(step: int, simulators: list, slab_cases: list) -> None:
            parts = [read_fluid_state_with_ids(simulator, slab) for simulator, slab in zip(simulators, slab_cases)]
            state = {"alive": sum(part["alive"] for part in parts),
                     "fluid_alive": sum(part["fluid_alive"] for part in parts)}
            for key in ("positions", "velocities", "masses", "densities", "pressures", "ids"):
                state[key] = np.concatenate([part[key] for part in parts])
            positions, velocities, masses = state["positions"], state["velocities"], state["masses"]
            speed = np.sqrt((velocities ** 2).sum(axis=1))
            distance = box_distance_to_wall(positions, lower, upper, dimension)
            inside = distance >= 0.0
            ever_outside.update(int(identifier) for identifier in state["ids"][~inside])
            volume0 = float(masses.sum() / rest_density)
            if state["fluid_alive"] < expected_fluid and "first_loss_time" not in losses:
                losses["first_loss_time"] = step * timestep
            signed_coordinate = positions @ unit
            reference, reference_density, level_coordinate = tait_reference(
                signed_coordinate, masses, rest_density, box["gravity_norm"], box["speed_of_sound"], box["power"],
                volume0)
            error = state["pressures"] - reference
            level = float(error.mean())
            level_free = error - level
            linear = state["pressures"] - rest_density * ((positions - centre) @ gravity)
            linear_level = float(linear.mean())
            linear_free = linear - linear_level
            inside_error = error[inside] - error[inside].mean() if inside.any() else np.array([np.nan])
            row = {"step": step, "time": step * timestep,
                   "speed_maximum": float(speed.max()), "speed_root_mean_square": float(np.sqrt((speed ** 2).mean())),
                   "speed_maximum_inside": float(speed[inside].max()) if inside.any() else float("nan"),
                   "speed_root_mean_square_inside": (float(np.sqrt((speed[inside] ** 2).mean()))
                                                     if inside.any() else float("nan")),
                   "kinetic_energy": float(0.5 * (masses * speed ** 2).sum()),
                   "pressure_error_root_mean_square": float(np.sqrt((level_free ** 2).mean())),
                   "pressure_error_maximum": float(np.abs(level_free).max()),
                   "pressure_error_root_mean_square_inside": float(np.sqrt((inside_error ** 2).mean())),
                   "pressure_error_maximum_inside": float(np.abs(inside_error).max())}
            layer_distance = np.maximum(distance, 0.0) / spacing
            for (first_edge, last_edge), name in zip(zip(LAYER_EDGES[:-1], LAYER_EDGES[1:]), LAYER_NAMES):
                mask = (layer_distance >= first_edge) & (layer_distance < last_edge)
                row[f"pressure_error_root_mean_square_layer_{name}"] = (
                    float(np.sqrt((level_free[mask] ** 2).mean())) if mask.any() else float("nan"))
            row.update({
                "pressure_error_root_mean_square_linear": float(np.sqrt((linear_free ** 2).mean())),
                "pressure_error_maximum_linear": float(np.abs(linear_free).max()),
                "reference_difference_root_mean_square": float(np.sqrt(((level_free - linear_free) ** 2).mean())),
                "reference_difference_maximum": float(np.abs(level_free - linear_free).max()),
                "wall_distance_minimum_over_spacing": float(distance.min() / spacing),
                "outside": int((~inside).sum()), "ever_outside": len(ever_outside),
                "alive": state["alive"], "fluid_alive": state["fluid_alive"]})
            fastest = int(np.argmax(speed))
            row.update({"fastest_x": float(positions[fastest, 0]), "fastest_y": float(positions[fastest, 1]),
                        "fastest_z": float(positions[fastest, 2]),
                        "fastest_wall_distance_over_spacing": float(distance[fastest] / spacing),
                        "fastest_region": region_of(positions[fastest], lower, upper, dimension)})
            # near the lower walls (diagnostic of the leak): deviations from the hydrostatic solution
            regions = wall_region(positions, box)
            for name in ("corner", "bottom", "left"):
                mask = inside & (regions == name)
                row[f"near_{name}_count"] = int(mask.sum())
                row[f"near_{name}_density_deviation"] = (float((state["densities"][mask]
                                                                - reference_density[mask]).mean())
                                                         if mask.any() else float("nan"))
                row[f"near_{name}_pressure_deviation"] = float(error[mask].mean()) if mask.any() else float("nan")
                row[f"near_{name}_pressure_deviation_level_free"] = (float(error[mask].mean() - level)
                                                                     if mask.any() else float("nan"))
            row.update({"diagnostic_pressure_level": level, "diagnostic_pressure_level_linear": linear_level,
                        "diagnostic_reference_level_coordinate": level_coordinate,
                        "diagnostic_density_mean": float(state["densities"].mean()),
                        "diagnostic_volume_deviation": float((masses / state["densities"]).sum() / volume0 - 1.0)})
            series.append(row)
            latest["state"] = state
            latest["arrays"] = {"pressure_reference": reference,
                                "pressure_reference_linear": rest_density * ((positions - centre) @ gravity)
                                + linear_level, "wall_distance": distance}
            if state["fluid_alive"] < LOSS_LIMIT * expected_fluid or not np.isfinite(speed).all():
                raise RuntimeError(f"step {step}: alive {state['alive']} of {expected_alive} (fluid "
                                   f"{state['fluid_alive']} of {expected_fluid})"
                                   + ("" if np.isfinite(speed).all() else "; non-finite velocity"))
            if arguments.steady:
                # the first sample at or after a 10 s boundary (>= 30 s): the criterion at that boundary
                boundary = steady_boundary(series[-2]["time"] if len(series) > 1 else 0.0, row["time"])
                verdict = steady_verdict(series, boundary) if boundary is not None else None
                if verdict is not None:
                    steady["verdicts"].append(verdict)
                    print(f"[th552] {arguments.name} t = {row['time']:.2f}: windows rms "
                          f"{['%.4e' % value for value in verdict['window_means_speed']]}, pressure "
                          f"{['%.3f' % value for value in verdict['window_means_pressure']]}; ratios "
                          f"{verdict['ratio_speed']:.3f} / {verdict['ratio_pressure']:.3f}, changes "
                          f"{verdict['relative_change_speed']:.3f} / {verdict['relative_change_pressure']:.3f}"
                          + (" -> STEADY" if verdict["steady"] else ""), flush=True)
                    if verdict["steady"]:
                        steady["time"] = boundary
                        raise StopRun(f"steady at t = {boundary:.2f} (stopped at {row['time']:.2f})")

        failure = None
        stopped = None
        try:
            outcome = run_slab(case, arguments.device, arguments.uuid, total_steps, sample_steps, on_sample,
                               check_steps=arguments.entry_check, on_check=on_check if arguments.entry_check else None,
                               before_destroy=close_readers)
        except StopRun as reason:
            stopped = str(reason)
            outcome = {"device_uuids": [arguments.uuid.replace("-", "").lower()] if arguments.uuid else [],
                       "elapsed_seconds": float("nan")}
        except RuntimeError as error:
            if "state" not in latest:
                raise
            failure = str(error)
            outcome = {"device_uuids": [arguments.uuid.replace("-", "").lower()] if arguments.uuid else [],
                       "elapsed_seconds": float("nan")}
            run.extra["status"] = f"failed: {failure}"
        run.record["gpu_uuids"] = outcome["device_uuids"]
        state = latest["state"]
        reached = series[-1]["step"]

        with open(out / "series.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(series[0].keys()))
            writer.writeheader()
            writer.writerows(series)
        if arguments.entry_check:
            columns = ["id", "step", "time", "x", "y", "z", "phi_over_dx", "left_over_dx", "bottom_over_dx", "vx",
                       "vy", "vz", "where", "deleted_step", "deleted_time"]
            with open(out / "entries.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", restval="")
                writer.writeheader()
                for entry in sorted(entries.values(), key=lambda item: (item["step"] == "", item["step"] or 0,
                                                                        item["id"])):
                    writer.writerow(entry)
        arrays = latest["arrays"]
        np.savez_compressed(out / "final.npz", time=np.float64(reached * timestep),
                            positions=state["positions"].astype(np.float32),
                            velocities=state["velocities"].astype(np.float32),
                            densities=state["densities"].astype(np.float32),
                            pressures=state["pressures"].astype(np.float32),
                            pressure_reference=arrays["pressure_reference"].astype(np.float32),
                            pressure_reference_linear=arrays["pressure_reference_linear"].astype(np.float32),
                            wall_distance=arrays["wall_distance"].astype(np.float32),
                            ids=state["ids"].astype(np.int32))
        summary = {
            "name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
            "machine": run.record["machine"], "device_uuid": outcome["device_uuids"][0] if outcome["device_uuids"] else None,
            "case": str(arguments.case).replace("\\", "/"), "wall_boundary": case.numerics.wall_boundary,
            "switches": switch_environment(), "initial": initial_note,
            "volume_constraint": bool(case.numerics.volume_constraint.enabled),
            "use_pst": bool(case.numerics.use_pst),
            "failed": failure, "failed_time": reached * timestep if failure else None,
            "stopped": stopped, "steady_requested": bool(arguments.steady),
            "steady_time": steady.get("time"), "steady_verdicts": steady["verdicts"],
            "first_loss_time": losses.get("first_loss_time"), "fluid_lost": int(expected_fluid - state["fluid_alive"]),
            "dimension": dimension, "gravity": gravity.tolist(), "gravity_unit": unit.tolist(),
            "box_lower": lower.tolist(), "box_upper": upper.tolist(), "side": side,
            "extent_along_gravity": extent_along_gravity, "spacing": spacing,
            "smoothing_length": box["smoothing_length"],
            "cfl": float(case.physics.cfl_number), "delta_coefficient": float(case.physics.delta_coefficient),
            "volume_constraint_settings": (str(case.numerics.volume_constraint)
                                           if case.numerics.volume_constraint.enabled else None),
            "rest_density": rest_density, "speed_of_sound": box["speed_of_sound"], "power": box["power"],
            "viscosity": float(box["fluid_material"].viscosity), "timestep": timestep, "defrag_cadence": cadence,
            "steps": reached, "time": reached * timestep, "time_requested": arguments.time,
            "sample_steps": sample_steps, "sample_time": sample_steps * timestep, "entry_check_steps": arguments.entry_check,
            "fluid_particles": expected_fluid, "particles": expected_alive,
            "elapsed_seconds": float(outcome["elapsed_seconds"]),
            "steps_per_second": (reached / float(outcome["elapsed_seconds"])
                                 if not failure and np.isfinite(outcome["elapsed_seconds"]) else None),
            "wall_clock_seconds": time.perf_counter() - wall_clock_started,
            "ever_outside_ids": sorted(ever_outside)[:1000],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        run.extra["summary"] = {"failed": failure, "stopped": stopped, "time": summary["time"],
                                "speed_maximum": series[-1]["speed_maximum"]}
        print(f"[th552] {arguments.name} ({run.run_id}): t = {summary['time']:.2f}"
              + (f" FAILED: {failure}" if failure else "") + (f" ({stopped})" if stopped else "")
              + f"; final |v| max {series[-1]['speed_maximum']:.3e}, rms {series[-1]['speed_root_mean_square']:.3e} m/s;"
              f" level-free pressure error rms {series[-1]['pressure_error_root_mean_square']:.3f} Pa;"
              f" phi_min/dx {min(row['wall_distance_minimum_over_spacing'] for row in series):.3f};"
              f" ever outside {len(ever_outside)}, lost {summary['fluid_lost']}; {summary['wall_clock_seconds']:.0f} s",
              flush=True)
    return 0


def queue(arguments) -> int:
    """The entries one after the other on one card; an entry with a summary.json is skipped. --env NAME=VALUE is
    set for every entry (the diagnostic switches)."""
    environment = dict(os.environ)
    for item in arguments.env or []:
        key, value = item.split("=", 1)
        environment[key] = value
    for entry in arguments.entry:
        name, case = entry.split("=", 1)
        if (LOG_ROOT / "hydrostatic" / name / "summary.json").exists():
            print(f"[th552] {name}: summary.json exists, skipped", flush=True)
            continue
        command = [sys.executable, "-m", "experiment.wall_crossing.th552_hydrostatic", "run", "--case", case,
                   "--name", name, "--device", str(arguments.device), "--time", str(arguments.time),
                   "--sample-time", str(arguments.sample_time), "--entry-check", str(arguments.entry_check),
                   "--initial", arguments.initial]
        if arguments.steady:
            command.append("--steady")
        if arguments.uuid:
            command += ["--uuid", arguments.uuid]
        log = LOG_ROOT / "hydrostatic" / f"{name}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log, "w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=REPOSITORY_ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                    env=environment)
        print(f"[th552] {started} -> {time.strftime('%H:%M:%S')} {name}: exit {result.returncode}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the tracker
TRACK_BUFFERS = ("position_voxel_id", "velocity_mass", "density_pressure", "material", "extension_fields",
                 "acceleration", "shift", "correction_inverse", "density_gradient_kernel_sum", "wall_dummy_velocity")
TRACK_COLUMNS = (
    "step", "id", "x", "y", "phi_over_dx", "left_over_dx", "bottom_over_dx", "vx", "vy", "density", "pressure",
    "pressure_reference", "density_reference",
    "pressure_fluid_x", "pressure_fluid_y", "pressure_wall_x", "pressure_wall_y",
    "viscous_fluid_x", "viscous_fluid_y", "viscous_wall_x", "viscous_wall_y",
    "acceleration_gpu_x", "acceleration_gpu_y", "shift_gpu_x", "shift_gpu_y",
    "shift_fluid_x", "shift_fluid_y", "shift_wall_x", "shift_wall_y",
    "fluid_neighbours", "wall_neighbours", "kernel_sum",
    "wall_pressure_minimum", "wall_pressure_mean", "wall_pressure_maximum",
    "wall_fluid_neighbours_of_minimum", "wall_fluid_neighbours_mean", "wall_fluid_neighbours_of_maximum",
    "drift_fluid", "drift_wall", "diffusion_fluid", "diffusion_wall", "density_rate_gpu",
    "tic_symmetric", "displacement_x", "displacement_y", "velocity_step_x", "velocity_step_y")
TRACK_INDEX = {name: index for index, name in enumerate(TRACK_COLUMNS)}


class PersistentReader:
    """readback_buffers_batch without the per-call staging allocation: one host-visible staging per buffer,
    allocated and mapped once; every read records the copies (of the buffers' current handles), submits with a
    fence wait and copies the mapped bytes out. Read-only on the device buffers, like readback_buffers_batch."""

    def __init__(self, simulator, names) -> None:
        from vulkan import (VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, vkMapMemory)
        self.simulator = simulator
        self.names = list(names)
        self.stagings, self.mapped = {}, {}
        for name in self.names:
            size = simulator.buffers[name].size
            staging = simulator._allocate_buffer(size=size, usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                 required_properties=(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                                                      | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
                                                 # cached host memory: CPU reads of uncached (write-combined)
                                                 # memory run at a fraction of the bandwidth
                                                 preferred_properties=VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            self.stagings[name] = staging
            self.mapped[name] = vkMapMemory(simulator.ctx.device, staging.memory, 0, staging.size, 0)

    def read(self) -> dict:
        from vulkan import (VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VkBufferCopy, VkCommandBufferBeginInfo,
                            vkBeginCommandBuffer, vkCmdCopyBuffer, vkEndCommandBuffer, vkFreeCommandBuffers)
        simulator = self.simulator
        cmd = simulator._allocate_oneshot_cmd()
        vkBeginCommandBuffer(cmd, VkCommandBufferBeginInfo(flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        for name in self.names:
            source = simulator.buffers[name]
            vkCmdCopyBuffer(cmd, source.handle, self.stagings[name].handle, 1,
                            [VkBufferCopy(srcOffset=0, dstOffset=0, size=source.size)])
        vkEndCommandBuffer(cmd)
        simulator.ctx.submit_and_wait(cmd)
        vkFreeCommandBuffers(simulator.ctx.device, simulator.ctx.command_pool, 1, [cmd])
        return {name: np.frombuffer(self.mapped[name], dtype=np.uint8, count=self.stagings[name].size).copy()
                for name in self.names}

    def close(self) -> None:
        from vulkan import vkDestroyBuffer, vkFreeMemory, vkUnmapMemory
        device = self.simulator.ctx.device
        for name, staging in self.stagings.items():
            vkUnmapMemory(device, staging.memory)
            vkDestroyBuffer(device, staging.handle, None)
            vkFreeMemory(device, staging.memory, None)
        self.stagings, self.mapped = {}, {}


class CornerTracker:
    """Every step (drained, before a defrag): the whole pool read back; for the candidates (alive fluid particles
    inside the corner square of side --square dx with phi < --band dx, and every fluid particle outside the box)
    one row of TRACK_COLUMNS from the host replica of force.comp / correction_density.comp (float64, from the
    read-back state) next to the GPU's values; the neighbours come from the region within the support radius of
    the candidates. Every --diagnostic-every steps one row of near-corner quantities (diag.csv)."""

    def __init__(self, case, out: pathlib.Path, arguments) -> None:
        from experiment.v7.utils.case_v7 import KIND_BOUNDARY, KIND_FLUID
        self.case = case
        self.out = out
        self.box = box_setup(case)
        self.kinds = np.asarray([material.kind for material in case.materials])
        self.kind_fluid, self.kind_boundary = KIND_FLUID, KIND_BOUNDARY
        physics, numerics = case.physics, case.numerics
        self.h = float(physics.smoothing_length)
        self.kernel_coefficient = float(physics.kernel_coefficient)
        self.kernel_gradient_coefficient = float(physics.kernel_gradient_coefficient)
        self.timestep = float(physics.timestep)
        self.gravity = np.asarray(physics.gravity, dtype=np.float64)[:2]
        self.eps_squared = float(numerics.eps_h_squared)
        fluid_material = self.box["fluid_material"]
        self.viscosity = float(fluid_material.viscosity)
        self.volume_uniform = float(fluid_material.volume)
        self.delta_x = 2.0 * float(fluid_material.radius)
        self.diffusion_coefficient = (2.0 * float(physics.delta_coefficient) * self.h
                                      * float(physics.speed_of_sound))
        self.use_pst = bool(numerics.use_pst)
        self.use_diffusion = bool(numerics.use_density_diffusion)
        self.pst_base = float(physics.cfl_number) * float(numerics.pst_main_shift_coefficient) * 2.0 * self.h ** 2
        self.pst_anti = float(numerics.pst_anti_shift_coefficient)
        self.morris = 2.0 * (float(physics.dimension) + 2.0)
        self.kernel_at_delta_x = self.kernel(np.array([self.delta_x]))[0]
        self.square = arguments.square * self.box["spacing"]
        self.band = arguments.band * self.box["spacing"]
        self.track_from = int(round(arguments.track_from / self.timestep))
        self.diagnostic_every = arguments.diagnostic_every
        self.stop_after_deleted = arguments.stop_after_deleted
        self.max_steps = int(round(arguments.time / self.timestep))
        global_count = int(case.initial.positions.shape[0])
        self.previous_density = np.full(global_count, np.nan)
        self.previous_position = np.full((global_count, 2), np.nan)
        self.first_outside = {}
        self.deleted = {}
        self.previous_fluid_ids = None
        self.level = None
        self.level_step = -10 ** 9
        self.rows = []
        self.chunk_index = 0
        self.chunk_steps = arguments.chunk_steps
        self.diagnostics = []
        self.checks = {"acceleration_relative_maximum": 0.0, "shift_relative_maximum": 0.0,
                       "density_rate_absolute_maximum": 0.0, "density_rate_relative_median": [],
                       "wall_pressure_absolute_maximum": 0.0, "wall_pressure_relative_maximum": 0.0,
                       "rows": 0}
        self.started = time.perf_counter()
        self.expected_fluid = int((self.kinds[case.initial.material_group] == KIND_FLUID).sum())
        self.stop_step = None
        self.reader = None
        self.wall_pressure_mismatches = []

    def close(self, simulators) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    # kernel (helpers.glsl, float64)
    def kernel(self, distance: np.ndarray) -> np.ndarray:
        q = distance / self.h
        one = np.clip(1.0 - q, 0.0, None)
        return self.kernel_coefficient * one ** 6 * (q * ((35.0 / 3.0) * q + 6.0) + 1.0) * (q < 1.0)

    def kernel_gradient(self, relative: np.ndarray, distance: np.ndarray) -> np.ndarray:
        q = distance / self.h
        one = np.clip(1.0 - q, 0.0, None)
        scalar = self.kernel_gradient_coefficient * one ** 5 * q * ((-280.0 / 3.0) * q - 56.0 / 3.0) * (q < 1.0)
        return (scalar / np.maximum(distance, 1e-300))[:, None] * relative

    def read(self, simulator, slab) -> dict:
        if self.reader is None:
            self.reader = PersistentReader(simulator, TRACK_BUFFERS)
        raw = self.reader.read()
        offset = float(simulator.stored_density_offset())
        capacity = slab.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + slab.capacities.own_pool_size)

        def view(name, dtype, components):
            flat = np.frombuffer(raw[name], dtype=dtype)
            if components == 1:
                return flat[:capacity][rows]
            return flat[:capacity * components].reshape(capacity, components)[rows]
        position = view("position_voxel_id", np.float32, 4)
        velocity = view("velocity_mass", np.float32, 4)
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        material = view("material", np.uint32, 1)[alive]
        extension = view("extension_fields", np.float32, 4)[alive]
        density_pressure = view("density_pressure", np.float32, 2)[alive].astype(np.float64)
        inverse = view("correction_inverse", np.float32, 8)[alive].astype(np.float64)
        dummy = np.frombuffer(raw["wall_dummy_velocity"], np.float32)
        dummy = (dummy[:capacity * 4].reshape(capacity, 4)[rows][alive].astype(np.float64)
                 if dummy.size >= capacity * 4 else np.zeros((int(alive.sum()), 4)))
        kinds = self.kinds[np.minimum(material, self.kinds.size - 1)]
        return {
            "ids": extension[:, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[:, 3].astype(np.int64),
            "fluid": kinds == self.kind_fluid, "wall": kinds == self.kind_boundary,
            "position": position[alive, :2].astype(np.float64), "velocity": velocity[alive, :2].astype(np.float64),
            "mass": velocity[alive, 3].astype(np.float64),
            "density": density_pressure[:, 0] + offset, "pressure": density_pressure[:, 1],
            "acceleration": view("acceleration", np.float32, 4)[alive, :2].astype(np.float64),
            "shift": view("shift", np.float32, 4)[alive, :2].astype(np.float64),
            # correction_inverse = (m00, m11, m22, m01), (m02, m12, _, _): 2-D uses xx, yy, xy
            "inverse_xx": inverse[:, 0], "inverse_yy": inverse[:, 1], "inverse_xy": inverse[:, 3],
            "kernel_sum": view("density_gradient_kernel_sum", np.float32, 4)[alive, 3].astype(np.float64),
            "dummy": dummy[:, :2], "dummy_weight": dummy[:, 3]}

    def reference_level(self, state: dict, step: int) -> float:
        if self.level is None or step - self.level_step >= 50:
            fluid = state["fluid"]
            positions = np.column_stack([state["position"][fluid], np.zeros(int(fluid.sum()))])
            masses = state["mass"][fluid]
            _, _, self.level = tait_reference(positions @ self.box["unit"], masses, self.box["rest_density"],
                                              self.box["gravity_norm"], self.box["speed_of_sound"],
                                              self.box["power"], float(masses.sum() / self.box["rest_density"]))
            self.level_step = step
        return self.level

    def observe(self, step: int, simulators: list, slab_cases: list) -> None:
        from scipy.spatial import cKDTree

        from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall
        if step < self.track_from - 1 and step % self.diagnostic_every != 0:
            return
        state = self.read(simulators[0], slab_cases[0])
        box = self.box
        lower, upper, spacing = box["lower"], box["upper"], box["spacing"]
        ids, fluid, wall = state["ids"], state["fluid"], state["wall"]
        position = state["position"]
        position3 = np.column_stack([position, np.zeros(position.shape[0])])
        phi = box_distance_to_wall(position3, lower, upper, 2)
        fluid_ids = ids[fluid]
        # outside / deleted bookkeeping (every observed step)
        for identifier in fluid_ids[phi[fluid] < 0.0]:
            self.first_outside.setdefault(int(identifier), step)
        current = np.zeros(self.previous_density.size, dtype=bool)
        current[fluid_ids] = True
        if self.previous_fluid_ids is not None:
            for identifier in np.flatnonzero(self.previous_fluid_ids & ~current):
                self.deleted.setdefault(int(identifier), step)
        self.previous_fluid_ids = current
        if fluid_ids.size < LOSS_LIMIT * self.expected_fluid:
            raise StopRun(f"step {step}: more than 1 % of the fluid lost")
        level = self.reference_level(state, step)
        if step % self.diagnostic_every == 0:
            self.diagnose(step, state, phi, level)
        if step >= self.track_from:
            self.track(step, state, phi, level, cKDTree)
        self.previous_density[ids] = state["density"]
        self.previous_position[ids] = position
        deleted_outside = [identifier for identifier in self.first_outside if identifier in self.deleted]
        if self.stop_step is None and len(deleted_outside) >= self.stop_after_deleted:
            self.stop_step = step + 100
        if (self.stop_step is not None and step >= self.stop_step) or step >= self.max_steps:
            raise StopRun(f"step {step}: {len(deleted_outside)} particles that went outside were deleted")

    def diagnose(self, step: int, state: dict, phi: np.ndarray, level: float) -> None:
        """Near-corner quantities: the fluid within h of both lower walls (inside), the fluid along the bottom /
        left wall within h; the walls of the corner block (behind both planes) and the first wall layers near the
        corner, all with a fluid neighbour (dummy_weight > 0): mean (value - Tait hydrostatic)."""
        box = self.box
        lower, spacing, h = box["lower"], box["spacing"], self.h
        fluid, wall = state["fluid"], state["wall"]
        position = state["position"]
        position3 = np.column_stack([position, np.zeros(position.shape[0])])
        signed = position3 @ box["unit"]
        pressure_reference, density_reference = tait_at(signed, level, box)
        error = state["pressure"] - pressure_reference
        inside_fluid = fluid & (phi >= 0.0)
        level_offset = float(error[inside_fluid].mean())
        regions = wall_region(position3, box)
        row = {"step": step, "time": step * self.timestep, "level_offset": level_offset,
               "outside": int((fluid & (phi < 0.0)).sum()), "ever_outside": len(self.first_outside),
               "deleted": len(self.deleted), "phi_minimum_over_dx": float(phi[fluid].min() / spacing)}
        for name in ("corner", "bottom", "left"):
            mask = inside_fluid & (regions == name)
            row[f"fluid_{name}_count"] = int(mask.sum())
            row[f"fluid_{name}_density_deviation"] = float((state["density"][mask] - density_reference[mask]).mean())
            row[f"fluid_{name}_pressure_deviation"] = float(error[mask].mean())
        left = position[:, 0] - lower[0]
        bottom = position[:, 1] - lower[1]
        active = wall & (state["dummy_weight"] > 0.0)
        groups = {"wall_corner_block": active & (left < 0.0) & (bottom < 0.0),
                  "wall_bottom_near_corner": active & (bottom < 0.0) & (left >= 0.0) & (left < 5.0 * h),
                  "wall_left_near_corner": active & (left < 0.0) & (bottom >= 0.0) & (bottom < 5.0 * h)}
        for name, mask in groups.items():
            row[f"{name}_count"] = int(mask.sum())
            row[f"{name}_pressure_deviation"] = float(error[mask].mean()) if mask.any() else float("nan")
            row[f"{name}_pressure_mean"] = float(state["pressure"][mask].mean()) if mask.any() else float("nan")
        self.diagnostics.append(row)

    def track(self, step: int, state: dict, phi: np.ndarray, level: float, tree_class) -> None:
        box = self.box
        lower, spacing, h = box["lower"], box["spacing"], self.h
        fluid, wall = state["fluid"], state["wall"]
        position = state["position"]
        left = position[:, 0] - lower[0]
        bottom = position[:, 1] - lower[1]
        candidates = fluid & (((left < self.square) & (bottom < self.square) & (phi < self.band)) | (phi < 0.0))
        candidate_rows = np.flatnonzero(candidates)
        if candidate_rows.size == 0:
            return
        reach = position[candidate_rows]
        # 2 h: the fluid neighbours of the candidates' wall neighbours too (the host wall pressure)
        region = ((position[:, 0] >= reach[:, 0].min() - 2.02 * h) & (position[:, 0] <= reach[:, 0].max() + 2.02 * h)
                  & (position[:, 1] >= reach[:, 1].min() - 2.02 * h) & (position[:, 1] <= reach[:, 1].max() + 2.02 * h))
        region_rows = np.flatnonzero(region)
        tree = tree_class(position[region_rows])
        neighbour_lists = tree.query_ball_point(position[candidate_rows], h)
        counts = np.array([len(item) for item in neighbour_lists])
        self_rows = np.repeat(candidate_rows, counts)
        other_rows = region_rows[np.concatenate([np.asarray(item, dtype=np.int64) for item in neighbour_lists])]
        keep = other_rows != self_rows
        self_rows, other_rows = self_rows[keep], other_rows[keep]
        relative = position[self_rows] - position[other_rows]                  # x_ij = r_i - r_j
        distance = np.sqrt((relative ** 2).sum(axis=1))
        keep = (distance < h) & (distance >= 1e-12)
        self_rows, other_rows, relative, distance = (self_rows[keep], other_rows[keep], relative[keep],
                                                     distance[keep])
        pair_owner = np.searchsorted(candidate_rows, self_rows)
        count = candidate_rows.size
        gradient = self.kernel_gradient(relative, distance)
        value = self.kernel(distance)
        # L_i grad W_ij (the stored symmetric inverse)
        inverse_xx = state["inverse_xx"][self_rows]
        inverse_yy = state["inverse_yy"][self_rows]
        inverse_xy = state["inverse_xy"][self_rows]
        corrected = np.column_stack([inverse_xx * gradient[:, 0] + inverse_xy * gradient[:, 1],
                                     inverse_xy * gradient[:, 0] + inverse_yy * gradient[:, 1]])
        is_wall_pair = wall[other_rows]
        self_density = state["density"][self_rows]
        self_pressure = state["pressure"][self_rows]
        neighbour_density = state["density"][other_rows]
        neighbour_pressure = state["pressure"][other_rows]
        volume = state["mass"][self_rows] / neighbour_density
        near_surface = state["kernel_sum"][self_rows] < 0.75
        symmetric = (self_pressure > 0.0) | near_surface
        combined = np.where(symmetric, neighbour_pressure + self_pressure, neighbour_pressure - self_pressure)
        pressure_pair = -(volume * combined / self_density)[:, None] * corrected
        neighbour_velocity = np.where(is_wall_pair[:, None], state["dummy"][other_rows], state["velocity"][other_rows])
        viscous_pair = (self.morris * self.viscosity * volume
                        * ((state["velocity"][self_rows] - neighbour_velocity) * relative).sum(axis=1)
                        / (distance ** 2 + self.eps_squared))[:, None] * corrected
        if self.use_pst:
            ratio = (distance - self.delta_x) / self.delta_x
            disorder = np.where(ratio > 0.0, 0.0, ratio * np.minimum(neighbour_density / self_density, 1.0))
            crowding = (value / self.kernel_at_delta_x) ** 4
            main_scalar = 1.0 - disorder + 0.1 * state["kernel_sum"][self_rows] + 0.2 * crowding
            blend = np.clip(state["kernel_sum"][self_rows], 0.0, 1.0) ** 4
            shift_pair = (blend * (-self.pst_base * main_scalar * self.volume_uniform)
                          + (1.0 - blend) * (self.pst_base * (distance / self.delta_x) * self.pst_anti
                                             * self.volume_uniform))[:, None] * corrected
        else:
            shift_pair = np.zeros_like(corrected)
        # density rate of this step: rho_n of the previous read (the stored density the pass read), r, v now
        previous_self = self.previous_density[state["ids"][self_rows]]
        previous_neighbour = self.previous_density[state["ids"][other_rows]]
        rate_volume = state["mass"][other_rows] / previous_neighbour
        neighbour_continuity_velocity = state["velocity"][other_rows]          # walls: their stored velocity (0)
        drift_vector = (-previous_self * rate_volume)[:, None] * (neighbour_continuity_velocity
                                                                  - state["velocity"][self_rows])
        diffusion_vector = ((self.diffusion_coefficient * (previous_neighbour - previous_self) * rate_volume
                             / (distance ** 2 + self.eps_squared))[:, None] * (-relative)
                            if self.use_diffusion else np.zeros_like(relative))
        if os.environ.get("V7_ADAMI_WALL_DIFFUSION", "1").strip() == "0":
            diffusion_vector[is_wall_pair] = 0.0          # D2: the solver's switch, replicated
        drift_term = (drift_vector * corrected).sum(axis=1)
        diffusion_term = (diffusion_vector * corrected).sum(axis=1)

        def per_candidate(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
            if values.ndim == 1:
                return np.bincount(pair_owner[mask], weights=values[mask], minlength=count)
            return np.column_stack([np.bincount(pair_owner[mask], weights=values[mask, axis], minlength=count)
                                    for axis in range(values.shape[1])])
        fluid_pair = ~is_wall_pair
        record = np.full((count, len(TRACK_COLUMNS)), np.nan)
        column = TRACK_INDEX
        ids = state["ids"][candidate_rows]
        record[:, column["step"]] = step
        record[:, column["id"]] = ids
        record[:, column["x"]] = position[candidate_rows, 0]
        record[:, column["y"]] = position[candidate_rows, 1]
        record[:, column["phi_over_dx"]] = phi[candidate_rows] / spacing
        record[:, column["left_over_dx"]] = (position[candidate_rows, 0] - lower[0]) / spacing
        record[:, column["bottom_over_dx"]] = (position[candidate_rows, 1] - lower[1]) / spacing
        record[:, column["vx"]] = state["velocity"][candidate_rows, 0]
        record[:, column["vy"]] = state["velocity"][candidate_rows, 1]
        record[:, column["density"]] = state["density"][candidate_rows]
        record[:, column["pressure"]] = state["pressure"][candidate_rows]
        signed = np.column_stack([position[candidate_rows], np.zeros(count)]) @ box["unit"]
        pressure_reference, density_reference = tait_at(signed, level, box)
        record[:, column["pressure_reference"]] = pressure_reference
        record[:, column["density_reference"]] = density_reference
        for name, values, mask in (("pressure_fluid", pressure_pair, fluid_pair),
                                   ("pressure_wall", pressure_pair, is_wall_pair),
                                   ("viscous_fluid", viscous_pair, fluid_pair),
                                   ("viscous_wall", viscous_pair, is_wall_pair),
                                   ("shift_fluid", shift_pair, fluid_pair),
                                   ("shift_wall", shift_pair, is_wall_pair)):
            summed = per_candidate(values, mask)
            record[:, column[f"{name}_x"]] = summed[:, 0]
            record[:, column[f"{name}_y"]] = summed[:, 1]
        record[:, column["acceleration_gpu_x"]] = state["acceleration"][candidate_rows, 0]
        record[:, column["acceleration_gpu_y"]] = state["acceleration"][candidate_rows, 1]
        record[:, column["shift_gpu_x"]] = state["shift"][candidate_rows, 0]
        record[:, column["shift_gpu_y"]] = state["shift"][candidate_rows, 1]
        record[:, column["fluid_neighbours"]] = np.bincount(pair_owner[fluid_pair], minlength=count)
        record[:, column["wall_neighbours"]] = np.bincount(pair_owner[is_wall_pair], minlength=count)
        record[:, column["kernel_sum"]] = state["kernel_sum"][candidate_rows]
        record[:, column["drift_fluid"]] = per_candidate(drift_term, fluid_pair)
        record[:, column["drift_wall"]] = per_candidate(drift_term, is_wall_pair)
        record[:, column["diffusion_fluid"]] = per_candidate(diffusion_term, fluid_pair)
        record[:, column["diffusion_wall"]] = per_candidate(diffusion_term, is_wall_pair)
        record[:, column["density_rate_gpu"]] = (state["density"][candidate_rows]
                                                 - self.previous_density[ids]) / self.timestep
        record[:, column["tic_symmetric"]] = ((state["pressure"][candidate_rows] > 0.0)
                                              | (state["kernel_sum"][candidate_rows] < 0.75))
        record[:, column["displacement_x"]] = position[candidate_rows, 0] - self.previous_position[ids, 0]
        record[:, column["displacement_y"]] = position[candidate_rows, 1] - self.previous_position[ids, 1]
        record[:, column["velocity_step_x"]] = state["velocity"][candidate_rows, 0] * self.timestep
        record[:, column["velocity_step_y"]] = state["velocity"][candidate_rows, 1] * self.timestep
        # the wall neighbours' pressures and their fluid-neighbour counts (host count within h); the host
        # Shepard wall pressure against the GPU's (wall_extrapolate.comp, this step's fluid state)
        wall_pair_rows = other_rows[is_wall_pair]
        if wall_pair_rows.size:
            walls = np.unique(wall_pair_rows)
            fluid_region = region_rows[fluid[region_rows]]
            fluid_tree = tree_class(position[fluid_region])
            wall_lists = fluid_tree.query_ball_point(position[walls], h)
            wall_counts = np.array([len(item) for item in wall_lists])
            pair_wall = np.repeat(walls, wall_counts)
            pair_fluid = fluid_region[np.concatenate([np.asarray(item, dtype=np.int64) for item in wall_lists])]
            wall_relative = position[pair_wall] - position[pair_fluid]          # r_wf = r_w - r_f
            wall_distance = np.sqrt((wall_relative ** 2).sum(axis=1))
            good = (wall_distance < h) & (wall_distance >= 1e-12)
            pair_wall, pair_fluid, wall_relative, wall_distance = (pair_wall[good], pair_fluid[good],
                                                                   wall_relative[good], wall_distance[good])
            owner = np.searchsorted(walls, pair_wall)
            weight = self.kernel(wall_distance)
            weight_sum = np.bincount(owner, weights=weight, minlength=walls.size)
            pressure_sum = np.bincount(owner, weights=state["pressure"][pair_fluid] * weight, minlength=walls.size)
            body = np.bincount(owner, weights=state["density"][pair_fluid] * weight
                               * (wall_relative @ self.gravity), minlength=walls.size)
            host_pressure = np.where(weight_sum > 0.0, (pressure_sum + body) / np.maximum(weight_sum, 1e-300), 0.0)
            gpu_pressure = state["pressure"][walls]
            # walls whose whole fluid weight is below 1e-9 W(0) (a pair at r ~ h that float32 puts outside the
            # support and float64 inside): not compared
            comparable = weight_sum > 1e-9 * self.kernel(np.zeros(1))[0]
            difference = np.where(comparable, np.abs(host_pressure - gpu_pressure), 0.0)
            self.checks["wall_pressure_absolute_maximum"] = max(self.checks["wall_pressure_absolute_maximum"],
                                                                float(difference.max()))
            self.checks["wall_pressure_relative_maximum"] = max(
                self.checks["wall_pressure_relative_maximum"],
                float((difference / np.maximum(np.abs(gpu_pressure), 1.0)).max()))
            for index in np.flatnonzero(difference > 1.0)[:5]:
                if len(self.wall_pressure_mismatches) < 200:
                    self.wall_pressure_mismatches.append({
                        "step": step, "wall_id": int(state["ids"][walls[index]]),
                        "x": float(position[walls[index], 0]), "y": float(position[walls[index], 1]),
                        "host": float(host_pressure[index]), "gpu": float(gpu_pressure[index]),
                        "host_weight": float(weight_sum[index]), "gpu_weight": float(state["dummy_weight"][walls[index]]),
                        "host_fluid": int(np.bincount(owner, minlength=walls.size)[index])})
            fluid_count_of = dict(zip(walls.tolist(), np.bincount(owner, minlength=walls.size).tolist()))
            wall_owner = pair_owner[is_wall_pair]
            wall_pressure = state["pressure"][wall_pair_rows]
            wall_fluid_count = np.array([fluid_count_of[row] for row in wall_pair_rows.tolist()], dtype=np.float64)
            for candidate in range(count):
                mask = wall_owner == candidate
                if not mask.any():
                    continue
                pressures = wall_pressure[mask]
                fluid_counts = wall_fluid_count[mask]
                record[candidate, column["wall_pressure_minimum"]] = pressures.min()
                record[candidate, column["wall_pressure_mean"]] = pressures.mean()
                record[candidate, column["wall_pressure_maximum"]] = pressures.max()
                record[candidate, column["wall_fluid_neighbours_of_minimum"]] = fluid_counts[np.argmin(pressures)]
                record[candidate, column["wall_fluid_neighbours_mean"]] = fluid_counts.mean()
                record[candidate, column["wall_fluid_neighbours_of_maximum"]] = fluid_counts[np.argmax(pressures)]
        # the replica against the GPU
        host_acceleration = (record[:, [column["pressure_fluid_x"], column["pressure_fluid_y"]]]
                             + record[:, [column["pressure_wall_x"], column["pressure_wall_y"]]]
                             + record[:, [column["viscous_fluid_x"], column["viscous_fluid_y"]]]
                             + record[:, [column["viscous_wall_x"], column["viscous_wall_y"]]] + self.gravity)
        gpu_acceleration = state["acceleration"][candidate_rows]
        scale = np.maximum(np.sqrt((gpu_acceleration ** 2).sum(axis=1)), 1e-3)
        self.checks["acceleration_relative_maximum"] = max(
            self.checks["acceleration_relative_maximum"],
            float((np.sqrt(((host_acceleration - gpu_acceleration) ** 2).sum(axis=1)) / scale).max()))
        host_shift = (record[:, [column["shift_fluid_x"], column["shift_fluid_y"]]]
                      + record[:, [column["shift_wall_x"], column["shift_wall_y"]]])
        gpu_shift = state["shift"][candidate_rows]
        shift_scale = np.maximum(np.sqrt((gpu_shift ** 2).sum(axis=1)), 1e-9)
        self.checks["shift_relative_maximum"] = max(
            self.checks["shift_relative_maximum"],
            float((np.sqrt(((host_shift - gpu_shift) ** 2).sum(axis=1)) / shift_scale).max()))
        host_rate = (record[:, column["drift_fluid"]] + record[:, column["drift_wall"]]
                     + record[:, column["diffusion_fluid"]] + record[:, column["diffusion_wall"]])
        gpu_rate = record[:, column["density_rate_gpu"]]
        finite = np.isfinite(host_rate) & np.isfinite(gpu_rate)
        if finite.any():
            self.checks["density_rate_absolute_maximum"] = max(self.checks["density_rate_absolute_maximum"],
                                                               float(np.abs(host_rate - gpu_rate)[finite].max()))
            if step % 100 == 0:
                magnitude = np.maximum(np.abs(record[finite][:, [column["drift_fluid"], column["drift_wall"],
                                                                 column["diffusion_fluid"],
                                                                 column["diffusion_wall"]]]).max(axis=1), 1e-9)
                self.checks["density_rate_relative_median"].append(
                    float(np.median(np.abs(host_rate - gpu_rate)[finite] / magnitude)))
        self.checks["rows"] += count
        self.rows.append(record.astype(np.float32))
        if step % self.chunk_steps == 0:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        np.save(self.out / f"track_{self.chunk_index:05d}.npy", np.concatenate(self.rows))
        self.chunk_index += 1
        self.rows = []

    def finish(self) -> dict:
        self.flush()
        if self.diagnostics:
            with open(self.out / "diag.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.diagnostics[0].keys()))
                writer.writeheader()
                writer.writerows(self.diagnostics)
        checks = dict(self.checks)
        medians = checks.pop("density_rate_relative_median")
        checks["density_rate_relative_median_of_medians"] = float(np.median(medians)) if medians else None
        return {"first_outside": {str(key): value for key, value in sorted(self.first_outside.items(),
                                                                          key=lambda item: (item[1], item[0]))},
                "deleted": {str(key): value for key, value in sorted(self.deleted.items(),
                                                                    key=lambda item: (item[1], item[0]))},
                "checks": checks, "wall_pressure_mismatches": self.wall_pressure_mismatches[:50],
                "chunks": self.chunk_index, "columns": list(TRACK_COLUMNS)}


def load_track(directory: pathlib.Path, wanted_ids=None) -> np.ndarray:
    """All rows of a tracker run (float64), or only those of wanted_ids."""
    parts = []
    index = TRACK_INDEX["id"]
    for chunk in sorted(directory.glob("track_*.npy")):
        rows = np.load(chunk)
        if wanted_ids is not None:
            rows = rows[np.isin(rows[:, index].astype(np.int64), np.asarray(list(wanted_ids), dtype=np.int64))]
        parts.append(rows.astype(np.float64))
    return np.concatenate(parts) if parts else np.zeros((0, len(TRACK_COLUMNS)))


def track_report(arguments) -> int:
    """The first --count particles outside the box (by the step of their first phi < 0; ties by id): per particle
    the rows of the tracker from 0.1 s before the last downward crossing of phi = 0.5 dx ahead of that step to its
    deletion (or the end), every --every steps, as CSV with derived columns (out dir), a summary at the key moments
    (markdown), one figure per particle and one of the near-corner diagnostics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = LOG_ROOT / "th552_track" / arguments.name
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    out = (REPOSITORY_ROOT / arguments.out).resolve() if arguments.out else directory / "report"
    out.mkdir(parents=True, exist_ok=True)
    timestep, spacing = summary["timestep"], summary["spacing"]
    gravity = np.asarray(summary["gravity"])
    first_outside = {int(key): int(value) for key, value in summary["first_outside"].items()}
    deleted = {int(key): int(value) for key, value in summary["deleted"].items()}
    chosen = sorted(first_outside, key=lambda identifier: (first_outside[identifier], identifier))[:arguments.count]
    rows = load_track(directory, chosen)
    column = TRACK_INDEX
    lines = [f"# {arguments.name}: the first {len(chosen)} particles outside the box", "",
             f"run {summary['run_id']}, commit {summary['commit']}, {summary['machine']}, case {summary['case']}; "
             f"dt = {timestep:g} s, dx = {spacing:g} m; replica checks: {json.dumps(summary['checks'])}", ""]
    key_rows = []
    for identifier in chosen:
        mine = rows[rows[:, column["id"]].astype(np.int64) == identifier]
        mine = mine[np.argsort(mine[:, column["step"]])]
        steps = mine[:, column["step"]].astype(np.int64)
        phi = mine[:, column["phi_over_dx"]]
        step_out = first_outside[identifier]
        before = steps < step_out
        # the last step with phi >= 0.5 ahead of the first step outside: the final approach starts after it
        above = np.flatnonzero(before & (phi >= 0.5))
        approach_step = int(steps[above[-1]] + 1) if above.size else int(steps[0])
        first_below = int(steps[np.flatnonzero(phi < 0.5)[0]]) if (phi < 0.5).any() else None
        window_start = max(int(steps[0]), approach_step - int(round(0.1 / timestep)))
        end_step = deleted.get(identifier, int(steps[-1]) + 1)
        window = (steps >= window_start) & (steps < end_step)
        part = mine[window]
        # the shift applied in step n is the one read after step n - 1
        applied_shift = np.vstack([np.full((1, 2), np.nan), part[:-1][:, [column["shift_gpu_x"], column["shift_gpu_y"]]]])
        applied_shift[1:][np.diff(part[:, column["step"]]) != 1] = np.nan
        derived = {
            "time": part[:, column["step"]] * timestep,
            "pressure_minus_reference": part[:, column["pressure"]] - part[:, column["pressure_reference"]],
            "density_minus_reference": part[:, column["density"]] - part[:, column["density_reference"]],
            "applied_shift_x": applied_shift[:, 0], "applied_shift_y": applied_shift[:, 1],
            "gravity_x": np.full(part.shape[0], gravity[0]), "gravity_y": np.full(part.shape[0], gravity[1])}
        csv_path = out / f"particle_{identifier}.csv"
        keep = np.arange(part.shape[0]) % arguments.every == 0
        near_events = np.zeros(part.shape[0], dtype=bool)
        for event in (approach_step, step_out, end_step - 1):
            near_events |= np.abs(part[:, column["step"]] - event) <= 20
        keep |= near_events
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            names = ["time", *TRACK_COLUMNS, *[name for name in derived if name != "time"]]
            writer.writerow(names)
            for index in np.flatnonzero(keep):
                writer.writerow([f"{derived['time'][index]:.6f}"]
                                + [f"{value:.7g}" for value in part[index]]
                                + [f"{derived[name][index]:.7g}" for name in derived if name != "time"])
        # key moments
        moments = [("window start", window_start), ("first phi < 0.5 dx", first_below),
                   ("final approach (phi < 0.5 dx)", approach_step), ("first outside", step_out),
                   ("outside + 0.05 s", step_out + int(round(0.05 / timestep))),
                   ("outside + 0.2 s", step_out + int(round(0.2 / timestep))),
                   ("last before deletion", end_step - 1)]
        lines += [f"## particle {identifier}", "",
                  f"- first phi < 0.5 dx at t = {first_below * timestep if first_below is not None else float('nan'):.4f} s; "
                  f"final approach from t = {approach_step * timestep:.4f} s; first outside t = {step_out * timestep:.4f} s; "
                  + (f"deleted (left the grid) at t = {deleted[identifier] * timestep:.4f} s"
                     if identifier in deleted else "not deleted while tracked"),
                  f"- rows {part.shape[0]} (window {window_start * timestep:.4f}-{(end_step - 1) * timestep:.4f} s); "
                  f"CSV every {arguments.every} steps and every step within 20 of the events: {csv_path.name}", "",
                  "| moment | t (s) | x, y (m) | phi/dx | v (m/s) | rho - rho_ref | p (Pa) | p_ref (Pa) | a_p fluid | a_p wall "
                  "| a_visc (f + w) | a GPU | applied shift / (v dt) | n_f / n_w | wall p min / mean / max (fluid nbrs) "
                  "| drho/dt: drift f / w, diff f / w (GPU) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, step in moments:
            if step is None:
                continue
            matches = np.flatnonzero(part[:, column["step"]] == step)
            if not matches.size:
                nearest = np.argmin(np.abs(part[:, column["step"]] - step)) if part.shape[0] else None
                if nearest is None or abs(part[nearest, column["step"]] - step) > 50:
                    continue
                matches = [nearest]
            index = matches[0]
            row = part[index]

            def pair(name):
                return f"({row[column[name + '_x']]:+.2f}, {row[column[name + '_y']]:+.2f})"
            velocity = np.array([row[column["vx"]], row[column["vy"]]])
            shift = np.array([derived["applied_shift_x"][index], derived["applied_shift_y"][index]])
            velocity_step = np.linalg.norm(velocity) * timestep
            shift_ratio = (np.linalg.norm(shift) / velocity_step) if velocity_step > 0 and np.isfinite(shift).all() else float("nan")
            viscous = (row[column["viscous_fluid_x"]] + row[column["viscous_wall_x"]],
                       row[column["viscous_fluid_y"]] + row[column["viscous_wall_y"]])
            line = (f"| {label} | {row[column['step']] * timestep:.4f} | ({row[column['x']]:+.5f}, {row[column['y']]:+.5f}) "
                    f"| {row[column['phi_over_dx']]:+.3f} | ({velocity[0]:+.3f}, {velocity[1]:+.3f}) "
                    f"| {derived['density_minus_reference'][index]:+.3f} | {row[column['pressure']]:.0f} "
                    f"| {row[column['pressure_reference']]:.0f} | {pair('pressure_fluid')} | {pair('pressure_wall')} "
                    f"| ({viscous[0]:+.2f}, {viscous[1]:+.2f}) | {pair('acceleration_gpu')} | {shift_ratio:.3f} "
                    f"| {row[column['fluid_neighbours']]:.0f} / {row[column['wall_neighbours']]:.0f} "
                    f"| {row[column['wall_pressure_minimum']]:.0f} / {row[column['wall_pressure_mean']]:.0f} / "
                    f"{row[column['wall_pressure_maximum']]:.0f} ({row[column['wall_fluid_neighbours_of_minimum']]:.0f} / "
                    f"{row[column['wall_fluid_neighbours_mean']]:.1f} / {row[column['wall_fluid_neighbours_of_maximum']]:.0f}) "
                    f"| {row[column['drift_fluid']]:+.0f} / {row[column['drift_wall']]:+.0f}, "
                    f"{row[column['diffusion_fluid']]:+.0f} / {row[column['diffusion_wall']]:+.0f} "
                    f"({row[column['density_rate_gpu']]:+.0f}) |")
            lines.append(line)
            key_rows.append({"id": identifier, "moment": label, **{name: float(row[column[name]]) for name in TRACK_COLUMNS},
                             "pressure_minus_reference": float(derived["pressure_minus_reference"][index]),
                             "density_minus_reference": float(derived["density_minus_reference"][index]),
                             "applied_shift_over_velocity_step": float(shift_ratio)})
        lines.append("")
        # the figure
        time_axis = derived["time"]
        figure, axes = plt.subplots(5, 1, figsize=(9, 14), sharex=True)
        axes[0].plot(time_axis, part[:, column["phi_over_dx"]], label="phi / dx")
        axes[0].plot(time_axis, part[:, column["left_over_dx"]], label="x - x_left / dx", lw=0.8)
        axes[0].plot(time_axis, part[:, column["bottom_over_dx"]], label="y - y_bottom / dx", lw=0.8)
        axes[0].axhline(0.0, color="k", lw=0.5)
        axes[0].legend(fontsize=8)
        axes[0].set_ylabel("distance / dx")
        axes[1].plot(time_axis, part[:, column["pressure"]], label="p")
        axes[1].plot(time_axis, part[:, column["pressure_reference"]], label="p_ref (Tait)")
        axes[1].plot(time_axis, part[:, column["wall_pressure_minimum"]], label="wall nbr p min", lw=0.7)
        axes[1].plot(time_axis, part[:, column["wall_pressure_mean"]], label="wall nbr p mean", lw=0.7)
        axes[1].plot(time_axis, part[:, column["wall_pressure_maximum"]], label="wall nbr p max", lw=0.7)
        axes[1].legend(fontsize=8)
        axes[1].set_ylabel("Pa")
        for axis_index, (axis, name) in enumerate(((axes[2], "x"), (axes[3], "y"))):
            for label in ("pressure_fluid", "pressure_wall", "viscous_fluid", "viscous_wall", "acceleration_gpu"):
                axis.plot(time_axis, part[:, column[f"{label}_{name}"]], label=label, lw=0.8)
            axis.axhline(gravity[axis_index], color="k", lw=0.5, ls="--", label="gravity")
            axis.set_ylabel(f"a_{name} (m/s^2)")
            axis.legend(fontsize=7, ncol=3)
        for label in ("drift_fluid", "drift_wall", "diffusion_fluid", "diffusion_wall", "density_rate_gpu"):
            axes[4].plot(time_axis, part[:, column[label]], label=label, lw=0.8)
        axes[4].set_ylabel("drho/dt (kg/m^3/s)")
        axes[4].legend(fontsize=7, ncol=3)
        axes[4].set_xlabel("t (s)")
        for axis in axes:
            axis.axvline(step_out * timestep, color="r", lw=0.6)
            axis.axvline(approach_step * timestep, color="g", lw=0.6)
        figure.suptitle(f"{arguments.name}: particle {identifier} (green: final approach, red: first outside)")
        figure.tight_layout()
        figure.savefig(out / f"particle_{identifier}.png", dpi=110)
        plt.close(figure)
    # near-corner diagnostics
    diag_path = directory / "diag.csv"
    if diag_path.exists():
        with open(diag_path, newline="", encoding="utf-8") as handle:
            diag = list(csv.DictReader(handle))
        time_axis = np.array([float(row["time"]) for row in diag])

        def series(name):
            return np.array([float(row[name]) for row in diag])
        figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
        for name in ("corner", "bottom", "left"):
            axes[0].plot(time_axis, series(f"fluid_{name}_pressure_deviation") - series("level_offset"),
                         label=f"fluid {name}: p - p_ref - level")
        for name in ("wall_corner_block", "wall_bottom_near_corner", "wall_left_near_corner"):
            axes[0].plot(time_axis, series(f"{name}_pressure_deviation") - series("level_offset"),
                         label=f"{name}: p_w - p_ref - level", ls="--")
        axes[0].legend(fontsize=7)
        axes[0].set_ylabel("Pa")
        for name in ("corner", "bottom", "left"):
            axes[1].plot(time_axis, series(f"fluid_{name}_density_deviation"), label=f"fluid {name}: rho - rho_ref")
        axes[1].legend(fontsize=7)
        axes[1].set_ylabel("kg/m^3")
        axes[2].plot(time_axis, series("outside"), label="outside now")
        axes[2].plot(time_axis, series("ever_outside"), label="ever outside")
        axes[2].plot(time_axis, series("deleted"), label="deleted")
        axes[2].legend(fontsize=7)
        axes[2].set_xlabel("t (s)")
        figure.tight_layout()
        figure.savefig(out / "near_corner.png", dpi=110)
        plt.close(figure)
    (out / "particles.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (out / "key_moments.json").write_text(json.dumps(key_rows, indent=1), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def track(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    case_path = (REPOSITORY_ROOT / arguments.case).resolve()
    out = LOG_ROOT / "th552_track" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("track_*.npy"):
        stale.unlink()
    case = load_case_v7(case_path)
    if case.numerics.wall_boundary != "adami":
        sys.exit("the tracker replicates the adami walls (pool walls with a dummy velocity) only")
    install_global_ids(np.asarray(case.initial.positions))
    tracker = CornerTracker(case, out, arguments)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(np.ceil(arguments.time / tracker.timestep / cadence)) * cadence
    with LoggedRun(kind="th552_track", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        run.extra["switches"] = switch_environment()
        stopped = None
        started = time.perf_counter()
        try:
            outcome = run_slab(case, arguments.device, arguments.uuid, total_steps, total_steps,
                               lambda *_: None, check_steps=1, on_check=tracker.observe, depth=1,
                               before_destroy=tracker.close)
        except StopRun as reason:
            stopped = str(reason)
            outcome = {"device_uuids": [arguments.uuid.replace("-", "").lower()] if arguments.uuid else []}
        result = tracker.finish()
        run.record["gpu_uuids"] = outcome["device_uuids"]
        summary = {"name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
                   "machine": run.record["machine"],
                   "device_uuid": outcome["device_uuids"][0] if outcome["device_uuids"] else None,
                   "case": str(arguments.case).replace("\\", "/"), "switches": switch_environment(),
                   "stopped": stopped, "timestep": tracker.timestep, "spacing": tracker.box["spacing"],
                   "smoothing_length": tracker.h, "box_lower": tracker.box["lower"].tolist(),
                   "box_upper": tracker.box["upper"].tolist(), "gravity": tracker.gravity.tolist(),
                   "square_over_dx": arguments.square, "band_over_dx": arguments.band,
                   "track_from": arguments.track_from, "wall_clock_seconds": time.perf_counter() - started,
                   **result}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        run.extra["summary"] = {"stopped": stopped, "checks": result["checks"],
                                "first_outside": list(result["first_outside"].items())[:10]}
        print(f"[th552] track {arguments.name} ({run.run_id}): {stopped}; checks {json.dumps(result['checks'])};"
              f" first outside {list(result['first_outside'].items())[:8]}; deleted {list(result['deleted'].items())[:8]};"
              f" {summary['wall_clock_seconds']:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ watch
def watch(arguments) -> int:
    """Item 8: any case (no gravity needed), only the walls: every --entry-check steps the alive fluid particles'
    signed distance to the box (the fluid's initial bounding box widened by one radius); entries.csv as run's
    (first step outside, which planes it is behind, deletion), series.csv every defrag interval (phi_min / dx so
    far, outside now, ever outside, alive fluid, largest speed so far); a run never stops for a lost particle."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall
    from experiment.wall_crossing.hydrostatic import initial_box
    case_path = (REPOSITORY_ROOT / arguments.case).resolve()
    out = LOG_ROOT / "th552_watch" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_path)
    lower, upper, radius, dimension = initial_box(case)
    spacing = 2.0 * radius
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(np.ceil(arguments.time / timestep / cadence)) * cadence
    kinds = np.asarray([material.kind for material in case.materials])
    global_count = int(case.initial.positions.shape[0])
    install_global_ids(np.asarray(case.initial.positions))
    entries, series, readers = {}, [], {}
    state = {"alive": None, "phi_minimum": np.inf, "outside": 0, "fluid": 0, "speed": 0.0}

    def close_readers(_simulators) -> None:
        for reader in readers.values():
            reader.close()
        readers.clear()

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        simulator, slab = simulators[0], slab_cases[0]
        if "watch" not in readers:
            readers["watch"] = PersistentReader(simulator, ["position_voxel_id", "velocity_mass", "material",
                                                            "extension_fields"])
        raw = readers["watch"].read()
        capacity = slab.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + slab.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        material = np.frombuffer(raw["material"], np.uint32)[:capacity][rows]
        extension = np.frombuffer(raw["extension_fields"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
        ids = extension[fluid, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[fluid, 3].astype(np.int64)
        positions = position[fluid, :3].astype(np.float64)
        speeds = np.sqrt((velocity[fluid, :3].astype(np.float64) ** 2).sum(axis=1))
        distance = box_distance_to_wall(positions, lower, upper, dimension)
        state["phi_minimum"] = min(state["phi_minimum"], float(distance.min()))
        state["outside"] = int((distance < 0.0).sum())
        state["fluid"] = int(fluid.sum())
        state["speed"] = max(state["speed"], float(speeds.max()))
        for index in np.flatnonzero(distance < 0.0):
            identifier = int(ids[index])
            if identifier in entries:
                continue
            behind = [f"{name}{sign}" for axis, name in enumerate("xyz"[:dimension]) for sign, test in
                      (("-", positions[index, axis] < lower[axis]), ("+", positions[index, axis] > upper[axis]))
                      if test]
            entries[identifier] = {"id": identifier, "step": step, "time": step * timestep,
                                   "x": positions[index, 0], "y": positions[index, 1], "z": positions[index, 2],
                                   "phi_over_dx": distance[index] / spacing, "behind": "".join(behind),
                                   "speed": float(speeds[index]), "deleted_step": "", "deleted_time": ""}
        now = np.zeros(global_count, dtype=bool)
        now[ids] = True
        if state["alive"] is not None:
            for identifier in np.flatnonzero(state["alive"] & ~now).tolist():
                entry = entries.setdefault(identifier, {"id": identifier, "step": "", "time": "",
                                                        "behind": "not seen outside", "deleted_step": "",
                                                        "deleted_time": ""})
                entry["deleted_step"] = step
                entry["deleted_time"] = step * timestep
        state["alive"] = now

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        series.append({"step": step, "time": step * timestep,
                       "phi_minimum_so_far_over_dx": state["phi_minimum"] / spacing,
                       "outside": state["outside"], "ever_outside": len(entries), "fluid_alive": state["fluid"],
                       "speed_maximum_so_far": state["speed"]})

    with LoggedRun(kind="th552_watch", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        outcome = run_slab(case, arguments.device, arguments.uuid, total_steps, cadence, on_sample,
                           check_steps=arguments.entry_check, on_check=on_check, before_destroy=close_readers)
        run.record["gpu_uuids"] = outcome["device_uuids"]
        with open(out / "series.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(series[0].keys()))
            writer.writeheader()
            writer.writerows(series)
        columns = ["id", "step", "time", "x", "y", "z", "phi_over_dx", "behind", "speed", "deleted_step",
                   "deleted_time"]
        with open(out / "entries.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", restval="")
            writer.writeheader()
            for entry in sorted(entries.values(), key=lambda item: (item["step"] == "", item["step"] or 0,
                                                                    item["id"])):
                writer.writerow(entry)
        summary = {"name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
                   "machine": run.record["machine"], "device_uuid": outcome["device_uuids"][0],
                   "case": str(arguments.case).replace("\\", "/"), "wall_boundary": case.numerics.wall_boundary,
                   "box_lower": lower.tolist(), "box_upper": upper.tolist(), "spacing": spacing,
                   "timestep": timestep, "steps": total_steps, "time": total_steps * timestep,
                   "entry_check_steps": arguments.entry_check,
                   "phi_minimum_over_dx": state["phi_minimum"] / spacing, "ever_outside": len(entries),
                   "fluid_alive_final": state["fluid"], "speed_maximum": state["speed"],
                   "elapsed_seconds": outcome["elapsed_seconds"]}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        print(f"[th552] watch {arguments.name} ({run.run_id}): t = {summary['time']:.2f}; phi_min/dx "
              f"{summary['phi_minimum_over_dx']:.3f}; ever outside {len(entries)}; fluid alive {state['fluid']}; "
              f"{outcome['elapsed_seconds']:.0f} s", flush=True)
    return 0


def entry_table(arguments) -> int:
    """Item 2 and the D variants: the runs of every --group NAME=PREFIX with an entries.csv. entries_all.csv: every
    particle seen outside (run, id, time and place of the first phi < 0, where, deletion); entries.md: per group the
    runs, the particles outside / lost per run, where they went out, the first and median times of going out and of
    deletion, phi_min, the rms speed of 8-10 s and the near-corner deviations (mean over 5-10 s); one line per run."""
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    all_rows, lines = [], []
    lines += ["| 组 | 运行 | 曾在盒外 / 丢失（各运行） | 出盒的位置（全部运行） | 首次出盒 t（各运行最早；中位数） "
              "| 首次丢失 t（中位数） | φ_min/Δx | 8–10 s 均方根速度 | 左下角区 ρ − ρ_ref（5–10 s） "
              "| 左下角区 p − p_ref − 电平（5–10 s） | 底壁区 / 左壁区 p − p_ref − 电平 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in arguments.group:
        group, prefix = entry.split("=", 1)
        runs = []
        for directory in sorted((LOG_ROOT / "hydrostatic").glob(prefix + "*")):
            if directory.is_dir() and not directory.name.endswith("_aborted"):
                run = load_th552_run(directory.name)
                if run is not None:
                    runs.append(run)
        if not runs:
            continue
        where, first_times, loss_times, counts, minima, speeds, corner_density, corner_pressure, walls = \
            {}, [], [], [], [], [], [], [], []
        for run in runs:
            summary, rows = run["summary"], run["series"]
            seen = [item for item in run["entries"] if item.get("time") not in ("", None)]
            for item in seen:       # particles seen outside (deleted ones never seen outside are only counted)
                all_rows.append({"group": group, "name": summary["name"], "run_id": summary["run_id"], **item})
            for item in seen:
                where[item["where"]] = where.get(item["where"], 0) + 1
            if seen:
                first_times.append(min(float(item["time"]) for item in seen))
            if summary.get("first_loss_time") is not None:
                loss_times.append(float(summary["first_loss_time"]))
            lost = int(summary["fluid_particles"] - rows[-1]["fluid_alive"])
            counts.append((len(seen), lost, summary["failed_time"]))
            minima.append(min(row["wall_distance_minimum_over_spacing"] for row in rows))
            times = np.array([row["time"] for row in rows])
            late = (times >= 8.0 - 1e-9)
            if late.any() and not summary["failed"]:
                speeds.append(float(np.mean([rows[index]["speed_root_mean_square"] for index in np.flatnonzero(late)])))
            middle = times >= 5.0 - 1e-9
            if middle.any() and not summary["failed"]:
                corner_density.append(float(np.nanmean([rows[index]["near_corner_density_deviation"]
                                                        for index in np.flatnonzero(middle)])))
                corner_pressure.append(float(np.nanmean([rows[index]["near_corner_pressure_deviation_level_free"]
                                                         for index in np.flatnonzero(middle)])))
                walls.append((float(np.nanmean([rows[index]["near_bottom_pressure_deviation_level_free"]
                                                 for index in np.flatnonzero(middle)])),
                              float(np.nanmean([rows[index]["near_left_pressure_deviation_level_free"]
                                                for index in np.flatnonzero(middle)]))))

        def median_text(values, pattern):
            return pattern.format(float(np.median(values))) if values else "—"
        count_text = "、".join(f"{seen} / {lost}" + (f"（t = {failed:.2f} 失败）" if failed else "")
                              for seen, lost, failed in counts)
        lines.append(
            f"| {group} | {len(runs)} | {count_text} | "
            + ("、".join(f"{name} {number}" for name, number in sorted(where.items(), key=lambda item: -item[1])) or "—")
            + f" | {(min(first_times) if first_times else float('nan')):.3f}；{median_text(first_times, '{:.3f}')} "
            f"| {median_text(loss_times, '{:.2f}')}（{len(loss_times)} 次有丢失） "
            f"| {min(minima):.2f} … {max(minima):.2f} | {median_text(speeds, '{:.3e}')} "
            f"| {median_text(corner_density, '{:+.3f}')} | {median_text(corner_pressure, '{:+.0f}')} "
            f"| {median_text([wall[0] for wall in walls], '{:+.0f}')} / {median_text([wall[1] for wall in walls], '{:+.0f}')} |")
    columns = ["group", "name", "run_id", "id", "step", "time", "x", "y", "z", "phi_over_dx", "left_over_dx",
               "bottom_over_dx", "vx", "vy", "vz", "where", "deleted_step", "deleted_time"]
    with open(out / "entries_all.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(all_rows)
    text = "\n".join(lines) + "\n"
    (out / "entries.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ tables
def load_th552_run(name: str) -> dict | None:
    directory = LOG_ROOT / "hydrostatic" / name
    if not (directory / "summary.json").exists():
        return None
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key != "fastest_region":
                row[key] = float(value) if value not in ("", "nan") else float("nan")
    entries = []
    if (directory / "entries.csv").exists():
        with open(directory / "entries.csv", newline="", encoding="utf-8") as handle:
            entries = list(csv.DictReader(handle))
    return {"summary": summary, "series": rows, "entries": entries, "directory": directory}


WINDOW_KEYS = ("speed_maximum", "speed_maximum_inside", "speed_root_mean_square", "speed_root_mean_square_inside",
               "pressure_error_root_mean_square", "pressure_error_maximum", "pressure_error_root_mean_square_inside",
               "pressure_error_maximum_inside", *[f"pressure_error_root_mean_square_layer_{name}" for name in LAYER_NAMES],
               "near_corner_density_deviation", "near_corner_pressure_deviation_level_free",
               "near_bottom_pressure_deviation_level_free", "near_left_pressure_deviation_level_free")


def steady_quantities(run: dict) -> dict:
    """Per run: T_s (the criterion's time, or None: not steady at the end), the statistics window (the last 30 s
    before T_s, or before the end), the window means of WINDOW_KEYS (and the window maxima of the largest speeds),
    the 8-10 s values (th551's definitions), walls, fastest particle, diagnostics."""
    summary, rows = run["summary"], run["series"]
    times = np.array([row["time"] for row in rows])
    end = float(times[-1])
    failed = bool(summary["failed"])
    # T_s from the series, at every 10 s boundary from 30 s on (the online criterion of runs before the tool's
    # boundary fix was evaluated only where a sample fell exactly on a boundary: 30, 60, 90 s at 250^2)
    steady_time, verdict = None, None
    if summary.get("steady_requested") and not failed:
        boundary = STEADY_WINDOWS * STEADY_WINDOW
        while boundary <= end + 1e-9:
            candidate = steady_verdict(rows, boundary)
            if candidate is not None:
                verdict = candidate
                if candidate["steady"]:
                    steady_time = boundary
                    break
            boundary += STEADY_WINDOW
    out = {"run_id": summary["run_id"], "name": summary["name"], "commit": summary["commit"],
           "machine": summary["machine"], "device_uuid": summary["device_uuid"],
           "switches": ";".join(f"{key}={value}" for key, value in (summary.get("switches") or {}).items()
                                if key in ("V7_ADAMI_WALL_DENSITY", "V7_ADAMI_WALL_DIFFUSION")),
           "failed": failed, "failed_time": summary["failed_time"], "end_time": end,
           "steady": steady_time is not None, "steady_time": steady_time,
           "wall_clock_seconds": summary["wall_clock_seconds"], "steps_per_second": summary["steps_per_second"]}
    window_end = steady_time if steady_time is not None else end
    window = (times > window_end - STEADY_WINDOWS * STEADY_WINDOW + 1e-9) & (times <= window_end + 1e-9)
    out["window_start"] = float(window_end - STEADY_WINDOWS * STEADY_WINDOW)
    out["window_end"] = float(window_end)
    out["window_samples"] = int(window.sum())
    usable = (not failed) and end >= STEADY_WINDOWS * STEADY_WINDOW - 1e-9
    for key in WINDOW_KEYS:
        values = np.array([row.get(key, float("nan")) for row in rows])
        out[f"{key}_window_mean"] = float(np.nanmean(values[window])) if usable and window.any() else None
    for key in ("speed_maximum", "speed_maximum_inside"):
        values = np.array([row[key] for row in rows])
        out[f"{key}_window_max"] = float(np.nanmax(values[window])) if usable and window.any() else None
    out["steady_time_online"] = summary.get("steady_time")
    if verdict:
        out.update({"final_ratio_speed": verdict["ratio_speed"], "final_ratio_pressure": verdict["ratio_pressure"],
                    "final_relative_change_speed": verdict["relative_change_speed"],
                    "final_relative_change_pressure": verdict["relative_change_pressure"]})
    # th551's 8-10 s values (the comparison with th551)
    early = (times >= 8.0 - 1e-9) & (times <= 10.0 + 0.031)
    if early.any() and end >= 10.0 - 1e-6:
        out["speed_maximum_max_8_10"] = float(max(rows[index]["speed_maximum"] for index in np.flatnonzero(early)))
        out["speed_maximum_inside_max_8_10"] = float(max(rows[index]["speed_maximum_inside"]
                                                         for index in np.flatnonzero(early)))
        out["speed_root_mean_square_mean_8_10"] = float(np.mean([rows[index]["speed_root_mean_square"]
                                                                 for index in np.flatnonzero(early)]))
        out["pressure_error_root_mean_square_mean_8_10"] = float(np.mean(
            [rows[index]["pressure_error_root_mean_square"] for index in np.flatnonzero(early)]))
    # walls
    out["wall_distance_minimum_over_spacing"] = float(min(row["wall_distance_minimum_over_spacing"] for row in rows))
    out["ever_outside"] = int(rows[-1]["ever_outside"])
    out["outside_final"] = int(rows[-1]["outside"])
    out["fluid_lost"] = int(summary["fluid_particles"] - rows[-1]["fluid_alive"])
    out["first_loss_time"] = summary.get("first_loss_time")
    entries = [entry for entry in run["entries"] if entry.get("time") not in ("", None)]
    out["first_outside_time"] = min((float(entry["time"]) for entry in entries), default=None)
    out["entries_corner"] = sum(1 for entry in entries if entry["where"] == "corner")
    out["entries_other"] = sum(1 for entry in entries if entry["where"] != "corner")
    # fastest particle in the window
    if usable and window.any():
        regions = {}
        for index in np.flatnonzero(window):
            regions[rows[index]["fastest_region"]] = regions.get(rows[index]["fastest_region"], 0) + 1
        lower_corner = "corner " + "".join(f"{axis}{'-' if component < 0 else '+'}" for axis, component in
                                           zip("xyz", summary["gravity_unit"][:summary["dimension"]]))
        out["fastest_in_lower_corner_fraction"] = regions.get(lower_corner, 0) / int(window.sum())
        out["fastest_regions_window"] = ";".join(f"{name}:{count}" for name, count in
                                                 sorted(regions.items(), key=lambda item: -item[1]))
    final = rows[-1]
    out["diagnostic_pressure_level_final"] = final["diagnostic_pressure_level"]
    out["diagnostic_density_mean_final"] = final["diagnostic_density_mean"]
    out["diagnostic_volume_deviation_final"] = final["diagnostic_volume_deviation"]
    return out


STEADY_SUMMARY_KEYS = ("steady_time", "end_time", *[f"{key}_window_mean" for key in WINDOW_KEYS],
                       "speed_maximum_window_max", "speed_maximum_inside_window_max",
                       "speed_maximum_max_8_10", "speed_maximum_inside_max_8_10", "speed_root_mean_square_mean_8_10",
                       "pressure_error_root_mean_square_mean_8_10", "wall_distance_minimum_over_spacing",
                       "ever_outside", "fluid_lost", "first_outside_time", "first_loss_time",
                       "fastest_in_lower_corner_fraction", "wall_clock_seconds", "steps_per_second",
                       "diagnostic_pressure_level_final", "diagnostic_volume_deviation_final")


def steady_tables(arguments) -> int:
    """In --out: runs.csv (one row per run of every --group NAME=PREFIX), summary.csv (per group: the runs, the
    failures, the steady ones, and median / quartiles / minimum / maximum of STEADY_SUMMARY_KEYS over the runs that
    did not fail), constants.json (the case constants and scales of each group's first run, the ratios of every
    group's medians to the first group's)."""
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    from experiment.wall_crossing.th551_hydrostatic import gpu_names
    names = gpu_names()
    groups = {}
    for entry in arguments.group:
        group, prefix = entry.split("=", 1)
        runs = []
        for directory in sorted((LOG_ROOT / "hydrostatic").glob(prefix + "*")):
            if directory.is_dir() and not directory.name.endswith("_aborted"):
                run = load_th552_run(directory.name)
                if run is not None:
                    runs.append(run)
        groups[group] = runs
    rows = []
    for group, runs in groups.items():
        for run in runs:
            quantities = steady_quantities(run)
            rows.append({"set": arguments.set, "group": group, **quantities,
                         "gpu": names.get(str(quantities["device_uuid"]), "")})
    if not rows:
        print("[th552] no run found")
        return 1
    keys = []
    for row in rows:
        keys += [key for key in row if key not in keys]
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary_rows = []
    for group in groups:
        chosen = [row for row in rows if row["group"] == group]
        good = [row for row in chosen if not row["failed"]]
        line = {"set": arguments.set, "group": group, "runs": len(chosen), "failed": len(chosen) - len(good),
                "failed_times": ";".join(f"{row['failed_time']:.2f}" for row in chosen if row["failed"]),
                "steady_runs": sum(1 for row in good if row["steady"]),
                "not_steady_runs": sum(1 for row in good if not row["steady"]),
                "runs_with_particles_outside": sum(1 for row in chosen if row["ever_outside"] > 0),
                "runs_with_particles_lost": sum(1 for row in chosen if row["fluid_lost"] > 0),
                "commits": ";".join(sorted({row["commit"] for row in chosen})),
                "machines": ";".join(sorted({row["machine"] for row in chosen})),
                "gpus": ";".join(sorted({row["gpu"] or str(row["device_uuid"]) for row in chosen})),
                "switches": ";".join(sorted({row["switches"] for row in chosen}))}
        for key in STEADY_SUMMARY_KEYS:
            values = np.array([row[key] for row in good if row.get(key) is not None], dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            line[f"{key}_median"] = float(np.median(values))
            line[f"{key}_q1"] = float(np.percentile(values, 25))
            line[f"{key}_q3"] = float(np.percentile(values, 75))
            line[f"{key}_minimum"] = float(values.min())
            line[f"{key}_maximum"] = float(values.max())
        summary_rows.append(line)
    keys = []
    for line in summary_rows:
        keys += [key for key in line if key not in keys]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)
    ratios = {}
    first = summary_rows[0]
    for line in summary_rows[1:]:
        ratios[line["group"] + "/" + first["group"]] = {
            key: line[f"{key}_window_mean_median"] / first[f"{key}_window_mean_median"]
            for key in ("speed_maximum", "speed_maximum_inside", "speed_root_mean_square",
                        "speed_root_mean_square_inside", "pressure_error_root_mean_square",
                        "pressure_error_root_mean_square_inside")
            if f"{key}_window_mean_median" in line and f"{key}_window_mean_median" in first
            and first[f"{key}_window_mean_median"]}
    constants = {}
    for group, runs in groups.items():
        if not runs:
            continue
        summary = runs[0]["summary"]
        gravity = float(np.linalg.norm(summary["gravity"]))
        constants[group] = {key: summary.get(key) for key in (
            "case", "wall_boundary", "switches", "initial", "volume_constraint", "use_pst", "dimension", "gravity",
            "gravity_unit", "box_lower", "box_upper", "side", "extent_along_gravity", "spacing", "smoothing_length",
            "rest_density", "speed_of_sound", "power", "viscosity", "cfl", "delta_coefficient",
            "volume_constraint_settings", "timestep", "defrag_cadence", "sample_steps", "sample_time",
            "entry_check_steps", "fluid_particles", "particles", "time_requested")}
        constants[group]["scales"] = {
            "sqrt_g_side": float(np.sqrt(gravity * summary["side"])),
            "rho0_g_side": summary["rest_density"] * gravity * summary["side"],
            "sqrt_g_extent": float(np.sqrt(gravity * summary["extent_along_gravity"])),
            "rho0_g_extent": summary["rest_density"] * gravity * summary["extent_along_gravity"]}
    (out / "constants.json").write_text(json.dumps({"constants": constants, "median_ratio": ratios,
                                                    "steady_criterion": {
                                                        "window": STEADY_WINDOW, "windows": STEADY_WINDOWS,
                                                        "ratio_speed": STEADY_RATIO_SPEED,
                                                        "ratio_pressure": STEADY_RATIO_PRESSURE,
                                                        "relative_change_speed": STEADY_SLOPE_SPEED,
                                                        "relative_change_pressure": STEADY_SLOPE_PRESSURE}},
                                                   indent=1) + "\n", encoding="utf-8", newline="\n")
    for line in summary_rows:
        print(f"{line['group']}: {line['runs']} runs, {line['failed']} failed, {line['steady_runs']} steady; median "
              f"T_s {line.get('steady_time_median', float('nan'))}; window max |v| inside "
              f"{line.get('speed_maximum_inside_window_mean_median', float('nan')):.4e}, rms "
              f"{line.get('speed_root_mean_square_window_mean_median', float('nan')):.4e}, p rms "
              f"{line.get('pressure_error_root_mean_square_window_mean_median', float('nan')):.3f}", flush=True)
    print("median ratios:", json.dumps(ratios), flush=True)
    return 0


MARKDOWN_ROWS = (
    # (key in summary.csv without _median, label, format, scale name or None)
    ("steady_time", "定常时刻 T_s (s)", "{:.0f}", None),
    ("speed_maximum_inside_window_mean", "盒内最大速度（窗口内各采样的平均）(m/s)", "{:.3e}", "sqrt_g_side"),
    ("speed_maximum_inside_window_max", "盒内最大速度（窗口内的最大）(m/s)", "{:.3e}", "sqrt_g_side"),
    ("speed_maximum_window_mean", "最大速度，全体（窗口平均）(m/s)", "{:.3e}", "sqrt_g_side"),
    ("speed_root_mean_square_window_mean", "均方根速度，全体 (m/s)", "{:.3e}", "sqrt_g_side"),
    ("speed_root_mean_square_inside_window_mean", "均方根速度，盒内 (m/s)", "{:.3e}", "sqrt_g_side"),
    ("pressure_error_root_mean_square_window_mean", "去电平压力误差均方根，全体 (Pa)", "{:.3g}", "rho0_g_side"),
    ("pressure_error_root_mean_square_inside_window_mean", "去电平压力误差均方根，盒内 (Pa)", "{:.3g}", "rho0_g_side"),
    ("pressure_error_maximum_inside_window_mean", "去电平压力误差最大绝对值，盒内 (Pa)", "{:.3g}", "rho0_g_side"),
    *[(f"pressure_error_root_mean_square_layer_{name}_window_mean", f"压力误差均方根，离壁 {label} (Pa)", "{:.3g}", None)
      for name, label in zip(LAYER_NAMES, ("[0,1)Δx", "[1,2)Δx", "[2,3)Δx", "[3,5)Δx", "≥5Δx"))],
    ("speed_maximum_max_8_10", "（对照 th551）8–10 s 最大速度的最大 (m/s)", "{:.3e}", None),
    ("speed_root_mean_square_mean_8_10", "（对照 th551）8–10 s 均方根速度平均 (m/s)", "{:.3e}", None),
    ("pressure_error_root_mean_square_mean_8_10", "（对照 th551）8–10 s 压力误差均方根 (Pa)", "{:.3g}", None),
    ("wall_distance_minimum_over_spacing", "整次运行的 φ_min/Δx", "{:.3f}", None),
    ("ever_outside", "曾在盒外的粒子", "{:.0f}", None),
    ("fluid_lost", "丢失的粒子", "{:.0f}", None),
    ("fastest_in_lower_corner_fraction", "窗口内最快粒子在重力指向之角的比例", "{:.2f}", None),
    ("diagnostic_pressure_level_final", "（诊断）末态压力电平 (Pa)", "{:.0f}", None),
    ("diagnostic_volume_deviation_final", "（诊断）末态体积偏差", "{:.2e}", None))


def steady_markdown(arguments) -> int:
    """tables.md of a steady-tables directory: per group the runs, failures, steady runs, and for every
    MARKDOWN_ROWS quantity the median (quartiles; minimum … maximum), with the scaled median (by sqrt(g H_s) or
    rho0 g H_s, H_s = the box side) where given; the ratio of every group's medians to the first group's."""
    directory = (REPOSITORY_ROOT / arguments.dir).resolve()
    with open(directory / "summary.csv", newline="", encoding="utf-8") as handle:
        lines = list(csv.DictReader(handle))
    constants = json.loads((directory / "constants.json").read_text(encoding="utf-8"))
    groups = [line["group"] for line in lines]

    def cell(line, key, pattern, scale_name):
        median = line.get(f"{key}_median", "")
        if median in ("", None):
            return "—"
        text = pattern.format(float(median))
        if int(line["runs"]) - int(line["failed"]) > 1:
            text += (f"（{pattern.format(float(line[key + '_q1']))} – {pattern.format(float(line[key + '_q3']))}；"
                     f"{pattern.format(float(line[key + '_minimum']))} … {pattern.format(float(line[key + '_maximum']))}）")
        if scale_name:
            scales = constants["constants"][line["group"]]["scales"]
            if scale_name == "sqrt_g_side":
                text += (f" = {float(median) / scales['sqrt_g_side']:.2e} √(gH_s)"
                         f" = {float(median) / scales['sqrt_g_extent']:.2e} √(gH_g)")
            else:
                text += (f" = {float(median) / scales['rho0_g_side']:.2e} ρ0gH_s"
                         f" = {float(median) / scales['rho0_g_extent']:.2e} ρ0gH_g")
        return text
    first = constants["constants"][groups[0]]
    out = ["**常数与尺度**", "", "| 量 | 值 |", "|---|---|",
           f"| 壁面平面 | {first['box_lower'][:first['dimension']]} 到 {first['box_upper'][:first['dimension']]} m |",
           f"| 边长 H_s | {first['side']:.6g} m |",
           f"| 沿重力方向的伸展 H_g = Σ_k \\|ĝ_k\\| (upper − lower)_k | {first['extent_along_gravity']:.6g} m |",
           f"| √(g H_s) / √(g H_g) | {first['scales']['sqrt_g_side']:.6g} / {first['scales']['sqrt_g_extent']:.6g} m/s |",
           f"| ρ0 g H_s / ρ0 g H_g | {first['scales']['rho0_g_side']:.6g} / {first['scales']['rho0_g_extent']:.6g} Pa |",
           f"| Δx、h、Δt、采样间隔 | {first['spacing']:.4g} m、{first['smoothing_length']:.4g} m、"
           f"{first['timestep']:.3g} s、{first['sample_time']:.4g} s |",
           f"| 流体粒子 | {first['fluid_particles']} |", "",
           f"| 量（统计窗口 = T_s 前 30 s；中位数（四分位；最小 … 最大）） | " + " | ".join(groups) + " |",
           "|---|" + "---|" * len(groups)]
    out.append("| 运行 / 失败（时刻） / 定常 / 未定常 | " + " | ".join(
        f"{line['runs']} / {line['failed']}" + (f"（t = {line['failed_times'].replace(';', '、')}）"
                                               if line['failed_times'] else "")
        + f" / {line['steady_runs']} / {line['not_steady_runs']}" for line in lines) + " |")
    for key, label, pattern, scale_name in MARKDOWN_ROWS:
        out.append(f"| {label} | " + " | ".join(cell(line, key, pattern, scale_name) for line in lines) + " |")
    out.append("| 有粒子在盒外 / 有丢失的运行 | " + " | ".join(
        f"{line['runs_with_particles_outside']} / {line['runs_with_particles_lost']}" for line in lines) + " |")
    out.append("| 提交 | " + " | ".join(line["commits"].replace(";", "、") for line in lines) + " |")
    out += ["", "失败的运行不进上面任何一行的中位数（包括 8–10 s、φ_min、出盒与丢失数），只计在第一行和"
                "“有粒子在盒外 / 有丢失的运行”里；它们的值在 runs.csv。未定常的运行（到 t = 200 仍不满足判据）取最后 30 s。"]
    ratio_lines = ["", "组间中位数之比（对第一组 " + groups[0] + "）：", "",
                   "| 量 | " + " | ".join(groups[1:]) + " |", "|---|" + "---|" * (len(groups) - 1)]
    names = {"speed_maximum": "最大速度（全体）", "speed_maximum_inside": "盒内最大速度",
             "speed_root_mean_square": "均方根速度（全体）", "speed_root_mean_square_inside": "均方根速度（盒内）",
             "pressure_error_root_mean_square": "压力误差均方根（全体）",
             "pressure_error_root_mean_square_inside": "压力误差均方根（盒内）"}
    for key, label in names.items():
        values = [constants["median_ratio"].get(f"{group}/{groups[0]}", {}).get(key) for group in groups[1:]]
        ratio_lines.append(f"| {label} | " + " | ".join(f"{value:.3g}" if value is not None else "—"
                                                        for value in values) + " |")
    text = "\n".join(out + ratio_lines) + "\n"
    (directory / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def steady_resolution(arguments) -> int:
    """resolution.md: per group (--groups, in order) and resolution (--set LABEL=DIRECTORY, coarse to fine) the
    medians of the window quantities and the apparent order log2(e_coarse / e_fine) between neighbouring
    resolutions (where both medians exist)."""
    import math
    sets = [(entry.split("=", 1)[0], (REPOSITORY_ROOT / entry.split("=", 1)[1]).resolve()) for entry in arguments.set]
    summaries = {}
    for label, directory in sets:
        with open(directory / "summary.csv", newline="", encoding="utf-8") as handle:
            summaries[label] = {line["group"]: line for line in csv.DictReader(handle)}
    keys = (("speed_maximum_inside_window_mean", "盒内最大速度 (m/s)", "{:.3e}"),
            ("speed_root_mean_square_inside_window_mean", "均方根速度，盒内 (m/s)", "{:.3e}"),
            ("pressure_error_root_mean_square_inside_window_mean", "去电平压力误差均方根，盒内 (Pa)", "{:.3g}"),
            ("steady_time", "T_s (s)", "{:.0f}"))
    out = ["| 组 | 分辨率 | 运行 / 失败 / 定常 | " + " | ".join(label for _, label, _ in keys) + " |",
           "|---|---|---|" + "---|" * len(keys)]
    orders = ["", "表观阶 log₂(e_粗 / e_细)（中位数）：", "",
              "| 组 | 量 | " + " | ".join(f"{a} → {b}" for (a, _), (b, _) in zip(sets[:-1], sets[1:])) + " |",
              "|---|---|" + "---|" * (len(sets) - 1)]
    for group in arguments.groups:
        for label, _ in sets:
            line = summaries[label].get(group)
            if line is None:
                continue
            cells = [pattern.format(float(line[f"{key}_median"])) if line.get(f"{key}_median") not in ("", None)
                     else "—" for key, _, pattern in keys]
            out.append(f"| {group} | {label} | {line['runs']} / {line['failed']} / {line['steady_runs']} | "
                       + " | ".join(cells) + " |")
        for key, name, _ in keys[:3]:
            values = []
            for label, _ in sets:
                line = summaries[label].get(group)
                value = line.get(f"{key}_median") if line else None
                values.append(float(value) if value not in ("", None) else None)
            orders.append(f"| {group} | {name} | " + " | ".join(
                f"{math.log2(a / b):.2f}" if a and b else "—" for a, b in zip(values[:-1], values[1:])) + " |")
    text = "\n".join(out + orders) + "\n"
    target = (REPOSITORY_ROOT / arguments.out).resolve()
    target.mkdir(parents=True, exist_ok=True)
    (target / "resolution.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def run_options(command) -> None:
        command.add_argument("--device", type=int, default=1)
        command.add_argument("--uuid", default=None)
        command.add_argument("--time", type=float, default=10.0)
        command.add_argument("--sample-time", type=float, default=0.05)
        command.add_argument("--entry-check", type=int, default=0)
        command.add_argument("--initial", choices=("case", "tait"), default="case")
        command.add_argument("--steady", action="store_true")
    command = commands.add_parser("run")
    command.add_argument("--case", required=True)
    command.add_argument("--name", required=True)
    run_options(command)
    command = commands.add_parser("queue")
    command.add_argument("--entry", action="append", required=True)
    command.add_argument("--env", action="append")
    run_options(command)
    command = commands.add_parser("track")
    command.add_argument("--case", required=True)
    command.add_argument("--name", required=True)
    command.add_argument("--device", type=int, default=1)
    command.add_argument("--uuid", default=None)
    command.add_argument("--time", type=float, default=4.0, help="upper limit of the tracked run")
    command.add_argument("--track-from", type=float, default=0.0)
    command.add_argument("--square", type=float, default=12.0, help="corner square side / dx")
    command.add_argument("--band", type=float, default=3.0, help="candidates: phi below this / dx")
    command.add_argument("--diagnostic-every", type=int, default=10)
    command.add_argument("--stop-after-deleted", type=int, default=5)
    command.add_argument("--chunk-steps", type=int, default=2000)
    command = commands.add_parser("watch")
    command.add_argument("--case", required=True)
    command.add_argument("--name", required=True)
    command.add_argument("--device", type=int, default=1)
    command.add_argument("--uuid", default=None)
    command.add_argument("--time", type=float, required=True)
    command.add_argument("--entry-check", type=int, default=20)
    command = commands.add_parser("entry-table")
    command.add_argument("--group", action="append", required=True)
    command.add_argument("--out", required=True)
    command = commands.add_parser("steady-tables")
    command.add_argument("--set", required=True)
    command.add_argument("--group", action="append", required=True)
    command.add_argument("--out", required=True)
    command = commands.add_parser("steady-markdown")
    command.add_argument("--dir", required=True)
    command = commands.add_parser("steady-resolution")
    command.add_argument("--set", action="append", required=True)
    command.add_argument("--groups", nargs="+", required=True)
    command.add_argument("--out", required=True)
    command = commands.add_parser("track-report")
    command.add_argument("--name", required=True)
    command.add_argument("--count", type=int, default=5)
    command.add_argument("--every", type=int, default=10)
    command.add_argument("--out", default=None)
    arguments = parser.parse_args()
    if arguments.command == "watch":
        return watch(arguments)
    if arguments.command == "entry-table":
        return entry_table(arguments)
    if arguments.command == "steady-tables":
        return steady_tables(arguments)
    if arguments.command == "steady-markdown":
        return steady_markdown(arguments)
    if arguments.command == "steady-resolution":
        return steady_resolution(arguments)
    if arguments.command == "track-report":
        return track_report(arguments)
    if arguments.command == "run":
        return run_case(arguments)
    if arguments.command == "queue":
        return queue(arguments)
    if arguments.command == "track":
        return track(arguments)
    return 1


if __name__ == "__main__":
    sys.exit(main())
