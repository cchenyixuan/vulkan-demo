"""
th554_hydrostatic.py - the hydrostatic box, final data for thesis 5.5.1 (claude/hydrostatic_th554_report_20261206.md):
crossing without the volume constraint against the default adami (walls store rho0), 2-D, gravity 30 degrees off -y,
fixed duration, a statistics window at the end. Tools only: the solver is not changed by this file; the run path is
th552_hydrostatic.run_slab (the production K = 1 chain with the orchestrator's drained check hook).

    # one run (fixed duration, window (90, 100] s by default)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th554_hydrostatic run --case CASE --name th554_... \
        --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --time 100 --window-start 90
    # several runs one after the other on one card (an entry with a summary.json is skipped)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th554_hydrostatic queue --device 0 --uuid ... --entry NAME=CASE ...
    # the thesis data: runs.csv, summary.md, constants.json, series/, final/ (the median run of each group), check.png
    # (with two --group the second's medians are also given as a ratio to the first's)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th554_hydrostatic tables --group crossing=GLOB \
        --extra crossing_500=GLOB --out DIR

Per sample (every --sample-time, rounded to the defrag cadence), over the alive fluid particles; "inside" = phi >= 0
(phi = the distance to the nearest box face, negative outside):
  reference   the exact Tait hydrostatic state p_ref(s) = B ((rho_ref / rho0)^gamma - 1),
              rho_ref(s) = rho0 (1 + (gamma - 1) g (s - s0) / c0^2)^(1 / (gamma - 1)), s = x . g_hat; s0 such that
              sum_i m_i / rho_ref(s_i) = V, with V = sum_i m_i / rho_i, the fluid's volume at that sample ("own volume").
              The th552 / th553 reference (V = sum_i m_i / rho0) is kept as a diagnostic column (*_initial_volume).
  error       e_i = p_i - p_ref(s_i); over the inside particles the level L = mean(e_i) is taken off: e'_i = e_i - L;
              rms = sqrt(mean e'^2), maximum = max |e'|, and the rms per layer of phi / dx in [0,1), [1,2), [2,3), [3,5),
              [5, inf).
  speeds      the largest |v| and the rms of |v| over the inside particles (and over all, as diagnostics).
  fastest     where the fastest inside particle is: corner (within h of both the left and the bottom face, the corner
              gravity points into), bottom (within h of the bottom face only), left (the left face only), other wall
              (within h of the right or the top face), interior (farther than h from every face).
  diagnostics the level against the initial-volume reference over all fluid particles (th552's "level"), the volume
              deviation sum m / rho / (sum m / rho0) - 1.
In the window (window start, end]: every sample's values are averaged (and the largest inside speed kept); per particle
(by its global id) the time mean of |v| over the window's samples; the displacement of every particle inside at both
the window's first sample (t = window start) and its last (the end) in units of dx (rms and maximum).
Every --entry-check steps (drained): every fluid particle's first step outside the box (phi < 0) with th552 1.2's
classification ("corner" = within h of both lower faces, else the face(s) it is behind) and the step it left the grid.

Output (LOG_ROOT = logs/wall_crossing): LOG_ROOT/hydrostatic/<name>/ series.csv, summary.json, final.npz, entries.csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pathlib
import shutil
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
                                                       tait_reference)
from experiment.wall_crossing.th552_hydrostatic import (PersistentReader, box_setup, run_slab,         # noqa: E402
                                                        switch_environment)

REGIONS = ("corner", "bottom", "left", "other_wall", "interior")
SERIES_COLUMNS_FOR_THESIS = ("time", "speed_root_mean_square_inside", "speed_maximum_inside",
                             "pressure_error_root_mean_square", "outside")


def regions_of(positions: np.ndarray, box: dict) -> np.ndarray:
    """corner / bottom / left / other_wall / interior with the band h (2-D: x and y faces)."""
    h = box["smoothing_length"]
    lower, upper = box["lower"], box["upper"]
    left = positions[:, 0] - lower[0] < h
    bottom = positions[:, 1] - lower[1] < h
    other = (upper[0] - positions[:, 0] < h) | (upper[1] - positions[:, 1] < h)
    out = np.full(positions.shape[0], "interior", dtype=object)
    out[other] = "other_wall"
    out[left & ~bottom] = "left"
    out[bottom & ~left] = "bottom"
    out[left & bottom] = "corner"
    return out


def entry_where(position: np.ndarray, box: dict, dimension: int) -> str:
    """th552 1.2: 'corner' when within h of both lower faces, else the face(s) the particle is behind."""
    h, lower, upper = box["smoothing_length"], box["lower"], box["upper"]
    if position[0] - lower[0] < h and position[1] - lower[1] < h:
        return "corner"
    behind = [name for axis, name in ((0, "left"), (1, "bottom")) if position[axis] < lower[axis]]
    behind += [name for axis, name in ((0, "right"), (1, "top")) if position[axis] > upper[axis]]
    if dimension == 3:
        behind += [name for name, test in (("back", position[2] < lower[2]), ("front", position[2] > upper[2])) if test]
    return "+".join(behind) or "other"


# ------------------------------------------------------------------------------------------------ the run
def run_case(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall

    started = time.perf_counter()
    out = LOG_ROOT / "hydrostatic" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7((REPOSITORY_ROOT / arguments.case).resolve())
    if case.numerics.volume_constraint.enabled:
        os.environ["SPH_VOLUME_CONSTRAINT_LOG"] = str(out / "volume_constraint.jsonl")
    box = box_setup(case)
    lower, upper, dimension, spacing = box["lower"], box["upper"], box["dimension"], box["spacing"]
    unit, rest_density, timestep, cadence = box["unit"], box["rest_density"], box["timestep"], box["cadence"]
    gravity_norm, speed_of_sound, power = box["gravity_norm"], box["speed_of_sound"], box["power"]
    total_steps = int(np.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    window_start_step = int(round(arguments.window_start / timestep / sample_steps)) * sample_steps
    kinds = np.asarray([material.kind for material in case.materials])
    initial_fluid = kinds[case.initial.material_group] == KIND_FLUID
    expected_alive = int(case.initial.positions.shape[0])
    expected_fluid = int(initial_fluid.sum())
    install_global_ids(np.asarray(case.initial.positions))
    edges = (upper - lower)[:dimension]

    with LoggedRun(kind="th554_hydrostatic", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        run.extra["switches"] = switch_environment()
        series, latest, entries, readers = [], {}, {}, {}
        ever_outside = set()
        losses = {}
        alive_ids = {"set": None}
        speed_sum = np.zeros(expected_alive)
        speed_count = np.zeros(expected_alive, dtype=np.int64)
        # --save-acceleration: the force kernel's output (a_pressure + a_viscosity + g, force.comp) per particle, the
        # window's sum and the final sample's value, by global id
        acceleration_sum = np.zeros((expected_alive, 3))
        acceleration_latest = {}

        def read_acceleration(simulator, slab) -> tuple:
            raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "material", "extension_fields",
                                                    "acceleration"])
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            position = np.frombuffer(raw["position_voxel_id"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            velocity = np.frombuffer(raw["velocity_mass"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            material = np.frombuffer(raw["material"], np.uint32)[:capacity][rows]
            extension = np.frombuffer(raw["extension_fields"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            acceleration = np.frombuffer(raw["acceleration"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
            fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
            ids = extension[fluid, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[fluid, 3].astype(np.int64)
            return ids, acceleration[fluid, :3].astype(np.float64)
        window = {"start_positions": None, "samples": 0, "speed_maximum_inside_max": 0.0}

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
                entries[identifier] = {"id": identifier, "step": step, "time": step * timestep,
                                       "x": positions[index, 0], "y": positions[index, 1],
                                       "phi_over_dx": distance[index] / spacing,
                                       "vx": float(velocity[fluid][index, 0]), "vy": float(velocity[fluid][index, 1]),
                                       "where": entry_where(positions[index], box, dimension),
                                       "deleted_step": "", "deleted_time": ""}
            now = np.zeros(expected_alive, dtype=bool)
            now[ids] = True
            if alive_ids["set"] is not None:
                for identifier in np.flatnonzero(alive_ids["set"] & ~now).tolist():
                    entry = entries.get(identifier)
                    if entry is None:
                        entries[identifier] = entry = {"id": identifier, "step": "", "time": "",
                                                       "where": "not seen outside", "deleted_step": "",
                                                       "deleted_time": ""}
                    entry["deleted_step"] = step
                    entry["deleted_time"] = step * timestep
            alive_ids["set"] = now

        def on_sample(step: int, simulators: list, slab_cases: list) -> None:
            state = read_fluid_state_with_ids(simulators[0], slab_cases[0])
            positions, velocities, masses = state["positions"], state["velocities"], state["masses"]
            densities, pressures, ids = state["densities"], state["pressures"], state["ids"]
            speed = np.sqrt((velocities ** 2).sum(axis=1))
            distance = box_distance_to_wall(positions, lower, upper, dimension)
            inside = distance >= 0.0
            ever_outside.update(int(identifier) for identifier in ids[~inside])
            if state["fluid_alive"] < expected_fluid and "first_loss_time" not in losses:
                losses["first_loss_time"] = step * timestep
            coordinate = positions @ unit
            volume_own = float((masses / densities).sum())
            volume_rest = float(masses.sum() / rest_density)
            reference, reference_density, level_coordinate = tait_reference(
                coordinate, masses, rest_density, gravity_norm, speed_of_sound, power, volume_own)
            reference_initial, _, _ = tait_reference(coordinate, masses, rest_density, gravity_norm, speed_of_sound,
                                                     power, volume_rest)
            error = pressures[inside] - reference[inside]
            level_inside = float(error.mean())
            free = error - level_inside
            error_initial = pressures[inside] - reference_initial[inside]
            free_initial = error_initial - error_initial.mean()
            layer = distance[inside] / spacing
            regions = regions_of(positions[inside], box)
            fastest = int(np.argmax(speed[inside]))
            row = {"step": step, "time": step * timestep,
                   "speed_root_mean_square_inside": float(np.sqrt((speed[inside] ** 2).mean())),
                   "speed_maximum_inside": float(speed[inside].max()),
                   "pressure_error_root_mean_square": float(np.sqrt((free ** 2).mean())),
                   "pressure_error_maximum": float(np.abs(free).max())}
            for (first_edge, last_edge), name in zip(zip(LAYER_EDGES[:-1], LAYER_EDGES[1:]), LAYER_NAMES):
                mask = (layer >= first_edge) & (layer < last_edge)
                row[f"pressure_error_root_mean_square_layer_{name}"] = (float(np.sqrt((free[mask] ** 2).mean()))
                                                                        if mask.any() else float("nan"))
            row.update({
                "outside": int((~inside).sum()), "ever_outside": len(ever_outside),
                "fluid_alive": state["fluid_alive"], "alive": state["alive"],
                "fastest_region": regions[fastest],
                "fastest_wall_distance_over_spacing": float(layer[fastest]),
                "wall_distance_minimum_over_spacing": float(distance.min() / spacing),
                "level_inside": level_inside,
                "diagnostic_speed_maximum": float(speed.max()),
                "diagnostic_speed_root_mean_square": float(np.sqrt((speed ** 2).mean())),
                "diagnostic_pressure_error_root_mean_square_initial_volume": float(np.sqrt((free_initial ** 2).mean())),
                "diagnostic_pressure_error_maximum_initial_volume": float(np.abs(free_initial).max()),
                "diagnostic_pressure_level": float((pressures - reference_initial).mean()),
                "diagnostic_volume_deviation": volume_own / volume_rest - 1.0,
                "diagnostic_reference_level_coordinate": level_coordinate})
            series.append(row)
            if window_start_step <= step:
                if window["start_positions"] is None:
                    window["start_positions"] = {"ids": ids.copy(), "positions": positions.copy(),
                                                 "inside": inside.copy(), "step": step}
                else:
                    np.add.at(speed_sum, ids, speed)
                    np.add.at(speed_count, ids, 1)
                    window["samples"] += 1
                    window["speed_maximum_inside_max"] = max(window["speed_maximum_inside_max"],
                                                             row["speed_maximum_inside"])
                    if arguments.save_acceleration:
                        acceleration_ids, acceleration = read_acceleration(simulators[0], slab_cases[0])
                        np.add.at(acceleration_sum, acceleration_ids, acceleration)
                        acceleration_latest["ids"], acceleration_latest["values"] = acceleration_ids, acceleration
            latest["state"] = state
            latest["arrays"] = {"pressure_reference": reference, "pressure_reference_initial_volume": reference_initial,
                                "wall_distance": distance, "inside": inside}
            if state["fluid_alive"] < LOSS_LIMIT * expected_fluid or not np.isfinite(speed).all():
                raise RuntimeError(f"step {step}: alive {state['alive']} of {expected_alive} (fluid "
                                   f"{state['fluid_alive']} of {expected_fluid})"
                                   + ("" if np.isfinite(speed).all() else "; non-finite velocity"))

        def close_readers(_simulators) -> None:
            for reader in readers.values():
                reader.close()
            readers.clear()

        failure = None
        try:
            outcome = run_slab(case, arguments.device, arguments.uuid, total_steps, sample_steps, on_sample,
                               check_steps=arguments.entry_check, on_check=on_check if arguments.entry_check else None,
                               before_destroy=close_readers, application_name="wall_crossing_th554")
        except RuntimeError as error:
            if "state" not in latest:
                raise
            failure = str(error)
            outcome = {"device_uuids": [arguments.uuid.replace("-", "").lower()] if arguments.uuid else [],
                       "elapsed_seconds": float("nan")}
        run.record["gpu_uuids"] = outcome["device_uuids"]
        state, arrays = latest["state"], latest["arrays"]
        reached = series[-1]["step"]
        with open(out / "series.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(series[0].keys()))
            writer.writeheader()
            writer.writerows(series)
        columns = ["id", "step", "time", "x", "y", "phi_over_dx", "vx", "vy", "where", "deleted_step", "deleted_time"]
        with open(out / "entries.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", restval="")
            writer.writeheader()
            for entry in sorted(entries.values(), key=lambda item: (item["step"] == "", item["step"] or 0, item["id"])):
                writer.writerow(entry)
        # the window: sample means, per-particle mean speed, displacement between the window's first and last sample
        # the window's samples: after its first sample (t = window start), up to the end
        in_window = np.array([row["step"] for row in series]) > window_start_step
        window_values = {}
        complete = (not failure) and window["start_positions"] is not None and in_window.any()
        for key in series[0]:
            if key in ("step", "time", "fastest_region"):
                continue
            values = np.array([row[key] for row in series], dtype=np.float64)[in_window]
            window_values[f"{key}_window_mean"] = float(np.nanmean(values)) if complete else float("nan")
        window_values["speed_maximum_inside_window_max"] = (window["speed_maximum_inside_max"] if complete
                                                             else float("nan"))
        regions_window = [row["fastest_region"] for row, flag in zip(series, in_window) if flag]
        for name in REGIONS:
            window_values[f"fastest_region_fraction_{name}"] = (regions_window.count(name) / len(regions_window)
                                                                 if complete else float("nan"))
        mean_speed = np.where(speed_count > 0, speed_sum / np.maximum(speed_count, 1), np.nan)
        ids_final = state["ids"]
        displacement = {"rms": float("nan"), "maximum": float("nan"), "particles": 0}
        if complete:
            start = window["start_positions"]
            common, index_start, index_end = np.intersect1d(start["ids"], ids_final, return_indices=True)
            both = start["inside"][index_start] & arrays["inside"][index_end]
            moved = np.sqrt(((state["positions"][index_end] - start["positions"][index_start]) ** 2).sum(axis=1))[both]
            displacement = {"rms": float(np.sqrt((moved ** 2).mean()) / spacing),
                            "maximum": float(moved.max() / spacing), "particles": int(both.sum()),
                            "start_time": start["step"] * timestep, "end_time": reached * timestep}
        extra_arrays = {}
        if arguments.save_acceleration and acceleration_latest:
            # aligned to the final state's ids; the window mean over the samples that read it (as window_mean_speed)
            final_acceleration = np.full((expected_alive, 3), np.nan)
            final_acceleration[acceleration_latest["ids"]] = acceleration_latest["values"]
            extra_arrays["acceleration"] = final_acceleration[ids_final].astype(np.float32)
            extra_arrays["window_mean_acceleration"] = (acceleration_sum[ids_final]
                                                        / np.maximum(speed_count[ids_final], 1)[:, None]).astype(np.float32)
            extra_arrays["gravity"] = box["gravity"].astype(np.float32)
        np.savez_compressed(out / "final.npz", **extra_arrays, time=np.float64(reached * timestep),
                            positions=state["positions"].astype(np.float32),
                            velocities=state["velocities"].astype(np.float32),
                            densities=state["densities"].astype(np.float32),
                            pressures=state["pressures"].astype(np.float32),
                            pressure_reference=arrays["pressure_reference"].astype(np.float32),
                            pressure_reference_initial_volume=arrays["pressure_reference_initial_volume"].astype(np.float32),
                            wall_distance=arrays["wall_distance"].astype(np.float32),
                            ids=ids_final.astype(np.int32), outside=~arrays["inside"],
                            window_mean_speed=mean_speed[ids_final].astype(np.float32),
                            window_samples=speed_count[ids_final].astype(np.int32))
        wheres = {}
        for entry in entries.values():
            if entry["step"] != "":
                wheres[entry["where"]] = wheres.get(entry["where"], 0) + 1
        first_outside = min((entry["time"] for entry in entries.values() if entry["step"] != ""), default=None)
        first_deleted = min((entry["deleted_time"] for entry in entries.values() if entry["deleted_step"] != ""),
                            default=None)
        summary = {
            "name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
            "machine": run.record["machine"],
            "device_uuid": outcome["device_uuids"][0] if outcome["device_uuids"] else None,
            "case": str(arguments.case).replace("\\", "/"), "wall_boundary": case.numerics.wall_boundary,
            "volume_constraint": bool(case.numerics.volume_constraint.enabled), "switches": switch_environment(),
            "failed": failure, "failed_time": reached * timestep if failure else None,
            "time_requested": arguments.time, "steps": reached, "time": reached * timestep,
            "window_start": window_start_step * timestep, "window_end": reached * timestep,
            "window_samples": window["samples"], **window_values,
            "displacement_rms_over_spacing": displacement["rms"],
            "displacement_maximum_over_spacing": displacement["maximum"],
            "displacement_particles": displacement["particles"],
            "wall_distance_minimum_over_spacing": float(min(row["wall_distance_minimum_over_spacing"] for row in series)),
            "ever_outside_samples": len(ever_outside),
            "ever_outside": len([entry for entry in entries.values() if entry["step"] != ""]) if arguments.entry_check
            else len(ever_outside),
            "fluid_lost": int(expected_fluid - state["fluid_alive"]),
            "first_outside_time": first_outside, "first_loss_time": first_deleted if arguments.entry_check
            else losses.get("first_loss_time"),
            "outside_where": wheres, "entry_check_steps": arguments.entry_check,
            "level_final": series[-1]["diagnostic_pressure_level"],
            "volume_deviation_final": series[-1]["diagnostic_volume_deviation"],
            "dimension": dimension, "gravity": box["gravity"].tolist(), "gravity_unit": unit.tolist(),
            "box_lower": lower.tolist(), "box_upper": upper.tolist(), "side": float(edges.max()),
            "extent_along_gravity": float(np.abs(unit[:dimension] * edges).sum()), "spacing": spacing,
            "smoothing_length": box["smoothing_length"], "rest_density": rest_density,
            "speed_of_sound": speed_of_sound, "power": power, "gravity_norm": gravity_norm,
            "viscosity": float(box["fluid_material"].viscosity), "timestep": timestep, "defrag_cadence": cadence,
            "cfl": float(case.physics.cfl_number), "delta_coefficient": float(case.physics.delta_coefficient),
            "use_pst": bool(case.numerics.use_pst), "sample_steps": sample_steps, "sample_time": sample_steps * timestep,
            "fluid_particles": expected_fluid, "particles": expected_alive,
            "elapsed_seconds": float(outcome["elapsed_seconds"]),
            "wall_clock_seconds": time.perf_counter() - started}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        run.extra["summary"] = {"failed": failure, "time": summary["time"]}
        print(f"[th554] {arguments.name} ({run.run_id}): t = {summary['time']:.2f}"
              + (f" FAILED: {failure}" if failure else "")
              + f"; window rms {summary.get('speed_root_mean_square_inside_window_mean', float('nan')):.3e} m/s, "
              f"pressure error {summary.get('pressure_error_root_mean_square_window_mean', float('nan')):.3f} Pa; "
              f"displacement rms {displacement['rms']:.3f} dx; outside {summary['ever_outside']} ({wheres}), lost "
              f"{summary['fluid_lost']}; {summary['wall_clock_seconds']:.0f} s", flush=True)
    return 0


def queue(arguments) -> int:
    for entry in arguments.entry:
        name, case = entry.split("=", 1)
        if (LOG_ROOT / "hydrostatic" / name / "summary.json").exists():
            print(f"[th554] {name}: summary.json exists, skipped", flush=True)
            continue
        command = [sys.executable, "-m", "experiment.wall_crossing.th554_hydrostatic", "run", "--case", case,
                   "--name", name, "--device", str(arguments.device), "--time", str(arguments.time),
                   "--sample-time", str(arguments.sample_time), "--window-start", str(arguments.window_start),
                   "--entry-check", str(arguments.entry_check)]
        if arguments.uuid:
            command += ["--uuid", arguments.uuid]
        log = LOG_ROOT / "hydrostatic" / f"{name}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        begun = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log, "w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=REPOSITORY_ROOT, stdout=handle, stderr=subprocess.STDOUT)
        print(f"[th554] {begun} -> {time.strftime('%H:%M:%S')} {name}: exit {result.returncode}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the tables
WINDOW_ROWS = (
    # (summary key, label, unit kind: speed / pressure / length / fraction)
    ("speed_maximum_inside_window_mean", "盒内最大速度（窗口内各采样的平均）", "speed"),
    ("speed_maximum_inside_window_max", "盒内最大速度（窗口内的最大）", "speed"),
    ("speed_root_mean_square_inside_window_mean", "均方根速度（盒内）", "speed"),
    ("pressure_error_root_mean_square_window_mean", "去电平压力误差均方根（自身体积参考，盒内）", "pressure"),
    ("pressure_error_maximum_window_mean", "去电平压力误差最大绝对值（同上，窗口平均）", "pressure"),
    ("pressure_error_root_mean_square_layer_0_1_window_mean", "压力误差均方根，离壁 [0,1)Δx", "pressure"),
    ("pressure_error_root_mean_square_layer_1_2_window_mean", "压力误差均方根，离壁 [1,2)Δx", "pressure"),
    ("pressure_error_root_mean_square_layer_2_3_window_mean", "压力误差均方根，离壁 [2,3)Δx", "pressure"),
    ("pressure_error_root_mean_square_layer_3_5_window_mean", "压力误差均方根，离壁 [3,5)Δx", "pressure"),
    ("pressure_error_root_mean_square_layer_5_inf_window_mean", "压力误差均方根，离壁 ≥5Δx", "pressure"),
    ("displacement_rms_over_spacing", "窗口首末之间的位移，盒内均方根 (Δx)", "length"),
    ("displacement_maximum_over_spacing", "窗口首末之间的位移，盒内最大 (Δx)", "length"),
    ("fastest_region_fraction_corner", "最快粒子在角（离左、底两面都在 h 内）的比例", "fraction"),
    ("fastest_region_fraction_bottom", "最快粒子在底壁（只离底面在 h 内）的比例", "fraction"),
    ("fastest_region_fraction_left", "最快粒子在左壁的比例", "fraction"),
    ("fastest_region_fraction_other_wall", "最快粒子在右壁或顶壁的比例", "fraction"),
    ("fastest_region_fraction_interior", "最快粒子在内部（离每面都超过 h）的比例", "fraction"),
)
RUN_ROWS = (
    ("wall_distance_minimum_over_spacing", "整次运行的 φ_min/Δx", "plain"),
    ("ever_outside", "曾在盒外的粒子", "count"),
    ("fluid_lost", "丢失的粒子", "count"),
    ("first_outside_time", "第一次出盒 t (s)", "plain"),
    ("first_loss_time", "第一次丢失 t (s)", "plain"),
)
DIAGNOSTIC_ROWS = (
    ("diagnostic_pressure_level_window_mean", "（诊断）电平，对初始体积参考，90–100 s 平均 (Pa)", "plain"),
    ("level_final", "（诊断）电平，末态 (Pa)", "plain"),
    ("diagnostic_volume_deviation_window_mean", "（诊断）总体积偏差 Σm/ρ ÷ Σm/ρ0 − 1，90–100 s 平均", "plain"),
    ("volume_deviation_final", "（诊断）总体积偏差，末态", "plain"),
    ("diagnostic_pressure_error_root_mean_square_initial_volume_window_mean",
     "（诊断）去电平压力误差均方根，对初始体积参考 (Pa)", "pressure"),
    ("diagnostic_speed_maximum_window_mean", "（诊断）最大速度，全体流体（含盒外）(m/s)", "speed"),
    ("diagnostic_speed_root_mean_square_window_mean", "（诊断）均方根速度，全体流体 (m/s)", "speed"),
)


def scales_of(summary: dict) -> dict:
    g = summary["gravity_norm"]
    return {"H_s": summary["side"], "H_g": summary["extent_along_gravity"],
            "sqrt_g_H_s": float(np.sqrt(g * summary["side"])),
            "sqrt_g_H_g": float(np.sqrt(g * summary["extent_along_gravity"])),
            "rho0_g_H_s": summary["rest_density"] * g * summary["side"],
            "rho0_g_H_g": summary["rest_density"] * g * summary["extent_along_gravity"]}


def number(value, kind: str = "plain") -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if kind == "count":
        return f"{value:.0f}"
    if kind == "fraction":
        return f"{value:.2f}"
    if kind == "speed":
        return f"{value:.3e}"
    return f"{value:.3g}"


def tables(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pathlib.Path(arguments.out)
    (out / "series").mkdir(parents=True, exist_ok=True)
    (out / "final").mkdir(parents=True, exist_ok=True)
    groups = []
    for item in arguments.group + (arguments.extra or []):
        label, pattern = item.split("=", 1)
        directories = sorted(pathlib.Path(path) for path in glob.glob(str(LOG_ROOT / "hydrostatic" / pattern))
                             if (pathlib.Path(path) / "summary.json").exists())
        if not directories:
            sys.exit(f"group {label}: no run matches {pattern}")
        summaries = [json.loads((directory / "summary.json").read_text(encoding="utf-8")) for directory in directories]
        groups.append((label, directories, summaries, item in (arguments.extra or [])))
    # runs.csv
    keys = ["group", "name", "run_id", "commit", "machine", "device_uuid", "case", "wall_boundary",
            "volume_constraint", "failed", "failed_time", "time", "window_start", "window_end", "window_samples"]
    keys += [key for key, _, _ in WINDOW_ROWS + RUN_ROWS + DIAGNOSTIC_ROWS if key not in keys]
    keys += ["displacement_particles", "outside_where", "ever_outside_samples", "entry_check_steps", "spacing",
             "smoothing_length", "timestep", "sample_time", "fluid_particles", "elapsed_seconds", "wall_clock_seconds"]
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for label, _, summaries, _ in groups:
            for summary in summaries:
                row = {key: summary.get(key) for key in keys}
                row["group"] = label
                row["outside_where"] = ";".join(f"{where}:{count}" for where, count in
                                                sorted(summary["outside_where"].items())) or ""
                writer.writerow(row)
    # series (the thesis columns) and the median run's final state
    medians = {}
    for label, directories, summaries, _ in groups:
        for directory in directories:
            with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with open(out / "series" / f"{directory.name}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(SERIES_COLUMNS_FOR_THESIS)
                for row in rows:
                    writer.writerow([row[column] for column in SERIES_COLUMNS_FOR_THESIS])
        speeds = np.array([summary["speed_root_mean_square_inside_window_mean"] for summary in summaries])
        chosen = int(np.argmin(np.abs(speeds - np.median(speeds))))
        medians[label] = (directories[chosen], summaries[chosen], float(np.median(speeds)))
        shutil.copyfile(directories[chosen] / "final.npz", out / "final" / f"{label}_{directories[chosen].name}.npz")
    # constants
    constants = {}
    for label, _, summaries, _ in groups:
        first = summaries[0]
        constants[label] = {key: first[key] for key in (
            "case", "wall_boundary", "volume_constraint", "dimension", "gravity", "gravity_unit", "gravity_norm",
            "box_lower", "box_upper", "side", "extent_along_gravity", "spacing", "smoothing_length", "rest_density",
            "speed_of_sound", "power", "viscosity", "timestep", "defrag_cadence", "cfl", "delta_coefficient",
            "use_pst", "sample_time", "entry_check_steps", "fluid_particles", "particles", "window_start",
            "time_requested")}
        constants[label]["scales"] = scales_of(first)
        constants[label]["tait_B"] = first["rest_density"] * first["speed_of_sound"] ** 2 / first["power"]
        constants[label]["median_run"] = medians[label][0].name
    (out / "constants.json").write_text(json.dumps(constants, indent=1, ensure_ascii=False), encoding="utf-8",
                                        newline="\n")
    # summary.md
    main_groups = [group for group in groups if not group[3]]
    lines = ["**汇总**（窗口 90–100 s；中位数（最小 … 最大）；盒内 = φ ≥ 0 的流体粒子；原始单位）", "",
             "| 量 | " + " | ".join(f"{label}（{len(summaries)} 次）" for label, _, summaries, _ in groups)
             + (" | 中位数之比 " + main_groups[1][0] + " / " + main_groups[0][0] if len(main_groups) >= 2 else "") + " |",
             "|---|" + "---|" * (len(groups) + (1 if len(main_groups) >= 2 else 0))]

    def cell(values: np.ndarray, kind: str) -> str:
        values = values[np.isfinite(values)]
        if not values.size:
            return "—"
        if values.size == 1:
            return number(values[0], kind)
        return f"{number(np.median(values), kind)}（{number(values.min(), kind)} … {number(values.max(), kind)}）"

    for key, title, kind in WINDOW_ROWS + RUN_ROWS + DIAGNOSTIC_ROWS:
        cells, medians_by_group = [], []
        for _, _, summaries, _ in groups:
            values = np.array([np.nan if summary.get(key) is None else summary[key] for summary in summaries],
                              dtype=np.float64)
            cells.append(cell(values, kind))
            finite = values[np.isfinite(values)]
            medians_by_group.append(float(np.median(finite)) if finite.size else float("nan"))
        ratio = ""
        if len(main_groups) >= 2:
            first, second = medians_by_group[0], medians_by_group[1]
            ratio = (f" | {second / first:.3g}" if kind in ("speed", "pressure", "length") and first and np.isfinite(first)
                     and np.isfinite(second) else " | ")
        lines.append(f"| {title} | " + " | ".join(cells) + ratio + " |")
    lines += ["", "**无量纲**（中位数；速度 ÷ √(gH)，压力 ÷ ρ0gH）", "",
              "| 量 | " + " | ".join(f"{label}：÷H_s 尺度 / ÷H_g 尺度" for label, _, _, _ in groups) + " |",
              "|---|" + "---|" * len(groups)]
    for key, title, kind in WINDOW_ROWS + DIAGNOSTIC_ROWS:
        if kind not in ("speed", "pressure"):
            continue
        cells = []
        for _, _, summaries, _ in groups:
            scale = scales_of(summaries[0])
            values = np.array([summary.get(key, np.nan) for summary in summaries], dtype=np.float64)
            value = float(np.nanmedian(values))
            if kind == "speed":
                cells.append(f"{value / scale['sqrt_g_H_s']:.3e} / {value / scale['sqrt_g_H_g']:.3e}")
            else:
                cells.append(f"{value / scale['rho0_g_H_s']:.3e} / {value / scale['rho0_g_H_g']:.3e}")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "**尺度与常数**", "", "| 组 | H_s (m) | H_g (m) | √(gH_s) (m/s) | √(gH_g) (m/s) | ρ0gH_s (Pa) | ρ0gH_g (Pa) | "
              "Δx (m) | h (m) | Δt (s) | 采样 (s) | 流体粒子 | 中位数运行（均方根速度最接近中位数） |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, _, summaries, _ in groups:
        scale = scales_of(summaries[0])
        first = summaries[0]
        lines.append(f"| {label} | {scale['H_s']:.4g} | {scale['H_g']:.6g} | {scale['sqrt_g_H_s']:.6g} | "
                     f"{scale['sqrt_g_H_g']:.6g} | {scale['rho0_g_H_s']:.6g} | {scale['rho0_g_H_g']:.6g} | "
                     f"{first['spacing']:g} | {first['smoothing_length']:g} | {first['timestep']:g} | "
                     f"{first['sample_time']:g} | {first['fluid_particles']} | {medians[label][0].name} "
                     f"({medians[label][1]['run_id']}) |")
    # the checks of the brief
    lines += ["", "**核对**", ""]
    for label, _, summaries, _ in groups:
        outside = [summary["ever_outside"] for summary in summaries]
        lost = [summary["fluid_lost"] for summary in summaries]
        wheres = {}
        for summary in summaries:
            for where, count in summary["outside_where"].items():
                wheres[where] = wheres.get(where, 0) + count
        failed = [summary["failed_time"] for summary in summaries if summary["failed"]]
        lines.append(f"- {label}：{len(summaries)} 次；曾在盒外 {outside}，丢失 {lost}；出盒位置合计 {wheres or '无'}；"
                     f"失败 {failed or '无'}")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    # the check figure: time histories of every run, and the window mean speed of the median runs
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    colours = {}
    palette = ["#2a6fdb", "#d9480f", "#2b8a3e", "#7048e8"]
    for index, (label, directories, _, _) in enumerate(groups):
        colours[label] = palette[index % len(palette)]
        for number_of_run, directory in enumerate(directories):
            with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            t = np.array([float(row["time"]) for row in rows])
            axes[0, 0].plot(t, [float(row["speed_root_mean_square_inside"]) for row in rows], color=colours[label],
                            linewidth=0.8, alpha=0.7, label=label if number_of_run == 0 else None)
            axes[0, 1].plot(t, [float(row["pressure_error_root_mean_square"]) for row in rows], color=colours[label],
                            linewidth=0.8, alpha=0.7, label=label if number_of_run == 0 else None)
    for axis, title in ((axes[0, 0], "rms speed inside (m/s)"), (axes[0, 1], "level-free pressure error rms, own volume (Pa)")):
        axis.set_yscale("log")
        axis.set_xlabel("t (s)")
        axis.set_title(title)
        axis.axvspan(90, 100, color="#888888", alpha=0.15)
        axis.legend()
    for axis, label in zip(axes[1], [group[0] for group in groups][:2]):
        archive = np.load(out / "final" / f"{label}_{medians[label][0].name}.npz")
        speed = archive["window_mean_speed"]
        positive = np.where(np.isfinite(speed) & (speed > 0), speed, np.nan)
        points = axis.scatter(archive["positions"][:, 0], archive["positions"][:, 1], c=np.log10(positive), s=0.5,
                              cmap="viridis")
        axis.set_aspect("equal")
        axis.set_title(f"{label}: log10 window mean |v| (m/s), {medians[label][0].name}")
        figure.colorbar(points, ax=axis, shrink=0.8)
    figure.savefig(out / "check.png", dpi=110)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def run_options(command) -> None:
        command.add_argument("--device", type=int, default=1)
        command.add_argument("--uuid", default=None)
        command.add_argument("--time", type=float, default=100.0)
        command.add_argument("--sample-time", type=float, default=0.05)
        command.add_argument("--window-start", type=float, default=90.0)
        command.add_argument("--entry-check", type=int, default=500)
        command.add_argument("--save-acceleration", action="store_true",
                             help="final.npz also gets the force kernel's acceleration (a_p + a_visc + g): the final "
                                  "sample's and the window mean, per particle")
    command = commands.add_parser("run")
    command.add_argument("--case", required=True)
    command.add_argument("--name", required=True)
    run_options(command)
    command = commands.add_parser("queue")
    command.add_argument("--entry", action="append", required=True)
    run_options(command)
    command = commands.add_parser("tables")
    command.add_argument("--group", action="append", required=True, help="LABEL=GLOB, the first two are compared")
    command.add_argument("--extra", action="append", help="LABEL=GLOB, listed but not in the ratio")
    command.add_argument("--out", required=True)
    arguments = parser.parse_args()
    return {"run": run_case, "queue": queue, "tables": tables}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
