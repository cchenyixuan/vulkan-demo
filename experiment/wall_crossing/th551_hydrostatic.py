"""
th551_hydrostatic.py - the hydrostatic box of the thesis, section 5.5.1, with the final implementation
(claude/hydrostatic_th551_report_20261205.md): one run per call, the quantities the thesis cites per sample, and the
tables. The solver, its defaults and hydrostatic.py are not changed; the run path is hydrostatic.py's (the
production K = 1 chain, chain_runner.run_chain) and its box, its sample cadence and its failure rule.

    # one run
    .venv/Scripts/python.exe -m experiment.wall_crossing.th551_hydrostatic run \
        --case cases/wall_crossing/hydrostatic_2d_n250_g30_crossing/case.yaml --name th551_a_crossing_r01 \
        --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --time 10
    # a queue of runs on one card, in the order given (a run whose summary.json exists is skipped)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th551_hydrostatic queue --device 1 --uuid ... \
        --entry th551_a_crossing_r01=cases/wall_crossing/hydrostatic_2d_n250_g30_crossing/case.yaml ...
    # the tables of a set of runs (runs.csv, summary.csv, representative series / final states, README tables)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th551_hydrostatic tables --set a \
        --group crossing=th551_a_crossing_r --group adami=th551_a_adami_r --out claude/thesis_data/ch5_hydrostatic
    # the voxel-list order check (canonical_dump.py, 200 steps; item 5 of the report)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th551_hydrostatic voxel-order --device 1

Per sample (every 2000 steps = 0.06 s in 2-D 250^2, hydrostatic.py's default 0.05 rounded to the defrag cadence):
the alive fluid particles are read back with a global particle id (the row of the particle in the case; the
initial upload puts it into extension_fields, which no kernel reads and defrag moves with the particle, the
method of experiment/seam_audit/canonical_dump.py), and
  speeds       max |v| and rms |v| over every fluid particle, max |v| over the particles inside the box;
               kinetic energy 1/2 sum m |v|^2;
  pressure     the exact hydrostatic solution of the solver's equation of state p = B ((rho / rho0)^gamma - 1),
               B = rho0 c0^2 / gamma, no background pressure (shaders/helpers.glsl tait_pressure):
                   (rho_ref / rho0)^(gamma - 1) = 1 + (gamma - 1) |g| (s - s0) / c0^2,  s = g_hat . r,
                   p_ref = B ((rho_ref / rho0)^gamma - 1),
               s0 such that sum m_i / rho_ref(r_i) = sum m_i / rho0 (the initial volume: uniform rho0 at t = 0);
               e = p - p_ref, level = mean(e), the level-free error e - level: its rms, its largest absolute
               value and its rms in the wall-distance layers [0,1), [1,2), [2,3), [3,5), >= 5 dx (phi < 0 counts
               in the first layer); the same with the linear reference rho0 g . (r - r_centre) (hydrostatic.py's)
               and the difference of the two level-free errors;
  walls        phi = the signed distance to the nearest wall plane of the box (negative outside): its minimum,
               the number of particles outside, the ids ever outside (cumulative), the alive count;
  fastest      the fastest particle's position and its region: the walls it is within b of (b = 0.052 m for the
               2-D box of edge 1.004 m: x < -0.45 is the region "left" of the wall-store report 9.4; in general
               b = 0.052 / 1.004 x the edge): interior, wall, corner (2-D) / edge, corner (3-D);
  diagnostics  (not for the thesis) the level mean(e), the mean density, the fluid volume sum m / rho against its
               initial value.
Particles lost (an alive count below the initial one: a particle that left the grid) are counted, with the time of
the first loss, and the run goes on (hydrostatic.py stops at the first loss; changed here so that a run of a wall
mode that loses a particle early still gives its residual flow). A run FAILS (stops, summary "failed" with the
time) on a non-finite velocity or when more than 1 % of the fluid is lost; what it did until then is kept.

Output (LOG_ROOT = logs/wall_crossing, or WALL_CROSSING_LOG_ROOT): LOG_ROOT/hydrostatic/<name>/series.csv,
final.npz (the last sample: positions, velocities, densities, pressures, the two references, the wall distance, the
ids), summary.json; one runs.jsonl record (kind th551_hydrostatic) per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun                                      # noqa: E402

LAYER_EDGES = (0.0, 1.0, 2.0, 3.0, 5.0, np.inf)
LAYER_NAMES = ("0_1", "1_2", "2_3", "3_5", "5_inf")
GLOBAL_ID_LOW_BASE = 2 ** 20
# the wall-store report 9.4: "left-lower corner" = x < -0.45 and y < -0.45 in the box [-0.502, 0.502]^2
REGION_BAND_FRACTION = 0.052 / 1.004
WINDOW_STARTS = (5.0, 8.0)
# a run stops (fails) when fewer than this fraction of its fluid particles are alive
LOSS_LIMIT = 0.99


# ------------------------------------------------------------------------------------------------ the run
def install_global_ids(global_positions: np.ndarray) -> None:
    """The initial upload of every simulator built after this call carries each particle's row of the case in
    extension_fields (z = id // 2^20, w = id % 2^20), as canonical_dump.py does; no kernel reads the buffer."""
    from experiment.v7.utils.simulator_v7 import SphSimulatorV7
    row_of = {row.tobytes(): index for index, row in enumerate(np.ascontiguousarray(global_positions))}
    if len(row_of) != global_positions.shape[0]:
        raise RuntimeError("the case has coincident particles: positions cannot key the global id")
    original_build = SphSimulatorV7._build_initial_data
    if getattr(original_build, "th551_global_ids", False):
        return

    def build_initial_data_with_global_ids(self):
        data = original_build(self)
        if "extension_fields" in data:
            raise RuntimeError("the solver uploads extension_fields itself")
        positions = np.ascontiguousarray(self.case.initial.positions)
        ids = np.array([row_of[row.tobytes()] for row in positions], dtype=np.int64)
        fields = np.zeros((self.case.capacities.total_pool_capacity(), 4), dtype=np.float32)
        first = self.own_first_pid()
        fields[first:first + ids.size, 2] = (ids // GLOBAL_ID_LOW_BASE).astype(np.float32)
        fields[first:first + ids.size, 3] = (ids % GLOBAL_ID_LOW_BASE).astype(np.float32)
        data["extension_fields"] = fields.tobytes()
        return data

    build_initial_data_with_global_ids.th551_global_ids = True
    SphSimulatorV7._build_initial_data = build_initial_data_with_global_ids


def read_fluid_state_with_ids(simulator, case) -> dict:
    """hydrostatic.read_fluid_state plus the global id of every alive fluid particle."""
    from experiment.v7.utils.case_v7 import KIND_FLUID
    raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure", "material",
                                            "extension_fields"], density="stored")
    density_offset = float(simulator.stored_density_offset())
    capacity = case.capacities.total_pool_capacity()
    first = simulator.own_first_pid()
    rows = slice(first, first + case.capacities.own_pool_size)
    position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
    velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
    density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
    material = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
    extension = np.frombuffer(raw["extension_fields"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
    kinds = np.asarray([entry.kind for entry in case.materials])
    alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
    fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
    ids = (extension[fluid, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[fluid, 3].astype(np.int64))
    return {"alive": int(alive.sum()), "fluid_alive": int(fluid.sum()),
            "positions": position[fluid, 0:3].astype(np.float64), "velocities": velocity[fluid, 0:3].astype(np.float64),
            "masses": velocity[fluid, 3].astype(np.float64),
            "densities": density[fluid, 0].astype(np.float64) + density_offset,
            "pressures": density[fluid, 1].astype(np.float64), "ids": ids}


def tait_reference(signed_coordinate: np.ndarray, masses: np.ndarray, rest_density: float, gravity_norm: float,
                   speed_of_sound: float, power: float, initial_volume: float) -> tuple:
    """(p_ref, rho_ref, s0): the exact hydrostatic state of the Tait equation of state with sum m / rho_ref equal to
    the initial volume (Newton on s0 from the mass-weighted mean of s)."""
    slope = (power - 1.0) * gravity_norm / speed_of_sound ** 2
    exponent = 1.0 / (power - 1.0)
    level = float(np.average(signed_coordinate, weights=masses))
    for _ in range(50):
        base = 1.0 + slope * (signed_coordinate - level)
        density = rest_density * base ** exponent
        mismatch = float((masses / density).sum()) - initial_volume
        # d(m / rho_ref) / d s0 = m / rho_ref^2 * rho0 * exponent * base^(exponent - 1) * slope
        derivative = float((masses / density ** 2 * rest_density * exponent * base ** (exponent - 1.0) * slope).sum())
        step = mismatch / derivative
        level -= step
        if abs(step) < 1e-13:
            break
    base = 1.0 + slope * (signed_coordinate - level)
    density = rest_density * base ** exponent
    pressure = rest_density * speed_of_sound ** 2 / power * ((density / rest_density) ** power - 1.0)
    return pressure, density, level


def region_of(position: np.ndarray, lower: np.ndarray, upper: np.ndarray, dimension: int) -> str:
    """The walls a point is within the band of: 'interior', 'wall x-', 'corner x-y-' (2-D), 'edge x-z+' / 'corner
    x-y-z+' (3-D)."""
    near = []
    for axis, name in zip(range(dimension), "xyz"):
        band = REGION_BAND_FRACTION * (upper[axis] - lower[axis])
        if position[axis] < lower[axis] + band:
            near.append(name + "-")
        elif position[axis] > upper[axis] - band:
            near.append(name + "+")
    if not near:
        return "interior"
    if len(near) == 1:
        return "wall " + near[0]
    if len(near) == 2 and dimension == 3:
        return "edge " + "".join(near)
    return "corner " + "".join(near)


def run_case(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.hydrostatic import initial_box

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
    lower, upper, radius, dimension = initial_box(case)
    spacing = 2.0 * radius
    centre = 0.5 * (lower + upper)
    gravity = np.asarray(case.physics.gravity, dtype=np.float64)
    gravity_norm = float(np.linalg.norm(gravity))
    if gravity_norm == 0.0:
        sys.exit(f"{arguments.case}: no gravity")
    unit = gravity / gravity_norm
    edges = (upper - lower)[:dimension]
    side = float(edges.max())
    extent_along_gravity = float(np.abs(unit[:dimension] * edges).sum())
    fluid_material = next(material for material in case.materials if material.kind == 0)
    rest_density = float(fluid_material.rest_density)
    speed_of_sound = float(case.physics.speed_of_sound)
    power = float(case.physics.power_parameter)
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(np.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    from experiment.v7.utils.case_v7 import KIND_FLUID
    kinds = np.asarray([material.kind for material in case.materials])
    initial_fluid = kinds[case.initial.material_group] == KIND_FLUID
    expected_alive = int(case.initial.positions.shape[0])
    expected_fluid = int(initial_fluid.sum())
    install_global_ids(np.asarray(case.initial.positions))

    with LoggedRun(kind="th551_hydrostatic", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        series = []
        latest = {}
        ever_outside = set()
        losses = {}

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
            # the initial volume of the particles present: uniform rho0 at t = 0 (the masses do not change; a lost
            # particle takes its share with it)
            volume0 = float(masses.sum() / rest_density)
            if state["fluid_alive"] < expected_fluid and "first_loss_time" not in losses:
                losses["first_loss_time"] = step * timestep
            signed_coordinate = positions @ unit
            reference, _, level_coordinate = tait_reference(signed_coordinate, masses, rest_density, gravity_norm,
                                                            speed_of_sound, power, volume0)
            error = state["pressures"] - reference
            level = float(error.mean())
            level_free = error - level
            linear = state["pressures"] - rest_density * ((positions - centre) @ gravity)
            linear_level = float(linear.mean())
            linear_free = linear - linear_level
            row = {"step": step, "time": step * timestep,
                   "speed_maximum": float(speed.max()), "speed_root_mean_square": float(np.sqrt((speed ** 2).mean())),
                   "speed_maximum_inside": float(speed[inside].max()) if inside.any() else float("nan"),
                   "kinetic_energy": float(0.5 * (masses * speed ** 2).sum()),
                   "pressure_error_root_mean_square": float(np.sqrt((level_free ** 2).mean())),
                   "pressure_error_maximum": float(np.abs(level_free).max())}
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

        failure = None
        try:
            outcome = run_chain(case, [arguments.device], total_steps, sample_steps, on_sample,
                                expected_uuids=[arguments.uuid] if arguments.uuid else None,
                                application_name="wall_crossing_th551")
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
            "volume_constraint": bool(case.numerics.volume_constraint.enabled),
            "failed": failure, "failed_time": reached * timestep if failure else None,
            "first_loss_time": losses.get("first_loss_time"), "fluid_lost": int(expected_fluid - state["fluid_alive"]),
            "dimension": dimension, "gravity": gravity.tolist(), "gravity_unit": unit.tolist(),
            "box_lower": lower.tolist(), "box_upper": upper.tolist(), "side": side,
            "extent_along_gravity": extent_along_gravity, "spacing": spacing,
            "smoothing_length": float(case.physics.smoothing_length),
            "cfl": float(case.physics.cfl_number), "delta_coefficient": float(case.physics.delta_coefficient),
            "volume_constraint_settings": (str(case.numerics.volume_constraint)
                                           if case.numerics.volume_constraint.enabled else None),
            "rest_density": rest_density, "speed_of_sound": speed_of_sound, "power": power,
            "viscosity": float(fluid_material.viscosity), "timestep": timestep, "defrag_cadence": cadence,
            "steps": reached, "time": reached * timestep, "sample_steps": sample_steps,
            "sample_time": sample_steps * timestep, "fluid_particles": expected_fluid, "particles": expected_alive,
            "elapsed_seconds": float(outcome["elapsed_seconds"]),
            "steps_per_second": None if failure else reached / float(outcome["elapsed_seconds"]),
            "wall_clock_seconds": time.perf_counter() - wall_clock_started,
            "ever_outside_ids": sorted(ever_outside)[:1000],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        run.extra["summary"] = {"failed": failure, "time": summary["time"], "speed_maximum": series[-1]["speed_maximum"]}
        print(f"[th551] {arguments.name} ({run.run_id}): t = {summary['time']:.2f}"
              + (f" FAILED: {failure}" if failure else "")
              + f"; final |v| max {series[-1]['speed_maximum']:.3e}, rms {series[-1]['speed_root_mean_square']:.3e} m/s;"
              f" level-free pressure error rms {series[-1]['pressure_error_root_mean_square']:.3f} Pa;"
              f" phi_min/dx {min(row['wall_distance_minimum_over_spacing'] for row in series):.3f};"
              f" ever outside {len(ever_outside)}; {summary['wall_clock_seconds']:.0f} s", flush=True)
    return 0


def queue(arguments) -> int:
    """The entries one after the other on one card; an entry with a summary.json is skipped."""
    for entry in arguments.entry:
        name, case = entry.split("=", 1)
        if (LOG_ROOT / "hydrostatic" / name / "summary.json").exists():
            print(f"[th551] {name}: summary.json exists, skipped", flush=True)
            continue
        command = [sys.executable, "-m", "experiment.wall_crossing.th551_hydrostatic", "run", "--case", case,
                   "--name", name, "--device", str(arguments.device), "--time", str(arguments.time)]
        if arguments.uuid:
            command += ["--uuid", arguments.uuid]
        log = LOG_ROOT / "hydrostatic" / f"{name}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log, "w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=REPOSITORY_ROOT, stdout=handle, stderr=subprocess.STDOUT)
        print(f"[th551] {started} -> {time.strftime('%H:%M:%S')} {name}: exit {result.returncode}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the tables
def load_run(name: str) -> dict | None:
    directory = LOG_ROOT / "hydrostatic" / name
    if not (directory / "summary.json").exists():
        return None
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key != "fastest_region":
                row[key] = float(value)
    return {"summary": summary, "series": rows, "directory": directory}


def run_quantities(run: dict) -> dict:
    """Every per-run number of runs.csv (raw units: m/s, Pa)."""
    summary, rows = run["summary"], run["series"]
    out = {"run_id": summary["run_id"], "name": summary["name"], "commit": summary["commit"],
           "machine": summary["machine"], "device_uuid": summary["device_uuid"],
           "failed": bool(summary["failed"]), "failed_time": summary["failed_time"], "end_time": summary["time"],
           "wall_clock_seconds": summary["wall_clock_seconds"], "steps_per_second": summary["steps_per_second"]}
    final = rows[-1]
    for start in WINDOW_STARTS:
        window = [row for row in rows if row["time"] >= start - 1e-9]
        tag = f"{start:g}_end"
        if not window:
            continue
        maxima = np.array([row["speed_maximum"] for row in window])
        out[f"speed_maximum_mean_{tag}"] = float(maxima.mean())
        out[f"speed_maximum_max_{tag}"] = float(maxima.max())
        out[f"speed_maximum_inside_max_{tag}"] = float(np.nanmax([row["speed_maximum_inside"] for row in window]))
        out[f"speed_maximum_inside_mean_{tag}"] = float(np.nanmean([row["speed_maximum_inside"] for row in window]))
        out[f"speed_root_mean_square_mean_{tag}"] = float(np.mean([row["speed_root_mean_square"] for row in window]))
        for key in ["pressure_error_root_mean_square", "pressure_error_maximum",
                    *[f"pressure_error_root_mean_square_layer_{name}" for name in LAYER_NAMES],
                    "pressure_error_root_mean_square_linear", "pressure_error_maximum_linear",
                    "reference_difference_root_mean_square", "reference_difference_maximum"]:
            out[f"{key}_mean_{tag}"] = float(np.nanmean([row[key] for row in window]))
        out[f"samples_{tag}"] = len(window)
    for key in ["speed_maximum", "speed_root_mean_square", "speed_maximum_inside", "kinetic_energy",
                "pressure_error_root_mean_square", "pressure_error_maximum",
                *[f"pressure_error_root_mean_square_layer_{name}" for name in LAYER_NAMES],
                "pressure_error_root_mean_square_linear", "pressure_error_maximum_linear",
                "reference_difference_root_mean_square", "reference_difference_maximum"]:
        out[f"{key}_final"] = final[key]
    out["final_time"] = final["time"]
    # the last sample's level-free error over the particles inside the box only (levelled over them; final.npz)
    state = np.load(run["directory"] / "final.npz")
    inside = state["wall_distance"] >= 0.0
    inside_error = (state["pressures"].astype(np.float64) - state["pressure_reference"].astype(np.float64))[inside]
    inside_error -= inside_error.mean()
    out["pressure_error_root_mean_square_inside_final"] = float(np.sqrt((inside_error ** 2).mean()))
    out["pressure_error_maximum_inside_final"] = float(np.abs(inside_error).max())
    out["outside_final"] = int((~inside).sum())
    # walls
    out["wall_distance_minimum_over_spacing"] = float(min(row["wall_distance_minimum_over_spacing"] for row in rows))
    out["outside_maximum"] = int(max(row["outside"] for row in rows))
    out["samples_with_outside"] = int(sum(1 for row in rows if row["outside"] > 0))
    out["ever_outside"] = int(rows[-1]["ever_outside"])
    out["fluid_lost"] = int(summary["fluid_particles"] - rows[-1]["fluid_alive"])
    out["first_loss_time"] = summary.get("first_loss_time")
    # the fastest particle over 5 <= t <= end
    window = [row for row in rows if row["time"] >= WINDOW_STARTS[0] - 1e-9]
    regions = {}
    for row in window:
        regions[row["fastest_region"]] = regions.get(row["fastest_region"], 0) + 1
    lower_corner = "corner " + "".join(f"{axis}{'-' if component < 0 else '+'}" for axis, component in
                                       zip("xyz", summary["gravity_unit"][:summary["dimension"]]))
    out["fastest_lower_corner"] = lower_corner
    out["fastest_in_lower_corner_fraction"] = (regions.get(lower_corner, 0) / len(window)) if window else None
    out["fastest_regions_5_end"] = ";".join(f"{name}:{count}" for name, count in
                                            sorted(regions.items(), key=lambda item: -item[1]))
    # diagnostics (not for the thesis)
    out["diagnostic_pressure_level_final"] = final["diagnostic_pressure_level"]
    out["diagnostic_density_mean_final"] = final["diagnostic_density_mean"]
    out["diagnostic_volume_deviation_final"] = final["diagnostic_volume_deviation"]
    out["diagnostic_volume_deviation_maximum"] = float(max(abs(row["diagnostic_volume_deviation"]) for row in rows))
    return out


def gpu_names() -> dict:
    """{vulkan uuid (hex, no dashes): 'name, driver'} from nvidia-smi on this machine."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    names = {}
    for line in text.splitlines():
        uuid, name, driver = [part.strip() for part in line.split(",")]
        names[uuid.replace("GPU-", "").replace("-", "").lower()] = f"{name}, driver {driver}"
    return names


SUMMARY_KEYS = ("speed_maximum_mean_5_end", "speed_root_mean_square_mean_5_end", "speed_maximum_max_8_end",
                "speed_root_mean_square_mean_8_end", "speed_maximum_final", "speed_root_mean_square_final",
                "speed_maximum_inside_max_8_end", "speed_maximum_inside_mean_5_end",
                "pressure_error_root_mean_square_mean_5_end", "pressure_error_maximum_mean_5_end",
                "pressure_error_root_mean_square_mean_8_end", "pressure_error_maximum_mean_8_end",
                "pressure_error_root_mean_square_final", "pressure_error_maximum_final",
                "pressure_error_root_mean_square_inside_final", "pressure_error_maximum_inside_final", "outside_final",
                *[f"pressure_error_root_mean_square_layer_{name}_mean_5_end" for name in LAYER_NAMES],
                *[f"pressure_error_root_mean_square_layer_{name}_mean_8_end" for name in LAYER_NAMES],
                *[f"pressure_error_root_mean_square_layer_{name}_final" for name in LAYER_NAMES],
                "pressure_error_root_mean_square_linear_mean_5_end", "pressure_error_maximum_linear_mean_5_end",
                "reference_difference_root_mean_square_mean_5_end", "reference_difference_maximum_mean_5_end",
                "reference_difference_root_mean_square_final", "reference_difference_maximum_final",
                "wall_distance_minimum_over_spacing", "outside_maximum", "ever_outside",
                "fastest_in_lower_corner_fraction", "wall_clock_seconds", "steps_per_second",
                "diagnostic_pressure_level_final", "diagnostic_volume_deviation_final")


def tables(arguments) -> int:
    """In --out: runs.csv (one row per run), summary.csv (one row per group: median, quartiles, minimum, maximum of
    the runs that did not fail), <group>_representative/ (the run whose 8-10 s largest speed is nearest the group's
    median: series.csv, final.npz, run.json) and constants.json (the box, the scales, the case's constants, the
    ratios of the medians); one --out directory per set of runs."""
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = gpu_names()
    groups = {}
    for entry in arguments.group:
        group, prefix = entry.split("=", 1)
        runs = []
        for directory in sorted((LOG_ROOT / "hydrostatic").glob(prefix + "*")):
            if directory.is_dir():
                run = load_run(directory.name)
                if run is not None:
                    runs.append(run)
        groups[group] = runs
    rows = []
    for group, runs in groups.items():
        for run in runs:
            quantities = run_quantities(run)
            quantities = {"set": arguments.set, "group": group, **quantities,
                          "gpu": names.get(str(quantities["device_uuid"]), "")}
            rows.append(quantities)
    if not rows:
        print("[th551] no run found")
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
                "runs_with_particles_outside": sum(1 for row in chosen if row["ever_outside"] > 0),
                "commits": ";".join(sorted({row["commit"] for row in chosen})),
                "machines": ";".join(sorted({row["machine"] for row in chosen})),
                "gpus": ";".join(sorted({row["gpu"] or str(row["device_uuid"]) for row in chosen}))}
        for key in SUMMARY_KEYS:
            values = np.array([row[key] for row in good if row.get(key) is not None], dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            line[f"{key}_median"] = float(np.median(values))
            line[f"{key}_q1"] = float(np.percentile(values, 25))
            line[f"{key}_q3"] = float(np.percentile(values, 75))
            line[f"{key}_minimum"] = float(values.min())
            line[f"{key}_maximum"] = float(values.max())
        # the representative run: the 8-10 s largest speed nearest the median
        if good:
            median = line.get("speed_maximum_max_8_end_median")
            representative = min(good, key=lambda row: abs(row["speed_maximum_max_8_end"] - median))
            line["representative_run_id"] = representative["run_id"]
            line["representative_name"] = representative["name"]
            target = out / f"{group}_representative"
            target.mkdir(parents=True, exist_ok=True)
            source = LOG_ROOT / "hydrostatic" / representative["name"]
            with open(source / "series.csv", newline="", encoding="utf-8") as handle:
                series = list(csv.DictReader(handle))
            columns = ["time", "speed_maximum", "speed_root_mean_square", "speed_maximum_inside", "kinetic_energy",
                       "pressure_error_root_mean_square", "pressure_error_maximum",
                       "wall_distance_minimum_over_spacing", "outside", "fastest_region",
                       "diagnostic_pressure_level", "diagnostic_density_mean", "diagnostic_volume_deviation"]
            with open(target / "series.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                for entry in series:
                    writer.writerow([entry[column] for column in columns])
            shutil.copyfile(source / "final.npz", target / "final.npz")
            (target / "run.json").write_text(json.dumps({"run_id": representative["run_id"],
                                                         "name": representative["name"],
                                                         "commit": representative["commit"],
                                                         "machine": representative["machine"],
                                                         "gpu": representative["gpu"]}, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")
        summary_rows.append(line)
    # the ratio of the medians (second group over the first), where there are two groups
    group_names = list(groups)
    ratio = {}
    if len(group_names) == 2:
        first, second = (next(line for line in summary_rows if line["group"] == name) for name in group_names)
        for key in ("speed_maximum_max_8_end", "speed_root_mean_square_mean_8_end", "speed_maximum_mean_5_end",
                    "speed_root_mean_square_mean_5_end", "pressure_error_root_mean_square_mean_5_end",
                    "pressure_error_root_mean_square_mean_8_end", "pressure_error_maximum_mean_8_end",
                    "pressure_error_root_mean_square_final"):
            if f"{key}_median" in first and f"{key}_median" in second:
                ratio[key] = second[f"{key}_median"] / first[f"{key}_median"]
    keys = []
    for line in summary_rows:
        keys += [key for key in line if key not in keys]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)
    # the constants of the case (from the first run of each group)
    constants = {}
    for group, runs in groups.items():
        if not runs:
            continue
        summary = runs[0]["summary"]
        gravity = float(np.linalg.norm(summary["gravity"]))
        constants[group] = {key: summary[key] for key in (
            "case", "wall_boundary", "volume_constraint", "dimension", "gravity", "gravity_unit", "box_lower",
            "box_upper", "side", "extent_along_gravity", "spacing", "smoothing_length", "rest_density",
            "speed_of_sound", "power", "viscosity", "cfl", "delta_coefficient", "volume_constraint_settings",
            "timestep", "defrag_cadence", "steps", "time", "sample_steps", "sample_time", "fluid_particles",
            "particles")}
        constants[group]["scales"] = {
            "sqrt_g_side": float(np.sqrt(gravity * summary["side"])),
            "sqrt_g_extent_along_gravity": float(np.sqrt(gravity * summary["extent_along_gravity"])),
            "rho0_g_side": summary["rest_density"] * gravity * summary["side"],
            "rho0_g_extent_along_gravity": summary["rest_density"] * gravity * summary["extent_along_gravity"]}
    (out / "constants.json").write_text(json.dumps({"constants": constants, "median_ratio": ratio},
                                                                    indent=1) + "\n", encoding="utf-8", newline="\n")
    for line in summary_rows:
        print(f"{line['group']}: {line['runs']} runs, {line['failed']} failed; median 8-10 s max |v| "
              f"{line.get('speed_maximum_max_8_end_median', float('nan')):.4e} m/s, rms "
              f"{line.get('speed_root_mean_square_mean_8_end_median', float('nan')):.4e}, pressure error rms "
              f"{line.get('pressure_error_root_mean_square_mean_8_end_median', float('nan')):.3f} Pa; representative "
              f"{line.get('representative_run_id')}", flush=True)
    print("median ratios:", json.dumps(ratio), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ voxel order
def voxel_order(arguments) -> int:
    """Item 5: two runs of one build with the canonical voxel lists (sorted by particle id after the initial
    voxelization, canonical_dump.py --canonical-lists) and two with the default lists (atomic appends), 200 steps,
    per case; each pair compared bit for bit (canonical_dump.py --compare)."""
    root = LOG_ROOT / "th551_voxel_order"
    root.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
                   "VK_LOADER_LAYERS_DISABLE": "VK_LAYER_KHRONOS_validation"}
    harness = REPOSITORY_ROOT / "experiment" / "seam_audit" / "canonical_dump.py"
    results = []
    for case in arguments.cases:
        label = pathlib.Path(case).parent.name
        for lists in ("canonical", "default"):
            dumps = []
            for repeat in (1, 2):
                dump = root / f"{label}_{lists}_{arguments.steps}_{repeat}.npz"
                command = [sys.executable, str(harness), "--solver", "v7", "--case", case, "--device-map",
                           str(arguments.device), "--steps", str(arguments.steps), "--out", str(dump)]
                if lists == "canonical":
                    command.append("--canonical-lists")
                with LoggedRun(kind="th551_voxel_order_dump", case=case, command=" ".join(command[1:])) as run:
                    result = subprocess.run(command, cwd=REPOSITORY_ROOT, env=environment, capture_output=True,
                                            text=True, encoding="utf-8", errors="replace")
                    run.extra.update({"lists": lists, "steps": arguments.steps, "repeat": repeat,
                                      "dump": str(dump.relative_to(LOG_ROOT)), "exit_code": result.returncode})
                    if result.returncode != 0:
                        run.extra["status"] = f"failed: exit code {result.returncode}"
                (root / f"{dump.stem}.out").write_text(result.stdout + result.stderr, encoding="utf-8")
                dumps.append((dump, result.returncode, run.run_id))
            compare_command = [sys.executable, "-m", "experiment.seam_audit.canonical_dump", "--compare",
                               str(dumps[0][0]), str(dumps[1][0])]
            with LoggedRun(kind="th551_voxel_order_compare", case=case, command=" ".join(compare_command[1:])) as run:
                compare = subprocess.run(compare_command, cwd=REPOSITORY_ROOT, env=environment, capture_output=True,
                                         text=True, encoding="utf-8", errors="replace")
                text = compare.stdout + compare.stderr
                verdict = ("BIT-IDENTICAL" if "BIT-IDENTICAL" in text else
                           "NOT bit-identical" if "NOT bit-identical" in text else
                           (text.strip().splitlines()[-1] if text.strip() else ""))
                fields = [line.strip() for line in text.splitlines()
                          if line.strip() and (" identical " in line or " DIFFERENT " in line)]
                run.extra.update({"lists": lists, "steps": arguments.steps, "verdict": verdict, "fields": fields,
                                  "dump_run_ids": [run_id for _, _, run_id in dumps]})
            (root / f"{label}_{lists}_{arguments.steps}_compare.out").write_text(text, encoding="utf-8")
            results.append({"case": case, "lists": lists, "steps": arguments.steps,
                            "dump_run_ids": [run_id for _, _, run_id in dumps], "compare_run_id": run.run_id,
                            "dump_exit_codes": [code for _, code, _ in dumps], "compare_exit_code": compare.returncode,
                            "verdict": verdict, "fields": fields,
                            "dumps": [str(dump.relative_to(LOG_ROOT)) for dump, _, _ in dumps]})
            print(f"[th551] voxel order {label} {lists}: dumps {[code for _, code, _ in dumps]}, compare "
                  f"{compare.returncode}: {verdict} ({run.run_id})", flush=True)
    (root / f"voxel_order_{arguments.steps}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ structure
STRUCTURE_LAYER_EDGES = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 25.0, np.inf)
STRUCTURE_CELLS = 20


def structure(arguments) -> int:
    """The velocity field of a run's last sample (final.npz; item B2): the rms speed and the share of the kinetic
    energy by wall-distance layer (particles outside the box apart), and the flow averaged over a coarse grid of
    STRUCTURE_CELLS^2 cells over the box (the share of the kinetic energy in the cell means: a box-wide circulation
    has most of it there, a flow confined to the walls or to particle-scale noise little). Writes
    <out>/structure.md and <out>/structure.png (the cell-mean flow of every run given, its own log colour scale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiment.wall_crossing.report_figures import INK_PRIMARY, INK_SECONDARY, setup_style
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| 运行 | 区域 | 粒子数 | 均方根速度（m/s） | 动能占比 |", "|---|---|---|---|---|"]
    grid_lines = ["| 运行 | 格子平均流的动能占比 | 格子平均速度的最大值（m/s）与位置 | 格子平均速度的中位数（m/s） |",
                  "|---|---|---|---|"]
    setup_style()
    figure, axes = plt.subplots(1, len(arguments.runs), figsize=(4.6 * len(arguments.runs), 4.3), squeeze=False)
    for axis, name in zip(axes[0], arguments.runs):
        directory = LOG_ROOT / "hydrostatic" / name
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        final = np.load(directory / "final.npz")
        positions, velocities = final["positions"].astype(np.float64), final["velocities"].astype(np.float64)
        distance = final["wall_distance"].astype(np.float64) / summary["spacing"]
        lower, upper = np.asarray(summary["box_lower"]), np.asarray(summary["box_upper"])
        energy = (velocities ** 2).sum(axis=1)
        total = float(energy.sum())
        label = f"`{name}`（{summary['run_id']}，t = {float(final['time']):.2f}）"
        outside = distance < 0.0
        if outside.any():
            lines.append(f"| {label} | 盒外 | {int(outside.sum())} | {np.sqrt(energy[outside].mean()):.3e} | "
                         f"{energy[outside].sum() / total:.1%} |")
        for first_edge, last_edge in zip(STRUCTURE_LAYER_EDGES[:-1], STRUCTURE_LAYER_EDGES[1:]):
            mask = (distance >= first_edge) & (distance < last_edge)
            if mask.any():
                upper_text = "∞" if np.isinf(last_edge) else f"{last_edge:g}"
                lines.append(f"| {label} | [{first_edge:g}, {upper_text}) Δx | {int(mask.sum())} | "
                             f"{np.sqrt(energy[mask].mean()):.3e} | {energy[mask].sum() / total:.1%} |")
        inside = ~outside
        cell = np.floor((positions[inside, :2] - lower[:2]) / (upper[:2] - lower[:2]) * STRUCTURE_CELLS).astype(int)
        cell = np.clip(cell, 0, STRUCTURE_CELLS - 1)
        index = cell[:, 0] * STRUCTURE_CELLS + cell[:, 1]
        count = np.bincount(index, minlength=STRUCTURE_CELLS ** 2)
        mean_u = np.bincount(index, weights=velocities[inside, 0], minlength=STRUCTURE_CELLS ** 2) / np.maximum(count, 1)
        mean_v = np.bincount(index, weights=velocities[inside, 1], minlength=STRUCTURE_CELLS ** 2) / np.maximum(count, 1)
        mean_energy = float((count * (mean_u ** 2 + mean_v ** 2)).sum())
        mean_speed = np.sqrt(mean_u ** 2 + mean_v ** 2)
        largest = int(np.argmax(mean_speed))
        centre = lower[:2] + (np.array([largest // STRUCTURE_CELLS, largest % STRUCTURE_CELLS]) + 0.5) \
            * (upper[:2] - lower[:2]) / STRUCTURE_CELLS
        grid_lines.append(f"| {label} | {mean_energy / float(energy[inside].sum()):.1%} | {mean_speed.max():.3e}"
                          f"（{centre[0]:+.3f}, {centre[1]:+.3f}） | {np.median(mean_speed):.3e} |")
        centres = (np.arange(STRUCTURE_CELLS) + 0.5) / STRUCTURE_CELLS
        x_grid, y_grid = np.meshgrid(lower[0] + centres * (upper[0] - lower[0]),
                                     lower[1] + centres * (upper[1] - lower[1]), indexing="ij")
        speed_grid = mean_speed.reshape(STRUCTURE_CELLS, STRUCTURE_CELLS)
        image = axis.pcolormesh(x_grid, y_grid, np.log10(np.maximum(speed_grid, 1e-12)), cmap="Blues", shading="auto")
        axis.quiver(x_grid, y_grid, mean_u.reshape(x_grid.shape) / np.maximum(speed_grid, 1e-30),
                    mean_v.reshape(x_grid.shape) / np.maximum(speed_grid, 1e-30), color=INK_PRIMARY, scale=32,
                    width=0.004, alpha=0.8)
        colour_bar = figure.colorbar(image, ax=axis, shrink=0.85)
        colour_bar.set_label("log10 格子平均速度（m/s）", color=INK_SECONDARY)
        axis.set_aspect("equal")
        axis.set_xlim(lower[0], upper[0])
        axis.set_ylim(lower[1], upper[1])
        axis.grid(False)
        axis.set_title(f"{summary['wall_boundary']}：{name}（t = {float(final['time']):.2f}）")
        axis.set_xlabel("x（m）")
        axis.set_ylabel("y（m）")
    figure.suptitle(f"{STRUCTURE_CELLS} × {STRUCTURE_CELLS} 格子平均的流动（箭头只示方向）", color=INK_PRIMARY, x=0.02,
                    ha="left", fontsize=10)
    figure.tight_layout()
    figure.savefig(out / "structure.png")
    text = "\n".join(lines) + "\n\n" + "\n".join(grid_lines) + "\n"
    (out / "structure.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ slopes
SLOPE_KEYS = (("speed_maximum", "最大速度（m/s）"), ("speed_maximum_inside", "盒内最大速度（m/s）"),
              ("speed_root_mean_square", "均方根速度（m/s）"),
              ("pressure_error_root_mean_square", "去电平压力误差均方根（Pa）"),
              ("diagnostic_pressure_level", "诊断：电平（Pa）"))


def slopes(arguments) -> int:
    """The long runs (item B1): per run the least-squares line over the samples with --from <= t <= the end of
    every quantity of SLOPE_KEYS: the value at the window's start and end from the line, the slope per time unit
    and per 90 time units relative to the window's mean, and the means of the first and the last tenth of the
    window. Writes <out>/slopes.md and slopes.json and copies each run's series.csv to <out>/<name>_series.csv."""
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"| 运行 | 量 | 窗口 | 斜率（每时间单位） | 斜率 × 窗口长 ÷ 窗口平均 | 前 1/10 平均 | 后 1/10 平均 |",
             "|---|---|---|---|---|---|---|"]
    record = {}
    for name in arguments.runs:
        run = load_run(name)
        if run is None:
            print(f"[th551] {name}: no summary", flush=True)
            continue
        rows = [row for row in run["series"] if row["time"] >= arguments.start - 1e-9]
        time_values = np.array([row["time"] for row in rows])
        length = time_values[-1] - time_values[0]
        tenth = max(1, len(rows) // 10)
        record[name] = {"run_id": run["summary"]["run_id"], "commit": run["summary"]["commit"],
                        "window": [float(time_values[0]), float(time_values[-1])], "quantities": {}}
        for key, label in SLOPE_KEYS:
            values = np.array([row[key] for row in rows], dtype=np.float64)
            slope, intercept = np.polyfit(time_values, values, 1)
            relative = slope * length / values.mean() if values.mean() != 0 else float("nan")
            record[name]["quantities"][key] = {"slope": float(slope), "intercept": float(intercept),
                                               "relative_change_over_window": float(relative),
                                               "first_tenth_mean": float(values[:tenth].mean()),
                                               "last_tenth_mean": float(values[-tenth:].mean())}
            lines.append(f"| `{name}`（{run['summary']['run_id']}） | {label} | {time_values[0]:.2f}–{time_values[-1]:.2f} | "
                         f"{slope:+.3e} | {relative:+.3f} | {values[:tenth].mean():.4g} | {values[-tenth:].mean():.4g} |")
        shutil.copyfile(run["directory"] / "series.csv", out / f"{name}_series.csv")
    (out / "slopes.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    text = "\n".join(lines) + "\n"
    (out / "slopes.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ resolution
RESOLUTION_KEYS = (("speed_maximum_max_8_end", "8–10 s 最大速度（m/s）", "{:.3e}"),
                   ("speed_root_mean_square_mean_8_end", "8–10 s 均方根速度（m/s）", "{:.3e}"),
                   ("pressure_error_root_mean_square_mean_8_end", "8–10 s 去电平压力误差均方根（Pa）", "{:.3g}"))


def resolution(arguments) -> int:
    """Item C: one row per resolution and group from the directories `tables` wrote (--set LABEL=DIRECTORY, coarse
    to fine): the runs and failures, the medians (minimum … maximum) of RESOLUTION_KEYS, phi_min, and per run the
    particles ever outside / lost; the apparent order log2(e_coarse / e_fine) of crossing's medians between
    neighbouring resolutions. Writes <out>/resolution.md."""
    import math
    sets = [(entry.split("=", 1)[0], (REPOSITORY_ROOT / entry.split("=", 1)[1]).resolve()) for entry in arguments.set]
    summaries = {label: {row["group"]: row for row in csv.DictReader(open(directory / "summary.csv", encoding="utf-8"))}
                 for label, directory in sets}
    runs = {label: list(csv.DictReader(open(directory / "runs.csv", encoding="utf-8"))) for label, directory in sets}
    lines = ["| 分辨率 | 组 | 运行（失败，失败时刻） | " + " | ".join(name for _, name, _ in RESOLUTION_KEYS)
             + " | φ_min/Δx | 曾在盒外 / 丢失（各运行） |", "|---|---|---|" + "---|" * (len(RESOLUTION_KEYS) + 2)]
    for label, _ in sets:
        for group in ("crossing", "adami"):
            line = summaries[label].get(group)
            if line is None:
                continue
            chosen = [row for row in runs[label] if row["group"] == group]
            cells = []
            for key, _, pattern in RESOLUTION_KEYS:
                median = line.get(f"{key}_median", "")
                if median == "":
                    cells.append("—（全部失败）")
                elif len(chosen) == 1:
                    cells.append(pattern.format(float(median)))
                else:
                    cells.append(pattern.format(float(median)) + "（" + pattern.format(float(line[f"{key}_minimum"]))
                                 + " … " + pattern.format(float(line[f"{key}_maximum"])) + "）")
            minima = [float(row["wall_distance_minimum_over_spacing"]) for row in chosen]
            failures = (f"{line['runs']}（{line['failed']}"
                        + (f"，t = {line['failed_times'].replace(';', '、')}" if line["failed_times"] else "") + "）")
            counts = [(int(row["ever_outside"]), int(row["fluid_lost"])) for row in chosen]
            outside = ("全部 0 / 0" if all(count == (0, 0) for count in counts)
                       else "、".join(f"{first} / {second}" for first, second in counts))
            lines.append(f"| {label} | {group} | {failures} | " + " | ".join(cells)
                         + f" | {min(minima):.3f} … {max(minima):.3f} | {outside} |")
    order_lines = ["| 量（crossing，中位数） | " + " | ".join(f"{coarse} → {fine}" for (coarse, _), (fine, _)
                                                       in zip(sets[:-1], sets[1:])) + " |",
                   "|---|" + "---|" * (len(sets) - 1)]
    for key, name, _ in RESOLUTION_KEYS:
        values = [float(summaries[label]["crossing"][f"{key}_median"]) for label, _ in sets]
        order_lines.append(f"| {name} | " + " | ".join(f"{math.log2(coarse / fine):.2f}"
                                                         for coarse, fine in zip(values[:-1], values[1:])) + " |")
    text = ("\n".join(lines) + "\n\n表观阶 log₂(e_粗 / e_细)（crossing 的中位数）：\n\n" + "\n".join(order_lines) + "\n")
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolution.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ budget table
BUDGET_TERMS = ("drift_fluid", "drift_wall", "diffusion_fluid", "diffusion_wall", "applied")
BUDGET_REGION_ORDER = ("bottom_left", "bottom", "bottom_right", "left", "right", "top_left", "top", "top_right",
                       "interior_1h_2h", "interior_2h_4h", "interior_4h_8h", "interior_beyond_8h")


def budget_table(arguments) -> int:
    """The density budget runs of th551_budget.py (item B2): per region (density_budget.glsl's: the wall bands of
    width h, the corners, and the interior by its distance to the nearest wall) the time-mean rate of every term per
    fluid particle of the region over --start <= t <= the end, (B(t_end) - B(t_start)) / (t_end - t_start) / the
    mean particle count of the region (kg/m^3/s; B = the budget's cumulative sum over the region's particles of dt x
    the term, an exact integral over every step), the sum of the four terms, and the region's mean density minus
    rho0 and rms speed at the end. Writes <out>/budget.md and budget.json."""
    out = (REPOSITORY_ROOT / arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| 运行 | 区域 | 粒子数 | 漂移·流体 | 漂移·壁 | 扩散·流体 | 扩散·壁 | 四项之和 | 实际变化 | ρ − ρ0（末） | 均方根速度（末，m/s） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for name in arguments.runs:
        directory = LOG_ROOT / "th551_budget" / name
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
        window = [row for row in rows if row["time"] >= arguments.start - 1e-9]
        first, last = window[0], window[-1]
        length = last["time"] - first["time"]
        record[name] = {"run_id": summary["run_id"], "solver_commit": summary["commit"],
                        "wall_boundary": summary["wall_boundary"], "window": [first["time"], last["time"]],
                        "regions": {}}
        for region in BUDGET_REGION_ORDER:
            count = float(np.mean([row[f"count_{region}"] for row in window]))
            if count <= 0:
                continue
            rates = {term: (last[f"budget_{region}_{term}"] - first[f"budget_{region}_{term}"]) / length / count
                     for term in BUDGET_TERMS}
            total = sum(rates[term] for term in BUDGET_TERMS[:4])
            record[name]["regions"][region] = {"count": count, **rates, "sum": total,
                                               "density_minus_rest": last[f"density_mean_{region}"] - 1000.0,
                                               "speed_root_mean_square": last[f"speed_root_mean_square_{region}"]}
            lines.append(f"| `{name}`（{summary['wall_boundary']}，{summary['run_id']}） | {region} | {count:.0f} | "
                         + " | ".join(f"{rates[term]:+.3e}" for term in BUDGET_TERMS[:4])
                         + f" | {total:+.3e} | {rates['applied']:+.3e} | "
                         f"{last[f'density_mean_{region}'] - 1000.0:+.4f} | {last[f'speed_root_mean_square_{region}']:.3e} |")
    (out / "budget.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    text = (f"时间平均的密度变化率（kg/m³/s，每个区域里每个流体粒子；{arguments.start:g} ≤ t ≤ 运行结束）\n\n"
            + "\n".join(lines) + "\n")
    (out / "budget.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


# ------------------------------------------------------------------------------------------------ markdown
GROUP_NAMES = {"crossing": "(i) crossing", "adami": "(ii) adami"}


def markdown(arguments) -> int:
    """The report's tables of one set (the files `tables` wrote into --dir): constants and scales, speeds,
    pressure, the two references, walls, the fastest particle, diagnostics; raw units and both scales. Written to
    --dir/tables.md and printed."""
    directory = (REPOSITORY_ROOT / arguments.dir).resolve()
    with open(directory / "summary.csv", newline="", encoding="utf-8") as handle:
        groups = list(csv.DictReader(handle))
    with open(directory / "runs.csv", newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    constants = json.loads((directory / "constants.json").read_text(encoding="utf-8"))
    first = next(iter(constants["constants"].values()))
    scales = first["scales"]
    side, extent = first["side"], first["extent_along_gravity"]
    lines = []

    def value(line: dict, key: str, suffix: str) -> float:
        text = line.get(f"{key}_{suffix}", "")
        return float(text) if text not in ("", None) else float("nan")

    def cell(line: dict, key: str, pattern: str = "{:.3e}", scale: float = 1.0) -> str:
        median = value(line, key, "median")
        if not np.isfinite(median):
            return "—"
        return (pattern.format(median / scale) + "（" + pattern.format(value(line, key, "q1") / scale) + " – "
                + pattern.format(value(line, key, "q3") / scale) + "；" + pattern.format(value(line, key, "minimum") / scale)
                + " … " + pattern.format(value(line, key, "maximum") / scale) + "）")

    def group_name(line: dict) -> str:
        return GROUP_NAMES.get(line["group"], line["group"])

    lines += ["**常数与尺度**", "",
              "| 量 | 值 |", "|---|---|",
              f"| 壁面平面 | {first['box_lower'][:first['dimension']]} 到 {first['box_upper'][:first['dimension']]} m |",
              f"| 边长 H_s | {side:.6g} m |", f"| 沿重力方向的伸展 H_g = Σ_k \\|ĝ_k\\| (upper − lower)_k | {extent:.6g} m |",
              f"| √(g H_s) | {scales['sqrt_g_side']:.6g} m/s |",
              f"| √(g H_g) | {scales['sqrt_g_extent_along_gravity']:.6g} m/s |",
              f"| ρ0 g H_s | {scales['rho0_g_side']:.6g} Pa |",
              f"| ρ0 g H_g | {scales['rho0_g_extent_along_gravity']:.6g} Pa |", ""]
    header = "| 组 | 运行（失败） | "
    lines += ["**速度**（中位数（四分位；最小 … 最大），没有失败的运行）", "",
              header + "8–10 s 最大速度的最大值 | 8–10 s 均方根速度的平均 | 5–10 s 最大速度的平均 | 5–10 s 均方根速度的平均 | t_end 最大速度 | t_end 均方根速度 |",
              "|---|---|---|---|---|---|---|---|"]
    keys = ("speed_maximum_max_8_end", "speed_root_mean_square_mean_8_end", "speed_maximum_mean_5_end",
            "speed_root_mean_square_mean_5_end", "speed_maximum_final", "speed_root_mean_square_final")
    for scale_name, scale, unit in (("m/s", 1.0, ""), ("÷ √(g H_s)", scales["sqrt_g_side"], ""),
                                    ("÷ √(g H_g)", scales["sqrt_g_extent_along_gravity"], "")):
        for line in groups:
            lines.append(f"| {group_name(line)}，{scale_name} | {line['runs']}（{line['failed']}） | "
                         + " | ".join(cell(line, key, scale=scale) for key in keys) + " |")
    lines += ["", "adami 只算盒内粒子的最大速度：", "",
              "| 组 | 8–10 s 最大值（m/s） | 5–10 s 平均（m/s） |", "|---|---|---|"]
    for line in groups:
        lines.append(f"| {group_name(line)} | {cell(line, 'speed_maximum_inside_max_8_end')} | "
                     f"{cell(line, 'speed_maximum_inside_mean_5_end')} |")
    lines += ["", "**去电平的压力误差**（参考 = Tait 状态方程的精确静水解；Pa）", "",
              "| 组 | 均方根，5–10 s 平均 | 最大绝对值，5–10 s 平均 | 均方根，8–10 s 平均 | 最大绝对值，8–10 s 平均 | 均方根，t_end | 最大绝对值，t_end |",
              "|---|---|---|---|---|---|---|"]
    keys = ("pressure_error_root_mean_square_mean_5_end", "pressure_error_maximum_mean_5_end",
            "pressure_error_root_mean_square_mean_8_end", "pressure_error_maximum_mean_8_end",
            "pressure_error_root_mean_square_final", "pressure_error_maximum_final")
    for scale_name, scale in (("Pa", 1.0), ("÷ ρ0 g H_s", scales["rho0_g_side"]),
                              ("÷ ρ0 g H_g", scales["rho0_g_extent_along_gravity"])):
        for line in groups:
            lines.append(f"| {group_name(line)}，{scale_name} | "
                         + " | ".join(cell(line, key, scale=scale) for key in keys) + " |")
    lines += ["", "t_end 只算盒内粒子（在盒内粒子上重新去电平；Pa）：", "",
              "| 组 | t_end 盒外粒子数 | 均方根 | 最大绝对值 |", "|---|---|---|---|"]
    for line in groups:
        lines.append(f"| {group_name(line)} | {cell(line, 'outside_final', '{:.0f}')} | "
                     f"{cell(line, 'pressure_error_root_mean_square_inside_final', '{:.4g}')} | "
                     f"{cell(line, 'pressure_error_maximum_inside_final', '{:.4g}')} |")
    lines += ["", "离壁各层的去电平误差均方根（Pa，中位数（四分位；最小 … 最大））：", "",
              "| 组 | 窗口 | [0,1) Δx | [1,2) | [2,3) | [3,5) | ≥ 5 |", "|---|---|---|---|---|---|---|"]
    for line in groups:
        for window, suffix in (("5–10 s 平均", "mean_5_end"), ("8–10 s 平均", "mean_8_end"), ("t_end", "final")):
            lines.append(f"| {group_name(line)} | {window} | " + " | ".join(
                cell(line, f"pressure_error_root_mean_square_layer_{name}_{suffix}", "{:.3g}")
                for name in LAYER_NAMES) + " |")
    lines += ["", "两种参考之差（线性参考 ρ0 g·(r − r_c) 减去 Tait 精确解后的去电平误差之差；5–10 s 平均与 t_end）：", "",
              "| 组 | 差的均方根（Pa） | ÷ ρ0 g H_s | 差的最大绝对值（Pa） | ÷ ρ0 g H_s | t_end 均方根 / 最大（Pa） |",
              "|---|---|---|---|---|---|"]
    for line in groups:
        rms = value(line, "reference_difference_root_mean_square_mean_5_end", "median")
        largest = value(line, "reference_difference_maximum_mean_5_end", "median")
        lines.append(f"| {group_name(line)} | {rms:.3g} | {rms / scales['rho0_g_side']:.2e} | {largest:.3g} | "
                     f"{largest / scales['rho0_g_side']:.2e} | "
                     f"{value(line, 'reference_difference_root_mean_square_final', 'median'):.3g} / "
                     f"{value(line, 'reference_difference_maximum_final', 'median'):.3g} |")
    lines += ["", "**穿壁与失败**", "",
              "| 组 | 运行 | 失败（时刻） | 曾有粒子在盒外的运行 | 曾在盒外的粒子数（各运行） | 丢失粒子的运行 | 丢失数（首次丢失的时刻） | "
              "φ_min/Δx：中位数（最小 … 最大） |",
              "|---|---|---|---|---|---|---|---|"]
    for line in groups:
        chosen = [row for row in runs if row["group"] == line["group"]]
        outside = [int(row["ever_outside"]) for row in chosen]
        lost = [(int(row["fluid_lost"]), row.get("first_loss_time") or "") for row in chosen]
        minima = [float(row["wall_distance_minimum_over_spacing"]) for row in chosen]
        lines.append(f"| {group_name(line)} | {len(chosen)} | {line['failed']}"
                     + (f"（t = {line['failed_times'].replace(';', '、')}）" if line["failed_times"] else "")
                     + f" | {sum(1 for count in outside if count > 0)} | "
                     + ("、".join(str(count) for count in outside if count > 0) or "0")
                     + f" | {sum(1 for count, _ in lost if count > 0)} | "
                     + ("、".join(f"{count}（{float(first):.2f}）" for count, first in lost if count > 0) or "0")
                     + f" | {np.median(minima):.3f}（{min(minima):.3f} … {max(minima):.3f}） |")
    lines += ["", "**最快粒子**（5 ≤ t ≤ t_end 的采样）", "",
              "| 组 | 在重力指向的角里的比例：中位数（最小 … 最大） | 比例 ≥ 0.5 的运行 | 全部采样按区域合计 |",
              "|---|---|---|---|"]
    for line in groups:
        chosen = [row for row in runs if row["group"] == line["group"] and row["fastest_in_lower_corner_fraction"]]
        fractions = [float(row["fastest_in_lower_corner_fraction"]) for row in chosen]
        totals = {}
        for row in chosen:
            for part in row["fastest_regions_5_end"].split(";"):
                if part:
                    name, count = part.rsplit(":", 1)
                    totals[name] = totals.get(name, 0) + int(count)
        total = sum(totals.values())
        lines.append(f"| {group_name(line)}（{chosen[0]['fastest_lower_corner'] if chosen else '—'}） | "
                     + (f"{np.median(fractions):.2f}（{min(fractions):.2f} … {max(fractions):.2f}）" if fractions else "—")
                     + f" | {sum(1 for fraction in fractions if fraction >= 0.5)} / {len(fractions)} | "
                     + "；".join(f"{name} {count / total:.1%}" for name, count in
                                sorted(totals.items(), key=lambda item: -item[1])) + " |")
    lines += ["", "**诊断（不进论文）**：t_end 的电平 mean(e) 与流体总体积相对初值的偏差", "",
              "| 组 | 电平（Pa） | 体积偏差 |", "|---|---|---|"]
    for line in groups:
        lines.append(f"| {group_name(line)} | {cell(line, 'diagnostic_pressure_level_final', '{:.4g}')} | "
                     f"{cell(line, 'diagnostic_volume_deviation_final', '{:.2e}')} |")
    ratio = constants.get("median_ratio", {})
    if ratio:
        lines += ["", "**中位数之比（第二组 / 第一组）**", "", "| 量 | 比 |", "|---|---|"]
        for key, number in ratio.items():
            lines.append(f"| {key} | {number:.3g} |")
    lines += ["", "**构建与机器**", "", "| 组 | commit | 机器 | GPU | 代表运行 |", "|---|---|---|---|---|"]
    for line in groups:
        lines.append(f"| {group_name(line)} | {line['commits']} | {line['machines']} | {line['gpus']} | "
                     f"{line.get('representative_run_id', '—')}（{line.get('representative_name', '')}） |")
    text = "\n".join(lines) + "\n"
    (directory / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--case", required=True)
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--device", type=int, required=True)
    run_parser.add_argument("--uuid", default=None)
    run_parser.add_argument("--time", type=float, default=10.0, help="simulated time")
    run_parser.add_argument("--sample-time", type=float, default=0.05, help="hydrostatic.py's default")
    queue_parser = commands.add_parser("queue")
    queue_parser.add_argument("--device", type=int, required=True)
    queue_parser.add_argument("--uuid", default=None)
    queue_parser.add_argument("--time", type=float, default=10.0)
    queue_parser.add_argument("--entry", action="append", required=True, help="NAME=CASE, in the order to run")
    table_parser = commands.add_parser("tables")
    table_parser.add_argument("--set", required=True, help="a label of the set of runs (a, b1, b3, c500, ...)")
    table_parser.add_argument("--group", action="append", required=True, help="GROUP=RUN_NAME_PREFIX")
    table_parser.add_argument("--out", default="claude/thesis_data/ch5_hydrostatic")
    order_parser = commands.add_parser("voxel-order")
    order_parser.add_argument("--device", type=int, default=1)
    order_parser.add_argument("--steps", type=int, default=200)
    order_parser.add_argument("--cases", nargs="+", default=[
        "cases/wall_crossing/hydrostatic_2d_n250_g30_crossing/case.yaml",
        "cases/wall_crossing/hydrostatic_2d_n250_g30_adami/case.yaml"])
    structure_parser = commands.add_parser("structure")
    structure_parser.add_argument("--runs", nargs="+", required=True)
    structure_parser.add_argument("--out", default="claude/thesis_data/ch5_hydrostatic")
    slopes_parser = commands.add_parser("slopes")
    slopes_parser.add_argument("--runs", nargs="+", required=True)
    slopes_parser.add_argument("--start", type=float, default=10.0)
    slopes_parser.add_argument("--out", default="claude/thesis_data/ch5_hydrostatic/long_runs")
    resolution_parser = commands.add_parser("resolution")
    resolution_parser.add_argument("--set", action="append", required=True, help="LABEL=DIRECTORY, coarse to fine")
    resolution_parser.add_argument("--out", default="claude/thesis_data/ch5_hydrostatic")
    budget_parser = commands.add_parser("budget-table")
    budget_parser.add_argument("--runs", nargs="+", required=True)
    budget_parser.add_argument("--start", type=float, default=5.0)
    budget_parser.add_argument("--out", default="claude/thesis_data/ch5_hydrostatic/budget")
    markdown_parser = commands.add_parser("markdown")
    markdown_parser.add_argument("--dir", default="claude/thesis_data/ch5_hydrostatic")
    arguments = parser.parse_args()
    return {"run": run_case, "queue": queue, "tables": tables, "voxel-order": voxel_order,
            "markdown": markdown, "structure": structure, "slopes": slopes,
            "budget-table": budget_table, "resolution": resolution}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
