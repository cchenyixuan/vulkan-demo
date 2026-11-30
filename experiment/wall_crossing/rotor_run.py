"""
rotor_run.py - a turning circle (2-D) or sphere (3-D) inside a box at rest (general geometry phase 2 round 7, the A
layer's cases A4 and A5: the flow is driven by a smooth turning body, so no edge of the box carries a velocity jump).

    .venv/Scripts/python.exe -m experiment.wall_crossing.rotor_run --case cases/general_geometry/<case>/case.yaml \
        --name <run> --device 1 --uuid ... --time 50 [--average 5] [--sample-time 0.1] [--band 2]

The production chain (chain_runner.run_chain), from rest. The turning body is the geometry's body with an angular
velocity; its surface is the circle / sphere primitive of that body (centre c, radius R, the axis along the angular
velocity). Every sample (0.1 time units): the fluid's kinetic energy, its angular momentum about the axis, the largest
speed, the particle count. Over the last --average time units the normal equations of a least-squares fit over the fluid
particles in the shell R < r < R + band h are summed (r from c):
    2-D   v_theta = a r + b / r            torque on the fluid per unit length  T = 4 pi mu b
    3-D   v_phi   = a rho + b rho / r^3    (rho the distance from the axis)     T = 8 pi mu b
(the Stokes forms; b is the part that carries a shear stress. NOT a sum of wall forces: the solver keeps none). The
result (logs/.../rotor/<name>/): summary.json (the torque, the kinetic energy at the end = its mean over the window
and its change over the last 10 time units), history.csv.
"""

from __future__ import annotations

import argparse
import csv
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

from experiment.wall_crossing.run_log import LoggedRun                                      # noqa: E402

OUT_ROOT = REPOSITORY_ROOT / os.environ.get("ROTOR_OUT_ROOT", "logs/geometry_p2/round7/rotor")


def turning_body(geometry) -> tuple:
    """(centre (3,), unit axis (3,), angular speed, radius) of the geometry's turning circle / sphere."""
    bodies = [(index, body) for index, body in enumerate(geometry.bodies)
              if float(np.linalg.norm(np.asarray(body.angular_velocity, dtype=np.float64))) > 0.0]
    if len(bodies) != 1:
        raise ValueError(f"expected one turning body, found {len(bodies)}")
    index, body = bodies[0]
    surfaces = [primitive for primitive in geometry.primitives if int(primitive.body) == index]
    if len(surfaces) != 1:
        raise ValueError(f"expected one primitive of the turning body, found {len(surfaces)}")
    omega = np.asarray(body.angular_velocity, dtype=np.float64)
    speed = float(np.linalg.norm(omega))
    return (np.asarray(surfaces[0].point, dtype=np.float64), omega / speed, speed, float(surfaces[0].radius))


def run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.hydrostatic import read_fluid_state_of_chain

    case_path = (REPOSITORY_ROOT / arguments.case).resolve()
    devices = [int(item) for item in str(arguments.device).split(",")]
    out = OUT_ROOT / arguments.name
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_path)
    geometry = case.numerics.wall_crossing.geometry
    dimension = int(case.physics.dimension)
    centre, axis, angular_speed, radius = turning_body(geometry)
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    support = float(case.physics.smoothing_length)
    fluid_material = next(m for m in case.materials if m.kind == 0)
    dynamic_viscosity = float(fluid_material.rest_density) * float(fluid_material.viscosity)
    expected = int(case.initial.positions.shape[0])
    outer = radius + arguments.band * support
    normal = np.zeros((2, 2))
    moment = np.zeros(2)
    averaged = {"samples": 0, "first": None, "particles": 0, "energy": 0.0}
    history = []
    start_average = arguments.time - arguments.average

    with LoggedRun(kind="rotor", case=str(case_path).replace("\\", "/")) as log:
        log.extra["name"] = arguments.name

        def on_sample(step: int, simulators: list, slab_cases: list) -> None:
            state = read_fluid_state_of_chain(simulators, slab_cases)
            relative = state["positions"].astype(np.float64) - centre
            velocities = state["velocities"].astype(np.float64)
            if dimension == 2:
                relative[:, 2] = 0.0
                velocities[:, 2] = 0.0
            along = relative @ axis
            perpendicular = relative - np.outer(along, axis)
            rho = np.sqrt((perpendicular ** 2).sum(axis=1))
            distance = np.sqrt((relative ** 2).sum(axis=1))
            azimuthal = (np.cross(axis, perpendicular) * velocities).sum(axis=1) / np.maximum(rho, 1e-300)
            speed = np.sqrt((velocities ** 2).sum(axis=1))
            masses = state["masses"].astype(np.float64)
            statuses = [simulator.readback_global_status() for simulator in simulators]
            energy = float(0.5 * (masses * speed ** 2).sum())
            row = {"step": step, "time": step * timestep, "kinetic_energy": energy,
                   "angular_momentum": float((masses * rho * azimuthal).sum()), "speed_maximum": float(speed.max()),
                   "alive": int(state["alive"]), "inside_body": int((distance < radius).sum()),
                   "density_minimum": float(state["densities"].min()), "density_maximum": float(state["densities"].max()),
                   "gradient_fallbacks": int(sum(s.get("wall_crossing_gradient_fallback_count", 0) for s in statuses)),
                   "overflow": int(sum(v for s in statuses for k, v in s.items() if k.startswith("overflow_")))}
            history.append(row)
            if state["alive"] != expected or not np.isfinite(speed).all():
                raise RuntimeError(f"step {step}: alive {state['alive']} of {expected}, finite "
                                   f"{bool(np.isfinite(speed).all())}")
            if step * timestep >= start_average - 1e-9:
                shell = (distance > radius) & (distance < outer)
                if dimension == 2:
                    regressors = np.column_stack([distance[shell], 1.0 / distance[shell]])
                else:
                    regressors = np.column_stack([rho[shell], rho[shell] / distance[shell] ** 3])
                normal[:] += regressors.T @ regressors
                moment[:] += regressors.T @ azimuthal[shell]
                averaged["samples"] += 1
                averaged["particles"] += int(shell.sum())
                averaged["energy"] += energy
                averaged["first"] = averaged["first"] if averaged["first"] is not None else step * timestep

        started = time.perf_counter()
        outcome = run_chain(case, devices, total_steps, sample_steps, on_sample,
                            expected_uuids=arguments.uuid or None, application_name="rotor_run")
        elapsed = time.perf_counter() - started
        log.record["gpu_uuids"] = outcome["device_uuids"]

    fit = np.linalg.solve(normal, moment)
    torque = (4.0 if dimension == 2 else 8.0) * math.pi * dynamic_viscosity * float(fit[1])
    # the references of the Stokes forms: 2-D a circle alone in an unbounded fluid at rest, b = Omega R^2; 3-D a sphere
    # alone, b = Omega R^3 (only a scale for the table)
    scale = (4.0 if dimension == 2 else 8.0) * math.pi * dynamic_viscosity * angular_speed * radius ** (dimension)
    times = np.array([row["time"] for row in history])
    energies = np.array([row["kinetic_energy"] for row in history])
    end = total_steps * timestep
    summary = {"name": arguments.name, "case": str(case_path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
               "dimension": dimension, "devices": devices, "device_uuids": outcome["device_uuids"],
               "spacing": 2.0 * float(case.materials[0].radius), "support": support, "timestep": timestep,
               "fluid_particles": expected, "walls": int(case.wall_source.count), "steps": total_steps, "time": end,
               "radius": radius, "angular_speed": angular_speed, "band_over_support": arguments.band,
               "average_window": [averaged["first"], end], "samples_averaged": averaged["samples"],
               "shell_particles_mean": averaged["particles"] / max(averaged["samples"], 1),
               "fit": {"a": float(fit[0]), "b": float(fit[1])}, "torque": torque, "torque_scale": scale,
               "torque_over_scale": torque / scale,
               "kinetic_energy_window_mean": averaged["energy"] / max(averaged["samples"], 1),
               "kinetic_energy_final": float(energies[-1]),
               "kinetic_energy_last10_change": float(energies[-1] / np.interp(end - 10.0, times, energies) - 1.0),
               "angular_momentum_final": history[-1]["angular_momentum"],
               "elapsed_seconds": elapsed, "steps_per_second": outcome.get("steps_per_second"),
               "gradient_fallbacks": history[-1]["gradient_fallbacks"],
               "overflow_max": max(row["overflow"] for row in history),
               "inside_body_max": max(row["inside_body"] for row in history),
               "alive_constant": all(row["alive"] == expected for row in history)}
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[rotor_run] {arguments.name}: {total_steps:,} steps to t = {end:.2f} in {elapsed:.0f} s; torque "
          f"{torque:.8g} ({torque / scale:.6f} of the scale), kinetic energy {summary['kinetic_energy_window_mean']:.8g} "
          f"(last 10 time units {100 * summary['kinetic_energy_last10_change']:+.4f} %), alive constant "
          f"{summary['alive_constant']}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="1", help="one v7 device per slab, e.g. 1 or 0,1")
    parser.add_argument("--uuid", action="append", default=[])
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--average", type=float, default=5.0)
    parser.add_argument("--sample-time", type=float, default=0.1)
    parser.add_argument("--band", type=float, default=2.0, help="the fit's shell reaches this many h from the body")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
