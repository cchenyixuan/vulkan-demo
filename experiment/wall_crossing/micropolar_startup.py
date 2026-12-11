"""
micropolar_startup.py - the micro-inertia in a transient: the start-up of the circular Couette flow of a micropolar
fluid from rest, for Theta = j l^2 with j = 1, 10, 100, against the time-dependent radial problem (thesis chapter 6,
exploration).

The case is micropolar_couette.py's n100_l10 (R1 = 0.8 turning at Omega = 1.25 from t = 0, R2 = 1 at rest,
kappa / mu = 3, l = 10 dx, w_b = 0) with physics.micro_inertia replaced by j l^2 after loading; nothing else
changes, so the steady state is the same for every j (Theta is not in it).

Reference: v(r, t) e_theta, w(r, t) z^ with
    dv/dt = nu (v'' + v' / r - v / r^2) - c w',    Theta dw/dt = xi (w'' + w' / r) + c (v' + v / r - 2 w),
v(R1) = Omega R1, v(R2) = 0, w = 0 on both walls, from rest; second-order differences on REFERENCE_NODES nodes,
the trapezoidal rule in time (the first steps backward Euler: the wall starts impulsively).

    run     one run: at every defrag boundary the binned v_theta(r), w(r) -> logs/micropolar/startup/<label>/
    table   the runs against the reference -> claude/micropolar_crossing/startup_<tag>.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_couette as couette                            # noqa: E402

OUT_ROOT = REPOSITORY_ROOT / "logs" / "micropolar" / "startup"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
BASE_RUN = "n100_l10"
FACTORS = {"j001": 1.0, "j010": 10.0, "j100": 100.0}        # Theta / l^2
REFERENCE_NODES = 2001
REFERENCE_STEP = 2.0e-5


def reference_transient(p: dict, factor: float, times: np.ndarray) -> dict:
    """v(r, t) and w(r, t) of the radial problem at the given times (module docstring)."""
    from scipy.sparse import bmat, diags, identity
    from scipy.sparse.linalg import splu
    radius = np.linspace(couette.INNER, couette.OUTER, REFERENCE_NODES)
    spacing = radius[1] - radius[0]
    inner = radius[1:-1]
    count = inner.size
    viscosity, coupling, rotation = p["viscosity"], p["coupling"], p["viscosity_rotation"]
    theta = factor * p["micro_inertia"]
    second = diags([np.ones(count - 1), -2.0 * np.ones(count), np.ones(count - 1)], [-1, 0, 1]) / spacing ** 2
    first = diags([-np.ones(count - 1), np.ones(count - 1)], [-1, 1]) / (2.0 * spacing)
    inverse = diags(1.0 / inner)
    velocity_block = viscosity * (second + inverse @ first - inverse @ inverse)
    spin_block = (rotation * (second + inverse @ first) - 2.0 * coupling * identity(count)) / theta
    operator = bmat([[velocity_block, -coupling * first], [(coupling / theta) * (first + inverse), spin_block]],
                    format="csc")
    # the boundary values: v(R1) = U enters the first interior node's rows
    source = np.zeros(2 * count)
    wall_speed = couette.WALL_SPEED
    source[0] = viscosity * wall_speed * (1.0 / spacing ** 2 - 1.0 / (2.0 * spacing * inner[0]))
    source[count] = (coupling / theta) * (-wall_speed / (2.0 * spacing))
    eye = identity(2 * count, format="csc")
    step = REFERENCE_STEP
    backward = splu((eye - step * operator).tocsc())
    trapezoid = splu((eye - 0.5 * step * operator).tocsc())
    explicit = (eye + 0.5 * step * operator).tocsc()
    state = np.zeros(2 * count)
    steps = int(round(float(times.max()) / step))
    wanted = {int(round(moment / step)): index for index, moment in enumerate(times)}
    velocity = np.zeros((times.size, REFERENCE_NODES))
    spin = np.zeros((times.size, REFERENCE_NODES))
    for number in range(1, steps + 1):
        if number <= 4:
            state = backward.solve(state + step * source)
        else:
            state = trapezoid.solve(explicit @ state + step * source)
        if number in wanted:
            index = wanted[number]
            velocity[index, 1:-1], spin[index, 1:-1] = state[:count], state[count:]
            velocity[index, 0] = wall_speed
    return {"radius": radius, "velocity": velocity, "spin": spin}


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    p = couette.parameters(BASE_RUN)
    factor = FACTORS[arguments.name]
    label = arguments.name + arguments.suffix
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(couette.case_directory(BASE_RUN) / "case.yaml")
    case = dataclasses.replace(case, physics=dataclasses.replace(case.physics,
                                                                 micro_inertia=factor * p["micro_inertia"]))
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.time / timestep / cadence)) * cadence
    spacing = p["spacing"]
    edges = np.arange(couette.INNER, couette.OUTER + 0.5 * spacing, spacing)
    edges[-1] = couette.OUTER
    bins = edges.size - 1
    series = {"time": [], "radius": [], "velocity": [], "spin": [], "radial_largest": []}
    began = time.perf_counter()

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        state = couette.read_fluid(simulators)
        positions, velocities = state["positions"], state["velocities"]
        radius = np.hypot(positions[:, 0], positions[:, 1])
        azimuthal = (-positions[:, 1] * velocities[:, 0] + positions[:, 0] * velocities[:, 1]) / radius
        radial = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / radius
        index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
        count = np.maximum(np.bincount(index, minlength=bins), 1)
        series["time"].append(step * timestep)
        series["radius"].append(np.bincount(index, weights=radius, minlength=bins) / count)
        series["velocity"].append(np.bincount(index, weights=azimuthal, minlength=bins) / count)
        series["spin"].append(np.bincount(index, weights=state["spin"][:, 2], minlength=bins) / count)
        series["radial_largest"].append(float(np.abs(radial).max()))

    outcome = run_chain(case, [int(arguments.device)], total_steps, cadence, on_sample,
                        expected_uuids=None if arguments.any_device else [couette.UUIDS[int(arguments.device)]],
                        application_name="micropolar_startup")
    np.savez(out / "profiles.npz", **{key: np.asarray(values) for key, values in series.items()})
    summary = {"name": label, "run": arguments.name, "base_run": BASE_RUN, "micro_inertia_factor": factor,
               "micro_inertia": factor * p["micro_inertia"], "parameters": p, "steps": total_steps,
               "timestep": timestep, "time": total_steps * timestep, "samples": len(series["time"]),
               "particles": int(case.initial.positions.shape[0]), "steps_per_second": outcome["steps_per_second"],
               "elapsed_seconds": time.perf_counter() - began}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_startup] {label}: Theta = {factor:g} l^2, {len(series['time'])} samples to t = "
          f"{summary['time']:.3f}, {outcome['steps_per_second']:.0f} steps/s", flush=True)
    return 0


def compare(label: str) -> dict:
    """A run's profiles against the reference at the run's own sample times: rms differences over the gap and time."""
    directory = OUT_ROOT / label
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    profiles = dict(np.load(directory / "profiles.npz"))
    times = profiles["time"]
    exact = reference_transient(summary["parameters"], summary["micro_inertia_factor"], times)
    exact_velocity = np.array([np.interp(profiles["radius"][index], exact["radius"], exact["velocity"][index])
                               for index in range(times.size)])
    exact_spin = np.array([np.interp(profiles["radius"][index], exact["radius"], exact["spin"][index])
                           for index in range(times.size)])
    omega = couette.WALL_SPEED / couette.INNER
    return {"name": label, "micro_inertia_factor": summary["micro_inertia_factor"], "samples": int(times.size),
            "time": float(times[-1]),
            "velocity_rms_over_wall_speed": float(np.sqrt(((profiles["velocity"] - exact_velocity) ** 2).mean()))
            / couette.WALL_SPEED,
            "spin_rms_over_omega": float(np.sqrt(((profiles["spin"] - exact_spin) ** 2).mean())) / omega,
            "spin_largest_over_omega": float(np.abs(exact_spin).max()) / omega,
            "spin_last_rms_over_omega": float(np.sqrt(((profiles["spin"][-1] - exact_spin[-1]) ** 2).mean())) / omega}


def command_table(arguments) -> int:
    rows = [compare(directory.name) for directory in sorted(OUT_ROOT.glob("*"))
            if (directory / "summary.json").exists() and not directory.name.endswith("_smoke")]
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"startup_{arguments.tag}.json"
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['name']:>8}: Theta = {row['micro_inertia_factor']:g} l^2, {row['samples']} samples to t = "
              f"{row['time']:.2f}: v rms {row['velocity_rms_over_wall_speed']:.2e} U, w rms "
              f"{row['spin_rms_over_omega']:.2e} Omega (largest {row['spin_largest_over_omega']:.3f} Omega), "
              f"at the end {row['spin_last_rms_over_omega']:.2e} Omega")
    print(f"[micropolar_startup] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(FACTORS))
    run.add_argument("--device", default="1")
    run.add_argument("--time", type=float, default=0.75)
    run.add_argument("--suffix", default="")
    run.add_argument("--any-device", action="store_true", help="do not check the card's uuid (another machine)")
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    return {"run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
