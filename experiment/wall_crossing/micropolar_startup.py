"""
micropolar_startup.py - the micro-inertia in a transient: the start-up and the spin-down of the circular Couette flow
of a micropolar fluid for Theta = j l^2 with j = 1, 10, 100, and of the Newtonian control, against the time-dependent
radial problem (thesis chapter 6; claude/micropolar_mechanism_report.md, M2).

The case is micropolar_couette.py's n100_l10 (R1 = 0.8, R2 = 1, kappa / mu = 3, l = 10 dx, w_b = 0 on both walls) with
physics.micro_inertia replaced by j l^2 after loading; nothing else changes, so the steady state is the same for
every j (Theta is not in it). The control is n100_newtonian (mu + kappa / 2, c = 0).

    start   from rest, the inner cylinder turning at Omega = 1.25 from t = 0
    stop    from the steady state (the last state of micropolar_couette.py's run n100_l10 / n100_newtonian with
            --save-state; the same state for every j), the inner cylinder at rest from t = 0 (the cases
            couette_<run>_stop); to the time the reference's K / K(0) falls below 1e-4, at most 30 g / U

Reference: v(r, t) e_theta, w(r, t) z^ with
    dv/dt = nu (v'' + v' / r - v / r^2) - c w',    Theta dw/dt = xi (w'' + w' / r) + c (v' + v / r - 2 w),
v(R1) = Omega R1 (start) or 0 (stop), v(R2) = 0, w = 0 on both walls, from rest (start) or from the closed-form steady
state (stop); second-order differences on REFERENCE_NODES nodes, the trapezoidal rule in time (the first steps
backward Euler: the wall starts or stops impulsively).

Energy terms (micropolar_chapter.energy_terms; per unit depth, times rho): K, S, X, Phi_r, Phi_gamma of the whole gap
and of two regions, the wall layers (within WALL_LAYER_LENGTHS l of either wall) and the core, about every
0.04 g / U (ENERGY_CADENCE steps), from the solver's own curl v and lap w; the reference gives the same terms from
its profiles.

    run     one run: at every defrag boundary the binned v_theta(r), w(r); the energy terms' series
            -> logs/micropolar_mechanism/startup/<label>/ (label = the name, or <name>_stop)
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

from experiment.validation import micropolar_couette_reference as closed_form                 # noqa: E402
from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402
from experiment.wall_crossing import micropolar_couette as couette                            # noqa: E402

OUT_ROOT = chapter.LOGS / "startup"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
BASE_RUN = "n100_l10"
CONTROL_RUN = "n100_newtonian"
FACTORS = {"j001": 1.0, "j010": 10.0, "j100": 100.0, "newtonian": None}       # Theta / l^2; None: the control
START_TIMES = {"j001": 0.75, "j010": 0.75, "j100": 2.0, "newtonian": 0.75}
STOP_SUFFIX = "_stop"
STOP_ENERGY_FRACTION = 1.0e-4                 # a spin-down runs until the reference's K / K(0) is below this
STOP_TIME_LIMIT = 30.0                        # ... at most this many g / U
GAP_TIME = 2.0 * couette.HALF_GAP / couette.WALL_SPEED                        # g / U
ENERGY_CADENCE = 500                          # steps between two records of the energy terms (0.0375 g / U)
WALL_LAYER_LENGTHS = 2.0                      # the wall layers: within this many l of either wall
REFERENCE_NODES = 2001
REFERENCE_STEP = 2.0e-5
ENERGY_NAMES = tuple(f"{key}{region}" for key in chapter.ENERGY_KEYS for region in ("", "_wall", "_core"))


def run_parameters(name: str) -> dict:
    """The parameters of micropolar_couette.py's run behind a name, with the run's micro-inertia."""
    factor = FACTORS[name]
    p = couette.parameters(CONTROL_RUN if factor is None else BASE_RUN)
    p["micro_inertia_factor"] = factor
    p["micro_inertia"] = (1.0 if factor is None else factor) * p["micro_inertia"]
    # the control's wall layers are those of the micropolar runs (l of BASE_RUN)
    p["layer_length"] = couette.parameters(BASE_RUN)["length"]
    return p


def wall_layer(radius: np.ndarray, length: float) -> np.ndarray:
    """True within WALL_LAYER_LENGTHS l of either wall."""
    reach = WALL_LAYER_LENGTHS * length
    return (radius - couette.INNER < reach) | (couette.OUTER - radius < reach)


def profile_energy_terms(radius: np.ndarray, velocity: np.ndarray, spin: np.ndarray, p: dict) -> dict:
    """The energy terms of profiles v(r), w(r) (one row per time), per unit depth and density: the integrals of
    micropolar_chapter.energy_terms over the gap, the wall layers and the core. Phi_gamma is xi int w'^2."""
    spacing = radius[1] - radius[0]
    vorticity = np.gradient(velocity, spacing, axis=-1, edge_order=2) + velocity / radius
    spin_gradient = np.gradient(spin, spacing, axis=-1, edge_order=2)
    departure = spin - 0.5 * vorticity
    coupling, rotation = p["coupling"], p["viscosity_rotation"]
    densities = {"kinetic": 0.5 * velocity ** 2, "spin": 0.5 * p["micro_inertia"] * spin ** 2,
                 "exchange": coupling * departure * vorticity,
                 "dissipation_rotation": 2.0 * coupling * departure ** 2,
                 "dissipation_gradient": rotation * spin_gradient ** 2,
                 "dissipation_newtonian": (p["viscosity"] - 0.5 * coupling) * vorticity ** 2}
    weights = 2.0 * math.pi * radius * spacing
    weights[0] *= 0.5
    weights[-1] *= 0.5
    layer = wall_layer(radius, p["layer_length"])
    result = {}
    for name, values in densities.items():
        result[name] = (values * weights).sum(axis=-1)
        result[f"{name}_wall"] = (values * weights * layer).sum(axis=-1)
        result[f"{name}_core"] = (values * weights * ~layer).sum(axis=-1)
    return result


def steady_profiles(p: dict, radius: np.ndarray) -> tuple:
    """(v, w) of the steady flow with the inner cylinder turning: the closed form (the control: the Newtonian flow)."""
    solution, _ = couette.closed_form(p)
    if solution is None:
        return (closed_form.newtonian_couette_velocity(radius, couette.INNER, couette.OUTER, couette.WALL_SPEED, 0.0),
                np.zeros_like(radius))
    return closed_form.velocity(solution, radius), closed_form.micro_rotation(solution, radius)


def reference_transient(p: dict, factor, times: np.ndarray, phase: str = "start",
                        nodes: int = REFERENCE_NODES, step: float = REFERENCE_STEP) -> dict:
    """v(r, t) and w(r, t) of the radial problem at the given times (module docstring). factor: Theta / l^2 of the
    run the parameters p (micropolar_couette.parameters) are taken for, or None for p's own micro_inertia."""
    from scipy.sparse import bmat, diags, identity
    from scipy.sparse.linalg import splu
    times = np.asarray(times, dtype=np.float64)
    radius = np.linspace(couette.INNER, couette.OUTER, nodes)
    spacing = radius[1] - radius[0]
    inner = radius[1:-1]
    count = inner.size
    viscosity, coupling, rotation = p["viscosity"], p["coupling"], p["viscosity_rotation"]
    theta = p["micro_inertia"] if factor is None else factor * couette.parameters(BASE_RUN)["micro_inertia"]
    second = diags([np.ones(count - 1), -2.0 * np.ones(count), np.ones(count - 1)], [-1, 0, 1]) / spacing ** 2
    first = diags([-np.ones(count - 1), np.ones(count - 1)], [-1, 1]) / (2.0 * spacing)
    inverse = diags(1.0 / inner)
    velocity_block = viscosity * (second + inverse @ first - inverse @ inverse)
    spin_block = (rotation * (second + inverse @ first) - 2.0 * coupling * identity(count)) / theta
    operator = bmat([[velocity_block, -coupling * first], [(coupling / theta) * (first + inverse), spin_block]],
                    format="csc")
    # the boundary values: v(R1) enters the first interior node's rows
    wall_speed = couette.WALL_SPEED if phase == "start" else 0.0
    source = np.zeros(2 * count)
    source[0] = viscosity * wall_speed * (1.0 / spacing ** 2 - 1.0 / (2.0 * spacing * inner[0]))
    source[count] = (coupling / theta) * (-wall_speed / (2.0 * spacing))
    eye = identity(2 * count, format="csc")
    backward = splu((eye - step * operator).tocsc())
    trapezoid = splu((eye - 0.5 * step * operator).tocsc())
    explicit = (eye + 0.5 * step * operator).tocsc()
    state = np.zeros(2 * count)
    velocity = np.zeros((times.size, nodes))
    spin = np.zeros((times.size, nodes))
    if phase == "stop":
        steady_velocity, steady_spin = steady_profiles(p, radius)
        state[:count], state[count:] = steady_velocity[1:-1], steady_spin[1:-1]
    steps = int(round(float(times.max()) / step))
    wanted = {}
    for index, moment in enumerate(times):
        wanted.setdefault(int(round(moment / step)), []).append(index)
    for index in wanted.get(0, []):
        velocity[index, 1:-1], spin[index, 1:-1] = state[:count], state[count:]
        velocity[index, 0] = couette.WALL_SPEED if phase == "stop" else 0.0      # the state just before t = 0
    for number in range(1, steps + 1):
        if number <= 4:
            state = backward.solve(state + step * source)
        else:
            state = trapezoid.solve(explicit @ state + step * source)
        for index in wanted.get(number, []):
            velocity[index, 1:-1], spin[index, 1:-1] = state[:count], state[count:]
            velocity[index, 0] = wall_speed
    return {"radius": radius, "velocity": velocity, "spin": spin}


def stop_time(p: dict) -> float:
    """The spin-down's length: the time the reference's K / K(0) falls below STOP_ENERGY_FRACTION (plus a tenth),
    at most STOP_TIME_LIMIT g / U."""
    limit = STOP_TIME_LIMIT * GAP_TIME
    times = np.arange(0.0, limit + 1e-9, 0.01)
    exact = reference_transient(p, None, times, "stop", nodes=501, step=1.0e-4)
    kinetic = profile_energy_terms(exact["radius"], exact["velocity"], exact["spin"], p)["kinetic"]
    below = np.flatnonzero(kinetic / kinetic[0] < STOP_ENERGY_FRACTION)
    return limit if below.size == 0 else min(limit, 1.1 * float(times[below[0]]))


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    p = run_parameters(arguments.name)
    factor = FACTORS[arguments.name]
    base = CONTROL_RUN if factor is None else BASE_RUN
    stop = arguments.phase == "stop"
    label = arguments.name + (STOP_SUFFIX if stop else "") + chapter.label_suffix(arguments) + arguments.suffix
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case_name = base + (couette.STOPPED_SUFFIX if stop else "")
    case = chapter.prepare(load_case_v7(couette.case_directory(case_name) / "case.yaml"), arguments)
    case = chapter.with_diagnostics(dataclasses.replace(
        case, physics=dataclasses.replace(case.physics, micro_inertia=p["micro_inertia"])))
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    run_time = arguments.time if arguments.time is not None else (stop_time(p) if stop else START_TIMES[arguments.name])
    total_steps = int(math.ceil(run_time / timestep / cadence)) * cadence
    restart = None
    if stop:
        saved = chapter.read_checkpoint(couette.OUT_ROOT / (base + chapter.label_suffix(arguments)) / "final_state.npz")
        if saved is None:
            raise SystemExit(f"no steady state: run micropolar_couette run --name {base} --save-state first")
        restart = {**saved["restart"], "step": 0}
    spacing = p["spacing"]
    edges = np.arange(couette.INNER, couette.OUTER + 0.5 * spacing, spacing)
    edges[-1] = couette.OUTER
    bins = edges.size - 1
    particles = int(case.initial.positions.shape[0])
    particle_area = math.pi * (couette.OUTER ** 2 - couette.INNER ** 2) / particles
    series = {"time": [], "radius": [], "velocity": [], "spin": [], "radial_largest": []}
    energy = {"time": [], **{name: [] for name in ENERGY_NAMES}}
    began = time.perf_counter()

    def read(simulators: list) -> tuple:
        state = chapter.read_diagnostics(simulators)
        return state, np.hypot(state["positions"][:, 0], state["positions"][:, 1])

    def record_energy(step: int, state: dict, radius: np.ndarray, operators: bool = True) -> None:
        layer = wall_layer(radius, p["layer_length"])
        terms = chapter.energy_terms(state, particle_area, p["micro_inertia"], p["viscosity"], p["coupling"],
                                     p["viscosity_rotation"], {"wall": layer, "core": ~layer})
        energy["time"].append(step * timestep)
        for name in ENERGY_NAMES:
            # before the first force pass the buffer of curl v and lap w is empty: only K and S are known
            known = operators or name.startswith(("kinetic", "spin"))
            energy[name].append(terms[name] if known else float("nan"))

    def on_ready(simulators: list, slab_cases: list) -> None:
        state, radius = read(simulators)
        record_energy(0, state, radius, operators=False)

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        if step % cadence:                      # a defrag boundary's record is on_sample's
            state, radius = read(simulators)
            record_energy(step, state, radius)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        state, radius = read(simulators)
        record_energy(step, state, radius)
        positions, velocities = state["positions"], state["velocities"]
        azimuthal = (-positions[:, 1] * velocities[:, 0] + positions[:, 0] * velocities[:, 1]) / radius
        radial = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / radius
        index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
        count = np.maximum(np.bincount(index, minlength=bins), 1)
        series["time"].append(step * timestep)
        series["radius"].append(np.bincount(index, weights=radius, minlength=bins) / count)
        series["velocity"].append(np.bincount(index, weights=azimuthal, minlength=bins) / count)
        series["spin"].append(np.bincount(index, weights=state["angular_velocity"][:, 2], minlength=bins) / count)
        series["radial_largest"].append(float(np.abs(radial).max()))

    outcome = run_chain(case, [int(arguments.device)], total_steps, cadence, on_sample,
                        expected_uuids=None if arguments.any_device else [couette.UUIDS[int(arguments.device)]],
                        application_name="micropolar_startup", on_ready=on_ready, restart=restart,
                        check_cadence=ENERGY_CADENCE, on_check=on_check)
    np.savez(out / "profiles.npz", **{key: np.asarray(values) for key, values in series.items()})
    np.savez(out / "energy.npz", **{key: np.asarray(values) for key, values in energy.items()})
    summary = {"name": label, "run": arguments.name, "phase": arguments.phase, "base_run": base,
               "micro_inertia_factor": factor, "micro_inertia": p["micro_inertia"], "parameters": p,
               "epsilon_squared_factor": chapter.epsilon_squared_factor_of(case),
               "density_storage": arguments.density_storage, "steps": total_steps,
               "timestep": timestep, "time": total_steps * timestep, "samples": len(series["time"]),
               "energy_samples": len(energy["time"]), "particles": particles, "particle_area": particle_area,
               "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": time.perf_counter() - began}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_startup] {label}: Theta = {factor} l^2, {arguments.phase}, {len(series['time'])} profiles and "
          f"{len(energy['time'])} energy records to t = {summary['time']:.3f}, {outcome['steps_per_second']:.0f} steps/s",
          flush=True)
    return 0


def crossing_time(times: np.ndarray, values: np.ndarray, level: float):
    """The first time a decaying series falls below a level (linear in log between two samples), or None."""
    below = np.flatnonzero(values < level)
    if below.size == 0 or below[0] == 0:
        return None
    second = below[0]
    first = second - 1
    fraction = (math.log(values[first]) - math.log(level)) / (math.log(values[first]) - math.log(values[second]))
    return float(times[first] + fraction * (times[second] - times[first]))


def compare(label: str) -> dict:
    """A run against the reference at the run's own sample times: rms differences of the profiles over the gap and
    time, and of the energy terms' series; for a spin-down the decay times of K and the exchange X."""
    directory = OUT_ROOT / label
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    profiles = dict(np.load(directory / "profiles.npz"))
    energy = dict(np.load(directory / "energy.npz"))
    p, phase = summary["parameters"], summary["phase"]
    times = profiles["time"]
    exact = reference_transient(p, None, times, phase)
    exact_velocity = np.array([np.interp(profiles["radius"][index], exact["radius"], exact["velocity"][index])
                               for index in range(times.size)])
    exact_spin = np.array([np.interp(profiles["radius"][index], exact["radius"], exact["spin"][index])
                           for index in range(times.size)])
    omega = couette.WALL_SPEED / couette.INNER
    row = {"name": label, "phase": phase, "micro_inertia_factor": summary["micro_inertia_factor"],
           "samples": int(times.size), "time": float(times[-1]), "time_in_gap_times": float(times[-1]) / GAP_TIME,
           "velocity_rms_over_wall_speed": float(np.sqrt(((profiles["velocity"] - exact_velocity) ** 2).mean()))
           / couette.WALL_SPEED,
           "spin_rms_over_omega": float(np.sqrt(((profiles["spin"] - exact_spin) ** 2).mean())) / omega,
           "spin_largest_over_omega": float(np.abs(exact_spin).max()) / omega,
           "spin_last_rms_over_omega": float(np.sqrt(((profiles["spin"][-1] - exact_spin[-1]) ** 2).mean())) / omega}
    # the energy terms: the reference at the run's record times; the scale is K of the steady flow
    energy_times = energy["time"]
    exact_series = reference_transient(p, None, energy_times, phase)
    exact_terms = profile_energy_terms(exact_series["radius"], exact_series["velocity"], exact_series["spin"], p)
    steady = profile_energy_terms(exact_series["radius"], *(values[None, :] for values in
                                                            steady_profiles(p, exact_series["radius"])), p)
    scale = float(steady["kinetic"][0])
    power_scale = scale / GAP_TIME
    later = energy_times > 0.1 * GAP_TIME          # the wall's jump makes the first records' wall terms singular
    row["energy"] = {
        "steady_kinetic": scale,
        "kinetic_rms_over_steady": float(np.sqrt(np.nanmean((energy["kinetic"] - exact_terms["kinetic"]) ** 2))) / scale,
        "spin_rms_over_steady": float(np.sqrt(np.nanmean((energy["spin"] - exact_terms["spin"]) ** 2))) / scale,
        "spin_largest_over_steady": float(np.nanmax(exact_terms["spin"])) / scale}
    for name in ("exchange_core", "exchange_wall", "dissipation_rotation", "dissipation_gradient"):
        mine, theirs = energy[name][later], exact_terms[name][later]
        row["energy"][name] = {
            "rms_difference_over_scale": float(np.sqrt(np.nanmean((mine - theirs) ** 2))) / power_scale,
            "largest_over_scale": float(theirs[np.nanargmax(np.abs(theirs))]) / power_scale,
            "largest_run_over_scale": float(mine[np.nanargmax(np.abs(mine))]) / power_scale,
            # the time integral over the run, over the steady K (the energy handed over)
            "integral_over_steady": float(np.trapezoid(theirs, energy_times[later])) / scale,
            "integral_run_over_steady": float(np.trapezoid(mine, energy_times[later])) / scale}
    if phase == "stop":
        for source, values in (("run", energy["kinetic"]), ("reference", exact_terms["kinetic"])):
            ratio = values / values[0]
            row["energy"][f"decay_times_in_gap_times_{source}"] = {
                level: (None if crossing_time(energy_times, ratio, math.exp(-power)) is None
                        else crossing_time(energy_times, ratio, math.exp(-power)) / GAP_TIME)
                for level, power in (("e-2", 2.0), ("e-4", 4.0), ("e-6", 6.0), ("e-8", 8.0))}
            # the rate of the tail: the slope of ln K between K / K(0) = e-6.5 and e-9 (the run ends near e-9.2)
            tail = (ratio < math.exp(-6.5)) & (ratio > math.exp(-9.0))
            row["energy"][f"tail_rate_in_gap_times_{source}"] = (
                None if tail.sum() < 3 else float(-np.polyfit(energy_times[tail] / GAP_TIME, np.log(ratio[tail]), 1)[0]))
        row["energy"]["kinetic_end_over_start"] = float(energy["kinetic"][-1] / energy["kinetic"][0])
        for source, values in (("run", energy["exchange_core"]), ("reference", exact_terms["exchange_core"])):
            # the core's exchange turns from a sink of the flow's energy into a source: the first record after
            # 0.1 g / U where it is positive, and what it hands back after that, over the steady K
            positive = np.flatnonzero(later & (values > 0.0))
            row["energy"][f"exchange_core_positive_from_in_gap_times_{source}"] = (
                None if positive.size == 0 else float(energy_times[positive[0]] / GAP_TIME))
            row["energy"][f"exchange_core_returned_over_steady_{source}"] = float(
                np.trapezoid(np.clip(np.where(later, values, 0.0), 0.0, None), energy_times) / scale)
    return row


def command_table(arguments) -> int:
    rows = [compare(directory.name) for directory in sorted(OUT_ROOT.glob("*"))
            if (directory / "summary.json").exists() and (directory / "energy.npz").exists()
            and not directory.name.endswith("_smoke")]
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"startup_{arguments.tag}.json"
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    for row in rows:
        energy = row["energy"]
        print(f"{row['name']:>15}: Theta = {row['micro_inertia_factor']} l^2, to t = {row['time_in_gap_times']:.1f} "
              f"g/U: v rms {row['velocity_rms_over_wall_speed']:.2e} U, w rms {row['spin_rms_over_omega']:.2e} Omega "
              f"(largest {row['spin_largest_over_omega']:.3f}); K rms {energy['kinetic_rms_over_steady']:.2e}, S rms "
              f"{energy['spin_rms_over_steady']:.2e} of the steady K; X core largest "
              f"{energy['exchange_core']['largest_run_over_scale']:+.3e} (reference "
              f"{energy['exchange_core']['largest_over_scale']:+.3e}), wall "
              f"{energy['exchange_wall']['largest_run_over_scale']:+.3e} "
              f"({energy['exchange_wall']['largest_over_scale']:+.3e}) K U / g")
        if row["phase"] == "stop":
            def levels(source: str) -> str:
                return ", ".join("-" if value is None else f"{value:.3f}"
                                 for value in energy[f"decay_times_in_gap_times_{source}"].values())

            def number(value) -> str:
                return "-" if value is None else f"{value:.3f}"
            print(f"{'':>15}  K / K(0) = e-2, e-4, e-6, e-8 at t U / g: run {levels('run')}, reference "
                  f"{levels('reference')}; tail rate {number(energy['tail_rate_in_gap_times_run'])} "
                  f"({number(energy['tail_rate_in_gap_times_reference'])}) U / g; X core > 0 from "
                  f"{number(energy['exchange_core_positive_from_in_gap_times_run'])} "
                  f"({number(energy['exchange_core_positive_from_in_gap_times_reference'])}) g / U, returning "
                  f"{energy['exchange_core_returned_over_steady_run']:.4f} "
                  f"({energy['exchange_core_returned_over_steady_reference']:.4f}) of the steady K")
    print(f"[micropolar_startup] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(FACTORS))
    run.add_argument("--phase", choices=("start", "stop"), default="start")
    run.add_argument("--device", default="1")
    run.add_argument("--time", type=float, default=None, help="seconds (default: START_TIMES, or the spin-down's own)")
    run.add_argument("--suffix", default="")
    run.add_argument("--any-device", action="store_true", help="do not check the card's uuid (another machine)")
    chapter.add_run_options(run)
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    return {"run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
