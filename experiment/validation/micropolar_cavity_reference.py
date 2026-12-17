"""
micropolar_cavity_reference.py - the lid-driven cavity of a micropolar fluid by finite differences (host, float64).

A second method, independent of the particle solver, for the cavity check of the micropolar terms on wall_boundary
crossing (claude/micropolar_crossing_report.md, T4): stream function psi, vorticity omega and microrotation w on a
uniform grid of nodes, second-order central differences, the wall vorticity by Jensen's formula, the Poisson equation
by a sine transform, explicit steps to the steady state. The model (nu = (mu + kappa) / rho, c = kappa / rho):

  d omega / dt + v . grad omega = nu lap omega - c lap w            omega = curl v,  lap psi = -omega
  Theta (d w / dt + v . grad w) = xi lap w + c (omega - 2 w)        w = 0 on the four walls

With w = omega / 2 the first line is the Newtonian equation with nu_inf = nu - c / 2. A Newtonian fluid is c = 0.
Unit square, lid at y = 1 moving with U = 1 in +x. Fields are indexed [x node, y node].

Ported from the branch v10-showcase (experiment/validation/micropolar_cavity_reference.py at a168da14): refine,
centre_line_velocities, extremum, measures, solve and extrapolate are unchanged; the cases' coefficients come from
micropolar_couette_reference.solver_parameters_from_design (the same formulas as the old design_parameters); the old
commands' comparison with the old particle runs and the lid table are left out.

  run       Cases on a sequence of grids (a finer grid starts from the coarser solution): the extrema of the centre
            lines per grid and extrapolated to zero spacing, the finest grid's fields as
            <out>/cavity_reference_<case>.npz and the numbers as <out>/cavity_reference.json.
  check     The fields of <out> against stored ones of the same cases (--stored: a folder with the old branch's
            cavity_reference_<case>.npz): the largest differences.

--reynolds R (run; default REYNOLDS = 400) sets nu_inf = U L / R, the Reynolds number on mu + kappa / 2; the other
coefficients follow from it as below. At 400 the files are those above; at any other value they are
<out>/cavity_reference_re<R>.json and <out>/cavity_reference_re<R>_<case>.npz. The faster solver on a graphics card
for several Reynolds numbers (the same discretization, three-stage Runge-Kutta steps) is micropolar_cavity_reynolds.py.

Cases: newtonian_far (nu_inf, Reynolds number 400 on mu + kappa / 2, which is 1000 on mu with kappa / mu = 3),
newtonian_wall (nu, Reynolds number 250), micropolar (kappa / mu = 3, l = L / 20, Theta = l^2, w = 0 on the walls)
and its variants, named micropolar[_l<N>][_no_inertia][_free_spin]: _l<N> sets l = L / N; _no_inertia lets
Theta -> 0; _free_spin lets the walls not hold w (its normal derivative is zero there instead); _lid_spin lets only
the lid hold w and _rest_spin only the three walls at rest.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from scipy.fft import dstn, idstn
from scipy.interpolate import RectBivariateSpline

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiment.validation.micropolar_couette_reference import solver_parameters_from_design      # noqa: E402

LID_SPEED = 1.0
REYNOLDS = 400.0                       # U L / nu_inf, nu_inf = (mu + kappa / 2) / rho
FAR_VISCOSITY = 1.0 / REYNOLDS         # nu_inf: Reynolds number 400 on mu + kappa / 2 (U = 1, L = 1)
COUPLING_RATIO = 3.0                   # kappa / mu


def case_parameters(case: str, reynolds: float = REYNOLDS) -> dict:
    """The coefficients of a case from its name (see the module text), at the Reynolds number on mu + kappa / 2."""
    far_viscosity = 1.0 / reynolds
    if case in ("newtonian_far", "newtonian_wall"):
        viscosity = far_viscosity if case == "newtonian_far" else float(
            solver_parameters_from_design(far_viscosity, COUPLING_RATIO, 1.0 / 20.0).viscosity)
        return {"viscosity": viscosity, "coupling": 0.0, "rotation": 0.0, "inertia": None, "length": None,
                "spin_equation": None, "spin_walls": None}
    words = case.split("_")
    if words[0] != "micropolar":
        raise ValueError(f"unknown case {case!r}")
    length, spin_equation, spin_walls, rest = 1.0 / 20.0, "full", "held", words[1:]
    while rest:
        if rest[0].startswith("l") and rest[0][1:].isdigit():
            length, rest = 1.0 / int(rest[0][1:]), rest[1:]
        elif rest[:2] == ["no", "inertia"]:
            spin_equation, rest = "no_inertia", rest[2:]
        elif rest[:2] in (["free", "spin"], ["lid", "spin"], ["rest", "spin"]):
            spin_walls, rest = rest[0], rest[2:]
        else:
            raise ValueError(f"unknown case {case!r}")
    solver = solver_parameters_from_design(far_viscosity, COUPLING_RATIO, length)
    return {"viscosity": solver.viscosity, "coupling": solver.coupling_coefficient,
            "rotation": solver.viscosity_rotation, "inertia": solver.micro_inertia,
            "length": length, "spin_equation": spin_equation, "spin_walls": spin_walls}


def refine(field: np.ndarray, resolution: int) -> np.ndarray:
    """A node field on a coarser grid, on the grid of the given resolution (bicubic)."""
    coarse = np.linspace(0.0, 1.0, field.shape[0])
    fine = np.linspace(0.0, 1.0, resolution + 1)
    return RectBivariateSpline(coarse, coarse, field, kx=3, ky=3)(fine, fine)


def centre_line_velocities(stream: np.ndarray) -> tuple:
    """u on the vertical centre line and v on the horizontal one, at the nodes (central differences)."""
    resolution = stream.shape[0] - 1
    spacing = 1.0 / resolution
    middle = resolution // 2
    horizontal_velocity = np.zeros(resolution + 1)
    horizontal_velocity[1:-1] = (stream[middle, 2:] - stream[middle, :-2]) / (2.0 * spacing)
    horizontal_velocity[-1] = LID_SPEED
    vertical_velocity = np.zeros(resolution + 1)
    vertical_velocity[1:-1] = -(stream[2:, middle] - stream[:-2, middle]) / (2.0 * spacing)
    return horizontal_velocity, vertical_velocity


def extremum(coordinate: np.ndarray, values: np.ndarray, kind: str) -> tuple:
    """The extremum of a centre line and its place, from the parabola through the three nodes around it."""
    interior = values[1:-1]
    index = 1 + int(np.argmin(interior) if kind == "min" else np.argmax(interior))
    left, centre, right = values[index - 1], values[index], values[index + 1]
    curvature = left - 2.0 * centre + right
    offset = 0.5 * (left - right) / curvature if curvature != 0.0 else 0.0
    spacing = coordinate[1] - coordinate[0]
    return float(centre - 0.25 * (left - right) * offset), float(coordinate[index] + offset * spacing)


def measures(stream: np.ndarray) -> dict:
    resolution = stream.shape[0] - 1
    spacing = 1.0 / resolution
    coordinate = np.linspace(0.0, 1.0, resolution + 1)
    horizontal_velocity, vertical_velocity = centre_line_velocities(stream)
    u_min, y_at_u_min = extremum(coordinate, horizontal_velocity, "min")
    v_max, x_at_v_max = extremum(coordinate, vertical_velocity, "max")
    v_min, x_at_v_min = extremum(coordinate, vertical_velocity, "min")
    # kinetic energy per unit density, (1/2) integral of |v|^2: interior nodes plus half the lid row
    velocity_x = (stream[1:-1, 2:] - stream[1:-1, :-2]) / (2.0 * spacing)
    velocity_y = -(stream[2:, 1:-1] - stream[:-2, 1:-1]) / (2.0 * spacing)
    kinetic_energy = 0.5 * float((velocity_x ** 2 + velocity_y ** 2).sum()) * spacing ** 2 \
        + 0.25 * LID_SPEED ** 2 * spacing
    return {"u_min": u_min, "y_at_u_min": y_at_u_min, "v_max": v_max, "x_at_v_max": x_at_v_max,
            "v_min": v_min, "x_at_v_min": x_at_v_min, "kinetic_energy": kinetic_energy,
            "stream_min": float(stream.min()),
            "coordinate": coordinate, "u": horizontal_velocity, "v": vertical_velocity}


def solve(resolution: int, parameters: dict, start: dict | None = None, end_time: float = 400.0,
          tolerance: float = 1e-7, window: float = 5.0, report=None) -> dict:
    """Explicit steps to the steady state: the three extrema of the centre lines change by less than the tolerance
    over a window of time, twice in a row."""
    spacing = 1.0 / resolution
    viscosity, coupling = parameters["viscosity"], parameters["coupling"]
    rotation, inertia = parameters["rotation"], parameters["inertia"]
    micropolar = coupling > 0.0
    no_inertia = micropolar and parameters["spin_equation"] == "no_inertia"
    free_spin = micropolar and parameters["spin_walls"] != "held"
    free_at_rest = micropolar and parameters["spin_walls"] in ("free", "lid")      # bottom and side walls
    free_at_lid = micropolar and parameters["spin_walls"] in ("free", "rest")
    index = np.arange(1, resolution)
    line = (2.0 * np.cos(np.pi * index / resolution) - 2.0) / spacing ** 2
    eigenvalue = line[:, None] + line[None, :]
    shape = (resolution + 1, resolution + 1)
    stream = np.zeros(shape)
    vorticity = np.zeros(shape) if start is None else refine(start["vorticity"], resolution)
    spin = np.zeros(shape) if start is None or not micropolar else refine(start["spin"], resolution)
    far_viscosity = viscosity - 0.5 * coupling
    step = min(0.2 * spacing ** 2 / viscosity, 0.8 * far_viscosity / LID_SPEED ** 2)
    if micropolar and not no_inertia:
        step = min(step, 0.2 * spacing ** 2 * inertia / rotation, 0.1 * inertia / (2.0 * coupling))
    if no_inertia and free_spin:
        raise ValueError("the case without spin inertia is written for walls that hold w only")

    def laplacian(field):
        return (field[2:, 1:-1] + field[:-2, 1:-1] + field[1:-1, 2:] + field[1:-1, :-2]
                - 4.0 * field[1:-1, 1:-1]) / spacing ** 2

    def update_stream_and_walls():
        stream[1:-1, 1:-1] = idstn(dstn(-vorticity[1:-1, 1:-1], type=1) / eigenvalue, type=1)
        scale = 1.0 / (2.0 * spacing ** 2)
        vorticity[1:-1, 0] = (stream[1:-1, 2] - 8.0 * stream[1:-1, 1]) * scale
        vorticity[1:-1, -1] = (stream[1:-1, -3] - 8.0 * stream[1:-1, -2]) * scale - 3.0 * LID_SPEED / spacing
        vorticity[0, 1:-1] = (stream[2, 1:-1] - 8.0 * stream[1, 1:-1]) * scale
        vorticity[-1, 1:-1] = (stream[-3, 1:-1] - 8.0 * stream[-2, 1:-1]) * scale
        # zero normal derivative of w at the walls that do not hold it, second order one-sided
        if free_at_rest:
            spin[1:-1, 0] = (4.0 * spin[1:-1, 1] - spin[1:-1, 2]) / 3.0
            spin[0, :-1] = (4.0 * spin[1, :-1] - spin[2, :-1]) / 3.0
            spin[-1, :-1] = (4.0 * spin[-2, :-1] - spin[-3, :-1]) / 3.0
        if free_at_lid:
            spin[1:-1, -1] = (4.0 * spin[1:-1, -2] - spin[1:-1, -3]) / 3.0

    time_now, steps, last, passes, change = 0.0, 0, None, 0, None
    steps_per_window = max(1, int(round(window / step)))
    started = time.time()
    steady = False
    while time_now < end_time:
        update_stream_and_walls()
        velocity_x = (stream[1:-1, 2:] - stream[1:-1, :-2]) / (2.0 * spacing)
        velocity_y = -(stream[2:, 1:-1] - stream[:-2, 1:-1]) / (2.0 * spacing)

        def advection(field):
            return (velocity_x * (field[2:, 1:-1] - field[:-2, 1:-1])
                    + velocity_y * (field[1:-1, 2:] - field[1:-1, :-2])) / (2.0 * spacing)

        rate = -advection(vorticity) + viscosity * laplacian(vorticity)
        if micropolar:
            rate -= coupling * laplacian(spin)
            if not no_inertia:
                spin_rate = -advection(spin) + (rotation * laplacian(spin) + coupling * (
                    vorticity[1:-1, 1:-1] - 2.0 * spin[1:-1, 1:-1])) / inertia
        vorticity[1:-1, 1:-1] += step * rate
        if micropolar:
            if no_inertia:
                spin[1:-1, 1:-1] = idstn(dstn(-coupling * vorticity[1:-1, 1:-1], type=1)
                                         / (rotation * eigenvalue - 2.0 * coupling), type=1)
            else:
                spin[1:-1, 1:-1] += step * spin_rate
        time_now += step
        steps += 1
        if not np.isfinite(vorticity[resolution // 2, resolution // 2]):
            raise FloatingPointError(f"the solution left the finite numbers at t = {time_now:.3f}")
        if steps % steps_per_window == 0:
            update_stream_and_walls()
            current = measures(stream)
            values = np.array([current["u_min"], current["v_max"], current["v_min"]])
            if last is not None:
                change = float(np.abs(values - last).max())
                passes = passes + 1 if change < tolerance else 0
                if report:
                    report(f"  n = {resolution}: t = {time_now:7.1f}  u_min {values[0]:+.6f}  v_max {values[1]:+.6f}  "
                           f"v_min {values[2]:+.6f}  change {change:.1e}  ({time.time() - started:.0f} s)")
                if passes >= 2:
                    steady = True
                    break
            last = values
    update_stream_and_walls()
    result = measures(stream)
    result.update({"resolution": resolution, "time": time_now, "steps": steps, "step": step, "steady": steady,
                   "last_change": change, "seconds": time.time() - started,
                   "stream": stream, "vorticity": vorticity, "spin": spin})
    if micropolar:
        # the microrotation against half the vorticity: where the two differ the fluid is stiffer than nu_inf
        interior = (slice(1, -1), slice(1, -1))
        result["spin_minus_half_vorticity_rms"] = float(np.sqrt(
            ((spin[interior] - 0.5 * vorticity[interior]) ** 2).mean()))
        result["half_vorticity_rms"] = float(np.sqrt(((0.5 * vorticity[interior]) ** 2).mean()))
    return result


def extrapolate(values: list, resolutions: list) -> dict:
    """Zero-spacing value from the two finest grids with the second order of the scheme, and the order the three
    finest grids show (None if their differences do not have one sign or the ratio is out of range)."""
    if len(values) < 2:
        return {"extrapolated": values[-1], "order": None}
    fine, finer = values[-2], values[-1]
    ratio = (resolutions[-1] / resolutions[-2]) ** 2
    result = {"extrapolated": finer + (finer - fine) / (ratio - 1.0), "order": None}
    if len(values) >= 3 and (values[-3] - fine) * (fine - finer) > 0.0:
        target = (values[-3] - fine) / (fine - finer)
        spacings = [1.0 / resolution for resolution in resolutions[-3:]]

        def mismatch(order):
            return ((spacings[0] ** order - spacings[1] ** order) / (spacings[1] ** order - spacings[2] ** order)
                    - target)
        orders = np.linspace(0.3, 6.0, 571)
        signs = np.sign([mismatch(order) for order in orders])
        crossing = np.nonzero(signs[1:] != signs[:-1])[0]
        if crossing.size:
            result["order"] = float(orders[crossing[0]] + 0.005)
    return result


EXTREMA = ("u_min", "y_at_u_min", "v_max", "x_at_v_max", "v_min", "x_at_v_min", "kinetic_energy", "stream_min")


def command_run(arguments) -> int:
    out = _REPO_ROOT / arguments.out
    out.mkdir(parents=True, exist_ok=True)
    resolutions = [int(value) for value in arguments.resolutions]
    default = arguments.reynolds == REYNOLDS
    tag = "" if default else f"_re{arguments.reynolds:g}"
    summary_path = out / f"cavity_reference{tag}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"cases": {}}
    for case in arguments.cases:
        parameters = case_parameters(case, arguments.reynolds)
        print(f"{case}: nu {parameters['viscosity']:g}, c {parameters['coupling']:g}, xi {parameters['rotation']:g}, "
              f"Theta {parameters['inertia']}", flush=True)
        grids, start = [], None
        for resolution in resolutions:
            result = solve(resolution, parameters, start=start, end_time=arguments.end_time,
                           tolerance=arguments.tolerance, report=print if arguments.verbose else None)
            print(f"  n = {resolution}: steady {result['steady']} at t = {result['time']:.1f} (last change "
                  f"{result['last_change']:.1e}), {result['steps']:,} steps, {result['seconds']:.0f} s: u_min "
                  f"{result['u_min']:+.6f} at y {result['y_at_u_min']:.4f}, v_max {result['v_max']:+.6f} at x "
                  f"{result['x_at_v_max']:.4f}, v_min {result['v_min']:+.6f} at x {result['x_at_v_min']:.4f}, psi_min "
                  f"{result['stream_min']:+.6f}", flush=True)
            start = result
            grids.append(result)
        entry = {"parameters": parameters, "resolutions": resolutions,
                 "grids": [{key: (value.tolist() if isinstance(value, np.ndarray) else value)
                            for key, value in grid.items() if key not in ("stream", "vorticity", "spin")}
                           for grid in grids]}
        entry["extrapolated"] = {key: extrapolate([grid[key] for grid in grids], resolutions) for key in EXTREMA}
        zero = entry["extrapolated"]
        print(f"  -> 0: u_min {zero['u_min']['extrapolated']:+.6f}, v_max {zero['v_max']['extrapolated']:+.6f}, v_min "
              f"{zero['v_min']['extrapolated']:+.6f}, psi_min {zero['stream_min']['extrapolated']:+.6f}", flush=True)
        np.savez_compressed(out / f"cavity_reference{tag}_{case}.npz", stream=grids[-1]["stream"].astype(np.float32),
                            vorticity=grids[-1]["vorticity"].astype(np.float32),
                            spin=grids[-1]["spin"].astype(np.float32))
        summary["cases"][case] = entry
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    return 0


def command_check(arguments) -> int:
    out, stored = _REPO_ROOT / arguments.out, pathlib.Path(arguments.stored)
    worst = 0.0
    for path in sorted(out.glob("cavity_reference_*.npz")):
        other = stored / path.name
        if not other.exists():
            print(f"{path.name}: no stored fields", flush=True)
            continue
        with np.load(path) as mine, np.load(other) as theirs:
            differences = {name: float(np.abs(mine[name][1:-1, 1:-1].astype(np.float64)
                                              - theirs[name][1:-1, 1:-1].astype(np.float64)).max())
                           for name in ("stream", "vorticity", "spin")}
            scales = {name: float(np.abs(theirs[name][1:-1, 1:-1]).max()) for name in differences}
        worst = max(worst, differences["stream"])
        print(f"{path.name}: largest difference of the interior nodes, stream {differences['stream']:.2e} (of "
              f"{scales['stream']:.3f}), vorticity {differences['vorticity']:.2e} (of {scales['vorticity']:.1f}), spin "
              f"{differences['spin']:.2e} (of {scales['spin']:.1f})", flush=True)
    return 0 if worst < 1e-5 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--cases", nargs="+", default=["newtonian_far", "micropolar"])
    run.add_argument("--reynolds", type=float, default=REYNOLDS,
                     help="U L / nu_inf with nu_inf = (mu + kappa / 2) / rho (default 400)")
    run.add_argument("--resolutions", nargs="+", default=["128", "192", "256"])
    run.add_argument("--end-time", type=float, default=400.0)
    run.add_argument("--tolerance", type=float, default=1e-7)
    run.add_argument("--out", default="claude/micropolar_crossing/cavity_reference")
    run.add_argument("--verbose", action="store_true")
    check = commands.add_parser("check")
    check.add_argument("--out", default="claude/micropolar_crossing/cavity_reference")
    check.add_argument("--stored", required=True)
    arguments = parser.parse_args()
    return {"run": command_run, "check": command_check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
