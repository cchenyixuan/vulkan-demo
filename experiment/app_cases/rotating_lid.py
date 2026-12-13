"""
rotating_lid.py - thesis chapter 7, case A: vortex breakdown in a closed cylinder with a rotating end wall
(Escudier 1984), on wall_boundary crossing with analytic primitives.

Setting: radius R = 1, height H = 2 (H / R = 2), the lid z = 0 turning at Omega = 1 about z (body 1), the side
wall r = R (body 0) and the top lid z = H (body 2) at rest; Re = Omega R^2 / nu; from rest, the lid started at
t = 0; c0 = 10 Omega R. Micropolar runs: kappa / mu = 3, l given, j = l^2, w(0) = 0, Re on (mu + kappa / 2); the
walls no-spin, or the lid `follow` (w_b = Omega e_z) with the other two no-spin.

    cases     cases/app_cases/rotating_lid_<name>/
    run       one run -> logs/app_cases/rotating_lid/<label>/ (common.run_case): series.jsonl (every 1 / Omega),
              fields/ (means over 10 / Omega: the azimuthal means on the (r, z) grid, psi, v_z on the axis, the
              azimuthal modes of u_z at z = 0.5, 1, 1.5), blocks/ (means over 50 / Omega), final.npz, slab.npz
    smoke     the checks of a smoke run: the wall velocities the fluid's own profiles extrapolate to, the counters
    analyse   the measures of a run's last block -> <run>/analysis.json
    table     claude/app_cases/rotating_lid.json

Series: energy (kinetic + spin), the fluid's angular momentum L_z, the torque on the fluid from each body
(torque_lid, torque_side, torque_top: the wall shear stress -(mu + kappa) d u_theta / d s from a quadratic through
the wall's own velocity over the 4 cells beside the wall; micropolar: plus the couple -gamma d w_z / d s), their sum,
max |v|, the particle count, the largest density error, max |w|.

The lid's torque diverges logarithmically at the edge where the turning lid meets the side wall at rest (the
velocity jumps there); `torque_lid_inner` leaves out the rings within h of the side wall, `torque_side_upper` the
side wall's cells within h of the lid. Convergence (blocks of 50 / Omega): the block means of the lid's torque and
of the energy within 0.2 %, the stagnation points on the axis within 0.005 R, twice in a row; at least 300 / Omega,
at most 1000 / Omega.

Stagnation points: the zeros of the block's mean v_z(0, z) (linear moving least squares on the axis) between h
and H - h; a bubble is the region of reversed psi beside the axis between two of them.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.app_cases import common                                                     # noqa: E402

TOOL = "rotating_lid"
RADIUS, HEIGHT, OMEGA = 1.0, 2.0, 1.0
# name -> (Reynolds number, R / dx, l / R or None for the Newtonian fluid, the lid's micro_rotation)
RUNS = {
    "re1854_n048": (1854, 48, None, "zero"),                    # A4
    "re1854_n064": (1854, 64, None, "zero"),                    # A1
    "re1854_n096": (1854, 96, None, "zero"),                    # A2
    "re1854_n128": (1854, 128, None, "zero"),                   # A3
    "re1492_n064": (1492, 64, None, "zero"),                    # A5
    "re1492_n096": (1492, 96, None, "zero"),                    # A6
    "re1000_n064": (1000, 64, None, "zero"),                    # A7
    "re1854_n064_mp": (1854, 64, 1.0 / 12.0, "zero"),           # A8
    "re1854_n096_mp": (1854, 96, 1.0 / 12.0, "zero"),           # A9
    "re1854_n096_mp_follow": (1854, 96, 1.0 / 12.0, "follow"),  # the first plan's A10 (not run)
    "re1854_n064_mp_follow": (1854, 64, 1.0 / 12.0, "follow"),  # A10 (l / dx = 5.3)
    "re1800_n064": (1800, 64, None, "zero"),                    # A11 (optional)
    "smoke_n032": (1854, 32, None, "zero"),                     # S1
    "smoke_n032_mp_follow": (1854, 32, 1.0 / 6.0, "follow"),    # S3
}
# the four stagnation points at Re = 1854, H / R = 2 (in R; as quoted in Mittal, Dutta & Fischer 2019, table 1; which
# lid the distances are measured from is to be confirmed against the papers)
REFERENCES = {
    "Escudier 1984 (experiment)": (0.42, 0.74, 1.04, 1.18),
    "Sotiropoulos & Ventikos 2001": (0.42, 0.772, 0.928, 1.09),
    "Mittal, Dutta & Fischer 2019": (0.4224, 0.7748, 0.9609, 1.1191),
}
MODE_HEIGHTS = (0.5, 1.0, 1.5)


def parameters(name: str) -> dict:
    reynolds, resolution, length, lid_rotation = RUNS[name]
    spacing = RADIUS / resolution
    far_viscosity = OMEGA * RADIUS ** 2 / reynolds
    p = {"name": name, "reynolds": reynolds, "resolution": resolution, "lid_rotation": lid_rotation,
         "far_viscosity": far_viscosity}
    p.update(common.discretisation(spacing, OMEGA * RADIUS))
    p.update(common.material_parameters(far_viscosity, None if length is None else length * RADIUS))
    p["cadence"], p["cadences_per_sample"] = common.sample_plan(1.0 / OMEGA, p["timestep"])
    return p


def case_directory(name: str) -> pathlib.Path:
    return common.CASES / f"{TOOL}_{name}"


def command_cases(arguments) -> int:
    for name in RUNS:
        p = parameters(name)
        reach = 2.0 * p["support"]
        micropolar = p["kind"] == "micropolar"
        title = (f"rotating-lid cylinder {name}, Re = {p['reynolds']}, R / dx = {p['resolution']}"
                 + (f", micropolar l = {p['length']:g} (the lid {p['lid_rotation']})" if micropolar else ""))
        description = (
            f"# A closed cylinder of radius {RADIUS} and height {HEIGHT}; the lid z = 0 turns about z at Omega = {OMEGA}\n"
            f"# (body 1), the side wall (body 0) and the top lid (body 2) are at rest. Re = Omega R^2 / nu = "
            f"{p['reynolds']}\n# (nu = {p['far_viscosity']!r}"
            + (f"; micropolar: nu = {p['viscosity']!r}, nu_t = {p['viscosity_transfer']!r}, xi = "
               f"{p['viscosity_rotation']!r},\n# Theta = {p['micro_inertia']!r}" if micropolar else "") + ").")
        spin = ", micro_rotation: follow" if p["lid_rotation"] == "follow" else (", micro_rotation: 0" if micropolar
                                                                              else "")
        primitives = [
            f"{{type: cylinder, name: side, centre: [0.0, 0.0, 0.0], radius: {RADIUS!r}, fluid: inside, "
            f"axis: [0.0, 0.0, 1.0], body: 0}}",
            "{type: half_space, name: lid, point: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], body: 1}",
            f"{{type: half_space, name: top, point: [0.0, 0.0, {HEIGHT!r}], normal: [0.0, 0.0, -1.0], body: 2}}",
        ]
        bodies = [
            "{name: side wall, velocity: [0.0, 0.0, 0.0]}",
            f"{{name: rotating lid, velocity: [0.0, 0.0, 0.0], angular_velocity: [0.0, 0.0, {OMEGA!r}], "
            f"centre: [0.0, 0.0, 0.0]{spin}}}",
            "{name: top lid, velocity: [0.0, 0.0, 0.0]}",
        ]
        files = common.case_files(TOOL, title, description, p, primitives, bodies,
                                  [-RADIUS - reach, -RADIUS - reach, -reach],
                                  [RADIUS + reach, RADIUS + reach, HEIGHT + reach])
        common.write_case(case_directory(name), files)
        print(f"[{TOOL}] {case_directory(name).relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt "
              f"{p['timestep']:g}, a sample every {p['cadences_per_sample']} x {p['cadence']} steps", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ measures
def wall_torques(means: dict, grid: common.MeridionalGrid, p: dict) -> dict:
    """The torque about z on the fluid from each wall, per unit density (module docstring)."""
    bins = common.WALL_FIT_BINS
    micropolar = p["kind"] == "micropolar"
    viscosity = p["wall_viscosity"]
    ring = math.pi * (grid.radial_edges[1:] ** 2 - grid.radial_edges[:-1] ** 2)
    band = 2.0 * math.pi * RADIUS * np.diff(grid.axial_edges)
    count, velocity = means["count"], means["azimuthal_velocity"]
    radius, height = means["radius"], means["height"]
    lid_spin = OMEGA if p["lid_rotation"] == "follow" else 0.0
    walls = {
        # name: (wall distance, velocity, wall velocity, count, spin's wall value, lever arm, area) as (rows, lines)
        "lid": (height[:, :bins].T, velocity[:, :bins].T, OMEGA * radius[:, :bins].T, count[:, :bins].T, lid_spin,
                grid.radial_centres, ring, lambda field: field[:, :bins].T),
        "top": (HEIGHT - height[:, :-bins - 1:-1].T, velocity[:, :-bins - 1:-1].T, 0.0, count[:, :-bins - 1:-1].T, 0.0,
                grid.radial_centres, ring, lambda field: field[:, :-bins - 1:-1].T),
        "side": (RADIUS - radius[:-bins - 1:-1, :], velocity[:-bins - 1:-1, :], 0.0, count[:-bins - 1:-1, :], 0.0,
                 np.full(grid.axial_bins, RADIUS), band, lambda field: field[:-bins - 1:-1, :]),
    }
    out = {}
    lines = {}
    for name, (distance, values, wall_value, filled, spin_value, arm, area, rows) in walls.items():
        shear = -viscosity * common.wall_derivative(distance, values, wall_value, filled)
        moment = shear * arm * area
        if micropolar:
            couple = -p["viscosity_rotation"] * common.wall_derivative(distance, rows(means["axial_spin"]),
                                                                        spin_value, filled) * area
            out[f"couple_{name}"] = float(couple.sum())
            moment = moment + couple
        out[f"torque_{name}"] = float(moment.sum())
        lines[name] = moment
    out["torque_sum"] = out["torque_lid"] + out["torque_top"] + out["torque_side"]
    out["torque_lid_inner"] = float(lines["lid"][grid.radial_edges[1:] <= RADIUS - p["support"] + 1e-9].sum())
    out["torque_side_upper"] = float(lines["side"][grid.axial_edges[:-1] >= p["support"] - 1e-9].sum())
    return out


def stagnation_points(heights: np.ndarray, axis_velocity: np.ndarray, margin: float) -> list:
    chosen = (heights >= margin) & (heights <= HEIGHT - margin)
    return common.zero_crossings(heights[chosen], axis_velocity[chosen])


def bubbles(grid: common.MeridionalGrid, stream: np.ndarray, heights: np.ndarray, axis_velocity: np.ndarray,
            points: list) -> list:
    """The regions of reversed flow on the axis between consecutive stagnation points: {"lower", "upper" (z), the
    largest radius of the reversed psi beside the axis, the extreme psi inside}."""
    main_sign = np.sign(stream[np.unravel_index(int(np.argmax(np.abs(stream))), stream.shape)])
    found = []
    for lower, upper in zip(points[:-1], points[1:]):
        middle = 0.5 * (lower + upper)
        axis_sign = np.sign(np.interp(middle, heights, axis_velocity))
        # the main cell's psi has the sign of the axis velocity (psi = int r u_z dr starts at the axis)
        outer_sign = np.sign(np.interp(0.5 * (points[0] + grid.axial_edges[0]), heights, axis_velocity)) or main_sign
        if axis_sign == outer_sign:
            continue
        rows = np.nonzero((grid.axial_centres > lower) & (grid.axial_centres < upper))[0]
        largest_radius, extreme = 0.0, 0.0
        for row in rows:
            column = stream[:, row] * axis_sign
            edge = 2                                            # the first cell's psi is three particles a sample
            if column[edge] <= 0.0:
                continue
            while edge + 1 < column.size and column[edge + 1] > 0.0:
                edge += 1
            reach = grid.radial_edges[edge]
            if edge + 1 < column.size:
                reach += (grid.radial_edges[edge + 1] - grid.radial_edges[edge]) * column[edge] \
                    / (column[edge] - column[edge + 1])
            largest_radius = max(largest_radius, float(reach))
            extreme = max(extreme, float(column[1:edge + 1].max()))
        found.append({"lower": float(lower), "upper": float(upper), "radius": largest_radius,
                      "stream_extreme": float(axis_sign * extreme)})
    return found


def specification(name: str) -> common.RunSpecification:
    p = parameters(name)
    grid = common.MeridionalGrid(0.0, RADIUS, 0.0, HEIGHT, p["spacing"])
    heights = np.linspace(0.0, HEIGHT, 401)

    def sample_measures(state: dict, means: dict) -> dict:
        return wall_torques(means, grid, p)

    def block_measures(means: dict, stream: np.ndarray, axis: np.ndarray) -> dict:
        points = stagnation_points(heights, axis, p["support"])
        return {"stagnation_points": points, "bubbles": bubbles(grid, stream, heights, axis, points),
                "stream_extreme": float(stream[np.unravel_index(int(np.argmax(np.abs(stream))), stream.shape)])}

    return common.RunSpecification(
        tool=TOOL, name=name, case_directory=case_directory(name), parameters=p, grid=grid,
        fluid_volume=math.pi * RADIUS ** 2 * HEIGHT, time_unit=1.0 / OMEGA, sample_time=1.0, window_samples=10,
        block_windows=5, minimum_time=300.0, maximum_time=1000.0,
        criteria=(("torque_lid", "relative", 0.002), ("energy", "relative", 0.002),
                  ("stagnation_points", "absolute", 0.005 * RADIUS)),
        sample_measures=sample_measures, block_measures=block_measures, axis_heights=heights,
        mode_heights=MODE_HEIGHTS, largest_speed=OMEGA * RADIUS)


def command_run(arguments) -> int:
    return common.run_case(specification(arguments.name), arguments)


def load_fields(path: pathlib.Path) -> dict:
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def command_smoke(arguments) -> int:
    """The smoke checks on a run's last window: the wall velocities (and the lid's micro-rotation) the fluid's own
    profiles extrapolate to, the body table's wall velocity on the lid, the counters."""
    os_environment_delta()
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils import wall_geometry_v7

    directory = common.run_directory(TOOL, arguments.label)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    fields = load_fields(sorted((directory / "fields").glob("w*.npz"))[-1])
    bins = common.WALL_FIT_BINS
    count, velocity, radius, height = (fields[key] for key in ("count", "azimuthal_velocity", "radius", "height"))
    inner = fields["radial_edges"][1:] <= RADIUS - p["support"] + 1e-9
    outer_rings = inner & (fields["radial_edges"][:-1] >= 0.25 * RADIUS)
    lid = common.wall_extrapolation(height[:, :bins].T, velocity[:, :bins].T, count[:, :bins].T)
    lid_error = np.abs(lid / (OMEGA * 0.5 * (fields["radial_edges"][1:] + fields["radial_edges"][:-1])) - 1.0)
    top = common.wall_extrapolation(HEIGHT - height[:, :-bins - 1:-1].T, velocity[:, :-bins - 1:-1].T,
                                    count[:, :-bins - 1:-1].T)
    side = common.wall_extrapolation(RADIUS - radius[:-bins - 1:-1, :], velocity[:-bins - 1:-1, :],
                                     count[:-bins - 1:-1, :])
    middle = (fields["axial_edges"][:-1] >= p["support"] - 1e-9) & (fields["axial_edges"][1:] <= HEIGHT - p["support"] + 1e-9)
    report = {"label": arguments.label,
              "lid_velocity_relative_error_maximum": float(np.nanmax(lid_error[outer_rings])),
              "top_velocity_over_wall_speed_maximum": float(np.nanmax(np.abs(top[inner])) / (OMEGA * RADIUS)),
              "side_velocity_over_wall_speed_maximum": float(np.nanmax(np.abs(side[middle])) / (OMEGA * RADIUS))}
    if p["kind"] == "micropolar":
        spin = common.wall_extrapolation(height[:, :bins].T, fields["axial_spin"][:, :bins].T, count[:, :bins].T)
        report["lid_spin_over_omega"] = [float(np.nanmin(spin[outer_rings]) / OMEGA),
                                         float(np.nanmax(spin[outer_rings]) / OMEGA)]
    # the body table's wall velocity at points of the lid, against Omega x r
    case = load_case_v7(case_directory(summary["run"]) / "case.yaml")
    geometry = case.numerics.wall_crossing.geometry
    generator = np.random.default_rng(1)
    points = np.column_stack([generator.uniform(-1, 1, 2000), generator.uniform(-1, 1, 2000), np.zeros(2000)])
    points = points[np.hypot(points[:, 0], points[:, 1]) < RADIUS]
    table = wall_geometry_v7.body_velocity(geometry, np.ones(points.shape[0], dtype=np.int64), points)
    exact = np.cross(np.array([0.0, 0.0, OMEGA]), points)
    report["body_table_lid_velocity_error_maximum"] = float(np.abs(table - exact).max())
    rest = wall_geometry_v7.body_velocity(geometry, np.concatenate([np.zeros(10, dtype=np.int64),
                                                                    np.full(10, 2, dtype=np.int64)]), points[:20])
    report["body_table_rest_velocity_maximum"] = float(np.abs(rest).max())
    rows = common.read_series(directory)
    last = rows[-1]
    report.update(alive=last["alive"], particles=summary["particles"], end_reason=summary["end_reason"],
                  speed_maximum_over_sound=max(row["speed_maximum"] for row in rows) / p["sound"],
                  density_error_maximum=max(row["density_error_maximum"] for row in rows),
                  gradient_fallbacks=last["gradient_fallbacks"], correction_fallbacks=last["correction_fallbacks"],
                  overflow=last["overflow"],
                  torques={key: last[key] for key in last if key.startswith(("torque_", "couple_"))},
                  angular_momentum=last["angular_momentum"], steps_per_second=last["steps_per_second"])
    (directory / "smoke.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


def os_environment_delta() -> None:
    import os
    os.environ["V7_DELTA_DENSITY"] = "1"


def analyse(directory: pathlib.Path) -> dict:
    """The measures of a run's last block (the mean over 50 / Omega)."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    block = common.last_block(directory)
    if block is None:
        return {"name": summary["name"], "parameters": p, "end_reason": summary["end_reason"], "block": None}
    grid = common.MeridionalGrid(0.0, RADIUS, 0.0, HEIGHT, p["spacing"])
    heights, axis, stream = block["axis_heights"], block["axis_velocity"], block["stream_function"]
    points = stagnation_points(heights, axis, p["support"])
    rows = common.read_series(directory)
    block_rows = [row for row in rows if row["step"] > int(block["step"]) - summary["sample_steps"]
                  * summary["window_samples"] * summary["block_windows"] and row["step"] <= int(block["step"])]

    def mean(key: str) -> float:
        return float(np.mean([row[key] for row in block_rows]))

    times = np.array([row["time"] for row in block_rows])
    momentum = np.array([row["angular_momentum"] for row in block_rows])
    momentum_rate = float(np.polyfit(times, momentum, 1)[0]) if times.size > 1 else float("nan")
    torque_lid = mean("torque_lid")
    asymmetry = np.array([row["asymmetry"] for row in block_rows])
    result = {
        "name": summary["name"], "parameters": p, "particles": summary["particles"], "devices": summary["devices"],
        "end_reason": summary["end_reason"], "converged_at": summary["converged_at"],
        "time_units": summary["time_units"], "block_end": float(block["time"]) * OMEGA, "samples": int(block["samples"]),
        "stagnation_points_from_rotating_lid": points,
        "stagnation_points_from_stationary_lid": [HEIGHT - point for point in points][::-1],
        "bubbles": bubbles(grid, stream, heights, axis, points),
        "axis_velocity_extremes": [float(axis.min()), float(axis.max())],
        "stream_extreme": float(stream[np.unravel_index(int(np.argmax(np.abs(stream))), stream.shape)]),
        "energy": mean("energy"), "angular_momentum": mean("angular_momentum"),
        "torque_lid": torque_lid, "torque_side": mean("torque_side"), "torque_top": mean("torque_top"),
        "torque_lid_inner": mean("torque_lid_inner"), "torque_side_upper": mean("torque_side_upper"),
        "torque_sum_over_lid": mean("torque_sum") / torque_lid,
        "angular_momentum_rate_over_lid": momentum_rate / torque_lid,
        # the lid's torque in the usual form 2 M / (rho Omega^2 R^5) (per unit density here)
        "torque_coefficient": 2.0 * torque_lid / (OMEGA ** 2 * RADIUS ** 5),
        "asymmetry_instant_mean": asymmetry.mean(axis=0).tolist(),
        "asymmetry_of_mean_field": common.mode_ratios(block["modes"], block["radial_edges"]).tolist(),
        # the modes' amplitudes of the block's mean u_z over Omega R: [plane][m], m = 0 .. 4
        "mode_amplitudes_of_mean_field": (common.mode_amplitudes(block["modes"], block["radial_edges"])
                                          / (OMEGA * RADIUS)).tolist(),
        "mode_heights": list(MODE_HEIGHTS),
        "speed_maximum": max(row["speed_maximum"] for row in rows),
        "density_error_maximum": max(row["density_error_maximum"] for row in rows),
        "gradient_fallbacks": rows[-1]["gradient_fallbacks"], "steps_per_second": summary["steps_per_second"],
        "comparisons": summary["comparisons"][-2:],
    }
    if p["kind"] == "micropolar":
        result.update(spin_energy=mean("spin_energy"), spin_maximum=max(row["spin_maximum"] for row in rows),
                      couple_lid=mean("couple_lid"))
    return result


def command_analyse(arguments) -> int:
    directory = common.run_directory(TOOL, arguments.label)
    result = analyse(directory)
    (directory / "analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("parameters", "comparisons")},
                     indent=1))
    return 0


def command_table(arguments) -> int:
    rows = {}
    for directory in sorted((common.LOGS / TOOL).glob("*")):
        if not (directory / "summary.json").exists() or directory.name.startswith("smoke") \
                or directory.name.endswith(("_timing", "_resume")):
            continue
        rows[directory.name] = analyse(directory)
    common.TABLES.mkdir(parents=True, exist_ok=True)
    path = common.TABLES / "rotating_lid.json"
    path.write_text(json.dumps({"references": REFERENCES, "height": HEIGHT, "runs": rows}, indent=1),
                    encoding="utf-8", newline="\n")
    for label, row in rows.items():
        if row.get("block") is None and "stagnation_points_from_rotating_lid" not in row:
            print(f"{label:>24}: no complete block ({row['end_reason']})")
            continue
        p = row["parameters"]
        points = ", ".join(f"{value:.4f}" for value in row["stagnation_points_from_stationary_lid"]) or "none"
        sizes = "; ".join(f"z {HEIGHT - bubble['upper']:.3f}-{HEIGHT - bubble['lower']:.3f} r {bubble['radius']:.3f} "
                          f"psi {bubble['stream_extreme']:+.2e}" for bubble in row["bubbles"][::-1]) or "none"
        print(f"{label:>24}: Re {p['reynolds']}, R/dx {p['resolution']}, t = {row['time_units']:.0f} "
              f"({row['end_reason']}); stagnation points from the stationary lid: {points}; bubbles: {sizes}; "
              f"torque sum / lid {row['torque_sum_over_lid']:+.3f}, dL/dt / lid "
              f"{row['angular_momentum_rate_over_lid']:+.4f}; asymmetry of the mean field (m = 1..4 at z = 1) "
              + ", ".join(f"{value:.1e}" for value in row["asymmetry_of_mean_field"][1]))
    print(f"[{TOOL}] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(RUNS))
    common.add_run_options(run)
    for name in ("smoke", "analyse"):
        sub = commands.add_parser(name)
        sub.add_argument("--label", required=True)
    commands.add_parser("table")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "smoke": command_smoke, "analyse": command_analyse,
            "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
