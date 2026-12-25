"""
micropolar_cavity.py - T4 of claude/micropolar_crossing_report.md: the lid-driven cavity of a micropolar fluid on
wall_boundary crossing against the finite-difference solution (experiment/validation/micropolar_cavity_reference.py).

Setting: the 250^2 cavity of the general geometry tests (cases/general_geometry/cavity_2d_n250_box_half_spaces: four
half-spaces at +-0.502, so the side is L = 1.004 with dx = 0.004; its particles, numerics and capacities), kappa / mu =
3, l = L / 20, Theta = l^2, w_b = 0 on the four walls, Reynolds number 1000 on mu (400 on mu + kappa / 2, 250 on
mu + kappa). The coefficients are set for the side L, so the run is the unit cavity of the reference exactly in x / L,
v / U and w L / U. The Newtonian control is the same build with nu = (mu + kappa / 2) / rho and c = 0.

    cases   the case files cases/micropolar_crossing/cavity_<name>/
    run     one run from rest; every sample the centre lines u(y) at x = L / 2 and v(x) at y = L / 2 with w on both,
            by a quadratic moving-least-squares fit of the particles around each point; their time mean over the
            last tenth of the time
    table   claude/micropolar_crossing/cavity_<tag>.csv / .json: the extrema of the centre lines against the
            reference's (extrapolated to zero spacing), the lines against the reference's finest grid, the run on
            two cards against the run on one (the 250^2 runs)

The 1000^2 runs (2026-12-18; mp_n1000, newtonian_n1000: the cavity of cases/general_geometry/cavity_2d_n1000_box_half_
spaces, 1001^2 particles, walls at +-0.5005, L = 1.001, h = 5 dx; the coefficients by the same rule as at 250^2):

    steady     one run from the last state of a 250^2 run (--initial-state: its state.npz with positions,
               velocities, micro-rotation and density, mapped onto the 1000^2 particles by a quadratic least-squares
               fit of the INITIAL_NEIGHBOURS nearest particles, coordinates scaled by the ratio of the sides) or from
               rest; u_min, v_max, v_min and the kinetic energy every --sample (L / U, at the nearest defrag step),
               the largest density error and the kinetic energy at every defrag up to TRANSIENT_DENSE (then at
               the samples); stops when the four quantities'
               means over [T - 2 w, T - w] and [T - w, T] (w = --window) differ by less than --tolerance
               (relative) with T >= --minimum-time, or at --largest-time; the centre lines are the time mean over
               [T - w, T]; the last state is kept as <run>/state.npz (with the density)
    table-n1000  claude/micropolar_crossing/cavity_n1000.json: the rows of cavity_round1.json for the 1000^2 runs,
               against the refined reference (cavity_reference_re400_fine.json), with the cards, the step rate, the
               initial state, the time the criterion was met and the series
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.validation import micropolar_cavity_reference as reference                    # noqa: E402
from experiment.validation.micropolar_couette_reference import solver_parameters_from_design  # noqa: E402
from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402

CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
OUT_ROOT = chapter.LOGS / "cavity"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
REFERENCE = TABLES / "cavity_reference"
# resolution -> the base case cases/general_geometry/cavity_2d_n<resolution>_box_half_spaces: the four half-spaces at
# +-wall (the side L = 2 wall), the particle spacing and the pool
GEOMETRIES = {250: {"wall": 0.502, "spacing": 0.004, "pool": 85760},
              500: {"wall": 0.501, "spacing": 0.002, "pool": 314624},
              1000: {"wall": 0.5005, "spacing": 0.001, "pool": 1203584}}
WALL = GEOMETRIES[250]["wall"]             # the four half-spaces of the base case (250^2)
SIDE = 2.0 * WALL
SPACING = GEOMETRIES[250]["spacing"]
LID_SPEED = 1.0
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}
# name -> the reference's case
RUNS = {"mp_n250": "micropolar", "newtonian_n250": "newtonian_far",
        "mp_n1000": "micropolar", "newtonian_n1000": "newtonian_far",
        # the level between them (2026-12-25, claude/momentum_balance_report.md): run with steady, as the 1000^2 runs
        "mp_n500": "micropolar", "newtonian_n500": "newtonian_far"}
SAMPLE_COORDINATES = np.arange(0.01, 0.99 + 1e-9, 0.002)          # along a centre line, in units of L
FIT_RADIUS = 4.0 * SPACING
INITIAL_NEIGHBOURS = 24                    # the fit that maps a 250^2 state onto the 1000^2 particles
FINE_REFERENCE = "cavity_reference_re400_fine"                 # the refined reference (micropolar_cavity_reynolds.py)
TRANSIENT_DENSE = 2.0                      # L / U: the steady run reads the state at every defrag step up to this time
NOISE_BLOCKS = 5                           # blocks per window for the noise of a window's mean (steady --noise-floor)


def geometry_of(name: str) -> dict:
    """The run's cavity: resolution, wall, side, spacing, support (5 dx), particle radius, pool, fit radius (4 dx)."""
    resolution = int(name.rsplit("_n", 1)[1])
    base = GEOMETRIES[resolution]
    return {"resolution": resolution, "wall": base["wall"], "side": 2.0 * base["wall"], "spacing": base["spacing"],
            "support": 5.0 * base["spacing"], "radius": 0.5 * base["spacing"], "pool": base["pool"],
            "fit_radius": 4.0 * base["spacing"]}


def parameters(name: str) -> dict:
    """The run's coefficients: the reference case's, for the side L (lengths x L, viscosities x U L)."""
    unit = reference.case_parameters(RUNS[name])
    geometry = geometry_of(name)
    side = geometry["side"]
    scale = LID_SPEED * side
    p = {"name": name, "reference_case": RUNS[name], "side": side, "spacing": geometry["spacing"],
         "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR,
         "viscosity": unit["viscosity"] * scale, "coupling": unit["coupling"] * scale}
    if unit["coupling"] > 0.0:
        solver = solver_parameters_from_design(reference.FAR_VISCOSITY * scale, reference.COUPLING_RATIO,
                                               unit["length"] * side)
        p.update(kind="micropolar", viscosity_transfer=solver.viscosity_transfer,
                 viscosity_rotation=solver.viscosity_rotation, micro_inertia=solver.micro_inertia,
                 length=unit["length"] * side)
        assert abs(solver.viscosity - p["viscosity"]) < 1e-15 and abs(solver.coupling_coefficient
                                                                      - p["coupling"]) < 1e-15
    else:
        # the control: c = 0 on the same build; xi and Theta of the micropolar run (w stays 0)
        solver = solver_parameters_from_design(reference.FAR_VISCOSITY * scale, reference.COUPLING_RATIO,
                                               side / 20.0)
        p.update(kind="newtonian", viscosity_transfer=-p["viscosity"], viscosity_rotation=solver.viscosity_rotation,
                 micro_inertia=solver.micro_inertia, length=None)
    return p


CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_cavity.py cases (claude/micropolar_crossing_report.md, T4):
# {title}. The {resolution}^2 cavity of cases/general_geometry/cavity_2d_n{resolution}_box_half_spaces (its particles, numerics and
# capacities; side L = {side!r}, lid U = 1 in +x) with nu = {viscosity!r}, nu_t = {viscosity_transfer!r}
# (c = {coupling!r}), xi = {viscosity_rotation!r}, Theta = {micro_inertia!r}: Reynolds number 1000 on mu, 400 on
# mu + kappa / 2; w_b = 0 on the four walls.

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 2
  h: {support:.6f}
  particle_radius: {radius:.6f}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: 100
  power: 7
  cfl: 0.15
  gravity: [0.0, 0.0, 0.0]
  micropolar:
    enabled: true
    micro_inertia: {micro_inertia!r}
    initial: zero

numerics:
  use_density_diffusion: true
  delta_coefficient: 0.1
  use_kcg_correction: true
  regularization:
    xi: 0.001
    det_threshold: 1.0e-4
    frobenius_max: 10.0
  epsilon_squared_factor: {epsilon_squared_factor!r}
  use_pst: true
  pst_main: 0.1
  pst_anti: 0.0005
  defrag_enabled: true
  defrag_cadence: 1000
  wall_boundary: crossing
  volume_constraint:
    enabled: true
  wall_crossing:
    geometry:
      primitives:
        - {{type: half_space, name: left, point: [-{wall!r}, 0.0], normal: [1, 0.0]}}
        - {{type: half_space, name: right, point: [{wall!r}, 0.0], normal: [-1, 0.0]}}
        - {{type: half_space, name: bottom, point: [0.0, -{wall!r}], normal: [0.0, 1]}}
        - {{type: half_space, name: lid, point: [0.0, {wall!r}], normal: [0.0, -1], body: 1}}
      bodies:
        - {{name: fixed, velocity: [0.0, 0.0]}}
        - {{name: lid, velocity: [1, 0.0]}}

capacities:
  pool_size: {pool}
  max_per_voxel: 96
  max_incoming: 16
  workgroup: 128

material_library: materials.yaml

geometry:
  frame: ../../lid_driven_cavity_2d_n{resolution}/frame.obj
  particles:
    - {{file: ../../lid_driven_cavity_2d_n{resolution}/domain.obj,   material: cavity_fluid}}
    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall.obj,     material: cavity_wall}}
    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall_top.obj, material: cavity_lid}}
"""

MATERIALS_TEXT = """# micropolar cavity, run {name}
cavity_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {viscosity!r}
  viscosity_transfer: {viscosity_transfer!r}
  viscosity_rotation: {viscosity_rotation!r}

cavity_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {viscosity!r}

cavity_lid:
  kind: boundary
  rest_density: 1000.0
  viscosity: {viscosity!r}
  initial_velocity: [1.0, 0.0, 0.0]
"""


def case_directory(name: str) -> pathlib.Path:
    return CASES / f"cavity_{name}"


def command_cases(arguments) -> int:
    for name in RUNS:
        p = parameters(name)
        directory = case_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        title = ("the micropolar lid-driven cavity" if p["kind"] == "micropolar"
                 else "the Newtonian control of the micropolar lid-driven cavity (c = 0, nu = (mu + kappa / 2) / rho)")
        geometry = {key: value for key, value in geometry_of(name).items() if key not in p}
        for file_name, content in (("case.yaml", CASE_TEXT.format(title=title, **p, **geometry)),
                                   ("materials.yaml", MATERIALS_TEXT.format(**p))):
            path = directory / file_name
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                path.write_text(content, encoding="utf-8", newline="\n")
        print(f"[micropolar_cavity] {directory.relative_to(REPOSITORY_ROOT)}: nu {p['viscosity']:g}, c "
              f"{p['coupling']:g}, xi {p['viscosity_rotation']:g}, Theta {p['micro_inertia']:g}", flush=True)
    return 0


def fitted_values(tree, positions: np.ndarray, fields: np.ndarray, points: np.ndarray,
                  radius: float = FIT_RADIUS) -> np.ndarray:
    """A quadratic moving-least-squares fit of the particles within the radius (FIT_RADIUS = 4 dx of 250^2) of each
    point (weights (1 - s)^4 (4 s + 1), s = distance / radius): the fitted fields' values at the points,
    (points, fields)."""
    values = np.empty((points.shape[0], fields.shape[1]))
    for row, (point, neighbours) in enumerate(zip(points, tree.query_ball_point(points, radius))):
        offset = (positions[neighbours] - point) / radius
        distance = np.hypot(offset[:, 0], offset[:, 1])
        weight = np.sqrt((1.0 - distance) ** 4 * (4.0 * distance + 1.0))
        basis = np.column_stack([np.ones(len(neighbours)), offset[:, 0], offset[:, 1], offset[:, 0] ** 2,
                                 offset[:, 0] * offset[:, 1], offset[:, 1] ** 2])
        values[row] = np.linalg.lstsq(basis * weight[:, None], fields[neighbours] * weight[:, None], rcond=None)[0][0]
    return values


def centre_lines(state: dict, geometry: dict | None = None) -> dict:
    """u, w on the vertical centre line and v, w on the horizontal one at SAMPLE_COORDINATES, in U and U / L (the
    250^2 cavity unless a geometry_of(...) is given; there only the particles near the two lines are fitted)."""
    from scipy.spatial import cKDTree
    wall, side, radius = ((WALL, SIDE, FIT_RADIUS) if geometry is None
                          else (geometry["wall"], geometry["side"], geometry["fit_radius"]))
    positions = state["positions"][:, :2]
    fields = np.column_stack([state["velocities"][:, 0], state["velocities"][:, 1], state["spin"][:, 2]])
    if geometry is not None:
        near = (np.abs(positions[:, 0]) < 1.5 * radius) | (np.abs(positions[:, 1]) < 1.5 * radius)
        positions, fields = positions[near], fields[near]
    tree = cKDTree(positions)
    along = -wall + SAMPLE_COORDINATES * side
    vertical = fitted_values(tree, positions, fields, np.column_stack([np.zeros_like(along), along]), radius)
    horizontal = fitted_values(tree, positions, fields, np.column_stack([along, np.zeros_like(along)]), radius)
    return {"u": vertical[:, 0] / LID_SPEED, "spin_vertical": vertical[:, 2] * side / LID_SPEED,
            "v": horizontal[:, 1] / LID_SPEED, "spin_horizontal": horizontal[:, 2] * side / LID_SPEED}


def line_extrema(lines: dict) -> dict:
    u_min, y_at_u_min = reference.extremum(SAMPLE_COORDINATES, lines["u"], "min")
    v_max, x_at_v_max = reference.extremum(SAMPLE_COORDINATES, lines["v"], "max")
    v_min, x_at_v_min = reference.extremum(SAMPLE_COORDINATES, lines["v"], "min")
    return {"u_min": u_min, "y_at_u_min": y_at_u_min, "v_max": v_max, "x_at_v_max": x_at_v_max,
            "v_min": v_min, "x_at_v_min": x_at_v_min}


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.micropolar_couette import read_fluid

    if geometry_of(arguments.name)["resolution"] != 250:
        raise SystemExit("run is the 250^2 run; the 1000^2 runs use the command steady")
    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = (arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "") + chapter.label_suffix(arguments)
             + arguments.suffix)
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case = chapter.prepare(load_case_v7(case_directory(arguments.name) / "case.yaml"), arguments)
    p["epsilon_squared_factor"] = chapter.epsilon_squared_factor_of(case)
    p["density_storage"] = arguments.density_storage
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    sample_steps = cadence * max(1, int(arguments.sample_cadences))
    total_steps = int(math.ceil(arguments.time * SIDE / LID_SPEED / timestep / sample_steps)) * sample_steps
    window_start = (1.0 - arguments.window) * total_steps
    sums = {key: np.zeros(SAMPLE_COORDINATES.size) for key in ("u", "v", "spin_vertical", "spin_horizontal")}
    history, samples, slab_ranges = [], 0, []
    began = time.perf_counter()

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        nonlocal samples
        state = read_fluid(simulators)
        lines = centre_lines(state)
        row = {"step": step, "time": step * timestep * LID_SPEED / SIDE, "alive": int(state["positions"].shape[0]),
               "kinetic_energy": float(0.5 * (state["velocities"] ** 2).sum(axis=1).mean() / LID_SPEED ** 2),
               "spin_largest": float(np.abs(state["spin"][:, 2]).max() * SIDE / LID_SPEED), **line_extrema(lines)}
        if step >= window_start - 0.5:
            for key in sums:
                sums[key] += lines[key]
            samples += 1
        if arguments.save_state and step == total_steps:
            # the last state for the field figures (run logs, not committed): float32 as on the card
            np.savez_compressed(out / "state.npz", positions=state["positions"][:, :2].astype(np.float32),
                                velocities=state["velocities"][:, :2].astype(np.float32),
                                spin=state["spin"][:, 2].astype(np.float32),
                                density=read_density(simulators).astype(np.float32))
            for simulator in simulators:                 # where each slab's own particles lie: the cut between them
                own = read_fluid([simulator])["positions"][:, 0]
                slab_ranges.append([float(own.min()), float(own.max())])
        history.append(row)
        if len(history) % 20 == 1 or step == total_steps:
            print(f"[micropolar_cavity] {label} t = {row['time']:.2f}: u_min {row['u_min']:+.5f} v_max "
                  f"{row['v_max']:+.5f} v_min {row['v_min']:+.5f} E_k {row['kinetic_energy']:.6f} alive {row['alive']}",
                  flush=True)

    outcome = run_chain(case, devices, total_steps, sample_steps, on_sample,
                        expected_uuids=[UUIDS[device] for device in devices], application_name="micropolar_cavity")
    lines = {key: (values / samples) for key, values in sums.items()}
    end_time = history[-1]["time"]
    tenth = [row for row in history if row["time"] > 0.9 * end_time + 1e-9]
    before = [row for row in history if 0.8 * end_time + 1e-9 < row["time"] <= 0.9 * end_time + 1e-9]
    summary = {
        "name": label, "run": arguments.name, "parameters": p, "devices": devices, "uuids": outcome["device_uuids"],
        "particles": int(case.initial.positions.shape[0]), "steps": total_steps, "timestep": timestep,
        "time": end_time, "window_samples": samples,
        "cut_columns": [int(cut) for cut in outcome.get("cuts", [])], "slab_x_ranges": slab_ranges,
        "extrema": line_extrema(lines),
        "last_tenth_against_the_tenth_before": {
            key: float(np.mean([row[key] for row in tenth]) / np.mean([row[key] for row in before]) - 1.0)
            for key in ("u_min", "v_max", "v_min", "kinetic_energy")},
        "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": time.perf_counter() - began,
        "coordinate": SAMPLE_COORDINATES.tolist(), "lines": {key: values.tolist() for key, values in lines.items()},
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    extrema = summary["extrema"]
    print(f"[micropolar_cavity] {label}: u_min {extrema['u_min']:+.5f} at y {extrema['y_at_u_min']:.4f}, v_max "
          f"{extrema['v_max']:+.5f} at x {extrema['x_at_v_max']:.4f}, v_min {extrema['v_min']:+.5f} at x "
          f"{extrema['x_at_v_min']:.4f}; last tenth against the tenth before: "
          + ", ".join(f"{key} {value:+.1e}" for key, value in summary["last_tenth_against_the_tenth_before"].items())
          + f"; {outcome['steps_per_second']:.0f} steps/s", flush=True)
    return 0


def reference_lines(case: str, fine: bool = False) -> dict:
    """The reference's finest grid on the two centre lines at SAMPLE_COORDINATES, and its extrapolated extrema
    (fine: the refined reference FINE_REFERENCE of micropolar_cavity_reynolds.py)."""
    from scipy.interpolate import CubicSpline
    if fine:
        return fine_reference_lines(case)
    with np.load(REFERENCE / f"cavity_reference_{case}.npz") as fields:
        stream = fields["stream"].astype(np.float64)
        spin = fields["spin"].astype(np.float64)
    resolution = stream.shape[0] - 1
    nodes = np.linspace(0.0, 1.0, resolution + 1)
    u, v = reference.centre_line_velocities(stream)
    middle = resolution // 2
    entry = json.loads((REFERENCE / "cavity_reference.json").read_text(encoding="utf-8"))["cases"][case]
    return {"u": CubicSpline(nodes, u)(SAMPLE_COORDINATES), "v": CubicSpline(nodes, v)(SAMPLE_COORDINATES),
            "spin_vertical": CubicSpline(nodes, spin[middle, :])(SAMPLE_COORDINATES),
            "spin_horizontal": CubicSpline(nodes, spin[:, middle])(SAMPLE_COORDINATES),
            "extrema": {key: entry["extrapolated"][key]["extrapolated"] for key in
                        ("u_min", "y_at_u_min", "v_max", "x_at_v_max", "v_min", "x_at_v_min")},
            "resolution": resolution}


def command_table(arguments) -> int:
    rows, lines = [], {}
    for path in sorted(OUT_ROOT.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if (summary["run"] not in RUNS or summary["name"].endswith(("_smoke", "_fields"))
                or geometry_of(summary["run"])["resolution"] != 250):
            continue                                         # _fields: a rerun kept only for its last state
        base = reference_lines(RUNS[summary["run"]])
        mine = {key: np.asarray(values) for key, values in summary["lines"].items()}
        lines[summary["name"]] = mine
        row = {"run": summary["name"], "kind": summary["parameters"]["kind"], "cards": len(summary["devices"]),
               "particles": summary["particles"], "time": summary["time"],
               "steps_per_second": summary["steps_per_second"]}
        for key in ("u_min", "v_max", "v_min"):
            row[key] = summary["extrema"][key]
            row[f"{key}_reference"] = base["extrema"][key]
            row[f"{key}_deviation"] = summary["extrema"][key] / base["extrema"][key] - 1.0
        for key in ("y_at_u_min", "x_at_v_max", "x_at_v_min"):
            row[f"{key}_difference"] = summary["extrema"][key] - base["extrema"][key]
        for key in ("u", "v", "spin_vertical", "spin_horizontal"):
            difference = mine[key] - base[key]
            scale = 1.0 if key in ("u", "v") else max(float(np.abs(base[key]).max()), 1e-30)
            row[f"{key}_rms_difference"] = float(np.sqrt((difference ** 2).mean()) / scale)
            row[f"{key}_largest_difference"] = float(np.abs(difference).max() / scale)
        row["spin_vertical_reference_largest"] = float(np.abs(base["spin_vertical"]).max())
        row["spin_horizontal_reference_largest"] = float(np.abs(base["spin_horizontal"]).max())
        for key, value in summary["last_tenth_against_the_tenth_before"].items():
            row[f"{key}_last_tenth_against_before"] = value
        rows.append(row)
    pairs = []
    for name, mine in lines.items():
        single = name.rsplit("_k", 1)[0]
        if name != single and single in lines:
            pairs.append({"run": name, "against": single,
                          **{f"{key}_rms_difference": float(np.sqrt(((mine[key] - lines[single][key]) ** 2).mean()))
                             for key in mine},
                          **{f"{key}_largest_difference": float(np.abs(mine[key] - lines[single][key]).max())
                             for key in mine}})
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"cavity_{arguments.tag}.csv", "w", encoding="utf-8", newline="\n") as handle:
        handle.write("# micropolar lid-driven cavity on wall_boundary crossing (micropolar_cavity.py) against the "
                     "finite differences (micropolar_cavity_reference.py): extrema of the centre lines in U, "
                     "*_deviation = value / reference - 1 (the reference extrapolated to zero spacing), "
                     "*_difference of the lines against the reference's finest grid (u, v in U; the spin lines over "
                     "the reference's largest |w| on that line)\n")
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.8g}" if isinstance(value, float) else value)
                             for key, value in row.items()})
    (TABLES / f"cavity_{arguments.tag}.json").write_text(
        json.dumps({"runs": rows, "two_cards_against_one": pairs, "coordinate": SAMPLE_COORDINATES.tolist(),
                    "lines": {name: {key: values.tolist() for key, values in mine.items()}
                              for name, mine in lines.items()}}, indent=1), encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['run']:>18} ({row['cards']} card): u_min {row['u_min']:+.5f} ({100 * row['u_min_deviation']:+.2f} %)"
              f"  v_max {row['v_max']:+.5f} ({100 * row['v_max_deviation']:+.2f} %)  v_min {row['v_min']:+.5f} "
              f"({100 * row['v_min_deviation']:+.2f} %)  | lines rms / largest: u {row['u_rms_difference']:.1e} / "
              f"{row['u_largest_difference']:.1e}, v {row['v_rms_difference']:.1e} / "
              f"{row['v_largest_difference']:.1e} U; w {100 * row['spin_vertical_rms_difference']:.2f} / "
              f"{100 * row['spin_vertical_largest_difference']:.2f} % (vertical), "
              f"{100 * row['spin_horizontal_rms_difference']:.2f} / "
              f"{100 * row['spin_horizontal_largest_difference']:.2f} % (horizontal) of the largest |w|", flush=True)
    for pair in pairs:
        print(f"{pair['run']} against {pair['against']}: u {pair['u_rms_difference']:.1e} / "
              f"{pair['u_largest_difference']:.1e}, v {pair['v_rms_difference']:.1e} / "
              f"{pair['v_largest_difference']:.1e}, w {pair['spin_vertical_rms_difference']:.1e} / "
              f"{pair['spin_vertical_largest_difference']:.1e} (rms / largest)", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the 1000^2 runs
def read_density(simulators: list) -> np.ndarray:
    """rho of the alive own rows of every slab, in the order of micropolar_couette.read_fluid."""
    parts = []
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure"])
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows, 0]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts.append(density[alive].astype(np.float64))
    return np.concatenate(parts)


def read_state(simulators: list) -> dict:
    """read_fluid and read_density in one readback: positions, velocities, spin (as read_fluid), density."""
    parts = {"positions": [], "velocities": [], "spin": [], "density": []}
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "angular_velocity",
                                                "density_pressure"])
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)

        def own(name: str, width: int) -> np.ndarray:
            return np.frombuffer(raw[name], dtype=np.float32)[:capacity * width].reshape(capacity, width)[rows]

        position, velocity = own("position_voxel_id", 4), own("velocity_mass", 4)
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts["positions"].append(position[alive, :3].astype(np.float64))
        parts["velocities"].append(velocity[alive, :3].astype(np.float64))
        parts["spin"].append(own("angular_velocity", 4)[alive, :3].astype(np.float64))
        parts["density"].append(own("density_pressure", 2)[alive, 0].astype(np.float64))
    return {key: np.concatenate(values) for key, values in parts.items()}


def mapped_state(source: dict, source_side: float, targets: np.ndarray, side: float) -> dict:
    """A kept state (positions, velocities, spin, density of a run of side source_side) on the target positions of
    a cavity of side `side`: the coordinates scaled by side / source_side (wall onto wall), velocities kept (in U),
    w scaled by source_side / side (w L / U kept), the density kept; at every target a quadratic least-squares fit of
    the INITIAL_NEIGHBOURS nearest source particles with the weights of fitted_values (radius: 1.05 x the distance of
    the farthest of them)."""
    from scipy.spatial import cKDTree
    scale = side / source_side
    positions = source["positions"][:, :2].astype(np.float64) * scale
    fields = np.column_stack([source["velocities"][:, 0], source["velocities"][:, 1],
                              source["spin"].astype(np.float64) / scale, source["density"]]).astype(np.float64)
    tree = cKDTree(positions)
    values = np.empty((targets.shape[0], fields.shape[1]))
    for start in range(0, targets.shape[0], 50000):
        chunk = targets[start:start + 50000, :2].astype(np.float64)
        distance, index = tree.query(chunk, k=INITIAL_NEIGHBOURS)
        radius = 1.05 * distance[:, -1:]
        offset = (positions[index] - chunk[:, None, :]) / radius[:, :, None]
        scaled = distance / radius
        weight = (1.0 - scaled) ** 4 * (4.0 * scaled + 1.0)
        basis = np.stack([np.ones_like(scaled), offset[..., 0], offset[..., 1], offset[..., 0] ** 2,
                          offset[..., 0] * offset[..., 1], offset[..., 1] ** 2], axis=-1)
        normal = np.einsum("pka,pk,pkb->pab", basis, weight, basis)
        right = np.einsum("pka,pk,pkf->paf", basis, weight, fields[index])
        values[start:start + 50000] = np.linalg.solve(normal, right)[:, 0, :]
    return {"velocities": values[:, :2], "spin": values[:, 2], "density": values[:, 3]}


class Converged(RuntimeError):
    """Raised by the sample of the step at which the criterion of command_steady is met."""


def command_steady(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.micropolar_couette import read_fluid

    geometry = geometry_of(arguments.name)
    side = geometry["side"]
    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = (arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "") + chapter.label_suffix(arguments)
             + arguments.suffix)
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case = chapter.prepare(load_case_v7(case_directory(arguments.name) / "case.yaml"), arguments)
    p["epsilon_squared_factor"] = chapter.epsilon_squared_factor_of(case)
    p["density_storage"] = arguments.density_storage
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    unit_time = side / LID_SPEED                            # L / U in seconds of the run
    total_steps = int(math.ceil(arguments.largest_time * unit_time / timestep / cadence)) * cadence
    sample_steps = sorted({int(round(moment * unit_time / timestep / cadence)) * cadence
                           for moment in np.arange(arguments.sample, arguments.largest_time + 1e-9, arguments.sample)})
    sample_set = {step for step in sample_steps if 0 < step <= total_steps} | {total_steps}
    rest_density = float(case.materials[int(case.initial.material_group[0])].rest_density)
    initial = {"source": "rest"}
    if arguments.initial_state != "rest":
        source_path = pathlib.Path(arguments.initial_state)
        with np.load(source_path) as archive:
            source = {name: archive[name] for name in archive.files}
        source_summary = json.loads((source_path.parent / "summary.json").read_text(encoding="utf-8"))
        source_side = float(source_summary["parameters"]["side"])
        mapped = mapped_state(source, source_side, case.initial.positions, side)
        velocities = np.zeros_like(case.initial.velocities)
        velocities[:, :2] = mapped["velocities"]
        case.initial.velocities = velocities.astype(np.float32)
        if p["kind"] == "micropolar":
            angular = np.zeros((case.initial.positions.shape[0], 3), dtype=np.float32)
            angular[:, 2] = mapped["spin"]
            case.initial.angular_velocities = angular
        case.initial.densities = mapped["density"].astype(np.float32)
        initial = {"source": str(source_path).replace("\\", "/"),
                   "source_time": source_summary["time"], "source_particles": int(source["positions"].shape[0]),
                   "method": f"quadratic least squares of the {INITIAL_NEIGHBOURS} nearest particles, coordinates x "
                             f"{side / source_side!r}", "fields": "velocity, micro-rotation, density",
                   "density_error_largest": float(np.abs(mapped["density"] / rest_density - 1.0).max()),
                   "kinetic_energy": float(0.5 * (mapped["velocities"] ** 2).sum(axis=1).mean())}
    print(f"[micropolar_cavity] {label}: {case.initial.positions.shape[0]} particles, dt {timestep:g}, at most "
          f"{total_steps} steps ({arguments.largest_time:g} L / U); initial state {initial}", flush=True)
    history, transient, kept_lines = [], [], []
    began = time.perf_counter()
    stop = {"time": None}
    clock = []                                              # (step, wall time) of every defrag step seen

    def window_means(rows: list, low: float, high: float) -> np.ndarray:
        chosen = [row for row in rows if low - 1e-9 < row["time"] <= high + 1e-9]
        return np.array([[row[key] for key in ("u_min", "v_max", "v_min", "kinetic_energy")] for row in chosen]).mean(axis=0)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        clock.append((step, time.perf_counter()))
        moment = step * timestep / unit_time
        if step not in sample_set and moment > TRANSIENT_DENSE + 1e-9:
            return                                          # after the start only the samples read the state
        state = read_state(simulators)
        density = state["density"]
        energy = float(0.5 * (state["velocities"] ** 2).sum(axis=1).mean() / LID_SPEED ** 2)
        transient.append([moment, float(np.abs(density / rest_density - 1.0).max()),
                          float(np.abs(density / rest_density - 1.0).mean()), energy])
        if step not in sample_set:
            return
        lines = centre_lines(state, geometry)
        row = {"step": step, "time": moment, "alive": int(state["positions"].shape[0]), "kinetic_energy": energy,
               "spin_largest": float(np.abs(state["spin"][:, 2]).max() * side / LID_SPEED),
               "density_error_largest": transient[-1][1], **line_extrema(lines)}
        history.append(row)
        kept_lines.append((moment, lines))
        if len(history) % 20 == 1:
            print(f"[micropolar_cavity] {label} t = {moment:.3f}: u_min {row['u_min']:+.5f} v_max {row['v_max']:+.5f} "
                  f"v_min {row['v_min']:+.5f} E_k {energy:.6f} density error {transient[-1][1]:.2e} "
                  f"({time.perf_counter() - began:.0f} s)", flush=True)
        window = arguments.window
        converged = False
        if moment >= arguments.minimum_time - 1e-9 and moment >= 2.0 * window:
            first = window_means(history, moment - 2.0 * window, moment - window)
            second = window_means(history, moment - window, moment)
            change = np.abs(second / first - 1.0)
            row["window_change"] = change.tolist()
            threshold = np.full(4, arguments.tolerance)
            if arguments.noise_floor > 0.0:
                # the noise of the two means: each window in NOISE_BLOCKS blocks, the standard error of a window's
                # mean = the spread of its block means / sqrt(blocks); the threshold is at least noise_floor x the
                # standard error of the difference (relative)
                errors = []
                for low, high in ((moment - 2.0 * window, moment - window), (moment - window, moment)):
                    edges = np.linspace(low, high, NOISE_BLOCKS + 1)
                    blocks = np.array([window_means(history, edges[index], edges[index + 1])
                                       for index in range(NOISE_BLOCKS)])
                    errors.append(blocks.std(axis=0, ddof=1) / math.sqrt(NOISE_BLOCKS))
                noise = np.sqrt(errors[0] ** 2 + errors[1] ** 2) / np.abs(first)
                row["window_noise"] = noise.tolist()
                threshold = np.maximum(threshold, arguments.noise_floor * noise)
            row["window_threshold"] = threshold.tolist()
            converged = bool((change < threshold).all())
        if converged or step == total_steps:
            np.savez_compressed(out / "state.npz", positions=state["positions"][:, :2].astype(np.float32),
                                velocities=state["velocities"][:, :2].astype(np.float32),
                                spin=state["spin"][:, 2].astype(np.float32), density=density.astype(np.float32),
                                time=np.float64(moment), step=np.int64(step))
            stop["time"] = moment if converged else None
            stop["step"] = step
            stop["slab_x_ranges"] = [[float(part.min()), float(part.max())] for part in
                                     (read_fluid([simulator])["positions"][:, 0] for simulator in simulators)]
            if converged:
                raise Converged(f"criterion met at t = {moment:.3f}")

    try:
        outcome = run_chain(case, devices, total_steps, cadence, on_sample,
                            expected_uuids=[UUIDS[device] for device in devices], application_name="micropolar_cavity")
        steps_per_second = outcome["steps_per_second"]
        uuids, cuts = outcome["device_uuids"], [int(cut) for cut in outcome.get("cuts", [])]
    except Converged as reason:
        print(f"[micropolar_cavity] {label}: {reason}", flush=True)
        steps_per_second = (clock[-1][0] - clock[0][0]) / (clock[-1][1] - clock[0][1])
        uuids, cuts = [UUIDS[device] for device in devices], []
    end_time = history[-1]["time"]
    window_lines = [lines for moment, lines in kept_lines if moment > end_time - arguments.window + 1e-9]
    lines = {key: np.mean([item[key] for item in window_lines], axis=0) for key in window_lines[0]}
    transient = np.asarray(transient)
    summary = {
        "name": label, "run": arguments.name, "parameters": p, "geometry": geometry, "devices": devices,
        "uuids": uuids, "particles": int(case.initial.positions.shape[0]), "steps": int(history[-1]["step"]),
        "timestep": timestep, "time": end_time, "window_samples": len(window_lines), "cut_columns": cuts,
        "slab_x_ranges": stop.get("slab_x_ranges", []), "initial_state": initial,
        "criterion": {"sample": arguments.sample, "window": arguments.window, "tolerance": arguments.tolerance,
                      "noise_floor": arguments.noise_floor, "noise_blocks": NOISE_BLOCKS,
                      "minimum_time": arguments.minimum_time, "largest_time": arguments.largest_time,
                      "met_at": stop["time"], "last_change": history[-1].get("window_change"),
                      "last_noise": history[-1].get("window_noise"),
                      "last_threshold": history[-1].get("window_threshold")},
        "extrema": line_extrema(lines), "steps_per_second": steps_per_second,
        "steps_per_second_between_samples": (clock[-1][0] - clock[0][0]) / (clock[-1][1] - clock[0][1]),
        "elapsed_seconds": time.perf_counter() - began,
        "coordinate": SAMPLE_COORDINATES.tolist(), "lines": {key: values.tolist() for key, values in lines.items()},
        "history": history,
        "transient": {"time": transient[:, 0].tolist(), "density_error_largest": transient[:, 1].tolist(),
                      "density_error_mean": transient[:, 2].tolist(), "kinetic_energy": transient[:, 3].tolist()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    extrema = summary["extrema"]
    print(f"[micropolar_cavity] {label}: t = {end_time:.3f} ({'criterion met' if stop['time'] else 'no criterion'}): "
          f"u_min {extrema['u_min']:+.5f} at y {extrema['y_at_u_min']:.4f}, v_max {extrema['v_max']:+.5f} at x "
          f"{extrema['x_at_v_max']:.4f}, v_min {extrema['v_min']:+.5f} at x {extrema['x_at_v_min']:.4f}; "
          f"{steps_per_second:.0f} steps/s", flush=True)
    return 0


def fine_reference_lines(case: str) -> dict:
    """reference_lines of the refined reference: its finest grid (FINE_REFERENCE_<case>.npz) and the extrapolation
    of FINE_REFERENCE.json."""
    from scipy.interpolate import CubicSpline
    from experiment.validation.micropolar_cavity_reynolds import load_fields
    fields = load_fields(REFERENCE, f"{FINE_REFERENCE}_{case}")
    stream = fields["stream"].astype(np.float64)
    spin = fields["spin"].astype(np.float64)
    resolution = stream.shape[0] - 1
    nodes = np.linspace(0.0, 1.0, resolution + 1)
    u, v = reference.centre_line_velocities(stream)
    middle = resolution // 2
    table = json.loads((REFERENCE / f"{FINE_REFERENCE}.json").read_text(encoding="utf-8"))
    entry = table["reynolds"]["400"]["cases"][case]
    return {"u": CubicSpline(nodes, u)(SAMPLE_COORDINATES), "v": CubicSpline(nodes, v)(SAMPLE_COORDINATES),
            "spin_vertical": CubicSpline(nodes, spin[middle, :])(SAMPLE_COORDINATES),
            "spin_horizontal": CubicSpline(nodes, spin[:, middle])(SAMPLE_COORDINATES),
            "extrema": {key: entry["extrapolated"][key]["extrapolated"] for key in
                        ("u_min", "y_at_u_min", "v_max", "x_at_v_max", "v_min", "x_at_v_min")},
            "resolution": resolution}


def table_row(summary: dict, base: dict) -> dict:
    """A row of cavity_round1.json for one run against a reference (reference_lines)."""
    mine = {key: np.asarray(values) for key, values in summary["lines"].items()}
    row = {"run": summary["name"], "kind": summary["parameters"]["kind"], "cards": len(summary["devices"]),
           "particles": summary["particles"], "time": summary["time"], "steps_per_second": summary["steps_per_second"]}
    for key in ("u_min", "v_max", "v_min"):
        row[key] = summary["extrema"][key]
        row[f"{key}_reference"] = base["extrema"][key]
        row[f"{key}_deviation"] = summary["extrema"][key] / base["extrema"][key] - 1.0
    for key in ("y_at_u_min", "x_at_v_max", "x_at_v_min"):
        row[f"{key}_difference"] = summary["extrema"][key] - base["extrema"][key]
    for key in ("u", "v", "spin_vertical", "spin_horizontal"):
        difference = mine[key] - base[key]
        scale = 1.0 if key in ("u", "v") else max(float(np.abs(base[key]).max()), 1e-30)
        row[f"{key}_rms_difference"] = float(np.sqrt((difference ** 2).mean()) / scale)
        row[f"{key}_largest_difference"] = float(np.abs(difference).max() / scale)
    row["spin_vertical_reference_largest"] = float(np.abs(base["spin_vertical"]).max())
    row["spin_horizontal_reference_largest"] = float(np.abs(base["spin_horizontal"]).max())
    return row


def command_table_n1000(arguments) -> int:
    rows, series = [], {}
    # until the refined reference exists the rows are against the stored one (256^2, cavity_reference.json)
    fine = (REFERENCE / f"{FINE_REFERENCE}.json").exists()
    reference_name = FINE_REFERENCE if fine else "cavity_reference (256^2, before the refinement)"
    for name in ("mp_n1000", "newtonian_n1000"):
        candidates = sorted(OUT_ROOT.glob(f"{name}*/summary.json"))
        candidates = [path for path in candidates if not path.parent.name.endswith(("_smoke", "_bench"))]
        if not candidates:
            print(f"[micropolar_cavity] {name}: no run", flush=True)
            continue
        summary = json.loads(candidates[-1].read_text(encoding="utf-8"))
        base = reference_lines(RUNS[name], fine=fine)
        row = table_row(summary, base)
        row.update({"reference": reference_name, "reference_resolution": base["resolution"],
                    "devices": summary["devices"], "steps": summary["steps"], "timestep": summary["timestep"],
                    "initial_state": summary["initial_state"], "criterion": summary["criterion"],
                    "window_samples": summary["window_samples"], "elapsed_seconds": summary["elapsed_seconds"]})
        rows.append(row)
        series[summary["name"]] = {
            "time": [item["time"] for item in summary["history"]],
            **{key: [item[key] for item in summary["history"]] for key in ("u_min", "v_max", "v_min", "kinetic_energy",
                                                                          "density_error_largest")},
            "transient": summary["transient"], "lines": summary["lines"]}
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "cavity_n1000.json").write_text(
        json.dumps({"runs": rows, "coordinate": SAMPLE_COORDINATES.tolist(), "series": series,
                    "reference": reference_name}, indent=1), encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['run']:>18} ({row['cards']} card): u_min {row['u_min']:+.5f} ({100 * row['u_min_deviation']:+.3f} %)"
              f"  v_max {row['v_max']:+.5f} ({100 * row['v_max_deviation']:+.3f} %)  v_min {row['v_min']:+.5f} "
              f"({100 * row['v_min_deviation']:+.3f} %); t {row['time']:.2f}, {row['steps_per_second']:.0f} steps/s",
              flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(RUNS))
    run.add_argument("--device", default="1", help="one v7 device index, or two separated by a comma")
    run.add_argument("--time", type=float, default=60.0, help="in L / U")
    run.add_argument("--window", type=float, default=0.1, help="the last fraction of the time the lines average")
    run.add_argument("--sample-cadences", type=int, default=10)
    run.add_argument("--suffix", default="")
    run.add_argument("--save-state", action="store_true", help="keep the last state as <run>/state.npz")
    chapter.add_run_options(run)
    table = commands.add_parser("table")
    table.add_argument("--tag", default="round1")
    steady = commands.add_parser("steady")
    steady.add_argument("--name", required=True, choices=["mp_n1000", "newtonian_n1000", "mp_n500", "newtonian_n500"])
    steady.add_argument("--device", default="1", help="one v7 device index, or two separated by a comma")
    steady.add_argument("--initial-state", default="rest", help="a kept state.npz of a 250^2 run, or rest")
    steady.add_argument("--sample", type=float, default=0.05, help="L / U between two samples of the extrema")
    steady.add_argument("--window", type=float, default=2.5, help="L / U: the two windows of the criterion")
    steady.add_argument("--tolerance", type=float, default=1e-4)
    steady.add_argument("--noise-floor", type=float, default=2.0,
                        help="the threshold is at least this x the standard error of the two windows' difference "
                             "(from NOISE_BLOCKS block means per window); 0: the tolerance alone (mp_n1000 ran so)")
    steady.add_argument("--minimum-time", type=float, default=15.0)
    steady.add_argument("--largest-time", type=float, default=40.0)
    steady.add_argument("--suffix", default="")
    chapter.add_run_options(steady)
    commands.add_parser("table-n1000")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "table": command_table, "steady": command_steady,
            "table-n1000": command_table_n1000}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
