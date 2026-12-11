"""
micropolar_eccentric.py - the journal bearing: creeping flow between two eccentric cylinders on wall_boundary crossing,
the Newtonian control against the exact Stokes solution, micropolar fluids against the control (thesis chapter 6,
claude/thesis_data/ch6_micropolar).

Setting: the outer cylinder (R2 = 1) at rest about the origin, the inner one (R1 = 0.8) about (e, 0), e = eps g,
g = R2 - R1 = 0.2, turning at Omega = 1.25 (U = Omega R1 = 1 m/s): the narrowest gap is on the +x side. Re = rho U g /
(mu + kappa / 2) = 1 (the Stokes regime of the exact solution); kappa / mu = 3, Theta = l^2, w_b = 0 on both walls
(or micro_rotation: follow on the journal); c0 = 200 U; 2-D, h = 5 dx; nu dt / dx^2 = 0.12 with the micropolar nu in
every run. A run's name gives eps, g / dx and m = g / (2 l); its control is e<eps>_n<resolution>_newtonian (the same
lattice and step, nu = (mu + kappa / 2) / rho, c = 0).

Density storage: by default a run sets V7_DELTA_DENSITY=1 (density_pressure.x holds rho - rho_ref; the option of the
thesis-5.6 runs at small steps, claude/spherical_couette_strain_report.md) and its label ends in _delta. With the
absolute float32 density (--density-storage absolute, labels without the suffix) the step of these cases (1.5e-6 s at
g / dx = 100) moves a particle's density by less than half a unit in the last place, and the pressure carries a
spurious part that is even about the line of centres (5 % of the largest pressure in the narrowest gap at g / dx =
100, 1.3 % at 50; a third of that remains with the delta storage at g / dx = 50).

    cases   cases/micropolar_crossing/eccentric_<name>/
    run     one run from rest; at every sample the force and the torque on the journal from the stress on circles
            about its axis (below); the last state of the fluid -> logs/micropolar/eccentric/<label>/
    table   claude/micropolar_crossing/eccentric_<tag>.json: loads and torques against the exact Stokes solution
            (controls), against the spectral solution of the micropolar creeping flow and against the control
            (micropolar runs), with the thin-film prediction

Force and torque on the journal: the fluid between the journal and a circle C about its axis is steady, so the fluid
outside C acts on it with what it passes on to the journal,
    F = oint_C [t - rho v (v . n)] dS,    T = oint_C [(r x t)_z - rho (r x v)_z (v . n) + gamma dw/dn] dS,
    t = -p n + mu (grad v + grad v^T) n + kappa ((n . grad) v + n x w)        (n out of the journal, r from its axis),
(the stress t_kl = -p delta_kl + mu (v_l,k + v_k,l) + kappa (v_l,k - e_klm w_m) on the normal n; a rigid rotation
with w = Omega carries none), with p, v, w and their gradients at 720 points of C from a quadratic
moving-least-squares fit of the particles within 4 dx. Three circles (CIRCLE_OFFSETS of the narrowest gap) must give the same numbers; their spread is reported.
References: experiment/validation/micropolar_eccentric_reference.py (the Newtonian Stokes flow, force and torque in
closed form), experiment/validation/micropolar_bearing_reference.py (the micropolar creeping flow, spectral in bipolar
coordinates), experiment/validation/micropolar_film.py (thin film).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.validation import micropolar_couette_reference as reference                   # noqa: E402
from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402
from experiment.validation import micropolar_eccentric_reference as stokes                    # noqa: E402

CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
OUT_ROOT = chapter.LOGS / "eccentric"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
INNER, OUTER = 0.8, 1.0
GAP = OUTER - INNER
WALL_SPEED = 1.0
OMEGA = WALL_SPEED / INNER
DENSITY = 1000.0
COUPLING_RATIO = 3.0                      # kappa / mu
REYNOLDS = 1.0                            # rho U g / (mu + kappa / 2)
FAR_VISCOSITY = WALL_SPEED * GAP / REYNOLDS
SOUND_SPEED = 200.0 * WALL_SPEED
SUPPORT_SPACINGS = 5
VISCOUS_NUMBER = 0.12                     # nu dt / dx^2 with nu = (mu + kappa) / rho of the micropolar fluid
CIRCLE_OFFSETS = (0.3, 0.5, 0.7)          # the circles' distance from the journal over the narrowest gap
CIRCLE_POINTS = 720
FIT_SPACINGS = 4.0
STORAGE_SUFFIX = ""                       # the label's ending of a run with V7_DELTA_DENSITY=1 (every run of the round)
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}
# name -> (eccentricity ratio, g / dx, m = g / (2 l) or None for the control, the journal's micro_rotation)
RUNS = {
    "e00_n100_m5": (0.0, 100, 5, "zero"),
    "e03_n100_newtonian": (0.3, 100, None, "zero"),
    "e06_n100_newtonian": (0.6, 100, None, "zero"),
    "e06_n050_newtonian": (0.6, 50, None, "zero"),
    "e06_n200_newtonian": (0.6, 200, None, "zero"),
    "e03_n100_m5": (0.3, 100, 5, "zero"),
    "e06_n100_m2": (0.6, 100, 2, "zero"),
    "e06_n100_m5": (0.6, 100, 5, "zero"),
    "e06_n100_m10": (0.6, 100, 10, "zero"),
    "e06_n100_m5_follow": (0.6, 100, 5, "follow"),
    "e06_n200_m5": (0.6, 200, 5, "zero"),
}


def parameters(name: str) -> dict:
    eccentricity, resolution, half_gap_over_length, micro_rotation = RUNS[name]
    spacing = GAP / resolution
    support = SUPPORT_SPACINGS * spacing
    length = GAP / (2.0 * (half_gap_over_length or 5))
    solver = reference.solver_parameters_from_design(FAR_VISCOSITY, COUPLING_RATIO, length)
    micropolar_viscosity = reference.solver_parameters_from_design(FAR_VISCOSITY, COUPLING_RATIO, length).viscosity
    timestep = VISCOUS_NUMBER * spacing ** 2 / micropolar_viscosity
    p = {"name": name, "eccentricity": eccentricity, "offset": eccentricity * GAP, "resolution": resolution,
         "kind": "newtonian" if half_gap_over_length is None else "micropolar",
         "half_gap_over_length": half_gap_over_length, "length": None if half_gap_over_length is None else length,
         "micro_rotation": micro_rotation, "spacing": spacing, "support": support, "timestep": timestep,
         "cfl": timestep * SOUND_SPEED / support, "sound": SOUND_SPEED, "far_viscosity": FAR_VISCOSITY,
         "micro_inertia": solver.micro_inertia, "viscosity_rotation": solver.viscosity_rotation,
         "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR}
    if half_gap_over_length is None:
        p.update(viscosity=FAR_VISCOSITY, viscosity_transfer=-FAR_VISCOSITY, coupling=0.0)
    else:
        p.update(viscosity=solver.viscosity, viscosity_transfer=solver.viscosity_transfer,
                 coupling=solver.coupling_coefficient)
    return p


CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_eccentric.py cases (thesis chapter 6): {title}.
# The outer cylinder R2 = {outer} at rest about the origin, the journal R1 = {inner} about ({offset!r}, 0) at Omega =
# {omega!r} (U = 1); g / dx = {resolution}, h = 5 dx = {support!r}; Re = U g / nu_inf = 1 (nu_inf = {far_viscosity!r});
# nu = {viscosity!r}, nu_t = {viscosity_transfer!r} (c = {coupling!r}), xi = {viscosity_rotation!r}, Theta =
# {micro_inertia!r}; c0 = {sound!r}, cfl {cfl!r}: dt = {timestep!r} (nu dt / dx^2 = 0.12 with the micropolar nu).
# The settings of the micropolar Couette cases otherwise.

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 2
  h: {support!r}
  particle_radius: {radius!r}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {sound!r}
  power: 7
  cfl: {cfl!r}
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
        - {{type: circle, name: journal, centre: [{offset!r}, 0.0], radius: {inner!r}, fluid: outside, body: 1}}
        - {{type: circle, name: bearing, centre: [0.0, 0.0], radius: {outer!r}, fluid: inside}}
      bodies:
        - {{name: fixed, velocity: [0.0, 0.0]}}
        - {{name: journal, velocity: [0.0, 0.0], angular_velocity: [0.0, 0.0, {omega!r}], centre: [{offset!r}, 0.0], micro_rotation: {wall_spin}}}
      lattice_fill:
        fluid_material: bearing_fluid
        wall_material: bearing_wall
        origin: [{origin!r}, {origin!r}]
        rotation_degrees: 0.0
        extent: {{lower: [{low!r}, {low!r}], upper: [{high!r}, {high!r}]}}
        wall_layout: lattice
        fluid_fill: standoff
        fluid_relax: off

capacities:
  pool_size: auto
  max_per_voxel: 96
  max_incoming: 16
  workgroup: 128

material_library: materials.yaml

geometry:
  particles: []
"""

MATERIALS_TEXT = """# journal bearing, run {name}
bearing_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {viscosity!r}
  viscosity_transfer: {viscosity_transfer!r}
  viscosity_rotation: {viscosity_rotation!r}

bearing_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {viscosity!r}
"""


def case_directory(name: str) -> pathlib.Path:
    return CASES / f"eccentric_{name}"


def command_cases(arguments) -> int:
    for name in RUNS:
        p = parameters(name)
        directory = case_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        reach = OUTER + 7.0 * p["spacing"]
        title = (f"journal bearing, the Newtonian control {name}" if p["kind"] == "newtonian"
                 else f"journal bearing, micropolar run {name} (l = {p['length']:g})")
        text = CASE_TEXT.format(title=title, inner=INNER, outer=OUTER, omega=OMEGA, radius=p["spacing"] / 2.0,
                                origin=p["spacing"] / 2.0, low=-reach, high=reach,
                                wall_spin="follow" if p["micro_rotation"] == "follow" else 0, **p)
        for file_name, content in (("case.yaml", text), ("materials.yaml", MATERIALS_TEXT.format(**p))):
            path = directory / file_name
            if not path.exists() or path.read_text(encoding="utf-8") != content:      # a run may be reading it
                path.write_text(content, encoding="utf-8", newline="\n")
        print(f"[micropolar_eccentric] {directory.relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt "
              f"{p['timestep']:g}, cfl {p['cfl']:g}", flush=True)
    return 0


def read_state(simulators: list) -> dict:
    """Alive own rows of every slab: positions, velocities, micro-rotation, pressure (float64)."""
    parts = {"positions": [], "velocities": [], "spin": [], "pressures": []}
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "angular_velocity",
                                                "density_pressure"], density="stored")
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        spin = np.frombuffer(raw["angular_velocity"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts["positions"].append(position[alive, :3].astype(np.float64))
        parts["velocities"].append(velocity[alive, :3].astype(np.float64))
        parts["spin"].append(spin[alive, :3].astype(np.float64))
        parts["pressures"].append(density[alive, 1].astype(np.float64))
    return {key: np.concatenate(values) for key, values in parts.items()}


def fitted_with_gradients(tree, positions: np.ndarray, fields: np.ndarray, points: np.ndarray, radius: float) -> tuple:
    """A quadratic moving-least-squares fit of the particles within radius of each point (weights (1 - s)^4
    (4 s + 1)): the fields' values (points, fields) and their gradients (points, fields, 2) at the points."""
    values = np.empty((points.shape[0], fields.shape[1]))
    gradients = np.empty((points.shape[0], fields.shape[1], 2))
    for row, (point, neighbours) in enumerate(zip(points, tree.query_ball_point(points, radius))):
        offset = (positions[neighbours] - point) / radius
        distance = np.hypot(offset[:, 0], offset[:, 1])
        weight = np.sqrt((1.0 - distance) ** 4 * (4.0 * distance + 1.0))
        basis = np.column_stack([np.ones(len(neighbours)), offset[:, 0], offset[:, 1], offset[:, 0] ** 2,
                                 offset[:, 0] * offset[:, 1], offset[:, 1] ** 2])
        coefficients = np.linalg.lstsq(basis * weight[:, None], fields[neighbours] * weight[:, None], rcond=None)[0]
        values[row] = coefficients[0]
        gradients[row, :, 0] = coefficients[1] / radius
        gradients[row, :, 1] = coefficients[2] / radius
    return values, gradients


def circle_loads(state: dict, p: dict) -> dict:
    """Force and torque of the fluid on the journal from the stress on the circles of CIRCLE_OFFSETS (module
    docstring), and the fitted p, v, w on each circle by angle (0 = the narrowest gap)."""
    from scipy.spatial import cKDTree
    positions = state["positions"][:, :2]
    fields = np.column_stack([state["velocities"][:, 0], state["velocities"][:, 1], state["spin"][:, 2],
                              state["pressures"]])
    tree = cKDTree(positions)
    shear_viscosity = DENSITY * (p["viscosity"] - p["coupling"])                 # mu
    coupling_viscosity = DENSITY * p["coupling"]                                 # kappa
    spin_viscosity = DENSITY * p["viscosity_rotation"] if p["kind"] == "micropolar" else 0.0     # gamma
    angle = 2.0 * np.pi * (np.arange(CIRCLE_POINTS) + 0.5) / CIRCLE_POINTS
    normal = np.column_stack([np.cos(angle), np.sin(angle)])
    centre = np.array([p["offset"], 0.0])
    narrowest = GAP * (1.0 - p["eccentricity"])
    result = {"angle": angle, "circles": []}
    for fraction in CIRCLE_OFFSETS:
        radius = INNER + fraction * narrowest
        arm = radius * normal
        values, gradients = fitted_with_gradients(tree, positions, fields, centre + arm, FIT_SPACINGS * p["spacing"])
        velocity, spin, pressure = values[:, 0:2], values[:, 2], values[:, 3]
        velocity_gradient = gradients[:, 0:2, :]                                 # [point, component, direction]
        along_normal = np.einsum("pij,pj->pi", velocity_gradient, normal)       # (n . grad) v
        transposed = np.einsum("pji,pj->pi", velocity_gradient, normal)         # grad v^T n
        cross_spin = np.column_stack([normal[:, 1] * spin, -normal[:, 0] * spin])    # n x (w z^)
        traction = (-pressure[:, None] * normal + shear_viscosity * (along_normal + transposed)
                    + coupling_viscosity * (along_normal + cross_spin))
        normal_velocity = (velocity * normal).sum(axis=1)
        flux = traction - DENSITY * velocity * normal_velocity[:, None]
        arc = 2.0 * np.pi * radius / CIRCLE_POINTS
        moment = arm[:, 0] * flux[:, 1] - arm[:, 1] * flux[:, 0]
        couple = spin_viscosity * (gradients[:, 2, :] * normal).sum(axis=1)
        result["circles"].append({
            "radius": float(radius), "force": (flux.sum(axis=0) * arc).tolist(),
            "torque": float((moment + couple).sum() * arc),
            "pressure_force": ((-pressure[:, None] * normal).sum(axis=0) * arc).tolist(),
            "couple_torque": float(couple.sum() * arc),
            "pressure": pressure - pressure.mean(), "spin": spin,
            "tangential_velocity": -velocity[:, 0] * normal[:, 1] + velocity[:, 1] * normal[:, 0]})
    return result


def exact_values(p: dict) -> dict:
    """The exact Stokes force and torque on the journal for the control's viscosity mu + kappa / 2 (every run)."""
    exact = stokes.stokes_force_and_torque(INNER, OUTER, p["offset"], DENSITY * FAR_VISCOSITY, OMEGA)
    return {"force_y": exact["force"][1], "torque": exact["inner_torque"]}


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = (arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "")
             + chapter.label_suffix(arguments) + arguments.suffix)
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case = chapter.prepare(load_case_v7(case_directory(arguments.name) / "case.yaml"), arguments)
    p["epsilon_squared_factor"] = chapter.epsilon_squared_factor_of(case)
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(total_steps / cadence / arguments.samples)))
    exact = exact_values(p)
    history = []
    latest = {}
    began = time.perf_counter()

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        state = read_state(simulators)
        loads = circle_loads(state, p)
        forces = np.array([circle["force"] for circle in loads["circles"]])
        torques = np.array([circle["torque"] for circle in loads["circles"]])
        row = {"step": step, "time": step * timestep, "force_x": forces[:, 0].tolist(),
               "force_y": forces[:, 1].tolist(), "torque": torques.tolist(), "alive": int(state["positions"].shape[0]),
               "largest_speed": float(np.linalg.norm(state["velocities"], axis=1).max()),
               "pressure_range": [float(state["pressures"].min()), float(state["pressures"].max())]}
        history.append(row)
        latest.update(state=state, loads=loads)
        print(f"[micropolar_eccentric] {label} t = {row['time']:.4f}: F = ({forces[:, 0].mean():+.4e}, "
              f"{forces[:, 1].mean():+.4e}) (Stokes, mu_inf: (0, {exact['force_y']:+.4e})), T = "
              f"{torques.mean():+.4e} ({exact['torque']:+.4e}), alive {row['alive']}, largest speed "
              f"{row['largest_speed']:.3f}", flush=True)

    outcome = run_chain(case, devices, total_steps, sample_steps, on_sample,
                        expected_uuids=None if arguments.any_device else [UUIDS[device] for device in devices],
                        application_name="micropolar_eccentric")
    elapsed = time.perf_counter() - began
    state, loads = latest["state"], latest["loads"]
    np.savez(out / "state.npz", positions=state["positions"][:, :2].astype(np.float32),
             velocities=state["velocities"][:, :2].astype(np.float32), spin=state["spin"][:, 2].astype(np.float32),
             pressures=state["pressures"].astype(np.float32))
    np.savez(out / "circles.npz", angle=loads["angle"],
             radius=np.array([circle["radius"] for circle in loads["circles"]]),
             pressure=np.array([circle["pressure"] for circle in loads["circles"]]),
             spin=np.array([circle["spin"] for circle in loads["circles"]]),
             tangential_velocity=np.array([circle["tangential_velocity"] for circle in loads["circles"]]))
    window = history[-max(2, len(history) // 5):]
    force_y = np.array([row["force_y"] for row in window])
    force_x = np.array([row["force_x"] for row in window])
    torque = np.array([row["torque"] for row in window])
    summary = {
        "name": label, "run": arguments.name, "parameters": p, "devices": devices, "uuids": outcome["device_uuids"],
        "density_storage": arguments.density_storage,
        "particles": int(case.initial.positions.shape[0]), "steps": total_steps, "time": total_steps * timestep,
        "window_samples": len(window), "exact_stokes": exact,
        "force_x": float(force_x.mean()), "force_y": float(force_y.mean()), "torque": float(torque.mean()),
        "force_y_by_circle": force_y.mean(axis=0).tolist(), "torque_by_circle": torque.mean(axis=0).tolist(),
        "force_y_circle_spread": float(np.ptp(force_y.mean(axis=0)) / abs(force_y.mean())) if force_y.mean() else 0.0,
        "torque_circle_spread": float(np.ptp(torque.mean(axis=0)) / abs(torque.mean())),
        "force_y_window_drift": float((force_y[-1].mean() - force_y[0].mean()) / abs(force_y.mean()))
        if force_y.mean() else 0.0,
        "torque_window_drift": float((torque[-1].mean() - torque[0].mean()) / abs(torque.mean())),
        "pressure_force_y_last": float(np.mean([circle["pressure_force"][1] for circle in loads["circles"]])),
        "couple_torque_last": float(np.mean([circle["couple_torque"] for circle in loads["circles"]])),
        "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": elapsed, "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_eccentric] {label}: F_y {summary['force_y']:+.5e} (Stokes with mu_inf {exact['force_y']:+.5e}, "
          f"{100 * (summary['force_y'] / exact['force_y'] - 1) if exact['force_y'] else 0.0:+.2f} %), F_x "
          f"{summary['force_x']:+.3e}, T {summary['torque']:+.5e} ({exact['torque']:+.5e}, "
          f"{100 * (summary['torque'] / exact['torque'] - 1):+.2f} %); circles' spread F {summary['force_y_circle_spread']:.1e}"
          f" T {summary['torque_circle_spread']:.1e}; window drift F {summary['force_y_window_drift']:+.1e} T "
          f"{summary['torque_window_drift']:+.1e}; {outcome['steps_per_second']:.0f} steps/s", flush=True)
    return 0


def spectral_reference(p: dict, radial_points: int = 28, angular_points: int = 96) -> dict:
    """The micropolar creeping flow of the run's own coefficients in bipolar coordinates
    (experiment/validation/micropolar_bearing_reference.py): force, torque, and the solution for `evaluate`."""
    from experiment.validation import micropolar_bearing_reference as bearing
    return bearing.solve(INNER, OUTER, p["offset"], DENSITY * (p["viscosity"] - p["coupling"]),
                         DENSITY * p["coupling"], DENSITY * p["viscosity_rotation"], OMEGA,
                         wall_spin=OMEGA if p["micro_rotation"] == "follow" else 0.0,
                         radial_points=radial_points, angular_points=angular_points)


def thin_film_changes(p: dict) -> dict:
    """The thin-film prediction of the micropolar run's load and torque over its control's (the plane film of the
    model at every angle, w = 0 on both walls; experiment/validation/micropolar_film.py)."""
    from experiment.validation import micropolar_film as film
    displacement = film.displacement_over_length(COUPLING_RATIO) * p["length"]
    base = film.thin_film_bearing(p["eccentricity"], GAP, INNER, p["length"], 0.0)
    micropolar = film.thin_film_bearing(p["eccentricity"], GAP, INNER, p["length"], displacement)
    return {"load_change": micropolar["load"] / base["load"] - 1.0 if p["eccentricity"] > 0.0 else None,
            "torque_change": micropolar["torque"] / base["torque"] - 1.0}


def command_table(arguments) -> int:
    rows = {}
    for directory in sorted(OUT_ROOT.glob("*")):
        path = directory / "summary.json"
        if not path.exists() or directory.name.endswith("_smoke"):
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows[directory.name] = {key: summary[key] for key in summary if key != "history"}
    for label, row in rows.items():
        p, exact = row["parameters"], row["exact_stokes"]
        if p["kind"] == "newtonian":
            row["force_y_deviation"] = row["force_y"] / exact["force_y"] - 1.0 if exact["force_y"] else None
            row["torque_deviation"] = row["torque"] / exact["torque"] - 1.0
            continue
        # a run's control is the control of the same density storage
        control = rows.get(f"e{int(round(10 * p['eccentricity'])):02d}_n{p['resolution']:03d}_newtonian"
                           + (STORAGE_SUFFIX if label.endswith(STORAGE_SUFFIX) else ""))
        row["thin_film"] = thin_film_changes(p)
        if p["eccentricity"] == 0.0:
            closed = reference.solve_micropolar_couette(
                INNER, OUTER, DENSITY * (p["viscosity"] - p["coupling"]), DENSITY * p["coupling"],
                DENSITY * p["viscosity_rotation"], WALL_SPEED, 0.0, 0.0, 0.0)
            row["closed_form_torque"] = reference.torque_per_unit_length_from_constant(closed)
            row["torque_deviation"] = row["torque"] / row["closed_form_torque"] - 1.0
        else:
            solved = spectral_reference(p)
            row["reference_force_y"], row["reference_torque"] = solved["force"][1], solved["torque"]
            row["force_y_deviation"] = row["force_y"] / solved["force"][1] - 1.0
            row["torque_deviation"] = row["torque"] / solved["torque"] - 1.0
            row["reference_load_change"] = solved["force"][1] / exact["force_y"] - 1.0
            row["reference_torque_change"] = solved["torque"] / exact["torque"] - 1.0
        if control is not None:
            row["control"] = control["name"]
            row["load_change"] = row["force_y"] / control["force_y"] - 1.0 if control["force_y"] else None
            row["torque_change"] = row["torque"] / control["torque"] - 1.0
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"eccentric_{arguments.tag}.json"
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    for label, row in rows.items():
        text = (f"{label:>22}: F_y {row['force_y']:+.5e} F_x {row['force_x']:+.2e} T {row['torque']:+.5e}; circles' "
                f"spread {row['force_y_circle_spread']:.1e} / {row['torque_circle_spread']:.1e}")
        if row["parameters"]["kind"] == "newtonian":
            text += (f"; against Stokes: F {100 * row['force_y_deviation']:+.2f} %, T "
                     f"{100 * row['torque_deviation']:+.2f} %")
        else:
            if "closed_form_torque" in row:
                text += f"; against the closed form: T {100 * row['torque_deviation']:+.2f} %"
            else:
                text += (f"; against the spectral solution: F {100 * row['force_y_deviation']:+.2f} %, T "
                         f"{100 * row['torque_deviation']:+.2f} %")
            if row.get("load_change") is not None:
                film = row["thin_film"]
                text += (f"; against {row['control']}: load {100 * row['load_change']:+.2f} % (spectral "
                         f"{100 * row['reference_load_change']:+.2f} %, thin film {100 * film['load_change']:+.2f} %), "
                         f"torque {100 * row['torque_change']:+.2f} % (spectral "
                         f"{100 * row['reference_torque_change']:+.2f} %, thin film "
                         f"{100 * film['torque_change']:+.2f} %)")
        print(text)
    print(f"[micropolar_eccentric] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(RUNS))
    run.add_argument("--device", default="1")
    run.add_argument("--time", type=float, default=0.6)
    run.add_argument("--samples", type=int, default=30)
    run.add_argument("--suffix", default="")
    chapter.add_run_options(run)
    run.add_argument("--any-device", action="store_true", help="do not check the card's uuid (another machine)")
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
