"""
micropolar_couette.py - T3 of claude/micropolar_crossing_report.md: steady circular Couette flow of a micropolar fluid
between two concentric cylinders on wall_boundary crossing, against the closed form
(experiment/validation/micropolar_couette_reference.py).

Setting: R1 = 8 a, R2 = 10 a (gap 2 a, a = 0.1 m), the inner cylinder turning at Omega (U = Omega R1 = 1 m/s), the
outer at rest; kappa / mu = 3, Theta = l^2, w_b = 0 on both walls (or micro_rotation: follow on the inner one);
Re = rho U (2 a) / mu = 25 (10 with mu + kappa / 2); c0 = 50 U; 2-D, h = 5 dx; nu dt / dx^2 = 0.12 (nu = (mu + kappa) /
rho) in every run. A run's name gives 2 a / dx and l / dx; its Newtonian control (the same lattice and time step, the
MICROPOLAR build with nu = (mu + kappa / 2) / rho and nu_t = -nu, i.e. c = 0) is n<resolution>_newtonian.

    cases   the case files cases/micropolar_crossing/couette_<name>/
    run     one run from rest: every sample the read-out of the force and torque on the two cylinders
            (physics.micropolar.readout_bodies: 2); over the last tenth of the time the profiles v_theta(r), w(r) in
            radial bins of dx with the closed form at every particle's own radius
    table   claude/micropolar_crossing/couette_<tag>.csv / .json: the torques of both read-outs, D = T / T_control - 1
            against the closed form, the profile errors, the order of D's error over l / dx

Torque per unit length on the inner cylinder: the closed form's M = -2 pi (2 mu + kappa) C2 (the Newtonian fluid:
-4 pi mu beta). The read-out sums -(r_i - r_b) x m a_ij - m Theta alpha_ij over the fluid's pairs with the body's wall
particles (shaders/micropolar.glsl); the profile's torque is the same formula with C2 (or beta) fitted to the binned
v_theta.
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

from experiment.validation import micropolar_couette_reference as reference                   # noqa: E402

CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
OUT_ROOT = REPOSITORY_ROOT / "logs" / "micropolar" / "couette"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
HALF_GAP = 0.1
INNER, OUTER = 8.0 * HALF_GAP, 10.0 * HALF_GAP
WALL_SPEED = 1.0
DENSITY = 1000.0
COUPLING_RATIO = 3.0                      # kappa / mu
REYNOLDS_NEWTONIAN_LIMIT = 10.0           # rho U (2 a) / (mu + kappa / 2); 25 with mu
SOUND_SPEED = 50.0 * WALL_SPEED
SUPPORT_SPACINGS = 5
VISCOUS_NUMBER = 0.12                     # nu dt / dx^2 with nu = (mu + kappa) / rho
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}
# name -> (2 a / dx, l / dx, kind, the inner cylinder's micro_rotation)
RUNS = {
    "n050_l05": (50, 5, "micropolar", "zero"),
    "n100_l10": (100, 10, "micropolar", "zero"),
    "n200_l20": (200, 20, "micropolar", "zero"),
    "n100_l25": (100, 25, "micropolar", "zero"),
    "n200_l10": (200, 10, "micropolar", "zero"),
    "n100_l10_follow": (100, 10, "micropolar", "follow"),
    "n050_newtonian": (50, 5, "newtonian", "zero"),
    "n100_newtonian": (100, 10, "newtonian", "zero"),
    "n200_newtonian": (200, 20, "newtonian", "zero"),
    # the check of the diffusion operators' factor: the pair (100, 10) with numerics.epsilon_squared_factor 1e-4
    # (a fifth entry; the others run the wall branch's 0.0025)
    "n100_l10_eps": (100, 10, "micropolar", "zero", 1.0e-4),
    "n100_newtonian_eps": (100, 10, "newtonian", "zero", 1.0e-4),
    # the chapter's sweep (claude/thesis_data/ch6_micropolar, the map of the effect over kappa / mu and
    # m = a / l): m = 1, 2, 5, 10 at kappa / mu = 3, 1, 0.5 (COUPLING_RATIO_OF); m = 2 once more at 2 a / dx = 200
    "n200_l50": (200, 50, "micropolar", "zero"),
    "n100_l50": (100, 50, "micropolar", "zero"),
    "n100_l05": (100, 5, "micropolar", "zero"),
    "n100_l50_k1": (100, 50, "micropolar", "zero"),
    "n100_l25_k1": (100, 25, "micropolar", "zero"),
    "n100_l10_k1": (100, 10, "micropolar", "zero"),
    "n100_l05_k1": (100, 5, "micropolar", "zero"),
    "n100_l50_k05": (100, 50, "micropolar", "zero"),
    "n100_l25_k05": (100, 25, "micropolar", "zero"),
    "n100_l10_k05": (100, 10, "micropolar", "zero"),
    "n100_l05_k05": (100, 5, "micropolar", "zero"),
}
EPSILON_SQUARED_FACTOR = 0.0025
EPSILON_SUFFIX = "_eps"
# run -> kappa / mu (absent: COUPLING_RATIO); every run keeps mu + kappa / 2, so one control serves a resolution
COUPLING_RATIO_OF = {**{name: 1.0 for name in RUNS if name.endswith("_k1")},
                     **{name: 0.5 for name in RUNS if name.endswith("_k05")}}


def parameters(name: str) -> dict:
    resolution, length_spacings, kind, micro_rotation, *others = RUNS[name]
    spacing = 2.0 * HALF_GAP / resolution
    length = length_spacings * spacing
    newtonian_limit = WALL_SPEED * 2.0 * HALF_GAP / REYNOLDS_NEWTONIAN_LIMIT
    coupling_ratio = COUPLING_RATIO_OF.get(name, COUPLING_RATIO)
    solver = reference.solver_parameters_from_design(newtonian_limit, coupling_ratio, length)
    timestep = VISCOUS_NUMBER * spacing ** 2 / solver.viscosity
    support = SUPPORT_SPACINGS * spacing
    p = {"name": name, "resolution": resolution, "length_over_spacing": length_spacings, "kind": kind,
         "micro_rotation": micro_rotation, "spacing": spacing, "support": support, "length": length,
         "half_gap_over_length": HALF_GAP / length, "omega": WALL_SPEED / INNER, "timestep": timestep,
         "cfl": timestep * SOUND_SPEED / support, "micro_inertia": solver.micro_inertia,
         "viscosity_rotation": solver.viscosity_rotation,
         "newtonian_limit_viscosity": newtonian_limit, "coupling_ratio": coupling_ratio,
         "epsilon_squared_factor": others[0] if others else EPSILON_SQUARED_FACTOR}
    if kind == "micropolar":
        p.update(viscosity=solver.viscosity, viscosity_transfer=solver.viscosity_transfer,
                 coupling=solver.coupling_coefficient)
    else:
        # the control: mu + kappa / 2 and c = 0 on the same build
        p.update(viscosity=newtonian_limit, viscosity_transfer=-newtonian_limit, coupling=0.0)
    return p


def closed_form(p: dict):
    """(the micropolar solution or None for a control, the exact torque per unit length on the inner cylinder)."""
    if p["kind"] == "newtonian":
        return None, reference.newtonian_torque_per_unit_length(DENSITY * p["viscosity"], INNER, OUTER, WALL_SPEED, 0.0)
    solution = reference.solve_micropolar_couette(
        INNER, OUTER, DENSITY * (p["viscosity"] - p["coupling"]), DENSITY * p["coupling"],
        DENSITY * p["viscosity_rotation"], WALL_SPEED, 0.0,
        p["omega"] if p["micro_rotation"] == "follow" else 0.0, 0.0)
    return solution, reference.torque_per_unit_length_from_constant(solution)


CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_couette.py cases (claude/micropolar_crossing_report.md, T3):
# {title}. R1 = {inner}, R2 = {outer} (gap 2 a, a = {half_gap}), the inner cylinder at Omega = {omega!r} (U = 1), the
# outer at rest; 2 a / dx = {resolution}, h = 5 dx = {support!r}; nu = {viscosity!r}, nu_t = {viscosity_transfer!r}
# (c = {coupling!r}), xi = {viscosity_rotation!r}, Theta = {micro_inertia!r} (l = {length!r} = {length_over_spacing} dx,
# a / l = {half_gap_over_length:g}); c0 = {sound}, cfl {cfl!r}: dt = {timestep!r} (nu dt / dx^2 = 0.12 with the
# micropolar run's nu). The chapter-5 Taylor-Couette settings otherwise (lattice walls, standoff fill, no relaxation,
# the volume constraint).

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
    readout_bodies: 2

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
        - {{type: circle, name: inner, centre: [0.0, 0.0], radius: {inner!r}, fluid: outside, body: 1}}
        - {{type: circle, name: outer, centre: [0.0, 0.0], radius: {outer!r}, fluid: inside}}
      bodies:
        - {{name: fixed, velocity: [0.0, 0.0]}}
        - {{name: inner cylinder, velocity: [0.0, 0.0], angular_velocity: [0.0, 0.0, {omega!r}], centre: [0.0, 0.0], micro_rotation: {micro_rotation}}}
      lattice_fill:
        fluid_material: couette_fluid
        wall_material: couette_wall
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

MATERIALS_TEXT = """# micropolar Couette flow, run {name}
couette_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {viscosity!r}
  viscosity_transfer: {viscosity_transfer!r}
  viscosity_rotation: {viscosity_rotation!r}

couette_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {viscosity!r}
"""


def case_directory(name: str) -> pathlib.Path:
    return CASES / f"couette_{name}"


def command_cases(arguments) -> int:
    for name in RUNS:
        p = parameters(name)
        directory = case_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        reach = OUTER + 7.0 * p["spacing"]
        title = (f"micropolar Couette flow {name}" if p["kind"] == "micropolar"
                 else f"the Newtonian control {name} of the micropolar Couette runs (c = 0)")
        fields = {**p, "micro_rotation": "follow" if p["micro_rotation"] == "follow" else 0}
        text = CASE_TEXT.format(title=title, inner=INNER, outer=OUTER, half_gap=HALF_GAP, sound=SOUND_SPEED,
                                radius=p["spacing"] / 2.0, origin=p["spacing"] / 2.0, low=-reach, high=reach, **fields)
        for file_name, content in (("case.yaml", text), ("materials.yaml", MATERIALS_TEXT.format(**p))):
            path = directory / file_name
            if not path.exists() or path.read_text(encoding="utf-8") != content:      # a run may be reading it
                path.write_text(content, encoding="utf-8", newline="\n")
        print(f"[micropolar_couette] {directory.relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt "
              f"{p['timestep']:g}, cfl {p['cfl']:g}, l {p['length']:g}", flush=True)
    return 0


def read_fluid(simulators: list) -> dict:
    """Alive own rows of every slab: positions, velocities, micro-rotation (float64)."""
    parts = {"positions": [], "velocities": [], "spin": []}
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "angular_velocity"])
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        spin = np.frombuffer(raw["angular_velocity"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts["positions"].append(position[alive, :3].astype(np.float64))
        parts["velocities"].append(velocity[alive, :3].astype(np.float64))
        parts["spin"].append(spin[alive, :3].astype(np.float64))
    return {key: np.concatenate(values) for key, values in parts.items()}


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "") + arguments.suffix
    out = OUT_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_directory(arguments.name) / "case.yaml")
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(arguments.sample_cadences))
    window_start = (1.0 - arguments.window) * total_steps * timestep
    solution, exact_torque = closed_form(p)
    spacing = p["spacing"]
    edges = np.arange(INNER, OUTER + 0.5 * spacing, spacing)
    edges[-1] = OUTER
    bins = edges.size - 1
    sums = {key: np.zeros(bins) for key in ("count", "velocity", "spin", "exact_velocity", "exact_spin", "radius")}
    scalars = {"samples": 0, "velocity_square_error": 0.0, "spin_square_error": 0.0, "particles": 0,
               "radial_moment": 0.0, "radius_square": 0.0, "radial_largest": 0.0}
    history = []
    began = time.perf_counter()

    def exact_fields(radius: np.ndarray) -> tuple:
        if solution is None:
            return (reference.newtonian_couette_velocity(radius, INNER, OUTER, WALL_SPEED, 0.0),
                    np.zeros_like(radius))
        return reference.velocity(solution, radius), reference.micro_rotation(solution, radius)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        now = step * timestep
        pairs = [simulator.readback_micropolar_readout(parts=True) for simulator in simulators]
        readout = sum(pair[0] for pair in pairs)
        torque_parts = sum(pair[1] for pair in pairs)
        row = {"step": step, "time": now, "torque_outer": float(readout[0, 1, 2]),
               "torque_inner": float(readout[1, 1, 2]),
               "torque_inner_raw": float(torque_parts[1, 0]), "torque_inner_viscous": float(torque_parts[1, 1]),
               "torque_outer_raw": float(torque_parts[0, 0]), "torque_outer_viscous": float(torque_parts[0, 1]),
               "force_inner": float(np.hypot(readout[1, 0, 0], readout[1, 0, 1])),
               "force_outer": float(np.hypot(readout[0, 0, 0], readout[0, 0, 1]))}
        if now >= window_start - 1e-12 or step == total_steps:
            state = read_fluid(simulators)
            positions, velocities = state["positions"], state["velocities"]
            radius = np.hypot(positions[:, 0], positions[:, 1])
            azimuthal = (-positions[:, 1] * velocities[:, 0] + positions[:, 0] * velocities[:, 1]) / radius
            radial = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / radius
            spin = state["spin"][:, 2]
            exact_velocity, exact_spin = exact_fields(radius)
            index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
            for key, values in (("count", None), ("velocity", azimuthal), ("spin", spin),
                                ("exact_velocity", exact_velocity), ("exact_spin", exact_spin), ("radius", radius)):
                sums[key] += np.bincount(index, weights=values, minlength=bins)
            scalars["samples"] += 1
            scalars["particles"] += int(radius.size)
            scalars["velocity_square_error"] += float(((azimuthal - exact_velocity) ** 2).sum())
            scalars["spin_square_error"] += float(((spin - exact_spin) ** 2).sum())
            scalars["radial_moment"] += float((radius * radial).sum())
            scalars["radius_square"] += float((radius ** 2).sum())
            scalars["radial_largest"] = max(scalars["radial_largest"], float(np.abs(radial).max()))
            row["kinetic_energy_per_particle"] = float(0.5 * (velocities ** 2).sum(axis=1).mean())
            row["alive"] = int(radius.size)
        history.append(row)
        if len(history) % 20 == 1 or step == total_steps:
            print(f"[micropolar_couette] {label} t = {now:.4f}: torque inner {row['torque_inner']:+.6e} outer "
                  f"{row['torque_outer']:+.6e} (exact inner {exact_torque:+.6e})", flush=True)

    outcome = run_chain(case, devices, total_steps, sample_steps, on_sample,
                        expected_uuids=[UUIDS[device] for device in devices], application_name="micropolar_couette")
    elapsed = time.perf_counter() - began
    window = [row for row in history if row["time"] >= window_start - 1e-12]
    torque = np.array([row["torque_inner"] for row in window])
    outer = np.array([row["torque_outer"] for row in window])
    count = np.maximum(sums["count"], 1.0)
    profile = {"radius": (sums["radius"] / count).tolist(), "velocity": (sums["velocity"] / count).tolist(),
               "spin": (sums["spin"] / count).tolist(), "exact_velocity": (sums["exact_velocity"] / count).tolist(),
               "exact_spin": (sums["exact_spin"] / count).tolist(), "count": sums["count"].tolist(),
               "edges": edges.tolist()}
    # the profile's torque: C2 (or beta) from a least-squares fit of the binned v_theta, weighted by the counts
    mean_radius = sums["radius"] / count
    weights = np.sqrt(sums["count"])
    if solution is None:
        basis = np.column_stack([mean_radius, 1.0 / mean_radius])
        coefficients = np.linalg.lstsq(basis * weights[:, None], (sums["velocity"] / count) * weights, rcond=None)[0]
        fit_torque = -4.0 * math.pi * DENSITY * p["viscosity"] * float(coefficients[1])
    else:
        basis = reference.velocity_basis_functions(mean_radius, p["length"], INNER, OUTER)
        basis = np.asarray(basis, dtype=np.float64)
        if basis.shape[0] != mean_radius.size:
            basis = basis.T
        # the Bessel columns enter v with the factor kappa l / (mu + kappa); the fit's second coefficient is C2
        coefficients = np.linalg.lstsq(basis * weights[:, None], (sums["velocity"] / count) * weights, rcond=None)[0]
        fit_torque = (-2.0 * math.pi * DENSITY * (2.0 * (p["viscosity"] - p["coupling"]) + p["coupling"])
                      * float(coefficients[1]))
    exact_velocity_profile, exact_spin_profile = exact_fields(np.linspace(INNER, OUTER, 401))
    summary = {
        "name": label, "run": arguments.name, "parameters": p, "devices": devices, "uuids": outcome["device_uuids"],
        "particles": int(case.initial.positions.shape[0]), "steps": total_steps, "time": total_steps * timestep,
        "window_start": window_start, "window_samples": scalars["samples"],
        "exact_torque_inner": float(exact_torque),
        "torque_inner": float(torque.mean()), "torque_outer": float(outer.mean()),
        "torque_inner_deviation": float(torque.mean() / exact_torque - 1.0),
        "torque_balance": float((torque.mean() + outer.mean()) / abs(exact_torque)),
        "torque_window_range_over_mean": float((torque.max() - torque.min()) / abs(torque.mean())),
        "torque_window_drift_over_mean": float((torque[-1] - torque[0]) / abs(torque.mean())),
        "torque_fit": fit_torque, "torque_fit_deviation": float(fit_torque / exact_torque - 1.0),
        **{key: float(np.mean([row[key] for row in window]))
           for key in ("torque_inner_raw", "torque_inner_viscous", "torque_outer_raw",
                       "torque_outer_viscous") if key in window[0]},
        "velocity_rms_error_over_wall_speed": math.sqrt(scalars["velocity_square_error"] / scalars["particles"])
        / WALL_SPEED,
        "spin_rms_error_over_omega": math.sqrt(scalars["spin_square_error"] / scalars["particles"]) / p["omega"],
        "spin_exact_largest_over_omega": float(np.abs(exact_spin_profile).max() / p["omega"]),
        "radial_moment_over_omega": scalars["radial_moment"] / scalars["radius_square"] / p["omega"],
        "radial_largest_over_wall_speed": scalars["radial_largest"] / WALL_SPEED,
        "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": elapsed,
        "history": history, "profile": profile,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_couette] {label}: torque inner {summary['torque_inner']:+.6e} (exact {exact_torque:+.6e}, "
          f"{100 * summary['torque_inner_deviation']:+.3f} %), fit {100 * summary['torque_fit_deviation']:+.3f} %, "
          f"balance {summary['torque_balance']:+.2e}, window range {summary['torque_window_range_over_mean']:.2e}, "
          f"drift {summary['torque_window_drift_over_mean']:+.2e}, v rms {summary['velocity_rms_error_over_wall_speed']:.3e}"
          f" U, w rms {summary['spin_rms_error_over_omega']:.3e} Omega, {outcome['steps_per_second']:.0f} steps/s",
          flush=True)
    return 0


def command_table(arguments) -> int:
    """The runs' summaries -> claude/micropolar_crossing/couette_<tag>.csv (one row per run) and couette_<tag>.json
    (+ the relative torque change D of every micropolar run against its control and against the closed form)."""
    from experiment.v7.utils.case_loader_v7 import _calibrate_particle_volume
    rows = {}
    for name in RUNS:
        path = OUT_ROOT / name / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        p = summary["parameters"]
        history = summary["history"]
        end = summary["time"]
        last = [row["torque_inner"] for row in history if row["time"] >= 0.9 * end - 1e-12]
        before = [row["torque_inner"] for row in history if 0.8 * end - 1e-12 <= row["time"] < 0.9 * end - 1e-12]
        exact_torque = summary["exact_torque_inner"]
        # The read-out multiplies accelerations by the particle mass rho0 V, V = the solver's calibrated volume
        # (physics.calibrate_volume: 1 / sum_{j != i} W, 1.129 dx^2 in 2-D at h = 5 dx), while a particle holds the
        # area (gap area) / N: the fluid carries mass_factor times the mass of a fluid of density rho0.
        mass_factor = (_calibrate_particle_volume(p["support"], p["spacing"] / 2.0, 2, "grid") * summary["particles"]
                       / (math.pi * (OUTER ** 2 - INNER ** 2)))
        # The wall pairs' shares of the two difference-form curls are remainders of the order h, not surface terms:
        # the read-out lacks the torque of the coupling terms at a wall whose micro-rotation is not its angular
        # velocity, -kappa oint [(r - r_b) x (n x w_b) + n x v_b] dS (n out of the fluid); on the inner cylinder
        # kappa 2 pi R1^2 (Omega - w_b), nothing on the outer one (at rest, w_b = 0).
        wall_spin = p["omega"] if p["micro_rotation"] == "follow" else 0.0
        surface_term = DENSITY * p["coupling"] * 2.0 * math.pi * INNER ** 2 * (p["omega"] - wall_spin)
        rows[name] = {
            "run": name, "kind": p["kind"], "micro_rotation": p["micro_rotation"], "resolution": p["resolution"],
            "length_over_spacing": p["length_over_spacing"], "half_gap_over_length": p["half_gap_over_length"],
            "epsilon_squared_factor": p.get("epsilon_squared_factor", EPSILON_SQUARED_FACTOR),
            "particles": summary["particles"], "timestep": p["timestep"], "time": end,
            "exact_torque": exact_torque,
            "readout_torque_inner": summary["torque_inner"], "readout_torque_outer": summary["torque_outer"],
            "readout_deviation": summary["torque_inner_deviation"],
            "mass_factor": mass_factor,
            "readout_inner_over_mass_factor_deviation": summary["torque_inner"] / mass_factor / exact_torque - 1.0,
            "readout_outer_over_mass_factor_deviation": -summary["torque_outer"] / mass_factor / exact_torque - 1.0,
            "coupling_surface_term": surface_term,
            "readout_inner_with_surface_term_deviation":
                (summary["torque_inner"] / mass_factor + surface_term) / exact_torque - 1.0,
            "readout_raw_gradient_inner": summary.get("torque_inner_raw"),
            "readout_viscous_inner": summary.get("torque_inner_viscous"),
            "fit_torque": summary["torque_fit"], "fit_deviation": summary["torque_fit_deviation"],
            "window_range": summary["torque_window_range_over_mean"],
            "window_drift": summary["torque_window_drift_over_mean"],
            "last_tenth_against_the_tenth_before": float(np.mean(last) / np.mean(before) - 1.0),
            "velocity_rms_over_wall_speed": summary["velocity_rms_error_over_wall_speed"],
            "spin_rms_over_omega": summary["spin_rms_error_over_omega"],
            "spin_exact_largest_over_omega": summary["spin_exact_largest_over_omega"],
            "radial_moment_over_omega": summary["radial_moment_over_omega"],
            "steps_per_second": summary["steps_per_second"]}
    changes = []
    for name, row in rows.items():
        if row["kind"] != "micropolar":
            continue
        check = name.endswith(EPSILON_SUFFIX)
        control = rows.get(f"n{row['resolution']:03d}_newtonian" + (EPSILON_SUFFIX if check else ""))
        if control is None:
            continue
        exact = row["exact_torque"] / control["exact_torque"] - 1.0
        # The control's read-out over its mass factor is the factor the viscous operator carries (the two walls'
        # mean); the closed form with (mu + kappa) and gamma times that factor and kappa as it is:
        diffusion_factor = 1.0 + 0.5 * (control["readout_inner_over_mass_factor_deviation"]
                                        + control["readout_outer_over_mass_factor_deviation"])
        p = parameters(name)
        scaled = reference.solve_micropolar_couette(
            INNER, OUTER, DENSITY * (diffusion_factor * p["viscosity"] - p["coupling"]), DENSITY * p["coupling"],
            DENSITY * diffusion_factor * p["viscosity_rotation"], WALL_SPEED, 0.0,
            p["omega"] if p["micro_rotation"] == "follow" else 0.0, 0.0)
        _, newtonian_constant = reference.newtonian_couette_constants(INNER, OUTER, WALL_SPEED, 0.0)
        exact_scaled = scaled.potential_vortex_constant / newtonian_constant - 1.0
        change = {"run": name, "control": control["run"], "length_over_spacing": row["length_over_spacing"],
                  "half_gap_over_length": row["half_gap_over_length"], "micro_rotation": row["micro_rotation"],
                  "epsilon_squared_factor": row["epsilon_squared_factor"],
                  "coupling_ratio": p["coupling_ratio"], "change_exact": exact,
                  "change_fit": row["fit_torque"] / control["fit_torque"] - 1.0,
                  "change_readout": row["readout_torque_inner"] / control["readout_torque_inner"] - 1.0,
                  "change_readout_with_surface_term":
                      (row["readout_torque_inner"] / row["mass_factor"] + row["coupling_surface_term"])
                      / (control["readout_torque_inner"] / control["mass_factor"]) - 1.0,
                  "diffusion_factor": diffusion_factor, "change_exact_scaled": exact_scaled}
        change["fit_error_over_change"] = (change["change_fit"] - exact) / exact
        change["readout_error_over_change"] = (change["change_readout"] - exact) / exact
        change["readout_with_surface_term_error_over_change"] = (
            change["change_readout_with_surface_term"] - exact) / exact
        change["fit_error_over_change_scaled"] = (change["change_fit"] - exact_scaled) / exact_scaled
        changes.append(change)
    series = sorted((change for change in changes if change["half_gap_over_length"] == 5.0
                     and change["micro_rotation"] == "zero" and change["coupling_ratio"] == COUPLING_RATIO
                     and change["epsilon_squared_factor"] == EPSILON_SQUARED_FACTOR),
                    key=lambda change: change["length_over_spacing"])
    orders = [{"from": first["run"], "to": second["run"],
               "order_fit": math.log(abs(first["fit_error_over_change"]) / abs(second["fit_error_over_change"]))
               / math.log(second["length_over_spacing"] / first["length_over_spacing"]),
               "order_fit_scaled": math.log(abs(first["fit_error_over_change_scaled"])
                                            / abs(second["fit_error_over_change_scaled"]))
               / math.log(second["length_over_spacing"] / first["length_over_spacing"])}
              for first, second in zip(series[:-1], series[1:])]
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"couette_{arguments.tag}.csv", "w", encoding="utf-8", newline="\n") as handle:
        handle.write("# micropolar Couette flow on wall_boundary crossing (micropolar_couette.py): torques per unit "
                     "length on the inner cylinder (N); *_deviation = torque / exact - 1; readout = the sum over the "
                     "wall pairs, fit = from C2 (beta) of the binned v_theta; window_* = (max - min) / mean and (last - "
                     "first) / mean of the read-out over the last tenth of the time; mass_factor = the particle mass "
                     "(rho0 x the calibrated volume) x N / (rho0 x the gap's area); coupling_surface_term = kappa 2 pi "
                     "R1^2 (Omega - w_b), the coupling terms' torque on the inner cylinder that the wall pairs do not "
                     "hold\n")
        fields = list(next(iter(rows.values())))
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows.values():
            writer.writerow({key: (f"{value:.8g}" if isinstance(value, float) else value) for key, value in row.items()})
    (TABLES / f"couette_{arguments.tag}.json").write_text(
        json.dumps({"runs": list(rows.values()), "torque_change": changes, "orders": orders}, indent=1),
        encoding="utf-8", newline="\n")
    for row in rows.values():
        print(f"{row['run']:>18}: exact {row['exact_torque']:+.3f}  fit {100 * row['fit_deviation']:+7.3f} %  read-out "
              f"{100 * row['readout_deviation']:+7.3f} %, over the mass factor {row['mass_factor']:.4f}: inner "
              f"{100 * row['readout_inner_over_mass_factor_deviation']:+6.2f} % outer "
              f"{100 * row['readout_outer_over_mass_factor_deviation']:+6.2f} %, inner with the surface term "
              f"{100 * row['readout_inner_with_surface_term_deviation']:+6.2f} %  v rms "
              f"{row['velocity_rms_over_wall_speed']:.2e} U  w rms {row['spin_rms_over_omega']:.2e} Omega  last tenth / "
              f"before {row['last_tenth_against_the_tenth_before']:+.1e}  <r v_r> {row['radial_moment_over_omega']:+.1e}")
    for change in changes:
        print(f"D {change['run']:>16}: exact {change['change_exact']:+.5f}  fit {change['change_fit']:+.5f} "
              f"({100 * change['fit_error_over_change']:+.2f} % of D)  read-out {change['change_readout']:+.5f} "
              f"({100 * change['readout_error_over_change']:+.1f} % of D), with the surface term "
              f"{change['change_readout_with_surface_term']:+.5f} "
              f"({100 * change['readout_with_surface_term_error_over_change']:+.1f} % of D)  | diffusion factor "
              f"{change['diffusion_factor']:.4f}: closed form {change['change_exact_scaled']:+.5f}, fit against it "
              f"{100 * change['fit_error_over_change_scaled']:+.2f} %")
    for order in orders:
        print(f"order of D's error (fit) {order['from']} -> {order['to']}: {order['order_fit']:.2f} (against the "
              f"closed form with the scaled coefficients {order['order_fit_scaled']:.2f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(RUNS))
    run.add_argument("--device", default="1")
    run.add_argument("--time", type=float, default=2.0)
    run.add_argument("--window", type=float, default=0.1, help="the last fraction of the time the profiles average")
    run.add_argument("--sample-cadences", type=int, default=1)
    run.add_argument("--suffix", default="")
    table = commands.add_parser("table")
    table.add_argument("--tag", default="round1")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
