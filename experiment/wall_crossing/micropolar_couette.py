"""
micropolar_couette.py - T3 of claude/micropolar_crossing_report.md: steady circular Couette flow of a micropolar fluid
between two concentric cylinders on wall_boundary crossing, against the closed form
(experiment/validation/micropolar_couette_reference.py).

Setting: R1 = 8 a, R2 = 10 a (gap 2 a, a = 0.1 m), the inner cylinder turning at Omega (U = Omega R1 = 1 m/s), the
outer at rest; kappa / mu = 3, Theta = l^2, w_b = 0 on both walls (or micro_rotation: follow on the inner one);
Re = rho U (2 a) / mu = 25 (10 with mu + kappa / 2); c0 = 50 U; 2-D, h = 5 dx; nu dt / dx^2 = 0.12 (nu = (mu + kappa) /
rho) in every run. A run's name gives 2 a / dx and l / dx (12p5 = 12.5); its Newtonian control (the same lattice and
time step, the MICROPOLAR build with nu = (mu + kappa / 2) / rho and nu_t = -nu, i.e. c = 0) is
n<resolution>_newtonian.

    cases   the case files cases/micropolar_crossing/couette_<name>/
    run     one run from rest: every sample the read-out of the force and torque on the two cylinders
            (physics.micropolar.readout_bodies: 2); over the last tenth of the time the profiles v_theta(r), w(r) in
            radial bins of dx with the closed form at every particle's own radius
    table   claude/micropolar_crossing/couette_<tag>.csv / .json: the torques of both read-outs, D = T / T_control - 1
            against the closed form, the profile errors, the order of D's error over l / dx

The coupling-share round (claude/micropolar_mechanism_report.md, the wall with xi = 0): NO_DIFFUSION_RUNS, series A's
fluid between the cylinders: s = c / nu = 0.75 with nu - c / 2 the control's viscosity (the chapter's nu and c),
xi = 0, Theta = 2 c tau, w(0) = 0. Without diffusion the micro-rotation has no wall condition; the steady state is
w = curl v / 2 = the Newtonian flow's constant half vorticity everywhere, the velocity is the Newtonian profile and
the torque that of the Newtonian fluid of viscosity nu - c / 2. Two wall rules of the micro-rotation: "body" (the
default: a wall pair takes w_b = 0 in c curl w) and "free" (physics.micropolar.wall_micro_rotation: free, the
MICROPOLAR_FREE_WALL builds). Output in logs/micropolar_share/couette/<label>/; wall-check writes the table.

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
from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402

CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
OUT_ROOT = chapter.LOGS / "couette"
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
    # the family of wall micro-rotations (claude/micropolar_mechanism_report.md, M1): w_b = s alpha on BOTH walls,
    # alpha = -Omega R1^2 / (R2^2 - R1^2) the half vorticity of the Newtonian flow; s = 0 is n100_l10
    "n100_l10_s1": (100, 10, "micropolar", ("family", 1.0)),
    "n100_l10_s2": (100, 10, "micropolar", ("family", 2.0)),
    # the matrix m = a / l in (1, 2, 5, 10) x 2 a / dx in (50, 100, 200) at kappa / mu = 3: the four runs it lacked
    # (2026-12-16). A length that is not a whole number of spacings is written with p for the point.
    "n050_l25": (50, 25, "micropolar", "zero"),
    "n200_l100": (200, 100, "micropolar", "zero"),
    "n050_l12p5": (50, 12.5, "micropolar", "zero"),
    "n050_l02p5": (50, 2.5, "micropolar", "zero"),
}
FAMILY = {0.0: "n100_l10", 1.0: "n100_l10_s1", 2.0: "n100_l10_s2"}       # s -> run
# the spin-down of micropolar_startup.py (M2): the case of a run with the inner cylinder at rest; never run from
# rest, only restarted from the steady state of the run it is named after (run --save-state)
STOPPED_SUFFIX = "_stop"
RUNS.update({name + STOPPED_SUFFIX: RUNS[name] for name in ("n100_l10", "n100_newtonian")})
# the coupling-share round: name -> (2 a / dx, tau = Theta / (2 c) in s, the wall rule of the micro-rotation)
NO_DIFFUSION_ROOT = REPOSITORY_ROOT / "logs" / "micropolar_share" / "couette"
NO_DIFFUSION_SHARE = 0.75                 # s = c / nu = kappa / (mu + kappa): kappa / mu = 3
NO_DIFFUSION_RUNS = {
    "n050_a075": (50, 1.0e-3, "body"),
    "n100_a075": (100, 1.0e-3, "body"),
    "n050_a075_free": (50, 1.0e-3, "free"),
    "n100_a075_free": (100, 1.0e-3, "free"),
    "n100_a075_tau01_free": (100, 1.0e-1, "free"),
}
EPSILON_SQUARED_FACTOR = chapter.EPSILON_SQUARED_FACTOR
EPSILON_SUFFIX = "_eps"
# run -> kappa / mu (absent: COUPLING_RATIO); every run keeps mu + kappa / 2, so one control serves a resolution
COUPLING_RATIO_OF = {**{name: 1.0 for name in RUNS if name.endswith("_k1")},
                     **{name: 0.5 for name in RUNS if name.endswith("_k05")}}


def no_diffusion_parameters(name: str) -> dict:
    """A run of NO_DIFFUSION_RUNS: nu - c / 2 = the control's viscosity, c = s nu, xi = 0, Theta = 2 c tau; the time
    step of the chapter's runs of that resolution (the same nu)."""
    resolution, relaxation_time, wall_rule = NO_DIFFUSION_RUNS[name]
    spacing = 2.0 * HALF_GAP / resolution
    newtonian_limit = WALL_SPEED * 2.0 * HALF_GAP / REYNOLDS_NEWTONIAN_LIMIT
    viscosity = newtonian_limit / (1.0 - 0.5 * NO_DIFFUSION_SHARE)
    coupling = NO_DIFFUSION_SHARE * viscosity
    omega = WALL_SPEED / INNER
    timestep = VISCOUS_NUMBER * spacing ** 2 / viscosity
    support = SUPPORT_SPACINGS * spacing
    rate, _ = reference.newtonian_couette_constants(INNER, OUTER, WALL_SPEED, 0.0)
    return {"name": name, "resolution": resolution, "length_over_spacing": 0, "kind": "micropolar",
            "series": "no_diffusion", "wall_rule": wall_rule, "relaxation_time": relaxation_time,
            "micro_rotation": "zero", "spacing": spacing, "support": support, "length": 0.0,
            "half_gap_over_length": math.inf, "omega": omega, "timestep": timestep, "inner_wall_spin": 0.0,
            "outer_wall_spin": 0.0, "wall_spin_factor": None, "wall_omega": omega,
            "cfl": timestep * SOUND_SPEED / support, "micro_inertia": 2.0 * coupling * relaxation_time,
            "viscosity_rotation": 0.0, "newtonian_limit_viscosity": newtonian_limit,
            "coupling_ratio": NO_DIFFUSION_SHARE / (1.0 - NO_DIFFUSION_SHARE),
            "epsilon_squared_factor": EPSILON_SQUARED_FACTOR, "viscosity": viscosity,
            "viscosity_transfer": coupling - viscosity, "coupling": coupling, "exact_spin": rate}


def parameters(name: str) -> dict:
    if name in NO_DIFFUSION_RUNS:
        return no_diffusion_parameters(name)
    resolution, length_spacings, kind, micro_rotation, *others = RUNS[name]
    stopped = name.endswith(STOPPED_SUFFIX)
    spacing = 2.0 * HALF_GAP / resolution
    length = length_spacings * spacing
    newtonian_limit = WALL_SPEED * 2.0 * HALF_GAP / REYNOLDS_NEWTONIAN_LIMIT
    coupling_ratio = COUPLING_RATIO_OF.get(name, COUPLING_RATIO)
    omega = WALL_SPEED / INNER
    # the two walls' micro-rotation: 0 (zero), Omega on the inner cylinder (follow), or s alpha on both (family)
    inner_wall_spin, outer_wall_spin, wall_spin_factor = 0.0, 0.0, None
    if micro_rotation == "follow":
        inner_wall_spin = omega
    elif isinstance(micro_rotation, tuple):
        wall_spin_factor = float(micro_rotation[1])
        rate, _ = reference.newtonian_couette_constants(INNER, OUTER, WALL_SPEED, 0.0)
        inner_wall_spin = outer_wall_spin = wall_spin_factor * rate
        micro_rotation = "family"
    solver = reference.solver_parameters_from_design(newtonian_limit, coupling_ratio, length)
    timestep = VISCOUS_NUMBER * spacing ** 2 / solver.viscosity
    support = SUPPORT_SPACINGS * spacing
    p = {"name": name, "resolution": resolution, "length_over_spacing": length_spacings, "kind": kind,
         "micro_rotation": micro_rotation, "spacing": spacing, "support": support, "length": length,
         "half_gap_over_length": HALF_GAP / length, "omega": omega, "timestep": timestep,
         "inner_wall_spin": inner_wall_spin, "outer_wall_spin": outer_wall_spin, "wall_spin_factor": wall_spin_factor,
         "wall_omega": 0.0 if stopped else omega,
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
    if p.get("series") == "no_diffusion":
        # xi = 0: the Newtonian flow of viscosity nu - c / 2 with w = its half vorticity
        return None, reference.newtonian_torque_per_unit_length(
            DENSITY * (p["viscosity"] - 0.5 * p["coupling"]), INNER, OUTER, WALL_SPEED, 0.0)
    solution = reference.solve_micropolar_couette(
        INNER, OUTER, DENSITY * (p["viscosity"] - p["coupling"]), DENSITY * p["coupling"],
        DENSITY * p["viscosity_rotation"], WALL_SPEED, 0.0, p["inner_wall_spin"], p["outer_wall_spin"])
    return solution, reference.torque_per_unit_length_from_constant(solution)


CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_couette.py cases (claude/micropolar_crossing_report.md, T3):
# {title}. R1 = {inner}, R2 = {outer} (gap 2 a, a = {half_gap}), the inner cylinder at Omega = {wall_omega!r} (U = 1), the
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
    readout_bodies: 2{wall_rule_line}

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
        - {{name: fixed, velocity: [0.0, 0.0]{outer_micro_rotation}}}
        - {{name: inner cylinder, velocity: [0.0, 0.0], angular_velocity: [0.0, 0.0, {wall_omega!r}], centre: [0.0, 0.0], micro_rotation: {micro_rotation}}}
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
    for name in tuple(RUNS) + tuple(NO_DIFFUSION_RUNS):
        p = parameters(name)
        directory = case_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        reach = OUTER + 7.0 * p["spacing"]
        title = (f"micropolar Couette flow {name}" if p["kind"] == "micropolar"
                 else f"the Newtonian control {name} of the micropolar Couette runs (c = 0)")
        fields = {**p, "micro_rotation": "follow" if p["micro_rotation"] == "follow" else 0, "outer_micro_rotation": "",
                  "wall_rule_line": ("\n    wall_micro_rotation: free" if p.get("wall_rule") == "free" else "")}
        if p["micro_rotation"] == "family":
            fields.update(micro_rotation=repr(p["inner_wall_spin"]),
                          outer_micro_rotation=f", micro_rotation: {p['outer_wall_spin']!r}")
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


def readout_parts(simulators: list, bodies: int) -> tuple:
    """The read-out's torque about z on every body, split on the host: (the moment of the wall pairs' forces
    sum (r_i - r_b) x F_i, the rest = the pairs' share of -m Theta dw/dt), each (bodies,). The bodies' reference
    points are the origin here."""
    force_moment, couple = np.zeros(bodies), np.zeros(bodies)
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["micropolar_readout", "position_voxel_id", "velocity_mass"])
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        readout = np.frombuffer(raw["micropolar_readout"], dtype=np.float32)[:capacity * bodies * 8]
        readout = readout.reshape(capacity, bodies, 2, 4)[rows][alive].astype(np.float64)
        arm = position[alive, :2].astype(np.float64)
        for body in range(bodies):
            moment = (arm[:, 0] * readout[:, body, 0, 1] - arm[:, 1] * readout[:, body, 0, 0]).sum()
            force_moment[body] += moment
            couple[body] += readout[:, body, 1, 2].sum() - moment
    return force_moment, couple


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = (arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "") + chapter.label_suffix(arguments)
             + arguments.suffix)
    out = (NO_DIFFUSION_ROOT if arguments.name in NO_DIFFUSION_RUNS else OUT_ROOT) / label
    out.mkdir(parents=True, exist_ok=True)
    case = chapter.prepare(load_case_v7(case_directory(arguments.name) / "case.yaml"), arguments)
    p["epsilon_squared_factor"] = chapter.epsilon_squared_factor_of(case)
    p["density_storage"] = arguments.density_storage
    case = chapter.with_diagnostics(case)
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
    sums = {key: np.zeros(bins) for key in ("count", "velocity", "spin", "exact_velocity", "exact_spin", "radius",
                                            "departure", "exact_departure", "half_vorticity", "spin_square_error",
                                            "departure_square", "velocity_square_error")}
    scalars = {"samples": 0, "velocity_square_error": 0.0, "spin_square_error": 0.0, "particles": 0,
               "radial_moment": 0.0, "radius_square": 0.0, "radial_largest": 0.0, "departure_square_error": 0.0,
               "readout_force_moment": 0.0, "readout_couple": 0.0,
               **{key: 0.0 for key in chapter.ENERGY_KEYS}}
    particle_area = math.pi * (OUTER ** 2 - INNER ** 2) / int(case.initial.positions.shape[0])
    history = []
    began = time.perf_counter()

    def exact_fields(radius: np.ndarray) -> tuple:
        if solution is None:
            # the control's w is the passive zero field; a run without diffusion: the constant half vorticity
            return (reference.newtonian_couette_velocity(radius, INNER, OUTER, WALL_SPEED, 0.0),
                    np.full_like(radius, p.get("exact_spin", 0.0)))
        return reference.velocity(solution, radius), reference.micro_rotation(solution, radius)

    def exact_departure(radius: np.ndarray) -> np.ndarray:
        return np.zeros_like(radius) if solution is None else reference.spin_departure(solution, radius)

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
            state = chapter.read_diagnostics(simulators)
            state["spin"] = state["angular_velocity"]
            positions, velocities = state["positions"], state["velocities"]
            radius = np.hypot(positions[:, 0], positions[:, 1])
            azimuthal = (-positions[:, 1] * velocities[:, 0] + positions[:, 0] * velocities[:, 1]) / radius
            radial = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / radius
            spin = state["spin"][:, 2]
            exact_velocity, exact_spin = exact_fields(radius)
            # the departure of w from half the vorticity, with the solver's own curl v
            departure = spin - 0.5 * state["curl_velocity"][:, 2]
            departure_exact = exact_departure(radius)
            terms = chapter.energy_terms(state, particle_area, case.physics.micro_inertia, p["viscosity"],
                                         p["coupling"], p["viscosity_rotation"])
            for key in chapter.ENERGY_KEYS:
                scalars[key] += terms[key]
            scalars["departure_square_error"] += float(((departure - departure_exact) ** 2).sum())
            force_moment, couple = readout_parts(simulators, int(case.physics.micropolar_readout_bodies))
            scalars["readout_force_moment"] += float(force_moment[1])
            scalars["readout_couple"] += float(couple[1])
            index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
            for key, values in (("count", None), ("velocity", azimuthal), ("spin", spin),
                                ("exact_velocity", exact_velocity), ("exact_spin", exact_spin), ("radius", radius),
                                ("departure", departure), ("exact_departure", departure_exact),
                                ("half_vorticity", 0.5 * state["curl_velocity"][:, 2]),
                                ("spin_square_error", (spin - exact_spin) ** 2),
                                ("departure_square", departure ** 2),
                                ("velocity_square_error", (azimuthal - exact_velocity) ** 2)):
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
        if step == total_steps and arguments.save_state:
            chapter.write_checkpoint(out / "final_state.npz", simulators, step)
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
               "departure": (sums["departure"] / count).tolist(),
               "exact_departure": (sums["exact_departure"] / count).tolist(), "edges": edges.tolist(),
               # per bin: the mean of the solver's own curl v / 2, the rms of w - w_exact, of w - curl v / 2 and of
               # v_theta - v_exact over the particles
               "half_vorticity": (sums["half_vorticity"] / count).tolist(),
               "spin_rms_error": np.sqrt(sums["spin_square_error"] / count).tolist(),
               "departure_rms": np.sqrt(sums["departure_square"] / count).tolist(),
               "velocity_rms_error": np.sqrt(sums["velocity_square_error"] / count).tolist()}
    # the profile's torque: C2 (or beta) from a least-squares fit of the binned v_theta, weighted by the counts
    mean_radius = sums["radius"] / count
    weights = np.sqrt(sums["count"])
    fit_force_part = fit_couple_part = 0.0
    if solution is None:
        basis = np.column_stack([mean_radius, 1.0 / mean_radius])
        coefficients = np.linalg.lstsq(basis * weights[:, None], (sums["velocity"] / count) * weights, rcond=None)[0]
        # the control: nu; a run without diffusion: nu - c / 2 (c = 0 in the control)
        fit_torque = -4.0 * math.pi * DENSITY * (p["viscosity"] - 0.5 * p["coupling"]) * float(coefficients[1])
        fit_constants = [float(coefficients[0]), float(coefficients[1])]
    else:
        basis = reference.velocity_basis_functions(mean_radius, p["length"], INNER, OUTER)
        basis = np.asarray(basis, dtype=np.float64)
        if basis.shape[0] != mean_radius.size:
            basis = basis.T
        # the Bessel columns enter v with the factor kappa l / (mu + kappa); the fit's second coefficient is C2
        coefficients = np.linalg.lstsq(basis * weights[:, None], (sums["velocity"] / count) * weights, rcond=None)[0]
        fit_torque = (-2.0 * math.pi * DENSITY * (2.0 * (p["viscosity"] - p["coupling"]) + p["coupling"])
                      * float(coefficients[1]))
        # the fitted profile's two parts of the torque on the inner cylinder (reference.torque_parts): the fit's four
        # coefficients are C1 / (2 mu + kappa), C2 and the two scaled Bessel amplitudes times kappa l / (mu + kappa)
        import dataclasses
        bessel_factor = p["coupling"] * p["length"] / p["viscosity"]
        fitted = dataclasses.replace(
            solution, first_integral_constant=float(coefficients[0]) * (solution.shear_viscosity * 2.0
                                                                       + solution.coupling_viscosity),
            potential_vortex_constant=float(coefficients[1]),
            scaled_first_kind_amplitude=float(coefficients[2]) / bessel_factor,
            scaled_second_kind_amplitude=-float(coefficients[3]) / bessel_factor)
        fit_force_part, fit_couple_part = (float(part) for part in reference.torque_parts(fitted, INNER))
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
        "fit_constants": fit_constants if solution is None else None,
        "torque_fit_force_part": fit_force_part if solution is not None else fit_torque,
        "torque_fit_couple_part": fit_couple_part if solution is not None else 0.0,
        "exact_budget": None if solution is None else reference.budget(solution, WALL_SPEED, 0.0),
        "readout_force_moment": scalars["readout_force_moment"] / scalars["samples"],
        "readout_couple": scalars["readout_couple"] / scalars["samples"],
        # the window's mean energy terms, times rho: watts (joules) per unit depth
        **{f"energy_{key}": DENSITY * scalars[key] / scalars["samples"] for key in chapter.ENERGY_KEYS},
        # the control's w is the passive zero field: no departure to compare
        "departure_rms_error_over_omega": None if p["kind"] == "newtonian" else math.sqrt(
            scalars["departure_square_error"] / scalars["particles"]) / p["omega"],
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
    if arguments.save_state:
        print(f"[micropolar_couette] {label}: the last state -> {(out / 'final_state.npz').relative_to(REPOSITORY_ROOT)}",
              flush=True)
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
        if not path.exists() or name.endswith(STOPPED_SUFFIX):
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
        wall_spin = p.get("inner_wall_spin", p["omega"] if p["micro_rotation"] == "follow" else 0.0)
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
        # the family w_b = s A has its own table (command_family): its D passes through zero at s = 1
        if row["kind"] != "micropolar" or row["micro_rotation"] == "family":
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
            p["inner_wall_spin"], p["outer_wall_spin"])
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
                     and abs(change["epsilon_squared_factor"] / EPSILON_SQUARED_FACTOR - 1.0) < 1e-9),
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


WALL_LAYERS = 2                            # the radial bins of dx next to each wall the wall check lists


def command_wall_check(arguments) -> int:
    """The coupling-share round, the wall with xi = 0: the runs of NO_DIFFUSION_RUNS against the Newtonian flow of
    viscosity nu - c / 2 -> claude/micropolar_crossing/wall_check_<tag>.json. Per run: the torque of the profile fit
    against the closed form and against the control's fit; w against the exact constant half vorticity A (all
    particles, and the mean of each of the WALL_LAYERS bins next to each wall); the solver's own curl v / 2 in those
    bins; w - curl v / 2; v_theta against the Newtonian profile."""
    rate, _ = reference.newtonian_couette_constants(INNER, OUTER, WALL_SPEED, 0.0)
    rows = []
    for name in NO_DIFFUSION_RUNS:
        path = NO_DIFFUSION_ROOT / name / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        p = summary["parameters"]
        profile = {key: np.asarray(values) for key, values in summary["profile"].items()}
        control_path = OUT_ROOT / f"n{p['resolution']:03d}_newtonian" / "summary.json"
        control = json.loads(control_path.read_text(encoding="utf-8")) if control_path.exists() else None
        weights = profile["count"] / profile["count"].sum()
        layers = list(range(WALL_LAYERS)) + list(range(-WALL_LAYERS, 0))
        row = {
            "run": name, "resolution": p["resolution"], "wall_rule": p["wall_rule"],
            "relaxation_time": p["relaxation_time"], "viscosity": p["viscosity"], "coupling": p["coupling"],
            "micro_inertia": p["micro_inertia"], "time": summary["time"],
            "exact_torque": summary["exact_torque_inner"], "torque_fit": summary["torque_fit"],
            "torque_fit_deviation": summary["torque_fit_deviation"],
            "control": None if control is None else control["name"],
            "control_torque_fit_deviation": None if control is None else control["torque_fit_deviation"],
            "torque_fit_against_control": (None if control is None
                                           else summary["torque_fit"] / control["torque_fit"] - 1.0),
            "half_vorticity_exact": rate,
            "spin_rms_error_over_half_vorticity": summary["spin_rms_error_over_omega"] * p["omega"] / abs(rate),
            "spin_bin_largest_error_over_half_vorticity": float(np.abs(profile["spin"] / rate - 1.0).max()),
            "departure_rms_over_half_vorticity": summary["departure_rms_error_over_omega"] * p["omega"] / abs(rate),
            "velocity_rms_error_over_wall_speed": summary["velocity_rms_error_over_wall_speed"],
            "velocity_bin_largest_error_over_wall_speed":
                float(np.abs(profile["velocity"] - profile["exact_velocity"]).max()) / WALL_SPEED,
            "radial_largest_over_wall_speed": summary["radial_largest_over_wall_speed"],
            "wall_layers": [{"bin": int(index if index >= 0 else profile["radius"].size + index),
                             "radius": float(profile["radius"][index]),
                             "distance_over_spacing": float(min(profile["radius"][index] - INNER,
                                                                OUTER - profile["radius"][index]) / p["spacing"]),
                             "spin_over_half_vorticity": float(profile["spin"][index] / rate),
                             "spin_rms_error_over_half_vorticity": float(profile["spin_rms_error"][index] / abs(rate)),
                             "solver_half_vorticity_over_exact": float(profile["half_vorticity"][index] / rate),
                             "departure_over_half_vorticity": float(profile["departure"][index] / abs(rate)),
                             "velocity_error_over_wall_speed":
                                 float((profile["velocity"][index] - profile["exact_velocity"][index]) / WALL_SPEED)}
                            for index in layers],
            "interior_spin_over_half_vorticity":
                float((weights * profile["spin"])[WALL_LAYERS:-WALL_LAYERS].sum()
                      / weights[WALL_LAYERS:-WALL_LAYERS].sum() / rate),
            "profile": {key: profile[key].tolist() for key in ("radius", "velocity", "exact_velocity", "spin",
                                                                "half_vorticity", "departure", "spin_rms_error",
                                                                "departure_rms", "velocity_rms_error", "count")}}
        rows.append(row)
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"wall_check_{arguments.tag}.json"
    path.write_text(json.dumps({"half_vorticity_exact": rate, "wall_layers": WALL_LAYERS, "runs": rows}, indent=1),
                    encoding="utf-8", newline="\n")
    for row in rows:
        against = ("" if row["torque_fit_against_control"] is None
                   else f", against the control's fit {100 * row['torque_fit_against_control']:+.3f} % (the control "
                        f"{100 * row['control_torque_fit_deviation']:+.3f} %)")
        print(f"{row['run']:>22} ({row['wall_rule']}): torque fit {100 * row['torque_fit_deviation']:+.3f} %{against}; "
              f"v rms {row['velocity_rms_error_over_wall_speed']:.2e} U, largest bin "
              f"{row['velocity_bin_largest_error_over_wall_speed']:.2e} U; w / A - 1: rms "
              f"{100 * row['spin_rms_error_over_half_vorticity']:.2f} %, largest bin "
              f"{100 * row['spin_bin_largest_error_over_half_vorticity']:.2f} %, interior "
              f"{100 * (row['interior_spin_over_half_vorticity'] - 1.0):+.3f} %; w - curl v / 2 rms "
              f"{100 * row['departure_rms_over_half_vorticity']:.3f} % of A")
        for layer in row["wall_layers"]:
            print(f"{'':>22}   bin at {layer['distance_over_spacing']:.2f} dx from the wall: w / A "
                  f"{layer['spin_over_half_vorticity']:.4f} (rms error {100 * layer['spin_rms_error_over_half_vorticity']:.2f} %), "
                  f"solver's curl v / 2 over A {layer['solver_half_vorticity_over_exact']:.4f}, v - v_exact "
                  f"{layer['velocity_error_over_wall_speed']:+.2e} U")
    print(f"[micropolar_couette] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def command_family(arguments) -> int:
    """claude/micropolar_mechanism_report.md, M1: the runs of FAMILY (w_b = s alpha on both walls, s = 0, 1, 2) and
    their control against the closed form -> claude/micropolar_crossing/wall_family_<tag>.json. Per s: the torque on
    the inner cylinder (the profile fit and its two parts; the read-out's two parts and their sum, raw and with the
    mass factor and the coupling terms' surface term), the torque change D against the control, the profiles'
    errors, Phi_r from the run's w and the solver's own curl v."""
    from experiment.v7.utils.case_loader_v7 import _calibrate_particle_volume
    control = json.loads((OUT_ROOT / "n100_newtonian" / "summary.json").read_text(encoding="utf-8"))
    control_profile = {key: np.asarray(values) for key, values in control["profile"].items()}
    rate, _ = reference.newtonian_couette_constants(INNER, OUTER, WALL_SPEED, 0.0)
    newtonian_torque = control["exact_torque_inner"]
    newtonian_power = -newtonian_torque * WALL_SPEED / INNER
    rows = []
    for factor, name in sorted(FAMILY.items()):
        path = OUT_ROOT / name / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        p, exact = summary["parameters"], summary["exact_budget"]
        profile = {key: np.asarray(values) for key, values in summary["profile"].items()}
        mass_factor = (_calibrate_particle_volume(p["support"], p["spacing"] / 2.0, 2, "grid") * summary["particles"]
                       / (math.pi * (OUTER ** 2 - INNER ** 2)))
        # the coupling terms' torque on the inner cylinder that the wall pairs do not hold (command_table)
        surface_term = DENSITY * p["coupling"] * 2.0 * math.pi * INNER ** 2 * (p["omega"] - p["inner_wall_spin"])
        readout_corrected = summary["torque_inner"] / mass_factor + surface_term
        change_exact = exact["torque"] / newtonian_torque - 1.0
        change_fit = summary["torque_fit"] / control["torque_fit"] - 1.0
        departure_largest = float(np.abs(profile["exact_departure"]).max())
        weights = profile["count"] / profile["count"].sum()
        row = {
            "run": name, "wall_spin_factor": factor, "wall_spin": p["inner_wall_spin"],
            "wall_spin_over_omega": p["inner_wall_spin"] / p["omega"], "newtonian_half_vorticity": rate,
            "exact": {**exact, "change": change_exact, "newtonian_torque": newtonian_torque,
                      "newtonian_power": newtonian_power,
                      "couple_power": exact["couple_power_inner"] + exact["couple_power_outer"]},
            "torque_fit": summary["torque_fit"], "torque_fit_deviation": summary["torque_fit_deviation"],
            "torque_fit_against_control": summary["torque_fit"] / control["torque_fit"] - 1.0,
            "torque_fit_force_part": summary["torque_fit_force_part"],
            "torque_fit_couple_part": summary["torque_fit_couple_part"],
            "torque_fit_force_part_deviation": summary["torque_fit_force_part"] / exact["torque_force"] - 1.0,
            "torque_fit_couple_part_minus_exact_over_torque":
                (summary["torque_fit_couple_part"] - exact["torque_couple"]) / abs(exact["torque"]),
            "change_fit": change_fit, "change_exact": change_exact,
            "change_fit_minus_exact": change_fit - change_exact,
            "readout_torque": summary["torque_inner"], "readout_force_moment": summary["readout_force_moment"],
            "readout_couple": summary["readout_couple"], "mass_factor": mass_factor,
            "coupling_surface_term": surface_term, "readout_torque_corrected": readout_corrected,
            "readout_torque_deviation": summary["torque_inner"] / exact["torque"] - 1.0,
            "readout_torque_corrected_deviation": readout_corrected / exact["torque"] - 1.0,
            "readout_force_moment_over_mass_factor_against_exact_force_part":
                summary["readout_force_moment"] / mass_factor / exact["torque_force"] - 1.0,
            "readout_couple_over_mass_factor": summary["readout_couple"] / mass_factor,
            "velocity_rms_over_wall_speed": summary["velocity_rms_error_over_wall_speed"],
            "spin_rms_over_omega": summary["spin_rms_error_over_omega"],
            "departure_rms_over_omega": summary["departure_rms_error_over_omega"],
            "departure_exact_largest_over_omega": departure_largest / p["omega"],
            "dissipation_rotation": summary["energy_dissipation_rotation"],
            "dissipation_rotation_exact": exact["dissipation_rotation"],
            "dissipation_rotation_deviation": (summary["energy_dissipation_rotation"] / exact["dissipation_rotation"]
                                               - 1.0 if exact["dissipation_rotation"] > 0.0 else None),
            "dissipation_rotation_over_newtonian_power": summary["energy_dissipation_rotation"] / newtonian_power,
            # against the control, bin by bin (the same lattice): the difference a Newtonian-equivalent run may have
            "velocity_difference_from_control_rms_over_wall_speed":
                float(np.sqrt((weights * (profile["velocity"] - control_profile["velocity"]) ** 2).sum()))
                / WALL_SPEED,
            "spin_minus_wall_value_rms_over_omega":
                float(np.sqrt((weights * (profile["spin"] - p["inner_wall_spin"]) ** 2).sum())) / p["omega"],
            "profile": {key: profile[key].tolist() for key in ("radius", "velocity", "spin", "departure",
                                                                "exact_departure", "exact_spin", "exact_velocity")}}
        rows.append(row)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = {"control": {"run": "n100_newtonian", "torque_fit": control["torque_fit"],
                         "torque_fit_deviation": control["torque_fit_deviation"],
                         "exact_torque": newtonian_torque, "readout_torque": control["torque_inner"],
                         "velocity_rms_over_wall_speed": control["velocity_rms_error_over_wall_speed"]},
             "runs": rows}
    path = TABLES / f"wall_family_{arguments.tag}.json"
    path.write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
    for row in rows:
        exact = row["exact"]
        rotation = ("n/a" if row["dissipation_rotation_deviation"] is None
                    else f"{100 * row['dissipation_rotation_deviation']:+.2f} %")
        print(f"s = {row['wall_spin_factor']:g} ({row['run']}): torque exact {exact['torque']:+.3f} = force "
              f"{exact['torque_force']:+.3f} + couple {exact['torque_couple']:+.3f}; fit {row['torque_fit']:+.3f} "
              f"({100 * row['torque_fit_deviation']:+.3f} %), parts {row['torque_fit_force_part']:+.3f} / "
              f"{row['torque_fit_couple_part']:+.3f}; D exact {row['change_exact']:+.5f} fit {row['change_fit']:+.5f}; "
              f"read-out {row['readout_torque']:+.2f} = {row['readout_force_moment']:+.2f} + "
              f"{row['readout_couple']:+.2f}, corrected {row['readout_torque_corrected']:+.2f} "
              f"({100 * row['readout_torque_corrected_deviation']:+.2f} %); w rms {row['spin_rms_over_omega']:.2e}, "
              f"r rms {row['departure_rms_over_omega']:.2e} Omega (largest {row['departure_exact_largest_over_omega']:.3f}); "
              f"Phi_r {row['dissipation_rotation']:.3f} (exact {row['dissipation_rotation_exact']:.3f}, {rotation}); "
              f"v - control rms {row['velocity_difference_from_control_rms_over_wall_speed']:.2e} U")
    print(f"[micropolar_couette] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted([name for name in RUNS
                                                              if not name.endswith(STOPPED_SUFFIX)]
                                                             + list(NO_DIFFUSION_RUNS)))
    run.add_argument("--device", default="1")
    run.add_argument("--time", type=float, default=2.0)
    run.add_argument("--window", type=float, default=0.1, help="the last fraction of the time the profiles average")
    run.add_argument("--sample-cadences", type=int, default=1)
    run.add_argument("--suffix", default="")
    run.add_argument("--save-state", action="store_true",
                     help="keep the last state as <run>/final_state.npz (micropolar_chapter.write_checkpoint)")
    chapter.add_run_options(run)
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    family = commands.add_parser("family")
    family.add_argument("--tag", default="chapter")
    wall_check = commands.add_parser("wall-check")
    wall_check.add_argument("--tag", default="share")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "table": command_table,
            "family": command_family, "wall-check": command_wall_check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
