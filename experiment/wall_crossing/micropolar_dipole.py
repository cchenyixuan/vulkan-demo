"""
micropolar_dipole.py - the normal collision of a dipole with a no-slip wall (Clercx & Bruneau, Computers & Fluids 35
(2006) 245-279) on wall_boundary crossing: the Newtonian control against the benchmark's tables, micropolar fluids
against the control (thesis chapter 6, claude/thesis_data/ch6_micropolar).

Box [-1, 1]^2 (half-width W = 1 m), four half-spaces at rest with w_b = 0. Two shielded monopoles
omega = +-omega_e (1 - r^2 / r0^2) exp(-r^2 / r0^2), r0 = 0.1, at (0, +0.1) (positive) and (0, -0.1) (negative);
omega_e = 299.528385375226 gives E(0) = 1/2 int u^2 = 2 (rms velocity U = 1 m/s) and Omega(0) = 1/2 int omega^2 = 800,
the reference values of the paper. The dipole moves in +x and meets the wall x = W first at t of about 0.37.

Reynolds number U W / nu_inf = 625 for every run, nu_inf = (mu + kappa / 2) / rho. Micropolar runs: kappa / mu = 3,
Theta = l^2 (or a fraction of it, MICRO_INERTIA_FACTOR), w(0) = omega / 2 from the analytic vorticity. The control is
the same build with nu = nu_inf and nu_t = -nu (c = 0), w(0) = 0. c0 = 600 m/s (Mach 0.018 on the largest initial
speed 11 m/s), h = 5 dx, the numerics of the micropolar cavity case; the density starts uniform.

    cases   cases/micropolar_crossing/dipole_<run>/
    run     one run: samples (energy, enstrophy, palinstrophy, vorticity extrema, the wall x = W) on a grid of one
            spacing, vorticity fields every SNAPSHOT_INTERVAL -> logs/micropolar/dipole/<label>/
    table   the runs against the benchmark and against the control -> claude/micropolar_crossing/dipole_<tag>.json

The sensitivity round (claude/micropolar_sensitivity_report.md; tables by micropolar_dipole_sensitivity.py) adds runs
whose output goes to logs/micropolar_sensitivity/dipole/<label>/:

    part A  SENSITIVITY_RUNS: larger micro-inertia (Theta = 100 l^2, 1000 l^2), w(0) = 0 instead of omega / 2
            (INITIAL_MICRO_ROTATION: half_vorticity, the default | zero), kappa / mu = 1 and 0.5, l = W / 25;
            kappa / mu = 10 at W / dx = 500 and 1000 (2026-12-20, a stronger coupling for the field export);
    part B  ROLE_TWO_RUNS: coefficients outside the admissible range (c > 2 nu, so nu - c / 2 <= 0), xi = 0,
            w(0) = 0, after Bender et al. (IEEE TVCG 25 (2019) 2284). Such a run may diverge, and nothing is done to
            keep it stable: every DIVERGENCE_CHECK_INTERVAL (W / U) the fluid's largest speed, largest |w| and
            largest density error are read; on a non-finite value or a speed above DIVERGENCE_SPEED the run stops
            and summary.json keeps the record ("diverged"). The runs of part A are checked at every defrag.
            ROLE_TWO_FREE_RUNS (2026-12-17) repeats them on the free wall of the micro-rotation
            (physics.micropolar.wall_micro_rotation: free; nothing else differs): <run>_free_n<N>.

The round of visible differences (2026-12-20 evening, claude/micropolar_mechanism_report.md section 15; tables and
quick-look figures by micropolar_dipole_visible.py) takes l towards the primary vortex's radius r0 = W / 10 with
Theta growing as l^2. VISIBLE_RUNS, output in logs/micropolar_visible/dipole/<label>/: micropolar runs as mp_l50
(w(0) = omega / 2, walls without spin, Re = 625 on mu + kappa / 2) with l = W / 20, W / 10, W / 5, Theta = 0.1, 1,
10 l^2 and kappa / mu = 3 or 10, and newt_mk_n<N>: the control's build with the viscosity mu + kappa of the
micropolar fluid (Re = 390.625 at kappa / mu = 3). Their energy terms are kept for the wall layer of 3 l as before
and also for the fixed layer of VISIBLE_FIXED_LAYER (that of the runs with l = W / 50): <term>_wall_fixed,
<term>_interior_fixed. newt_re500_n1000 and newt_re450_n1000 (report section 16): the same Newtonian build with the
viscosity U W / Re of VISIBLE_REYNOLDS (Re = 500, 450: 1.25 and 1.389 (mu + kappa / 2)), compared with mp_l50_n1000 and
mp_l10_j01_n1000.

The coupling-share round (claude/micropolar_mechanism_report.md, the section on the scan of kappa; table by
micropolar_dipole_sensitivity.py share) keeps nu = (mu + kappa) / rho = U W / 625, the coefficient in front of lap v,
and raises the share s = c / nu = kappa / (mu + kappa) inside the admissible range (c <= nu, mu >= 0). SHARE_RUNS,
output in logs/micropolar_share/dipole/<label>/:

    lower    the Newtonian fluid of viscosity nu - c / 2 = nu (1 - s / 2): what the flow feels when w follows curl v / 2
             (the upper baseline, viscosity nu: w at rest, is the control of RUNS);
    series A xi = 0, w(0) = 0, Theta = 2 c tau with tau = 0.001, 0.1, 1 W / U; the free wall of the micro-rotation
             (physics.micropolar.wall_micro_rotation: free, shaders/micropolar.glsl): without diffusion w has no
             wall condition, and the default rule's w_b = 0 in c curl w is a wall traction the fluid does not have
             (the runs of part B, 2026-12-12, had it);
    series B Theta = SHARE_MICRO_INERTIA, xi = (nu - c / 2) Theta (so Theta is the critical micro-inertia
             xi / (nu - c / 2) for every s), w(0) = omega / 2, walls without spin.

The wall layer of the energy terms is SHARE_WALL_LAYER for every run of the round. Every run is checked at each
defrag like the runs of part A.

The grid estimators (Grid, extrema, wall_fit) are those of the old adami-wall study (branch v10-showcase,
experiment/validation/micropolar_dipole.py), unchanged.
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

CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
OUT_ROOT = chapter.LOGS / "dipole"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
HALF_WIDTH = 1.0                      # W (m)
RMS_VELOCITY = 1.0                    # U (m/s): E(0) = 2 on the box of area 4
REYNOLDS = 625.0                      # U W / nu_inf
FAR_VISCOSITY = RMS_VELOCITY * HALF_WIDTH / REYNOLDS
MONOPOLE_RADIUS = 0.1                 # r0
EXTREMUM_VORTICITY = 299.528385375226  # omega_e: E(0) = 2 on [-1, 1]^2
MONOPOLES = ((0.0, 0.1, +1.0), (0.0, -0.1, -1.0))   # (x, y, sign of the core vorticity)
END_TIME = 1.0
DENSITY = 1000.0
SOUND_SPEED = 600.0
SUPPORT_SPACINGS = 5
CFL = 0.15
COUPLING_RATIO = 3.0                  # kappa / mu of the micropolar runs
CONTROL_LENGTH = 1.0 / 50.0           # the control's passive w: Theta and xi of the run with l = W / 50
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}

# Clercx & Bruneau (2006), Re = 625, normal collision: spectral (SM) and finite-difference (FD) values
BENCHMARK = {
    "enstrophy_peaks": {"SM": [(0.3711, 933.6), (0.6479, 305.2)], "FD": [(0.371, 932.8), (0.647, 305.2)]},
    "palinstrophy_peaks": {"SM": [(0.3624, 1.386e7), (0.6521, 6.777e5)], "FD": [(0.363, 1.296e7), (0.653, 6.561e5)]},
    # t -> (energy, enstrophy, palinstrophy)
    "global": {"SM": {0.25: (1.5022, 472.6, 3.99e5), 0.50: (1.0130, 380.6, 5.53e5), 0.75: (0.7673, 255.2, 4.87e5)},
               "FD": {0.25: (1.502, 472.7, 3.91e5), 0.50: (1.013, 380.4, 5.49e5), 0.75: (0.767, 255.0, 4.73e5)}},
    "initial": {"energy": 2.0, "enstrophy": 800.0, "palinstrophy": 4.42e5},
    # the positive primary vortex: (t, x, y, omega_max)
    "primary": {"SM": [(0.6, 0.818, 0.165, 158.9), (1.0, 0.805, 0.254, 102.6)],
                "FD": [(0.625, 0.832, 0.166, 154.2), (1.0, 0.805, 0.254, 102.6)]},
}

# run -> (N: dx = W / N, l / W or None for the control)
RUNS = {
    "control_n250": (250, None),
    "control_n500": (500, None),
    "control_n1000": (1000, None),
    "mp_l50_n250": (250, 1.0 / 50.0),
    "mp_l50_n500": (500, 1.0 / 50.0),
    "mp_l100_n1000": (1000, 1.0 / 100.0),
    "mp_l50_n1000": (1000, 1.0 / 50.0),
    "mp_l25_n1000": (1000, 1.0 / 25.0),
    "mp_l50_j01_n1000": (1000, 1.0 / 50.0),
    # the micro-inertia in the collision (exploration): Theta = l^2 / 10 and 10 l^2 beside mp_l50_n500
    "mp_l50_j01_n500": (500, 1.0 / 50.0),
    "mp_l50_j10_n500": (500, 1.0 / 50.0),
}
MICRO_INERTIA_FACTOR = {"mp_l50_j01_n1000": 0.1, "mp_l50_j01_n500": 0.1, "mp_l50_j10_n500": 10.0}   # Theta / l^2

# ---- the sensitivity round, part A: run -> (N, l / W, Theta / l^2, kappa / mu, w(0))
SENSITIVITY_ROOT = REPOSITORY_ROOT / "logs" / "micropolar_sensitivity" / "dipole"
INITIAL_MICRO_ROTATION = ("half_vorticity", "zero")
SENSITIVITY_RUNS = {
    "mp_l50_j100_n500": (500, 1.0 / 50.0, 100.0, COUPLING_RATIO, "half_vorticity"),
    "mp_l50_j1000_n500": (500, 1.0 / 50.0, 1000.0, COUPLING_RATIO, "half_vorticity"),
    "mp_l50_j100_zero_n500": (500, 1.0 / 50.0, 100.0, COUPLING_RATIO, "zero"),
    "mp_l50_j1000_zero_n500": (500, 1.0 / 50.0, 1000.0, COUPLING_RATIO, "zero"),
    "mp_l50_zero_n500": (500, 1.0 / 50.0, 1.0, COUPLING_RATIO, "zero"),
    "mp_l50_k1_n500": (500, 1.0 / 50.0, 1.0, 1.0, "half_vorticity"),
    "mp_l50_k05_n500": (500, 1.0 / 50.0, 1.0, 0.5, "half_vorticity"),
    "mp_l25_n500": (500, 1.0 / 25.0, 1.0, COUPLING_RATIO, "half_vorticity"),
    # a stronger coupling for the whole collision (2026-12-20): kappa / mu = 10, the rest as mp_l50_n500 / _n1000
    "mp_l50_k10_n500": (500, 1.0 / 50.0, 1.0, 10.0, "half_vorticity"),
    "mp_l50_k10_n1000": (1000, 1.0 / 50.0, 1.0, 10.0, "half_vorticity"),
}

# ---- visible differences (2026-12-20 evening): run -> (N, l / W or None, Theta / l^2, kappa / mu); None: the
# Newtonian fluid of viscosity mu + kappa of the micropolar fluid with that kappa / mu (newt_mk)
VISIBLE_ROOT = REPOSITORY_ROOT / "logs" / "micropolar_visible" / "dipole"
VISIBLE_FIXED_LAYER = 3.0 * CONTROL_LENGTH * HALF_WIDTH     # 0.06 W: the wall layer of the runs with l = W / 50
VISIBLE_RUNS = {
    "mp_l20_n500": (500, 1.0 / 20.0, 1.0, COUPLING_RATIO),
    "mp_l10_n500": (500, 1.0 / 10.0, 1.0, COUPLING_RATIO),
    "mp_l5_n500": (500, 1.0 / 5.0, 1.0, COUPLING_RATIO),
    "mp_l10_j01_n500": (500, 1.0 / 10.0, 0.1, COUPLING_RATIO),
    "mp_l5_j01_n500": (500, 1.0 / 5.0, 0.1, COUPLING_RATIO),
    "mp_l10_j10_n500": (500, 1.0 / 10.0, 10.0, COUPLING_RATIO),
    "mp_l10_k10_n500": (500, 1.0 / 10.0, 1.0, 10.0),
    "newt_mk_n500": (500, None, None, COUPLING_RATIO),
    # part 2: the run chosen from the quick looks of part 1 at W / dx = 1000, and its Newtonian fluid mu + kappa
    "mp_l10_j01_n1000": (1000, 1.0 / 10.0, 0.1, COUPLING_RATIO),
    "newt_mk_n1000": (1000, None, None, COUPLING_RATIO),
    # intermediate-viscosity Newtonian controls (2026-12-20 evening, report section 16): Re of VISIBLE_REYNOLDS
    "newt_re500_n1000": (1000, None, None, COUPLING_RATIO),
    "newt_re450_n1000": (1000, None, None, COUPLING_RATIO),
}
# a Newtonian run of VISIBLE_RUNS listed here has the viscosity U W / Re (Re = 625 is the control, mu + kappa / 2)
# instead of mu + kappa; the passive w as in newt_mk
VISIBLE_REYNOLDS = {"newt_re500_n1000": 500.0, "newt_re450_n1000": 450.0}


def _role_two_runs() -> dict:
    """Part B: run -> (N, nu, c, Theta); xi = 0 and w(0) = 0 in every one. B1 keeps the control's viscosity
    nu = 1 / 625 with c / nu = 2 and 5 and the relaxation time tau = Theta / (2 c) = 0.1, 1, 10 W / U; B2 takes
    the numbers of Bender et al. in units of W and U: c = 0.05 and 0.4, Theta = 2, with nu = 1 / 625 and nu = 0.
    Each at W / dx = 250 and 500 (only the runs the report lists are made)."""
    runs = {}
    for resolution in (250, 500):
        for ratio in (2, 5):
            for tag, relaxation_time in (("01", 0.1), ("1", 1.0), ("10", 10.0)):
                coupling = ratio * FAR_VISCOSITY
                runs[f"role2_c{ratio}_tau{tag}_n{resolution}"] = (resolution, FAR_VISCOSITY, coupling,
                                                                 2.0 * coupling * relaxation_time)
        for tag, coupling in (("005", 0.05), ("04", 0.4)):
            runs[f"bender_c{tag}_nu_n{resolution}"] = (resolution, FAR_VISCOSITY, coupling, 2.0)
            runs[f"bender_c{tag}_nu0_n{resolution}"] = (resolution, 0.0, coupling, 2.0)
    return runs


ROLE_TWO_RUNS = _role_two_runs()


def role_two_free_name(name: str) -> str:
    """role2_c2_tau10_n250 -> role2_c2_tau10_free_n250."""
    stem, resolution = name.rsplit("_n", 1)
    return f"{stem}_free_n{resolution}"


# part B on the free wall: run -> the run of ROLE_TWO_RUNS it repeats (only the wall rule of w differs)
ROLE_TWO_FREE_RUNS = {role_two_free_name(name): name for name in ROLE_TWO_RUNS}

# ---- the coupling-share round: run -> (N, series, s = c / nu, tau or None); nu = FAR_VISCOSITY in series A and B
SHARE_ROOT = REPOSITORY_ROOT / "logs" / "micropolar_share" / "dipole"
SHARE_VALUES = {"025": 0.25, "050": 0.5, "075": 0.75, "100": 1.0}
SHARE_RELAXATION_TIMES = {"0001": 0.001, "01": 0.1, "1": 1.0}      # tau = Theta / (2 c) of series A (W / U)
SHARE_MICRO_INERTIA = 6.0e-4          # Theta of series B: 1.5 l^2 with l = W / 50
SHARE_WALL_LAYER = 0.06               # W: the wall layer of the energy terms (3 l with l = W / 50)


def _share_runs() -> dict:
    runs = {}
    for resolution in (500, 1000):
        for tag, share in SHARE_VALUES.items():
            runs[f"share_low_s{tag}_n{resolution}"] = (resolution, "lower", share, None)
            for time_tag, relaxation_time in SHARE_RELAXATION_TIMES.items():
                runs[f"share_a_s{tag}_tau{time_tag}_n{resolution}"] = (resolution, "a", share, relaxation_time)
            runs[f"share_b_s{tag}_n{resolution}"] = (resolution, "b", share, None)
    return runs


SHARE_RUNS = _share_runs()
ALL_RUNS = (tuple(RUNS) + tuple(SENSITIVITY_RUNS) + tuple(ROLE_TWO_RUNS) + tuple(SHARE_RUNS)
            + tuple(ROLE_TWO_FREE_RUNS) + tuple(VISIBLE_RUNS))
DIVERGENCE_SPEED = 20.0 * RMS_VELOCITY      # the largest initial speed is 11 U
DIVERGENCE_CHECK_INTERVAL = 0.001           # W / U between two checks of a run of ROLE_TWO_RUNS


class Diverged(RuntimeError):
    """Raised by a run's check when the state is non-finite or the largest speed passes the limit."""

    def __init__(self, record: dict):
        super().__init__(f"diverged: {record}")
        self.record = record
SNAPSHOT_INTERVAL = 0.025
SAMPLE_INTERVAL = 0.01
WINDOW_INTERVAL = 0.0025
WINDOWS = ((0.30, 0.44), (0.58, 0.72))   # around the first and the second collision
EXTREMA_KEPT = 6

CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_dipole.py cases (thesis chapter 6): {title}.
# Box [-1, 1]^2, four walls at rest (w_b = 0); dx = W / {resolution} = {spacing!r}, h = 5 dx = {support!r};
# {viscosity_note}; nu = {viscosity!r}, nu_t = {viscosity_transfer!r}
# (c = {coupling!r}), xi = {viscosity_rotation!r}, Theta = {micro_inertia!r}; c0 = {sound!r}, cfl {cfl!r}:
# dt = {timestep!r}. The numerics of the micropolar cavity case (cases/micropolar_crossing/cavity_mp_n250).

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
    initial: zero{wall_rule_line}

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
        - {{type: half_space, name: left, point: [-1.0, 0.0], normal: [1, 0.0]}}
        - {{type: half_space, name: right, point: [1.0, 0.0], normal: [-1, 0.0]}}
        - {{type: half_space, name: bottom, point: [0.0, -1.0], normal: [0.0, 1]}}
        - {{type: half_space, name: top, point: [0.0, 1.0], normal: [0.0, -1]}}
      bodies:
        - {{name: fixed, velocity: [0.0, 0.0]}}
      lattice_fill:
        fluid_material: dipole_fluid
        wall_material: dipole_wall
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

MATERIALS_TEXT = """# dipole-wall collision, run {name}
dipole_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {viscosity!r}
  viscosity_transfer: {viscosity_transfer!r}
  viscosity_rotation: {viscosity_rotation!r}

dipole_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {viscosity!r}
"""


def parameters(name: str) -> dict:
    if name in ROLE_TWO_RUNS or name in ROLE_TWO_FREE_RUNS:
        return role_two_parameters(name)
    if name in SHARE_RUNS:
        return share_parameters(name)
    if name in VISIBLE_RUNS:
        return visible_parameters(name)
    if name in SENSITIVITY_RUNS:
        resolution, length, inertia_factor, coupling_ratio, initial_micro_rotation = SENSITIVITY_RUNS[name]
    else:
        resolution, length = RUNS[name]
        inertia_factor, coupling_ratio = MICRO_INERTIA_FACTOR.get(name, 1.0), COUPLING_RATIO
        initial_micro_rotation = "zero" if length is None else "half_vorticity"
    spacing = HALF_WIDTH / resolution
    support = SUPPORT_SPACINGS * spacing
    solver = reference.solver_parameters_from_design(FAR_VISCOSITY, coupling_ratio,
                                                     (length or CONTROL_LENGTH) * HALF_WIDTH)
    p = {"name": name, "resolution": resolution, "spacing": spacing, "support": support,
         "kind": "newtonian" if length is None else "micropolar",
         "length": None if length is None else length * HALF_WIDTH, "far_viscosity": FAR_VISCOSITY,
         "timestep": CFL * support / SOUND_SPEED, "cfl": CFL, "sound": SOUND_SPEED,
         "micro_inertia": solver.micro_inertia * inertia_factor,
         "viscosity_rotation": solver.viscosity_rotation,
         "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR,
         "initial_micro_rotation": initial_micro_rotation, "coupling_ratio": coupling_ratio,
         "group": "sensitivity" if name in SENSITIVITY_RUNS else "chapter",
         "viscosity_note": f"Re = U W / nu_inf = 625 (nu_inf = {FAR_VISCOSITY!r})"}
    if length is None:
        p.update(viscosity=FAR_VISCOSITY, viscosity_transfer=-FAR_VISCOSITY, coupling=0.0)
    else:
        p.update(viscosity=solver.viscosity, viscosity_transfer=solver.viscosity_transfer,
                 coupling=solver.coupling_coefficient)
    return p


def visible_parameters(name: str) -> dict:
    """A run of VISIBLE_RUNS. Micropolar: as mp_l50 (Re = 625 on nu_inf = (mu + kappa / 2) / rho, gamma from l,
    w(0) = omega / 2) with its own l, Theta / l^2 and kappa / mu. newt_mk: the control's build (c = 0, the passive w
    of the run with l = W / 50) with nu = (mu + kappa) / rho of the micropolar fluid of that kappa / mu."""
    resolution, length, inertia_factor, coupling_ratio = VISIBLE_RUNS[name]
    spacing = HALF_WIDTH / resolution
    support = SUPPORT_SPACINGS * spacing
    solver = reference.solver_parameters_from_design(FAR_VISCOSITY, coupling_ratio,
                                                     (length or CONTROL_LENGTH) * HALF_WIDTH)
    p = {"name": name, "resolution": resolution, "spacing": spacing, "support": support,
         "kind": "newtonian" if length is None else "micropolar",
         "length": None if length is None else length * HALF_WIDTH,
         "timestep": CFL * support / SOUND_SPEED, "cfl": CFL, "sound": SOUND_SPEED,
         "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR, "coupling_ratio": coupling_ratio,
         "group": "visible", "fixed_wall_layer": VISIBLE_FIXED_LAYER}
    if length is None and name in VISIBLE_REYNOLDS:
        reynolds = VISIBLE_REYNOLDS[name]
        viscosity = RMS_VELOCITY * HALF_WIDTH / reynolds
        passive = reference.solver_parameters_from_design(FAR_VISCOSITY, COUPLING_RATIO, CONTROL_LENGTH * HALF_WIDTH)
        p.update(far_viscosity=viscosity, viscosity=viscosity, viscosity_transfer=-viscosity, reynolds=reynolds,
                 coupling=0.0, micro_inertia=passive.micro_inertia, viscosity_rotation=passive.viscosity_rotation,
                 initial_micro_rotation="zero",
                 viscosity_note=(f"the Newtonian fluid of Re = U W / nu = {reynolds:g}: nu = {viscosity!r} = "
                                 f"{REYNOLDS / reynolds:.6g} (mu + kappa / 2)"))
    elif length is None:
        passive = reference.solver_parameters_from_design(FAR_VISCOSITY, COUPLING_RATIO, CONTROL_LENGTH * HALF_WIDTH)
        p.update(far_viscosity=solver.viscosity, viscosity=solver.viscosity, viscosity_transfer=-solver.viscosity,
                 coupling=0.0, micro_inertia=passive.micro_inertia, viscosity_rotation=passive.viscosity_rotation,
                 initial_micro_rotation="zero",
                 viscosity_note=(f"the Newtonian fluid of viscosity mu + kappa of the micropolar fluid with kappa / mu "
                                 f"= {coupling_ratio:g}: Re = U W / nu = {1.0 / solver.viscosity:.6g}"))
    else:
        p.update(far_viscosity=FAR_VISCOSITY, viscosity=solver.viscosity, viscosity_transfer=solver.viscosity_transfer,
                 coupling=solver.coupling_coefficient, micro_inertia=solver.micro_inertia * inertia_factor,
                 viscosity_rotation=solver.viscosity_rotation, initial_micro_rotation="half_vorticity",
                 viscosity_note=f"Re = U W / nu_inf = 625 (nu_inf = {FAR_VISCOSITY!r})")
    return p


def role_two_parameters(name: str) -> dict:
    """A run of ROLE_TWO_RUNS: nu, c = nu + nu_t and Theta as given, xi = 0, w(0) = 0. far_viscosity is
    nu - c / 2, zero or negative here; length is None (no l exists: the wall layer of the energy terms is that of
    the control, 0.06 W). A run of ROLE_TWO_FREE_RUNS: the same numbers, and wall_rule free (repeats: the run of
    ROLE_TWO_RUNS it is the copy of)."""
    repeats = ROLE_TWO_FREE_RUNS.get(name)
    resolution, viscosity, coupling, micro_inertia = ROLE_TWO_RUNS[repeats or name]
    spacing = HALF_WIDTH / resolution
    support = SUPPORT_SPACINGS * spacing
    p = {"name": name, "resolution": resolution, "spacing": spacing, "support": support, "kind": "micropolar",
            "length": None, "far_viscosity": viscosity - 0.5 * coupling,
            "timestep": CFL * support / SOUND_SPEED, "cfl": CFL, "sound": SOUND_SPEED,
            "micro_inertia": micro_inertia, "viscosity_rotation": 0.0,
            "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR,
            "initial_micro_rotation": "zero", "coupling_ratio": None, "group": "role_two",
            "viscosity": viscosity, "viscosity_transfer": coupling - viscosity, "coupling": coupling,
            "relaxation_time": micro_inertia / (2.0 * coupling),
            "viscosity_note": (f"outside the admissible range (c > 2 nu): nu - c / 2 = "
                               f"{viscosity - 0.5 * coupling!r}, tau = Theta / (2 c) = "
                               f"{micro_inertia / (2.0 * coupling)!r}")}
    if repeats is not None:
        p.update(wall_rule="free", repeats=repeats)
    return p


def share_parameters(name: str) -> dict:
    """A run of SHARE_RUNS (module docstring). nu = FAR_VISCOSITY and c = s nu in series A and B; the lower baseline
    is the control's build (c = 0, a passive w) with the viscosity nu (1 - s / 2). length: l of the micropolar fluid
    of series B, l^2 = xi nu / (c (2 nu - c)) = Theta / (2 s); None otherwise."""
    resolution, series, share, relaxation_time = SHARE_RUNS[name]
    spacing = HALF_WIDTH / resolution
    support = SUPPORT_SPACINGS * spacing
    coupling = share * FAR_VISCOSITY
    lower_viscosity = FAR_VISCOSITY - 0.5 * coupling
    p = {"name": name, "resolution": resolution, "spacing": spacing, "support": support,
         "timestep": CFL * support / SOUND_SPEED, "cfl": CFL, "sound": SOUND_SPEED,
         "epsilon_squared_factor": chapter.EPSILON_SQUARED_FACTOR, "coupling_ratio": None, "group": "share",
         "series": series, "share": share, "relaxation_time": relaxation_time, "length": None,
         "wall_layer": SHARE_WALL_LAYER, "far_viscosity": lower_viscosity,
         "wall_rule": "free" if series == "a" else "body"}
    if series == "lower":
        p.update(kind="newtonian", viscosity=lower_viscosity, viscosity_transfer=-lower_viscosity, coupling=0.0,
                 micro_inertia=SHARE_MICRO_INERTIA, viscosity_rotation=lower_viscosity * SHARE_MICRO_INERTIA,
                 initial_micro_rotation="zero",
                 viscosity_note=(f"the lower baseline of s = {share:g}: the Newtonian fluid of viscosity "
                                 f"nu (1 - s / 2) = {lower_viscosity!r}, Re = {1.0 / lower_viscosity:.6g}"))
    elif series == "a":
        p.update(kind="micropolar", viscosity=FAR_VISCOSITY, viscosity_transfer=coupling - FAR_VISCOSITY,
                 coupling=coupling, micro_inertia=2.0 * coupling * relaxation_time, viscosity_rotation=0.0,
                 initial_micro_rotation="zero",
                 viscosity_note=(f"series A, s = c / nu = {share:g}: xi = 0, w(0) = 0, tau = Theta / (2 c) = "
                                 f"{relaxation_time!r}"))
    else:
        p.update(kind="micropolar", viscosity=FAR_VISCOSITY, viscosity_transfer=coupling - FAR_VISCOSITY,
                 coupling=coupling, micro_inertia=SHARE_MICRO_INERTIA,
                 viscosity_rotation=lower_viscosity * SHARE_MICRO_INERTIA, initial_micro_rotation="half_vorticity",
                 length=math.sqrt(SHARE_MICRO_INERTIA / (2.0 * share)),
                 viscosity_note=(f"series B, s = c / nu = {share:g}: Theta = {SHARE_MICRO_INERTIA!r}, "
                                 f"xi = (nu - c / 2) Theta, w(0) = omega / 2"))
    return p


def case_directory(name: str) -> pathlib.Path:
    return CASES / f"dipole_{name}"


def output_root(name: str) -> pathlib.Path:
    """Where a run's output goes: the chapter's runs under logs/micropolar_mechanism, this round's under
    logs/micropolar_sensitivity."""
    if name in SHARE_RUNS:
        return SHARE_ROOT
    if name in VISIBLE_RUNS:
        return VISIBLE_ROOT
    return OUT_ROOT if name in RUNS else SENSITIVITY_ROOT


def run_directory(label: str) -> pathlib.Path:
    """The directory of a finished or running label, in any root."""
    for root in (SHARE_ROOT, SENSITIVITY_ROOT, OUT_ROOT, VISIBLE_ROOT):
        if (root / label).exists():
            return root / label
    return (SHARE_ROOT if label.startswith("share_") else SENSITIVITY_ROOT) / label


def command_cases(arguments) -> int:
    for name in ALL_RUNS:
        p = parameters(name)
        directory = case_directory(name)
        directory.mkdir(parents=True, exist_ok=True)
        reach = HALF_WIDTH + 7.0 * p["spacing"]
        if p["group"] == "share":
            title = f"dipole-wall collision, run {name} of the coupling-share round"
        elif p["group"] == "visible":
            title = (f"dipole-wall collision, run {name} of the round of visible differences: "
                     + (f"the Newtonian fluid of Re = {p['reynolds']:g} (viscosity {REYNOLDS / p['reynolds']:.6g} "
                        f"(mu + kappa / 2))" if "reynolds" in p else
                        f"the Newtonian fluid of viscosity mu + kappa (kappa / mu = {p['coupling_ratio']:g})"
                        if p["kind"] == "newtonian" else
                        f"micropolar, l = {p['length']:g}, Theta = {p['micro_inertia'] / p['length'] ** 2:g} l^2, "
                        f"kappa / mu = {p['coupling_ratio']:g}, w(0) = omega / 2"))
        elif p["kind"] == "newtonian":
            title = f"dipole-wall collision, the Newtonian control {name}"
        elif p["group"] == "role_two":
            title = f"dipole-wall collision, run {name} (xi = 0, w(0) = 0; micropolar_dipole.py, part B)"
            if p.get("wall_rule") == "free":
                title += f"; {p['repeats']} on the free wall of the micro-rotation"
        else:
            title = f"dipole-wall collision, micropolar run {name} (l = {p['length']:g})"
            if p["group"] == "sensitivity":
                title += (f", kappa / mu = {p['coupling_ratio']:g}, w(0) = "
                          + ("omega / 2" if p["initial_micro_rotation"] == "half_vorticity" else "0"))
        wall_rule_line = "\n    wall_micro_rotation: free" if p.get("wall_rule") == "free" else ""
        text = CASE_TEXT.format(title=title, radius=p["spacing"] / 2.0, origin=p["spacing"] / 2.0, low=-reach,
                                high=reach, wall_rule_line=wall_rule_line, **p)
        for file_name, content in (("case.yaml", text), ("materials.yaml", MATERIALS_TEXT.format(**p))):
            path = directory / file_name
            if not path.exists() or path.read_text(encoding="utf-8") != content:      # a run may be reading it
                path.write_text(content, encoding="utf-8", newline="\n")
        print(f"[micropolar_dipole] {directory.relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt "
              f"{p['timestep']:g}, steps {int(round(END_TIME / p['timestep']))}", flush=True)
    return 0


def analytic_fields(x: np.ndarray, y: np.ndarray) -> dict:
    """Velocity and vorticity of the two isolated monopoles (eq. 7 and 10 of the paper)."""
    u, v, vorticity = (np.zeros_like(x) for _ in range(3))
    for centre_x, centre_y, sign in MONOPOLES:
        offset_x, offset_y = x - centre_x, y - centre_y
        ratio = (offset_x ** 2 + offset_y ** 2) / MONOPOLE_RADIUS ** 2
        envelope = np.exp(-ratio)
        amplitude = 0.5 * sign * EXTREMUM_VORTICITY
        u += -amplitude * offset_y * envelope
        v += amplitude * offset_x * envelope
        vorticity += sign * EXTREMUM_VORTICITY * (1.0 - ratio) * envelope
    return {"u": u, "v": v, "vorticity": vorticity}


class Grid:
    """Cell-centred nodes of [-1, 1]^2 at the particle spacing. Particle values go to the nodes by the quadratic
    B-spline (three nodes per axis) normalised by the deposited volume (Shepard); the fluid within 1.5 dx of a
    wall is mirrored across it with the velocity and w reversed (the no-slip, no-spin extension), so the nodes next
    to a wall see a full neighbourhood. Derivatives: central differences, the ghost node across a wall being the
    odd reflection of the first node."""

    PAD = 3                    # padding nodes on every side: a mirrored particle lies up to 1.5 dx outside

    def __init__(self, resolution: int):
        self.count = 2 * resolution
        self.spacing = HALF_WIDTH / resolution
        self.axis = -HALF_WIDTH + self.spacing * (np.arange(self.count) + 0.5)
        self.padded = self.count + 2 * self.PAD

    def _mirrored(self, position: np.ndarray, odd: list):
        reach = HALF_WIDTH - 1.5 * self.spacing
        positions, odd_values = [position], [list(odd)]
        for axis in (0, 1):
            for side in (-1.0, 1.0):
                near = (side * position[:, axis] > reach)
                if not near.any():
                    continue
                mirrored = position[near].copy()
                mirrored[:, axis] = 2.0 * side * HALF_WIDTH - mirrored[:, axis]
                positions.append(mirrored)
                odd_values.append([-values[near] for values in odd])
        # corners: across both walls (the reflection through the corner keeps the sign of odd fields)
        for side_x in (-1.0, 1.0):
            for side_y in (-1.0, 1.0):
                near = (side_x * position[:, 0] > reach) & (side_y * position[:, 1] > reach)
                if not near.any():
                    continue
                mirrored = position[near].copy()
                mirrored[:, 0] = 2.0 * side_x * HALF_WIDTH - mirrored[:, 0]
                mirrored[:, 1] = 2.0 * side_y * HALF_WIDTH - mirrored[:, 1]
                positions.append(mirrored)
                odd_values.append([values[near] for values in odd])
        position = np.concatenate(positions)
        odd = [np.concatenate([group[index] for group in odd_values]) for index in range(len(odd))]
        return position, odd

    def deposit(self, position: np.ndarray, odd: list) -> list:
        """Node values (count x count, index 0 = x) of the fields `odd` (reversed across a wall)."""
        position, fields = self._mirrored(position.astype(np.float64), odd)
        coordinate = (position + HALF_WIDTH) / self.spacing - 0.5
        nearest = np.rint(coordinate).astype(np.int64)
        offset = coordinate - nearest
        weights = [0.5 * (0.5 - offset) ** 2, 0.75 - offset ** 2, 0.5 * (0.5 + offset) ** 2]
        size = self.padded * self.padded
        volume = np.zeros(size)
        sums = [np.zeros(size) for _ in fields]
        for step_x in range(3):
            column = nearest[:, 0] + (step_x - 1) + self.PAD
            for step_y in range(3):
                row = nearest[:, 1] + (step_y - 1) + self.PAD
                flat = column * self.padded + row
                weight = weights[step_x][:, 0] * weights[step_y][:, 1]
                volume += np.bincount(flat, weight, size)
                for total, values in zip(sums, fields):
                    total += np.bincount(flat, weight * values, size)
        inner = (slice(self.PAD, self.PAD + self.count), slice(self.PAD, self.PAD + self.count))
        volume = volume.reshape(self.padded, self.padded)[inner]
        safe = np.where(volume > 0.0, volume, 1.0)
        return [np.where(volume > 0.0, total.reshape(self.padded, self.padded)[inner] / safe, 0.0) for total in sums]

    @staticmethod
    def odd_padded(values: np.ndarray) -> np.ndarray:
        padded = np.pad(values, 1, mode="symmetric")
        padded[0, :] *= -1.0
        padded[-1, :] *= -1.0
        padded[:, 0] *= -1.0
        padded[:, -1] *= -1.0
        return padded

    def vorticity(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """dv/dx - du/dy at the nodes (index 0 = x, index 1 = y)."""
        u_padded, v_padded = self.odd_padded(u), self.odd_padded(v)
        dv_dx = (v_padded[2:, 1:-1] - v_padded[:-2, 1:-1]) / (2.0 * self.spacing)
        du_dy = (u_padded[1:-1, 2:] - u_padded[1:-1, :-2]) / (2.0 * self.spacing)
        return dv_dx - du_dy


def extrema(field: np.ndarray, axis: np.ndarray, sign: float, kept: int = EXTREMA_KEPT,
            threshold: float = 10.0) -> np.ndarray:
    """Local extrema of sign * field above threshold (5 x 5 neighbourhood) in the upper half y > 0: rows (value,
    x, y) refined by a parabola through the node and its two neighbours on each axis, strongest first."""
    from scipy.ndimage import maximum_filter
    signed = sign * field
    peak = (signed == maximum_filter(signed, size=5, mode="nearest")) & (signed > threshold)
    peak[:, : field.shape[1] // 2] = False
    rows = []
    for column, row in zip(*np.nonzero(peak)):
        value = signed[column, row]
        position = []
        for axis_index, (low, high) in enumerate(((column - 1, column + 1), (row - 1, row + 1))):
            index = column if axis_index == 0 else row
            if low < 0 or high >= field.shape[axis_index]:
                position.append(axis[index])
                continue
            if axis_index == 0:
                left, right = signed[low, row], signed[high, row]
            else:
                left, right = signed[column, low], signed[column, high]
            curvature = left - 2.0 * value + right
            shift = 0.5 * (left - right) / curvature if curvature < 0.0 else 0.0
            position.append(axis[index] + float(np.clip(shift, -0.5, 0.5)) * (axis[1] - axis[0]))
        rows.append((sign * value, position[0], position[1]))
    rows.sort(key=lambda entry: -abs(entry[0]))
    table = np.full((kept, 3), np.nan)
    if rows:
        table[:min(kept, len(rows))] = np.asarray(rows[:kept])
    return table


def wall_fit(position: np.ndarray, value_list: list, spacing: float) -> tuple:
    """Slopes a of value = a s + b s^2 (value 0 on the wall) at the wall x = W, s = W - x, from the fluid within
    4 dx of it, per bin of 2 dx in y. Returns the bin centres and one array of slopes per value."""
    distance = HALF_WIDTH - position[:, 0]
    chosen = distance < 4.0 * spacing
    s = distance[chosen]
    width = 2.0 * spacing
    bins = int(round(2.0 * HALF_WIDTH / width))
    index = np.clip(((position[chosen, 1] + HALF_WIDTH) / width).astype(np.int64), 0, bins - 1)
    second = np.bincount(index, s ** 2, bins)
    third = np.bincount(index, s ** 3, bins)
    fourth = np.bincount(index, s ** 4, bins)
    determinant = second * fourth - third ** 2
    safe = np.where(np.abs(determinant) > 0.0, determinant, 1.0)
    slopes = []
    for values in value_list:
        chosen_values = values[chosen]
        first_moment = np.bincount(index, chosen_values * s, bins)
        second_moment = np.bincount(index, chosen_values * s ** 2, bins)
        slopes.append(np.where(np.abs(determinant) > 0.0, (first_moment * fourth - second_moment * third) / safe,
                               np.nan))
    centres = -HALF_WIDTH + width * (np.arange(bins) + 0.5)
    return centres, slopes


WALL_LAYER_LENGTHS = 3.0                 # the wall layer of the energy terms: within this many l of any wall
# vorticity_square = sum V |omega|^2 of the solver's curl: Phi_N = (nu - c / 2) x it, which is 0 when c = 2 nu
ENERGY_NAMES = tuple(f"{key}{region}" for key in chapter.ENERGY_KEYS + ("vorticity_square",)
                     for region in ("", "_wall", "_interior"))
# the runs with p["fixed_wall_layer"] (VISIBLE_RUNS): the same terms for a wall layer of that fixed width
FIXED_LAYER_NAMES = tuple(f"{key}{region}" for key in chapter.ENERGY_KEYS + ("vorticity_square",)
                          for region in ("_wall_fixed", "_interior_fixed"))


def energy_names_of(p: dict) -> tuple:
    return ENERGY_NAMES + (FIXED_LAYER_NAMES if p.get("fixed_wall_layer") else ())


def energy_record(state: dict, p: dict) -> dict:
    """The energy terms of a state of micropolar_chapter.read_diagnostics (per unit density and depth), of the whole
    box, of the wall layer (within WALL_LAYER_LENGTHS l of any wall; the control: l of the run with l = W / 50) and
    of the interior; with p["fixed_wall_layer"] also of the layer of that width and its interior (_wall_fixed,
    _interior_fixed). energy = K + S."""
    position = state["positions"]
    reach = p.get("wall_layer") or WALL_LAYER_LENGTHS * (p["length"] or CONTROL_LENGTH * HALF_WIDTH)
    layer = (np.abs(position[:, 0]) > HALF_WIDTH - reach) | (np.abs(position[:, 1]) > HALF_WIDTH - reach)
    regions = {"wall": layer, "interior": ~layer}
    fixed = p.get("fixed_wall_layer")
    if fixed:
        fixed_layer = (np.abs(position[:, 0]) > HALF_WIDTH - fixed) | (np.abs(position[:, 1]) > HALF_WIDTH - fixed)
        regions.update(wall_fixed=fixed_layer, interior_fixed=~fixed_layer)
    volume = (2.0 * HALF_WIDTH) ** 2 / position.shape[0]
    terms = chapter.energy_terms(state, volume, p["micro_inertia"], p["viscosity"], p["coupling"],
                                 p["viscosity_rotation"], regions)
    terms["energy"] = terms["kinetic"] + terms["spin"]
    square = (state["curl_velocity"] ** 2).sum(axis=1)
    terms.update(vorticity_square=float(volume * square.sum()), vorticity_square_wall=float(volume * square[layer].sum()),
                 vorticity_square_interior=float(volume * square[~layer].sum()))
    if fixed:
        terms.update(vorticity_square_wall_fixed=float(volume * square[fixed_layer].sum()),
                     vorticity_square_interior_fixed=float(volume * square[~fixed_layer].sum()))
    return terms


def state_extremes(simulators: list) -> dict:
    """The largest speed, the largest |w| and the largest |rho / rho_0 - 1| of the alive own rows of every slab,
    and whether any of the three fields holds a non-finite value."""
    speed, spin, density_error, finite = 0.0, 0.0, 0.0, True
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "angular_velocity",
                                                "density_pressure"])
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)

        def own(name: str, width: int = 4) -> np.ndarray:
            return np.frombuffer(raw[name], dtype=np.float32)[:capacity * width].reshape(capacity, width)[rows]

        position, velocity = own("position_voxel_id"), own("velocity_mass")
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        velocity, angular = velocity[alive, :3], own("angular_velocity")[alive, :3]
        density = own("density_pressure", 2)[alive, 0]                          # (rho, P) per particle
        with np.errstate(invalid="ignore", over="ignore"):
            speed_square = np.einsum("ij,ij->i", velocity, velocity, dtype=np.float64)
            spin_square = np.einsum("ij,ij->i", angular, angular, dtype=np.float64)
            error = np.abs(density.astype(np.float64) / DENSITY - 1.0)
            finite = finite and bool(np.isfinite(speed_square).all() and np.isfinite(spin_square).all()
                                     and np.isfinite(error).all() and np.isfinite(position[alive, :3]).all())
            speed = max(speed, float(np.sqrt(np.nanmax(speed_square, initial=0.0))))
            spin = max(spin, float(np.sqrt(np.nanmax(spin_square, initial=0.0))))
            density_error = max(density_error, float(np.nanmax(error, initial=0.0)))
    return {"largest_speed": speed, "largest_micro_rotation": spin, "largest_density_error": density_error,
            "nonfinite": not finite}


def diagnostics(grid: Grid, position: np.ndarray, velocity: np.ndarray, spin, area: float, keep_fields: bool) -> dict:
    """Everything a sample records from the fluid (position, velocity: (n, 2); spin w_z: (n,) or None)."""
    u, v = velocity[:, 0], velocity[:, 1]
    nodes = grid.deposit(position, [u, v] + ([spin] if spin is not None else []))
    grid_u, grid_v = nodes[0], nodes[1]
    grid_spin = nodes[2] if spin is not None else None
    vorticity = grid.vorticity(grid_u, grid_v)
    cell = grid.spacing ** 2
    gradient_x, gradient_y = np.gradient(vorticity, grid.spacing)
    result = {
        "kinetic_energy": 0.5 * area * float((u ** 2 + v ** 2).sum()),
        "energy_grid": 0.5 * cell * float((grid_u ** 2 + grid_v ** 2).sum()),
        "enstrophy": 0.5 * cell * float((vorticity ** 2).sum()),
        "palinstrophy": 0.5 * cell * float((gradient_x ** 2 + gradient_y ** 2).sum()),
        "largest_speed": float(np.sqrt((u ** 2 + v ** 2).max())),
        "outside_box": int((np.abs(position) > HALF_WIDTH).any(axis=1).sum()),
        "positive_extrema": extrema(vorticity, grid.axis, +1.0),
        "negative_extrema": extrema(vorticity, grid.axis, -1.0),
    }
    # the wall x = W: u = 0 along it, so omega = dv/dx there, from v(s) = a s + b s^2 through the two nodes nearest
    # the wall (s = W - x); and the same from the particles within 4 dx of the wall (no grid smoothing)
    last, before = grid_v[-1, :], grid_v[-2, :]
    result["wall_vorticity"] = (-(9.0 * last - before) / (3.0 * grid.spacing)).astype(np.float32)
    fit_y, slopes = wall_fit(position, [v] + ([spin] if spin is not None else []), grid.spacing)
    result["wall_fit_y"] = fit_y.astype(np.float32)
    result["wall_fit_vorticity"] = (-slopes[0]).astype(np.float32)
    if spin is not None:
        result["wall_fit_spin_gradient"] = slopes[1].astype(np.float32)          # dw/ds at the wall, s = W - x
        departure = grid_spin - 0.5 * vorticity
        result["spin_departure"] = cell * float((departure ** 2).sum())
        result["spin_largest"] = float(np.abs(grid_spin).max())
    if keep_fields:
        result["field_vorticity"] = vorticity.astype(np.float16)
        if grid_spin is not None:
            result["field_spin_departure"] = (grid_spin - 0.5 * vorticity).astype(np.float16)
    return result


def sample_steps_of(timestep: float, steps: int, cadence: int, end_time: float) -> tuple:
    """(the steps that record a sample, those that also keep the fields)."""
    def to_steps(times) -> set:
        return {int(round(moment / timestep / cadence)) * cadence for moment in times}
    snapshots = to_steps(np.arange(SNAPSHOT_INTERVAL, end_time + 1e-9, SNAPSHOT_INTERVAL))
    chosen = to_steps(np.arange(SAMPLE_INTERVAL, end_time + 1e-9, SAMPLE_INTERVAL)) | snapshots
    for low, high in WINDOWS:
        chosen |= to_steps(np.arange(low, high + 1e-9, WINDOW_INTERVAL))
    chosen.add(steps)
    return (sorted(step for step in chosen if 0 < step <= steps),
            sorted(step for step in snapshots if 0 < step <= steps))


def command_run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.micropolar_couette import read_fluid

    p = parameters(arguments.name)
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = (arguments.name + (f"_k{len(devices)}" if len(devices) > 1 else "")
             + chapter.label_suffix(arguments) + arguments.suffix)
    out = output_root(arguments.name) / label
    (out / "fields").mkdir(parents=True, exist_ok=True)
    case = chapter.with_diagnostics(chapter.prepare(load_case_v7(case_directory(arguments.name) / "case.yaml"),
                                                    arguments))
    p["epsilon_squared_factor"] = chapter.epsilon_squared_factor_of(case)
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.end_time / timestep / cadence - 1e-9)) * cadence
    chosen, snapshots = sample_steps_of(timestep, total_steps, cadence, arguments.end_time)
    chosen_set, snapshot_set = set(chosen), set(snapshots)

    # the initial state: the analytic velocity; w = omega / 2 for a micropolar run (initial_micro_rotation
    # half_vorticity, the default) or 0 (zero); 0 for the control
    positions = case.initial.positions.astype(np.float64)
    fields = analytic_fields(positions[:, 0], positions[:, 1])
    velocities = np.zeros_like(case.initial.velocities)
    velocities[:, 0], velocities[:, 1] = fields["u"], fields["v"]
    case.initial.velocities = velocities.astype(np.float32)
    if p["initial_micro_rotation"] not in INITIAL_MICRO_ROTATION:
        raise ValueError(f"initial_micro_rotation {p['initial_micro_rotation']!r}: expected one of "
                         f"{', '.join(INITIAL_MICRO_ROTATION)}")
    half_vorticity = p["kind"] == "micropolar" and p["initial_micro_rotation"] == "half_vorticity"
    initial_spin = None
    if p["kind"] == "micropolar":
        initial_spin = 0.5 * fields["vorticity"] if half_vorticity else np.zeros(positions.shape[0])
    if half_vorticity:
        angular = np.zeros((positions.shape[0], 3), dtype=np.float32)
        angular[:, 2] = 0.5 * fields["vorticity"]
        case.initial.angular_velocities = angular
    particles = int(positions.shape[0])
    area = (2.0 * HALF_WIDTH) ** 2 / particles
    grid = Grid(p["resolution"])
    initial = diagnostics(grid, positions[:, :2], velocities[:, :2].astype(np.float64), initial_spin, area, False)
    print(f"[micropolar_dipole] {label}: {particles} particles, dt {timestep:g}, {total_steps} steps, "
          f"{len(chosen)} samples, {len(snapshots)} field snapshots; t = 0: K {initial['kinetic_energy']:.4f}, Omega "
          f"{initial['enstrophy']:.2f}, P {initial['palinstrophy']:.4g}, largest speed {initial['largest_speed']:.3f}",
          flush=True)

    # the energy with the spin's share: E = K + S; the micropolar run starts from w = omega / 2, the control from w = 0
    initial["spin_energy"] = (0.5 * p["micro_inertia"] * area * float(((0.5 * fields["vorticity"]) ** 2).sum())
                              if half_vorticity else 0.0)
    initial["energy"] = initial["kinetic_energy"] + initial["spin_energy"]
    scalar_keys = ("energy", "kinetic_energy", "spin_energy", "energy_grid", "enstrophy", "palinstrophy",
                   "largest_speed", "outside_box", "spin_departure", "spin_largest")
    array_keys = ("positive_extrema", "negative_extrema", "wall_vorticity", "wall_fit_vorticity",
                  "wall_fit_spin_gradient")
    series = {"step": [0], "time": [0.0]}
    for key in scalar_keys + array_keys:
        if key in initial:
            series[key] = [initial[key]]
    # the energy terms from the solver's own curl v and lap w: not known before the first force pass
    energy_names = energy_names_of(p)
    for name in energy_names:
        series[name] = [float("nan")]
    began = time.perf_counter()
    host_seconds = [0.0]
    # a run resumes from its checkpoint (the restart state; the samples so far are samples.npz), written with every
    # field snapshot; --fresh starts over
    checkpoint_path = out / "checkpoint.npz"
    saved = None if arguments.fresh else chapter.read_checkpoint(checkpoint_path)
    restart = None
    if saved is not None and saved["restart"]["step"] < total_steps and (out / "samples.npz").exists():
        restart = saved["restart"]
        with np.load(out / "samples.npz") as archive:
            kept = archive["step"] <= restart["step"]
            for key in series:
                series[key] = (list(archive[key][kept]) if key in archive.files
                               else [float("nan")] * int(kept.sum()))
        print(f"[micropolar_dipole] {label}: resuming from step {restart['step']} of {total_steps} "
              f"({len(series['step'])} samples kept)", flush=True)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        if step not in chosen_set:
            return
        started = time.perf_counter()
        state = chapter.read_diagnostics(simulators)
        state["spin"] = state["angular_velocity"]
        terms = energy_record(state, p)
        keep = step in snapshot_set
        result = diagnostics(grid, state["positions"][:, :2], state["velocities"][:, :2],
                             state["spin"][:, 2] if p["kind"] == "micropolar" else None,
                             (2.0 * HALF_WIDTH) ** 2 / state["positions"].shape[0], keep)
        result.update(energy=terms["energy"], spin_energy=terms["spin"],
                      **{name: terms[name] for name in energy_names})
        series["step"].append(step)
        series["time"].append(step * timestep)
        for key in series:
            if key in result:
                series[key].append(result[key])
        if keep:
            stored = {"vorticity": result["field_vorticity"]}
            if "field_spin_departure" in result:
                stored["spin_departure"] = result["field_spin_departure"]
            np.savez(out / "fields" / f"field_{step:08d}.npz", time=step * timestep, **stored)
        host_seconds[0] += time.perf_counter() - started
        if keep or step == total_steps:
            np.savez(out / "samples.npz", fit_y=initial["wall_fit_y"],
                     **{key: np.asarray(values) for key, values in series.items()})
            if step < total_steps:
                chapter.write_checkpoint(checkpoint_path, simulators, step)
            elapsed = time.perf_counter() - began
            print(f"[micropolar_dipole] {label} t = {step * timestep:.4f}: E {result['energy']:.4f}, Omega "
                  f"{result['enstrophy']:.2f}, largest speed {result['largest_speed']:.2f}, alive "
                  f"{state['positions'].shape[0]}, outside {result['outside_box']}; "
                  f"{(step - (restart['step'] if restart else 0)) / elapsed:.0f} steps/s "
                  f"(host {host_seconds[0]:.0f} s of {elapsed:.0f} s)", flush=True)

    # the divergence check (this round's runs; --divergence-check-steps): the last record is kept in watch.json
    check_steps = arguments.divergence_check_steps
    if check_steps is None:
        check_steps = {"chapter": 0, "sensitivity": cadence, "share": cadence, "visible": cadence,
                       "role_two": max(1, int(round(DIVERGENCE_CHECK_INTERVAL / timestep)))}[p["group"]]
    watch = {"largest_speed_seen": float(initial["largest_speed"]), "last": None}

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        record = state_extremes(simulators)
        record.update(step=step, time=step * timestep)
        watch["last"] = record
        watch["largest_speed_seen"] = max(watch["largest_speed_seen"], record["largest_speed"])
        if record["nonfinite"] or record["largest_speed"] > arguments.divergence_speed:
            raise Diverged(record)
        if step % cadence == 0:
            (out / "watch.json").write_text(json.dumps(watch, indent=1), encoding="utf-8", newline="\n")

    diverged = None
    try:
        outcome = run_chain(case, devices, total_steps, cadence, on_sample,
                            expected_uuids=None if arguments.any_device else [UUIDS[device] for device in devices],
                            application_name="micropolar_dipole", restart=restart,
                            check_cadence=check_steps, on_check=on_check if check_steps > 0 else None)
    except Diverged as stop:
        diverged = stop.record
        outcome = {"device_uuids": [UUIDS.get(device) for device in devices], "cuts": [],
                   "steps_per_second": (diverged["step"] - (restart["step"] if restart else 0))
                   / (time.perf_counter() - began)}
        print(f"[micropolar_dipole] {label}: DIVERGED at t = {diverged['time']:.5f} (step {diverged['step']}): "
              f"largest speed {diverged['largest_speed']:.4g}, largest |w| {diverged['largest_micro_rotation']:.4g}, "
              f"largest density error {diverged['largest_density_error']:.4g}, non-finite {diverged['nonfinite']}",
              flush=True)
    elapsed = time.perf_counter() - began
    np.savez(out / "samples.npz", fit_y=initial["wall_fit_y"],
             **{key: np.asarray(values) for key, values in series.items()})
    summary = {"name": label, "run": arguments.name, "parameters": p, "devices": devices,
               "density_storage": arguments.density_storage,
               "uuids": outcome["device_uuids"], "cuts": outcome["cuts"], "particles": particles,
               "steps": total_steps, "timestep": timestep,
               "time": float(series["time"][-1]) if diverged else total_steps * timestep,
               "diverged": diverged, "divergence_check_steps": check_steps,
               "divergence_speed": arguments.divergence_speed, "last_check": watch["last"],
               "largest_speed_seen": watch["largest_speed_seen"],
               "samples": len(series["step"]), "snapshot_steps": snapshots,
               "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": elapsed,
               "host_seconds": host_seconds[0],
               "initial": {key: float(initial[key]) for key in ("energy", "kinetic_energy", "spin_energy",
                                                                "enstrophy", "palinstrophy", "largest_speed")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_dipole] {label}: {'stopped' if diverged else 'done'}, "
          f"{outcome['steps_per_second']:.0f} steps/s, {elapsed:.0f} s", flush=True)
    return 0


def peaks_of(times: np.ndarray, values: np.ndarray, after: float = 0.2) -> list:
    """Local maxima of a series after `after` (time, value), each refined by a parabola through three samples."""
    found = []
    for index in range(1, len(values) - 1):
        if times[index] < after or not (values[index] >= values[index - 1] and values[index] > values[index + 1]):
            continue
        first, second = times[index] - times[index - 1], times[index + 1] - times[index]
        if abs(first - second) > 1e-9 * max(first, second):
            found.append((float(times[index]), float(values[index])))
            continue
        curvature = values[index - 1] - 2.0 * values[index] + values[index + 1]
        shift = 0.5 * (values[index - 1] - values[index + 1]) / curvature if curvature < 0.0 else 0.0
        found.append((float(times[index] + shift * first),
                      float(values[index] - 0.25 * (values[index - 1] - values[index + 1]) * shift)))
    return found


def load_run(label: str) -> dict:
    directory = run_directory(label)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    samples = dict(np.load(directory / "samples.npz"))
    return {"summary": summary, "samples": samples}


def at_time(samples: dict, key: str, moment: float):
    index = int(np.argmin(np.abs(samples["time"] - moment)))
    if abs(samples["time"][index] - moment) > 1e-6:
        return None
    return samples[key][index]


def analyse(label: str) -> dict:
    run = load_run(label)
    samples = run["samples"]
    times = samples["time"]
    row = {"name": label, "kind": run["summary"]["parameters"]["kind"],
           "resolution": run["summary"]["parameters"]["resolution"],
           "length": run["summary"]["parameters"]["length"], "particles": run["summary"]["particles"],
           "steps_per_second": run["summary"]["steps_per_second"], "devices": run["summary"]["devices"],
           "initial": run["summary"]["initial"]}
    peaks = peaks_of(times, samples["enstrophy"])
    # the two collisions: the largest maximum in each window
    row["enstrophy_peaks"] = []
    for low, high in WINDOWS:
        inside = [peak for peak in peaks if low <= peak[0] <= high]
        row["enstrophy_peaks"].append(max(inside, key=lambda peak: peak[1]) if inside else None)
    row["global"] = {}
    for moment in (0.25, 0.5, 0.75, 1.0):
        energy = at_time(samples, "energy", moment)
        if energy is not None:
            row["global"][str(moment)] = {"energy": float(energy),
                                          "enstrophy": float(at_time(samples, "enstrophy", moment)),
                                          "palinstrophy": float(at_time(samples, "palinstrophy", moment))}
    row["primary"] = {}
    for moment in (0.6, 0.625, 1.0):
        extremum = at_time(samples, "positive_extrema", moment)
        if extremum is not None:
            row["primary"][str(moment)] = {"vorticity": float(extremum[0, 0]), "x": float(extremum[0, 1]),
                                           "y": float(extremum[0, 2])}
    # the wall x = W at the first collision: the largest wall vorticity (particle fit) over the window
    window = (times >= WINDOWS[0][0] - 1e-9) & (times <= WINDOWS[0][1] + 1e-9)
    wall = np.abs(samples["wall_fit_vorticity"][window])
    if wall.size and np.isfinite(wall).any():
        row["wall_vorticity_largest"] = float(np.nanmax(wall))
        row["wall_vorticity_largest_time"] = float(times[window][int(np.nanargmax(np.nanmax(wall, axis=1)))])
    else:                                    # a run that stopped before the first collision
        row["wall_vorticity_largest"] = row["wall_vorticity_largest_time"] = None
    row["energy_end"] = float(samples["energy"][-1])
    row["end_time"] = float(times[-1])
    row["micro_inertia_over_length_square"] = (None if run["summary"]["parameters"]["length"] is None else
                                               run["summary"]["parameters"]["micro_inertia"]
                                               / run["summary"]["parameters"]["length"] ** 2)
    if "exchange" in samples:
        row["energy_terms"] = energy_analysis(samples, row["enstrophy_peaks"][0])
    return row


def energy_analysis(samples: dict, first_peak) -> dict:
    """claude/micropolar_mechanism_report.md, M3: the energy terms' series of a run (per unit density and depth;
    the box holds K(0) = 2). The closure dE/dt + Phi_N + Phi_r + Phi_gamma = 0 (E = K + S, walls at rest): the
    residual over the run; the exchange X = c sum V (w - omega / 2) . omega of the interior and of the wall layer,
    and the dissipation terms, integrated to the first maximum of the enstrophy and to the end. The terms come from
    the solver's own curl v and lap w, which the first sample (t = 0) does not have: the integrals start at the
    second sample."""
    times = samples["time"]
    valid = np.isfinite(samples["exchange"])
    time = times[valid]
    energy = samples["energy"][valid]
    dissipation = (samples["dissipation_newtonian"][valid] + samples["dissipation_rotation"][valid]
                   + samples["dissipation_gradient"][valid])
    rate = np.gradient(energy, time)
    residual = rate + dissipation
    inner = slice(1, -1)                         # the one-sided ends of the difference quotient are left out
    result = {
        "first_valid_time": float(time[0]),
        "kinetic_initial": float(samples["kinetic_energy"][0]), "spin_initial": float(samples["spin_energy"][0]),
        "kinetic_end": float(samples["kinetic_energy"][-1]), "spin_end": float(samples["spin_energy"][-1]),
        "spin_largest": float(np.nanmax(samples["spin_energy"])),
        "closure": {
            "residual_rms_over_dissipation_rms": float(np.sqrt((residual[inner] ** 2).mean())
                                                       / np.sqrt((dissipation[inner] ** 2).mean())),
            "residual_mean_over_dissipation_mean": float(residual[inner].mean() / dissipation[inner].mean()),
            "residual_largest_over_dissipation_largest": float(np.abs(residual[inner]).max()
                                                               / dissipation[inner].max()),
            "energy_drop": float(energy[0] - energy[-1]),
            "dissipation_integral": float(np.trapezoid(dissipation, time)),
            "energy_drop_over_dissipation_integral": float((energy[0] - energy[-1])
                                                           / np.trapezoid(dissipation, time))},
    }
    names = ("exchange", "exchange_interior", "exchange_wall", "dissipation_newtonian", "dissipation_rotation",
             "dissipation_rotation_interior", "dissipation_rotation_wall", "dissipation_gradient",
             "dissipation_gradient_interior", "dissipation_gradient_wall")
    spans = {"to_end": time <= time[-1] + 1e-12}
    if first_peak is not None:
        spans["to_first_peak"] = time <= first_peak[0] + 1e-12
        result["first_peak_time"] = float(first_peak[0])
    for span, chosen in spans.items():
        result[span] = {name: float(np.trapezoid(samples[name][valid][chosen], time[chosen])) for name in names}
        # the changes over the same span as the integrals: from the first sample that has the terms
        result[span]["spin_change"] = float(samples["spin_energy"][valid][chosen][-1]
                                            - samples["spin_energy"][valid][0])
        result[span]["kinetic_change"] = float(samples["kinetic_energy"][valid][chosen][-1]
                                               - samples["kinetic_energy"][valid][0])
    for name in ("exchange_interior", "exchange_wall"):
        values = samples[name][valid]
        result[f"{name}_largest"] = float(values[int(np.argmax(np.abs(values)))])
        result[f"{name}_largest_time"] = float(time[int(np.argmax(np.abs(values)))])
        result[f"{name}_positive_time_fraction"] = float((values > 0.0).mean())
    return result


def command_table(arguments) -> int:
    rows = {}
    for directory in sorted(OUT_ROOT.glob("*")):
        # the runs of the epsilon trial (label ..._eps<value>) are in epsilon_trial.json, not in the chapter's table
        if ((directory / "summary.json").exists() and not directory.name.endswith("_smoke")
                and "_eps" not in directory.name):
            rows[directory.name] = analyse(directory.name)
    for label, row in rows.items():
        if row["kind"] != "newtonian":
            continue
        row["against_benchmark"] = {}
        for source in ("SM", "FD"):
            entry = {}
            for index, (peak_time, peak_value) in enumerate(BENCHMARK["enstrophy_peaks"][source]):
                peak = row["enstrophy_peaks"][index]
                if peak is not None:
                    entry[f"enstrophy_peak_{index + 1}"] = {"time_difference": peak[0] - peak_time,
                                                            "value_deviation": peak[1] / peak_value - 1.0}
            for moment, (energy, enstrophy, _) in BENCHMARK["global"][source].items():
                mine = row["global"].get(str(moment))
                if mine:
                    entry[f"t{moment}"] = {"energy_deviation": mine["energy"] / energy - 1.0,
                                           "enstrophy_deviation": mine["enstrophy"] / enstrophy - 1.0}
            for moment, x, y, vorticity in BENCHMARK["primary"][source]:
                mine = row["primary"].get(str(moment))
                if mine:
                    entry[f"primary_t{moment}"] = {"vorticity_deviation": mine["vorticity"] / vorticity - 1.0,
                                                   "distance": math.hypot(mine["x"] - x, mine["y"] - y)}
            row["against_benchmark"][source] = entry
    for label, row in rows.items():
        if row["kind"] != "micropolar":
            continue
        ending = label[len(label.split("_eps")[0]):] if "_eps" in label else ""
        control = next((other for name, other in rows.items() if other["kind"] == "newtonian"
                        and other["resolution"] == row["resolution"] and len(other["devices"]) >= 1
                        and other["end_time"] >= row["end_time"] - 1e-9
                        and (name[len(name.split("_eps")[0]):] if "_eps" in name else "") == ending), None)
        if control is None:
            continue
        entry = {"control": control["name"]}
        for index in (0, 1):
            mine, other = row["enstrophy_peaks"][index], control["enstrophy_peaks"][index]
            entry[f"enstrophy_peak_{index + 1}"] = (None if mine is None or other is None else
                                                    {"time_difference": mine[0] - other[0],
                                                     "value_change": mine[1] / other[1] - 1.0})
        entry["wall_vorticity_change"] = row["wall_vorticity_largest"] / control["wall_vorticity_largest"] - 1.0
        entry["energy_end_change"] = row["energy_end"] / control["energy_end"] - 1.0
        row["against_control"] = entry
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"dipole_{arguments.tag}.json"
    path.write_text(json.dumps({"benchmark": BENCHMARK, "runs": rows}, indent=1), encoding="utf-8", newline="\n")
    for label, row in rows.items():
        peaks = ", ".join("none" if peak is None else f"({peak[0]:.4f}, {peak[1]:.1f})"
                          for peak in row["enstrophy_peaks"])
        print(f"{label:>22}: E(0) {row['initial']['energy']:.4f} Omega(0) {row['initial']['enstrophy']:.1f}; "
              f"enstrophy peaks {peaks}; wall vorticity {row['wall_vorticity_largest']:.0f} at "
              f"{row['wall_vorticity_largest_time']:.4f}; {row['steps_per_second']:.0f} steps/s")
        for source, entry in (row.get("against_benchmark") or {}).items():
            parts = []
            for key, value in entry.items():
                parts.append(key + " " + ", ".join(f"{name.split('_')[0]} {100 * number:+.2f} %"
                                                   if name.endswith("deviation") else f"{name} {number:+.4f}"
                                                   for name, number in value.items()))
            print(f"{'':>22}  vs {source}: " + "; ".join(parts))
        if "energy_terms" in row:
            terms = row["energy_terms"]
            closure = terms["closure"]
            line = (f"{'':>22}  K(0) {terms['kinetic_initial']:.4f} S(0) {terms['spin_initial']:.4f}; closure: "
                    f"residual rms {100 * closure['residual_rms_over_dissipation_rms']:.1f} % of the dissipation, "
                    f"E drop / int Phi {closure['energy_drop_over_dissipation_integral']:.4f}")
            if "to_first_peak" in terms:
                peak = terms["to_first_peak"]
                line += (f"; to the first peak: int X interior {peak['exchange_interior']:+.4f}, wall "
                         f"{peak['exchange_wall']:+.4f}, dS {peak['spin_change']:+.4f}, int Phi_r "
                         f"{peak['dissipation_rotation']:.4f}, int Phi_gamma {peak['dissipation_gradient']:.4f}, "
                         f"int Phi_N {peak['dissipation_newtonian']:.4f}")
            print(line)
        if "against_control" in row:
            entry = row["against_control"]
            parts = [f"wall vorticity {100 * entry['wall_vorticity_change']:+.1f} %",
                     f"E(end) {100 * entry['energy_end_change']:+.2f} %"]
            for index in (1, 2):
                value = entry[f"enstrophy_peak_{index}"]
                parts.append(f"peak {index} " + ("none" if value is None else
                                                 f"{100 * value['value_change']:+.1f} % ({value['time_difference']:+.4f})"))
            print(f"{'':>22}  vs {entry['control']}: " + "; ".join(parts))
    print(f"[micropolar_dipole] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True, choices=sorted(ALL_RUNS))
    run.add_argument("--divergence-check-steps", type=int, default=None,
                     help="steps between two divergence checks (default: 0 = off for the chapter's runs, the "
                          f"defrag cadence for part A, {DIVERGENCE_CHECK_INTERVAL:g} W / U for part B)")
    run.add_argument("--divergence-speed", type=float, default=DIVERGENCE_SPEED,
                     help="the largest speed that stops a run")
    run.add_argument("--device", default="1")
    run.add_argument("--end-time", type=float, default=END_TIME)
    run.add_argument("--suffix", default="")
    chapter.add_run_options(run)
    run.add_argument("--any-device", action="store_true", help="do not check the card's uuid (another machine)")
    run.add_argument("--fresh", action="store_true", help="ignore the run's checkpoint")
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
