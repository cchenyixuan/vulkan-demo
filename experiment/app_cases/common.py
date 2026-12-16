"""
common.py - what the application cases of thesis chapter 7 share (claude/app_cases_report.md): the numerics of the
case files, the micropolar design, the read-only diagnostics of an axisymmetric flow, the block-mean convergence
rule, and the run itself (rotating_lid.py and taylor_couette_cells.py only describe their geometry and measures).

Settings of every case (the 3-D case of chapter 6, cases/micropolar_crossing/spherical_r10_m2): h = 4 dx,
wall_boundary crossing with the loader's default rule for the walls and the fluid fill, delta = 0.1, the KGC
regularisation xi = 1e-3, epsilon_squared_factor 1e-6 (epsilon_h = 1e-3 h), PST 0.1 / 0.0005, prefix defrag; c0 = 10
U_max, cfl 0.15 (dt = 0.06 dx / U_max); V7_DELTA_DENSITY=1 (set by run, the solver's default is unchanged). No
volume constraint, except where a tool's parameters ask for it (p["volume_constraint"] = its relaxation time):
the Taylor-Couette cases, whose turning cylinder is a steady density sink of the density diffusion term
(claude/app_cases_report.md). rest_density is 1000 as in every case of the repository; every reported quantity is per unit
density.

Micropolar runs (as chapter 6): kappa / mu = 3, the length l gives gamma (l^2 = gamma (mu + kappa) / (kappa (2 mu +
kappa))), j = l^2, w(0) = 0, the Reynolds number on (mu + kappa / 2); the Newtonian runs are the Newtonian build.

Diagnostics (host only, from the particles read back at a sample; nothing the step reads changes):

    MeridionalGrid      the fluid particles binned in (r, z) cells of one particle spacing: the azimuthal means of
                        u_r, u_theta, u_z, u_r u_theta, p (and w_r, w_theta, w_z), the mean r and z of a cell's
                        particles; the Stokes stream function psi(r, z) = int_(r_inner)^r r' u_z dr'
    axis_profile        v_z on the axis by linear moving least squares (cavity3d_refine), fluid particles only
    azimuthal_modes     the Fourier amplitudes m = 0 .. 4 of u_z around rings of a plane z = const
    wall_derivative     the derivative at a wall of a binned profile: a quadratic through the wall's own value
    BlockMonitor        box_run --converge's rule on block means

Torques are taken from the binned fields (the wall's shear stress from wall_derivative), not from a read-out of the
wall pairs: the read-out of the micropolar builds is not a usable torque (CLAUDE.md, micropolar round 1) and the
Newtonian builds have none.

The run (run_case): samples every sample_time; the sums of window_samples samples are a window (written to
fields/), block_windows windows a block (written to blocks/, compared with the block before); a checkpoint at every
window (the restart state, the block's sums, the monitor) from which the run resumes; it ends when two consecutive
comparisons pass after minimum_time, at maximum_time, or at the first window after the file <run>/stop exists.
supervised.py runs it under a watchdog (heartbeat.json, written at every sample).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import sys
import time
from typing import Callable, Optional

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

CASES = REPOSITORY_ROOT / "cases" / "app_cases"
LOGS = REPOSITORY_ROOT / "logs" / "app_cases"
TABLES = REPOSITORY_ROOT / "claude" / "app_cases"
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}
DENSITY = 1000.0
SUPPORT_SPACINGS = 4
MACH_INVERSE = 10.0                       # c0 = 10 U_max
COURANT_NUMBER = 0.15
COUPLING_RATIO = 3.0                      # kappa / mu of the micropolar runs
EPSILON_SQUARED_FACTOR = 1.0e-6
VISCOUS_NUMBER_LIMIT = 0.5                # 11.5 (mu + kappa) dt / (rho dx^2): a run above it does not start
WALL_FIT_BINS = 4                         # the cells beside a wall a wall derivative is fitted on
MEAN_DENSITY_LIMIT = 0.05                 # a run whose mean density is off by more than this ends as failed


# ------------------------------------------------------------------------------------------------ case files
def material_parameters(far_viscosity: float, length: Optional[float]) -> dict:
    """The solver's coefficients: the Newtonian fluid of viscosity far_viscosity (length None) or the micropolar
    fluid with (mu + kappa / 2) / rho = far_viscosity, kappa / mu = COUPLING_RATIO, the length l and j = l^2."""
    if length is None:
        return {"kind": "newtonian", "viscosity": far_viscosity, "wall_viscosity": far_viscosity, "coupling": 0.0,
                "length": None}
    from experiment.validation import micropolar_couette_reference as couette_reference
    solver = couette_reference.solver_parameters_from_design(far_viscosity, COUPLING_RATIO, length)
    return {"kind": "micropolar", "viscosity": solver.viscosity, "wall_viscosity": solver.viscosity,
            "viscosity_transfer": solver.viscosity_transfer, "viscosity_rotation": solver.viscosity_rotation,
            "micro_inertia": solver.micro_inertia, "coupling": solver.coupling_coefficient, "length": length}


def discretisation(spacing: float, largest_speed: float) -> dict:
    support = SUPPORT_SPACINGS * spacing
    sound = MACH_INVERSE * largest_speed
    return {"spacing": spacing, "support": support, "sound": sound, "cfl": COURANT_NUMBER,
            "timestep": COURANT_NUMBER * support / sound}


def sample_plan(sample_time: float, timestep: float, largest_cadence: float = 1100.0) -> tuple:
    """(defrag cadence, cadences per sample): the largest cadence up to largest_cadence steps whose multiple is
    nearest to sample_time."""
    steps = sample_time / timestep
    cadences = max(1, int(math.ceil(steps / largest_cadence)))
    return int(round(steps / cadences)), cadences


CASE_TEXT = """schema_version: 2

# GENERATED by experiment/app_cases/{tool}.py cases (thesis chapter 7): {title}.
{description}
# The numerics of the 3-D case of chapter 6 (cases/micropolar_crossing/spherical_r10_m2): h = {support!r} = 4 dx,
# dx = {spacing!r}; c0 = {sound!r}, cfl {cfl!r}: dt = {timestep!r}; the walls and the fluid fill are the loader's
# defaults for the region (keys not written). A sample every {cadences_per_sample} defrag cadence(s) of {cadence}
# steps.

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 3
  h: {support!r}
  particle_radius: {radius!r}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {sound!r}
  power: 7
  cfl: {cfl!r}
  gravity: [0.0, 0.0, 0.0]
{micropolar_block}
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
  defrag_cadence: {cadence}
  defrag_order: prefix
  wall_boundary: crossing
{volume_constraint_block}  wall_crossing:
    geometry:
      primitives:
{primitives}
      bodies:
{bodies}
      lattice_fill:
        fluid_material: app_fluid
        wall_material: app_wall
        origin: [{origin!r}, {origin!r}, {origin!r}]
        rotation_degrees: 0.0
        extent: {{lower: {lower!r}, upper: {upper!r}}}

capacities:
  pool_size: auto
  max_per_voxel: 128
  max_incoming: 32
  workgroup: 128

material_library: materials.yaml

geometry:
  particles: []
"""

VOLUME_CONSTRAINT_BLOCK = """  volume_constraint:
    enabled: true
    relaxation_time: {relaxation_time!r}
"""

MICROPOLAR_BLOCK = """  micropolar:
    enabled: true
    micro_inertia: {micro_inertia!r}
    initial: zero
{wall_rule_line}"""


def case_files(tool: str, title: str, description: str, p: dict, primitives: list, bodies: list, lower: list,
               upper: list) -> dict:
    """{"case.yaml": text, "materials.yaml": text} of a run with the parameters p (discretisation + material)."""
    micropolar = p["kind"] == "micropolar"
    case = CASE_TEXT.format(
        tool=tool, title=title, description=description, radius=p["spacing"] / 2.0,
        # p["wall_rule"] == "free": physics.micropolar.wall_micro_rotation free (a fluid with xi = 0)
        micropolar_block=MICROPOLAR_BLOCK.format(
            wall_rule_line="    wall_micro_rotation: free\n" if p.get("wall_rule") == "free" else "", **p)
        if micropolar else "",
        epsilon_squared_factor=EPSILON_SQUARED_FACTOR, origin=p["spacing"] / 2.0,
        volume_constraint_block=VOLUME_CONSTRAINT_BLOCK.format(relaxation_time=p["volume_constraint"])
        if p.get("volume_constraint") else "",
        primitives="\n".join("        - " + line for line in primitives),
        bodies="\n".join("        - " + line for line in bodies), lower=lower, upper=upper, **p)
    materials = f"# {title}\napp_fluid:\n  kind: fluid\n  rest_density: {DENSITY!r}\n  viscosity: {p['viscosity']!r}\n"
    if micropolar:
        materials += (f"  viscosity_transfer: {p['viscosity_transfer']!r}\n"
                      f"  viscosity_rotation: {p['viscosity_rotation']!r}\n")
    materials += f"\napp_wall:\n  kind: boundary\n  rest_density: {DENSITY!r}\n  viscosity: {p['viscosity']!r}\n"
    return {"case.yaml": case, "materials.yaml": materials}


def write_case(directory: pathlib.Path, files: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = directory / name
        if not path.exists() or path.read_text(encoding="utf-8") != content:          # a run may be reading it
            path.write_text(content, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------ reading a state
def read_state(simulators: list, micropolar: bool) -> dict:
    """The alive own particles of every slab (a crossing case holds only fluid in the pool): positions, velocities,
    densities (the true density: the stored value plus the storage offset, added in float64), pressures (float64)
    and, for a micropolar case, spin; "alive" = their number."""
    names = ["position_voxel_id", "velocity_mass", "density_pressure"] + (["angular_velocity"] if micropolar else [])
    parts = {key: [] for key in ("positions", "velocities", "densities", "pressures", "spin")}
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(names, density="stored")
        offset = float(simulator.stored_density_offset())
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts["positions"].append(position[alive, :3].astype(np.float64))
        parts["velocities"].append(velocity[alive, :3].astype(np.float64))
        parts["densities"].append(density[alive, 0].astype(np.float64) + offset)
        parts["pressures"].append(density[alive, 1].astype(np.float64))
        if micropolar:
            spin = np.frombuffer(raw["angular_velocity"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            parts["spin"].append(spin[alive, :3].astype(np.float64))
    state = {key: np.concatenate(values) for key, values in parts.items() if values}
    state["alive"] = int(state["positions"].shape[0])
    return state


def solver_counters(simulators: list) -> dict:
    """The solver's own counters, summed over the slabs: the KGC fallbacks, the crossing walls' gradient fallbacks
    (the guard at ill-conditioned corners), every overflow counter."""
    statuses = [simulator.readback_global_status() for simulator in simulators]
    return {"correction_fallbacks": int(sum(status["correction_fallback_count"] for status in statuses)),
            "gradient_fallbacks": int(sum(status.get("wall_crossing_gradient_fallback_count", 0)
                                          for status in statuses)),
            "overflow": int(sum(value for status in statuses for key, value in status.items()
                                if key.startswith("overflow_")))}


# ------------------------------------------------------------------------------------------------ diagnostics
def cylindrical_components(positions: np.ndarray, vectors: np.ndarray) -> tuple:
    """(r, the r, theta and z components of the vectors) about the z axis."""
    radius = np.hypot(positions[:, 0], positions[:, 1])
    safe = np.where(radius > 0.0, radius, 1.0)
    cosine, sine = positions[:, 0] / safe, positions[:, 1] / safe
    return (radius, vectors[:, 0] * cosine + vectors[:, 1] * sine, -vectors[:, 0] * sine + vectors[:, 1] * cosine,
            vectors[:, 2])


class MeridionalGrid:
    """Cells of one spacing in (r, z) between inner_radius and outer_radius, lower and upper."""

    KEYS = ("count", "radius", "height", "radial_velocity", "azimuthal_velocity", "axial_velocity",
            "radial_azimuthal_product", "pressure")
    SPIN_KEYS = ("radial_spin", "azimuthal_spin", "axial_spin")

    def __init__(self, inner_radius: float, outer_radius: float, lower: float, upper: float, spacing: float):
        self.radial_edges = np.linspace(inner_radius, outer_radius,
                                        int(round((outer_radius - inner_radius) / spacing)) + 1)
        self.axial_edges = np.linspace(lower, upper, int(round((upper - lower) / spacing)) + 1)
        self.radial_bins, self.axial_bins = self.radial_edges.size - 1, self.axial_edges.size - 1
        self.radial_centres = 0.5 * (self.radial_edges[1:] + self.radial_edges[:-1])
        self.axial_centres = 0.5 * (self.axial_edges[1:] + self.axial_edges[:-1])
        self.spacing = float(spacing)

    def keys(self, micropolar: bool) -> tuple:
        return self.KEYS + (self.SPIN_KEYS if micropolar else ())

    def empty(self, micropolar: bool) -> dict:
        return {key: np.zeros(self.radial_bins * self.axial_bins) for key in self.keys(micropolar)}

    def sums(self, state: dict) -> dict:
        """The sums of one state over the particles of every cell (flat arrays of radial_bins x axial_bins)."""
        positions = state["positions"]
        radius, radial, azimuthal, axial = cylindrical_components(positions, state["velocities"])
        radial_index = np.clip(np.searchsorted(self.radial_edges, radius, side="right") - 1, 0, self.radial_bins - 1)
        axial_index = np.clip(np.searchsorted(self.axial_edges, positions[:, 2], side="right") - 1, 0,
                              self.axial_bins - 1)
        flat = radial_index * self.axial_bins + axial_index
        size = self.radial_bins * self.axial_bins
        rows = [("count", None), ("radius", radius), ("height", positions[:, 2]), ("radial_velocity", radial),
                ("azimuthal_velocity", azimuthal), ("axial_velocity", axial),
                ("radial_azimuthal_product", radial * azimuthal), ("pressure", state["pressures"])]
        if "spin" in state:
            _, radial_spin, azimuthal_spin, axial_spin = cylindrical_components(positions, state["spin"])
            rows += [("radial_spin", radial_spin), ("azimuthal_spin", azimuthal_spin), ("axial_spin", axial_spin)]
        return {key: np.bincount(flat, weights=values, minlength=size).astype(np.float64) for key, values in rows}

    def means(self, sums: dict) -> dict:
        """The cells' means (radial_bins, axial_bins); an empty cell holds 0 and its centre."""
        count = sums["count"].reshape(self.radial_bins, self.axial_bins)
        filled = count > 0
        safe = np.where(filled, count, 1.0)
        out = {"count": count}
        for key, values in sums.items():
            if key != "count":
                out[key] = np.where(filled, values.reshape(self.radial_bins, self.axial_bins) / safe, 0.0)
        out["radius"] = np.where(filled, out["radius"], self.radial_centres[:, None])
        out["height"] = np.where(filled, out["height"], self.axial_centres[None, :])
        return out

    def stream_function(self, means: dict) -> np.ndarray:
        """psi(r, z) = int_(r_inner)^r r' u_z dr' at the radial edges and the axial centres (radial_bins + 1,
        axial_bins); u_z constant over a cell."""
        ring = 0.5 * (self.radial_edges[1:] ** 2 - self.radial_edges[:-1] ** 2)
        stream = np.zeros((self.radial_bins + 1, self.axial_bins))
        stream[1:] = np.cumsum(means["axial_velocity"] * ring[:, None], axis=0)
        return stream


def axis_profile(state: dict, heights: np.ndarray, support: float) -> np.ndarray:
    """v_z at (0, 0, heights) by linear moving least squares over the fluid particles within the support."""
    from experiment.wall_crossing.cavity3d_refine import linear_moving_least_squares
    positions = state["positions"]
    near = np.hypot(positions[:, 0], positions[:, 1]) < support
    targets = np.column_stack([np.zeros(heights.size), np.zeros(heights.size), heights])
    values, _ = linear_moving_least_squares(positions[near], np.ones(int(near.sum())),
                                            state["velocities"][near][:, 2:3], targets, support)
    return values[:, 0]


def azimuthal_modes(state: dict, heights: tuple, half_thickness: float, radial_edges: np.ndarray,
                    highest: int = 4) -> np.ndarray:
    """(planes, rings, highest + 1) complex: the mean of u_z exp(-i m theta) over the particles of every ring
    (radial_edges) within half_thickness of each plane z = heights[k]. The amplitude of the mode m >= 1 of a ring is
    twice the modulus."""
    positions, axial = state["positions"], state["velocities"][:, 2]
    rings = radial_edges.size - 1
    out = np.zeros((len(heights), rings, highest + 1), dtype=np.complex128)
    for plane, height in enumerate(heights):
        chosen = np.abs(positions[:, 2] - height) < half_thickness
        radius = np.hypot(positions[chosen, 0], positions[chosen, 1])
        angle = np.arctan2(positions[chosen, 1], positions[chosen, 0])
        index = np.searchsorted(radial_edges, radius, side="right") - 1
        inside = (index >= 0) & (index < rings)
        index, angle, values = index[inside], angle[inside], axial[chosen][inside]
        count = np.maximum(np.bincount(index, minlength=rings), 1)
        for mode in range(highest + 1):
            phase = np.exp(-1j * mode * angle) * values
            out[plane, :, mode] = (np.bincount(index, weights=phase.real, minlength=rings)
                                   + 1j * np.bincount(index, weights=phase.imag, minlength=rings)) / count
    return out


def mode_ratios(modes: np.ndarray, radial_edges: np.ndarray) -> np.ndarray:
    """(planes, highest): the rms over the rings (area weights) of the amplitude of m = 1 .. highest over that of
    m = 0."""
    weights = 0.5 * (radial_edges[1:] ** 2 - radial_edges[:-1] ** 2)[None, :, None]
    power = (weights * np.abs(modes) ** 2).sum(axis=1)
    return 2.0 * np.sqrt(power[:, 1:] / np.maximum(power[:, :1], 1e-300))


def mode_amplitudes(modes: np.ndarray, radial_edges: np.ndarray) -> np.ndarray:
    """(planes, highest + 1): the rms over the rings (area weights) of the amplitude of every mode of u_z (m = 0: the
    mean itself; m >= 1: twice the modulus)."""
    weights = 0.5 * (radial_edges[1:] ** 2 - radial_edges[:-1] ** 2)[None, :, None]
    amplitude = np.sqrt((weights * np.abs(modes) ** 2).sum(axis=1) / weights.sum(axis=1))
    amplitude[:, 1:] *= 2.0
    return amplitude


def wall_derivative(distance: np.ndarray, values: np.ndarray, wall_value, count: np.ndarray) -> np.ndarray:
    """d values / d distance at the wall of every line: least squares of values - wall_value = a s + b s^2 over the
    rows (the cells beside the wall, WALL_FIT_BINS of them; arrays (rows, lines), s the mean wall distance of a
    cell's particles; wall_value a number or an array that broadcasts), cells without particles left out. Returns a
    (lines,)."""
    weight = (count > 0).astype(np.float64)
    excess = values - wall_value
    second = (weight * distance ** 2).sum(axis=0)
    third = (weight * distance ** 3).sum(axis=0)
    fourth = (weight * distance ** 4).sum(axis=0)
    first_moment = (weight * distance * excess).sum(axis=0)
    second_moment = (weight * distance ** 2 * excess).sum(axis=0)
    determinant = second * fourth - third ** 2
    good = determinant > 1e-300
    return np.where(good, (first_moment * fourth - second_moment * third) / np.where(good, determinant, 1.0), 0.0)


def wall_extrapolation(distance: np.ndarray, values: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The value at the wall of every line by a free quadratic through the rows (no wall value given): what the
    fluid's own profile says the wall's value is. Arrays (rows, lines); returns (lines,), NaN with fewer than three
    filled cells."""
    out = np.full(distance.shape[1], np.nan)
    for line in range(distance.shape[1]):
        filled = count[:, line] > 0
        if filled.sum() >= 3:
            out[line] = np.polynomial.polynomial.polyfit(distance[filled, line], values[filled, line], 2)[0]
    return out


def zero_crossings(coordinate: np.ndarray, values: np.ndarray) -> list:
    """The zeros of a sampled function by linear interpolation between the samples of a sign change."""
    sign = np.sign(values)
    found = []
    for index in np.nonzero(sign[:-1] * sign[1:] < 0)[0]:
        fraction = values[index] / (values[index] - values[index + 1])
        found.append(float(coordinate[index] + fraction * (coordinate[index + 1] - coordinate[index])))
    return found


# ------------------------------------------------------------------------------------------------ convergence
class BlockMonitor:
    """box_run --converge's rule on blocks (cavity3d_refine.ConvergenceMonitor): a block's value is compared with the
    block before. criteria: (name, kind, tolerance) with kind
        "relative"   the block mean of a sample scalar: |change| / |mean| < max(tolerance, sigmas x standard error /
                     |mean|)
        "absolute"   a measure of the block's mean fields, a number or a list: every |change| < tolerance; lists of
                     different length fail
    Two consecutive passing comparisons after `minimum` (the caller's time) mean converged."""

    def __init__(self, criteria: tuple, minimum: float, sigmas: float = 3.0):
        self.criteria, self.minimum, self.sigmas = tuple(criteria), float(minimum), float(sigmas)
        self.blocks: list = []
        self.comparisons: list = []
        self.converged_at: Optional[float] = None

    def add(self, end_time: float, samples: list, measures: dict) -> dict:
        """One complete block: its samples' scalar rows and the measures of its mean fields."""
        block = {"end_time": float(end_time), "measures": measures, "means": {}, "standard_errors": {}}
        for name, kind, _ in self.criteria:
            if kind == "relative":
                values = np.asarray([row[name] for row in samples if name in row], dtype=np.float64)
                block["means"][name] = float(values.mean())
                block["standard_errors"][name] = float(values.std(ddof=1) / math.sqrt(values.size)) \
                    if values.size > 1 else 0.0
        comparison = None
        if self.blocks:
            before, passes, detail = self.blocks[-1], True, {}
            for name, kind, tolerance in self.criteria:
                if kind == "relative":
                    mean = block["means"][name]
                    scale = max(abs(mean), 1e-300)
                    change = abs(mean - before["means"][name]) / scale
                    limit = max(tolerance, self.sigmas * block["standard_errors"][name] / scale)
                else:
                    now, then = np.atleast_1d(measures[name]), np.atleast_1d(before["measures"][name])
                    change = float(np.abs(now - then).max()) if now.shape == then.shape and now.size else \
                        (0.0 if now.shape == then.shape else float("inf"))
                    limit = tolerance
                detail[name] = {"change": change, "limit": limit, "pass": bool(change < limit)}
                passes &= change < limit
            consecutive = bool(passes and self.comparisons and self.comparisons[-1]["pass"])
            comparison = {"end_time": float(end_time), "pass": bool(passes), "consecutive": consecutive,
                          "detail": detail}
            self.comparisons.append(comparison)
            if consecutive and end_time >= self.minimum - 1e-9 and self.converged_at is None:
                self.converged_at = float(end_time)
        self.blocks.append(block)
        return {"block": block, "comparison": comparison}

    def dump(self) -> str:
        return json.dumps({"blocks": self.blocks, "comparisons": self.comparisons, "converged_at": self.converged_at})

    def load(self, text: str) -> None:
        """The saved blocks and comparisons. The time of convergence is found again against this run's minimum, so
        that a run continued with a larger --minimum-time goes on instead of ending at its first block."""
        saved = json.loads(text)
        self.blocks, self.comparisons = saved["blocks"], saved["comparisons"]
        self.converged_at = next((float(row["end_time"]) for row in self.comparisons
                                  if row["consecutive"] and row["end_time"] >= self.minimum - 1e-9), None)


# ------------------------------------------------------------------------------------------------ the run
class EndOfRun(Exception):
    """Raised inside the sample callback to end the run there (converged, stopped, a failed check)."""


@dataclasses.dataclass
class RunSpecification:
    tool: str                          # the tag of the prints and the log directory
    name: str                          # the run's name (its case directory)
    case_directory: pathlib.Path
    parameters: dict                   # the tool's parameters of the run (kind, spacing, support, viscosity, ...)
    grid: MeridionalGrid
    fluid_volume: float
    time_unit: float                   # seconds of the unit the lengths below are given in
    sample_time: float
    window_samples: int
    block_windows: int
    minimum_time: float
    maximum_time: float
    criteria: tuple
    sample_measures: Callable          # (state, means of the sample) -> scalars of the series row
    block_measures: Callable           # (block means, block stream function, block axis profile) -> measures
    axis_heights: Optional[np.ndarray] = None      # v_z on the axis by MLS at these heights (None: no axis)
    mode_heights: tuple = ()                       # the planes of the azimuthal modes
    largest_speed: float = 1.0
    initial_restart: Optional[Callable] = None     # (case) -> the restart dict of a step-0 state (a given start)
    checkpoint_samples: int = 0                    # > 0: also a checkpoint every this many samples inside a window
    # the (r, z) sums (and the axis profile and azimuthal modes) only every this many samples; on the other samples
    # sample_measures gets means = None and the window's means do not count the sample
    grid_samples: int = 1
    on_start: Optional[Callable] = None            # (run directory, the step the run starts or resumes from)
    on_checkpoint: Optional[Callable] = None       # (run directory, step), with every checkpoint
    on_end: Optional[Callable] = None              # (run directory), before the summary
    # "step", "time", "out" of the sample being taken (for sample_measures and block_measures)
    context: dict = dataclasses.field(default_factory=dict)


def add_run_options(parser) -> None:
    parser.add_argument("--device", default="1", help="v7 device index of every slab, comma separated")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--fresh", action="store_true", help="ignore the run's checkpoint")
    parser.add_argument("--time", type=float, default=None,
                        help="end at this time (the tool's unit) without the convergence rule")
    parser.add_argument("--maximum-time", type=float, default=None)
    parser.add_argument("--minimum-time", type=float, default=None)
    parser.add_argument("--window-samples", type=int, default=None)
    parser.add_argument("--block-windows", type=int, default=None)
    parser.add_argument("--initial-state", default=None,
                        help="start from this run's final.npz by interpolation (cavity3d_refine.interpolated_restart)")
    parser.add_argument("--initial-support", type=float, default=None,
                        help="the support of the interpolation (default: the previous run's h)")
    parser.add_argument("--any-device", action="store_true", help="do not check the cards' uuids")
    parser.add_argument("--timing-steps", type=int, default=0,
                        help="only time this many steps after one cadence of warm-up (nothing is written but "
                             "timing.json)")


def run_directory(tool: str, label: str) -> pathlib.Path:
    return LOGS / tool / label


def run_case(spec: RunSpecification, arguments) -> int:
    os.environ["V7_DELTA_DENSITY"] = "1"
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing import micropolar_chapter as chapter
    from experiment.wall_crossing.chain_runner import run_chain

    p = spec.parameters
    tag = f"[{spec.tool}]"
    micropolar = p["kind"] == "micropolar"
    devices = [int(item) for item in str(arguments.device).split(",")]
    label = spec.name + (f"_k{len(devices)}" if len(devices) > 1 else "") + arguments.suffix
    out = run_directory(spec.tool, label)
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(spec.case_directory / "case.yaml")
    if case.numerics.volume_constraint.enabled:
        # every update of the volume constraint (time, theta, rate) goes to the run's directory
        os.environ["SPH_VOLUME_CONSTRAINT_LOG"] = str(out / "volume_constraint.jsonl")
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    particles = int(case.initial.positions.shape[0])
    viscous_number = 11.5 * p["wall_viscosity"] * timestep / p["spacing"] ** 2
    print(f"{tag} {label}: {particles} fluid particles, dt {timestep:.6g}, N_v = 11.5 (mu + kappa) dt / (rho dx^2) = "
          f"{viscous_number:.4f}", flush=True)
    if viscous_number > VISCOUS_NUMBER_LIMIT:
        print(f"{tag} {label}: N_v above {VISCOUS_NUMBER_LIMIT}: not started", flush=True)
        return 2
    expected_uuids = None if arguments.any_device else [UUIDS[device] for device in devices]
    unit = spec.time_unit
    sample_steps = cadence * int(p["cadences_per_sample"])

    if arguments.timing_steps:
        marks = []

        def on_timing(step: int, simulators: list, slab_cases: list) -> None:
            marks.append((step, time.perf_counter()))
        steps = cadence * (1 + max(1, int(math.ceil(arguments.timing_steps / cadence))))
        run_chain(case, devices, steps, cadence, on_timing, expected_uuids=expected_uuids, application_name=spec.tool)
        seconds = (marks[-1][1] - marks[0][1]) / (marks[-1][0] - marks[0][0])
        timing = {"name": label, "devices": devices, "particles": particles, "steps": marks[-1][0] - marks[0][0],
                  "seconds_per_step": seconds, "nanoseconds_per_particle_step": 1e9 * seconds / particles,
                  "kind": p["kind"]}
        (out / "timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8", newline="\n")
        print(f"{tag} {label}: {1e3 * seconds:.3f} ms per step, {timing['nanoseconds_per_particle_step']:.2f} ns per "
              f"particle step on {len(devices)} card(s)", flush=True)
        return 0

    window_samples = int(arguments.window_samples or spec.window_samples)
    block_windows = int(arguments.block_windows or spec.block_windows)
    window_steps = sample_steps * window_samples
    block_steps = window_steps * block_windows
    converge = arguments.time is None
    maximum_time = arguments.time if arguments.time is not None else (arguments.maximum_time or spec.maximum_time)
    minimum_time = arguments.minimum_time if arguments.minimum_time is not None else spec.minimum_time
    total_steps = max(1, int(round(maximum_time * unit / timestep / window_steps))) * window_steps
    grid = spec.grid
    monitor = BlockMonitor(spec.criteria, minimum_time)
    series_path = out / "series.jsonl"
    fields_directory, blocks_directory = out / "fields", out / "blocks"
    checkpoint_path = out / "checkpoint.npz"
    block_sums = grid.empty(micropolar)
    window_sums = grid.empty(micropolar)
    axis_count = 0 if spec.axis_heights is None else spec.axis_heights.size
    mode_shape = (len(spec.mode_heights), grid.radial_bins, 5)
    accumulated = {"window_axis": np.zeros(axis_count), "block_axis": np.zeros(axis_count),
                   "window_modes": np.zeros(mode_shape, dtype=np.complex128),
                   "block_modes": np.zeros(mode_shape, dtype=np.complex128)}
    block_rows: list = []
    latest: dict = {}
    progress = {"window_filled": 0, "block_filled": 0, "end_reason": None, "time_offset": 0.0,
                "window_grid": 0, "block_grid": 0}          # the samples in the window's and the block's sums

    # the start: this run's checkpoint, else an interpolated state, else rest
    saved = None if arguments.fresh else chapter.read_checkpoint(checkpoint_path)
    restart = None
    if saved is not None and saved["restart"]["step"] < total_steps:
        restart = saved["restart"]
        extra = saved["extra"]
        for key in block_sums:
            block_sums[key] = extra[f"block_{key}"].astype(np.float64)
        accumulated["block_axis"] = extra["block_axis"].astype(np.float64)
        accumulated["block_modes"] = extra["block_modes"].astype(np.complex128)
        monitor.load(str(extra["monitor"]))
        block_rows.extend(json.loads(str(extra["block_rows"])))
        progress["block_filled"] = int(extra["block_filled"])
        progress["time_offset"] = float(extra["time_offset"])
        if "window_filled" in extra:                       # a checkpoint inside a window (checkpoint_samples)
            for key in window_sums:
                window_sums[key] = extra[f"window_{key}"].astype(np.float64)
            accumulated["window_axis"] = extra["window_axis"].astype(np.float64)
            accumulated["window_modes"] = extra["window_modes"].astype(np.complex128)
            progress["window_filled"] = int(extra["window_filled"])
        progress["window_grid"] = int(extra["window_grid"]) if "window_grid" in extra else progress["window_filled"]
        progress["block_grid"] = int(extra["block_grid"]) if "block_grid" in extra \
            else progress["block_filled"] * window_samples
        rows = [json.loads(line) for line in series_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        series_path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] <= restart["step"]),
                               encoding="utf-8", newline="\n")
        for directory in (fields_directory, blocks_directory):               # files of a longer earlier segment
            for old in directory.glob("*.npz"):
                if int(old.stem[1:]) > restart["step"]:
                    old.unlink()
        print(f"{tag} {label}: resuming from step {restart['step']} of at most {total_steps}", flush=True)
    else:
        for directory in (fields_directory, blocks_directory):
            directory.mkdir(exist_ok=True)
            for old in directory.glob("*.npz"):
                old.unlink()
        series_path.unlink(missing_ok=True)
        (out / "stop").unlink(missing_ok=True)
        if arguments.initial_state:
            from experiment.wall_crossing.cavity3d_refine import interpolated_restart
            previous = pathlib.Path(arguments.initial_state)
            previous_summary = json.loads((previous.parent / "summary.json").read_text(encoding="utf-8"))
            support = arguments.initial_support or float(previous_summary["parameters"]["support"])
            restart = interpolated_restart(case, previous, support, None)
            progress["time_offset"] = float(previous_summary["time"])
            (out / "initial_state.json").write_text(json.dumps(restart.pop("report"), indent=1), encoding="utf-8",
                                                    newline="\n")
            print(f"{tag} {label}: starting from {previous} by interpolation (support {support:g})", flush=True)
        elif spec.initial_restart is not None:
            restart = spec.initial_restart(case)
            print(f"{tag} {label}: starting from the tool's given state", flush=True)
    fields_directory.mkdir(exist_ok=True)
    blocks_directory.mkdir(exist_ok=True)
    start_step = int(restart["step"]) if restart is not None else 0
    if spec.on_start is not None:
        spec.on_start(out, start_step)
    began = time.perf_counter()

    def save_checkpoint(simulators: list, step: int) -> None:
        chapter.write_checkpoint(checkpoint_path, simulators, step, monitor=monitor.dump(),
                                 block_rows=json.dumps(block_rows), block_filled=progress["block_filled"],
                                 time_offset=progress["time_offset"], block_axis=accumulated["block_axis"],
                                 block_modes=accumulated["block_modes"], window_filled=progress["window_filled"],
                                 window_grid=progress["window_grid"], block_grid=progress["block_grid"],
                                 window_axis=accumulated["window_axis"], window_modes=accumulated["window_modes"],
                                 **{f"block_{key}": values for key, values in block_sums.items()},
                                 **{f"window_{key}": values for key, values in window_sums.items()})
        if spec.on_checkpoint is not None:
            spec.on_checkpoint(out, step)

    def write_fields(path: pathlib.Path, sums: dict, axis_sum: np.ndarray, mode_sum: np.ndarray, samples: int,
                     step: int) -> tuple:
        means = grid.means(sums)
        stream = grid.stream_function(means)
        axis = axis_sum / samples
        modes = mode_sum / samples
        np.savez(path, step=np.int64(step), time=np.float64(step * timestep), samples=np.int64(samples),
                 radial_edges=grid.radial_edges, axial_edges=grid.axial_edges, stream_function=stream,
                 axis_heights=np.zeros(0) if spec.axis_heights is None else spec.axis_heights, axis_velocity=axis,
                 mode_heights=np.asarray(spec.mode_heights), modes=modes,
                 **{key: values.astype(np.float32 if key != "count" else np.float64) for key, values in means.items()})
        return means, stream, axis

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        now = step * timestep
        (out / "heartbeat.json").write_text(json.dumps({"step": step, "time": now, "unix": time.time()}),
                                            encoding="utf-8")
        state = read_state(simulators, micropolar)
        latest["state"] = state
        speed = np.sqrt((state["velocities"] ** 2).sum(axis=1))
        take_grid = (step // sample_steps) % max(1, spec.grid_samples) == 0
        sums = grid.sums(state) if take_grid else None
        means = grid.means(sums) if take_grid else None
        volume = spec.fluid_volume / max(state["alive"], 1)
        positions, velocities = state["positions"], state["velocities"]
        row = {"step": step, "time": now, "time_units": (progress["time_offset"] + now) / unit,
               "alive": state["alive"],
               "kinetic_energy": float(0.5 * volume * (speed ** 2).sum()),
               "angular_momentum": float(volume * (positions[:, 0] * velocities[:, 1]
                                                   - positions[:, 1] * velocities[:, 0]).sum()),
               "speed_maximum": float(speed.max()),
               "density_error_maximum": float(np.abs(state["densities"] / DENSITY - 1.0).max()),
               "density_error_mean": float(state["densities"].mean() / DENSITY - 1.0),
               "steps_per_second": (step - start_step) / max(time.perf_counter() - began, 1e-9),
               **solver_counters(simulators)}
        if micropolar:
            spin_square = (state["spin"] ** 2).sum(axis=1)
            row["spin_energy"] = float(0.5 * volume * p["micro_inertia"] * spin_square.sum())
            row["spin_maximum"] = float(np.sqrt(spin_square.max()))
        row["energy"] = row["kinetic_energy"] + row.get("spin_energy", 0.0)
        if spec.mode_heights and take_grid:
            modes = azimuthal_modes(state, spec.mode_heights, grid.spacing, grid.radial_edges)
            row["asymmetry"] = [[round(float(value), 6) for value in plane]
                                for plane in mode_ratios(modes, grid.radial_edges)]
        spec.context.update(step=step, time=now, out=out)
        row.update(spec.sample_measures(state, means))
        with open(series_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        failed = (state["alive"] != particles or not np.isfinite(speed).all()
                  or abs(row["density_error_mean"]) > MEAN_DENSITY_LIMIT)
        if failed:
            progress["end_reason"] = (f"failed at step {step}: {state['alive']} alive of {particles}, finite "
                                      f"{bool(np.isfinite(speed).all())}, mean density error "
                                      f"{row['density_error_mean']:+.4f} (limit {MEAN_DENSITY_LIMIT})")
            raise EndOfRun(progress["end_reason"])
        if take_grid:
            for key in window_sums:
                window_sums[key] += sums[key]
            if spec.axis_heights is not None:
                accumulated["window_axis"] += axis_profile(state, spec.axis_heights, p["support"])
            if spec.mode_heights:
                accumulated["window_modes"] += modes
            progress["window_grid"] += 1
        block_rows.append(row)
        progress["window_filled"] += 1
        print(f"{tag} {label} t = {row['time_units']:.2f}: E {row['energy']:.6e}, max |v| "
              f"{row['speed_maximum'] / spec.largest_speed:.3f} U, drho {row['density_error_maximum']:.2e}, "
              + ", ".join(f"{key} {value:+.5e}" for key, value in row.items()
                          if key.startswith("torque_") and isinstance(value, float))
              + f"; {row['steps_per_second']:.1f} steps/s", flush=True)
        if progress["window_filled"] < window_samples:
            if spec.checkpoint_samples and progress["window_filled"] % spec.checkpoint_samples == 0 \
                    and step < total_steps:
                save_checkpoint(simulators, step)
            return
        # a window is complete
        write_fields(fields_directory / f"w{step:010d}.npz", window_sums, accumulated["window_axis"],
                     accumulated["window_modes"], max(progress["window_grid"], 1), step)
        progress["block_grid"] += progress["window_grid"]
        progress["window_grid"] = 0
        for key in block_sums:
            block_sums[key] += window_sums[key]
            window_sums[key][:] = 0.0
        accumulated["block_axis"] += accumulated["window_axis"]
        accumulated["block_modes"] += accumulated["window_modes"]
        accumulated["window_axis"][:] = 0.0
        accumulated["window_modes"][:] = 0.0
        progress["window_filled"] = 0
        progress["block_filled"] += 1
        if progress["block_filled"] == block_windows:
            samples = max(progress["block_grid"], 1)
            progress["block_grid"] = 0
            block_means, stream, axis = write_fields(blocks_directory / f"b{step:010d}.npz", block_sums,
                                                     accumulated["block_axis"], accumulated["block_modes"], samples,
                                                     step)
            result = monitor.add(row["time_units"], block_rows, spec.block_measures(block_means, stream, axis))
            with open(out / "convergence.jsonl", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(result) + "\n")
            comparison = result["comparison"]
            print(f"{tag} {label}: block to t = {row['time_units']:.2f}: {json.dumps(result['block']['measures'])}"
                  + ("" if comparison is None else
                     f"; against the block before: {'pass' if comparison['pass'] else 'no pass'} "
                     + ", ".join(f"{name} {entry['change']:.2e} / {entry['limit']:.2e}"
                                 for name, entry in comparison["detail"].items())), flush=True)
            for key in block_sums:
                block_sums[key][:] = 0.0
            accumulated["block_axis"][:] = 0.0
            accumulated["block_modes"][:] = 0.0
            block_rows.clear()
            progress["block_filled"] = 0
            if converge and monitor.converged_at is not None:
                progress["end_reason"] = "converged"
        if (out / "stop").exists() and progress["end_reason"] is None:
            progress["end_reason"] = "stopped by the stop file"
        if step < total_steps:
            save_checkpoint(simulators, step)
        if progress["end_reason"] is not None:
            raise EndOfRun(progress["end_reason"])

    outcome = {"device_uuids": None, "steps_per_second": None, "cuts": []}
    try:
        outcome = run_chain(case, devices, total_steps, sample_steps, on_sample, expected_uuids=expected_uuids,
                            application_name=spec.tool, restart=restart)
        progress["end_reason"] = progress["end_reason"] or ("reached the given time" if not converge
                                                           else "not converged at the maximum time")
    except EndOfRun as end:
        print(f"{tag} {label}: {end}", flush=True)
    elapsed = time.perf_counter() - began
    if spec.on_end is not None:
        spec.on_end(out)
    state = latest.get("state")
    rows = [json.loads(line) for line in series_path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if series_path.exists() else []
    if state is not None:
        arrays = {"positions": state["positions"].astype(np.float32), "velocities": state["velocities"].astype(np.float32),
                  "pressures": state["pressures"].astype(np.float32), "densities": state["densities"],
                  "masses": np.full(state["alive"], DENSITY * spec.fluid_volume / max(state["alive"], 1))}
        if micropolar:
            arrays["spin"] = state["spin"].astype(np.float32)
        np.savez(out / "final.npz", **arrays)
        slab = np.abs(state["positions"][:, 1]) < 0.5 * p["spacing"]
        np.savez(out / "slab.npz", **{key: values[slab] for key, values in arrays.items()})
    summary = {"name": label, "run": spec.name, "tool": spec.tool, "parameters": p, "devices": devices,
               "uuids": outcome["device_uuids"], "cuts": outcome["cuts"], "particles": particles,
               "timestep": timestep, "viscous_number": viscous_number, "time_unit": unit,
               "steps": rows[-1]["step"] if rows else 0, "time": (rows[-1]["time"] if rows else 0.0)
               + progress["time_offset"], "time_units": rows[-1]["time_units"] if rows else 0.0,
               "end_reason": progress["end_reason"], "converged_at": monitor.converged_at,
               "window_samples": window_samples, "block_windows": block_windows, "sample_steps": sample_steps,
               "steps_per_second": rows[-1]["steps_per_second"] if rows else None, "elapsed_seconds": elapsed,
               "initial_state": arguments.initial_state, "last_row": rows[-1] if rows else None,
               "comparisons": monitor.comparisons, "last_block": monitor.blocks[-1] if monitor.blocks else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"{tag} {label}: ended ({progress['end_reason']}) at t = {summary['time_units']:.2f}, "
          f"{summary['steps']} steps in {elapsed:.0f} s", flush=True)
    # 0: ended; 3: the run failed its own checks (supervised.py does not start it again)
    return 3 if str(progress["end_reason"]).startswith("failed") else 0


def read_series(directory: pathlib.Path) -> list:
    path = directory / "series.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def last_block(directory: pathlib.Path) -> Optional[dict]:
    """The arrays of the run's last complete block (None without one)."""
    paths = sorted((directory / "blocks").glob("b*.npz"))
    if not paths:
        return None
    with np.load(paths[-1]) as archive:
        return {key: archive[key] for key in archive.files}
