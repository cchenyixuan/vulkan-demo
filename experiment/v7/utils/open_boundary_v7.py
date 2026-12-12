"""
open_boundary_v7.py - host side of the open surfaces (inlets and outlets) of a wall_boundary crossing case
(claude/open_boundary_design.md; shaders/open_boundary.glsl, open_sites.comp, open_particles.comp).

A case with open surfaces is written as a CLOSED region that is longer than the fluid region: its walls pass through
every open plane and go on for at least (layers + support / spacing) spacings, where anything may close them. The
loader fills that region as usual; with_open_boundary then

  - removes the fluid beyond every open plane (inside the surface's site lattice),
  - lays the sites of every surface on its plane (a square lattice of one spacing in the plane's tangent coordinates,
    kept where the distance to the walls is at least SITE_WALL_CLEARANCE spacings), with the given normal speed of every site of a
    velocity surface (scaled so that the lattice's flow rate is the given one),
  - appends the nodes' material group (the fluid's parameters, kind INLET) and
  - returns the case with `open_boundary` set (CaseV7.open_boundary), which the simulator turns into four buffers
    (set 0 bindings 22-25), three pipelines and three dispatches between predict and update_voxel.

Nothing else of the solver changes; a case without open surfaces builds none of this. The total-volume constraint is
refused (an open region has no fixed volume).

Surfaces (dicts; the tools pass them, there is no case.yaml key yet):

    {"name": "inlet", "kind": "velocity", "point": [x, y, z], "normal": [nx, ny, nz],      # normal OUT of the fluid
     "profile": {"shape": "uniform" | "parabolic", "mean_speed": U,                         # into the fluid
                 "half_width": a (plane channel) | "radius": R (pipe), "centre": [..] (default: point),
                 "oscillation": {"mean_speed": U1, "period_steps": N, "womersley": alpha}},  # optional harmonic
     "ramp_time": T, "ramp_part": "all" | "oscillation", "micro_rotation": "half_vorticity" | "zero" | "developed"}
    (profile shape "micropolar_pipe" with "radius", "length", "coupling_ratio": the developed micropolar pipe flow;
    micro_rotation "developed" gives its micro-rotation too)
    {"name": "outlet", "kind": "pressure", "point": [..], "normal": [..], "pressure": p,
     "locked": True, "relaxation_rate": K, "extent": r}

`extent` (optional, any kind): only sites within this distance of `point` (a plane that also cuts other branches).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

import numpy as np

KIND_VELOCITY, KIND_PRESSURE = 0, 1
SITE_WALL_CLEARANCE = 0.0           # a lattice point is a site when its wall distance is at least this x spacing
FLAG_LOCKED, FLAG_RAMP_OSCILLATION = 1, 2
SURFACE_BYTES, SITE_BYTES, STATE_BYTES, COUNTER_BYTES, SUM_BYTES = 96, 32, 64, 16, 48
SITE_VOXELS = 27                    # open_boundary.glsl OPEN_SITE_VOXELS
COUNTER_NAMES = ("born", "deleted", "nodes", "failed")


@dataclasses.dataclass
class OpenSurface:
    name: str
    kind: int
    point: np.ndarray               # (3,)
    normal: np.ndarray              # (3,) unit, out of the fluid
    first_tangent: np.ndarray
    second_tangent: np.ndarray
    first_origin: float             # the tangent coordinates of site (0, 0)
    second_origin: float
    first_count: int
    second_count: int
    first_site: int                 # index of site (0, 0) in the site table
    pressure: float = 0.0
    ramp_steps: float = 0.0
    period_steps: int = 0
    relaxation_rate: float = 0.0
    locked: bool = True
    ramp_oscillation: bool = False  # the ramp raises the harmonic only (a run that starts from the mean flow)
    flow_rate: float = 0.0          # the given mean flow rate into the fluid (velocity surfaces; per unit depth in 2-D)
    area: float = 0.0               # the lattice's area (valid sites x spacing^(d - 1))


@dataclasses.dataclass
class OpenBoundary:
    surfaces: list
    spacing: float
    normal_spacing: float           # the spacing of a column's nodes: 1 / (number density x spacing^(d - 1))
    number_density: float           # fluid particles per volume (area in 2-D) of the fill
    layers: int
    node_group: int
    fluid_group: int
    particle_mass: float
    site_flow: np.ndarray           # (S, 4) float32: mean, cosine, sine normal speed into the fluid, valid
    site_spin: np.ndarray           # (S, 4) float32: the given micro-rotation at the full mean flow
    site_positions: np.ndarray      # (S, 3) float64 (host only)
    step_offset: int = 0            # steps already run (a resumed run; frame_stamp starts again at 0)
    site_state: Optional[np.ndarray] = None    # (S, 16) float32 of a resumed run (phase and boundary pressure kept)

    @property
    def site_count(self) -> int:
        return int(self.site_flow.shape[0])

    def spec_entries(self) -> list:
        return [(190, "I", len(self.surfaces)), (191, "I", self.site_count), (192, "I", self.layers),
                (193, "I", self.node_group), (194, "I", self.fluid_group), (195, "f", self.particle_mass),
                (196, "f", self.spacing), (198, "f", self.normal_spacing)]

    def surface_table(self) -> bytes:
        rows = np.zeros((len(self.surfaces), 24), dtype=np.float32)
        words = rows.view(np.uint32)
        for index, surface in enumerate(self.surfaces):
            rows[index, 0:3], rows[index, 3] = surface.point, float(surface.kind)
            rows[index, 4:7], rows[index, 7] = surface.normal, surface.pressure
            rows[index, 8:11], rows[index, 11] = surface.first_tangent, surface.first_origin
            rows[index, 12:15], rows[index, 15] = surface.second_tangent, surface.second_origin
            words[index, 16:20] = (surface.first_count, surface.second_count, surface.first_site,
                                   (FLAG_LOCKED if surface.locked else 0)
                                   | (FLAG_RAMP_OSCILLATION if surface.ramp_oscillation else 0))
            rows[index, 20:24] = (surface.ramp_steps, float(surface.period_steps), float(self.step_offset),
                                  surface.relaxation_rate)
        return rows.tobytes()

    def site_table(self) -> bytes:
        return np.concatenate([self.site_flow, self.site_spin], axis=1).astype(np.float32).tobytes()

    def initial_site_state(self) -> bytes:
        """Phase 0, no nodes yet (open_sites.comp creates them in its first step), the boundary pressure at the
        given value; a resumed run keeps its phases and boundary pressures."""
        state = np.zeros((self.site_count, 16), dtype=np.float32)
        for surface in self.surfaces:
            rows = slice(surface.first_site, surface.first_site + surface.first_count * surface.second_count)
            state[rows, 4] = state[rows, 6] = surface.pressure
        if self.site_state is not None:
            saved = np.asarray(self.site_state, dtype=np.float32)
            state[:, 0] = state[:, 1] = saved[:, 0]
            state[:, 4:8] = saved[:, 4:8]
            state[:, 8:16] = saved[:, 8:16]
        return state.tobytes()

    def buffer_sizes(self) -> dict:
        return {"open_surfaces": SURFACE_BYTES * len(self.surfaces), "open_sites": SITE_BYTES * self.site_count,
                "open_site_state": STATE_BYTES * self.site_count, "open_counters": COUNTER_BYTES * len(self.surfaces),
                "open_site_sums": SUM_BYTES * SITE_VOXELS * self.site_count}

    def payloads(self) -> dict:
        return {"open_surfaces": self.surface_table(), "open_sites": self.site_table(),
                "open_site_state": self.initial_site_state()}


def _tangents(normal: np.ndarray, dimension: int) -> tuple:
    if dimension == 2:
        return np.array([-normal[1], normal[0], 0.0]), np.array([0.0, 0.0, 1.0])
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, helper)
    first /= np.linalg.norm(first)
    return first, np.cross(normal, first)


def profile_shape(profile: dict, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The steady profile's shape at the tangent coordinates (relative to the profile's centre), largest value 1."""
    shape = profile.get("shape", "uniform")
    if shape == "uniform":
        return np.ones_like(first)
    if shape == "parabolic":
        if "radius" in profile:
            return np.clip(1.0 - (first ** 2 + second ** 2) / float(profile["radius"]) ** 2, 0.0, None)
        return np.clip(1.0 - first ** 2 / float(profile["half_width"]) ** 2, 0.0, None)
    if shape == "micropolar_pipe":
        velocity, _ = micropolar_pipe_profiles(float(profile["radius"]), float(profile["length"]),
                                               float(profile["coupling_ratio"]), np.sqrt(first ** 2 + second ** 2))
        return np.clip(velocity, 0.0, None)
    raise ValueError(f"open surface profile shape {shape!r}: uniform | parabolic | micropolar_pipe")


def micropolar_pipe_profiles(radius: float, length: float, coupling_ratio: float, distance: np.ndarray) -> tuple:
    """The developed micropolar flow in a pipe of radius a with a no-spin wall (kappa / mu = coupling_ratio, the
    length l; the brief's closed form), both over G / (4 mu_e), G = -dp/dz, mu_e = mu + kappa / 2:
        u = (a^2 - r^2) - [kappa a l / (mu + kappa)] [I0(a / l) - I0(r / l)] / I1(a / l)
        w = r - a I1(r / l) / I1(a / l)          (the azimuthal micro-rotation about the flow direction)
    Returns (u, w) at the distances r from the axis (0 beyond the wall)."""
    from scipy import special
    inside = distance <= radius
    scaled = np.where(inside, distance, radius) / length
    edge = radius / length
    decay = np.exp(scaled - edge)
    velocity = (radius ** 2 - np.where(inside, distance, radius) ** 2) \
        - coupling_ratio / (1.0 + coupling_ratio) * radius * length \
        * (special.ive(0, edge) - special.ive(0, scaled) * decay) / special.ive(1, edge)
    spin = np.where(inside, distance, radius) - radius * special.ive(1, scaled) * decay / special.ive(1, edge)
    return np.where(inside, velocity, 0.0), np.where(inside, spin, 0.0)


def oscillation_shape(profile: dict, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The complex amplitude U(r) of a harmonic of unit mean speed, u = Re(U exp(i omega t)): Womersley's profile
    of a pipe (radius R) or of a plane channel (half-width a) at the Womersley number alpha = R sqrt(omega / nu)."""
    from scipy import special
    alpha = float(profile["oscillation"]["womersley"])
    scale = alpha * np.exp(0.75j * np.pi)                     # alpha i^(3/2)
    if "radius" in profile:
        radius = np.sqrt(first ** 2 + second ** 2) / float(profile["radius"])
        return (1.0 - special.jv(0, scale * radius) / special.jv(0, scale)) \
            / (1.0 - 2.0 * special.jv(1, scale) / (scale * special.jv(0, scale)))
    lam = alpha * np.sqrt(1j)
    coordinate = first / float(profile["half_width"])
    return (1.0 - np.cosh(lam * coordinate) / np.cosh(lam)) / (1.0 - np.tanh(lam) / lam)


def with_open_boundary(case, specifications: list, step_offset: int = 0, site_state=None):
    """The case with its open surfaces (module docstring). `case` is the loader's case of the longer closed region."""
    from experiment.v7.utils.case_v7 import KIND_FLUID, KIND_INLET
    from experiment.v7.utils.wall_crossing_v7 import fluid_wall_distance

    if case.numerics.volume_constraint.enabled:
        raise ValueError("open surfaces: numerics.volume_constraint must be off (an open region has no fixed volume)")
    dimension = int(case.physics.dimension)
    groups = np.asarray(case.initial.material_group)
    fluid_group = int(groups[0])
    fluid = case.materials[fluid_group]
    if fluid.kind != KIND_FLUID or not np.all(groups == fluid_group):
        raise ValueError("open surfaces: the pool must hold one fluid material")
    spacing = 2.0 * float(fluid.radius)
    support = float(case.physics.smoothing_length)
    densities = []
    timestep = float(case.physics.timestep)
    positions = np.asarray(case.initial.positions, dtype=np.float64)
    keep = np.ones(positions.shape[0], dtype=bool)
    surfaces, flows, spins, site_positions = [], [], [], []
    for entry in specifications:
        kind = {"velocity": KIND_VELOCITY, "pressure": KIND_PRESSURE}[entry["kind"]]
        point = np.zeros(3)
        point[:len(entry["point"])] = entry["point"]
        normal = np.zeros(3)
        normal[:len(entry["normal"])] = entry["normal"]
        normal /= np.linalg.norm(normal)
        first_tangent, second_tangent = _tangents(normal, dimension)
        offset = positions - point
        depth = offset @ normal
        first = offset @ first_tangent
        second = offset @ second_tangent
        near = np.abs(depth) < 2.0 * spacing
        if "extent" in entry:
            near &= np.hypot(first, second) < float(entry["extent"])
        if not near.any():
            raise ValueError(f"open surface {entry.get('name')}: no fluid within two spacings of the plane")
        # the lattice (half-integer multiples of the spacing about the point) over the fluid's footprint
        low_first = math.floor(first[near].min() / spacing) - 1
        high_first = math.ceil(first[near].max() / spacing) + 1
        first_axis = (np.arange(low_first, high_first) + 0.5) * spacing
        if dimension == 3:
            low_second = math.floor(second[near].min() / spacing) - 1
            high_second = math.ceil(second[near].max() / spacing) + 1
            second_axis = (np.arange(low_second, high_second) + 0.5) * spacing
        else:
            second_axis = np.zeros(1)
        grid_first, grid_second = np.meshgrid(first_axis, second_axis, indexing="ij")
        candidates = point + grid_first.reshape(-1, 1) * first_tangent + grid_second.reshape(-1, 1) * second_tangent
        distance = fluid_wall_distance(case.numerics.wall_crossing, candidates, dimension)
        valid = distance >= float(entry.get("site_wall_clearance", SITE_WALL_CLEARANCE)) * spacing * (1.0 - 1e-6)
        if "extent" in entry:
            valid &= np.hypot(grid_first.reshape(-1), grid_second.reshape(-1)) < float(entry["extent"])
        if not valid.any():
            raise ValueError(f"open surface {entry.get('name')}: no site (wall distance >= spacing / 2)")
        valid_grid = valid.reshape(grid_first.shape)
        rows = np.nonzero(valid_grid.any(axis=1))[0]
        columns = np.nonzero(valid_grid.any(axis=0))[0]
        chosen = np.ix_(range(rows[0], rows[-1] + 1), range(columns[0], columns[-1] + 1))
        grid_first, grid_second, valid_grid = grid_first[chosen], grid_second[chosen], valid_grid[chosen]
        site_first = grid_first.reshape(-1)
        site_second = grid_second.reshape(-1)
        site_valid = valid_grid.reshape(-1)
        cell = spacing ** (dimension - 1)
        area = float(site_valid.sum() * cell)
        # the fluid's number density beside the plane: the cross-section's area (the points of a fine lattice inside
        # the walls) and the particles within eight supports of the plane, counted with a Hann window
        fine = spacing / 8.0
        fine_first = np.arange(grid_first.min() - spacing, grid_first.max() + spacing, fine) + 0.5 * fine
        fine_second = (np.arange(grid_second.min() - spacing, grid_second.max() + spacing, fine) + 0.5 * fine
                       if dimension == 3 else np.zeros(1))
        mesh_first, mesh_second = np.meshgrid(fine_first, fine_second, indexing="ij")
        samples = point + mesh_first.reshape(-1, 1) * first_tangent + mesh_second.reshape(-1, 1) * second_tangent
        section = float((fluid_wall_distance(case.numerics.wall_crossing, samples, dimension) > 0.0).sum()
                        * fine ** (dimension - 1))
        window = 8.0 * support
        inside_window = (depth < 0.0) & (depth > -window) & (first > grid_first.min() - spacing) \
            & (first < grid_first.max() + spacing)
        if dimension == 3:
            inside_window &= (second > grid_second.min() - spacing) & (second < grid_second.max() + spacing)
        if "extent" in entry:
            inside_window &= np.hypot(first, second) < float(entry["extent"])
        weights = 0.5 * (1.0 - np.cos(2.0 * np.pi * depth[inside_window] / window))
        densities.append(float(weights.sum() / (0.5 * window * section)))
        flow = np.zeros((site_first.size, 4), dtype=np.float64)
        spin = np.zeros((site_first.size, 4), dtype=np.float64)
        flow[:, 3] = site_valid
        surface = OpenSurface(
            name=str(entry.get("name", f"surface{len(surfaces)}")), kind=kind, point=point, normal=normal,
            first_tangent=first_tangent, second_tangent=second_tangent, first_origin=float(grid_first[0, 0]),
            second_origin=float(grid_second[0, 0]), first_count=int(grid_first.shape[0]),
            second_count=int(grid_first.shape[1]), first_site=sum(block.shape[0] for block in flows),
            pressure=float(entry.get("pressure", 0.0)),
            ramp_steps=float(entry.get("ramp_time", 0.0)) / timestep,
            relaxation_rate=float(entry.get("relaxation_rate", 0.0)), locked=bool(entry.get("locked", True)),
            ramp_oscillation=entry.get("ramp_part", "all") == "oscillation",
            area=area)
        if kind == KIND_VELOCITY:
            profile = entry["profile"]
            centre = np.zeros(3)
            centre[:len(profile.get("centre", entry["point"]))] = profile.get("centre", entry["point"])
            shift_first = float((centre - point) @ first_tangent)
            shift_second = float((centre - point) @ second_tangent)
            if "radius" in profile:
                exact_area = math.pi * float(profile["radius"]) ** 2 if dimension == 3 else 2.0 * float(profile["radius"])
            elif "half_width" in profile:
                exact_area = 2.0 * float(profile["half_width"])
            else:
                exact_area = area
            shape = profile_shape(profile, site_first - shift_first, site_second - shift_second) * site_valid
            flow_rate = float(profile["mean_speed"]) * exact_area
            flow[:, 0] = shape * flow_rate / (shape.sum() * cell)
            surface.flow_rate = flow_rate
            oscillation = profile.get("oscillation")
            if oscillation is not None:
                amplitude = oscillation_shape(profile, site_first - shift_first, site_second - shift_second) * site_valid
                scale = float(oscillation["mean_speed"]) * exact_area / (amplitude.real.sum() * cell)
                flow[:, 1] = scale * amplitude.real          # u = Re(U exp(i omega t)) = Re U cos - Im U sin
                flow[:, 2] = -scale * amplitude.imag
                surface.period_steps = int(oscillation["period_steps"])
            if entry.get("micro_rotation", "half_vorticity") == "developed":
                # the developed micropolar pipe flow's own micro-rotation, with the factor of its velocity:
                # w e_theta, e_theta = nu x e_r (nu = -normal, the flow direction)
                offset_first, offset_second = site_first - shift_first, site_second - shift_second
                distance = np.sqrt(offset_first ** 2 + offset_second ** 2)
                _, azimuthal = micropolar_pipe_profiles(float(profile["radius"]), float(profile["length"]),
                                                        float(profile["coupling_ratio"]), distance)
                radial = (offset_first[:, None] * first_tangent + offset_second[:, None] * second_tangent) \
                    / np.maximum(distance, 1e-30)[:, None]
                factor = flow_rate / (shape.sum() * cell)
                spin[:, 0:3] = (factor * azimuthal * site_valid)[:, None] * np.cross(-normal, radial)
            elif entry.get("micro_rotation", "half_vorticity") == "half_vorticity":
                # w = curl(u nu) / 2 = grad u x nu / 2, nu = -normal, by central differences of the shape
                step = 1e-3 * spacing
                factor = flow_rate / (shape.sum() * cell)

                def value(first_shift: float, second_shift: float) -> np.ndarray:
                    return factor * profile_shape(profile, site_first - shift_first + first_shift,
                                                  site_second - shift_second + second_shift)
                gradient = ((value(step, 0.0) - value(-step, 0.0))[:, None] / (2.0 * step) * first_tangent
                            + (value(0.0, step) - value(0.0, -step))[:, None] / (2.0 * step) * second_tangent)
                spin[:, 0:3] = 0.5 * np.cross(gradient, -normal) * site_valid[:, None]
        surfaces.append(surface)
        flows.append(flow)
        spins.append(spin)
        site_positions.append(point + site_first[:, None] * first_tangent + site_second[:, None] * second_tangent)
        # the fluid beyond the plane, inside the lattice
        first_index = np.floor((first - surface.first_origin) / spacing + 0.5)
        second_index = np.floor((second - surface.second_origin) / spacing + 0.5)
        inside = (first_index >= 0) & (first_index < surface.first_count) & (second_index >= 0) \
            & (second_index < surface.second_count)
        keep &= ~(inside & (depth > 0.0))
    initial = dataclasses.replace(
        case.initial, positions=np.ascontiguousarray(case.initial.positions[keep]),
        velocities=np.ascontiguousarray(case.initial.velocities[keep]),
        material_group=np.ascontiguousarray(case.initial.material_group[keep]),
        angular_velocities=None if case.initial.angular_velocities is None
        else np.ascontiguousarray(case.initial.angular_velocities[keep]))
    materials = list(case.materials) + [dataclasses.replace(fluid, kind=KIND_INLET)]
    number_density = float(np.mean(densities))
    normal_spacing = 1.0 / (number_density * spacing ** (dimension - 1))
    layers = int(math.ceil(support / normal_spacing - 1e-6)) + 1
    open_boundary = OpenBoundary(
        surfaces=surfaces, spacing=spacing, normal_spacing=normal_spacing, number_density=number_density,
        layers=layers, node_group=len(materials) - 1, fluid_group=fluid_group,
        particle_mass=float(np.float32(fluid.rest_density * fluid.volume * fluid.mass_factor)),
        site_flow=np.concatenate(flows).astype(np.float32), site_spin=np.concatenate(spins).astype(np.float32),
        site_positions=np.concatenate(site_positions), step_offset=int(step_offset), site_state=site_state)
    print(f"[open_boundary_v7] {len(surfaces)} open surface(s), {open_boundary.site_count} lattice points, "
          f"{layers} node layers; fluid particles {positions.shape[0]} -> {int(keep.sum())}; number density x "
          f"spacing^d = {number_density * spacing ** dimension:.5f} (by surface: "
          + ", ".join(f"{value * spacing ** dimension:.5f}" for value in densities)
          + f"), column spacing {normal_spacing / spacing:.5f} dx", flush=True)
    for surface in surfaces:
        count = int(open_boundary.site_flow[surface.first_site:surface.first_site
                                            + surface.first_count * surface.second_count, 3].sum())
        print(f"[open_boundary_v7]   {surface.name}: {'velocity' if surface.kind == KIND_VELOCITY else 'pressure'}, "
              f"{count} sites ({surface.first_count} x {surface.second_count}), area {surface.area:.6g}"
              + (f", flow rate {surface.flow_rate:.6g}, ramp {surface.ramp_steps:.0f} steps"
                 if surface.kind == KIND_VELOCITY else f", pressure {surface.pressure:g}, "
                 f"{'locked' if surface.locked else 'free'} phase, relaxation rate {surface.relaxation_rate:g}"),
              flush=True)
    return dataclasses.replace(case, initial=initial, materials=materials, open_boundary=open_boundary)


def read_open_boundary(simulators: list) -> dict:
    """The counters of every surface summed over the slabs ({"born", "deleted", "nodes", "failed"}: (surfaces,)) and
    the first slab's site state (S, 16) float32 (phase, phase before, created, event; P_0, slope, p_b, normal speed
    of the last step; u_c; w_c)."""
    open_boundary = simulators[0].case.open_boundary
    counters = np.zeros((len(open_boundary.surfaces), 4), dtype=np.int64)
    state = None
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(["open_counters", "open_site_state"])
        counters += np.frombuffer(raw["open_counters"], dtype=np.uint32)[:counters.size].reshape(counters.shape)
        if state is None:
            state = np.frombuffer(raw["open_site_state"], dtype=np.float32)[:16 * open_boundary.site_count] \
                .reshape(-1, 16).copy()
    return {**{name: counters[:, index] for index, name in enumerate(COUNTER_NAMES)}, "site_state": state}
