"""
wall_geometry_v7.py - the general wall geometry of wall_boundary crossing (branch v7-crossing-general-geometry,
claude/general_geometry_report.md): the fluid region is the intersection of the fluid sides of analytic primitives,

    Omega = Omega_1 n Omega_2 n ...,

each primitive a half-space (2-D: a line), a cylinder (2-D: a circle) or a sphere, with the fluid inside or outside
the cylinder / sphere, and each belonging to a body of the body table (v_w(x) = V_b + omega_b x (x - c_b),
a_w(x) = omega_b x (omega_b x (x - c_b)); uniform translation and uniform rotation only).

What lives here (host only, float64; no Vulkan import):
  - Primitive / Body / WallGeometry and their parsing from case.yaml (numerics.wall_crossing.geometry);
  - sigma_k(x), the signed distance to the surface of primitive k (> 0 on its fluid side), its gradient and Hessian;
    sigma(x) of Omega: min_k sigma_k inside (exact: the ball of radius min_k sigma_k lies in every Omega_k), and
    -|x - x*| outside, x* the nearest point of the closure of Omega (nearest_points);
  - nearest_points: x* by candidates: the projection onto the surface of every nearby primitive, the points of the
    pairwise intersections (2-D: points; 3-D: the nearest point of the intersection curve), the triple points (3-D);
    closed forms where they exist (2-D: line / circle pairs; 3-D: plane-plane lines, plane-sphere and sphere-sphere
    circles, three planes), a batched Newton iteration on the Lagrange system otherwise; the candidates outside the
    closure of Omega are dropped and the nearest one is kept;
  - the mirror point r' = 2 x* - r with its validity check (r' and the segment x* -> r' in the closure of Omega,
    16 points with sigma >= -1e-9 L) and the nearest-point fallback r' = x* (mirror_points);
  - the lattice fill of a case: fluid where sigma >= dx / 2, walls where -h < sigma < 0, nothing in between
    (lattice_fill; a lattice point exactly on the boundary is a wall particle on the boundary by default); the fitted
    walls (round 6), the hole fill (7), fluid_fill (7), and the default rule of wall_layout / hole_fill / fluid_fill /
    fluid_relax for the keys a case does not write (round 9, resolve_lattice_fill_defaults);
  - the geometry check of the loader (geometry_check): radius / h of every solid bump (a cylinder or sphere with the
    fluid outside), the smallest distance between two surfaces facing each other across the fluid, the fallback
    walls, the distribution of the number of primitives a wall lies outside of;
  - the GPU tables: the primitive table (the plane table's binding and stride: two vec4 per primitive) and the body
    table (the box's layout, wall_store_v7).

The primitive table, row 2 k and 2 k + 1 of shaders/wall_boundary.glsl's wall_planes:
    [2 k]     = (direction xyz, uintBitsToFloat(word))    direction = the half-space's unit normal into the fluid,
                                                           the cylinder's unit axis, 0 for a sphere
    [2 k + 1] = (point xyz, radius)                        a point of the plane / of the axis, the centre
    word: bits 0-1 kind (0 half-space, 1 cylinder, 2 sphere), bit 2 fluid outside, bits 8-14 body id.
An axis-aligned box's plane table (wall_store_v7.box_planes, both w = 0) reads as half-spaces of body 0.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

PRIMITIVE_HALF_SPACE = 0
PRIMITIVE_CYLINDER = 1
PRIMITIVE_SPHERE = 2
PRIMITIVE_KINDS = {"half_space": PRIMITIVE_HALF_SPACE, "line": PRIMITIVE_HALF_SPACE, "plane": PRIMITIVE_HALF_SPACE,
                   "cylinder": PRIMITIVE_CYLINDER, "circle": PRIMITIVE_CYLINDER, "sphere": PRIMITIVE_SPHERE}
PRIMITIVE_KIND_NAMES = {PRIMITIVE_HALF_SPACE: "half_space", PRIMITIVE_CYLINDER: "cylinder",
                        PRIMITIVE_SPHERE: "sphere"}
PRIMITIVE_OUTSIDE_BIT = 4
PRIMITIVE_BODY_SHIFT = 8
PRIMITIVE_BODY_MASK = 127
# the tolerance of "in the closure of Omega" and of the surface tests, in units of the length scale L (the fluid
# region's bounding-box diagonal)
GEOMETRY_TOLERANCE = 1e-9
# points of the segment x* -> r' the mirror check samples (both ends included)
MIRROR_CHECK_POINTS = 16
WALLS_PER_PARTICLE = 3            # wall_store_v7.WALL_STORE_PLANES_PER_PARTICLE
NEWTON_ITERATIONS = 60


@dataclass(frozen=True)
class Primitive:
    """One primitive of the fluid region. kind PRIMITIVE_*; point: a point of the plane (half-space), of the axis
    (cylinder), the centre (sphere); direction: the unit normal into the fluid (half-space), the unit axis (cylinder),
    unused (sphere); radius (cylinder, sphere); fluid_outside: the fluid lies outside the cylinder / sphere (a solid
    bump); body: the row of the body table the surface moves with; material: the wall material of the walls whose
    nearest point lies on this surface (lattice fill; None = the fill's wall material); name: for the reports."""
    kind: int
    point: tuple
    direction: tuple = (0.0, 0.0, 0.0)
    radius: float = 0.0
    fluid_outside: bool = False
    body: int = 0
    material: Optional[str] = None
    name: str = ""

    @property
    def kind_name(self) -> str:
        return PRIMITIVE_KIND_NAMES[self.kind]

    def describe(self) -> str:
        label = self.name or self.kind_name
        if self.kind == PRIMITIVE_HALF_SPACE:
            return (f"{label}: half-space, point {_short(self.point)}, normal into the fluid {_short(self.direction)}, "
                    f"body {self.body}")
        side = "outside (solid bump)" if self.fluid_outside else "inside"
        axis = f", axis {_short(self.direction)}" if self.kind == PRIMITIVE_CYLINDER else ""
        return (f"{label}: {self.kind_name}, {'axis point' if self.kind == PRIMITIVE_CYLINDER else 'centre'} "
                f"{_short(self.point)}{axis}, radius {self.radius:g}, fluid {side}, body {self.body}")


MICRO_ROTATION_CHOICES = ("zero", "follow")       # geometry.bodies[*].micro_rotation (micropolar), or numbers


def _micro_rotation(value, what: str, dimension: int):
    """geometry.bodies[*].micro_rotation: 0 | follow | numbers. "zero", "follow", or (w_x, w_y, w_z) for a number (2-D:
    the micro-rotation about z; a number that is 0 is "zero", as before) or a list (2-D: one number or [0, 0, w]; 3-D:
    three numbers)."""
    if isinstance(value, str):
        if value not in MICRO_ROTATION_CHOICES:
            raise ValueError(f"{what}: {value!r}, expected 0 (no spin, the default), follow (the body's angular "
                             "velocity) or numbers (2-D: w about z; 3-D: [w_x, w_y, w_z])")
        return value
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{what}: {value!r}, expected 0, follow or numbers")
    if isinstance(value, (int, float)):
        if float(value) == 0.0:
            return "zero"
        if dimension != 2:
            raise ValueError(f"{what}: {value!r}, a 3-D body takes three numbers [w_x, w_y, w_z]")
        return (0.0, 0.0, float(value))
    try:
        components = tuple(float(component) for component in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: {value!r}, expected 0, follow or numbers") from None
    if dimension == 2 and len(components) == 1:
        components = (0.0, 0.0, components[0])
    if len(components) != 3:
        raise ValueError(f"{what}: {value!r}, expected {'a number or [0, 0, w]' if dimension == 2 else 'three numbers'}")
    if dimension == 2 and (components[0] != 0.0 or components[1] != 0.0):
        raise ValueError(f"{what}: {value!r}, a 2-D micro-rotation is about z only")
    return components


@dataclass(frozen=True)
class Body:
    """A row of the body table: v_w(x) = velocity f(s) + angular_velocity x (x - centre), f = 1 without a velocity
    profile. velocity_profile (round 4 of claude/general_geometry_report.md, the smooth lid; a translating body only):
    f(s) = 16 s^2 (1 - s)^2 for 0 <= s <= 1, 0 elsewhere, s = (x - profile_start) . t / profile_length with t the unit
    vector of velocity (f and f' vanish at both ends, f(1/2) = 1: the largest speed is |velocity|)."""
    velocity: tuple = (0.0, 0.0, 0.0)
    angular_velocity: tuple = (0.0, 0.0, 0.0)
    centre: tuple = (0.0, 0.0, 0.0)
    profile_start: Optional[tuple] = None
    profile_length: float = 0.0
    # micropolar (physics.micropolar, shaders/micropolar.glsl): the wall micro-rotation w_b of this body's surfaces.
    # "zero" (default; every body, turning ones too: no spin), "follow" (w_b = the body's angular velocity) or a
    # tuple (w_x, w_y, w_z): w_b given as numbers (the key: a number in 2-D = about z, three numbers in 3-D).
    # Read by the MICROPOLAR builds only.
    micro_rotation: object = "zero"

    @property
    def given_micro_rotation(self) -> Optional[tuple]:
        """(w_x, w_y, w_z) of a body whose micro-rotation is given as numbers, else None."""
        return self.micro_rotation if isinstance(self.micro_rotation, tuple) else None

    @property
    def profiled(self) -> bool:
        return self.profile_start is not None and self.profile_length > 0.0

    def profile_factor(self, points: np.ndarray) -> np.ndarray:
        """f(s) at the points (N, 3), float64 (1 without a profile)."""
        points = np.asarray(points, dtype=np.float64)
        if not self.profiled:
            return np.ones(points.shape[0])
        direction = np.asarray(self.velocity, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)
        along = np.clip((points - np.asarray(self.profile_start)) @ direction / self.profile_length, 0.0, 1.0)
        return 16.0 * (along * (1.0 - along)) ** 2

    @property
    def rotates(self) -> bool:
        return any(component != 0.0 for component in self.angular_velocity)

    @property
    def at_rest(self) -> bool:
        """V = 0 and omega = 0 (round 2, section 4: the body a junction wall belongs to)."""
        return not self.rotates and all(component == 0.0 for component in self.velocity)


@dataclass(frozen=True)
class LatticeFill:
    """geometry.lattice_fill of case.yaml: the loader makes the particles from a lattice (instead of OBJ files).
    origin: a lattice point; rotation_degrees: the lattice's rotation about origin (2-D: about z; 3-D: about
    rotation_axis); extent_lower / extent_upper: the region the lattice is laid over (default: the bounding box of
    the fluid region widened by h)."""
    fluid_material: str
    wall_material: str
    spacing: Optional[float] = None
    origin: tuple = (0.0, 0.0, 0.0)
    rotation_degrees: float = 0.0
    rotation_axis: tuple = (0.0, 0.0, 1.0)
    extent_lower: Optional[tuple] = None
    extent_upper: Optional[tuple] = None
    # fluid where sigma >= fluid_threshold dx (the brief's rule: 0.5; DIAGNOSTIC other values)
    fluid_threshold: float = 0.5
    # lattice points ON the boundary (|sigma| <= GEOMETRY_TOLERANCE L): "wall" (the default since the hexagon of
    # claude/general_geometry_report.md 4.4: wall particles on the boundary - depth 0, the mirror the point itself, the
    # primitives they lie on in the record; a hole exactly at a convex vertex under pressure drew the fluid into it and
    # through the vertex) or "empty" (the brief's literal rule: every point with 0 <= sigma < dx / 2 stays empty)
    boundary_points: str = "wall"
    # DIAGNOSTIC (claude/general_geometry_report.md, round 5): the wall particles from a lattice of their own, of the same
    # spacing: wall_lattice: {origin: [..], rotation_degrees: ..} in case.yaml (each key defaults to the fluid lattice's;
    # the rotation axis is rotation_axis). None (the default): the walls come from the fluid's lattice, as before.
    wall_origin: Optional[tuple] = None
    wall_rotation_degrees: Optional[float] = None
    # round 6 (claude/general_geometry_report.md 第六轮): how the wall particles are laid out. "lattice" (the default):
    # the lattice points with -h < sigma < 0, as before; "fitted": layers (k + 1/2) dx behind every primitive's surface
    # (rows / square lattices parallel to a plane, rings, Fibonacci shells), see fitted_walls. The fluid comes from the
    # lattice either way.
    wall_layout: str = "lattice"
    # round 7 (claude/general_geometry_report.md 第七轮): wall_layout fitted fills the holes its merge leaves at the
    # corners (fitted_walls, step 4). False (DIAGNOSTIC): round 6's fitted walls, bit for bit.
    hole_fill: bool = True
    # round 7: how the fluid takes the lattice points and what its particles weigh (fluid_fill_factor):
    #   "standoff" (the default): sigma >= dx / 2, mass rho0 V (V the calibrated particle volume, ~ dx^d), as before;
    #   "standoff_scaled": sigma >= dx / 2, mass rho0 V f, f = |Omega| / (N_f dx^d);
    #   "flush": sigma > 0 (a lattice point on the boundary is no fluid particle), mass rho0 V f, f = |Omega| / (N_f dx^d).
    # With the last two the fluid starts at the density rho0 f (its mass over the lattice's volume: it expands into
    # the strip it leaves empty at the walls) and the volume constraint's target is sum m / rho0 = |Omega| V / dx^d
    # (case_loader_v7). Only for a closed region the lattice fill fills completely (no free surface).
    fluid_fill: str = "standoff"
    # round 8 (claude/general_geometry_report.md 第八轮): the fitted walls' ownership keeps a candidate whose depth behind
    # its own primitive is within tie_tolerance dx of the deepest (both sides of a near tie stay, the dedupe keeps
    # one); the tolerance is max(this x dx, GEOMETRY_TOLERANCE x L). 0: rounds 6-7 (GEOMETRY_TOLERANCE x L only).
    tie_tolerance: float = 1.0e-6
    # round 8: "on" relaxes the flush fluid before the run (experiment/v7/utils/fluid_relax_v7.py: the solver's PST,
    # positions only, walls fixed), then starts it at rho0; needs fluid_fill flush and a closed region. "off" (default).
    fluid_relax: str = "off"
    # round 9 (claude/general_geometry_report.md 第九轮): the keys of lattice_fill the case writes. The values above are
    # the parse's: the case's, else the old defaults (lattice, true, standoff, off). The loader replaces the unwritten
    # ones of DEFAULT_RULE_KEYS by the default rule's (resolve_lattice_fill_defaults); a tool that calls lattice_fill on
    # a parsed geometry without it gets the old defaults.
    written: frozenset = frozenset()
    # phase 2, round 1 (claude/general_geometry_phase2_report.md 第一轮): with wall_layout layered, the shape of the
    # layers at corners and edges: "sharp" (the boundary of Omega_d, every primitive moved d) or "round" (the distance
    # d from the wall); see experiment/v7/utils/wall_layers_v7.py. Phase 2 round 2 (第二轮, 2.1) chose round: unwritten,
    # it is round (round 1: sharp; every case of round 1 writes it)
    layer_corner: str = "round"
    # phase 2, round 2 (第二轮, 2.3): with wall_layout layered in 2-D, "on" sets the count of every closed layer loop
    # whose mean spacing is more than 5 % off dx to round(length / dx) and relaxes again (wall_layers_v7,
    # _correct_layer_counts); "off" (the default: round 1's walls)
    layer_count_correction: str = "off"
    # phase 2, round 6, the wall-volume experiment: the wall particles' volume, "uniform" (the wall material's, as
    # always) or "local": the material's volume x the particle's share of its layer / dx^(d-1), the material's
    # calibration kept. 2-D, layer_seeding structured: the spacing along its layer / dx (wall_store_v7.
    # local_wall_volumes); round 7, layer_seeding poisson (2-D, 3-D, a mesh's layers): its area on the layer from the
    # seeding's candidates (wall_store_v7.local_wall_areas). Computed by the loader before the fluid relaxation and
    # given to it and to the wall source. The value used when unwritten: default_wall_volume (round 7), decided with
    # the default rule; with local, an unwritten numerics.wall_crossing.wall_shift_volume is wall.
    wall_volume: str = "uniform"
    # round 7, wall_volume local with poisson seeding: the area samples per dx and axis. 2 (the default): the
    # seeding's own candidates (the fill lattice halved and jittered, projected onto their layers; about 2^d per wall:
    # the area's scatter on a flat wall is about 23 % in 3-D). Larger (4, 8): a jittered lattice of dx / N in the
    # layers' slabs, not projected (wall_layers_v7.slab_sample_counts).
    wall_volume_samples: int = 2
    # phase 2, round 3 (第三轮): with wall_layout layered, how the layers are seeded: "lattice" (rounds 1-2: the fill
    # lattice's points by depth) or "poisson" (a jittered half-spacing lattice, picked layer by layer at a minimum
    # distance; wall_layers_v7.poisson_seeds). The value used when unwritten: LatticeFill.layer_seeding here (the
    # parse's), the default rule may set it (resolve_lattice_fill_defaults). Phase 2, round 4 (第四轮): "structured"
    # (2-D, round corners: equal spacing face by face, the corners' arcs in pieces of their own; no seeding, no
    # relaxation; wall_layers_v7.structured_layers)
    layer_seeding: str = "lattice"
    # phase 2, round 4 (第四轮): with wall_layout layered, the relaxation's pairs: "joint" (every pair, rounds 1-3) or
    # "per_layer" (the pairs of one layer only: every layer relaxes on its own). Not with layer_seeding structured
    layer_relaxation: str = "joint"

    @property
    def separate_wall_lattice(self) -> bool:
        return self.wall_origin is not None or self.wall_rotation_degrees is not None


@dataclass(frozen=True)
class WallGeometry:
    """numerics.wall_crossing.geometry, resolved: the primitives, the bodies, the dimension; the analysis rotation
    (degrees about the centre, 2-D: about z) that takes the case back to the axis-aligned frame of its benchmark
    (tools only; the solver never reads it); allow_unresolved: the geometry check's two hard conditions warn only."""
    primitives: tuple
    bodies: tuple
    dimension: int
    analysis_rotation_degrees: float = 0.0
    analysis_rotation_centre: tuple = (0.0, 0.0, 0.0)
    analysis_rotation_axis: tuple = (0.0, 0.0, 1.0)
    allow_unresolved: bool = False
    lattice_fill: Optional[LatticeFill] = None
    condition_limit: Optional[float] = None
    # round 2, section 4: the wall velocity of a junction wall (x_j where surfaces of different bodies meet).
    # "stationary" (default): v_w of the wall's own body B_j at x_c (B_j: the body at rest among those meeting at x_j,
    # else the slowest there; the box's rule: a cavity's lid corner walls are the fixed walls'); "crossed": v_w of the
    # crossed primitive's body (round 1's brief; a cavity's lid corner walls then move with the lid).
    junction_rule: str = "stationary"
    # phase 2, round 6 (triangle meshes): geometry.mesh, parsed (utils/wall_mesh_v7.MeshSpec) or None. use region: the
    # mesh's fluid side is (part of) Omega and the walls, the fluid and the wall store come from wall_mesh_v7; use
    # texture (DIAGNOSTIC): the primitives make everything as before and the mesh only the signed-distance texture
    # the pair geometry is read from. primitives stays the analytic primitives.
    mesh: Optional[object] = None

    @property
    def mesh_region(self) -> bool:
        return self.mesh is not None and self.mesh.use == "region"

    @property
    def rotates(self) -> bool:
        return any(body.rotates for body in self.bodies)


def _short(values) -> str:
    return "[" + ", ".join(f"{float(value):.6g}" for value in values) + "]"


def _vector(values, what: str, dimension: int) -> tuple:
    components = [float(component) for component in values]
    if len(components) not in (2, 3):
        raise ValueError(f"{what}: {values!r}, expected 2 or 3 components")
    components += [0.0] * (3 - len(components))
    if dimension == 2 and components[2] != 0.0:
        raise ValueError(f"{what}: {values!r}, a 2-D case keeps z = 0")
    return tuple(components)


def _unit(values, what: str, dimension: int) -> tuple:
    vector = np.asarray(_vector(values, what, dimension), dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(f"{what}: {values!r} is the zero vector")
    return tuple(float(component) for component in vector / norm)


GEOMETRY_KEYS = {"primitives", "bodies", "analysis_rotation", "allow_unresolved", "lattice_fill", "condition_limit",
                 "junction_rule", "mesh"}
JUNCTION_RULES = ("stationary", "crossed")
WALL_LAYOUTS = ("lattice", "fitted", "layered")
FLUID_FILLS = ("standoff", "standoff_scaled", "flush")
FLUID_RELAXES = ("off", "on")
LATTICE_FILL_KEYS = frozenset({"fluid_material", "wall_material", "spacing", "origin", "rotation_degrees",
                               "rotation_axis", "extent", "fluid_threshold", "boundary_points", "wall_lattice",
                               "wall_layout", "hole_fill", "fluid_fill", "tie_tolerance", "fluid_relax",
                               "layer_corner", "layer_count_correction", "layer_seeding", "layer_relaxation",
                               "wall_volume", "wall_volume_samples"})
WALL_VOLUMES = ("uniform", "local")
# phase 2 round 7 (claude/general_geometry_phase2_report.md 第七轮, section 3): the wall_volume of a case that does not
# write the key. local for the layered walls of the dimension's default seeding (2-D structured: rule 7's walls and a
# 2-D mesh's; 3-D poisson: rule 6's and a 3-D mesh's) where LOCAL_WALL_VOLUME_DEFAULT says so (the round's tests
# decided each dimension: "no worse than the uniform volume"); every other layout uniform. The cases that ran with
# the uniform volume have it written out (general_geometry_cases.py, write_phase2_round7_old_values).
# Phase 2 round 8 (第八轮, section 5): 2-D is local (the circle in a box at rest, four runs each: the rms 1.04 x the
# uniform volume's; the max 1.20 x by the medians but not distinguishable, Welch p = 0.074); every 2-D case whose
# unwritten wall_volume this changes has `wall_volume: uniform` written (write_phase2_round8_old_values). 3-D stays
# uniform: with the wall's area from samples as dense as dx / 32 there is no net gain (the report's 第八轮).
LOCAL_WALL_VOLUME_DEFAULT = {2: True, 3: False}
# Phase 2 round 9 (第九轮, 2.5): the numerics.wall_crossing.wall_shift_volume an unwritten key takes with
# lattice_fill.wall_volume local ("wall" in rounds 7 and 8). relative: the circle in a box at rest, four runs, is
# 0.90 x / 0.94 x the uniform volume's max / rms speed (wall: 1.20 x / 1.04 x) and the hexagon's max speed 0.56 x the
# lattice walls' (wall: 0.46 x; uniform: 2.03 x): both lines of the round hold.
LOCAL_WALL_SHIFT_VOLUME_DEFAULT = "relative"


def default_wall_volume(dimension: int, wall_layout: str, layer_seeding: str) -> str:
    seeding = {2: "structured", 3: "poisson"}[int(dimension)]
    if wall_layout == "layered" and layer_seeding == seeding and LOCAL_WALL_VOLUME_DEFAULT[int(dimension)]:
        return "local"
    return "uniform"
# round 9: the keys the default rule gives when the case does not write them (resolve_lattice_fill_defaults)
DEFAULT_RULE_KEYS = ("wall_layout", "hole_fill", "fluid_fill", "fluid_relax")


# phase 2, round 4 (claude/general_geometry_phase2_report.md 第四轮, section 5): the layered walls' defaults by dimension.
# 3-D passed both runs of 4.2 with poisson seeding relaxed per layer (the 3-D Taylor-Couette, the turned cube), so an
# unwritten layer_seeding is poisson there and an unwritten layer_relaxation per_layer (with poisson); 2-D failed the
# hexagon with structured and keeps lattice (rounds 1-3). The cases of rounds 1-3 that wrote layered in 3-D without
# these keys have the old values written out (general_geometry_cases.py, write_phase2_round4_old_values).
# Phase 2, round 5 (第五轮, 2.1): 2-D takes structured by "no worse than the current default" (the hexagon's max speed
# 1.06x and rms 0.93x phase 1's fitted), where structured is defined: round corners, no count correction, no relaxation
# written; otherwise (sharp corners, ...) lattice as before.
def default_layer_seeding(dimension: int, corner: str = "round", count_correction: str = "off",
                          relaxation_written: bool = False) -> str:
    if int(dimension) == 3:
        return "poisson"
    if corner == "round" and count_correction != "on" and not relaxation_written:
        return "structured"
    return "lattice"


def _on_off(value) -> str:
    """YAML 1.1 reads a bare on / off as a boolean."""
    return {True: "on", False: "off"}[value] if isinstance(value, bool) else str(value)


def default_layer_relaxation(dimension: int, seeding: str) -> str:
    return "per_layer" if int(dimension) == 3 and seeding == "poisson" else "joint"


def check_lattice_fill_combination(fill: LatticeFill, decided) -> None:
    """The combinations lattice_fill refuses, among the keys in decided (the parse: the keys the case writes; after the
    default rule: all of them)."""
    decided = set(decided)
    layout_known = "wall_layout" in decided
    if "tie_tolerance" in fill.written and layout_known and fill.wall_layout != "fitted":
        raise ValueError("lattice_fill.tie_tolerance: only with wall_layout fitted (the ownership of the fitted walls)")
    if "hole_fill" in fill.written and layout_known and fill.wall_layout != "fitted":
        raise ValueError("lattice_fill.hole_fill: only with wall_layout fitted (the lattice's walls have no merge)")
    if "layer_corner" in fill.written and layout_known and fill.wall_layout != "layered":
        raise ValueError("lattice_fill.layer_corner: only with wall_layout layered")
    if "layer_count_correction" in fill.written and layout_known and fill.wall_layout != "layered":
        raise ValueError("lattice_fill.layer_count_correction: only with wall_layout layered")
    if "layer_seeding" in fill.written and layout_known and fill.wall_layout != "layered":
        raise ValueError("lattice_fill.layer_seeding: only with wall_layout layered")
    if "layer_relaxation" in fill.written and layout_known and fill.wall_layout != "layered":
        raise ValueError("lattice_fill.layer_relaxation: only with wall_layout layered")
    if fill.layer_seeding == "structured" and (not layout_known or fill.wall_layout == "layered"):
        # phase 2 round 4: the structured layout is neither relaxed nor corrected, and its corners are arcs
        if fill.layer_corner != "round":
            raise ValueError("lattice_fill.layer_seeding structured: needs layer_corner round (its corners are arcs)")
        if fill.layer_count_correction == "on":
            raise ValueError("lattice_fill.layer_seeding structured: no layer_count_correction (the counts are set)")
        if "layer_relaxation" in fill.written:
            raise ValueError("lattice_fill.layer_seeding structured: no layer_relaxation (the layout is not relaxed)")
    if layout_known and fill.wall_layout in ("fitted", "layered") and fill.separate_wall_lattice:
        raise ValueError("lattice_fill: wall_layout fitted and the DIAGNOSTIC wall_lattice both lay out the walls; "
                         "give one of them")
    if {"fluid_relax", "fluid_fill"} <= decided and fill.fluid_relax == "on" and fill.fluid_fill != "flush":
        raise ValueError("lattice_fill.fluid_relax on: needs fluid_fill flush (the relaxation starts from the flush "
                         "fluid)")
    if "fluid_fill" in decided and fill.fluid_fill != "standoff" and "fluid_threshold" in fill.written:
        raise ValueError("lattice_fill: fluid_fill and the DIAGNOSTIC fluid_threshold both choose the fluid's lattice "
                         "points; give one of them")


def parse_wall_geometry(mapping: dict, dimension: int, base_directory=None) -> WallGeometry:
    """numerics.wall_crossing.geometry of case.yaml:
        primitives:                   (list, at least one; in id order)
          - {type: half_space | line | plane, point: [x, y(, z)], normal: [..]          (normal into the fluid)
             (, body: b, material: <wall material>, name: <label>)}
          - {type: cylinder | circle, point / centre: [..], axis: [..] (3-D; 2-D: z), radius: R,
             fluid: inside | outside (, body, material, name)}
          - {type: sphere, centre: [..], radius: R, fluid: inside | outside (, body, material, name)}
        bodies:                       (list; default one fixed body; body 0 should be the fixed wall)
          - {velocity: [..], angular_velocity: [..] (2-D: a number = about z, or [0, 0, w]), centre: [..]
             (, velocity_profile: {kind: quartic, start: [..], length: L})}       (round 4: Body; translation only)
        analysis_rotation: {degrees: a, centre: [..](, axis: [..])}   (tools only: back to the benchmark's frame)
        allow_unresolved: true | false                                (default false; see geometry_check)
        condition_limit: <float >= 0>                                 (the gradient guard; 0 = off; default the
                                                                       solver's)
        junction_rule: stationary | crossed                           (default stationary; WallGeometry)
        lattice_fill: {fluid_material: .., wall_material: .., spacing: .., origin: [..], rotation_degrees: ..,
                       rotation_axis: [..], extent: {lower: [..], upper: [..]},
                       wall_layout: lattice | fitted,                     (round 6; LatticeFill)
                       hole_fill: true | false,                           (round 7, fitted only; default true)
                       fluid_fill: standoff | standoff_scaled | flush,    (round 7; LatticeFill)
                       fluid_relax: off | on,                             (round 8, flush only; LatticeFill)
                       tie_tolerance: <dx>,                               (round 8, fitted only; default 1e-6)
                       wall_lattice: {origin: [..], rotation_degrees: ..}}   (DIAGNOSTIC, round 5: the walls' own lattice)
    The defaults of wall_layout, hole_fill, fluid_fill and fluid_relax: the default rule (round 9, DEFAULT_RULES),
    which the loader applies (resolve_lattice_fill_defaults); the parse keeps the old defaults (lattice, true, standoff,
    off) for the keys the case does not write and records which it writes (LatticeFill.written)."""
    if not isinstance(mapping, dict):
        raise ValueError(f"numerics.wall_crossing.geometry: expected a mapping, got {mapping!r}")
    unknown = sorted(set(mapping) - GEOMETRY_KEYS)
    if unknown:
        raise ValueError(f"numerics.wall_crossing.geometry: unknown keys {unknown} (known: {sorted(GEOMETRY_KEYS)})")
    entries = mapping.get("primitives") or []
    # phase 2, round 6 (triangle meshes, utils/wall_mesh_v7.py): geometry.mesh; with a mesh that makes the region
    # (mesh.use region, the default) the primitives are optional (Omega = the mesh's fluid side, cut by them if given)
    mesh = None
    if mapping.get("mesh") is not None:
        from experiment.v7.utils.wall_mesh_v7 import parse_mesh
        mesh = parse_mesh(mapping["mesh"], int(dimension), base_directory)
    if not entries and (mesh is None or mesh.use != "region"):
        raise ValueError("numerics.wall_crossing.geometry.primitives: at least one primitive")
    primitives = []
    for index, entry in enumerate(entries):
        what = f"numerics.wall_crossing.geometry.primitives[{index}]"
        if not isinstance(entry, dict) or "type" not in entry:
            raise ValueError(f"{what}: expected a mapping with a type, got {entry!r}")
        kind_name = str(entry["type"])
        if kind_name not in PRIMITIVE_KINDS:
            raise ValueError(f"{what}.type: {kind_name!r}, expected one of {sorted(PRIMITIVE_KINDS)}")
        kind = PRIMITIVE_KINDS[kind_name]
        body = int(entry.get("body", 0))
        if not 0 <= body <= PRIMITIVE_BODY_MASK:
            raise ValueError(f"{what}.body: {body}, expected 0 .. {PRIMITIVE_BODY_MASK}")
        common = {"body": body, "material": entry.get("material"), "name": str(entry.get("name", ""))}
        if kind == PRIMITIVE_HALF_SPACE:
            allowed = {"type", "point", "normal", "body", "material", "name"}
            point = _vector(entry["point"], f"{what}.point", dimension)
            direction = _unit(entry["normal"], f"{what}.normal", dimension)
            primitive = Primitive(kind=kind, point=point, direction=direction, **common)
        else:
            allowed = {"type", "point", "centre", "center", "axis", "radius", "fluid", "body", "material", "name"}
            centre_value = entry.get("centre", entry.get("center", entry.get("point")))
            if centre_value is None:
                raise ValueError(f"{what}: give the centre (or the axis point)")
            point = _vector(centre_value, f"{what}.centre", dimension)
            radius = float(entry["radius"])
            if not radius > 0.0:
                raise ValueError(f"{what}.radius: {radius!r}, expected > 0")
            fluid = str(entry.get("fluid", "inside"))
            if fluid not in ("inside", "outside"):
                raise ValueError(f"{what}.fluid: {fluid!r}, expected inside or outside")
            if kind == PRIMITIVE_CYLINDER:
                if dimension == 2:
                    direction = (0.0, 0.0, 1.0)
                    if "axis" in entry and _unit(entry["axis"], f"{what}.axis", 3) != direction:
                        raise ValueError(f"{what}.axis: a 2-D circle's axis is z")
                else:
                    direction = _unit(entry["axis"], f"{what}.axis", dimension)
            else:
                if dimension == 2:
                    raise ValueError(f"{what}: a sphere in a 2-D case; use a circle")
                direction = (0.0, 0.0, 0.0)
            primitive = Primitive(kind=kind, point=point, direction=direction, radius=radius,
                                  fluid_outside=(fluid == "outside"), **common)
        extra = sorted(set(entry) - allowed)
        if extra:
            raise ValueError(f"{what}: unknown keys {extra} for type {kind_name}")
        primitives.append(primitive)
    bodies = []
    for index, entry in enumerate(mapping.get("bodies") or [{}]):
        what = f"numerics.wall_crossing.geometry.bodies[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{what}: expected a mapping, got {entry!r}")
        extra = sorted(set(entry) - {"velocity", "angular_velocity", "centre", "center", "name", "velocity_profile",
                                     "micro_rotation"})
        if extra:
            raise ValueError(f"{what}: unknown keys {extra}")
        angular = entry.get("angular_velocity", (0.0, 0.0, 0.0))
        if isinstance(angular, (int, float)):
            angular = (0.0, 0.0, float(angular))
        angular = tuple(float(component) for component in angular) + (0.0,) * (3 - len(tuple(angular)))
        if dimension == 2 and (angular[0] != 0.0 or angular[1] != 0.0):
            raise ValueError(f"{what}.angular_velocity: a 2-D body rotates about z only")
        velocity = _vector(entry.get("velocity", (0.0, 0.0, 0.0)), f"{what}.velocity", dimension)
        micro_rotation = _micro_rotation(entry.get("micro_rotation", "zero"), f"{what}.micro_rotation", dimension)
        profile_start, profile_length = None, 0.0
        if entry.get("velocity_profile") is not None:
            profile = entry["velocity_profile"]
            if not isinstance(profile, dict):
                raise ValueError(f"{what}.velocity_profile: expected a mapping, got {profile!r}")
            unknown_profile = sorted(set(profile) - {"kind", "start", "length"})
            if unknown_profile:
                raise ValueError(f"{what}.velocity_profile: unknown keys {unknown_profile} (kind, start, length)")
            if str(profile.get("kind", "quartic")) != "quartic":
                raise ValueError(f"{what}.velocity_profile.kind: {profile.get('kind')!r}, expected quartic")
            if any(component != 0.0 for component in angular):
                raise ValueError(f"{what}.velocity_profile: a profiled body only translates (no angular_velocity)")
            if not any(component != 0.0 for component in velocity):
                raise ValueError(f"{what}.velocity_profile: the profile runs along the body's velocity, which is 0")
            if "start" not in profile or "length" not in profile:
                raise ValueError(f"{what}.velocity_profile: give start (the corner s = 0) and length (s = 1)")
            profile_start = _vector(profile["start"], f"{what}.velocity_profile.start", dimension)
            profile_length = float(profile["length"])
            if not profile_length > 0.0:
                raise ValueError(f"{what}.velocity_profile.length: {profile_length!r}, expected > 0")
        bodies.append(Body(velocity=velocity, angular_velocity=angular,
                           centre=_vector(entry.get("centre", entry.get("center", (0.0, 0.0, 0.0))),
                                          f"{what}.centre", dimension),
                           profile_start=profile_start, profile_length=profile_length,
                           micro_rotation=micro_rotation))
    for index, primitive in enumerate(primitives):
        if primitive.body >= len(bodies):
            raise ValueError(f"numerics.wall_crossing.geometry.primitives[{index}].body: {primitive.body}, the body "
                             f"table has {len(bodies)} rows")
    rotation = mapping.get("analysis_rotation") or {}
    lattice = None
    if mapping.get("lattice_fill") is not None:
        fill = mapping["lattice_fill"]
        extra = sorted(set(fill) - LATTICE_FILL_KEYS)
        if extra:
            raise ValueError(f"numerics.wall_crossing.geometry.lattice_fill: unknown keys {extra}")
        extent = fill.get("extent") or {}
        wall_lattice = fill.get("wall_lattice")
        if wall_lattice is not None:
            extra = sorted(set(wall_lattice) - {"origin", "rotation_degrees"})
            if extra or not wall_lattice:
                raise ValueError(f"numerics.wall_crossing.geometry.lattice_fill.wall_lattice: unknown keys {extra} "
                                 "(origin and / or rotation_degrees)")
        lattice = LatticeFill(
            fluid_material=str(fill["fluid_material"]), wall_material=str(fill["wall_material"]),
            spacing=None if fill.get("spacing") is None else float(fill["spacing"]),
            origin=_vector(fill.get("origin", (0.0, 0.0, 0.0)), "lattice_fill.origin", dimension),
            rotation_degrees=float(fill.get("rotation_degrees", 0.0)),
            rotation_axis=_unit(fill.get("rotation_axis", (0.0, 0.0, 1.0)), "lattice_fill.rotation_axis", 3),
            extent_lower=None if "lower" not in extent else _vector(extent["lower"], "extent.lower", dimension),
            extent_upper=None if "upper" not in extent else _vector(extent["upper"], "extent.upper", dimension),
            fluid_threshold=float(fill.get("fluid_threshold", 0.5)),
            boundary_points=str(fill.get("boundary_points", "wall")),
            wall_origin=(None if wall_lattice is None or wall_lattice.get("origin") is None
                         else _vector(wall_lattice["origin"], "lattice_fill.wall_lattice.origin", dimension)),
            wall_rotation_degrees=(None if wall_lattice is None or wall_lattice.get("rotation_degrees") is None
                                   else float(wall_lattice["rotation_degrees"])),
            wall_layout=str(fill.get("wall_layout", "lattice")),
            hole_fill=fill.get("hole_fill", True),
            fluid_fill=str(fill.get("fluid_fill", "standoff")),
            tie_tolerance=float(fill.get("tie_tolerance", 1.0e-6)),
            # YAML 1.1 reads a bare on / off as a boolean
            fluid_relax=({True: "on", False: "off"}[fill["fluid_relax"]] if isinstance(fill.get("fluid_relax"), bool)
                         else str(fill.get("fluid_relax", "off"))),
            written=frozenset(key for key in fill if key in LATTICE_FILL_KEYS),
            layer_corner=str(fill.get("layer_corner", "round")),
            wall_volume=str(fill.get("wall_volume", "uniform")),
            wall_volume_samples=int(fill.get("wall_volume_samples", 2)),
            layer_count_correction=({True: "on", False: "off"}[fill["layer_count_correction"]]
                                    if isinstance(fill.get("layer_count_correction"), bool)
                                    else str(fill.get("layer_count_correction", "off"))),
            layer_seeding=str(fill.get("layer_seeding", default_layer_seeding(
                dimension, str(fill.get("layer_corner", "round")), _on_off(fill.get("layer_count_correction", "off")),
                "layer_relaxation" in fill))),
            layer_relaxation=str(fill.get("layer_relaxation", default_layer_relaxation(
                dimension, str(fill.get("layer_seeding", default_layer_seeding(
                    dimension, str(fill.get("layer_corner", "round")),
                    _on_off(fill.get("layer_count_correction", "off")), "layer_relaxation" in fill)))))))
        from experiment.v7.utils.wall_layers_v7 import LAYER_CORNERS, LAYER_RELAXATIONS, LAYER_SEEDINGS
        if lattice.wall_volume not in WALL_VOLUMES:
            raise ValueError(f"lattice_fill.wall_volume: {lattice.wall_volume!r}, expected one of "
                             f"{', '.join(WALL_VOLUMES)}")
        if not 2 <= lattice.wall_volume_samples <= 32:
            raise ValueError(f"lattice_fill.wall_volume_samples: {lattice.wall_volume_samples}, expected 2 to 32")
        if lattice.layer_relaxation not in LAYER_RELAXATIONS:
            raise ValueError(f"lattice_fill.layer_relaxation: {lattice.layer_relaxation!r}, expected one of "
                             f"{', '.join(LAYER_RELAXATIONS)}")
        if lattice.layer_seeding == "structured" and dimension != 2:
            raise ValueError("lattice_fill.layer_seeding structured: 2-D only")
        if lattice.layer_corner not in LAYER_CORNERS:
            raise ValueError(f"lattice_fill.layer_corner: {lattice.layer_corner!r}, expected one of "
                             f"{', '.join(LAYER_CORNERS)}")
        if lattice.layer_seeding not in LAYER_SEEDINGS:
            raise ValueError(f"lattice_fill.layer_seeding: {lattice.layer_seeding!r}, expected one of "
                             f"{', '.join(LAYER_SEEDINGS)}")
        if lattice.layer_count_correction not in ("off", "on"):
            raise ValueError(f"lattice_fill.layer_count_correction: {lattice.layer_count_correction!r}, expected on "
                             "or off")
        if lattice.layer_count_correction == "on" and dimension != 2:
            raise ValueError("lattice_fill.layer_count_correction on: 2-D only (the layers' closed loops)")
        if not lattice.tie_tolerance >= 0.0:
            raise ValueError(f"lattice_fill.tie_tolerance: {lattice.tie_tolerance!r}, expected >= 0 (in dx; 0 = rounds 6-7)")
        if lattice.fluid_relax not in FLUID_RELAXES:
            raise ValueError(f"lattice_fill.fluid_relax: {lattice.fluid_relax!r}, expected one of {', '.join(FLUID_RELAXES)}")
        if not isinstance(lattice.hole_fill, bool):
            raise ValueError(f"lattice_fill.hole_fill: {lattice.hole_fill!r}, expected true or false")
        if lattice.fluid_fill not in FLUID_FILLS:
            raise ValueError(f"lattice_fill.fluid_fill: {lattice.fluid_fill!r}, expected one of {', '.join(FLUID_FILLS)}")
        if lattice.boundary_points not in ("empty", "wall"):
            raise ValueError(f"lattice_fill.boundary_points: {lattice.boundary_points!r}, expected empty or wall")
        if lattice.wall_layout not in WALL_LAYOUTS:
            raise ValueError(f"lattice_fill.wall_layout: {lattice.wall_layout!r}, expected one of {', '.join(WALL_LAYOUTS)}")
        # the combinations: here when the case writes the keys involved, again once the default rule has given the rest
        # (resolve_lattice_fill_defaults)
        check_lattice_fill_combination(lattice, decided=lattice.written)
    junction_rule = str(mapping.get("junction_rule", "stationary"))
    if junction_rule not in JUNCTION_RULES:
        raise ValueError(f"numerics.wall_crossing.geometry.junction_rule: {junction_rule!r}, expected one of "
                         f"{', '.join(JUNCTION_RULES)}")
    limit = mapping.get("condition_limit")
    if limit is not None and not float(limit) >= 0.0:
        raise ValueError(f"numerics.wall_crossing.geometry.condition_limit: {limit!r}, expected >= 0 (0 = off)")
    return WallGeometry(
        primitives=tuple(primitives), bodies=tuple(bodies), dimension=int(dimension),
        analysis_rotation_degrees=float(rotation.get("degrees", 0.0)),
        analysis_rotation_centre=_vector(rotation.get("centre", rotation.get("center", (0.0, 0.0, 0.0))),
                                         "analysis_rotation.centre", dimension),
        analysis_rotation_axis=_unit(rotation.get("axis", (0.0, 0.0, 1.0)), "analysis_rotation.axis", 3),
        allow_unresolved=bool(mapping.get("allow_unresolved", False)), lattice_fill=lattice,
        condition_limit=None if limit is None else float(limit), junction_rule=junction_rule, mesh=mesh)


# ------------------------------------------------------------------------------------------------ one primitive
def _arrays(primitive: Primitive) -> tuple:
    return (np.asarray(primitive.point, dtype=np.float64), np.asarray(primitive.direction, dtype=np.float64),
            float(primitive.radius))


def primitive_signed_distance(primitive: Primitive, positions: np.ndarray) -> np.ndarray:
    """sigma_k(x) for (N, 3) positions: the signed distance to the primitive's surface, > 0 on the fluid side."""
    positions = np.asarray(positions, dtype=np.float64)
    point, direction, radius = _arrays(primitive)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        return (positions - point) @ direction
    relative = positions - point
    if primitive.kind == PRIMITIVE_CYLINDER:
        relative = relative - np.outer(relative @ direction, direction)
    distance = np.sqrt((relative * relative).sum(axis=1))
    return distance - radius if primitive.fluid_outside else radius - distance


def _radial(primitive: Primitive, positions: np.ndarray) -> tuple:
    """(unit radial vector e (N, 3), radial distance rho (N,), the projector P) of a cylinder / sphere; e is an
    arbitrary perpendicular unit vector where rho = 0."""
    point, direction, _ = _arrays(primitive)
    relative = np.asarray(positions, dtype=np.float64) - point
    if primitive.kind == PRIMITIVE_CYLINDER:
        projector = np.eye(3) - np.outer(direction, direction)
        relative = relative @ projector.T
    else:
        projector = np.eye(3)
    rho = np.sqrt((relative * relative).sum(axis=1))
    unit = np.zeros_like(relative)
    good = rho > 0.0
    unit[good] = relative[good] / rho[good, None]
    if (~good).any():
        fallback = np.array([1.0, 0.0, 0.0]) @ projector.T
        if np.linalg.norm(fallback) < 0.5:
            fallback = np.array([0.0, 1.0, 0.0]) @ projector.T
        unit[~good] = fallback / np.linalg.norm(fallback)
    return unit, rho, projector


def primitive_gradient(primitive: Primitive, positions: np.ndarray) -> np.ndarray:
    """grad sigma_k (N, 3): the unit normal into the fluid side."""
    positions = np.asarray(positions, dtype=np.float64)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        return np.broadcast_to(np.asarray(primitive.direction, dtype=np.float64), positions.shape).copy()
    unit, _, _ = _radial(primitive, positions)
    return unit if primitive.fluid_outside else -unit


def primitive_hessian(primitive: Primitive, positions: np.ndarray) -> np.ndarray:
    """The Hessian of sigma_k (N, 3, 3)."""
    positions = np.asarray(positions, dtype=np.float64)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        return np.zeros((positions.shape[0], 3, 3))
    unit, rho, projector = _radial(primitive, positions)
    curvature = (projector[None, :, :] - unit[:, :, None] * unit[:, None, :]) / np.maximum(rho, 1e-300)[:, None, None]
    return curvature if primitive.fluid_outside else -curvature


def project_to_surface(primitive: Primitive, positions: np.ndarray) -> np.ndarray:
    """The nearest point of the primitive's surface (N, 3)."""
    positions = np.asarray(positions, dtype=np.float64)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        return positions - np.outer(primitive_signed_distance(primitive, positions),
                                    np.asarray(primitive.direction, dtype=np.float64))
    point, direction, radius = _arrays(primitive)
    unit, _, _ = _radial(primitive, positions)
    base = point if primitive.kind == PRIMITIVE_SPHERE else point + np.outer((positions - point) @ direction, direction)
    return base + radius * unit


def surface_normal(primitive: Primitive, points: np.ndarray) -> np.ndarray:
    """The unit normal into the fluid at points of (or near) the surface (N, 3)."""
    return primitive_gradient(primitive, points)


# ------------------------------------------------------------------------------------------------ the region
def membership(geometry: WallGeometry, positions: np.ndarray) -> np.ndarray:
    """(N, P) sigma_k of every primitive."""
    positions = np.asarray(positions, dtype=np.float64)
    columns = [primitive_signed_distance(primitive, positions) for primitive in geometry.primitives]
    if geometry.mesh_region:
        # phase 2, round 6: one more column, the mesh's signed distance (after the primitives' columns)
        from experiment.v7.utils.wall_mesh_v7 import mesh_signed_distance
        columns.append(mesh_signed_distance(geometry, positions))
    return np.stack(columns, axis=1)


def minimum_primitive_distance(geometry: WallGeometry, positions: np.ndarray) -> np.ndarray:
    """min_k sigma_k: sigma inside Omega; outside, a negative number with |.| <= the distance to Omega."""
    return membership(geometry, positions).min(axis=1)


def length_scale(geometry: WallGeometry, lower, upper) -> float:
    """L: the diagonal of the box [lower, upper] over the active axes (the tolerance unit)."""
    span = (np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64))[:geometry.dimension]
    return float(np.sqrt((span * span).sum()))


def _plane(primitive: Primitive) -> tuple:
    normal = np.asarray(primitive.direction, dtype=np.float64)
    return normal, float(normal @ np.asarray(primitive.point, dtype=np.float64))


def _two_dimensional_pair_points(first: Primitive, second: Primitive) -> np.ndarray:
    """The intersection points of two 2-D curves (lines / circles), (C, 3), C <= 2 (none for disjoint curves)."""
    points = []
    if first.kind == PRIMITIVE_HALF_SPACE and second.kind == PRIMITIVE_HALF_SPACE:
        (normal_a, offset_a), (normal_b, offset_b) = _plane(first), _plane(second)
        matrix = np.array([normal_a[:2], normal_b[:2]])
        if abs(np.linalg.det(matrix)) > 1e-14:
            solution = np.linalg.solve(matrix, np.array([offset_a, offset_b]))
            points.append([solution[0], solution[1], 0.0])
    elif first.kind == PRIMITIVE_HALF_SPACE or second.kind == PRIMITIVE_HALF_SPACE:
        line, circle = (first, second) if first.kind == PRIMITIVE_HALF_SPACE else (second, first)
        normal, offset = _plane(line)
        centre = np.asarray(circle.point, dtype=np.float64)
        signed = float(normal @ centre) - offset
        if abs(signed) <= circle.radius:
            foot = centre - signed * normal
            half_chord = math.sqrt(max(circle.radius ** 2 - signed ** 2, 0.0))
            tangent = np.array([-normal[1], normal[0], 0.0])
            points += [foot + half_chord * tangent, foot - half_chord * tangent]
    else:
        centre_a, centre_b = np.asarray(first.point, dtype=np.float64), np.asarray(second.point, dtype=np.float64)
        separation = centre_b - centre_a
        distance = float(np.linalg.norm(separation[:2]))
        if 0.0 < distance <= first.radius + second.radius and distance >= abs(first.radius - second.radius):
            along = (first.radius ** 2 - second.radius ** 2 + distance ** 2) / (2.0 * distance)
            height = math.sqrt(max(first.radius ** 2 - along ** 2, 0.0))
            unit = separation / distance
            foot = centre_a + along * unit
            perpendicular = np.array([-unit[1], unit[0], 0.0])
            points += [foot + height * perpendicular, foot - height * perpendicular]
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


def _alternating_projection(primitives: list, positions: np.ndarray, sweeps: int = 40) -> np.ndarray:
    current = np.asarray(positions, dtype=np.float64).copy()
    for _ in range(sweeps):
        for primitive in primitives:
            current = project_to_surface(primitive, current)
    return current


def _newton_nearest(primitives: list, targets: np.ndarray, starts: np.ndarray, dimension: int) -> tuple:
    """The nearest point of {x: sigma_k(x) = 0 for every k of primitives} to every target, by Newton's method on
    the Lagrange system from starts (batched). Returns (points (N, 3), converged (N,))."""
    count = targets.shape[0]
    constraints = len(primitives)
    size = dimension + constraints
    x = starts[:, :dimension].copy()
    target = targets[:, :dimension]
    full = np.zeros((count, 3))

    def evaluate(current):
        full[:, :dimension] = current
        values = np.stack([primitive_signed_distance(p, full) for p in primitives], axis=1)
        gradients = np.stack([primitive_gradient(p, full)[:, :dimension] for p in primitives], axis=1)
        hessians = np.stack([primitive_hessian(p, full)[:, :dimension, :dimension] for p in primitives], axis=1)
        return values, gradients, hessians

    values, gradients, hessians = evaluate(x)
    # initial multipliers: least squares of x - target + G^T lambda = 0
    multipliers = np.zeros((count, constraints))
    for row in range(count):
        multipliers[row] = np.linalg.lstsq(gradients[row].T, target[row] - x[row], rcond=None)[0]
    converged = np.zeros(count, dtype=bool)
    for _ in range(NEWTON_ITERATIONS):
        values, gradients, hessians = evaluate(x)
        jacobian = np.zeros((count, size, size))
        jacobian[:, :dimension, :dimension] = np.eye(dimension)[None] + np.einsum("nk,nkij->nij", multipliers, hessians)
        jacobian[:, :dimension, dimension:] = np.transpose(gradients, (0, 2, 1))
        jacobian[:, dimension:, :dimension] = gradients
        residual = np.concatenate([x - target + np.einsum("nk,nki->ni", multipliers, gradients), values], axis=1)
        try:
            step = np.linalg.solve(jacobian, -residual[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(residual)
            for row in range(count):
                step[row] = np.linalg.lstsq(jacobian[row], -residual[row], rcond=None)[0]
        x = x + step[:, :dimension]
        multipliers = multipliers + step[:, dimension:]
        converged = np.abs(step[:, :dimension]).max(axis=1) < 1e-15 * (1.0 + np.abs(x).max(axis=1))
        if converged.all():
            break
    values, gradients, _ = evaluate(x)
    residual = np.abs(values).max(axis=1)
    out = np.zeros((count, 3))
    out[:, :dimension] = x
    return out, residual < 1e-12


def _pair_candidates(first: Primitive, second: Primitive, positions: np.ndarray, dimension: int) -> np.ndarray:
    """(N, C, 3) candidate points on the intersection of two surfaces, NaN where there is none."""
    count = positions.shape[0]
    if dimension == 2:
        points = _two_dimensional_pair_points(first, second)
        if points.shape[0] == 0:
            return np.full((count, 1, 3), np.nan)
        return np.broadcast_to(points[None, :, :], (count, points.shape[0], 3)).copy()
    kinds = {first.kind, second.kind}
    if kinds == {PRIMITIVE_HALF_SPACE}:
        (normal_a, offset_a), (normal_b, offset_b) = _plane(first), _plane(second)
        line_direction = np.cross(normal_a, normal_b)
        norm = float(np.linalg.norm(line_direction))
        if norm < 1e-12:
            return np.full((count, 1, 3), np.nan)
        line_direction /= norm
        matrix = np.array([normal_a, normal_b, line_direction])
        base = np.linalg.solve(matrix, np.array([offset_a, offset_b, 0.0]))
        along = (positions - base) @ line_direction
        return (base[None, :] + along[:, None] * line_direction[None, :])[:, None, :]
    if kinds <= {PRIMITIVE_HALF_SPACE, PRIMITIVE_SPHERE} and PRIMITIVE_SPHERE in kinds:
        # a circle: the plane of the intersection, its centre and radius
        if first.kind == PRIMITIVE_SPHERE and second.kind == PRIMITIVE_SPHERE:
            centre_a, centre_b = np.asarray(first.point, float), np.asarray(second.point, float)
            separation = centre_b - centre_a
            distance = float(np.linalg.norm(separation))
            if distance == 0.0 or distance > first.radius + second.radius or distance < abs(first.radius - second.radius):
                return np.full((count, 1, 3), np.nan)
            normal = separation / distance
            along = (first.radius ** 2 - second.radius ** 2 + distance ** 2) / (2.0 * distance)
            circle_centre = centre_a + along * normal
            circle_radius = math.sqrt(max(first.radius ** 2 - along ** 2, 0.0))
        else:
            plane, sphere = (first, second) if first.kind == PRIMITIVE_HALF_SPACE else (second, first)
            normal, offset = _plane(plane)
            centre = np.asarray(sphere.point, dtype=np.float64)
            signed = float(normal @ centre) - offset
            if abs(signed) > sphere.radius:
                return np.full((count, 1, 3), np.nan)
            circle_centre = centre - signed * normal
            circle_radius = math.sqrt(max(sphere.radius ** 2 - signed ** 2, 0.0))
        in_plane = (positions - circle_centre) - np.outer((positions - circle_centre) @ normal, normal)
        length = np.sqrt((in_plane * in_plane).sum(axis=1))
        unit = np.where(length[:, None] > 0.0, in_plane / np.maximum(length, 1e-300)[:, None], 0.0)
        return (circle_centre[None, :] + circle_radius * unit)[:, None, :]
    if kinds == {PRIMITIVE_HALF_SPACE, PRIMITIVE_CYLINDER}:
        plane, cylinder = (first, second) if first.kind == PRIMITIVE_HALF_SPACE else (second, first)
        normal, offset = _plane(plane)
        axis = np.asarray(cylinder.direction, dtype=np.float64)
        if abs(abs(float(normal @ axis)) - 1.0) < 1e-14:
            # the plane perpendicular to the axis: a circle
            axis_point = np.asarray(cylinder.point, dtype=np.float64)
            circle_centre = axis_point + ((offset - float(normal @ axis_point)) / float(normal @ axis)) * axis
            in_plane = (positions - circle_centre) - np.outer((positions - circle_centre) @ axis, axis)
            length = np.sqrt((in_plane * in_plane).sum(axis=1))
            unit = np.where(length[:, None] > 0.0, in_plane / np.maximum(length, 1e-300)[:, None], 0.0)
            return (circle_centre[None, :] + cylinder.radius * unit)[:, None, :]
    # general: Newton on the Lagrange system from the alternating projection
    starts = _alternating_projection([first, second], positions)
    points, converged = _newton_nearest([first, second], positions, starts, dimension)
    points[~converged] = np.nan
    return points[:, None, :]


def _triple_candidates(primitives: list, positions: np.ndarray, dimension: int) -> np.ndarray:
    """(N, C, 3) candidate points where three surfaces meet (3-D)."""
    count = positions.shape[0]
    if all(primitive.kind == PRIMITIVE_HALF_SPACE for primitive in primitives):
        normals = np.array([_plane(primitive)[0] for primitive in primitives])
        offsets = np.array([_plane(primitive)[1] for primitive in primitives])
        if abs(np.linalg.det(normals)) < 1e-12:
            return np.full((count, 1, 3), np.nan)
        point = np.linalg.solve(normals, offsets)
        return np.broadcast_to(point[None, None, :], (count, 1, 3)).copy()
    starts = _alternating_projection(primitives, positions)
    points, converged = _newton_nearest(primitives, positions, starts, dimension)
    points[~converged] = np.nan
    return points[:, None, :]


@dataclass
class NearestResult:
    points: np.ndarray            # (N, 3) the nearest point of the closure of Omega (NaN where none was found)
    distances: np.ndarray         # (N,)
    surfaces: list                # per row, the primitive ids the point lies on (|sigma_k| <= tolerance)
    adjacent_pairs: set           # pairs of primitives whose surfaces meet on the boundary of Omega


def nearest_points(geometry: WallGeometry, positions: np.ndarray, reach: float, scale: float) -> NearestResult:
    """x*, the nearest point of the closure of Omega, for (N, 3) positions outside (or on) Omega. Candidates from the
    primitives within reach (|sigma_k(r)| <= reach; the surfaces the nearest point lies on are within the distance to
    Omega, so reach >= that distance loses nothing); scale = L (the tolerance unit)."""
    positions = np.asarray(positions, dtype=np.float64)
    count = positions.shape[0]
    dimension = geometry.dimension
    tolerance = GEOMETRY_TOLERANCE * scale
    sigma = membership(geometry, positions)
    near = np.abs(sigma) <= reach
    best = np.full((count, 3), np.nan)
    best_distance = np.full(count, np.inf)
    adjacent = set()
    primitive_count = len(geometry.primitives)
    subsets = [(index,) for index in range(primitive_count)]
    subsets += list(itertools.combinations(range(primitive_count), 2))
    if dimension == 3:
        subsets += list(itertools.combinations(range(primitive_count), 3))
    for subset in subsets:
        rows = np.flatnonzero(near[:, list(subset)].all(axis=1))
        if rows.size == 0:
            continue
        chosen = [geometry.primitives[index] for index in subset]
        if len(subset) == 1:
            candidates = project_to_surface(chosen[0], positions[rows])[:, None, :]
        elif len(subset) == 2:
            candidates = _pair_candidates(chosen[0], chosen[1], positions[rows], dimension)
        else:
            candidates = _triple_candidates(chosen, positions[rows], dimension)
        for slot in range(candidates.shape[1]):
            candidate = candidates[:, slot, :]
            valid = np.isfinite(candidate).all(axis=1)
            if not valid.any():
                continue
            feasible = np.zeros(rows.size, dtype=bool)
            feasible[valid] = membership(geometry, candidate[valid]).min(axis=1) >= -tolerance
            if len(subset) >= 2 and feasible.any():
                adjacent.update(itertools.combinations(subset, 2))
            difference = candidate - positions[rows]
            distance = np.sqrt((difference * difference).sum(axis=1))
            better = feasible & (distance < best_distance[rows])
            best[rows[better]] = candidate[better]
            best_distance[rows[better]] = distance[better]
    surfaces = []
    finite = np.isfinite(best).all(axis=1)
    on_surface = np.zeros((count, primitive_count), dtype=bool)
    if finite.any():
        on_surface[finite] = np.abs(membership(geometry, best[finite])) <= tolerance
    for row in range(count):
        surfaces.append(list(np.flatnonzero(on_surface[row])))
    return NearestResult(points=best, distances=best_distance, surfaces=surfaces, adjacent_pairs=adjacent)


def signed_distance(geometry: WallGeometry, positions: np.ndarray, reach: float, scale: float) -> np.ndarray:
    """sigma(x) of Omega: min_k sigma_k inside; -|x - x*| outside for the points whose min_k sigma_k > -reach (the
    others get min_k sigma_k, which is <= -reach and >= -the distance)."""
    positions = np.asarray(positions, dtype=np.float64)
    if geometry.mesh_region:
        from experiment.v7.utils.wall_mesh_v7 import region_signed_distance
        return region_signed_distance(geometry, positions, reach, scale)
    value = minimum_primitive_distance(geometry, positions)
    outside = np.flatnonzero((value < 0.0) & (value > -reach))
    if outside.size:
        result = nearest_points(geometry, positions[outside], reach, scale)
        value[outside] = -result.distances
    return value


@dataclass
class MirrorResult:
    nearest: np.ndarray           # (N, 3) x*
    mirror: np.ndarray            # (N, 3) r', = 2 x* - r or the fallback x*
    fallback: np.ndarray          # (N,) bool: the nearest-point fallback r' = x*
    surfaces: list
    adjacent_pairs: set


def mirror_points(geometry: WallGeometry, positions: np.ndarray, reach: float, scale: float) -> MirrorResult:
    """For wall positions (outside Omega): x*, r' = 2 x* - r, and the check: r' and the segment x* -> r' must lie in the
    closure of Omega (MIRROR_CHECK_POINTS points with sigma >= -GEOMETRY_TOLERANCE L); a wall that fails takes
    r' = x* (the nearest-point fallback)."""
    positions = np.asarray(positions, dtype=np.float64)
    result = nearest_points(geometry, positions, reach, scale)
    if not np.isfinite(result.points).all():
        missing = int((~np.isfinite(result.points).all(axis=1)).sum())
        raise ValueError(f"wall geometry: no nearest boundary point for {missing} wall position(s) (first at "
                         f"{positions[~np.isfinite(result.points).all(axis=1)][0].tolist()})")
    mirror = 2.0 * result.points - positions
    tolerance = GEOMETRY_TOLERANCE * scale
    good = np.ones(positions.shape[0], dtype=bool)
    for fraction in np.linspace(0.0, 1.0, MIRROR_CHECK_POINTS):
        sample = result.points + fraction * (mirror - result.points)
        good &= minimum_primitive_distance(geometry, sample) >= -tolerance
    fallback = ~good
    mirror[fallback] = result.points[fallback]
    return MirrorResult(nearest=result.points, mirror=mirror, fallback=fallback, surfaces=result.surfaces,
                        adjacent_pairs=result.adjacent_pairs)


# ------------------------------------------------------------------------------------------------ the lattice fill
def rotation_matrix(degrees: float, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The rotation by degrees about the unit axis (Rodrigues)."""
    angle = math.radians(float(degrees))
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def lattice_points(spacing: float, origin, rotation: np.ndarray, lower, upper, dimension: int) -> np.ndarray:
    """Every point origin + rotation (k dx) (k integer, z = 0 in 2-D) inside the box [lower, upper]."""
    origin = np.asarray(origin, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    corners = np.array(list(itertools.product(*[(lower[axis], upper[axis]) for axis in range(3)])))
    local = (corners - origin) @ rotation          # rotation^T (corner - origin)
    first = np.floor(local.min(axis=0) / spacing).astype(np.int64) - 1
    last = np.ceil(local.max(axis=0) / spacing).astype(np.int64) + 1
    if dimension == 2:
        first[2] = last[2] = 0
    axes = [np.arange(first[axis], last[axis] + 1) for axis in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
    points = origin + (grid * spacing) @ rotation.T
    if dimension == 2:
        points[:, 2] = 0.0
    inside = ((points[:, :dimension] >= lower[:dimension]) & (points[:, :dimension] <= upper[:dimension])).all(axis=1)
    return points[inside]


@dataclass
class FittedWalls:
    """wall_layout fitted (round 6 of claude/general_geometry_report.md): the walls and how they were made."""
    positions: np.ndarray                 # (W, 3) the accepted walls, in the order of acceptance (by depth)
    primitives: np.ndarray                # (W,) the primitive that made each
    layers: np.ndarray                    # (W,) its layer k: (k + 1/2) dx behind that primitive's surface
    depths: np.ndarray                    # (W,) the distance to Omega
    layer_count: int                      # K = ceil(h / dx)
    candidates: int                       # made by every primitive (inside the extent)
    removed_owner: int                    # dropped: it lies deeper behind another primitive's surface than its own
    removed_depth: int                    # dropped: the distance to Omega is h or more
    removed_duplicate: int                # dropped: closer than dx / 2 to a wall accepted before it
    spacing_deviation: dict               # primitive id -> the largest |arc length per ring point / dx - 1| (circle,
                                          # cylinder) or |shell area per point / dx^2 - 1| (sphere) over its layers
    per_primitive: dict                   # primitive id -> accepted walls
    restored: int = 0                     # round 7, the hole fill: dropped candidates put back (the last rows of
                                          # positions; counted in removed_owner / removed_duplicate as well)
    hole_fill: bool = False               # was the hole fill on


@dataclass
class FilledLattice:
    fluid_positions: np.ndarray           # (F, 3)
    wall_positions: np.ndarray            # (W, 3)
    empty_count: int                      # lattice points with 0 <= sigma < dx / 2 (left empty)
    empty_positions: np.ndarray
    spacing: float
    fitted: Optional[FittedWalls] = None  # wall_layout fitted: the generation's record
    layered: Optional[object] = None      # wall_layout layered: wall_layers_v7.LayeredWalls


LAYERED_LOG = None                       # phase 2: a callable for the layered generator's progress lines (or None)


def lattice_fill(geometry: WallGeometry, spacing: float, support: float, lower, upper) -> FilledLattice:
    """The lattice of geometry.lattice_fill over [lower, upper]: fluid where sigma >= dx / 2, walls where
    -h < sigma < 0 (both within GEOMETRY_TOLERANCE L, so a rotated copy of a lattice classifies as the unrotated one),
    nothing where 0 < sigma < dx / 2; a point on the boundary (|sigma| <= tolerance) is a wall with boundary_points
    wall (the default), empty with boundary_points empty.
    DIAGNOSTIC (round 5): with fill.wall_lattice the walls are the points of that lattice (same spacing, its own origin
    and rotation) with -h < sigma < 0 (and the boundary points as above); the fluid lattice then gives only the fluid,
    and every fluid-lattice point that is not fluid and not inside the solid counts as empty.
    Round 6: with fill.wall_layout fitted the walls are fitted_walls'; the fluid lattice gives only the fluid, the rest
    of it outside the solid counts as empty (as with wall_lattice).
    Round 7: with fill.fluid_fill flush the fluid is every point with sigma > 0 (beyond the tolerance; a point on the
    boundary is a wall or empty as above)."""
    if geometry.mesh_region:
        # phase 2, round 6: a mesh makes the region (layered walls, flush fluid)
        from experiment.v7.utils.wall_mesh_v7 import mesh_lattice_fill
        return mesh_lattice_fill(geometry, spacing, support, lower, upper)
    fill = geometry.lattice_fill
    rotation = rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
    points = lattice_points(spacing, fill.origin, rotation, lower, upper, geometry.dimension)
    scale = length_scale(geometry, lower, upper)
    tolerance = GEOMETRY_TOLERANCE * scale
    sigma = signed_distance(geometry, points, reach=support, scale=scale)
    if fill.fluid_fill == "flush":
        # sigma > 0: a point on the boundary (|sigma| <= tolerance) is no fluid particle (the wall store refuses a fluid
        # particle on the surface: float32 puts it on either side); it is a wall with the lattice's walls and
        # boundary_points wall, else it stays empty
        fluid = sigma > tolerance
    else:
        fluid = sigma >= fill.fluid_threshold * spacing - tolerance
    if fill.wall_layout == "layered":
        # phase 2, round 1: the walls on the layers d_k = (k + 1/2) dx behind the wall, relaxed within each layer
        from experiment.v7.utils.wall_layers_v7 import AnalyticRegion, layered_walls
        region = AnalyticRegion(geometry, lower, upper, support, spacing)
        walls = layered_walls(region, points, sigma, fill.layer_corner, log=LAYERED_LOG,
                              count_correction=fill.layer_count_correction == "on", seeding=fill.layer_seeding,
                              rotation=rotation, relaxation=fill.layer_relaxation)
        empty = ~fluid & (sigma >= -tolerance)
        return FilledLattice(fluid_positions=points[fluid], wall_positions=walls.positions,
                             empty_count=int(empty.sum()), empty_positions=points[empty], spacing=float(spacing),
                             layered=walls)
    if fill.wall_layout == "fitted":
        walls = fitted_walls(geometry, spacing, support, lower, upper, hole_fill=fill.hole_fill,
                             tie_tolerance=fill.tie_tolerance)
        empty = ~fluid & (sigma >= -tolerance)
        return FilledLattice(fluid_positions=points[fluid], wall_positions=walls.positions,
                             empty_count=int(empty.sum()), empty_positions=points[empty], spacing=float(spacing),
                             fitted=walls)
    wall = (sigma < -tolerance) & (sigma > -support + tolerance)
    if fill.boundary_points == "wall":
        wall |= np.abs(sigma) <= tolerance
    empty = ~fluid & ~wall & (sigma >= -tolerance)
    if not fill.separate_wall_lattice:
        return FilledLattice(fluid_positions=points[fluid], wall_positions=points[wall], empty_count=int(empty.sum()),
                             empty_positions=points[empty], spacing=float(spacing))
    wall_rotation = rotation_matrix(fill.rotation_degrees if fill.wall_rotation_degrees is None
                                    else fill.wall_rotation_degrees, fill.rotation_axis)
    wall_points = lattice_points(spacing, fill.origin if fill.wall_origin is None else fill.wall_origin, wall_rotation,
                                 lower, upper, geometry.dimension)
    wall_sigma = signed_distance(geometry, wall_points, reach=support, scale=scale)
    own_wall = (wall_sigma < -tolerance) & (wall_sigma > -support + tolerance)
    if fill.boundary_points == "wall":
        own_wall |= np.abs(wall_sigma) <= tolerance
    empty = ~fluid & (sigma >= -tolerance)
    return FilledLattice(fluid_positions=points[fluid], wall_positions=wall_points[own_wall],
                         empty_count=int(empty.sum()), empty_positions=points[empty], spacing=float(spacing))


# ------------------------------------------------------------------------------------------------ fitted walls
# Round 6 of claude/general_geometry_report.md (第六轮): wall_layout fitted. Every primitive lays K = ceil(h / dx)
# layers behind its own surface, layer k at the depth (k + 1/2) dx:
#   half-space: a row (2-D) / square lattice (3-D) of spacing dx parallel to the plane, the same in every layer;
#   circle / cylinder: rings of radius R_k = R -+ (k + 1/2) dx (- with the fluid outside), round(2 pi R_k / dx)
#     points at equal angles, in 3-D one ring every dx along the axis;
#   sphere: shells R_k with round(4 pi R_k^2 / dx^2) Fibonacci points;
#   (rings and shells with R_k < dx are left out).
# A candidate is kept when (1) its distance to Omega is below h (the lattice's depth rule) and (2) its own primitive is
# the one it lies deepest behind (sigma_k smallest, = min_k sigma_k; ties keep it). Outside the normal cone of an edge
# or a corner that is the primitive whose part of the boundary is the nearest (x* lies on it); inside the cone (x* the
# edge itself) it splits the cone at the bisector of the two surfaces. So each primitive covers the strip behind its
# own part of the boundary and continues into the corner region up to the bisector. (Comparing the distances |sigma_k|
# to the whole surfaces instead would give the corner region next to one wall's strip to the other wall: harmless for
# a box, whose walls make one lattice, but a seam along the extended surfaces at any other angle - the first version,
# claude/general_geometry_report.md R6.2.) (3) In the order of the distance to Omega (then of generation) a candidate
# closer than dx / 2 to one accepted before it is dropped. (4) Round 7 (第七轮, hole_fill, on by default): (2) and (3)
# leave a hole under a corner that is not a right angle (the regular hexagon's 120 degree corner: two first-row
# candidates, each owned by the other wall, ~0.9 dx of nothing, R6.5). Every candidate dropped by (2) or (3) that
# keeps the depth rule (1), in the order of its distance to Omega (then of generation), is put back when it lies at
# least HOLE_FILL_DISTANCE dx from every accepted wall (those put back before it included). A square lattice has no
# point farther than dx / sqrt(2) = 0.707 dx from its nodes, so a regular part of the walls gets nothing; where the
# layers of two primitives make one lattice (a box) every dropped candidate is a node of it, and nothing changes.
# The same rule on the edges and corners in 3-D. Round 8 (第八轮): (2) keeps a candidate within tie_tolerance dx
# (default 1e-6) of the deepest depth as well, so both sides of a near tie stay and (3) keeps one; the hole fill is a
# fixed part of fitted (hole_fill stays as a switch to compare with round 6).
# The tangential offset (free in the brief) is fixed so that the rows of a plane sit at half-integer distances from
# the first other half-space perpendicular to them (and a cylinder's rings from an end plane): the rows of two
# perpendicular walls are then one lattice, and the corners of a box get no seam. Without such a plane the rows start
# at the primitive's point.
FITTED_LAYER_EPSILON = 1e-9
HOLE_FILL_DISTANCE = 0.7          # round 7: a dropped candidate at least this many dx from every wall is put back


def fitted_layer_count(spacing: float, support: float) -> int:
    """K = ceil(h / dx): the layers every primitive lays (depths dx / 2 .. (K - 1/2) dx)."""
    return int(math.ceil(float(support) / float(spacing) - FITTED_LAYER_EPSILON))


def _box_corners(lower, upper) -> np.ndarray:
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return np.array(list(itertools.product(*[(lower[axis], upper[axis]) for axis in range(3)])))


def _inside_box(points: np.ndarray, lower, upper, dimension: int) -> np.ndarray:
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return ((points[:, :dimension] >= lower[:dimension]) & (points[:, :dimension] <= upper[:dimension])).all(axis=1)


def _half_integer_offset(geometry: WallGeometry, direction: np.ndarray, base: np.ndarray, spacing: float,
                         skip: int) -> float:
    """s0 in [-dx/2, dx/2] such that base + (s0 + m dx) direction lies at the distances (n + 1/2) dx from the first
    half-space (other than skip) whose normal is parallel to direction; 0 when there is none."""
    for index, other in enumerate(geometry.primitives):
        if index == skip or other.kind != PRIMITIVE_HALF_SPACE:
            continue
        alignment = float(np.dot(np.asarray(other.direction, dtype=np.float64), direction))
        if abs(alignment) >= 1.0 - FITTED_LAYER_EPSILON:
            value = float(primitive_signed_distance(other, base[None, :])[0])
            offset = (0.5 * spacing - value) / alignment
            return offset - round(offset / spacing) * spacing
    return 0.0


def _least_aligned_axis(direction: np.ndarray) -> np.ndarray:
    """A unit vector perpendicular to direction: the coordinate axis least aligned with it, projected."""
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(direction)))] = 1.0
    axis = axis - float(axis @ direction) * direction
    return axis / np.linalg.norm(axis)


def _plane_tangents(geometry: WallGeometry, index: int) -> list:
    """The in-plane directions of a half-space's rows: 2-D the line's direction; 3-D (t1, n x t1) with t1 the normal of
    the first other half-space perpendicular to this one (a box's edges), else the least aligned coordinate axis."""
    normal = np.asarray(geometry.primitives[index].direction, dtype=np.float64)
    if geometry.dimension == 2:
        return [np.array([-normal[1], normal[0], 0.0])]
    first = None
    for other_index, other in enumerate(geometry.primitives):
        if (other_index != index and other.kind == PRIMITIVE_HALF_SPACE
                and abs(float(np.dot(np.asarray(other.direction, dtype=np.float64), normal))) <= FITTED_LAYER_EPSILON):
            first = np.asarray(other.direction, dtype=np.float64)
            break
    if first is None:
        first = _least_aligned_axis(normal)
    first = first - float(first @ normal) * normal
    first = first / np.linalg.norm(first)
    return [first, np.cross(normal, first)]


def _half_space_candidates(geometry: WallGeometry, index: int, spacing: float, layers: int, lower,
                           upper) -> tuple:
    """(points (N, 3), layer ids (N,)) of a half-space: the rows of every layer, inside the box [lower, upper]."""
    primitive = geometry.primitives[index]
    normal = np.asarray(primitive.direction, dtype=np.float64)
    point = np.asarray(primitive.point, dtype=np.float64)
    corners = _box_corners(lower, upper)
    coordinates = []
    tangents = _plane_tangents(geometry, index)
    for tangent in tangents:
        offset = _half_integer_offset(geometry, tangent, point, spacing, skip=index)
        along = (corners - point) @ tangent
        first = int(math.floor((along.min() - offset) / spacing)) - 1
        last = int(math.ceil((along.max() - offset) / spacing)) + 1
        coordinates.append(offset + spacing * np.arange(first, last + 1, dtype=np.float64))
    grid = np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, len(tangents))
    in_plane = point + grid @ np.asarray(tangents)
    parts, layer_ids = [], []
    for layer in range(layers):
        layer_points = in_plane - (layer + 0.5) * spacing * normal
        if geometry.dimension == 2:
            layer_points[:, 2] = 0.0
        inside = _inside_box(layer_points, lower, upper, geometry.dimension)
        parts.append(layer_points[inside])
        layer_ids.append(np.full(int(inside.sum()), layer, dtype=np.int64))
    return np.concatenate(parts), np.concatenate(layer_ids)


def _layer_radii(primitive: Primitive, spacing: float, layers: int) -> list:
    sign = -1.0 if primitive.fluid_outside else 1.0
    return [(layer, primitive.radius + sign * (layer + 0.5) * spacing) for layer in range(layers)]


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _cylinder_candidates(geometry: WallGeometry, index: int, spacing: float, layers: int, lower, upper) -> tuple:
    """(points, layer ids, the largest |arc length per point / dx - 1|) of a circle (2-D) / cylinder (3-D)."""
    primitive = geometry.primitives[index]
    centre = np.asarray(primitive.point, dtype=np.float64)
    if geometry.dimension == 2:
        first, second = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        axial = np.zeros(1)
        axis = np.zeros(3)
    else:
        axis = np.asarray(primitive.direction, dtype=np.float64)
        first = _least_aligned_axis(axis)
        second = np.cross(axis, first)
        offset = _half_integer_offset(geometry, axis, centre, spacing, skip=index)
        along = (_box_corners(lower, upper) - centre) @ axis
        start = int(math.floor((along.min() - offset) / spacing)) - 1
        stop = int(math.ceil((along.max() - offset) / spacing)) + 1
        axial = offset + spacing * np.arange(start, stop + 1, dtype=np.float64)
    parts, layer_ids, deviation = [], [], 0.0
    for layer, radius in _layer_radii(primitive, spacing, layers):
        if radius < spacing:
            continue
        count = _round_half_up(2.0 * math.pi * radius / spacing)
        deviation = max(deviation, abs(2.0 * math.pi * radius / count / spacing - 1.0))
        angles = 2.0 * math.pi * np.arange(count, dtype=np.float64) / count
        ring = radius * (np.outer(np.cos(angles), first) + np.outer(np.sin(angles), second))
        layer_points = (centre + ring[None, :, :] + axial[:, None, None] * axis).reshape(-1, 3)
        if geometry.dimension == 2:
            layer_points[:, 2] = 0.0
        inside = _inside_box(layer_points, lower, upper, geometry.dimension)
        parts.append(layer_points[inside])
        layer_ids.append(np.full(int(inside.sum()), layer, dtype=np.int64))
    if not parts:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64), deviation
    return np.concatenate(parts), np.concatenate(layer_ids), deviation


def _sphere_candidates(geometry: WallGeometry, index: int, spacing: float, layers: int, lower, upper) -> tuple:
    """(points, layer ids, the largest |area per point / dx^2 - 1|) of a sphere: Fibonacci shells."""
    primitive = geometry.primitives[index]
    centre = np.asarray(primitive.point, dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    parts, layer_ids, deviation = [], [], 0.0
    for layer, radius in _layer_radii(primitive, spacing, layers):
        if radius < spacing:
            continue
        area = 4.0 * math.pi * radius * radius
        count = _round_half_up(area / (spacing * spacing))
        deviation = max(deviation, abs(area / count / (spacing * spacing) - 1.0))
        rank = np.arange(count, dtype=np.float64)
        height = 1.0 - (2.0 * rank + 1.0) / count
        ring_radius = np.sqrt(np.maximum(1.0 - height * height, 0.0))
        angle = golden_angle * rank
        layer_points = centre + radius * np.stack([ring_radius * np.cos(angle), ring_radius * np.sin(angle), height],
                                                  axis=1)
        inside = _inside_box(layer_points, lower, upper, geometry.dimension)
        parts.append(layer_points[inside])
        layer_ids.append(np.full(int(inside.sum()), layer, dtype=np.int64))
    if not parts:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64), deviation
    return np.concatenate(parts), np.concatenate(layer_ids), deviation


def _greedy_unique(points: np.ndarray, radius: float, dimension: int) -> np.ndarray:
    """points in priority order: accepted[i] unless point i lies within radius of an accepted point before it."""
    accepted = np.ones(points.shape[0], dtype=bool)
    if points.shape[0] < 2 or radius <= 0.0:
        return accepted
    from scipy.spatial import cKDTree
    pairs = cKDTree(points[:, :dimension]).query_pairs(radius, output_type="ndarray")
    if pairs.size == 0:
        return accepted
    pairs = np.sort(pairs, axis=1)                     # (earlier, later)
    pairs = pairs[np.lexsort((pairs[:, 0], pairs[:, 1]))]
    later_values, starts = np.unique(pairs[:, 1], return_index=True)
    ends = np.append(starts[1:], pairs.shape[0])
    for later, start, end in zip(later_values, starts, ends):   # increasing: every earlier one is decided
        if accepted[pairs[start:end, 0]].any():
            accepted[later] = False
    return accepted


def _restore_holes(candidates: np.ndarray, sigma: np.ndarray, band: np.ndarray, accepted: np.ndarray, spacing: float,
                   tolerance: float, dimension: int) -> np.ndarray:
    """Step (4) of the fitted walls: the rows of candidates to put back, in their order of acceptance. band: the
    candidates that keep the depth rule; accepted: the rows accepted by (2) and (3). A dropped candidate in the band is
    taken (by -sigma, then by row) when its distance to every accepted wall, and to every candidate taken before it,
    is at least HOLE_FILL_DISTANCE dx (within the tolerance). The accepted set only grows, so a candidate too close to
    the walls of (3) never qualifies later: those are filtered at once, the rest go through the greedy pass."""
    from scipy.spatial import cKDTree
    dropped = band.copy()
    dropped[accepted] = False
    rows = np.flatnonzero(dropped)
    if rows.size == 0 or accepted.size == 0:
        return np.zeros(0, dtype=np.int64)
    rows = rows[np.lexsort((rows, -sigma[rows]))]
    threshold = HOLE_FILL_DISTANCE * spacing - tolerance
    distance, _ = cKDTree(candidates[accepted, :dimension]).query(candidates[rows, :dimension], k=1)
    rows = rows[distance > threshold]
    if rows.size == 0:
        return rows
    return rows[_greedy_unique(candidates[rows], threshold, dimension)]


def fitted_walls(geometry: WallGeometry, spacing: float, support: float, lower, upper,
                 hole_fill: bool = True, tie_tolerance: float = 0.0) -> FittedWalls:
    """wall_layout fitted: the walls of every primitive's layers, merged (see the comment above FITTED_LAYER_EPSILON).
    Only inside the box [lower, upper] (the lattice fill's extent), as the lattice's walls. hole_fill: step (4)
    (False: round 6's walls, bit for bit). tie_tolerance (round 8, in dx): the ownership keeps a candidate within
    max(tie_tolerance dx, GEOMETRY_TOLERANCE L) of the deepest depth (0: rounds 6-7)."""
    dimension = geometry.dimension
    layers = fitted_layer_count(spacing, support)
    scale = length_scale(geometry, lower, upper)
    tolerance = GEOMETRY_TOLERANCE * scale
    parts, generators, layer_ids, deviations = [], [], [], {}
    for index, primitive in enumerate(geometry.primitives):
        if primitive.kind == PRIMITIVE_HALF_SPACE:
            points, layer_part = _half_space_candidates(geometry, index, spacing, layers, lower, upper)
        elif primitive.kind == PRIMITIVE_CYLINDER:
            points, layer_part, deviations[index] = _cylinder_candidates(geometry, index, spacing, layers, lower,
                                                                         upper)
        else:
            points, layer_part, deviations[index] = _sphere_candidates(geometry, index, spacing, layers, lower, upper)
        parts.append(points)
        generators.append(np.full(points.shape[0], index, dtype=np.int64))
        layer_ids.append(layer_part)
    candidates = np.concatenate(parts)
    generator = np.concatenate(generators)
    layer_id = np.concatenate(layer_ids)
    count = candidates.shape[0]
    # (2) ownership: its own primitive is the one it lies deepest behind (sigma_k smallest; ties keep it)
    sigma_all = membership(geometry, candidates)
    tie = max(tolerance, float(tie_tolerance) * spacing)
    owned = sigma_all[np.arange(count), generator] <= sigma_all.min(axis=1) + tie
    # (1) the depth rule of the lattice: -h < sigma < 0
    sigma = np.full(count, np.nan)
    owned_rows = np.flatnonzero(owned)
    sigma[owned_rows] = signed_distance(geometry, candidates[owned_rows], reach=support, scale=scale)
    within = owned & (sigma < -tolerance) & (sigma > -support + tolerance)
    # (3) by the distance to Omega (then the generation order), nothing closer than dx / 2 to an accepted wall
    kept = np.flatnonzero(within)
    order = kept[np.lexsort((kept, -sigma[kept]))]
    accepted = order[_greedy_unique(candidates[order], 0.5 * spacing - tolerance, dimension)]
    restored = np.zeros(0, dtype=np.int64)
    if hole_fill:
        # (4) the holes: the depth rule of every candidate the ownership dropped as well
        others = np.flatnonzero(~owned)
        if others.size:
            sigma[others] = signed_distance(geometry, candidates[others], reach=support, scale=scale)
        band = (sigma < -tolerance) & (sigma > -support + tolerance)
        restored = _restore_holes(candidates, sigma, band, accepted, spacing, tolerance, dimension)
        accepted = np.concatenate([accepted, restored])
    per_primitive = {index: int((generator[accepted] == index).sum()) for index in range(len(geometry.primitives))}
    return FittedWalls(positions=candidates[accepted], primitives=generator[accepted], layers=layer_id[accepted],
                       depths=-sigma[accepted], layer_count=layers, candidates=int(count),
                       removed_owner=int(count - owned.sum()), removed_depth=int(owned.sum() - within.sum()),
                       removed_duplicate=int(kept.size - (accepted.size - restored.size)),
                       spacing_deviation=deviations, per_primitive=per_primitive, restored=int(restored.size),
                       hole_fill=bool(hole_fill))


def _chord_intervals(geometry: WallGeometry, origin: np.ndarray, low: float, high: float) -> list:
    """The parts of the line origin + t e_x, low <= t <= high, inside Omega: exact per primitive (a half-line, an
    interval, or the complement of one), intersected."""
    intervals = [(low, high)]
    for primitive in geometry.primitives:
        point, direction, radius = _arrays(primitive)
        if primitive.kind == PRIMITIVE_HALF_SPACE:
            slope = direction[0]
            value = float(direction @ (origin - point))
            if slope == 0.0:
                allowed = [(low, high)] if value >= 0.0 else []
            elif slope > 0.0:
                allowed = [(-value / slope, high)]
            else:
                allowed = [(low, -value / slope)]
        else:
            relative = origin - point
            along = np.array([1.0, 0.0, 0.0])
            if primitive.kind == PRIMITIVE_CYLINDER:
                relative = relative - (relative @ direction) * direction
                along = along - (along @ direction) * direction
            a = float(along @ along)
            b = float(relative @ along)
            c = float(relative @ relative) - radius * radius
            discriminant = b * b - a * c
            if a == 0.0 or discriminant <= 0.0:
                inside = c < 0.0 if a == 0.0 else False
                allowed = ([(low, high)] if (inside != primitive.fluid_outside) else [])
            else:
                root = math.sqrt(discriminant)
                first, second = (-b - root) / a, (-b + root) / a
                allowed = [(low, first), (second, high)] if primitive.fluid_outside else [(first, second)]
        intervals = [(max(start, other_start), min(end, other_end)) for start, end in intervals
                     for other_start, other_end in allowed if min(end, other_end) > max(start, other_start)]
        if not intervals:
            break
    return intervals


def region_volume(geometry: WallGeometry, lower, upper, samples_per_axis: Optional[int] = None) -> tuple:
    """The volume (area in 2-D) of Omega over [lower, upper]: exact chord lengths along x on lines (midpoint rule in
    y, and z in 3-D; the chord length is piecewise smooth, so the rule is second order). (value, estimated error =
    the change against half the lines). 2-D 20000 lines, 3-D 400^2 by default."""
    if geometry.mesh_region:
        from experiment.v7.utils.wall_mesh_v7 import mesh_region_volume
        volume, _, error = mesh_region_volume(geometry, lower, upper, None, None)
        return volume, error * abs(volume)
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    def at(lines: int) -> float:
        total = 0.0
        if dimension == 2:
            cell = (upper[1] - lower[1]) / lines
            for y_value in lower[1] + (np.arange(lines) + 0.5) * cell:
                origin = np.array([0.0, y_value, 0.0])
                total += sum(end - start for start, end in _chord_intervals(geometry, origin, lower[0], upper[0]))
            return total * cell
        cells = (upper[1:3] - lower[1:3]) / lines
        for y_value in lower[1] + (np.arange(lines) + 0.5) * cells[0]:
            for z_value in lower[2] + (np.arange(lines) + 0.5) * cells[1]:
                origin = np.array([0.0, y_value, z_value])
                total += sum(end - start for start, end in _chord_intervals(geometry, origin, lower[0], upper[0]))
        return total * float(cells[0] * cells[1])

    lines = samples_per_axis or (20000 if dimension == 2 else 400)
    fine = at(lines)
    coarse = at(lines // 2)
    return fine, abs(fine - coarse)


# ------------------------------------------------------------------------------------------------ |Omega|, exactly
# Round 7 (第七轮, fluid_fill): the mass factor f = |Omega| / (N_f dx^d) needs |Omega| to 1e-4 or better. Closed forms:
#   "polytope":  every primitive a half-space: the convex polygon / polyhedron of them and the box [lower, upper]
#                (2-D: the box clipped by every line, the shoelace formula; 3-D: scipy's half-space intersection, the
#                volume of its convex hull);
#   "+ solids":  a polytope, a disk (2-D) / ball (3-D) with the fluid inside, or a capped cylinder (3-D, two
#                half-spaces perpendicular to its axis), less the solid circles / spheres / coaxial cylinders with the
#                fluid outside that lie inside it whole (the Taylor-Couette gaps, the box with a cylinder);
#   otherwise:   region_volume's exact chords on lines, halving the line spacing until two levels agree to 1e-6.
# (The generation check of experiment/wall_crossing/general_geometry_round7.py compares every closed form with the
# chords.)
REGION_VOLUME_TOLERANCE = 1e-6


def _polygon_area(geometry_half_spaces: list, lower, upper) -> float:
    """The area of the box [lower, upper] (x, y) clipped by the half-planes (point, normal into the region)."""
    polygon = [np.array([lower[0], lower[1]]), np.array([upper[0], lower[1]]), np.array([upper[0], upper[1]]),
               np.array([lower[0], upper[1]])]
    for point, normal in geometry_half_spaces:
        point, normal = np.asarray(point)[:2], np.asarray(normal)[:2]
        clipped = []
        for index, current in enumerate(polygon):
            following = polygon[(index + 1) % len(polygon)]
            current_value = float(normal @ (current - point))
            following_value = float(normal @ (following - point))
            if current_value >= 0.0:
                clipped.append(current)
            if (current_value >= 0.0) != (following_value >= 0.0):
                weight = current_value / (current_value - following_value)
                clipped.append(current + weight * (following - current))
        polygon = clipped
        if len(polygon) < 3:
            return 0.0
    vertices = np.asarray(polygon)
    return 0.5 * abs(float(np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1))
                           - np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))))


def _polyhedron_volume(half_spaces: list, lower, upper) -> float:
    """The volume of the box [lower, upper] cut by the half-spaces (point, normal into the region)."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    rows = [(normal, float(normal @ point)) for point, normal in half_spaces]       # normal . x >= offset
    for axis in range(3):
        unit = np.zeros(3)
        unit[axis] = 1.0
        rows.append((unit, float(lower[axis])))
        rows.append((-unit, -float(upper[axis])))
    # scipy's form: A x + b <= 0, i.e. -normal . x + offset <= 0
    matrix = np.array([np.append(-normal, offset) for normal, offset in rows])
    norms = np.linalg.norm(matrix[:, :3], axis=1)
    # the Chebyshev centre: max t with -normal . x + offset + t |normal| <= 0
    result = linprog(np.array([0.0, 0.0, 0.0, -1.0]), A_ub=np.hstack([matrix[:, :3], norms[:, None]]),
                     b_ub=-matrix[:, 3], bounds=[(None, None)] * 3 + [(0.0, None)], method="highs")
    if not result.success or result.x[3] <= 0.0:
        return 0.0
    intersection = HalfspaceIntersection(matrix, result.x[:3])
    return float(ConvexHull(intersection.intersections).volume)


def region_volume_exact(geometry: WallGeometry, lower, upper) -> tuple:
    """|Omega n [lower, upper]|: (value, method, estimated relative error). See the comment above
    REGION_VOLUME_TOLERANCE."""
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    planes = [(np.asarray(primitive.point, dtype=np.float64), np.asarray(primitive.direction, dtype=np.float64))
              for primitive in geometry.primitives if primitive.kind == PRIMITIVE_HALF_SPACE]
    inside = [primitive for primitive in geometry.primitives
              if primitive.kind != PRIMITIVE_HALF_SPACE and not primitive.fluid_outside]
    solids = [primitive for primitive in geometry.primitives
              if primitive.kind != PRIMITIVE_HALF_SPACE and primitive.fluid_outside]
    tolerance = GEOMETRY_TOLERANCE * length_scale(geometry, lower, upper)

    def box_holds(centre: np.ndarray, radius: float, axes: range) -> bool:
        return all(lower[axis] + radius <= centre[axis] + tolerance and centre[axis] + radius <= upper[axis] + tolerance
                   for axis in axes)

    def planes_hold(centre: np.ndarray, radius: float, skip=()) -> bool:
        return all(float(normal @ (centre - point)) >= radius - tolerance
                   for index, (point, normal) in enumerate(planes) if index not in skip)

    method, value = None, None
    if dimension == 2 and not inside:
        value = _polygon_area(planes, lower, upper)
        method = "polygon"
    elif dimension == 3 and not inside:
        value = _polyhedron_volume(planes, lower, upper)
        method = "polyhedron"
    elif len(inside) == 1:
        outer = inside[0]
        centre = np.asarray(outer.point, dtype=np.float64)
        if dimension == 2 and planes_hold(centre, outer.radius) and box_holds(centre, outer.radius, range(2)):
            value, method = math.pi * outer.radius ** 2, "disk"
        elif (dimension == 3 and outer.kind == PRIMITIVE_SPHERE and planes_hold(centre, outer.radius)
              and box_holds(centre, outer.radius, range(3))):
            value, method = 4.0 / 3.0 * math.pi * outer.radius ** 3, "ball"
        elif dimension == 3 and outer.kind == PRIMITIVE_CYLINDER and len(planes) == 2:
            axis = np.asarray(outer.direction, dtype=np.float64)
            alignments = [float(normal @ axis) for _, normal in planes]
            if all(abs(abs(alignment) - 1.0) <= FITTED_LAYER_EPSILON for alignment in alignments) \
                    and alignments[0] * alignments[1] < 0.0:
                heights = sorted(float((point - centre) @ axis) for point, _ in planes)
                middle = centre + 0.5 * (heights[0] + heights[1]) * axis
                # the capped cylinder's bounding box: R sqrt(1 - a_e^2) + (H / 2) |a_e| about its middle along e
                half = (outer.radius * np.sqrt(np.maximum(1.0 - axis * axis, 0.0))
                        + 0.5 * (heights[1] - heights[0]) * np.abs(axis))
                if np.all(lower <= middle - half + tolerance) and np.all(middle + half <= upper + tolerance):
                    value, method = math.pi * outer.radius ** 2 * (heights[1] - heights[0]), "capped cylinder"
    if method is not None:
        # the solids that lie inside whole
        for solid in solids:
            centre = np.asarray(solid.point, dtype=np.float64)
            if dimension == 2 or solid.kind == PRIMITIVE_SPHERE:
                whole = planes_hold(centre, solid.radius) and box_holds(centre, solid.radius, range(dimension)) and all(
                    float(np.linalg.norm(centre - np.asarray(outer.point))) + solid.radius <= outer.radius + tolerance
                    for outer in inside)
                if not whole:
                    method = None
                    break
                value -= math.pi * solid.radius ** 2 if dimension == 2 else 4.0 / 3.0 * math.pi * solid.radius ** 3
            elif method == "capped cylinder":
                outer = inside[0]
                axis = np.asarray(outer.direction, dtype=np.float64)
                offset = centre - np.asarray(outer.point, dtype=np.float64)
                offset = offset - (offset @ axis) * axis
                if (abs(abs(float(np.asarray(solid.direction) @ axis)) - 1.0) > FITTED_LAYER_EPSILON
                        or float(np.linalg.norm(offset)) + solid.radius > outer.radius + tolerance):
                    method = None
                    break
                heights = sorted(float((point - np.asarray(outer.point)) @ axis) for point, _ in planes)
                value -= math.pi * solid.radius ** 2 * (heights[1] - heights[0])
            else:
                method = None
                break
    if method is not None:
        if solids:
            method += f" - {len(solids)} whole solid" + ("s" if len(solids) > 1 else "")
        return float(value), method, 1e-15
    # the chords, refined until three samplings agree: the midpoints of `lines` cells, of lines / 2 cells, and the
    # points a third of a cell in (a face parallel to the lines makes a jump in the chord length, and the midpoint
    # rule's error there does not always show between two levels)
    def chords(lines: int, phase: float) -> float:
        total = 0.0
        if dimension == 2:
            cell = (upper[1] - lower[1]) / lines
            for y_value in lower[1] + (np.arange(lines) + phase) * cell:
                origin = np.array([0.0, y_value, 0.0])
                total += sum(end - start for start, end in _chord_intervals(geometry, origin, lower[0], upper[0]))
            return total * cell
        cells = (upper[1:3] - lower[1:3]) / lines
        for y_value in lower[1] + (np.arange(lines) + phase) * cells[0]:
            for z_value in lower[2] + (np.arange(lines) + phase) * cells[1]:
                origin = np.array([0.0, y_value, z_value])
                total += sum(end - start for start, end in _chord_intervals(geometry, origin, lower[0], upper[0]))
        return total * float(cells[0] * cells[1])

    lines = 4000 if dimension == 2 else 200
    while True:
        current = chords(lines, 0.5)
        change = max(abs(current - chords(lines // 2, 0.5)), abs(current - chords(lines, 1.0 / 3.0)))
        relative = change / abs(current) if current else 0.0
        if relative <= REGION_VOLUME_TOLERANCE or lines >= (80000 if dimension == 2 else 800):
            return float(current), f"chords ({lines} lines per axis)", relative
        lines *= 2


@dataclass
class FluidFill:
    """Round 7, lattice_fill.fluid_fill: what the loader does with the fluid of the lattice fill."""
    mode: str                             # standoff | standoff_scaled | flush
    fluid_count: int                      # N_f
    region_volume: float                  # |Omega| (n the extent)
    method: str                           # how (region_volume_exact)
    relative_error: float                 # its estimated relative error
    lattice_ratio: float                  # N_f dx^d / |Omega|
    factor: float                         # the mass factor f (1 with standoff; |Omega| / (N_f dx^d) otherwise)


def fluid_fill_factor(geometry: WallGeometry, fluid_positions: np.ndarray, spacing: float, support: float, lower,
                      upper) -> FluidFill:
    """The mass factor of lattice_fill.fluid_fill (see LatticeFill.fluid_fill). standoff_scaled and flush need a
    closed region the fill fills: a fluid point closer than h to a face of the extent box means the fluid reaches the
    end of the lattice (a free surface, an open region) and is refused."""
    mode = geometry.lattice_fill.fluid_fill
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    count = int(fluid_positions.shape[0])
    if mode != "standoff" and count:
        points = np.asarray(fluid_positions, dtype=np.float64)[:, :dimension]
        margin = min(float((points - lower[:dimension]).min()), float((upper[:dimension] - points).min()))
        if margin < float(support):
            raise ValueError(f"lattice_fill.fluid_fill {mode}: the fluid comes within {margin:.6g} (< h = {support:g}) of "
                             "the lattice fill's extent, so the region is not closed inside it (a free surface or an "
                             "open region); standoff_scaled and flush are for a closed region full of fluid. Use "
                             "fluid_fill standoff.")
    if geometry.mesh_region:
        from experiment.v7.utils.wall_mesh_v7 import mesh_region_volume
        volume, method, error = mesh_region_volume(geometry, lower, upper, spacing, support)
    else:
        volume, method, error = region_volume_exact(geometry, lower, upper)
    ratio = count * float(spacing) ** dimension / volume if volume > 0.0 else float("nan")
    factor = 1.0 if mode == "standoff" else 1.0 / ratio
    return FluidFill(mode=mode, fluid_count=count, region_volume=float(volume), method=method,
                     relative_error=float(error), lattice_ratio=float(ratio), factor=float(factor))


# ------------------------------------------------------------------------------------------------ fill alignment
# Phase 2 round 10 (claude/general_geometry_phase2_report.md 第十轮, 2.2): the flush fill against the fill lattice.
#   g = (|Omega| / dx^d - N_f) / N_0,   N_0 = the walls of layer 0 (depth < dx; N_0 dx^(d-1) is about the wall's area):
# the mean extra gap between the fluid and the wall in units of dx. Near 0 as a rule; 0.5 where the wall runs along a
# row of the fill lattice's points (a box of an integer number of spacings about a lattice point): that row is no
# fluid, and the fluid is short of half a spacing of particles all along the wall - such a fluid does not come to rest
# (第九轮 P9.5: 59,400 particles where 60,000 fit). |g| above FILL_GAP_LIMIT:
#   lattice_fill.origin not written  the lattice moves by half a spacing along its own axes, the choice of the 2^d
#                                    with the smallest |g| (the fill is made again there);
#   lattice_fill.origin written      the case's stays, with a WARNING.
FILL_GAP_LIMIT = 0.25


@dataclass
class FillAlignment:
    gap: float                            # g of the fill used
    first_layer_walls: int                # N_0
    region_volume: float                  # |Omega|
    fluid_count: int                      # N_f
    origin: tuple                         # the fill lattice's origin used
    moved: bool = False                   # the loader moved the lattice
    shift: tuple = ()                     # the choice taken, in half-spacings along the lattice's own axes
    candidates: list = field(default_factory=list)   # [(shift, N_f, g)] of the 2^d choices (only when tried)
    first_gap: float = float("nan")       # g with the origin the parse gave
    warning: str = ""

    def lines(self, dimension: int, spacing: float) -> list:
        """What the loader prints (besides g on the mass factor's line)."""
        out = []
        if self.moved:
            names = "xyz"[:dimension]
            out.append(
                f"lattice_fill.origin is not written and the gap between the fluid and the walls is g = "
                f"{self.first_gap:+.3f} dx (|g| > {FILL_GAP_LIMIT:g}: walls along rows of the fill lattice's points); "
                f"the lattice moved by half a spacing along "
                + ", ".join(name for name, bit in zip(names, self.shift) if bit)
                + f" (origin {[round(float(value), 12) for value in self.origin[:dimension]]}): g = {self.gap:+.3f}. "
                "The choices (shift in half-spacings: N_f, g): "
                + "; ".join(f"{''.join(str(bit) for bit in shift)}: {count:,}, {gap:+.3f}"
                            for shift, count, gap in self.candidates))
        if self.warning:
            out.append(self.warning)
        return out


def _region_volume(geometry: WallGeometry, lower, upper, spacing: float, support: float) -> tuple:
    if geometry.mesh_region:
        from experiment.v7.utils.wall_mesh_v7 import mesh_region_volume
        return mesh_region_volume(geometry, lower, upper, spacing, support)
    return region_volume_exact(geometry, lower, upper)


def first_layer_wall_count(geometry: WallGeometry, filled: FilledLattice, spacing: float, support: float, lower,
                           upper) -> int:
    """N_0: the walls less than dx deep (layer 0 of fitted / layered walls; a lattice's by their distance)."""
    if filled.layered is not None:
        return int((np.asarray(filled.layered.layers) == 0).sum())
    if filled.wall_positions.shape[0] == 0:
        return 0
    scale = length_scale(geometry, lower, upper)
    sigma = signed_distance(geometry, filled.wall_positions, reach=support, scale=scale)
    return int((sigma > -float(spacing)).sum())


def fill_gap(region_volume: float, fluid_count: int, first_layer_walls: int, spacing: float, dimension: int) -> float:
    if first_layer_walls <= 0:
        return float("nan")
    return (float(region_volume) / float(spacing) ** dimension - int(fluid_count)) / int(first_layer_walls)


def flush_fluid_count(geometry: WallGeometry, origin, spacing: float, support: float, lower, upper) -> int:
    """N_f of the flush fill with the fill lattice at origin (lattice_fill's rule: sigma > the tolerance)."""
    fill = geometry.lattice_fill
    points = lattice_points(spacing, origin, rotation_matrix(fill.rotation_degrees, fill.rotation_axis), lower, upper,
                            geometry.dimension)
    scale = length_scale(geometry, lower, upper)
    count = 0
    for start in range(0, points.shape[0], 2_000_000):
        sigma = signed_distance(geometry, points[start:start + 2_000_000], reach=support, scale=scale)
        count += int((sigma > GEOMETRY_TOLERANCE * scale).sum())
    return count


def align_flush_fill(geometry: WallGeometry, filled: FilledLattice, spacing: float, support: float, lower,
                     upper) -> tuple:
    """(geometry, filled, FillAlignment or None): the module comment above. None when the fill is not flush."""
    import itertools
    fill = geometry.lattice_fill
    fluid_count = int(filled.fluid_positions.shape[0])
    if fill.fluid_fill != "flush" or fluid_count == 0:
        return geometry, filled, None
    dimension = geometry.dimension
    volume = float(_region_volume(geometry, lower, upper, spacing, support)[0])
    walls = first_layer_wall_count(geometry, filled, spacing, support, lower, upper)
    gap = fill_gap(volume, fluid_count, walls, spacing, dimension)
    record = FillAlignment(gap=gap, first_layer_walls=walls, region_volume=volume, fluid_count=fluid_count,
                           origin=tuple(fill.origin), first_gap=gap)
    if not abs(gap) > FILL_GAP_LIMIT:
        return geometry, filled, record
    advice = (f"g = {gap:+.3f} dx is the mean gap between the fluid and the walls beyond the regular half spacing "
              f"(N_f = {fluid_count:,} where |Omega| / dx^{dimension} = {volume / float(spacing) ** dimension:,.1f} "
              f"fit; N_0 = {walls:,} walls in layer 0): walls run along rows of the fill lattice's points, and such a "
              "fluid does not come to rest")
    if "origin" in fill.written:
        record.warning = (f"WARNING: lattice_fill.origin {[float(value) for value in fill.origin[:dimension]]} is the "
                          f"case's and |g| > {FILL_GAP_LIMIT:g}. {advice}. Move the origin by half a spacing "
                          f"({0.5 * float(spacing):g}) along the axes those walls are normal to, or leave the key out "
                          "(the loader then takes the half-spacing shift with the smallest |g|).")
        return geometry, filled, record
    rotation = rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
    candidates = []
    for bits in itertools.product((0, 1), repeat=dimension):
        shift = np.zeros(3)
        shift[:dimension] = 0.5 * float(spacing) * np.asarray(bits, dtype=np.float64)
        origin = tuple((np.asarray(fill.origin, dtype=np.float64) + rotation @ shift).tolist())
        count = fluid_count if not any(bits) else flush_fluid_count(geometry, origin, spacing, support, lower, upper)
        candidates.append((bits, origin, count, fill_gap(volume, count, walls, spacing, dimension)))
    best = min(candidates, key=lambda entry: abs(entry[3]))
    record.candidates = [(bits, count, value) for bits, _, count, value in candidates]
    if not any(best[0]):
        record.warning = (f"WARNING: |g| > {FILL_GAP_LIMIT:g} and no half-spacing shift of the fill lattice makes it "
                          f"smaller. {advice}.")
        return geometry, filled, record
    moved_geometry = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, origin=best[1]))
    moved = lattice_fill(moved_geometry, spacing, support, lower, upper)
    moved_walls = first_layer_wall_count(moved_geometry, moved, spacing, support, lower, upper)
    moved_count = int(moved.fluid_positions.shape[0])
    record = FillAlignment(gap=fill_gap(volume, moved_count, moved_walls, spacing, dimension),
                           first_layer_walls=moved_walls, region_volume=volume, fluid_count=moved_count, origin=best[1],
                           moved=True, shift=tuple(best[0]), candidates=record.candidates, first_gap=gap)
    if abs(record.gap) > FILL_GAP_LIMIT:
        record.warning = (f"WARNING: |g| = {abs(record.gap):.3f} is still above {FILL_GAP_LIMIT:g} after the best "
                          "half-spacing shift of the fill lattice: part of the walls still runs along rows of its "
                          "points.")
    return moved_geometry, moved, record


# ------------------------------------------------------------------------------------------------ the default rule
# Round 9 of claude/general_geometry_report.md (第九轮, 收尾): the general path's defaults of wall_layout, hole_fill,
# fluid_fill and fluid_relax, by the range rounds 6-8 validated. Only for the keys a case does not write: a key the case
# writes is the case's, always.
#   rule 1  2-D, closed and full                                      fitted, hole fill on, flush, relax on
#   rule 2  3-D, closed and full, half-spaces only (or curved only)   fitted, hole fill on, flush, relax on
#   rule 3  3-D, closed and full, curved (cylinder / sphere) and      lattice, -, standoff, off
#           half-spaces together
#   rule 4  not closed inside the extent (a free surface, an open     lattice, -, standoff, off (as before round 9)
#           region)
#   rule 5  closed and full, a corner / an edge with a fluid angle    lattice, -, standoff, off; the reason printed
#           below ACUTE_ANGLE_DEGREES (phase 2 round 2; checked before  (claude/general_geometry_phase2_report.md 第二轮)
#           rules 1-3; fluid_corner_angles)
#   rule 6  3-D, closed and full, of the class other (geometry_class: layered (round corners, poisson seeding, relaxed
#           non-right edges or curved-flat edges, none acute;             per layer: the 3-D defaults), flush, relax on
#           phase 2 round 4; checked before rules 2-3)                    (claude/general_geometry_phase2_report.md 第四轮)
#           A 3-D box (half-spaces at right angles) and a 3-D region without edges (a sphere) keep rule 2; rule 3 is
#           left for curved and flat primitives that do not meet on the boundary.
#   rule 7  2-D, closed and full, of the class other (non-right corners  layered (round corners, structured: the 2-D
#           or curved-flat corners, none acute; phase 2 round 5;       default), flush, relax on
#           checked before rule 1)                                     (claude/general_geometry_phase2_report.md 第五轮)
#           A 2-D box and a 2-D region without corners (a circle, an annulus) keep rule 1 (structured gives the same
#           rings as fitted on them).
# A case that writes wall_layout layered (or layer_corner) on such a corner runs as written, with a WARNING.
# "Closed and full": no lattice point of the fill closer than h to a face of its extent has sigma > 0 - the test
# fluid_fill flush refuses a case by (fluid_fill_factor). Rule 3 is conservative: a curved and a flat primitive together
# choose the lattice without asking whether they meet within the wall band (the fitted rings and rows do not line up
# along such an edge; round 8 lost a particle there, 3-D Taylor-Couette, R8.7).
# A written key pulls what depends on it: hole_fill / tie_tolerance -> wall_layout fitted, the DIAGNOSTIC wall_lattice
# -> lattice; fluid_relax on -> fluid_fill flush, the DIAGNOSTIC fluid_threshold -> standoff. The rule's flush and relax
# come with its fitted walls only (rounds 7-8 validated them there): a closed 2-D case that writes wall_layout lattice
# gets standoff and off.
DEFAULT_RULES = {
    1: ("2-D, closed and full",
        {"wall_layout": "fitted", "hole_fill": True, "fluid_fill": "flush", "fluid_relax": "on"}),
    2: ("3-D, closed and full, half-spaces only",
        {"wall_layout": "fitted", "hole_fill": True, "fluid_fill": "flush", "fluid_relax": "on"}),
    3: ("3-D, closed and full, curved primitives and half-spaces together",
        {"wall_layout": "lattice", "hole_fill": True, "fluid_fill": "standoff", "fluid_relax": "off"}),
    4: ("not closed inside the lattice fill's extent (a free surface or an open region)",
        {"wall_layout": "lattice", "hole_fill": True, "fluid_fill": "standoff", "fluid_relax": "off"}),
    # phase 2, round 2 (claude/general_geometry_phase2_report.md 第二轮): acute corners are outside the supported range
    5: ("closed and full, with a corner or an edge whose fluid angle is below 85 degrees",
        {"wall_layout": "lattice", "hole_fill": True, "fluid_fill": "standoff", "fluid_relax": "off"}),
    # phase 2, round 4 (第四轮, section 5): 3-D of the class "other" (non-right edges or curved-flat edges, none acute;
    # judged before rules 2-3) -> the layered walls, round corners, with the 3-D defaults poisson + per_layer
    6: ("3-D, closed and full, of the class other (non-right edges or curved-flat edges, none acute)",
        {"wall_layout": "layered", "hole_fill": True, "fluid_fill": "flush", "fluid_relax": "on"}),
    # phase 2, round 5 (第五轮, 2.1): 2-D of the class "other" (judged before rule 1) -> the layered walls, round
    # corners, with the 2-D default structured
    7: ("2-D, closed and full, of the class other (non-right corners or curved-flat corners, none acute)",
        {"wall_layout": "layered", "hole_fill": True, "fluid_fill": "flush", "fluid_relax": "on"}),
}
DEFAULT_RULE_3_REASON = ("the fitted layout is not verified on the edges where a curved surface meets a plane (round 8 "
                         "lost a particle there: 3-D Taylor-Couette, claude/general_geometry_report.md R8.7)")
ACUTE_ANGLE_DEGREES = 85.0
DEFAULT_RULE_5_REASON = ("at a corner sharper than 90 degrees the mirror points leave the fluid and fall back to the "
                         "nearest point; the fitted and the layered walls are worse there than the lattice walls "
                         "(the triangle's hydrostatics, claude/general_geometry_phase2_report.md 第一轮)")


@dataclass(frozen=True)
class CornerAngles:
    """fluid_corner_angles: the smallest fluid angle where two primitives' surfaces meet on the boundary of Omega."""
    minimum: Optional[float]              # degrees; None: no two surfaces meet on the boundary (inside the extent)
    pair: Optional[tuple]                 # the two primitive ids
    names: Optional[tuple]                # their names
    location: Optional[tuple]             # the point of the smallest angle
    per_pair: dict                        # (a, b) -> the smallest angle, degrees

    @property
    def acute(self) -> bool:
        return self.minimum is not None and self.minimum < ACUTE_ANGLE_DEGREES

    def text(self) -> str:
        if self.minimum is None:
            return "no corner or edge"
        return (f"the smallest fluid angle {self.minimum:.1f} degrees, primitives {self.pair[0]} and {self.pair[1]}"
                + (f" ({self.names[0]}, {self.names[1]})" if all(self.names) else "")
                + f" at {_short(self.location[:3])}")


def fluid_corner_angles(geometry: WallGeometry, lower, upper, samples_per_axis: int = 14) -> CornerAngles:
    """Phase 2, round 2 (第二轮, 2.2): for every pair of primitives, the points where their surfaces meet on the boundary
    of Omega (in the closure of Omega and inside [lower, upper]) and there the fluid angle
        theta = pi - arccos(n_a . n_b),
    n_a, n_b the unit normals into the fluid. 2-D: the intersection points of the two curves; 3-D: the nearest points of
    the intersection curve to a grid of samples_per_axis^3 points over the box (a plane pair gives one straight edge, a
    curved one many points along it), the smallest angle of each pair."""
    import itertools as _itertools
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    scale = length_scale(geometry, lower, upper)
    tolerance = 1e-7 * scale
    if dimension == 2:
        samples = np.zeros((1, 3))
    else:
        axes = [np.linspace(lower[axis], upper[axis], samples_per_axis) for axis in range(3)]
        samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    per_pair, best = {}, (None, None, None)
    for first, second in _itertools.combinations(range(len(geometry.primitives)), 2):
        a, b = geometry.primitives[first], geometry.primitives[second]
        candidates = _pair_candidates(a, b, samples, dimension).reshape(-1, 3)
        candidates = candidates[np.isfinite(candidates).all(axis=1)]
        if candidates.shape[0] == 0:
            continue
        inside_box = ((candidates[:, :dimension] >= lower[:dimension] - tolerance)
                      & (candidates[:, :dimension] <= upper[:dimension] + tolerance)).all(axis=1)
        candidates = candidates[inside_box]
        if candidates.shape[0] == 0:
            continue
        on_boundary = ((membership(geometry, candidates).min(axis=1) >= -tolerance)
                       & (np.abs(primitive_signed_distance(a, candidates)) <= tolerance)
                       & (np.abs(primitive_signed_distance(b, candidates)) <= tolerance))
        candidates = candidates[on_boundary]
        if candidates.shape[0] == 0:
            continue
        normal_a = primitive_gradient(a, candidates)
        normal_b = primitive_gradient(b, candidates)
        cosine = np.clip((normal_a * normal_b).sum(axis=1), -1.0, 1.0)
        theta = np.degrees(math.pi - np.arccos(cosine))
        index = int(np.argmin(theta))
        per_pair[(first, second)] = float(theta[index])
        if best[0] is None or theta[index] < best[0]:
            best = (float(theta[index]), (first, second), tuple(float(value) for value in candidates[index]))
    if best[0] is None:
        return CornerAngles(minimum=None, pair=None, names=None, location=None, per_pair=per_pair)
    return CornerAngles(minimum=best[0], pair=best[1], names=(geometry.primitives[best[1][0]].name,
                                                            geometry.primitives[best[1][1]].name),
                        location=best[2], per_pair=per_pair)


@dataclass(frozen=True)
class FillDefaults:
    """What resolve_lattice_fill_defaults decided."""
    rule: Optional[int]                   # 1-4; None: the case writes (or implies) every key, the rule not consulted
    rule_description: str
    values: dict                          # DEFAULT_RULE_KEYS -> the value used
    sources: dict                         # DEFAULT_RULE_KEYS -> "case" | "rule N" | "implied by <key>" | ...
    closed: Optional[bool]                # the closedness test (None: not run)
    margin: Optional[float]               # the smallest distance of a sigma > 0 lattice point to a face of the extent
                                          # among those closer than h (inf: none)
    angles: Optional["CornerAngles"] = None   # phase 2 round 2: the corner check (None: not run)
    geometry_class: Optional[str] = None      # phase 2 round 3: geometry_class() of a closed region (None: not run)
    layered: Optional[dict] = None            # phase 2 round 4: the layered keys used (layer_corner, layer_seeding, ...)

    @property
    def warning(self) -> Optional[str]:
        """Phase 2 round 2 (2.2): layered walls the case asks for, on an acute corner."""
        if self.values.get("wall_layout") == "layered" and self.angles is not None and self.angles.acute:
            return (f"WARNING: wall_layout layered at an acute corner ({self.angles.text()} < "
                    f"{ACUTE_ANGLE_DEGREES:g}): outside the supported range; {DEFAULT_RULE_5_REASON}")
        return None

    def text(self) -> str:
        def word(key: str) -> str:
            value = self.values[key]
            return ("on" if value else "off") if isinstance(value, bool) else str(value)
        keys = [key for key in DEFAULT_RULE_KEYS if key != "hole_fill" or self.values["wall_layout"] == "fitted"]
        settings = ", ".join(f"{key} {word(key)} ({self.sources[key]})" for key in keys)
        if self.rule is None:
            return f"lattice_fill: {settings}; the default rule not needed (every key written in the case)"
        label = {5: "; rule 5: phase 2 round 2", 6: "; rule 6: phase 2 round 4",
                 7: "; rule 7: phase 2 round 5"}.get(self.rule, "")
        line = (f"lattice_fill defaults (round 9{label}): "
                + (f"geometry class: {GEOMETRY_CLASSES[self.geometry_class]}; " if self.geometry_class else "")
                + f"rule {self.rule}, {self.rule_description} -> {settings}")
        if self.rule in (6, 7) and self.values["wall_layout"] == "layered" and self.layered:
            line += "; layered: " + ", ".join(f"{key} {value}" for key, value in self.layered.items())
        if self.rule == 3 and any(self.sources[key] == "rule 3" for key in ("wall_layout",)):
            line += f"; the lattice because {DEFAULT_RULE_3_REASON}"
        if self.rule == 4:
            line += (f" (the fluid comes within {self.margin:.6g} of the extent; the settings as before round 9)"
                     if self.margin is not None and math.isfinite(self.margin) else " (the settings as before round 9)")
        if self.rule == 5:
            line += f"; {self.angles.text()}; the lattice because {DEFAULT_RULE_5_REASON}"
        return line


# phase 2, round 3 (claude/general_geometry_phase2_report.md 第三轮, section 5): the class of a closed, full region,
# printed with the rule. The rules' values did not change in round 3 (the report's P3.6): the class only named what
# the rule decided on. Phase 2, round 4 (第四轮): rule 6 gives the 3-D class "other" the layered walls.
#   box      half-spaces only and every two faces that meet on the boundary at a right angle
#   smooth   no two primitives meet on the boundary (rings, circles, spheres)
#   other    the rest without an acute corner (non-right corners, curved-flat edges, a cylinder in a box)
#   acute    a fluid angle below ACUTE_ANGLE_DEGREES (rule 5)
GEOMETRY_CLASSES = {"box": "box (half-spaces only, every two meeting faces at a right angle)",
                    "smooth": "no corners or edges (no two primitives meet on the boundary)",
                    "other": "other (non-right corners or curved-flat edges, none acute)",
                    "acute": "acute (a fluid angle below 85 degrees)"}
RIGHT_ANGLE_TOLERANCE = 1.0e-4         # degrees


def geometry_class(geometry: WallGeometry, angles: "CornerAngles") -> str:
    """box | smooth | other | acute (see GEOMETRY_CLASSES), from fluid_corner_angles."""
    if angles.acute:
        return "acute"
    if angles.minimum is None:
        return "smooth"
    if (all(primitive.kind == PRIMITIVE_HALF_SPACE for primitive in geometry.primitives)
            and all(abs(value - 90.0) <= RIGHT_ANGLE_TOLERANCE for value in angles.per_pair.values())):
        return "box"
    return "other"


def fill_region_closed(geometry: WallGeometry, spacing: float, support: float, lower, upper) -> tuple:
    """(closed, margin): is the fluid region closed inside the lattice fill's extent? Open when a lattice point closer
    than h to a face of [lower, upper] has sigma > GEOMETRY_TOLERANCE L (fluid_fill flush's refusal, fluid_fill_factor);
    margin = the smallest such distance (inf when closed). Only the points in that band get a signed distance."""
    fill = geometry.lattice_fill
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    points = lattice_points(spacing, fill.origin, rotation_matrix(fill.rotation_degrees, fill.rotation_axis), lower,
                            upper, dimension)
    margin = np.minimum((points[:, :dimension] - lower[:dimension]).min(axis=1),
                        (upper[:dimension] - points[:, :dimension]).min(axis=1))
    band = margin < float(support)
    scale = length_scale(geometry, lower, upper)
    sigma = signed_distance(geometry, points[band], reach=support, scale=scale)
    reaching = sigma > GEOMETRY_TOLERANCE * scale
    if not reaching.any():
        return True, float("inf")
    return False, float(margin[band][reaching].min())


def resolve_lattice_fill_defaults(geometry: WallGeometry, spacing: float, support: float) -> tuple:
    """(geometry with every key of DEFAULT_RULE_KEYS decided, FillDefaults): the default rule (see the comment above
    DEFAULT_RULES) for the keys the case does not write."""
    if geometry.mesh_region:
        # phase 2, round 6: a mesh's region is always layered (round corners), flush and relaxed
        from experiment.v7.utils.wall_mesh_v7 import resolve_mesh_fill_defaults
        return resolve_mesh_fill_defaults(geometry, spacing, support)
    fill = geometry.lattice_fill
    written = fill.written
    values, sources = {}, {}
    for key in DEFAULT_RULE_KEYS:
        if key in written:
            values[key], sources[key] = getattr(fill, key), "case"
    if "wall_layout" not in written:
        pulling = [key for key in ("hole_fill", "tie_tolerance") if key in written]
        layered_keys = [key for key in ("layer_corner", "layer_count_correction", "layer_seeding", "layer_relaxation")
                        if key in written]
        if layered_keys:
            values["wall_layout"], sources["wall_layout"] = "layered", f"implied by {layered_keys[0]}"
        elif pulling:
            values["wall_layout"], sources["wall_layout"] = "fitted", f"implied by {pulling[0]}"
        elif "wall_lattice" in written:
            values["wall_layout"], sources["wall_layout"] = "lattice", "implied by the DIAGNOSTIC wall_lattice"
    if "fluid_fill" not in written:
        if "fluid_relax" in written and fill.fluid_relax == "on":
            values["fluid_fill"], sources["fluid_fill"] = "flush", "implied by fluid_relax on"
        elif "fluid_threshold" in written:
            values["fluid_fill"], sources["fluid_fill"] = "standoff", "implied by the DIAGNOSTIC fluid_threshold"
    rule, description, closed, margin, angles, kind = None, "", None, None, None, None
    if any(key not in values for key in ("wall_layout", "fluid_fill", "fluid_relax")):
        closed, margin = fill_region_closed(geometry, spacing, support, fill.extent_lower, fill.extent_upper)
        curved = any(primitive.kind != PRIMITIVE_HALF_SPACE for primitive in geometry.primitives)
        flat = any(primitive.kind == PRIMITIVE_HALF_SPACE for primitive in geometry.primitives)
        if closed:
            angles = fluid_corner_angles(geometry, fill.extent_lower, fill.extent_upper)
            kind = geometry_class(geometry, angles)
        if not closed:
            rule = 4
        elif angles.acute:
            rule = 5
        elif geometry.dimension == 2 and kind == "other":
            rule = 7
        elif geometry.dimension == 2:
            rule = 1
        elif kind == "other":
            rule = 6
        elif curved and flat:
            rule = 3
        else:
            rule = 2
        description, rule_set = DEFAULT_RULES[rule]
        if rule == 2 and not flat:
            description = "3-D, closed and full, curved primitives only (as half-spaces only)"
        label = f"rule {rule}"
        if "wall_layout" not in values:
            values["wall_layout"], sources["wall_layout"] = rule_set["wall_layout"], label
        # phase 2: layered walls count as the rule's own when the rule gives fitted (both follow the surfaces)
        with_rule_walls = (values["wall_layout"] == rule_set["wall_layout"]
                           or {values["wall_layout"], rule_set["wall_layout"]} <= {"fitted", "layered"})
        if "fluid_fill" not in values:
            if with_rule_walls:
                values["fluid_fill"], sources["fluid_fill"] = rule_set["fluid_fill"], label
            else:
                values["fluid_fill"], sources["fluid_fill"] = "standoff", f"{label}, with wall_layout {values['wall_layout']}"
        if "fluid_relax" not in values:
            if with_rule_walls and values["fluid_fill"] == rule_set["fluid_fill"]:
                values["fluid_relax"], sources["fluid_relax"] = rule_set["fluid_relax"], label
            else:
                values["fluid_relax"], sources["fluid_relax"] = "off", f"{label}, with fluid_fill {values['fluid_fill']}"
    if "hole_fill" not in values:
        # the same under every rule (it is read with fitted walls only)
        values["hole_fill"], sources["hole_fill"] = True, (f"rule {rule}" if rule is not None else "default")
    if values["wall_layout"] == "layered" and angles is None:
        # phase 2 round 2 (2.2): a case that writes layered is warned at an acute corner (it runs as written)
        angles = fluid_corner_angles(geometry, fill.extent_lower, fill.extent_upper)
    resolved = dataclasses.replace(fill, **values)
    if "wall_volume" not in written:
        # phase 2 round 7: the unwritten wall_volume follows the walls decided above
        resolved = dataclasses.replace(resolved, wall_volume=default_wall_volume(
            geometry.dimension, resolved.wall_layout, resolved.layer_seeding))
    check_lattice_fill_combination(resolved, decided=DEFAULT_RULE_KEYS)
    layered = None
    if values["wall_layout"] == "layered":
        layered = {key: (getattr(resolved, key) + ("" if key in written else " (default)"))
                   for key in ("layer_corner", "layer_seeding", "layer_relaxation")}
    return (dataclasses.replace(geometry, lattice_fill=resolved),
            FillDefaults(rule=rule, rule_description=description, values=values, sources=sources, closed=closed,
                         margin=margin, angles=angles, geometry_class=kind, layered=layered))


def lattice_wall_reminder(geometry: WallGeometry, defaults: "FillDefaults") -> Optional[str]:
    """Phase 2 round 6, 2.1 (claude/general_geometry_phase2_report.md 第六轮): a reminder printed at the start of a
    3-D case whose walls are the lattice's (the default rule's rules 3-5, or written). A plane that contains exactly
    one axis of the fill lattice (its normal perpendicular to one lattice axis and to no other) is cut into a staircase
    that is the same all along that axis; the regular hexagonal prism's four such faces let particles through
    (hydrostatic, t ~ 0.7), while the same prism with the lattice turned so that no face contains a lattice axis, and
    the turned cube, keep every particle. Nothing is changed here: the line says so and names the faces."""
    if geometry.dimension != 3 or defaults.values.get("wall_layout") != "lattice" or geometry.lattice_fill is None:
        return None
    fill = geometry.lattice_fill
    rotation = rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
    faces = []
    for index, primitive in enumerate(geometry.primitives):
        if primitive.kind != PRIMITIVE_HALF_SPACE:
            continue
        components = np.abs(rotation.T @ np.asarray(primitive.direction, dtype=np.float64))
        if int((components < 1e-9).sum()) == 1:
            faces.append(primitive.name or str(index))
    line = ("REMINDER (phase 2 round 6): 3-D lattice walls are not safe on a plane that contains exactly one axis of "
            "the fill lattice (an extruded staircase: particles pass it, a regular hexagonal prism blew up at t ~ 0.7); "
            "turn the lattice (lattice_fill.rotation_degrees / rotation_axis) so that no face contains a lattice axis")
    if faces:
        return line + f". THIS CASE HAS SUCH FACES: {', '.join(faces)}"
    return line + " (none of this case's planes does)"


# ------------------------------------------------------------------------------------------------ the check
@dataclass
class GeometryCheck:
    rows: list = field(default_factory=list)          # (item, value, requirement, verdict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    fallback_positions: Optional[np.ndarray] = None
    primitive_count_histogram: dict = field(default_factory=dict)
    gap_pairs: list = field(default_factory=list)      # (a, b, gap, gap / h)
    bumps: list = field(default_factory=list)          # (k, R, R / h)

    def text(self) -> str:
        lines = ["wall geometry check:", "  item | value | requirement | verdict"]
        lines += [f"  {item} | {value} | {requirement} | {verdict}" for item, value, requirement, verdict in self.rows]
        lines += [f"  WARNING: {warning}" for warning in self.warnings]
        lines += [f"  ERROR: {error}" for error in self.errors]
        return "\n".join(lines)


def geometry_check(geometry: WallGeometry, support: float, fluid_positions: np.ndarray, mirror: MirrorResult,
                   wall_positions: np.ndarray, wall_primitive_counts: np.ndarray,
                   junction: Optional[np.ndarray] = None, junction_detail: Optional[dict] = None) -> GeometryCheck:
    """The loader's table: (1) R / h of every cylinder or sphere with the fluid outside (R >= h required, R < 3 h
    warns of a loss of accuracy); (2) the smallest distance between two surfaces facing each other across the fluid
    (two primitives whose surfaces do not meet on the boundary of Omega), over h (>= 1 required): min over the fluid
    particles of sigma_a + sigma_b (exact on the segment of the shortest distance; the lattice gives it to about dx);
    (3) the walls with the nearest-point fallback and where they are; (4) the distribution of the number of primitives
    a wall lies outside of; (5) junction (optional): the walls whose nearest point lies where surfaces of different
    bodies meet; junction_detail (round 2, section 4): how their body was decided ({"at_rest", "slowest",
    "undecided"} counts, "rule"); undecided walls (no body at rest and two equally slow ones) are an error. (1), (2)
    and (5)'s undecided walls are errors unless allow_unresolved."""
    check = GeometryCheck()
    for index, primitive in enumerate(geometry.primitives):
        if primitive.kind != PRIMITIVE_HALF_SPACE and primitive.fluid_outside:
            ratio = primitive.radius / support
            verdict = "ok" if ratio >= 3.0 else ("warning: accuracy drops (R < 3 h)" if ratio >= 1.0 else "FAIL")
            check.rows.append((f"R / h of solid {primitive.name or index} ({primitive.kind_name})", f"{ratio:.3f}",
                               ">= 1 (warn < 3)", verdict))
            check.bumps.append((index, primitive.radius, ratio))
            if ratio < 1.0:
                check.errors.append(f"primitive {index}: a solid {primitive.kind_name} of radius {primitive.radius:g} "
                                    f"< h = {support:g}")
            elif ratio < 3.0:
                check.warnings.append(f"primitive {index}: radius {primitive.radius:g} < 3 h: accuracy drops")
    sigma = membership(geometry, fluid_positions) if fluid_positions.size else np.zeros((0, len(geometry.primitives)))
    smallest = None
    for first, second in itertools.combinations(range(len(geometry.primitives)), 2):
        if (first, second) in mirror.adjacent_pairs:
            continue
        both = sigma[:, first] + sigma[:, second]
        if both.size == 0:
            continue
        gap = float(both.min())
        check.gap_pairs.append((first, second, gap, gap / support))
        if smallest is None or gap < smallest[2]:
            smallest = (first, second, gap)
    if smallest is None:
        check.rows.append(("smallest gap between facing surfaces / h", "none (every pair of surfaces meets)", ">= 1",
                           "ok"))
    else:
        first, second, gap = smallest
        verdict = "ok" if gap >= support else "FAIL"
        check.rows.append((f"smallest gap between facing surfaces / h (primitives {first}, {second})",
                           f"{gap / support:.3f} (gap {gap:.6g})", ">= 1", verdict))
        if gap < support:
            check.errors.append(f"primitives {first} and {second}: the fluid between them is {gap:.6g} < h = "
                                f"{support:g} wide")
    fallback_count = int(mirror.fallback.sum())
    check.fallback_positions = wall_positions[mirror.fallback]
    where = ""
    if fallback_count:
        where = "; at " + ", ".join(_short(position[:geometry.dimension]) for position in check.fallback_positions[:4])
        if fallback_count > 4:
            where += ", ..."
    check.rows.append(("walls with the nearest-point fallback", f"{fallback_count:,}{where}", "-", "info"))
    values, counts = np.unique(np.asarray(wall_primitive_counts, dtype=np.int64), return_counts=True)
    check.primitive_count_histogram = {int(value): int(number) for value, number in zip(values, counts)}
    check.rows.append(("walls by the number of primitives they lie outside of",
                       ", ".join(f"{value}: {number:,}" for value, number in check.primitive_count_histogram.items()),
                       f"<= {WALLS_PER_PARTICLE}", "ok" if max(check.primitive_count_histogram, default=0)
                       <= WALLS_PER_PARTICLE else "FAIL"))
    if junction is not None:
        detail = junction_detail or {}
        how = ""
        if detail:
            how = (f" (body at rest {detail.get('at_rest', 0):,}, slowest body {detail.get('slowest', 0):,}, "
                   f"undecided {detail.get('undecided', 0):,}; v_w: {detail.get('rule', 'stationary')})")
        undecided = int(detail.get("undecided", 0))
        check.rows.append(("walls where surfaces of different bodies meet", f"{int(np.count_nonzero(junction)):,}{how}",
                           "no undecided", "ok" if undecided == 0 else "FAIL"))
        if undecided:
            check.errors.append(f"{undecided:,} junction wall(s): no body at rest and two equally slow bodies at x_j "
                                "(round 2, section 4: the body cannot be decided)")
    return check


# ------------------------------------------------------------------------------------------------ the GPU tables
def primitive_word(primitive: Primitive) -> int:
    return (int(primitive.kind) | (PRIMITIVE_OUTSIDE_BIT if primitive.fluid_outside else 0)
            | (int(primitive.body) << PRIMITIVE_BODY_SHIFT))


def primitive_table(geometry: WallGeometry, copies: Optional[list] = None) -> np.ndarray:
    """(P, 8) float32: [direction xyz, word bits as float, point xyz, radius] per primitive; then one row per entry
    (primitive index, body) of copies: the primitive with another body in its word (the wall store's junction copies,
    wall_store_v7.build_general_wall_source)."""
    entries = [(index, primitive.body) for index, primitive in enumerate(geometry.primitives)] + list(copies or [])
    rows = np.zeros((len(entries), 8), dtype=np.float32)
    for row, (index, body) in enumerate(entries):
        primitive = geometry.primitives[index]
        word = (primitive_word(primitive) & ~(127 << PRIMITIVE_BODY_SHIFT)) | (int(body) << PRIMITIVE_BODY_SHIFT)
        rows[row, 0:3] = primitive.direction
        rows[row, 3] = np.array([word], dtype=np.uint32).view(np.float32)[0]
        rows[row, 4:7] = primitive.point
        rows[row, 7] = primitive.radius
    return rows


def given_micro_rotation_table(geometry: WallGeometry) -> Optional[np.ndarray]:
    """micropolar, micro_rotation given as numbers: (B, 4) float32, a row (w_x, w_y, w_z, 1) for such a body and 0
    for the others; None when no body has one (the body table then is all the MICROPOLAR builds read). The
    simulator of a micropolar case appends the rows to the body table's buffer, after its 5 B rows
    (micropolar.glsl, MICROPOLAR_GIVEN_ROTATION_BODIES)."""
    if not any(body.given_micro_rotation is not None for body in geometry.bodies):
        return None
    rows = np.zeros((len(geometry.bodies), 4), dtype=np.float32)
    for index, body in enumerate(geometry.bodies):
        if body.given_micro_rotation is not None:
            rows[index, 0:3] = body.given_micro_rotation
            rows[index, 3] = 1.0
    return rows


def body_table(geometry: WallGeometry) -> np.ndarray:
    """(B, 20) float32 in the wall store's layout: V, omega, c, A = 0, alpha = 0 (each xyz, 0). A body with a velocity
    profile (round 4) holds it in two w that are 0 otherwise (and that spec const 140's test does not look at):
    [3] = 1 / (L |V|) > 0, [11] = -(p0 . t) / L, so that s = (x . V) [3] + [11] (wall_boundary.glsl,
    wall_crossing_profiled_body_velocity, spec const 153)."""
    rows = np.zeros((len(geometry.bodies), 20), dtype=np.float32)
    for index, body in enumerate(geometry.bodies):
        rows[index, 0:3] = body.velocity
        rows[index, 4:7] = body.angular_velocity
        # micropolar: 1 = the body's micro-rotation follows its angular velocity (micropolar.glsl,
        # wall_crossing_body_micro_rotation; a w that is 0 otherwise and that only the MICROPOLAR builds read)
        rows[index, 7] = 1.0 if body.micro_rotation == "follow" else 0.0
        rows[index, 8:11] = body.centre
        if body.profiled:
            velocity = np.asarray(body.velocity, dtype=np.float64)
            speed = float(np.linalg.norm(velocity))
            rows[index, 3] = 1.0 / (body.profile_length * speed)
            rows[index, 11] = -float(np.asarray(body.profile_start) @ (velocity / speed)) / body.profile_length
    return rows


def profiled_bodies(geometry: WallGeometry) -> bool:
    """Round 4: any body with a velocity profile (spec const 153 = 1)."""
    return any(body.profiled for body in geometry.bodies)


def body_velocity(geometry: WallGeometry, body_ids: np.ndarray, points: np.ndarray) -> np.ndarray:
    """v_w = V_b f_b(x) + omega_b x (x - c_b) (N, 3), float64 (f_b = 1 without a velocity profile; round 4)."""
    points = np.asarray(points, dtype=np.float64)
    out = np.zeros_like(points)
    for index, body in enumerate(geometry.bodies):
        rows = np.asarray(body_ids) == index
        if rows.any():
            arm = points[rows] - np.asarray(body.centre)
            out[rows] = (body.profile_factor(points[rows])[:, None] * np.asarray(body.velocity)
                         + np.cross(np.asarray(body.angular_velocity), arm))
    return out


# ------------------------------------------------------------------------------------------------ the pair (numpy)
def crossing_parameters(geometry: WallGeometry, fluid_positions: np.ndarray, wall_positions: np.ndarray,
                        primitive_lists: list, distance_floor: float) -> dict:
    """The shader's general pair geometry (wall_crossing_general_pair_geometry, round 2 of the report, section 2) in
    float64, pair by pair: for every primitive k of the wall j (the ones j lies outside of), phi_k and d_k
    (primitive_distances), the selection parameter s_k = phi^_k / (phi^_k + max(d_k, 0)), phi^_k = max(phi_k, floor);
    k* = the smallest s_k (the first on a tie), s* = its s_k; x_c = r_i + min(s*, 1) (r_j - r_i), the normal into the
    fluid at x_c, depth ratio = max(d_k*, 0) / max(phi_k*, floor). Also "exact": min_k of the exact crossing
    parameter (_segment_exit; the unit test's s*). Returns a dict of arrays."""
    fluid_positions = np.asarray(fluid_positions, dtype=np.float64)
    wall_positions = np.asarray(wall_positions, dtype=np.float64)
    count = fluid_positions.shape[0]
    segment = wall_positions - fluid_positions
    best = np.full(count, 2.0)
    exact = np.full(count, 2.0)
    crossed_phi = np.zeros(count)
    crossed_depth = np.zeros(count)
    chosen = np.full(count, -1, dtype=np.int64)
    for slot in range(WALLS_PER_PARTICLE):
        ids = np.array([items[slot] if slot < len(items) else -1 for items in primitive_lists], dtype=np.int64)
        for index, primitive in enumerate(geometry.primitives):
            rows = ids == index
            if not rows.any():
                continue
            phi, depth = primitive_distances(primitive, fluid_positions[rows], segment[rows])
            depth = np.maximum(depth, 0.0)
            clamped = np.maximum(phi, float(distance_floor))
            selection = clamped / (clamped + depth)
            better = selection < best[rows]
            target = np.flatnonzero(rows)[better]
            best[target] = selection[better]
            crossed_phi[target] = phi[better]
            crossed_depth[target] = depth[better]
            chosen[target] = index
            exact[rows] = np.minimum(exact[rows], _segment_exit(primitive, fluid_positions[rows], segment[rows]))
    crossing = fluid_positions + np.minimum(best, 1.0)[:, None] * segment
    normal = np.zeros_like(crossing)
    for index, primitive in enumerate(geometry.primitives):
        rows = chosen == index
        if rows.any():
            normal[rows] = surface_normal(primitive, crossing[rows])
    return {"s": best, "exact": exact, "primitive": chosen, "crossing_point": crossing, "normal": normal,
            "phi": crossed_phi, "depth": crossed_depth,
            "depth_ratio": crossed_depth / np.maximum(crossed_phi, float(distance_floor))}


def primitive_distances(primitive: Primitive, starts: np.ndarray, segments: np.ndarray) -> tuple:
    """phi_k and d_k of one primitive for the segments r_i -> r_j (wall_crossing_primitive_distances, round 2 section
    2): half-space phi = n . (r_i - p), d = n . (p - r_j); cylinder / sphere with r_i on the fluid side and a crossing
    in [0, 1]: phi = s_k L_n, d = (1 - s_k) L_n, L_n = |segment . n(x_k)|; otherwise phi = sigma_k(r_i),
    d = -sigma_k(r_j). float64."""
    starts = np.asarray(starts, dtype=np.float64)
    segments = np.asarray(segments, dtype=np.float64)
    point, direction, radius = _arrays(primitive)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        return (starts - point) @ direction, (point - (starts + segments)) @ direction
    relative = starts - point
    along = segments
    if primitive.kind == PRIMITIVE_CYLINDER:
        relative = relative - np.outer(relative @ direction, direction)
        along = along - np.outer(along @ direction, direction)
    a = (along * along).sum(axis=1)
    b = (relative * along).sum(axis=1)
    c = (relative * relative).sum(axis=1) - radius * radius
    discriminant = b * b - a * c
    root = np.sqrt(np.maximum(discriminant, 0.0))
    crossing = np.full(starts.shape[0], 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if not primitive.fluid_outside:
            inside = c < 0.0
            value = np.where(b >= 0.0, -c / (b + root), (root - b) / a)
            crossing = np.where(inside, value, 2.0)
        else:
            entering = (c > 0.0) & (b < 0.0) & (discriminant >= 0.0)
            crossing = np.where(entering, c / (root - b), 2.0)
    crossing = np.where(np.isfinite(crossing), crossing, 2.0)
    radial = relative + crossing[:, None] * along
    radial_length = np.sqrt(np.maximum((radial * radial).sum(axis=1), 1e-300))
    normal_length = np.abs((along * radial).sum(axis=1)) / radial_length
    side = 1.0 if primitive.fluid_outside else -1.0
    sigma_start = side * (np.linalg.norm(relative, axis=1) - radius)
    sigma_end = side * (np.linalg.norm(relative + along, axis=1) - radius)
    on_segment = crossing <= 1.0
    phi = np.where(on_segment, crossing * normal_length, sigma_start)
    depth = np.where(on_segment, (1.0 - crossing) * normal_length, -sigma_end)
    return phi, depth


def _segment_exit(primitive: Primitive, starts: np.ndarray, segments: np.ndarray) -> np.ndarray:
    point, direction, radius = _arrays(primitive)
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        inward = np.maximum((starts - point) @ direction, 0.0)
        depth = (point - (starts + segments)) @ direction
        return inward / (inward + depth)
    relative = starts - point
    along = segments
    if primitive.kind == PRIMITIVE_CYLINDER:
        relative = relative - np.outer(relative @ direction, direction)
        along = along - np.outer(along @ direction, direction)
    a = (along * along).sum(axis=1)
    b = (relative * along).sum(axis=1)
    c = (relative * relative).sum(axis=1) - radius * radius
    root = np.sqrt(np.maximum(b * b - a * c, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        if not primitive.fluid_outside:
            s = np.where(b >= 0.0, -c / (b + root), (root - b) / a)
            s = np.where(c >= 0.0, 0.0, s)
        else:
            s = np.where(b < 0.0, c / (root - b), 1.0)
            s = np.where(c <= 0.0, 0.0, s)
    return np.clip(s, 0.0, 1.0)


def bisection_exit(primitive: Primitive, start: np.ndarray, segment: np.ndarray, iterations: int = 80) -> np.ndarray:
    """The reference of _segment_exit for the unit tests: bisection on sigma_k along the segment (the first sign
    change from the fluid side to the other), float64."""
    count = start.shape[0]
    low = np.zeros(count)
    high = np.ones(count)
    inside_start = primitive_signed_distance(primitive, start) > 0.0
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        inside = primitive_signed_distance(primitive, start + middle[:, None] * segment) > 0.0
        low = np.where(inside, middle, low)
        high = np.where(inside, high, middle)
    result = 0.5 * (low + high)
    return np.where(inside_start, result, 0.0)
