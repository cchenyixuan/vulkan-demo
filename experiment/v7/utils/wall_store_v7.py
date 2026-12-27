"""
wall_store_v7.py - the static wall store of wall_boundary crossing (plan C, branch v7-crossing-wall-store).

The wall particles of a crossing case do not live in the particle pool. The loader takes them out of the initial
state and keeps them here; every slab uploads the walls of its extended grid (own and ghost columns) once, into
buffers that nothing rewrites:

  wall records (32 B each, sorted by voxel of the slab's grid):
      position_volume  vec4   position, volume (the wall particle's m / rho as the particle pool had it:
                              float32(float32(rest_density x volume) / float32(rest_density)))
      mirror           vec3   r_j - r_j': the reflection of the wall particle in every plane it lies behind (fixed;
                              computed here in float32 with the shader's operations, mirror_displacements)
      identity         uint   bits 0-17: up to three plane ids of WALL_STORE_PLANE_ID_BITS (6) bits each, in
                              ascending order, WALL_STORE_PLANE_ID_NONE (63) in the unused fields (a face particle has
                              one plane, an edge particle two, a corner particle three: the planes it lies behind);
                              bits 18-24: row of the body table; bits 25-31: row of the wall material (rule) table
  wall voxel offsets (uint, voxel count + 2): the walls of voxel id v are records [offset[v], offset[v + 1])
  near-wall voxel flags (uint, voxel count + 1): 1 iff a wall particle lies closer than the support radius h
      (with a margin of h / 256 against rounding) to the voxel's cube; a fluid particle elsewhere has no wall
      neighbour. Computed from every wall of the case, not only the slab's.
  plane table (32 B per plane): inward unit normal n (xyz, 0), a point p of the plane (xyz, 0). The axis-aligned
      box gives 4 planes (2-D) or 6 (3-D) in the order x lower, x upper, y lower, y upper, z lower, z upper.
  body table (80 B per body): linear velocity V, angular velocity omega, rotation centre c, linear acceleration A,
      angular acceleration alpha (each xyz, 0). v_w(r) = V + omega x (r - c),
      a_w(r) = A + alpha x (r - c) + omega x (omega x (r - c)). Body 0 is the fixed wall; every other initial
      velocity of the wall materials (the lid of a cavity) is one more body moving with it.
  wall material table (64 B per row): the boundary rule of every field and operator (shaders/wall_boundary.glsl):
      [0] velocity in the continuity equation  (lambda_normal, lambda_tangential, 0, 0)
      [1] velocity in the viscous term         (lambda_normal, lambda_tangential, 0, 0)
      [2] pressure                             (lambda, gradient weight, body-force weight, prescribed value)
      [3] density                              (lambda, gradient weight, body-force weight, prescribed value)
    lambda = 1: prescribed value, lambda = 0: prescribed normal derivative. Row
    WALL_STORE_RULE_SETS.index(name): "default" (the scheme of the particle-pool version's defaults) and
    "continuity_normal" (the continuity equation takes the normal component of the velocity's prescribed value
    only, the tangential component v_j = v_i; the 2026-11-18 scheme's choice, kept for comparisons).

No Vulkan import: the loader, the partition and the tests use it without a device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

WALL_STORE_PLANE_ID_BITS = 6
WALL_STORE_PLANE_ID_NONE = (1 << WALL_STORE_PLANE_ID_BITS) - 1
WALL_STORE_BODY_ID_SHIFT = 18          # body id: 7 bits
WALL_STORE_MATERIAL_ID_SHIFT = 25      # wall material id: 7 bits
WALL_STORE_PLANES_PER_PARTICLE = 3
WALL_STORE_RECORD_BYTES = 32
WALL_STORE_PLANE_BYTES = 32
WALL_STORE_BODY_BYTES = 80
WALL_STORE_RULE_ROW_BYTES = 64
# the near-wall flag's margin against rounding (the particle-pool version's marker: 1 / 256 of a voxel)
WALL_STORE_NEAR_WALL_MARGIN = 1.0 / 256.0
# rows of the wall material table (case.yaml numerics.wall_crossing.rule_set)
WALL_STORE_RULE_SETS = ("default", "continuity_normal")
WALL_STORE_DEFAULT_RULE_SET = "default"


def rule_table() -> np.ndarray:
    """(len(WALL_STORE_RULE_SETS), 4, 4) float32: the wall material table, one row per rule set."""
    value, derivative = 1.0, 0.0
    default = np.array([
        [value, value, 0.0, 0.0],            # continuity velocity: prescribed value, normal and tangential
        [value, value, 0.0, 0.0],            # viscous velocity: prescribed value, normal and tangential
        [derivative, 1.0, 1.0, 0.0],         # pressure: prescribed normal derivative, G_p and rho_i (g - a_w)
        [derivative, 1.0, 1.0, 0.0],         # density: prescribed normal derivative, G and rho_i (g - a_w) / c^2
    ], dtype=np.float32)
    continuity_normal = default.copy()
    continuity_normal[0] = [value, derivative, 0.0, 0.0]     # tangential part of the continuity velocity: v_j = v_i
    return np.stack([default, continuity_normal])


@dataclass
class WallSource:
    """Every wall particle the crossing case keeps, in load order, and the three tables. Built by the loader
    (build_wall_source); every slab case shares it and takes its own layout (layout_for_grid)."""
    positions: np.ndarray            # (N, 3) float32
    volumes: np.ndarray              # (N,) float32
    plane_ids: np.ndarray            # (N,) uint32, packed
    body_ids: np.ndarray             # (N,) uint32
    wall_material_ids: np.ndarray    # (N,) uint32
    material_groups: np.ndarray      # (N,) uint32: the case's material group (output only)
    velocities: np.ndarray           # (N, 3) float32: v_w at the particle (output only)
    masses: np.ndarray               # (N,) float32 (output only)
    densities: np.ndarray            # (N,) float32: the rest density (output only)
    planes: np.ndarray               # (P, 8) float32
    bodies: np.ndarray               # (B, 20) float32
    rules: np.ndarray                # (R, 4, 4) float32
    loaded_count: int                # wall particles of the case files
    discarded_count: int             # of those, deeper than h behind the box (not kept)
    rule_set: str = WALL_STORE_DEFAULT_RULE_SET
    smoothing_length: float = 0.0
    dimension: int = 2
    # general geometry (build_general_wall_source; None for the box): the mirror displacement r_j - r_j' of every wall
    # (float32, from the geometry's nearest point x_j: r_j' = 2 x_j - r_j or the fallback x_j), the nearest points
    # (float64), the fallback flags and the loader's geometry check
    mirror: Optional[np.ndarray] = None
    nearest_points: Optional[np.ndarray] = None
    fallback: Optional[np.ndarray] = None
    geometry_check: Optional[object] = None
    # general geometry phase 2 round 6 (triangle meshes, utils/wall_mesh_v7.py): the signed-distance grid the pair
    # geometry is read from (SignedDistanceGrid) or None; with one, plane_ids holds every wall's layer k (bits 0-3)
    # and flag (bit 4) instead of primitive ids
    sdf: Optional[object] = None
    # micropolar (wall_geometry_v7.given_micro_rotation_table): (B, 4) float32 of the bodies whose micro-rotation is
    # given as numbers, or None; only the simulator of a micropolar case reads it
    given_micro_rotations: Optional[np.ndarray] = None

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])


@dataclass
class WallStoreLayout:
    """One slab grid's share of the wall store, ready for upload."""
    record_rows: np.ndarray          # (M,) indices into the WallSource, in the uploaded (voxel) order
    records: bytes                   # M x 32 B
    voxel_offsets: np.ndarray        # (voxel count + 2,) uint32
    near_wall_flags: np.ndarray      # (voxel count + 1,) uint32
    near_wall_voxel_count: int = 0
    statistics: dict = field(default_factory=dict)


def box_planes(box_lower, box_upper, dimension: int) -> np.ndarray:
    """(2 d, 8) float32: the planes of the axis-aligned box, x lower, x upper, y lower, y upper (z lower, z upper),
    each (inward normal xyz, 0, a point of the plane xyz, 0)."""
    rows = []
    for axis in range(int(dimension)):
        for side, corner in ((1.0, box_lower), (-1.0, box_upper)):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = side
            rows.append(normal + [0.0] + [float(component) for component in corner[:3]] + [0.0])
    return np.asarray(rows, dtype=np.float32)


def pack_plane_ids(plane_lists: list) -> np.ndarray:
    packed = np.empty(len(plane_lists), dtype=np.uint32)
    for row, ids in enumerate(plane_lists):
        value = 0
        for slot in range(WALL_STORE_PLANES_PER_PARTICLE):
            plane = ids[slot] if slot < len(ids) else WALL_STORE_PLANE_ID_NONE
            value |= int(plane) << (WALL_STORE_PLANE_ID_BITS * slot)
        packed[row] = value
    return packed


def unpack_plane_ids(packed: np.ndarray) -> np.ndarray:
    """(N, 3) int64, WALL_STORE_PLANE_ID_NONE for an unused field."""
    packed = np.asarray(packed, dtype=np.int64)
    mask = (1 << WALL_STORE_PLANE_ID_BITS) - 1
    return np.stack([(packed >> (WALL_STORE_PLANE_ID_BITS * slot)) & mask
                     for slot in range(WALL_STORE_PLANES_PER_PARTICLE)], axis=1)


def plane_depths(positions: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """(N, P) float64: the depth of every position behind every plane, n . (p - r) (> 0 behind it)."""
    positions = np.asarray(positions, dtype=np.float64)
    normals = planes[:, 0:3].astype(np.float64)
    points = planes[:, 4:7].astype(np.float64)
    return (points * normals).sum(axis=1)[None, :] - positions @ normals.T


def build_wall_source(positions: np.ndarray, velocities: np.ndarray, material_groups: np.ndarray, materials: list,
                      box_lower, box_upper, smoothing_length: float, dimension: int,
                      rule_set: str = WALL_STORE_DEFAULT_RULE_SET, keep_all_walls: bool = False) -> WallSource:
    """The wall store of a crossing case from its wall particles (the rows of positions / velocities /
    material_groups that belong to a boundary material). Keeps the walls closer than smoothing_length to the
    fluid box (a deeper one is never within the support of a fluid particle inside the box); the planes each kept
    wall lies behind; the bodies from the walls' initial velocities; the rule set's row of the material table for
    every wall."""
    if rule_set not in WALL_STORE_RULE_SETS:
        raise ValueError(f"numerics.wall_crossing.rule_set: {rule_set!r}, expected one of "
                         f"{', '.join(WALL_STORE_RULE_SETS)}")
    from experiment.v7.utils.wall_crossing_v7 import box_depth_behind_wall
    positions = np.asarray(positions, dtype=np.float32)
    velocities = np.asarray(velocities, dtype=np.float32)
    material_groups = np.asarray(material_groups, dtype=np.uint32)
    loaded = int(positions.shape[0])
    depth = box_depth_behind_wall(positions, box_lower, box_upper, dimension)
    # DIAGNOSTIC keep_all_walls (V7_WALL_STORE_KEEP_ALL_WALLS=1, case_loader_v7): every wall layer of the case files
    kept = np.ones(depth.size, dtype=bool) if keep_all_walls else depth < float(smoothing_length)
    positions, velocities, material_groups = positions[kept], velocities[kept], material_groups[kept]

    planes = box_planes(box_lower, box_upper, dimension)
    depths = plane_depths(positions, planes)
    plane_lists = [list(np.flatnonzero(row > 0.0)) for row in depths]
    if any(not ids for ids in plane_lists):
        raise ValueError("wall store: a wall particle lies behind no plane of the box")
    if any(len(ids) > WALL_STORE_PLANES_PER_PARTICLE for ids in plane_lists):
        raise ValueError("wall store: a wall particle lies behind more than three planes")

    masses = np.empty(positions.shape[0], dtype=np.float32)
    densities = np.empty(positions.shape[0], dtype=np.float32)
    for group in np.unique(material_groups):
        material = materials[int(group)]
        rows = material_groups == group
        masses[rows] = np.float32(material.rest_density * material.volume)
        densities[rows] = np.float32(material.rest_density)
    volumes = (masses / densities).astype(np.float32)

    # bodies: 0 = the fixed wall; one more per distinct nonzero initial velocity of the walls
    body_ids = np.zeros(positions.shape[0], dtype=np.uint32)
    body_rows = [np.zeros(20, dtype=np.float32)]
    distinct = {}
    for row in range(positions.shape[0]):
        velocity = tuple(float(component) for component in velocities[row])
        if velocity == (0.0, 0.0, 0.0):
            continue
        if velocity not in distinct:
            distinct[velocity] = len(body_rows)
            body = np.zeros(20, dtype=np.float32)
            body[0:3] = velocity
            body_rows.append(body)
        body_ids[row] = distinct[velocity]
    rules = rule_table()
    return WallSource(positions=positions, volumes=volumes, plane_ids=pack_plane_ids(plane_lists),
                      body_ids=body_ids,
                      wall_material_ids=np.full(positions.shape[0], WALL_STORE_RULE_SETS.index(rule_set),
                                                dtype=np.uint32),
                      material_groups=material_groups, velocities=velocities, masses=masses, densities=densities,
                      planes=planes, bodies=np.stack(body_rows), rules=rules, loaded_count=loaded,
                      discarded_count=loaded - int(kept.sum()), rule_set=rule_set,
                      smoothing_length=float(smoothing_length), dimension=int(dimension))


def local_wall_volumes(positions: np.ndarray, layers: np.ndarray, spacing: float, uniform_volume: float) -> tuple:
    """Phase 2 round 6, the wall-volume experiment (lattice_fill.wall_volume local; 2-D layered + structured walls):
    every wall's volume = the material's uniform volume x (its spacing along its layer / dx). layers: the generator's
    layer of every wall. The spacing is half the sum of the distances to the two nearest walls of the same layer when
    they lie on opposite sides of the wall (its left and right neighbours), else (the end of an open line) the nearest
    distance. Returns (volumes float64, spacing / dx)."""
    from scipy.spatial import cKDTree
    positions = np.asarray(positions, dtype=np.float64)[:, :2]
    layer = np.asarray(layers, dtype=np.int64)
    along = np.full(positions.shape[0], float(spacing))
    for index in np.unique(layer):
        rows = np.flatnonzero(layer == index)
        if rows.size < 3:
            continue
        points = positions[rows]
        distance, neighbor = cKDTree(points).query(points, k=3)
        first = points[neighbor[:, 1]] - points
        second = points[neighbor[:, 2]] - points
        opposite = np.einsum("ij,ij->i", first, second) < 0.0
        along[rows] = np.where(opposite, 0.5 * (distance[:, 1] + distance[:, 2]), distance[:, 1])
    ratio = along / float(spacing)
    return float(uniform_volume) * ratio, ratio


def local_wall_areas(positions: np.ndarray, layers: np.ndarray, samples: np.ndarray, sample_layers: np.ndarray,
                     dimension: int, samples_per_spacing: float = 2.0) -> np.ndarray:
    """Phase 2 round 7 (lattice_fill.wall_volume local with poisson seeding, 2-D and 3-D; claude/
    general_geometry_phase2_report.md 第七轮): every wall's area on its layer / dx^(d-1). samples: the seeding's
    candidates projected onto their layers (wall_layers_v7.LayeredWalls.samples; the fill lattice halved and jittered,
    samples_per_spacing = 2 per dx and axis), sample_layers their layers. A sample goes to the nearest wall of its own
    layer; a sample stands for (dx / 2)^d of its layer's slab (dx thick), i.e. dx^(d-1) / 2^d of the layer's surface, so
    the ratio = the wall's samples / 2^d. Its mean over a layer = the layer's area / (its walls x dx^(d-1))."""
    from scipy.spatial import cKDTree
    axes = 2 if int(dimension) == 2 else 3
    positions = np.asarray(positions, dtype=np.float64)[:, :axes]
    samples = np.asarray(samples, dtype=np.float64)[:, :axes]
    layer = np.asarray(layers, dtype=np.int64)
    sample_layer = np.asarray(sample_layers, dtype=np.int64)
    counts = np.zeros(positions.shape[0])
    for index in np.unique(layer):
        rows = np.flatnonzero(layer == index)
        mine = samples[sample_layer == index]
        if rows.size == 0 or mine.shape[0] == 0:
            continue
        nearest = cKDTree(positions[rows]).query(mine, k=1)[1]
        counts[rows] = np.bincount(nearest, minlength=rows.size)
    return counts / float(samples_per_spacing) ** axes


def local_wall_areas_dense(region, layered, per_spacing: int) -> np.ndarray:
    """lattice_fill.wall_volume_samples > 2: the same ratio from wall_layers_v7.slab_sample_counts (a jittered lattice
    of dx / per_spacing in the layers' slabs, about the seeding's lattice points)."""
    from experiment.v7.utils.wall_layers_v7 import (INTERPOLATED_SAMPLES_FROM, slab_sample_counts,
                                                    slab_sample_counts_interpolated)
    # phase 2 round 8: from dx / 16 on, sigma at the samples is interpolated from exact nodes (round corners)
    count_samples = (slab_sample_counts_interpolated if int(per_spacing) >= INTERPOLATED_SAMPLES_FROM
                     and layered.corner == "round" else slab_sample_counts)
    counts = count_samples(region, layered.positions, layered.layers, layered.sample_parents,
                           layered.sample_rotation, layered.corner, int(per_spacing))
    return counts / float(per_spacing) ** (2 if region.dimension == 2 else 3)


def build_general_wall_source(geometry, positions: np.ndarray, material_groups: np.ndarray, materials: list,
                              fluid_positions: np.ndarray, smoothing_length: float, dimension: int,
                              rule_set: str = WALL_STORE_DEFAULT_RULE_SET, scale: Optional[float] = None,
                              wall_material_by_primitive: Optional[dict] = None,
                              walls_on_boundary: bool = False,
                              wall_volumes: Optional[np.ndarray] = None) -> WallSource:
    """The wall store of a general-geometry case (utils/wall_geometry_v7.py). wall_volumes (phase 2 round 6, the
    wall-volume experiment; None = the materials' volumes as always): the volume of every candidate wall.
    positions: the candidate walls (the
    boundary particles of the case files, or the lattice fill's walls), float32. Kept: -h < sigma < 0 (a wall inside
    the fluid region is an error, a deeper one is dropped). Per kept wall j: the primitives it lies outside of
    (sigma_k(r_j) < 0, ascending, at most three: the record's plane ids, here primitive ids), the nearest point x_j of
    the closure of Omega, the mirror r_j' = 2 x_j - r_j or the nearest-point fallback r_j' = x_j (stored as
    r_j - r_j'), the body of the surface x_j lies on (the record's body id: a_w(x_j)), v_w(x_j) for the output. The
    primitive table and the body table come from the geometry. wall_material_by_primitive: lattice fill only, the
    material group of the walls whose nearest point lies on a primitive (the others keep material_groups)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    if rule_set not in WALL_STORE_RULE_SETS:
        raise ValueError(f"numerics.wall_crossing.rule_set: {rule_set!r}, expected one of "
                         f"{', '.join(WALL_STORE_RULE_SETS)}")
    positions = np.asarray(positions, dtype=np.float32)
    material_groups = np.asarray(material_groups, dtype=np.uint32).copy()
    fluid_positions = np.asarray(fluid_positions, dtype=np.float32).astype(np.float64)
    loaded = int(positions.shape[0])
    h = float(smoothing_length)
    if scale is None:
        everything = np.concatenate([positions.astype(np.float64), fluid_positions])
        scale = geometry_module.length_scale(geometry, everything.min(axis=0), everything.max(axis=0))
    tolerance = geometry_module.GEOMETRY_TOLERANCE * scale
    fluid_sigma = geometry_module.minimum_primitive_distance(geometry, fluid_positions)
    if (fluid_sigma <= 0.0).any():
        bad = fluid_positions[fluid_sigma <= 0.0]
        raise ValueError(f"general geometry: {bad.shape[0]:,} fluid particle(s) not inside the fluid region (first "
                         f"at {bad[0].tolist()}, sigma {float(fluid_sigma[fluid_sigma <= 0.0][0]):.6g})")
    wall64 = positions.astype(np.float64)
    sigma = geometry_module.signed_distance(geometry, wall64, reach=h, scale=scale)
    # a lattice point on the boundary (the fill's walls_on_boundary): float32 moves it by up to an ulp of its
    # coordinates, so on the boundary = within 8 ulp of the largest coordinate (or the geometry tolerance)
    boundary_tolerance = max(tolerance, 8.0 * 2.0 ** -23 * float(np.abs(wall64).max(initial=1.0)))
    on_boundary = (np.abs(sigma) <= boundary_tolerance if walls_on_boundary
                   else np.zeros(sigma.shape, dtype=bool))
    if ((sigma >= -tolerance) & ~on_boundary).any():
        bad = wall64[(sigma >= -tolerance) & ~on_boundary]
        raise ValueError(f"general geometry: {bad.shape[0]:,} boundary particle(s) inside the fluid region or on its "
                         f"boundary (first at {bad[0].tolist()}, sigma {float(sigma[sigma >= -tolerance][0]):.6g})")
    kept = sigma > -h
    positions, material_groups, wall64 = positions[kept], material_groups[kept], wall64[kept]
    if wall_volumes is not None:
        wall_volumes = np.asarray(wall_volumes, dtype=np.float64)
        if wall_volumes.shape[0] != loaded:
            raise ValueError(f"general geometry: {wall_volumes.shape[0]:,} wall volumes for {loaded:,} walls")
        wall_volumes = wall_volumes[kept]
    mirror_result = geometry_module.mirror_points(geometry, wall64, reach=h, scale=scale)
    # the primitives a wall lies outside of (a wall on the boundary: the ones whose surface it lies on)
    outside = geometry_module.membership(geometry, wall64) < (boundary_tolerance if walls_on_boundary else 0.0)
    plane_lists = [list(np.flatnonzero(row)) for row in outside]
    counts = np.array([len(items) for items in plane_lists], dtype=np.int64)
    if (counts == 0).any():
        raise ValueError("general geometry: a wall particle lies outside no primitive")
    # the record's body B_j (a_w at x_j, and v_w at x_c through the copies below; round 2 of the report, section 4):
    # the body of the surface x_j lies on; where surfaces of different bodies meet (x_j on their edge or corner: a
    # cavity's lid corner), the body at rest among them (V = 0 and omega = 0; several at rest: the first, they agree),
    # else the one with the smallest speed at x_j; two equally slow ones: undecided (a geometry check error). On a box
    # this is the box cases' wall files: a cavity's lid corner walls are the fixed walls'.
    body_ids = np.zeros(positions.shape[0], dtype=np.uint32)
    junction = np.zeros(positions.shape[0], dtype=bool)
    junction_detail = {"at_rest": 0, "slowest": 0, "undecided": 0, "rule": geometry.junction_rule}
    for row, surfaces in enumerate(mirror_result.surfaces):
        if surfaces:
            first = int(surfaces[0])
            bodies_here = sorted({int(geometry.primitives[int(surface)].body) for surface in surfaces})
            body_ids[row] = bodies_here[0]
            if len(bodies_here) > 1:
                junction[row] = True
                at_rest = [body for body in bodies_here if geometry.bodies[body].at_rest]
                if at_rest:
                    body_ids[row] = at_rest[0]
                    junction_detail["at_rest"] += 1
                else:
                    speeds = np.linalg.norm(geometry_module.body_velocity(
                        geometry, np.asarray(bodies_here), np.repeat(mirror_result.nearest[row:row + 1],
                                                                     len(bodies_here), axis=0)), axis=1)
                    slowest = float(speeds.min())
                    ties = np.flatnonzero(speeds <= slowest + 1e-12 * max(1.0, slowest))
                    body_ids[row] = bodies_here[int(ties[0])]
                    junction_detail["undecided" if ties.size > 1 else "slowest"] += 1
            if wall_material_by_primitive and first in wall_material_by_primitive:
                material_groups[row] = wall_material_by_primitive[first]
    check = geometry_module.geometry_check(geometry, h, fluid_positions, mirror_result, wall64, counts,
                                           junction=junction, junction_detail=junction_detail)
    if (counts > WALL_STORE_PLANES_PER_PARTICLE).any():
        check.errors.append(f"{int((counts > WALL_STORE_PLANES_PER_PARTICLE).sum()):,} wall particle(s) lie outside "
                            f"more than {WALL_STORE_PLANES_PER_PARTICLE} primitives (the record holds three)")
    masses = np.empty(positions.shape[0], dtype=np.float32)
    densities = np.empty(positions.shape[0], dtype=np.float32)
    for group in np.unique(material_groups):
        material = materials[int(group)]
        rows = material_groups == group
        masses[rows] = np.float32(material.rest_density * material.volume)
        densities[rows] = np.float32(material.rest_density)
    if wall_volumes is not None:
        masses = (densities.astype(np.float64) * wall_volumes).astype(np.float32)
    volumes = (masses / densities).astype(np.float32)
    mirror = (wall64 - mirror_result.mirror).astype(np.float32)          # r_j - r_j'
    velocities = geometry_module.body_velocity(geometry, body_ids, mirror_result.nearest).astype(np.float32)
    plane_lists = [items[:WALL_STORE_PLANES_PER_PARTICLE] for items in plane_lists]
    # v_w: the shader takes the body of the crossed primitive k*. So that this is the record's body, a primitive id of
    # a wall whose primitive has another body points at a copy of that primitive carrying the record's body (the same
    # surface, appended to the primitive table; the ids keep their order, so s*, n_c and ties are unchanged). Only
    # junction walls get copies (a cavity's lid corner walls: the lid with the fixed walls' body).
    # With junction_rule crossed (round 1's brief, kept for the comparison of round 2 section 4) no copies: v_w of the
    # crossed primitive's own body.
    copies = {}
    for row, items in enumerate(plane_lists):
        body = int(body_ids[row])
        if geometry.junction_rule == "crossed":
            break
        for slot, primitive_id in enumerate(items):
            if int(geometry.primitives[int(primitive_id)].body) != body:
                key = (int(primitive_id), body)
                if key not in copies:
                    copies[key] = len(geometry.primitives) + len(copies)
                items[slot] = copies[key]
    if len(geometry.primitives) + len(copies) > WALL_STORE_PLANE_ID_NONE:
        raise ValueError(f"general geometry: {len(geometry.primitives)} primitives and {len(copies)} body copies "
                         f"exceed the record's {WALL_STORE_PLANE_ID_NONE} primitive ids")
    copy_entries = sorted(copies, key=copies.get)
    return WallSource(positions=positions, volumes=volumes, plane_ids=pack_plane_ids(plane_lists),
                      body_ids=body_ids,
                      wall_material_ids=np.full(positions.shape[0], WALL_STORE_RULE_SETS.index(rule_set),
                                                dtype=np.uint32),
                      material_groups=material_groups, velocities=velocities, masses=masses, densities=densities,
                      planes=geometry_module.primitive_table(geometry, copy_entries),
                      bodies=geometry_module.body_table(geometry),
                      rules=rule_table(), loaded_count=loaded, discarded_count=loaded - int(kept.sum()),
                      rule_set=rule_set, smoothing_length=h, dimension=int(dimension), mirror=mirror,
                      nearest_points=mirror_result.nearest, fallback=mirror_result.fallback, geometry_check=check,
                      given_micro_rotations=geometry_module.given_micro_rotation_table(geometry))


def _voxel_coordinates(positions: np.ndarray, grid, smoothing_length: float) -> np.ndarray:
    """(N, 3) int64: floor((r - origin) / h) per axis (initialize_voxelization.comp's binning; 2-D: z = 0)."""
    origin = np.array([grid.origin_x, grid.origin_y, grid.origin_z], dtype=np.float64)
    coordinates = np.floor((np.asarray(positions, dtype=np.float64) - origin) / float(smoothing_length))
    return coordinates.astype(np.int64)


def _inside_grid(coordinates: np.ndarray, grid) -> np.ndarray:
    dims = np.array([grid.grid_dimension_x, grid.grid_dimension_y, grid.grid_dimension_z])
    return ((coordinates >= 0) & (coordinates < dims[None, :])).all(axis=1)


def _voxel_ids(coordinates: np.ndarray, grid) -> np.ndarray:
    """helpers.glsl own_voxel_id_of: y + z NY + x NY NZ + 1 (x slowest)."""
    return (coordinates[:, 1] + coordinates[:, 2] * grid.grid_dimension_y
            + coordinates[:, 0] * grid.grid_dimension_y * grid.grid_dimension_z + 1)


def near_wall_flags(source: WallSource, grid) -> np.ndarray:
    """(voxel count + 1,) uint32 over the grid's voxel ids: 1 iff a wall of the source (every wall of the case)
    lies closer than h (1 + WALL_STORE_NEAR_WALL_MARGIN) to the voxel's cube."""
    h = float(source.smoothing_length)
    total = grid.grid_dimension_x * grid.grid_dimension_y * grid.grid_dimension_z
    flags = np.zeros(total + 1, dtype=np.uint32)
    if source.count == 0:
        return flags
    origin = np.array([grid.origin_x, grid.origin_y, grid.origin_z], dtype=np.float64)
    positions = source.positions.astype(np.float64)
    coordinates = _voxel_coordinates(positions, grid, h)
    active = 3 if source.dimension == 3 else 2
    limit = (h * (1.0 + WALL_STORE_NEAR_WALL_MARGIN)) ** 2
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               for dz in ((-1, 0, 1) if active == 3 else (0,))]
    for offset in offsets:
        neighbour = coordinates + np.asarray(offset, dtype=np.int64)[None, :]
        inside = _inside_grid(neighbour, grid)
        if not inside.any():
            continue
        lower = origin[None, :] + neighbour[inside] * h
        upper = lower + h
        gap = np.maximum(np.maximum(lower - positions[inside], positions[inside] - upper), 0.0)[:, :active]
        close = (gap * gap).sum(axis=1) < limit
        flags[_voxel_ids(neighbour[inside][close], grid)] = 1
    return flags


def mirror_displacements(source: WallSource) -> np.ndarray:
    """(N, 3) float32: r_j - r_j' of every wall particle, the reflection in every plane it lies behind, in float32 with
    the shader's own operations (depth = n . (p - r), mirror -= (2 depth) n, plane by plane in id order). With the
    box's axis normals every product with a 0 or +-1 component is exact, so the values are the ones the shader computed."""
    positions = source.positions.astype(np.float32)
    mirror = np.zeros_like(positions)
    planes = source.planes.astype(np.float32)
    plane_ids = unpack_plane_ids(source.plane_ids)
    for slot in range(WALL_STORE_PLANES_PER_PARTICLE):
        ids = plane_ids[:, slot]
        used = ids != WALL_STORE_PLANE_ID_NONE
        normal = planes[np.where(used, ids, 0), 0:3]
        point = planes[np.where(used, ids, 0), 4:7]
        difference = (point - positions).astype(np.float32)
        depth = (normal[:, 0] * difference[:, 0] + normal[:, 1] * difference[:, 1]
                 + normal[:, 2] * difference[:, 2]).astype(np.float32)
        change = ((np.float32(2.0) * depth)[:, None] * normal).astype(np.float32)
        apply = used & (depth > 0)
        mirror[apply] = (mirror[apply] - change[apply]).astype(np.float32)
    return mirror


def layout_for_grid(source: WallSource, grid) -> WallStoreLayout:
    """The records of the walls inside the grid (a slab's extended grid: own and ghost columns), sorted by voxel id
    (stable: load order within a voxel), the voxel offsets and the near-wall flags of that grid."""
    h = float(source.smoothing_length)
    total = grid.grid_dimension_x * grid.grid_dimension_y * grid.grid_dimension_z
    coordinates = _voxel_coordinates(source.positions, grid, h)
    inside = np.flatnonzero(_inside_grid(coordinates, grid))
    voxel_ids = _voxel_ids(coordinates[inside], grid)
    order = np.argsort(voxel_ids, kind="stable")
    rows = inside[order]
    sorted_ids = voxel_ids[order]
    counts = np.bincount(sorted_ids, minlength=total + 1)[:total + 1]
    offsets = np.zeros(total + 2, dtype=np.uint32)
    offsets[1:] = np.cumsum(counts).astype(np.uint32)
    if source.planes.shape[0] >= WALL_STORE_PLANE_ID_NONE:
        raise ValueError(f"wall store: {source.planes.shape[0]} planes, at most {WALL_STORE_PLANE_ID_NONE - 1} fit the record")
    if source.body_ids.size and (int(source.body_ids.max()) > 127 or int(source.wall_material_ids.max()) > 127):
        raise ValueError("wall store: a body or wall material id above 127 does not fit the record")
    record_dtype = np.dtype([("position_volume", np.float32, 4), ("mirror", np.float32, 3), ("identity", np.uint32)])
    records = np.zeros(rows.size, dtype=record_dtype)
    records["position_volume"][:, 0:3] = source.positions[rows]
    records["position_volume"][:, 3] = source.volumes[rows]
    plane_words = getattr(source, "plane_words", None)
    if plane_words is not None:
        # phase 2 round 8 (the unified crossing, wall_planes_v7): the 12 bytes hold the wall's two planes as three
        # integers; the shader reads them as integers and rebuilds the mirror displacement
        words = np.ascontiguousarray(plane_words[rows], dtype=np.uint32)
        records["mirror"] = words.view(np.float32)
        if not np.array_equal(np.ascontiguousarray(records["mirror"]).view(np.uint32), words):
            raise RuntimeError("wall store: the plane words did not survive the copy into the records")
    else:
        records["mirror"] = (mirror_displacements(source) if source.mirror is None else source.mirror)[rows]
    records["identity"] = (source.plane_ids[rows].astype(np.uint32)
                           | (source.body_ids[rows].astype(np.uint32) << np.uint32(WALL_STORE_BODY_ID_SHIFT))
                           | (source.wall_material_ids[rows].astype(np.uint32) << np.uint32(WALL_STORE_MATERIAL_ID_SHIFT)))
    assert record_dtype.itemsize == WALL_STORE_RECORD_BYTES
    flags = near_wall_flags(source, grid)
    return WallStoreLayout(record_rows=rows, records=records.tobytes(), voxel_offsets=offsets,
                           near_wall_flags=flags, near_wall_voxel_count=int(flags.sum()),
                           statistics={"walls": int(rows.size), "voxels": int(total),
                                       "near_wall_voxels": int(flags.sum()),
                                       "largest_voxel_wall_count": int(counts.max()) if counts.size else 0})


ANCHORED_FLAG_PAD_COLUMNS = 2      # columns beyond the domain whose near-wall flags anchored_layout still knows


def padded_near_wall_flags(source: WallSource, global_grid) -> np.ndarray:
    """near_wall_flags on the global grid widened by ANCHORED_FLAG_PAD_COLUMNS columns on both sides in x: the
    empty column next to the domain's end still lies within h of the end wall, as a slab grid reaching beyond the
    domain would mark it."""
    import copy
    padded = copy.copy(global_grid)
    padded.origin_x = float(global_grid.origin_x) - ANCHORED_FLAG_PAD_COLUMNS * float(source.smoothing_length)
    padded.grid_dimension_x = int(global_grid.grid_dimension_x) + 2 * ANCHORED_FLAG_PAD_COLUMNS
    return near_wall_flags(source, padded)


def anchored_layout(global_layout: WallStoreLayout, global_grid, local_column_count: int,
                    first_global_column: int, padded_flags: Optional[np.ndarray] = None) -> WallStoreLayout:
    """Dynamic load balancing: the wall store of a slab whose grid is anchored at the cut. The slab keeps the
    whole case's records (``global_layout`` = layout_for_grid on the undivided grid, in global voxel order); its
    two per-voxel tables are the global ones seen through a window: local column c is global column
    c + first_global_column. The voxel id is x-slowest, so the window is one contiguous slice; columns outside
    the domain are empty (no wall, no near-wall flag). A moved cut changes first_global_column only, i.e. the
    two tables and nothing else. padded_flags (padded_near_wall_flags): the flags then also cover the
    ANCHORED_FLAG_PAD_COLUMNS columns beyond each end of the domain."""
    per_column = int(global_grid.grid_dimension_y) * int(global_grid.grid_dimension_z)
    global_total = int(global_grid.grid_dimension_x) * per_column
    local_total = int(local_column_count) * per_column
    shift = int(first_global_column) * per_column
    global_offsets = np.asarray(global_layout.voxel_offsets, dtype=np.uint32)
    global_flags = np.asarray(global_layout.near_wall_flags, dtype=np.uint32)
    if global_offsets.shape[0] != global_total + 2 or global_flags.shape[0] != global_total + 1:
        raise ValueError("anchored_layout: the global layout does not belong to the global grid")
    # offsets[v] = the walls of the voxels below v: constant below voxel 1 and above the last one
    offsets = global_offsets[np.clip(np.arange(local_total + 2, dtype=np.int64) + shift, 0, global_total + 1)]
    voxels = np.arange(local_total + 1, dtype=np.int64) + shift
    inside = (np.arange(local_total + 1) >= 1) & (voxels >= 1) & (voxels <= global_total)
    flags = np.where(inside, global_flags[np.clip(voxels, 0, global_total)], 0).astype(np.uint32)
    if padded_flags is not None:
        padded_total = global_total + 2 * ANCHORED_FLAG_PAD_COLUMNS * per_column
        if np.asarray(padded_flags).shape[0] != padded_total + 1:
            raise ValueError("anchored_layout: padded_flags does not belong to the padded global grid")
        padded_voxels = voxels + ANCHORED_FLAG_PAD_COLUMNS * per_column
        inside = (np.arange(local_total + 1) >= 1) & (padded_voxels >= 1) & (padded_voxels <= padded_total)
        flags = np.where(inside, np.asarray(padded_flags, dtype=np.uint32)[np.clip(padded_voxels, 0, padded_total)],
                         0).astype(np.uint32)
    return WallStoreLayout(record_rows=global_layout.record_rows, records=global_layout.records,
                           voxel_offsets=offsets.astype(np.uint32), near_wall_flags=flags,
                           near_wall_voxel_count=int(flags.sum()),
                           statistics={**global_layout.statistics, "voxels": int(local_total),
                                       "near_wall_voxels": int(flags.sum()),
                                       "first_global_column": int(first_global_column)})


def describe_wall_source(source: WallSource) -> str:
    if source.mirror is not None:
        return (f"wall store (general geometry): {source.count:,} wall particles kept of {source.loaded_count:,} "
                f"({source.discarded_count:,} deeper than h discarded), {source.planes.shape[0]} primitive table rows "
                f"(the primitives and their junction copies), "
                f"{source.bodies.shape[0]} bodies, {int(source.fallback.sum()):,} with the nearest-point fallback, "
                f"rule set {source.rule_set}")
    return (f"wall store: {source.count:,} wall particles kept of {source.loaded_count:,} "
            f"({source.discarded_count:,} deeper than h behind the box discarded), {source.planes.shape[0]} planes, "
            f"{source.bodies.shape[0]} bodies, rule set {source.rule_set}")


def output_particles(source: Optional[WallSource]) -> Optional[dict]:
    """The kept walls as particles for frames and samples (written once: they do not move): positions, velocities
    (v_w), mass, density (rest), volume, material group. None without a wall store."""
    if source is None:
        return None
    return {"positions": source.positions, "velocities": source.velocities, "mass": source.masses,
            "density": source.densities, "volumes": source.volumes, "material": source.material_groups}
