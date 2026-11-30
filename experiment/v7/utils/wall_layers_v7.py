"""
wall_layers_v7.py - general geometry phase 2, round 1 (claude/general_geometry_phase2_report.md 第一轮):
lattice_fill.wall_layout layered, the wall particles of layer k on the surface "depth (k + 1/2) dx behind the wall",
relaxed within that surface. One surface per layer for the whole region (not one per primitive), so corners and edges
have no seams.

The generator reads the geometry only through a small interface (AnalyticRegion here; a triangle mesh is to implement
the same methods in the next round):
    sigma(x)                      signed distance to the wall, > 0 in the fluid (true distance outside, within reach)
    depth(x, corner)              the depth D of a point on the solid side: "sharp" max_k(-sigma_k), "round" |x - x_near|
    project_to_layer(x, d, corner)  x moved onto the layer surface of depth d
    nearest_point(x)              (x_near on the wall, its primitive, its body, the distance)
    volume()                      |Omega|
All of them take (N, 3) arrays.

The layers (lattice_fill.layer_corner):
  sharp  layer k = the boundary of Omega_d (every primitive moved d = (k + 1/2) dx into its solid side: sigma_k + d);
         the projection is the nearest point of that boundary (one moved primitive analytically; near an edge or a
         corner the nearest-point candidates of wall_geometry_v7 on the moved primitives: faces, pairs, triples), from
         either side. A right angle gives back the fitted layout (the rows of a box).
  round  layer k = the points at distance d from the wall: x' = x_near + d (x - x_near) / |x - x_near|, repeated with a
         new x_near until the distance is d within LAYER_ROUND_TOLERANCE dx (at most LAYER_ROUND_ITERATIONS times).
The generation (layered_walls):
  1. seeds: the lattice points of the fill with sigma < 0 (beyond the tolerance); layer k = floor(D / dx); a layer with
     d_k >= h is dropped; every seed projected onto its layer;
  2. points closer than LAYER_DEDUPE dx after the projection: the first one stays (layer order, then lattice order);
  3. relaxation, every wall particle at once (no fluid): a pair repulsion (1 - r / r_c)^2 along the pair direction
     within r_c = LAYER_CUTOFF dx (every pair of wall particles, whatever their layers), x gain LAYER_GAIN dx; the
     step cut to LAYER_STEP_LIMIT dx; every particle projected back onto its own layer; the step counted after the
     projection; stop at a step rms < LAYER_TOLERANCE dx or LAYER_MAX_ITERATIONS. The pair sums run on the GPU
     (shaders/wall_layer_relax.comp, a module of its own; Vulkan device V7_FLUID_RELAX_DEVICE, default 0) over cells
     of r_c + LAYER_SKIN dx, re-sorted when a particle moved more than half the skin since the last sort; at every
     re-sort each particle's owner primitive is planned (layer_plan: the one primitive within LAYER_MARGIN dx of its
     layer), and in between a planned particle is projected onto that primitive alone (the point the full projection
     gives), the others (edges, corners) by the full projection;
  4. after the relaxation, walls h or farther from Omega are dropped (the wall store keeps only nearer ones; the sharp
     layers' corners reach farther).
  1'. phase 2, round 3 (lattice_fill.layer_seeding poisson, instead of 1 and 2; poisson_seeds): candidates = the fill
     lattice halved (spacing POISSON_CANDIDATE_SPACING dx, the same origin and turn), each moved uniformly within its
     own cell (POISSON_JITTER; without it the picked density depends on the lattice's angle to the wall, 0.66-1.25 /
     dx^(d-1), and cannot be calibrated); those with sigma < 0 and D <= K dx go to the nearest layer (floor(D / dx))
     and are projected onto it; then, layer by layer, in one fixed pseudo-random order (POISSON_SEED) a candidate
     closer than r_min = POISSON_MINIMUM_DISTANCE[d] dx to an accepted one of its layer is skipped, else accepted (the
     sequential rule, computed as the lexicographically first maximal independent set: _greedy_pick). Steps 3-4 as
     before.
  3'. phase 2, round 4 (lattice_fill.layer_relaxation per_layer): the relaxation of step 3 with the pairs of one layer
     only (the shader's DIAGNOSTIC same-layer switch, spec constant 9, made an option): every layer relaxes on its own,
     the layers do not push each other (two points of different layers are at least dx apart: the distance to Omega
     is 1-Lipschitz). The default joint is step 3 as it was.
  1''. phase 2, round 4 (lattice_fill.layer_seeding structured, 2-D, round corners; instead of steps 1-3: no seeding,
     no relaxation; structured_layers): the boundary of Omega split into faces (a line between two vertices, an arc of
     a circle between two vertices, a whole circle) at the vertices (two primitives' curves meeting on the boundary).
     Layer k of a line face: N = round(L_f / dx) cells of s = L_f / N, a point at every cell's middle, d_k behind the
     face (the same N and the same places in every layer: rows along the normal, as the fitted walls); of an arc face:
     N_k = round(arc length_k / dx) cells of its own arc at radius R +- d_k; a whole circle: the fitted walls' ring
     (round(2 pi R_k / dx) points at the angles 2 pi j / N from 0, bit for bit). At every vertex and layer the corner
     piece = the last cell of the incoming face + the arc of radius d_k about the vertex (the angle theta = pi - the
     fluid angle) + the first cell of the outgoing face: N_c = round(L_c / dx) points at the middles of N_c equal cells
     along it replace the two faces' end points (theta = 0 gives them back). Depends on the geometry only: a translated
     geometry gives the translated walls.
  3b. phase 2, round 2 (lattice_fill.layer_count_correction on, 2-D only; between 3 and 4): every layer's points split
     into loops (linked within LAYER_LOOP_LINK dx), each loop ordered by angle about its mean point; a loop whose
     largest spacing in that order is over LAYER_LOOP_GAP_LIMIT dx is not a closed loop and is left as it is; a loop
     with |length / count / dx - 1| > LAYER_COUNT_DEVIATION gets round(length / dx) points (one point at the middle of
     the largest spacing, projected onto the layer, at a time; or one of the closest pair removed, the one whose other
     spacing is smaller), then step 3 again from there.
DIAGNOSTIC: V7_LAYER_RELAX_ENGINE=numpy (the pair sums on the host, float64), V7_LAYER_SAME_ONLY=1 (pairs of one
layer only; claude/general_geometry_phase2_report.md 第一轮 tried it and kept every pair).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

LAYER_CORNERS = ("sharp", "round")
LAYER_DEDUPE = 0.25                  # dx: after the projection, points closer than this are one point
LAYER_CUTOFF = 1.5                   # dx: the repulsion's range
LAYER_GAIN = 0.3                     # the step = gain dx sum_j (1 - r / r_c)^2 e_ij
LAYER_SKIN = 0.3                     # dx: the pair list's skin
LAYER_STEP_LIMIT = 0.05              # dx
LAYER_TOLERANCE = 1.0e-3             # dx, the step rms that stops the relaxation
LAYER_MAX_ITERATIONS = 500
LAYER_MARGIN = 1.0                   # dx: a primitive within this of a point's layer takes part in its projection
LAYER_ROUND_TOLERANCE = 1.0e-6       # dx
LAYER_ROUND_ITERATIONS = 3
SEED_BAND_SUPPORTS = 3.0             # seeds are looked for within this x h of the wall (true distance)
# phase 2, round 3 (第三轮): lattice_fill.layer_seeding poisson (see poisson_seeds)
LAYER_SEEDINGS = ("lattice", "poisson", "structured")   # structured: phase 2, round 4 (第四轮), 2-D
LAYER_RELAXATIONS = ("joint", "per_layer")               # phase 2, round 4: every pair / the pairs of one layer
STRUCTURED_TOLERANCE = 1.0e-7        # x L: vertices this close are one; "on the boundary" for the faces' tests
POISSON_CANDIDATE_SPACING = 0.5      # dx: the candidates' lattice = the fill lattice halved
POISSON_JITTER = 1.0                 # x the candidate spacing: each candidate moved uniformly within its own cell
POISSON_SEED = 20261129              # the fixed seed of the jitter and of the order
POISSON_MINIMUM_DISTANCE = {2: 0.665, 3: 0.747}   # dx: r_min, calibrated on flat walls (report 第三轮, P3.3)
LAYER_COUNT_DEVIATION = 0.05         # layer_count_correction: a loop's mean spacing this far off dx is corrected
LAYER_LOOP_LINK = 2.0                # dx: points of one layer this close are one loop
LAYER_LOOP_GAP_LIMIT = 3.0           # dx: a larger spacing in angle order: not a closed loop, left as it is


def _shifted(primitive, depth: float):
    """The primitive moved depth into its solid side (sigma_k + depth); None when a solid cylinder / sphere vanishes."""
    import dataclasses
    from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE
    if primitive.kind == PRIMITIVE_HALF_SPACE:
        point = np.asarray(primitive.point, dtype=np.float64) - depth * np.asarray(primitive.direction, dtype=np.float64)
        return dataclasses.replace(primitive, point=tuple(float(value) for value in point))
    radius = primitive.radius - depth if primitive.fluid_outside else primitive.radius + depth
    if radius <= 0.0:
        return None
    return dataclasses.replace(primitive, radius=float(radius))


def _nearest_lean(geometry, positions: np.ndarray, reach: float, scale: float) -> tuple:
    """wall_geometry_v7.nearest_points without the per-row surface lists: (points (N, 3), distances (N,), primitive
    (N,) the first primitive of the winning candidate). From either side of the boundary (the candidates are points of
    the surfaces in the closure of Omega)."""
    import itertools
    from experiment.v7.utils.wall_geometry_v7 import (GEOMETRY_TOLERANCE, _pair_candidates, _triple_candidates,
                                                      membership, project_to_surface)
    positions = np.asarray(positions, dtype=np.float64)
    count = positions.shape[0]
    dimension = geometry.dimension
    tolerance = GEOMETRY_TOLERANCE * scale
    sigma = membership(geometry, positions)
    near = np.abs(sigma) <= reach
    best = np.full((count, 3), np.nan)
    best_distance = np.full(count, np.inf)
    best_primitive = np.full(count, -1, dtype=np.int64)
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
            difference = candidate - positions[rows]
            distance = np.sqrt((difference * difference).sum(axis=1))
            better = feasible & (distance < best_distance[rows])
            best[rows[better]] = candidate[better]
            best_distance[rows[better]] = distance[better]
            best_primitive[rows[better]] = subset[0]
    return best, best_distance, best_primitive


class AnalyticRegion:
    """The geometry interface of the layered generator for analytic primitives (wall_geometry_v7)."""

    def __init__(self, geometry, lower, upper, support: float, spacing: float):
        from experiment.v7.utils.wall_geometry_v7 import GEOMETRY_TOLERANCE, length_scale
        self.geometry = geometry
        self.dimension = geometry.dimension
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.support = float(support)
        self.spacing = float(spacing)
        self.scale = length_scale(geometry, self.lower, self.upper)
        self.tolerance = GEOMETRY_TOLERANCE * self.scale
        self.reach = self.support + 2.0 * self.spacing
        self._shifted_geometries = {}

    # -- the five methods
    def sigma(self, positions: np.ndarray) -> np.ndarray:
        from experiment.v7.utils.wall_geometry_v7 import signed_distance
        return signed_distance(self.geometry, positions, reach=self.reach, scale=self.scale)

    def depth(self, positions: np.ndarray, corner: str) -> np.ndarray:
        from experiment.v7.utils.wall_geometry_v7 import membership
        if corner == "sharp":
            return -membership(self.geometry, positions).min(axis=1)
        return -self.sigma(positions)

    def nearest_point(self, positions: np.ndarray) -> tuple:
        points, distances, primitive = _nearest_lean(self.geometry, positions, self.reach, self.scale)
        body = np.array([self.geometry.primitives[index].body if index >= 0 else -1 for index in primitive],
                        dtype=np.int64)
        return points, primitive, body, distances

    def volume(self) -> float:
        from experiment.v7.utils.wall_geometry_v7 import region_volume_exact
        return region_volume_exact(self.geometry, self.lower, self.upper)[0]

    def project_to_layer(self, positions: np.ndarray, depth, corner: str) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        depth = np.broadcast_to(np.asarray(depth, dtype=np.float64), (positions.shape[0],))
        out = np.empty_like(positions)
        for value in np.unique(depth):
            rows = np.flatnonzero(depth == value)
            if corner == "sharp":
                out[rows] = self._project_sharp(positions[rows], float(value))
            else:
                out[rows] = self._project_round(positions[rows], float(value))
        if self.dimension == 2:
            out[:, 2] = 0.0
        return out

    # -- the projection with a plan (the relaxation): every particle's owner primitive, kept between re-sorts
    def layer_plan(self, positions: np.ndarray, depth: np.ndarray, corner: str) -> np.ndarray:
        """owner[i]: the one primitive within LAYER_MARGIN dx of particle i's layer (sharp: |sigma_k + d| <= margin;
        round: |sigma_k| <= d + margin) whose projection is on the layer, else -1 (an edge or a corner: the full
        projection). Moving less than half the margin keeps the plan valid; the relaxation re-plans at every re-sort
        (half the skin < half the margin)."""
        from experiment.v7.utils.wall_geometry_v7 import membership
        sigma = membership(self.geometry, positions)
        depth = np.asarray(depth, dtype=np.float64)
        if corner == "sharp":
            near = np.abs(sigma + depth[:, None]) <= LAYER_MARGIN * self.spacing
        else:
            near = np.abs(sigma) <= (depth + LAYER_MARGIN * self.spacing)[:, None]
        single = near.sum(axis=1) == 1
        owner = np.where(single, np.argmax(near, axis=1), -1)
        rows = np.flatnonzero(single)
        if rows.size:
            candidate = self._project_single(positions[rows], depth[rows], owner[rows])
            if corner == "sharp":
                values = membership(self.geometry, candidate) + depth[rows, None]
            else:
                values = membership(self.geometry, self._project_single(positions[rows], np.zeros(rows.size),
                                                                       owner[rows]))
            owner[rows[values.min(axis=1) < -self.tolerance]] = -1
        return owner

    def _project_single(self, positions: np.ndarray, depth: np.ndarray, owner: np.ndarray) -> np.ndarray:
        """Every point onto the surface of its owner primitive moved depth into the solid (the sharp and the round
        layer are the same there)."""
        from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE, PRIMITIVE_SPHERE, _radial
        out = np.empty_like(positions)
        for index, primitive in enumerate(self.geometry.primitives):
            rows = np.flatnonzero(owner == index)
            if rows.size == 0:
                continue
            point = np.asarray(primitive.point, dtype=np.float64)
            direction = np.asarray(primitive.direction, dtype=np.float64)
            x = positions[rows]
            if primitive.kind == PRIMITIVE_HALF_SPACE:
                out[rows] = x - (((x - point) @ direction) + depth[rows])[:, None] * direction
                continue
            unit, _, _ = _radial(primitive, x)
            base = point if primitive.kind == PRIMITIVE_SPHERE else point + np.outer((x - point) @ direction, direction)
            radius = primitive.radius - depth[rows] if primitive.fluid_outside else primitive.radius + depth[rows]
            out[rows] = base + radius[:, None] * unit
        return out

    def project_planned(self, positions: np.ndarray, depth: np.ndarray, corner: str, owner: np.ndarray) -> np.ndarray:
        out = np.empty_like(positions)
        single = owner >= 0
        if single.any():
            out[single] = self._project_single(positions[single], depth[single], owner[single])
        if (~single).any():
            out[~single] = self.project_to_layer(positions[~single], depth[~single], corner)
        if self.dimension == 2:
            out[:, 2] = 0.0
        return out

    # -- the projections
    def shifted_geometry(self, depth: float):
        key = round(depth / self.spacing, 9)
        if key not in self._shifted_geometries:
            import dataclasses
            primitives = tuple(_shifted(primitive, depth) for primitive in self.geometry.primitives)
            if any(primitive is None for primitive in primitives):
                raise ValueError(f"wall_layout layered: a solid cylinder / sphere has no layer at depth {depth:g}")
            self._shifted_geometries[key] = dataclasses.replace(self.geometry, primitives=primitives)
        return self._shifted_geometries[key]

    def _single_rows(self, sigma_shifted: np.ndarray, window: float) -> tuple:
        """(rows with exactly one primitive within window, that primitive)."""
        near = np.abs(sigma_shifted) <= window
        single = near.sum(axis=1) == 1
        return np.flatnonzero(single), np.argmax(near, axis=1)

    def _project_sharp(self, positions: np.ndarray, depth: float) -> np.ndarray:
        from experiment.v7.utils.wall_geometry_v7 import membership, project_to_surface
        shifted = self.shifted_geometry(depth)
        sigma = membership(shifted, positions)
        out = np.full_like(positions, np.nan)
        window = LAYER_MARGIN * self.spacing
        rows, owner = self._single_rows(sigma, window)
        for index, primitive in enumerate(shifted.primitives):
            chosen = rows[owner[rows] == index]
            if chosen.size == 0:
                continue
            candidate = project_to_surface(primitive, positions[chosen])
            feasible = membership(shifted, candidate).min(axis=1) >= -self.tolerance
            out[chosen[feasible]] = candidate[feasible]
        rest = np.flatnonzero(~np.isfinite(out).all(axis=1))
        if rest.size:
            points, _, _ = _nearest_lean(shifted, positions[rest], reach=max(window, float(np.abs(sigma[rest]).min(
                axis=1).max()) + window), scale=self.scale)
            out[rest] = points
        bad = ~np.isfinite(out).all(axis=1)
        if bad.any():
            raise RuntimeError(f"wall_layout layered (sharp): {int(bad.sum())} points without a nearest point on the "
                               f"layer at depth {depth:g}")
        return out

    def _project_round(self, positions: np.ndarray, depth: float) -> np.ndarray:
        from experiment.v7.utils.wall_geometry_v7 import membership, primitive_gradient, project_to_surface
        sigma = membership(self.geometry, positions)
        out = np.full_like(positions, np.nan)
        # one primitive within depth + margin: x_near is its projection, the layer point x_near - d grad sigma_k
        window = depth + LAYER_MARGIN * self.spacing
        rows, owner = self._single_rows(sigma, window)
        for index, primitive in enumerate(self.geometry.primitives):
            chosen = rows[owner[rows] == index]
            if chosen.size == 0:
                continue
            near = project_to_surface(primitive, positions[chosen])
            feasible = membership(self.geometry, near).min(axis=1) >= -self.tolerance
            outward = -primitive_gradient(primitive, near)
            candidate = near + depth * outward
            out[chosen[feasible]] = candidate[feasible]
        rest = np.flatnonzero(~np.isfinite(out).all(axis=1))
        if rest.size:
            current = positions[rest].copy()
            for _ in range(LAYER_ROUND_ITERATIONS):
                near, distance, primitive = _nearest_lean(self.geometry, current, self.reach, self.scale)
                direction = current - near
                length = np.sqrt((direction * direction).sum(axis=1))
                inside = membership(self.geometry, current).min(axis=1) > 0.0
                fallback = (length < 1e-12 * self.scale) | inside
                if fallback.any():
                    # on the wall (or inside the fluid): the outward normal of the primitive the nearest point is on
                    normals = np.zeros_like(direction)
                    for index, item in enumerate(self.geometry.primitives):
                        mask = fallback & (primitive == index)
                        if mask.any():
                            normals[mask] = -primitive_gradient(item, near[mask])
                    direction[fallback] = normals[fallback]
                    length[fallback] = 1.0
                current = near + depth * direction / length[:, None]
                _, check, _ = _nearest_lean(self.geometry, current, self.reach, self.scale)
                if np.abs(check - depth).max() < LAYER_ROUND_TOLERANCE * self.spacing:
                    break
            out[rest] = current
        bad = ~np.isfinite(out).all(axis=1)
        if bad.any():
            raise RuntimeError(f"wall_layout layered (round): {int(bad.sum())} points without a nearest point")
        return out


@dataclass
class LayeredWalls:
    """wall_layout layered: the walls and how they were made."""
    positions: np.ndarray                 # (W, 3) after the relaxation
    layers: np.ndarray                    # (W,) layer k of every wall
    corner: str
    layer_count: int                      # the layers with d_k < h
    seeds: int                            # lattice points with sigma < 0 in a kept layer
    removed_duplicate: int                # dropped by the 0.25 dx dedupe
    removed_deep: int = 0                 # dropped after the relaxation: h or farther from Omega (the store's rule)
    iterations: int = 0
    converged: bool = False
    step_rms_history: list = field(default_factory=list)
    displacement_maximum: float = 0.0     # dx, |final - projected seed|
    seconds_seed: float = 0.0
    seconds_relax: float = 0.0
    seconds_projection: float = 0.0
    pair_builds: int = 0                  # re-sorts (GPU) / pair lists (numpy) and owner plans
    timing: dict = field(default_factory=dict)
    # phase 2 round 2, layer_count_correction on: one entry per loop looked at (layer, count before / after, length / dx,
    # closed); the first relaxation's iterations and convergence (iterations / converged: the second one's)
    count_corrections: list = field(default_factory=list)
    iterations_first: int = 0
    converged_first: bool = False
    # phase 2 round 3: the seeding (lattice | poisson); with poisson: seeds = the candidates, removed_duplicate = the
    # candidates skipped by the r_min pick
    seeding: str = "lattice"
    minimum_distance: float = 0.0         # dx (poisson)
    # phase 2 round 4: the relaxation's pairs (joint: every pair; per_layer: one layer's); with structured: pieces[i] =
    # the face of wall i (>= 0) or -(vertex + 1) for a corner piece, structure = the faces and vertices found
    relaxation: str = "joint"
    pieces: object = None
    structure: dict = field(default_factory=dict)
    # phase 2 round 7 (lattice_fill.wall_volume local, wall_store_v7.local_wall_areas): with poisson seeding, every
    # candidate of the seeding projected onto its layer (float32) and its layer; each stands for (dx / 2)^d of the
    # layer's slab, i.e. dx^(d-1) / 2^d of the layer's surface
    samples: object = None
    sample_layers: object = None
    # the fill lattice's points next to the wall the candidates were made about, and the lattice's turn: a denser
    # sample set is made about the same points (slab_sample_counts, lattice_fill.wall_volume_samples > 2)
    sample_parents: object = None
    sample_rotation: object = None


def layer_depths(spacing: float, support: float) -> np.ndarray:
    """d_k = (k + 1/2) dx for every k with d_k < h."""
    count = int(math.floor(float(support) / float(spacing) - 0.5 + 1e-9)) + 1
    depths = (np.arange(count) + 0.5) * spacing
    return depths[depths < support - 1e-12 * support]


def _greedy_pick(points: np.ndarray, radius: float, rank: np.ndarray) -> np.ndarray:
    """accepted[i]: the candidates the sequential rule accepts (in the order of rank, smallest first: skip a candidate
    closer than radius to an accepted one). Computed in rounds: an undecided candidate whose rank is below every
    undecided neighbour's is accepted, its undecided neighbours skipped (the same set as the sequential pass)."""
    from scipy.spatial import cKDTree
    count = points.shape[0]
    state = np.zeros(count, dtype=np.int8)                 # 0 undecided, 1 accepted, 2 skipped
    if count == 0:
        return state == 1
    pairs = cKDTree(points).query_pairs(radius * (1.0 - 1e-12), output_type="ndarray")
    source = np.concatenate([pairs[:, 0], pairs[:, 1]])
    target = np.concatenate([pairs[:, 1], pairs[:, 0]])
    while True:
        undecided = state == 0
        if not undecided.any():
            break
        live = undecided[source] & undecided[target]
        source, target = source[live], target[live]
        lowest = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
        if source.size:
            order = np.argsort(source, kind="stable")
            grouped, values = source[order], rank[target[order]]
            starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
            lowest[grouped[starts]] = np.minimum.reduceat(values, starts)
        new = undecided & (rank < lowest)
        state[new] = 1
        skipped = target[new[source]]
        state[skipped[state[skipped] == 0]] = 2
    return state == 1


def poisson_seeds(region: AnalyticRegion, lattice: np.ndarray, sigma: np.ndarray, rotation: np.ndarray, corner: str,
                  minimum_distance: float | None = None, seed: int = POISSON_SEED,
                  jitter: float = POISSON_JITTER, return_candidates: bool = False) -> tuple:
    """Step 1' of the module comment: (positions, layers, candidates) of the picked seeds, projected onto their layers.
    lattice, sigma: the fill lattice and its sigma (wall_geometry_v7.lattice_fill); rotation: the fill lattice's turn
    (its points are origin + rotation (k dx)); minimum_distance: r_min in dx (default POISSON_MINIMUM_DISTANCE);
    jitter: x the candidate spacing (the calibration's DIAGNOSTIC 0: the plain half-spacing lattice)."""
    import itertools
    spacing, dimension = region.spacing, region.dimension
    depths = layer_depths(spacing, region.support)
    deepest = depths.size * spacing
    radius = (POISSON_MINIMUM_DISTANCE[dimension] if minimum_distance is None else float(minimum_distance)) * spacing
    step = POISSON_CANDIDATE_SPACING * spacing
    # the fine lattice near the wall: every fill point whose cell can hold a candidate with D <= K dx (|offset| <=
    # sqrt(d) step + jitter); sigma >= -true depth also beyond the fill's reach (min_k sigma_k)
    margin = 2.0 * spacing
    parents = lattice[(sigma > -(deepest + margin)) & (sigma < margin)]
    axes = 3 if dimension == 3 else 2
    offsets = np.array(list(itertools.product((0.0, 1.0), repeat=axes)), dtype=np.float64)
    if axes == 2:
        offsets = np.column_stack([offsets, np.zeros(offsets.shape[0])])
    rng = np.random.default_rng(seed)
    local = offsets[None, :, :] + (rng.random((parents.shape[0], offsets.shape[0], 3)) - 0.5) * jitter
    if axes == 2:
        local[:, :, 2] = 0.0
    candidates = (parents[:, None, :] + (local * step) @ rotation.T).reshape(-1, 3)
    if dimension == 2:
        candidates[:, 2] = 0.0
    signed = region.sigma(candidates)
    solid = signed < -region.tolerance
    candidates, signed = candidates[solid], signed[solid]
    depth = -signed if corner == "round" else region.depth(candidates, corner)
    inside = depth <= deepest
    candidates, depth = candidates[inside], depth[inside]
    layer = np.minimum(np.floor(depth / spacing + 1e-12).astype(np.int64), depths.size - 1)
    projected = region.project_to_layer(candidates, depths[layer], corner)
    rank = rng.permutation(projected.shape[0]).astype(np.int64)
    accepted = np.zeros(projected.shape[0], dtype=bool)
    for k in range(depths.size):
        rows = np.flatnonzero(layer == k)
        accepted[rows] = _greedy_pick(projected[rows, :dimension], radius, rank[rows])
    order = np.argsort(layer[accepted], kind="stable")
    if return_candidates:
        # phase 2 round 7: also every candidate on its layer and its layer (the area samples of wall_volume local),
        # and the lattice points they were made about
        return (projected[accepted][order], layer[accepted][order], int(projected.shape[0]), projected, layer,
                parents)
    return projected[accepted][order], layer[accepted][order], int(projected.shape[0])


def slab_sample_counts(region, positions: np.ndarray, layers: np.ndarray, parents: np.ndarray, rotation: np.ndarray,
                       corner: str, per_spacing: int, seed: int = POISSON_SEED + 1,
                       chunk_samples: int = 4_000_000) -> np.ndarray:
    """Phase 2 round 7 (lattice_fill.wall_volume local with wall_volume_samples = per_spacing > 2): for every wall the
    number of sample points nearest to it among the walls of its own layer. The samples: per_spacing^d points per fill
    lattice cell about the lattice points next to the wall (parents: poisson_seeds' own), each moved uniformly within
    its own sub-cell; a sample on the solid side with the depth D <= K dx belongs to the layer floor(D / dx) (its
    slab) and is NOT projected (the slab is dx thick about the layer: the nearest wall of the layer is the same but at
    a corner). A sample stands for (dx / per_spacing)^d of the slab, so counts / per_spacing^d = the wall's area on its
    layer / dx^(d-1)."""
    import itertools
    from scipy.spatial import cKDTree
    spacing, dimension = region.spacing, region.dimension
    depths = layer_depths(spacing, region.support)
    deepest = depths.size * spacing
    axes = 3 if dimension == 3 else 2
    positions = np.asarray(positions, dtype=np.float64)
    layer = np.asarray(layers, dtype=np.int64)
    rows_of = [np.flatnonzero(layer == index) for index in range(depths.size)]
    trees = [cKDTree(positions[rows, :axes]) if rows.size else None for rows in rows_of]
    counts = np.zeros(positions.shape[0], dtype=np.int64)
    offsets = np.array(list(itertools.product(range(per_spacing), repeat=axes)), dtype=np.float64)
    if axes == 2:
        offsets = np.column_stack([offsets, np.zeros(offsets.shape[0])])
    step = spacing / per_spacing
    rng = np.random.default_rng(seed)
    block = max(1, chunk_samples // offsets.shape[0])
    for start in range(0, parents.shape[0], block):
        part = parents[start:start + block]
        local = offsets[None, :, :] + rng.random((part.shape[0], offsets.shape[0], 3))
        if axes == 2:
            local[:, :, 2] = 0.0
        # a parent's cell reaches half a spacing either way (as the candidates': the corner of the cell at -dx / 2)
        samples = (part[:, None, :] + ((local - 0.5 * per_spacing) * step) @ rotation.T).reshape(-1, 3)
        if dimension == 2:
            samples[:, 2] = 0.0
        signed = region.sigma(samples)
        solid = signed < -region.tolerance
        samples, signed = samples[solid], signed[solid]
        depth = -signed if corner == "round" else region.depth(samples, corner)
        inside = depth <= deepest
        samples, depth = samples[inside], depth[inside]
        sample_layer = np.minimum(np.floor(depth / spacing + 1e-12).astype(np.int64), depths.size - 1)
        for index in range(depths.size):
            mine = samples[sample_layer == index]
            if trees[index] is None or mine.shape[0] == 0:
                continue
            nearest = trees[index].query(mine[:, :axes], k=1)[1]
            counts[rows_of[index]] += np.bincount(nearest, minlength=rows_of[index].size)
    return counts


INTERPOLATED_SAMPLES_FROM = 16       # lattice_fill.wall_volume_samples from here on: slab_sample_counts_interpolated
SAMPLE_NODES_PER_SPACING = 8         # its exact sigma values: a lattice of dx / 8 in every parent's cell
SAMPLE_THREADS = 8                   # its pool


def slab_sample_counts_interpolated(region, positions: np.ndarray, layers: np.ndarray, parents: np.ndarray,
                                    rotation: np.ndarray, corner: str, per_spacing: int,
                                    nodes_per_spacing: int = SAMPLE_NODES_PER_SPACING, seed: int = POISSON_SEED + 1,
                                    chunk_samples: int = 2_000_000, threads: int = SAMPLE_THREADS,
                                    same_stream: bool = False) -> np.ndarray:
    """Phase 2 round 8 (lattice_fill.wall_volume_samples >= 16, round corners): slab_sample_counts for dense samples.
    The samples are made the same way (per_spacing^d jittered points per parent cell), but sigma at a sample is
    interpolated (trilinear; 2-D bilinear) from its exact values at the nodes of a lattice of dx / nodes_per_spacing in
    the parent's cell: the exact sigma of every sample is ~0.5 M samples/s, which dx / 32 (33 k samples per cell)
    cannot pay. The interpolation is exact where sigma is linear (a flat wall away from its edges) and off by
    <= (dx / nodes)^2 / (8 D) at the depth D behind an edge's round corner; it only moves samples lying that close to a
    slab's boundary into the neighbouring layer (at dx / 8 on the N = 50 cube: the area ratio of a wall changes by at
    most 0.012, rms 0.0005). The node values are computed in the calling thread, the samples of a chunk in a pool of
    `threads`; every chunk has its own random stream (seed, chunk index), so the result does not depend on the threads.
    same_stream (a check): one stream in slab_sample_counts' order, no pool."""
    import concurrent.futures
    import itertools
    import threading
    from scipy.spatial import cKDTree
    if corner != "round":
        raise ValueError("slab_sample_counts_interpolated: round corners only (the depth is -sigma)")
    spacing, dimension = region.spacing, region.dimension
    depths = layer_depths(spacing, region.support)
    deepest = depths.size * spacing
    tolerance = region.tolerance
    axes = 3 if dimension == 3 else 2
    positions = np.asarray(positions, dtype=np.float64)
    layer = np.asarray(layers, dtype=np.int64)
    rows_of = [np.flatnonzero(layer == index) for index in range(depths.size)]
    trees = [cKDTree(positions[rows, :axes]) if rows.size else None for rows in rows_of]
    counts = np.zeros(positions.shape[0], dtype=np.int64)
    offsets = np.array(list(itertools.product(range(per_spacing), repeat=axes)), dtype=np.float64)
    if axes == 2:
        offsets = np.column_stack([offsets, np.zeros(offsets.shape[0])])
    step = spacing / per_spacing
    nodes = int(nodes_per_spacing)
    side = nodes + 1
    node_axis = np.arange(side) / nodes - 0.5
    if axes == 3:
        node_grid = np.stack(np.meshgrid(node_axis, node_axis, node_axis, indexing="ij"), axis=-1).reshape(-1, 3)
        strides = (side * side, side, 1)
    else:
        node_grid = np.stack(np.meshgrid(node_axis, node_axis, indexing="ij"), axis=-1).reshape(-1, 2)
        node_grid = np.column_stack([node_grid, np.zeros(node_grid.shape[0])])
        strides = (side, 1)
    node_offsets = (node_grid * spacing) @ rotation.T
    corners = list(itertools.product((0, 1), repeat=axes))
    block = max(1, (4_000_000 if same_stream else chunk_samples) // offsets.shape[0])
    shared = np.random.default_rng(seed) if same_stream else None

    def count_chunk(chunk: int, part: np.ndarray, values: np.ndarray) -> list:
        rng = shared if same_stream else np.random.default_rng([seed, chunk])
        local = offsets[None, :, :] + rng.random((part.shape[0], offsets.shape[0], 3))
        if axes == 2:
            local[:, :, 2] = 0.0
        place = local[:, :, :axes] * (nodes / per_spacing)                  # in node spacings, [0, nodes)
        cell = np.minimum(place.astype(np.int64), nodes - 1)
        fraction = place - cell
        base = (np.arange(part.shape[0], dtype=np.int64) * node_offsets.shape[0])[:, None]
        for axis in range(axes):
            base = base + cell[:, :, axis] * strides[axis]
        signed = np.zeros(base.shape)
        for corner_index in corners:
            weight = np.ones(base.shape)
            shift = 0
            for axis in range(axes):
                weight *= fraction[:, :, axis] if corner_index[axis] else 1.0 - fraction[:, :, axis]
                shift += corner_index[axis] * strides[axis]
            signed += weight * np.take(values, base + shift)
        keep = (signed < -tolerance) & (-signed <= deepest)
        parent_row, sample_row = np.nonzero(keep)
        if parent_row.size == 0:
            return []
        depth = -signed[parent_row, sample_row]
        # a parent's cell reaches half a spacing either way (as slab_sample_counts)
        samples = part[parent_row] + ((local[parent_row, sample_row] - 0.5 * per_spacing) * step) @ rotation.T
        sample_layer = np.minimum(np.floor(depth / spacing + 1e-12).astype(np.int64), depths.size - 1)
        found = []
        for index in range(depths.size):
            mine = samples[sample_layer == index]
            if trees[index] is None or mine.shape[0] == 0:
                continue
            nearest = trees[index].query(mine[:, :axes], k=1, workers=-1 if same_stream else 1)[1]
            found.append((index, np.bincount(nearest, minlength=rows_of[index].size)))
        return found

    def node_values(part: np.ndarray) -> np.ndarray:
        node_points = (part[:, None, :] + node_offsets[None, :, :]).reshape(-1, 3)
        if dimension == 2:
            node_points[:, 2] = 0.0
        return region.sigma(node_points)                                    # (parents x nodes,) exact

    def add(found: list) -> None:
        for index, layer_counts in found:
            counts[rows_of[index]] += layer_counts

    starts = range(0, parents.shape[0], block)
    if same_stream or threads <= 1:
        for chunk, start in enumerate(starts):
            part = parents[start:start + block]
            add(count_chunk(chunk, part, node_values(part)))
        return counts
    slots = threading.Semaphore(2 * threads)                                # chunks waiting or running: bounds the memory
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        pending = set()
        for chunk, start in enumerate(starts):
            part = parents[start:start + block]
            values = node_values(part)
            slots.acquire()
            future = pool.submit(count_chunk, chunk, part, values)
            future.add_done_callback(lambda _: slots.release())
            pending.add(future)
            finished = {item for item in pending if item.done()}
            for item in finished:
                add(item.result())
            pending -= finished
        for item in concurrent.futures.as_completed(pending):
            add(item.result())
    return counts


# ------------------------------------------------------------------------------------------------ structured (2-D)
@dataclass
class _Face:
    """One face of the boundary of Omega (2-D), traversed with the fluid on its left (counter-clockwise about Omega).
    line: from vertex start to vertex end along tangent; outward = the unit normal into the solid (-grad sigma).
    arc: a circle's arc from start_angle by sweep (signed, + counter-clockwise); circle: the whole circle (no vertex).
    radial_sign: +1 when the layers lie outside the circle (the fluid inside it), -1 inside (a solid bump)."""
    primitive: int
    kind: str
    start_vertex: int = -1
    end_vertex: int = -1
    origin: np.ndarray = None
    tangent: np.ndarray = None
    outward: np.ndarray = None
    length: float = 0.0
    radius: float = 0.0
    start_angle: float = 0.0
    sweep: float = 0.0
    radial_sign: float = 1.0

    def outward_at(self, point: np.ndarray) -> np.ndarray:
        """The unit normal into the solid at a point of the face."""
        if self.kind == "line":
            return self.outward
        radial = np.asarray(point, dtype=np.float64) - self.origin
        radial[2] = 0.0
        return self.radial_sign * radial / np.linalg.norm(radial)

    def cells(self, depth: float, spacing: float) -> tuple:
        """(count, the cell's length) of the face's layer at depth: a line's count is the same in every layer."""
        from experiment.v7.utils.wall_geometry_v7 import _round_half_up
        if self.kind == "line":
            count = _round_half_up(self.length / spacing)
            return count, self.length / max(count, 1)
        radius = self.radius + self.radial_sign * depth
        length = radius * abs(self.sweep)
        count = _round_half_up(length / spacing)
        return count, length / max(count, 1)


def _closure(geometry, points: np.ndarray, tolerance: float) -> np.ndarray:
    from experiment.v7.utils.wall_geometry_v7 import membership
    return membership(geometry, np.atleast_2d(points)).min(axis=1) >= -tolerance


def structured_boundary(region: AnalyticRegion) -> tuple:
    """(faces, vertices) of the boundary of Omega (2-D, analytic primitives): vertices = the points where two
    primitives' curves meet in the closure of Omega (merged within STRUCTURED_TOLERANCE L); faces = the parts of every
    curve between its vertices that lie on the boundary (their middles in the closure), a whole circle without a
    vertex. A boundary that is not closed (a line with a ray on the boundary) or a vertex that is not the end of one
    face and the start of one other is refused."""
    import itertools
    from experiment.v7.utils.wall_geometry_v7 import (PRIMITIVE_CYLINDER, PRIMITIVE_HALF_SPACE,
                                                      _two_dimensional_pair_points)
    geometry = region.geometry
    if geometry.dimension != 2:
        raise ValueError("lattice_fill.layer_seeding structured: 2-D only")
    primitives = geometry.primitives
    tolerance = STRUCTURED_TOLERANCE * region.scale
    vertices, members = [], []
    for first, second in itertools.combinations(range(len(primitives)), 2):
        for point in _two_dimensional_pair_points(primitives[first], primitives[second]):
            if not _closure(geometry, point, tolerance)[0]:
                continue
            for index, vertex in enumerate(vertices):
                if np.linalg.norm(vertex - point) <= tolerance:
                    members[index] |= {first, second}
                    break
            else:
                vertices.append(np.asarray(point, dtype=np.float64))
                members.append({first, second})
    faces = []
    for index, primitive in enumerate(primitives):
        on_curve = [vertex_index for vertex_index, names in enumerate(members) if index in names]
        point = np.asarray(primitive.point, dtype=np.float64)
        if primitive.kind == PRIMITIVE_HALF_SPACE:
            normal = np.asarray(primitive.direction, dtype=np.float64)
            tangent = np.array([normal[1], -normal[0], 0.0])
            along = sorted(((float((vertices[vertex] - point) @ tangent), vertex) for vertex in on_curve))
            far = 2.0 * region.scale
            if not along:
                if _closure(geometry, point, tolerance)[0]:
                    raise ValueError(f"lattice_fill.layer_seeding structured: the line {primitive.name or index} is on "
                                     "the boundary without a vertex (an open boundary)")
                continue
            for end in (along[0][0] - far, along[-1][0] + far):
                if _closure(geometry, point + end * tangent, tolerance)[0]:
                    raise ValueError(f"lattice_fill.layer_seeding structured: the line {primitive.name or index} "
                                     "reaches the boundary beyond its last vertex (an open boundary)")
            for (start_s, start), (end_s, end) in zip(along[:-1], along[1:]):
                if end_s - start_s <= tolerance:
                    continue
                if _closure(geometry, point + 0.5 * (start_s + end_s) * tangent, tolerance)[0]:
                    faces.append(_Face(primitive=index, kind="line", start_vertex=start, end_vertex=end,
                                       origin=vertices[start].copy(), tangent=tangent, outward=-normal,
                                       length=float(np.linalg.norm(vertices[end] - vertices[start]))))
            continue
        if primitive.kind != PRIMITIVE_CYLINDER:
            raise ValueError("lattice_fill.layer_seeding structured: half-spaces and circles only")
        sign = -1.0 if primitive.fluid_outside else 1.0
        radius = float(primitive.radius)

        def on_circle(angle: float) -> np.ndarray:
            return point + radius * np.array([math.cos(angle), math.sin(angle), 0.0])

        if not on_curve:
            inside = [_closure(geometry, on_circle(2.0 * math.pi * slot / 8.0), tolerance)[0] for slot in range(8)]
            if all(inside):
                faces.append(_Face(primitive=index, kind="circle", origin=point.copy(), radius=radius,
                                   sweep=2.0 * math.pi * sign, radial_sign=sign))
            elif any(inside):
                raise ValueError(f"lattice_fill.layer_seeding structured: the circle {primitive.name or index} is "
                                 "partly on the boundary without a vertex")
            continue
        if len(on_curve) < 2:
            raise ValueError(f"lattice_fill.layer_seeding structured: the circle {primitive.name or index} touches the "
                             "boundary at one vertex only")
        angles = sorted((math.atan2(vertices[vertex][1] - point[1], vertices[vertex][0] - point[0]), vertex)
                        for vertex in on_curve)
        for slot, (angle, vertex) in enumerate(angles):
            next_angle, next_vertex = angles[(slot + 1) % len(angles)]
            extent = (next_angle - angle) % (2.0 * math.pi)
            if extent * radius <= tolerance:
                continue
            if not _closure(geometry, on_circle(angle + 0.5 * extent), tolerance)[0]:
                continue
            if sign > 0.0:     # the fluid inside: counter-clockwise
                faces.append(_Face(primitive=index, kind="arc", start_vertex=vertex, end_vertex=next_vertex,
                                   origin=point.copy(), radius=radius, start_angle=angle, sweep=extent,
                                   radial_sign=sign))
            else:
                faces.append(_Face(primitive=index, kind="arc", start_vertex=next_vertex, end_vertex=vertex,
                                   origin=point.copy(), radius=radius, start_angle=next_angle, sweep=-extent,
                                   radial_sign=sign))
    for vertex in range(len(vertices)):
        incoming = [face for face in faces if face.end_vertex == vertex]
        outgoing = [face for face in faces if face.start_vertex == vertex]
        if len(incoming) != 1 or len(outgoing) != 1:
            raise ValueError(f"lattice_fill.layer_seeding structured: the vertex {_text(vertices[vertex])} ends "
                             f"{len(incoming)} faces and starts {len(outgoing)} (expected one and one)")
    return faces, vertices


def _text(point) -> str:
    return "[" + ", ".join(f"{float(value):.6g}" for value in np.asarray(point)[:2]) + "]"


def _along(pieces: list, positions: np.ndarray) -> np.ndarray:
    """The points at the arc lengths positions along a path of pieces: ("line", start, direction, length) or ("arc",
    centre, radius, start angle, signed sweep)."""
    out = np.zeros((positions.size, 3))
    offset = 0.0
    lengths = [piece[3] if piece[0] == "line" else piece[2] * abs(piece[4]) for piece in pieces]
    for piece, length in zip(pieces, lengths):
        last = piece is pieces[-1]
        rows = np.flatnonzero((positions >= offset) & ((positions < offset + length) | last))
        local = positions[rows] - offset
        if piece[0] == "line":
            out[rows] = piece[1] + local[:, None] * piece[2]
        else:
            angle = piece[3] + np.sign(piece[4]) * local / piece[2]
            out[rows] = piece[1] + piece[2] * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(rows.size)])
        positions = np.where(np.isin(np.arange(positions.size), rows), -np.inf, positions)
        offset += length
    return out


def _face_cell_piece(face: _Face, depth: float, count: int, which: str) -> tuple:
    """The first or the last cell of a face's layer at depth, as a path piece."""
    if face.kind == "line":
        cell = face.length / count
        start = face.origin + face.outward * depth + (0.0 if which == "first" else face.length - cell) * face.tangent
        return ("line", start, face.tangent, cell)
    radius = face.radius + face.radial_sign * depth
    step = face.sweep / count
    angle = face.start_angle + (0.0 if which == "first" else step * (count - 1))
    return ("arc", face.origin, radius, angle, step)


def structured_layers(region: AnalyticRegion, faces=None, vertices=None) -> tuple:
    """Step 1'' of the module comment: (positions (W, 3), layers (W,), pieces (W,), structure) of every layer."""
    from experiment.v7.utils.wall_geometry_v7 import _round_half_up
    if faces is None:
        faces, vertices = structured_boundary(region)
    spacing = region.spacing
    depths = layer_depths(spacing, region.support)
    parts, layer_ids, piece_ids = [], [], []
    corners = []
    for vertex_index, vertex in enumerate(vertices):
        incoming = next(index for index, face in enumerate(faces) if face.end_vertex == vertex_index)
        outgoing = next(index for index, face in enumerate(faces) if face.start_vertex == vertex_index)
        first, second = faces[incoming].outward_at(vertex), faces[outgoing].outward_at(vertex)
        turn = float(first[0] * second[1] - first[1] * second[0])
        theta = math.acos(min(1.0, max(-1.0, float(first @ second))))
        if turn < -STRUCTURED_TOLERANCE:
            raise ValueError(f"lattice_fill.layer_seeding structured: the vertex {_text(vertex)} is a reflex corner of "
                             "the fluid (not supported)")
        corners.append((vertex_index, incoming, outgoing, math.atan2(first[1], first[0]), theta))
    for layer, depth in enumerate(depths):
        counts = {}
        for face_index, face in enumerate(faces):
            if face.kind == "circle":
                # the fitted walls' ring (wall_geometry_v7._cylinder_candidates, 2-D), the same arithmetic
                radius = face.radius + face.radial_sign * depth
                if radius < spacing:
                    continue
                count = _round_half_up(2.0 * math.pi * radius / spacing)
                angles = 2.0 * math.pi * np.arange(count, dtype=np.float64) / count
                first_axis, second_axis = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
                ring = radius * (np.outer(np.cos(angles), first_axis) + np.outer(np.sin(angles), second_axis))
                points = (face.origin + ring[None, :, :] + np.zeros(1)[:, None, None] * np.zeros(3)).reshape(-1, 3)
                points[:, 2] = 0.0
            else:
                count, cell = face.cells(depth, spacing)
                if count < 2:
                    raise ValueError(f"lattice_fill.layer_seeding structured: a face of primitive {face.primitive} is "
                                     f"{count} cell long in layer {layer} (two at least)")
                middles = (np.arange(count, dtype=np.float64) + 0.5)
                if face.kind == "line":
                    points = (face.origin + face.outward * depth)[None, :] + (middles * cell)[:, None] * face.tangent
                else:
                    radius = face.radius + face.radial_sign * depth
                    angle = face.start_angle + middles * (face.sweep / count)
                    points = face.origin + radius * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(count)])
                # the end cells go to the corner pieces
                points = points[1:-1]
            counts[face_index] = count
            parts.append(points)
            piece_ids.append(np.full(points.shape[0], face_index, dtype=np.int64))
        for vertex_index, incoming, outgoing, start_angle, theta in corners:
            vertex = vertices[vertex_index]
            path = [_face_cell_piece(faces[incoming], depth, counts[incoming], "last"),
                    ("arc", vertex, depth, start_angle, theta),
                    _face_cell_piece(faces[outgoing], depth, counts[outgoing], "first")]
            length = sum(piece[3] if piece[0] == "line" else piece[2] * abs(piece[4]) for piece in path)
            count = max(_round_half_up(length / spacing), 1)
            points = _along(path, (np.arange(count, dtype=np.float64) + 0.5) * (length / count))
            parts.append(points)
            piece_ids.append(np.full(count, -(vertex_index + 1), dtype=np.int64))
        layer_ids.append(np.full(sum(part.shape[0] for part in parts) - sum(ids.size for ids in layer_ids), layer,
                                 dtype=np.int64))
    positions = np.concatenate(parts) if parts else np.zeros((0, 3))
    positions[:, 2] = 0.0
    structure = {"faces": [{"primitive": face.primitive, "kind": face.kind, "start_vertex": face.start_vertex,
                            "end_vertex": face.end_vertex,
                            "length": face.length if face.kind == "line" else face.radius * abs(face.sweep)}
                           for face in faces],
                 "vertices": [[float(value) for value in vertex[:2]] for vertex in vertices],
                 "corner_degrees": [math.degrees(theta) for _, _, _, _, theta in corners]}
    return positions, np.concatenate(layer_ids), np.concatenate(piece_ids), structure


def layered_walls(region: AnalyticRegion, lattice: np.ndarray, sigma: np.ndarray, corner: str,
                  max_iterations: int = LAYER_MAX_ITERATIONS, log=None, count_correction: bool = False,
                  seeding: str = "lattice", rotation: np.ndarray | None = None,
                  relaxation: str = "joint") -> LayeredWalls:
    """The layered walls from the fill's lattice points and their sigma (wall_geometry_v7.lattice_fill)."""
    from experiment.v7.utils.wall_geometry_v7 import _greedy_unique
    if corner not in LAYER_CORNERS:
        raise ValueError(f"lattice_fill.layer_corner: {corner!r}, expected one of {', '.join(LAYER_CORNERS)}")
    if seeding not in LAYER_SEEDINGS:
        raise ValueError(f"lattice_fill.layer_seeding: {seeding!r}, expected one of {', '.join(LAYER_SEEDINGS)}")
    if relaxation not in LAYER_RELAXATIONS:
        raise ValueError(f"lattice_fill.layer_relaxation: {relaxation!r}, expected one of {', '.join(LAYER_RELAXATIONS)}")
    started = time.perf_counter()
    spacing, support, dimension = region.spacing, region.support, region.dimension
    depths = layer_depths(spacing, support)
    if seeding == "structured":
        if corner != "round" or count_correction or relaxation != "joint":
            raise ValueError("lattice_fill.layer_seeding structured: layer_corner round, no layer_count_correction, no "
                             "layer_relaxation (the layout is not relaxed)")
        positions, layers, pieces, structure = structured_layers(region)
        order = np.argsort(layers, kind="stable")
        record = LayeredWalls(positions=positions[order], layers=layers[order], corner=corner,
                              layer_count=int(depths.size), seeds=int(positions.shape[0]), removed_duplicate=0,
                              converged=True, seeding="structured", pieces=pieces[order], structure=structure)
        record.seconds_seed = time.perf_counter() - started
        return _finish_layers(region, record, depths, max_iterations, log, count_correction)
    if seeding == "poisson":
        positions, layers, candidates, samples, sample_layers, parents = poisson_seeds(
            region, lattice, sigma, np.eye(3) if rotation is None else rotation, corner, return_candidates=True)
        record = LayeredWalls(positions=positions, layers=layers, corner=corner, layer_count=int(depths.size),
                              seeds=candidates, removed_duplicate=candidates - int(positions.shape[0]),
                              seeding="poisson", minimum_distance=POISSON_MINIMUM_DISTANCE[dimension],
                              relaxation=relaxation, samples=samples.astype(np.float32),
                              sample_layers=sample_layers.astype(np.int16), sample_parents=parents,
                              sample_rotation=np.eye(3) if rotation is None else np.asarray(rotation))
        record.seconds_seed = time.perf_counter() - started
        return _finish_layers(region, record, depths, max_iterations, log, count_correction)
    # the band: sigma is the true signed distance where min_k sigma_k > -h and min_k sigma_k elsewhere (lattice_fill);
    # the sharp depth (<= the distance) is < h up to 3 h from the wall at every corner wider than ~39 degrees
    candidates = np.flatnonzero((sigma < -region.tolerance) & (sigma > -SEED_BAND_SUPPORTS * support))
    depth = region.depth(lattice[candidates], corner)
    layer = np.floor(depth / spacing + 1e-12).astype(np.int64)
    keep = (layer >= 0) & (layer < depths.size)
    seeds, layer = lattice[candidates[keep]], layer[keep]
    order = np.argsort(layer, kind="stable")
    seeds, layer = seeds[order], layer[order]
    projected_started = time.perf_counter()
    positions = region.project_to_layer(seeds, depths[layer], corner)
    projection_seconds = time.perf_counter() - projected_started
    accepted = _greedy_unique(positions, LAYER_DEDUPE * spacing, dimension)
    record = LayeredWalls(positions=positions[accepted], layers=layer[accepted], corner=corner,
                          layer_count=int(depths.size), seeds=int(seeds.shape[0]),
                          removed_duplicate=int((~accepted).sum()), relaxation=relaxation)
    record.seconds_seed = time.perf_counter() - started
    record.seconds_projection = projection_seconds
    return _finish_layers(region, record, depths, max_iterations, log, count_correction)


def _finish_layers(region: AnalyticRegion, record: LayeredWalls, depths: np.ndarray, max_iterations: int, log,
                   count_correction: bool) -> LayeredWalls:
    """Steps 3, 3b and 4 of the module comment on the seeds in record (structured: step 4 only)."""
    dimension, support = region.dimension, region.support
    if record.seeding != "structured":
        _relax_layers(region, record, depths, max_iterations, log)
    if count_correction:
        if dimension != 2:
            raise ValueError("lattice_fill.layer_count_correction on: 2-D only")
        record.iterations_first, record.converged_first = record.iterations, record.converged
        if _correct_layer_counts(region, record, depths):
            seconds_relax, history = record.seconds_relax, list(record.step_rms_history)
            record.converged = False
            record.step_rms_history = []
            _relax_layers(region, record, depths, max_iterations, log)
            record.seconds_relax += seconds_relax
            record.step_rms_history = history + record.step_rms_history
    # the wall store keeps only walls closer than h to Omega (case_loader_v7); the sharp layers' corners reach farther
    distance = -region.sigma(record.positions)
    near = distance < support - region.tolerance
    record.removed_deep = int((~near).sum())
    record.positions, record.layers = record.positions[near], record.layers[near]
    if record.pieces is not None:
        record.pieces = record.pieces[near]
    return record


def layer_loops(positions: np.ndarray, layers: np.ndarray, layer: int, spacing: float) -> list:
    """2-D: the loops of one layer, each as (rows in angle order about the loop's mean point, the spacings along that
    order: row i to row i + 1, the last to the first). Points closer than LAYER_LOOP_LINK dx are one loop."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    rows = np.flatnonzero(layers == layer)
    if rows.size == 0:
        return []
    pairs = cKDTree(positions[rows, :2]).query_pairs(LAYER_LOOP_LINK * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(rows.size, rows.size))
    count, labels = connected_components(graph, directed=False)
    loops = []
    for label in range(count):
        members = rows[labels == label]
        relative = positions[members, :2] - positions[members, :2].mean(axis=0)
        ordered = members[np.argsort(np.arctan2(relative[:, 1], relative[:, 0]), kind="stable")]
        points = positions[ordered, :2]
        spacings = np.sqrt(((np.roll(points, -1, axis=0) - points) ** 2).sum(axis=1))
        loops.append((ordered, spacings))
    return loops


def _correct_layer_counts(region: AnalyticRegion, record: LayeredWalls, depths: np.ndarray) -> bool:
    """Step 3b of the module comment; True when a loop's count changed."""
    spacing, positions, layers = region.spacing, record.positions, record.layers
    keep = np.ones(positions.shape[0], dtype=bool)
    added_positions, added_layers = [], []
    changed = False
    for layer in range(depths.size):
        for ordered, spacings in layer_loops(positions, layers, layer, spacing):
            count = int(ordered.size)
            length = float(spacings.sum())
            entry = {"layer": layer, "count_before": count, "count_after": count, "length_over_dx": length / spacing,
                     "mean_spacing_before": length / count / spacing if count else 0.0, "closed": True}
            record.count_corrections.append(entry)
            if count < 3 or float(spacings.max()) > LAYER_LOOP_GAP_LIMIT * spacing:
                entry["closed"] = False
                continue
            if abs(length / count / spacing - 1.0) <= LAYER_COUNT_DEVIATION:
                continue
            target = int(round(length / spacing))
            loop = [positions[row].copy() for row in ordered]
            while len(loop) != target:
                points = np.asarray(loop)
                gaps = np.sqrt(((np.roll(points[:, :2], -1, axis=0) - points[:, :2]) ** 2).sum(axis=1))
                if len(loop) < target:
                    index = int(np.argmax(gaps))
                    middle = 0.5 * (points[index] + points[(index + 1) % len(loop)])
                    loop.insert(index + 1, region.project_to_layer(middle[None, :], depths[layer], record.corner)[0])
                else:
                    index = int(np.argmin(gaps))
                    following = (index + 1) % len(loop)
                    # of the closest pair, drop the one whose other spacing is smaller
                    loop.pop(index if gaps[index - 1] <= gaps[following] else following)
            entry["count_after"] = target
            keep[ordered] = False
            added_positions.append(np.asarray(loop))
            added_layers.append(np.full(target, layer, dtype=layers.dtype))
            changed = True
    if changed:
        new_positions = np.concatenate([positions[keep]] + added_positions)
        new_layers = np.concatenate([layers[keep]] + added_layers)
        order = np.argsort(new_layers, kind="stable")
        record.positions, record.layers = new_positions[order], new_layers[order]
    return changed


def _relax_layers(region: AnalyticRegion, record: LayeredWalls, depths: np.ndarray, max_iterations: int, log) -> None:
    """The relaxation (step 3 of the module comment). The pair sums run on the GPU (wall_layer_relax.comp, Vulkan
    device V7_FLUID_RELAX_DEVICE, default 0); DIAGNOSTIC V7_LAYER_RELAX_ENGINE=numpy sums them on the host (float64,
    another result)."""
    started = time.perf_counter()
    spacing, dimension, corner = region.spacing, region.dimension, record.corner
    positions = record.positions
    start = positions.copy()
    layer_depth = depths[record.layers]
    cutoff = LAYER_CUTOFF * spacing
    skin = LAYER_SKIN * spacing
    limit = LAYER_STEP_LIMIT * spacing
    count = positions.shape[0]
    engine = os.environ.get("V7_LAYER_RELAX_ENGINE", "gpu")
    # phase 2 round 4: layer_relaxation per_layer = the pairs of one layer only (round 1's DIAGNOSTIC switch, which
    # stays: V7_LAYER_SAME_ONLY=1 does the same to a joint relaxation)
    same_only = 1 if record.relaxation == "per_layer" else int(os.environ.get("V7_LAYER_SAME_ONLY", "0"))
    state = {"since": None, "owner": None}
    timing = {"sort": 0.0, "forces": 0.0, "projection": 0.0}
    kernel = None
    if count == 0:
        return
    if engine == "gpu":
        from experiment.v7.utils.fluid_relax_v7 import RelaxKernel
        cell_size = cutoff + skin
        lower = positions.min(axis=0) - 3.0 * cell_size
        upper = positions.max(axis=0) + 3.0 * cell_size
        grid = np.maximum(np.ceil((upper - lower) / cell_size).astype(np.int64), 1)
        if dimension == 2:
            grid[2] = 1
        cells = int(grid.prod())
        constants = [(0, "u", dimension), (1, "f", cutoff), (2, "u", int(grid[0])), (3, "u", int(grid[1])),
                     (4, "u", int(grid[2])), (5, "f", cell_size), (6, "f", float(lower[0])), (7, "f", float(lower[1])),
                     (8, "f", float(lower[2])), (9, "u", same_only)]   # 1 = the pairs of one layer only
        kernel = RelaxKernel(int(os.environ.get("V7_FLUID_RELAX_DEVICE", "0")), count, cells, count, constants,
                             shader_name="wall_layer_relax.comp.spv")

    def cell_keys(points: np.ndarray) -> np.ndarray:
        index = np.clip(np.floor((points - lower) / cell_size).astype(np.int64), 0, grid - 1)
        if dimension == 2:
            index[:, 2] = 0
        return (index[:, 0] * grid[1] + index[:, 1]) * grid[2] + index[:, 2]

    def rebuild() -> None:
        sort_started = time.perf_counter()
        if engine == "gpu":
            keys = cell_keys(positions)
            order = np.argsort(keys, kind="stable")
            slot_of = np.empty(count, dtype=np.uint32)
            slot_of[order] = np.arange(count, dtype=np.uint32)
            kernel.write("cell_start", np.searchsorted(keys[order], np.arange(cells + 1)).astype(np.uint32))
            kernel.write("self_index", slot_of)
            kernel.write("parameters", np.array([count, 0, 0, 0], dtype=np.uint32))
            state["slot_of"] = slot_of
            state["packed"] = np.zeros((count, 4), dtype=np.float32)
            state["packed"][slot_of, 3] = record.layers.astype(np.float32)
        else:
            from scipy.spatial import cKDTree
            state["pairs"] = cKDTree(positions[:, :dimension]).query_pairs(cutoff + skin, output_type="ndarray")
            if same_only:
                pairs = state["pairs"]
                state["pairs"] = pairs[record.layers[pairs[:, 0]] == record.layers[pairs[:, 1]]]
        state["since"] = np.zeros_like(positions)
        state["owner"] = region.layer_plan(positions, layer_depth, corner)
        record.pair_builds += 1
        timing["sort"] += time.perf_counter() - sort_started

    def forces() -> np.ndarray:
        forces_started = time.perf_counter()
        if engine == "gpu":
            packed = state["packed"]
            packed[state["slot_of"], :3] = positions
            kernel.write("particles", packed)
            kernel.dispatch(count)
            out = kernel.read_result(count)[:, :3].astype(np.float64)
        else:
            pairs = state["pairs"]
            first, second = pairs[:, 0], pairs[:, 1]
            difference = positions[first] - positions[second]
            distance = np.sqrt((difference * difference).sum(axis=1))
            weight = np.where(distance < cutoff, (1.0 - distance / cutoff) ** 2 / np.maximum(distance, 1e-300), 0.0)
            push = difference * weight[:, None]
            out = np.zeros_like(positions)
            for axis in range(dimension):
                out[:, axis] = (np.bincount(first, weights=push[:, axis], minlength=count)
                                - np.bincount(second, weights=push[:, axis], minlength=count))
        timing["forces"] += time.perf_counter() - forces_started
        return out

    try:
        for iteration in range(1, max_iterations + 1):
            if state["since"] is None or float(np.sqrt((state["since"] ** 2).sum(axis=1)).max()) > 0.5 * skin:
                rebuild()
            step = LAYER_GAIN * spacing * forces()
            if dimension == 2:
                step[:, 2] = 0.0
            length = np.sqrt((step * step).sum(axis=1))
            step *= np.minimum(1.0, limit / np.maximum(length, 1e-300))[:, None]
            projection_started = time.perf_counter()
            moved = region.project_planned(positions + step, layer_depth, corner, state["owner"])
            timing["projection"] += time.perf_counter() - projection_started
            actual = moved - positions
            state["since"] += actual
            positions = moved
            rms = float(np.sqrt((actual * actual).sum(axis=1).mean()) / spacing)
            record.step_rms_history.append(rms)
            record.iterations = iteration
            if log is not None and (iteration == 1 or iteration % 50 == 0):
                log(f"[wall_layers] iteration {iteration}: step rms {rms:.3e} dx")
            if rms < LAYER_TOLERANCE:
                record.converged = True
                break
    finally:
        if kernel is not None:
            kernel.close()
    record.positions = positions
    record.displacement_maximum = float(np.sqrt(((positions - start) ** 2).sum(axis=1)).max() / spacing)
    record.seconds_relax = time.perf_counter() - started
    record.seconds_projection += timing["projection"]
    record.timing = dict(timing, engine=engine)
