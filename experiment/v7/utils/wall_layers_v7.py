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
LAYER_SEEDINGS = ("lattice", "poisson")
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
                  jitter: float = POISSON_JITTER) -> tuple:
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
    return projected[accepted][order], layer[accepted][order], int(projected.shape[0])


def layered_walls(region: AnalyticRegion, lattice: np.ndarray, sigma: np.ndarray, corner: str,
                  max_iterations: int = LAYER_MAX_ITERATIONS, log=None, count_correction: bool = False,
                  seeding: str = "lattice", rotation: np.ndarray | None = None) -> LayeredWalls:
    """The layered walls from the fill's lattice points and their sigma (wall_geometry_v7.lattice_fill)."""
    from experiment.v7.utils.wall_geometry_v7 import _greedy_unique
    if corner not in LAYER_CORNERS:
        raise ValueError(f"lattice_fill.layer_corner: {corner!r}, expected one of {', '.join(LAYER_CORNERS)}")
    if seeding not in LAYER_SEEDINGS:
        raise ValueError(f"lattice_fill.layer_seeding: {seeding!r}, expected one of {', '.join(LAYER_SEEDINGS)}")
    started = time.perf_counter()
    spacing, support, dimension = region.spacing, region.support, region.dimension
    depths = layer_depths(spacing, support)
    if seeding == "poisson":
        positions, layers, candidates = poisson_seeds(region, lattice, sigma, np.eye(3) if rotation is None else rotation,
                                                      corner)
        record = LayeredWalls(positions=positions, layers=layers, corner=corner, layer_count=int(depths.size),
                              seeds=candidates, removed_duplicate=candidates - int(positions.shape[0]),
                              seeding="poisson", minimum_distance=POISSON_MINIMUM_DISTANCE[dimension])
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
                          removed_duplicate=int((~accepted).sum()))
    record.seconds_seed = time.perf_counter() - started
    record.seconds_projection = projection_seconds
    return _finish_layers(region, record, depths, max_iterations, log, count_correction)


def _finish_layers(region: AnalyticRegion, record: LayeredWalls, depths: np.ndarray, max_iterations: int, log,
                   count_correction: bool) -> LayeredWalls:
    """Steps 3, 3b and 4 of the module comment on the seeds in record."""
    dimension, support = region.dimension, region.support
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
                     (8, "f", float(lower[2])), (9, "u", int(os.environ.get("V7_LAYER_SAME_ONLY", "0")))]   # DIAGNOSTIC: 1 = pairs of one layer only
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
