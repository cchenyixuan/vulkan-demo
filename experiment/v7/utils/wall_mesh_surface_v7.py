"""
wall_mesh_surface_v7.py - exact geometric queries on the surface that bounds the fluid region when that surface is a
triangle mesh (3-D) or a set of closed polylines (2-D): general geometry phase 2, the triangle meshes. Host only,
float64, numpy and scipy; no Vulkan import and no prints (every function returns its data, the caller prints).

Convention, used everywhere: the normal of an element points OUT of the fluid.
    3-D  the triangle (v0, v1, v2) has the normal (v1 - v0) x (v2 - v0);
    2-D  the segment v0 -> v1 has the fluid on its LEFT, so its outward normal is (t_y, -t_x, 0), t the unit tangent
         (the outer boundary of a fluid region runs counter-clockwise, the boundary of a solid island inside the
         fluid runs clockwise).
With it the divergence-theorem volume of the fluid region (3-D: the sum of det(v0, v1, v2) / 6; 2-D: the shoelace
area) is positive, and the signed distance sigma(x) is POSITIVE in the fluid, negative in the solid.

What lives here:
  - load_mesh: OBJ files (faces in 3-D, `l` polylines in 2-D, the groups of `g` / `o`) and STL files (binary and
    ASCII, 3-D) into one MeshSurface: the vertices of all the files welded, a body id per element, the files that
    describe a solid body (fluid: outside) reversed;
  - MeshSurface.check (closed, orientation, degenerate elements, volume, edge lengths, components; it never raises,
    the caller decides), volume, bounds;
  - MeshSurface.nearest: the exact closest point of the surface with the element, the feature it lies on (the
    interior of the element, an edge, a vertex) and the pseudonormal of that feature (the face normal; the sum of the
    adjacent face normals on an edge; the angle-weighted sum of the incident face normals at a vertex), and
    signed_distance from it, -sign((p - closest) . pseudonormal) |p - closest|;
  - the feature edges (3-D: the edges whose two triangles meet at more than an angle; 2-D: the corners), with the
    angle measured through the fluid, feature_distance to them, and junction_bodies: the closest features that
    elements of different bodies share.

The search (built once at the first query, kept): every element whose longest edge exceeds acceleration_length is cut
into search elements no longer than it (a parent element index is kept), so every search element has a bounded radius
(the largest distance from its centroid to its corners; r_max the largest of them). A cKDTree holds the centroids.
For a point: the exact distance to the element of the nearest centroid is an upper bound d1 of the distance; an
element at a smaller distance has a search element with its centroid within d1 + r_max, so the search elements whose
centroid lies in that ball are the candidates (their number from a ball query; the candidates themselves from a
k-nearest query, which returns flat arrays: the points are taken in the order of their candidate count). A candidate
is dropped when a lower bound of its distance (the distance to the disc of its radius in its plane; for a segment the
distance to the search segment) exceeds d1; the exact point-triangle (Ericson's regions) or point-segment distance to
the parent elements of the others decides, the lowest element id on a tie.
  Memory: the points go through in passes of POINTS_PER_PASS and the (point, neighbor) pairs in chunks of
  PAIRS_PER_CHUNK, whatever the number of points.
  Threads: the tree's queries run on `workers` threads; the arithmetic of a chunk runs in blocks of PAIRS_PER_BLOCK
  pairs on a pool of POOL_WORKERS threads (numpy releases the interpreter lock; more threads did not help).
  The result of a point does not depend on the passes, the chunks, the threads or acceleration_length.

The cost of a point grows with its number of candidates, about 9 d / L + 3 for a point at the distance d of a mesh
with elements of size L: points far from a fine mesh are expensive (and a point at the same distance of a whole
curved wall, the centre of a sphere, has every element as a candidate). distance_bound (one nearest-centroid query)
lets the caller leave such points out.
"""

from __future__ import annotations

import concurrent.futures
import os
import pathlib
import re
import struct
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# the features of NearestOnMesh.feature
FEATURE_INTERIOR = 0
FEATURE_EDGE = 1
FEATURE_VERTEX = 2

# vertices closer than this times the bounding-box diagonal become one vertex at load
WELD_TOLERANCE = 1e-12
# the largest |z| of a 2-D file
PLANAR_TOLERANCE = 1e-12
# a triangle is degenerate when twice its area is below this times its longest edge squared, a segment when its
# length is below this times the bounding-box diagonal
DEGENERATE_TOLERANCE = 1e-12
# the automatic acceleration length: the larger of the median edge length and the bounding-box diagonal over this
ACCELERATION_DIAGONAL_FRACTION = 64.0
# the search: points per pass (the working arrays of a pass have one row per point), points per task of an exact
# evaluation, (point, neighbor) pairs per chunk (one k-nearest query) and per block (one task of the lower bounds
# and the exact distances inside a chunk), the leaf size of the tree; the threads of the tree's queries with
# workers = -1 (the cores, at most MAXIMUM_WORKERS) and the threads of the arithmetic (at most POOL_WORKERS: measured
# on 32 cores, 4 to 6 are the fastest, more are slower)
POINTS_PER_PASS = 1048576
POINTS_PER_TASK = 16384
PAIRS_PER_CHUNK = 4194304
PAIRS_PER_BLOCK = 65536
TREE_LEAF_SIZE = 32
MAXIMUM_WORKERS = 32
POOL_WORKERS = 4
# the relative safety of the search's bounds (the radius of the search elements, the candidate ball, the lower
# bound test): far above the rounding of a distance, far below anything that would add candidates
SEARCH_SAFETY = 1e-9
# the digits lost in (squared centroid distance - squared axial distance) of the lower bound, as a fraction of the
# squared centroid distance
CANCELLATION_ALLOWANCE = 1e-14

ENTRY_KEYS = ("file", "fluid", "body", "groups")
STL_RECORD = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])

# the regions of the closest point on an element: its interior, the edges ab, bc, ca (the local edges 0, 1, 2 of a
# triangle), the corners a, b, c
REGION_INTERIOR = 0
REGION_EDGE_AB = 1
REGION_EDGE_BC = 2
REGION_EDGE_CA = 3
REGION_VERTEX_A = 4
REGION_VERTEX_B = 5
REGION_VERTEX_C = 6


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------

def _row_dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The dot product of the matching rows of two (M, 3) arrays."""
    return np.einsum("ij,ij->i", first, second)


def _row_norm(vectors: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", vectors, vectors))


def _normalized(vectors: np.ndarray) -> np.ndarray:
    """The rows scaled to unit length; a zero row stays zero."""
    length = _row_norm(vectors)
    result = np.zeros_like(vectors)
    np.divide(vectors, length[:, None], out=result, where=length[:, None] > 0.0)
    return result


def _incidence(keys: np.ndarray, size: int):
    """The items of every key, as (start (size + 1,), order): the items of the key k are order[start[k]:start[k + 1]],
    in their original order."""
    order = np.argsort(keys, kind="stable")
    start = np.zeros(size + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys, minlength=size), out=start[1:])
    return start, order


def _group_extrema(start: np.ndarray, values: np.ndarray):
    """The smallest and the largest value of every group of _incidence (values already in the groups' order); 0 for
    an empty group."""
    size = len(start) - 1
    lowest = np.zeros(size, dtype=values.dtype)
    highest = np.zeros(size, dtype=values.dtype)
    filled = np.flatnonzero(start[1:] > start[:-1])
    if filled.size:
        lowest[filled] = np.minimum.reduceat(values, start[:-1][filled])
        highest[filled] = np.maximum.reduceat(values, start[:-1][filled])
    return lowest, highest


# ---------------------------------------------------------------------------------------------------------------
# the exact closest points
# ---------------------------------------------------------------------------------------------------------------

def _closest_point_on_triangles(points: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray,
                                corner_c: np.ndarray, unit_normal: np.ndarray):
    """The closest point of the triangle (a, b, c) of every row to the point of that row (Ericson, Real-Time
    Collision Detection 5.1.5: the Voronoi region of the point decides), all arrays (M, 3). In the interior region
    the point is projected on the plane with the triangle's unit normal (exact to rounding whatever the shape of the
    triangle); a closest point that is a corner is that corner bit for bit. Returns (closest (M, 3), region (M,)
    int8, REGION_*)."""
    edge_ab = corner_b - corner_a
    edge_ac = corner_c - corner_a
    from_a = points - corner_a
    from_b = points - corner_b
    from_c = points - corner_c
    ab_from_a = _row_dot(edge_ab, from_a)                # Ericson's d1 ... d6
    ac_from_a = _row_dot(edge_ac, from_a)
    ab_from_b = _row_dot(edge_ab, from_b)
    ac_from_b = _row_dot(edge_ac, from_b)
    ab_from_c = _row_dot(edge_ab, from_c)
    ac_from_c = _row_dot(edge_ac, from_c)
    weight_a = ab_from_b * ac_from_c - ab_from_c * ac_from_b            # <= 0 on the far side of the edge bc
    weight_b = ab_from_c * ac_from_a - ab_from_a * ac_from_c            # <= 0 on the far side of the edge ca
    weight_c = ab_from_a * ac_from_b - ab_from_b * ac_from_a            # <= 0 on the far side of the edge ab
    along_bc = ac_from_b - ab_from_b
    back_bc = ab_from_c - ac_from_c

    # the first region that matches in Ericson's order (a, b, ab, c, ca, bc) wins: written in the reverse order
    region = np.zeros(len(points), dtype=np.int8)
    region[(weight_a <= 0.0) & (along_bc >= 0.0) & (back_bc >= 0.0)] = REGION_EDGE_BC
    region[(weight_b <= 0.0) & (ac_from_a >= 0.0) & (ac_from_c <= 0.0)] = REGION_EDGE_CA
    region[(ac_from_c >= 0.0) & (ab_from_c <= ac_from_c)] = REGION_VERTEX_C
    region[(weight_c <= 0.0) & (ab_from_a >= 0.0) & (ab_from_b <= 0.0)] = REGION_EDGE_AB
    region[(ab_from_b >= 0.0) & (ac_from_b <= ab_from_b)] = REGION_VERTEX_B
    region[(ab_from_a <= 0.0) & (ac_from_a <= 0.0)] = REGION_VERTEX_A

    closest = points - _row_dot(from_a, unit_normal)[:, None] * unit_normal
    edge_rows = (
        (REGION_EDGE_AB, ab_from_a, ab_from_a - ab_from_b, corner_a, corner_b, REGION_VERTEX_A, REGION_VERTEX_B),
        (REGION_EDGE_BC, along_bc, along_bc + back_bc, corner_b, corner_c, REGION_VERTEX_B, REGION_VERTEX_C),
        (REGION_EDGE_CA, ac_from_a, ac_from_a - ac_from_c, corner_a, corner_c, REGION_VERTEX_A, REGION_VERTEX_C))
    for code, numerator, denominator, corner_start, corner_end, code_start, code_end in edge_rows:
        rows = np.flatnonzero(region == code)
        if rows.size == 0:
            continue
        parameter = np.zeros(rows.size)
        np.divide(numerator[rows], denominator[rows], out=parameter, where=denominator[rows] > 0.0)
        start = corner_start[rows]
        closest[rows] = start + parameter[:, None] * (corner_end[rows] - start)
        region[rows[parameter <= 0.0]] = code_start         # the end of the edge: the closest point is a corner
        region[rows[parameter >= 1.0]] = code_end
    for code, corner in ((REGION_VERTEX_A, corner_a), (REGION_VERTEX_B, corner_b), (REGION_VERTEX_C, corner_c)):
        rows = np.flatnonzero(region == code)
        if rows.size:
            closest[rows] = corner[rows]
    return closest, region


def _closest_point_on_segments(points: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray):
    """The closest point of the segment (a, b) of every row to the point of that row, all arrays (M, 3). Returns
    (closest (M, 3), region (M,) int8: REGION_INTERIOR, REGION_VERTEX_A or REGION_VERTEX_B); a closest point that
    is an end is that end bit for bit."""
    edge = corner_b - corner_a
    parameter = _row_dot(points - corner_a, edge) / _row_dot(edge, edge)
    region = np.zeros(len(points), dtype=np.int8)
    at_start = parameter <= 0.0
    at_end = parameter >= 1.0
    region[at_start] = REGION_VERTEX_A
    region[at_end] = REGION_VERTEX_B
    closest = corner_a + parameter[:, None] * edge
    closest[at_start] = corner_a[at_start]
    closest[at_end] = corner_b[at_end]
    return closest, region


# ---------------------------------------------------------------------------------------------------------------
# the search structure
# ---------------------------------------------------------------------------------------------------------------

def _subdivide_triangles(corners: np.ndarray, acceleration_length: float):
    """Triangles (P, 3, 3) cut until no edge exceeds acceleration_length: a triangle whose longest edge is too long is
    cut in two at the middle of that edge (the pieces tile it exactly; a long thin triangle is cut along its length
    only). Returns (search corners (S, 3, 3), parent (S,))."""
    finished_corners, finished_parent = [corners[:0]], [np.zeros(0, dtype=np.int64)]
    parent = np.arange(len(corners), dtype=np.int64)
    while len(corners):
        edge_lengths = np.stack([_row_norm(corners[:, 1] - corners[:, 0]), _row_norm(corners[:, 2] - corners[:, 1]),
                                 _row_norm(corners[:, 0] - corners[:, 2])], axis=1)
        longest = np.argmax(edge_lengths, axis=1)
        too_long = edge_lengths[np.arange(len(corners)), longest] > acceleration_length * (1.0 + SEARCH_SAFETY)
        finished_corners.append(corners[~too_long])
        finished_parent.append(parent[~too_long])
        corners, parent, longest = corners[too_long], parent[too_long], longest[too_long]
        if len(corners) == 0:
            break
        rows = np.arange(len(corners))
        start = corners[rows, longest]                       # the longest edge runs start -> end
        end = corners[rows, (longest + 1) % 3]
        opposite = corners[rows, (longest + 2) % 3]
        middle = 0.5 * (start + end)
        corners = np.concatenate([np.stack([start, middle, opposite], axis=1),
                                  np.stack([middle, end, opposite], axis=1)])
        parent = np.concatenate([parent, parent])
    return np.concatenate(finished_corners), np.concatenate(finished_parent)


def _subdivide_segments(corners: np.ndarray, acceleration_length: float):
    """Segments (P, 2, 3) cut into equal pieces no longer than acceleration_length. Returns (search corners
    (S, 2, 3), parent (S,))."""
    length = _row_norm(corners[:, 1] - corners[:, 0])
    pieces = np.maximum(np.ceil(length / (acceleration_length * (1.0 + SEARCH_SAFETY))), 1.0).astype(np.int64)
    parent = np.repeat(np.arange(len(corners), dtype=np.int64), pieces)
    first = np.cumsum(pieces) - pieces
    piece = np.arange(len(parent), dtype=np.int64) - first[parent]
    count = pieces[parent].astype(np.float64)
    start = corners[parent, 0]
    edge = corners[parent, 1] - start
    search_corners = np.stack([start + (piece / count)[:, None] * edge,
                               start + ((piece + 1) / count)[:, None] * edge], axis=1)
    whole = pieces[parent] == 1                              # an uncut segment keeps its corners bit for bit
    search_corners[whole] = corners[parent[whole]]
    return search_corners, parent


class _ElementSearch:
    """The nearest-element search of a set of triangles or segments (the module docstring's "the search"): the
    surface's elements, or the feature edges of a 3-D surface. corners (P, nodes, 3), nodes 3 or 2; normals (P, 3)
    the unit normals of the triangles (None for segments). Indices are rows of corners."""

    def __init__(self, corners: np.ndarray, normals: Optional[np.ndarray], acceleration_length: float):
        self.node_count = corners.shape[1]
        self.parent_count = corners.shape[0]
        self.acceleration_length = float(acceleration_length)
        self.corner_a = np.ascontiguousarray(corners[:, 0])
        self.corner_b = np.ascontiguousarray(corners[:, 1])
        self.corner_c = np.ascontiguousarray(corners[:, 2]) if self.node_count == 3 else None
        self.parent_normal = None if normals is None else np.ascontiguousarray(normals)
        if self.node_count == 3:
            search_corners, self.search_parent = _subdivide_triangles(corners, self.acceleration_length)
            axis = self.parent_normal[self.search_parent]
        else:
            search_corners, self.search_parent = _subdivide_segments(corners, self.acceleration_length)
            axis = _normalized(search_corners[:, 1] - search_corners[:, 0])
        self.search_count = len(self.search_parent)
        self.subdivided = self.search_count > self.parent_count
        centroid = search_corners.mean(axis=1)
        radius = np.sqrt(((search_corners - centroid[:, None, :]) ** 2).sum(axis=2)).max(axis=1)
        radius = radius * (1.0 + SEARCH_SAFETY)
        self.radius_maximum = float(radius.max()) if self.search_count else 0.0
        # one row per search element for the lower bound of its distance: the axis (a triangle's normal, a
        # segment's direction), the axis coordinate of the centroid, the radius
        self.bound_rows = np.column_stack([axis, _row_dot(axis, centroid), radius])
        scale = float(np.abs(corners).max()) if self.parent_count else 0.0
        self.margin_squared = (1e-12 * scale) ** 2
        self.tree = cKDTree(centroid, leafsize=TREE_LEAF_SIZE) if self.search_count else None

    def closest(self, points: np.ndarray, parent: np.ndarray):
        """The exact closest point of the element parent[row] to points[row]: (closest, region)."""
        corner_a = np.take(self.corner_a, parent, axis=0)
        corner_b = np.take(self.corner_b, parent, axis=0)
        if self.node_count == 3:
            return _closest_point_on_triangles(points, corner_a, corner_b, np.take(self.corner_c, parent, axis=0),
                                               np.take(self.parent_normal, parent, axis=0))
        return _closest_point_on_segments(points, corner_a, corner_b)

    def nearest_centroid_distance(self, points: np.ndarray, workers: int) -> np.ndarray:
        if self.search_count == 0:
            return np.full(len(points), np.inf)
        return self.tree.query(points, workers=workers)[0]

    def run(self, points: np.ndarray, workers: int):
        """The nearest element of every point: (parent (N,) int64, closest (N, 3), region (N,) int8); parent -1 and
        closest nan when there is no element."""
        count = len(points)
        if count == 0 or self.search_count == 0:
            return (np.full(count, -1, dtype=np.int64), np.full((count, 3), np.nan), np.zeros(count, dtype=np.int8))
        parent = np.empty(count, dtype=np.int64)
        closest = np.empty((count, 3))
        region = np.empty(count, dtype=np.int8)
        pool_workers = min(workers, POOL_WORKERS)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=pool_workers) if pool_workers > 1 else None
        try:
            for first_row in range(0, count, POINTS_PER_PASS):
                rows = slice(first_row, first_row + POINTS_PER_PASS)
                parent[rows], closest[rows], region[rows] = self._pass(points[rows], workers, pool)
        finally:
            if pool is not None:
                pool.shutdown()
        return parent, closest, region

    @staticmethod
    def _map(pool, function, items) -> None:
        """function(item) for every item, on the pool's threads when there is one."""
        if pool is None:
            for item in items:
                function(item)
        else:
            list(pool.map(function, items))

    def _pass(self, points: np.ndarray, workers: int, pool):
        """One pass of run: at most POINTS_PER_PASS points, start to end."""
        count = len(points)
        nearest_search = self.tree.query(points, workers=workers)[1]
        first_parent = self.search_parent[nearest_search]
        closest = np.empty((count, 3))
        region = np.empty(count, dtype=np.int8)
        best_squared = np.empty(count)

        def first_task(first_row: int) -> None:
            # the element of the nearest centroid: an upper bound of the distance
            rows = slice(first_row, first_row + POINTS_PER_TASK)
            closest[rows], region[rows] = self.closest(points[rows], first_parent[rows])
            offset = points[rows] - closest[rows]
            best_squared[rows] = _row_dot(offset, offset)

        self._map(pool, first_task, range(0, count, POINTS_PER_TASK))
        best_parent = first_parent.copy()
        if self.search_count == 1:
            return best_parent, closest, region
        # every search element that may hold a closer point has its centroid in this ball
        radius = np.sqrt(best_squared) * (1.0 + SEARCH_SAFETY) + self.radius_maximum
        neighbor_counts = self.tree.query_ball_point(points, radius, return_length=True, workers=workers)
        waiting = np.flatnonzero(neighbor_counts > 1)
        waiting = waiting[np.argsort(neighbor_counts[waiting], kind="stable")]
        position = 0
        while position < waiting.size:
            # a chunk: the next rows in the order of their candidate count, as many as the pair budget holds
            last = min(waiting.size, position + max(1, PAIRS_PER_CHUNK // int(neighbor_counts[waiting[position]])))
            last = min(last, position + max(1, PAIRS_PER_CHUNK // int(neighbor_counts[waiting[last - 1]])))
            rows = waiting[position:last]
            position = last
            neighbor_count = min(int(neighbor_counts[rows[-1]]), self.search_count)
            distance, search_index = self.tree.query(np.take(points, rows, axis=0), k=neighbor_count, workers=workers)
            if neighbor_count == 1:
                distance, search_index = distance[:, None], search_index[:, None]
            rows_per_block = max(1, PAIRS_PER_BLOCK // neighbor_count)

            def block_task(first_row: int) -> None:
                block = slice(first_row, first_row + rows_per_block)
                self._refine(points, rows[block], distance[block], search_index[block], first_parent, best_squared,
                             best_parent)

            self._map(pool, block_task, range(0, len(rows), rows_per_block))
        changed = np.flatnonzero(best_parent != first_parent)

        def last_task(first_row: int) -> None:
            rows = changed[first_row:first_row + POINTS_PER_TASK]
            closest[rows], region[rows] = self.closest(np.take(points, rows, axis=0), best_parent[rows])

        self._map(pool, last_task, range(0, changed.size, POINTS_PER_TASK))
        return best_parent, closest, region

    def _refine(self, points: np.ndarray, rows: np.ndarray, distance: np.ndarray, search_index: np.ndarray,
                first_parent: np.ndarray, best_squared: np.ndarray, best_parent: np.ndarray) -> None:
        """One block of a chunk: the points rows with their nearest centroids (distance, search_index (n, K), every
        candidate of a row among them); best_squared / best_parent of those rows updated in place (no other block
        touches them)."""
        block_points = np.take(points, rows, axis=0)
        # a lower bound of the distance to every candidate, from its place along the candidate's axis (axial) and
        # across it; the squared centroid distance less axial squared loses digits, hence the allowance
        bound_rows = np.take(self.bound_rows, search_index, axis=0)
        axial = bound_rows[:, :, 0] * block_points[:, 0, None]
        axial += bound_rows[:, :, 1] * block_points[:, 1, None]
        axial += bound_rows[:, :, 2] * block_points[:, 2, None]
        axial -= bound_rows[:, :, 3]
        axial_squared = axial * axial
        across_squared = distance * distance
        across_squared *= 1.0 - CANCELLATION_ALLOWANCE
        across_squared -= axial_squared
        np.maximum(across_squared, 0.0, out=across_squared)
        if self.node_count == 3:
            # a triangle lies in the disc of its radius around the centroid, in the plane axial = 0
            beyond = np.sqrt(across_squared)
            beyond -= bound_rows[:, :, 4]
            np.maximum(beyond, 0.0, out=beyond)
            beyond *= beyond
            bound_squared = beyond
            bound_squared += axial_squared
        else:
            # a segment is the part |axial| <= radius of its line
            beyond = np.abs(axial)
            beyond -= bound_rows[:, :, 4]
            np.maximum(beyond, 0.0, out=beyond)
            beyond *= beyond
            bound_squared = beyond
            bound_squared += across_squared
        # (a neighbor beyond the row's ball needs no test of its own: its bound is at least its centroid distance
        # less its radius, above the row's distance)
        limit = best_squared[rows] * (1.0 + 4.0 * SEARCH_SAFETY) + self.margin_squared
        block_row, column = np.nonzero(bound_squared <= limit[:, None])
        candidate_parent = self.search_parent[search_index[block_row, column]]
        other = candidate_parent != first_parent[rows][block_row]          # the first parent is already measured
        block_row, candidate_parent = block_row[other], candidate_parent[other]
        if block_row.size == 0:
            return
        if self.subdivided:
            # several search elements of one parent: that parent once
            key = np.unique(block_row * self.parent_count + candidate_parent)
            block_row = key // self.parent_count
            candidate_parent = key % self.parent_count
        candidate_points = np.take(block_points, block_row, axis=0)
        offset = candidate_points - self.closest(candidate_points, candidate_parent)[0]
        squared = _row_dot(offset, offset)
        # per point: the smallest squared distance, and the lowest parent among those that reach it
        group_start = np.flatnonzero(np.concatenate([[True], block_row[1:] != block_row[:-1]]))
        group_size = np.diff(np.concatenate([group_start, [block_row.size]]))
        group_squared = np.minimum.reduceat(squared, group_start)
        tied_parent = np.where(squared == np.repeat(group_squared, group_size), candidate_parent, self.parent_count)
        group_parent = np.minimum.reduceat(tied_parent, group_start)
        target = rows[block_row[group_start]]
        better = (group_squared < best_squared[target]) | ((group_squared == best_squared[target])
                                                           & (group_parent < best_parent[target]))
        best_squared[target[better]] = group_squared[better]
        best_parent[target[better]] = group_parent[better]


# ---------------------------------------------------------------------------------------------------------------
# the results
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class NearestOnMesh:
    """MeshSurface.nearest of N points. points (N, 3): the closest point of the surface; distance (N,); element (N,)
    an element that holds it (the lowest id of those at the smallest computed distance); feature (N,) int8:
    FEATURE_INTERIOR (0) the interior of the element, FEATURE_EDGE (1) an edge of a triangle (3-D only),
    FEATURE_VERTEX (2) a vertex; feature_id (N,): the row of MeshSurface.edges (feature 1), the vertex id (feature
    2), -1 (feature 0); normal (N, 3): the unit outward pseudonormal of that feature."""
    points: np.ndarray
    distance: np.ndarray
    element: np.ndarray
    feature: np.ndarray
    feature_id: np.ndarray
    normal: np.ndarray


@dataclass
class FeatureEdges:
    """MeshSurface.feature_edges. 3-D: edges (F, 2) the vertex ids of the edges whose two triangles' normals differ
    by more than the angle; 2-D: vertices (F,) the corners (the vertices whose two segments' normals differ by more
    than the angle) and edges (F, 2) the vertex id twice. fluid_angle_degrees (F,): the angle measured through the
    fluid, 180 - d where the fluid region is convex (a box's edge: 90), 180 + d where the solid pokes into the fluid,
    d the angle between the two normals. bodies (F, 2): the bodies of the two elements. feature_ids (F,): what
    NearestOnMesh.feature_id holds for the feature (3-D: the row of MeshSurface.edges; 2-D: the vertex id).
    vertices is empty in 3-D."""
    edges: np.ndarray
    fluid_angle_degrees: np.ndarray
    bodies: np.ndarray
    feature_ids: np.ndarray
    vertices: np.ndarray


# ---------------------------------------------------------------------------------------------------------------
# the surface
# ---------------------------------------------------------------------------------------------------------------

@dataclass(eq=False)
class MeshSurface:
    """The surface of the fluid region: triangles (3-D) or segments (2-D) whose normals point out of the fluid (the
    module docstring's convention). vertices (V, 3) float64, z = 0 in 2-D; elements (E, 3) / (E, 2) int64;
    element_body (E,) a body id per element (default 0); sources: one dict per loaded file (load_mesh).
    acceleration_length: the longest edge of a search element (None: the larger of the median edge length and the
    bounding-box diagonal / 64; it may be set at any time, the search is rebuilt at the next query).
    degenerate_dropped: the elements load_mesh left out because welding gave them a repeated vertex. workers: the
    threads of a query (-1: the cores, at most MAXIMUM_WORKERS; 1: no thread at all)."""
    dimension: int
    vertices: np.ndarray
    elements: np.ndarray
    element_body: Optional[np.ndarray] = None
    sources: list = field(default_factory=list)
    acceleration_length: Optional[float] = None
    degenerate_dropped: int = 0
    workers: int = -1
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.dimension not in (2, 3):
            raise ValueError(f"dimension must be 2 or 3, not {self.dimension!r}")
        vertices = np.array(self.vertices, dtype=np.float64)
        if vertices.size == 0:
            vertices = np.zeros((0, 3))
        if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
            raise ValueError(f"vertices must be (V, 3), not {np.shape(self.vertices)}")
        if vertices.shape[1] == 2:
            vertices = np.column_stack([vertices, np.zeros(len(vertices))])
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        if self.dimension == 2:
            if len(vertices) and np.abs(vertices[:, 2]).max() > PLANAR_TOLERANCE:
                raise ValueError("a 2-D surface needs z = 0")
            vertices[:, 2] = 0.0
        elements = np.array(self.elements, dtype=np.int64).reshape(-1, self.dimension)
        if len(elements) and (elements.min() < 0 or elements.max() >= len(vertices)):
            raise ValueError("an element refers to a vertex that does not exist")
        if self.element_body is None:
            element_body = np.zeros(len(elements), dtype=np.int64)
        else:
            element_body = np.array(self.element_body, dtype=np.int64).reshape(-1)
            if len(element_body) != len(elements):
                raise ValueError(f"element_body has {len(element_body)} rows for {len(elements)} elements")
        self.vertices = vertices
        self.elements = elements
        self.element_body = element_body
        if self.acceleration_length is None:
            self.acceleration_length = self._automatic_acceleration_length()

    # ---- geometry of the elements ----

    def _cached(self, name: str, build):
        if name not in self._cache:
            self._cache[name] = build()
        return self._cache[name]

    def bounds(self):
        """(lower (3,), upper (3,)) of the vertices; zeros for an empty surface."""
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def _diagonal(self) -> float:
        lower, upper = self.bounds()
        return float(np.linalg.norm(upper - lower))

    def _side_lengths(self) -> np.ndarray:
        """The lengths of the sides of every element: (E, 3) in 3-D (ab, bc, ca), (E, 1) in 2-D."""
        corners = self.vertices[self.elements]
        if self.dimension == 2:
            return _row_norm(corners[:, 1] - corners[:, 0])[:, None]
        return np.stack([_row_norm(corners[:, 1] - corners[:, 0]), _row_norm(corners[:, 2] - corners[:, 1]),
                         _row_norm(corners[:, 0] - corners[:, 2])], axis=1)

    def _automatic_acceleration_length(self) -> float:
        if len(self.elements) == 0:
            return 1.0
        length = max(float(np.median(self._side_lengths())), self._diagonal() / ACCELERATION_DIAGONAL_FRACTION)
        return length if length > 0.0 else 1.0

    def _element_geometry(self) -> dict:
        def build():
            corners = self.vertices[self.elements]
            sides = self._side_lengths()
            if self.dimension == 3:
                cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                twice_area = _row_norm(cross)
                degenerate = twice_area <= DEGENERATE_TOLERANCE * sides.max(axis=1, initial=0.0) ** 2
                normals = np.zeros_like(cross)
                np.divide(cross, twice_area[:, None], out=normals, where=~degenerate[:, None])
            else:
                tangent = corners[:, 1] - corners[:, 0]
                degenerate = sides[:, 0] <= DEGENERATE_TOLERANCE * self._diagonal()
                normals = np.zeros_like(tangent)
                np.divide(np.stack([tangent[:, 1], -tangent[:, 0], np.zeros(len(tangent))], axis=1), sides,
                          out=normals, where=~degenerate[:, None])
            return {"normals": normals, "centroids": corners.mean(axis=1), "degenerate": degenerate}
        return self._cached("element_geometry", build)

    @property
    def element_normals(self) -> np.ndarray:
        """(E, 3) the unit normals, out of the fluid; zero for a degenerate element."""
        return self._element_geometry()["normals"]

    @property
    def element_centroids(self) -> np.ndarray:
        """(E, 3)."""
        return self._element_geometry()["centroids"]

    def volume(self) -> float:
        """The divergence-theorem volume of the fluid region (2-D: the shoelace area), positive when the normals
        point out of a bounded fluid region, negative for a solid body in an unbounded fluid. The vertices are taken
        from the middle of the bounding box, which changes nothing on a closed surface and keeps the rounding
        small; on an open surface the value has no meaning."""
        if len(self.elements) == 0:
            return 0.0
        lower, upper = self.bounds()
        corners = self.vertices[self.elements] - 0.5 * (lower + upper)
        if self.dimension == 3:
            return float(_row_dot(corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)
        return float((corners[:, 0, 0] * corners[:, 1, 1] - corners[:, 1, 0] * corners[:, 0, 1]).sum() / 2.0)

    # ---- topology ----

    def _edge_topology(self) -> dict:
        """3-D: the unique edges and the triangles on them."""
        def build():
            vertex_count = len(self.vertices)
            triangles = self.elements
            # the half edge 3 e + local runs a -> b, b -> c, c -> a of the triangle e
            start = triangles.reshape(-1)
            end = triangles[:, [1, 2, 0]].reshape(-1)
            low = np.minimum(start, end)
            high = np.maximum(start, end)
            key, half_edge_edge, counts = np.unique(low * vertex_count + high, return_inverse=True,
                                                    return_counts=True)
            half_edge_edge = half_edge_edge.reshape(-1)
            edge_count = len(key)
            edges = np.stack([key // max(vertex_count, 1), key % max(vertex_count, 1)], axis=1).astype(np.int64)
            edge_start, order = _incidence(half_edge_edge, edge_count)
            ordered_elements = order // 3                            # ascending within an edge
            edge_elements = np.full((edge_count, 2), -1, dtype=np.int64)
            if edge_count:
                edge_elements[:, 0] = ordered_elements[edge_start[:-1]]
                double = counts >= 2
                edge_elements[double, 1] = ordered_elements[edge_start[:-1][double] + 1]
            forward = np.bincount(half_edge_edge, weights=(start < end), minlength=edge_count).astype(np.int64)
            return {"edges": edges, "edge_elements": edge_elements, "counts": counts.astype(np.int64),
                    "forward": forward, "element_edges": half_edge_edge.reshape(-1, 3).astype(np.int64),
                    "start": edge_start, "ordered_elements": ordered_elements}
        return self._cached("edge_topology", build)

    @property
    def edges(self) -> np.ndarray:
        """3-D: (K, 2) the unique undirected edges, the lower vertex id first. 2-D: empty (the vertices play that
        role, see vertex_elements)."""
        if self.dimension == 2:
            return np.zeros((0, 2), dtype=np.int64)
        return self._edge_topology()["edges"]

    @property
    def edge_elements(self) -> np.ndarray:
        """3-D: (K, 2) the two triangles of every edge, the lower id first, -1 where there is none (the first two of
        an edge with more than two, elements_at_edge has them all). 2-D: empty."""
        if self.dimension == 2:
            return np.zeros((0, 2), dtype=np.int64)
        return self._edge_topology()["edge_elements"]

    @property
    def element_edges(self) -> np.ndarray:
        """3-D: (E, 3) the rows of edges of a triangle's sides v0 v1, v1 v2, v2 v0. 2-D: empty."""
        if self.dimension == 2:
            return np.zeros((0, 3), dtype=np.int64)
        return self._edge_topology()["element_edges"]

    def _vertex_topology(self) -> dict:
        """The elements on every vertex."""
        def build():
            start, order = _incidence(self.elements.reshape(-1), len(self.vertices))
            return {"start": start, "ordered_elements": order // self.dimension}
        return self._cached("vertex_topology", build)

    def elements_at_vertex(self, vertex_id: int) -> np.ndarray:
        """The elements that have the vertex, ascending."""
        topology = self._vertex_topology()
        return topology["ordered_elements"][topology["start"][vertex_id]:topology["start"][vertex_id + 1]]

    def elements_at_edge(self, edge_id: int) -> np.ndarray:
        """3-D: the triangles on the edge (a row of edges), ascending."""
        if self.dimension == 2:
            raise ValueError("a 2-D surface has no edges, use elements_at_vertex")
        topology = self._edge_topology()
        return topology["ordered_elements"][topology["start"][edge_id]:topology["start"][edge_id + 1]]

    @property
    def vertex_elements(self) -> np.ndarray:
        """(V, 2) the first two elements on every vertex, the lower id first, -1 where there is none: in 2-D the two
        segments that meet at the vertex."""
        def build():
            topology = self._vertex_topology()
            start = topology["start"]
            counts = np.diff(start)
            result = np.full((len(self.vertices), 2), -1, dtype=np.int64)
            single = counts >= 1
            double = counts >= 2
            result[single, 0] = topology["ordered_elements"][start[:-1][single]]
            result[double, 1] = topology["ordered_elements"][start[:-1][double] + 1]
            return result
        return self._cached("vertex_elements", build)

    @property
    def vertex_normals(self) -> np.ndarray:
        """(V, 3) the unit outward pseudonormal of every vertex: 3-D the sum of the incident triangles' normals
        weighted by their angle at the vertex, 2-D the sum of the segments' normals; zero where the sum vanishes."""
        def build():
            normals = self.element_normals
            total = np.zeros((len(self.vertices), 3))
            if self.dimension == 3:
                corners = self.vertices[self.elements]
                for local in range(3):
                    first = corners[:, (local + 1) % 3] - corners[:, local]
                    second = corners[:, (local + 2) % 3] - corners[:, local]
                    angle = np.arctan2(_row_norm(np.cross(first, second)), _row_dot(first, second))
                    for axis in range(3):
                        total[:, axis] += np.bincount(self.elements[:, local], weights=angle * normals[:, axis],
                                                      minlength=len(self.vertices))
            else:
                for local in range(2):
                    for axis in range(2):
                        total[:, axis] += np.bincount(self.elements[:, local], weights=normals[:, axis],
                                                      minlength=len(self.vertices))
            return _normalized(total)
        return self._cached("vertex_normals", build)

    @property
    def edge_normals(self) -> np.ndarray:
        """3-D: (K, 3) the unit outward pseudonormal of every edge, the sum of its triangles' normals; zero where the
        sum vanishes. 2-D: empty."""
        if self.dimension == 2:
            return np.zeros((0, 3))

        def build():
            topology = self._edge_topology()
            half_edge_edge = topology["element_edges"].reshape(-1)
            half_edge_normals = np.repeat(self.element_normals, 3, axis=0)
            total = np.zeros((len(topology["edges"]), 3))
            for axis in range(3):
                total[:, axis] = np.bincount(half_edge_edge, weights=half_edge_normals[:, axis],
                                             minlength=len(total))
            return _normalized(total)
        return self._cached("edge_normals", build)

    # ---- the check ----

    def check(self) -> dict:
        """The state of the surface; it never raises. Keys:
        elements, vertices   the counts;
        closed               3-D every edge belongs to exactly two triangles, 2-D every vertex to exactly two
                             segments;
        open_edges           the edges with one triangle (2-D: the vertices with one segment);
        nonmanifold_edges    the edges with more than two triangles (2-D: the vertices with more than two segments);
        orientation_consistent, inconsistent_edges
                             3-D every edge with two triangles is traversed once in each direction, 2-D every
                             vertex with two segments is the end of one and the start of the other; the count of
                             those that are not;
        degenerate           the triangles without area / segments without length, with the elements left out at
                             load because welding gave them a repeated vertex;
        volume               volume();
        edge_minimum, edge_maximum
                             the shortest and the longest edge (0 for an empty surface);
        components           the connected components (elements that share a vertex are connected)."""
        element_count = len(self.elements)
        vertex_count = len(self.vertices)
        degenerate = int(self._element_geometry()["degenerate"].sum()) + int(self.degenerate_dropped)
        if self.dimension == 3:
            topology = self._edge_topology()
            counts = topology["counts"]
            open_edges = int((counts == 1).sum())
            nonmanifold_edges = int((counts > 2).sum())
            inconsistent_edges = int(((counts == 2) & (topology["forward"] != 1)).sum())
            edge_corners = self.vertices[topology["edges"]]
            lengths = _row_norm(edge_corners[:, 1] - edge_corners[:, 0])
            links = topology["edges"]
        else:
            leaving = np.bincount(self.elements[:, 0], minlength=vertex_count)
            arriving = np.bincount(self.elements[:, 1], minlength=vertex_count)
            degree = leaving + arriving
            open_edges = int((degree == 1).sum())
            nonmanifold_edges = int((degree > 2).sum())
            inconsistent_edges = int(((degree == 2) & (leaving != 1)).sum())
            lengths = self._side_lengths()[:, 0]
            links = self.elements
        components = 0
        if element_count:
            graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(vertex_count, vertex_count))
            labels = connected_components(graph, directed=False)[1]
            components = int(np.unique(labels[self.elements[:, 0]]).size)
        return {"elements": element_count, "vertices": vertex_count,
                "closed": bool(element_count > 0 and open_edges == 0 and nonmanifold_edges == 0),
                "open_edges": open_edges, "nonmanifold_edges": nonmanifold_edges,
                "orientation_consistent": inconsistent_edges == 0, "inconsistent_edges": inconsistent_edges,
                "degenerate": degenerate, "volume": self.volume(),
                "edge_minimum": float(lengths.min()) if len(lengths) else 0.0,
                "edge_maximum": float(lengths.max()) if len(lengths) else 0.0,
                "components": components}

    # ---- the nearest point ----

    def _worker_count(self) -> int:
        if self.workers is None or self.workers < 0:
            return max(1, min(os.cpu_count() or 1, MAXIMUM_WORKERS))
        return max(1, int(self.workers))

    def _query_points(self, points) -> np.ndarray:
        """The query points as (N, 3) float64 (an (N, 2) array gets z = 0); in 2-D z is ignored (set to 0)."""
        query = np.asarray(points, dtype=np.float64)
        if query.ndim == 1:
            query = query[None, :]
        if query.ndim != 2 or query.shape[1] not in (2, 3):
            raise ValueError(f"points must be (N, 3), not {np.shape(points)}")
        if query.shape[1] == 2:
            query = np.column_stack([query, np.zeros(len(query))])
        elif self.dimension == 2 and len(query) and np.any(query[:, 2] != 0.0):
            query = query.copy()
            query[:, 2] = 0.0
        if not np.isfinite(query).all():
            raise ValueError("points must be finite")
        return query

    def _surface_search(self) -> _ElementSearch:
        """The search over the elements with an area / a length; its parents are rows of search_elements."""
        search = self._cache.get("surface_search")
        if search is None or search.acceleration_length != float(self.acceleration_length):
            valid = np.flatnonzero(~self._element_geometry()["degenerate"])
            corners = self.vertices[self.elements[valid]]
            normals = self.element_normals[valid] if self.dimension == 3 else None
            search = _ElementSearch(corners, normals, float(self.acceleration_length))
            self._cache["surface_search"] = search
            self._cache["surface_search_elements"] = valid
            self._cache.pop("feature_search", None)
        return search

    def search_summary(self) -> dict:
        """The search structure (built if it is not yet): acceleration_length, the number of search elements, r_max
        (the largest distance from a search element's centroid to its corners)."""
        search = self._surface_search()
        return {"acceleration_length": search.acceleration_length, "search_elements": search.search_count,
                "radius_maximum": search.radius_maximum}

    def nearest(self, points) -> NearestOnMesh:
        """The closest point of the surface to every point ((N, 3); in 2-D z is ignored). With no element that has
        an area / a length: distance inf, points nan, element -1."""
        query = self._query_points(points)
        search = self._surface_search()
        parent, closest, region = search.run(query, self._worker_count())
        count = len(query)
        if search.search_count == 0:
            return NearestOnMesh(points=closest, distance=np.full(count, np.inf), element=parent,
                                 feature=np.zeros(count, dtype=np.int8), feature_id=np.full(count, -1, dtype=np.int64),
                                 normal=np.zeros((count, 3)))
        element = self._cache["surface_search_elements"][parent]
        distance = _row_norm(query - closest)
        feature = np.zeros(count, dtype=np.int8)
        feature_id = np.full(count, -1, dtype=np.int64)
        normal = self.element_normals[element]
        on_vertex = np.flatnonzero(region >= REGION_VERTEX_A)
        feature[on_vertex] = FEATURE_VERTEX
        feature_id[on_vertex] = self.elements[element[on_vertex], region[on_vertex] - REGION_VERTEX_A]
        feature_normal = self.vertex_normals[feature_id[on_vertex]]
        if self.dimension == 3:
            on_edge = np.flatnonzero((region >= REGION_EDGE_AB) & (region <= REGION_EDGE_CA))
            feature[on_edge] = FEATURE_EDGE
            feature_id[on_edge] = self.element_edges[element[on_edge], region[on_edge] - REGION_EDGE_AB]
            on_feature = np.concatenate([on_vertex, on_edge])
            feature_normal = np.concatenate([feature_normal, self.edge_normals[feature_id[on_edge]]])
        else:
            on_feature = on_vertex
        # a pseudonormal that vanishes (two faces folded back on each other) leaves the element's normal
        defined = np.einsum("ij,ij->i", feature_normal, feature_normal) > 0.0
        normal[on_feature[defined]] = feature_normal[defined]
        return NearestOnMesh(points=closest, distance=distance, element=element, feature=feature,
                             feature_id=feature_id, normal=normal)

    def signed_distance(self, points) -> np.ndarray:
        """sigma (N,): the distance to the surface, positive in the fluid, negative in the solid, 0 on the surface:
        -sign((p - closest) . pseudonormal) |p - closest| with the pseudonormal of the closest feature. +inf with
        no element (no wall anywhere)."""
        query = self._query_points(points)
        nearest = self.nearest(query)
        if len(query) and not np.isfinite(nearest.distance[0]):
            return np.full(len(query), np.inf)
        side = np.sign(_row_dot(query - nearest.points, nearest.normal))
        return -side * nearest.distance

    def distance_bound(self, points):
        """(lower (N,), upper (N,)): bounds of the unsigned distance from one nearest-centroid query, d0 the
        distance to the nearest search element's centroid: lower = max(d0 - r_max, 0), upper = d0 (the centroid is
        a point of the surface). (inf, inf) with no element."""
        query = self._query_points(points)
        search = self._surface_search()
        centroid_distance = search.nearest_centroid_distance(query, self._worker_count())
        return np.maximum(centroid_distance - search.radius_maximum, 0.0), centroid_distance

    # ---- features ----

    def feature_edges(self, angle_degrees: float = 30.0) -> FeatureEdges:
        """The edges (3-D) / corners (2-D) where the normals of the two elements differ by more than angle_degrees
        (FeatureEdges). Only the edges with exactly two triangles / the vertices with exactly two segments count."""
        def build():
            normals = self.element_normals
            centroids = self.element_centroids
            if self.dimension == 3:
                topology = self._edge_topology()
                feature_ids = np.flatnonzero(topology["counts"] == 2)
                pair = topology["edge_elements"][feature_ids]
            else:
                feature_ids = np.flatnonzero(np.diff(self._vertex_topology()["start"]) == 2)
                pair = self.vertex_elements[feature_ids]
            first_normal, second_normal = normals[pair[:, 0]], normals[pair[:, 1]]
            turn = np.degrees(np.arctan2(_row_norm(np.cross(first_normal, second_normal)),
                                         _row_dot(first_normal, second_normal)))
            # the fluid region is convex at the edge when the second element lies behind the first one's plane
            convex = _row_dot(first_normal, centroids[pair[:, 1]] - centroids[pair[:, 0]]) < 0.0
            selected = np.flatnonzero(turn > float(angle_degrees))
            feature_ids = feature_ids[selected]
            fluid_angle = np.where(convex[selected], 180.0 - turn[selected], 180.0 + turn[selected])
            bodies = self.element_body[pair[selected]]
            if self.dimension == 3:
                return FeatureEdges(edges=topology["edges"][feature_ids], fluid_angle_degrees=fluid_angle,
                                    bodies=bodies, feature_ids=feature_ids, vertices=np.zeros(0, dtype=np.int64))
            return FeatureEdges(edges=np.stack([feature_ids, feature_ids], axis=1), fluid_angle_degrees=fluid_angle,
                                bodies=bodies, feature_ids=feature_ids, vertices=feature_ids.copy())
        return self._cached(("feature_edges", float(angle_degrees)), build)

    def feature_distance(self, points, angle_degrees: float = 30.0) -> np.ndarray:
        """(N,) the distance to the nearest feature edge (3-D: the exact point-segment distance; 2-D: the distance
        to the nearest corner); inf when there is none."""
        query = self._query_points(points)
        features = self.feature_edges(angle_degrees)
        if len(features.feature_ids) == 0:
            return np.full(len(query), np.inf)
        self._surface_search()                               # drops a feature search of another acceleration length
        searches = self._cache.setdefault("feature_search", {})
        key = float(angle_degrees)
        if self.dimension == 2:
            if key not in searches:
                searches[key] = cKDTree(self.vertices[features.vertices])
            return searches[key].query(query, workers=self._worker_count())[0]
        if key not in searches:
            searches[key] = _ElementSearch(self.vertices[features.edges], None, float(self.acceleration_length))
        closest = searches[key].run(query, self._worker_count())[1]
        return _row_norm(query - closest)

    def _junctions(self) -> dict:
        """The features that elements of different bodies share: {"edge" / "vertex": {feature id: bodies}}."""
        def build():
            tables = {}
            topologies = [("vertex", self._vertex_topology())]
            if self.dimension == 3:
                topologies.append(("edge", self._edge_topology()))
            for name, topology in topologies:
                ordered_bodies = self.element_body[topology["ordered_elements"]]
                lowest, highest = _group_extrema(topology["start"], ordered_bodies)
                table = {}
                for feature_id in np.flatnonzero(lowest != highest):
                    bodies = ordered_bodies[topology["start"][feature_id]:topology["start"][feature_id + 1]]
                    table[int(feature_id)] = tuple(int(body) for body in np.unique(bodies))
                tables[name] = table
            return tables
        return self._cached("junctions", build)

    def junction_bodies(self, nearest: NearestOnMesh) -> dict:
        """{row: the sorted tuple of the bodies} for every row of nearest whose closest feature (an edge or a vertex)
        is shared by elements of different bodies; the other rows are absent (a closest point in the interior of an
        element is never a junction)."""
        tables = self._junctions()
        result = {}
        for feature, name in ((FEATURE_EDGE, "edge"), (FEATURE_VERTEX, "vertex")):
            table = tables.get(name)
            if not table:
                continue
            rows = np.flatnonzero(nearest.feature == feature)
            rows = rows[np.isin(nearest.feature_id[rows], np.fromiter(table, dtype=np.int64, count=len(table)))]
            for row, feature_id in zip(rows.tolist(), nearest.feature_id[rows].tolist()):
                result[row] = table[feature_id]
        return dict(sorted(result.items()))


# ---------------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------------

def _obj_index(token: str, vertex_count: int, path, line_number: int) -> int:
    """The vertex of an OBJ reference a, a/b, a/b/c or a//c: 1-based, negative = counted back from the last vertex
    read so far."""
    try:
        index = int(token.split("/", 1)[0])
    except ValueError:
        raise ValueError(f"{path}:{line_number}: bad vertex reference {token!r}") from None
    if index == 0:
        raise ValueError(f"{path}:{line_number}: vertex reference 0 (OBJ counts from 1)")
    if index < 0:
        index = vertex_count + index
        if index < 0:
            raise ValueError(f"{path}:{line_number}: vertex reference {token!r} before the first vertex")
        return index
    return index - 1


def _read_obj(path: pathlib.Path, dimension: int):
    """An OBJ file: (vertices (V, 3), elements (E, 3) the fan-triangulated faces in 3-D / (E, 2) the segments of
    the `l` polylines in 2-D, the group index of every element, the group names). `g` and `o` set the current group
    ("default" before the first one, and for a `g` without a name)."""
    vertices, elements, element_group, group_names, group_index = [], [], [], [], {}
    current_group = "default"
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        pending = ""
        for line_number, raw_line in enumerate(handle, 1):
            line = pending + raw_line.strip()
            pending = ""
            if line.endswith("\\"):                          # a line continued on the next one
                pending = line[:-1] + " "
                continue
            if not line or line[0] == "#":
                continue
            tokens = line.split()
            keyword = tokens[0]
            if keyword == "v":
                if len(tokens) < 3:
                    raise ValueError(f"{path}:{line_number}: a vertex needs at least two coordinates")
                vertices.append((float(tokens[1]), float(tokens[2]), float(tokens[3]) if len(tokens) > 3 else 0.0))
            elif keyword in ("g", "o"):
                current_group = " ".join(tokens[1:]) or "default"
            elif (keyword == "f" and dimension == 3) or (keyword == "l" and dimension == 2):
                corners = [_obj_index(token, len(vertices), path, line_number) for token in tokens[1:]]
                if len(corners) < dimension:
                    raise ValueError(f"{path}:{line_number}: `{keyword}` with {len(corners)} vertices")
                if current_group not in group_index:
                    group_index[current_group] = len(group_names)
                    group_names.append(current_group)
                if dimension == 3:
                    new_elements = [(corners[0], corners[corner_index], corners[corner_index + 1])
                                    for corner_index in range(1, len(corners) - 1)]
                else:
                    new_elements = list(zip(corners[:-1], corners[1:]))
                elements.extend(new_elements)
                element_group.extend([group_index[current_group]] * len(new_elements))
    if not elements:
        wanted = "faces (`f`)" if dimension == 3 else "polylines (`l`)"
        raise ValueError(f"{path}: no {wanted} for a {dimension}-D surface")
    vertices = np.array(vertices, dtype=np.float64).reshape(-1, 3)
    elements = np.array(elements, dtype=np.int64).reshape(-1, dimension)
    if elements.max() >= len(vertices):
        raise ValueError(f"{path}: an element refers to the vertex {int(elements.max()) + 1}, the file has "
                         f"{len(vertices)}")
    if dimension == 2:
        height = np.abs(vertices[np.unique(elements), 2]).max()
        if height > PLANAR_TOLERANCE:
            raise ValueError(f"{path}: a 2-D surface needs z = 0, the polylines reach |z| = {height:g}")
        vertices[:, 2] = 0.0
    return vertices, elements, np.array(element_group, dtype=np.int64), group_names


def _read_stl(path: pathlib.Path):
    """An STL file, binary or ASCII: (vertices (3 T, 3) the corners as they come, triangles (T, 3))."""
    data = path.read_bytes()
    corners = None
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + STL_RECORD.itemsize * triangle_count:
            records = np.frombuffer(data, dtype=STL_RECORD, count=triangle_count, offset=84)
            corners = records["corners"].astype(np.float64).reshape(-1, 3)
    if corners is None:
        text = data.decode("ascii", errors="replace")
        numbers = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
        if not numbers or len(numbers) % 3:
            raise ValueError(f"{path}: neither a binary STL (84 + 50 x triangles bytes) nor an ASCII STL with three "
                             f"`vertex` lines per facet")
        corners = np.array(numbers, dtype=np.float64)
    if len(corners) == 0:
        raise ValueError(f"{path}: no triangle")
    return corners, np.arange(len(corners), dtype=np.int64).reshape(-1, 3)


def _weld_vertices(vertices: np.ndarray, tolerance: float):
    """Vertices within tolerance of each other (chains included) become one: (welded vertices, the new id of every
    old vertex). A welded vertex has the coordinates of its first member, and the welded vertices keep the order of
    their first members."""
    count = len(vertices)
    if count == 0:
        return vertices, np.zeros(0, dtype=np.int64)
    distinct, label = np.unique(vertices, axis=0, return_inverse=True)       # equal coordinates (STL corners)
    label = label.reshape(-1)
    if tolerance > 0.0 and len(distinct) > 1:
        pairs = cKDTree(distinct).query_pairs(tolerance, output_type="ndarray")
        if len(pairs):
            graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                               shape=(len(distinct), len(distinct)))
            label = connected_components(graph, directed=False)[1][label]
    first_member = np.unique(label, return_index=True)[1]                     # per label, ascending labels
    order = np.argsort(first_member, kind="stable")
    new_id = np.empty(len(first_member), dtype=np.int64)
    new_id[order] = np.arange(len(first_member))
    return vertices[first_member[order]], new_id[label]


def load_mesh(entries: list, dimension: int, base_directory) -> MeshSurface:
    """The surface of the files of entries, a list of dicts
        {"file": "name.obj" | "name.stl", "fluid": "inside" | "outside" (default "inside"), "body": int (default 0),
         "groups": {"group name": body id, ...} (optional)}
    with the files relative to base_directory.
      OBJ: `v`, `f` (polygons fan-triangulated, a/b/c references, negative indices), `g` / `o` (the current group),
           `l` (a polyline, its consecutive segments). A 3-D surface takes the faces, a 2-D surface the polylines
           (their vertices need |z| <= 1e-12, else ValueError).
      STL (3-D only): binary or ASCII, one group named after the file (its name without the suffix).
      fluid: outside  the file describes a solid body with outward normals: every element is reversed, so that the
           normals point out of the fluid.
      The body of an element: groups[its group] when the group is listed, else the entry's body.
    The vertices of all the files are welded (coordinates within 1e-12 x the bounding-box diagonal become one
    vertex), so the corners of an STL and the seams between files join. An element with a repeated vertex after
    welding is left out and counted (MeshSurface.degenerate_dropped, check()["degenerate"]).
    sources of the result, one dict per file: name, path, format, elements (kept), degenerate (left out), groups
    ({name: elements read}), groups_not_found (the keys of the entry's groups the file does not have), flipped, body.
    Raises ValueError for an unknown key or a file that cannot be read as asked, FileNotFoundError for a missing
    file."""
    if dimension not in (2, 3):
        raise ValueError(f"dimension must be 2 or 3, not {dimension!r}")
    base_directory = pathlib.Path(base_directory)
    vertex_blocks, element_blocks, body_blocks, sources = [], [], [], []
    vertex_offset = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"a mesh entry must be a dict, not {entry!r}")
        unknown = sorted(set(entry) - set(ENTRY_KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown} in the mesh entry {entry!r} (known: {', '.join(ENTRY_KEYS)})")
        if "file" not in entry:
            raise ValueError(f"the mesh entry {entry!r} has no file")
        fluid_side = entry.get("fluid", "inside")
        if fluid_side not in ("inside", "outside"):
            raise ValueError(f"fluid must be inside or outside, not {fluid_side!r} ({entry['file']})")
        default_body = int(entry.get("body", 0))
        group_bodies = entry.get("groups") or {}
        if not isinstance(group_bodies, dict):
            raise ValueError(f"groups must map group names to body ids ({entry['file']})")
        path = pathlib.Path(entry["file"])
        if not path.is_absolute():
            path = base_directory / path
        if not path.is_file():
            raise FileNotFoundError(f"mesh file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".obj":
            vertices, elements, element_group, group_names = _read_obj(path, dimension)
        elif suffix == ".stl":
            if dimension != 3:
                raise ValueError(f"{path}: an STL file is a 3-D surface")
            vertices, elements = _read_stl(path)
            element_group, group_names = np.zeros(len(elements), dtype=np.int64), [path.stem]
        else:
            raise ValueError(f"{path}: unknown mesh format {suffix!r} (.obj or .stl)")
        if fluid_side == "outside":
            elements = elements[:, ::-1]
        group_body = np.array([int(group_bodies.get(name, default_body)) for name in group_names], dtype=np.int64)
        vertex_blocks.append(vertices)
        element_blocks.append(elements + vertex_offset)
        body_blocks.append(group_body[element_group])
        vertex_offset += len(vertices)
        group_counts = np.bincount(element_group, minlength=len(group_names))
        sources.append({"name": str(entry["file"]), "path": str(path), "format": suffix[1:], "elements": len(elements),
                        "degenerate": 0,
                        "groups": {name: int(group_counts[index]) for index, name in enumerate(group_names)},
                        "groups_not_found": sorted(str(name) for name in group_bodies if name not in group_names),
                        "flipped": fluid_side == "outside", "body": default_body})
    if not element_blocks:
        return MeshSurface(dimension=dimension, vertices=np.zeros((0, 3)),
                           elements=np.zeros((0, dimension), dtype=np.int64), sources=sources)
    vertices = np.concatenate(vertex_blocks)
    elements = np.concatenate(element_blocks)
    element_body = np.concatenate(body_blocks)
    element_source = np.repeat(np.arange(len(element_blocks)), [len(block) for block in element_blocks])

    used, compact = np.unique(elements, return_inverse=True)                  # the vertices no element uses go
    vertices, elements = vertices[used], compact.reshape(elements.shape)
    diagonal = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    vertices, new_id = _weld_vertices(vertices, WELD_TOLERANCE * diagonal)
    elements = new_id[elements]
    repeated = elements[:, 0] == elements[:, 1]
    if dimension == 3:
        repeated |= (elements[:, 1] == elements[:, 2]) | (elements[:, 0] == elements[:, 2])
    dropped = np.bincount(element_source[repeated], minlength=len(sources))
    for source, count in zip(sources, dropped):
        source["degenerate"] = int(count)
        source["elements"] -= int(count)
    elements, element_body = elements[~repeated], element_body[~repeated]
    if repeated.any() and len(elements):
        used, compact = np.unique(elements, return_inverse=True)
        vertices, elements = vertices[used], compact.reshape(elements.shape)
    return MeshSurface(dimension=dimension, vertices=vertices, elements=np.ascontiguousarray(elements),
                       element_body=element_body, sources=sources, degenerate_dropped=int(repeated.sum()))
