"""
implicit_mesh.py - a closed triangle mesh of the zero surface of a function given on a regular grid (marching
tetrahedra), for the regions that are unions of simple bodies (the pipe junction of case C4, claude/
open_boundary_design.md): the loader's analytic primitives only cut a region, they do not join two.

    marching_tetrahedra(function, lower, upper, spacing)   vertices, triangles
    union_of_pipes(pipes)                                  the function of a union of capped round pipes

The function is positive in the fluid. The triangles' normals point out of the fluid (the convention of
experiment/wall_crossing/mesh_shapes.py). Every cube of the grid is cut into the six tetrahedra around its main
diagonal (Kuhn's cut: neighbouring cubes agree on the diagonals of their common faces), so the surface is closed
and every edge belongs to two triangles, once in each direction, wherever the function is negative on the grid's
outer nodes.
"""

from __future__ import annotations

import itertools

import numpy as np

# values within this fraction of the spacing of zero are pushed off zero (no vertex on a grid node: no triangle of
# zero area)
SNAP_FRACTION = 0.02


def marching_tetrahedra(function, lower, upper, spacing: float) -> tuple:
    """The zero surface of function(points (N, 3)) -> (N,) over the box [lower, upper], on a grid of the given
    spacing (the box is widened to whole cells). Returns (vertices (V, 3) float64, triangles (T, 3) int64)."""
    lower = np.asarray(lower, dtype=np.float64)
    counts = np.ceil((np.asarray(upper, dtype=np.float64) - lower) / spacing).astype(np.int64) + 1
    axes = [lower[axis] + spacing * np.arange(counts[axis]) for axis in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    values = np.concatenate([function(part) for part in np.array_split(grid, max(1, grid.shape[0] // 2_000_000))])
    snap = SNAP_FRACTION * spacing
    values = np.where(np.abs(values) < snap, np.where(values >= 0.0, snap, -snap), values)
    values = values.reshape(counts)
    boundary = np.concatenate([values[[0, -1], :, :].ravel(), values[:, [0, -1], :].ravel(),
                               values[:, :, [0, -1]].ravel()])
    if (boundary > 0.0).any():
        raise ValueError("the function is positive on the box's faces: the surface would be open")
    strides = np.array([counts[1] * counts[2], counts[2], 1], dtype=np.int64)
    base = (np.arange(counts[0] - 1)[:, None, None] * strides[0] + np.arange(counts[1] - 1)[None, :, None] * strides[1]
            + np.arange(counts[2] - 1)[None, None, :]).ravel()
    flat = values.ravel()
    # only the cubes the surface passes through
    corner_offsets = np.array([(bits >> 2 & 1) * strides[0] + (bits >> 1 & 1) * strides[1] + (bits & 1)
                               for bits in range(8)], dtype=np.int64)
    corner_values = flat[base[:, None] + corner_offsets[None, :]]
    cut = (corner_values > 0.0).any(axis=1) & (corner_values < 0.0).any(axis=1)
    base = base[cut]
    first_ends, second_ends = [], []           # the grid nodes of the edge every triangle corner lies on
    for order in itertools.permutations(range(3)):
        steps = np.zeros(4, dtype=np.int64)
        for corner in range(1, 4):
            steps[corner] = steps[corner - 1] + strides[order[corner - 1]]
        nodes = base[:, None] + steps[None, :]                              # (cubes, 4)
        inside = flat[nodes] > 0.0
        number = inside.sum(axis=1)
        # one node on one side, three on the other: the triangle on the three edges from the single node
        for single_inside in (True, False):
            chosen = number == (1 if single_inside else 3)
            if not chosen.any():
                continue
            part, part_inside = nodes[chosen], inside[chosen]
            single = np.argmax(part_inside == single_inside, axis=1)
            others = np.array([[corner for corner in range(4) if corner != index] for index in range(4)])[single]
            rows = np.arange(part.shape[0])
            apex = part[rows, single]
            for corner in range(3):
                first_ends.append(apex)
                second_ends.append(part[rows, others[:, corner]])
        # two and two: the quadrilateral on the four edges between the pairs, as two triangles
        chosen = number == 2
        if chosen.any():
            part, part_inside = nodes[chosen], inside[chosen]
            order_inside = np.argsort(~part_inside, axis=1, kind="stable")   # the two inside nodes first
            rows = np.arange(part.shape[0])
            inner_first, inner_second = part[rows, order_inside[:, 0]], part[rows, order_inside[:, 1]]
            outer_first, outer_second = part[rows, order_inside[:, 2]], part[rows, order_inside[:, 3]]
            quad = [(inner_first, outer_first), (inner_first, outer_second), (inner_second, outer_second),
                    (inner_second, outer_first)]
            for corners in ((0, 1, 2), (0, 2, 3)):
                for corner in corners:
                    first_ends.append(quad[corner][0])
                    second_ends.append(quad[corner][1])
    if not first_ends:
        raise ValueError("the function has no zero surface in the box")
    # the corners come in threes per case and corner: put every triangle's three corners together
    first, second = _interleave(first_ends), _interleave(second_ends)
    low, high = np.minimum(first, second), np.maximum(first, second)
    keys, corner_vertex = np.unique(low * np.int64(flat.size) + high, return_inverse=True)
    low, high = keys // flat.size, keys % flat.size
    weight = flat[low] / (flat[low] - flat[high])
    vertices = grid[low] + weight[:, None] * (grid[high] - grid[low])
    triangles = corner_vertex.reshape(-1, 3)
    # the normals out of the fluid: against the function's gradient (from the inside end of the first corner's edge
    # to its outside end)
    corners = vertices[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    first_corner, second_corner = first.reshape(-1, 3)[:, 0], second.reshape(-1, 3)[:, 0]
    outward = np.where((flat[first_corner] > 0.0)[:, None], grid[second_corner] - grid[first_corner],
                       grid[first_corner] - grid[second_corner])
    # the edge alone is not a safe direction for a thin triangle: use the mean of the three edges' directions
    for corner in (1, 2):
        first_corner, second_corner = first.reshape(-1, 3)[:, corner], second.reshape(-1, 3)[:, corner]
        outward = outward + np.where((flat[first_corner] > 0.0)[:, None], grid[second_corner] - grid[first_corner],
                                     grid[first_corner] - grid[second_corner])
    flip = (normal * outward).sum(axis=1) < 0.0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return vertices, triangles.astype(np.int64)


def _interleave(parts: list) -> np.ndarray:
    """parts holds, case after case, three arrays (the corners 0, 1, 2 of that case's triangles): one array with
    every triangle's corners together."""
    out = []
    for index in range(0, len(parts), 3):
        out.append(np.stack(parts[index:index + 3], axis=1).reshape(-1))
    return np.concatenate(out)


def union_of_pipes(pipes: list):
    """The function of a union of round pipes with flat ends: every pipe (start (3,), end (3,), radius); positive
    inside, the largest over the pipes of min(radius - distance to the axis, distance to the nearer end plane)."""
    def function(points: np.ndarray) -> np.ndarray:
        best = np.full(points.shape[0], -np.inf)
        for start, end, radius in pipes:
            start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
            length = float(np.linalg.norm(end - start))
            axis = (end - start) / length
            offset = points - start
            along = offset @ axis
            radial = np.linalg.norm(offset - along[:, None] * axis, axis=1)
            best = np.maximum(best, np.minimum(radius - radial, np.minimum(along, length - along)))
        return best
    return function
