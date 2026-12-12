"""
revolution.py - closed triangle meshes of bodies of revolution about the x axis (the ducts of the open-surface cases
C2 and C3, claude/open_boundary_design.md): a wall profile r(x), closed by a flat cap at either end.

    revolution_3d(profile, segment_length)   vertices, triangles, groups ("wall" on the profile, "cap" on the ends)

The normals point out of the fluid (the convention of experiment/wall_crossing/mesh_shapes.py; the fluid is inside).
The caps close the mesh beyond the open planes: a case's open surfaces cut the duct inside the caps.
"""

from __future__ import annotations

import math

import numpy as np

FULL_TURN = 2.0 * math.pi


def resample(points: np.ndarray, segment_length: float) -> np.ndarray:
    """The polyline through points with every side cut into pieces of about segment_length (the corners kept)."""
    out = [points[0]]
    for first, second in zip(points[:-1], points[1:]):
        pieces = max(1, int(round(float(np.linalg.norm(second - first)) / segment_length)))
        for index in range(1, pieces + 1):
            out.append(first + (second - first) * index / pieces)
    return np.asarray(out)


def _strip(first_ring: np.ndarray, second_ring: np.ndarray) -> list:
    """The triangles between two rings of vertex ids that both start at the angle 0 and run counter-clockwise about
    +x (their counts may differ; mesh_shapes._ring_strip's walk). The normal is e_theta x (the direction from the
    first ring to the second): out of the fluid when the first ring comes first along the closed profile."""
    first_count, second_count = len(first_ring), len(second_ring)
    triangles = []
    first_index = second_index = 0
    while first_index < first_count or second_index < second_count:
        first_vertex = first_ring[first_index % first_count]
        second_vertex = second_ring[second_index % second_count]
        advance_first = second_index == second_count or (
            first_index < first_count and (first_index + 1) * second_count <= (second_index + 1) * first_count)
        if advance_first:
            triangles.append((first_vertex, first_ring[(first_index + 1) % first_count], second_vertex))
            first_index += 1
        else:
            triangles.append((second_vertex, first_vertex, second_ring[(second_index + 1) % second_count]))
            second_index += 1
    return triangles


def revolution_3d(profile, segment_length: float):
    """The closed surface of revolution of the wall profile ((P, 2): x, r with r > 0, x increasing or constant) about
    the x axis, with flat caps at the first and the last x. Rings of max(8, round(2 pi r / segment_length))
    vertices about segment_length apart along the profile and the caps. Returns (vertices (V, 3), triangles (T, 3)
    int64, groups)."""
    profile = np.asarray(profile, dtype=np.float64)
    # the closed outline from the axis out along the first cap, along the wall, and back to the axis
    outline = np.concatenate([[[profile[0, 0], 0.0]], profile, [[profile[-1, 0], 0.0]]])
    stations = resample(outline, float(segment_length))
    wall_first = int(round(profile[0, 1] / segment_length))            # stations of the first cap (after the centre)
    wall_last = len(stations) - 1 - int(round(profile[-1, 1] / segment_length))
    vertices, rings = [], []
    for axial, radius in stations[1:-1]:
        count = max(8, int(round(FULL_TURN * radius / segment_length)))
        angles = FULL_TURN * np.arange(count) / count
        rings.append(len(vertices) + np.arange(count))
        vertices += [(axial, radius * math.cos(angle), radius * math.sin(angle)) for angle in angles]
    first_centre, last_centre = len(vertices), len(vertices) + 1
    vertices += [(stations[0, 0], 0.0, 0.0), (stations[-1, 0], 0.0, 0.0)]
    triangles, groups = [], []
    ring = rings[0]
    for index in range(len(ring)):
        triangles.append((first_centre, ring[(index + 1) % len(ring)], ring[index]))
        groups.append("cap")
    for station, (first_ring, second_ring) in enumerate(zip(rings[:-1], rings[1:]), start=1):
        strip = _strip(first_ring, second_ring)
        triangles += strip
        groups += ["wall" if wall_first <= station < wall_last else "cap"] * len(strip)
    ring = rings[-1]
    for index in range(len(ring)):
        triangles.append((ring[index], ring[(index + 1) % len(ring)], last_centre))
        groups.append("cap")
    return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int64), groups


def check_closed(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    """Every edge in exactly two triangles, once in each direction; the enclosed volume (positive with the normals
    out of the fluid inside)."""
    edges = {}
    for triangle in triangles.tolist():
        for first, second in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            edges[(first, second)] = edges.get((first, second), 0) + 1
    paired = all(count == 1 and edges.get((second, first)) == 1 for (first, second), count in edges.items())
    corners = vertices[triangles]
    volume = float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)
    return {"closed": bool(paired), "volume": volume, "vertices": int(len(vertices)), "triangles": int(len(triangles))}
