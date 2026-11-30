"""
mesh_shapes.py - generators of the test surfaces of the mesh geometry (general geometry phase 2, the triangle meshes;
experiment/v7/utils/wall_mesh_surface_v7.py) and the OBJ writer.

Every generator returns (vertices (V, 3) float64, elements, groups): elements (E, 2) int64 segments in 2-D (z = 0),
(E, 3) int64 triangles in 3-D, groups a list of E group names. The normals point OUT of the fluid, the module's
convention: a 3-D triangle (v0, v1, v2) has the normal (v1 - v0) x (v2 - v0); a 2-D segment v0 -> v1 has the fluid on
its left (the boundary of a fluid region runs counter-clockwise, that of a solid island clockwise).

    2-D  polygon_2d, rotated_square_2d, regular_polygon_2d, circle_2d, annulus_2d
    3-D  box_3d, prism_3d, annular_cylinder_3d, sphere_3d, torus_3d
    write_obj(path, vertices, elements, groups, dimension)
"""

from __future__ import annotations

import math
import pathlib

import numpy as np

FULL_TURN = 2.0 * math.pi


# ---------------------------------------------------------------------------------------------------------------
# 2-D
# ---------------------------------------------------------------------------------------------------------------

def polygon_2d(points, groups=None):
    """The closed polygon through points ((P, 2), counter-clockwise: the fluid inside), one segment per side, the
    side k from the point k to the point k + 1. groups: a name per side (default "wall")."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    count = len(points)
    if count < 3:
        raise ValueError("a polygon needs at least three points")
    vertices = np.column_stack([points, np.zeros(count)])
    first = np.arange(count, dtype=np.int64)
    elements = np.stack([first, (first + 1) % count], axis=1)
    names = ["wall"] * count if groups is None else [str(name) for name in groups]
    if len(names) != count:
        raise ValueError(f"{len(names)} group names for {count} sides")
    return vertices, elements, names


def rotated_square_2d(side: float, degrees: float, centre=(0.0, 0.0), lid_group: bool = True):
    """The square of the given side around centre, turned by degrees (counter-clockwise) about centre: the square
    [-side / 2, side / 2]^2 turned about the origin, then moved to centre. The side that was the top (y = +side / 2)
    before the turn is the group "lid" (with lid_group), the other three "wall". Sides in the order bottom, right,
    top, left."""
    half = 0.5 * float(side)
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    angle = math.radians(float(degrees))
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    points = corners @ turn.T + np.asarray(centre, dtype=np.float64)
    return polygon_2d(points, ["wall", "wall", "lid" if lid_group else "wall", "wall"])


def regular_polygon_2d(count: int, circumradius: float, phase_degrees: float = 0.0):
    """The regular polygon with its vertices at the angles phase + 360 k / count on the circle of circumradius
    around the origin (the fluid inside), group "wall"."""
    angles = math.radians(float(phase_degrees)) + FULL_TURN * np.arange(int(count)) / int(count)
    return polygon_2d(float(circumradius) * np.stack([np.cos(angles), np.sin(angles)], axis=1))


def circle_2d(radius: float, segment_length: float, fluid: str = "inside", centre=(0.0, 0.0), group: str = "wall",
              equal_area: bool = False):
    """The circle as N = max(8, round(2 pi radius / segment_length)) segments with their vertices ON the circle,
    the first at the angle 0: counter-clockwise for the fluid inside, clockwise for the fluid outside (a solid
    disc). equal_area (phase 2 round 9): the vertices on the circle of radius R sqrt(2 pi / (N sin(2 pi / N))), so
    that the polygon encloses the circle's area (the inscribed polygon is smaller by 2/3 of its sagitta on average)."""
    if fluid not in ("inside", "outside"):
        raise ValueError(f"fluid must be inside or outside, not {fluid!r}")
    count = max(8, int(round(FULL_TURN * float(radius) / float(segment_length))))
    angles = FULL_TURN * np.arange(count) / count
    if fluid == "outside":
        angles = -angles
    if equal_area:
        radius = float(radius) * math.sqrt(FULL_TURN / (count * math.sin(FULL_TURN / count)))
    points = float(radius) * np.stack([np.cos(angles), np.sin(angles)], axis=1) + np.asarray(centre, dtype=np.float64)
    return polygon_2d(points, [group] * count)


def annulus_2d(inner_radius: float, outer_radius: float, segment_length: float, equal_area: bool = False):
    """The fluid between two circles around the origin: the outer circle (the fluid inside, group "outer") and the
    inner circle (the fluid outside, group "inner") in one mesh. equal_area: see circle_2d."""
    outer_vertices, outer_elements, outer_groups = circle_2d(outer_radius, segment_length, "inside", group="outer",
                                                             equal_area=equal_area)
    inner_vertices, inner_elements, inner_groups = circle_2d(inner_radius, segment_length, "outside", group="inner",
                                                             equal_area=equal_area)
    return (np.concatenate([outer_vertices, inner_vertices]),
            np.concatenate([outer_elements, inner_elements + len(outer_vertices)]), outer_groups + inner_groups)


# ---------------------------------------------------------------------------------------------------------------
# 3-D
# ---------------------------------------------------------------------------------------------------------------

# the faces of a box as quads seen counter-clockwise from outside; the corner x_bit + 2 y_bit + 4 z_bit
BOX_FACES = (("x-", (0, 4, 6, 2)), ("x+", (1, 3, 7, 5)), ("y-", (0, 1, 5, 4)), ("y+", (2, 6, 7, 3)),
             ("z-", (0, 2, 3, 1)), ("z+", (4, 5, 7, 6)))


def box_3d(lower, upper, rotation=None, groups=None):
    """The box [lower, upper] full of fluid as 12 triangles. rotation: a 3 x 3 rotation matrix applied about the
    origin. groups: {face name: group name} for the faces "x-", "x+", "y-", "y+", "z-", "z+" (named before the
    rotation); the faces it leaves out are "wall"."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    groups = dict(groups or {})
    unknown = sorted(set(groups) - {name for name, quad in BOX_FACES})
    if unknown:
        raise ValueError(f"unknown box faces {unknown}")
    corner = np.arange(8)
    vertices = np.stack([np.where(corner & 1, upper[0], lower[0]), np.where(corner & 2, upper[1], lower[1]),
                         np.where(corner & 4, upper[2], lower[2])], axis=1).astype(np.float64)
    if rotation is not None:
        rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        if np.linalg.det(rotation) <= 0.0:
            raise ValueError("rotation must be a proper rotation (a reflection would turn the normals inside out)")
        vertices = vertices @ rotation.T
    elements, names = [], []
    for name, quad in BOX_FACES:
        elements += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
        names += [groups.get(name, "wall")] * 2
    return vertices, np.array(elements, dtype=np.int64), names


def prism_3d(polygon_points_2d, z_lower: float, z_upper: float):
    """The right prism over a convex polygon ((P, 2), counter-clockwise) from z_lower to z_upper, full of fluid:
    every side a quad of 2 triangles (group "side"), the two caps fans from the polygon's centroid (groups
    "bottom", "top")."""
    polygon = np.asarray(polygon_points_2d, dtype=np.float64).reshape(-1, 2)
    count = len(polygon)
    if count < 3:
        raise ValueError("a prism needs a polygon of at least three points")
    following = np.roll(polygon, -1, axis=0)
    edge = following - polygon
    turn = edge[:, 0] * np.roll(edge, -1, axis=0)[:, 1] - edge[:, 1] * np.roll(edge, -1, axis=0)[:, 0]
    if np.any(turn <= 0.0):
        raise ValueError("the polygon must be convex and counter-clockwise")
    cross = polygon[:, 0] * following[:, 1] - following[:, 0] * polygon[:, 1]
    centroid = ((polygon + following) * cross[:, None]).sum(axis=0) / (3.0 * cross.sum())
    # vertices: the bottom ring, the top ring, the bottom centre, the top centre
    vertices = np.concatenate([np.column_stack([polygon, np.full(count, float(z_lower))]),
                               np.column_stack([polygon, np.full(count, float(z_upper))]),
                               [[centroid[0], centroid[1], float(z_lower)]],
                               [[centroid[0], centroid[1], float(z_upper)]]])
    bottom_centre, top_centre = 2 * count, 2 * count + 1
    elements, names = [], []
    for side_index in range(count):
        next_index = (side_index + 1) % count
        elements += [(side_index, next_index, count + next_index), (side_index, count + next_index, count + side_index)]
        names += ["side"] * 2
    for side_index in range(count):
        elements.append((bottom_centre, (side_index + 1) % count, side_index))
        names.append("bottom")
    for side_index in range(count):
        elements.append((top_centre, count + side_index, count + (side_index + 1) % count))
        names.append("top")
    return vertices, np.array(elements, dtype=np.int64), names


def _ring_strip(outer_ring: np.ndarray, inner_ring: np.ndarray, upward: bool) -> list:
    """The triangles of the flat ring between two circles of vertices that both start at the angle 0 and run
    counter-clockwise (their counts may differ): walk around, each time advancing along the rim that is behind in
    angle. upward: the normals along +z, else along -z."""
    outer_count, inner_count = len(outer_ring), len(inner_ring)
    triangles = []
    outer_index = inner_index = 0
    while outer_index < outer_count or inner_index < inner_count:
        outer_vertex = outer_ring[outer_index % outer_count]
        inner_vertex = inner_ring[inner_index % inner_count]
        # the next vertex of the outer rim is at the turn (outer_index + 1) / outer_count, the inner rim's likewise
        advance_outer = inner_index == inner_count or (
            outer_index < outer_count and (outer_index + 1) * inner_count <= (inner_index + 1) * outer_count)
        if advance_outer:
            triangle = (outer_vertex, outer_ring[(outer_index + 1) % outer_count], inner_vertex)
            outer_index += 1
        else:
            triangle = (inner_vertex, outer_vertex, inner_ring[(inner_index + 1) % inner_count])
            inner_index += 1
        triangles.append(triangle if upward else (triangle[0], triangle[2], triangle[1]))
    return triangles


def annular_cylinder_3d(inner_radius: float, outer_radius: float, z_lower: float, z_upper: float,
                        segment_length: float):
    """The fluid between two coaxial cylinders (the axis z through the origin) closed by two flat ring plates: the
    outer wall (group "outer"), the inner wall (group "inner", its normals toward the axis), the plates (groups
    "bottom", "top"). Each circle has max(8, round(2 pi radius / segment_length)) vertices, the walls rows of
    height about segment_length; the plates join the two circles' different vertex counts by a strip."""
    outer_count = max(8, int(round(FULL_TURN * float(outer_radius) / float(segment_length))))
    inner_count = max(8, int(round(FULL_TURN * float(inner_radius) / float(segment_length))))
    row_count = max(1, int(round((float(z_upper) - float(z_lower)) / float(segment_length))))
    heights = np.linspace(float(z_lower), float(z_upper), row_count + 1)

    def wall_vertices(radius: float, count: int) -> np.ndarray:
        angles = FULL_TURN * np.arange(count) / count
        ring = float(radius) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return np.concatenate([np.column_stack([ring, np.full(count, height)]) for height in heights])

    vertices = np.concatenate([wall_vertices(outer_radius, outer_count), wall_vertices(inner_radius, inner_count)])
    inner_offset = (row_count + 1) * outer_count
    elements, names = [], []
    for row_index in range(row_count):
        for column_index in range(outer_count):
            lower_first = row_index * outer_count + column_index
            lower_second = row_index * outer_count + (column_index + 1) % outer_count
            upper_first, upper_second = lower_first + outer_count, lower_second + outer_count
            elements += [(lower_first, lower_second, upper_second), (lower_first, upper_second, upper_first)]
            names += ["outer"] * 2
    for row_index in range(row_count):
        for column_index in range(inner_count):
            lower_first = inner_offset + row_index * inner_count + column_index
            lower_second = inner_offset + row_index * inner_count + (column_index + 1) % inner_count
            upper_first, upper_second = lower_first + inner_count, lower_second + inner_count
            elements += [(lower_first, upper_second, lower_second), (lower_first, upper_first, upper_second)]
            names += ["inner"] * 2
    bottom = _ring_strip(np.arange(outer_count), inner_offset + np.arange(inner_count), upward=False)
    top = _ring_strip(row_count * outer_count + np.arange(outer_count),
                      inner_offset + row_count * inner_count + np.arange(inner_count), upward=True)
    elements += bottom + top
    names += ["bottom"] * len(bottom) + ["top"] * len(top)
    return vertices, np.array(elements, dtype=np.int64), names


def sphere_3d(radius: float, segment_length: float, equal_volume: bool = False):
    """The sphere around the origin full of fluid: an icosphere (an icosahedron whose triangles are cut in four, the
    new vertices pushed onto the sphere) refined until no edge is longer than segment_length. Group "wall".
    equal_volume (phase 2 round 9): the vertices scaled so that the mesh encloses the sphere's volume."""
    golden = 0.5 * (1.0 + math.sqrt(5.0))
    vertices = np.array([(-1, golden, 0), (1, golden, 0), (-1, -golden, 0), (1, -golden, 0),
                         (0, -1, golden), (0, 1, golden), (0, -1, -golden), (0, 1, -golden),
                         (golden, 0, -1), (golden, 0, 1), (-golden, 0, -1), (-golden, 0, 1)], dtype=np.float64)
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    elements = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                         (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)], dtype=np.int64)

    def longest_edge() -> float:
        corners = vertices[elements]
        return float(max(np.linalg.norm(corners[:, local] - corners[:, (local + 1) % 3], axis=1).max()
                         for local in range(3)))

    while float(radius) * longest_edge() > float(segment_length):
        vertex_count = len(vertices)
        start = elements.reshape(-1)                         # the sides v0 v1, v1 v2, v2 v0 of every triangle
        end = elements[:, [1, 2, 0]].reshape(-1)
        key, side_edge = np.unique(np.minimum(start, end) * vertex_count + np.maximum(start, end),
                                   return_inverse=True)
        middle = vertices[key // vertex_count] + vertices[key % vertex_count]
        middle /= np.linalg.norm(middle, axis=1)[:, None]
        vertices = np.concatenate([vertices, middle])
        middle_id = vertex_count + side_edge.reshape(-1, 3)
        elements = np.concatenate([
            np.stack([elements[:, 0], middle_id[:, 0], middle_id[:, 2]], axis=1),
            np.stack([elements[:, 1], middle_id[:, 1], middle_id[:, 0]], axis=1),
            np.stack([elements[:, 2], middle_id[:, 2], middle_id[:, 1]], axis=1),
            middle_id])
    if equal_volume:
        corners = vertices[elements]
        enclosed = abs(float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())) / 6.0
        vertices = vertices * ((4.0 / 3.0) * math.pi / enclosed) ** (1.0 / 3.0)
    return float(radius) * vertices, elements, ["wall"] * len(elements)


def torus_3d(major_radius: float, minor_radius: float, segment_length: float):
    """The torus around the z axis (the tube's centre line the circle of major_radius in the plane z = 0, the tube
    of minor_radius) with the fluid inside the tube: quads of about segment_length cut in two triangles, the count
    around the axis taken on the outer equator so that no quad side exceeds segment_length. Group "wall"."""
    major_count = max(8, int(math.ceil(FULL_TURN * (float(major_radius) + float(minor_radius))
                                       / float(segment_length))))
    minor_count = max(8, int(round(FULL_TURN * float(minor_radius) / float(segment_length))))
    major_angle = np.repeat(FULL_TURN * np.arange(major_count) / major_count, minor_count)
    minor_angle = np.tile(FULL_TURN * np.arange(minor_count) / minor_count, major_count)
    ring_radius = float(major_radius) + float(minor_radius) * np.cos(minor_angle)
    vertices = np.stack([ring_radius * np.cos(major_angle), ring_radius * np.sin(major_angle),
                         float(minor_radius) * np.sin(minor_angle)], axis=1)
    major_index = np.repeat(np.arange(major_count), minor_count)
    minor_index = np.tile(np.arange(minor_count), major_count)
    next_major = (major_index + 1) % major_count
    next_minor = (minor_index + 1) % minor_count
    first = major_index * minor_count + minor_index
    second = next_major * minor_count + minor_index
    third = next_major * minor_count + next_minor
    fourth = major_index * minor_count + next_minor
    elements = np.concatenate([np.stack([first, second, third], axis=1), np.stack([first, third, fourth], axis=1)])
    return vertices, elements.astype(np.int64), ["wall"] * len(elements)


# ---------------------------------------------------------------------------------------------------------------
# the writer
# ---------------------------------------------------------------------------------------------------------------

def write_obj(path, vertices, elements, groups, dimension: int) -> None:
    """An OBJ file of a generated surface: `v x y z` (2-D: `v x y 0`), `g <name>` where the group changes, then
    `f a b c` (3-D) or `l a b` (2-D, one segment per line), the vertex references counted from 1. The coordinates
    are written with all their digits (they read back bit for bit)."""
    if dimension not in (2, 3):
        raise ValueError(f"dimension must be 2 or 3, not {dimension!r}")
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    elements = np.asarray(elements, dtype=np.int64).reshape(-1, dimension)
    groups = [str(name) for name in groups]
    if len(groups) != len(elements):
        raise ValueError(f"{len(groups)} group names for {len(elements)} elements")
    keyword = "f" if dimension == 3 else "l"
    lines = [f"# {len(vertices)} vertices, {len(elements)} {'triangles' if dimension == 3 else 'segments'}; "
             f"the normals point out of the fluid"]
    for vertex in vertices.tolist():
        third = repr(vertex[2]) if dimension == 3 else "0"
        lines.append(f"v {vertex[0]!r} {vertex[1]!r} {third}")
    current_group = None
    for element, name in zip(elements.tolist(), groups):
        if name != current_group:
            lines.append(f"g {name}")
            current_group = name
        lines.append(keyword + " " + " ".join(str(vertex_id + 1) for vertex_id in element))
    pathlib.Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
