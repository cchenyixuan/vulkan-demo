"""
_test_wall_mesh_surface.py - the tests of the mesh surface queries (experiment/v7/utils/wall_mesh_surface_v7.py) on
the generated shapes of mesh_shapes.py: plain asserts, and the measured numbers printed as a table (test, quantity,
measured, limit). CPU only.

    .venv/Scripts/python.exe -m experiment.wall_crossing._test_wall_mesh_surface [--quick] [--workers N]

    shapes      every generator: check() closed and oriented, the volume against the closed form
     1 box      the unit cube and a rotated box: sigma against the box's signed distance (1e-12); the same answer
                bit for bit whatever the threads and the acceleration length
     2 sphere   sphere_3d(0.5, 0.02): sigma against 0.5 - |p| within the facet sagitta bound
     3 torus    torus_3d(0.4, 0.1, 0.01): sigma against the torus's signed distance, the volume against 2 pi^2 R r^2
     4 2-D      the regular hexagon and the rotated square against the convex polygon's signed distance (1e-12);
                the annulus against min(1 - |p|, |p| - 0.5) within the sagitta bound, its area against pi (1 - 0.25)
     5 check    a missing triangle, a flipped triangle, a triangle met three times, degenerate triangles; 2-D likewise
     6 feature  feature_edges of the cube, the hexagonal prism, an L-shaped prism (one reflex edge), the sphere, the
                2-D square, circle and L; feature_distance against the brute force
     7 nearest  the feature, its id, the closest point and the pseudonormal next to a face, an edge, a corner; the
                sign next to a convex and a reflex edge; the search against the brute force over every element
     8 junction junction_bodies of the rotated square with its lid as body 1 and of the box with its lid as body 1
     9 timing   1e6 points within 0.1 of the cube (12 triangles), 1e6 points within 0.05 of a torus of ~1e5
                triangles, 2e5 points against a circle of 5,000 segments
    10 files    write_obj + load_mesh (groups to bodies, 3-D and 2-D), fluid: outside, binary and ASCII STL, two
                files welded into one closed surface, the OBJ syntax, the errors

--quick takes a tenth of the points of the timings.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys
import tempfile
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.v7.utils import wall_mesh_surface_v7 as surface_module          # noqa: E402
from experiment.wall_crossing import mesh_shapes                                # noqa: E402

EXACT_TOLERANCE = 1e-12
WORKERS = -1


# ---------------------------------------------------------------------------------------------------------------
# the table, the closed forms
# ---------------------------------------------------------------------------------------------------------------

def report(test: str, quantity: str, measured, limit="") -> None:
    def text(value) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (bool, np.bool_)):
            return str(bool(value))
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return f"{float(value):.3e}"
    print(f"{test:<10s} {quantity:<78s} {text(measured):>18s}  {text(limit):<16s}".rstrip(), flush=True)


def surface_of(shape, dimension: int, bodies=None) -> surface_module.MeshSurface:
    """The MeshSurface of a generator's (vertices, elements, groups)."""
    return surface_module.MeshSurface(dimension=dimension, vertices=shape[0], elements=shape[1], element_body=bodies,
                                      workers=WORKERS)


def rotation_matrix(degrees: float, axis) -> np.ndarray:
    angle = math.radians(degrees)
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def box_signed_distance(points: np.ndarray, lower, upper) -> np.ndarray:
    """Inside the box the distance to the nearest face (positive), outside the distance to the box (negative)."""
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    excess = np.abs(points - 0.5 * (lower + upper)) - 0.5 * (upper - lower)
    outside = np.linalg.norm(np.maximum(excess, 0.0), axis=1)
    return np.where(excess.max(axis=1) > 0.0, -outside, -excess.max(axis=1))


def segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The distance of every point to one segment."""
    edge = end - start
    parameter = np.clip((points - start) @ edge / (edge @ edge), 0.0, 1.0)
    return np.linalg.norm(points - start - parameter[:, None] * edge, axis=1)


def convex_polygon_signed_distance(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """A convex counter-clockwise polygon ((P, 2)): inside the distance to the nearest side's line (positive),
    outside the distance to the nearest side (negative). points (N, 3), z ignored."""
    planar = points[:, :2]
    inside_depth = np.full(len(planar), np.inf)
    boundary_distance = np.full(len(planar), np.inf)
    for side_index in range(len(polygon)):
        start, end = polygon[side_index], polygon[(side_index + 1) % len(polygon)]
        tangent = (end - start) / np.linalg.norm(end - start)
        outward = np.array([tangent[1], -tangent[0]])
        inside_depth = np.minimum(inside_depth, -(planar - start) @ outward)
        boundary_distance = np.minimum(boundary_distance, segment_distance(planar, start, end))
    return np.where(inside_depth >= 0.0, inside_depth, -boundary_distance)


def torus_signed_distance(points: np.ndarray, major_radius: float, minor_radius: float) -> np.ndarray:
    return minor_radius - np.hypot(np.hypot(points[:, 0], points[:, 1]) - major_radius, points[:, 2])


def planar_points(generator, lower: float, upper: float, count: int) -> np.ndarray:
    points = np.zeros((count, 3))
    points[:, :2] = generator.uniform(lower, upper, (count, 2))
    return points


def l_prism() -> tuple:
    """The prism over the L-shaped polygon (0,0) (2,0) (2,1) (1,1) (1,2) (0,2), z from 0 to 1, full of fluid: the
    caps are fans from the reflex corner (1,1), from which the whole L is visible."""
    polygon = np.array([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], dtype=np.float64)
    count = len(polygon)
    vertices = np.concatenate([np.column_stack([polygon, np.zeros(count)]), np.column_stack([polygon, np.ones(count)])])
    elements, groups = [], []
    for side_index in range(count):
        next_index = (side_index + 1) % count
        elements += [(side_index, next_index, count + next_index), (side_index, count + next_index, count + side_index)]
        groups += ["side"] * 2
    for first, second in ((4, 5), (5, 0), (0, 1), (1, 2)):
        elements.append((3, second, first))
        groups.append("bottom")
        elements.append((count + 3, count + first, count + second))
        groups.append("top")
    return vertices, np.array(elements, dtype=np.int64), groups


# ---------------------------------------------------------------------------------------------------------------
# the tests
# ---------------------------------------------------------------------------------------------------------------

def test_shapes() -> None:
    hexagon = mesh_shapes.regular_polygon_2d(6, 1.0)
    turn = rotation_matrix(37.0, (1.0, 2.0, 3.0))

    def polygon_area(count: int, radius: float) -> float:
        return 0.5 * count * radius ** 2 * math.sin(2.0 * math.pi / count)

    outer_count, inner_count = round(2.0 * math.pi * 1.0 / 0.05), round(2.0 * math.pi * 0.5 / 0.05)
    cases = [
        ("polygon_2d (L)", 2, mesh_shapes.polygon_2d([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]), 3.0, 1e-14),
        ("rotated_square_2d", 2, mesh_shapes.rotated_square_2d(1.5, 30.0, (0.2, -0.1)), 2.25, 1e-14),
        ("regular_polygon_2d (6)", 2, hexagon, 1.5 * math.sqrt(3.0), 1e-14),
        ("circle_2d", 2, mesh_shapes.circle_2d(1.0, 0.01), math.pi, 1e-4),
        ("annulus_2d", 2, mesh_shapes.annulus_2d(0.5, 1.0, 0.005), math.pi * 0.75, 1e-4),
        ("box_3d", 3, mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 1.0, 1e-14),
        ("box_3d rotated", 3, mesh_shapes.box_3d((-0.4, -0.3, -0.5), (0.6, 0.5, 0.2), turn), 0.56, 1e-14),
        ("prism_3d (hexagon)", 3, mesh_shapes.prism_3d(hexagon[0][:, :2], -0.5, 0.5), 1.5 * math.sqrt(3.0), 1e-14),
        ("annular_cylinder_3d", 3, mesh_shapes.annular_cylinder_3d(0.5, 1.0, 0.0, 0.5, 0.05),
         0.5 * (polygon_area(outer_count, 1.0) - polygon_area(inner_count, 0.5)), 1e-13),
        ("sphere_3d", 3, mesh_shapes.sphere_3d(0.5, 0.02), 4.0 / 3.0 * math.pi * 0.125, 1e-3),
        ("torus_3d", 3, mesh_shapes.torus_3d(0.4, 0.1, 0.01), 2.0 * math.pi ** 2 * 0.4 * 0.01, 1e-2),
        ("L prism (inline)", 3, l_prism(), 3.0, 1e-14),
    ]
    for name, dimension, shape, volume, tolerance in cases:
        assert len(shape[2]) == len(shape[1]), name
        state = surface_of(shape, dimension).check()
        assert state["closed"] and state["orientation_consistent"] and state["degenerate"] == 0, (name, state)
        assert state["open_edges"] == 0 and state["nonmanifold_edges"] == 0 and state["volume"] > 0.0, (name, state)
        assert state["components"] == (2 if name == "annulus_2d" else 1), (name, state)
        error = abs(state["volume"] / volume - 1.0)
        report("shapes", f"{name}: {state['elements']} elements, closed, volume relative error", error, tolerance)
        assert error <= tolerance, (name, state["volume"], volume)
    cylinder = surface_of(mesh_shapes.annular_cylinder_3d(0.5, 1.0, 0.0, 0.5, 0.05), 3).check()
    error = abs(cylinder["volume"] / (math.pi * 0.75 * 0.5) - 1.0)
    report("shapes", "annular_cylinder_3d: volume against pi (Ro^2 - Ri^2) H, relative", error, 1e-2)
    assert error <= 1e-2
    # the clockwise circle is a solid disc in an unbounded fluid: a negative area
    disc = surface_of(mesh_shapes.circle_2d(1.0, 0.01, fluid="outside"), 2).check()
    assert disc["closed"] and disc["orientation_consistent"] and disc["volume"] < 0.0, disc


def test_box(generator) -> None:
    cube = surface_of(mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 3)
    points = generator.uniform(-0.3, 1.3, (20000, 3))
    reference = box_signed_distance(points, (0, 0, 0), (1, 1, 1))
    sigma = cube.signed_distance(points)
    error = np.abs(sigma - reference).max()
    report("1 box", "unit cube, 2e4 points in [-0.3, 1.3]^3: max |sigma - exact|", error, EXACT_TOLERANCE)
    assert error <= EXACT_TOLERANCE
    assert np.all(np.sign(sigma) == np.sign(reference))

    lower, upper = np.array([-0.4, -0.3, -0.5]), np.array([0.6, 0.5, 0.2])
    turn = rotation_matrix(37.0, (1.0, 2.0, 3.0))
    box = surface_of(mesh_shapes.box_3d(lower, upper, turn), 3)
    local = generator.uniform(lower - 0.3, upper + 0.3, (20000, 3))
    error = np.abs(box.signed_distance(local @ turn.T) - box_signed_distance(local, lower, upper)).max()
    report("1 box", "rotated box, 2e4 points: max |sigma - exact|", error, EXACT_TOLERANCE)
    assert error <= EXACT_TOLERANCE

    # the answer does not depend on the threads or on the acceleration length
    reference = cube.nearest(points)
    lower_bound, upper_bound = cube.distance_bound(points)
    assert np.all(lower_bound <= reference.distance) and np.all(reference.distance <= upper_bound)
    variants = 0
    for workers, acceleration_length in ((1, None), (3, 0.11), (WORKERS, 0.37), (WORKERS, 100.0)):
        other = surface_module.MeshSurface(3, cube.vertices, cube.elements, workers=workers,
                                           acceleration_length=acceleration_length)
        result = other.nearest(points)
        assert np.array_equal(result.distance, reference.distance), (workers, acceleration_length)
        assert np.array_equal(result.element, reference.element), (workers, acceleration_length)
        assert np.array_equal(result.points, reference.points) and np.array_equal(result.feature, reference.feature)
        assert np.array_equal(result.feature_id, reference.feature_id)
        assert np.array_equal(result.normal, reference.normal)
        lower_bound, upper_bound = other.distance_bound(points)
        assert np.all(lower_bound <= reference.distance) and np.all(reference.distance <= upper_bound)
        variants += 1
    cube.acceleration_length = 0.05                          # set after the first query: the search is rebuilt
    assert cube.search_summary()["search_elements"] > 1000
    assert np.array_equal(cube.nearest(points).distance, reference.distance)
    report("1 box", "same nearest() bit for bit: threads 1 / 3 / all, acceleration lengths", variants + 1, "")


def test_sphere(generator) -> None:
    radius, segment_length = 0.5, 0.02
    sphere = surface_of(mesh_shapes.sphere_3d(radius, segment_length), 3)
    state = sphere.check()
    assert state["edge_maximum"] <= segment_length
    direction = generator.normal(size=(50000, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    points = direction * (radius + generator.uniform(-0.1, 0.1, 50000))[:, None]
    error = np.abs(sphere.signed_distance(points) - (radius - np.linalg.norm(points, axis=1))).max()
    nominal = segment_length ** 2 / (8.0 * radius)
    bound = 1.5 * nominal
    report("2 sphere", f"{state['elements']} triangles, longest edge", state["edge_maximum"], segment_length)
    report("2 sphere", "5e4 points with | |p| - 0.5 | < 0.1: max |sigma - exact|", error, bound)
    report("2 sphere", "  the bound: 1.5 x segment_length^2 / (8 R), the 1x value", nominal, "")
    assert error <= bound


def test_torus(generator) -> None:
    major_radius, minor_radius, segment_length = 0.4, 0.1, 0.01
    torus = surface_of(mesh_shapes.torus_3d(major_radius, minor_radius, segment_length), 3)
    state = torus.check()
    major_angle = generator.uniform(0.0, 2.0 * math.pi, 50000)
    minor_angle = generator.uniform(0.0, 2.0 * math.pi, 50000)
    tube = minor_radius + generator.uniform(-0.05, 0.05, 50000)
    ring = major_radius + tube * np.cos(minor_angle)
    points = np.stack([ring * np.cos(major_angle), ring * np.sin(major_angle), tube * np.sin(minor_angle)], axis=1)
    error = np.abs(torus.signed_distance(points) - torus_signed_distance(points, major_radius, minor_radius)).max()
    nominal = segment_length ** 2 / (8.0 * minor_radius)
    bound = 1.5 * nominal
    report("3 torus", f"{state['elements']} triangles; 5e4 points within 0.05: max |sigma - exact|", error, bound)
    report("3 torus", "  the bound: 1.5 x segment_length^2 / (8 r), the 1x value", nominal, "")
    assert error <= bound
    volume_error = abs(state["volume"] / (2.0 * math.pi ** 2 * major_radius * minor_radius ** 2) - 1.0)
    report("3 torus", "volume against 2 pi^2 R r^2, relative error", volume_error, 1e-2)
    assert volume_error < 1e-2


def test_planar(generator) -> None:
    hexagon_shape = mesh_shapes.regular_polygon_2d(6, 1.0, 10.0)
    hexagon = surface_of(hexagon_shape, 2)
    points = planar_points(generator, -1.5, 1.5, 20000)
    reference = convex_polygon_signed_distance(points, hexagon_shape[0][:, :2])
    error = np.abs(hexagon.signed_distance(points) - reference).max()
    report("4 2-D", "regular hexagon, 2e4 points: max |sigma - exact|", error, EXACT_TOLERANCE)
    assert error <= EXACT_TOLERANCE

    square_shape = mesh_shapes.rotated_square_2d(1.0, 30.0, (0.2, -0.1))
    square = surface_of(square_shape, 2)
    points = planar_points(generator, -1.0, 1.2, 20000)
    reference = convex_polygon_signed_distance(points, square_shape[0][:, :2])
    sigma = square.signed_distance(points)
    error = np.abs(sigma - reference).max()
    report("4 2-D", "square turned by 30 degrees, 2e4 points: max |sigma - exact|", error, EXACT_TOLERANCE)
    assert error <= EXACT_TOLERANCE
    lifted = points + np.array([0.0, 0.0, 0.7])              # z is ignored in 2-D
    assert np.array_equal(square.signed_distance(lifted), sigma)
    assert np.array_equal(square.signed_distance(points[:, :2]), sigma)

    segment_length = 0.005
    annulus = surface_of(mesh_shapes.annulus_2d(0.5, 1.0, segment_length), 2)
    state = annulus.check()
    points = planar_points(generator, -1.2, 1.2, 50000)
    distance_to_centre = np.hypot(points[:, 0], points[:, 1])
    error = np.abs(annulus.signed_distance(points) - np.minimum(1.0 - distance_to_centre,
                                                                 distance_to_centre - 0.5)).max()
    nominal = segment_length ** 2 / (8.0 * 0.5)
    bound = 1.01 * nominal
    report("4 2-D", f"annulus, {state['elements']} segments, 5e4 points: max |sigma - exact|", error, bound)
    report("4 2-D", "  the bound: 1.01 x segment_length^2 / (8 R_inner), the 1x value", nominal, "")
    assert error <= bound
    area_error = abs(state["volume"] / (math.pi * 0.75) - 1.0)
    report("4 2-D", "annulus: shoelace area against pi (1 - 0.25), relative error", area_error, 1e-4)
    assert area_error < 1e-4


def test_check() -> None:
    vertices, elements, groups = mesh_shapes.box_3d((0, 0, 0), (1, 1, 1))
    state = surface_module.MeshSurface(3, vertices, elements[1:]).check()
    report("5 check", "cube less one triangle: closed, open_edges", f"{state['closed']}, {state['open_edges']}",
           "False, 3")
    assert state["closed"] is False and state["open_edges"] == 3 and state["elements"] == 11
    assert state["orientation_consistent"] is True and state["nonmanifold_edges"] == 0

    flipped = elements.copy()
    flipped[0] = flipped[0, ::-1]
    state = surface_module.MeshSurface(3, vertices, flipped).check()
    report("5 check", "one triangle flipped: orientation_consistent, inconsistent_edges",
           f"{state['orientation_consistent']}, {state['inconsistent_edges']}", "False, 3")
    assert state["orientation_consistent"] is False and state["inconsistent_edges"] == 3 and state["closed"] is True

    state = surface_module.MeshSurface(3, vertices, np.concatenate([elements, elements[:1]])).check()
    report("5 check", "one triangle twice: closed, nonmanifold_edges",
           f"{state['closed']}, {state['nonmanifold_edges']}", "False, 3")
    assert state["closed"] is False and state["nonmanifold_edges"] == 3

    # a triangle without area: the three corners on one line (the middle of an edge added as a vertex)
    extended = np.concatenate([vertices, [[0.5, 0.0, 0.0]]])
    sliver = surface_module.MeshSurface(3, extended, np.concatenate([elements, [[0, 8, 1]]]), workers=WORKERS)
    state = sliver.check()
    report("5 check", "a triangle with its corners on one line: degenerate", state["degenerate"], 1)
    assert state["degenerate"] == 1 and state["elements"] == 13
    assert np.all(sliver.element_normals[12] == 0.0)
    points = np.random.default_rng(5).uniform(-0.3, 1.3, (2000, 3))
    error = np.abs(sliver.signed_distance(points) - box_signed_distance(points, (0, 0, 0), (1, 1, 1))).max()
    assert error <= EXACT_TOLERANCE                           # the search leaves the degenerate triangle out

    two_cubes = surface_module.MeshSurface(3, np.concatenate([vertices, vertices + 3.0]),
                                           np.concatenate([elements, elements + 8])).check()
    assert two_cubes["components"] == 2 and two_cubes["closed"] and abs(two_cubes["volume"] - 2.0) < 1e-14

    square_vertices, square_elements, square_groups = mesh_shapes.rotated_square_2d(1.0, 0.0)
    state = surface_module.MeshSurface(2, square_vertices, square_elements[:3]).check()
    assert state["closed"] is False and state["open_edges"] == 2 and state["orientation_consistent"] is True
    reversed_side = square_elements.copy()
    reversed_side[1] = reversed_side[1, ::-1]
    state = surface_module.MeshSurface(2, square_vertices, reversed_side).check()
    report("5 check", "2-D square, one side reversed: orientation_consistent, inconsistent",
           f"{state['orientation_consistent']}, {state['inconsistent_edges']}", "False, 2")
    assert state["closed"] is True and state["orientation_consistent"] is False and state["inconsistent_edges"] == 2
    empty = surface_module.MeshSurface(3, np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    assert empty.check()["closed"] is False and empty.check()["components"] == 0
    assert np.all(empty.signed_distance(np.zeros((2, 3))) == np.inf)
    assert np.all(empty.nearest(np.zeros((2, 3))).element == -1)
    assert np.all(np.isinf(empty.distance_bound(np.zeros((2, 3)))))


def brute_force_edge_distance(points: np.ndarray, vertices: np.ndarray, edges: np.ndarray) -> np.ndarray:
    distance = np.full(len(points), np.inf)
    for first, second in edges:
        distance = np.minimum(distance, segment_distance(points, vertices[first], vertices[second]))
    return distance


def test_features(generator) -> None:
    cube = surface_of(mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 3)
    features = cube.feature_edges()
    error = np.abs(features.fluid_angle_degrees - 90.0).max()
    report("6 feature", f"cube: {len(features.edges)} feature edges, max |fluid angle - 90|", error, 1e-9)
    assert len(features.edges) == 12 and error <= 1e-9
    assert np.all(np.abs(np.linalg.norm(cube.vertices[features.edges[:, 1]] - cube.vertices[features.edges[:, 0]],
                                        axis=1) - 1.0) < 1e-14)        # the 12 edges, not the 6 diagonals
    assert np.array_equal(cube.edges[features.feature_ids], features.edges) and len(features.vertices) == 0
    assert len(cube.edges) == 18 and np.all(cube.edge_elements >= 0)
    points = generator.uniform(-0.3, 1.3, (20000, 3))
    error = np.abs(cube.feature_distance(points) - brute_force_edge_distance(points, cube.vertices,
                                                                             features.edges)).max()
    report("6 feature", "cube: feature_distance against the 12 edges, 2e4 points", error, EXACT_TOLERANCE)
    assert error <= EXACT_TOLERANCE

    hexagon = mesh_shapes.regular_polygon_2d(6, 1.0)
    prism = surface_of(mesh_shapes.prism_3d(hexagon[0][:, :2], 0.0, 1.5), 3)
    features = prism.feature_edges()
    vertical = np.abs(features.fluid_angle_degrees - 120.0) < 1e-9
    cap = np.abs(features.fluid_angle_degrees - 90.0) < 1e-9
    report("6 feature", "hexagonal prism: edges at 120 / at 90 degrees", f"{vertical.sum()} / {cap.sum()}", "6 / 12")
    assert len(features.edges) == 18 and vertical.sum() == 6 and cap.sum() == 12
    edge_vectors = prism.vertices[features.edges[:, 1]] - prism.vertices[features.edges[:, 0]]
    assert np.all(np.abs(edge_vectors[vertical, :2]) < 1e-14) and np.all(np.abs(edge_vectors[cap, 2]) < 1e-14)

    prism_l = surface_of(l_prism(), 3)
    features = prism_l.feature_edges()
    reflex = np.abs(features.fluid_angle_degrees - 270.0) < 1e-9
    convex = np.abs(features.fluid_angle_degrees - 90.0) < 1e-9
    report("6 feature", "L prism: edges at 270 / at 90 degrees", f"{reflex.sum()} / {convex.sum()}", "1 / 17")
    assert len(features.edges) == 18 and reflex.sum() == 1 and convex.sum() == 17
    reflex_corners = prism_l.vertices[features.edges[reflex][0]]
    assert np.all(reflex_corners[:, :2] == 1.0) and sorted(reflex_corners[:, 2]) == [0.0, 1.0]
    points = generator.uniform(-0.3, 2.3, (5000, 3))
    error = np.abs(prism_l.feature_distance(points) - brute_force_edge_distance(points, prism_l.vertices,
                                                                                features.edges)).max()
    assert error <= EXACT_TOLERANCE

    sphere = surface_of(mesh_shapes.sphere_3d(0.5, 0.05), 3)
    features = sphere.feature_edges(30.0)
    report("6 feature", "sphere: feature edges at 30 degrees", len(features.edges), 0)
    assert len(features.edges) == 0 and features.edges.shape == (0, 2)
    assert np.all(np.isinf(sphere.feature_distance(points)))
    assert len(sphere.feature_edges(1.0).edges) > 0           # every edge of the icosphere turns by more than 1

    square = surface_of(mesh_shapes.rotated_square_2d(1.0, 30.0), 2)
    features = square.feature_edges()
    error = np.abs(features.fluid_angle_degrees - 90.0).max()
    report("6 feature", f"2-D square: {len(features.vertices)} corners, max |fluid angle - 90|", error, 1e-9)
    assert len(features.vertices) == 4 and error <= 1e-9 and np.array_equal(features.edges[:, 0], features.vertices)
    assert np.array_equal(features.edges[:, 1], features.vertices) and len(square.edges) == 0
    points = planar_points(generator, -1.0, 1.0, 5000)
    corner_distance = np.linalg.norm(points[:, None, :] - square.vertices[None, :, :], axis=2).min(axis=1)
    assert np.abs(square.feature_distance(points) - corner_distance).max() <= EXACT_TOLERANCE

    circle = surface_of(mesh_shapes.circle_2d(1.0, 0.05), 2)
    report("6 feature", "2-D circle polyline: corners at 30 degrees", len(circle.feature_edges().vertices), 0)
    assert len(circle.feature_edges().vertices) == 0 and np.all(np.isinf(circle.feature_distance(points)))

    polygon_l = surface_of(mesh_shapes.polygon_2d([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]), 2)
    features = polygon_l.feature_edges()
    angles = dict(zip(features.vertices.tolist(), features.fluid_angle_degrees.tolist()))
    report("6 feature", "2-D L polygon: corners at 270 / at 90 degrees",
           f"{sum(abs(angle - 270.0) < 1e-9 for angle in angles.values())} / "
           f"{sum(abs(angle - 90.0) < 1e-9 for angle in angles.values())}", "1 / 5")
    assert len(angles) == 6 and abs(angles[3] - 270.0) < 1e-9
    assert all(abs(angles[vertex_id] - 90.0) < 1e-9 for vertex_id in (0, 1, 2, 4, 5))


def test_nearest(generator) -> None:
    cube = surface_of(mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 3)
    points = np.array([[0.3, 0.6, 1.2],          # above the face z = 1
                       [1.1, 1.2, 0.4],          # outside the edge x = 1, y = 1
                       [1.1, 1.2, 1.3],          # outside the corner (1, 1, 1)
                       [-0.2, 0.5, -0.1],        # outside the edge x = 0, z = 0
                       [0.4, 0.7, 0.9]])         # in the fluid under the face z = 1
    result = cube.nearest(points)
    expected_points = np.array([[0.3, 0.6, 1.0], [1.0, 1.0, 0.4], [1.0, 1.0, 1.0], [0.0, 0.5, 0.0], [0.4, 0.7, 1.0]])
    assert result.feature.tolist() == [0, 1, 2, 1, 0], result.feature
    assert np.abs(result.points - expected_points).max() <= 1e-15
    assert result.feature_id[0] == -1 and result.feature_id[4] == -1
    edge_corners = cube.vertices[cube.edges[result.feature_id[1]]]
    assert np.all(edge_corners[:, :2] == 1.0) and sorted(edge_corners[:, 2]) == [0.0, 1.0]
    assert np.all(cube.vertices[result.feature_id[2]] == 1.0)
    edge_corners = cube.vertices[cube.edges[result.feature_id[3]]]
    assert np.all(edge_corners[:, [0, 2]] == 0.0)
    root_half, root_third = math.sqrt(0.5), math.sqrt(1.0 / 3.0)
    expected_normals = np.array([[0, 0, 1], [root_half, root_half, 0], [root_third, root_third, root_third],
                                 [-root_half, 0, -root_half], [0, 0, 1]])
    error = np.abs(result.normal - expected_normals).max()
    report("7 nearest", "cube: face / edge / corner features, closest points, pseudonormals: max error", error, 1e-14)
    assert error <= 1e-14
    assert np.abs(result.distance - np.linalg.norm(points - expected_points, axis=1)).max() <= 1e-15
    assert np.all(cube.element_body[result.element] == 0) and np.all(result.element >= 0)

    # the sign from an edge's pseudonormal: just outside a convex edge negative, the fluid side positive
    probes = np.array([[1.01, 1.01, 0.5], [0.99, 0.99, 0.5], [1.0, 1.0, 0.5], [0.5, 0.5, 1.0]])
    sigma = cube.signed_distance(probes)
    report("7 nearest", "cube: sigma just outside / just inside the edge x = y = 1",
           f"{sigma[0]:+.4f} / {sigma[1]:+.4f}", "- / +")
    assert abs(sigma[0] + 0.01 * math.sqrt(2.0)) <= 1e-15 and abs(sigma[1] - 0.01) <= 1e-15
    assert sigma[2] == 0.0 and sigma[3] == 0.0                # points on the surface
    assert cube.nearest(probes).feature.tolist()[:3] == [1, 0, 1]

    # a reflex edge: its wedge is in the fluid, so the edge is the closest feature of fluid points
    prism_l = surface_of(l_prism(), 3)
    probes = np.array([[0.9, 0.9, 0.5], [0.95, 0.8, 0.3], [1.1, 1.2, 0.5], [1.3, 1.05, 0.5]])
    result = prism_l.nearest(probes)
    sigma = prism_l.signed_distance(probes)
    report("7 nearest", "L prism: sigma in the fluid at the reflex edge / in the notch",
           f"{sigma[0]:+.4f} / {sigma[2]:+.4f}", "+ / -")
    assert result.feature.tolist() == [1, 1, 0, 0]
    assert np.abs(result.points[:2, :2] - 1.0).max() == 0.0
    assert np.abs(result.points[:2, 2] - probes[:2, 2]).max() < 1e-15
    assert abs(sigma[0] - 0.1 * math.sqrt(2.0)) <= 1e-15 and abs(sigma[1] - math.hypot(0.05, 0.2)) <= 1e-15
    assert abs(sigma[2] + 0.1) <= 1e-15 and abs(sigma[3] + 0.05) <= 1e-15
    assert np.abs(result.normal[0] - np.array([root_half, root_half, 0.0])).max() <= 1e-15

    # 2-D: a corner is a vertex feature with the sum of the two sides' normals
    square = surface_of(mesh_shapes.rotated_square_2d(1.0, 0.0), 2)
    result = square.nearest(np.array([[0.7, 0.8, 0.0], [0.1, 0.9, 0.0], [0.1, 0.2, 0.0]]))
    assert result.feature.tolist() == [2, 0, 0] and result.feature_id.tolist()[1:] == [-1, -1]
    assert np.all(square.vertices[result.feature_id[0]] == [0.5, 0.5, 0.0])
    assert np.abs(result.normal - np.array([[root_half, root_half, 0], [0, 1, 0], [0, 1, 0]])).max() <= 1e-15
    assert np.abs(square.signed_distance(np.array([[0.7, 0.8, 0.0], [0.1, 0.9, 0.0], [0.1, 0.2, 0.0]]))
                  - np.array([-math.hypot(0.2, 0.3), -0.4, 0.3])).max() <= 1e-15

    # the search against the brute force over every element (a mesh with long thin triangles and small ones, so
    # that the search cuts elements): the same distance and the same element, bit for bit
    cylinder = surface_of(mesh_shapes.annular_cylinder_3d(0.5, 1.0, 0.0, 0.5, 0.05), 3)
    summary = cylinder.search_summary()
    assert summary["search_elements"] > len(cylinder.elements)
    edge_middles = 0.5 * (cylinder.vertices[cylinder.edges[::60, 0]] + cylinder.vertices[cylinder.edges[::60, 1]])
    points = np.concatenate([generator.uniform((-1.3, -1.3, -0.3), (1.3, 1.3, 0.8), (1500, 3)),
                             cylinder.vertices[::40], cylinder.element_centroids[::40], edge_middles,
                             [[0.0, 0.0, 0.25], [0.0, 0.0, 5.0], [40.0, -30.0, 20.0]]])
    result = cylinder.nearest(points)
    corners = cylinder.vertices[cylinder.elements]
    brute_squared = np.full(len(points), np.inf)
    brute_element = np.full(len(points), -1, dtype=np.int64)
    for element_index in range(len(cylinder.elements)):
        corner_a, corner_b, corner_c = (np.broadcast_to(corners[element_index, local], points.shape)
                                        for local in range(3))
        normal = np.broadcast_to(cylinder.element_normals[element_index], points.shape)
        closest = surface_module._closest_point_on_triangles(points, corner_a, corner_b, corner_c, normal)[0]
        squared = np.einsum("ij,ij->i", points - closest, points - closest)
        closer = squared < brute_squared
        brute_squared[closer], brute_element[closer] = squared[closer], element_index
    error = np.abs(result.distance - np.sqrt(brute_squared)).max()
    same_element = int((result.element == brute_element).sum())
    report("7 nearest", f"annular cylinder ({len(cylinder.elements)} triangles, {summary['search_elements']} search "
           f"elements), {len(points)} points:", "", "")
    report("7 nearest", "  max |distance - brute force|; rows with the brute force's element", f"{error:.1e}; "
           f"{same_element}", f"0; {len(points)}")
    assert error == 0.0 and same_element == len(points)
    lower_bound, upper_bound = cylinder.distance_bound(points)
    assert np.all(lower_bound <= result.distance) and np.all(result.distance <= upper_bound)
    report("7 nearest", "  distance_bound: largest upper - lower (r_max of the search)",
           float((upper_bound - lower_bound).max()), summary["radius_maximum"])
    assert (upper_bound - lower_bound).max() <= summary["radius_maximum"] * (1.0 + 1e-12)
    on_surface = cylinder.signed_distance(cylinder.element_centroids)
    assert np.abs(on_surface).max() <= 1e-15


def test_junctions(generator) -> None:
    square_shape = mesh_shapes.rotated_square_2d(1.0, 30.0)
    bodies = np.array([1 if group == "lid" else 0 for group in square_shape[2]])
    square = surface_of(square_shape, 2, bodies)
    lid_corners = square_shape[1][square_shape[2].index("lid")]
    # just outside every corner along its bisector (the corner is the closest feature), then the middle of every side
    centre = square.vertices.mean(axis=0)
    probes = np.concatenate([square.vertices + 0.2 * (square.vertices - centre),
                             0.5 * (square.vertices + np.roll(square.vertices, -1, axis=0))])
    result = square.nearest(probes)
    junctions = square.junction_bodies(result)
    report("8 junction", "rotated square, lid = body 1: junction rows (the corner probes of the lid)",
           str(sorted(junctions)), str(sorted(lid_corners.tolist())))
    assert sorted(junctions) == sorted(lid_corners.tolist()) and set(junctions.values()) == {(0, 1)}
    assert result.feature.tolist() == [2, 2, 2, 2, 0, 0, 0, 0]
    assert square.feature_edges().bodies.sum() == 2            # two corners with one side of body 1

    box_shape = mesh_shapes.box_3d((0, 0, 0), (1, 1, 1), groups={"y+": "lid"})
    bodies = np.array([1 if group == "lid" else 0 for group in box_shape[2]])
    box = surface_of(box_shape, 3, bodies)
    assert bodies.sum() == 2
    points = generator.uniform(-0.3, 1.3, (20000, 3))
    result = box.nearest(points)
    junctions = box.junction_bodies(result)
    # the closest point lies on the rim of the lid: on y = 1 and on x = 0, x = 1, z = 0 or z = 1
    closest = result.points
    on_rim = (closest[:, 1] == 1.0) & ((closest[:, 0] == 0.0) | (closest[:, 0] == 1.0) | (closest[:, 2] == 0.0)
                                       | (closest[:, 2] == 1.0)) & (result.feature > 0)
    report("8 junction", "box, lid (y+) = body 1: junction rows / rows nearest to the lid's rim",
           f"{len(junctions)} / {int(on_rim.sum())}", "equal, > 0")
    assert sorted(junctions) == np.flatnonzero(on_rim).tolist() and len(junctions) > 500
    assert set(junctions.values()) == {(0, 1)} and list(junctions) == sorted(junctions)
    lid_edges = [bodies_pair.tolist() for bodies_pair in box.feature_edges().bodies if bodies_pair.sum() == 1]
    assert len(lid_edges) == 4
    # the lid's diagonal has two triangles of body 1: no junction; three bodies at a corner
    assert box.junction_bodies(box.nearest(np.array([[0.5, 1.2, 0.5], [0.5, 0.5, 0.5]]))) == {}
    three = surface_of(mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 3,
                       np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 2, 2]))            # y+ body 1, z+ body 2
    junctions = three.junction_bodies(three.nearest(np.array([[1.2, 1.2, 1.2], [0.5, 1.2, 1.2], [1.2, 0.5, 0.5]])))
    assert junctions == {0: (0, 1, 2), 1: (1, 2)}, junctions


def cube_band_points(generator, count: int, band: float) -> np.ndarray:
    blocks, total = [], 0
    while total < count:
        candidate = generator.uniform(-band, 1.0 + band, (count, 3))
        candidate = candidate[np.abs(box_signed_distance(candidate, (0, 0, 0), (1, 1, 1))) < band]
        blocks.append(candidate)
        total += len(candidate)
    return np.concatenate(blocks)[:count]


def test_timing(generator, quick: bool) -> dict:
    scale = 10 if quick else 1
    timings = {}

    def measure(name: str, surface, points: np.ndarray, reference: np.ndarray, bound: float) -> None:
        start = time.perf_counter()
        summary = surface.search_summary()
        build = time.perf_counter() - start
        runs = []
        for run_index in range(2):                           # the machine is shared: the better of two runs
            start = time.perf_counter()
            sigma = surface.signed_distance(points)
            runs.append(time.perf_counter() - start)
        elapsed = min(runs)
        error = np.abs(sigma - reference).max()
        assert error <= bound, (name, error, bound)
        timings[name] = elapsed
        report("9 timing", f"{name}: sigma of {len(points):.0e} points, seconds (best of 2)", f"{elapsed:.2f}",
               f"{elapsed / len(points) * 1e6:.2f} us/point")
        report("9 timing", "  the other run; search build seconds; search elements; max |sigma - exact|",
               f"{max(runs):.2f}; {build:.3f}; {summary['search_elements']}", f"{error:.1e}")

    cube = surface_of(mesh_shapes.box_3d((0, 0, 0), (1, 1, 1)), 3)
    points = cube_band_points(generator, 1000000 // scale, 0.1)
    measure("(a) cube 12 triangles, within 0.1", cube, points, box_signed_distance(points, (0, 0, 0), (1, 1, 1)),
            EXACT_TOLERANCE)

    major_radius, minor_radius, segment_length = 0.4, 0.1, 0.00628
    torus = surface_of(mesh_shapes.torus_3d(major_radius, minor_radius, segment_length), 3)
    count = 1000000 // scale
    major_angle = generator.uniform(0.0, 2.0 * math.pi, count)
    minor_angle = generator.uniform(0.0, 2.0 * math.pi, count)
    tube = minor_radius + generator.uniform(-0.05, 0.05, count)
    ring = major_radius + tube * np.cos(minor_angle)
    points = np.stack([ring * np.cos(major_angle), ring * np.sin(major_angle), tube * np.sin(minor_angle)], axis=1)
    measure(f"(b) torus {len(torus.elements)} triangles, within 0.05", torus, points,
            torus_signed_distance(points, major_radius, minor_radius), 1.5 * segment_length ** 2 / (8.0 * minor_radius))

    segment_length = 2.0 * math.pi / 5000.0
    circle = surface_of(mesh_shapes.circle_2d(1.0, segment_length), 2)
    assert len(circle.elements) == 5000
    count = 200000 // scale
    points = planar_points(generator, -1.2, 1.2, count)
    reference = 1.0 - np.hypot(points[:, 0], points[:, 1])
    measure("(c) circle 5000 segments, in [-1.2, 1.2]^2", circle, points, reference,
            1.01 * segment_length ** 2 / 8.0)
    band = np.zeros((count, 3))
    angle = generator.uniform(0.0, 2.0 * math.pi, count)
    distance_to_centre = 1.0 + generator.uniform(-0.05, 0.05, count)
    band[:, 0], band[:, 1] = distance_to_centre * np.cos(angle), distance_to_centre * np.sin(angle)
    measure("(c') circle 5000 segments, within 0.05", circle, band, 1.0 - distance_to_centre,
            1.01 * segment_length ** 2 / 8.0)
    return timings


def write_binary_stl(path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """A binary STL: 80 bytes of header, the triangle count, per triangle the normal, three corners (float32) and
    two attribute bytes."""
    corners = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    with open(path, "wb") as handle:
        handle.write(b"binary stl of the mesh surface tests".ljust(80, b" "))
        handle.write(struct.pack("<I", len(corners)))
        for normal, triangle in zip(normals, corners):
            handle.write(struct.pack("<12fH", *normal, *triangle.reshape(-1), 0))


def write_ascii_stl(path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    corners = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles)]
    lines = ["solid test"]
    for triangle in corners:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        lines.append(f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}")
        lines.append("    outer loop")
        lines += [f"      vertex {corner[0]!r} {corner[1]!r} {corner[2]!r}" for corner in triangle.tolist()]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid test")
    pathlib.Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def expect_error(error_type, function) -> None:
    try:
        function()
    except error_type:
        return
    raise AssertionError(f"{error_type.__name__} expected")


def test_files(generator, directory: pathlib.Path) -> None:
    load = surface_module.load_mesh

    # 3-D, groups to bodies
    box_shape = mesh_shapes.box_3d((0, 0, 0), (1, 2, 3), rotation_matrix(20.0, (0.0, 0.0, 1.0)),
                                   groups={"y+": "lid", "x-": "inlet"})
    mesh_shapes.write_obj(directory / "box.obj", *box_shape, dimension=3)
    box = load([{"file": "box.obj", "groups": {"lid": 1, "inlet": 4, "nothing": 9}, "body": 2}], 3, directory)
    expected_bodies = [{"lid": 1, "inlet": 4}.get(group, 2) for group in box_shape[2]]
    assert np.array_equal(box.vertices, box_shape[0]) and np.array_equal(box.elements, box_shape[1])
    assert box.element_body.tolist() == expected_bodies
    source = box.sources[0]
    assert source["name"] == "box.obj" and source["elements"] == 12 and source["flipped"] is False
    assert source["groups"] == {"wall": 8, "lid": 2, "inlet": 2} and source["groups_not_found"] == ["nothing"]
    state = box.check()
    assert state["closed"] and state["orientation_consistent"] and abs(state["volume"] - 6.0) < 1e-13
    report("10 files", "OBJ round trip, 3-D box with groups: vertices and elements identical, bodies",
           str(sorted(set(expected_bodies))), "[1, 2, 4]")

    # 2-D, groups to bodies
    square_shape = mesh_shapes.rotated_square_2d(1.0, 30.0, (0.3, 0.1))
    mesh_shapes.write_obj(directory / "square.obj", *square_shape, dimension=2)
    square = load([{"file": "square.obj", "groups": {"lid": 1}}], 2, directory)
    assert np.array_equal(square.vertices, square_shape[0]) and np.array_equal(square.elements, square_shape[1])
    assert square.element_body.tolist() == [0, 0, 1, 0] and square.sources[0]["groups"] == {"wall": 3, "lid": 1}
    state = square.check()
    assert state["closed"] and state["orientation_consistent"] and abs(state["volume"] - 1.0) < 1e-14
    report("10 files", "OBJ round trip, 2-D square with its lid: bodies", str(square.element_body.tolist()),
           "[0, 0, 1, 0]")

    # fluid: outside. The file has the normals away from the centre, the solid sphere's own outward normals
    sphere_shape = mesh_shapes.sphere_3d(0.5, 0.1)
    mesh_shapes.write_obj(directory / "sphere.obj", *sphere_shape, dimension=3)
    inside = load([{"file": "sphere.obj"}], 3, directory)
    outside = load([{"file": "sphere.obj", "fluid": "outside", "body": 3}], 3, directory)
    assert outside.sources[0]["flipped"] is True and np.all(outside.element_body == 3)
    state = outside.check()
    report("10 files", "sphere loaded with fluid: outside: volume, the volume with fluid: inside",
           f"{state['volume']:+.5f}", f"{inside.check()['volume']:+.5f}")
    assert state["closed"] and state["orientation_consistent"] and state["volume"] < 0.0
    assert abs(state["volume"] + inside.check()["volume"]) < 1e-15
    direction = generator.normal(size=(2000, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    far, near = direction * 0.8, direction * 0.3
    assert np.all(outside.signed_distance(far) > 0.25) and np.all(outside.signed_distance(near) < -0.15)
    assert np.abs(outside.signed_distance(far) + inside.signed_distance(far)).max() <= 1e-15

    # STL: the corners arrive three per triangle and are welded
    cube_shape = mesh_shapes.box_3d((0, 0, 0), (1, 1, 1), groups={"y+": "lid"})
    write_binary_stl(directory / "cube_binary.stl", cube_shape[0], cube_shape[1])
    write_ascii_stl(directory / "cube_ascii.stl", cube_shape[0], cube_shape[1])
    for name in ("cube_binary", "cube_ascii"):
        cube = load([{"file": name + ".stl", "groups": {name: 5}}], 3, directory)
        state = cube.check()
        assert state["vertices"] == 8 and state["elements"] == 12 and state["closed"], (name, state)
        assert state["orientation_consistent"] and state["volume"] == 1.0 and state["degenerate"] == 0
        assert cube.sources[0]["groups"] == {name: 12} and cube.sources[0]["format"] == "stl"
        assert np.all(cube.element_body == 5)
        assert np.array_equal(cube.vertices[cube.elements], cube_shape[0][cube_shape[1]])
    write_binary_stl(directory / "sphere.stl", sphere_shape[0], sphere_shape[1])
    sphere = load([{"file": "sphere.stl"}], 3, directory)
    state = sphere.check()
    report("10 files", "binary STL round trip (sphere): triangles, welded vertices, closed",
           f"{state['elements']}, {state['vertices']}, {state['closed']}",
           f"{len(sphere_shape[1])}, {len(sphere_shape[0])}, True")
    assert state["elements"] == len(sphere_shape[1]) and state["vertices"] == len(sphere_shape[0])
    assert state["closed"] and state["orientation_consistent"]
    assert abs(state["volume"] / inside.check()["volume"] - 1.0) < 1e-6          # float32 coordinates
    expect_error(ValueError, lambda: load([{"file": "sphere.stl"}], 2, directory))

    # two files: the box without its lid and the lid alone, each with its own vertices, welded into a closed box
    is_lid = np.array([group == "lid" for group in cube_shape[2]])
    for name, rows in (("open_box.obj", ~is_lid), ("lid.obj", is_lid)):
        used, compact = np.unique(cube_shape[1][rows], return_inverse=True)
        mesh_shapes.write_obj(directory / name, cube_shape[0][used], compact.reshape(-1, 3),
                              [group for group, keep in zip(cube_shape[2], rows) if keep], dimension=3)
    joined = load([{"file": "open_box.obj"}, {"file": "lid.obj", "body": 1}], 3, directory)
    state = joined.check()
    report("10 files", "two OBJ files (open box, lid) welded: vertices, closed, bodies",
           f"{state['vertices']}, {state['closed']}", "8, True")
    assert state["vertices"] == 8 and state["closed"] and state["orientation_consistent"] and state["volume"] == 1.0
    assert joined.element_body.tolist() == [0] * 10 + [1] * 2 and len(joined.sources) == 2
    assert load([{"file": "open_box.obj"}], 3, directory).check()["open_edges"] == 4
    points = generator.uniform(-0.3, 1.3, (2000, 3))
    result = joined.nearest(points)
    assert np.abs(joined.signed_distance(points) - box_signed_distance(points, (0, 0, 0), (1, 1, 1))).max() <= 1e-12
    assert len(joined.junction_bodies(result)) > 0

    # the OBJ syntax: a quad and a pentagon fanned, a/b/c references, negative indices, `o`, a continued line, a
    # face with a repeated vertex (left out, counted)
    (directory / "syntax.obj").write_text(
        "# a unit cube written the hard way\n"
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nvt 0 0\nvn 0 0 1\n"
        "o bottom\nf 1 4 3 2\n"
        "g top\nf 5/1/1 6/1/1 7/1/1 8/1/1\n"
        "g sides\nf 1//1 2//1 6//1 5//1\nf -7 -6 -2 -3\nf 3 4 \\\n 8 7\nf 4 1 5 8\n"
        "f 1 1 2\n", encoding="utf-8")
    cube = load([{"file": "syntax.obj", "groups": {"top": 1}}], 3, directory)
    state = cube.check()
    report("10 files", "OBJ syntax (polygons, a/b/c, negative indices, o, a repeated vertex): degenerate",
           state["degenerate"], 1)
    assert state["elements"] == 12 and state["closed"] and state["orientation_consistent"] and state["volume"] == 1.0
    assert state["degenerate"] == 1 and cube.degenerate_dropped == 1 and cube.sources[0]["degenerate"] == 1
    assert cube.sources[0]["groups"] == {"bottom": 2, "top": 2, "sides": 9} and cube.element_body.sum() == 2

    # a 2-D polyline with several vertices per `l` line, written clockwise around a solid square
    (directory / "island.obj").write_text("v 0 0\nv 0 1 0\nv 1 1 0\nv 1 0 0\ng island\nl 1 2 3\nl 3 4 1\n",
                                          encoding="utf-8")
    island = load([{"file": "island.obj"}], 2, directory)
    state = island.check()
    assert state["elements"] == 4 and state["closed"] and state["orientation_consistent"] and state["volume"] == -1.0
    assert island.signed_distance(np.array([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0]])).tolist() == [-0.5, 0.5]
    # the same square as a body in a fluid box: an annulus-like region of two components
    mesh_shapes.write_obj(directory / "outer.obj", *mesh_shapes.rotated_square_2d(4.0, 0.0, (0.5, 0.5)), dimension=2)
    region = load([{"file": "outer.obj"}, {"file": "island.obj", "body": 1}], 2, directory)
    state = region.check()
    assert state["components"] == 2 and state["closed"] and abs(state["volume"] - 15.0) < 1e-13

    # the errors
    expect_error(ValueError, lambda: load([{"file": "box.obj", "colour": "red"}], 3, directory))
    expect_error(ValueError, lambda: load([{"file": "box.obj", "fluid": "above"}], 3, directory))
    expect_error(ValueError, lambda: load([{"file": "box.obj"}], 2, directory))          # no `l` polylines
    expect_error(ValueError, lambda: load([{"file": "square.obj"}], 3, directory))       # no faces
    expect_error(FileNotFoundError, lambda: load([{"file": "missing.obj"}], 3, directory))
    (directory / "lifted.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 1e-9\nl 1 2 3 1\n", encoding="utf-8")
    expect_error(ValueError, lambda: load([{"file": "lifted.obj"}], 2, directory))
    (directory / "notes.txt").write_text("not a mesh\n", encoding="utf-8")
    expect_error(ValueError, lambda: load([{"file": "notes.txt"}], 3, directory))
    report("10 files", "errors: unknown key, bad fluid, wrong dimension, missing file, z != 0, format", 7, 7)


def main() -> None:
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="a tenth of the points of the timings")
    parser.add_argument("--workers", type=int, default=-1, help="the threads of a query (-1: the default)")
    arguments = parser.parse_args()
    WORKERS = arguments.workers
    generator = np.random.default_rng(20261129)
    print(f"{'test':<10s} {'quantity':<78s} {'measured':>18s}  {'limit':<16s}".rstrip())
    print("-" * 125)
    test_shapes()
    test_box(generator)
    test_sphere(generator)
    test_torus(generator)
    test_planar(generator)
    test_check()
    test_features(generator)
    test_nearest(generator)
    test_junctions(generator)
    timings = test_timing(generator, arguments.quick)
    with tempfile.TemporaryDirectory(prefix="wall_mesh_surface_") as directory:
        test_files(generator, pathlib.Path(directory))
    print("-" * 125)
    threads = surface_module.MeshSurface(3, np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64),
                                         workers=WORKERS)._worker_count()
    print(f"ALL PASS ({threads} threads; timings " + ", ".join(f"{seconds:.2f} s" for seconds in timings.values())
          + ("; --quick: a tenth of the points" if arguments.quick else "") + ")")


if __name__ == "__main__":
    main()
