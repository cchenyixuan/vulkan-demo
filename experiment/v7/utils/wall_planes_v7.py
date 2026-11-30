"""
wall_planes_v7.py - general geometry phase 2, rounds 8 and 9 (claude/general_geometry_phase2_report.md 第八轮, 第九轮):
the unified crossing of a mesh case (geometry.mesh.crossing unified, the default since round 9). Every wall particle
carries what the wall looks like around it, known when the walls are made: one or two planes and a bound of the
curvature. Every fluid-wall pair then runs one piece of code without a branch (shaders/wall_boundary.glsl, the
WALL_CROSSING_MESH_PLANES section; pair_crossing below is the same formula in float64): the two planes' crossings, the
first one taken (the last one at an edge that pokes into the fluid), and on a curved wall a correction from the fluid
particle's sigma_i that cannot exceed what the local curvature explains.

A plane k of the wall j at r_j: a unit normal n_k (into the fluid) and c_k, the signed distance of r_j to the plane;
the signed distance of any x is c_k + n_k . (x - r_j). x_j is the wall's nearest point of the mesh.
    the normal of a face at a point of it (round 9, SMOOTH_NORMALS): the element's corner normals interpolated at the
             point (barycentric; 2-D: along the segment) and normalized. The corner normal of an element at a vertex =
             the mean of the normals of the elements there within the feature angle of it (corner_normals). A polyline
             of a circle or a triangulated sphere thus gives the radial direction to second order in the element's
             size, where the element's own normal is off by half its turning angle; a flat face gives its normal.
    plane 1  x_j not on a feature edge: the plane through x_j with the face's normal there, c_1 = n_1 . (r_j - x_j).
             x_j on a feature edge (the round corner's arc): the face of larger curvature of the two that meet there
             (equal: the first), its normal at x_j.
             x_j a vertex of three or more faces (round 9): the plane through the vertex perpendicular to x_j - r_j
             (n_1 = (x_j - r_j) / d_j, c_1 = -d_j, kappa = 0, not "on an edge"), so that 2 c_1 n_1 is the mirror
             displacement exactly.
    plane 2  nearer than h to a feature edge: the face on the other side of the nearest feature edge (x_j on a face),
             or the other face meeting at the edge (x_j on the edge), its normal at x_e, the nearest point of that
             edge; c_2 = n_2 . (r_j - x_e). At a vertex of three or more faces: the face nearest to r_j. No second
             plane: c_2 = +h. A plane with c_k >= 0 never acts (the pair formula needs c_k < 0).
    reflex   (round 9, identity bit 4) plane 2's feature edge pokes into the fluid (fluid angle > 180 degrees): the
             solid there is the intersection of the two half-spaces, so the segment enters it at the LAST of the two
             crossings (a plane the fluid particle is already behind counts 0); elsewhere the fluid is the
             intersection and the FIRST crossing counts.
    kappa_j  the largest |normal curvature| of plane 1's face at the nearest point (2-D: the curvature), 0 on a flat
             face. From the mesh itself (element_curvature: the change of the corner normals along an element's
             sides), NOT from the texture's second differences (those are polluted by sigma's kink within three texels
             of a feature edge and would give a flat face next to an edge a curvature).
    three or more faces within h (next to a feature vertex): two planes are kept; `several` marks those walls.
The record keeps its 32 B. The 12 bytes of the mirror displacement hold the two planes (pack_planes): word 0 = n_1,
word 1 = n_2 (octahedral, 16 + 16 bits), word 2 = c_1 | c_2 << 16 (16-bit unsigned over [-h, h]). The identity's
plane-id bits: 0-3 the layer k (as before), 4 reflex, 5-15 kappa_j h (11 bits over [0, 2]), 16 "the nearest point is
on a feature edge", 17 "the mirror point fell back to the nearest point". The mirror displacement r_j - r_j' is
rebuilt from the planes (mirror_from_planes): 2 c_1 n_1 on a face, twice the offset from the nearest point of the two
planes' line on an edge; half of it with the fallback. With smooth normals it follows them: on a curved wall it is
the mirror in the smoothed surface (nearer to the analytic one than the mesh's facet gives), not in the facet.

No Vulkan import.
"""

from __future__ import annotations

import math

import numpy as np

CURVATURE_BITS = 11
CURVATURE_SHIFT = 5
CURVATURE_RANGE = 2.0                 # kappa h is stored over [0, CURVATURE_RANGE]
REFLEX_BIT = 1 << 4                   # plane 2's feature edge pokes into the fluid: the last crossing counts
EDGE_BIT = 1 << 16                    # the nearest point is on a feature edge
FALLBACK_BIT = 1 << 17                # the mirror point is the nearest point (wall_store's fallback)
CORRECTION_LIMIT = 0.75               # beta: |epsilon| <= beta kappa t^2 (the curvature explains kappa t^2 / 2)
MIRROR_TOLERANCE = 1.0e-3             # dx: the rebuilt mirror displacement against the stored one
SMOOTH_NORMALS = True                 # round 9: a face's normal from its interpolated corner normals


# ------------------------------------------------------------------------------------------------ the mesh's normals
def corner_normals(surface, feature_angle_degrees: float) -> np.ndarray:
    """(E, d, 3) the corner normals of every element (d = 3 corners of a triangle, 2 ends of a segment), out of the
    fluid as the elements' own: at its vertex v the normalized sum of the normals of the elements at v within the
    feature angle of this element's (3-D: weighted by their angle at v)."""
    from experiment.v7.utils.wall_mesh_surface_v7 import _incidence

    def build():
        dimension = surface.dimension
        elements = surface.elements
        normals = surface.element_normals
        vertex_count = len(surface.vertices)
        if len(elements) == 0:
            return np.zeros((0, dimension, 3))
        start, order = _incidence(elements.reshape(-1), vertex_count)
        record_element = order // dimension
        record_local = order % dimension
        record_vertex = elements.reshape(-1)[order]
        counts = np.diff(start)
        if dimension == 3:
            corners = surface.vertices[elements]
            angle = np.empty((len(elements), 3))
            for local in range(3):
                first = corners[:, (local + 1) % 3] - corners[:, local]
                second = corners[:, (local + 2) % 3] - corners[:, local]
                angle[:, local] = np.arctan2(np.linalg.norm(np.cross(first, second), axis=1),
                                             (first * second).sum(axis=1))
            record_weight = angle[record_element, record_local]
        else:
            record_weight = np.ones(len(order))
        # every (record, partner record) of one vertex
        per_record = counts[record_vertex]
        first = np.repeat(np.arange(len(order)), per_record)
        offset = np.arange(first.size) - np.repeat(np.cumsum(per_record) - per_record, per_record)
        second = start[record_vertex[first]] + offset
        cosine = (normals[record_element[first]] * normals[record_element[second]]).sum(axis=1)
        within = cosine > math.cos(math.radians(float(feature_angle_degrees)))
        weighted = (record_weight[second] * within)[:, None] * normals[record_element[second]]
        total = np.zeros((len(order), 3))
        for axis in range(3):
            total[:, axis] = np.bincount(first, weights=weighted[:, axis], minlength=len(order))
        length = np.linalg.norm(total, axis=1)
        corner_normal = np.zeros((len(elements), dimension, 3))
        corner_normal[record_element, record_local] = total / np.maximum(length, 1e-300)[:, None]
        return corner_normal
    return surface._cached(("corner_normals", float(feature_angle_degrees)), build)


def element_curvature(surface, feature_angle_degrees: float) -> np.ndarray:
    """(E,) the largest |normal curvature| of every element: max over its sides of |N_a - N_b| / |v_a - v_b|, N the
    element's corner normals. A flat patch gives 0, a regular polygon / an icosphere of radius R gives 1 / R, a
    cylinder's strip 1 / R."""
    def build():
        dimension = surface.dimension
        if len(surface.elements) == 0:
            return np.zeros(0)
        corner_normal = corner_normals(surface, feature_angle_degrees)
        positions = surface.vertices[surface.elements]
        curvature = np.zeros(len(surface.elements))
        for a in range(dimension):
            for b in range(a + 1, dimension):
                side = np.linalg.norm(positions[:, a] - positions[:, b], axis=1)
                change = np.linalg.norm(corner_normal[:, a] - corner_normal[:, b], axis=1)
                curvature = np.maximum(curvature, change / np.maximum(side, 1e-300))
        return curvature
    return surface._cached(("element_curvature", float(feature_angle_degrees)), build)


def _patch_vertices(surface, feature_angle_degrees: float) -> np.ndarray:
    """The vertices where three or more faces meet (3-D): those on three or more feature edges."""
    def build():
        if surface.dimension != 3:
            return np.zeros(0, dtype=np.int64)
        features = surface.feature_edges(feature_angle_degrees)
        if len(features.feature_ids) == 0:
            return np.zeros(0, dtype=np.int64)
        on = np.bincount(features.edges.reshape(-1), minlength=len(surface.vertices))
        return np.flatnonzero(on >= 3)
    return surface._cached(("patch_vertices", float(feature_angle_degrees)), build)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-300)


def _element_weights(surface, elements: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, d) the weights of the elements' corners at points of them (barycentric; a segment: along it), clipped to
    the element and summing to one."""
    corners = surface.vertices[surface.elements[elements]]
    if surface.dimension == 2:
        along = corners[:, 1] - corners[:, 0]
        place = ((points - corners[:, 0]) * along).sum(axis=1) / np.maximum((along * along).sum(axis=1), 1e-300)
        place = np.clip(place, 0.0, 1.0)
        return np.column_stack([1.0 - place, place])
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    offset = points - corners[:, 0]
    d00, d01, d11 = (first * first).sum(axis=1), (first * second).sum(axis=1), (second * second).sum(axis=1)
    d20, d21 = (offset * first).sum(axis=1), (offset * second).sum(axis=1)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-300)
    weight_b = (d11 * d20 - d01 * d21) / denominator
    weight_c = (d00 * d21 - d01 * d20) / denominator
    weights = np.clip(np.column_stack([1.0 - weight_b - weight_c, weight_b, weight_c]), 0.0, None)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)


def _face_normal(surface, corner_normal: np.ndarray, elements: np.ndarray, points: np.ndarray, smooth: bool) -> np.ndarray:
    """(N, 3) the unit normal into the fluid of the faces the elements belong to, at points of the elements: the
    interpolated corner normals (smooth), or the elements' own."""
    if not smooth:
        return -surface.element_normals[elements]
    weights = _element_weights(surface, elements, points)
    return -_unit((weights[:, :, None] * corner_normal[elements]).sum(axis=1))


# ------------------------------------------------------------------------------------------------ the planes
def wall_planes(surface, positions: np.ndarray, support: float, feature_angle_degrees: float,
                smooth: bool | None = None, vertex_face: str = "deepest") -> dict:
    """The planes of every wall position (the module comment): normal_1, normal_2 (N, 3), offset_1, offset_2 (N,),
    curvature (N,), on_edge (N,) bool (the nearest point is on a feature edge), reflex (N,) bool (plane 2's edge pokes
    into the fluid), several (N,) bool (three or more faces within h: only two planes are kept), vertex (N,) bool (the
    nearest point is a vertex of three or more faces), nearest (N, 3) the nearest point of the mesh. smooth: the
    faces' normals from the interpolated corner normals (None: SMOOTH_NORMALS); False gives round 8's planes (the
    elements' own normals, the two nearest faces at a vertex of three). vertex_face: plane 2 of a wall nearest to a
    vertex of three faces, the "deepest" of them (the face r_j is deepest behind: the one a fluid particle's line to the
    wall crosses first, as a rule; the default since phase 2 round 10) or the "nearest" (round 9's, kept for the host
    comparison)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_mesh_surface_v7 import FEATURE_EDGE, FEATURE_VERTEX, _ElementSearch
    smooth = SMOOTH_NORMALS if smooth is None else bool(smooth)
    positions = np.asarray(positions, dtype=np.float64)
    dimension = surface.dimension
    if dimension == 2:
        positions = positions.copy()
        positions[:, 2] = 0.0
    count = positions.shape[0]
    h = float(support)
    near = surface.nearest(positions)
    corner_normal = corner_normals(surface, feature_angle_degrees)
    curvature_of = element_curvature(surface, feature_angle_degrees)
    features = surface.feature_edges(feature_angle_degrees)
    feature_count = len(features.feature_ids)
    to_wall = positions - near.points                               # r_j - x_j
    distance = np.maximum(near.distance, 1e-300)
    if smooth:
        normal_1 = _face_normal(surface, corner_normal, near.element, near.points, True)
    else:
        normal_1 = -to_wall / distance[:, None]
        degenerate = near.distance < 1e-12 * max(h, 1e-300)
        normal_1[degenerate] = -surface.element_normals[near.element[degenerate]]
    offset_1 = (normal_1 * to_wall).sum(axis=1)
    normal_2 = normal_1.copy()
    offset_2 = np.full(count, h)
    curvature = curvature_of[near.element].copy()
    on_edge = np.zeros(count, dtype=bool)
    reflex = np.zeros(count, dtype=bool)
    several = np.zeros(count, dtype=bool)
    vertex = np.zeros(count, dtype=bool)

    def result() -> dict:
        return {"normal_1": normal_1, "offset_1": np.clip(offset_1, -h, h), "normal_2": normal_2,
                "offset_2": np.clip(offset_2, -h, h), "curvature": curvature, "on_edge": on_edge, "reflex": reflex,
                "several": several, "vertex": vertex, "nearest": near.points}
    if feature_count == 0:
        return result()
    # the two elements of every feature (3-D: an edge's triangles; 2-D: a corner's segments), its fluid angle
    if dimension == 3:
        feature_elements = surface.edge_elements[features.feature_ids]
        feature_of = np.full(len(surface.edges), -1, dtype=np.int64)
        feature_of[features.feature_ids] = np.arange(feature_count)
        search = _ElementSearch(surface.vertices[features.edges], None, float(surface.acceleration_length))
        feature_row, feature_point, _ = search.run(positions, surface._worker_count())
        vertex_features = np.bincount(features.edges.reshape(-1), minlength=len(surface.vertices))
    else:
        feature_elements = surface.vertex_elements[features.vertices]
        feature_of = np.full(len(surface.vertices), -1, dtype=np.int64)
        feature_of[features.vertices] = np.arange(feature_count)
        _, feature_row = cKDTree(surface.vertices[features.vertices]).query(positions)
        feature_point = surface.vertices[features.vertices][feature_row]
        vertex_features = np.zeros(len(surface.vertices), dtype=np.int64)
        vertex_features[features.vertices] = 1
    feature_distance = np.linalg.norm(positions - feature_point, axis=1)
    pokes = np.asarray(features.fluid_angle_degrees, dtype=np.float64) > 180.0

    # ---- the nearest point on a feature: 3-D an edge that is a feature edge, or a vertex on feature edges; 2-D a corner
    if dimension == 3:
        edge_rows = np.flatnonzero(near.feature == FEATURE_EDGE)
        edge_rows = edge_rows[feature_of[near.feature_id[edge_rows]] >= 0]
        vertex_rows = np.flatnonzero(near.feature == FEATURE_VERTEX)
        vertex_rows = vertex_rows[vertex_features[near.feature_id[vertex_rows]] >= 1]
        edge_feature = feature_of[near.feature_id[edge_rows]]
    else:
        edge_rows = np.flatnonzero(near.feature == FEATURE_VERTEX)
        edge_rows = edge_rows[feature_of[near.feature_id[edge_rows]] >= 0]
        vertex_rows = np.zeros(0, dtype=np.int64)
        edge_feature = feature_of[near.feature_id[edge_rows]]

    def two_planes(rows: np.ndarray, first_element: np.ndarray, second_element: np.ndarray, first_normal: np.ndarray,
                   second_normal: np.ndarray) -> None:
        """Planes 1 and 2 of the rows from two faces through the nearest point; plane 1 the more curved one."""
        swap_rows = curvature_of[second_element] > curvature_of[first_element]
        one = np.where(swap_rows, second_element, first_element)
        normal_1[rows] = np.where(swap_rows[:, None], second_normal, first_normal)
        normal_2[rows] = np.where(swap_rows[:, None], first_normal, second_normal)
        offset_1[rows] = (normal_1[rows] * to_wall[rows]).sum(axis=1)
        offset_2[rows] = (normal_2[rows] * to_wall[rows]).sum(axis=1)
        curvature[rows] = curvature_of[one]
        on_edge[rows] = True

    if edge_rows.size:
        first_element, second_element = feature_elements[edge_feature, 0], feature_elements[edge_feature, 1]
        point = near.points[edge_rows]
        two_planes(edge_rows, first_element, second_element,
                   _face_normal(surface, corner_normal, first_element, point, smooth),
                   _face_normal(surface, corner_normal, second_element, point, smooth))
        reflex[edge_rows] = pokes[edge_feature]
    # a vertex on feature edges: the faces there (the elements at it, one per direction), nearest to r_j first
    limit = math.cos(math.radians(feature_angle_degrees))
    for row in vertex_rows.tolist():
        elements = surface.elements_at_vertex(int(near.feature_id[row]))
        point = np.repeat(near.points[row][None, :], len(elements), axis=0)
        candidates = _face_normal(surface, corner_normal, elements, point, smooth)
        offsets = candidates @ to_wall[row]
        chosen = []
        for index in np.argsort(-offsets, kind="stable").tolist():
            if all(float(candidates[index] @ candidates[other]) <= limit for other in chosen):
                chosen.append(index)
        if len(chosen) < 2:
            continue                # one face only (its feature edges all turn the same face): the plane stays
        rows = np.array([row])
        if len(chosen) >= 3 and smooth:
            # round 9: the plane through the vertex perpendicular to x_v - r_j; round 10: then the face r_j is
            # deepest behind (chosen is sorted nearest first; round 9 took the nearest)
            several[row] = vertex[row] = True
            normal_1[row] = -to_wall[row] / distance[row]
            offset_1[row] = -near.distance[row]
            curvature[row] = 0.0
            face = chosen[0] if vertex_face == "nearest" else chosen[-1]
            normal_2[row] = candidates[face]
            offset_2[row] = offsets[face]
            continue
        two_planes(rows, elements[chosen[:1]], elements[chosen[1:2]], candidates[chosen[:1]], candidates[chosen[1:2]])
        several[row] = vertex[row] = len(chosen) >= 3
        if len(chosen) == 2 and not smooth:
            # round 8: a vertex of a curved feature edge (a polyline): r_j - x_v is not in the span of the two
            # elements' normals; plane 1's normal turned into the span of (r_j - x_v, n_2)
            across = to_wall[row] - float(to_wall[row] @ normal_2[row]) * normal_2[row]
            length = float(np.linalg.norm(across))
            if length > 1e-12 * h:
                across /= length
                turned = float(normal_1[row] @ normal_2[row]) * normal_2[row] + float(normal_1[row] @ across) * across
                size = float(np.linalg.norm(turned))
                if size > 0.5:
                    normal_1[row] = turned / size
                    offset_1[row] = float(normal_1[row] @ to_wall[row])

    # ---- the nearest point on a face, nearer than h to a feature edge: the other face of that edge
    # (at an edge that pokes into the fluid a fluid particle within h of the wall can lie beyond the other face as
    # long as the wall is less than h deep behind that face, which reaches to sqrt(2) h from the edge: those walls
    # take the second plane too)
    rows = np.flatnonzero(~on_edge & ~vertex & (feature_distance < math.sqrt(2.0) * h))
    if rows.size:
        pair = feature_elements[feature_row[rows]]
        own = -surface.element_normals
        first_cosine = (own[pair[:, 0]] * normal_1[rows]).sum(axis=1)
        second_cosine = (own[pair[:, 1]] * normal_1[rows]).sum(axis=1)
        other = np.where(first_cosine <= second_cosine, pair[:, 0], pair[:, 1])
        other_normal = _face_normal(surface, corner_normal, other, feature_point[rows], smooth)
        other_offset = (other_normal * (positions[rows] - feature_point[rows])).sum(axis=1)
        behind = pokes[feature_row[rows]] & (other_offset < 0.0)
        keep = (feature_distance[rows] < h) | (behind & (other_offset > -h))
        rows, other_normal, other_offset, behind = rows[keep], other_normal[keep], other_offset[keep], behind[keep]
        normal_2[rows] = other_normal
        offset_2[rows] = other_offset
        reflex[rows] = behind
    # three or more faces within h: nearer than h to a vertex where three or more feature edges meet
    patch_vertices = _patch_vertices(surface, feature_angle_degrees)
    if patch_vertices.size:
        vertex_distance, _ = cKDTree(surface.vertices[patch_vertices]).query(positions)
        several |= vertex_distance < h
    return result()


def primitive_planes(geometry, positions: np.ndarray, support: float) -> dict:
    """TEST (geometry.mesh.planes_source primitives): the planes of wall_planes from the analytic primitives' own
    formulas (half-spaces, circles / cylinders, spheres). A wall behind one primitive: its tangent plane at the wall's
    nearest point (n = grad sigma_a, c = sigma_a(r_j), kappa = 1 / radius); behind two or more: the two it lies nearest
    to, as an edge (plane 1 the more curved); three or more: `several`."""
    from experiment.v7.utils.wall_geometry_v7 import primitive_gradient, primitive_signed_distance
    positions = np.asarray(positions, dtype=np.float64)
    if geometry.dimension == 2:
        positions = positions.copy()
        positions[:, 2] = 0.0
    count = positions.shape[0]
    h = float(support)
    primitives = list(geometry.primitives)
    if len(primitives) < 2:
        raise ValueError("planes_source primitives: at least two primitives")
    sigma = np.column_stack([primitive_signed_distance(primitive, positions) for primitive in primitives])
    curvature_of = np.array([0.0 if primitive.kind == 0 else 1.0 / float(primitive.radius) for primitive in primitives])
    behind = sigma < 0.0
    behind_count = behind.sum(axis=1)
    if (behind_count == 0).any():
        raise ValueError("planes_source primitives: a wall behind no primitive")
    depth = np.where(behind, -sigma, np.inf)
    order = np.argsort(depth, axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    edge = behind_count >= 2
    swap_rows = edge & (curvature_of[second] > curvature_of[first])
    one = np.where(swap_rows, second, first)
    two = np.where(swap_rows, first, second)
    normal_1 = np.zeros((count, 3))
    normal_2 = np.zeros((count, 3))
    for index, primitive in enumerate(primitives):
        rows = np.flatnonzero(one == index)
        if rows.size:
            normal_1[rows] = primitive_gradient(primitive, positions[rows])
        rows = np.flatnonzero(edge & (two == index))
        if rows.size:
            normal_2[rows] = primitive_gradient(primitive, positions[rows])
    normal_2[~edge] = normal_1[~edge]
    rows = np.arange(count)
    offset_1 = np.clip(sigma[rows, one], -h, h)
    offset_2 = np.where(edge, np.clip(sigma[rows, two], -h, h), h)
    nearest = positions - np.where(edge[:, None], 0.0, offset_1[:, None] * normal_1)
    return {"normal_1": normal_1, "offset_1": offset_1, "normal_2": normal_2, "offset_2": offset_2,
            "curvature": curvature_of[one], "on_edge": edge, "several": behind_count >= 3, "nearest": nearest,
            "reflex": np.zeros(count, dtype=bool), "vertex": np.zeros(count, dtype=bool)}


# ------------------------------------------------------------------------------------------------ packing
def _octahedral_encode(normal: np.ndarray) -> np.ndarray:
    """(N, 2) uint32 in [0, 65535]: the octahedral map of unit vectors."""
    normal = np.asarray(normal, dtype=np.float64)
    scale = np.maximum(np.abs(normal).sum(axis=1), 1e-300)
    point = normal[:, :2] / scale[:, None]
    lower = normal[:, 2] < 0.0
    folded = (1.0 - np.abs(point[:, ::-1])) * np.where(point >= 0.0, 1.0, -1.0)
    point = np.where(lower[:, None], folded, point)
    return np.clip(np.rint((point * 0.5 + 0.5) * 65535.0), 0, 65535).astype(np.uint32)


def _octahedral_decode(code: np.ndarray, flat: bool = False) -> np.ndarray:
    point = code.astype(np.float64) / 65535.0 * 2.0 - 1.0
    z = 1.0 - np.abs(point).sum(axis=1)
    fold = np.maximum(-z, 0.0)
    xy = point + np.where(point >= 0.0, -fold[:, None], fold[:, None])
    vector = np.column_stack([xy, np.zeros_like(z) if flat else z])
    return vector / np.maximum(np.linalg.norm(vector, axis=1), 1e-300)[:, None]


def pack_planes(planes: dict, support: float) -> tuple:
    """(words (N, 3) uint32: n_1, n_2, c_1 | c_2 << 16; curvature_bits (N,) uint32: kappa h in the identity's bits
    5-15 and the edge flag in bit 16)."""
    h = float(support)
    first = _octahedral_encode(planes["normal_1"])
    second = _octahedral_encode(planes["normal_2"])

    def offset_code(offset: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((np.clip(offset / h, -1.0, 1.0) * 0.5 + 0.5) * 65535.0), 0, 65535).astype(np.uint32)
    words = np.column_stack([first[:, 0] | (first[:, 1] << np.uint32(16)), second[:, 0] | (second[:, 1] << np.uint32(16)),
                             offset_code(planes["offset_1"]) | (offset_code(planes["offset_2"]) << np.uint32(16))])
    levels = (1 << CURVATURE_BITS) - 1
    code = np.clip(np.rint(planes["curvature"] * h / CURVATURE_RANGE * levels), 0, levels).astype(np.uint32)
    bits = (code << np.uint32(CURVATURE_SHIFT)) | np.where(planes["on_edge"], np.uint32(EDGE_BIT), np.uint32(0))
    bits = bits | np.where(planes.get("reflex", np.zeros(code.shape, dtype=bool)), np.uint32(REFLEX_BIT), np.uint32(0))
    return words.astype(np.uint32), bits.astype(np.uint32)


def unpack_planes(words: np.ndarray, identity: np.ndarray, support: float, dimension: int = 3) -> dict:
    """The planes as the shader decodes them (float64 here; 2-D: the normals' z set to 0 before the normalization)."""
    h = float(support)
    words = np.asarray(words, dtype=np.uint32)
    identity = np.asarray(identity, dtype=np.uint32)
    low, high = np.uint32(0xFFFF), np.uint32(16)
    levels = (1 << CURVATURE_BITS) - 1
    flat = int(dimension) == 2
    return {"normal_1": _octahedral_decode(np.column_stack([words[:, 0] & low, words[:, 0] >> high]), flat),
            "normal_2": _octahedral_decode(np.column_stack([words[:, 1] & low, words[:, 1] >> high]), flat),
            "offset_1": ((words[:, 2] & low).astype(np.float64) / 65535.0 * 2.0 - 1.0) * h,
            "offset_2": ((words[:, 2] >> high).astype(np.float64) / 65535.0 * 2.0 - 1.0) * h,
            "curvature": ((identity >> np.uint32(CURVATURE_SHIFT)) & np.uint32(levels)).astype(np.float64)
            / levels * CURVATURE_RANGE / h,
            "on_edge": (identity & np.uint32(EDGE_BIT)) != 0, "fallback": (identity & np.uint32(FALLBACK_BIT)) != 0,
            "reflex": (identity & np.uint32(REFLEX_BIT)) != 0}


def mirror_from_planes(planes: dict, fallback: np.ndarray) -> np.ndarray:
    """r_j - r_j' (N, 3) rebuilt from the planes: on a face 2 c_1 n_1; on an edge twice the offset of r_j from the
    nearest point of the two planes' line, alpha n_1 + beta n_2 with n_k . (r_j - x) = c_k; half of it with the
    nearest-point fallback."""
    normal_1, normal_2 = planes["normal_1"], planes["normal_2"]
    offset_1, offset_2 = planes["offset_1"], planes["offset_2"]
    cosine = (normal_1 * normal_2).sum(axis=1)
    determinant = np.maximum(1.0 - cosine * cosine, 1e-6)
    alpha = (offset_1 - cosine * offset_2) / determinant
    beta = (offset_2 - cosine * offset_1) / determinant
    edge = alpha[:, None] * normal_1 + beta[:, None] * normal_2
    face = offset_1[:, None] * normal_1
    to_point = np.where(np.asarray(planes["on_edge"])[:, None], edge, face)
    return np.where(np.asarray(fallback)[:, None], 1.0, 2.0) * to_point


# ------------------------------------------------------------------------------------------------ the pair formula
def pair_crossing(planes: dict, segment: np.ndarray, sigma: np.ndarray, limit: float = CORRECTION_LIMIT) -> dict:
    """The unified crossing of pairs (float64; the shader's formula): planes: the wall's planes per pair (each array
    indexed by pair), segment (M, 3) = r_j - r_i, sigma (M,) the fluid particle's sigma_i. With dr = r_j - r_i:
        a_k = c_k - n_k . dr                              the distance of r_i to the plane k
        plane 1: t^2 = |dr|^2 - (n_1 . dr)^2, eps = clamp(sigma_i - a_1, -beta kappa t^2, +beta kappa t^2),
                 it acts iff a_1 + eps > 0 and c_1 < 0 (round 9: the corrected distance decides),
                 s_1 = 2 (a_1 + eps) / (B + sqrt(B^2 - 4 eps (a_1 + eps))), B = (a_1 - c_1) + 2 eps
        plane 2: it acts iff a_2 > 0 and c_2 < 0, s_2 = a_2 / (a_2 - c_2)
        s = min over the acting planes; reflex (round 9): max, a plane that does not act counting 0
        phi = s S, d = (1 - s) S, S the crossed plane's span (plane 1: a_1 + eps - c_1; plane 2: a_2 - c_2)
        no plane acts (the fluid particle is behind them): phi = a_1 + eps, d = -c_1
    Returns crossing s, phi, depth d, the crossed plane (1 or 2; 0: none acts), its normal, clamped (the correction
    hit its bound), epsilon, clamp_amount."""
    normal_1, normal_2 = planes["normal_1"], planes["normal_2"]
    offset_1, offset_2 = planes["offset_1"], planes["offset_2"]
    reflex = np.asarray(planes.get("reflex", np.zeros(offset_1.shape, dtype=bool)), dtype=bool)
    along_1 = (normal_1 * segment).sum(axis=1)
    along_2 = (normal_2 * segment).sum(axis=1)
    fluid_1 = offset_1 - along_1                               # a_1
    fluid_2 = offset_2 - along_2                               # a_2
    tangential = np.maximum((segment * segment).sum(axis=1) - along_1 * along_1, 0.0)      # t^2
    bound = limit * planes["curvature"] * tangential
    raw = sigma - fluid_1
    epsilon = np.clip(raw, -bound, bound)
    corrected = fluid_1 + epsilon                              # a_1 + eps
    acts_1 = (corrected > 0.0) & (offset_1 < 0.0)
    acts_2 = (fluid_2 > 0.0) & (offset_2 < 0.0)
    span_1 = corrected - offset_1
    span_2 = fluid_2 - offset_2
    b = span_1 + epsilon
    discriminant = np.maximum(b * b - 4.0 * epsilon * corrected, 0.0)
    idle = np.where(reflex, 0.0, 2.0)
    crossing_1 = np.where(acts_1, 2.0 * corrected / np.maximum(b + np.sqrt(discriminant), 1e-300), idle)
    crossing_2 = np.where(acts_2, fluid_2 / np.maximum(span_2, 1e-300), idle)
    first = np.where(reflex, crossing_1 >= crossing_2, crossing_1 <= crossing_2)
    crossing = np.where(reflex, np.maximum(crossing_1, crossing_2), np.minimum(crossing_1, crossing_2))
    crossed = acts_1 | acts_2
    span = np.where(first, span_1, span_2)
    crossing = np.where(crossed, np.clip(crossing, 0.0, 1.0), 0.0)
    phi = np.where(crossed, crossing * span, corrected)
    depth = np.where(crossed, (1.0 - crossing) * span, -offset_1)
    return {"crossing": crossing, "phi": phi, "depth": depth,
            "plane": np.where(crossed, np.where(first, 1, 2), 0),
            "normal": np.where(first[:, None], normal_1, normal_2), "clamped": (np.abs(raw) > bound) & acts_1,
            "epsilon": epsilon, "clamp_amount": np.where(acts_1, np.abs(raw - epsilon), 0.0), "acts_1": acts_1,
            "acts_2": acts_2}
