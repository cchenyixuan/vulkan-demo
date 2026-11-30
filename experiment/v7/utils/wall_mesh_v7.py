"""
wall_mesh_v7.py - general geometry phase 2, round 6 (claude/general_geometry_phase2_report.md 第六轮): triangle meshes.

The fluid region Omega may be bounded by a closed triangle mesh (3-D) or closed polylines (2-D), alone or together
with analytic primitives (Omega = the intersection of the fluid sides; sigma = the smallest signed distance). The mesh
gives what the analytic primitives give: the layered walls, the flush fluid and, at run time, the crossing of every
fluid-wall pair, read from a signed-distance texture (shaders/wall_boundary.glsl, the WALL_CROSSING_MESH section).

case.yaml, numerics.wall_crossing.geometry:
    mesh:
      files:                                   (a list; or `mesh:` itself is that list)
        - {file: walls.obj, fluid: inside | outside, body: b, groups: {<group name>: b, ...}}
      use: region | texture                    (default region; texture is DIAGNOSTIC, see below)
      feature_angle_degrees: 30                (theta_f: an edge whose two normals differ by more is a feature edge)
      flag_radius: 5.0                         (R_flag in h: a wall whose local radius of curvature is below is flagged)
      texture_spacing: 1.0                     (the texture's texel in dx)
      crossing: normals | unified | samples    (round 7; normals, the default: the crossing from the two ends'
                                               distances and normals, no sample per pair; samples: round 6's three
                                               levels. hermite | planes: DIAGNOSTIC, one formula for every pair.
                                               unified (round 8, wall_planes_v7.py): every wall record carries one or
                                               two planes and a curvature bound, one path for every pair)
      planes_source: mesh | primitives         (TEST, crossing unified with use texture: primitives takes the texture
                                               and the walls' planes from the primitives' formulas, not from the mesh;
                                               half-spaces, circles and spheres only)
      refine: flagged | none | all             (crossing samples only: the third level; all is DIAGNOSTIC)
Files: OBJ (3-D faces; 2-D polylines, `l`, z = 0; `g` groups) or STL (3-D). Orientation: the normals point out of the
fluid (2-D: the fluid on the left of a segment); `fluid: outside` reverses a file (a solid body's own outward normals).
A group's (or a file's) body is a row of geometry.bodies.

use region (the default): the mesh's fluid side is (part of) Omega. The walls are always layered with round corners
(the pair geometry needs "layer k lies at sigma = -(k + 1/2) dx"), the fluid flush and relaxed:
    2-D, the mesh alone:  layer_seeding structured (mesh_structured_layers: the polyline cut at its feature vertices, a
                          straight side as the analytic line face, a smooth chain by equal arc length along the layer's
                          curve, the corner pieces as wall_layers_v7.structured_layers);
    3-D, or with primitives: layer_seeding poisson + layer_relaxation per_layer (wall_layers_v7.layered_walls, unchanged,
                          through the interface MeshRegion implements: sigma, depth, project_to_layer, nearest_point,
                          volume).
use texture (DIAGNOSTIC, the round's A-layer tests): the primitives make the region, the walls, the fluid and the wall
store exactly as without a mesh; the mesh (the same geometry) only makes the signed-distance texture, so the three
ways of finding the crossing (analytic, level 2, level 3) can be compared on one set of particles.

The wall record keeps its 32 B: the 18 plane-id bits hold the layer k (bits 0-3) and the flag (bit 4).
The texture: sigma at the points of a regular grid (texel = texture_spacing dx) over the particles' bounding box widened
by two texels (the walls reach h behind the surface), exact values (the distance to the triangles / the primitives),
float32, one whole block.

Limits (round 1 of the meshes): a mesh meeting an analytic primitive along an edge has no nearest-point candidate on
that edge (each surface's own candidates only); 2-D structured needs the polyline alone; reflex feature edges (the solid
poking into the fluid) are loaded with a "not verified" line; thin walls and channel widths are not checked.

No Vulkan import.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MESH_USES = ("region", "texture")
REFINE_MODES = ("none", "flagged", "all")
MESH_KEYS = {"files", "use", "feature_angle_degrees", "flag_radius", "texture_spacing", "refine", "crossing",
             "planes_source"}
# round 7 (claude/general_geometry_phase2_report.md 第七轮): how the pair geometry finds the crossing. normals (the
# default): from sigma_i, n_i (the texture, once per fluid particle and pass) and the wall record's d_j, n_j, the
# tangent planes for a wall within h of a feature edge and the cubic Hermite for the others (the *_mesh_normal builds,
# spec const 162 = 2); hermite / planes (DIAGNOSTIC): one of the two for every pair (162 = 0 / 1); samples: round 6's
# three levels (the *_mesh builds, refine and flag_radius)
# round 8 (第八轮): unified: every wall record carries its planes (wall_planes_v7.py), the pair geometry is one path
# without a sample or a branch (the *_mesh_planes builds); planes_source primitives is a TEST of it
CROSSING_MODES = ("normals", "hermite", "planes", "samples", "unified")
PLANES_SOURCES = ("mesh", "primitives")
THIN_WALL_SUPPORTS = 2.0             # a wall thinner than this many h behind a mesh element is an error
DEFAULT_CROSSING = "unified"         # round 9 (rounds 7 and 8: normals)
CROSSING_FORMULAS = {"hermite": 0, "planes": 1, "normals": 2}       # spec const 162
FILE_KEYS = {"file", "fluid", "body", "groups"}
DEFAULT_FEATURE_ANGLE_DEGREES = 30.0
DEFAULT_FLAG_RADIUS = 5.0            # x h
DEFAULT_TEXTURE_SPACING = 1.0        # x dx
LAYER_MASK = 15                      # the record's bits 0-3: the layer k
FLAG_BIT = 16                        # bit 4: the flag
GRID_MARGIN_TEXELS = 2               # the grid reaches this many texels beyond the particles' bounding box
LAYER_DEPTH_TOLERANCE = 0.05         # dx: a wall farther than this from its layer's depth is not a layered wall
CURVATURE_ERROR_RATIO = 1.0          # R / h below: an error (as the analytic primitives' check)
CURVATURE_WARNING_RATIO = 3.0        # R / h below: a warning
STRAIGHT_TURN = 1.0e-9               # radians: a smaller turn at a polyline vertex is none (a straight side)

_SURFACES: dict = {}


@dataclass(frozen=True)
class MeshSpec:
    """geometry.mesh of case.yaml, parsed. files: one tuple of (key, value) pairs per file (groups as pairs)."""
    files: tuple
    dimension: int
    use: str = "region"
    feature_angle_degrees: float = DEFAULT_FEATURE_ANGLE_DEGREES
    flag_radius: float = DEFAULT_FLAG_RADIUS
    texture_spacing: float = DEFAULT_TEXTURE_SPACING
    refine: str = "flagged"
    base_directory: Optional[str] = None
    crossing: str = DEFAULT_CROSSING
    planes_source: str = "mesh"

    def entries(self) -> list:
        out = []
        for pairs in self.files:
            entry = dict(pairs)
            if "groups" in entry:
                entry["groups"] = dict(entry["groups"])
            out.append(entry)
        return out

    def surface(self):
        """The loaded mesh (wall_mesh_surface_v7.MeshSurface), cached."""
        key = (self.base_directory, self.files, self.dimension)
        if key not in _SURFACES:
            from experiment.v7.utils.wall_mesh_surface_v7 import load_mesh
            base = pathlib.Path(self.base_directory) if self.base_directory else pathlib.Path.cwd()
            _SURFACES[key] = load_mesh(self.entries(), self.dimension, base)
        return _SURFACES[key]


def parse_mesh(mapping, dimension: int, base_directory) -> MeshSpec:
    what = "numerics.wall_crossing.geometry.mesh"
    if isinstance(mapping, list):
        mapping = {"files": mapping}
    if not isinstance(mapping, dict):
        raise ValueError(f"{what}: expected a mapping (files, use, ...) or a list of files, got {mapping!r}")
    unknown = sorted(set(mapping) - MESH_KEYS)
    if unknown:
        raise ValueError(f"{what}: unknown keys {unknown} (known: {sorted(MESH_KEYS)})")
    files = mapping.get("files") or []
    if not files:
        raise ValueError(f"{what}.files: at least one file")
    parsed = []
    for index, entry in enumerate(files):
        if not isinstance(entry, dict) or "file" not in entry:
            raise ValueError(f"{what}.files[{index}]: expected a mapping with a file, got {entry!r}")
        extra = sorted(set(entry) - FILE_KEYS)
        if extra:
            raise ValueError(f"{what}.files[{index}]: unknown keys {extra} (known: {sorted(FILE_KEYS)})")
        fluid = str(entry.get("fluid", "inside"))
        if fluid not in ("inside", "outside"):
            raise ValueError(f"{what}.files[{index}].fluid: {fluid!r}, expected inside or outside")
        pairs = [("file", str(entry["file"])), ("fluid", fluid), ("body", int(entry.get("body", 0)))]
        if entry.get("groups"):
            pairs.append(("groups", tuple(sorted((str(name), int(body)) for name, body in entry["groups"].items()))))
        parsed.append(tuple(pairs))
    use = str(mapping.get("use", "region"))
    if use not in MESH_USES:
        raise ValueError(f"{what}.use: {use!r}, expected one of {', '.join(MESH_USES)}")
    refine = str(mapping.get("refine", "flagged"))
    if refine not in REFINE_MODES:
        raise ValueError(f"{what}.refine: {refine!r}, expected one of {', '.join(REFINE_MODES)}")
    crossing = str(mapping.get("crossing", DEFAULT_CROSSING))
    if crossing not in CROSSING_MODES:
        raise ValueError(f"{what}.crossing: {crossing!r}, expected one of {', '.join(CROSSING_MODES)}")
    if crossing != "samples" and ("refine" in mapping or "flag_radius" in mapping):
        raise ValueError(f"{what}: refine and flag_radius belong to crossing samples (here crossing {crossing}: the "
                         "crossing takes no sample per pair and the walls carry no curvature flag)")
    planes_source = str(mapping.get("planes_source", "mesh"))
    if planes_source not in PLANES_SOURCES:
        raise ValueError(f"{what}.planes_source: {planes_source!r}, expected one of {', '.join(PLANES_SOURCES)}")
    if planes_source != "mesh" and (crossing != "unified" or use != "texture"):
        raise ValueError(f"{what}.planes_source {planes_source}: a test of crossing unified with use texture")
    angle = float(mapping.get("feature_angle_degrees", DEFAULT_FEATURE_ANGLE_DEGREES))
    if not 0.0 < angle < 90.0:
        raise ValueError(f"{what}.feature_angle_degrees: {angle!r}, expected between 0 and 90")
    radius = float(mapping.get("flag_radius", DEFAULT_FLAG_RADIUS))
    if not radius >= 0.0:
        raise ValueError(f"{what}.flag_radius: {radius!r}, expected >= 0 (in h)")
    texel = float(mapping.get("texture_spacing", DEFAULT_TEXTURE_SPACING))
    if not texel > 0.0:
        raise ValueError(f"{what}.texture_spacing: {texel!r}, expected > 0 (in dx)")
    return MeshSpec(files=tuple(parsed), dimension=int(dimension), use=use, feature_angle_degrees=angle,
                    flag_radius=radius, texture_spacing=texel, refine=refine,
                    base_directory=None if base_directory is None else str(base_directory), crossing=crossing,
                    planes_source=planes_source)


# ------------------------------------------------------------------------------------------------ sigma, gradient
def mesh_signed_distance(geometry, positions: np.ndarray) -> np.ndarray:
    """The mesh's own signed distance (> 0 on its fluid side)."""
    return geometry.mesh.surface().signed_distance(np.asarray(positions, dtype=np.float64))


def mesh_signed_distance_and_gradient(geometry, positions: np.ndarray) -> tuple:
    """(sigma, the unit direction of growing sigma) of the mesh at every point."""
    positions = np.asarray(positions, dtype=np.float64)
    near = geometry.mesh.surface().nearest(positions)
    offset = positions - near.points
    side = -(offset * near.normal).sum(axis=1)                    # > 0 on the fluid side
    sigma = np.where(side >= 0.0, near.distance, -near.distance)
    gradient = -near.normal.copy()
    far = near.distance > 1e-12
    gradient[far] = (np.sign(sigma[far]) / near.distance[far])[:, None] * offset[far]
    return sigma, gradient


def analytic_part(geometry):
    """The geometry's analytic primitives alone (None without any)."""
    if not geometry.primitives:
        return None
    return dataclasses.replace(geometry, mesh=None)


def region_signed_distance(geometry, positions: np.ndarray, reach: float, scale: float) -> np.ndarray:
    """sigma of Omega = the mesh's fluid side cut by the primitives: the smaller of the mesh's signed distance and the
    primitives' (wall_geometry_v7.signed_distance). Exact inside and where one surface is the nearest; near an edge
    where the mesh meets a primitive, outside, it is an upper bound of -distance (a limit of this round)."""
    from experiment.v7.utils.wall_geometry_v7 import signed_distance
    value = mesh_signed_distance(geometry, positions)
    analytic = analytic_part(geometry)
    if analytic is not None:
        value = np.minimum(value, signed_distance(analytic, positions, reach, scale))
    return value


# ------------------------------------------------------------------------------------------------ the region
class MeshRegion:
    """The layered generator's geometry interface (wall_layers_v7: sigma, depth, project_to_layer, nearest_point,
    volume; layer_plan / project_planned for its relaxation) for Omega = the mesh's fluid side, cut by the geometry's
    analytic primitives when it has any. Round corners only."""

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
        self.surface = geometry.mesh.surface()
        self.analytic_geometry = analytic_part(geometry)
        self.analytic = None
        if self.analytic_geometry is not None:
            from experiment.v7.utils.wall_layers_v7 import AnalyticRegion
            self.analytic = AnalyticRegion(self.analytic_geometry, lower, upper, support, spacing)
        self.unresolved = 0          # nearest points with no feasible candidate (a mesh-primitive edge)

    # -- the five methods
    def sigma(self, positions: np.ndarray) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        value = self.surface.signed_distance(positions)
        if self.analytic is not None:
            value = np.minimum(value, self.analytic.sigma(positions))
        return value

    def depth(self, positions: np.ndarray, corner: str) -> np.ndarray:
        self._round_only(corner)
        return -self.sigma(positions)

    def nearest_detail(self, positions: np.ndarray, with_body: bool = True) -> dict:
        """points (N, 3), distance, normal (the unit normal out of the fluid at the nearest point), element (the mesh
        element, -1 on a primitive), primitive (-1 on the mesh), body (junctions of the mesh: the body at rest among
        those meeting there, else the slowest; wall_store_v7's rule), junction (bool)."""
        positions = np.asarray(positions, dtype=np.float64)
        near = self.surface.nearest(positions)
        points, distance, normal = near.points.copy(), near.distance.copy(), near.normal.copy()
        element = near.element.astype(np.int64).copy()
        primitive = np.full(positions.shape[0], -1, dtype=np.int64)
        body = self.surface.element_body[near.element].astype(np.int64)
        junction = np.zeros(positions.shape[0], dtype=bool)
        if with_body:
            for row, bodies in self.surface.junction_bodies(near).items():
                junction[row] = True
                body[row] = self._junction_body(bodies, points[row])
        if self.analytic is not None:
            from experiment.v7.utils.wall_geometry_v7 import membership, primitive_gradient
            mesh_feasible = membership(self.analytic_geometry, points).min(axis=1) >= -self.tolerance
            other_points, other_primitive, other_body, other_distance = self.analytic.nearest_point(positions)
            valid = np.isfinite(other_points).all(axis=1)
            other_feasible = np.zeros(positions.shape[0], dtype=bool)
            if valid.any():
                other_feasible[valid] = self.surface.signed_distance(other_points[valid]) >= -self.tolerance
            take = other_feasible & (~mesh_feasible | (other_distance < distance))
            self.unresolved += int((~mesh_feasible & ~other_feasible).sum())
            rows = np.flatnonzero(take)
            if rows.size:
                points[rows], distance[rows] = other_points[rows], other_distance[rows]
                element[rows], primitive[rows], body[rows] = -1, other_primitive[rows], other_body[rows]
                junction[rows] = False
                for index, item in enumerate(self.analytic_geometry.primitives):
                    chosen = rows[other_primitive[rows] == index]
                    if chosen.size:
                        normal[chosen] = -primitive_gradient(item, points[chosen])
        return {"points": points, "distance": distance, "normal": normal, "element": element,
                "primitive": primitive, "body": body, "junction": junction}

    def _junction_body(self, bodies: tuple, point: np.ndarray) -> int:
        from experiment.v7.utils.wall_geometry_v7 import body_velocity
        at_rest = [candidate for candidate in bodies if self.geometry.bodies[candidate].at_rest]
        if at_rest:
            return int(at_rest[0])
        speeds = np.linalg.norm(body_velocity(self.geometry, np.asarray(bodies), np.repeat(point[None, :], len(bodies),
                                                                                         axis=0)), axis=1)
        return int(bodies[int(np.argmin(speeds))])

    def nearest_point(self, positions: np.ndarray) -> tuple:
        detail = self.nearest_detail(positions)
        return detail["points"], detail["primitive"], detail["body"], detail["distance"]

    def volume(self) -> float:
        return mesh_region_volume(self.geometry, self.lower, self.upper, self.spacing, self.support)[0]

    def project_to_layer(self, positions: np.ndarray, depth, corner: str) -> np.ndarray:
        """x' = x_near + d (x - x_near) / |x - x_near| (the points at the distance d from the wall), repeated with a new
        x_near until the distance is d within LAYER_ROUND_TOLERANCE dx; a point on the wall or in the fluid leaves
        along the nearest point's normal."""
        from experiment.v7.utils.wall_layers_v7 import LAYER_ROUND_ITERATIONS, LAYER_ROUND_TOLERANCE
        self._round_only(corner)
        current = np.array(positions, dtype=np.float64)
        depth = np.broadcast_to(np.asarray(depth, dtype=np.float64), (current.shape[0],))
        pending = np.arange(current.shape[0])
        for _ in range(LAYER_ROUND_ITERATIONS):
            if pending.size == 0:
                break
            detail = self.nearest_detail(current[pending], with_body=False)
            direction = current[pending] - detail["points"]
            length = np.sqrt((direction * direction).sum(axis=1))
            inside = (direction * detail["normal"]).sum(axis=1) < 0.0          # on the fluid side of the wall
            fallback = (length < 1e-12 * self.scale) | inside
            direction[fallback] = detail["normal"][fallback]
            length[fallback] = 1.0
            current[pending] = detail["points"] + depth[pending, None] * direction / length[:, None]
            if self.dimension == 2:
                current[pending, 2] = 0.0
            check = self.nearest_detail(current[pending], with_body=False)["distance"]
            pending = pending[np.abs(check - depth[pending]) >= LAYER_ROUND_TOLERANCE * self.spacing]
        return current

    # -- the relaxation's planned projection: no single-primitive shortcut on a mesh
    def layer_plan(self, positions: np.ndarray, depth: np.ndarray, corner: str) -> np.ndarray:
        return np.full(np.asarray(positions).shape[0], -1, dtype=np.int64)

    def project_planned(self, positions: np.ndarray, depth: np.ndarray, corner: str, owner: np.ndarray) -> np.ndarray:
        return self.project_to_layer(positions, depth, corner)

    @staticmethod
    def _round_only(corner: str) -> None:
        if corner != "round":
            raise ValueError("a mesh's layered walls have round corners (lattice_fill.layer_corner round)")


def mesh_region_volume(geometry, lower, upper, spacing, support) -> tuple:
    """(|Omega|, method, relative error estimate). The mesh alone: the divergence theorem (exact for the mesh). With
    primitives: a quadrature of the region's sigma on a grid of spacing dx / 2 over the extent (a cell counts
    clamp(1/2 + sigma / cell, 0, 1)); the error estimate is the change against a grid of spacing dx."""
    surface = geometry.mesh.surface()
    if not geometry.primitives:
        return float(surface.volume()), "the mesh, divergence theorem", 0.0
    if spacing is None:
        raise ValueError("the volume of a mesh cut by primitives needs the particle spacing")
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    dimension = geometry.dimension
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    scale = length_scale(geometry, lower, upper)
    values = []
    for cell in (0.5 * float(spacing), float(spacing)):
        axes = [np.arange(lower[axis] + 0.5 * cell, upper[axis], cell) for axis in range(dimension)]
        axes += [np.zeros(1)] * (3 - dimension)
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        total = 0.0
        for start in range(0, grid.shape[0], 2_000_000):
            sigma = region_signed_distance(geometry, grid[start:start + 2_000_000], 2.0 * cell, scale)
            total += float(np.clip(0.5 + sigma / cell, 0.0, 1.0).sum())
        values.append(total * cell ** dimension)
    return values[0], "quadrature of sigma on a dx / 2 grid", abs(values[0] - values[1]) / max(abs(values[0]), 1e-300)


# ------------------------------------------------------------------------------------------------ 2-D structured
def polyline_loops(surface) -> list:
    """The closed loops of a 2-D mesh, each an array of vertex ids in the segments' direction (the fluid on the
    left)."""
    following = {int(start): int(end) for start, end in surface.elements}
    if len(following) != surface.elements.shape[0]:
        raise ValueError("a polyline vertex starts two segments (the mesh check should have refused it)")
    loops, seen = [], set()
    for start in sorted(following):
        if start in seen:
            continue
        loop, vertex = [], start
        while vertex not in seen:
            seen.add(vertex)
            loop.append(vertex)
            if vertex not in following:
                raise ValueError("an open polyline (the mesh check should have refused it)")
            vertex = following[vertex]
        if vertex != start:
            raise ValueError("a polyline that does not close on its first vertex")
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _segment_frames(points: np.ndarray) -> tuple:
    """Of the chain points[0] -> points[1] -> ...: every segment's unit tangent, outward normal (into the solid: the
    right of the direction), length and the angle of its outward normal."""
    difference = np.diff(points, axis=0)
    length = np.sqrt((difference * difference).sum(axis=1))
    tangent = difference / length[:, None]
    outward = np.column_stack([tangent[:, 1], -tangent[:, 0], np.zeros(tangent.shape[0])])
    return tangent, outward, length, np.arctan2(outward[:, 1], outward[:, 0])


def _turn(first: np.ndarray, second: np.ndarray) -> float:
    """The signed angle from the outward normal first to second (+ counter-clockwise: the fluid convex there)."""
    return math.atan2(float(first[0] * second[1] - first[1] * second[0]), float(first @ second))


def _chain_pieces(points: np.ndarray, depth: float, closed: bool) -> list:
    """The pieces (wall_layers_v7._along's form) of the layer curve at depth behind a polyline chain: every segment
    moved depth along its outward normal; at a vertex where the fluid is convex an arc of radius depth about it, where
    the solid is convex (a small reflex turn) the two moved segments cut at their intersection. closed: points is a
    loop (the last point joins the first), and the path starts on the bisector at its first vertex."""
    count = points.shape[0]
    chain = np.vstack([points, points[:1]]) if closed else points
    tangent, outward, length, angle = _segment_frames(chain)
    segments = tangent.shape[0]
    turns = np.zeros(segments + 1)                       # turns[i]: at the start vertex of segment i
    for index in range(1, segments):
        turns[index] = _turn(outward[index - 1], outward[index])
    if closed:
        turns[0] = turns[segments] = _turn(outward[segments - 1], outward[0])
    trim = np.where(turns < 0.0, depth * np.tan(0.5 * np.abs(turns)), 0.0)
    pieces = []
    if closed and turns[0] > 0.0:
        pieces.append(("arc", chain[0], depth, float(angle[segments - 1] + 0.5 * turns[0]), 0.5 * float(turns[0])))
    for index in range(segments):
        remaining = float(length[index] - trim[index] - trim[index + 1])
        if remaining <= 0.0:
            raise ValueError(f"layer_seeding structured: at the depth {depth:g} a polyline segment of length "
                             f"{float(length[index]):g} vanishes (the wall curves away faster than 1 / depth)")
        pieces.append(("line", chain[index] + depth * outward[index] + trim[index] * tangent[index], tangent[index],
                       remaining))
        last = index == segments - 1
        if not last and turns[index + 1] > 0.0:
            pieces.append(("arc", chain[index + 1], depth, float(angle[index]), float(turns[index + 1])))
    if closed and turns[0] > 0.0:
        pieces.append(("arc", chain[0], depth, float(angle[segments - 1]), 0.5 * float(turns[0])))
    return pieces


def _piece_length(piece: tuple) -> float:
    return float(piece[3]) if piece[0] == "line" else float(piece[2] * abs(piece[4]))


def _subpath(pieces: list, start: float, end: float) -> list:
    """The part of a path between the arc lengths start and end."""
    out, offset = [], 0.0
    for piece in pieces:
        length = _piece_length(piece)
        low, high = max(start, offset), min(end, offset + length)
        if high > low:
            if piece[0] == "line":
                out.append(("line", piece[1] + (low - offset) * piece[2], piece[2], high - low))
            else:
                sign = 1.0 if piece[4] >= 0.0 else -1.0
                out.append(("arc", piece[1], piece[2], piece[3] + sign * (low - offset) / piece[2],
                            sign * (high - low) / piece[2]))
        offset += length
    return out


def mesh_structured_layers(region: MeshRegion) -> tuple:
    """layer_seeding structured on a polyline (2-D, the mesh alone): (positions (W, 3), layers (W,), pieces (W,),
    structure), as wall_layers_v7.structured_layers. The loops are cut at their feature vertices (the two segments'
    normals differ by more than the mesh's feature angle) into faces:
      a straight face: the analytic line face (N = round(L / dx) cells, the same in every layer, a point at each
          cell's middle), with the same arithmetic;
      a smooth chain between two feature vertices: every layer's own curve (_chain_pieces), N_k = round(L_k / dx)
          equal cells of arc length, a point at each middle;
      a loop without a feature vertex: N_k = round(L_k / dx) points at the arc lengths j L_k / N_k from the bisector at
          its first vertex (a circle's polyline starting at angle 0 gives the analytic ring's angles);
    and at every feature vertex and layer the corner piece (the last cell of the incoming face, the arc of radius d_k
    about the vertex, the first cell of the outgoing face) of round(L_c / dx) equal cells replaces the faces' end
    points. A reflex feature vertex (the solid pokes into the fluid) is refused here (use layer_seeding poisson)."""
    from experiment.v7.utils.wall_geometry_v7 import _round_half_up
    from experiment.v7.utils.wall_layers_v7 import _along, _text, layer_depths
    if region.dimension != 2:
        raise ValueError("lattice_fill.layer_seeding structured: 2-D only")
    if region.analytic is not None:
        raise ValueError("lattice_fill.layer_seeding structured with a mesh: the polyline alone (no primitives); use "
                         "layer_seeding poisson for a mesh cut by primitives")
    surface, spacing = region.surface, region.spacing
    depths = layer_depths(spacing, region.support)
    feature_angle = math.radians(region.geometry.mesh.feature_angle_degrees)
    vertices_xyz = surface.vertices
    faces, corners, feature_vertices = [], [], []
    for loop in polyline_loops(surface):
        points = vertices_xyz[loop]
        count = loop.size
        _, outward, _, _ = _segment_frames(np.vstack([points, points[:1]]))
        turns = np.array([_turn(outward[index - 1], outward[index]) for index in range(count)])
        if (turns < -feature_angle).any():
            vertex = loop[int(np.argmin(turns))]
            raise ValueError(f"lattice_fill.layer_seeding structured: the vertex {_text(vertices_xyz[vertex])} is a "
                             "reflex corner of the fluid (not supported; use layer_seeding poisson)")
        features = np.flatnonzero(turns > feature_angle)
        if features.size == 0:
            faces.append({"kind": "closed", "points": points, "start": -1, "end": -1})
            continue
        for slot, first in enumerate(features):
            last = int(features[(slot + 1) % features.size])
            span = (last - int(first)) % count or count
            rows = (int(first) + np.arange(span + 1)) % count
            chain = points[rows]
            interior = turns[rows[1:-1]]
            start_id = len(feature_vertices) + slot
            end_id = len(feature_vertices) + (slot + 1) % features.size
            if np.all(np.abs(interior) < STRAIGHT_TURN):
                tangent = (chain[-1] - chain[0])
                length = float(np.linalg.norm(tangent))
                tangent = tangent / length
                faces.append({"kind": "line", "origin": chain[0].copy(), "tangent": tangent,
                              "outward": np.array([tangent[1], -tangent[0], 0.0]), "length": length,
                              "start": start_id, "end": end_id})
            else:
                faces.append({"kind": "chain", "points": chain, "start": start_id, "end": end_id})
        for first in features:
            feature_vertices.append(vertices_xyz[loop[int(first)]].copy())

    def outward_at_end(face: dict, which: str) -> np.ndarray:
        if face["kind"] == "line":
            return face["outward"]
        _, normals, _, _ = _segment_frames(face["points"])
        return normals[0] if which == "first" else normals[-1]

    for vertex_index, vertex in enumerate(feature_vertices):
        incoming = next(index for index, face in enumerate(faces) if face["end"] == vertex_index)
        outgoing = next(index for index, face in enumerate(faces) if face["start"] == vertex_index)
        first, second = outward_at_end(faces[incoming], "last"), outward_at_end(faces[outgoing], "first")
        theta = math.acos(min(1.0, max(-1.0, float(first @ second))))
        corners.append((vertex_index, incoming, outgoing, math.atan2(first[1], first[0]), theta))

    parts, layer_ids, piece_ids = [], [], []
    for layer, depth in enumerate(depths):
        before = sum(part.shape[0] for part in parts)
        cells = {}
        for face_index, face in enumerate(faces):
            if face["kind"] == "closed":
                path = _chain_pieces(face["points"], float(depth), closed=True)
                length = sum(_piece_length(piece) for piece in path)
                count = _round_half_up(length / spacing)
                if count < 3:
                    continue
                points = _along(path, np.arange(count, dtype=np.float64) * (length / count))
            elif face["kind"] == "line":
                count = _round_half_up(face["length"] / spacing)
                cell = face["length"] / max(count, 1)
                if count < 2:
                    raise ValueError(f"lattice_fill.layer_seeding structured: a side of the polyline is {count} cell "
                                     f"long in layer {layer} (two at least)")
                middles = np.arange(count, dtype=np.float64) + 0.5
                points = ((face["origin"] + face["outward"] * depth)[None, :]
                          + (middles * cell)[:, None] * face["tangent"])[1:-1]
                cells[face_index] = (
                    [("line", face["origin"] + face["outward"] * depth + 0.0 * face["tangent"], face["tangent"], cell)],
                    [("line", face["origin"] + face["outward"] * depth + (face["length"] - cell) * face["tangent"],
                      face["tangent"], cell)])
            else:
                path = _chain_pieces(face["points"], float(depth), closed=False)
                length = sum(_piece_length(piece) for piece in path)
                count = _round_half_up(length / spacing)
                cell = length / max(count, 1)
                if count < 2:
                    raise ValueError(f"lattice_fill.layer_seeding structured: a chain of the polyline is {count} cell "
                                     f"long in layer {layer} (two at least)")
                points = _along(path, (np.arange(1, count - 1, dtype=np.float64) + 0.5) * cell)
                cells[face_index] = (_subpath(path, 0.0, cell), _subpath(path, length - cell, length))
            parts.append(points)
            piece_ids.append(np.full(points.shape[0], face_index, dtype=np.int64))
        for vertex_index, incoming, outgoing, start_angle, theta in corners:
            path = (cells[incoming][1] + [("arc", feature_vertices[vertex_index], float(depth), start_angle, theta)]
                    + cells[outgoing][0])
            length = sum(_piece_length(piece) for piece in path)
            count = max(_round_half_up(length / spacing), 1)
            points = _along(path, (np.arange(count, dtype=np.float64) + 0.5) * (length / count))
            parts.append(points)
            piece_ids.append(np.full(count, -(vertex_index + 1), dtype=np.int64))
        layer_ids.append(np.full(sum(part.shape[0] for part in parts) - before, layer, dtype=np.int64))
    positions = np.concatenate(parts) if parts else np.zeros((0, 3))
    positions[:, 2] = 0.0
    structure = {"faces": [{"kind": face["kind"], "start_vertex": face["start"], "end_vertex": face["end"]}
                           for face in faces],
                 "vertices": [[float(value) for value in vertex[:2]] for vertex in feature_vertices],
                 "corner_degrees": [math.degrees(theta) for _, _, _, _, theta in corners]}
    return positions, np.concatenate(layer_ids), np.concatenate(piece_ids), structure


# ------------------------------------------------------------------------------------------------ the fill
def resolve_mesh_fill_defaults(geometry, spacing: float, support: float) -> tuple:
    """A mesh's region: wall_layout layered, layer_corner round, fluid_fill flush, fluid_relax on, always (a key the
    case writes otherwise is an error); layer_seeding structured in 2-D with the mesh alone, else poisson with
    layer_relaxation per_layer in 3-D (joint in 2-D). (geometry with the keys decided, FillDefaults)."""
    from experiment.v7.utils.wall_geometry_v7 import (DEFAULT_RULE_KEYS, FillDefaults, default_layer_relaxation,
                                                      fill_region_closed)
    fill = geometry.lattice_fill
    written = fill.written
    fixed = {"wall_layout": "layered", "hole_fill": True, "fluid_fill": "flush", "fluid_relax": "on"}
    for key in ("wall_layout", "fluid_fill", "fluid_relax"):
        if key in written and getattr(fill, key) != fixed[key]:
            raise ValueError(f"lattice_fill.{key} {getattr(fill, key)}: a mesh's region takes {key} {fixed[key]} only "
                             "(layered walls with round corners, the fluid flush and relaxed)")
    if "layer_corner" in written and fill.layer_corner != "round":
        raise ValueError("lattice_fill.layer_corner sharp: a mesh's layered walls have round corners")
    if fill.layer_count_correction == "on":
        raise ValueError("lattice_fill.layer_count_correction on: not with a mesh")
    alone = not geometry.primitives
    seeding = fill.layer_seeding if "layer_seeding" in written else (
        "structured" if geometry.dimension == 2 and alone else "poisson")
    if seeding == "lattice":
        raise ValueError("lattice_fill.layer_seeding lattice: not with a mesh (structured in 2-D, poisson)")
    relaxation = fill.layer_relaxation if "layer_relaxation" in written else (
        "joint" if seeding == "structured" else default_layer_relaxation(geometry.dimension, seeding))
    resolved = dataclasses.replace(fill, **fixed, layer_corner="round", layer_seeding=seeding,
                                   layer_relaxation=relaxation)
    if "wall_volume" not in written:
        # phase 2 round 7: as the analytic layers' default (wall_geometry_v7.default_wall_volume)
        from experiment.v7.utils.wall_geometry_v7 import default_wall_volume
        resolved = dataclasses.replace(resolved, wall_volume=default_wall_volume(geometry.dimension, "layered", seeding))
        if geometry.mesh.crossing == "samples":
            # round 8: the *_mesh builds (crossing samples) have no switch for the shift's wall volume, which an
            # unwritten wall_shift_volume would follow: their default stays uniform
            resolved = dataclasses.replace(resolved, wall_volume="uniform")
    out = dataclasses.replace(geometry, lattice_fill=resolved)
    closed, margin = fill_region_closed(out, spacing, support, fill.extent_lower, fill.extent_upper)
    if not closed:
        raise ValueError(f"a mesh's region must be closed and full inside the lattice fill's extent (the fluid comes "
                         f"within {margin:.6g} of it): free surfaces and open regions are not supported with a mesh")
    sources = {key: ("case" if key in written else "a mesh's region") for key in DEFAULT_RULE_KEYS}
    layered = {"layer_corner": "round", "layer_seeding": seeding + ("" if "layer_seeding" in written else " (default)"),
               "layer_relaxation": relaxation + ("" if "layer_relaxation" in written else " (default)")}
    return out, FillDefaults(rule=None, rule_description="a mesh's region", values=dict(fixed), sources=sources,
                             closed=closed, margin=margin, layered=layered)


def mesh_lattice_fill(geometry, spacing: float, support: float, lower, upper):
    """wall_geometry_v7.lattice_fill for a mesh's region: the fluid = the fill lattice's points with sigma > 0 (flush),
    the walls = the layered walls on the region (structured: mesh_structured_layers; else wall_layers_v7's generator
    through MeshRegion)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    from experiment.v7.utils.wall_layers_v7 import (LAYER_MAX_ITERATIONS, LayeredWalls, _finish_layers, layer_depths,
                                                    layered_walls)
    fill = geometry.lattice_fill
    rotation = geometry_module.rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
    points = geometry_module.lattice_points(spacing, fill.origin, rotation, lower, upper, geometry.dimension)
    region = MeshRegion(geometry, lower, upper, support, spacing)
    sigma = region.sigma(points)
    fluid = sigma > region.tolerance
    started = time.perf_counter()
    if fill.layer_seeding == "structured":
        depths = layer_depths(spacing, support)
        positions, layers, pieces, structure = mesh_structured_layers(region)
        order = np.argsort(layers, kind="stable")
        record = LayeredWalls(positions=positions[order], layers=layers[order], corner="round",
                              layer_count=int(depths.size), seeds=int(positions.shape[0]), removed_duplicate=0,
                              converged=True, seeding="structured", pieces=pieces[order], structure=structure)
        record.seconds_seed = time.perf_counter() - started
        walls = _finish_layers(region, record, depths, LAYER_MAX_ITERATIONS, geometry_module.LAYERED_LOG, False)
    else:
        walls = layered_walls(region, points, sigma, "round", log=geometry_module.LAYERED_LOG, seeding=fill.layer_seeding,
                              rotation=rotation, relaxation=fill.layer_relaxation)
        # the relaxation stops within LAYER_TOLERANCE of a layer: one more projection puts every wall on its layer
        # (the pair geometry takes sigma_j = -(k + 1/2) dx)
        walls.positions = region.project_to_layer(walls.positions, layer_depths(spacing, support)[walls.layers], "round")
    empty = ~fluid & (sigma >= -region.tolerance)
    return geometry_module.FilledLattice(fluid_positions=points[fluid], wall_positions=walls.positions,
                                         empty_count=int(empty.sum()), empty_positions=points[empty],
                                         spacing=float(spacing), layered=walls)


# ------------------------------------------------------------------------------------------------ the texture
@dataclass
class SignedDistanceGrid:
    """sigma at the points origin + (ix, iy, iz) spacing; values[iz, iy, ix] float32 (one z slice in 2-D)."""
    values: np.ndarray
    origin: np.ndarray
    spacing: float                 # the texel
    layer_spacing: float           # dx
    refine: int                    # spec const 154: 0 none, 1 flagged walls, 2 every pair
    dimension: int
    seconds: float = 0.0
    statistics: dict = field(default_factory=dict)
    crossing: str = "samples"      # round 7: MeshSpec.crossing (normals, hermite, planes: the *_mesh_normal builds)

    @property
    def counts(self) -> np.ndarray:
        return np.array(self.values.shape[::-1], dtype=np.int64)           # (nx, ny, nz)

    @property
    def bytes(self) -> int:
        return int(self.values.size * 4)

    def shader_origin_and_scale(self) -> tuple:
        """(the position of texture coordinate 0, 1 / (texels x texel) per axis): coordinate = (x - origin) scale puts
        grid point i at (i + 1/2) / N, a texel's centre."""
        origin = self.origin - 0.5 * self.spacing
        scale = 1.0 / (self.counts * self.spacing)
        if self.dimension == 2:
            origin[2], scale[2] = 0.0, 1.0
        return origin, scale

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """The texture's value at every point as an exact linear filter gives it (float64 weights, clamped at the
        edge; the device's filter has fewer weight bits)."""
        positions = np.asarray(positions, dtype=np.float64)
        counts = self.counts
        axes = 2 if self.dimension == 2 else 3
        coordinate = (positions[:, :axes] - self.origin[:axes]) / self.spacing
        coordinate = np.clip(coordinate, 0.0, counts[:axes] - 1.0)
        base = np.minimum(np.floor(coordinate).astype(np.int64), np.maximum(counts[:axes] - 2, 0))
        weight = coordinate - base
        values = self.values.astype(np.float64)
        out = np.zeros(positions.shape[0])
        corners = [(0, 0), (1, 0), (0, 1), (1, 1)] if axes == 2 else [
            (dx, dy, dz) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
        for corner in corners:
            index = [np.minimum(base[:, axis] + corner[axis], counts[axis] - 1) for axis in range(axes)]
            factor = np.ones(positions.shape[0])
            for axis in range(axes):
                factor = factor * (weight[:, axis] if corner[axis] else 1.0 - weight[:, axis])
            out += factor * (values[0, index[1], index[0]] if axes == 2 else values[index[2], index[1], index[0]])
        return out

    def curvature_radius(self, positions: np.ndarray) -> np.ndarray:
        """R = 1 / (the largest |principal curvature| of sigma's level set) from the grid's second differences,
        sampled at the points (2-D: 1 / |laplacian|). inf where the second differences vanish."""
        hessian = self.__dict__.get("_hessian")
        axes = 2 if self.dimension == 2 else 3
        if hessian is None:
            values = self.values.astype(np.float64)
            field_axes = (1, 2) if axes == 2 else (0, 1, 2)                 # array axes z, y, x
            order = {0: "z", 1: "y", 2: "x"}
            first = {order[axis]: np.gradient(values, self.spacing, axis=axis) for axis in field_axes}
            hessian = {}
            for axis in field_axes:
                for other in field_axes:
                    if other >= axis:
                        hessian[order[axis] + order[other]] = np.gradient(first[order[axis]], self.spacing, axis=other)
            self.__dict__["_hessian"] = hessian
        def at(name: str) -> np.ndarray:
            key = name if name in hessian else name[::-1]
            return SignedDistanceGrid(values=hessian[key].astype(np.float32), origin=self.origin, spacing=self.spacing,
                                      layer_spacing=self.layer_spacing, refine=0,
                                      dimension=self.dimension).sample(positions)
        if axes == 2:
            curvature = np.abs(at("xx") + at("yy"))
        else:
            matrix = np.empty((np.asarray(positions).shape[0], 3, 3))
            for row, first_name in enumerate("xyz"):
                for column, second_name in enumerate("xyz"):
                    matrix[:, row, column] = at(first_name + second_name)
            curvature = np.abs(np.linalg.eigvalsh(matrix)).max(axis=1)
        return np.where(curvature > 1e-12, 1.0 / np.maximum(curvature, 1e-300), np.inf)


def build_signed_distance_grid(geometry, lower, upper, spacing: float, support: float) -> SignedDistanceGrid:
    """The texture of the geometry's mesh over the box [lower, upper] (the particles' bounding box) widened by
    GRID_MARGIN_TEXELS texels: exact sigma at every grid point (use region: the region's, the mesh cut by the
    primitives; use texture: the mesh's alone)."""
    started = time.perf_counter()
    spec = geometry.mesh
    dimension = geometry.dimension
    texel = spec.texture_spacing * float(spacing)
    lower = np.asarray(lower, dtype=np.float64) - GRID_MARGIN_TEXELS * texel
    upper = np.asarray(upper, dtype=np.float64) + GRID_MARGIN_TEXELS * texel
    origin = np.floor(lower / texel) * texel
    counts = np.ceil((upper - origin) / texel).astype(np.int64) + 1
    if dimension == 2:
        origin[2], counts[2] = 0.0, 1
    axes = [origin[axis] + texel * np.arange(counts[axis]) for axis in range(3)]
    grid_z, grid_y, grid_x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    values = np.empty(points.shape[0])
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    scale = length_scale(geometry, lower, upper)
    for start in range(0, points.shape[0], 1_000_000):
        chunk = points[start:start + 1_000_000]
        if spec.planes_source == "primitives":
            # TEST (round 8): the texture from the primitives' formulas
            from experiment.v7.utils.wall_geometry_v7 import signed_distance
            values[start:start + 1_000_000] = signed_distance(geometry, chunk, reach=support + 2.0 * spacing,
                                                              scale=scale)
        elif spec.use == "region":
            values[start:start + 1_000_000] = region_signed_distance(geometry, chunk, support + 2.0 * spacing, scale)
        else:
            values[start:start + 1_000_000] = mesh_signed_distance(geometry, chunk)
    grid = SignedDistanceGrid(values=values.reshape(int(counts[2]), int(counts[1]), int(counts[0])).astype(np.float32),
                              origin=origin, spacing=texel, layer_spacing=float(spacing),
                              refine=REFINE_MODES.index(spec.refine), dimension=dimension, crossing=spec.crossing)
    grid.seconds = time.perf_counter() - started
    return grid


def wall_layers_and_flags(geometry, grid: SignedDistanceGrid, wall_positions: np.ndarray, wall_depth: np.ndarray,
                          nearest_points: np.ndarray, support: float, spacing: float) -> tuple:
    """(layer k of every wall, its flag, statistics). k = floor(depth / dx) (a layered wall lies at (k + 1/2) dx);
    the flag: closer than h to a feature edge of the mesh, or the radius of curvature at its nearest wall point below
    flag_radius h (the grid's second differences)."""
    spec = geometry.mesh
    surface = spec.surface()
    walls = np.asarray(wall_positions, dtype=np.float64)
    layer_count = int(math.floor(float(support) / float(spacing) - 0.5 + 1e-9)) + 1
    layer = np.clip(np.floor(wall_depth / spacing + 1e-9).astype(np.int64), 0, layer_count - 1)
    off_layer = np.abs(wall_depth - (layer + 0.5) * spacing) / spacing
    if walls.shape[0] and float(off_layer.max()) > LAYER_DEPTH_TOLERANCE:
        raise ValueError(f"the signed-distance pair geometry needs layered walls: a wall lies {float(off_layer.max()):.3f} "
                         f"dx from its layer's depth (limit {LAYER_DEPTH_TOLERANCE} dx); use lattice_fill.wall_layout "
                         "layered")
    if layer_count - 1 > LAYER_MASK:
        raise ValueError(f"{layer_count} wall layers: the record holds {LAYER_MASK + 1}")
    feature_distance = surface.feature_distance(walls, spec.feature_angle_degrees)
    by_feature = feature_distance < float(support)
    radius = grid.curvature_radius(np.asarray(nearest_points, dtype=np.float64))
    by_curvature = radius < spec.flag_radius * float(support)
    # round 7: only crossing samples flags by curvature (its third level); the other crossings read the flag as
    # "within h of a feature edge" (the tangent planes instead of the cubic)
    if spec.crossing != "samples":
        by_curvature = np.zeros_like(by_feature)
    flag = by_feature | by_curvature
    if spec.crossing == "unified":
        # round 8: the unified crossing reads no flag (the bit stays 0; the statistics keep the count by feature)
        flag = np.zeros_like(by_feature)
    # the smooth part, for the R / h check: the second differences reach three texels, so only the walls whose
    # nearest wall point is farther than h + 3 texels from every feature edge (a polygon's flat sides then give inf)
    smooth = surface.feature_distance(np.asarray(nearest_points, dtype=np.float64),
                                      spec.feature_angle_degrees) > float(support) + 3.0 * grid.spacing
    statistics = {"walls": int(walls.shape[0]), "flagged": int(flag.sum()), "flagged_by_feature": int(by_feature.sum()),
                  "flagged_by_curvature_only": int((by_curvature & ~by_feature).sum()),
                  "off_layer_maximum": float(off_layer.max()) if walls.shape[0] else 0.0,
                  "radius_minimum_smooth": float(radius[smooth].min()) if smooth.any() else float("inf"),
                  "layers": layer_count}
    return layer, flag, statistics


def attach_signed_distance(source, geometry, fluid_positions: np.ndarray, wall_depth: np.ndarray, support: float,
                           spacing: float) -> dict:
    """Give a wall source (wall_store_v7.WallSource) the texture of the geometry's mesh: source.sdf = the grid, the
    records' plane-id bits = the layer k and the flag. Returns the statistics (also grid.statistics)."""
    everything = np.concatenate([np.asarray(source.positions, dtype=np.float64),
                                 np.asarray(fluid_positions, dtype=np.float64)])
    grid = build_signed_distance_grid(geometry, everything.min(axis=0), everything.max(axis=0), spacing, support)
    layer, flag, statistics = wall_layers_and_flags(geometry, grid, source.positions, wall_depth, source.nearest_points,
                                                    support, spacing)
    source.plane_ids = (layer.astype(np.uint32) | (flag.astype(np.uint32) * np.uint32(FLAG_BIT))).astype(np.uint32)
    if geometry.mesh.crossing == "unified":
        # round 8: every wall's planes into the record (the 12 bytes of the mirror displacement) and the identity bits
        statistics["planes"] = attach_planes(source, geometry, support, spacing)
    statistics.update({"texels": [int(count) for count in grid.counts], "texel": grid.spacing, "bytes": grid.bytes,
                       "seconds": grid.seconds, "refine": geometry.mesh.refine,
                       "crossing": geometry.mesh.crossing})
    grid.statistics = statistics
    source.sdf = grid
    return statistics


def attach_planes(source, geometry, support: float, spacing: float) -> dict:
    """Round 8 (the unified crossing, wall_planes_v7.py): source.plane_words (N, 3) uint32 = every wall's two planes as
    the record packs them, source.plane_ids |= kappa_j h, the edge bit and the fallback bit. The mirror displacement the
    shader rebuilds from them is checked against source.mirror for every wall; returns the statistics."""
    from experiment.v7.utils import wall_planes_v7
    started = time.perf_counter()
    spec = geometry.mesh
    positions = np.asarray(source.positions, dtype=np.float64)
    if spec.planes_source == "primitives":
        planes = wall_planes_v7.primitive_planes(geometry, positions, support)
    else:
        planes = wall_planes_v7.wall_planes(spec.surface(), positions, support, spec.feature_angle_degrees)
    words, bits = wall_planes_v7.pack_planes(planes, support)
    fallback = np.asarray(source.fallback, dtype=bool)
    bits = bits | np.where(fallback, np.uint32(wall_planes_v7.FALLBACK_BIT), np.uint32(0))
    source.plane_words = words
    source.plane_ids = (source.plane_ids.astype(np.uint32) | bits).astype(np.uint32)
    decoded = wall_planes_v7.unpack_planes(words, source.plane_ids, support, geometry.dimension)
    rebuilt = wall_planes_v7.mirror_from_planes(decoded, fallback)
    difference = np.linalg.norm(rebuilt - np.asarray(source.mirror, dtype=np.float64), axis=1) / float(spacing)
    several = planes["several"]
    limit = wall_planes_v7.MIRROR_TOLERANCE
    cosine = np.clip((decoded["normal_1"] * planes["normal_1"]).sum(axis=1), -1.0, 1.0)
    statistics = {
        "walls": int(positions.shape[0]), "on_edge": int(planes["on_edge"].sum()),
        "second_plane": int((planes["offset_2"] < 0.0).sum()), "several": int(several.sum()),
        "reflex": int(planes["reflex"].sum()), "vertex": int(planes["vertex"].sum()),
        "curvature_support_maximum": float(planes["curvature"].max() * support) if positions.shape[0] else 0.0,
        "decode_normal_radians": float(np.arccos(cosine).max()) if positions.shape[0] else 0.0,
        "decode_offset_over_spacing": float(np.abs(decoded["offset_1"] - planes["offset_1"]).max() / spacing)
        if positions.shape[0] else 0.0,
        "decode_curvature_support": float(np.abs(decoded["curvature"] - planes["curvature"]).max() * support)
        if positions.shape[0] else 0.0,
        "mirror_maximum": float(difference.max()) if positions.shape[0] else 0.0,
        "mirror_maximum_two_faces": float(difference[~several].max()) if (~several).any() else 0.0,
        "mirror_above_tolerance": int((difference > limit).sum()),
        "mirror_above_tolerance_two_faces": int((difference[~several] > limit).sum()),
        "source": spec.planes_source, "seconds": time.perf_counter() - started,
        "several_rows": np.flatnonzero(several).tolist()}
    print(f"[wall_mesh_v7] unified crossing: the planes of {statistics['walls']:,} walls from the {spec.planes_source} "
          f"in {statistics['seconds']:.1f} s; {statistics['on_edge']:,} with the nearest point on a feature edge, "
          f"{statistics['reflex']:,} at an edge that pokes into the fluid (the last crossing), "
          f"{statistics['several']:,} with three or more faces within h ({statistics['vertex']:,} nearest to the "
          f"vertex itself); the mirror displacement rebuilt from the planes differs from the stored one (the mesh's "
          f"nearest point; with smooth normals a curved wall's differs by the facet's turning) by at most "
          f"{statistics['mirror_maximum']:.2e} dx ({statistics['mirror_above_tolerance']:,} walls above {limit:g} dx)",
          flush=True)
    return statistics


# ------------------------------------------------------------------------------------------------ the checks
def mesh_check_rows(geometry, support: float, spacing: float) -> tuple:
    """The start-up check of the mesh: (rows (item, value, requirement, verdict), errors, warnings)."""
    from experiment.v7.utils.wall_geometry_v7 import ACUTE_ANGLE_DEGREES
    spec = geometry.mesh
    surface = spec.surface()
    report = surface.check()
    rows, errors, warnings = [], [], []
    kind = "triangles" if geometry.dimension == 3 else "segments"
    rows.append((f"mesh {kind} / vertices / components", f"{report['elements']:,} / {report['vertices']:,} / "
                 f"{report['components']}", "-", "info"))
    rows.append(("mesh edge length / dx (shortest, longest)", f"{report['edge_minimum'] / spacing:.3g}, "
                 f"{report['edge_maximum'] / spacing:.3g}", "-", "info"))
    closed_text = "closed" if report["closed"] else (f"open: {report['open_edges']} open, "
                                                     f"{report['nonmanifold_edges']} non-manifold")
    rows.append(("mesh closed (every edge in two triangles)" if geometry.dimension == 3
                 else "polyline closed (every vertex in two segments)", closed_text, "closed",
                 "ok" if report["closed"] else "ERROR"))
    if not report["closed"]:
        errors.append(f"the mesh is not closed ({report['open_edges']} open edges, {report['nonmanifold_edges']} "
                      "non-manifold)")
    rows.append(("mesh orientation", "consistent" if report["orientation_consistent"]
                 else f"{report['inconsistent_edges']} inconsistent", "consistent",
                 "ok" if report["orientation_consistent"] else "ERROR"))
    if not report["orientation_consistent"]:
        errors.append(f"the mesh's orientation is not consistent ({report['inconsistent_edges']} edges)")
    rows.append(("mesh degenerate elements", str(report["degenerate"]), "0", "ok" if not report["degenerate"]
                 else "ERROR"))
    if report["degenerate"]:
        errors.append(f"{report['degenerate']} degenerate mesh elements")
    rows.append(("mesh volume (the normals out of the fluid)", f"{report['volume']:.10g}", "> 0",
                 "ok" if report["volume"] > 0.0 else "ERROR"))
    if not report["volume"] > 0.0:
        errors.append(f"the mesh's volume is {report['volume']:.6g}: its normals must point out of the fluid "
                      "(fluid: outside reverses a file)")
    features = surface.feature_edges(spec.feature_angle_degrees)
    angles = np.asarray(features.fluid_angle_degrees, dtype=np.float64)
    name = "feature edges" if geometry.dimension == 3 else "feature vertices"
    if angles.size:
        rows.append((f"{name} (normals differing by > {spec.feature_angle_degrees:g} degrees): count, fluid angle",
                     f"{angles.size:,}, {angles.min():.1f} to {angles.max():.1f} degrees",
                     f">= {ACUTE_ANGLE_DEGREES:g}", "ok" if angles.min() >= ACUTE_ANGLE_DEGREES else "ERROR"))
        if angles.min() < ACUTE_ANGLE_DEGREES:
            errors.append(f"a {name[:-1]} with a fluid angle of {angles.min():.1f} degrees (< {ACUTE_ANGLE_DEGREES:g}): "
                          "acute corners are not supported with a mesh")
        reflex = int((angles > 180.0).sum())
        if reflex:
            # round 9: the unified crossing takes the last of the two planes' crossings there (identity bit 4)
            rows.append((f"{name} where the solid pokes into the fluid (fluid angle > 180 degrees)", f"{reflex:,}", "-",
                         "info" if spec.crossing == "unified" else "WARNING"))
            if spec.crossing != "unified":
                warnings.append(f"{reflex:,} {name} where the solid pokes into the fluid: crossing {spec.crossing} "
                                "takes the first of the two faces' crossings there (crossing unified takes the last)")
    else:
        rows.append((f"{name} (normals differing by > {spec.feature_angle_degrees:g} degrees)", "none", "-", "info"))
    # round 9: a thin wall. The point 2 h behind an element's centroid (less a hair) must still be solid: a wall
    # thinner than 2 h shows a fluid particle the wall particles of its far side
    if len(surface.elements):
        centroids = surface.element_centroids
        behind = centroids + (THIN_WALL_SUPPORTS * float(support) * (1.0 - 1.0e-6)) * surface.element_normals
        if geometry.dimension == 2:
            behind[:, 2] = 0.0
        through = surface.signed_distance(behind) > 0.0
        rows.append((f"wall thickness behind every element (>= {THIN_WALL_SUPPORTS:g} h)",
                     "ok" if not through.any() else f"{int(through.sum()):,} elements with a thinner wall", "0 thinner",
                     "ok" if not through.any() else "ERROR"))
        if through.any():
            place = centroids[int(np.flatnonzero(through)[0])]
            errors.append(f"the wall is thinner than {THIN_WALL_SUPPORTS:g} h behind {int(through.sum()):,} mesh "
                          f"elements (the first at {[round(float(value), 6) for value in place[:geometry.dimension]]}): "
                          "thin walls are not supported")
    return rows, errors, warnings


def curvature_check(statistics: dict, support: float) -> tuple:
    """R / h of the smooth part of the walls (the walls not within h of a feature edge): (row, errors, warnings)."""
    ratio = statistics["radius_minimum_smooth"] / float(support)
    if not math.isfinite(ratio) or ratio > 1.0e3:
        return ("smallest radius of curvature away from feature edges / h", "flat", ">= 1", "ok"), [], []
    verdict = "ok" if ratio >= CURVATURE_WARNING_RATIO else ("WARNING" if ratio >= CURVATURE_ERROR_RATIO else "ERROR")
    row = ("smallest radius of curvature away from feature edges / h (the texture's second differences)",
           f"{ratio:.2f}", f">= {CURVATURE_ERROR_RATIO:g} (warning below {CURVATURE_WARNING_RATIO:g})", verdict)
    errors = [f"R / h = {ratio:.2f} < {CURVATURE_ERROR_RATIO:g} on the mesh"] if verdict == "ERROR" else []
    warnings = [f"R / h = {ratio:.2f} < {CURVATURE_WARNING_RATIO:g} on the mesh"] if verdict == "WARNING" else []
    return row, errors, warnings


# ------------------------------------------------------------------------------------------------ the wall source
def build_mesh_wall_source(geometry, positions: np.ndarray, material_groups: np.ndarray, materials: list,
                           fluid_positions: np.ndarray, smoothing_length: float, dimension: int, spacing: float,
                           rule_set: str, lower, upper, wall_volumes: Optional[np.ndarray] = None):
    """The wall store of a mesh's region (wall_store_v7.build_general_wall_source's counterpart). Kept: the walls with
    -h < sigma < 0. Per wall j: the nearest point x_j of the boundary, the mirror r_j' = 2 x_j - r_j, or x_j when
    the mirror does not lie in the fluid (the fallback); the body of the surface x_j lies on (where surfaces of
    different bodies meet: the one at rest, else the slowest); v_w(x_j) for the output. The primitive table is the
    primitives' (one zero row without any: the pair geometry does not read it)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    from experiment.v7.utils.wall_store_v7 import WALL_STORE_RULE_SETS, WallSource, rule_table
    if rule_set not in WALL_STORE_RULE_SETS:
        raise ValueError(f"numerics.wall_crossing.rule_set: {rule_set!r}, expected one of "
                         f"{', '.join(WALL_STORE_RULE_SETS)}")
    h = float(smoothing_length)
    positions = np.asarray(positions, dtype=np.float32)
    material_groups = np.asarray(material_groups, dtype=np.uint32).copy()
    fluid64 = np.asarray(fluid_positions, dtype=np.float32).astype(np.float64)
    region = MeshRegion(geometry, lower, upper, h, spacing)
    fluid_sigma = region.sigma(fluid64)
    if (fluid_sigma <= 0.0).any():
        bad = fluid64[fluid_sigma <= 0.0]
        raise ValueError(f"mesh geometry: {bad.shape[0]:,} fluid particle(s) not inside the fluid region (first at "
                         f"{bad[0].tolist()}, sigma {float(fluid_sigma[fluid_sigma <= 0.0][0]):.6g})")
    loaded = int(positions.shape[0])
    wall64 = positions.astype(np.float64)
    sigma = region.sigma(wall64)
    if (sigma >= -region.tolerance).any():
        bad = wall64[sigma >= -region.tolerance]
        raise ValueError(f"mesh geometry: {bad.shape[0]:,} wall particle(s) inside the fluid region or on its boundary "
                         f"(first at {bad[0].tolist()})")
    kept = sigma > -h
    positions, material_groups, wall64, sigma = positions[kept], material_groups[kept], wall64[kept], sigma[kept]
    if wall_volumes is not None:
        # phase 2 round 7 (lattice_fill.wall_volume local): the volume of every candidate wall
        wall_volumes = np.asarray(wall_volumes, dtype=np.float64)
        if wall_volumes.shape[0] != loaded:
            raise ValueError(f"mesh geometry: {wall_volumes.shape[0]:,} wall volumes for {loaded:,} walls")
        wall_volumes = wall_volumes[kept]
    detail = region.nearest_detail(wall64)
    nearest = detail["points"]
    mirror_point = 2.0 * nearest - wall64
    fallback = region.sigma(mirror_point) <= region.tolerance
    mirror_point[fallback] = nearest[fallback]
    body_ids = detail["body"].astype(np.uint32)
    if int(body_ids.max(initial=0)) >= len(geometry.bodies):
        raise ValueError(f"mesh geometry: a mesh element's body {int(body_ids.max())} is not a row of geometry.bodies "
                         f"({len(geometry.bodies)} rows)")
    masses = np.empty(positions.shape[0], dtype=np.float32)
    densities = np.empty(positions.shape[0], dtype=np.float32)
    for group in np.unique(material_groups):
        material = materials[int(group)]
        rows = material_groups == group
        masses[rows] = np.float32(material.rest_density * material.volume)
        densities[rows] = np.float32(material.rest_density)
    if wall_volumes is not None:
        masses = (densities.astype(np.float64) * wall_volumes).astype(np.float32)
    planes = (geometry_module.primitive_table(geometry) if geometry.primitives
              else np.zeros((1, 8), dtype=np.float32))
    check = geometry_module.GeometryCheck()
    check.rows.append(("walls with the nearest-point fallback (the mirror not in the fluid)", f"{int(fallback.sum()):,}",
                       "-", "info"))
    check.rows.append(("walls where surfaces of different bodies meet", f"{int(detail['junction'].sum()):,}", "-",
                       "info"))
    if region.unresolved:
        check.warnings.append(f"{region.unresolved:,} nearest points without a feasible candidate (a mesh meeting a "
                              "primitive along an edge: the nearer surface's point was taken)")
    check.fallback_positions = wall64[fallback]
    source = WallSource(positions=positions, volumes=(masses / densities).astype(np.float32),
                        plane_ids=np.zeros(positions.shape[0], dtype=np.uint32), body_ids=body_ids,
                        wall_material_ids=np.full(positions.shape[0], WALL_STORE_RULE_SETS.index(rule_set),
                                                  dtype=np.uint32),
                        material_groups=material_groups,
                        velocities=geometry_module.body_velocity(geometry, body_ids, nearest).astype(np.float32),
                        masses=masses, densities=densities, planes=planes,
                        bodies=geometry_module.body_table(geometry), rules=rule_table(), loaded_count=loaded,
                        discarded_count=loaded - int(kept.sum()), rule_set=rule_set, smoothing_length=h,
                        dimension=int(dimension), mirror=(wall64 - mirror_point).astype(np.float32),
                        nearest_points=nearest, fallback=fallback, geometry_check=check)
    return source, -sigma
