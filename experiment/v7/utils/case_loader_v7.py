"""
case_loader_v7.py — load a YAML case + OBJ vertex files into CaseV7.

V5 isolation: minimal self-contained loader; does NOT import utils/sph/.
Replicates the bare-minimum subset of utils/sph/case.py that V5 needs:

  - Parse case.yaml (physics / numerics / capacities / geometry / materials)
  - Parse material YAML library (resolve material names → MaterialParameter)
  - Parse OBJ vertex lines (`v x y z`) for each particle source + frame
  - Compute grid origin / dimension from frame.obj bbox via the same anchoring
    rule as V0 (bbox.min at voxel (0,0,0) center; dim = floor(span/h+0.5)+1)
  - Compose CaseV7 ready to hand to SphSimulatorV7

What is NOT replicated:
  - Closest-packing self-check (V0 case.py has it; V5 trusts caller)
  - Per-source mask filtering (Phase 4 introduces this for multi-GPU)
  - Schema version validation (V5 reads schema_version: 2 directly)
  - INLET / ROTOR kind handling (V1 cavity has none)
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib

import numpy as np
import yaml

from experiment.v7.utils.case_v7 import (
    CaseV7,
    Capacities,
    GhostGridParams,
    GridLayout,
    InitialParticles,
    MICROPOLAR_INITIAL_CHOICES,
    MICROPOLAR_WALL_CHOICES,
    MICROPOLAR_READOUT_MAXIMUM_BODIES,
    KIND_BOUNDARY,
    KIND_FLUID,
    KIND_INLET,
    KIND_ROTOR,
    MaterialParameter,
    NumericsConstants,
    PhysicsConstants,
    SHIFT_CORRECTION_CHOICES,
    TransportConfig,
    WALL_BOUNDARY_CHOICES,
)
from experiment.v7.utils.volume_constraint_v7 import parse_volume_constraint_settings
from experiment.v7.utils.wall_crossing_v7 import (
    describe_wall_crossing,
    parse_wall_crossing_settings,
    resolve_general_geometry_box,
    resolve_wall_crossing_box,
)
from experiment.v7.utils.wall_store_v7 import build_wall_source, describe_wall_source


_KIND_NAME_TO_ID = {
    "fluid": KIND_FLUID,
    "boundary": KIND_BOUNDARY,
    "inlet": KIND_INLET,
    "rotor": KIND_ROTOR,
}


# ============================================================================
# OBJ vertex parser
# ============================================================================

def _parse_obj_vertices(path: pathlib.Path) -> np.ndarray:
    """Return (N, 3) float32 array of `v x y z` lines, ignoring everything else."""
    vertices: list[tuple[float, float, float]] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            hash_pos = raw_line.find("#")
            if hash_pos != -1:
                raw_line = raw_line[:hash_pos]
            tokens = raw_line.split()
            if not tokens or tokens[0] != "v":
                continue
            if len(tokens) < 4:
                continue
            vertices.append((float(tokens[1]), float(tokens[2]), float(tokens[3])))
    if not vertices:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(vertices, dtype=np.float32)


def _load_particle_positions(path: pathlib.Path) -> np.ndarray:
    """(N, 3) float32 positions of one particle source: the 'v' lines of an .obj, or an .npy array of shape
    (N, 3) - a text file of ten million lines takes about a minute to parse, the array loads at once."""
    if path.suffix.lower() == ".npy":
        positions = np.load(path)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"{path}: expected an (N, 3) array, got {positions.shape}")
        return np.ascontiguousarray(positions, dtype=np.float32)
    return _parse_obj_vertices(path)


# ============================================================================
# Grid derivation (matches utils/sph/grid.py)
# ============================================================================

def _compute_grid(bbox_min: np.ndarray, bbox_max: np.ndarray,
                  h: float, dimension: int) -> tuple[tuple[float, float, float],
                                                    tuple[int, int, int]]:
    """Anchor voxel (0,0,0) at bbox_min and size the grid to enclose bbox_max.

    Conventions:
      - origin = bbox_min - 0.5·h shifts origin half a voxel "below" so that
        bbox_min sits at the CENTER of voxel (0,0,0) (not its corner).
      - dims uses round-then-+1: round(span/h) gives the number of voxel-
        spacings between min and max centers; +1 converts spacings → voxel
        count (e.g. span=0 → 1 voxel, span=h → 2 voxels).
      - 2D: collapse z to a single voxel layer so dim_z = 1.
    """
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)
    if dimension == 2:
        bbox_min = bbox_min.copy()
        bbox_max = bbox_max.copy()
        bbox_min[2] = 0.0
        bbox_max[2] = 0.0
    origin = bbox_min - 0.5 * h
    span = bbox_max - bbox_min
    dims = np.floor(span / h + 0.5).astype(int) + 1
    return (tuple(float(o) for o in origin),
            tuple(int(d) for d in dims))


# Grid origin off the particle layers (2026-11-19, report sections 21-22). A layer of particles lying on a voxel
# boundary is binned by float32 rounding, so the layer splits between two voxel columns; on a slab cut that sends a
# whole layer across the cut in the first step (section 20). Per axis, when the smallest distance of an initial
# particle to a voxel boundary is below numerics.grid_boundary_clearance_minimum particle spacings (default
# GRID_BOUNDARY_CLEARANCE_MINIMUM; float32 binning errs by ~1e-4 dx, section 22 lowered the default from 0.25 so
# that the 2-D cavities, 0.1 dx clear, keep their grid), the origin moves in the negative direction by the shift in
# (0, GRID_ORIGIN_SHIFT_MAXIMUM] spacings that makes that distance largest (the first of GRID_ORIGIN_SHIFT_CANDIDATES
# evenly spaced candidates, so the smallest shift on a tie). Other axes keep the origin.
GRID_BOUNDARY_CLEARANCE_MINIMUM = 0.05       # particle spacings (case.yaml numerics.grid_boundary_clearance_minimum)
GRID_ORIGIN_SHIFT_MAXIMUM = 0.5              # particle spacings
GRID_ORIGIN_SHIFT_CANDIDATES = 200
# The report of the most recent load_case_v7 call (per axis: clearance before / after in spacings, shift in spacings,
# voxels added); diagnostics only, nothing in the solver reads it.
LAST_GRID_PLACEMENT: dict = {}
# general geometry: the last lattice fill (empty lattice points, counts) and the last wall store's report (the geometry
# check, the fluid volume against the region's), for the tools
LAST_LATTICE_FILL: dict = {}
LAST_GENERAL_GEOMETRY: dict = {}
# the geometry check's two hard conditions warn only (also numerics.wall_crossing.geometry.allow_unresolved; the run
# tools' --allow-unresolved sets this variable)
ALLOW_UNRESOLVED_ENVIRONMENT = "V7_WALL_GEOMETRY_ALLOW_UNRESOLVED"


def _grid_boundary_clearance(coordinates: np.ndarray, origin_coordinate: float, h: float) -> float:
    """Smallest distance of the given coordinates (one axis, float64) to a voxel boundary origin + k h."""
    relative = (coordinates - origin_coordinate) / h
    return float(np.min(np.abs(relative - np.round(relative)))) * h


def _place_grid_origin(bbox_min: np.ndarray, bbox_max: np.ndarray, positions: np.ndarray, h: float,
                       particle_spacing: float, dimension: int,
                       clearance_minimum: float = GRID_BOUNDARY_CLEARANCE_MINIMUM
                       ) -> tuple[tuple[float, float, float], tuple[int, int, int], dict]:
    """_compute_grid, then per active axis the origin moved off the particle layers (see the constants above).
    The clearance is measured on every initial particle (fluid and walls). After a shift the grid must still hold
    every particle and the frame bounding box: [origin, origin + dims h) on that axis, else one voxel is added. An
    axis without a shift keeps _compute_grid's origin and voxel count exactly."""
    origin_tuple, dims_tuple = _compute_grid(bbox_min, bbox_max, h, dimension)
    origin = list(origin_tuple)
    dims = list(dims_tuple)
    report = {"particle_spacing": float(particle_spacing), "smoothing_length": float(h),
              "clearance_minimum": float(clearance_minimum),
              "origin_before": list(origin_tuple), "dims_before": list(dims_tuple), "axes": {}}
    for axis in range(3 if dimension == 3 else 2):
        coordinates = np.unique(np.asarray(positions[:, axis], dtype=np.float64))
        before = _grid_boundary_clearance(coordinates, origin[axis], h)
        shift = 0.0
        after = before
        if before < clearance_minimum * particle_spacing:
            candidates = (np.arange(1, GRID_ORIGIN_SHIFT_CANDIDATES + 1) / GRID_ORIGIN_SHIFT_CANDIDATES
                          * GRID_ORIGIN_SHIFT_MAXIMUM * particle_spacing)
            clearances = np.array([_grid_boundary_clearance(coordinates, origin[axis] - candidate, h)
                                   for candidate in candidates])
            best = int(np.argmax(clearances))
            shift = float(candidates[best])
            after = float(clearances[best])
            origin[axis] -= shift
        added = 0
        if shift > 0.0:          # an axis that keeps its origin keeps its voxel count too
            highest = max(float(coordinates.max()), float(np.asarray(bbox_max, dtype=np.float64)[axis]))
            while highest >= origin[axis] + dims[axis] * h:
                dims[axis] += 1
                added += 1
        report["axes"]["xyz"[axis]] = {"clearance_before": before / particle_spacing,
                                       "clearance_after": after / particle_spacing,
                                       "shift": shift / particle_spacing, "voxels_added": added}
    report["origin_after"] = [float(value) for value in origin]
    report["dims_after"] = [int(value) for value in dims]
    return (tuple(float(value) for value in origin), tuple(int(value) for value in dims), report)


def describe_grid_placement(report: dict) -> list[str]:
    """The three lines load_case_v7 prints: the clearance before and after (in particle spacings) and the shift."""
    axes = report["axes"]
    return ["[case_loader_v7] grid boundary clearance before (particle spacings): "
            + "  ".join(f"{axis} {item['clearance_before']:.4f}" for axis, item in axes.items()),
            "[case_loader_v7] grid boundary clearance after  (particle spacings): "
            + "  ".join(f"{axis} {item['clearance_after']:.4f}" for axis, item in axes.items()),
            f"[case_loader_v7] grid origin shift delta (particle spacings, negative direction; moved below "
            f"{report['clearance_minimum']:g}): "
            + "  ".join(f"{axis} {item['shift']:.4f}" + (f" (+{item['voxels_added']} voxel)" if item["voxels_added"]
                                                        else "") for axis, item in axes.items())]


# ============================================================================
# Particle volume calibration (ported from utils/sph/case.py:74-193)
# ============================================================================

def _calibrate_particle_volume(
    h: float,
    particle_radius: float,
    dimension: int,
    lattice: str,
) -> float:
    """SPH partition-of-unity volume: V = 1 / Σ_{j≠i} W(r_ij).

    ``correction.comp`` accumulates ``Σ_{j != i} V_j · W(r_ij)`` (self excluded
    via ``if (neighbor == self) continue``). For an interior particle on a
    regular lattice with spacing dx = 2·particle_radius and uniform V_j = V,
    setting V = 1 / Σ W(r_j) makes interior ``kernel_sum`` land on 1.0 in the
    bulk — the partition-of-unity property the KGC correction and δ-SPH
    diffusion both assume.

    ``lattice`` must match the preprocessor's particle layout:
      - ``"grid"``: Cartesian (square 2D / simple cubic 3D), spacing dx.
                    Blender uniform-mesh export defaults to this.
      - ``"hex"`` : 2D hex close packing / 3D FCC, nearest-neighbor distance dx.
    """
    if lattice not in ("grid", "hex"):
        raise ValueError(f"lattice must be 'grid' or 'hex', got {lattice!r}")

    diameter = 2.0 * particle_radius
    if dimension == 2:
        coefficient = 9.0 / (math.pi * h * h)
    else:
        coefficient = 495.0 / (32.0 * math.pi * h * h * h)

    def kernel_W(distance: float) -> float:
        q = distance / h
        if q >= 1.0:
            return 0.0
        one_minus_q = 1.0 - q
        return (
            coefficient
            * (one_minus_q ** 6)
            * ((35.0 / 3.0) * q * q + 6.0 * q + 1.0)
        )

    kernel_sum = 0.0

    if lattice == "grid":
        n_max = int(math.ceil(h / diameter))
        if dimension == 2:
            for i in range(-n_max, n_max + 1):
                for j in range(-n_max, n_max + 1):
                    if i == 0 and j == 0:
                        continue                       # self excluded
                    r = math.sqrt((i * diameter) ** 2 + (j * diameter) ** 2)
                    kernel_sum += kernel_W(r)
        else:
            for i in range(-n_max, n_max + 1):
                for j in range(-n_max, n_max + 1):
                    for k in range(-n_max, n_max + 1):
                        if i == 0 and j == 0 and k == 0:
                            continue
                        r = math.sqrt(
                            (i * diameter) ** 2
                            + (j * diameter) ** 2
                            + (k * diameter) ** 2
                        )
                        kernel_sum += kernel_W(r)

    else:  # lattice == "hex"
        if dimension == 2:
            # Hex 2D primitive vectors:
            #   a1 = (dx, 0)
            #   a2 = (dx/2, dx·√3/2)
            # Each interior particle sees 6 nearest neighbors at dx.
            n_iter = int(math.ceil(h / diameter)) + 2     # +2 buffer for skew
            sqrt3_half = math.sqrt(3.0) * 0.5
            for i in range(-2 * n_iter, 2 * n_iter + 1):
                for j in range(-2 * n_iter, 2 * n_iter + 1):
                    if i == 0 and j == 0:
                        continue
                    x = i * diameter + j * diameter * 0.5
                    y = j * diameter * sqrt3_half
                    r = math.sqrt(x * x + y * y)
                    kernel_sum += kernel_W(r)
        else:
            # FCC 3D: 4 atoms per cubic supercell of side a = dx·√2 — gives
            # 12 nearest neighbors at distance dx for each atom.
            a = diameter * math.sqrt(2.0)
            n_iter = int(math.ceil(h / a)) + 2
            basis = (
                (0.0,     0.0,     0.0),
                (a * 0.5, a * 0.5, 0.0),
                (a * 0.5, 0.0,     a * 0.5),
                (0.0,     a * 0.5, a * 0.5),
            )
            for ci in range(-n_iter, n_iter + 1):
                for cj in range(-n_iter, n_iter + 1):
                    for ck in range(-n_iter, n_iter + 1):
                        for (bx, by, bz) in basis:
                            if (ci == 0 and cj == 0 and ck == 0
                                    and bx == 0.0 and by == 0.0 and bz == 0.0):
                                continue
                            x = ci * a + bx
                            y = cj * a + by
                            z = ck * a + bz
                            r = math.sqrt(x * x + y * y + z * z)
                            kernel_sum += kernel_W(r)

    if kernel_sum <= 0:
        raise ValueError(
            f"calibration failed: kernel_sum={kernel_sum} for "
            f"h={h}, dx={diameter}, dim={dimension}, lattice={lattice!r}")
    return 1.0 / kernel_sum


# ============================================================================
# Material library resolution
# ============================================================================

def _resolve_materials(
    library: dict,
    used_names: list[str],            # in order of first appearance in case.yaml
    physics_h: float,
    speed_of_sound: float,
    power: float,
    particle_radius: float,
    dimension: int,
    lattice: str,
    calibrate_volume: bool,
) -> list[MaterialParameter]:
    """For each name in used_names, build a MaterialParameter at group_id = index.

    Derived fields (not in YAML):
      eos_constant     = c0² · rest_density / power
      smoothing_length = global h (per-material spacing is a future feature;
                                   version TBD)
      radius           = global particle_radius
      volume           = partition-of-unity calibrated (1 / Σ W on the
                         requested lattice) when calibrate_volume=True; else
                         naive (2·radius)^dimension. See
                         _calibrate_particle_volume.
    """
    result: list[MaterialParameter] = []
    for name in used_names:
        if name not in library:
            raise KeyError(f"material {name!r} not in library")
        spec = library[name]
        kind_name = spec["kind"]
        if kind_name not in _KIND_NAME_TO_ID:
            raise ValueError(f"material {name!r} has unknown kind: {kind_name}")
        kind = _KIND_NAME_TO_ID[kind_name]
        rest_density = float(spec["rest_density"])
        viscosity = float(spec.get("viscosity", 0.0))
        eos_constant = speed_of_sound ** 2 * rest_density / power
        if calibrate_volume:
            volume = _calibrate_particle_volume(
                physics_h, particle_radius, dimension, lattice)
        else:
            diameter = 2.0 * particle_radius
            volume = diameter ** dimension
        initial_velocity = tuple(spec.get("initial_velocity", [0.0, 0.0, 0.0]))
        result.append(MaterialParameter(
            kind=kind,
            rest_density=rest_density,
            viscosity=viscosity,
            eos_constant=eos_constant,
            smoothing_length=physics_h,
            radius=particle_radius,
            volume=volume,
            rotor_angular_velocity=float(spec.get("rotor_angular_velocity", 0.0)),
            # micropolar (physics.micropolar): nu_t and xi; without the terms the two slots are never read
            viscosity_transfer=float(spec.get("viscosity_transfer", 0.0)),
            viscosity_rotation=float(spec.get("viscosity_rotation", 0.0)),
            initial_velocity=(float(initial_velocity[0]),
                              float(initial_velocity[1]),
                              float(initial_velocity[2])),
        ))
    return result


# ============================================================================
# Micropolar terms (physics.micropolar; shaders/micropolar.glsl, claude/micropolar_crossing_report.md)
# ============================================================================

# K dx^2 / nu of the first fluid layer beside a crossing wall (chapter 5: about 11.5 at the floor of the distance,
# 3.5 in the interior). The explicit step is stable for K dt < 2; the angular diffusion has the same operator and the
# same wall rule, so the same factor.
MICROPOLAR_WALL_STIFFNESS = 11.5
MICROPOLAR_STEP_NUMBER_LIMIT = 2.0
MICROPOLAR_STEP_NUMBER_WARNING = 1.4


def micropolar_coefficient_report(material_name: str, viscosity: float, viscosity_transfer: float,
                                  viscosity_rotation: float, micro_inertia: float, timestep: float,
                                  particle_spacing: float) -> dict:
    """The micropolar coefficients of one fluid material in float64: c = nu + nu_t, Eringen's groups (kappa / mu,
    the coupling number N_c, the length l) and the two explicit step numbers beside a wall,

        N_visc = 11.5 nu dt / dx^2,      N_ang = dt (11.5 xi / (Theta dx^2) + 2 c / Theta).

    Raises on c < 0, xi < 0, Theta <= 0 and on a step number above MICROPOLAR_STEP_NUMBER_LIMIT; one above
    MICROPOLAR_STEP_NUMBER_WARNING is listed in "warnings". dt is the acoustic step and is not changed here."""
    coupling = viscosity + viscosity_transfer
    if micro_inertia <= 0.0:
        raise ValueError(f"physics.micropolar.micro_inertia = {micro_inertia}: Theta must be > 0")
    if coupling < 0.0:
        raise ValueError(f"material {material_name!r}: c = viscosity + viscosity_transfer = {coupling} < 0")
    if viscosity_rotation < 0.0:
        raise ValueError(f"material {material_name!r}: viscosity_rotation = {viscosity_rotation} < 0")
    length_squared = (viscosity_rotation * viscosity / (coupling * (2.0 * viscosity - coupling))
                      if coupling * (2.0 * viscosity - coupling) > 0.0 else None)
    coupling_number_squared = coupling / (2.0 * viscosity - coupling) if 2.0 * viscosity > coupling else None
    report = {
        "material": material_name, "viscosity": viscosity, "viscosity_transfer": viscosity_transfer,
        "coupling_coefficient": coupling, "viscosity_rotation": viscosity_rotation, "micro_inertia": micro_inertia,
        # Eringen: mu + kappa = rho nu, kappa = rho c, gamma = rho xi, j = Theta
        "eringen_kappa_over_mu": coupling / (viscosity - coupling) if viscosity > coupling else None,
        "coupling_number": coupling_number_squared ** 0.5 if coupling_number_squared is not None else None,
        "characteristic_length": length_squared ** 0.5 if length_squared is not None else None,
        "characteristic_length_over_spacing": (length_squared ** 0.5 / particle_spacing
                                               if length_squared is not None else None),
        "admissible": 0.0 <= coupling <= 2.0 * viscosity,
        "step_numbers": {
            "viscous": MICROPOLAR_WALL_STIFFNESS * viscosity * timestep / particle_spacing ** 2,
            "angular": timestep * (MICROPOLAR_WALL_STIFFNESS * viscosity_rotation
                                   / (micro_inertia * particle_spacing ** 2) + 2.0 * coupling / micro_inertia),
        },
    }
    report["warnings"] = [name for name, value in report["step_numbers"].items()
                          if value > MICROPOLAR_STEP_NUMBER_WARNING]
    refused = {name: value for name, value in report["step_numbers"].items() if value > MICROPOLAR_STEP_NUMBER_LIMIT}
    if refused:
        raise ValueError(
            f"material {material_name!r}: the explicit step beside a wall is unstable: "
            + ", ".join(f"N_{name} = {value:.4g}" for name, value in refused.items())
            + f" > {MICROPOLAR_STEP_NUMBER_LIMIT:g} (N_visc = {MICROPOLAR_WALL_STIFFNESS:g} nu dt/dx^2, N_ang = dt "
              f"({MICROPOLAR_WALL_STIFFNESS:g} xi/(Theta dx^2) + 2 c/Theta)); lower the time step (physics.cfl)")
    return report


def _print_micropolar_report(report: dict) -> None:
    def text(value) -> str:
        return "undefined" if value is None else f"{value:.6g}"
    print(f"[case_loader_v7] micropolar, material {report['material']}: nu = {report['viscosity']:.6g}, "
          f"nu_t = {report['viscosity_transfer']:.6g}, c = nu + nu_t = {report['coupling_coefficient']:.6g} m^2/s, "
          f"xi = {report['viscosity_rotation']:.6g} m^4/s, Theta = {report['micro_inertia']:.6g} m^2")
    print(f"[case_loader_v7]   Eringen: kappa/mu = c/(nu - c) = {text(report['eringen_kappa_over_mu'])}, "
          f"N_c = sqrt(c/(2 nu - c)) = {text(report['coupling_number'])}, "
          f"l = sqrt(xi nu/(c (2 nu - c))) = {text(report['characteristic_length'])} m = "
          f"{text(report['characteristic_length_over_spacing'])} dx"
          + ("" if report["admissible"] else "; c > 2 nu: OUTSIDE the admissible range"))
    numbers = report["step_numbers"]
    print(f"[case_loader_v7]   step numbers beside a wall: N_visc = {MICROPOLAR_WALL_STIFFNESS:g} nu dt/dx^2 = "
          f"{numbers['viscous']:.4g}, N_ang = dt ({MICROPOLAR_WALL_STIFFNESS:g} xi/(Theta dx^2) + 2 c/Theta) = "
          f"{numbers['angular']:.4g} (limit {MICROPOLAR_STEP_NUMBER_LIMIT:g})", flush=True)
    for name in report["warnings"]:
        print(f"[case_loader_v7]   WARNING: N_{name} = {numbers[name]:.4g} is above "
              f"{MICROPOLAR_STEP_NUMBER_WARNING:g}", flush=True)


# ============================================================================
# Public loader
# ============================================================================

DEFRAG_ORDER_CHOICES = ("prefix", "atomic")     # case.yaml numerics.defrag_order (E9, 2026-10-27)


def _defrag_order_is_prefix(numerics_mapping: dict, case_path: pathlib.Path) -> bool:
    """numerics.defrag_order: "prefix" (default since E9: the host scan of utils/defrag_prefix.py + defrag.comp's
    prefix branch, pid order = voxel-id order) or "atomic" (the pre-E9 atomicAdd arrival order, kept for A/B runs).
    The legacy key use_prefix_sum_defrag is ignored: the generators wrote 'false' into every case before 2026-10-27
    without anybody choosing it, and 'true' never had a producer of voxel_base_offset (the switch alone leaves the
    buffer unwritten and the alive count 0)."""
    order = str(numerics_mapping.get("defrag_order", "prefix"))
    if order not in DEFRAG_ORDER_CHOICES:
        raise ValueError(f"numerics.defrag_order: {order!r}, expected one of {', '.join(DEFRAG_ORDER_CHOICES)}")
    if "use_prefix_sum_defrag" in numerics_mapping:
        print(f"[case_loader_v7] {case_path.parent.name}: numerics.use_prefix_sum_defrag is a legacy key and is ignored "
              f"(defrag_order = {order}; set numerics.defrag_order to choose)", flush=True)
    return order == "prefix"


def _build_general_wall_store(wall_geometry, positions, is_wall, material_group, materials, material_name_to_group,
                              h, dimension, settings, particle_radius, lattice_fill, wall_volumes=None):
    """General geometry: the wall store (wall_store_v7.build_general_wall_source), the geometry check (printed; its
    hard conditions stop the load unless allowed) and the fluid volume against the region's (printed)."""
    from experiment.v7.utils.wall_geometry_v7 import length_scale, region_volume
    from experiment.v7.utils.wall_store_v7 import build_general_wall_source
    if wall_geometry.mesh is not None:
        # phase 2 round 6 (triangle meshes): the mesh's wall store and / or the signed-distance texture
        return _build_mesh_wall_store(wall_geometry, positions, is_wall, material_group, materials,
                                      material_name_to_group, h, dimension, settings, particle_radius, lattice_fill,
                                      wall_volumes=wall_volumes)
    by_primitive = None
    if lattice_fill is not None:
        by_primitive = {index: material_name_to_group[primitive.material]
                        for index, primitive in enumerate(wall_geometry.primitives) if primitive.material}
        lower, upper = lattice_fill.extent_lower, lattice_fill.extent_upper
    else:
        lower = positions.min(axis=0).astype(np.float64)
        upper = positions.max(axis=0).astype(np.float64)
    scale = length_scale(wall_geometry, lower, upper)
    source = build_general_wall_source(wall_geometry, positions[is_wall], material_group[is_wall], materials,
                                       positions[~is_wall], h, dimension, rule_set=settings.rule_set, scale=scale,
                                       wall_material_by_primitive=by_primitive,
                                       walls_on_boundary=(lattice_fill is not None
                                                          and lattice_fill.boundary_points == "wall"),
                                       wall_volumes=wall_volumes)
    check = source.geometry_check
    print("[case_loader_v7] " + check.text().replace("\n", "\n[case_loader_v7] "), flush=True)
    allowed = wall_geometry.allow_unresolved or os.environ.get(ALLOW_UNRESOLVED_ENVIRONMENT, "0") == "1"
    if check.errors and not allowed:
        raise ValueError("general geometry check failed (pass --allow-unresolved, or set "
                         "numerics.wall_crossing.geometry.allow_unresolved, to run anyway): " + "; ".join(check.errors))
    # the fluid's volume as the lattice gives it, N dx^D (the solver's particle volume is the material's, the
    # partition-of-unity calibrated 1 / sum W of physics.calibrate_volume, as on the box), against the region's
    spacing = 2.0 * float(particle_radius)
    fluid_count = int((~is_wall).sum())
    fluid_volume = fluid_count * spacing ** int(dimension)
    volume, volume_error = region_volume(wall_geometry, lower, upper)
    LAST_GENERAL_GEOMETRY.clear()
    LAST_GENERAL_GEOMETRY.update({"check": check, "fluid_volume": fluid_volume, "fluid_count": fluid_count,
                                  "region_volume": volume, "region_volume_error": volume_error, "scale": scale,
                                  "fallback_count": int(source.fallback.sum()), "walls": source.count})
    print(f"[case_loader_v7] general geometry: fluid volume N dx^D = {fluid_count:,} x {spacing:g}^{dimension} = "
          f"{fluid_volume:.10g} against the region's {volume:.10g} (+- {volume_error:.1g}, exact chords): "
          f"{100.0 * (fluid_volume - volume) / volume:+.4f} %"
          + ("; DIAGNOSTIC: the geometry check failed and was allowed" if check.errors else ""), flush=True)
    return source


def _build_mesh_wall_store(wall_geometry, positions, is_wall, material_group, materials, material_name_to_group,
                           h, dimension, settings, particle_radius, lattice_fill, wall_volumes=None):
    """General geometry phase 2 round 6 (triangle meshes, utils/wall_mesh_v7.py). mesh.use region: the wall store of
    the mesh's region (build_mesh_wall_source); mesh.use texture (DIAGNOSTIC): the primitives' wall store as without a
    mesh. Both: the mesh's start-up check, the signed-distance grid (source.sdf) and every wall's layer and flag in
    the records' plane-id bits; the checks printed, their errors stop the load unless allowed."""
    from experiment.v7.utils import wall_mesh_v7
    from experiment.v7.utils.wall_geometry_v7 import length_scale, region_volume, signed_distance
    from experiment.v7.utils.wall_store_v7 import build_general_wall_source
    spacing = 2.0 * float(particle_radius)
    if lattice_fill is not None:
        lower, upper = lattice_fill.extent_lower, lattice_fill.extent_upper
    else:
        lower = positions.min(axis=0).astype(np.float64)
        upper = positions.max(axis=0).astype(np.float64)
    scale = length_scale(wall_geometry, lower, upper)
    mesh_rows, mesh_errors, mesh_warnings = wall_mesh_v7.mesh_check_rows(wall_geometry, h, spacing)
    if mesh_errors:
        # a broken mesh has no signed distance: stop before anything is built from it
        raise ValueError("mesh check failed: " + "; ".join(mesh_errors))
    if wall_geometry.mesh_region:
        source, wall_depth = wall_mesh_v7.build_mesh_wall_source(
            wall_geometry, positions[is_wall], material_group[is_wall], materials, positions[~is_wall], h, dimension,
            spacing, settings.rule_set, lower, upper, wall_volumes=wall_volumes)
        volume, method, relative_error = wall_mesh_v7.mesh_region_volume(wall_geometry, lower, upper, spacing, h)
        volume_error = relative_error * abs(volume)
    else:
        by_primitive = None
        if lattice_fill is not None:
            by_primitive = {index: material_name_to_group[primitive.material]
                            for index, primitive in enumerate(wall_geometry.primitives) if primitive.material}
        source = build_general_wall_source(wall_geometry, positions[is_wall], material_group[is_wall], materials,
                                           positions[~is_wall], h, dimension, rule_set=settings.rule_set, scale=scale,
                                           wall_material_by_primitive=by_primitive,
                                           walls_on_boundary=(lattice_fill is not None
                                                              and lattice_fill.boundary_points == "wall"),
                                           wall_volumes=wall_volumes)
        wall_depth = -signed_distance(wall_geometry, source.positions.astype(np.float64), reach=h, scale=scale)
        volume, volume_error = region_volume(wall_geometry, lower, upper)
        method = "exact chords"
    statistics = wall_mesh_v7.attach_signed_distance(source, wall_geometry, positions[~is_wall], wall_depth, h, spacing)
    curvature_row, curvature_errors, curvature_warnings = wall_mesh_v7.curvature_check(statistics, h)
    check = source.geometry_check
    check.rows = list(mesh_rows) + [curvature_row] + list(check.rows)
    check.errors = list(check.errors) + curvature_errors
    check.warnings = list(check.warnings) + mesh_warnings + curvature_warnings
    print("[case_loader_v7] " + check.text().replace("\n", "\n[case_loader_v7] "), flush=True)
    allowed = wall_geometry.allow_unresolved or os.environ.get(ALLOW_UNRESOLVED_ENVIRONMENT, "0") == "1"
    if check.errors and not allowed:
        raise ValueError("general geometry check failed (pass --allow-unresolved, or set "
                         "numerics.wall_crossing.geometry.allow_unresolved, to run anyway): " + "; ".join(check.errors))
    texels = statistics["texels"]
    print(f"[case_loader_v7] mesh ({wall_geometry.mesh.use}): signed-distance texture {texels[0]} x {texels[1]} x "
          f"{texels[2]} texels of {statistics['texel']:g} ({statistics['bytes'] / 2 ** 20:.2f} MiB, "
          f"{statistics['seconds']:.1f} s), "
          + (f"refine {statistics['refine']}" if wall_geometry.mesh.crossing == "samples"
             else f"crossing {wall_geometry.mesh.crossing}")
          + f"; {statistics['layers']} wall layers; {statistics['flagged']:,} of {statistics['walls']:,} walls flagged "
          f"({100.0 * statistics['flagged'] / max(statistics['walls'], 1):.1f} %: {statistics['flagged_by_feature']:,} "
          f"within h of a feature edge"
          + (f", {statistics['flagged_by_curvature_only']:,} by curvature alone, R < {wall_geometry.mesh.flag_radius:g} h"
             if wall_geometry.mesh.crossing == "samples" else "")
          + f"); a wall is at most {statistics['off_layer_maximum']:.2e} dx off its layer", flush=True)
    fluid_count = int((~is_wall).sum())
    fluid_volume = fluid_count * spacing ** int(dimension)
    LAST_GENERAL_GEOMETRY.clear()
    LAST_GENERAL_GEOMETRY.update({"check": check, "fluid_volume": fluid_volume, "fluid_count": fluid_count,
                                  "region_volume": volume, "region_volume_error": volume_error, "scale": scale,
                                  "fallback_count": int(source.fallback.sum()), "walls": source.count,
                                  "mesh": statistics})
    print(f"[case_loader_v7] general geometry: fluid volume N dx^D = {fluid_count:,} x {spacing:g}^{dimension} = "
          f"{fluid_volume:.10g} against the region's {volume:.10g} (+- {volume_error:.1g}, {method}): "
          f"{100.0 * (fluid_volume - volume) / volume:+.4f} %"
          + ("; DIAGNOSTIC: the geometry check failed and was allowed" if check.errors else ""), flush=True)
    return source


def load_case_v7(case_yaml_path: str | pathlib.Path) -> CaseV7:
    """Parse a V0/V1-style case.yaml into a CaseV7.

    Output contract: the returned CaseV7 is a **degenerate slab** that owns
    the whole simulation domain — no peer, ghost pools = 0, ghost voxel
    counts = 0, transport.leading / transport.trailing both None.

    Two consumption modes downstream:

      single-GPU: feed the returned CaseV7 directly into SphSimulatorV7;
                  the simulator's per-direction ghost flow auto-skips because
                  ``case.transport.has_*_peer`` is False on both sides.

      dual-GPU:   hand it to ``partition_v7.compute_dual_gpu_partition`` which
                  splits this global case into per-slab CaseV5s with populated
                  ghost / transport fields.

    Ghost column synthesis is partition_v7's job, not this loader's.
    """
    case_path = pathlib.Path(case_yaml_path).resolve()
    case_dir = case_path.parent
    case_data = yaml.safe_load(case_path.read_text(encoding="utf-8"))

    if case_data.get("schema_version") != 2:
        raise ValueError(
            f"unsupported schema_version: got {case_data.get('schema_version')}; "
            f"V5 loader expects 2")

    # --- Physics ----------------------------------------------------------
    phys = case_data["physics"]
    h = float(phys["h"])
    speed_of_sound = float(phys["speed_of_sound"])
    power = float(phys["power"])
    cfl = float(phys["cfl"])
    timestep = cfl * h / speed_of_sound
    dimension = int(phys["dimension"])
    gravity = tuple(float(g) for g in phys.get("gravity", [0.0, 0.0, 0.0]))
    particle_radius = float(phys["particle_radius"])
    lattice = str(phys.get("lattice", "grid"))
    if lattice not in ("grid", "hex"):
        raise ValueError(
            f"physics.lattice must be 'grid' or 'hex', got {lattice!r}")
    calibrate_volume = bool(phys.get("calibrate_volume", True))
    # Micropolar terms (optional block; absent = off, the Newtonian solver): physics.micropolar: {enabled,
    # micro_inertia, initial, readout_bodies}. The coefficients nu_t / xi are material keys, the wall micro-rotation a
    # key of the geometry's bodies (micro_rotation).
    micropolar_block = phys.get("micropolar") or {}
    unknown_micropolar_keys = set(micropolar_block) - {"enabled", "micro_inertia", "initial", "readout_bodies",
                                                       "diagnostics", "wall_micro_rotation", "internal_parts"}
    if unknown_micropolar_keys:
        raise ValueError(f"physics.micropolar: unknown keys {sorted(unknown_micropolar_keys)}")
    micropolar_enabled = bool(micropolar_block.get("enabled", False))
    micro_inertia = float(micropolar_block.get("micro_inertia", 0.0)) if micropolar_enabled else 0.0
    if micropolar_enabled and "micro_inertia" not in micropolar_block:
        raise ValueError("physics.micropolar.enabled needs physics.micropolar.micro_inertia (Theta, m^2)")
    micropolar_initial = str(micropolar_block.get("initial", "zero"))
    if micropolar_initial not in MICROPOLAR_INITIAL_CHOICES:
        raise ValueError(f"physics.micropolar.initial: {micropolar_initial!r}, expected one of "
                         f"{', '.join(MICROPOLAR_INITIAL_CHOICES)}")
    micropolar_wall_micro_rotation = str(micropolar_block.get("wall_micro_rotation", "body"))
    if micropolar_wall_micro_rotation not in MICROPOLAR_WALL_CHOICES:
        raise ValueError(f"physics.micropolar.wall_micro_rotation: {micropolar_wall_micro_rotation!r}, expected one "
                         f"of {', '.join(MICROPOLAR_WALL_CHOICES)}")
    micropolar_readout_bodies = int(micropolar_block.get("readout_bodies", 0)) if micropolar_enabled else 0
    if not 0 <= micropolar_readout_bodies <= MICROPOLAR_READOUT_MAXIMUM_BODIES:
        raise ValueError(f"physics.micropolar.readout_bodies: {micropolar_readout_bodies}, expected 0 (off) to "
                         f"{MICROPOLAR_READOUT_MAXIMUM_BODIES}")

    physics = PhysicsConstants(
        smoothing_length=h,
        speed_of_sound=speed_of_sound,
        delta_coefficient=float(case_data["numerics"].get("delta_coefficient", 0.1)),
        power_parameter=power,
        cfl_number=cfl,
        timestep=timestep,
        gravity=gravity,
        dimension=dimension,
        neighbor_z_range=0 if dimension == 2 else 1,
        # Wendland C4 normalization (matches utils/sph/case.py)
        kernel_coefficient=(9.0 / (np.pi * h * h) if dimension == 2
                            else 495.0 / (32.0 * np.pi * h ** 3)),
        kernel_gradient_coefficient=(9.0 / (np.pi * h ** 3) if dimension == 2
                                     else 495.0 / (32.0 * np.pi * h ** 4)),
        lattice=lattice,
        calibrate_volume=calibrate_volume,
        micropolar_enabled=micropolar_enabled,
        micro_inertia=micro_inertia,
        micropolar_initial=micropolar_initial if micropolar_enabled else "zero",
        micropolar_readout_bodies=micropolar_readout_bodies,
        # physics.micropolar.diagnostics (default false): force also writes every particle's curl v and lap w
        # (micropolar.glsl, MICROPOLAR_DIAGNOSTICS); the run itself does not change
        micropolar_diagnostics=bool(micropolar_block.get("diagnostics", False)) and micropolar_enabled,
        # physics.micropolar.wall_micro_rotation (default body): free = the MICROPOLAR_FREE_WALL builds of force
        micropolar_wall_micro_rotation=micropolar_wall_micro_rotation if micropolar_enabled else "body",
        # physics.micropolar.internal_parts (default false; 2-D; the *_internal_parts builds of force): DIAGNOSTIC
        micropolar_internal_parts=bool(micropolar_block.get("internal_parts", False)) and micropolar_enabled,
    )

    # --- Numerics ---------------------------------------------------------
    nm = case_data["numerics"]
    reg = nm["regularization"]
    numerics = NumericsConstants(
        # KCG Tikhonov ξ (added to the diagonal of M). Optional; default 0.001 since 2026-10-05 (was 0.1,
        # which scaled every corrected operator by M (M + ξ I)⁻¹ ≈ 0.92, docs/validation/cavity_re1000.md).
        regularization_xi=float(reg.get("xi", 0.001)),
        regularization_determinant_threshold=float(reg["det_threshold"]),
        regularization_max_frobenius_norm=float(reg["frobenius_max"]),
        # ε² in the r² + ε² denominators (viscosity, δ-diffusion): epsilon_squared_factor · h², h = support
        # radius. Optional; default 0.0025 since 2026-10-05 = Antuono's 0.01 H² with the smoothing length
        # H = h / 2 (was 0.01, the V0/V1 value, which lowered the viscous operator by ~7 %).
        eps_h_squared=float(nm.get("epsilon_squared_factor", 0.0025)) * h * h,
        pst_main_shift_coefficient=float(nm.get("pst_main", 0.1)),
        pst_anti_shift_coefficient=float(nm.get("pst_anti", 0.005)),
        use_kcg_correction=bool(nm.get("use_kcg_correction", True)),
        use_density_diffusion=bool(nm.get("use_density_diffusion", True)),
        use_pst=bool(nm.get("use_pst", True)),
        use_prefix_sum_defrag=_defrag_order_is_prefix(nm, case_path),
        defrag_cadence=int(nm.get("defrag_cadence", 1000)),
        # E37 wall boundary option: simple (the v6 walls, default), adami (Adami et al. 2012 wall pressure +
        # no-slip, walls store rho0) or crossing (the crossing-fraction walls of an axis-aligned box, settings in
        # numerics.wall_crossing, resolved below). Optional key.
        wall_boundary=str(nm.get("wall_boundary", "simple")),
        grid_boundary_clearance_minimum=float(nm.get("grid_boundary_clearance_minimum",
                                                     GRID_BOUNDARY_CLEARANCE_MINIMUM)),
    )
    if not 0.0 <= numerics.grid_boundary_clearance_minimum <= GRID_ORIGIN_SHIFT_MAXIMUM:
        raise ValueError(f"numerics.grid_boundary_clearance_minimum: {numerics.grid_boundary_clearance_minimum}, "
                         f"expected 0 .. {GRID_ORIGIN_SHIFT_MAXIMUM} particle spacings")
    if numerics.wall_boundary not in WALL_BOUNDARY_CHOICES:
        raise ValueError(f"numerics.wall_boundary: {numerics.wall_boundary!r}, expected one of "
                         f"{', '.join(WALL_BOUNDARY_CHOICES)}")
    # wall_boundary crossing: its settings (numerics.wall_crossing; the box is resolved below, once the particles
    # are loaded). The one-sided gradients A_f^-1 g_f are built on the correction matrix, so the mode has no meaning
    # without it.
    if numerics.wall_boundary == "crossing":
        if not numerics.use_kcg_correction:
            raise ValueError("numerics.wall_boundary crossing needs numerics.use_kcg_correction true: the wall "
                             "neighbours' values are continued with the one-sided gradient A_f^-1 g_f and the "
                             "pressure term is (A_f^-1 - L_i) g_f, both defined through the correction matrix")
        numerics.wall_crossing = parse_wall_crossing_settings(nm, dimension=dimension, base_directory=case_dir)
    elif "wall_crossing" in nm:
        print(f"[case_loader_v7] {case_path.parent.name}: numerics.wall_crossing is ignored "
              f"(numerics.wall_boundary is {numerics.wall_boundary}, not crossing)", flush=True)
    # numerics.volume_constraint: the constraint on the fluid's total volume (closed containers; off by default).
    # Implemented in the crossing variant of the fused pass only: simple / adami refuse it.
    numerics.volume_constraint = parse_volume_constraint_settings(nm)
    if numerics.volume_constraint.enabled:
        # DIAGNOSTIC th553 (b) (off by default): V7_ADAMI_VOLUME_CONSTRAINT=1 lets an adami case take the constraint
        # (simulator_v7 loads the adami fused pass's ADAMI_VOLUME_CONSTRAINT build and checks the slab)
        adami_diagnostic = (numerics.wall_boundary == "adami"
                            and os.environ.get("V7_ADAMI_VOLUME_CONSTRAINT", "0").strip() == "1")
        if numerics.wall_boundary != "crossing" and not adami_diagnostic:
            raise ValueError("numerics.volume_constraint.enabled needs numerics.wall_boundary crossing "
                             f"(this case has {numerics.wall_boundary}): the term lives in the crossing variant "
                             "of the fused correction + density pass")
        print(f"[case_loader_v7] volume constraint: relaxation time "
              f"{numerics.volume_constraint.relaxation_time:g}, update interval "
              f"{numerics.volume_constraint.update_interval_value():g} (simulated time)", flush=True)
    # numerics.pressure_term (hs1): switch (default, the sum form for P_i > 0) | difference (the difference form for
    # every particle not near a free surface). Spec const 166; wall_boundary crossing only (simple / adami refuse
    # `difference`, so it is never silently ignored).
    numerics.pressure_term = str(nm.get("pressure_term", "switch")).strip()
    if numerics.pressure_term not in ("switch", "difference"):
        raise ValueError(f"numerics.pressure_term: {numerics.pressure_term!r}, expected switch or difference")
    if numerics.pressure_term != "switch" and numerics.wall_boundary != "crossing":
        raise ValueError(f"numerics.pressure_term {numerics.pressure_term} needs numerics.wall_boundary crossing "
                         f"(this case has {numerics.wall_boundary})")
    if numerics.pressure_term != "switch":
        print(f"[case_loader_v7] pressure term: {numerics.pressure_term} (spec const 166)", flush=True)
    # numerics.shift_correction (general geometry round 3): off | directional | gradient. Only crossing's general
    # geometry takes it (checked again below, once the geometry is known): simple, adami and the axis-aligned box
    # written the old way refuse a case that writes it.
    numerics.shift_correction = str(nm.get("shift_correction", "off"))
    if numerics.shift_correction not in SHIFT_CORRECTION_CHOICES:
        raise ValueError(f"numerics.shift_correction: {numerics.shift_correction!r}, expected one of "
                         f"{', '.join(SHIFT_CORRECTION_CHOICES)}")
    if "shift_correction" in nm and numerics.wall_boundary != "crossing":
        raise ValueError(f"numerics.shift_correction: wall_boundary crossing's general geometry only (this case has "
                         f"wall_boundary {numerics.wall_boundary}); remove the key")

    # --- Capacities -------------------------------------------------------
    caps = case_data["capacities"]
    cap_inside = int(caps["max_per_voxel"])
    cap_incoming = int(caps["max_incoming"])
    # capacities.pool_size: auto (general geometry's lattice fill) = the fluid count + 10 %, set below
    own_pool_size = None if str(caps["pool_size"]) == "auto" else int(caps["pool_size"])

    # --- Geometry: materials + particle sources ---------------------------
    library_path = case_data["material_library"]
    library_full = (case_dir / library_path).resolve()
    library_yaml = yaml.safe_load(library_full.read_text(encoding="utf-8"))

    geometry = case_data["geometry"]
    # general geometry (numerics.wall_crossing.geometry, utils/wall_geometry_v7.py): the particles may come from a
    # lattice fill instead of OBJ files (geometry.particles empty or absent)
    wall_geometry = (numerics.wall_crossing.geometry
                     if numerics.wall_boundary == "crossing" and numerics.wall_crossing is not None else None)
    lattice_fill = wall_geometry.lattice_fill if wall_geometry is not None else None
    wall_local_volumes = None      # phase 2 round 6, the wall-volume experiment (lattice_fill.wall_volume local)
    used_material_names: list[str] = []
    for entry in geometry.get("particles") or []:
        name = entry["material"]
        if name not in used_material_names:
            used_material_names.append(name)
    if lattice_fill is not None:
        for name in [lattice_fill.fluid_material, lattice_fill.wall_material] + [
                primitive.material for primitive in wall_geometry.primitives if primitive.material]:
            if name not in used_material_names:
                used_material_names.append(name)
    if own_pool_size is None and lattice_fill is None:
        raise ValueError("capacities.pool_size auto needs a lattice fill (numerics.wall_crossing.geometry.lattice_fill)")
    materials = _resolve_materials(
        library_yaml, used_material_names,
        physics_h=h, speed_of_sound=speed_of_sound, power=power,
        particle_radius=particle_radius, dimension=dimension,
        lattice=lattice, calibrate_volume=calibrate_volume,
    )
    material_name_to_group = {name: idx for idx, name in enumerate(used_material_names)}
    if micropolar_enabled:
        # the micropolar terms exist on wall_boundary crossing only (the walls' rows of micropolar.glsl), without the
        # shift correction (no combined build: the velocity gets no correction of the shift there, so w gets none)
        if numerics.wall_boundary != "crossing":
            raise ValueError(f"physics.micropolar: wall_boundary crossing only (this case has "
                             f"{numerics.wall_boundary})")
        if numerics.shift_correction != "off":
            raise ValueError("physics.micropolar: not together with numerics.shift_correction (no MICROPOLAR build of "
                             "the shift correction's modules)")
        for name, material in zip(used_material_names, materials):
            if material.kind != KIND_FLUID:
                continue
            _print_micropolar_report(micropolar_coefficient_report(
                name, material.viscosity, material.viscosity_transfer, material.viscosity_rotation,
                micro_inertia, timestep, 2.0 * particle_radius))
            if micropolar_wall_micro_rotation == "free":
                # the free wall continues the fluid's own w into the wall: only without the diffusion of w (with
                # xi > 0 the equation of w needs a wall condition, which this rule does not give)
                if material.viscosity_rotation != 0.0:
                    raise ValueError(f"physics.micropolar.wall_micro_rotation: free needs xi = 0 (material {name} "
                                     f"has viscosity_rotation = {material.viscosity_rotation})")
                print(f"[case_loader_v7]   wall_micro_rotation: free (a wall pair takes the fluid's own w continued "
                      f"linearly; no body's micro-rotation is read)")
    # E39 B1: in 2-D every particle stays on z = 0 (positions are flattened below); the fused correction + density
    # kernel drops the z terms of its 2-D accumulators, which is exact only if nothing ever moves a particle in z.
    if dimension == 2:
        moving_in_z = [name for name, material in zip(used_material_names, materials)
                       if material.initial_velocity[2] != 0.0]
        if gravity[2] != 0.0 or moving_in_z:
            raise ValueError(f"2-D case with motion in z: physics.gravity z = {gravity[2]}, initial_velocity z != 0 "
                             f"for {moving_in_z}; a 2-D case keeps every particle on z = 0")

    # Load each source's OBJ; concatenate with material group tagging.
    all_positions_list: list[np.ndarray] = []
    all_velocities_list: list[np.ndarray] = []
    all_material_group_list: list[np.ndarray] = []
    total_loaded = 0
    print(f"[case_loader_v7] loading {case_dir.name}")
    if lattice_fill is not None:
        from experiment.v7.utils.wall_geometry_v7 import lattice_fill as fill_lattice
        if lattice_fill.extent_lower is None or lattice_fill.extent_upper is None:
            raise ValueError("numerics.wall_crossing.geometry.lattice_fill.extent: give lower and upper (the region the "
                             "lattice is laid over; it must hold the fluid region and h around it)")
        fill_spacing = float(lattice_fill.spacing) if lattice_fill.spacing else 2.0 * particle_radius
        if abs(fill_spacing - 2.0 * particle_radius) > 1e-12 * fill_spacing:
            raise ValueError(f"lattice_fill.spacing {fill_spacing} != 2 x physics.particle_radius {2 * particle_radius}")
        # round 9 (claude/general_geometry_report.md 第九轮): the default rule gives the keys of wall_layout, hole_fill,
        # fluid_fill and fluid_relax the case does not write (wall_geometry_v7.DEFAULT_RULES); from here on the
        # geometry carries the decided values
        from experiment.v7.utils.wall_geometry_v7 import resolve_lattice_fill_defaults
        wall_geometry, fill_defaults = resolve_lattice_fill_defaults(wall_geometry, fill_spacing, h)
        numerics.wall_crossing = dataclasses.replace(numerics.wall_crossing, geometry=wall_geometry)
        lattice_fill = wall_geometry.lattice_fill
        print(f"[case_loader_v7] {fill_defaults.text()}", flush=True)
        if fill_defaults.warning:
            print(f"[case_loader_v7] {fill_defaults.warning}", flush=True)
        # phase 2 round 6, 2.1: a reminder with 3-D lattice walls (a plane holding exactly one lattice axis)
        from experiment.v7.utils.wall_geometry_v7 import lattice_wall_reminder
        reminder = lattice_wall_reminder(wall_geometry, fill_defaults)
        if reminder:
            print(f"[case_loader_v7] {reminder}", flush=True)
        if wall_geometry.mesh_region and fill_defaults.layered:
            print("[case_loader_v7] a mesh's region: " + ", ".join(f"{key} {value}" for key, value
                                                                   in fill_defaults.layered.items()), flush=True)
        filled = fill_lattice(wall_geometry, fill_spacing, h, lattice_fill.extent_lower, lattice_fill.extent_upper)
        # phase 2 round 10 (第十轮, 2.2): the flush fill against the fill lattice. The gap g goes on the mass factor's
        # line; a lattice whose origin the case does not write moves by half a spacing when |g| > FILL_GAP_LIMIT (the
        # fill is made again), a written origin gets a WARNING
        from experiment.v7.utils.wall_geometry_v7 import align_flush_fill
        wall_geometry, filled, fill_alignment = align_flush_fill(wall_geometry, filled, fill_spacing, h,
                                                                 lattice_fill.extent_lower, lattice_fill.extent_upper)
        if fill_alignment is not None:
            if fill_alignment.moved:
                numerics.wall_crossing = dataclasses.replace(numerics.wall_crossing, geometry=wall_geometry)
                lattice_fill = wall_geometry.lattice_fill
            for line in fill_alignment.lines(dimension, fill_spacing):
                print(f"[case_loader_v7] {line}", flush=True)
        LAST_LATTICE_FILL.clear()
        LAST_LATTICE_FILL.update({"alignment": fill_alignment,
                                  "empty_count": filled.empty_count, "empty_positions": filled.empty_positions,
                                  "fluid_count": int(filled.fluid_positions.shape[0]),
                                  "wall_candidates": int(filled.wall_positions.shape[0]),
                                  "defaults": fill_defaults})
        if lattice_fill.wall_volume == "local" and not numerics.wall_crossing.wall_shift_volume_written:
            # phase 2 round 7: the two switches go together unless the case writes the second one (round 9: the
            # value is wall_geometry_v7.LOCAL_WALL_SHIFT_VOLUME_DEFAULT)
            from experiment.v7.utils.wall_geometry_v7 import LOCAL_WALL_SHIFT_VOLUME_DEFAULT
            numerics.wall_crossing = dataclasses.replace(numerics.wall_crossing,
                                                         wall_shift_volume=LOCAL_WALL_SHIFT_VOLUME_DEFAULT)
        if numerics.wall_crossing.wall_shift_volume == "relative":
            # phase 2 round 9: the walls' uniform volume, the reference of the relative weight
            numerics.wall_crossing = dataclasses.replace(
                numerics.wall_crossing, wall_shift_volume_reference=float(
                    materials[material_name_to_group[lattice_fill.wall_material]].volume))
        if lattice_fill.wall_volume == "local":
            # phase 2 round 6, the wall-volume experiment: structured walls take the spacing along their layer x dx
            # (the material's calibrated volume x spacing / dx), computed here, before the fluid relaxation, from the
            # generator's own layers; the relaxation and the wall records get the same numbers. Round 7: poisson-seeded
            # layers (2-D, 3-D, a mesh's) take the wall's area on its layer from the seeding's candidates.
            from experiment.v7.utils.wall_store_v7 import local_wall_areas, local_wall_volumes
            layered = filled.layered
            if lattice_fill.wall_layout != "layered" or layered is None:
                raise ValueError("lattice_fill.wall_volume local: only with wall_layout layered (here "
                                 f"{lattice_fill.wall_layout})")
            if (layered.positions.shape[0] != filled.wall_positions.shape[0]
                    or not np.array_equal(np.asarray(layered.positions), np.asarray(filled.wall_positions))):
                raise ValueError("lattice_fill.wall_volume local: the fill's walls are not the layered walls")
            uniform_wall_volume = float(materials[material_name_to_group[lattice_fill.wall_material]].volume)
            if dimension == 2 and layered.seeding == "structured":
                wall_local_volumes, ratio = local_wall_volumes(filled.wall_positions, layered.layers, fill_spacing,
                                                               uniform_wall_volume)
                measure = "the spacing along the layer / dx"
            elif layered.samples is not None and lattice_fill.wall_volume_samples == 2:
                ratio = local_wall_areas(filled.wall_positions, layered.layers, layered.samples, layered.sample_layers,
                                         dimension)
                wall_local_volumes = uniform_wall_volume * ratio
                measure = (f"its area on the layer / dx^{dimension - 1} (its share of the seeding's "
                           f"{layered.samples.shape[0]:,} candidates / {2 ** dimension})")
            elif layered.samples is not None:
                # wall_volume_samples N > 2: a jittered lattice of dx / N in the layers' slabs
                from experiment.v7.utils.wall_store_v7 import local_wall_areas_dense
                if wall_geometry.mesh_region:
                    from experiment.v7.utils.wall_mesh_v7 import MeshRegion as SampleRegion
                else:
                    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion as SampleRegion
                sample_region = SampleRegion(wall_geometry, lattice_fill.extent_lower, lattice_fill.extent_upper, h,
                                             fill_spacing)
                ratio = local_wall_areas_dense(sample_region, layered, lattice_fill.wall_volume_samples)
                wall_local_volumes = uniform_wall_volume * ratio
                measure = (f"its area on the layer / dx^{dimension - 1} (its share of a jittered lattice of dx / "
                           f"{lattice_fill.wall_volume_samples} in the layer's slab)")
            else:
                raise ValueError("lattice_fill.wall_volume local: needs layer_seeding structured (2-D) or poisson "
                                 f"(here {lattice_fill.layer_seeding})")
            LAST_LATTICE_FILL["wall_volume_ratio"] = ratio
            print(f"  - lattice_fill.wall_volume local: the walls' volume = the material's ({uniform_wall_volume:.9g}) "
                  f"x {measure}, which is {float(ratio.min()):.3f} to {float(ratio.max()):.3f} "
                  f"(mean {float(ratio.mean()):.4f}, standard deviation {float(ratio.std()):.4f}); "
                  f"{int((np.abs(ratio - 1.0) > 0.05).sum()):,} of {ratio.size:,} "
                  f"walls more than 5 % off the uniform volume; by layer the smallest: "
                  + ", ".join(f"{float(ratio[np.asarray(layered.layers) == index].min()):.3f}"
                              for index in range(int(np.asarray(layered.layers).max()) + 1)), flush=True)
        if lattice_fill.fluid_fill != "standoff":
            # round 7 (claude/general_geometry_report.md 第七轮): the fluid's mass rho0 V f, f = |Omega| / (N_f dx^d),
            # and its start density rho0 f (see LatticeFill.fluid_fill)
            from experiment.v7.utils.wall_geometry_v7 import fluid_fill_factor
            fluid_group = material_name_to_group[lattice_fill.fluid_material]
            sharing = [name for name in [lattice_fill.wall_material]
                       + [primitive.material for primitive in wall_geometry.primitives if primitive.material]
                       + [entry["material"] for entry in geometry.get("particles") or []]
                       if name == lattice_fill.fluid_material]
            if sharing:
                raise ValueError(f"lattice_fill.fluid_fill {lattice_fill.fluid_fill}: the fluid material "
                                 f"{lattice_fill.fluid_material!r} is also given to other particles; its mass is scaled, "
                                 "so it must belong to the lattice fill's fluid only")
            fill_record = fluid_fill_factor(wall_geometry, filled.fluid_positions, fill_spacing, h,
                                            lattice_fill.extent_lower, lattice_fill.extent_upper)
            fluid_material = materials[fluid_group]
            # DIAGNOSTIC (round 7, R7.5): V7_FLUID_FILL_START_AT_REST=1 starts the scaled fluid at rho0 instead of
            # rho0 f (the same mass and target; nothing drives the expansion but the particle shifting)
            at_rest = os.environ.get("V7_FLUID_FILL_START_AT_REST", "0") == "1"
            # DIAGNOSTIC (round 7, R7.6): V7_FLUID_FILL_MASS_ONLY=1 scales the particle mass only (mass_factor), not the
            # material's volume, which the particle shifting also reads (volume_ij_uniform)
            mass_only = os.environ.get("V7_FLUID_FILL_MASS_ONLY", "0") == "1"
            materials[fluid_group] = dataclasses.replace(
                fluid_material,
                volume=fluid_material.volume if mass_only else fluid_material.volume * fill_record.factor,
                mass_factor=fill_record.factor if mass_only else 1.0,
                initial_density=(fluid_material.rest_density if at_rest
                                 else fluid_material.rest_density * fill_record.factor))
            if at_rest:
                print("  - DIAGNOSTIC V7_FLUID_FILL_START_AT_REST=1: the scaled fluid starts at rho0", flush=True)
            if mass_only:
                print("  - DIAGNOSTIC V7_FLUID_FILL_MASS_ONLY=1: the mass scaled, the material volume (PST) not",
                      flush=True)
            LAST_LATTICE_FILL["fluid_fill"] = fill_record
            print(f"  - lattice_fill.fluid_fill {fill_record.mode}: |Omega| = {fill_record.region_volume:.12g} "
                  f"({fill_record.method}, relative error {fill_record.relative_error:.1e}), N_f dx^{dimension} / "
                  f"|Omega| = {fill_record.lattice_ratio:.6f}: the fluid's mass x f = {fill_record.factor:.6f} "
                  f"(volume {fluid_material.volume:.9g} -> {materials[fluid_group].volume:.9g}), start density "
                  f"{materials[fluid_group].initial_density:.6f}, the volume constraint's target sum m / rho0"
                  + ("" if fill_alignment is None else
                     f"; the gap to the walls g = (|Omega| / dx^{dimension} - N_f) / N_0 = {fill_alignment.gap:+.4f} dx "
                     f"(N_0 = {fill_alignment.first_layer_walls:,} walls in layer 0)"),
                  flush=True)
            if lattice_fill.fluid_relax == "on":
                # round 8 (claude/general_geometry_report.md 第八轮): relax the flush fluid (positions only, the walls
                # fixed, the solver's PST on the GPU), then start it at rho0 with the case's velocities; the target
                # stays sum m / rho0. Before any partition, so a chain of slabs gets the relaxed particles.
                from experiment.v7.utils.fluid_relax_v7 import relax, relax_fast
                wall_volume = materials[material_name_to_group[lattice_fill.wall_material]].volume
                # phase 2, round 1: the layered walls use the fast engine (the same relaxation, less host work);
                # every earlier case keeps relax, bit for bit
                engine = relax_fast if lattice_fill.wall_layout == "layered" else relax
                # phase 2 round 6, the wall-volume experiment: with wall_volume local the walls' own volumes (as
                # their records will hold them), and with wall_shift_volume wall the shift takes V_j
                shift_wall_volume = getattr(numerics.wall_crossing, "wall_shift_volume", "fluid")
                shift_wall_volume = shift_wall_volume if shift_wall_volume in ("wall", "relative") else False
                relaxed = engine(wall_geometry, filled.fluid_positions, filled.wall_positions,
                                materials[fluid_group].volume, wall_volume, h, fill_spacing, dimension, cfl,
                                numerics.pst_main_shift_coefficient, numerics.pst_anti_shift_coefficient,
                                numerics.regularization_xi, numerics.regularization_determinant_threshold,
                                numerics.regularization_max_frobenius_norm,
                                log=lambda line: print("  - " + line, flush=True),
                                **({"wall_volumes": wall_local_volumes, "shift_wall_volume": shift_wall_volume}
                                   if (shift_wall_volume or wall_local_volumes is not None) else {}))
                filled.fluid_positions = relaxed.positions
                materials[fluid_group] = dataclasses.replace(materials[fluid_group],
                                                             initial_density=materials[fluid_group].rest_density)
                LAST_LATTICE_FILL["fluid_relax"] = relaxed
        for positions_part, name in ((filled.fluid_positions, lattice_fill.fluid_material),
                                     (filled.wall_positions, lattice_fill.wall_material)):
            group = material_name_to_group[name]
            count = positions_part.shape[0]
            all_positions_list.append(positions_part.astype(np.float32))
            all_velocities_list.append(np.broadcast_to(np.asarray(materials[group].initial_velocity, dtype=np.float32)
                                                       if materials[group].kind != KIND_BOUNDARY
                                                       else np.zeros(3, dtype=np.float32), (count, 3)).copy())
            all_material_group_list.append(np.full(count, group, dtype=np.uint32))
            total_loaded += count
        if lattice_fill.separate_wall_lattice:
            wall_degrees = (lattice_fill.rotation_degrees if lattice_fill.wall_rotation_degrees is None
                            else lattice_fill.wall_rotation_degrees)
            wall_origin = lattice_fill.origin if lattice_fill.wall_origin is None else lattice_fill.wall_origin
            print(f"  - DIAGNOSTIC lattice_fill.wall_lattice: the walls from their own lattice (rotation "
                  f"{wall_degrees:g} deg about {list(wall_origin[:dimension])})", flush=True)
        if filled.fitted is not None:
            fitted = filled.fitted
            deviation = (f", ring / shell spacing within {100.0 * max(fitted.spacing_deviation.values()):.3g} % of dx"
                         if fitted.spacing_deviation else "")
            print(f"  - wall_layout fitted: {fitted.layer_count} layers per surface, {fitted.candidates:,} candidates, "
                  f"{fitted.removed_owner:,} owned by another surface, {fitted.removed_depth:,} at h or deeper, "
                  f"{fitted.removed_duplicate:,} closer than dx / 2 to an accepted wall{deviation}"
                  + (f"; hole fill: {fitted.restored:,} put back" if fitted.hole_fill else "; hole fill off"),
                  flush=True)
        if filled.layered is not None:
            layered = filled.layered
            if layered.seeding == "structured":
                # phase 2 round 4: no seeds, no relaxation
                structure = layered.structure
                print(f"  - wall_layout layered ({layered.corner}), layer_seeding structured: {layered.layer_count} "
                      f"layers, {len(structure.get('faces', []))} faces, {len(structure.get('vertices', []))} corners"
                      + ("" if not structure.get("corner_degrees") else " (arcs of " + ", ".join(
                          f"{value:.1f}" for value in sorted(set(round(value, 1) for value in
                                                                 structure["corner_degrees"]))) + " degrees)")
                      + f", {layered.positions.shape[0]:,} walls (no seeding, no relaxation), "
                      f"{layered.seconds_seed:.2f} s", flush=True)
            elif layered.seeding == "poisson":
                print(f"  - wall_layout layered ({layered.corner}), layer_seeding poisson: {layered.layer_count} layers, "
                      f"{layered.seeds:,} candidates, {layered.removed_duplicate:,} not picked (r_min "
                      f"{layered.minimum_distance:g} dx), {layered.positions.shape[0]:,} walls; relaxation "
                      f"({'per layer' if layered.relaxation == 'per_layer' else 'every pair'}) "
                      f"{'converged' if layered.converged else 'stopped'} after {layered.iterations} iterations "
                      f"(step rms {layered.step_rms_history[-1] if layered.step_rms_history else 0.0:.3e} dx, largest "
                      f"displacement {layered.displacement_maximum:.3f} dx), {layered.seconds_seed + layered.seconds_relax:.1f} s "
                      f"(projections {layered.seconds_projection:.1f} s)", flush=True)
            else:
                print(f"  - wall_layout layered ({layered.corner}): {layered.layer_count} layers, {layered.seeds:,} seeds, "
                  f"{layered.removed_duplicate:,} closer than 0.25 dx dropped, {layered.positions.shape[0]:,} walls; "
                  f"relaxation {'' if layered.relaxation == 'joint' else '(per layer) '}"
                  f"{'converged' if layered.converged else 'stopped'} after {layered.iterations} iterations "
                  f"(step rms {layered.step_rms_history[-1] if layered.step_rms_history else 0.0:.3e} dx, largest "
                  f"displacement {layered.displacement_maximum:.3f} dx), {layered.seconds_seed + layered.seconds_relax:.1f} s "
                  f"(projections {layered.seconds_projection:.1f} s)", flush=True)
            if layered.count_corrections:
                corrected = [entry for entry in layered.count_corrections
                             if entry["count_after"] != entry["count_before"]]
                print(f"  - layer_count_correction: {len(layered.count_corrections)} loops, {len(corrected)} corrected"
                      + "".join(f"; layer {entry['layer']}: {entry['count_before']} -> {entry['count_after']} points "
                                f"(length {entry['length_over_dx']:.1f} dx)" for entry in corrected)
                      + f"; first relaxation {layered.iterations_first} iterations"
                      + (", relaxed again" if corrected else ""), flush=True)
        LAST_LATTICE_FILL["fitted"] = filled.fitted
        LAST_LATTICE_FILL["layered"] = filled.layered
        print(f"  - lattice fill (spacing {fill_spacing:g}, rotation {lattice_fill.rotation_degrees:g} deg about "
              f"{list(lattice_fill.origin[:dimension])}): {filled.fluid_positions.shape[0]:,} fluid, "
              f"{filled.wall_positions.shape[0]:,} wall candidates, {filled.empty_count:,} lattice points left empty "
              f"(0 <= sigma < dx / 2)", flush=True)
        if own_pool_size is None:
            workgroup = int(caps["workgroup"])
            own_pool_size = int(math.ceil(1.1 * filled.fluid_positions.shape[0] + filled.wall_positions.shape[0]))
            own_pool_size = ((own_pool_size + workgroup - 1) // workgroup) * workgroup
    for entry in geometry.get("particles") or []:
        obj_path = (case_dir / entry["file"]).resolve()
        verts = _load_particle_positions(obj_path)
        if dimension == 2:
            verts = verts.copy()
            verts[:, 2] = 0.0
        n = verts.shape[0]
        group = material_name_to_group[entry["material"]]
        # Initial velocity from material spec (e.g. lid moves with U=1)
        init_vel = np.broadcast_to(
            np.asarray(materials[group].initial_velocity, dtype=np.float32),
            (n, 3)).copy()
        groups = np.full(n, group, dtype=np.uint32)
        all_positions_list.append(verts)
        all_velocities_list.append(init_vel)
        all_material_group_list.append(groups)
        total_loaded += n
        print(f"  - {entry['file']}: {n:,} particles ({entry['material']})")
    positions = np.concatenate(all_positions_list).astype(np.float32)
    velocities = np.concatenate(all_velocities_list).astype(np.float32)
    material_group = np.concatenate(all_material_group_list).astype(np.uint32)
    print(f"[case_loader_v7] total loaded: {total_loaded:,} particles")

    if total_loaded > own_pool_size:
        raise ValueError(
            f"loaded {total_loaded} particles > pool_size {own_pool_size}; "
            f"increase capacities.pool_size in case.yaml")

    # wall_boundary crossing: the fluid box (case.yaml's, or the fluid particles' bounding box widened by one
    # particle radius) and its check: every non-wall particle inside, every wall particle outside. The mode knows
    # fluid and walls only.
    if numerics.wall_boundary == "crossing":
        other_kinds = sorted({name for name, material in zip(used_material_names, materials)
                              if material.kind not in (KIND_FLUID, KIND_BOUNDARY)})
        if other_kinds:
            raise ValueError(f"numerics.wall_boundary crossing handles fluid and boundary materials only; "
                             f"this case also has {other_kinds} (inlet / rotor)")
        material_kinds = np.asarray([material.kind for material in materials], dtype=np.int64)
        is_wall = material_kinds[material_group] == KIND_BOUNDARY
        if wall_geometry is None:
            if "shift_correction" in nm:
                raise ValueError("numerics.shift_correction: crossing's general geometry only (numerics.wall_crossing."
                                 "geometry); the axis-aligned box written the old way does not take it; remove the key")
            numerics.wall_crossing = resolve_wall_crossing_box(
                numerics.wall_crossing, positions, is_wall, particle_radius, dimension)
        else:
            numerics.wall_crossing = resolve_general_geometry_box(
                numerics.wall_crossing, positions[~is_wall], 2.0 * particle_radius, dimension)
        print("[case_loader_v7] " + describe_wall_crossing(
            numerics.wall_crossing, particle_radius, dimension, positions, is_wall), flush=True)

    # --- Grid: bbox from frame.obj (single-GPU = full domain) -------------
    # general geometry without geometry.frame: the bounding box of every particle (fluid and walls)
    if geometry.get("frame") is None:
        if wall_geometry is None:
            raise ValueError("geometry.frame: required (only a general-geometry case may leave it out)")
        frame_verts = positions.astype(np.float64)
    else:
        frame_obj = (case_dir / geometry["frame"]).resolve()
        frame_verts = _parse_obj_vertices(frame_obj)
    if frame_verts.shape[0] == 0:
        raise ValueError(f"frame OBJ {frame_obj} contains no vertices")
    bbox_min = frame_verts.min(axis=0)
    bbox_max = frame_verts.max(axis=0)
    # the origin from the case's initial particles only (a restart reloads the case, so it gets the same grid)
    origin_tuple, dim_tuple, placement = _place_grid_origin(bbox_min, bbox_max, positions, h,
                                                            2.0 * particle_radius, dimension,
                                                            numerics.grid_boundary_clearance_minimum)
    LAST_GRID_PLACEMENT.clear()
    LAST_GRID_PLACEMENT.update(placement)
    for line in describe_grid_placement(placement):
        print(line, flush=True)

    # Degenerate slab: owns the whole domain, no ghost columns, no peer.
    # partition_v7 is responsible for synthesizing per-slab ghost / transport.
    grid = GridLayout(
        origin_x=origin_tuple[0],
        origin_y=origin_tuple[1],
        origin_z=origin_tuple[2],
        grid_dimension_x=dim_tuple[0],
        grid_dimension_y=dim_tuple[1],
        grid_dimension_z=dim_tuple[2],
    )
    capacities = Capacities(
        max_particles_per_voxel=cap_inside,
        workgroup_size=int(caps["workgroup"]),
        max_incoming_per_voxel=cap_incoming,
        own_pool_size=own_pool_size,
        leading_ghost_pool_size=0,
        trailing_ghost_pool_size=0,
    )
    ghost_grid = GhostGridParams(
        leading_ghost_voxel_count=0,
        trailing_ghost_voxel_count=0,
    )
    transport = TransportConfig()

    # wall_boundary crossing (plan C): the wall particles leave the particle pool for the static wall store. The grid
    # above was placed with every particle (fluid and walls), as before, so the grid is the particle-pool version's.
    # Only the walls closer than h to the fluid box are kept (a deeper one is in no fluid particle's support).
    wall_source = None
    if numerics.wall_boundary == "crossing":
        settings = numerics.wall_crossing
        # DIAGNOSTIC V7_WALL_STORE_KEEP_ALL_WALLS=1: keep every wall layer (the deeper ones are in no support; for the
        # check that dropping them changes nothing)
        keep_all_walls = os.environ.get("V7_WALL_STORE_KEEP_ALL_WALLS", "0") == "1"
        if wall_geometry is None:
            wall_source = build_wall_source(positions[is_wall], velocities[is_wall], material_group[is_wall],
                                            materials, settings.box_lower, settings.box_upper, h, dimension,
                                            rule_set=settings.rule_set, keep_all_walls=keep_all_walls)
        else:
            wall_source = _build_general_wall_store(wall_geometry, positions, is_wall, material_group, materials,
                                                    material_name_to_group, h, dimension, settings, particle_radius,
                                                    lattice_fill, wall_volumes=wall_local_volumes)
        if keep_all_walls:
            print("[case_loader_v7] DIAGNOSTIC V7_WALL_STORE_KEEP_ALL_WALLS=1: every wall layer kept", flush=True)
        positions, velocities, material_group = positions[~is_wall], velocities[~is_wall], material_group[~is_wall]
        # the pool no longer holds the walls: capacities.pool_size less the walls of the case files (the same headroom
        # over the fluid as before), rounded up to the workgroup
        workgroup = int(caps["workgroup"])
        wall_count = int(is_wall.sum())
        own_pool_size = max(positions.shape[0], own_pool_size - wall_count)
        own_pool_size = ((own_pool_size + workgroup - 1) // workgroup) * workgroup
        capacities.own_pool_size = own_pool_size
        print("[case_loader_v7] " + describe_wall_source(wall_source)
              + f"; particle pool: {positions.shape[0]:,} fluid particles, pool size {own_pool_size:,} "
              f"(capacities.pool_size {caps['pool_size']} less the {wall_count:,} walls)", flush=True)

    initial = InitialParticles(
        positions=positions, velocities=velocities, material_group=material_group)

    print(f"[case_loader_v7] grid: dim={dim_tuple} origin={origin_tuple}")

    return CaseV7(
        physics=physics, numerics=numerics, capacities=capacities,
        grid=grid, ghost_grid=ghost_grid, transport=transport,
        materials=materials, initial=initial, wall_source=wall_source,
    )
