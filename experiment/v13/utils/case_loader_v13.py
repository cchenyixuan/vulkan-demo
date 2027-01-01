"""
case_loader_v13.py — load a YAML case + OBJ vertex files into CaseV13.

V5 isolation: minimal self-contained loader; does NOT import utils/sph/.
Replicates the bare-minimum subset of utils/sph/case.py that V5 needs:

  - Parse case.yaml (physics / numerics / capacities / geometry / materials)
  - Parse material YAML library (resolve material names → MaterialParameter)
  - Parse OBJ vertex lines (`v x y z`) for each particle source + frame
  - Compute grid origin / dimension from frame.obj bbox via the same anchoring
    rule as V0 (bbox.min at voxel (0,0,0) center; dim = floor(span/h+0.5)+1)
  - Compose CaseV13 ready to hand to SphSimulatorV13

What is NOT replicated:
  - Closest-packing self-check (V0 case.py has it; V5 trusts caller)
  - Per-source mask filtering (Phase 4 introduces this for multi-GPU)
  - Schema version validation (V5 reads schema_version: 2 directly)
  - INLET / ROTOR kind handling (V1 cavity has none)
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import yaml

from experiment.v13.utils.case_v13 import (
    CaseV13,
    Capacities,
    GhostGridParams,
    GridLayout,
    InitialParticles,
    KIND_BOUNDARY,
    KIND_FLUID,
    KIND_INLET,
    KIND_ROTOR,
    WALL_DENSITY_DIFFUSION_CHOICES,
    WALL_SLIP_CHOICES,
    MaterialParameter,
    NumericsConstants,
    PhysicsConstants,
    TransportConfig,
    WALL_BOUNDARY_CHOICES,
)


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
    """(N, 3) float32 positions of one particle source: the 'v' lines of an .obj, or (V13) an .npy array of
    shape (N, 3) - a text file of ten million lines takes about a minute to parse, the array loads at once."""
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
            initial_velocity=(float(initial_velocity[0]),
                              float(initial_velocity[1]),
                              float(initial_velocity[2])),
        ))
    return result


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
        print(f"[case_loader_v13] {case_path.parent.name}: numerics.use_prefix_sum_defrag is a legacy key and is ignored "
              f"(defrag_order = {order}; set numerics.defrag_order to choose)", flush=True)
    return order == "prefix"


def hydrostatic_densities(positions: np.ndarray, material_group: np.ndarray, materials, gravity, power: float,
                          spacing: float) -> np.ndarray:
    """physics.initial_state: hydrostatic. Every fluid particle gets the density whose Tait pressure is the weight
    of the fluid above it, p = rho0 |g| depth, depth measured along gravity from one flat free surface: the
    highest fluid particle plus half a spacing. rho = rho0 (1 + p / B)^(1 / power), B = the material's EOS
    constant. Other kinds keep their rest density. One flat surface only: a case with fluid at several levels
    (two basins) would need a surface per column."""
    gravity_vector = np.asarray(gravity, dtype=np.float64)
    magnitude = float(np.linalg.norm(gravity_vector))
    if magnitude == 0.0:
        raise ValueError("physics.initial_state: hydrostatic needs a nonzero physics.gravity")
    groups = np.asarray(material_group, dtype=np.int64)
    rest = np.array([material.rest_density for material in materials], dtype=np.float64)
    eos = np.array([material.eos_constant for material in materials], dtype=np.float64)
    fluid = np.array([material.kind == KIND_FLUID for material in materials])[groups]
    densities = rest[groups].copy()
    if fluid.any():
        height = -(np.asarray(positions, dtype=np.float64) @ gravity_vector) / magnitude    # up = against gravity
        depth = (height[fluid].max() + 0.5 * spacing) - height[fluid]
        pressure = rest[groups][fluid] * magnitude * depth
        densities[fluid] = rest[groups][fluid] * (1.0 + pressure / eos[groups][fluid]) ** (1.0 / power)
    return densities.astype(np.float32)


DAM_BREAK_SERIES_TERMS = 4000


def dam_break_column_densities(positions: np.ndarray, material_group: np.ndarray, materials, gravity, power: float,
                               spacing: float) -> np.ndarray:
    """physics.initial_state: dam_break. A rectangular column of fluid at rest between a back wall (the low x side),
    the floor, a free top and a free vertical face (the high x side), released at t = 0: every fluid particle gets
    the density whose Tait pressure is the incompressible pressure of that instant. With u = 0 the pressure solves
    Laplace's equation with p = 0 on the two free faces and dp/dn = rho g . n on the two walls:

        p(x, z) = rho0 g (H - z) - (8 rho0 g H / pi^2) sum_n cos(k_n z) cosh(k_n x) / ((2 n + 1)^2 cosh(k_n L)),
        k_n = (2 n + 1) pi / (2 H),

    x from the back wall, z from the floor, L and H the column's length and height (the series is the classical
    one of the dam-break problem, e.g. Colagrossi & Landrini 2003 for the column without a back wall; cosh in
    place of exp puts the back wall in). A start from the hydrostatic pressure, which this field is not, sends a
    pressure wave through the column that a weakly compressible fluid between rigid walls keeps for a long time.
    Gravity must point along -z (3-D; the column must span the tank in y, the field has no y) or along -y (2-D, the
    plane of the flow is x-y; "z" of the formula is then y). Faces are taken half a spacing outside the outermost
    particles. Other kinds keep their rest density."""
    gravity_vector = np.asarray(gravity, dtype=np.float64)
    magnitude = float(np.linalg.norm(gravity_vector))
    vertical = int(np.argmax(np.abs(gravity_vector)))
    if magnitude == 0.0 or vertical == 0 or abs(gravity_vector[vertical] + magnitude) > 1e-9 * magnitude:
        raise ValueError("physics.initial_state: dam_break needs gravity along -z, or along -y in 2-D")
    groups = np.asarray(material_group, dtype=np.int64)
    rest = np.array([material.rest_density for material in materials], dtype=np.float64)
    eos = np.array([material.eos_constant for material in materials], dtype=np.float64)
    fluid = np.array([material.kind == KIND_FLUID for material in materials])[groups]
    densities = rest[groups].copy()
    if not fluid.any():
        return densities.astype(np.float32)
    points = np.asarray(positions, dtype=np.float64)[fluid]
    back, floor = points[:, 0].min() - 0.5 * spacing, points[:, vertical].min() - 0.5 * spacing
    length = points[:, 0].max() + 0.5 * spacing - back
    height = points[:, vertical].max() + 0.5 * spacing - floor
    # the field depends on (x, z) only: evaluate it once per lattice position of the cross-section
    keys = np.round(np.stack([points[:, 0] - back, points[:, vertical] - floor], axis=1)
                    / (1e-3 * spacing)).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    x, z = unique[:, 0] * 1e-3 * spacing, unique[:, 1] * 1e-3 * spacing
    series = np.zeros(unique.shape[0])
    for term in range(DAM_BREAK_SERIES_TERMS):
        odd = 2.0 * term + 1.0
        wave = odd * np.pi / (2.0 * height)
        # cosh(k x) / cosh(k L) without overflow
        ratio = np.exp(wave * (x - length)) * (1.0 + np.exp(-2.0 * wave * x)) / (1.0 + np.exp(-2.0 * wave * length))
        series += np.cos(wave * z) * ratio / (odd * odd)
    reference = rest[groups][fluid]
    pressure = reference * magnitude * ((height - z)[inverse.ravel()] - 8.0 * height / np.pi ** 2 * series[inverse.ravel()])
    pressure = np.maximum(pressure, 0.0)       # the truncated series leaves values of order 1e-4 rho g H at the faces
    densities[fluid] = reference * (1.0 + pressure / eos[groups][fluid]) ** (1.0 / power)
    return densities.astype(np.float32)


def load_case_v13(case_yaml_path: str | pathlib.Path) -> CaseV13:
    """Parse a V0/V1-style case.yaml into a CaseV13.

    Output contract: the returned CaseV13 is a **degenerate slab** that owns
    the whole simulation domain — no peer, ghost pools = 0, ghost voxel
    counts = 0, transport.leading / transport.trailing both None.

    Two consumption modes downstream:

      single-GPU: feed the returned CaseV13 directly into SphSimulatorV13;
                  the simulator's per-direction ghost flow auto-skips because
                  ``case.transport.has_*_peer`` is False on both sides.

      dual-GPU:   hand it to ``partition_v13.compute_dual_gpu_partition`` which
                  splits this global case into per-slab CaseV5s with populated
                  ghost / transport fields.

    Ghost column synthesis is partition_v13's job, not this loader's.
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
    )

    # --- Numerics ---------------------------------------------------------
    nm = case_data["numerics"]
    reg = nm["regularization"]
    free_surface = bool(nm.get("free_surface", False))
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
        # E37 wall boundary option: simple (the v6 walls, default) or adami (Adami et al. 2012 wall pressure +
        # no-slip, walls store rho0; one GPU only). Optional key.
        # numerics.free_surface: true is one switch for the whole free-surface configuration: under it the wall
        # keys default to that configuration (adami walls, no fluid-wall pair in the density diffusion, free slip).
        wall_boundary=str(nm.get("wall_boundary", "adami" if free_surface else "simple")),
        wall_density_diffusion=str(nm.get("wall_density_diffusion", "none" if free_surface else "rest")),
        free_surface=free_surface,
        wall_slip=str(nm.get("wall_slip", "free" if free_surface else "no_slip")),
    )
    if numerics.wall_slip not in WALL_SLIP_CHOICES:
        raise ValueError(f"numerics.wall_slip: {numerics.wall_slip!r}, expected one of {', '.join(WALL_SLIP_CHOICES)}")
    if numerics.wall_slip == "wall_function":
        support_in_spacings = h / (2.0 * float(phys["particle_radius"]))
        if numerics.wall_boundary != "adami" or dimension != 3 or abs(support_in_spacings - 4.0) > 1.0e-6:
            raise ValueError("numerics.wall_slip: wall_function needs wall_boundary adami, 3-D and h = 4 dx: the "
                             "stress factor 1.657 in force.comp is the lattice sum for that kernel with four "
                             f"wall layers (this case: {numerics.wall_boundary}, {dimension}-D, h = "
                             f"{support_in_spacings:g} dx)")
    if numerics.free_surface and (numerics.wall_boundary != "adami" or numerics.wall_density_diffusion != "none"):
        raise ValueError("numerics.free_surface: true is the configuration with wall_boundary adami and "
                         "wall_density_diffusion none (the defaults under the switch; wall_slip may be free, the "
                         "default, or no_slip): the wall rules of shaders/free_surface.glsl are written for adami "
                         "walls, and a wall at rho0 in the density diffusion is a sink of density under hydrostatic "
                         "pressure (dam break: the water body compacted by 10 % in 0.43 s). No other combination "
                         "has a build or a test")
    if numerics.free_surface and not numerics.use_kcg_correction:
        raise ValueError("numerics.free_surface: true needs numerics.use_kcg_correction: true: the free-surface "
                         "builds switch between the corrected and the plain sums particle by particle; with the "
                         "correction off the second sweep would take I, not f I, inside the fluid (tried as a "
                         "repaired variant on 2026-12-31, not kept: claude/free_surface_dam_break.md, section 8.8)")
    if numerics.wall_density_diffusion not in WALL_DENSITY_DIFFUSION_CHOICES:
        raise ValueError(f"numerics.wall_density_diffusion: {numerics.wall_density_diffusion!r}, expected one of "
                         f"{', '.join(WALL_DENSITY_DIFFUSION_CHOICES)}")
    if numerics.wall_density_diffusion != "rest" and not any(gravity):
        print(f"[case_loader_v13] WARNING: numerics.wall_density_diffusion {numerics.wall_density_diffusion} "
              f"without gravity: in a closed domain the mean density drifts (the rho0 walls hold it with rest)",
              file=sys.stderr, flush=True)
    if numerics.wall_density_diffusion != "rest" and numerics.wall_boundary != "adami":
        raise ValueError("numerics.wall_density_diffusion other than rest is for wall_boundary adami only (simple "
                         "walls evolve their density, the diffusion term with them is consistent)")
    if numerics.wall_boundary not in WALL_BOUNDARY_CHOICES:
        raise ValueError(f"numerics.wall_boundary: {numerics.wall_boundary!r}, expected one of "
                         f"{', '.join(WALL_BOUNDARY_CHOICES)}")

    # --- Capacities -------------------------------------------------------
    caps = case_data["capacities"]
    cap_inside = int(caps["max_per_voxel"])
    cap_incoming = int(caps["max_incoming"])
    own_pool_size = int(caps["pool_size"])

    # --- Geometry: materials + particle sources ---------------------------
    library_path = case_data["material_library"]
    library_full = (case_dir / library_path).resolve()
    library_yaml = yaml.safe_load(library_full.read_text(encoding="utf-8"))

    geometry = case_data["geometry"]
    used_material_names: list[str] = []
    for entry in geometry["particles"]:
        name = entry["material"]
        if name not in used_material_names:
            used_material_names.append(name)
    materials = _resolve_materials(
        library_yaml, used_material_names,
        physics_h=h, speed_of_sound=speed_of_sound, power=power,
        particle_radius=particle_radius, dimension=dimension,
        lattice=lattice, calibrate_volume=calibrate_volume,
    )
    material_name_to_group = {name: idx for idx, name in enumerate(used_material_names)}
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
    # geometry.particles[].initial_density_file: per-particle start densities of a source (None: the rest density)
    all_density_file_list: list = []
    total_loaded = 0
    print(f"[case_loader_v13] loading {case_dir.name}")
    for entry in geometry["particles"]:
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
        # Optional per-particle start values of a source, .npy arrays in the order of its positions:
        # initial_velocity_file (N, 3) in m/s replaces the material's one initial velocity, initial_density_file (N,)
        # in kg/m^3 replaces the rest density (the pressure follows from the equation of state).
        if entry.get("initial_velocity_file"):
            init_vel = np.load((case_dir / entry["initial_velocity_file"]).resolve()).astype(np.float32)
            if init_vel.shape != (n, 3):
                raise ValueError(f"{entry['initial_velocity_file']}: shape {init_vel.shape}, expected ({n}, 3) "
                                 f"(one velocity per particle of {entry['file']})")
            if dimension == 2 and np.any(init_vel[:, 2] != 0.0):
                raise ValueError(f"{entry['initial_velocity_file']}: a 2-D case keeps every particle on z = 0")
        density_values = None
        if entry.get("initial_density_file"):
            density_values = np.load((case_dir / entry["initial_density_file"]).resolve()).astype(np.float32)
            if density_values.shape != (n,):
                raise ValueError(f"{entry['initial_density_file']}: shape {density_values.shape}, expected ({n},) "
                                 f"(one density per particle of {entry['file']})")
        all_density_file_list.append(density_values)
        groups = np.full(n, group, dtype=np.uint32)
        all_positions_list.append(verts)
        all_velocities_list.append(init_vel)
        all_material_group_list.append(groups)
        total_loaded += n
        print(f"  - {entry['file']}: {n:,} particles ({entry['material']})"
              + (", velocities from " + entry["initial_velocity_file"] if entry.get("initial_velocity_file") else "")
              + (", densities from " + entry["initial_density_file"] if entry.get("initial_density_file") else ""))
    positions = np.concatenate(all_positions_list).astype(np.float32)
    velocities = np.concatenate(all_velocities_list).astype(np.float32)
    material_group = np.concatenate(all_material_group_list).astype(np.uint32)
    print(f"[case_loader_v13] total loaded: {total_loaded:,} particles")

    if total_loaded > own_pool_size:
        raise ValueError(
            f"loaded {total_loaded} particles > pool_size {own_pool_size}; "
            f"increase capacities.pool_size in case.yaml")

    # --- Grid: bbox from frame.obj (single-GPU = full domain) -------------
    frame_obj = (case_dir / geometry["frame"]).resolve()
    frame_verts = _parse_obj_vertices(frame_obj)
    if frame_verts.shape[0] == 0:
        raise ValueError(f"frame OBJ {frame_obj} contains no vertices")
    bbox_min = frame_verts.min(axis=0)
    bbox_max = frame_verts.max(axis=0)
    origin_tuple, dim_tuple = _compute_grid(bbox_min, bbox_max, h, dimension)

    # Degenerate slab: owns the whole domain, no ghost columns, no peer.
    # partition_v13 is responsible for synthesizing per-slab ghost / transport.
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

    initial_state = str(phys.get("initial_state", "uniform"))
    if initial_state not in ("uniform", "hydrostatic", "dam_break"):
        raise ValueError(f"physics.initial_state must be 'uniform', 'hydrostatic' or 'dam_break', "
                         f"got {initial_state!r}")
    densities = None
    if initial_state != "uniform":
        function = hydrostatic_densities if initial_state == "hydrostatic" else dam_break_column_densities
        densities = function(positions, material_group, materials, gravity, power, 2.0 * particle_radius)
        fluid_rows = np.array([materials[group].kind == KIND_FLUID for group in material_group.tolist()])
        print(f"[case_loader_v13] initial_state {initial_state}: fluid density "
              f"{float(densities[fluid_rows].min()):.4f} .. {float(densities[fluid_rows].max()):.4f} kg/m^3")
    if any(values is not None for values in all_density_file_list):
        if densities is not None:
            raise ValueError("geometry.particles[].initial_density_file with physics.initial_state "
                             f"{initial_state}: the start densities come from one of the two")
        densities = np.concatenate([
            values if values is not None
            else np.full(source_groups.shape[0], materials[int(source_groups[0])].rest_density, dtype=np.float32)
            for values, source_groups in zip(all_density_file_list, all_material_group_list)]).astype(np.float32)
        print(f"[case_loader_v13] initial_density_file: density {float(densities.min()):.4f} .. "
              f"{float(densities.max()):.4f} kg/m^3")
    initial = InitialParticles(
        positions=positions, velocities=velocities, material_group=material_group, densities=densities)

    print(f"[case_loader_v13] grid: dim={dim_tuple} origin={origin_tuple}")

    return CaseV13(
        physics=physics, numerics=numerics, capacities=capacities,
        grid=grid, ghost_grid=ghost_grid, transport=transport,
        materials=materials, initial=initial,
    )
