"""
case_v7.py — V5 simulation case dataclasses + minimal test factory.

V5 isolation: no import from utils/sph/ or experiment/v1/. The dataclasses
here mirror what V1's Case carries but with the structure flattened for V5's
needs (per-GPU view; orchestrator builds two CaseV7 objects, one per slab).

For Phase 2 bring-up we only need *enough* state to:
  (1) size buffers (Capacities + GridLayout + GhostGridParams)
  (2) build pipelines (PhysicsConstants + NumericsConstants + Capacities + TransportConfig)
  (3) build descriptors (numbers of buffers per set)

Initial particle state (positions / velocities / materials) is collected here
too but only consumed in Phase 3 bootstrap. The minimal test case factory
generates an empty cavity (no particles yet) — Phase 2 doesn't run bootstrap,
so it doesn't need particles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from experiment.v7.utils.volume_constraint_v7 import VolumeConstraintSettings
from experiment.v7.utils.wall_crossing_v7 import WallCrossingSettings
from experiment.v7.utils.wall_store_v7 import WallSource


# ============================================================================
# Material kinds (mirror common.glsl)
# ============================================================================

KIND_FLUID    = 0
KIND_BOUNDARY = 1
KIND_INLET    = 2
KIND_ROTOR    = 3


# ============================================================================
# Per-shader parameter bundles
# ============================================================================

MICROPOLAR_INITIAL_CHOICES = ("zero", "half_vorticity")     # case.yaml physics.micropolar.initial
# case.yaml physics.micropolar.wall_micro_rotation: body (default) = a wall pair takes its body's micro-rotation w_b;
# free = the fluid's own w continued linearly (the MICROPOLAR_FREE_WALL builds; a fluid with xi = 0 only)
MICROPOLAR_WALL_CHOICES = ("body", "free")
MICROPOLAR_READOUT_MAXIMUM_BODIES = 4                        # micropolar.glsl


@dataclass
class PhysicsConstants:
    """Spec const ids 0-2, 4-6, 17-19, 30-33 in common.glsl. (id=3 reserved.)

    CPU-only fields (NOT packed into spec consts): ``lattice``,
    ``calibrate_volume``. Consumed at load time by
    ``case_loader_v7._calibrate_particle_volume`` to derive each material's
    ``volume`` so that interior ``Σ V·W(r) = 1`` in the bulk.
    """
    smoothing_length: float          # h
    speed_of_sound: float            # c0
    delta_coefficient: float         # δ
    power_parameter: float           # γ
    cfl_number: float
    timestep: float                  # dt
    gravity: tuple[float, float, float]
    dimension: int                   # 2 or 3
    neighbor_z_range: int            # 0 for 2D, 1 for 3D
    kernel_coefficient: float
    kernel_gradient_coefficient: float
    lattice: str = "grid"            # CPU-only; {"grid", "hex"}; preprocessor's particle layout
    calibrate_volume: bool = True    # CPU-only; True → partition-of-unity calibrated V; False → (2·r)^dim
    # Micropolar terms on wall_boundary crossing (case.yaml physics.micropolar, shaders/micropolar.glsl,
    # claude/micropolar_crossing_report.md). Off (default): the Newtonian solver, its modules, no micropolar buffer.
    # On: the <module>_micropolar builds, micro_inertia = Theta [m^2] as spec const 21 MICROPOLAR_THETA.
    micropolar_enabled: bool = False
    micro_inertia: float = 0.0
    micropolar_initial: str = "zero"          # MICROPOLAR_INITIAL_CHOICES: w_0 = 0 or curl v_0 / 2
    micropolar_readout_bodies: int = 0        # > 0: force writes the read-out of bodies 0 .. n - 1 (spec const 172)
    micropolar_diagnostics: bool = False      # force writes curl v and lap w per particle (spec const 188)
    micropolar_wall_micro_rotation: str = "body"   # MICROPOLAR_WALL_CHOICES
    micropolar_internal_parts: bool = False   # DIAGNOSTIC: force writes the fluid pairs' sums by term (2-D)


# case.yaml numerics.wall_boundary (E37: simple, adami; crossing: the crossing-fraction walls of an axis-aligned
# box, experiment/v7/utils/wall_crossing_v7.py). The tuple index is the value of spec const 100 WALL_BOUNDARY.
WALL_BOUNDARY_CHOICES = ("simple", "adami", "crossing")
# numerics.shift_correction (general geometry round 3), in the order of spec const 150 (simulator_v7
# SHIFT_CORRECTION_MODES)
SHIFT_CORRECTION_CHOICES = ("off", "directional", "gradient")


@dataclass
class NumericsConstants:
    """Spec const ids 14-16, 40-46 + ablation toggles."""
    regularization_xi: float
    regularization_determinant_threshold: float
    regularization_max_frobenius_norm: float
    eps_h_squared: float
    pst_main_shift_coefficient: float
    pst_anti_shift_coefficient: float
    use_kcg_correction: bool = True
    use_density_diffusion: bool = True
    use_pst: bool = True
    # Defrag destination order (spec const 46 USE_PREFIX_SUM_DEFRAG; case.yaml numerics.defrag_order, E9 2026-10-27).
    # True = "prefix": the host scans inside_particle_count over the own voxels before every defrag
    # (utils/defrag_prefix.py) and defrag.comp's prefix branch packs voxel v's particles at the exclusive prefix sum,
    # i.e. the pid order is the voxel-id order. False = "atomic": base = atomicAdd(defrag_scratch_counter, count),
    # voxel blocks in the workgroups' arrival order (the dispatch's first wave, ~16M particles, lands scrambled:
    # +12 % per particle on an 8M slab, E8 report 7.18). The SPIR-V is the same either way.
    use_prefix_sum_defrag: bool = True
    defrag_cadence: int = 1000
    # E37: "simple" (the v6 walls) or "adami" (Adami et al. 2012 wall pressure + no-slip, walls store rho0;
    # one GPU only). Spec const 100 WALL_BOUNDARY, shaders/wall_boundary.glsl.
    # "crossing": the crossing-fraction walls (first order, axis-aligned box): no wall state, a wall neighbour's
    # value is the linear continuation of the fluid's field; needs use_kcg_correction and the fused correction +
    # density pass. Its settings (case.yaml numerics.wall_crossing) are in wall_crossing, None for the other modes.
    wall_boundary: str = "simple"
    wall_crossing: Optional[WallCrossingSettings] = None
    # case.yaml numerics.volume_constraint: the constraint on the fluid's total volume in a closed container
    # (utils/volume_constraint_v7.py). Off by default; wall_boundary crossing only. Spec const 130.
    volume_constraint: VolumeConstraintSettings = VolumeConstraintSettings()
    # case.yaml numerics.pressure_term (hs1, claude/hydrostatic_hs1_report.md): the pair form of the pressure force.
    # switch (default): (P_j + P_i) when P_i > 0 or the particle is near a free surface, (P_j - P_i) otherwise;
    # difference: (P_j - P_i) for every particle not near a free surface (near_surface keeps the sum). Spec const 166
    # (force.comp / force_lean.comp); wall_boundary crossing only.
    pressure_term: str = "switch"
    # case.yaml numerics.grid_boundary_clearance_minimum (particle spacings, default 0.05; report sections 21-22):
    # an axis whose initial particles come closer than this to a voxel boundary gets its grid origin moved
    # (case_loader_v7._place_grid_origin); the loader reads it, nothing on the GPU does.
    grid_boundary_clearance_minimum: float = 0.05
    # case.yaml numerics.shift_correction (general geometry round 3, shaders/shift_correction.glsl): off (default),
    # directional (A) or gradient (B): the velocity and density of a shifted particle corrected by (grad f) . delta_r.
    # wall_boundary crossing's general geometry only (the loader refuses it elsewhere). Spec const 150.
    shift_correction: str = "off"


@dataclass
class Capacities:
    """Particle pool sizing (spec const ids 50-55).

    Pool sizes are particle slot counts (not bytes). The pid layout is:
      0                  — sentinel (unused, contributes the +1 in total_pool_capacity)
      [1, L]             — leading ghost  (L = leading_ghost_pool_size)
      [L+1, L+O]         — own particles  (O = own_pool_size)
      [L+O+1, L+O+T]     — trailing ghost (T = trailing_ghost_pool_size)
      [L+O+T+1, L+O+T+D] — departed pool  (D = departed_pool_size; V7_KEEP_DEPARTED)
    End-of-chain GPUs set the non-peer side's ghost pool size to 0.

    V6 additions (both 0 = the V5 layout):
      departed_pool_size  — slots for this frame's outgoing migrants, kept on the
                            sender so its seam column still sees them as ghost
                            neighbours (spec const 84). Never transported, never
                            dispatched as own, never touched by the own-range
                            density copy (layers = 1).
      replica_region_size — V7_GHOST_LAYERS = 2 only: each ghost pool is split
                            into [inner replicas R | outer replicas R | migrants]
                            (spec const 86); 0 = the V5 mixed replica+migrant pool.
    """
    max_particles_per_voxel: int
    workgroup_size: int
    max_incoming_per_voxel: int
    own_pool_size: int
    leading_ghost_pool_size: int
    trailing_ghost_pool_size: int
    departed_pool_size: int = 0
    replica_region_size: int = 0

    def total_pool_capacity(self) -> int:
        """Total particle slot count = slot 0 unused + leading + own + trailing
        + departed."""
        return (1
                + self.leading_ghost_pool_size
                + self.own_pool_size
                + self.trailing_ghost_pool_size
                + self.departed_pool_size)


@dataclass
class GridLayout:
    """Per-GPU extended grid layout (spec const ids 7-9, 11-13, 20).

    All fields are per-GPU; orchestrator builds a different GridLayout per slab.

    ``grid_dimension_x`` is the EXTENDED nx = own_x_count + leading_x_thickness
    + trailing_x_thickness. Voxel-x 0 is THIS GPU's leftmost extended column —
    a leading ghost column when a leading peer exists, otherwise own's first
    column. ``origin_x/y/z`` is the world-space position of voxel (0,0,0); see
    ``partition_v7._build_slab_case`` for the per-slab shift formula.

    Voxel_id encoding (helpers.glsl) is 1-based over the extended grid:
        [1, M]                          — leading ghost voxels  (M = LEADING_GHOST_VOXEL_COUNT)
        [M+1, EXTENDED_TOTAL - N]       — own voxels
        [EXTENDED_TOTAL - N + 1, TOTAL] — trailing ghost voxels (N = TRAILING_GHOST_VOXEL_COUNT)
    """
    origin_x: float
    origin_y: float
    origin_z: float
    grid_dimension_x: int            # extended (own + ghost columns)
    grid_dimension_y: int
    grid_dimension_z: int
    voxel_order: int = 0             # 0 = linear z-major

    def total_voxel_count(self) -> int:
        """Extended voxel count (matches helpers.glsl extended_voxel_count())."""
        return self.grid_dimension_x * self.grid_dimension_y * self.grid_dimension_z


@dataclass
class GhostGridParams:
    """Spec const ids 80-81 (+ 83). THIS GPU's ghost voxel counts (per direction).

    ghost_voxel_count = ghost_x_thickness * grid_y * grid_z.
    End-of-chain GPUs have the non-peer side count = 0.

    ghost_layers (spec const 83, V7_GHOST_LAYERS) is the ghost thickness in
    voxel columns on every side that has a peer: 1 = V5 (the peer's seam
    column), 2 = the peer's seam column (inner layer) plus the column behind
    it (outer layer).
    """
    leading_ghost_voxel_count: int
    trailing_ghost_voxel_count: int
    ghost_layers: int = 1


@dataclass
class DirectionalTransportSpec:
    """Per-direction (leading / trailing) ghost_send + install_migrations
    spec constants (ids 90-94 in common.glsl).

    Each direction holds an independent instance — the same GPU's leading and
    trailing specs carry different values (the offsets typically have opposite
    signs in the symmetric 2-GPU case). End-of-chain GPUs leave the non-peer
    direction as None.

    Ghost pool capacity is NOT stored here; it lives in
    ``Capacities.leading_ghost_pool_size`` / ``trailing_ghost_pool_size``
    (spec const ids 54/55).
    """
    direction: int                            # id=90; 0 = leading send, 1 = trailing send
    boundary_voxel_x_local: int               # id=91; this GPU's outermost own column (extended-grid local x)
    ghost_voxel_x_local: int                  # id=92; this GPU's ghost column adjacent to that boundary
    ghost_pid_offset_to_receiver: int         # id=93; signed; peer_dst_pid = my_dst_pid + this
    ghost_voxel_id_offset_to_receiver: int    # id=94; signed; peer_vid     = my_vid     + this


@dataclass
class TransportConfig:
    """Per-GPU bundle of directional specs. has_*_peer property simplifies
    end-of-chain checks."""
    leading: Optional[DirectionalTransportSpec] = None
    trailing: Optional[DirectionalTransportSpec] = None

    @property
    def has_leading_peer(self) -> bool:
        return self.leading is not None

    @property
    def has_trailing_peer(self) -> bool:
        return self.trailing is not None


@dataclass
class MaterialParameter:
    """One row of MaterialParametersBuffer (set 3 binding 7). 48 B (struct layout)."""
    kind: int                        # KIND_FLUID / BOUNDARY / INLET / ROTOR
    rest_density: float
    viscosity: float
    eos_constant: float              # c0² · rest_density / γ
    smoothing_length: float          # per-group; V0/V1 = global h
    radius: float
    volume: float
    rotor_angular_velocity: float = 0.0
    viscosity_transfer: float = 0.0  # reserved (micropolar)
    viscosity_rotation: float = 0.0  # reserved
    reserved_material_0: int = 0
    reserved_material_1: int = 0

    initial_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Not part of the GPU struct — used CPU-side at bootstrap to fill
    velocity_mass for fresh particles."""

    initial_density: Optional[float] = None
    """Not part of the GPU struct: the density the material's particles start
    at (None: rest_density). Round 7 of claude/general_geometry_report.md
    (lattice_fill.fluid_fill standoff_scaled / flush): the fluid's mass is
    scaled by f and it starts at rest_density x f; the volume constraint's
    target is then sum m / rest_density (SphSimulatorV7._init_volume_constraint)."""

    mass_factor: float = 1.0
    """Not part of the GPU struct: the particle mass is rest_density x volume x
    mass_factor (the uploaded masses and particle_mass of the material table).
    1 except with the round-7 DIAGNOSTIC V7_FLUID_FILL_MASS_ONLY=1 (the scaled
    fluid's mass without its volume, which particle shifting also reads)."""


@dataclass
class InitialParticles:
    """Pre-filtered initial state for THIS GPU's slab. Sized (N_alive,);
    simulator pads up to own_pool_size during upload."""
    positions: np.ndarray              # (N, 3) float32; world coords
    velocities: np.ndarray             # (N, 3) float32
    material_group: np.ndarray         # (N,) uint32, indexes CaseV7.materials
    # Micropolar only: (N, 3) float32 initial micro-rotation w_0 of every particle; None (default): zero.
    angular_velocities: Optional[np.ndarray] = None
    # (N,) float32 initial density of every particle (a run started from another run's state, 2026-12-18); None
    # (default): each material's rest_density (or initial_density), as before.
    densities: Optional[np.ndarray] = None


# ============================================================================
# Top-level case
# ============================================================================

@dataclass
class CaseV7:
    """Per-GPU V5 simulation case. Orchestrator builds one CaseV7 per slab."""
    physics: PhysicsConstants
    numerics: NumericsConstants
    capacities: Capacities
    grid: GridLayout
    ghost_grid: GhostGridParams
    transport: TransportConfig
    materials: list[MaterialParameter]
    initial: InitialParticles
    # E39 B3: the initial own particle count of every slab of the chain this case
    # is a slab of, left to right; partition_v7.compute_chain_partition gives every
    # slab it builds the same tuple. Empty for a case that is no chain slab (the
    # loader's global case, isolate_slab, legacy_dual_gpu_partition).
    # V7_BAND_OVERLAP=auto decides from it once for the whole chain
    # (simulator_v7.band_overlap_chain_verdict).
    chain_own_particle_counts: tuple[int, ...] = ()
    # wall_boundary crossing (plan C, branch v7-crossing-wall-store): the static wall store (utils/wall_store_v7.py).
    # The loader takes the wall particles out of `initial` (which then holds the fluid only) and keeps the ones
    # within h of the fluid box here; every slab case of a chain shares it and uploads the walls of its own
    # extended grid. None for simple / adami (their walls stay in the particle pool).
    wall_source: Optional[WallSource] = None
    # dynamic load balancing (partition_v7.compute_balanced_pair_partition): the slab's grid is anchored at the
    # cut and as wide as the whole domain, so a moved cut changes only grid.origin_x. The simulator then loads
    # the DYNAMIC_ORIGIN variants of predict / initialize_voxelization, which read the origin's x from a buffer
    # (SphSimulatorV7.write_dynamic_origin_x). balance_global_grid: the undivided case's grid (the wall store's
    # window, wall_store_v7.anchored_layout).
    dynamic_origin: bool = False
    balance_global_grid: Optional[GridLayout] = None


