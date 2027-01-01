"""
case_v13.py — V5 simulation case dataclasses + minimal test factory.

V5 isolation: no import from utils/sph/ or experiment/v1/. The dataclasses
here mirror what V1's Case carries but with the structure flattened for V5's
needs (per-GPU view; orchestrator builds two CaseV13 objects, one per slab).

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

@dataclass
class PhysicsConstants:
    """Spec const ids 0-2, 4-6, 17-19, 30-33 in common.glsl. (id=3 reserved.)

    CPU-only fields (NOT packed into spec consts): ``lattice``,
    ``calibrate_volume``. Consumed at load time by
    ``case_loader_v13._calibrate_particle_volume`` to derive each material's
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


WALL_DENSITY_DIFFUSION_CHOICES = ("rest", "none", "pressure")     # case.yaml numerics.wall_density_diffusion
WALL_BOUNDARY_CHOICES = ("simple", "adami")     # case.yaml numerics.wall_boundary (E37)
WALL_SLIP_CHOICES = ("no_slip", "free", "wall_function")     # case.yaml numerics.wall_slip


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
    wall_boundary: str = "simple"
    # case.yaml numerics.wall_density_diffusion: how a wall neighbour enters the delta density diffusion of a fluid
    # particle. "rest" (default): with the density it stores - for an adami wall rho0, which drains the hydrostatic
    # density of the fluid next to the wall (particles then cross the wall at the tank edges). Adami walls only:
    # "none" - no fluid-wall pair in the term; "pressure" - the wall at rho0 + p_w / c0^2 (one slab only so far).
    # Build variants of correction_density.comp (ADAMI_NO_WALL_DIFFUSION / ADAMI_WALL_DIFFUSION_PRESSURE).
    # For free-surface flows under gravity only: in a closed domain the rho0 walls are what holds the mean
    # density (2-D cavity, 80,000 steps: 999.997 with rest, 997.87 with none, 999.12 with pressure).
    wall_density_diffusion: str = "rest"
    # case.yaml numerics.free_surface: false (default: the builds and the bytes as before) or true - the one switch
    # of the configuration for a flow with a free surface (shaders/free_surface.glsl, the FREE_SURFACE builds of
    # force.comp and of the fused first sweep): a particle whose renormalisation matrix has a smallest eigenvalue
    # <= 0.75 is a free-surface particle; it takes no kernel gradient correction and no shift, and its density is
    # reinitialised; the pressure term is P_i + P_j for every particle; inside the fluid Krimi et al.'s 2020 guard
    # (no shift where sum W V < 0.98). Without it the shift inflates the water body (dam break: level 10 to 17 %
    # too high against DualSPHysics); closed domains cannot show that. The configuration is fixed: under the switch
    # the loader defaults wall_boundary to adami, wall_density_diffusion to none (a wall at rho0 is a sink of
    # density under hydrostatic pressure) and wall_slip to free, and refuses other walls or another wall diffusion;
    # wall_slip: no_slip may be asked for. The run should start from the pressure the fluid has
    # (physics.initial_state).
    free_surface: bool = False
    # case.yaml numerics.wall_slip: "no_slip" (default: a wall particle enters the viscous term with its own
    # velocity, an adami wall with its no-slip dummy velocity) or "free" - no viscous pair between a fluid and a
    # wall particle (Adami et al. 2012, section 2.3). For flows whose wall boundary layer the spacing cannot
    # resolve (a dam break of water: with no-slip walls and nu = 1e-3 the tongue loses 30 % of the kinetic energy
    # by 0.43 s against DualSPHysics). Build variant WALL_FREE_SLIP of force.comp.
    # "wall_function" (branch v13-wall-law only): the no-slip pair of an adami wall with the wall shear of Werner
    # and Wengle's 1991 wall function at the first particle layer. 3-D, h = 4 dx, four wall layers only. Not part
    # of the free-surface configuration: claude/free_surface_dam_break.md, section 8.10.6, and claude/wall_law.md.
    wall_slip: str = "no_slip"


@dataclass
class Capacities:
    """Particle pool sizing (spec const ids 50-55).

    Pool sizes are particle slot counts (not bytes). The pid layout is:
      0                  — sentinel (unused, contributes the +1 in total_pool_capacity)
      [1, L]             — leading ghost  (L = leading_ghost_pool_size)
      [L+1, L+O]         — own particles  (O = own_pool_size)
      [L+O+1, L+O+T]     — trailing ghost (T = trailing_ghost_pool_size)
      [L+O+T+1, L+O+T+D] — departed pool  (D = departed_pool_size; V13_KEEP_DEPARTED)
    End-of-chain GPUs set the non-peer side's ghost pool size to 0.

    V6 additions (both 0 = the V5 layout):
      departed_pool_size  — slots for this frame's outgoing migrants, kept on the
                            sender so its seam column still sees them as ghost
                            neighbours (spec const 84). Never transported, never
                            dispatched as own, never touched by the own-range
                            density copy (layers = 1).
      replica_region_size — V13_GHOST_LAYERS = 2 only: each ghost pool is split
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
    ``partition_v13._build_slab_case`` for the per-slab shift formula.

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

    ghost_layers (spec const 83, V13_GHOST_LAYERS) is the ghost thickness in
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


@dataclass
class InitialParticles:
    """Pre-filtered initial state for THIS GPU's slab. Sized (N_alive,);
    simulator pads up to own_pool_size during upload."""
    positions: np.ndarray              # (N, 3) float32; world coords
    velocities: np.ndarray             # (N, 3) float32
    material_group: np.ndarray         # (N,) uint32, indexes CaseV13.materials
    # (N,) float32 initial density in kg/m^3, or None: every particle starts at its material's rest density.
    # Set by physics.initial_state: hydrostatic (case_loader_v13.hydrostatic_densities).
    densities: Optional[np.ndarray] = None


# ============================================================================
# Top-level case
# ============================================================================

@dataclass
class CaseV13:
    """Per-GPU V5 simulation case. Orchestrator builds one CaseV13 per slab."""
    physics: PhysicsConstants
    numerics: NumericsConstants
    capacities: Capacities
    grid: GridLayout
    ghost_grid: GhostGridParams
    transport: TransportConfig
    materials: list[MaterialParameter]
    initial: InitialParticles
    # E39 B3: the initial own particle count of every slab of the chain this case
    # is a slab of, left to right; partition_v13.compute_chain_partition gives every
    # slab it builds the same tuple. Empty for a case that is no chain slab (the
    # loader's global case, isolate_slab, legacy_dual_gpu_partition).
    # V13_BAND_OVERLAP=auto decides from it once for the whole chain
    # (simulator_v13.band_overlap_chain_verdict).
    chain_own_particle_counts: tuple[int, ...] = ()
    # V13 dynamic load balancing (partition_v13.compute_balanced_pair_partition): the slab's grid is anchored at
    # the cut and spans the whole domain width, so a moved cut changes only grid.origin_x. The simulator then
    # loads the DYNAMIC_ORIGIN variants of predict / initialize_voxelization, which read the origin's x from the
    # status buffer (SphSimulatorV13.write_dynamic_origin_x) instead of specialization constant 7.
    dynamic_origin: bool = False
    # V13 N-slab dynamic load balancing (partition_v13.compute_balanced_chain_partition): the slab's grid is
    # anchored at its leading cut, grid.grid_dimension_x is the CAPACITY of the voxel tables and this the
    # number of columns in use (ghost columns included). The *_dynamic_grid modules read it, the origin's x and
    # the seam constants 91 / 92 / 94 from the dynamic grid buffer (SphSimulatorV13.write_dynamic_grid).
    # None: a fixed grid.
    live_grid_dimension_x: Optional[int] = None


