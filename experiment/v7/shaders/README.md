# SPH V0 Compute Shaders

Vulkan compute shader implementation of δ-plus WCSPH for the V0 single-GPU
milestone. See `docs/sph_design.md` (multi-GPU architecture) and
`docs/sph_v0_design.md` (this milestone's buffer layout + pipeline) for the
full design.

This README is a quick orientation for anyone (including future Claude
sessions) opening this directory. Authoritative details live in the design
docs and in `common.glsl`.

---

## Pipeline (Leapfrog, 5 main stages + bootstrap)

```
Bootstrap (once at t = 0)
    ┌────────────────────────────────┐
    │ Python: voxelize x_0 → buffers │
    │ correction → density → force   │  produces a_0, ρ_0, P_0, shift_0, M_0⁻¹
    │ bootstrap_half_kick            │  v_0 → v_{-1/2}
    └────────────────────────────────┘
                 │
                 ▼
Main loop (uniform, every step):
    1. predict        kick (v_{n-1/2} → v_{n+1/2}) + drift + voxel-crossing detection
    2. update_voxel   compact inside_particle_index + merge incoming events
    3. correction     KCG matrix M⁻¹ + ∇ρ + kernel_sum
    4. density        continuity (ρ_{n+1}) + Tait EOS (P_{n+1})
    5. force          pressure (TIC) + viscosity (Morris) + gravity + PST shift
                          → a_{n+1}, shift_{n+1}
```

Stage order matters. density.comp writes the new ρ/P to the transient
`density_pressure_scratch`; the simulator immediately copies that back to
the canonical `density_pressure` (set 0 binding 1) inside the same step
cmd, so force.comp sees the freshly-written values. The next step's
predict consumes force's outputs (`acceleration`, `shift`).

Multi-GPU ghost handling and inlet/outlet kernels are deferred (V0+ work). `defrag.comp` is implemented (separate path from the per-step main loop, triggered periodically — see file inventory below).

---

## File inventory

| File | Purpose |
|---|---|
| `common.glsl` | All spec constants, descriptor set bindings, scalar constants (kind tags, sentinels). Single source of truth. |
| `helpers.glsl` | Shared device functions: Wendland C4 kernel + gradient, voxel coord conversions, symmetric mat3 unpack. |
| `bootstrap_half_kick.comp` | One-time backward half-kick at t=0 (`v_0 → v_{-1/2}`). |
| `predict.comp` | Stage 1 — kick + drift + crossing detection. |
| `update_voxel.comp` | Stage 2 — per-voxel compaction + incoming merge. |
| `correction.comp` | Stage 3 — KCG correction matrix + density gradient + kernel sum. |
| `density.comp` | Stage 4 — continuity equation + EOS. |
| `correction_density.comp` | E39 B1 (`V7_FUSED_CORRECTION_DENSITY`, default 1): stages 3 + 4 in one neighbour traversal (correction.comp's code, then density's rate as L_i : S_i with the L_i just written); every site where correction and density run back to back, on slabs whose two kernels take the same particles. B4 variant `correction_density_deep_wall_skip` (`-DDEEP_WALL_SKIP`). |
| `force.comp` | Stage 5 — pressure + viscosity + gravity + PST shift. |
| `wall_extrapolate.comp` | E37 (`numerics.wall_boundary: adami`): the Adami wall pass between density and force (wall pressure + dummy velocity from the fluid neighbours); every slab without a peer (K = 1), the kernel of v7-rc2 byte for byte. |
| `wall_extrapolate_band.comp` | E40: the same computation with the interior / boundary-band modes and the band-voxel dispatch, for an adami slab with a peer (three-layer ghost, `partition_v7.chain_ghost_layers`): the interior pass in phase B, the band pass + the inner ghost column as self in phase C. |
| `wall_boundary.glsl` | The wall option (`numerics.wall_boundary`, spec const 100): simple, adami, crossing. Its last section (behind `#ifdef WALL_CROSSING`) is the crossing mode: the rules, spec consts 120-127, the transient `wall_crossing_fluid_inverse` buffer (set 0 binding 12) and the two functions of the geometry (`wall_crossing_distance_to_wall`, `wall_crossing_depth_behind_wall`: an axis-aligned box). With `numerics.wall_crossing.geometry: pairwise` (spec const 128; the default since 2026-11-19, together with `continuity_wall_component: full`, `pressure_wall: reflection` and `delta_wall: reflection`: the complete scheme) the geometry is one function, `wall_crossing_pair_geometry` (the face the segment i -> j leaves the box through: its normal, the pair's d_ij / phi_ij, the wall particle's mirror point), which the two reflections (`pressure_wall: reflection`, spec const 129; `delta_wall: reflection`, spec const 116 = 3) build on. |
| `correction_density_wall_crossing` / `force_wall_crossing` (variants) | `numerics.wall_boundary: crossing`: `correction_density.comp` / `force.comp` compiled with `-DWALL_CROSSING` (`compile_shaders_v7.py` `SHADER_VARIANTS`). A crossing slab builds its `correction_density_*` and `force_*` pipelines from them; the plain builds (what simple and adami run) keep their bytes. No wall pass: a wall particle keeps rho0 and its prescribed velocity, a fluid particle continues its own fields across the wall. Since wall store round 4 (`claude/wall_store_report.md` section 10) crossing's default modules are builds of the copies below, not these. |
| `correction_density_lean.comp` / `force_lean.comp` | Copies of `correction_density.comp` / `force.comp`; without a macro they compile to the same bytes as the originals, plain and with `-DWALL_CROSSING` (`compile_shaders_v7.check_lean_copies` fails the compile otherwise). Macros (`compile_shaders_v7.LEAN_VARIANTS`): `LEAN_ZERO_Z` (a) 2-D, z of every position and velocity read set to 0 after the read; `LEAN_DISTANCE_SQUARED` (b) the support test on r^2; `LEAN_KERNEL_RANGE` (e) W and grad W without their own range tests; `LEAN_FORCE_FACTORED` (d) force only, M_i out of the pair sums; `WALL_CROSSING_NEAR_WALL_LANES` k invocations per near-wall particle (spec const 141). **Crossing's defaults (wall store rounds 4-5):** 2-D `correction_density_wall_crossing_lean_zero_z` and `force_wall_crossing_lean_zero_z` on both pipelines of a split pass, the near-wall force `force_wall_crossing_lean_zero_z_factored`; 3-D the plain crossing builds and the near-wall force `force_wall_crossing_lean_factored` (64 registers instead of 72). When the lanes rule picks k = 4 (spec const 141; every 2-D cavity measured, not the 3-D ones) the two near-wall pipelines use the same builds with `_near_wall_lanes`; the fused pass takes the wall pairs of S in the wall segment's loop (spec const 142 = 0). `V7_WALL_CROSSING_ZERO_Z=0` / `V7_WALL_CROSSING_FORCE_FACTORED=0` / `V7_WALL_CROSSING_WALL_RATE_LOOP=after_store` / `V7_WALL_CROSSING_NEAR_WALL_LANES=1` take the items back one at a time (all four = 262156d's modules, bit-identical). Item (e) stays the experimental `V7_FLUID_SEGMENT_KERNEL_RANGE=1`. Simple and adami keep the plain builds; simple's (a) is the experimental switch `V7_FLUID_SEGMENT_ZERO_Z=1` (off by default). `DISPATCH_TIMELINE` (the `*_timeline` builds, `V7_DISPATCH_TIMELINE=1`, diagnostic): per workgroup of a split dispatch, the SM id and the realtime clock at start and end (set 3 binding 12). |
| `shift_correction.glsl` | General geometry round 3 (`numerics.shift_correction: directional / gradient`, `claude/general_geometry_report.md` 第三轮): the velocity and density of a shifted particle corrected by (∇f)·δr. Included only by the `SHIFT_CORRECTION` builds (`compile_shaders_v7.SHIFT_CORRECTION_VARIANTS`: `<crossing module>_shift_correction` from the lean copies, and `predict_shift_correction`), so every other module keeps its bytes and `off` runs the modules it always ran. Spec consts 150 (1 directional = A: the shift summed in the fused pass, the directional velocity sum in force; 2 gradient = B: (∇v, ∇ρ) in the generic gradient store, the product in force's epilogue), 151 (unit tests: the displacement prescribed), 152 (predict's build: the pending correction only, the defrag command's apply). Set 0 binding 16 `shift_correction` (g_v, g_ρ: force → next predict), binding 17 `field_gradient` (the per-particle gradient store, DIMENSION vec4 per field). |
| `micropolar.glsl` | The micropolar terms on wall_boundary crossing (case.yaml `physics.micropolar`, `claude/micropolar_crossing_report.md`; included only by the `*_micropolar` builds, `compile_shaders_v7.MICROPOLAR_VARIANTS`): the model and its operators, set 0 bindings 18 `angular_velocity` / 19 `angular_acceleration` / 20 `micropolar_readout` / 21 `micropolar_diagnostics`, the walls' rows (w_i - w_j = (w_i - w_b) / t_ij; w_b = 0 or the body's angular velocity, the body table's `[5 b + 1].w`), the transport of w over a link, spec constants 171-186. The free wall (`physics.micropolar.wall_micro_rotation: free`, the `*_micropolar_free_wall` builds of force, macro `MICROPOLAR_FREE_WALL`, `compile_shaders_v7.MICROPOLAR_FREE_WALL_VARIANTS`; a fluid with xi = 0 only): a wall pair takes the fluid's own w continued linearly to the record's place, w_i - w_j = G_w (r_i - r_j) with G_w = A_f^-1 sum_fluid V_j (w_j - w_i) grad W_ij (the fluid-only matrix of the pressure rule), instead of a body's micro-rotation. |
| `micropolar_internal_parts.glsl` | DIAGNOSTIC (case.yaml `physics.micropolar.internal_parts`, off by default; 2-D; `claude/momentum_balance_report.md`, part 2): the `*_micropolar_internal_parts` builds of force (`compile_shaders_v7.MICROPOLAR_INTERNAL_PARTS_VARIANTS`) also write, per particle, the fluid pairs' pressure, viscous and c curl w sums with M_i grad W and with grad W into `micropolar_internal_parts` (set 0 binding 22), in a loop of its own after force's outputs, so the pass itself stays bit for bit the same. |
| `_test_common.comp` | Smoke test: empty kernel including `common.glsl`, used to detect regressions in bindings/spec constants. |

Compiled `.spv` artifacts coexist alongside source. Build via
`compile_shaders.py` at repo root. `_test_common.comp` is auto-skipped from
optimized build (compiled once unoptimized as a sanity check).

---

## Conventions

**1-based indexing throughout the SPH pipeline.** Every id is in `[1, N]`,
with `0` reserved as the universal "unallocated / dead / empty" sentinel:

- `particle_id ∈ [1, POOL_SIZE]` — slot 0 of every particle buffer is unused
- `voxel_id ∈ [1, TOTAL_VOXEL_COUNT]` — slot 0 of every voxel buffer is unused
- `slot_entry ∈ [1, POOL_SIZE]` (when storing particle refs in voxel buffers)

Shader entry: `uint self_particle_id = gl_GlobalInvocationID.x + 1u;`
followed by `if (self_particle_id > POOL_SIZE) return;` for padding threads.

Per-voxel kernels (currently only `update_voxel`) use `TOTAL_VOXEL_COUNT`
in the bound check.

**Voxel coords stay 0-based** (spatial coord `0..GRID_DIM-1`). The 1-based
voxel_id is encoded as `coord.x + coord.y·Dx + coord.z·Dx·Dy + 1` (the +1
makes 0 a valid sentinel). `helpers.glsl` provides `own_coord_of(vid)` and
`own_voxel_id_of(coord)` to bridge the two.

**Shared helpers go in `helpers.glsl`**. Per-shader local helpers (functions
only one shader uses) stay local to that .comp file.

**No abbreviations in identifiers**. `correction_matrix` not `M`,
`smoothing_length` not `h`, `neighbor_particle_id` not `pid_j`. Math
notation (W, ρ, ∇, ξ) is fine in comments.

**`#include "common.glsl"` then `#include "helpers.glsl"`** at the top of
every `.comp` file. Both are header-guarded.

---

## Material / kind handling per kernel

| Kernel | FLUID | BOUNDARY | ROTOR | INLET | DEAD (vid=0) |
|---|---|---|---|---|---|
| `bootstrap_half_kick` | run | skip | skip | skip | skip |
| `predict` | run | skip | skip | skip | skip |
| `update_voxel` | per-voxel kernel; not per-particle | | | | |
| `correction` | run | run | run | run* | skip |
| `density` | run | run | run | skip | skip |
| `force` | run | run | run | skip | skip |
| `defrag` (TBD) | — | — | — | — | — |

\* `correction` does not skip INLET because doing so would require pulling in
`material[pid] + material_parameters[group]` (~52 B/particle) just for the
kind check — for typical inlet population (< 1% of pool) this costs more than
it saves. INLET particles' correction outputs are written but unread (they
never appear as neighbors).

ROTOR particles compute the full force/density/correction in V0 even though
predict skips them (no motion). This is a deliberate carry-over from legacy;
rotor coupling will be revisited in V0+.

---

## Buffer access matrix

Reads (R) and Writes (W) per kernel. See `common.glsl` for binding numbers.

| Buffer (set 0 unless noted) | bootstrap | predict | update_voxel | correction | density | force |
|---|---|---|---|---|---|---|
| `position_voxel_id` | R | R/W | R/W (kill) | R | R | R |
| `density_pressure` | — | — | — | R | R | R |
| `density_pressure_scratch` | — | — | — | — | W | — |
| `velocity_mass` | R/W | R/W | R/W (kill) | R (mass via .w) | R | R |
| `acceleration` | R | R | — | — | — | W |
| `shift` | — | R | — | — | — | W |
| `material` (group_id) | R | R | — | — | R | R |
| `correction_inverse` | — | — | — | W | R | R (self) |
| `density_gradient_kernel_sum` | — | — | — | W | R | R (.w only, self) |
| `inside_particle_count` (set 1) | — | — | R/W | R | R | R |
| `inside_particle_index` (set 1) | — | — | R/W | R | R | R |
| `incoming_particle_count` (set 1) | — | atomic R/W | R/W (reset) | — | — | — |
| `incoming_particle_index` (set 1) | — | atomic W | R | — | — | — |
| `material_parameters` (set 3) | R (kind) | R (kind) | — | — | R (kind, eos, ρ_0) | R (kind, ν, R, V) |
| `global_status` (set 3, atomics) | — | atomic W on overflow | atomic W on overflow | atomic W on fallback | — | — |

Notes:
- Density staging is **scratch+copy**: density.comp writes
  `density_pressure_scratch` (binding 2); the simulator's step cmd then
  issues `vkCmdCopyBuffer scratch → primary` so by force.comp the
  canonical `density_pressure` (binding 1) holds ρ_{n+1}, P_{n+1}.
  No ping-pong, no descriptor parity.
- `correction` does not read `material` to skip INLET (see notes above).
- `force` is the most expensive: reads neighbor M, ∇ρ, mass, density, vel for
  pair-averaged formulas; uniform V0 lets us compute pair quantities from
  self only (see `force.comp` header for what's hoisted).

---

## Invariants (consumed across kernels)

These are written into `common.glsl`'s buffer comments where relevant.
Summarized here for orientation:

1. **Contiguous packing** in `inside_particle_index[v * CAP + slot]`: valid
   particle_ids occupy slots `[0, count)`; trailing slots are 0.
   Maintained by `update_voxel.comp`'s Phase 3.

2. **No inlet/dead in voxel buffers**. `inside_particle_index` and
   `incoming_particle_index` never contain inlet or dead particle_ids.
   - `predict.comp` never atomic-appends inlet (kind check) or dead
     (skipped early).
   - Initial Python-side voxelization must skip inlet particles when
     populating `inside_particle_index`.
   - `update_voxel.comp`'s Phase 1 filter (voxel_id mismatch) automatically
     drops dead particles (their voxel_id = 0 ≠ self).

3. **Incoming counter may exceed `MAX_INCOMING_PER_VOXEL`** when predict
   overflows. `update_voxel.comp` clamps via `min(count, CAP)` before
   reading.

4. **1-based id everywhere** with 0 = sentinel (see Conventions above).

5. **Bit-exact integration on Kernel A on ghost** (V1 multi-GPU only;
   not active in V0).

---

## Bootstrap convention (backward half-kick)

Predict's kick formula `v_{n+1/2} = v_{n-1/2} + a_n · dt` consumes the
acceleration left in the buffer by the previous step's force. For step 1 to
produce correct `v_{1/2}` from buffer-stored `a_0`, the buffer must hold
**`v_{-1/2}` (backward offset)**, computed as:

```
v_{-1/2} = v_0 - 0.5 · a_0 · dt
```

`bootstrap_half_kick.comp` does exactly this. Forward bootstrap
(`v_{1/2} = v_0 + 0.5 a_0 dt`) would feed step 1 a stale `a_0` instead of
fresh `a_1`, introducing a permanent O(dt²) trajectory error from step 1.

Full bootstrap sequence (run once before main loop):

1. Python: populate particle buffers from scene IC; run initial voxelization
   to fill `inside_particle_index` (skip inlet).
2. `correction.comp` on x_0
3. `density.comp` on x_0 → ρ_0, P_0
4. `force.comp` on x_0, v_0, ρ_0 → a_0, shift_0
5. `bootstrap_half_kick.comp` → v_{-1/2}
6. Enter main loop at step 1.

---

## Compile

`python compile_shaders.py` at repo root produces `.comp.spv` for every
`.comp` (and the smoke test). Uses `glslc` from VULKAN_SDK with:

- `-O` optimization (dead-code-eliminates unused bindings declared in
  `common.glsl`)
- `-I shaders/sph` so `#include` resolves
- `--target-env=vulkan1.2`

Underscore-prefixed `.comp` (currently only `_test_common.comp`) compile as
smoke tests, unoptimized, useful as regression check after `common.glsl`
edits.

---

## Spec constant ID range plan (see `common.glsl`)

```
0  - 9   : core physics scalars + own grid origin  (id=3 reserved)
10       : multi-GPU bit-exactness toggle (V1)
11 - 13  : own grid dimensions (and TOTAL_VOXEL_COUNT derived)
14 - 16  : correction regularization tunables
17 - 19  : gravity
20 - 29  : voxel layout / micropolar (V0+ reserved)
30 - 33  : dimension + kernel coefficients
34 - 39  : reserved
40 - 49  : SPH numerical parameters (ε_h², PST main, PST anti, ...)
50 - 53  : capacities + workgroup size + POOL_SIZE
54 - 79  : reserved
80 - 88  : multi-GPU ghost grid (V1)
89 - 127 : reserved
```

The plan above is the V0 one; `common.glsl`'s header has the current table. Ids in use in this tree
(`grep -rhoE "constant_id *= *[0-9]+" *.glsl *.comp`): 0-21, 30-33, 40-62, 80-109, 110 (`local_size_x_id` of
`ghost_send_lanes.comp`), 111-115, and for `numerics.wall_boundary: crossing` (declared in `wall_boundary.glsl`,
compiled only into the `WALL_CROSSING` variants):

| id | name | meaning |
|---|---|---|
| 100 | `WALL_BOUNDARY` | 0 simple, 1 adami, **2 crossing** |
| 120 | `WALL_CROSSING_CONTINUITY` | wall neighbour's velocity difference in the continuity equation: 0 extrapolate, 1 wall_velocity |
| 121 | `WALL_CROSSING_DISTANCE_FLOOR` | lower bound of phi_i in metres (`distance_floor_factor` x particle spacing) |
| 122 - 124 | `WALL_CROSSING_BOX_LOWER_X/Y/Z` | the fluid box, lower corner (world coordinates) |
| 125 - 127 | `WALL_CROSSING_BOX_UPPER_X/Y/Z` | the fluid box, upper corner |
| 116 | `WALL_CROSSING_DELTA_WALL` | `numerics.wall_crossing.delta_wall`: a wall neighbour's density diffusion, 0 extension (the default until 2026-11-19: the density continued across the wall, applied after the loop); the diagnostics, not part of the mode: 1 rest_density (simple's pair term rho0 - rho_i, nothing after the loop), 2 body_force (pair term rho_i g . (r_j - r_i) / c^2 with c^2 = dp/drho of the Tait EOS at rho_i and a_wall = 0, nothing after the loop; no wall contribution without gravity); **3 reflection (the default since 2026-11-19**; not a diagnostic; needs geometry pairwise): the continued density at the wall particle's mirror point r_j' plus rho_i g . (r_j - r_j') / c^2, i.e. value 0's term and, after the loop, -2 delta h c0 (G_i - rho_i g / c^2) . sum_wall V_j |grad W_ij| r / (r^2 + eps^2) (r_j - r_j') (zero when A_f fell back) |
| 117 | `WALL_CROSSING_CONTINUITY_WALL_COMPONENT` | `numerics.wall_crossing.continuity_wall_component`: which part of a wall neighbour's velocity difference enters the continuity equation, **0 full (the default; also until 2026-11-18)**: the whole vector; 1 normal (the default from 2026-11-18 to 2026-11-19): its component along the wall's inward normal, the unit vector from the wall particle to the nearest point of the box, before the continuity rule. The viscous term takes the whole difference with either value |
| 118 | `WALL_CROSSING_VISCOUS_EXTENSION` | `numerics.wall_crossing.viscous_extension`: the continuation of the velocity in force's viscous term, **0 linear (the default)**: (v_w - v_i) (1 + a_j), a_j = d_j / phi_i; 1 quadratic: (v_w - v_i) (1 + a_j)^2 - a_j grad v_i (r_j - r_i), grad v_i = M_0 L_i (I - K_raw L_i)^-1 solved per particle in the fused pass and stored in `wall_crossing_velocity_gradient` (set 0 binding 14: three vec4 per particle, column b of grad v in `.xyz`, the state 0 no wall neighbour / 1 solved / 2 fallback in the first `.w`; a 48-byte stub when both extensions are linear). A particle falls back to the first-order rule for the step when det(I - K_raw L_i) < 0.5, the solution is not finite or L_i itself fell back. |
| 119 | `WALL_CROSSING_CONTINUITY_EXTENSION` | `numerics.wall_crossing.continuity_extension`: the same for the continuity equation, **0 linear (the default)**: the pair terms of constants 120 and 117; 1 quadratic: the wall neighbours' drift is -rho_i tr[(M_w + grad v_i K_raw) L_i] after the loop (the whole vector; a particle that falls back takes the first-order pair terms). Refused by the loader with continuity wall_velocity or without viscous_extension quadratic. |
| 128 | `WALL_CROSSING_GEOMETRY` | `numerics.wall_crossing.geometry`: where a pair's crossing fraction and wall normal come from, 0 nearest_wall (the default until 2026-11-19): phi_i = the distance of the fluid particle to its nearest wall plane, d_j = the distance of the wall particle to the box, n_j = the unit vector from the wall particle to the nearest point of the box; **1 pairwise (the default since 2026-11-19)**: from the face the segment i -> j leaves the box through (the out-of-box axis of j with the smallest s_a = phi_a / (phi_a + d_a)): phi_ij = the distance of i to that face (floored), d_ij = the depth of j behind it, n_ij = its inward normal, 1 / t_ij = 1 + d_ij / phi_ij (`wall_crossing_pair_geometry`). Refused by the loader together with a quadratic extension (a case that writes a quadratic extension has to write geometry nearest_wall, pressure_wall extension and delta_wall extension as well). |
| 129 | `WALL_CROSSING_PRESSURE_WALL` | `numerics.wall_crossing.pressure_wall`: a wall neighbour's pressure in force, 0 extension (the default until 2026-11-19): P_i + G_i . (r_j - r_i); **1 reflection (the default since 2026-11-19**; needs geometry pairwise): the continued pressure at the mirror point plus the body force, P_i + G_i . (r_j' - r_i) + rho_i g . (r_j - r_j'), i.e. force adds (1 / rho_i) L_i M_d (G_i - rho_i g) to the pressure acceleration after the loop, M_d = sum_wall V_j grad W_ij (x) (r_j - r_j') (zero when A_f fell back). |
| 130 | `WALL_CROSSING_VOLUME_CONSTRAINT_ENABLED` | `numerics.volume_constraint.enabled` (**0 = off, the default**; crossing only, `utils/volume_constraint_v7.py`): the constraint on the fluid's total volume in a closed container. With 1 the fused pass adds rho_i x rate to every fluid particle's density rate, rate = `volume_constraint_state.x` (set 0 binding 15, 16 bytes: (rate, theta, 0, 0)), which the host writes at every update: theta = (V_now - V_target) / V_target with V = sum of m_i / rho_i over the fluid particles, rate = theta / relaxation_time. The buffer exists on every crossing slab and is zero until the first update. |
| 131 | `WALL_CROSSING_DISPATCH_CLASS` | organisation (B) (`numerics.wall_crossing.split_dispatch`, the default): which particles a pipeline of a split pass handles, 0 every particle (the bootstrap; organisation (A)), 1 interior (no near-wall flag), 2 near-wall (its voxel is flagged in the wall store). The simulator builds the interior / near-wall pipelines of every split pass with 1 / 2 and dispatches them back to back without a barrier (near-wall first). |
| 134-139 | `WALL_CROSSING_RULE_TYPE_*` | the wall rule kinds of the material table's row (continuity normal / tangential, viscous normal / tangential, pressure, density): 0 = given value, 1 = given normal derivative; fixed at pipeline creation (wall store round 2). Debug: `V7_WALL_CROSSING_RULE_TYPES=table` reads them from the table instead. |
| 140 | `WALL_CROSSING_BODY_MOTION` | 0 every wall body at rest or translating at a constant velocity (v_w = V_b, a_w = 0), 1 general (a body rotates or accelerates); the host chooses from the case. Debug: `V7_WALL_CROSSING_BODY_MOTION=general`. |
| 141 | `WALL_CROSSING_LANES` | (`correction_density_lean.comp` / `force_lean.comp`, the `*_near_wall_lanes` builds) k invocations per near-wall particle in the near-wall pipelines; the simulator's rule (`V7_WALL_CROSSING_NEAR_WALL_LANES=auto`, the default since wall store round 4): k = 4 when 4 x (the slab's initial fluid particles in near-wall voxels) <= warps per SM x 32 x SM count, else 1 (no SM count from the device -> 1); an integer sets k. With a peer the phase-C band pipelines keep k = 1. |
| 142 | `WALL_CROSSING_WALL_RATE_LOOP` | where the fused pass takes the wall pairs of S of a near-wall particle: **0 in the wall segment's loop (the default in 2-D and 3-D since wall store round 4)**, 1 a loop of their own after the epilogue's store (round 2's item S). Bit-identical results. Host: `simulator_v7.WALL_CROSSING_WALL_RATE_LOOP_BY_DIMENSION`, debug `V7_WALL_CROSSING_WALL_RATE_LOOP=combined / after_store`. The diagnostic `WALL_CROSSING_DIFFUSION_SUMMED` build always sums after the store. |

General geometry (branch `v7-crossing-general-geometry`, `claude/general_geometry_report.md` rounds 1-4; declared in
`wall_boundary.glsl` / `shift_correction.glsl`; the host appends 143-153 only for a case with
`numerics.wall_crossing.geometry`, so a box slab's specialization table is the one it always had):

| id | name | meaning |
|---|---|---|
| 143 | `WALL_CROSSING_GEOMETRY` | **0 the axis-aligned box (the default: the box path, bit-identical to tag `crossing-3d-benchmark`)**; 1 the general geometry: the fluid region is the intersection of the fluid sides of analytic primitives (half-space, cylinder / circle, sphere; fluid inside or outside), the plane table holds the primitive table (`[2k]` = direction, word; `[2k+1]` = point, radius), per pair k* = argmin of phi^/(phi^ + d) over the record's primitives, depth ratio d/max(phi, floor), v_w at x_c, a_w at x_j |
| 144 | `WALL_CROSSING_CONDITION_LIMIT` | the gradient guard: above this ‖A_f‖_F ‖A_f⁻¹‖_F the one-sided gradients are 0; 0 = off; general geometry default 29.5 (`condition_limit`) |
| 145 | `WALL_CROSSING_PAIR_COUNTERS` | diagnostic, **0 off (the default)**: 1 counts per step the wall pairs with phi_k* < 0, those with phi below the floor, the largest coefficient and the pairs (set 3 binding 13, atomics in `wall_crossing_general_pair_geometry`; the fused pass and force both run it, so every pair counts twice per step). On with `V7_WALL_CROSSING_PAIR_COUNTERS=1` or whenever `SPH_NONFINITE_CHECK_STEPS` > 0. Off costs no registers; on, the 3-D near-wall force goes 56 → 64 (2-D unchanged) |
| 146 / 147 | `WALL_CROSSING_PRIMITIVE_KINDS` / `_PRIMITIVES_PER_WALL` | the kinds present (bit 0 half-space, 1 cylinder, 2 sphere) and the most primitives of a wall record (1-3), from the case (`V7_WALL_CROSSING_PRUNE=0`: 7 and 3) |
| 148 | `WALL_CROSSING_VELOCITY_BODY` | v_w of **0 the record's body (`junction_rule: stationary`, the default: a lid corner wall is the fixed wall's)** or 1 the crossed primitive's body (`junction_rule: crossed`) |
| 149 | `WALL_CROSSING_PRIMITIVE_ROWS` | 2 x the primitive table's rows: the table copied to shared memory (the default); 0 = read from the storage buffer (`V7_WALL_CROSSING_PRIMITIVE_CACHE=0`) |
| 150 | `SHIFT_CORRECTION_MODE` | `numerics.shift_correction` (only in the `*_shift_correction` modules): 1 directional (A), 2 gradient (B); **off (the default) runs the modules without the code** |
| 151 | `SHIFT_CORRECTION_PRESCRIBED_SHIFT` | unit tests: the displacement given by the host (`V7_SHIFT_CORRECTION_PRESCRIBED=1`) |
| 152 | (predict) | `predict_shift_correction`'s apply-only build (the defrag command adds the pending correction) |
| 143 = 2 | `WALL_CROSSING_GEOMETRY` | phase 2 round 6, only in the `*_mesh` modules (macro `WALL_CROSSING_MESH`): the geometry is a triangle mesh / polyline (`geometry.mesh`); the pair geometry comes from a signed-distance texture (`sampler3D` at **set 1 binding 15**, R32_SFLOAT, one slice in 2-D, linear filter, clamp to edge) and the wall record's layer number. The primitive table is not read (146, 147, 149 stay at their defaults) |
| 154 | `WALL_CROSSING_SDF_REFINE` | `geometry.mesh.refine`: the extra sample at the first crossing estimate and one regula-falsi step for **0 no pair (`none`, "level 2")**, **1 the pairs of a flagged wall (`flagged`, the default, "level 3")**, 2 every pair (`all`, diagnostic) |
| 155-157 | `WALL_CROSSING_SDF_ORIGIN_X/Y/Z` | the position of texture coordinate 0 (the first texel's centre less half a texel) |
| 158-160 | `WALL_CROSSING_SDF_SCALE_X/Y/Z` | 1 / (texel count x texel size) along each axis |
| 161 | `WALL_CROSSING_SDF_LAYER_SPACING` | dx: a wall of layer k has sigma_j = -(k + 1/2) dx. In a mesh case the wall record's identity bits 0-3 hold k and bit 4 the flag (within h of a feature edge, or radius of curvature < `flag_radius` h) instead of the plane ids |
| 162 | `WALL_CROSSING_SDF_FORMULA` | phase 2 round 7, only in the `*_mesh_normal` modules (macros `WALL_CROSSING_MESH` + `WALL_CROSSING_MESH_NORMAL`; `geometry.mesh.crossing`): the crossing from sigma_i, n_i (the texture, once per near-wall fluid particle and pass: 1 + 2 samples per axis) and the wall record's d_j, n_j, no sample per pair. 0 `hermite` (the zero of the cubic through the two ends' values and slopes, two Newton steps from s0, DIAGNOSTIC), 1 `planes` (the first of the two ends' tangent planes, DIAGNOSTIC), **2 `normals` (the default: planes for a wall whose flag bit is set = within h of a feature edge, hermite for the others)** |
| 163 | `WALL_CROSSING_SDF_TEXEL` | the texel (the step of n_i's central differences) |
| 164 | `WALL_CROSSING_SDF_WALL_SHIFT_VOLUME` | **0 the particle shifting's wall terms take the fluid particle's volume**, 1 the wall record's (`numerics.wall_crossing.wall_shift_volume wall`; in the other builds this switch is the `force_*_wall_volume` modules) |
| 165 | `WALL_CROSSING_SHIFT_VOLUME_INVERSE_REFERENCE` | phase 2 round 9, only in force's `*_wall_volume`, `*_mesh_normal` and `*_mesh_planes` modules (declared in `force_lean.comp`): **0 the wall terms of the particle shifting take the wall record's volume as it is (`wall_shift_volume wall`)**, > 0 = 1 / the walls' uniform volume: the weight is the fluid particle's own volume x the record's volume / the uniform one (`wall_shift_volume relative`, the default with `wall_volume local` since round 9) |
| 166 | `PRESSURE_TERM` | hs1 (`claude/hydrostatic_hs1_report.md`), declared in `force.comp` and `force_lean.comp` (every force module): **0 `switch` (the default): the pair term of the pressure force is (P_j + P_i) when P_i > 0 or the particle is near a free surface (kernel sum < 0.75), (P_j − P_i) otherwise**; 1 `difference` (`numerics.pressure_term difference`, a crossing slab only): (P_j − P_i) for every particle not near a free surface, near_surface keeps the sum. A select at the four pair sites (fluid and wall neighbours of both files), no data branch; the host appends the entry only with `difference`, so a default slab's specialization is unchanged (canonical voxel lists 200 steps bit-identical before / after) |
| 153 | `WALL_CROSSING_VELOCITY_PROFILE` | round 4, **0 off (the default: the code is left out)**; 1 a body's `velocity_profile`: v_b(x) = V_b 16 s²(1 − s)² on [0, 1] (0 outside), s = (x − p0)·t/L, t = V_b/\|V_b\|, at x_c (the smooth lid; translating bodies only). The host keeps 1/(L\|V_b\|) and −(p0·t)/L in the w of body rows 0 and 2 |
| 21 | `MICROPOLAR_THETA` | declared in `common.glsl`; the host sets it only on a micropolar case: the micro-inertia Theta = j (m^2) |
| 171 | `MICROPOLAR_REPLICA_LAYERS` | `micropolar.glsl` (the `*_micropolar` builds only, as 172-188): the replica layers, from the inner one, whose `angular_velocity` travels over a link (`GHOST_LAYERS - 1` on a slab with a peer, **0** otherwise) |
| 172 | `MICROPOLAR_READOUT_BODIES` | **0 off (the default)**; n > 0: force writes, per particle, the force and torque of its wall pairs on the bodies 0 .. n - 1 into `micropolar_readout` (`physics.micropolar.readout_bodies`, at most 4) |
| 173 | `MICROPOLAR_SPIN_FROM_VORTICITY` | **0**; 1 only in the bootstrap's extra pipeline of `physics.micropolar.initial: half_vorticity`: force writes w = curl v / 2 and nothing else |
| 174 | `MICROPOLAR_TEST_WALL_FIELD` | TEST ONLY (`V7_MICROPOLAR_TEST_WALL_FIELD`, `micropolar_units.py operators`), **0** in every run: 1 = a wall pair takes w_b from the linear field of 175-186 at its crossing point |
| 175-186 | `MICROPOLAR_TEST_OFFSET_{X,Y,Z}`, `MICROPOLAR_TEST_GRADIENT_{XX..ZZ}` | the test field w(x) = offset + gradient x (read only with 174 = 1) |
| 187 | `MICROPOLAR_GIVEN_ROTATION_BODIES` | **0 (no body has one)**; B > 0 = the number of bodies of the body table when a body's key `micro_rotation` gives w_b as numbers (2-D: a number about z; 3-D: three numbers): the simulator of a micropolar case then appends one vec4 per body after the table's 5 B rows, `[5 B + b] = (w_b, 1)` for such a body and 0 for the others (which keep 0 / follow), and a wall pair of such a body takes that w_b (`wall_crossing_body_micro_rotation`; `claude/micropolar_mechanism_report.md`, M1). Without such a body the table's buffer and the blob are the ones they were |
| 188 | `MICROPOLAR_DIAGNOSTICS` | **0 off (the default)**; 1 (`physics.micropolar.diagnostics: true`): force also writes, per particle, the two sums `curl v` and `lap w` of its pass into `micropolar_diagnostics` (set 0 binding 21, two vec4 per pool slot; a 16-byte stub when off) for the energy terms the host sums (`SphSimulatorV7.readback_micropolar_diagnostics`, `micropolar_chapter.energy_terms`). Nothing the step reads changes: on against off is bit-identical on frozen states (`micropolar_units.py mechanism-check`) |

The particle generation of the general geometry's lattice fill has switches of its own that change **no** shader and
**no** specialization constant (host only, `wall_geometry_v7.py` / `case_loader_v7.py`; rounds 5-8 of the report):
`lattice_fill.wall_layout: lattice | fitted` (fitted = walls in layers parallel to every surface),
`lattice_fill.hole_fill: true | false` (fitted only, default true: dropped candidates at least 0.7 dx from every wall are
put back), `lattice_fill.tie_tolerance` (fitted only, in dx, default 1e-6: the ownership rule keeps every candidate whose
depth is within this of the deepest; 0 = rounds 6-7), `lattice_fill.fluid_fill: standoff | standoff_scaled | flush` (the other two scale the fluid
material's mass by f = |Omega| / (N_f dx^d), start it at rho0 f and make the volume constraint's target sum m / rho0, so
`MaterialParameter.volume` - and with it `particle_mass` and PST's `volume_ij_uniform` - carries the factor f), and the
DIAGNOSTIC `lattice_fill.wall_lattice`. The material table's `particle_mass` is rest_density x volume x the host-only
`MaterialParameter.mass_factor` (1 except with the round-7 diagnostic `V7_FLUID_FILL_MASS_ONLY=1`).

**Default rule (round 9)**: the loader gives `wall_layout`, `hole_fill`, `fluid_fill` and `fluid_relax` a case does not
write by the geometry (`wall_geometry_v7.DEFAULT_RULES`, `resolve_lattice_fill_defaults`) and prints one line saying
which rule chose what: 2-D closed and full, and 3-D closed and full with half-spaces only (or curved primitives only) ->
fitted, hole fill, flush, relax on; 3-D closed and full with curved primitives AND half-spaces -> lattice, standoff, off
(the fitted layout is unverified on curved-flat edges, round 8 lost a particle there); not closed inside the extent (a
free surface) -> lattice, standoff, off as before. "Closed": no lattice point within h of the extent's faces has
sigma > 0 (flush's own test). A key the case writes wins and pulls its dependants (hole_fill / tie_tolerance -> fitted,
fluid_relax on -> flush). Every case of rounds 1-8 writes the old values out. The rule changes no shader either.

`lattice_fill.fluid_relax: off | on` (round 8; on needs `fluid_fill: flush` and a closed region) relaxes the
fluid before t = 0 with the standalone module **`fluid_relax.comp`** (not part of the solver; driven by
`experiment/v7/utils/fluid_relax_v7.py` from the loader, on Vulkan device `V7_FLUID_RELAX_DEVICE`, default 0). Two passes
per iteration over a host-sorted cell list (cell = h): the correction matrix and kernel sum with the solver's
regularization and symmetric packing, then `force.comp`'s PST (main + anti, K^4 blend, R term), walls in every sum and
fixed. Spec constants 0-17 of its own (dimension, support, kernel and gradient coefficients, dx, PST factor and anti
coefficient, the three regularization constants, the uniform volume, grid size, cell size, grid origin). The host
multiplies the shift by 3, clamps it to 0.05 dx, pushes fluid with sigma_k < 0.1 dx back to 0.1 dx and stops at a step
rms < 1e-3 dx or 500 iterations; the fluid then starts at rho0. Adding it changed none of the 113 existing modules.

`lattice_fill.wall_layout: layered` (general geometry phase 2, round 1; `claude/general_geometry_phase2_report.md`
第一轮) with `lattice_fill.layer_corner: sharp | round` lays the walls of layer k on ONE surface for the whole region,
depth d_k = (k + 1/2) dx behind the wall (sharp: the boundary of Omega moved d_k into every primitive's solid side;
round: the distance d_k from the wall), seeds from the lattice, projected, deduplicated at 0.25 dx and relaxed: every
wall pair pushes apart ((1 - r / r_c)^2, r_c = 1.5 dx) and every particle is projected back onto its layer, to a step rms
< 1e-3 dx. The pair sums run in the standalone module **`wall_layer_relax.comp`** (not part of the solver; driven by
`experiment/v7/utils/wall_layers_v7.py` from the loader, on Vulkan device `V7_FLUID_RELAX_DEVICE`, default 0; spec
constants 0-9: dimension, r_c, grid size, cell size, grid origin, and the DIAGNOSTIC SAME_LAYER_ONLY, default 0). With
layered walls the fluid relaxation uses the faster host loop `relax_fast` (the same fluid_relax.comp). Adding it changed
none of the 114 existing modules.

Phase 2, round 2 (`claude/general_geometry_phase2_report.md` 第二轮; host only, no module added or changed, the 115
SPIR-V files byte-identical): `layer_corner` unwritten is now `round` (round 1: sharp; every existing case writes it).
`lattice_fill.layer_count_correction: off | on` (layered, 2-D only, off unless written): a closed layer loop whose mean
spacing is more than 5 % off dx gets round(length / dx) points, then the wall relaxation runs again (it fixes the box with
a cylinder but spoils the circle and Taylor-Couette R1/h = 10, so it stays off). Default rule 5, checked before rules
1-3: a closed, full region with a corner or an edge whose fluid angle pi - arccos(n_a . n_b) is below 85 degrees
(`wall_geometry_v7.fluid_corner_angles`) -> lattice, standoff, off, the reason printed; a case that writes `layered` on
such a corner runs as written with a WARNING line. The defaults for other closed regions are unchanged (round 9's rule:
layered only when a case writes it).

Phase 2, round 3 (`claude/general_geometry_phase2_report.md` 第三轮; host only, no module added or changed):
`lattice_fill.layer_seeding: lattice | poisson` (layered only; unwritten = lattice, rounds 1-2; written, it implies
layered). poisson seeds the layers independently of the lattice's angle to the wall: candidates on the fill lattice
halved, each jittered within its own dx/2 cell (fixed seed; without the jitter the picked density still depends on the
angle, 0.66-1.25 / dx^(d-1)), sent to the nearest layer and projected, then picked layer by layer in one fixed random
order at r_min = 0.665 dx (2-D) / 0.747 dx (3-D), calibrated on flat walls to <= 0.5 % of 1 / dx^(d-1) at every
orientation; the wall relaxation as before. The default rule's line now names the geometry class (box: half-spaces at
right angles; no corners or edges; other; acute); the rules' values did not change (round 3: the circle's deepest layer
+3.5 % vs the 3 % line, the hexagon's max speed 1.68x the lattice, and the rotated cavities - smooth lid 0.28 % / 0.45 %
off axis-aligned at 30 / 45 degrees, a 2.7 pp translation pair with one intermittently unsteady run - kept poisson from
the defaults).

Phase 2, round 4 (`claude/general_geometry_phase2_report.md` 第四轮; no module added or changed, no SPIR-V changed):
`lattice_fill.layer_seeding: structured` (2-D, layer_corner round only; host): the boundary split into faces at its
vertices, equal cells face by face (a line face's rows the same in every layer, a whole circle the fitted ring bit for
bit) and one corner piece per vertex and layer (the faces' end cells + the arc of radius d_k) of round(L_c / dx) equal
cells; no seeding, no relaxation. `lattice_fill.layer_relaxation: joint | per_layer`: per_layer sets
wall_layer_relax.comp's spec constant 9 (round 1's DIAGNOSTIC same-layer switch, V7_LAYER_SAME_ONLY) to 1, so the
module is unchanged. Defaults: 2-D unchanged (structured passed the turned cavities - smooth lid 0.013 % off
axis-aligned at 30 and 45 degrees, uniform-lid translation 0.011 pp - and the box-cylinder, but failed the hexagon's
hydrostatics, max 2.03x the lattice);
3-D: an unwritten layer_seeding is poisson and an unwritten layer_relaxation per_layer, and the new default rule 6
gives a closed, full 3-D region of the class other (non-right or curved-flat edges, none acute) layered + round +
poisson + per_layer + flush + relax; the 13 earlier cases these change have their old values written out.

Phase 2, round 5 (`claude/general_geometry_phase2_report.md` 第五轮, the close of the first half; no module added or
changed, no SPIR-V changed): 2-D defaults changed - an unwritten layer_seeding is structured in 2-D when structured is
defined (layer_corner round, layer_count_correction not on, no layer_relaxation written; else lattice), and the new
default rule 7 gives a closed, full 2-D region of the class other (non-right corners or curved-flat corners, none
acute) layered + round + structured + flush + relax (judged before rule 1): on the hexagon structured's max speed is
1.06x and its rms 0.93x phase 1's fitted (medians of 3 + 3). Boxes and the no-corner class keep rule 1 (fitted). The 17
earlier cases these change have their old values written out. Rule 6 stays on the non-right polyhedra: on a regular
hexagonal prism its runs keep every particle, while the lattice + standoff control blows up at t = 0.72 (a judgement
call - the brief's line, rms <= 1.2x the lattice, cannot be evaluated; against rule 2's fitted walls, where they would
revert, rule 6 is 1.19x on rms (1.13x on the same machine) and 0.76x on max). Lattice walls are not safe on 3-D
slanted planes (cause not investigated).

Phase 2, round 6 (`claude/general_geometry_phase2_report.md` 第六轮: triangle meshes, round 1). **Mesh input**:
`numerics.wall_crossing.geometry.mesh` = `{files: [{file, groups: {name: body}, fluid: inside | outside}], use: region |
texture, refine: none | flagged | all, feature_angle_degrees: 30, flag_radius: 5 (in h), texture_spacing: 1 (in dx)}`;
3-D: a closed triangle mesh (OBJ faces, STL binary or ASCII), 2-D: closed OBJ polylines (`l`, z = 0); normals out of
the fluid; `primitives` optional (the region is the intersection). `use: region` makes the walls (layered + round;
structured in 2-D with a mesh alone, else poisson, per-layer relaxation in 3-D), the flush relaxed fluid and the wall
store from the mesh (host: `utils/wall_mesh_surface_v7.py` exact distance, pseudonormal sign, checks, feature edges;
`utils/wall_mesh_v7.py` the layered generator's interface, the signed-distance grid, the walls' layer and flag bits);
`use: texture` is a DIAGNOSTIC (the primitives make the particles, the mesh only the texture). **12 new modules**
`<module>_mesh` (macro `WALL_CROSSING_MESH`; `compile_shaders_v7.MESH_VARIANTS`: the fused pass and force, plain / zero_z,
force also factored, each with the lanes build), run by a slab whose wall source carries a grid
(`simulator_v7._mesh_module_suffix`); the 115 earlier modules are byte-identical. Pair geometry
(`wall_crossing_mesh_pair_geometry`, the four outputs of `wall_crossing_general_pair_geometry`): one sample sigma_i per
near-wall fluid particle and pass, s0 = sigma_i / (sigma_i - sigma_j) with sigma_j from the wall's layer, and for the
pairs spec const 154 selects one more sample and a regula-falsi step; the normal is the wall record's mirror
displacement. `_test_wall_mesh.comp` (not compiled by the script) runs these functions on host-given pairs
(`experiment/wall_crossing/geometry_p2_round6.py texture | pairs`). Results: the 2-D turned cavity matches the analytic
pair geometry to 0.03 %; Taylor-Couette matches at R1/h = 20 but not at 10 (the flag radius 5 h leaves those walls at
"level 2"); the 3-D turned cube's kinetic energy is 2.2 % low (the pairs of walls within h of an edge); the texture
path is 5-15 % FASTER than the analytic one. A 3-D lattice-walled region prints a reminder when a plane holds exactly
one lattice axis (`wall_geometry_v7.lattice_wall_reminder`; the hexagonal prism's four such faces leak).
**The wall-volume experiment** (both switches off by default, 9 more modules, the 127 before them byte-identical):
`lattice_fill.wall_volume: uniform | local` (2-D layered + structured walls: the material's volume x the spacing along
the layer / dx, computed before the fluid relaxation, `wall_store_v7.local_wall_volumes`) and
`numerics.wall_crossing.wall_shift_volume: fluid | wall` (the particle shifting's wall terms take the wall record's
volume: `force_*_wall_volume` builds, macro `WALL_CROSSING_WALL_VOLUME_SHIFT`, and `fluid_relax_wall_volume`, macro
`FLUID_RELAX_WALL_VOLUME_SHIFT`). With both on the hexagon's maximum speed at rest falls from 2.03x to 0.46x the lattice
walls'; either alone does not help.

Phase 2, round 7 (`claude/general_geometry_phase2_report.md` 第七轮: triangle meshes, round 2). **The crossing from the
two ends' distances and normals**: `geometry.mesh.crossing: normals | samples | hermite | planes` (default `normals`;
round 6's cases carry `crossing: samples`, their three levels and `*_mesh` modules unchanged). **12 new modules**
`<module>_mesh_normal` (`compile_shaders_v7.MESH_NORMAL_VARIANTS`; the 136 earlier ones byte-identical), spec consts
162-164. `wall_crossing_sample_fluid_sigma_and_normal` takes sigma_i and n_i (central differences one texel either way)
once per near-wall fluid particle and pass; `wall_crossing_mesh_normal_pair_geometry` (the same four outputs) finds s
without a sample: for a wall within h of a feature edge the first of the tangent planes at i (s_A = sigma_i / -g_i) and
at j (s_B = 1 + d_j / g_j), for the others the zero of the cubic Hermite (two Newton steps from sigma_i / (sigma_i +
d_j)); g_i = n_i . (r_j - r_i), g_j = n_j . (r_j - r_i), n_j from the record's mirror displacement, d_j = (k + 1/2) dx.
With this crossing the record's flag bit means "within h of a feature edge" only (no curvature flag; `refine` and
`flag_radius` are rejected). `_test_wall_mesh_normal.comp` runs the two functions on host-given pairs
(`geometry_p2_round7.py verify`: the device against the host's formula to 1e-7). Results: with exact inputs the formula's
error is next to nothing (95 % quantile of the coefficient error <= 0.01 % on curved walls), with the texture's inputs
(texel = dx) the error left is the texture's (the linear filter's bias on curved walls, the smeared kink of sigma at an
edge: n_i off by 40 degrees within h of an edge). A layer (analytic against normals): the 2-D turned cavity 0.022 % (line 0.05 %), Taylor-Couette R1/h = 10 passes (torque -0.006 pp, v_theta 1.13x; round 6 failed), R1/h = 20 undecided (the analytic runs' own torque scatter, 0.03 pp, exceeds the 0.01 pp line), the turning circle in a 2-D box passes (-0.022 % torque), the turning sphere in a cube FAILS (-0.12 % torque, -0.17 % energy; -0.065 / -0.092 % at a texel of dx / 2), the 3-D turned cube's kinetic energy is 4.5 % low (1.8 % at dx / 2, 0.7 % at dx / 4; round 6's level 2 was 1.5 % low at dx). Cost against the analytic crossing: +2.0 % (N = 100 cube), -12.6 % (cylinders with end plates). **Wall volume**:
`lattice_fill.wall_volume local` now also for poisson-seeded layers (2-D, 3-D, a mesh's: the wall's area on its layer from
the seeding's candidates, `wall_store_v7.local_wall_areas`, or from a denser jittered lattice,
`lattice_fill.wall_volume_samples: N`, `wall_layers_v7.slab_sample_counts`); an unwritten `wall_shift_volume` follows
`wall_volume local`; both dimensions' defaults stay uniform (`wall_geometry_v7.LOCAL_WALL_VOLUME_DEFAULT`): the 2-D
circle in a box is 1.12x / 1.13x the uniform volume's rest velocities (line 1.1x), and in 3-D the candidates' area
(8 samples per wall, 23 % scatter) loses every particle at once (dx / 8 samples, 4 % scatter, run).

Phase 2, round 8 (`claude/general_geometry_phase2_report.md` 第八轮: triangle meshes, round 3). **The unified crossing**:
`geometry.mesh.crossing: unified` (NOT the default, which stays `normals`). **12 new modules** `<module>_mesh_planes`
(`compile_shaders_v7.MESH_PLANES_VARIANTS`, macros `WALL_CROSSING_MESH` + `WALL_CROSSING_MESH_PLANES`; the 148 earlier
ones byte-identical). **No new spec constant**: 163 (the texel) and 164 (the shift's wall volume) are declared in these
builds too, with the meaning they have in the `*_mesh_normal` builds; 162 is not read. **The wall record keeps its
32 B but in these builds its 12 bytes of the mirror displacement hold two planes, read as integers** (`WallParticle.
planes_identity`, a `uvec4`: the words can be NaN patterns and must not pass through a float): x = n_1, y = n_2
(octahedral, 16 + 16 bits), z = c_1 | c_2 << 16 (16 bits each over [-h, h]); a plane k = a unit normal n_k into the fluid
and c_k, the signed distance of r_j to it. Identity bits 0-3 the layer k, 4 unused, **5-15 kappa_j h** (11 bits over
[0, 2]: the largest curvature of plane 1's face), **16 "the nearest point is on a feature edge", 17 "the mirror fell back
to the nearest point"**. The host side is `utils/wall_planes_v7.py` (plane 1: the tangent plane at the wall's nearest
point, or the more curved face at a feature edge; plane 2: the other face of the nearest feature edge within h, else
c_2 = +h, which never acts; kappa from the mesh's own corner normals). `wall_crossing_sample_fluid_sigma_corrected`
takes sigma_i once per near-wall fluid particle and pass (1 + 2 samples per axis, no normal): the linear filter less
its second-order term, sigma_lin - 1/2 sum_k u_k (1 - u_k) D_k. `wall_crossing_mesh_planes_pair_geometry` (the same
four outputs, and the mirror displacement rebuilt from the planes) has **no branch on data**: a_k = c_k - n_k . dr, a
plane acts iff a_k > 0 and c_k < 0, s_2 = a_2 / (a_2 - c_2), plane 1 with eps = clamp(sigma_i - a_1, +-0.75 kappa_j
t^2) (and >= -a_1): s_1 = 2 (a_1 + eps) / (B + sqrt(B^2 - 4 eps (a_1 + eps))), B = (a_1 - c_1) + 2 eps; s = min(s_1,
s_2); every condition is a `mix` / `min` / `max` / `clamp` (`geometry_p2_round8.py branches`: 12 OpSelect, the only
data-dependent branches are the debug pair counters'). `_test_wall_mesh_planes.comp` runs the two functions on host-given
pairs (`geometry_p2_round8.py verify`: the device against the host's formula to 4e-7). Results (report 第八轮): the three
conditions of the host comparison hold (pairs off by > 10 % in the cube's edge group 3.48 % -> 0.016 % of all pairs);
A layer against analytic: the 2-D turned cavity 0.018 %, the 3-D turned cube's kinetic energy +0.02 % (round 7's
normals -4.4 %), the turning circle passes, the turning sphere -0.12 % with a mesh of edge dx (FAILS; -0.02 % at dx / 2,
+0.01 % with the planes from the sphere's formula), **Taylor-Couette R1/h = 10 FAILS (v_theta 1.205x, torque -0.007 pp:
the polyline's facet normals; 0.945x with the circles' formula; round 7's normals 1.258x on the same measure), which is
why it is not the default**; cost -1.1 % (N = 100 cube) and -10.9 % (cylinders with end plates) against analytic.
Limits: a reflex feature edge needs the LAST of the two crossings (not done); at a vertex of three faces two planes are
kept and the mirror displacement of the walls nearest to the vertex cannot be rebuilt; on a strongly convex wall
(R/h = 5) 0.3 % of the pairs have the fluid particle behind plane 1 and take the solid guard. `planes_source:
primitives` is a TEST key (texture and planes from the primitives' formulas). Wall volume: **the 2-D default is now
local** for layered + structured walls (`LOCAL_WALL_VOLUME_DEFAULT[2]`; the 44 cases it would change carry
`wall_volume: uniform`), 3-D stays uniform (shelved: with area samples of dx / 32 the cube is still worse);
`lattice_fill.wall_volume_samples` goes to 32, from 16 on with sigma interpolated from exact nodes of dx / 8 in a thread
pool (`wall_layers_v7.slab_sample_counts_interpolated`).

Phase 2, round 9 (`claude/general_geometry_phase2_report.md` 第九轮 and 第二期小结: triangle meshes, round 4). **`crossing:
unified` is the default of a mesh.** The pair path of the `*_mesh_planes` modules changed in two places, still without a
branch on data (15 OpSelect): **identity bit 4 = plane 2's feature edge pokes into the fluid** (fluid angle > 180
degrees): s = max(s_1, s_2) with a plane that does not act counting 0 (elsewhere min, a plane that does not act counting
2); and **plane 1 acts iff a_1 + eps > 0** (the corrected distance; eps is no longer bounded below by -a_1, and the
spans of phi and d use a_1 + eps). The planes themselves come from the host with **smooth normals** (`wall_planes_v7.
corner_normals`: a face's normal = its interpolated corner normals), the plane through the vertex for a wall nearest to
a vertex of three faces, and the second plane out to sqrt(2) h at an edge that pokes into the fluid. **Spec const 165**
(`force_lean.comp`): `wall_shift_volume relative`; `fluid_relax_wall_volume_relative` is the fluid relaxation's module
for it (macro `FLUID_RELAX_WALL_VOLUME_RELATIVE`, spec const 18 of `fluid_relax.comp`; the walls are packed with -V_j).
28 modules changed (12 `*_mesh_planes`, force's 8 `*_wall_volume` and 8 `*_mesh_normal`), 1 new, the other 132
byte-identical. Results: per-pair coefficient error on the R1/h = 10 annulus with exact sigma_i 0.63 % -> 0.20 % (95 %
quantile); pairs off by > 10 % next to an edge that pokes into the fluid 0.77 % -> 0; BUT the two run-level lines still
fail with test meshes whose vertices lie ON the circle / sphere (Taylor-Couette v_theta 1.24x, the sphere's energy
-0.13 %): an inscribed mesh is smaller than the surface by ~L^2 / 8R, and meshes of the same edge that enclose the same
area / volume pass (0.91x; +0.005 %).

Phase 2, round 10 (`claude/general_geometry_phase2_report.md` 第十轮 and the updated 第二期小结: the close of phase
2). **No shader changed**: all 161 modules are byte-identical to round 9's. On the host, plane 2 of a wall nearest to a
vertex of three faces is now the face the wall is deepest behind (`wall_planes_v7.wall_planes`, `vertex_face`
"deepest"; those pairs' median error 24 % -> 0.01 %). Measured with these modules: (1) a wall less than h deep behind
THREE faces of a solid that pokes into the fluid (next to a vertex of a cube block) holds only two of them; the pairs
whose line enters through the third face (0.79 % of the block's pairs) take the guard value 9 times in 10, so 0.69 %
of the block's pairs are off by more than 10 %, all of this kind, while every pair at such a solid's EDGES is right;
(2) in a run, fluid particles come to sit ON the edge lines of such a block in 3-D, up to 0.13 dx behind the surface
(none lost; the same with the `*_mesh_normal` modules; not seen at a 2-D corner); (3) **on two cards the
`*_mesh_planes` modules run 15 % slower per step than the analytic crossing** (turned N = 100 cube: 8826 against 7669
us; equal on one card, 9560 us), while the `*_mesh_normal` modules run 5 % faster than the analytic ones and the
`*_mesh` ones 5 % slower. **This is THIS MACHINE (driver 576.88) with the split dispatch (organisation (B)), not the
modules' own cost** (report P10.11): on one local card the `*_mesh_planes` modules run 64 steps/s against the analytic
100 with the split and 100 without it (`V7_WALL_CROSSING_SPLIT_DISPATCH=0`; two cards: 113 -> 140, the analytic ones
130); with the bench's time stamps both run alike; the card is 100 % busy at 410 W instead of 550 W in the slow
runs. The remote card (driver 610.88) runs the same SPIR-V at 104 steps/s for both, and faster WITH the split (95
without). Changing only the order of the two dispatches is erratic (the turned cube 97, the mesh box 62). No default
was changed.

Phase 2, round 11 (`claude/general_geometry_phase2_report.md` 第十一轮: the supplement to the close of phase 2).
**No shader changed and no default changed.** Decided: the split dispatch stays the default for the `*_mesh_planes`
modules; on the local machine (driver 576.88) a mesh case is run with `V7_WALL_CROSSING_SPLIT_DISPATCH=0` by hand.
Recorded on the old driver before any update: with NaN-filled outputs, 24 configurations x 20 repeats (the box path's
crossing / simple / adami, the general path, the `*_mesh_planes` modules with and without the split; each local card
alone and both together) leave no row unwritten. The box path's speed ratios hold on the remote driver 610.88 (crossing
/ simple 0.90-0.93 from 500^2 up and in 3-D, crossing / adami 0.74-0.85; only the 2-D 250^2 case moves, by 5-8
percentage points). The near-wall flags (`wall_store_v7.near_wall_flags`: a voxel whose cube is closer than h to a
wall) mark 9 dx of fluid per axis in the box path's N = 100 cavity and 13 dx in the mesh path's, whose grid origin
(from the particles' bounding box) falls at the worst place; a `geometry.frame` moves it (349k -> 252k near-wall fluid
particles) but the step rate gains 0.7 % only.

Free: none in 116-130. `_test_seam_layout.py` (`check_packed_shader_layout`) fails when one id names two constants.

---

## V0 simplifications (to be revisited in V0+)

- **Globally uniform mass / viscosity / radius / volume**: force.comp does
  NOT read neighbor MaterialParameters (uses self's values for all
  pair-averaged quantities). To enable multi-phase, restore neighbor reads
  inside the loop and compute harmonic means — see `force.comp` header.

- **No multi-phase rest_density scaling** in density's ψ_ij: legacy form
  `ρ_j · (ρ_0i / ρ_0j) - ρ_i` simplified to `ρ_j - ρ_i`.

- **No micropolar terms** (a_transfer, aw_*, curl_u in legacy force).

- **No rotor analytical motion**: rotor particles run all kernels but
  don't actually move (predict skips them).

- **No inlet spawn kernel**: inlet templates exist as static particles in
  the pool; no new particles are emitted at runtime. ⚠ Defrag does not
  preserve inlet pool slots — `defrag.comp` only walks
  `inside_particle_index`, which by invariant excludes inlet kind. Any case
  that has INLET particles in the main pool will lose them after the first
  defrag. The current lid case has no INLET so this is dormant; V0+ inlet
  spawn must redesign the defrag path (e.g. dedicated inlet pool list, or
  rebuild inlet slots from `inlet_template` post-defrag).

- **No async multi-GPU**: ghost bindings declared in `common.glsl` (set 2)
  but `GHOST_DIMENSION_*` spec constants are 0, so all ghost-related branches
  are dead-code-eliminated.

- **Per-particle dispatch over POOL_SIZE**: inlet/dead particles are not
  excluded at the dispatch level. Each kernel does its own bounds + kind
  check. Adding indirect dispatch (with maintained `alive_count`) deferred
  until inlet/outlet logic is implemented.

- **No bit-exact integration**: `STRICT_BIT_EXACT` spec constant exists but
  is unused in V0 (no `precise` qualifiers in main kernels). V1 multi-GPU
  ghost integration will need this.

---

## What's NOT here yet

- `update_dispatch.comp` — 1-thread helper to update DispatchIndirectBuffer.
  Skipped in V0 because all kernels dispatch over POOL_SIZE directly.
- `inlet_spawn.comp` — spawn new fluid particles from inlet templates. V0+.
- Ghost-related kernels (pack/unpack/sync) — V1 multi-GPU.
- Python pipeline glue (buffer allocation, descriptor set build, dispatch
  scheduling) — next step.
- Numerical validation against legacy OpenGL — gated on Python pipeline.

## Diagnostic: density budget (`V7_DENSITY_BUDGET=1`)

`density_budget.glsl`, included by `correction_density.comp` in its `DENSITY_BUDGET` compile variants only (`correction_density_budget.comp.spv`, `correction_density_wall_crossing_budget.comp.spv`; no other SPIR-V file changes, no production path loads them). With `V7_DENSITY_BUDGET=1` (one slab, the fused pass, no deep-wall skip) the fused pass also adds, every step and for every fluid particle, `TIMESTEP` x (drift fluid, drift wall, diffusion fluid, diffusion wall) of its density rate to `density_budget[(pid * 12 + region) * 3]` (set 0 binding 13, which exists only then; the next entry holds the change the stored density took and the count of second-order fallbacks, the third, for wall_boundary crossing, the smallest det(I - K_raw L_i), the largest (1 + a_j)^2, the largest wall viscous diffusion number and the steps counted; region = which walls of the fluid box lie within the support radius, x and y only). The pass's results are those of the build without the budget: the `WALL_CROSSING` build takes the four sums beside its own in its loop, the plain build (simple / adami) in a second neighbour traversal after the pass has stored its results. The buffer is not permuted by defrag: only its sum over all slots is read (`SphSimulatorV7.readback_density_budget`).
