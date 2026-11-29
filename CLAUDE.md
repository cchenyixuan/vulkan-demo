# Vulkan Multi-GPU SPH Project

## Overview

Vulkan-based rendering/compute project migrating from an existing OpenGL δ-plus WCSPH codebase. Multi-GPU SPH fluid simulation at scale.

- **Production target**: 2× RTX 5090 on one machine (same-vendor, PCIe 5.0 x16 P2P). Primary benchmark configuration for the final paper's scaling results.
- **Stress test (paper portability section)**: NV 4060 Ti + AMD 7900 XTX, cross-vendor single machine.

Cross-vendor is an intentional robustness test, not the primary deployment constraint. Both configs share the same codepath; the transport layer is pluggable. See `docs/sph_design.md` for the full design.

## Current State

**V0 = the reference single-GPU solver.** It has no formal name in the repo: `utils/sph/` (`SphSimulator`, `VulkanContext`, case loader) + `shaders/sph/` + `_run_viewer.py`. Its loop is synchronous, one `vkQueueSubmit` + fence wait per step (1 frame in flight), and it has no headless runner of its own — `_run_single_baseline_bench.py` (repo root) is its benchmark entry point and can also drive it with N frames in flight (fence ring over the SIMULTANEOUS_USE step cmd). Two V0 gotchas fixed/found 2026-09-23: (1) `_build_compute_pipelines` freed the stage wrappers (`pName` buffer) before `vkCreateComputePipelines` ran → intermittent `VK_ERROR_UNKNOWN`; fixed by keeping them alive. (2) V0's `VulkanContext` indexes the RAW physical-device order (this rig: 5090-display, iGPU, 5090-headless) while V5 sorts discrete-first (5090, 5090, iGPU) — `--device 1` is the iGPU for V0 but the headless 5090 for V5; pin by UUID (`--gpu-uuid`, headless 5090 = `ae137c668a40f5acaab90a83f7cda175`).

**Phase 1 complete** (`main_multigpu_particles.py`): 10M particle cross-GPU migration demo. CPU-staged migration via host-visible buffers. Ping-pong particle buffers, atomic counters, `vkCmdDrawIndirect` for variable alive count. Resize-resilient (recovered from acquire/present failures without state corruption). Validated: total particle count conserved; visible asymmetric GPU load (4060Ti ~38fps vs 7900XTX ~140fps at peak).

**Phase 2 (shared memory)** result is hardware-pair-dependent:
- **NV+AMD**: probed with `probe_external.py` / `probe_interop.py` — OPAQUE_WIN32 handles rejected by both drivers (`VK_ERROR_OUT_OF_DEVICE_MEMORY` / `VK_ERROR_UNKNOWN`). CPU staging is the only path for this pair. Do not re-attempt.
- **NV+NV (2×5090)**: not yet probed. Expected to succeed (same-vendor handle import usually works on NV). Re-run `probe_interop.py` on the 2×5090 rig when available.

**SPH V2 Path A+ complete (`commit 1214643` + `f66b607`, 2026-05-22)**: cross-vendor dual GPU now BEATS single-AMD by +17%. Cavity 1M @ 2× AMD 7900 XTX + NV 4060 Ti, weights=3.2:1.0 (new default): **273.9 fps avg (285 peak) over 50k steps**, alive perfectly conserved. Scaling efficiency 78% of theoretical max (349 fps). V2 baseline at 2.6:1.0 was 228 fps (3% slower than single-AMD); Path A+ adds transfer queue + 5N timeline + density cascading split (correction_interior + density_deep_interior in Phase B, density_boundary in Phase C). See `docs/sph_v2_design.md` for the original V2.0 design; Path A+ overlay extensions are documented in commit `1214643`'s message and in `docs/sph_v3_design.md`.

**Next: V3** — further optimization beyond Path A+ (target ~290 fps cross-vendor + 500+ fps same-vendor 2×5090). Phases: V3.0 CPU orchestrator overhead elimination → V3.1 dynamic load balancing → V3.2 same-vendor P2P backend → V3.3 conditional cascading force. Design in **`docs/sph_v3_design.md`**.

## Layout

```
vulkan-demo/
├── _run_viewer.py                # V0 (reference single-GPU SPH solver) live viewer
├── _run_single_baseline_bench.py # headless bench: V0 or V5-single, 1..N frames in flight, UUID-pinned GPU
├── _run_single_baseline_campaign.py  # V0-vs-V5 single-GPU campaign (sizes × depth × trials + telemetry)
├── _summarize_single_baseline.py # tables (mean ± std, trial-wise ratios) + figure for the campaign
├── _run_kernel_breakdown.py      # per-kernel GPU timestamps for V0 and V5-single on the same case
├── main_multigpu_particles.py    # Phase 1 reference demo (kept for SPH cross-GPU pattern reuse)
├── probe_external.py              # cross-vendor memory/semaphore capability probe
├── probe_interop.py               # actual OPAQUE_WIN32 export/import test
├── compile_shaders.py             # glslc batch compile for particle shaders
├── shaders/
│   ├── particle_update.comp       # Phase 1 migration + integrate
│   ├── particle.vert / .frag      # instanced quad particle rendering
│   └── *.spv                      # compiled SPIR-V
└── utils/
    ├── instance.py                # VkInstance + validation + debug messenger
    ├── device.py                  # queue family discovery + logical device
    ├── swapchain.py               # swapchain + image views (IMMEDIATE present preferred)
    ├── pipeline.py                # render pass + particle graphics pipeline
    ├── compute_pipeline.py        # compute pipeline + descriptor set helpers
    ├── commands.py                # command pool + framebuffers
    ├── sync.py                    # semaphores + fences
    ├── particle_buffer.py         # device-local / host-visible buffer helpers
    └── shaders.py                 # SPIR-V loading
```

## Code Conventions

- **No abbreviations in identifiers.** Use full words in variables, buffers, struct fields, and function names. Examples:
  - `correction_matrix` / `correction_matrix_inverse`, not `M` / `M_inv`
  - `neighbor_particle_id`, not `pid_j`
  - `smoothing_length`, not `h`
  - `kernel_gradient`, not `gW`
  - `PositionVoxelIdBuffer`, not `PosVidBuf`
  - Loop counters: `row_index` / `slot_index`, not `i` / `k`
- Math symbols (W, ρ, ∇, M, ξ) are **allowed in comments** explaining derivation; **never in identifiers**.
- Verbose names acceptable even when long: `smoothing_length_power_dimension_plus_one` beats `h_dim_p1`.

## Key Architectural Decisions (accumulated)

### SPH multi-GPU (implemented through V2 Path A+, see `docs/sph_v2_design.md` + `docs/sph_v3_design.md`)

- **Leapfrog integration** (half-step velocity storage), not explicit Euler. Algebraically equivalent to velocity Verlet (KDK) but collapses the two half-kicks into a single full-step kick per iteration — **5 kernels per step** instead of Verlet KDK's 6. The drift-before-force ordering still holds, letting end-of-step multi-GPU sync pre-compute everything the next step needs, giving **1 sync per step**.
- **Migration merged into ghost flow** via bit-exact Kernel A on ghost particles. No separate migration pack/kernel. Controlled by `STRICT_BIT_EXACT` spec constant (`constant_id=10`, default `true`, cost <2% on integration kernel).
- **Single own-particle SoA buffer**, voxel-sorted by `voxel_id`. Defrag keeps boundary-column particles clustered in contiguous pid range, so the cascading interior/boundary splits land on contiguous workgroups with near-zero divergence.
- **Ghost buffer carries `{x, v, ρ, a, shift}`** (~64B/particle padded) so both GPUs can locally do Kernel A + density + force for the boundary. Bandwidth ~1.5× classical ghost but eliminates migration flow.
- **Transport backend is pluggable**: `CpuStagingBackend` (cross-vendor, current implementation), `P2PBackend` (same-vendor `vkCmdCopyBuffer`, V3.2 future), `SharedMemoryBackend` (conditional on probe).
- **Per-particle globals → specialization constants**, not per-particle storage. Audit OpenGL's `ParticleRuntimeData` — most intermediate fields can become local variables inside a single kernel.

### V2 Path A+ specifics (`commit 1214643`)

- **5N timeline per sim** (was 3N in V2.0): values are phase_a_done (5N+1), readback_done (5N+2 — transfer Q signal), worker_done (5N+3 — host signal), upload_done (5N+4 — transfer Q signal), frame_done (5N+5). Worker waits source.readback_done + dest.readback_done; host-signals dest.worker_done.
- **Dedicated transfer queue** picked by `_find_transfer_queue_family()` (`VulkanContextV2`): prefers a transfer-only family (AMD family[2], NV family[1/3/4/5]). Fallback to compute family with stderr warning.
- **12 device-local buffers declared `SHARING_MODE_CONCURRENT`** (`_CONCURRENT_BUFFER_NAMES` in `simulator_v2.py`): 9 set 0 SoA fields + inside_particle_count + inside_particle_index + global_status. Required for cross-queue access; eliminates the need for queue family ownership transfer barriers. Theoretical cost 3-5%, observed ~+76% per-particle on NV correction_interior (under investigation, but net gains far exceed this regression).
- **Cascading boundary band widths** (in voxel x-columns): correction = 2 (must be ≥2 to account for install_migration adding migrants to column 0, which column 1 reads), density = 3 (correction's 2 + 1 for neighbor reach), force = 4 (density's 3 + 1). Force is NOT cascaded in current production design: pipelines exist (`force_deep_interior` + `force_boundary` built in P3.B) but unused; enabling them requires adding `FORCE_DENSITY_SOURCE` spec const to `force.comp` so force_deep_interior can read density from scratch instead of primary. Decision deferred until same-vendor optimization (V3.3) where the trade-off may matter.
- **Default K_split weights = 3.2:1.0** for cross-vendor AMD+NV cavity 1M. Specific to this hardware pair; other configurations should sweep first.

### Phase 1 (multi-GPU migration demo)

- **Cross-vendor shared memory does NOT work** on N 4060Ti + A 7900XTX pair. Migration is always CPU-staged there. (NV+NV 2×5090 pair is a separate question — see `probe_interop.py` re-run TODO.)
- **Ping-pong particle buffers** with parity swap inside `submit()` after successful queue submission (so parity doesn't flip on acquire failure).
- **Counter reset inside `submit()`** only after acquire succeeds — prevents state corruption on resize events.
- **`read_and_clear_outgoing()` + `append_incoming()`** pattern prevents double-routing and lost particles during acquire-failure retry paths.
- **Sentinel-based state recovery:** `(out_count + outgoing_count) > 0` indicates compute ran last frame; otherwise fall back to initial counts.
- **`vkCmdDrawIndirect`** lets compute atomically write `instanceCount` → render draws exactly the live particle count without CPU readback.

### v7 `wall_boundary: crossing` — final defaults (wall store rounds 4–5, branch `v7-crossing-wall-store`, 2026-11-23/24)

Summary for users: `claude/wall_store_report.md` section 11.7 (final defaults, every switch, nine-case timing, accuracy against the particle-pool version / adami / simple, known issues, commands); details in sections 10–11. Tag `crossing-wall-store` = 262156d is the state before these defaults; tag `crossing-wall-store-tuned` marks the tuned final state. Only crossing changed; simple / adami SPIR-V is byte-identical.

- **Modules (organisation (B): interior + near-wall pipeline per split pass, near-wall first).** 2-D: the lean copies' builds `correction_density_wall_crossing_lean_zero_z`, `force_wall_crossing_lean_zero_z`, near-wall force `force_wall_crossing_lean_zero_z_factored`, and with k = 4 the `..._near_wall_lanes` builds of those — items (a) z set to 0 after the reads, (d) near-wall force with M_i factored out. 3-D: the plain crossing builds + near-wall force `force_wall_crossing_lean_factored` (64 registers instead of 72); no (a). Items (b), (e) are NOT defaults (experimental `V7_FLUID_SEGMENT_DISTANCE_SQUARED=1` / `V7_FLUID_SEGMENT_KERNEL_RANGE=1`; (e) is bit-identical but with k = 4 it is +3.8 % at 250²).
- **Spec const 142** (declared in `wall_boundary.glsl`): the fused pass's near-wall wall pairs of S in the wall segment's loop (0, default in 2-D and 3-D, `WALL_CROSSING_WALL_RATE_LOOP_BY_DIMENSION`) or after the store (1, round 2's item S). Bit-identical results; the loop is 0.6–7.7 % faster.
- **Near-wall lanes rule** (`V7_WALL_CROSSING_NEAR_WALL_LANES=auto`, spec const 141): k = 4 invocations per near-wall particle when 4 × (slab's fluid particles in near-wall voxels at init) ≤ warps/SM × 32 × SM count (`VK_NV_shader_sm_builtins`; no SM count → 1); else 1. On a 5090 (threshold 12 near-wall warps per SM): 2-D cavities 250²–2000² and each slab of 1000² on two cards → 4; 3-D n50 (12.6), n70, 1M → 1. On all nine measured cases the rule's k is within 1 % of the best k (round 5). With a peer the phase-C band pipelines keep k = 1.
- **Revert one item at a time (debug):** `V7_WALL_CROSSING_ZERO_Z=0`, `V7_WALL_CROSSING_FORCE_FACTORED=0`, `V7_WALL_CROSSING_WALL_RATE_LOOP=after_store`, `V7_WALL_CROSSING_NEAR_WALL_LANES=1` (or an explicit k). All four together = 262156d's modules (bit-identical on frozen states). simple's (a) is the experimental `V7_FLUID_SEGMENT_ZERO_Z=1` (off).
- **Timing (crossing / simple, whole step):** 2-D 250² 1.068, 500² 0.917, 1000² 0.905, 2000² 0.930, 1000² dual 0.935; 3-D n50 0.831, n70 0.877, 1M 0.917, 1M dual 0.947.
- **Gotcha — the overlap of the two split dispatches is fragile in the machine code:** builds that differ only in a spec constant or an inlined helper can lose it (k = 2: +19 % / +32 % / +32 % at 500² / 1000² / 2000²; (a)+(e) with S after the store +22–24 %). Instrumenting the shader changes the binary (the `*_timeline` builds, `V7_DISPATCH_TIMELINE=1`, do not show the loss). After any crossing shader change: whole-step timing (`V7_BENCH_TICK_DETAIL=step`) at 2-D 250² / 500² / 1000² and 3-D, not only per-dispatch ticks.
- **Stalls:** one cavity run stalled in round 4 (K = 1 chain path, k = 1, timeline stuck after phase A, no TDR / device lost). A 5-hour soak in round 5 (both cards, k = 4 and k = 1, 301 runs, 71.4 M frames) did not reproduce it; cause unknown. Use `experiment/wall_crossing/soak.py` (watchdog with semaphore autopsy, nvidia-smi and queue probes) for long unattended runs on this Windows rig.

### v7 crossing — general geometry, phase 1 (branch `v7-crossing-general-geometry`, rounds 1–9, 2026-11-26/29, phase 1 closed, tag `general-geometry-phase1`) and phase 2

Summary for users: `claude/general_geometry_report.md`, the phase-1 summary at the end of section "第四轮" (R4.8, final since round 9: method, results by setting, the default rule and the recommended configuration for the paper (R4.8.3), known limits (R4.8.4), phase-2 items (R4.8.5), every switch (R4.8.6), commands, commits); round 9 in section "第九轮（收尾）". The box path is unchanged: a crossing case without `numerics.wall_crossing.geometry` runs the old box code (spec const 143 = 0), bit-identical to tag `crossing-3d-benchmark`; simple / adami SPIR-V byte-identical in every round.

- **Geometry = intersection of analytic primitives' fluid sides** (`experiment/v7/utils/wall_geometry_v7.py`; wall store `build_general_wall_source`; shader `wall_boundary.glsl` crossing section):
  ```yaml
  numerics:
    wall_boundary: crossing
    shift_correction: off              # default; directional (A) | gradient (B): round 3, not recommended
    wall_crossing:
      geometry:
        primitives:                    # fluid = the intersection of their fluid sides
          - {type: half_space, point: [x, y], normal: [nx, ny], body: 0}          # normal INTO the fluid
          - {type: circle, centre: [0, 0], radius: 0.5, fluid: outside, body: 1}  # 3-D: cylinder (+ axis), sphere
        bodies:                        # body 0 = the fixed walls
          - {velocity: [0, 0]}
          - {angular_velocity: 2.0, centre: [0, 0]}                               # 2-D: a number = about z
          - {velocity: [1, 0], velocity_profile: {kind: quartic, start: [x0, y0], length: L}}   # round 4, smooth lid
        junction_rule: stationary      # default (a lid's corner walls take the body at rest); crossed = round 1's rule
        condition_limit: 29.5          # default gradient guard; 0 = off
        lattice_fill: {fluid_material: .., wall_material: .., origin: [..], rotation_degrees: .., extent: {lower: [..], upper: [..]},
                       wall_layout: fitted,    # lattice | fitted (walls in layers parallel to every surface, round 6)
                       hole_fill: true,        # fitted only (round 7): put back dropped candidates >= 0.7 dx from every wall
                       tie_tolerance: 1.0e-6,  # fitted only (round 8): ownership keeps candidates within this x dx of the deepest
                       fluid_fill: flush,      # standoff (sigma >= dx/2) | flush (sigma > 0) | standoff_scaled (mass x
                                               # |Omega|/(N_f dx^d)); flush / scaled: round 7, closed regions only
                       fluid_relax: on}        # round 8: PST relaxation of the fluid before t = 0 (flush only)
                                               # unwritten wall_layout / hole_fill / fluid_fill / fluid_relax: the default rule
        analysis_rotation: {degrees: 30, centre: [0, 0]}   # tools only (turned back before the analysis)
  ```
  Lattice fill: fluid where sigma >= dx/2, walls where -h < sigma <= 0, 0 < sigma < dx/2 left empty (N dx^D < |Omega| by about (dx/2) x perimeter / area; the volume constraint keeps the initial volume). The loader's geometry check refuses solid cylinders / spheres with R < h (warns R < 3h) and fluid gaps narrower than h (`allow_unresolved` lets them through). Sharp convex solid edges cannot be expressed (an intersection only makes concave fluid corners).
- **Spec consts 143–153** (table in `experiment/v7/shaders/README.md`): 143 general geometry, 144 guard, 145 pair counters (diagnostic), 146/147 pruning, 148 junction body, 149 primitive table in shared memory, 150/151/152 shift correction (only in the `*_shift_correction` modules), 153 velocity profile. The host appends them only for a case with a geometry.
- **Defaults** (round 4, R4.5): `shift_correction: off`; pair counters (145) and the non-finite check off (with the counter code deleted the registers are identical: off costs nothing); no velocity profile (153 = 0, the code left out).
- **Default rule of the lattice fill** (round 9, R4.8.3; `wall_geometry_v7.DEFAULT_RULES` / `resolve_lattice_fill_defaults`, called by the loader; host only): for the keys `wall_layout`, `hole_fill`, `fluid_fill`, `fluid_relax` a case does NOT write — rule 1, 2-D closed and full, and rule 2, 3-D closed and full with half-spaces only (or curved only): fitted + hole fill + flush + relax on; rule 3, 3-D closed and full with curved primitives AND half-spaces: lattice + standoff + off (fitted is unverified on curved-flat edges; round 8 lost a particle there); rule 4, not closed inside the extent (free surface): lattice + standoff + off, as before. Phase 2 added rule 5 (round 2: an acute corner -> lattice + standoff + off, judged first) and **rule 6** (round 4: 3-D, closed and full, geometry class "other" — non-right edges or curved-flat edges, none acute — -> layered + round + poisson + per-layer relaxation + flush + relax, judged before rules 2–3; so the 3-D Taylor-Couette with end plates no longer takes rule 3, while 3-D boxes and spheres keep rule 2) and **rule 7** (round 5: 2-D, closed and full, class "other" -> layered + round + structured + flush + relax, judged before rule 1; 2-D boxes and the no-corner class keep rule 1). "Closed" = no lattice point within h of the extent's faces has sigma > 0 (flush's refusal test). A written key always wins and pulls its dependants (hole_fill / tie_tolerance -> fitted, fluid_relax on -> flush, DIAGNOSTIC wall_lattice -> lattice, fluid_threshold -> standoff); the rule's flush / relax come only with its own fitted walls. The loader prints one line: the rule and each key's source. Every case of rounds 1–8 writes its old values out (94 files, bit-identical loads against 77caff0); `general_geometry_cases.py --force` reproduces every case file byte for byte (round-9 lines are added last by `write_round9`, the variant writers strip them from their source). New cases relying on the rule: `*_default`, `hydrostatic_2d_hexagon_free_surface`. **Free surfaces do not run on the general path** (found in round 9, cause not investigated): the hexagon filled to y = 0.2 throws surface particles out before t = 0.1 (volume constraint off; on, it blows up; PST off is worse), and without `geometry.frame` the grid ends one dx above the surface; rule 4 only fixes the fill.
- **Checks after ANY crossing shader change**: `python experiment/v7/compile_shaders_v7.py`, then `GENERAL_GEOMETRY_REGRESSION_OUT=logs/<round>/regression python -m experiment.wall_crossing.general_geometry_regression coverage --label n250|n50_3d|couette_r10|n250_smooth_lid --device 1` (the local driver 576.88 drops whole warps' near-wall stores in some builds; the same SPIR-V is clean on 610.88). Always set `GENERAL_GEOMETRY_REGRESSION_OUT` (else the tool's dumps overwrite earlier rounds'). Whole-step timing as well (the gotcha above).
- **Non-finite check**: `SPH_NONFINITE_CHECK_STEPS=N` with `cavity_run` / `box_run` (host only: every N steps drain, read back, check finiteness and the particle count; on a failure it saves the states and the first bad particle's pairs and stops). It also turns the pair counters on (`pair_counters.jsonl`; since 7f00442 each pair counts twice per step, fused pass + force). N = 100 makes 500² CPU-bound; use 1000–2000.
- **Phase 2, round 1** (branch `v7-crossing-geometry-p2` from tag `general-geometry-phase1`, local; `claude/general_geometry_phase2_report.md` 第一轮): `lattice_fill.wall_layout: layered` + `layer_corner: sharp | round` (`experiment/v7/utils/wall_layers_v7.py`; host generation, the solver unchanged): the walls of layer k on ONE surface for the whole region at depth (k + 1/2) dx (sharp: the boundary of Omega moved d into every primitive; round: the distance d), seeds from the lattice, projected, 0.25 dx dedupe, then every wall pair repels ((1 - r/r_c)^2, r_c 1.5 dx, gain 0.3, step <= 0.05 dx) with a projection back each iteration (GPU pair sums in the NEW standalone module `wall_layer_relax.comp`), walls >= h from Omega dropped. The generator reads the geometry only through `AnalyticRegion` (sigma, depth, project_to_layer, nearest_point, volume) so a mesh can implement the same interface. Layered walls use `relax_fast` for the fluid; the relaxation's result buffer now lives in host-cached memory (reads were 48 ms / 2 MB from device memory = most of phase 1's 143 s; phase-1 cases stay bit-identical): N = 100 walls + fluid 55 s (sharp) / 70 s (round). Result: fixes the hexagon (max 0.5x the lattice vs 1.92x) and the 3-D cylinder-plate edge (no particle lost, 2 + 2 runs), but BOTH corners fail the triangle (60 deg corner: max 4.3x the lattice) and the uniform-lid translation test (0.19 / 0.09 pp vs 0.05; phase-1 fitted + standoff 0.016), and the N = 70 cube (sharp) blew up at t ~ 0.39 in the regression; so 4.3 was not run and the defaults are unchanged (layered only when a case writes it). Free surfaces (4.4): particles climb off the surface with simple walls too and identically with old-box crossing and the general path -> a base-solver issue (PST has no free-surface treatment beyond the K^4 main/anti blend; PST off is unstable).
- **Phase 2, round 2** (same branch, local; report 第二轮): `layer_corner` chosen = `round` (unwritten now means round; every existing case writes it). **Default rule 5** (checked before rules 1–3): a closed, full region with a corner / edge whose fluid angle pi − arccos(n_a·n_b) < 85° (`wall_geometry_v7.fluid_corner_angles`, 3-D sampled along the intersection) -> lattice + standoff + off, the reason printed; a case that writes `layered` on such a corner runs with a WARNING (corners < 90° are worse with fitted and layered walls than with lattice walls; rounding corners is the later fix). `lattice_fill.layer_count_correction: on` (layered, 2-D, off unless written): a layer loop > 5 % off dx gets round(length/dx) points and is relaxed again; it fixes the box with a cylinder (NN 0.773 -> 0.810) but spoils the circle (0.801 -> 0.713) and Taylor–Couette R1/h = 10 (adjacent layers interleave), so it stays off. Round walls' NN < 0.8 dx (axis box 250², TC R1/h = 20, box-cylinder, 3-D TC) all sit on the lattice diagonals (±45°/±135°), relaxation converged. 2 × 2 uniform-lid control (translation difference, pp): fitted 0.016 (standoff) / 0.020 (flush + relax), layered round 0.100 / 0.092 -> **the difference follows the walls, not the fluid start**; layered round sits 0.27–0.31 pp further from Marchi than fitted. Full checks with layered round + flush + relax: smooth lid 250² ≤ 0.026 %, cube KE −1.60 % (N = 50) / −0.94 % (N = 70), hydrostatics box-cylinder 1.02x / 0.62x, circle 0.95x / 0.18x the lattice — pass; **Taylor–Couette R1/h = 10 v_theta FAILS** (rel. L2 4.02 ± 0.13 vs fitted + flush + relax 3.42 ± 0.14 e-4, Welch p = 0.006; torque passes), so the defaults stay round 9's (layered only when written). The 500² runs (translation pair, smooth lid) were still running on the remote (p2r2) at the report. Regression: SPIR-V unchanged (115), 144 phase-1 + round-1 cases byte-identical, old-box frozen states identical, coverage of the 8 new cases clean.
- **Phase 2, round 3** (same branch, local; report 第三轮): the round-2 defect was the SEEDING — lattice points sorted by depth put 1 or 2 lattice lines (spacing dx/√2 at 45°) into a dx-thick layer, so a 45° wall's layers are −30 % / +40 % (measured: 45° cavity layer counts off by 41 %, NN 0.707). `lattice_fill.layer_seeding: lattice | poisson` (layered only; **default stays lattice**): candidates = the fill lattice halved and **jittered within each dx/2 cell** (fixed seed; the literal un-jittered dx/2 lattice still depends on the angle, 0.66–1.25 / dx^(d−1), not calibratable), to the nearest layer, projected, picked per layer in one fixed random order at r_min = **0.665 dx (2-D) / 0.747 dx (3-D)** (flat-wall calibration: ≤ 0.5 % of 1/dx^(d−1) at every orientation; `wall_layers_v7.poisson_seeds`, `_greedy_pick` = the sequential rule as a lexicographically first maximal independent set). Results with layered + round + poisson + flush + relax: 4.1 NN ≥ 0.805, gaps pass, layer counts ≤ 2.2 % except the **circle's deepest layer +3.5 %** (pick-order noise: other seeds −0.2…−0.9 %; ~1.2 % sigma per 800-point layer); TC R1/h = 10 v_theta 3.16 ± 0.25 e-4 (better than fitted's 3.42), torque ≤ 0.022 %; cube KE −1.01 %; 3-D TC no loss; but **hexagon hydrostatics max 1.68x the lattice** (one 120° vertex, cause not investigated), and the **rotated cavities got worse than lattice seeding**: smooth lid vs axis-aligned 30° +0.28 %, 45° −0.45 % (line 0.1 %; round-2 lattice seeding 0.026 %), uniform-lid translation pair 2.7 pp (line 0.2; lattice 0.092) because the (dx/3, 0) realization is intermittently unsteady (KE std 0.5–0.8 vs 0.004, a first-row fluid particle under the lid at 1.08x lid speed, no leak; its walls pass every 4.1 check — random wall realizations move cavity results and the generation checks don't see it). Round 2's 500² runs (filled in during round 3): translation 0.018 pp, smooth lid 0.007/0.008 % — both pass. So no default changed; the default rule's line now names the **geometry class** (box / no corners or edges / other / acute, `wall_geometry_v7.geometry_class`). Judgement call: the "no corners" class stays fitted because its layered default would use the seeding default (lattice), which failed TC in round 2. `general_geometry_cases.py` re-runs no longer write old values into `hydrostatic_2d_triangle_default` (`LATER_DEFAULT_CASES`).
- **Phase 2, round 4** (same branch, local; report 第四轮): section 2's in-layer regularity (CV of the spacing along a layer, 2-D; of the in-layer nearest distance, 3-D): fitted 0.0 % on the turned cavities and 0.1 % on Taylor-Couette but 7.9 % on the hexagon (its corners), poisson 5.4–7.1 %, lattice seeding 1.3 % (30°) to 7.5 % (TC) — it ranks the cavities and the hexagon as their old results, not Taylor-Couette. New `lattice_fill.layer_seeding: structured` (2-D, round corners only; `wall_layers_v7.structured_boundary` / `structured_layers`): the boundary split into faces at its vertices (pairs of primitive curves meeting on it), a line face N = round(L/dx) equal cells with a point at each middle (the same rows in every layer), an arc per layer, a whole circle = fitted's ring bit for bit, and per vertex and layer a corner piece (the two end cells + the arc of radius d_k and angle pi − fluid angle) of round(L_c/dx) equal cells; no seeding, no relaxation; it depends on the geometry only (translation exact). New `lattice_fill.layer_relaxation: joint | per_layer` (the pairs of one layer only: wall_layer_relax.comp's existing spec constant 9, no SPIR-V change). 4.1: every 2-D check passes (NN ≥ 0.832 dx, gap ≤ 0.706 dx, counts ≤ 0.4 %, face CV ~0; circle, TC and the box's cylinder identical to fitted). 4.2: **hexagon max 2.03x the lattice — fails** (rms 0.85x; the fastest particles at both bottom 120° vertices, 1.3–2.1 dx away; the initial kernel sum there is the same −0.5 % as with the other layouts, cause not found; phase 1's fitted was 1.92x), box-cylinder 0.40x, and **the cavities pass clearly**: smooth lid vs axis-aligned 0.013 % at both 30° and 45° (poisson 0.28 / 0.45 %, lattice seeding 0.026 %), uniform-lid translation pair 0.011 pp (fitted 0.016–0.020, poisson 2.7) with both runs steady (KE std 0.006–0.007 vs round 3's unsteady 0.69) — the walls are bit-identical across the pair, so only the fluid's start differs. 3-D per layer: CV 3.7 % (joint 3.8–4.0 %), TC with end plates keeps every particle (x2), turned cube KE −0.37 % (joint −1.01 %). **Defaults**: 2-D unchanged (lattice seeding; rule 1 fitted); 3-D: unwritten `layer_seeding` = poisson and `layer_relaxation` = per_layer (`default_layer_seeding` / `default_layer_relaxation`), and **rule 6** for the 3-D class other; 13 cases (rounds 1–3's 3-D layered ones, `taylor_couette_3d_default`) have the old values written out (`general_geometry_cases.py`, `write_phase2_round4_old_values`, last); `taylor_couette_3d_default_rule6` relies on rule 6. Trap found: rerunning `general_geometry_cases.py` wrote round-9 old values into round 3's 45-degree source cases (they rely on the rule) — now in `LATER_DEFAULT_CASES`.
- **Phase 2, round 5 = close of the first half** (same branch, local; report 第五轮, summary P5.5 in R4.8's style; plus `claude/thesis_check_report.md`): **2-D defaults changed**: on the hexagon structured's max speed is 1.06x and its rms 0.93x phase 1's fitted (3 + 3 runs; the line was "no worse than the current default": max <= 1.2x, rms <= 1x) -> **rule 7** (2-D, closed and full, class other -> layered + round + structured + flush + relax, judged before rule 1; boxes and the no-corner class keep rule 1) and an unwritten 2-D `layer_seeding` = structured when structured is defined (layer_corner round, no count correction, no layer_relaxation written; else lattice); 17 cases got old values (`write_phase2_round5_old_values`), `hydrostatic_2d_hexagon_default_rule7` relies on rule 7. **2.2 hexagon 120° diagnosis** (no fix): the "max speed" particles (first fluid row, ~2 dx along the bottom from the 120° vertices) do not move — PST's shift cancels v dt every step (cos −1.000, |dr| = |v| dt; path 0.001–0.03 dx in 2 time units vs ∫|v|dt 14–15 dx), they hold a slowly growing velocity; the vertex arrangement asymmetry |b| = |h Σ_j V_j ∇W_ij| (fluid and wall parts ~1.9 each, nearly cancelling) ranks the four layouts like the max speed at t ≈ 1 and 9.9 (structured 0.062, fitted 0.061, poisson 0.028, lattice seeding 0.010), the residual acceleration (~1e-3 g) does not, and at generation b does not rank them either (the lattice-seeded run reorders itself symmetric); whether b's pressure term drives it is not verified. **2.3 regular hexagonal prism** (height = side, end plates, hydrostatics to t = 10): rule 6 keeps every particle (4 runs: 2 here, 2 remote; rms 1.6–1.9e-3 sqrt(gH)), but **the lattice + standoff control blows up at t ≈ 0.6–0.72** (4 tries: 3 here, 1 remote) (whole fluid in tension from the start, ~350 particles below the floor, "particles left through a wall"; the 3-D sphere with the same settings runs; cause not investigated) — so the brief's line (rms <= 1.2x the lattice) cannot be evaluated; judgement call: rule 6 kept for non-right polyhedra (against rule 2's fitted walls, where they would revert: rms 1.19x — 1.13x on the same machine — and max 0.76x; 4 rule-6 runs, 2 fitted runs). New trap: lattice walls (rules 3–5's walls) are not safe on 3-D slanted planes. Regression: SPIR-V 115 identical; 185 earlier cases bit-identical vs f1c9d93; old-style box frozen states bitwise; 12 coverage states pass (the prism lattice and the alpha_pst 0.01 box at t = 0.48 / 0.09: they lose particles before t ~ 1).
- **Thesis checks** (round 5, `claude/thesis_check_report.md`, `experiment/wall_crossing/thesis_check.py`; figures/tables `claude/thesis_check/`): (3.1) TC R1/h = 10 and 20 end at the same t = 40.125 and average the same 35.06–40.125 window (no steadiness criterion), but neither is steady — the per-sample v_theta error still falls at t = 40 (R1/h = 10 3.3 → 3.0e-4 over the last 10 time units) — and R1/h = 20's error is a mid-gap deficit, R1/h = 10's sits at the inner wall. (3.2) lid corner blocks are at rest (u = 0) in the old-style box, adami and simple. (3.3) per-container hydrostatics to t = 10: phase 1's default beats lattice + standoff on rms in circle / tilted square / hexagon / box (0.53–0.91x), not on the acute triangle (1.82x). (3.4) the free-surface ejection is not cured by the V0 dam break's numerics (xi 0.1, eps² 0.01 h², pst_anti 0.005: 1,942 particles > h above the surface at t = 1 vs 2,939) and is worse with its c0 300 (7,283) — quote the solver for closed, full containers only. (3.5) the code's PST multiplies the δ+ shift by a constant alpha_pst = 0.1 where Sun et al. 2017 have the Mach number (10x at c0 100, 2x at c0 20; the shift does not scale with c0); its h is the support radius. (3.6) TC at CFL 0.075 on all three levels (same end and window): v_theta 6.3 ± 0.8 / 6.3 ± 1.1 / 7.3 ± 0.2 e-4 for R1/h = 10 / 20 / 40 — no improvement with refinement, so phase 1's mixed CFLs are not the reason; R1/h = 10 is 1.8x worse at CFL 0.075 than at 0.15 (3.4e-4), a step-size-dependent part (guess: the PST mean shift ~ Omega² r dt / 2 of R3.5 cancelling part of another error); torque <= 0.06 %, pressure error falls with refinement; R1/h = 40's error rises slowly after t ~ 15. (3.7) R1/h = 40 at CFL 0.15 is a viscous step limit: beta = nu dt / h² ≈ 0.012–0.014 at both R1/h = 20 and 40 (largest stable CFL 0.253 → 0.122 at floor 0.25 dx, 0.281 → 0.141 at 0.5 dx), halving nu makes 0.15 stable; that is 39–45 % of the usual 0.125 h_s²/nu. (3.8) final-code timing: single-card crossing ÷ adami 0.76–0.82; dual 0.98 (2-D 1000²) / 1.05 (3-D 1M); dual crossing is 23 % / 41 % slower than wall-store §11.7.3, 0cad29a equally slow — cause open, re-time before quoting dual crossing. (3.9) PST strength on the old-style 250² box, Re 1000 (stopped at the 1.5 h limit at t ≈ 97, window 76–96, 1 run each): alpha_pst 0.05 / 0.02 stay stable and sit 0.13–0.31 pp closer to Marchi on psi_min / u_min / v_max than 0.1 (v_min unchanged); 0.01 overflows a voxel at t = 0.39; the kernel-sum std grows 5.0 → 5.9 → 7.9 e-4; default unchanged (0.05 would be the safer candidate). psi_min in that table is the wall frame (1 + 2 dx), ~0.4 pp below the mid frame at 250².
- **Known limits** (R4.8.4): a moving wall meeting a fixed wall at a corner (the cavity's lid) interacts with how the lattice cuts that corner: translating the 250² cavity by dx/3 against the lattice moves the walls-only extrema by 1.3–1.7 pp (even the axis-aligned cavity by 0.4 pp), so single runs cannot rank geometries; with a smooth lid (`velocity_profile`) the translation no longer matters but walls turned 30° stay 0.42–0.62 % (250²) / 0.36–0.52 % (500²) weaker than axis-aligned, shrinking only 6–16 % per refinement. Round 5 traced that to the wall side: lattice walls cut by an oblique wall sit 0–1 dx deep and the near-wall fluid follows them (~13 % of the first layer below the 0.25 dx floor, fluid inside the solid; lattice walls also let fluid into curved solids and occasionally collapse suddenly). Round 6's `lattice_fill.wall_layout: fitted` (host-only generation, no shader change) removes it (smooth lid 250² −0.05…−0.08 %, 500² −0.01…−0.03 %; uniform-lid translation ≤ 0.016 pp; no fluid in the solid anywhere) but stays opt-in: at a non-right corner the two walls' layers meet at the bisector with a ~0.9 dx hole under a 120° vertex (hexagon hydrostatics 6x worse), Taylor–Couette R1/h = 10 torque −0.04 % vs −0.01 %, and in 3-D the cut fluid lattice's empty layer (5.8 % at N = 50) is no longer partly filled (R6.7, R4.8.4). Round 7 (host only): the fitted walls' hole fill (on by default within `fitted`; boxes unchanged bit for bit) closes the 120° hole (hexagon 6.4x → 1.8x the lattice) and a near-tie hole of the ownership rule (N = 70 cube); `fluid_fill: flush` removes the fluid-side deficit (smooth lid 250² ≤ 0.015 %, 500² ≤ 0.013 %, 3-D cube KE +0.08 % / 0.00 % at N = 50 / 70) but crowds fluid into non-right corners and 3-D edges (hexagon / triangle hydrostatics 2.5x / 2.0x the lattice, a particle lost at a 3-D cylinder–plate edge); `standoff_scaled` (mass x f, start at rho0 f) is best in hydrostatics but worse everywhere else (3-D start blows up, cavity −0.12…−0.17 %, Taylor–Couette torque −0.14…−0.18 %; the scaled mass itself, cause not found). So the default stays `lattice` + `standoff` (R7.9). Round 8: `fluid_relax: on` (with `flush`; new module `fluid_relax.comp` driven by `experiment/v7/utils/fluid_relax_v7.py` in the loader, before the split; the solver's PST incl. the R term, walls in the sums, step <= 0.05 dx, guard 0.1 dx, to step rms < 1e-3 dx; Vulkan device `V7_FLUID_RELAX_DEVICE`, default 0; N = 100 cube 150 s) gives the start the axis-aligned lattice's run-in near-wall layout (first layer min 0.32–0.39 dx, |sum VW − 1| ≤ 0.03) and the best general-geometry results so far (smooth lid 250² ≤ 0.023 %, 500² ≤ 0.006 %; cube KE ≤ 0.13 %; Taylor–Couette R1/h = 10 torque −0.017 %, v_theta 3.4e-4), but fails hexagon hydrostatics (1.92x the lattice: one particle at a 120° vertex, whatever the fluid start), Taylor–Couette R1/h = 20 v_theta (+22 % vs fitted + standoff on 2 + 2 runs; round 9's 4 + 4 runs: 5.7 ± 0.6 vs 5.9 ± 1.6 e-4, Welch p = 0.83, no difference) and the 3-D Taylor–Couette smoke (a particle lost at the cylinder–plate edge in 1 of 2), so round 8 kept the defaults (R8.9). Round 9 set the default rule above: the hexagon's rms speed is 0.91x the lattice's (its max, 1.92x, is one particle at a 120° vertex), so 2-D gets fitted + flush + relax; 3-D geometries with curved-flat edges keep the lattice. The remaining defects are the fitted walls' layout at non-right corners (the triangle's rms is 1.82x the lattice's) and on curved-flat edges, for phase 2 (a general wall generator: points on the level sets sigma = -(k + 1/2) dx, relaxed within each layer); the relaxation's host part takes 143 s of the N = 100 cube's 150 s and must move to the GPU before N = 280. R1/h = 40 Taylor–Couette blows up at CFL 0.15 (viscous time-step limit; 0.075 is stable). The shift correction makes Taylor–Couette worse (PST's steady mean shift ~ Omega² r dt / 2), so it stays off.

## Performance Benchmarks (current, measured 2026-05-22)

| Configuration | fps | wall_time | vs single AMD | scaling efficiency |
|---|---|---|---|---|
| Single AMD 7900 XTX (steady) | 234 | 4274 µs | 1.00× | — |
| Single NV 4060 Ti (steady) | 115 | 8696 µs | 0.49× | — |
| V2.0 baseline dual @ 2.6:1.0 | 228 | 4385 µs | 0.97× ← was a regression | 65% |
| **V2 Path A+ dual @ 3.2:1.0 (50k)** | **273.9 avg / 285.5 peak** | **3662 µs** | **1.17×** | **78%** |
| Theoretical perfect parallel | 349 | 2866 µs | 1.50× | 100% |

Cavity 1M (1,046,529 particles), `cases/lid_driven_cavity_2d/case.yaml`, alive perfectly conserved across all configurations. Detailed kernel-level breakdown in `memory/project_v2_baseline_cavity_1m.md`.

**Caveat**: AMD 7900 XTX needs ~5000 frames warmup to reach steady state. Any dual bench with `max_steps < 5000` systematically under-reports dual fps. Use `--warmup 5000 --max-steps >= 10000`.

### Second rig — RTX 5090 + 7900 XTX (cross-vendor, measured 2026-06-17)

A different machine from the table above. **The FAST card is now the NV 5090, and Vulkan device order INVERTS: `device[0]`=5090, `device[1]`=7900 XTX** (`device[2]`=AMD iGPU, ignore). So with default `--device-a 0 --device-b 1` the **`--weights` are `NV:AMD`** (primary rig: AMD:NV); the runners' `AMD/a` / `NV/b` print labels are swapped here (cosmetic only). The full Vulkan SDK is installed, so the dual runners' default `enable_validation=True` would activate — prefix every bench with `VK_LOADER_LAYERS_DISABLE=VK_LAYER_KHRONOS_validation`.

**Full 7-point scaling curve (measured 2026-06-18; all drift=0, no overflow; dual depth-2 except 1M/4M depth-3):**

| scale | single 5090 | single AMD | ceiling | best w (NV:AMD) | dual fps | η_strong |
|---|---|---|---|---|---|---|
| 1M  | 494  | 254  | 748   | 2.6 | 531 | 71.0% |
| 4M  | 126  | 70   | 196   | 2.0 | 180 | 91.9% |
| 6M  | 89.4 | 47.6 | 137   | 1.8 | 129.5 | 94.5% |
| 8M  | 68.1 | 33.9 | 101.9 | 1.8 | 99.2 | 97.3% |
| 10M | 55.9 | 27.3 | 83.1  | 1.8 | 81.9 | 98.5% |
| 14M | 38.7 | 19.2 | 57.9  | 1.9 | 56.8 | 98.1% |
| 16M | 34.6 | 16.9 | 51.5  | 1.9 | 50.9 | **98.9%** |

**Headline: η climbs 71% → 99% and saturates near ideal by ~10M** — the cross-vendor CPU-staged transport is a fixed overhead (∝ boundary ~√N) that amortizes against per-GPU compute (∝ N), so the **1M low efficiency (71%) is a small-problem artifact, NOT an architecture limit**. The optimal weight converges 2.6 → 1.8–1.9 (slightly below the single-GPU ratio ~2.0, because the 5090 loses some per-particle throughput in dual mode — NV CONCURRENT-buffer regression + slower host-DMA on the transfer critical path). depth-3 helps only at ≤4M (≥6M the ~200µs CPU bubble is negligible). 6M–16M cases generated by `utils/geometry/_demo_cavity_case.py`; figures `docs/scaling_eta.png` + `docs/scaling_fps.png`; campaign `experiment/v4/_run_scaling_campaign.py`. Full breakdown + the 98.9% analysis in `docs/sph_v4_summary.md` §3b and `memory/project-v4-5090-amd-1m-4m-benchmarks.md`.

### Third rig — 2× RTX 5090 (SAME-VENDOR, paper-primary, measured 2026-06-19)

7900 XTX swapped for a 2nd 5090 (riser; **PCIe x8/x8** Gen5 bifurcation, ReBAR on). `device[0]`/`[1]` = the 5090s (iGPU `[2]`), weights symmetric.

**NO P2P on consumer GeForce** (the gate failed): OPAQUE_WIN32 external-memory import fails even NV→NV (`vkGetMemoryWin32HandlePropertiesKHR`→INITIALIZATION_FAILED, alloc→OUT_OF_DEVICE_MEMORY; correct probe `experiment/v5/_probe_p2p_interop.py`) AND `VK_KHR_device_group` puts the two 5090s in separate groups of 1 (no NVLink/SLI). **So the V3.2 P2P-backend premise is dead — even 2×5090 uses the same host-staging as cross-vendor; nothing to build.** "Consumer GeForce has no usable P2P" is itself a paper finding.

2×5090 curve (host-staged, symmetric w=1.0 from 4M up, all drift=0): 1M 612fps/η60.3% · 2M 422/80.5% · 4M 235/93.6% · 6M 168/93.6% · 8M 126/92.7% · 10M 104/92.8% · 14M 71.6/93.0% · 16M 64.8/94.0%. **Headline — the η curves CROSS:** 2×5090 has higher absolute fps everywhere (~1.15–1.3×; 2M=422 smashes the 350 target) BUT its strong-scaling η **plateaus ~93–94% and never reaches the cross-vendor pair's ~99%** (and at 1M is worse, 60% vs 71%). Instrumented `b_to_c_gap` (w1.0, depth-1) splits this into two regimes: **1M = ~330µs exposed (transport-FLOORED → η60%); 8M = ~5µs (transport HIDDEN → η93%).** So small-N is genuinely transport-floored (the ~418µs host worker memcpy dominates), but **the large-N plateau is NOT transport** — it's mostly a η_strong metric artifact: η_strong=dual(N)/(2·single(N)) but each 5090 runs only N/2, and the 5090 is strongly sublinear (517 M/s@1M→553@8M), so per-GPU half-problems sit in a less-efficient regime than the single-full reference (~5–7% "loss", a reference choice not overhead; dual ≈100% vs single-on-half). Cross-vendor's 99% is partly metric-flattered (its small ~36% AMD share lands in AMD's efficient small-problem regime). Real squeezables: small-N transport (`PCIe x8/x8` riser+bifurcation → clean x16 / shared-host to skip the memcpy), `device[0]`=DISPLAY GPU (~6% extra mem-BW → move display to iGPU), depth-2 bubble. Binning/thermals NOT a factor (both boost ~2835–2895 MHz, 600W limit, no throttle). Curve dev: `experiment/v5/`; figures `docs/compare_{eta,fps}.png`; details `docs/sph_v4_summary.md` §3c + `memory/project-v5-2x5090-plan.md`.

### Single-GPU baseline — V0 reference vs V5 single-GPU mode (measured 2026-09-23/24)

One headless RTX 5090 (UUID-pinned), 2-D cavity 1M–32M, 3 interleaved trials per point, warmup 1000 + measured 2000–10000 steps, validation off, no timestamps, drift 0 on all 240 runs (two campaigns); card at its 600 W limit (~2707–2810 MHz SM) throughout. Data `logs/single_baseline_20260923_v5fix/` (post-fix, paper) and `logs/single_baseline_20260923/` (pre-fix), both mirrored under `docs/single_gpu_baseline_20260923/`; figure `docs/single_gpu_baseline_v0_vs_v5.png`, write-up `docs/single_gpu_baseline_v0_vs_v5.md`. Campaign `_run_single_baseline_campaign.py`, summary `_summarize_single_baseline.py`, per-kernel timing `_run_kernel_breakdown.py`. The 1M point is `cases/lid_driven_cavity_2d_gen` (same generator/physics family as 2M–32M); the retuned `lid_driven_cavity_2d` is listed as `1m_orig`.

| size | V0 sync (fps) | V0 2-in-flight | V5 sync | V5 2-in-flight | V5/V0 (2-in-flight) |
|---|---|---|---|---|---|
| 1M | 521.9 ± 0.1 | 545.9 ± 0.3 | 522.7 ± 1.4 | 548.7 ± 0.3 | 100.5% |
| 2M | 267.2 | 274.4 | 269.7 | 277.1 | 101.0% |
| 4M | 129.8 | 131.8 | 129.9 | 132.1 | 100.2% |
| 8M | 69.8 | 70.5 | 70.7 | 71.4 | 101.3% |
| 16M | 35.4 | 35.5 | 35.8 | 36.0 | 101.2% |
| 32M | 18.2 | 18.3 | 18.4 | 18.5 | 101.2% |

**Headline (after commit `f9c660e`):** the multi-GPU solver in single-GPU mode runs at **100.1–102.0% of V0** on every point 1M–32M (std ≤0.5%); only the retuned `1m_orig` case stays at 97.3%. Two frames in flight are worth +5% at 1M (both solvers) fading to +0.4% at 32M — the exposed CPU submit bubble is ~100–165 µs/step. Per-particle throughput 545–600 M particle-steps/s.

**What the gap was (pre-fix V5 = 95.6–97.4% of V0, flat in N):** per-kernel timestamps put it entirely in density (+5%) and force (+6–7%); `SHARING_MODE_CONCURRENT` was ruled out (`V5_CONCURRENT_BUFFERS=0` diagnostic: ≤1.2%). Swapping the voxel_id encodings between V0 and V5 swapped their numbers exactly. Root cause: V5's slab-friendly **x-slowest** `voxel_id` encoding makes y the fastest memory axis, but the three neighbor kernels kept V0's `dz→dy→dx(innermost)` nesting. Reordering to `dx→dz→dy(innermost)` (same neighbor set, different summation order) made V5 1–2% faster than V0; validated by drift 0, 2×5090 dual smoke with exact conservation, and the K=2 equivalence battery (ALL PASS). **Rule: the innermost neighbor loop must follow the fastest-varying axis of the voxel encoding.** Consequence: every pre-fix V5 number (single and dual, June–September) is systematically 3–4% low; re-measure before quoting η. K=4 chains on this Windows rig stall in the transport workers with old and new shaders alike (pre-existing, unrelated).

## SPH Architecture Plan

Full design: **`docs/sph_v2_design.md`** (V2.0 baseline implemented) + **`docs/sph_v3_design.md`** (V3 future optimizations including DLB + P2P backend).

Summary:
- **Method**: δ-plus WCSPH, explicit **leapfrog** integration (half-step velocity; algebraically equivalent to velocity Verlet KDK but 5 kernels/step instead of 6). Upgrade from OpenGL baseline's explicit Euler.
- **Neighbor search**: persistent uniform voxel grid (existing OpenGL approach retained).
- **Shader constants**: `VkSpecializationInfo` + `layout(constant_id=N) const` (replaces OpenGL `#define` injection).
- **Multi-GPU**: 1D slab decomposition, static K_split (default tuned for AMD+NV cross-vendor cavity 1M; V3.1 will add wait-time-driven adaptive partition). 1-voxel-thick ghost. Voxel-sorted own buffer; cascading interior/boundary split for correction (band=2) + density (band=3).
- **Crossing/migration**: merged into ghost flow via bit-exact Kernel A. No separate migration pipeline.
- **Transport**: pluggable backend abstraction planned (V3.2). Current implementation = CPU staging on host RAM + dedicated transfer queue for device↔staging DMA (V2 Path A+). Worker thread bridges source→dest sender/receiver staging.
- **Sync cadence**: 1 sync per step at end of step. V2 Path A+ hides the entire transfer chain (readback + worker memcpy + upload) behind correction_interior + density_deep_interior on the compute queue.
- **V0 → V1 → V2 → V2 Path A+ → V3 progression**: see `docs/sph_v1_design.md`, `docs/sph_v2_design.md`, `docs/sph_v3_design.md`. V2 Path A+ is the current production state (commit 1214643).

**Performance targets**:
- **Same-vendor 2× RTX 5090** (paper primary): 350 fps @ 2M particles. Estimated achievable via V3.2 P2P backend; transfer chain drops from ~1300 µs (cross-vendor PCIe DMA) to ~100 µs (same-vendor P2P), eliminating need for cascading split.
- **Cross-vendor NV+AMD** (paper portability section): already at 273 fps for 1M with V2 Path A+; V3.0 + V3.1 should push to ~290 fps (83% efficiency).
- **OpenGL baseline reference**: 1M @ 330 fps on single 5090.

## Performance Notes (OpenGL baseline, pre-migration)

- Headless compute: ~350 fps
- With rendering (60-vertex instanced spheres): ~170 fps
- With rendering (2-vertex lines): ~350 fps
- Bottleneck: fragment fill rate + overdraw, not vertex count

## Environment

- Python 3.13 venv at `.venv/`
- Vulkan SDK at `C:/VulkanSDK/1.4.341.1/` (`glslc.exe` used for shader compilation)
- GLFW for windowing
- `vulkan` (python-vulkan) package for Vulkan bindings
- `numpy` for particle initialization

## Running

```bash
# Compile shaders
.venv/Scripts/python.exe compile_shaders.py

# Run Phase 1 demo (10M particles, no-vsync, IMMEDIATE present)
.venv/Scripts/python.exe main_multigpu_particles.py

# Cross-vendor capability probes
.venv/Scripts/python.exe probe_external.py
.venv/Scripts/python.exe probe_interop.py
```
