"""
_run_v13_chain_bench.py — N-slab chain runner with virtual-GPU device mapping.

The M3 entry point: runs a ChainPartition of K slabs on any number of
physical devices via --device-map (K sims, each with its own VulkanContext;
sims sharing a physical device timeslice its queues — the virtual-GPU
emulation mode of docs/sph_v5_design.md §3.4). Pipelined (depth-2) wall-clock
fps + conservation + per-sim pool health + an end-of-run numeric
seam-integrity check at every cut (cross-side overshoot, A/B duplicates,
density band, vmax) — the same criteria the 8M snapshot study validated.

Usage:
    # K=3 on 2 physical GPUs (first interior slab live):
    .venv/Scripts/python.exe experiment/v13/_run_v13_chain_bench.py \\
        --weights 1,1,1 --device-map 0,1,0 --max-steps 20000 --warmup 5000

Slab weights (E32): --weights w0,w1,.. as given; --weights auto calibrates them
in pilot chains before the timed chain is built (experiment/v13/
weight_calibration.py: per-device busy time T_A + T_B + T_C from the phase
timestamps, omega = fluid particles / busy, at most --calibrate-rounds pilots,
the first one with equal weights or --calibrate-from),
needs --device-map and saves the record to --weights-file when given;
--calibrate-only stops after that. --weights-file with --device-map reuses a
saved calibration (slab count, device map and particle set checked, cuts
recomputed); without --device-map it is refused. Pilot lines carry the
"[calibrate]" prefix and end with "[calibrate] done"; the timed run's lines
follow unchanged.

Without --device-map the K slabs go round-robin over the discrete GPUs in
VulkanContextV13's discrete-first order (all devices when none is discrete):
0,1,0,1 for K = 4 on a two-GPU host, 0..7 on an eight-GPU node.

--switch-interval-ms (default 0.2) is applied with sys.setswitchinterval at
the start of main and printed in the header (switchinterval_s): the GIL switch
interval the transport worker threads run under. docs/cluster_v6/scripts/
run_chain_v6.py forwards its own value here, so the bench is the only place
that sets it.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V5 N-slab chain bench runner")
    p.add_argument("--case", default="cases/lid_driven_cavity_2d/case.yaml")
    p.add_argument("--weights", default=None,
                   help="K comma-separated slab weights (left to right; default 1,1,1), or 'auto': "
                        "calibrate in a pilot (module docstring; needs --device-map)")
    p.add_argument("--weights-file", default=None,
                   help="with --weights auto: save the calibration here; without --weights: reuse a saved one "
                        "(needs --device-map, checked against the file's)")
    p.add_argument("--calibrate-warmup", type=int, default=200,
                   help="pilot warmup frames W (not measured)")
    p.add_argument("--calibrate-steps", type=int, default=300,
                   help="pilot measured frames M")
    p.add_argument("--calibrate-rounds", type=int, default=2,
                   help="at most this many pilots (another one only when the cuts changed)")
    p.add_argument("--calibrate-from", default=None,
                   help="with --weights auto: K comma-separated weights of the first pilot (default equal)")
    p.add_argument("--calibrate-only", action="store_true",
                   help="with --weights auto: calibrate, save --weights-file, exit")
    p.add_argument("--device-map", default=None,
                   help="K comma-separated physical device indices; default round-robin over the "
                        "discrete GPUs (VulkanContextV13's discrete-first order; all devices when "
                        "none is discrete)")
    p.add_argument("--switch-interval-ms", type=float, default=0.2,
                   help="sys.setswitchinterval for this process, in ms (default 0.2): the GIL switch "
                        "interval of the transport worker threads; printed as switchinterval_s")
    p.add_argument("--sync-scheme", default="per-direction",
                   choices=["aggregated", "per-direction"],
                   help="interior slabs require per-direction")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--pool-safety", type=float, default=1.2,
                   help="REQUIRED-ish for chains: None would give every sim "
                        "the full global pool (VRAM explosion at K sims per "
                        "device). Pass 0 to force None/legacy.")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--defrag-cadence", type=int, default=None)
    p.add_argument("--no-defrag", action="store_true")
    p.add_argument("--validation", action="store_true")
    p.add_argument("--anatomy", action="store_true",
                   help="attach BenchTimers (compute + transfer pools) to every "
                        "sim and print one frame's per-phase durations per sim "
                        "at each defrag boundary — per-slab A/B/C + b_to_c_gap "
                        "+ DMA segments. Used to localize the cluster K>=3 "
                        "collapse (2026-09-05).")
    p.add_argument("--seam-check", action="store_true", default=True)
    p.add_argument("--no-seam-check", dest="seam_check", action="store_false")
    p.add_argument("--dump-state", default=None, metavar="FILE.npz",
                   help="write the alive own particles of every slab at the end of the run (position, velocity, "
                        "density, pressure, material group, slab), in pool order, without ids (the one-sweep "
                        "scheme keeps its previous values in extension_fields, so --dump-final cannot tag ids)")
    p.add_argument("--dump-state-series", default=None, metavar="DIR",
                   help="also write that state at every defrag boundary, DIR/step_<n>.npz (field figures of a "
                        "run; about 37 bytes per particle each)")
    p.add_argument("--dump-state-series-every", type=int, default=1, metavar="K",
                   help="with --dump-state-series: write the state only at every K-th defrag boundary, so that the "
                        "output keeps its interval when the defrag cadence is short (a fast free-surface flow "
                        "wants about 25 steps: claude/free_surface_dam_break.md, section 8.10)")
    p.add_argument("--dump-state-fields", default="", metavar="NAMES",
                   help="comma-separated extra per-particle fields of --dump-state / --dump-state-series: "
                        "acceleration, shift (the values the last step's force kernel wrote; 12 more bytes per "
                        "particle each). For diagnostics such as the work a shift does against the forces")
    p.add_argument("--phase-trace", default=None, metavar="DIR",
                   help="record every frame's phase A/B/C start+end GPU timestamps "
                        "per sim on one host clock (VK_KHR_calibrated_timestamps) "
                        "-> DIR/phase_trace.csv + calibration.csv; see "
                        "utils/phase_trace_v13.py (inter-GPU phase offset study, "
                        "2026-09-16). Attaches compute BenchTimers if --anatomy is off.")
    p.add_argument("--phase-trace-calibrate-every", type=int, default=100)
    p.add_argument("--step-trace", default=None, metavar="DIR",
                   help="E29: record EVERY step of the depth-2 loop on one host clock — per sim "
                        "phase A/B/C, per link readback / worker / upload time points and bytes "
                        "-> DIR/steps_device.csv, steps_link.csv, run_meta.json (utils/"
                        "phase_trace_v13.StepTracer). Off by default; excludes --anatomy / "
                        "--phase-trace; needs --depth <= 2.")
    p.add_argument("--step-trace-calibrate-ms", type=float, default=500.0,
                   help="period of the step trace's clock-calibration thread (ms)")
    p.add_argument("--balance", choices=("off", "npf", "np", "time"), default="off",
                   help="V13 dynamic load balancing of a two-slab chain (utils/balance_v13.py): after every "
                        "periodic defrag the cut moves to where --weights would place it for the current "
                        "fluid (npf) or all particles (np), or (time) by the two cards' measured waiting time "
                        "in the last step (attaches the --anatomy timers). off (default): the static cut of v7.")
    p.add_argument("--minimum-own-columns", type=int, default=None,
                   help="static chain (no --balance, no --dynamic-grid): the least number of own voxel columns "
                        "of a slab when the cuts are placed (default: the partition's, 3)")
    p.add_argument("--dynamic-grid", action="store_true",
                   help="the N-slab run-time grid path (claude/v13_dynamic_balance_plan.md section 8): every "
                        "slab anchored at its leading cut, column count and seam columns read at run time "
                        "(the *_dynamic_grid modules). Implied by --balance with more than two slabs; with two "
                        "slabs it replaces the anchored pair; with --balance off the cuts stay (a test).")
    p.add_argument("--balance-every", type=int, default=1, metavar="K",
                   help="with --balance: look at the load only at every K-th defrag boundary. A look reads every "
                        "slab's voxel counts back (58 ms on 7.35 M particles); with a defrag every 25 steps, as a "
                        "fast free-surface flow wants, one look per defrag is 7 % of a two-card run")
    p.add_argument("--balance-min-columns", type=int, default=1,
                   help="move the cut only when it is at least this many voxel columns off")
    p.add_argument("--balance-max-columns", type=int, default=4,
                   help="move the cut by at most this many voxel columns per defrag boundary")
    p.add_argument("--balance-pool-share", type=float, default=1.0,
                   help="with --balance: each slab's own pool as a share of the case's pool (1.0 = either "
                        "slab may hold every particle)")
    p.add_argument("--balance-force", default=None, metavar="SHIFTS",
                   help="test switch: comma-separated cut shifts (voxel columns, signed) applied at successive "
                        "defrag boundaries instead of the load's target, then repeated")
    p.add_argument("--dump-final", default=None, metavar="FILE.npz",
                   help="tag every particle with its row in the case and write the end state sorted by that "
                        "id (analysis/state_dump_v13.py; set V13_TRANSPORT_EXTENSION=1 when particles cross "
                        "the cut). One or two slabs.")
    p.add_argument("--dump-series", default=None, metavar="DIR",
                   help="diagnostic, with --dump-final: also write the state by particle id at every defrag "
                        "boundary, DIR/step_<n>.npz (same format; about 37 bytes per particle each)")
    p.add_argument("--step-trace-detail", choices=("phases", "full"), default="phases",
                   help="phases (default): phase starts / ends, both ghost_send ends and every transfer "
                        "tick; full: also the per-kernel ticks inside the phases")
    return p.parse_args()


def seam_integrity_check(chain, sims, global_case) -> bool:
    """Numeric end-state check at every cut: overshoot, duplicates, fields.

    Reads back each sim's own alive particles (positions are global — the
    partition shifts only voxel-grid origins) and applies the same criteria
    the 8M snapshot study established: cross-side overshoot < 1 dx,
    zero cross-pair duplicates near each seam, density within the weakly-
    compressible band, vmax <= lid speed + tolerance."""
    h = global_case.physics.smoothing_length
    origin_x = global_case.grid.origin_x
    dimension = global_case.physics.dimension
    # Lattice spacing from the initial positions themselves (the old
    # 1/sqrt(N) shortcut assumed a 2D unit-square domain; it is ~14x off
    # for 3D and wrong for stretched domains). Unique x levels of a
    # lattice case are exact, so the minimum positive gap IS dx.
    unique_x = np.unique(np.round(
        global_case.initial.positions[:, 0].astype(np.float64), 9))
    dx = float(np.diff(unique_x).min())

    per_sim = []
    for sim in sims:
        capacities = sim.case.capacities
        pool = capacities.total_pool_capacity()
        raw = sim.readback_buffers_batch(
            ["position_voxel_id", "velocity_mass", "density_pressure"])
        position_voxel = np.frombuffer(
            raw["position_voxel_id"], np.float32).reshape(pool, 4)
        velocity_mass = np.frombuffer(
            raw["velocity_mass"], np.float32).reshape(pool, 4)
        density_pressure = np.frombuffer(
            raw["density_pressure"], np.float32).reshape(pool, 2)
        own = slice(sim.own_first_pid(),
                    sim.own_first_pid() + capacities.own_pool_size)
        alive = velocity_mass[own, 3] > 0
        per_sim.append({
            # Keep all `dimension` coordinates: the duplicate check must
            # quantize the FULL position, or every 3D z-column collapses
            # onto one (x, y) key and reports thousands of false pairs.
            "position": position_voxel[own, 0:dimension][alive],
            "speed": np.sqrt((velocity_mass[own, 0:3][alive] ** 2).sum(1)),
            "density": density_pressure[own, 0][alive],
        })

    all_ok = True
    for cut_index, cut in enumerate(chain.cuts):
        x_cut = origin_x + cut * h
        left, right = per_sim[cut_index], per_sim[cut_index + 1]
        left_overshoot = (left["position"][:, 0].max() - x_cut) / dx
        right_overshoot = (x_cut - right["position"][:, 0].min()) / dx
        band = 20 * dx
        left_band = left["position"][
            np.abs(left["position"][:, 0] - x_cut) < band]
        right_band = right["position"][
            np.abs(right["position"][:, 0] - x_cut) < band]
        quantized_left = set(map(tuple, np.round(left_band / (dx / 4)).astype(np.int64)))
        quantized_right = set(map(tuple, np.round(right_band / (dx / 4)).astype(np.int64)))
        duplicates = len(quantized_left & quantized_right)
        ok = (left_overshoot < 1.0 and right_overshoot < 1.0
              and duplicates == 0)
        all_ok &= ok
        print(f"[chain_v13] seam {cut_index} (col {cut}): "
              f"L_overshoot={left_overshoot:+.2f}dx "
              f"R_overshoot={right_overshoot:+.2f}dx dup={duplicates} "
              f"{'OK' if ok else '*** FAIL ***'}")

    density_all = np.concatenate([s["density"] for s in per_sim])
    speed_all = np.concatenate([s["speed"] for s in per_sim])
    rest = 1000.0
    density_ok = (density_all.min() > rest * 0.95
                  and density_all.max() < rest * 1.05)
    speed_ok = speed_all.max() <= 1.0 + 1e-3
    all_ok &= density_ok and speed_ok
    print(f"[chain_v13] fields: rho[{density_all.min():.1f},"
          f"{density_all.max():.1f}] vmax={speed_all.max():.4f} "
          f"{'OK' if density_ok and speed_ok else '*** FAIL ***'}")
    return all_ok


def vulkan_device_counts() -> tuple[int, int]:
    """(discrete GPUs, all devices) from a short-lived Vulkan instance. VulkanContextV13 orders the
    discrete GPUs first, so they are device indices 0..discrete-1."""
    from vulkan import (VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, VkApplicationInfo, VkInstanceCreateInfo,
                        vkCreateInstance, vkDestroyInstance, vkEnumeratePhysicalDevices,
                        vkGetPhysicalDeviceProperties)
    from experiment.v13.utils.vulkan_context_v13 import TARGET_API_VERSION
    application_info = VkApplicationInfo(pApplicationName="chain_v13_device_count", apiVersion=TARGET_API_VERSION)
    instance = vkCreateInstance(VkInstanceCreateInfo(pApplicationInfo=application_info), None)
    try:
        devices = vkEnumeratePhysicalDevices(instance)
        discrete = sum(1 for device in devices
                       if vkGetPhysicalDeviceProperties(device).deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
    finally:
        vkDestroyInstance(instance, None)
    if len(devices) == 0:
        raise SystemExit("no Vulkan physical device found")
    return discrete, len(devices)


def main() -> int:
    args = parse_args()
    if not 0.001 <= args.switch_interval_ms <= 1000.0:       # also rejects nan / inf; CPython keeps whole us
        sys.exit(f"--switch-interval-ms must be in [0.001, 1000] ms, got {args.switch_interval_ms}")
    sys.setswitchinterval(args.switch_interval_ms / 1000.0)
    print(f"[chain_v13] switchinterval_s={sys.getswitchinterval():.6g}", flush=True)
    if args.weights_file and args.weights is None and args.device_map is None:
        sys.exit("--weights-file needs --device-map: the run's device map is checked against the file's, "
                 "never taken from it")

    from experiment.v13 import weight_calibration
    from experiment.v13.utils.case_loader_v13 import load_case_v13
    from experiment.v13.utils.orchestrator_v13 import ChainOrchestratorV13
    from experiment.v13.utils.partition_v13 import (MINIMUM_OWN_COLUMNS_BALANCED, compute_balanced_chain_partition,
                                                    compute_balanced_pair_partition, compute_chain_partition)
    from experiment.v13.utils.simulator_v13 import SphSimulatorV13, band_overlap_record, configured_v13_switches
    from experiment.v13.utils.vulkan_context_v13 import VulkanContextV13

    pool_safety = None if args.pool_safety == 0 else args.pool_safety
    global_case = load_case_v13(args.case)
    expected_total = int(global_case.initial.positions.shape[0])
    defrag_cadence = (args.defrag_cadence if args.defrag_cadence is not None
                      else global_case.numerics.defrag_cadence)
    if args.no_defrag:
        defrag_cadence = args.max_steps + 1
    requested_map = (None if args.device_map is None
                     else [int(d) for d in args.device_map.split(",")])

    # Slab weights: given, calibrated in pilot chains (--weights auto), or a saved calibration.
    calibration = None
    weights_file_sha256 = None
    if args.weights == "auto":
        if requested_map is None:
            sys.exit("--weights auto needs --device-map (one entry per slab)")
        device_map = requested_map
        slab_count = len(device_map)
        if args.calibrate_only and not args.weights_file:
            print("[calibrate] WARNING: --calibrate-only without --weights-file keeps nothing")
        if slab_count == 1:
            weights, weights_source = [1.0], "auto (K=1, nothing to calibrate)"
        else:
            if os.environ.get("V13_PER_SIM_PIPELINE", "0") == "1":
                sys.exit("--weights auto reads the phase ticks every frame: V13_PER_SIM_PIPELINE=1 calls "
                         "on_frame_done only at drains (use 0 or 2)")
            initial_weights = None
            if args.calibrate_from:
                initial_weights = [float(w) for w in args.calibrate_from.split(",")]
                if len(initial_weights) != slab_count:
                    sys.exit(f"--calibrate-from needs {slab_count} weights")
            calibration = weight_calibration.calibrate(
                global_case, args.case, device_map,
                {"warmup": args.calibrate_warmup, "steps": args.calibrate_steps,
                 "rounds": args.calibrate_rounds, "depth": args.depth, "pool_safety": pool_safety,
                 "sync_scheme": args.sync_scheme, "validation": args.validation,
                 "defrag_cadence": defrag_cadence},
                initial_weights=initial_weights)
            weights, weights_source = calibration["weights"], "auto"
            if args.weights_file:
                calibration["switch_interval_s"] = sys.getswitchinterval()   # the pilots ran under it
                weights_file_sha256 = weight_calibration.write_weights_file(args.weights_file, calibration)
                print(f"[calibrate] wrote {args.weights_file} (sha256 {weights_file_sha256[:16]})")
        print("[calibrate] done", flush=True)
        if args.calibrate_only:
            return 0
    elif args.weights_file:
        if args.weights is not None:
            sys.exit("--weights-file reuses a calibration: drop --weights (or pass --weights auto)")
        calibration = weight_calibration.read_weights_file(args.weights_file, global_case, args.case,
                                                           requested_map)
        weights, device_map = calibration["weights"], calibration["device_map"]
        slab_count = len(weights)
        weights_source = "file"
        weights_file_sha256 = weight_calibration.file_digest(args.weights_file)
    else:
        weights = [float(w) for w in (args.weights or "1.0,1.0,1.0").split(",")]
        slab_count = len(weights)
        weights_source = "given"
        if requested_map is not None:
            device_map = requested_map
            if len(device_map) != slab_count:
                sys.exit(f"--device-map needs {slab_count} entries")
        else:
            discrete, device_count = vulkan_device_counts()
            rotation = discrete if discrete > 0 else device_count
            device_map = [index % rotation for index in range(slab_count)]
            print(f"[chain_v13] default device map: round-robin over "
                  + (f"the {discrete} discrete GPU(s) of {device_count} Vulkan devices" if discrete > 0
                     else f"all {device_count} Vulkan devices (none is discrete)"))

    dynamic_grid = args.dynamic_grid or (args.balance != "off" and slab_count > 2)
    if dynamic_grid:
        if args.balance in ("np", "time"):
            sys.exit("--dynamic-grid: --balance npf or off (np / time are the two-slab anchored path's)")
        if not 0.0 < args.balance_pool_share <= 1.0:
            sys.exit("--balance-pool-share must be in (0, 1]")
        chain = compute_balanced_chain_partition(
            global_case, weights,
            own_pool_size=int(global_case.capacities.own_pool_size * args.balance_pool_share))
    elif args.balance != "off":
        if not 0.5 < args.balance_pool_share <= 1.0:
            sys.exit("--balance-pool-share must be in (0.5, 1]")
        chain = compute_balanced_pair_partition(
            global_case, weights,
            own_pool_size=int(global_case.capacities.own_pool_size * args.balance_pool_share))
    elif args.minimum_own_columns is not None:
        chain = compute_chain_partition(global_case, weights, pool_safety,
                                        minimum_own_columns=args.minimum_own_columns)
    else:
        chain = compute_chain_partition(global_case, weights, pool_safety)
    if calibration is not None and [int(cut) for cut in chain.cuts] != calibration["cuts"]:
        raise SystemExit(f"cuts {list(chain.cuts)} differ from the calibration's {calibration['cuts']}")

    print(f"[chain_v13] K={slab_count} weights={weights} "
          f"device_map={device_map} sync={args.sync_scheme} "
          f"depth={args.depth} pool_safety={pool_safety} "
          f"switchinterval_s={sys.getswitchinterval():.6g}")
    print(f"[chain_v13] weights source={weights_source} cuts={[int(cut) for cut in chain.cuts]}"
          + (f" file={args.weights_file} sha256={weights_file_sha256[:16]}" if weights_file_sha256 else ""))
    print("[chain_v13] v13 switches: " + " ".join(f"{name}={value}" for name, value in configured_v13_switches().items()))

    contexts, sims = [], []
    if args.dump_final:
        from experiment.v13.analysis import state_dump_v13
        state_dump_v13.install(SphSimulatorV13)
    step_tracer = None
    extra_device_extensions = None
    if args.phase_trace:
        from experiment.v13.utils.phase_trace_v13 import (
            CALIBRATED_TIMESTAMPS_EXTENSION, PhaseTracer)
        extra_device_extensions = [CALIBRATED_TIMESTAMPS_EXTENSION]
    if args.step_trace:
        if args.anatomy or args.phase_trace:
            raise SystemExit("--step-trace installs its own timers: drop --anatomy / --phase-trace")
        if args.depth > 2:
            raise SystemExit("--step-trace keeps two frames of timestamps: needs --depth <= 2")
        if os.environ.get("V13_PER_SIM_PIPELINE", "0") == "1":
            raise SystemExit("--step-trace needs on_frame_done every frame: V13_PER_SIM_PIPELINE=1 calls it "
                             "only at drains (use 0 or 2)")
        from experiment.v13.utils.phase_trace_v13 import (
            CALIBRATED_TIMESTAMPS_EXTENSION_CHOICES, StepTracer)
        extra_device_extensions = [CALIBRATED_TIMESTAMPS_EXTENSION_CHOICES]   # KHR, else EXT
    try:
        for index in range(slab_count):
            ctx = VulkanContextV13.create(
                device_index=device_map[index],
                enable_validation=args.validation,
                application_name=f"chain_v13_s{index}",
                extra_device_extensions=extra_device_extensions)
            contexts.append(ctx)
            sims.append(SphSimulatorV13(ctx, chain.slabs[index],
                                       sync_scheme=args.sync_scheme))

        if args.dump_final:
            state_dump_v13.assign(sims, global_case, [int(cut) for cut in chain.cuts] if slab_count > 1 else None)
        step_tracer = (StepTracer(sims, calibrate_ms=args.step_trace_calibrate_ms,
                                  detail=args.step_trace_detail)
                       if args.step_trace else None)
        anatomy_timers = []
        phase_timers = []
        timed_balance = args.balance == "time"          # V13: the balancer reads the cards' phase times
        balancer_ref: list = []
        if args.anatomy or args.phase_trace or timed_balance:
            from experiment.v13.utils.bench_v13 import (
                BenchTimer, compute_durations, split_parity_ticks)
            for index, sim in enumerate(sims):
                bench = BenchTimer(sim.ctx, label=f"s{index}")
                sim.bench = bench
                phase_timers.append(bench)
                if args.anatomy or timed_balance:
                    bench_transfer = BenchTimer(
                        sim.ctx, label=f"s{index}_transfer",
                        queue_family_index=sim.ctx.transfer_queue_family_index)
                    sim.bench_transfer = bench_transfer
                    anatomy_timers.append((bench, bench_transfer))

        def write_state(target: str) -> int:
            """The alive own particles of every slab (position, velocity, density, pressure, material group,
            slab), in pool order; returns their number. The pipeline must be drained."""
            import numpy as _numpy
            extra_fields = [name for name in args.dump_state_fields.split(",") if name]
            unknown = sorted(set(extra_fields) - {"acceleration", "shift"})
            if unknown:
                raise SystemExit(f"--dump-state-fields: unknown field(s) {unknown}")
            parts = {name: [] for name in ("position", "velocity", "density", "pressure", "material", "slab",
                                           *extra_fields)}
            for slab_index, sim in enumerate(sims):
                capacities = sim.case.capacities
                pool = capacities.total_pool_capacity()
                fields = sim.readback_buffers_batch(
                    ["position_voxel_id", "velocity_mass", "density_pressure", "material", *extra_fields])
                position = _numpy.frombuffer(fields["position_voxel_id"], _numpy.float32)[:pool * 4].reshape(pool, 4)
                velocity = _numpy.frombuffer(fields["velocity_mass"], _numpy.float32)[:pool * 4].reshape(pool, 4)
                density = _numpy.frombuffer(fields["density_pressure"], _numpy.float32)[:pool * 2].reshape(pool, 2)
                group = _numpy.frombuffer(fields["material"], _numpy.uint32)[:pool]
                own = slice(sim.own_first_pid(), sim.own_first_pid() + capacities.own_pool_size)
                alive = position[own, 3] > 0.5
                parts["position"].append(position[own, 0:3][alive])
                parts["velocity"].append(velocity[own, 0:3][alive])
                parts["density"].append(density[own, 0][alive])
                parts["pressure"].append(density[own, 1][alive])
                parts["material"].append(group[own][alive])
                for name in extra_fields:
                    values = _numpy.frombuffer(fields[name], _numpy.float32)[:pool * 4].reshape(pool, 4)
                    parts[name].append(values[own, 0:3][alive])
                parts["slab"].append(_numpy.full(int(alive.sum()), slab_index, dtype=_numpy.uint8))
            _numpy.savez(target, **{name: _numpy.concatenate(values) for name, values in parts.items()})
            return sum(len(values) for values in parts["slab"])

        def on_defrag(frame_n: int, report: list) -> None:
            if args.dump_state_series and (frame_n // defrag_cadence) % max(args.dump_state_series_every, 1) == 0:
                os.makedirs(args.dump_state_series, exist_ok=True)
                count = write_state(os.path.join(args.dump_state_series, f"step_{frame_n:06d}.npz"))
                print(f"[chain_v13] state series step {frame_n}: {count:,} particles", flush=True)
            if args.dump_series and args.dump_final:
                os.makedirs(args.dump_series, exist_ok=True)
                series = state_dump_v13.dump(sims, global_case,
                                            os.path.join(args.dump_series, f"step_{frame_n:06d}.npz"))
                print(f"[chain_v13] series step {frame_n}: {series['particles']:,} particles, "
                      f"{series['missing']:,} no longer exist", flush=True)
            if step_tracer is not None:
                step_tracer.on_defrag(frame_n, args.warmup)
            migrations = "/".join(str(r["interval_migration"]) for r in report)
            drops = sum(r["overflow_install_tail"] for r in report)
            if drops:
                print(f"[migration] frame {frame_n}: interval {migrations} "
                      f"*** DROPS={drops} ***", file=sys.stderr, flush=True)
            if anatomy_timers:
                # Pipeline is drained here; the query pools hold the LAST
                # executed frame's ticks — one full-frame anatomy per sim.
                slab_timing = []
                for index, (bench, bench_transfer) in enumerate(anatomy_timers):
                    ticks = bench.read_frame(include_defrag=False)
                    ticks.update(bench_transfer.read_frame(include_defrag=False))
                    previous_c_end = None
                    if bench.parity_regions:
                        # last executed frame is frame_n-1; the other parity
                        # region still holds frame_n-2's phase C ticks.
                        ticks, previous_c_end = split_parity_ticks(
                            ticks, (frame_n - 1) % 2)
                    durations = compute_durations(ticks)
                    if previous_c_end is not None and "a_start" in ticks:
                        durations["c_to_a_gap_us"] = (ticks["a_start"] - previous_c_end) / 1000.0
                    keys = ("phase_a_us", "predict_us", "update_voxel_us", "phase_b_us", "phase_c_us",
                            "shadow_scan_us", "shadow_fill_us", "shadow_refresh_us",
                            "correction_interior_us", "density_deep_interior_us",
                            "correction_density_interior_us",       # E39 B1 (fused)
                            "wall_extrapolate_us",
                            "force_deep_interior_us", "install_leading_us",
                            "install_trailing_us", "correction_boundary_us",
                            "density_us", "density_boundary_us",
                            "correction_density_boundary_us",       # E39 B1 (fused)
                            "density_copy_us",
                            "force_us", "force_boundary_us",
                            "a_to_b_gap_us", "b_to_c_gap_us", "c_to_a_gap_us",
                            "readback_leading_dma_us", "readback_trailing_dma_us",
                            "upload_leading_dma_us", "upload_trailing_dma_us",
                            "upload_leading_to_c_gap_us",
                            "upload_trailing_to_c_gap_us")
                    slab_timing.append({
                        "busy_ms": sum(durations.get(key, 0.0)
                                       for key in ("phase_a_us", "phase_b_us", "phase_c_us")) / 1000.0,
                        "wait_ms": sum(durations.get(key, 0.0)
                                       for key in ("a_to_b_gap_us", "b_to_c_gap_us", "c_to_a_gap_us")) / 1000.0})
                    if not args.anatomy:
                        continue
                    parts = " ".join(
                        f"{key.replace('_us', '')}={durations[key]:.0f}"
                        for key in keys if key in durations)
                    print(f"[anatomy] f{frame_n} s{index}: {parts}", flush=True)
                if timed_balance and balancer_ref:
                    balancer_ref[0].observe_timing(frame_n, slab_timing)
                loop = orch_ref[0].loop_trace_stats() if (orch_ref and args.anatomy) else {}
                if loop:
                    print(f"[loop] f{frame_n}: " + " ".join(f"{k}={v}" for k, v in loop.items()), flush=True)

        orch_ref: list = []
        with ChainOrchestratorV13(sims, defrag_cadence=defrag_cadence) as orch:
            orch_ref.append(orch)
            orch.bootstrap_all()
            balancer = None
            if args.balance != "off":
                from experiment.v13.utils.balance_v13 import ChainBalancer, PairBalancer
                if dynamic_grid:
                    orch.parallel_defrag = True     # N-slab path: the per-slab host work on one thread per slab
                    # one check = one shift per cut, 'a:b:c'; a single number moves every cut by it
                    forced = ([[int(shift) for shift in entry.split(":")] if ":" in entry
                               else [int(entry)] * len(chain.cuts)
                               for entry in args.balance_force.split(",")] if args.balance_force else None)
                    balancer = ChainBalancer(global_case, chain, sims, weights, mode=args.balance,
                                             min_columns=args.balance_min_columns,
                                             max_columns=args.balance_max_columns, forced_shifts=forced,
                                             minimum_own_columns=MINIMUM_OWN_COLUMNS_BALANCED)
                else:
                    forced = ([int(shift) for shift in args.balance_force.split(",")]
                              if args.balance_force else None)
                    balancer = PairBalancer(global_case, chain, sims, weights, mode=args.balance,
                                            min_columns=args.balance_min_columns,
                                            max_columns=args.balance_max_columns, forced_shifts=forced)
                balancer_ref.append(balancer)
                if args.balance_every <= 1:
                    orch.after_defrag = balancer.on_defrag_boundary
                else:
                    def balance_at_boundary(frame_n: int) -> None:
                        if (frame_n // defrag_cadence) % args.balance_every == 0:
                            balancer.on_defrag_boundary(frame_n)
                    orch.after_defrag = balance_at_boundary
                print(f"[balance] mode={args.balance} min_columns={args.balance_min_columns} "
                      f"max_columns={args.balance_max_columns} pool_share={args.balance_pool_share} "
                      f"forced={forced} initial cuts {[int(cut) for cut in chain.cuts]}"
                      + (" (run-time grids)" if dynamic_grid else " (anchored pair)"), flush=True)
            tracer = None
            if args.phase_trace:
                # After bootstrap: the timers' slot maps are frozen by now.
                tracer = PhaseTracer(sims, phase_timers,
                                     calibrate_every=args.phase_trace_calibrate_every)
                orch.on_frame_done = tracer.on_frame_done
            if step_tracer is not None:
                orch.on_frame_done = step_tracer.on_frame_done
            result = orch.run_pipelined(
                args.max_steps, depth=args.depth, warmup=args.warmup,
                on_defrag=on_defrag)
            boundary = orch.defrag_summary()
            if boundary["boundaries"]:
                print(f"[defrag] {boundary['boundaries']} boundaries, mean ms: report "
                      f"{boundary.get('report_milliseconds', 0.0):.2f}, defrag (all sims) "
                      f"{boundary.get('defrag_milliseconds', 0.0):.2f}, after "
                      f"{boundary.get('after_milliseconds', 0.0):.2f}; per sim read-back / scan / upload / "
                      "command: " + "; ".join(
                          f"{entry['read_back_milliseconds']:.2f} / {entry['scan_milliseconds']:.2f} / "
                          f"{entry['upload_milliseconds']:.2f} / {entry['command_milliseconds']:.2f}"
                          for entry in boundary["per_sim"]), flush=True)
            count_checks = sum(getattr(sim, "balance_count_checks", 0) for sim in sims)
            if count_checks:
                print(f"[balance] V13_BALANCE_CHECK_COUNTS: {count_checks} read-backs after a defrag, each equal "
                      "voxel by voxel to the counts of that defrag's prefix scan", flush=True)
            if tracer is not None:
                tracer.write(args.phase_trace)
            if step_tracer is not None:
                step_tracer.write(args.step_trace, orch, meta={
                    "case": args.case, "K": slab_count, "weights": weights, "device_map": device_map,
                    "depth": args.depth, "sync_scheme": args.sync_scheme, "pool_safety": pool_safety,
                    "switch_interval_s": sys.getswitchinterval(), "v13_switches": configured_v13_switches(),
                    # E39 B3: V13_BAND_OVERLAP's chain verdict + each slab's resolution
                    "band_overlap": band_overlap_record(sims),
                    # E7 B2: how each worker's dest guards completed (counts
                    # after the drained run; the stop() lines repeat them)
                    "dest_guard": orch.dest_guard_record(),
                    "max_steps": args.max_steps, "warmup": args.warmup, "defrag_cadence": defrag_cadence,
                    "result": result, "weights_source": weights_source, "weights_file": args.weights_file,
                    "weights_file_sha256": weights_file_sha256,
                    "weight_calibration": weight_calibration.json_ready(calibration),
                    "partition": [{"own_global_first_column": g.own_global_first_column,
                                   "own_global_last_column": g.own_global_last_column,
                                   "own_particle_count": g.own_particle_count,
                                   "has_leading_peer": g.has_leading_peer,
                                   "has_trailing_peer": g.has_trailing_peer} for g in chain.geometry]})
            print(f"[chain_v13] TOTAL: {result['frame_count']} steps in "
                  f"{result['elapsed_s']:.2f}s = {result['fps']:.1f} fps")
            if "steady_fps" in result:
                print(f"[chain_v13] STEADY (post-warmup {args.warmup}): "
                      f"{result['steady_frames']} steps in "
                      f"{result['steady_s']:.2f}s = "
                      f"{result['steady_fps']:.1f} fps")

            if args.dump_final:
                dumped = state_dump_v13.dump(sims, global_case, args.dump_final)
                print(f"[chain_v13] end state -> {args.dump_final}: {dumped['particles']:,} particles, "
                      f"{dumped['missing']:,} no longer exist, per slab {dumped['per_slab']}", flush=True)
            if balancer is not None:
                summary = balancer.summary()
                print("[balance] summary: " + " ".join(
                    f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
                    for key, value in summary.items()), flush=True)
            for sim in sims:
                sim.submit_defrag_and_wait()
            total = 0
            stamp_errors_gpu = 0
            overflow_total = 0
            far_migration_total = 0
            for index, sim in enumerate(sims):
                status = sim.readback_global_status()
                health = sim.readback_pool_health()
                total += status["alive_particle_count"]
                stamp_errors_gpu += status.get("stamp_error_count", 0)
                overflow_counters = {name: value for name, value in status.items()
                                     if name.startswith("overflow_")}
                overflow_total += sum(overflow_counters.values())
                # V13_GHOST_LAYERS = 2: a two-column jump is installed into the
                # receiver's own column 1 AFTER Phase B computed column 2's
                # correction, so that step is not seam-equivalent. Impossible
                # under CFL; must stay 0 (cumulative, never reset).
                far_migration_total += status.get("far_migration_count", 0)
                print(f"[chain_v13] sim{index} seam: ghost_layers={sim.ghost_layers()} "
                      f"departed peak/frame={health['peak_departed_count']} "
                      f"capacity={health['departed_pool_size']} "
                      f"far_migration={status['far_migration_count']} "
                      + " ".join(f"{name}={value}" for name, value in overflow_counters.items()))
                print(f"[chain_v13] sim{index} (dev{device_map[index]}): "
                      f"alive={status['alive_particle_count']:,} "
                      f"pool_used={health['used_fraction']*100:.1f}% "
                      f"peak_migration={health['peak_migration_count']} "
                      f"drops={status['overflow_install_tail']} "
                      f"stamp_err={status.get('stamp_error_count', 0)}"
                      + (f" sample=0x{status.get('stamp_error_sample', 0):08x}"
                         if status.get("stamp_error_count", 0) else ""))
            stamp_errors_host = sum(
                getattr(worker, "stamp_error_count", 0)
                for worker in getattr(orch, "workers", []))

            # Per-worker wait/copy accounting across the WHOLE run: where
            # does each exchange spend its time? (thermal-vs-comm-vs-bug
            # discrimination, 2026-09-05.)
            for worker in getattr(orch, "workers", []):
                segment_samples: dict = {}
                for stamps in worker.timestamps.values():
                    if "dequeue_ns" not in stamps:
                        continue
                    pairs = (("src_wait", "dequeue_ns", "source_wait_ns"),
                             ("dest_guard", "source_wait_ns", "dest_guard_ns"),
                             ("upload_guard", "dest_guard_ns", "wait_ns"),
                             ("copy", "wait_ns", "copy_ns"),
                             ("signal", "copy_ns", "signal_ns"))
                    for name, start_key, end_key in pairs:
                        segment_samples.setdefault(name, []).append(
                            (stamps[end_key] - stamps[start_key]) / 1000.0)
                if not segment_samples:
                    continue
                parts = []
                for name, values in segment_samples.items():
                    values.sort()
                    parts.append(f"{name}="
                                 f"{values[len(values)//2]:.0f}/"
                                 f"{values[int(len(values)*0.9)]:.0f}/"
                                 f"{values[-1]:.0f}")
                print(f"[worker {worker.label}] us p50/p90/max: "
                      + "  ".join(parts))
            # Bytes per link per frame: host copy (live bytes when the worker is
            # count-aware) and the DMA size (one readback = one upload).
            for worker in getattr(orch, "workers", []):
                frames = max(1, getattr(worker, "copy_frame_count", 0))
                print(f"[link {worker.label}] bytes/frame: host_copy="
                      f"{getattr(worker, 'total_copy_bytes', 0) / frames / 1024:.1f} KiB "
                      f"dma={getattr(worker, 'staging_bytes', 0) / 1024:.1f} KiB "
                      f"over {getattr(worker, 'copy_frame_count', 0)} frames")
            drift = total - expected_total
            if args.dump_state:
                print(f"[chain_v13] end state -> {args.dump_state}: {write_state(args.dump_state):,} particles")
            print(f"[chain_v13] final: total={total:,} "
                  f"(expected {expected_total:,}) drift={drift} "
                  f"stamp_errors gpu={stamp_errors_gpu} host={stamp_errors_host} "
                  f"overflow_total={overflow_total} far_migration_total={far_migration_total}")

            seam_ok = True
            if args.seam_check:
                seam_ok = seam_integrity_check(chain, sims, global_case)
            if (drift != 0 or not seam_ok or overflow_total != 0 or far_migration_total != 0
                    or stamp_errors_gpu != 0 or stamp_errors_host != 0):
                print("[chain_v13] *** VALIDATION FAILED ***")
                return 1
    finally:
        if step_tracer is not None:
            step_tracer.close()
        for sim in sims:
            sim.destroy()
        for ctx in contexts:
            ctx.destroy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
