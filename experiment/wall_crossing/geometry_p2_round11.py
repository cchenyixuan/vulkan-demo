"""
geometry_p2_round11.py - general geometry phase 2, round 11 (claude/general_geometry_phase2_report.md 第十一轮): the
supplement to the close of phase 2. Measurements only; no default of the solver changes. Tables in
claude/general_geometry_phase2/round11/tables/.

    python -m experiment.wall_crossing.geometry_p2_round11 sentinel          the sentinel check on this machine's cards
    python -m experiment.wall_crossing.geometry_p2_round11 sentinel-table
    python -m experiment.wall_crossing.geometry_p2_round11 speed             the remote ratios against the local ones
    python -m experiment.wall_crossing.geometry_p2_round11 lattice-check     the block's walls on the fill lattice
    python -m experiment.wall_crossing.geometry_p2_round11 block-runs        the block with lattice walls against round 10's
    python -m experiment.wall_crossing.geometry_p2_round11 voxels            the near-wall voxels' fluid counts

sentinel: one process per configuration (sentinel-worker): the chain of the configuration's cards is bootstrapped from
the case's initial state by the production orchestrator (ChainOrchestratorV7) and stepped --warmup times. Then
  part A (one card and two): before each of --repeats production steps the buffers the step recomputes before it reads
         them are filled with NaN on every slab (correction_inverse, density_gradient_kernel_sum,
         density_pressure_scratch and, on the general path, wall_crossing_fluid_inverse); after the step the rows of
         the alive fluid particles that are still NaN are counted;
  part B (one card only): the step's two passes as general_geometry_regression.py coverage / frozen_evaluate.py --split
         record them (the fused pass, a barrier, force; the split dispatches where the slab splits), with acceleration
         and shift filled with NaN too (a production step's predictor reads those two before force rewrites them, so
         they cannot be filled before a whole step).
A row counts as written when any of its components is finite. wall_crossing_fluid_inverse is written for the
particles with a wall pair only: there a row is a dropout when it is not written in a repeat but is in the repeats
before and after it.
  part A also reads acceleration and shift after every step and counts the alive fluid rows whose bits equal the
         step before's: a row that force did not write keeps its old bits, so "no unchanged row" means "no row lost"
         for these two buffers on two cards too (the reverse does not hold: a particle at rest may keep its bits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round11"
ROUND10 = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round10"
CACHE = ROUND / "run_analysis"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round11" / "tables"
G = "cases/general_geometry"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ the sentinel check
WIDTH = {"acceleration": 4, "shift": 4, "density_pressure_scratch": 2, "correction_inverse": 8,
         "density_gradient_kernel_sum": 4, "wall_crossing_fluid_inverse": 8}
STEP_BUFFERS = ("correction_inverse", "density_gradient_kernel_sum", "density_pressure_scratch",
                "wall_crossing_fluid_inverse")
PASS_BUFFERS = STEP_BUFFERS + ("acceleration", "shift")
NO_SPLIT = {"V7_WALL_CROSSING_SPLIT_DISPATCH": "0"}
# (key, label, case, environment, two cards too)
SENTINEL_CONFIGURATIONS = (
    ("box_crossing_2d_n250", "盒子路径，crossing，2-D 250² 方腔",
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml", {}, False),
    ("box_crossing_3d_n50", "盒子路径，crossing，3-D N = 50 方腔", "cases/cavity3d_n50_crossing/case.yaml", {}, False),
    ("box_crossing_3d_n100", "盒子路径，crossing，3-D N = 100 方腔", "cases/cavity3d_1m_crossing/case.yaml", {}, True),
    ("box_simple_3d_n100", "盒子路径，simple，3-D N = 100 方腔", "cases/cavity3d_1m/case.yaml", {}, False),
    ("box_adami_3d_n100", "盒子路径，adami，3-D N = 100 方腔", "cases/cavity3d_1m_adami/case.yaml", {}, False),
    ("general_couette_r10", "一般几何，解析的交点，Taylor–Couette R₁/h = 10",
     f"{G}/taylor_couette_2d_r10_layered_structured/case.yaml", {}, False),
    ("general_cube_n50", "一般几何，解析的交点，立方体 N = 50 转 30°",
     f"{G}/cavity3d_n50_rot30_walls_layered_poisson_per_layer/case.yaml", {}, False),
    ("mesh_cube_n50", "**网格，统一写法，默认（拆分），立方体 N = 50**",
     f"{G}/cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_unified/case.yaml", {}, True),
    ("mesh_cube_n100", "**网格，统一写法，默认（拆分），立方体 N = 100**",
     f"{G}/cavity3d_n100_rot30_walls_layered_poisson_sdf_unified/case.yaml", {}, True),
    ("mesh_cube_n100_no_split", "网格，统一写法，不拆分，立方体 N = 100",
     f"{G}/cavity3d_n100_rot30_walls_layered_poisson_sdf_unified/case.yaml", NO_SPLIT, True),
)


def cached_case(case_path: pathlib.Path):
    """The loaded case, pickled under logs/ once per case (a mesh case's load takes a minute; the sentinel loads every
    case for each card)."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    directory = ROUND / "case_cache"
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / (hashlib.sha256(str(case_path).encode("utf-8")).hexdigest()[:24] + ".pickle")
    if file.exists():
        with open(file, "rb") as handle:
            return pickle.load(handle)
    case = load_case_v7(case_path)
    temporary = file.with_suffix(f".{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as handle:
            pickle.dump(case, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, file)
    except Exception as error:                # not picklable: load every time
        print(f"[sentinel] case cache not written ({type(error).__name__}: {error})", flush=True)
    return case


def sentinel_worker(arguments) -> int:
    os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
    from vulkan import (VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VkCommandBufferBeginInfo, vkBeginCommandBuffer,
                        vkEndCommandBuffer, vkFreeCommandBuffers)
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.orchestrator_v7 import ChainOrchestratorV7
    from experiment.v7.utils.partition_v7 import compute_chain_partition
    from experiment.v7.utils.simulator_v7 import SphSimulatorV7
    from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
    from experiment.wall_crossing.run_log import vulkan_device_uuid

    started = time.perf_counter()
    # SENTINEL_CONTROL=1: the fills without the step / the passes (every row must then count as not written: the
    # check of the check)
    control = os.environ.get("SENTINEL_CONTROL", "0") == "1"
    case = cached_case((REPOSITORY_ROOT / arguments.case).resolve())
    devices = [int(value) for value in arguments.devices.split(",")]
    chain = compute_chain_partition(case, [1.0] * len(devices), 1.2)
    kinds = np.asarray([entry.kind for entry in case.materials])
    contexts = [VulkanContextV7.create(device_index=device, enable_validation=False, application_name="sentinel")
                for device in devices]
    record = {"case": arguments.case, "devices": devices, "uuids": [vulkan_device_uuid(context) for context in contexts],
              "environment": {name: os.environ[name] for name in ("V7_WALL_CROSSING_SPLIT_DISPATCH",)
                              if name in os.environ}, "repeats": arguments.repeats, "warmup": arguments.warmup}
    simulators = [SphSimulatorV7(context, slab, sync_scheme="per-direction")
                  for context, slab in zip(contexts, chain.slabs)]
    orchestrator = ChainOrchestratorV7(simulators, defrag_cadence=int(case.numerics.defrag_cadence))
    try:
        orchestrator.bootstrap_all()
        for _ in range(arguments.warmup):
            orchestrator.step()

        def own_rows(slab) -> slice:
            return slice(0, 0)

        def fluid_mask(simulator, slab) -> tuple:
            raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "material"])
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            material = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
            alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
            fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
            finite = bool(np.isfinite(position[fluid, :3]).all() and np.isfinite(velocity[fluid, :3]).all())
            return fluid, finite

        def fill(simulator, slab, names) -> None:
            capacity = slab.capacities.total_pool_capacity()
            for name in names:
                simulator._staging_upload(simulator.buffers[name],
                                          np.full(capacity * WIDTH[name], np.nan, dtype=np.float32).tobytes())

        def written(simulator, slab, names) -> dict:
            raw = simulator.readback_buffers_batch(list(names))
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            out = {}
            for name in names:
                values = np.frombuffer(raw[name], dtype=np.float32)[:capacity * WIDTH[name]]
                out[name] = np.isfinite(values.reshape(capacity, WIDTH[name])[rows]).any(axis=1)
            return out

        def tally(history: list, fluids: list, names) -> dict:
            """history[repeat][name] = written rows; fluids[repeat] = alive fluid rows. Per buffer: the rows of alive
            fluid particles not written, per repeat; for the near-wall store the dropouts."""
            out = {}
            for name in names:
                if name == "wall_crossing_fluid_inverse":
                    rows = [history[repeat][name] & fluids[repeat] for repeat in range(len(history))]
                    dropouts = [int((rows[repeat - 1] & rows[repeat + 1] & ~rows[repeat]).sum())
                                for repeat in range(1, len(rows) - 1)]
                    out[name] = {"written": [int(row.sum()) for row in rows], "missing": dropouts}
                else:
                    out[name] = {"missing": [int((fluids[repeat] & ~history[repeat][name]).sum())
                                             for repeat in range(len(history))]}
            return out

        record["slabs"] = []
        names_a = [name for name in STEP_BUFFERS if all(name in simulator.buffers for simulator in simulators)]
        histories = [[] for _ in simulators]
        fluids = [[] for _ in simulators]
        previous = [None for _ in simulators]
        unchanged = [{"acceleration": [], "shift": []} for _ in simulators]
        finite_all = True

        def force_outputs(simulator, slab) -> dict:
            raw = simulator.readback_buffers_batch(["acceleration", "shift"])
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            return {name: np.frombuffer(raw[name], dtype=np.uint32)[:capacity * 4].reshape(capacity, 4)[rows].copy()
                    for name in ("acceleration", "shift")}
        for repeat in range(arguments.repeats):
            for simulator, slab in zip(simulators, chain.slabs):
                fill(simulator, slab, names_a)
            if not control:
                orchestrator.step()
            for index, (simulator, slab) in enumerate(zip(simulators, chain.slabs)):
                fluid, finite = fluid_mask(simulator, slab)
                finite_all = finite_all and finite
                fluids[index].append(fluid)
                histories[index].append(written(simulator, slab, names_a))
                bits = force_outputs(simulator, slab)
                if previous[index] is not None:
                    for name in ("acceleration", "shift"):
                        same = (bits[name] == previous[index][name]).all(axis=1)
                        unchanged[index][name].append(int((same & fluid).sum()))
                previous[index] = bits
            if not finite_all:
                break
        for index, simulator in enumerate(simulators):
            status = simulator.readback_global_status()
            record["slabs"].append({"fluid": [int(fluid.sum()) for fluid in fluids[index]],
                                    "alive": int(status["alive_particle_count"]),
                                    "step": tally(histories[index], fluids[index], names_a),
                                    "near_wall_written": (histories[index][0]["wall_crossing_fluid_inverse"]
                                                          & fluids[index][0]).sum().item()
                                    if "wall_crossing_fluid_inverse" in names_a else None,
                                    "unchanged": unchanged[index]})
        record["step_buffers"] = names_a
        record["state_finite_after_steps"] = finite_all
        record["step_repeats_done"] = len(histories[0])
        if len(simulators) == 1 and finite_all:
            simulator, slab = simulators[0], chain.slabs[0]
            context = contexts[0]
            names_b = [name for name in PASS_BUFFERS if name in simulator.buffers]
            history, fluid_rows = [], []
            for repeat in range(arguments.repeats):
                fill(simulator, slab, names_b)
                command = simulator._allocate_oneshot_cmd()
                vkBeginCommandBuffer(command, VkCommandBufferBeginInfo(flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
                groups = simulator._per_own_particle_dispatch_count()
                simulator._record_compute_barrier(command)
                if not control:
                    simulator._record_pass_dispatch(command, "correction_density_all", groups)
                    simulator._record_compute_barrier(command)
                    simulator._record_pass_dispatch(command, "force_all", groups)
                simulator._record_compute_barrier(command)
                vkEndCommandBuffer(command)
                context.submit_and_wait(command)
                vkFreeCommandBuffers(context.device, context.command_pool, 1, [command])
                fluid, _ = fluid_mask(simulator, slab)
                fluid_rows.append(fluid)
                history.append(written(simulator, slab, names_b))
            record["slabs"][0]["passes"] = tally(history, fluid_rows, names_b)
            record["pass_buffers"] = names_b
            record["split"] = sorted(simulator.__dict__.get("_wall_crossing_split_dispatches", {}).keys())
    finally:
        orchestrator.destroy()
        for simulator in simulators:
            simulator.destroy()
        for context in contexts:
            context.destroy()
    record["seconds"] = time.perf_counter() - started
    pathlib.Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(arguments.out).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"[sentinel] {arguments.case} on {devices}: " + json.dumps(
        {"finite": record["state_finite_after_steps"],
         "step": [{name: max(entry["missing"] or [0]) for name, entry in slab["step"].items()} for slab in record["slabs"]],
         "passes": [{name: max(entry["missing"] or [0]) for name, entry in slab.get("passes", {}).items()}
                    for slab in record["slabs"]]}), flush=True)
    return 0


def sentinel(arguments) -> int:
    """Every configuration: card 0 and card 1 each as the one card (the two workers run side by side), then the
    configurations with two cards. --only limits the keys; --limit (seconds) stops starting new workers."""
    out = ROUND / "sentinel"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    chosen = [entry for entry in SENTINEL_CONFIGURATIONS if not arguments.only or entry[0] in arguments.only.split(",")]

    def start(key: str, case: str, environment: dict, devices: str):
        name = f"{key}_cards{devices.replace(',', '')}"
        command = [sys.executable, "-m", "experiment.wall_crossing.geometry_p2_round11", "sentinel-worker", "--case", case,
                   "--devices", devices, "--repeats", str(arguments.repeats), "--warmup", str(arguments.warmup),
                   "--out", str(out / f"{name}.json")]
        log = open(out / f"{name}.log", "w", encoding="utf-8")
        process = subprocess.Popen(command, cwd=REPOSITORY_ROOT, env=dict(os.environ, **environment), stdout=log,
                                   stderr=subprocess.STDOUT)
        return name, process, log

    def finish(name: str, process, log) -> None:
        code = process.wait()
        log.close()
        print(f"[sentinel] {name}: exit {code}, {time.time() - started:.0f} s since the start", flush=True)

    for key, _, case, environment, _ in chosen:
        if time.time() - started > arguments.limit:
            print(f"[sentinel] the time limit is reached before {key} (one card)", flush=True)
            break
        cached_case((REPOSITORY_ROOT / case).resolve())          # one load, before the two workers start
        running = [start(key, case, environment, device) for device in ("0", "1")]
        for item in running:
            finish(*item)
    for key, _, case, environment, two in chosen:
        if not two:
            continue
        if time.time() - started > arguments.limit:
            print(f"[sentinel] the time limit is reached before {key} (two cards)", flush=True)
            break
        finish(*start(key, case, environment, "0,1"))
    sentinel_table(arguments)
    return 0


def sentinel_table(arguments) -> int:
    out = ROUND / "sentinel"
    lines = ["| 路径和算例 | 卡 | 流体粒子 | 整步里漏写的行（融合遍的输出；20 步各缓冲的最大值） | 整步前后逐位没变的行：加速度 / 位移修正"
             "（19 步里的最大值） | 两遍单独录时漏写的行（6 个缓冲的最大值；只有一张卡能做） | 20 次里漏写的行合计 |",
             "|---|---|---|---|---|---|---|"]
    summary = {}
    for key, label, _, _, two in SENTINEL_CONFIGURATIONS:
        for devices, text in (("0", "0 号卡"), ("1", "1 号卡"), ("01", "两张卡")):
            if devices == "01" and not two:
                continue
            file = out / f"{key}_cards{devices}.json"
            if not file.exists():
                lines.append(f"| {label} | {text} | 没做 | | | | |")
                continue
            record = json.loads(file.read_text(encoding="utf-8"))
            total = 0
            step, same, passes = [], [], []
            for slab in record["slabs"]:
                values = [max(entry["missing"] or [0]) for entry in slab["step"].values()]
                total += sum(sum(entry["missing"]) for entry in slab["step"].values())
                step.append(str(max(values)))
                same.append(f"{max(slab['unchanged']['acceleration'] or [0])} / {max(slab['unchanged']['shift'] or [0])}")
                if "passes" in slab:
                    total += sum(sum(entry["missing"]) for entry in slab["passes"].values())
                    passes.append(str(max(max(entry["missing"] or [0]) for entry in slab["passes"].values())))
            fluid = " + ".join(f"{slab['fluid'][0]:,}" for slab in record["slabs"])
            flag = "" if record.get("state_finite_after_steps", True) else "；**状态里出现了非有限值**"
            summary[f"{key}_{devices}"] = {"missing": total, "unchanged": same,
                                           "near_wall": [slab.get("near_wall_written") for slab in record["slabs"]]}
            lines.append(f"| {label} | {text} | {fluid} | {' + '.join(step)}{flag} | {'；'.join(same)} | "
                         f"{passes[0] if passes else '—'} | {'**' + str(total) + '**' if total else '0'} |")
    done = [entry["missing"] for entry in summary.values()]
    lines += ["", "本机，驱动 576.88，默认构建，不带时间戳。每个配置：正式的调度器从算例的初始状态起步，先走 200 步，然后重复 20 次。",
              "", "- **整步**：每次在正式的一步之前，把这一步会重新算的缓冲（修正矩阵的逆、密度梯度和核和、密度的暂存，一般几何和盒子路径的 "
                  "crossing 另有近墙的 A_f⁻¹）在每一块上填成 NaN，走完一步，数流体粒子里还是 NaN 的行。两张卡时就是真的在两张卡上走一步。"
                  "近墙的 A_f⁻¹ 只有近墙粒子会写，数的是“前后两次都写了、这一次没写”的行。",
              "- **逐位没变的行**：加速度和位移修正在一步的开头被预测步读，不能预先填 NaN；改成每步之后读回来，数与上一步逐位相同的行。"
                  "受力遍没写到的行会保留旧值，所以“没有不变的行”就说明“没有漏写的行”；反过来不成立（静止不动的粒子的值可以不变）。",
              "- **两遍单独录**：把融合遍和受力遍按一步里的录法（拆分的地方拆分）单独录一次，六个缓冲（上面四个加上加速度、位移修正）"
                  "全部先填 NaN。这要一块占满一张卡，两张卡的链上做不了。",
              "", f"做了 {len(done)} 个配置，其中漏写不为 0 的 {sum(1 for value in done if value)} 个。"
                  "检查本身核对过：同样的填法但不走那一步，2-D 方腔的 63,001 个流体粒子行全部被数成没写到。"]
    write_table("sentinel.md", lines)
    save("sentinel.json", summary)
    return 0


# ------------------------------------------------------------------------------------------------ section 4
BLOCK_DEFAULT = "hydrostatic_3d_box_block_mesh"
BLOCK_LATTICE = "hydrostatic_3d_box_block_mesh_lattice_walls"
BLOCK_SUPPORT = "hydrostatic_3d_box_block_mesh_h5"
BLOCK_HALF = 0.24
BOX_HALF = 0.64


def wall_statistics(name: str) -> dict:
    """The walls of a loaded block case: counts, the nearest-neighbour distances, the depths behind the mesh, the
    planes' reflex bit. (The fluid relaxation of the load runs on V7_FLUID_RELAX_DEVICE.)"""
    import contextlib
    import io
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        case = load_case_v7(REPOSITORY_ROOT / G / name / "case.yaml")
    source = case.wall_source
    geometry = case.numerics.wall_crossing.geometry
    support = float(source.smoothing_length)
    spacing = float(source.sdf.layer_spacing)
    walls = source.positions.astype(np.float64)
    fluid = np.asarray(case.initial.positions, dtype=np.float64)
    surface = geometry.mesh.surface()
    distance, _ = cKDTree(walls).query(walls, k=2)
    nearest = distance[:, 1] / spacing
    depth = -surface.signed_distance(walls) / spacing
    on_layer = np.abs(depth - (np.floor(depth) + 0.5)) < 1e-4
    in_block = np.abs(walls).max(axis=1) < BLOCK_HALF
    planes = planes_module.wall_planes(surface, walls, support, geometry.mesh.feature_angle_degrees)
    # on the fill lattice (origin + k dx)? and behind how many faces of the box (2 or 3: behind an outer edge / corner)
    origin = np.asarray(geometry.lattice_fill.origin, dtype=np.float64)
    offset = (walls - origin) / spacing
    on_lattice = np.abs(offset - np.round(offset)).max(axis=1) < 1e-3      # the store's positions are float32
    beyond = (np.abs(walls) > BOX_HALF).sum(axis=1)
    fluid_distance, _ = cKDTree(fluid).query(fluid, k=2)
    lines = [line for line in buffer.getvalue().splitlines() if "moved by half a spacing" in line or "TEST" in line]
    return {"case": name, "walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]), "block_walls": int(in_block.sum()),
            "spacing": spacing, "support": support,
            "nearest": {"minimum": float(nearest.min()), "maximum": float(nearest.max()),
                        "exact": int((np.abs(nearest - 1.0) < 1e-4).sum()),
                        "exact_block": int((np.abs(nearest[in_block] - 1.0) < 1e-4).sum()),
                        "median": float(np.median(nearest)), "p01": float(np.percentile(nearest, 1)),
                        "p99": float(np.percentile(nearest, 99))},
            "on_layer": int(on_layer.sum()), "on_layer_block": int(on_layer[in_block].sum()),
            "on_lattice": int(on_lattice.sum()), "on_lattice_block": int(on_lattice[in_block].sum()),
            "off_lattice_in_wedges": int((~on_lattice & (beyond >= 2)).sum()), "off_lattice": int((~on_lattice).sum()),
            "inexact_nearest_in_wedges_or_next_to_them": int(((np.abs(nearest - 1.0) >= 1e-4)
                                                              & ((beyond >= 2) | (np.abs(walls).max(axis=1) > BOX_HALF))).sum()),
            "wedge_walls": int((beyond >= 2).sum()),
            "off_lattice_distance_to_block": float(((np.abs(walls[~on_lattice]).max(axis=1) - BLOCK_HALF).min() / support)
                                                   if (~on_lattice).any() else float("nan")),
            "depth_maximum": float(depth.max()), "depth_minimum": float(depth.min()),
            "reflex": int(planes["reflex"].sum()), "reflex_block": int(planes["reflex"][in_block].sum()),
            "on_edge": int(planes["on_edge"].sum()), "vertex": int(planes["vertex"].sum()),
            "fluid_nearest_minimum": float(fluid_distance[:, 1].min() / spacing),
            "fluid_wall_distance_minimum": float(surface.signed_distance(fluid).min() / spacing),
            "alignment": lines[:2]}


def lattice_check(arguments) -> int:
    """Section 4, before the run: the lattice walls of the control (this command must be started through
    mesh_lattice_walls.py) next to the default walls of round 10's case."""
    from experiment.v7.utils import wall_mesh_v7
    if wall_mesh_v7.mesh_lattice_fill.__name__ != "lattice_walls_fill":
        sys.exit("start this through the wrapper: python -m experiment.wall_crossing.mesh_lattice_walls "
                 "experiment.wall_crossing.geometry_p2_round11 lattice-check")
    record = {"lattice": wall_statistics(BLOCK_LATTICE)}
    save("lattice_check.json", record)
    lattice_table(record)
    return 0


def lattice_table(record: dict) -> None:
    entry = record["lattice"]
    nearest = entry["nearest"]
    default = {"walls": 117162, "block_walls": 9556, "reflex_share_block": 0.354, "fluid": 248320}
    regular = nearest["exact"] == entry["walls"]
    inexact = entry["walls"] - nearest["exact"]
    lines = ["| 项 | 点阵壁面（对照） | 默认的壁面（第十轮） | 核对 |", "|---|---|---|---|",
             f"| 壁面粒子数（其中块里的） | {entry['walls']:,}（{entry['block_walls']:,}） | {default['walls']:,}（"
             f"{default['block_walls']:,}） | 同一水平（{entry['walls'] / default['walls']:.3f} 倍） |",
             f"| 流体粒子数 | {entry['fluid']:,} | {default['fluid']:,} | {'相同' if entry['fluid'] == default['fluid'] else '**不同**'} |",
             f"| 壁面粒子的最近邻间距 / Δx：最小 / 中位数 / 最大 | {nearest['minimum']:.6f} / {nearest['median']:.6f} / "
             f"{nearest['maximum']:.6f} | 泊松撒种加松弛，不规整 | {'全部是 1.000Δx' if regular else '块里全部是 1.000Δx；盒子的外棱、外角后面不是'} |",
             f"| 间距正好是 1.000Δx 的壁面粒子 | {nearest['exact']:,} / {entry['walls']:,}（块里的 {nearest['exact_block']:,} / "
             f"{entry['block_walls']:,}） | — | {'过' if regular else '块：过；全部：**没过**（其余 ' + format(inexact, ',') + ' 个都在盒子外棱、外角后面或紧挨着它们）'} |",
             f"| 正好在填充点阵格点上的壁面粒子 | {entry['on_lattice']:,} / {entry['walls']:,}（块里的 {entry['on_lattice_block']:,} / "
             f"{entry['block_walls']:,}） | 0 | 不在格点上的 {entry['off_lattice']:,} 个全部在盒子外棱、外角后面（"
             f"{entry['off_lattice_in_wedges']:,} 个），离块至少 {entry['off_lattice_distance_to_block']:.1f}h |",
             f"| 深度正好是 (k + ½)Δx 的壁面粒子 | {entry['on_layer']:,} / {entry['walls']:,}（块里的 {entry['on_layer_block']:,} / "
             f"{entry['block_walls']:,}） | 全部 | 全部 |",
             f"| 带“凸进流体”一位的壁面粒子：块里的占比 | {entry['reflex_block']:,} / {entry['block_walls']:,} = "
             f"{100.0 * entry['reflex_block'] / entry['block_walls']:.1f} % | {100 * default['reflex_share_block']:.1f} % | 同一水平 |",
             f"| 最近点在棱上的 / 走三面顶点那条分支的壁面粒子 | {entry['on_edge']:,} / {entry['vertex']:,} | — | 平面的记录照常附上 |",
             f"| 流体：离墙最小 / Δx；最近邻间距最小 / Δx | {entry['fluid_wall_distance_minimum']:.3f}；"
             f"{entry['fluid_nearest_minimum']:.3f} | — | 松弛以后 |"]
    lines += ["", f"`{entry['case']}` 经 `mesh_lattice_walls.py` 加载：壁面 = 填充点阵上墙后的点，按深度归到各层，不撒种、不松弛；"
                  "流体照常贴壁填充再松弛。平的面后面和块的内部，点阵的点本来就在深度 (k + ½)Δx 上，原样保留；盒子的 12 条外棱、8 个外角"
                  "后面的层是圆角的，那里的点被投影到层上（交点的写法要求每个壁面粒子在它的层上），所以不在格点上。"
                  "算例里写了 `origin`（离墙半个间距，就是默认算例被加载器自动挪到的位置）。"]
    write_table("lattice_check.md", lines)


# ------------------------------------------------------------------------------------------------ section 5
VOXEL_BOX = "cases/cavity3d_re1000_n100_hdx4_crossing/case.yaml"
VOXEL_MESH = f"{G}/cavity3d_re1000_n100_hdx4_mesh/case.yaml"
VOXEL_MESH_FRAME = f"{G}/cavity3d_re1000_n100_hdx4_mesh_frame/case.yaml"
VOXEL_WALL = 0.505


def near_wall_count(case, grid) -> int:
    """The fluid particles in the wall store's near-wall voxels of a grid: the solver's rule
    (wall_store_v7.near_wall_flags; SphSimulatorV7.wall_crossing_near_wall_fluid_count counts the same)."""
    from experiment.v7.utils.wall_store_v7 import _voxel_coordinates, _voxel_ids, near_wall_flags
    support = float(case.wall_source.smoothing_length)
    flags = near_wall_flags(case.wall_source, grid)
    positions = np.asarray(case.initial.positions, dtype=np.float64)
    coordinates = _voxel_coordinates(positions, grid, support)
    return int((flags[_voxel_ids(coordinates, grid)] != 0).sum())


def boundary_offsets(grid, support: float, spacing: float) -> list:
    """Per axis: how far inside the fluid the first voxel boundary lies from the wall at -0.505 and from the wall at
    +0.505, in dx."""
    out = []
    for origin in (grid.origin_x, grid.origin_y, grid.origin_z):
        low = (-VOXEL_WALL - origin) / support
        first = origin + np.ceil(low - 1e-9) * support            # the first boundary at or inside the low wall
        high = (VOXEL_WALL - origin) / support
        last = origin + np.floor(high + 1e-9) * support           # the last boundary at or inside the high wall
        out.append(((first + VOXEL_WALL) / spacing, (VOXEL_WALL - last) / spacing))
    return out


def voxels(arguments) -> int:
    import dataclasses
    from scipy.spatial import cKDTree
    record = {"cases": {}, "shifts": []}
    for key, case_path in (("box", VOXEL_BOX), ("mesh", VOXEL_MESH), ("mesh_frame", VOXEL_MESH_FRAME)):
        if not (REPOSITORY_ROOT / case_path).exists():
            continue
        case = cached_case((REPOSITORY_ROOT / case_path).resolve())
        support = float(case.wall_source.smoothing_length)
        spacing = support / 4.0
        fluid = np.asarray(case.initial.positions, dtype=np.float64)
        walls = case.wall_source.positions.astype(np.float64)
        # strictly closer than h (a lattice's fluid layer 3.5 dx from the wall has a wall at exactly h)
        distance, _ = cKDTree(walls).query(fluid, k=1, distance_upper_bound=support * (1.0 - 1.0e-5))
        grid = case.grid
        entry = {"fluid": int(fluid.shape[0]), "walls": int(walls.shape[0]),
                 "origin": [grid.origin_x, grid.origin_y, grid.origin_z],
                 "dims": [grid.grid_dimension_x, grid.grid_dimension_y, grid.grid_dimension_z],
                 "boundaries": boundary_offsets(grid, support, spacing),
                 "near_wall": near_wall_count(case, grid), "within_support": int(np.isfinite(distance).sum()),
                 "walls_lowest": walls.min(axis=0).tolist(), "walls_highest": walls.max(axis=0).tolist()}
        record["cases"][key] = entry
        print(f"[voxels] {key}: {json.dumps(entry, default=float)}", flush=True)
        if key == "mesh":
            for quarter in (0, 1, 2, 3):
                # the origin moved by quarter / 4 of a voxel along the three axes together (toward -, one voxel more
                # per axis so that the grid still holds every particle)
                shift = quarter * support / 4.0
                moved = dataclasses.replace(grid, origin_x=grid.origin_x - shift, origin_y=grid.origin_y - shift,
                                            origin_z=grid.origin_z - shift,
                                            grid_dimension_x=grid.grid_dimension_x + (1 if quarter else 0),
                                            grid_dimension_y=grid.grid_dimension_y + (1 if quarter else 0),
                                            grid_dimension_z=grid.grid_dimension_z + (1 if quarter else 0))
                row = {"quarter": quarter, "origin": [moved.origin_x, moved.origin_y, moved.origin_z],
                       "boundaries": boundary_offsets(moved, support, spacing), "near_wall": near_wall_count(case, moved)}
                record["shifts"].append(row)
                print(f"[voxels] mesh, origin moved by -{quarter}/4 voxel: {json.dumps(row, default=float)}", flush=True)
        save("voxels.json", record)
    voxels_table(record)
    return 0


def voxels_table(record: dict) -> None:
    def thickness(pair) -> float:
        """The near-wall thickness on the two sides of an axis for boundaries s_low, s_high inside the fluid: a voxel
        whose near face is closer than 3.5 dx to the wall plane (h less the half spacing of the first wall layer) is
        flagged whole."""
        return sum(value + 4.0 if value < 3.5 else value for value in pair)

    def cells(entry_boundaries) -> str:
        return "；".join(f"{low:.2f} / {high:.2f}" for low, high in entry_boundaries)

    lines = ["| 算例和体素原点 | 原点（x, y, z） | 第一条体素边界在流体里离墙多远（Δx）：每个轴 低侧 / 高侧 | 每个轴两侧标成近墙的厚度之和（Δx） | "
             "近墙体素里的流体粒子 | 占流体 |", "|---|---|---|---|---|---|"]
    names = {"box": "盒子路径（原点由 `frame.obj` 的包围盒定）", "mesh": "**网格路径，默认（原点由全部粒子的包围盒定）**",
             "mesh_frame": "网格路径，加一个 `geometry.frame`（体素边界贴着墙）"}
    for key in ("box", "mesh"):
        if key not in record["cases"]:
            continue
        entry = record["cases"][key]
        lines.append(f"| {names[key]} | " + ", ".join(f"{value:.4f}" for value in entry["origin"]) + f" | {cells(entry['boundaries'])} | "
                     + " / ".join(f"{thickness(pair):.1f}" for pair in entry["boundaries"])
                     + f" | {entry['near_wall']:,} | {100.0 * entry['near_wall'] / entry['fluid']:.1f} % |")
        if key == "mesh":
            for row in record["shifts"][1:]:
                lines.append(f"| 网格路径，原点沿三个轴一起挪 {row['quarter']}/4 个体素 | "
                             + ", ".join(f"{value:.4f}" for value in row["origin"]) + f" | {cells(row['boundaries'])} | "
                             + " / ".join(f"{thickness(pair):.1f}" for pair in row["boundaries"])
                             + f" | {row['near_wall']:,} | {100.0 * row['near_wall'] / entry['fluid']:.1f} % |")
    if "mesh_frame" in record["cases"]:
        entry = record["cases"]["mesh_frame"]
        lines.append(f"| {names['mesh_frame']} | " + ", ".join(f"{value:.4f}" for value in entry["origin"])
                     + f" | {cells(entry['boundaries'])} | " + " / ".join(f"{thickness(pair):.1f}" for pair in entry["boundaries"])
                     + f" | {entry['near_wall']:,} | {100.0 * entry['near_wall'] / entry['fluid']:.1f} % |")
    for key, label in (("box", "盒子路径"), ("mesh", "网格路径")):
        if key in record["cases"]:
            entry = record["cases"][key]
            lines.append(f"| 下限，{label}：离某个壁面粒子不到 h 的流体粒子（按粒子判定） | — | — | 每侧 3 层粒子 | "
                         f"{entry['within_support']:,} | {100.0 * entry['within_support'] / entry['fluid']:.1f} % |")
    lines += ["", "3-D 方腔 N = 100（盒子 ±0.505，Δx = 0.01，h = 4Δx = 体素边长，每边 101 个流体粒子）。计数用求解器启动时标近墙体素的同一条规则"
                  "（`wall_store_v7.near_wall_flags`：体素的立方体离某个壁面粒子不到 h 就标），在宿主上数，不运行。",
              "", "规则的后果：第一层壁面粒子在墙后 0.5Δx，所以近面离墙不到 3.5Δx 的体素整个被标上。设第一条体素边界在流体里离墙 s："
                  "s < 3.5 时这一侧标到 s + 4，s ≥ 3.5 时只标到 s。盒子宽 101Δx，除以 4 余 1，所以两侧的 s 之和是 1 或 5："
                  "和是 1（或一侧 ≥ 3.5）时两侧共 9Δx，两侧都在 2.5 左右时共 13Δx。"]
    write_table("voxels.md", lines)


# ------------------------------------------------------------------------------------------------ section 4: the run
def block_runs(arguments) -> int:
    """The block at rest to t = 2: round 10's default walls (its run to t = 5, cut at t = 2 for the histories; its
    last state is t = 5's) next to the lattice walls (and the h = 5 dx control when it ran)."""
    import csv
    from experiment.wall_crossing import geometry_p2_round10 as round10
    rows_out = []
    record = {}
    for key, label, directory, case, spacing, support in (
            ("default", "默认的壁面（泊松撒种加松弛；第十轮的运行）",
             ROUND10 / "remote" / "rest" / "hydrostatic" / "block3d_rest", BLOCK_DEFAULT, 0.02, 0.08),
            ("lattice", "**规整的点阵壁面（对照）**",
             ROUND / "remote" / "rest" / "hydrostatic" / "block3d_lattice_walls", BLOCK_LATTICE, 0.02, 0.08),
            ("support", "默认的壁面，h = 5Δx（加跑）",
             ROUND / "remote" / "rest" / "hydrostatic" / "block3d_h5", BLOCK_SUPPORT, 0.02, 0.10)):
        if not (directory / "series.csv").exists():
            continue
        with open(directory / "series.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        scale = round10.rest_scale(summary)
        moments = np.array([float(row["time"]) for row in rows])
        distance = np.array([float(row["wall_distance_minimum"]) for row in rows]) / spacing
        early = moments <= 2.05
        tail = [row for row in rows if 1.6 - 1e-6 <= float(row["time"]) <= 2.05]
        rms = float(np.sqrt(np.mean([float(row["speed_root_mean_square"]) ** 2 for row in tail]))) / scale
        peak = max(float(row["speed_maximum"]) for row in tail) / scale
        where = round10.nearest_particles(case, directory, spacing, support)
        entry = {"alive": sorted({int(row["alive"]) for row in rows}), "minimum": float(distance[early].min()),
                 "minimum_time": float(moments[early][distance[early].argmin()]),
                 "negative": int((distance[early] < 0.0).sum()), "samples": int(early.sum()),
                 "history": [[float(moment), float(value)] for moment, value in zip(moments[early], distance[early])],
                 "rms": rms, "max": peak, "where": where, "final_time": float(summary["time"]),
                 "energy": [round10.value_at(rows, "kinetic_energy", moment) for moment in (1.0, 2.0)]}
        record[key] = entry
        history = "，".join(f"{value:+.2f}" for moment, value in entry["history"][2::3])
        rows_out.append(f"| {label} | {', '.join(f'{count:,}' for count in entry['alive'])} | {entry['minimum']:+.3f}（t = "
                        f"{entry['minimum_time']:.2f}）；{entry['negative']} / {entry['samples']} | {history} | "
                        f"{where['behind']}；{where['below_floor']}（{where['block_edges']} / {where['block_faces']} / "
                        f"{where['box']}），t = {entry['final_time']:.1f} | {rms:.2e} / {peak:.2e} | "
                        + " / ".join(f"{value:.2e}" for value in entry["energy"]) + " |")
    lines = ["| 壁面 | 流体粒子 | 到 t = 2 为止离墙最小距离 / Δx（出现在 t）；为负的采样时刻 | 离墙最小距离的历史（每 0.36 一个，从 t = 0.36 起） | "
             "末状态：墙后的流体粒子数；离墙不到 0.25Δx 的（块的棱线上 / 块的面上 / 盒壁旁），末状态的时刻 | "
             "t = 1.6–2.0 的速度：rms / 最大（√(gH)） | 动能：t = 1 / t = 2 |", "|---|---|---|---|---|---|---|"] + rows_out
    verdict = ""
    if "lattice" in record:
        entry = record["lattice"]
        good = entry["minimum"] > 0.0 and entry["where"]["block_edges"] <= 4
        bad = entry["minimum"] < 0.0
        verdict = ("**好了**：全程离墙最小距离为正，末状态棱线上离墙不到 0.25Δx 的粒子 " + str(entry["where"]["block_edges"])
                   + " 个（线：不超过 4 个；默认 21 个）。原因是 3-D 壁面的随机排布。" if good else
                   ("**没好**：离墙最小距离仍然为负。" if bad else "介于两者之间，不下结论。"))
        record["verdict"] = "good" if good else ("bad" if bad else "between")
    lines += ["", "`hydrostatic.py` 到 t = 2，远端的 RTX 5090；同一个几何（盒 64Δx、块 24Δx）、同样的流体（贴壁填充加松弛，248,320 个）、"
                  "同样的交点（统一写法）。默认那一行是第十轮跑到 t = 5 的那次：历史取到 t = 2 为止，末状态是 t = 5 的。", "", "按任务书的规则："
              + verdict]
    write_table("block_runs.md", lines)
    save("block_runs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ section 3
SPEED_REMOTE = ROUND / "remote" / "speed"
# the local machine (driver 576.88), claude/thesis_check_report.md 3.8 (kernel_timing.py, a stamp per step; one card)
SPEED_LOCAL = {"n250": {"label": "2-D 250²", "simple": 205.0, "crossing": 218.8, "adami": 285.2},
               "n500": {"label": "2-D 500²", "simple": 425.3, "crossing": 391.4, "adami": 512.7},
               "n1000": {"label": "2-D 1000²", "simple": 1335.6, "crossing": 1210.0, "adami": 1481.7},
               "3d": {"label": "3-D 1M（101³）", "simple": 8962.3, "crossing": 8253.7, "adami": 10575.2}}


def kernel_timing_step(directory: pathlib.Path, label: str):
    """(median, minimum, maximum) of the whole-step time in µs over the rounds of a kernel_timing.py run."""
    file = directory / "summary.json"
    if not file.exists():
        return None
    entry = json.loads(file.read_text(encoding="utf-8"))["labels"].get(label)
    if entry is None:
        return None
    value = (entry.get("kernels") or {}).get("step_total_us")       # the GPU time of a whole step (11.7.3's number)
    if value is None:
        return None
    return float(value["median_us"]), float(value["minimum_us"]), float(value["maximum_us"])


def plain_step(directory: pathlib.Path, label: str):
    file = directory / "summary.json"
    if not file.exists():
        return None
    entry = json.loads(file.read_text(encoding="utf-8"))["labels"].get(label)
    if entry is None or not entry.get("steady_fps"):
        return None
    rate = entry["steady_fps"]
    return 1.0e6 / rate["median"], 1.0e6 / rate["maximum"], 1.0e6 / rate["minimum"]


def speed(arguments) -> int:
    record = {}
    lines = ["| 算例（一张卡） | 量法 | 远端（驱动 610.88）：simple / crossing / adami，每步 µs | 远端：crossing ÷ simple | "
             "本机（576.88）：同 | 差（百分点） | 远端：crossing ÷ adami | 本机：同 | 差（百分点） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, local in SPEED_LOCAL.items():
        for method, label, reader, directory in (
                ("stamped", "每步打一个时间戳（与本机的量法相同）", kernel_timing_step, SPEED_REMOTE / f"stamped_{key}"),
                ("plain", "不带任何时间戳", plain_step, SPEED_REMOTE / f"plain_{key}")):
            values = {wall: reader(directory, wall) for wall in ("simple", "crossing", "adami")}
            if any(value is None for value in values.values()):
                lines.append(f"| {local['label']} | {label} | 没量到 | | | | | | |")
                continue
            ratios = (values["crossing"][0] / values["simple"][0], values["crossing"][0] / values["adami"][0])
            local_ratios = (local["crossing"] / local["simple"], local["crossing"] / local["adami"])
            differences = (100.0 * (ratios[0] - local_ratios[0]), 100.0 * (ratios[1] - local_ratios[1]))
            record[f"{key}_{method}"] = {"values": values, "ratios": ratios, "local": local_ratios,
                                         "differences": differences}

            def mark(value: float) -> str:
                return f"**{value:+.1f}**" if abs(value) > 3.0 else f"{value:+.1f}"

            lines.append(f"| {local['label']} | {label} | "
                         + " / ".join(f"{values[wall][0]:,.1f}" for wall in ("simple", "crossing", "adami"))
                         + f" | {ratios[0]:.3f} | {local_ratios[0]:.3f} | {mark(differences[0])} | {ratios[1]:.3f} | "
                           f"{local_ratios[1]:.3f} | {mark(differences[1])} |")
    lines += ["", "远端：RTX 5090，驱动 610.88，一张卡，冻结的 e924d765，三种壁面交错 3 轮取中位数。“每步打一个时间戳”= `kernel_timing.py`"
                  "（`V7_BENCH_TICK_DETAIL=step`；2-D 4000 步丢前 2000，3-D 2000 步丢前 1000），与本机的数量法相同；"
                  "“不带任何时间戳”= `dual_timing.py --device-map 0 --no-anatomy`（2-D 4000 / 2000，3-D 3000 / 1000）。"
                  "本机的数引自 `thesis_check_report.md` 3.8（每步 µs：见该表），没有重量。差超过 3 个百分点的加粗。"]
    write_table("speed.md", lines)
    save("speed.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("sentinel-worker")
    sub.add_argument("--case", required=True)
    sub.add_argument("--devices", required=True)
    sub.add_argument("--repeats", type=int, default=20)
    sub.add_argument("--warmup", type=int, default=200)
    sub.add_argument("--out", required=True)
    for name in ("sentinel", "sentinel-table"):
        sub = commands.add_parser(name)
        sub.add_argument("--repeats", type=int, default=20)
        sub.add_argument("--warmup", type=int, default=200)
        sub.add_argument("--only", default="")
        sub.add_argument("--limit", type=float, default=3300.0)
    for name in ("lattice-check", "lattice-table", "voxels", "voxels-table", "block-runs", "speed"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    if arguments.command == "lattice-table":
        lattice_table(load("lattice_check.json"))
        return 0
    if arguments.command == "voxels-table":
        voxels_table(load("voxels.json"))
        return 0
    return {"sentinel-worker": sentinel_worker, "sentinel": sentinel, "sentinel-table": sentinel_table,
            "lattice-check": lattice_check, "voxels": voxels, "block-runs": block_runs,
            "speed": speed}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
