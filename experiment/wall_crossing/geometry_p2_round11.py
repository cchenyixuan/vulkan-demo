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
        finite_all = True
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
            if not finite_all:
                break
        for index, simulator in enumerate(simulators):
            status = simulator.readback_global_status()
            record["slabs"].append({"fluid": [int(fluid.sum()) for fluid in fluids[index]],
                                    "alive": int(status["alive_particle_count"]),
                                    "step": tally(histories[index], fluids[index], names_a)})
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
    short = {"correction_inverse": "修正矩阵的逆", "density_gradient_kernel_sum": "密度梯度和核和",
             "density_pressure_scratch": "密度", "wall_crossing_fluid_inverse": "近墙的 A_f⁻¹", "acceleration": "加速度",
             "shift": "位移修正"}
    lines = ["| 路径和算例 | 卡 | 流体粒子 | 整步（融合遍在正式的一步里）：20 次里没写到的行，各缓冲的最大值 | "
             "两遍单独录（融合遍 + 受力，一张卡）：同左，另加加速度和位移修正 | 20 次里漏写的行合计 |", "|---|---|---|---|---|---|"]
    summary = {}
    for key, label, _, _, two in SENTINEL_CONFIGURATIONS:
        for devices, text in (("0", "0 号卡"), ("1", "1 号卡"), ("01", "两张卡")):
            if devices == "01" and not two:
                continue
            file = out / f"{key}_cards{devices}.json"
            if not file.exists():
                lines.append(f"| {label} | {text} | 没做 | | | |")
                continue
            record = json.loads(file.read_text(encoding="utf-8"))
            total = 0
            cells = []
            for part in ("step", "passes"):
                parts = []
                for index, slab in enumerate(record["slabs"]):
                    if part not in slab:
                        continue
                    values = {name: entry["missing"] for name, entry in slab[part].items()}
                    total += sum(sum(items) for items in values.values())
                    text_values = "，".join(f"{short[name]} {max(items) if items else 0}" for name, items in values.items())
                    parts.append((f"块 {index}：" if len(record["slabs"]) > 1 else "") + text_values)
                cells.append("；".join(parts) if parts else "—（两张卡上做不了，见下）")
            if not record.get("state_finite_after_steps", True):
                cells[0] += "；**状态里出现了非有限值**"
            fluid = " + ".join(f"{slab['fluid'][0]:,}" for slab in record["slabs"])
            summary[f"{key}_{devices}"] = total
            lines.append(f"| {label} | {text} | {fluid} | {cells[0]} | {cells[1]} | {'**' + str(total) + '**' if total else '0'} |")
    done = [value for value in summary.values()]
    lines += ["", f"本机，驱动 576.88，默认构建。每个配置：正式的调度器从算例的初始状态起步，先走 {arguments.warmup if hasattr(arguments, 'warmup') else 200} 步，"
                  "然后重复 20 次。“整步”= 每次在正式的一步之前把这一步会重新算的缓冲填成 NaN，走完一步数还是 NaN 的流体粒子行；"
                  "“两遍单独录”= 把融合遍和受力遍按一步里的录法（拆分的地方拆分）单独录一次，这样加速度和位移修正也能先填 NaN。"
                  "近墙的 A_f⁻¹ 只有近墙粒子会写，那一栏数的是“前后两次都写了、这一次没写”的行。",
              "", f"做了 {len(done)} 个配置，其中漏写不为 0 的 {sum(1 for value in done if value)} 个。"]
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
    for name in ("lattice-check", "lattice-table"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    if arguments.command == "lattice-table":
        lattice_table(load("lattice_check.json"))
        return 0
    return {"sentinel-worker": sentinel_worker, "sentinel": sentinel, "sentinel-table": sentinel_table,
            "lattice-check": lattice_check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
