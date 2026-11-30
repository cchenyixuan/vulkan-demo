"""
geometry_p2_round10.py - general geometry phase 2, round 10 (claude/general_geometry_phase2_report.md 第十轮): the
close of phase 2. Three small repairs on the generation side, four added checks, one long run. Tables in
claude/general_geometry_phase2/round10/tables/.

    python -m experiment.wall_crossing.geometry_p2_round10 vertex      2.1 on the host: the face of a three-face vertex
    python -m experiment.wall_crossing.geometry_p2_round10 gap         2.2: the gap g of the listed cases (fill only)
    python -m experiment.wall_crossing.geometry_p2_round10 block       3.1 on the host: the 3-D block's own pairs
    python -m experiment.wall_crossing.geometry_p2_round10 runs        the tables of the runs (2.2, 3.1, 3.2, 3.3)
    python -m experiment.wall_crossing.geometry_p2_round10 benchmark   3.4: the mesh cavity against the box path's

vertex, block: the fluid relaxation of the loaded case runs on V7_FLUID_RELAX_DEVICE.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import geometry_p2_round6 as round6                                      # noqa: E402
from experiment.wall_crossing import geometry_p2_round7 as round7                                      # noqa: E402
from experiment.wall_crossing import geometry_p2_round8 as round8                                      # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round10"
ROUND9 = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round9"
ROUND8 = round8.ROUND
CACHE = ROUND / "run_analysis"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round10" / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
cell = round8.cell


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ 2.1
VERTEX_CASE = "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_level3"
VERTEX_MEDIAN_LINE = 0.01        # the vertex pairs' median error
VERTEX_SHARE_BEFORE = 0.00020    # the share of all pairs off by > 10 % before the change (round 9: 0.020 %)
MIRROR_LINE = 1.0e-3             # dx


def vertex(arguments) -> int:
    """2.1 on the host (the turned N = 50 cube, the pairs of round 9's comparison made again: every fluid particle
    within h of a wall up to --fluid of them, sigma_i exact): plane 2 of a wall nearest to a vertex of three faces =
    the nearest of the three (round 9) against the deepest (the default now)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    started = time.perf_counter()
    case = round6.load_case(VERTEX_CASE)
    source = case.wall_source
    geometry = case.numerics.wall_crossing.geometry
    dimension = int(case.physics.dimension)
    support = float(source.smoothing_length)
    spacing = float(source.sdf.layer_spacing)
    floor = float(case.numerics.wall_crossing.distance_floor(spacing / 2.0))
    fluid = np.asarray(case.initial.positions, dtype=np.float64)
    walls = source.positions.astype(np.float64)
    tree = cKDTree(walls)
    near = np.flatnonzero(tree.query(fluid, k=1)[0] < support)
    rng = np.random.default_rng(round6.SEED)
    if near.size > arguments.fluid:
        near = np.sort(rng.choice(near, arguments.fluid, replace=False))
    neighbours = tree.query_ball_point(fluid[near], support * (1.0 - 1e-9))
    counts = np.array([len(items) for items in neighbours])
    first_local = np.repeat(np.arange(near.size), counts)
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
    fluid_positions = fluid[near].astype(np.float32).astype(np.float64)
    wall_positions = walls[second].astype(np.float32).astype(np.float64)
    pair_fluid = fluid_positions[first_local]
    segment = wall_positions - pair_fluid
    exact = round6.exact_crossing(geometry, pair_fluid, wall_positions)
    exact_coefficient = np.minimum(1.0 / np.maximum(exact, 1.0e-12), 1.0 + support / floor)
    everything = np.concatenate([walls, fluid])
    scale = length_scale(geometry, everything.min(axis=0), everything.max(axis=0))
    surface = geometry.mesh.surface()
    angle = geometry.mesh.feature_angle_degrees
    exact_sigma, _ = round7.analytic_sigma_gradient(geometry, fluid_positions, 2.0 * support, scale)
    fallback = np.asarray(source.fallback, dtype=bool)
    record = {"case": VERTEX_CASE, "pairs": int(second.size), "fluid": int(near.size), "walls": int(walls.shape[0])}
    for key in ("nearest", "deepest", "default"):
        raw = (planes_module.wall_planes(surface, walls, support, angle) if key == "default" else
               planes_module.wall_planes(surface, walls, support, angle, vertex_face=key))
        words, bits = planes_module.pack_planes(raw, support)
        decoded = planes_module.unpack_planes(words, bits, support, dimension)
        outcome = planes_module.pair_crossing({name: value[second] for name, value in decoded.items()}, segment,
                                              exact_sigma[first_local])
        coefficient = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
        signed = (coefficient - exact_coefficient) / exact_coefficient
        group = raw["vertex"][second]
        rebuilt = planes_module.mirror_from_planes(decoded, fallback)
        own = np.where(fallback[:, None], 1.0, 2.0) * (walls - raw["nearest"])
        to_own = np.linalg.norm(rebuilt - own, axis=1) / spacing
        record[key] = {"vertex_walls": int(raw["vertex"].sum()), "vertex_pairs": int(group.sum()),
                       "vertex": round7.statistics_of(np.abs(signed), group, signed),
                       "all": round7.statistics_of(np.abs(signed), np.ones(second.size, dtype=bool), signed),
                       "mirror_maximum": float(to_own.max()), "mirror_above": int((to_own > MIRROR_LINE).sum()),
                       "second_plane_changed": 0}
    record["default_is_deepest"] = bool(record["default"]["vertex"] == record["deepest"]["vertex"])
    record["seconds"] = time.perf_counter() - started
    save("vertex.json", record)
    vertex_table(record)
    return 0


def vertex_table(record: dict) -> None:
    lines = ["| 平面 2 取哪个面 | 这类壁面粒子 / 这类对（占全部对） | 这类对的系数误差：中位数 / 95 % / 99 %；偏差的平均 | "
             "误差超过 10 % 的这类对占全部对 | 全部对：中位数 / 95 % / 99 %；超过 10 % 的占比 | "
             "重建的镜像位移与网格最近点之差：最大 / Δx（超过 10⁻³Δx 的壁面粒子数） |", "|---|---|---|---|---|---|"]
    for key, label in (("nearest", "三个面里最近的（第九轮）"), ("deepest", "**三个面里最深的（本轮的默认）**")):
        entry = record[key]
        group = entry["vertex"]
        lines.append(f"| {label} | {entry['vertex_walls']:,} / {entry['vertex_pairs']:,}（"
                     f"{100.0 * entry['vertex_pairs'] / record['pairs']:.3f} %） | {100 * group['median']:.2f} / "
                     f"{100 * group['p95']:.1f} / {100 * group['p99']:.1f} %；{100 * group['bias']:+.1f} % | "
                     f"{100 * group['share']:.4f} % | {cell(entry['all'])} | {entry['mirror_maximum']:.2e}（"
                     f"{entry['mirror_above']}） |")
    chosen = record["deepest"]
    verdicts = [chosen["vertex"]["median"] <= VERTEX_MEDIAN_LINE, chosen["vertex"]["share"] <= VERTEX_SHARE_BEFORE,
                chosen["mirror_maximum"] <= MIRROR_LINE]
    lines += ["", f"宿主上的检查，`{record['case']}`（旋转 30° 的立方体 N = 50，粒子来自解析图元，平面取自 12 个三角形的网格）："
                  f"离墙 h 以内的流体粒子随机取 {record['fluid']:,} 个，它们与 h 以内全部壁面粒子组成 {record['pairs']:,} 对，σ_i "
                  "取精确值，精确交点 = 连线穿出立方体的位置。两行是同一批对。",
              "", f"三条线：这类对的中位误差 ≤ 1 %（{'过' if verdicts[0] else '没过'}）；误差超过 10 % 的对占全部对的比例不高于改之前"
                  f"（第九轮报告的 0.020 %；{'过' if verdicts[1] else '没过'}）；全部壁面粒子重建的镜像位移与网格最近点之差 ≤ 10⁻³Δx"
                  f"（{'过' if verdicts[2] else '没过'}）。"
                  + ("三条都满足，采用。" if all(verdicts) else "**没有全部满足，不采用。**")
                  + f" 代码的默认值算出来的与“最深的”一行相同：{'是' if record['default_is_deepest'] else '**否**'}。"]
    write_table("vertex.md", lines)


# ------------------------------------------------------------------------------------------------ 2.2
GAP_OLD_BLOCK = pathlib.Path("C:/Users/cchen/PycharmProjects/vulkan-demo-wall-crossing-p2r9a/cases/general_geometry/"
                             "hydrostatic_2d_box_block_mesh/case.yaml")
GAP_CASES = (
    ("旋转 30° 的方腔 250²（解析图元，规则 7）", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"),
    ("Taylor–Couette R₁/h = 10（解析图元，规则 7）", "taylor_couette_2d_r10_layered_structured"),
    ("正六边形（折线）", "hydrostatic_2d_hexagon_mesh_unified"),
    ("立方体 N = 50，转 30°（网格）", "cavity3d_n50_rot30_walls_mesh_unified"),
    ("圆环面（网格）", "hydrostatic_3d_torus_mesh_unified"),
    ("上一轮的方块，第一版（盒 1.0、块 0.2，写了 origin）", GAP_OLD_BLOCK),
    ("上一轮的方块，第二版（盒 1.004、块 0.204，写了 origin）", "hydrostatic_2d_box_block_mesh"),
    ("本轮：方块第一版的几何，不写 origin", "hydrostatic_2d_box_block_mesh_integer_size"),
    ("本轮：3-D 盒中方块（网格，尺寸是 Δx 的整数倍，不写 origin）", "hydrostatic_3d_box_block_mesh"),
    ("本轮：3-D 方腔基准 N = 100（12 个三角形，不写 origin）", "cavity3d_re1000_n100_hdx4_mesh"),
)


class _FillDone(Exception):
    pass


def fill_alignment_of(case_path: pathlib.Path):
    """The loader's own alignment record of a case, the load stopped right after the fill (no relaxation, no
    particles): wall_geometry_v7.align_flush_fill is wrapped for the call."""
    import contextlib
    import io
    from experiment.v7.utils import case_loader_v7, wall_geometry_v7
    original = wall_geometry_v7.align_flush_fill
    caught = {}

    def wrapped(*positional, **named):
        geometry, filled, record = original(*positional, **named)
        caught.update({"record": record, "dimension": geometry.dimension,
                       "written": "origin" in positional[0].lattice_fill.written,
                       "fluid_fill": geometry.lattice_fill.fluid_fill})
        raise _FillDone()

    wall_geometry_v7.align_flush_fill = wrapped
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            case_loader_v7.load_case_v7(case_path)
    except _FillDone:
        pass
    finally:
        wall_geometry_v7.align_flush_fill = original
    return caught


def gap(arguments) -> int:
    from experiment.v7.utils.wall_geometry_v7 import FILL_GAP_LIMIT
    record = {"limit": FILL_GAP_LIMIT, "cases": []}
    for label, name in GAP_CASES:
        path = name if isinstance(name, pathlib.Path) else CASES / name / "case.yaml"
        started = time.perf_counter()
        caught = fill_alignment_of(path)
        alignment = caught.get("record")
        entry = {"label": label, "case": path.parent.name, "seconds": time.perf_counter() - started,
                 "fluid_fill": caught.get("fluid_fill"), "written": caught.get("written")}
        if alignment is not None:
            entry.update({"gap": alignment.gap, "first_gap": alignment.first_gap, "moved": alignment.moved,
                          "shift": list(alignment.shift), "fluid": alignment.fluid_count,
                          "first_layer_walls": alignment.first_layer_walls,
                          "fits": alignment.region_volume / (0.0 + caught_spacing(path)) ** caught["dimension"],
                          "candidates": [[list(shift), count, value] for shift, count, value in alignment.candidates],
                          "warning": bool(alignment.warning)})
        record["cases"].append(entry)
        print(f"[gap] {path.parent.name}: {json.dumps({key: value for key, value in entry.items() if key != 'label'}, default=float)}",
              flush=True)
        save("gap.json", record)
    gap_table(record)
    return 0


def caught_spacing(case_path: pathlib.Path) -> float:
    import yaml
    mapping = yaml.safe_load(case_path.read_text(encoding="utf-8"))
    fill = mapping["numerics"]["wall_crossing"]["geometry"]["lattice_fill"]
    return float(fill.get("spacing") or 2.0 * float(mapping["physics"]["particle_radius"]))


def gap_table(record: dict) -> None:
    lines = ["| 算例 | 写了 origin | 区域能装 \\|Ω\\| / Δx^d | 流体粒子 N_f | 第 0 层壁面粒子 N_0 | **g**（加载时，点阵在算例给的位置） | "
             "加载器做了什么 | 之后的 g |", "|---|---|---|---|---|---|---|---|"]
    for entry in record["cases"]:
        if "gap" not in entry:
            lines.append(f"| {entry['label']} | | | | | 不是 flush 填充 | | |")
            continue
        if entry["moved"]:
            action = ("点阵沿 " + "、".join(name for name, bit in zip("xyz", entry["shift"]) if bit) + " 错开半个间距（"
                      + "；".join(f"{''.join(str(bit) for bit in shift)}：{value:+.3f}" for shift, _, value in entry["candidates"])
                      + "）")
        elif entry["warning"]:
            action = "打印 WARNING，照算例的来"
        else:
            action = "—"
        lines.append(f"| {entry['label']} | {'是' if entry['written'] else '否'} | {entry['fits']:,.1f} | "
                     f"{entry['fluid'] if not entry['moved'] else entry['candidates'][0][1]:,} | "
                     f"{entry['first_layer_walls']:,} | {entry['first_gap']:+.3f} | {action} | {entry['gap']:+.3f} |")
    largest = max((abs(entry["first_gap"]) for entry in record["cases"]
                   if "gap" in entry and not entry["moved"] and not entry["warning"]), default=float("nan"))
    lines += ["", f"只做到填充为止（不松弛、不运行），g 就是加载器自己算的那个数。g = (\\|Ω\\| / Δx^d − N_f) / N_0；门槛 "
                  f"\\|g\\| > {record['limit']:g}。括号里是各种错开方式的 g（每个轴一位：0 不动，1 错开半个间距）。"
                  f"没有被动过、也没有报警的算例里 \\|g\\| 最大 {largest:.3f}。"]
    write_table("gap.md", lines)


# ------------------------------------------------------------------------------------------------ 3.1 on the host
BLOCK_3D_CASE = "hydrostatic_3d_box_block_mesh"
BLOCK_3D_HALF = 0.24


def block(arguments) -> int:
    """3.1 on the host: the 3-D block case's own particles (the walls as the loader makes them, the relaxed fluid).
    The pairs (fluid, wall within h) whose wall lies in the block; sigma_i = the mesh's exact distance; the exact
    crossing = where the line enters the cube (the latest crossing of the faces' planes the fluid end lies beyond).
    Groups by the wall particle: within h of a vertex of the block; else within h of an edge; else the rest."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    started = time.perf_counter()
    case = round6.load_case(BLOCK_3D_CASE)
    source = case.wall_source
    geometry = case.numerics.wall_crossing.geometry
    support = float(source.smoothing_length)
    spacing = float(source.sdf.layer_spacing)
    floor = float(case.numerics.wall_crossing.distance_floor(spacing / 2.0))
    half = BLOCK_3D_HALF
    surface = geometry.mesh.surface()
    angle = geometry.mesh.feature_angle_degrees
    fluid_all = np.asarray(case.initial.positions, dtype=np.float64)
    walls_all = source.positions.astype(np.float64)
    inside = np.abs(walls_all).max(axis=1) < half
    walls = walls_all[inside]
    fluid = fluid_all[np.abs(fluid_all).max(axis=1) < half + support]
    tree = cKDTree(walls)
    neighbours = tree.query_ball_point(fluid, support * (1.0 - 1e-9))
    counts = np.array([len(items) for items in neighbours])
    first = np.repeat(np.arange(fluid.shape[0]), counts)
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours]).astype(np.int64)
    start, end = fluid[first], walls[second]
    segment = end - start
    crossings, depths = [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            outside = sign * start[:, axis] - half
            behind = half - sign * end[:, axis]
            crossings.append(np.where(outside > 0.0, outside / np.maximum(outside + behind, 1e-300), 0.0))
            depths.append(behind)
    crossings, depths = np.stack(crossings, axis=1), np.stack(depths, axis=1)
    entry = crossings.max(axis=1)
    entered = crossings.argmax(axis=1)                        # the face the line enters through: 2 axis + (sign < 0)
    exact_coefficient = np.minimum(1.0 / np.maximum(entry, 1e-12), 1.0 + support / floor)
    planes = planes_module.wall_planes(surface, walls, support, angle)
    words, bits = planes_module.pack_planes(planes, support)
    decoded = planes_module.unpack_planes(words, bits, support, 3)
    sigma = surface.signed_distance(fluid)[first]
    outcome = planes_module.pair_crossing({name: value[second] for name, value in decoded.items()}, segment, sigma)
    coefficient = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
    signed = (coefficient - exact_coefficient) / exact_coefficient
    depth = np.sort(half - np.abs(walls), axis=1)             # behind the three nearest faces, smallest first
    to_vertex = np.linalg.norm(depth, axis=1)
    to_edge = np.linalg.norm(depth[:, :2], axis=1)
    wall_vertex = to_vertex < support
    wall_edge = (to_edge < support) & ~wall_vertex
    groups = {"全部对": np.ones(first.size, dtype=bool), "壁面粒子离块的顶点不到 h": wall_vertex[second],
              "壁面粒子离块的棱不到 h（不含上一组）": wall_edge[second], "其余": ~(wall_vertex | wall_edge)[second]}
    # the fluid end by the number of the block's faces it lies beyond (1: over a face, 2: over an edge, 3: over a vertex)
    beyond = (np.abs(start) > half).sum(axis=1)
    record = {"case": BLOCK_3D_CASE, "pairs": int(first.size), "walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]),
              "fluid_all": int(fluid_all.shape[0]), "walls_all": int(walls_all.shape[0]),
              "walls_reflex": float(planes["reflex"].mean()), "walls_vertex_branch": int(planes["vertex"].sum()),
              "walls_near_vertex": int(wall_vertex.sum()), "walls_near_edge": int(wall_edge.sum()),
              "neither": float((outcome["plane"] == 0).mean()), "groups": {}, "by_fluid": {},
              "seconds": time.perf_counter() - started}
    for label, mask in groups.items():
        record["groups"][label] = {"pairs": int(mask.sum()), "neither": float((outcome["plane"][mask] == 0).mean()),
                                   **(round7.statistics_of(np.abs(signed), mask, signed) or {})}
    for count in (1, 2, 3):
        mask = groups["壁面粒子离块的顶点不到 h"] & (beyond == count)
        record["by_fluid"][str(count)] = {"pairs": int(mask.sum()),
                                          **(round7.statistics_of(np.abs(signed), mask, signed) or {})}
    # is the face the line enters through one of the (at most two) planes the wall record holds? The record's normals
    # point into the fluid: out of the block, sign e_axis for the face (axis, sign)
    outward = np.zeros((first.size, 3))
    outward[np.arange(first.size), entered // 2] = np.where(entered % 2 == 0, 1.0, -1.0)
    held = np.zeros(first.size, dtype=bool)
    for key in ("normal_1", "normal_2"):
        held |= (decoded[key][second] * outward).sum(axis=1) > 0.99
    # the number of the block's faces the wall is less than h deep behind (3: the wall would need three planes)
    faces_within = (depth < support).sum(axis=1)[second]
    record["by_face"] = {}
    for key, mask in (("1", faces_within == 1), ("2", faces_within == 2), ("3_held", (faces_within == 3) & held),
                      ("3_other", (faces_within == 3) & ~held)):
        record["by_face"][key] = {"pairs": int(mask.sum()), "walls": int(np.unique(second[mask]).size),
                                  "neither": float((outcome["plane"][mask] == 0).mean()) if mask.any() else 0.0,
                                  **(round7.statistics_of(np.abs(signed), mask, signed) or {})}
    record["walls_three_faces"] = int(((depth < support).sum(axis=1) == 3).sum())
    save("block.json", record)
    block_table(record)
    return 0


def block_table(record: dict) -> None:
    lines = ["| 组 | 对数（占全部对） | 系数误差：中位数 / 95 % / 99 % | 偏差的平均 | 误差超过 10 % 的对占全部对 | "
             "没有平面起作用、走保护值的对（占本组） |", "|---|---|---|---|---|---|"]
    for label, entry in record["groups"].items():
        lines.append(f"| {label} | {entry['pairs']:,}（{100.0 * entry['pairs'] / record['pairs']:.1f} %） | "
                     f"{100 * entry['median']:.3f} / {100 * entry['p95']:.2f} / {100 * entry['p99']:.2f} % | "
                     f"{100 * entry['bias']:+.2f} % | {100 * entry['share']:.3f} % | {100 * entry['neither']:.3f} % |")
    lines += ["", "顶点旁那一组，按流体粒子在块的几个面之外再分（1 = 正对着一个面，2 = 在一条棱的外侧，3 = 在顶点的外侧）：", "",
              "| 流体粒子在几个面之外 | 对数（占全部对） | 中位数 / 95 % / 99 % | 偏差的平均 | 超过 10 % 的占全部对 |", "|---|---|---|---|---|"]
    for count in ("1", "2", "3"):
        entry = record["by_fluid"][count]
        if not entry["pairs"]:
            continue
        lines.append(f"| {count} | {entry['pairs']:,}（{100.0 * entry['pairs'] / record['pairs']:.1f} %） | "
                     f"{100 * entry['median']:.3f} / {100 * entry['p95']:.2f} / {100 * entry['p99']:.2f} % | "
                     f"{100 * entry['bias']:+.2f} % | {100 * entry['share']:.3f} % |")
    lines += ["", "全部对，按壁面粒子在块的几个面之后不到 h 深来分（一个壁面粒子只带两个平面；三个面的那些在顶点旁，共 "
                  f"{record['walls_three_faces']:,} 个，占块里壁面粒子的 {100.0 * record['walls_three_faces'] / record['walls']:.1f} %）：", "",
              "| 壁面粒子 | 对数（占全部对） | 中位数 / 95 % / 99 % | 偏差的平均 | 超过 10 % 的占全部对 | 走保护值的（占本组） |",
              "|---|---|---|---|---|---|"]
    for rank, label in (("1", "只在一个面之后不到 h 深"), ("2", "在两个面之后不到 h 深（棱旁）"),
                        ("3_held", "在三个面之后不到 h 深，连线进入的面是它带着的两个平面之一"),
                        ("3_other", "在三个面之后不到 h 深，连线从第三个面进入")):
        entry = record["by_face"][rank]
        if not entry["pairs"]:
            continue
        lines.append(f"| {label} | {entry['pairs']:,}（{100.0 * entry['pairs'] / record['pairs']:.2f} %） | "
                     f"{100 * entry['median']:.3f} / {100 * entry['p95']:.2f} / {100 * entry['p99']:.2f} % | "
                     f"{100 * entry['bias']:+.2f} % | {100 * entry['share']:.3f} % | {100 * entry['neither']:.2f} % |")
    lines += ["", f"`{record['case']}` 加载出来的粒子：流体 {record['fluid_all']:,} 个、壁面 {record['walls_all']:,} 个；块里的壁面粒子 "
                  f"{record['walls']:,} 个（离块的顶点不到 h 的 {record['walls_near_vertex']:,} 个，离棱不到 h 的另有 "
                  f"{record['walls_near_edge']:,} 个；带“凸进流体”一位的占 {100 * record['walls_reflex']:.1f} %；走“三面顶点”那条"
                  f"分支的 {record['walls_vertex_branch']} 个），块旁 h 以内的流体粒子 {record['fluid']:,} 个，共 "
                  f"{record['pairs']:,} 对。σ_i 取网格的精确距离；精确交点 = 连线进入方块的位置。"]
    write_table("block_pairs.md", lines)


# ------------------------------------------------------------------------------------------------ the runs
REMOTE = ROUND / "remote"
GAP_REFERENCE = ROUND9 / "rest" / "hydrostatic" / "block_rest_v2"        # round 9's block, second geometry
GAP_FIRST = ROUND9 / "rest" / "hydrostatic" / "block_rest"               # round 9's block, first geometry
GAP_LINE = 3.0
ONE_CARD_STEP = 9560.2            # µs, round 9's remote one-card timing of the N = 100 cube (analytic = unified)
ONE_CARD_CUBE = ROUND9 / "box" / "box_run" / "cube_unified"
DUAL_LINE = 0.002


def series(directory: pathlib.Path) -> list:
    with open(directory / "series.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def value_at(rows: list, name: str, moment: float) -> float:
    times = np.array([float(row["time"]) for row in rows])
    values = np.array([float(row[name]) for row in rows])
    return float(np.interp(moment, times, values))


def counters_of(rows: list) -> dict:
    names = [name for name in rows[0] if name.startswith("overflow") or name in ("outside_box_count",
                                                                               "correction_fallbacks",
                                                                               "gradient_fallbacks")]
    return {name: max(int(float(row[name])) for row in rows) for name in names}


def last_fifth(rows: list, scale: float) -> tuple:
    """(rms, max) of the fluid speed over the last fifth of the samples, over the velocity scale."""
    tail = rows[-max(1, len(rows) // 5):]
    rms = float(np.sqrt(np.mean([float(row["speed_root_mean_square"]) ** 2 for row in tail])))
    return rms / scale, max(float(row["speed_maximum"]) for row in tail) / scale


def rest_scale(summary: dict) -> float:
    scales = summary.get("scales") or {}
    for key in ("velocity", "speed", "sqrt_gH"):
        if key in scales:
            return float(scales[key])
    return float(next(iter(scales.values()))) if scales else 1.0


def gap_run_table() -> dict:
    """2.2: the round-9 block's first geometry without lattice_fill.origin, at rest to t = 5."""
    lines = ["| 算例 | 流体粒子（全程） | g | 动能：t = 1 / 2 / 5 | t = 4–5 的速度：rms / 最大（√(gH)） | 线（t = 5 的动能 ≤ 3 × 第二版的） |",
             "|---|---|---|---|---|---|"]
    record = {}
    reference = value_at(series(GAP_REFERENCE), "kinetic_energy", 5.0)
    for key, label, directory, gap_value in (
            ("first", "上一轮第一版（盒 1.0、块 0.2，origin 写成 0）", GAP_FIRST, "+0.507"),
            ("second", "上一轮第二版（盒 1.004、块 0.204）", GAP_REFERENCE, "+0.000"),
            ("moved", "**本轮：第一版的几何，不写 origin（点阵自动错开）**", REMOTE / "rest" / "hydrostatic" / "block_integer",
             "+0.507 → +0.000")):
        if not (directory / "series.csv").exists():
            lines.append(f"| {label} | 没跑完 | | | | |")
            continue
        rows = [row for row in series(directory) if float(row["time"]) <= 5.0 + 1e-6]
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        alive = sorted({int(row["alive"]) for row in rows})
        energies = [value_at(rows, "kinetic_energy", moment) for moment in (1.0, 2.0, 5.0)]
        scale = rest_scale(summary)
        tail = [row for row in rows if float(row["time"]) >= 4.0 - 1e-6]
        rms = float(np.sqrt(np.mean([float(row["speed_root_mean_square"]) ** 2 for row in tail]))) / scale
        peak = max(float(row["speed_maximum"]) for row in tail) / scale
        record[key] = {"alive": alive, "energies": energies, "rms": rms, "max": peak}
        verdict = ""
        if key == "moved":
            verdict = ("过" if energies[2] <= GAP_LINE * reference else "**没过**") + f"（{energies[2] / reference:.2f} 倍）"
        lines.append(f"| {label} | {', '.join(f'{count:,}' for count in alive)} | {gap_value} | "
                     + " / ".join(f"{energy:.2e}" for energy in energies) + f" | {rms:.2e} / {peak:.2e} | {verdict} |")
    record["reference"] = reference
    write_table("gap_run.md", lines + [
        "", "`hydrostatic.py`。上一轮的两次是到 t = 10 的本机运行，这里取到 t = 5 为止的同一段；本轮的到 t = 5，在远端的 RTX "
            "5090，冻结的 1ea25765。三个算例的壁面都是泊松撒种加按层松弛，交点用统一写法。"])
    return record


BLOCK_3D_BOX_HALF = 0.64
BLOCK_RUNS = (("rest", "静水（重力 −y）", "hydrostatic_3d_box_block_mesh", ("rest", "hydrostatic", "block3d_rest")),
              ("cavity", "盖驱动（顶面以 (1, 0, 0) 运动）", "cavity_3d_box_block_mesh", ("box", "box_run", "block3d_cavity")),
              ("rest_normals", "加跑的对照：静水，交点换成第七轮的组合", "hydrostatic_3d_box_block_mesh_normals",
               ("rest", "hydrostatic", "block3d_rest_normals")))


def nearest_particles(case: str, directory: pathlib.Path, spacing: float, support: float) -> dict | None:
    """Where the fluid particles nearest to the wall are in a run's last state (final.npz): the mesh's exact signed
    distance; below the distance floor (0.25 dx) and behind the surface (< 0), by the part of the wall (the block's
    edges: within 0.5 h of an edge line of the block; the block's faces; the box)."""
    file = directory / "final.npz"
    if not file.exists():
        return None
    geometry, _, _, _ = round6.case_geometry(case)
    surface = geometry.mesh.surface()
    positions = np.load(file)["positions"].astype(np.float64)
    sigma = surface.signed_distance(positions) / spacing
    low = sigma < 0.25
    beyond = np.sort(np.abs(np.abs(positions[low]) - BLOCK_3D_HALF), axis=1)
    to_edge = np.linalg.norm(beyond[:, :2], axis=1)
    to_vertex = np.linalg.norm(beyond, axis=1)
    near_block = np.abs(positions[low]).max(axis=1) < BLOCK_3D_HALF + 0.5 * support
    on_edge = near_block & (to_edge < 0.5 * support)
    return {"particles": int(positions.shape[0]), "minimum": float(sigma.min()), "behind": int((sigma < 0.0).sum()),
            "below_floor": int(low.sum()), "block_edges": int(on_edge.sum()),
            "block_edges_far_from_vertex": int((on_edge & (to_vertex > support)).sum()),
            "block_faces": int((near_block & ~on_edge).sum()), "box": int((~near_block).sum()),
            "edge_distance_maximum_over_support": float(to_edge[on_edge].max() / support) if on_edge.any() else 0.0}


def block_runs_table() -> dict:
    """3.1: the 3-D block at rest and lid-driven, to t = 5 (and the added control with round 7's crossing)."""
    lines = ["| 运行 | 到 t | 流体粒子（各采样时刻） | 离墙最小距离 / Δx：全程最小（出现在 t）；为负的采样时刻 | 末状态：墙后的流体粒子数；"
             "离墙不到 0.25Δx 的（其中在块的棱线上 / 块的面上 / 盒壁旁） | 溢出 / 回退的计数（全程最大） | 末动能 | 步 / 秒 | "
             "不丢粒子 | 没有流体粒子进入固体 |", "|---|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for key, label, case, parts in BLOCK_RUNS:
        directory = REMOTE.joinpath(*parts)
        if not (directory / "summary.json").exists():
            if key != "rest_normals":
                lines.append(f"| {label} | 没跑完 | | | | | | | | |")
            continue
        rows = series(directory)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        spacing = float(summary["spacing"])
        alive = sorted({int(row["alive"]) for row in rows})
        moments = np.array([float(row["time"]) for row in rows])
        if "wall_distance_minimum_over_spacing" in rows[0]:
            distance = np.array([float(row["wall_distance_minimum_over_spacing"]) for row in rows])
        else:
            distance = np.array([float(row["wall_distance_minimum"]) for row in rows]) / spacing
        counters = counters_of(rows)
        where = nearest_particles(case, directory, spacing, 4.0 * spacing)
        entry = {"time": float(summary["time"]), "alive": alive, "distance": float(distance.min()),
                 "distance_time": float(moments[distance.argmin()]), "negative_samples": int((distance < 0.0).sum()),
                 "samples": int(distance.size), "counters": counters, "energy": float(rows[-1]["kinetic_energy"]),
                 "speed": float(rows[-1]["speed_maximum"]), "rate": float(summary["steps_per_second"]), "where": where}
        if key != "cavity":
            entry["rms"], entry["max"] = last_fifth(rows, rest_scale(summary))
            entry["energies"] = [value_at(rows, "kinetic_energy", moment) for moment in (1.0, 2.0, 5.0)]
        record[key] = entry
        overflow = max([value for name, value in counters.items() if name.startswith("overflow")] or [0])
        fallbacks = counters.get("correction_fallbacks", 0) + counters.get("gradient_fallbacks", 0)
        place = "—" if where is None else (f"{where['behind']}；{where['below_floor']}（{where['block_edges']} / "
                                           f"{where['block_faces']} / {where['box']}）")
        lines.append(f"| {label} | {entry['time']:.2f} | {', '.join(f'{count:,}' for count in alive)} | "
                     f"{entry['distance']:+.3f}（t = {entry['distance_time']:.2f}）；{entry['negative_samples']} / "
                     f"{entry['samples']} | {place} | {overflow} / {fallbacks} | {entry['energy']:.4e} | {entry['rate']:.0f} | "
                     f"{'过' if len(alive) == 1 else '**没过**'} | "
                     f"{'过' if entry['distance'] >= 0.0 else '**没过**（最深 ' + format(-entry['distance'], '.2f') + 'Δx）'} |")
    notes = []
    for key, label in (("rest", "静水"), ("rest_normals", "对照（第七轮的组合）")):
        if key in record:
            rest = record[key]
            notes.append(f"{label}最后五分之一（t = 4–5）：速度的 rms {rest['rms']:.2e}、最大 {rest['max']:.2e} √(gH)；动能在 "
                         "t = 1 / 2 / 5 是 " + " / ".join(f"{energy:.2e}" for energy in rest["energies"]) + "。")
    write_table("block_runs.md", lines + [
        "", "盒子边长 64Δx、块边长 24Δx（= 6h）、块到盒壁 20Δx（= 5h），都由 12 个三角形的网格给出，粒子也从网格生成，全走默认"
            "（泊松撒种的壁面、贴壁填充加松弛、统一写法）；流体粒子 248,320 个。远端的 RTX 5090，冻结的 1ea25765。"
            "“离墙距离”是到网格的带符号距离（负 = 在固体一侧）；“块的棱线上” = 离块的某条棱不到 0.5h。" + " ".join(notes)])
    return record


def two_rows_table() -> dict:
    """3.2: the two rows of the summary's table that were round 8's (facet normals), once with the current code."""
    record = {}
    lines = ["| 算例 | 运行 | 力矩 | 窗口里的平均动能 | 粒子数守恒 | 力矩：对第八轮解析的平均 % | 动能：同 |", "|---|---|---|---|---|---|---|"]

    def rotor(directory: pathlib.Path):
        file = directory / "summary.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    analytic = [rotor(ROUND8 / "rotor" / f"a4_analytic_r{run}") for run in (1, 2)]
    old = [rotor(ROUND8 / "rotor" / f"a4_unified_r{run}") for run in (1, 2)]
    new = [entry for entry in (rotor(REMOTE / "rotor" / name) for name in ("a4_unified", "a4_unified_r2")) if entry]
    torque = float(np.mean([entry["torque"] for entry in analytic]))
    energy = float(np.mean([entry["kinetic_energy_window_mean"] for entry in analytic]))
    for label, entries in (("解析的交点（第八轮）", analytic), ("统一写法，面片法向（第八轮）", old),
                           ("**统一写法，现在的默认（本轮）**", new)):
        if not entries:
            lines.append(f"| 2-D 盒中转动的圆 | {label} | 没跑完 | | | | |")
            continue
        mean_torque = float(np.mean([entry["torque"] for entry in entries]))
        mean_energy = float(np.mean([entry["kinetic_energy_window_mean"] for entry in entries]))
        lines.append("| 2-D 盒中转动的圆（R = 10h，到 t = 60，平均 55–60） | " + label + " | "
                     + "、".join(f"{entry['torque']:.6f}" for entry in entries) + " | "
                     + "、".join(f"{entry['kinetic_energy_window_mean']:.6f}" for entry in entries) + " | "
                     + ("是" if all(entry["alive_constant"] for entry in entries) else "**否**") + " | "
                     + ("—" if entries is analytic else f"{100 * (mean_torque / torque - 1):+.4f}") + " | "
                     + ("—" if entries is analytic else f"{100 * (mean_energy / energy - 1):+.4f}") + " |")
    if new:
        old_torque = float(np.mean([entry["torque"] for entry in old]))
        old_energy = float(np.mean([entry["kinetic_energy_window_mean"] for entry in old]))
        spread = (abs(old[0]["torque"] - old[1]["torque"]) / old_torque,
                  abs(old[0]["kinetic_energy_window_mean"] - old[1]["kinetic_energy_window_mean"]) / old_energy)
        difference = (abs(new[0]["torque"] / old_torque - 1.0), abs(new[0]["kinetic_energy_window_mean"] / old_energy - 1.0))
        analytic_spread = (abs(analytic[0]["torque"] - analytic[1]["torque"]) / torque,
                           abs(analytic[0]["kinetic_energy_window_mean"] - analytic[1]["kinetic_energy_window_mean"]) / energy)
        record["rotor"] = {"torque": [entry["torque"] for entry in new],
                           "energy": [entry["kinetic_energy_window_mean"] for entry in new],
                           "against_analytic": (float(np.mean([entry["torque"] for entry in new])) / torque - 1.0,
                                                float(np.mean([entry["kinetic_energy_window_mean"] for entry in new]))
                                                / energy - 1.0),
                           "against_old": difference, "old_spread": spread, "analytic_spread": analytic_spread}
        beyond = difference[0] > 2 * spread[0] or difference[1] > 2 * spread[1]
        lines += ["", f"本轮第 1 次与第八轮统一写法（两次的平均）的差：力矩 {100 * difference[0]:.4f} %、动能 {100 * difference[1]:.4f} %；"
                      f"第八轮自己两次之间的差：{100 * spread[0]:.4f} %、{100 * spread[1]:.4f} %（两倍是 {200 * spread[0]:.4f} %、"
                      f"{200 * spread[1]:.4f} %）。"
                      + ("超过了两倍，补了 1 次。" if len(new) > 1 else ("**超过两倍。**" if beyond else "不超过两倍，不补。"))
                      + f" 解析两次之间的差：{100 * analytic_spread[0]:.4f} %、{100 * analytic_spread[1]:.4f} %。"]
    write_table("two_rows_rotor.md", lines + [
        "", "`rotor_run.py`，同一组粒子（解析图元生成），纹理和平面取自网格。本轮的在远端的 RTX 5090，冻结的 1ea25765；"
            "第八轮的在本机 0 号卡。力矩和动能的定义同第八轮。"])
    lines = ["| 运行 | 到 t | 粒子数（各采样时刻） | 动能（同一时刻，末） | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | 步 / 秒 |",
             "|---|---|---|---|---|---|---|---|"]
    energies = {}
    for key, label, directory in (("old1", "统一写法，面片法向（第八轮）第 1 次", ROUND8 / "plates" / "box_run" / "plates_unified_r1"),
                                  ("old2", "同上第 2 次", ROUND8 / "plates" / "box_run" / "plates_unified_r2"),
                                  ("new", "**统一写法，现在的默认（本轮）**", REMOTE / "box" / "box_run" / "plates_unified"),
                                  ("new2", "同上，补的第 2 次", REMOTE / "box" / "box_run" / "plates_unified_r2")):
        if not (directory / "summary.json").exists():
            if key == "new":
                lines.append(f"| {label} | 没跑完 | | | | | | |")
            continue
        rows = series(directory)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        alive = sorted({int(row["alive"]) for row in rows})
        whole = summary["whole_run"]
        energies[key] = float(rows[-1]["kinetic_energy"])
        lines.append(f"| {label} | {float(summary['time']):.2f} | {', '.join(f'{count:,}' for count in alive)} | "
                     f"{energies[key]:.5f} | {float(rows[-1]['speed_maximum']):.3f} | "
                     f"{float(whole['wall_distance_minimum_over_spacing']):.3f} | "
                     f"{whole.get('gradient_fallbacks', 0) + whole.get('correction_fallbacks', 0)} / {whole.get('overflow', 0)} | "
                     f"{float(summary['steps_per_second']):.0f} |")
    if "new" in energies and "old1" in energies and "old2" in energies:
        old_mean = 0.5 * (energies["old1"] + energies["old2"])
        spread = abs(energies["old1"] - energies["old2"]) / old_mean
        difference = abs(energies["new"] / old_mean - 1.0)
        record["plates"] = {"energy": energies, "against_old": difference, "old_spread": spread,
                            "signed": energies["new"] / old_mean - 1.0}
        lines += ["", f"本轮与第八轮（两次的平均 {old_mean:.5f}）的差 {100 * (energies['new'] / old_mean - 1.0):+.4f} %；第八轮自己两次之间的差 "
                      f"{100 * spread:.4f} %（两倍 {200 * spread:.4f} %）。"
                      + ("超过了两倍，补了 1 次。" if "new2" in energies else
                         ("**超过两倍。**" if difference > 2 * spread else "不超过两倍，不补。"))]
    write_table("two_rows_plates.md", lines + [
        "", "`box_run.py` 到 t = 10，3-D 圆柱加端板，同一组粒子（解析图元生成，88,260 个流体粒子），纹理和平面取自网格。"
            "本轮的在远端的 RTX 5090，冻结的 1ea25765；第八轮的在本机 1 号卡。"])
    return record


def dual_tables() -> dict:
    """3.3: the two-card timing of the N = 100 cube and the two-card accuracy of the N = 50 cube."""
    record = {}
    file = ROUND / "timing" / "cube_k2" / "summary.json"
    lines = ["| 算例 | 交点 | 每步（µs）：三轮的中位数（最小–最大） | 步 / 秒（中位数） | 对解析 | 线（不比解析慢 5 % 以上） | "
             "两张卡对一张卡的步速 |", "|---|---|---|---|---|---|---|"]
    if file.exists():
        summary = json.loads(file.read_text(encoding="utf-8"))
        reference = None
        for mode, label in (("analytic", "解析的交点"), ("unified", "统一写法")):
            rate = (summary["labels"].get(mode) or {}).get("steady_fps")
            if not rate:
                lines.append(f"| 3-D 立方体 N = 100 | {label} | 没测 | | | | |")
                continue
            step = (1.0e6 / rate["median"], 1.0e6 / rate["maximum"], 1.0e6 / rate["minimum"])
            reference = reference or step
            ratio = step[0] / reference[0]
            record[mode] = {"step": step, "ratio": ratio, "speedup": ONE_CARD_STEP / step[0]}
            lines.append(f"| 3-D 立方体 N = 100（转 30°），两张卡 | {label} | {step[0]:.1f}（{step[1]:.1f}–{step[2]:.1f}） | "
                         f"{rate['median']:.1f} | " + ("—" if mode == "analytic" else f"{100 * (ratio - 1):+.1f} %") + " | "
                         + ("" if mode == "analytic" else ("过" if ratio <= 1.05 else "**没过**"))
                         + f" | {ONE_CARD_STEP / step[0]:.2f} 倍 |")
    write_table("dual_timing.md", lines + [
        "", "`dual_timing.py --device-map 0,1 --no-anatomy`（不带任何时间戳），三轮交错，3000 步（前 1000 步不计），本机两张 RTX "
            f"5090，冻结的 1ea25765。一张卡的每步时间用上一轮在远端量的 {ONE_CARD_STEP:.1f} µs（解析和统一写法相同；那是另一台机器上"
            "同型号的卡）。"])
    lines = ["| 卡数 | 到 t | 粒子数（全程） | 溢出、出界、回退的计数（各项全程最大） | 离墙不到下限 0.25Δx 的流体粒子（一次采样里最多） | "
             "末动能 | t = 8–10 的平均动能 | 离墙最小距离 / Δx | 步 / 秒 |", "|---|---|---|---|---|---|---|---|---|"]
    values = {}
    for key, label, directory in (("one", "1（上一轮，本机 0 号卡；顶点取最近的面）", ONE_CARD_CUBE),
                                  ("one_new", "1（本轮的代码，补跑）", ROUND / "box" / "box_run" / "cube_unified_k1"),
                                  ("two", "**2（本机两张卡，本轮的代码）**", ROUND / "box" / "box_run" / "cube_unified_k2")):
        if not (directory / "summary.json").exists():
            if key == "two":
                lines.append(f"| {label} | 没跑完 | | | | | | | |")
            continue
        rows = series(directory)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        alive = sorted({int(row["alive"]) for row in rows})
        counters = counters_of(rows)
        below = max(int(float(row["below_floor_count"])) for row in rows)
        window = [float(row["kinetic_energy"]) for row in rows if float(row["time"]) >= 8.0]      # round 7's cube_entry
        values[key] = {"final": float(rows[-1]["kinetic_energy"]), "mean": float(np.mean(window)), "alive": alive,
                       "counters": counters, "time": float(summary["time"])}
        lines.append(f"| {label} | {float(summary['time']):.2f} | {', '.join(f'{count:,}' for count in alive)} | "
                     f"{max(counters.values())}（{len(counters)} 项） | {below} | {values[key]['final']:.4f} | "
                     f"{values[key]['mean']:.4f} | {float(summary['whole_run']['wall_distance_minimum_over_spacing']):.3f} | "
                     f"{float(summary['steps_per_second']):.0f} |")
    if "two" in values:
        base = values.get("one_new") or values["one"]
        final = values["two"]["final"] / base["final"] - 1.0
        mean = values["two"]["mean"] / base["mean"] - 1.0
        fine = (abs(final) <= DUAL_LINE and abs(mean) <= DUAL_LINE and len(values["two"]["alive"]) == 1
                and max(values["two"]["counters"].values()) == 0)
        record["accuracy"] = {"values": values, "final": final, "mean": mean, "pass": fine}
        which = "本轮补跑的" if "one_new" in values else "上一轮的"
        lines += ["", f"两张卡对一张卡（{which}）：末动能 {100 * final:+.4f} %，t = 8–10 的平均 {100 * mean:+.4f} %。"
                      f"线：两个数的差都不超过 0.2 %，粒子数守恒，溢出、出界、回退的计数全为 0：{'过' if fine else '**没过**'}。"]
    write_table("dual_accuracy.md", lines + [
        "", "`box_run.py` 到 t = 10，立方体 N = 50（只转墙 30°，粒子由解析图元生成，132,735 个流体粒子，交点用统一写法）；平均动能取 t ≥ 8 的全部采样，与上一轮的表相同。"
            "“离墙不到下限”一栏不是溢出计数：它数的是离墙比距离下限（0.25Δx）还近的流体粒子，公式在那里取下限。"])
    return record


def timing_diagnosis_table() -> dict:
    """3.3, added: where the unified crossing loses time on two cards. (a) the bench's breakdown with time stamps
    (one round): the kernels' GPU times per slab; (b) without time stamps: other crossings that read the texture, and
    one frame in flight."""
    import re
    record = {}
    file = ROUND / "timing" / "cube_k2_anatomy" / "summary.json"
    lines = []
    if file.exists():
        summary = json.loads(file.read_text(encoding="utf-8"))["labels"]
        keys = (("phase_b", "阶段 B（内部的修正加密度、深内部的受力）"), ("correction_density_interior", "　其中：修正加密度（内部）"),
                ("force_deep_interior", "　其中：受力（深内部）"), ("phase_c", "阶段 C（接缝带的修正加密度、其余的受力）"),
                ("correction_density_boundary", "　其中：修正加密度（接缝带）"), ("force", "　其中：受力"))
        lines = ["| 量（µs，带时间戳的那一帧） | 解析：块 0 / 块 1 | 统一写法：块 0 / 块 1 | 统一写法对解析（两块的平均） |", "|---|---|---|---|"]
        record["anatomy"] = {}
        for key, label in keys:
            values = {mode: [summary[mode]["slabs"][slab][key]["median_us"] for slab in ("0", "1")]
                      for mode in ("analytic", "unified")}
            ratio = sum(values["unified"]) / sum(values["analytic"])
            record["anatomy"][key] = {**values, "ratio": ratio}
            lines.append(f"| {label} | {values['analytic'][0]:.0f} / {values['analytic'][1]:.0f} | "
                         f"{values['unified'][0]:.0f} / {values['unified'][1]:.0f} | {100 * (ratio - 1):+.1f} % |")
        rates = {mode: summary[mode]["steady_fps"]["median"] for mode in ("analytic", "unified")}
        record["anatomy"]["rates"] = rates
        lines.append(f"| 带时间戳运行时的步速（步 / 秒） | {rates['analytic']:.1f} | {rates['unified']:.1f} | "
                     f"每步 {100 * (rates['analytic'] / rates['unified'] - 1):+.1f} % |")
        lines += ["", "`dual_timing.py --device-map 0,1`（带时间戳的分解，1 轮，6000 步、前 1000 步不计）。这是加做的诊断，不是 3.3 的线。"
                      "带时间戳时每一帧的命令里都写时间戳，步速本身也变了（解析从 130.4 降到 "
                      f"{rates['analytic']:.1f}，统一写法从 113.3 降到 {rates['unified']:.1f}）。"]
    file = ROUND / "timing" / "cube_k2_variants" / "summary.json"
    rows = []
    if file.exists():
        summary = json.loads(file.read_text(encoding="utf-8"))["labels"]
        base = summary["analytic"]["steady_fps"]["median"]
        record["variants"] = {}
        for mode, label in (("analytic", "解析的交点（不读纹理）"), ("unified", "统一写法（读纹理，平面在记录里）"),
                            ("normals", "第七轮的组合（读纹理和它的梯度）"), ("samples", "第六轮的取样（读纹理，每对最多再取 3 次）")):
            rate = (summary.get(mode) or {}).get("steady_fps", {}).get("median")
            if not rate:
                continue
            record["variants"][mode] = rate
            rows.append(f"| 两帧在途（默认） | {label} | {rate:.1f} | {1.0e6 / rate:.0f} | "
                        + ("—" if mode == "analytic" else f"{100 * (base / rate - 1):+.1f} %") + " |")
    depth = {}
    for mode, label in (("analytic", "解析的交点"), ("unified", "统一写法")):
        log = ROUND / "timing" / "cube_k2_depth1" / f"{mode}.log"
        if log.exists():
            found = re.search(r"STEADY[^=]*= *([0-9.]+) fps", log.read_text(encoding="utf-8", errors="replace"))
            if found:
                depth[mode] = float(found.group(1))
    if depth:
        record["depth1"] = depth
        for mode, label in (("analytic", "解析的交点"), ("unified", "统一写法")):
            if mode in depth:
                rows.append(f"| 一帧在途（`--depth 1`） | {label} | {depth[mode]:.1f} | {1.0e6 / depth[mode]:.0f} | "
                            + ("—" if mode == "analytic" or "analytic" not in depth
                               else f"{100 * (depth['analytic'] / depth[mode] - 1):+.1f} %") + " |")
    if rows:
        lines += ["", "| 流水 | 交点 | 步 / 秒 | 每步（µs） | 每步对同一流水下的解析 |", "|---|---|---|---|---|"] + rows
        lines += ["", "两张卡，不带时间戳，各 1 次，3000 步（前 1000 步不计）；加做的诊断。"]
    if lines:
        write_table("dual_timing_diagnosis.md", lines)
    return record


def runs(arguments) -> int:
    record = {"gap": gap_run_table(), "block": block_runs_table(), "two_rows": two_rows_table(), "dual": dual_tables(),
              "timing_diagnosis": timing_diagnosis_table()}
    save("runs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.4
BENCHMARK_RUN = ROUND / "bench" / "box_run" / "mesh_n100"
BENCHMARK_REFERENCE = REPOSITORY_ROOT / "logs" / "wall_store" / "round9" / "box_run" / "L100_long"
BENCHMARK_BOX = 0.505
BENCHMARK_WINDOWS = (32.0, 36.0, 40.0, 44.0, 48.0)       # the starts of the box path's 4-unit windows; plateau from 44
BENCHMARK_PLATEAU = 44.0
BENCHMARK_LINE = 0.005
BENCHMARK_QUANTITIES = (("u_min", "u_min"), ("v_max", "v_max"), ("v_min", "v_min"), ("w_abs_max", "|w|max"))


def benchmark(arguments) -> int:
    """3.4: the mesh cavity's extrema (direct fit of the tube particles, the box path's own post-processing:
    cavity3d_round9.window_deviations) in the box path's 4-unit windows, next to the box path's long run in the same
    windows (its tube records are on disk); the histories of the kinetic energy and of the mean density."""
    from experiment.wall_crossing import cavity3d_round9 as benchmark_tool
    from experiment.wall_crossing import cavity3d_extrema as extrema_methods
    lower, upper = np.full(3, -BENCHMARK_BOX), np.full(3, BENCHMARK_BOX)
    support = 0.04
    record = {"windows": {}, "runs": {}}
    samples = {}
    for key, directory in (("box", BENCHMARK_REFERENCE), ("mesh", BENCHMARK_RUN)):
        samples[key], _ = extrema_methods.tube_samples(directory / "tubes")
        summary_file = directory / "summary.json"
        rows = series(directory)
        entry = {"reached": max(sample["time"] for sample in samples[key]), "records": len(samples[key]),
                 "alive": sorted({int(row["alive"]) for row in rows}),
                 "counters": counters_of(rows),
                 "below_floor": max(int(float(row["below_floor_count"])) for row in rows),
                 "history": {str(moment): {"kinetic_energy": value_at(rows, "kinetic_energy", moment),
                                           "density_mean": value_at(rows, "density_mean", moment),
                                           "speed_maximum": value_at(rows, "speed_maximum", moment)}
                             for moment in (5.0, 10.0, 20.0, 30.0, 40.0, 44.0, 48.0, 52.0)
                             if moment <= float(rows[-1]["time"]) + 0.2},
                 "wall_distance": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows)}
        if summary_file.exists():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            entry.update({"steps": summary["steps"], "time": summary["time"], "rate": summary["steps_per_second"],
                          "particles": summary["fluid_particles"], "end_reason": summary.get("end_reason")})
        else:
            rates = [float(row["steps_per_second"]) for row in rows if float(row["steps_per_second"]) > 0]
            entry.update({"rate": float(np.median(rates[len(rates) // 2:])) if rates else float("nan"),
                          "time": float(rows[-1]["time"])})
        record["runs"][key] = entry
    reached = record["runs"]["mesh"]["reached"]
    for start in BENCHMARK_WINDOWS:
        if start + benchmark_tool.WINDOW > reached + 0.3:
            continue
        row = {}
        for key in ("box", "mesh"):
            chunk = [sample for sample in samples[key]
                     if start - 1e-9 <= sample["time"] < start + benchmark_tool.WINDOW - 1e-9]
            row[key] = {"records": len(chunk), **benchmark_tool.window_deviations(chunk, lower, upper, 100, support)}
        record["windows"][str(start)] = row
        print(f"[benchmark] window {start:g}-{start + 4:g}: {json.dumps(row, default=float)}", flush=True)
        save("benchmark.json", record)
    save("benchmark.json", record)
    benchmark_table(record)
    return 0


def benchmark_table(record: dict) -> None:
    lines = ["| 窗口（t） | 记录数（盒子 / 网格） | 量 | 盒子路径（相对 A&K 表 10） | 网格路径 | 差（网格 − 盒子，百分点） |", "|---|---|---|---|---|---|"]
    plateau = {key: {name: [] for name, _ in BENCHMARK_QUANTITIES} for key in ("box", "mesh")}
    for start, row in sorted(record["windows"].items(), key=lambda item: float(item[0])):
        on_plateau = float(start) >= BENCHMARK_PLATEAU - 1e-9
        for index, (name, label) in enumerate(BENCHMARK_QUANTITIES):
            if on_plateau:
                for key in ("box", "mesh"):
                    plateau[key][name].append(row[key][name])
            lines.append((f"| {float(start):g}–{float(start) + 4:g}{'（平台）' if on_plateau else ''} | "
                          f"{row['box']['records']} / {row['mesh']['records']} | " if index == 0 else "| | | ")
                         + f"{label} | {100 * row['box'][name]:+.2f} % | {100 * row['mesh'][name]:+.2f} % | "
                           f"{100 * (row['mesh'][name] - row['box'][name]):+.2f} |")
    verdicts = {}
    count = len(plateau["box"]["u_min"])
    if count:
        for index, (name, label) in enumerate(BENCHMARK_QUANTITIES):
            box, mesh = float(np.mean(plateau["box"][name])), float(np.mean(plateau["mesh"][name]))
            verdicts[name] = abs(mesh - box) <= BENCHMARK_LINE
            line = ("过" if verdicts[name] else "**没过**") if name in ("u_min", "v_max") else "（不设线）"
            lines.append((f"| **平台 t = 44–{44 + 4 * count:g} 的平均（{count} 个窗口）** | | " if index == 0 else "| | | ")
                         + f"**{label}** | **{100 * box:+.2f} %** | **{100 * mesh:+.2f} %** | **{100 * (mesh - box):+.2f}** {line} |")
    box, mesh = record["runs"]["box"], record["runs"]["mesh"]
    write_table("benchmark.md", lines + [
        "", "两次运行用同一套后处理（`cavity3d_round9.window_deviations`：中心线细管里的粒子直接拟合，窗口内各记录合在一起），"
            "盒子取 [−0.505, 0.505]³，窗口与 `wall_store_report.md` 15.4 的表相同（[t, t + 4)）。偏差 = (\\|值\\| − \\|表 10 的值\\|) / "
            "\\|表 10 的值\\|，负的是变弱。盒子路径 = `logs/wall_store/round9/box_run/L100_long`（当时的运行，细管记录还在，没有重跑；"
            "它在 t ≥ 44 的 6 个窗口的平均是 −1.94 / −1.80 / −1.42 / +1.35 %）。线：u_min、v_max 的差不超过 0.5 个百分点。"])
    lines = ["| 项 | 盒子路径（L100_long，11-25） | 网格路径（本轮） |", "|---|---|---|",
             f"| 跑到 | t = {box.get('time', box['reached']):.2f} | t = {mesh.get('time', mesh['reached']):.2f} |",
             f"| 流体粒子（各采样时刻） | {', '.join(f'{count:,}' for count in box['alive'])} | "
             f"{', '.join(f'{count:,}' for count in mesh['alive'])} |",
             f"| 溢出、出界、回退的计数（各项全程最大） | {max(box['counters'].values())} | {max(mesh['counters'].values())} |",
             f"| 离墙不到下限 0.25Δx 的流体粒子（一次采样里最多） | {box['below_floor']} | {mesh['below_floor']} |",
             f"| 离墙最小距离 / Δx（全程） | {box['wall_distance']:.3f} | {mesh['wall_distance']:.3f} |",
             f"| 步 / 秒（两张卡） | {box['rate']:.1f} | {mesh['rate']:.1f} |"]
    for moment in ("5.0", "10.0", "20.0", "30.0", "40.0", "44.0", "48.0", "52.0"):
        if moment in box["history"] and moment in mesh["history"]:
            one, two = box["history"][moment], mesh["history"][moment]
            lines.append(f"| t = {float(moment):g}：动能；平均密度 − ρ₀；最大速度 | {one['kinetic_energy']:.4f}；"
                         f"{one['density_mean'] - 1000.0:+.4f}；{one['speed_maximum']:.3f} | {two['kinetic_energy']:.4f}"
                         f"（{100 * (two['kinetic_energy'] / one['kinetic_energy'] - 1):+.2f} %）；"
                         f"{two['density_mean'] - 1000.0:+.4f}；{two['speed_maximum']:.3f} |")
    write_table("benchmark_runs.md", lines + [
        "", "两次都是本机两张 RTX 5090、`box_run.py`、每 0.1 采样一次、每 0.5 存一次细管。盒子路径那次另外每 0.5 取一次中心线"
            "（`--lines-time`），网格路径这次没有取，另加了每 20,000 步一次的非有限值检查。"])


# ------------------------------------------------------------------------------------------------ the step rate
SPEED = ROUND / "speed"
SPEED_REMOTE = REMOTE / "speed"


def steady_rate(directory: pathlib.Path, label: str):
    file = directory / "summary.json"
    if not file.exists():
        return None
    entry = json.loads(file.read_text(encoding="utf-8"))["labels"].get(label)
    return None if entry is None or not entry.get("steady_fps") else float(entry["steady_fps"]["median"])


def speed(arguments) -> int:
    """The follow-up on the step rate (report P10.11): dual_timing.py without time stamps, 3000 steps (1000 warm-up),
    one round each; this machine's two cards (driver 576.88) and the remote card (driver 610.88)."""
    def cell(value) -> str:
        return "—" if value is None else f"{value:.1f}"

    record = {"ladder": {}, "cube": {}}
    rows = (("盒子路径（点阵壁面，6 个平面）", "box", (SPEED / "k1", "box"), (SPEED / "k2", "box"), (SPEED_REMOTE / "k1", "box")),
            ("一般几何，同一组粒子，六个半空间", "general_box", (SPEED / "k1", "general_box"), (SPEED / "k2", "general_box"),
             (SPEED_REMOTE / "k1", "general_box")),
            ("**网格（统一写法），默认**", "mesh_box", (SPEED / "k1", "mesh_box"), (SPEED / "k2", "mesh_box"),
             (SPEED_REMOTE / "k1", "mesh_box")),
            ("网格，内部那一批先发（`V7_WALL_CROSSING_SPLIT_ORDER=interior_first`）", "mesh_box_interior_first",
             (SPEED / "k1_order", "mesh_box_interior_first"), (SPEED / "k2_order", "mesh_box_interior_first"),
             (SPEED_REMOTE / "k1_order", "mesh_box_interior_first")),
            ("**网格，不拆分（`V7_WALL_CROSSING_SPLIT_DISPATCH=0`）**", "mesh_box_no_split",
             (SPEED / "k1_order", "mesh_box_no_split"), (SPEED / "k2_order", "mesh_box_no_split"), None),
            ("网格，默认，开着逐对计数（长跑的设置）", "mesh_box_counters", None, (SPEED / "k2", "mesh_box_counters"), None),
            ("盒子路径，内部那一批先发", "box_interior_first", (SPEED / "k1_order", "box_interior_first"),
             (SPEED / "k2_order", "box_interior_first"), None))
    lines = ["| 3-D 方腔 N = 100（103 万流体粒子） | 本机一张卡 | 本机两张卡 | 远端一张卡 |", "|---|---|---|---|"]
    for label, key, one, two, remote in rows:
        values = [None if source is None else steady_rate(*source) for source in (one, two, remote)]
        record["ladder"][key] = values
        lines.append(f"| {label} | {cell(values[0])} | {cell(values[1])} | {cell(values[2])} |")
    rows = (("解析的交点，默认", "analytic", (SPEED / "k1", "analytic_rot"), (SPEED / "k2", "analytic_rot"),
             (SPEED_REMOTE / "k1", "analytic_rot")),
            ("**统一写法，默认**", "unified", (SPEED / "k1", "unified_rot"), (SPEED / "k2", "unified_rot"),
             (SPEED_REMOTE / "k1", "unified_rot")),
            ("统一写法，内部那一批先发", "unified_interior_first", (SPEED / "k1_switches", "unified_interior_first"),
             (SPEED / "k2_order", "unified_interior_first"), (SPEED_REMOTE / "k1_order", "unified_interior_first")),
            ("**统一写法，不拆分**", "unified_no_split", (SPEED / "k1_switches", "unified_no_split"),
             (SPEED / "k2_order", "unified_no_split"), (SPEED_REMOTE / "k1_order", "unified_no_split")),
            ("统一写法，近墙粒子每个 2 / 4 次调用", "unified_lanes", (SPEED / "k1_switches", "unified_lanes2"), None, None),
            ("第七轮的组合（也读纹理）", "normals", (SPEED / "k1_switches", "normals"),
             (ROUND / "timing" / "cube_k2_variants", "normals"), (SPEED_REMOTE / "k1", "normals_rot")),
            ("第六轮的取样（也读纹理）", "samples", (SPEED / "k1_switches", "samples"),
             (ROUND / "timing" / "cube_k2_variants", "samples"), None),
            ("解析的交点，不拆分", "analytic_no_split", (SPEED / "k1_switches", "analytic_no_split"), None, None),
            ("解析的交点，内部那一批先发", "analytic_interior_first", (SPEED / "k1_order", "analytic_interior_first"),
             (SPEED / "k2_order", "analytic_interior_first"), None))
    lines += ["", "| 立方体 N = 100，转 30°（同一组粒子） | 本机一张卡 | 本机两张卡 | 远端一张卡 |", "|---|---|---|---|"]
    for label, key, one, two, remote in rows:
        values = [None if source is None else steady_rate(*source) for source in (one, two, remote)]
        if key == "unified_lanes":
            other = steady_rate(SPEED / "k1_switches", "unified_lanes4")
            record["cube"][key] = [values[0], other]
            lines.append(f"| {label} | {cell(values[0])} / {cell(other)} | — | — |")
            continue
        record["cube"][key] = values
        lines.append(f"| {label} | {cell(values[0])} | {cell(values[1])} | {cell(values[2])} |")
    stamped = {key: steady_rate(SPEED / directory, label) for key, directory, label in (
        ("box_k1", "k1_anatomy", "box"), ("mesh_k1", "k1_anatomy", "mesh_box"), ("box_k2", "k2_anatomy", "box"),
        ("mesh_k2", "k2_anatomy", "mesh_box"))}
    record["stamped"] = stamped
    lines += ["", "步 / 秒；`dual_timing.py --no-anatomy`（不带时间戳），3000 步（前 1000 步不计，从静止起），各 1 次；冻结的 1ea25765。"
                  "本机 = 两张 RTX 5090、驱动 576.88，一张卡用的是 1 号卡（换成 0 号卡：解析 99.3、统一写法 64.5、网格方腔 72.0）；"
                  "远端 = 一张 RTX 5090、驱动 610.88。",
              "", f"带时间戳时（每个核之间写一次时间戳），本机上盒子路径和网格路径一样快：一张卡 {cell(stamped['box_k1'])} 对 "
                  f"{cell(stamped['mesh_k1'])}，两张卡 {cell(stamped['box_k2'])} 对 {cell(stamped['mesh_k2'])}。"]
    write_table("speed.md", lines)
    save("speed.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("vertex")
    sub.add_argument("--fluid", type=int, default=30_000)
    for name in ("gap", "gap-table", "block", "block-table", "vertex-table", "runs", "benchmark", "benchmark-table",
                 "speed"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    if arguments.command == "gap-table":
        gap_table(load("gap.json"))
        return 0
    if arguments.command == "block-table":
        block_table(load("block.json"))
        return 0
    if arguments.command == "vertex-table":
        vertex_table(load("vertex.json"))
        return 0
    if arguments.command == "benchmark-table":
        benchmark_table(load("benchmark.json"))
        return 0
    return {"vertex": vertex, "gap": gap, "block": block, "runs": runs, "benchmark": benchmark,
            "speed": speed}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
