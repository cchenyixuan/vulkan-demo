"""
geometry_p2_round2.py - general geometry phase 2, round 2 (claude/general_geometry_phase2_report.md 第二轮): layer_corner
round chosen, the acute-corner check, the 2 x 2 uniform-lid control, the full checks (round 1's 4.3), the defaults.
Tables in claude/general_geometry_phase2/round2/tables/, figures and data in claude/general_geometry_phase2/round2/.

    python -m experiment.wall_crossing.geometry_p2_round2 rejudge      2.3: round 1's 4.1 (round) with the corrected limits
    python -m experiment.wall_crossing.geometry_p2_round2 count        2.3: layer_count_correction off / on, 2-D walls
    python -m experiment.wall_crossing.geometry_p2_round2 acute        2.2 / 5.4: the corner check on the geometries
    python -m experiment.wall_crossing.geometry_p2_round2 control      section 3: the 2 x 2 table (and the 500^2 pair)
    python -m experiment.wall_crossing.geometry_p2_round2 full         section 4
    python -m experiment.wall_crossing.geometry_p2_round2 regression --tags new,final   section 5
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import general_geometry_round6 as round6          # noqa: E402
from experiment.wall_crossing import general_geometry_round7 as round7          # noqa: E402
from experiment.wall_crossing import geometry_p2_round1 as round1               # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round2"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round2"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
ROUND1 = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round1"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 2.3
def limits(dimension: int) -> tuple:
    """(nearest neighbour >= , gap <=) in dx: round 2's corrected 4.1 limits."""
    return 0.8, (0.8 if dimension == 2 else 0.9)


def loop_lengths(walls: np.ndarray, rows: np.ndarray, centre: np.ndarray) -> tuple:
    """A 2-D closed layer (star-shaped about centre): (length of the polygon through its points in angle order,
    the spacings along it)."""
    points = walls[rows, :2] - centre[:2]
    order = np.argsort(np.arctan2(points[:, 1], points[:, 0]))
    ordered = points[order]
    spacing = np.sqrt(((np.roll(ordered, -1, axis=0) - ordered) ** 2).sum(axis=1))
    return float(spacing.sum()), spacing


def rejudge(arguments) -> int:
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE, membership
    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion, layer_depths
    generation = json.loads((ROUND1 / "run_analysis" / "generation.json").read_text(encoding="utf-8"))
    lines = ["| 几何 | 最近邻最小 / Δx（≥ 0.8） | 最大空隙 / Δx（2-D ≤ 0.8，3-D ≤ 0.9） | 判定 |", "|---|---|---|---|"]
    details, failing = [], []
    for key, entry in generation.items():
        label, corner = key.split("|")
        if corner != "round":
            continue
        nearest_limit, gap_limit = limits(entry["dimension"])
        nearest_ok = entry["nearest_minimum"] >= nearest_limit
        gap_ok = entry["gap_maximum"] <= gap_limit
        verdict = "过" if nearest_ok and gap_ok else "**没过**（" + "、".join(
            item for item, ok in (("最近邻", nearest_ok), ("空隙", gap_ok)) if not ok) + "）"
        lines.append(f"| {label} | {entry['nearest_minimum']:.3f} | {entry['gap_maximum']:.3f} | {verdict} |")
        if not (nearest_ok and gap_ok):
            failing.append((label, entry))
    write_table("rejudge.md", lines + ["", "第一轮 4.1 的 `round`（`tables/generation.md` 的数，不重跑），按本轮的线重判。"
                                          "正三角形（锐角）照判，但不在支持范围之内（2.2）。"])
    # where the close pairs are, and the 2-D layers' counts
    out = {}
    for label, entry in failing:
        source = entry["source"]
        geometry, support, spacing, dimension = round6.load_geometry(source)
        fill = geometry.lattice_fill
        region = AnalyticRegion(geometry, fill.extent_lower, fill.extent_upper, support, spacing)
        walls = np.load(ROUND1 / "run_analysis" / f"walls_{source}_round.npy")
        depth = -region.sigma(walls)
        depths = layer_depths(spacing, support)
        layer = np.clip(np.round(depth / spacing - 0.5).astype(np.int64), 0, depths.size - 1)
        sigma = membership(geometry, walls)
        # near an edge / a corner: a second primitive within d_k + dx of the particle
        near = (np.abs(sigma) <= (depths[layer] + spacing)[:, None]).sum(axis=1) >= 2
        tree = cKDTree(walls[:, :dimension])
        pairs = tree.query_pairs(0.8 * spacing, output_type="ndarray")
        members = np.unique(pairs.ravel())
        owner = np.argmin(np.abs(sigma), axis=1)
        names = [primitive.name or str(index) for index, primitive in enumerate(geometry.primitives)]
        # where: the owner primitive (the nearest surface) and the polar angle about the extent's centre (degrees;
        # 3-D: also z)
        centre = 0.5 * (np.asarray(fill.extent_lower) + np.asarray(fill.extent_upper))
        angle = np.degrees(np.arctan2(walls[members, 1] - centre[1], walls[members, 0] - centre[0]))
        entry_out = {"pairs": int(pairs.shape[0]), "particles": int(members.size),
                     "by_layer": {int(k): int((layer[members] == k).sum()) for k in np.unique(layer[members])},
                     "near_edge": int(near[members].sum()), "on_face": int((~near[members]).sum()),
                     "by_surface": {names[index]: int((owner[members] == index).sum())
                                    for index in np.unique(owner[members])},
                     "angles": sorted(round(float(value), 1) for value in angle),
                     "z": (sorted(round(float(value / spacing), 1) for value in walls[members, 2])
                           if dimension == 3 else None),
                     "pair_distance_minimum": float(np.sqrt(((walls[pairs[:, 0]] - walls[pairs[:, 1]]) ** 2)
                                                            .sum(axis=1)).min() / spacing) if pairs.size else None,
                     "converged": entry["converged"], "iterations": entry["iterations"]}
        # 2-D: every layer's loops (by the nearest primitive's kind: a solid circle's ring, or the outer loop)
        if dimension == 2:
            loops = []
            curved = [index for index, primitive in enumerate(geometry.primitives)
                      if primitive.kind != PRIMITIVE_HALF_SPACE]
            owner = np.argmin(np.abs(sigma), axis=1)
            for k in range(depths.size):
                rows = np.flatnonzero(layer == k)
                groups = {}
                for index in curved:
                    primitive = geometry.primitives[index]
                    groups[f"{primitive.name or index}"] = (rows[owner[rows] == index], np.asarray(primitive.point))
                rest = rows[~np.isin(owner[rows], curved)]
                if rest.size:
                    groups["outer"] = (rest, np.zeros(3))
                for name, (group_rows, centre) in groups.items():
                    if group_rows.size < 3:
                        continue
                    length, spacings = loop_lengths(walls, group_rows, centre)
                    loops.append({"layer": k, "loop": name, "count": int(group_rows.size),
                                  "length_over_dx": length / spacing,
                                  "mean_spacing": length / group_rows.size / spacing,
                                  "deviation": length / group_rows.size / spacing - 1.0,
                                  "spacing_min": float(spacings.min() / spacing),
                                  "spacing_max": float(spacings.max() / spacing),
                                  "close": int(np.isin(group_rows, members).sum())})
            entry_out["loops"] = loops
        out[label] = entry_out
        details.append(f"- **{label}**：< 0.8Δx 的对 {entry_out['pairs']} 个（{entry_out['particles']} 个粒子），按层（0 = 最里层）"
                       + "、".join(f"第 {k} 层 {n}" for k, n in entry_out["by_layer"].items())
                       + f"；在棱 / 角附近（另一个图元在 d_k + Δx 以内）的 {entry_out['near_edge']} 个，面上的 {entry_out['on_face']} 个；"
                       + "最近的面：" + "、".join(f"{name} {count}" for name, count in entry_out["by_surface"].items())
                       + f"；最近一对 {entry_out['pair_distance_minimum']:.3f}Δx；"
                       + "极角（度，绕计算域中心）" + ", ".join(f"{value:g}" for value in entry_out["angles"])
                       + (("；z / Δx " + ", ".join(f"{value:g}" for value in entry_out["z"])) if entry_out["z"] else "")
                       + f"；壁面松弛{'收敛' if entry_out['converged'] else '没收敛'}（{entry_out['iterations']} 次，不用提到 1000）。")
        if "loops" in entry_out:
            off = [loop for loop in entry_out["loops"] if abs(loop["deviation"]) > 0.05]
            details.append("  - 各层的点数（层内平均间距 = 长度 / 点数）：" + "；".join(
                f"第 {loop['layer']} 层 {loop['loop']}：{loop['count']} 点、长度 {loop['length_over_dx']:.1f}Δx、平均间距 "
                f"{loop['mean_spacing']:.3f}Δx（{100 * loop['deviation']:+.1f} %）、间距 {loop['spacing_min']:.2f}–"
                f"{loop['spacing_max']:.2f}Δx、在近对里的 {loop['close']} 个" for loop in entry_out["loops"])
                + ("。**偏离超过 5 % 的层：" + "、".join(f"第 {loop['layer']} 层 {loop['loop']}" for loop in off) + "**"
                   if off else "。没有一层的平均间距偏离 Δx 超过 5 %。"))
    write_table("rejudge_details.md", ["不合格几何的近对出在哪里（第一轮 4.1 的 `round` 壁面，`run_analysis/walls_*_round.npy`）：", ""]
                + details)
    save("rejudge.json", out)
    return 0


COUNT_SOURCES = ("hydrostatic_2d_box_cylinder", "cavity_2d_n250_box_lattice", "taylor_couette_2d_r20",
                 "cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot30_walls_translated_x1of3",
                 "cavity_2d_n250_rot30_walls_smooth_lid", "hydrostatic_2d_hexagon", "hydrostatic_2d_triangle",
                 "hydrostatic_2d_circle", "taylor_couette_2d_r10", "cavity_2d_n500_rot30_walls_smooth_lid",
                 "cavity_2d_n500_rot30_walls")
COUNT_LABELS = {"hydrostatic_2d_box_cylinder": "盒中圆柱", "cavity_2d_n250_box_lattice": "轴对齐方腔 250²",
                "taylor_couette_2d_r20": "Taylor–Couette 环形 R1/h = 20",
                "cavity_2d_n250_rot30_walls": "旋转方腔 30° 250²（均匀盖）",
                "cavity_2d_n250_rot30_walls_translated_x1of3": "旋转方腔 30° 250²，平移 (Δx/3, 0)",
                "cavity_2d_n250_rot30_walls_smooth_lid": "旋转方腔 30° 250²，光滑盖", "hydrostatic_2d_hexagon": "正六边形",
                "hydrostatic_2d_triangle": "正三角形", "hydrostatic_2d_circle": "圆（流体在内）",
                "taylor_couette_2d_r10": "Taylor–Couette 环形 R1/h = 10",
                "cavity_2d_n500_rot30_walls_smooth_lid": "旋转方腔 30° 500²，光滑盖",
                "cavity_2d_n500_rot30_walls": "旋转方腔 30° 500²（均匀盖）"}


def count(arguments) -> int:
    """2.3: layer_count_correction off / on on every 2-D layered round geometry (walls only, host + GPU relaxation)."""
    import dataclasses
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import lattice_fill, length_scale
    lines = ["| 几何 | 改过的层（层：点数前 → 后，长度 / Δx） | 最近邻最小 / Δx 关 → 开 | < 0.8Δx 的对 关 → 开 | "
             "最大空隙 / Δx 关 → 开 | 壁面松弛次数（开：第一次 + 第二次） | 关、开逐位相同 |", "|---|---|---|---|---|---|---|"]
    record = {}
    for source in COUNT_SOURCES:
        geometry, support, spacing, dimension = round6.load_geometry(source)
        fill = geometry.lattice_fill
        lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
        scale = length_scale(geometry, lower, upper)
        row = {}
        for correction in ("off", "on"):
            variant = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(
                fill, wall_layout="layered", layer_corner="round", fluid_fill="standoff", fluid_relax="off",
                layer_count_correction=correction))
            filled = lattice_fill(variant, spacing, support, lower, upper)
            layered = filled.layered
            walls = layered.positions
            tree = cKDTree(walls[:, :2])
            nearest, _ = tree.query(walls[:, :2], k=2)
            samples, _, _ = round6.band_samples(variant, lower, upper, (layered.layer_count - 0.5) * spacing,
                                                spacing / 8.0, scale, support)
            gap, _ = tree.query(samples[:, :2])
            row[correction] = {"walls": int(walls.shape[0]), "nearest_minimum": float(nearest[:, 1].min() / spacing),
                               "close_pairs": int(tree.query_pairs(0.8 * spacing, output_type="ndarray").shape[0]),
                               "gap_maximum": float(gap.max() / spacing), "iterations": layered.iterations,
                               "iterations_first": layered.iterations_first, "converged": layered.converged,
                               "corrections": [entry for entry in layered.count_corrections
                                               if entry["count_after"] != entry["count_before"]],
                               "open_loops": sum(1 for entry in layered.count_corrections if not entry["closed"])}
            row[correction + "_walls"] = walls
        off, on = row["off"], row["on"]
        identical = off["walls"] == on["walls"] and bool((row["off_walls"] == row["on_walls"]).all())
        record[source] = {"off": off, "on": on, "identical": identical}
        changed = "；".join(f"{entry['layer']}：{entry['count_before']} → {entry['count_after']}，"
                           f"{entry['length_over_dx']:.1f}" for entry in on["corrections"]) or "无"
        lines.append(f"| {COUNT_LABELS[source]} | {changed} | {off['nearest_minimum']:.3f} → {on['nearest_minimum']:.3f}"
                     f" | {off['close_pairs']} → {on['close_pairs']} | {off['gap_maximum']:.3f} → {on['gap_maximum']:.3f}"
                     f" | {on['iterations_first']}" + (f" + {on['iterations']}" if on["corrections"] else "")
                     + f" | {'是' if identical else '否'} |")
    write_table("count_correction.md", lines + ["", "`layer_count_correction on`（2.3）：2-D 每层按连通分出闭合环，绕环的平均点按极角排序；"
                                                "平均间距偏离 Δx 超过 5 % 的环，点数设为 round(长度 / Δx)（最大间距处加中点并投影回层，"
                                                "或最近一对里另一侧间距较小的那个删去），再松弛一次。壁面只生成不跑（standoff、不松弛流体）。"])
    save("count_correction.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 2.2 / 5.4
ACUTE_CASES = ("hydrostatic_2d_triangle", "hydrostatic_2d_square30", "hydrostatic_2d_hexagon", "taylor_couette_3d",
               "cavity_2d_n250_rot30_walls", "hydrostatic_2d_box_cylinder", "hydrostatic_2d_circle",
               "taylor_couette_2d_r20", "cavity3d_n50_rot30_walls", "hydrostatic_3d_sphere")
ACUTE_EXPECTED = {"hydrostatic_2d_triangle": True, "hydrostatic_2d_square30": False, "hydrostatic_2d_hexagon": False,
                  "taylor_couette_3d": False}


def acute(arguments) -> int:
    from experiment.v7.utils.wall_geometry_v7 import fluid_corner_angles
    lines = ["| 几何 | 最小流体夹角 | 在哪 | 触发（< 85°） | 应触发 | 对 |", "|---|---|---|---|---|---|"]
    ok = True
    record = {}
    for case in ACUTE_CASES:
        geometry, _, _, _ = round6.load_geometry(case)
        fill = geometry.lattice_fill
        angles = fluid_corner_angles(geometry, fill.extent_lower, fill.extent_upper)
        expected = ACUTE_EXPECTED.get(case)
        right = expected is None or expected == angles.acute
        ok &= right
        record[case] = {"minimum": angles.minimum, "acute": angles.acute, "pair": angles.names}
        lines.append(f"| `{case}` | " + ("—" if angles.minimum is None else f"{angles.minimum:.1f}°") + " | "
                     + ("—" if angles.minimum is None else f"{angles.names[0]} / {angles.names[1]}") + " | "
                     + ("是" if angles.acute else "否") + " | " + ("—" if expected is None else ("是" if expected else "否"))
                     + " | " + ("是" if right else "**否**") + " |")
    write_table("acute.md", lines + ["", "`wall_geometry_v7.fluid_corner_angles`：每两个在 ∂Ω 上相交的图元，交点处 "
                                     "ϑ = π − arccos(n_a·n_b)（n 指向流体），3-D 沿交线取点（14³ 个网格点在交线上的最近点），取最小。"
                                     "任务书 5.4 要求的四个：正三角形触发，正方形（转 30°）、正六边形、圆柱加端板不触发；其余作参考。"])
    save("acute.json", record)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ section 3
CONTROL_CELLS = {   # (walls, fluid) -> (label, [(root, name) at (0, 0), (root, name) at (dx/3, 0)], new this round)
    ("fitted", "standoff"): ("贴体 + standoff（第六轮）", [(round6.LOCAL, "fitted_uniform_r1"),
                                                     (round6.LOCAL, "fitted_uniform_x1of3_r1")], False),
    ("fitted", "flush"): ("贴体 + flush + 松弛（本轮）", [(ROUND / "cavity" / "cavity", "uniform_fitted_flush_relax_00"),
                                                    (ROUND / "cavity" / "cavity", "uniform_fitted_flush_relax_x1of3")], True),
    ("layered", "standoff"): ("layered round + standoff（本轮）",
                              [(ROUND / "cavity" / "cavity", "uniform_layered_round_standoff_00"),
                               (ROUND / "cavity" / "cavity", "uniform_layered_round_standoff_x1of3")], True),
    ("layered", "flush"): ("layered round + flush + 松弛（第一轮）",
                           [(ROUND1 / "select" / "cavity" / "cavity", "uniform_round_00"),
                            (ROUND1 / "select" / "cavity" / "cavity", "uniform_round_x1of3")], False),
}
CONTROL_500 = ("layered round + flush + 松弛，500²（远端）", [(ROUND / "remote" / "cavity", "n500_uniform_round_00"),
                                                       (ROUND / "remote" / "cavity", "n500_uniform_round_x1of3")])


def analyse(root: pathlib.Path, name: str, resolution: int):
    """round 1's analysis (round 5's, cut at t = 100.05, window 80.05-100.05), cached in this round's run_analysis for
    this round's runs."""
    saved = round1.CACHE
    if "round2" in str(root):
        round1.CACHE = CACHE
    try:
        entry = round1.analyse(root, name, resolution, round1.UNIFORM_WINDOW)
    finally:
        round1.CACHE = saved
    return None if entry is None or "missing" in entry else entry


def control(arguments) -> int:
    round4 = round6._round4()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    deviation, differences = {}, {}
    lines = ["| 组 | 平移 | " + " | ".join(f"{symbols[key]} 对 Marchi（pp）" for key in quantities) + " |",
             "|---|---|" + "---|" * len(quantities)]
    cells = dict(CONTROL_CELLS)
    cells[("layered", "flush", 500)] = CONTROL_500 + (True,)
    for cell_key, (label, members, _) in cells.items():
        resolution = 500 if len(cell_key) == 3 else 250
        for translation, (root, name) in zip(("(0, 0)", "(Δx/3, 0)"), members):
            entry = analyse(root, name, resolution)
            if entry is None:
                lines.append(f"| {label} | {translation} | 没跑完 |" + " |" * (len(quantities) - 1))
                continue
            deviation[(cell_key, translation)] = {key: float(entry["deviation"][key]) for key in quantities}
            lines.append(f"| {label} | {translation} | "
                         + " | ".join(f"{deviation[(cell_key, translation)][key]:+.3f}" for key in quantities) + " |")
        first, second = deviation.get((cell_key, "(0, 0)")), deviation.get((cell_key, "(Δx/3, 0)"))
        if first and second:
            difference = {key: second[key] - first[key] for key in quantities}
            differences[cell_key] = {"each": difference, "largest": max(abs(value) for value in difference.values())}
    # the 2 x 2 table of the largest |difference|
    def largest(cell_key) -> str:
        entry = differences.get(cell_key)
        return "没跑完" if entry is None else f"{entry['largest']:.3f}"
    table = ["| | `standoff` | `flush` + 松弛 |", "|---|---|---|",
             f"| `fitted` | {largest(('fitted', 'standoff'))} | {largest(('fitted', 'flush'))} |",
             f"| `layered` + `round` | {largest(('layered', 'standoff'))} | {largest(('layered', 'flush'))} |"]
    each = ["| 组 | " + " | ".join(f"{symbols[key]}：(Δx/3, 0) − (0, 0)" for key in quantities) + " | 最大 \\|差\\| |",
            "|---|" + "---|" * (len(quantities) + 1)]
    for cell_key, (label, _, _) in cells.items():
        entry = differences.get(cell_key)
        if entry:
            each.append(f"| {label} | " + " | ".join(f"{entry['each'][key]:+.3f}" for key in quantities)
                        + f" | {entry['largest']:.3f} |")
    # (0, 0): layered round + flush + relax against fitted + standoff
    origin_lines = []
    a, b = deviation.get((("layered", "flush"), "(0, 0)")), deviation.get((("fitted", "standoff"), "(0, 0)"))
    if a and b:
        gap = {key: a[key] - b[key] for key in quantities}
        origin_lines = ["| (0, 0)：layered round + flush + 松弛 − 贴体 + standoff | "
                        + " | ".join(f"{gap[key]:+.3f}" for key in quantities)
                        + f" | {max(abs(value) for value in gap.values()):.3f} |"]
    # the pass line
    line_250 = differences.get(("layered", "flush"))
    line_500 = differences.get(("layered", "flush", 500))
    verdict = {"250": None if line_250 is None else line_250["largest"] <= 0.2,
               "500": None if line_500 is None or line_250 is None else line_500["largest"] <= line_250["largest"]}
    write_table("control.md", ["四格：两个平移之差的最大 \\|差\\|（pp，四个量里最大的）：", ""] + table + ["", "各量："] + each
                + ([""] + ["| 对比 | " + " | ".join(symbols[key] for key in quantities) + " | 最大 \\|差\\| |",
                           "|---|" + "---|" * (len(quantities) + 1)] + origin_lines if origin_lines else [])
                + ["", "各次对 Marchi："] + lines
                + ["", f"通过线：layered round + flush + 松弛 250² 的平移差 ≤ 0.2 pp："
                       + {True: "过", False: "**没过**", None: "没跑完"}[verdict["250"]]
                       + f"；500² 不大于 250²：" + {True: "过", False: "**没过**", None: "没跑完"}[verdict["500"]] + "。",
                   "均匀盖速，墙转 30°，`cavity_run.py` 到 t = 100，截在 t = 100.05，窗口 80.05–100.05（同第六轮的贴体对、第一轮 4.2）。"])
    save("control.json", {"deviation": {f"{key[0]} {key[1]}": value for key, value in deviation.items()},
                          "differences": {" ".join(map(str, key)): value for key, value in differences.items()},
                          "verdict": verdict})
    return 0


# ------------------------------------------------------------------------------------------------ section 4
def full(arguments) -> int:
    """round 1's 4.3 (round1.full) on this round's runs: the same groups, references and lines, round 2's directories
    (the 500^2 smooth lid from the remote's p2r2); timing is reported apart (no verdict)."""
    saved = (round1.FULL, round1.ROUND, round1.CACHE, round1.TABLES)
    round1.FULL, round1.ROUND, round1.CACHE, round1.TABLES = ROUND, ROUND, CACHE, TABLES
    try:
        round1.full(argparse.Namespace(corner="round"))
    finally:
        round1.FULL, round1.ROUND, round1.CACHE, round1.TABLES = saved
    # 2.3: the box with a cylinder with the count correction (not judged; next to the default walls)
    groups = {"box_cylinder_default": ("box_cylinder", "layered（round）",
                                       [ROUND / "hydrostatic" / f"box_cylinder_round_r{run}" for run in (1, 2)]),
              "box_cylinder_counted": ("box_cylinder", "layered（round）+ layer_count_correction",
                                       [ROUND / "hydrostatic" / f"box_cylinder_counted_r{run}" for run in (1, 2)])}
    lines, _ = round1.hydrostatic_rows(groups, round1.GEOMETRY_LABEL)
    write_table("full_hydrostatic_counted.md", round1.HYDROSTATIC_HEADER + lines + ["", round1.LATTICE_NOTE])
    return 0


# ------------------------------------------------------------------------------------------------ section 5
def regression(arguments) -> int:
    """Section 5 items 1-3 and 5 from logs/geometry_p2/round2/regression (regression.sh, states.sh)."""
    out = ROUND / "regression"
    lines = ["| 项 | 内容 | 结果 |", "|---|---|---|"]
    ok = True
    spirv_record = out / "spirv.json"
    if spirv_record.exists():
        spirv = json.loads(spirv_record.read_text(encoding="utf-8"))
        same = spirv["changed"] == 0 and spirv["new"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 5.1 | SPIR-V 对 6bbb4b4 | 相同 {spirv['identical']}，改了 {spirv['changed']}，新 {spirv['new']}，"
                     f"少了 {spirv['gone']}（simple / adami 的 {spirv['identical_non_crossing']} 个全在相同里） | "
                     + ("过" if same else "**没过**") + " |")
    else:
        lines.append("| 5.1 | SPIR-V | 没跑 |")
        ok = False

    def groups(path: pathlib.Path) -> dict:
        archive = np.load(path)
        grouped = {}
        for key in archive.files:
            case, field = key.split("|", 1)
            grouped.setdefault(case, {})[field] = archive[key]
        return grouped

    for tag in arguments.tags.split(","):
        base_path, new_path = out / "dumps_base.npz", out / f"dumps_{tag}.npz"
        if not (base_path.exists() and new_path.exists()):
            lines.append(f"| 5.2 | 第一期 + 第一轮的点阵填充算例（{tag}） | 没跑完 |")
            ok = False
            continue
        base, new = groups(base_path), groups(new_path)
        total = same = 0
        different = []
        for case in sorted(base):
            for field, value in base[case].items():
                total += 1
                other = new.get(case, {}).get(field)
                if (other is not None and other.shape == value.shape and other.dtype == value.dtype
                        and other.tobytes() == value.tobytes()):
                    same += 1
                else:
                    different.append(f"{case}|{field}")
        missing = sorted(set(base) ^ set(new))
        passed = same == total and not missing
        ok &= passed
        lines.append(f"| 5.2 | 第一期 + 第一轮的点阵填充算例 {len(base)} 个，{total:,} 个数组（{tag}） | 逐字节相同 {same:,}，不同 "
                     f"{len(different)}{'：' + ', '.join(different[:6]) if different else ''}"
                     + (f"；两边算例不同 {missing}" if missing else "") + " | " + ("过" if passed else "**没过**") + " |")
    frozen_record = out / "frozen.json"
    if frozen_record.exists():
        frozen = json.loads(frozen_record.read_text(encoding="utf-8"))
        rows = {label: sum(field["rows"] for comparison in entry.values() for field in comparison.values())
                for label, entry in frozen.items()}
        passed = all(value == 0 for value in rows.values())
        ok &= passed
        lines.append("| 5.3 | 旧盒子的冻结状态（base 两次、本轮两次、base 对本轮，五个场） | "
                     + "；".join(f"{label}：不同的行 {value}" for label, value in rows.items()) + " | "
                     + ("过" if passed else "**没过**") + " |")
    else:
        lines.append("| 5.3 | 旧盒子的冻结状态 | 没跑完 |")
        ok = False
    acute_record = CACHE / "acute.json"
    if acute_record.exists():
        record = json.loads(acute_record.read_text(encoding="utf-8"))
        passed = all(record[case]["acute"] == expected for case, expected in ACUTE_EXPECTED.items())
        ok &= passed
        lines.append("| 5.4 | 锐角检查 | " + "；".join(f"{case} {'触发' if record[case]['acute'] else '不触发'}"
                                             for case in ACUTE_EXPECTED) + " | " + ("过" if passed else "**没过**") + " |")
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND2_STATES
    labels = [label for label, _, _ in PHASE2_ROUND2_STATES] + [label for label in arguments.extra.split(",") if label]
    results = []
    for label in labels:
        path = out / f"coverage_{label}.out"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        rows = [line for line in text.splitlines() if line.startswith("| |")]
        passed = (len(rows) == 3 and all(" 0, 0, 0 |" in row for row in rows[:2])
                  and all(row.rstrip().endswith("逐位相同 |") for row in rows))
        results.append((label, passed, bool(text)))
    ok &= all(passed for _, passed, _ in results)
    lines.append(f"| 5.5 | 新算例的覆盖检查 {len(labels)} 个（拆分、只近墙各 3 次不漏行且逐位相同，整个冻结评估 2 次逐位相同） | "
                 + "；".join(f"{label} {'过' if passed else ('**没过**' if present else '没跑')}"
                            for label, passed, present in results) + " | "
                 + ("过" if all(passed for _, passed, _ in results) else "**没过**") + " |")
    write_table("regression.md", lines)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("rejudge", "count", "acute", "control", "full"):
        commands.add_parser(name)
    regression_parser = commands.add_parser("regression")
    regression_parser.add_argument("--tags", default="new", help="the dumps archives to compare with the base's")
    regression_parser.add_argument("--extra", default="", help="more coverage labels (comma-separated)")
    arguments = parser.parse_args()
    return {"rejudge": rejudge, "count": count, "acute": acute, "control": control, "full": full,
            "regression": regression}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
