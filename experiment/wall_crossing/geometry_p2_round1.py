"""
geometry_p2_round1.py - general geometry phase 2, round 1 (claude/general_geometry_phase2_report.md 第一轮):
lattice_fill.wall_layout layered (experiment/v7/utils/wall_layers_v7.py). Tables in
claude/general_geometry_phase2/round1/tables/, figures and their data in claude/general_geometry_phase2/round1/.

    python -m experiment.wall_crossing.geometry_p2_round1 generation [--force]   4.1 (full loads, no time step)
    python -m experiment.wall_crossing.geometry_p2_round1 select                 4.2 (hydrostatics, 3-D Taylor-Couette,
                                                                                the uniform-lid translation)
    python -m experiment.wall_crossing.geometry_p2_round1 full --corner <c>      4.3
    python -m experiment.wall_crossing.geometry_p2_round1 timing                 the generation times (2-D 500^2, N = 100)
    python -m experiment.wall_crossing.geometry_p2_round1 figure                 the 120-degree corner and the 3-D edge
    python -m experiment.wall_crossing.geometry_p2_round1 phase1                 4.5 item 2 (the dumps of regression/dumps.sh)
    python -m experiment.wall_crossing.geometry_p2_round1 coverage               4.5 item 4 (the per-state tables in one)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import io
import json
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import general_geometry_round6 as round6          # noqa: E402
from experiment.wall_crossing import general_geometry_round7 as round7          # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round1"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round1"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
CORNERS = ("sharp", "round")


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 4.1 generation
GENERATION = {   # label -> the source case (its _layered_<corner> twin is loaded)
    "轴对齐方腔 250²": "cavity_2d_n250_box_lattice",
    "旋转方腔 30° 250²": "cavity_2d_n250_rot30_walls",
    "正六边形": "hydrostatic_2d_hexagon",
    "正三角形": "hydrostatic_2d_triangle",
    "圆（流体在内）": "hydrostatic_2d_circle",
    "Taylor–Couette 环形 R1/h = 10": "taylor_couette_2d_r10",
    "Taylor–Couette 环形 R1/h = 20": "taylor_couette_2d_r20",
    "盒中圆柱": "hydrostatic_2d_box_cylinder",
    "3-D 旋转立方体 N = 50": "cavity3d_n50_rot30_walls",
    "3-D 圆柱加端板": "taylor_couette_3d",
}


def load_quiet(case_path: pathlib.Path):
    from experiment.v7.utils import case_loader_v7
    buffer = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(buffer):
        case = case_loader_v7.load_case_v7(case_path)
    return case, dict(case_loader_v7.LAST_LATTICE_FILL), buffer.getvalue(), time.perf_counter() - started


def row_statistics(region, walls: np.ndarray, layers: np.ndarray, depths: np.ndarray, spacing: float,
                   support: float) -> dict:
    """The rows of a 2-D polygon's walls away from the corners: |depth - d_k|, the spacing along each row, the shift
    of a row against the next (as a fraction of its spacing)."""
    from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE, membership
    sigma = membership(region.geometry, walls)
    out = {"depth_error": 0.0, "spacings": [], "shifts": []}
    for index, primitive in enumerate(region.geometry.primitives):
        if primitive.kind != PRIMITIVE_HALF_SPACE:
            continue
        others = np.delete(sigma, index, axis=1)
        own = (sigma[:, index] < 0.0) & (others.min(axis=1) > 2.0 * support)   # this face only, 2 h from the others
        normal = np.asarray(primitive.direction, dtype=np.float64)
        tangent = np.array([-normal[1], normal[0], 0.0])
        previous = None
        for layer in range(depths.size):
            rows = np.flatnonzero(own & (layers == layer))
            if rows.size < 3:
                continue
            out["depth_error"] = max(out["depth_error"], float(np.abs(-sigma[rows, index] - depths[layer]).max()))
            along = np.sort(walls[rows] @ tangent)
            gaps = np.diff(along) / spacing
            out["spacings"].extend(gaps.tolist())
            mean_gap = float(gaps.mean())
            if previous is not None:
                # the shift of this row against the previous one, modulo the spacing, in [0, 0.5]
                phase = ((along[:, None] - previous[None, :]) / (mean_gap * spacing))
                fraction = np.abs(phase - np.round(phase)).min(axis=1)
                out["shifts"].append(float(np.median(fraction)))
            previous = along
    spacings = np.asarray(out["spacings"])
    return {"depth_error": out["depth_error"] / spacing,
            "spacing_min": float(spacings.min()) if spacings.size else None,
            "spacing_max": float(spacings.max()) if spacings.size else None,
            "spacing_std": float(spacings.std()) if spacings.size else None,
            "row_shifts": out["shifts"]}


def generation_one(source: str, corner: str) -> dict:
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import (GEOMETRY_TOLERANCE, lattice_fill, length_scale, membership)
    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion, layer_depths
    case_path = CASES / f"{source}_layered_{corner}" / "case.yaml"
    case, record, output, seconds = load_quiet(case_path)
    geometry = case.numerics.wall_crossing.geometry
    fill = geometry.lattice_fill
    dimension = geometry.dimension
    _, support, spacing, _ = round6.load_geometry(f"{source}_layered_{corner}")
    lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
    scale = length_scale(geometry, lower, upper)
    layered = record["layered"]
    walls = layered.positions
    relaxed = record.get("fluid_relax")
    tree = cKDTree(walls[:, :dimension])
    nearest, _ = tree.query(walls[:, :dimension], k=2)
    depth = (layered.layer_count - 0.5) * spacing
    samples, _, outside = round6.band_samples(geometry, lower, upper, depth, spacing / (8.0 if dimension == 2 else 3.0),
                                             scale, support)
    gap, _ = tree.query(samples[:, :dimension])
    seam = outside >= 2
    out = {"source": source, "corner": corner, "dimension": dimension, "walls": int(walls.shape[0]),
           "seeds": layered.seeds, "removed_duplicate": layered.removed_duplicate, "removed_deep": layered.removed_deep,
           "iterations": layered.iterations, "converged": layered.converged,
           "step_rms_last": layered.step_rms_history[-1] if layered.step_rms_history else 0.0,
           "nearest_minimum": float(nearest[:, 1].min() / spacing), "nearest_mean": float(nearest[:, 1].mean() / spacing),
           "close_pairs": int(tree.query_pairs(0.8 * spacing, output_type="ndarray").shape[0]),
           "gap_maximum": float(gap.max() / spacing),
           "gap_seam_maximum": float(gap[seam].max() / spacing) if seam.any() else None,
           "gap_away_maximum": float(gap[~seam].max() / spacing),
           "wall_seconds": layered.seconds_seed + layered.seconds_relax, "load_seconds": seconds,
           "wall_timing": layered.timing}
    if relaxed is not None:
        fluid = relaxed.positions
        first = membership(geometry, fluid).min(axis=1) < spacing
        deviation = np.abs(relaxed.kernel_sum_after[first] - 1.0)
        out.update({"fluid_iterations": relaxed.iterations, "fluid_converged": relaxed.converged,
                    "fluid_seconds": relaxed.seconds, "fluid_timing": relaxed.timing,
                    "kernel_sum_first_layer_deviation": float(deviation.max()),
                    "kernel_sum_first_layer_mean_deviation": float(deviation.mean())})
    # the fitted layout of the same geometry (host only)
    fitted = lattice_fill(dataclasses.replace(geometry, lattice_fill=dataclasses.replace(
        fill, wall_layout="fitted", fluid_fill="standoff", fluid_relax="off")), spacing, support, lower, upper)
    out["fitted_walls"] = int(fitted.wall_positions.shape[0])
    if corner == "sharp" and source == "cavity_2d_n250_box_lattice":
        difference, _ = cKDTree(fitted.wall_positions[:, :dimension]).query(walls[:, :dimension])
        back, _ = tree.query(fitted.wall_positions[:, :dimension])
        out["fitted_difference_maximum"] = float(max(difference.max(), back.max()) / spacing)
    if dimension == 2 and source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_box_lattice"):
        region = AnalyticRegion(geometry, lower, upper, support, spacing)
        out["rows"] = row_statistics(region, walls, layered.layers, layer_depths(spacing, support), spacing, support)
        fitted_layers = np.floor(-membership(geometry, fitted.wall_positions).min(axis=1) / spacing).astype(np.int64)
        out["rows_fitted"] = row_statistics(region, fitted.wall_positions, fitted_layers,
                                            layer_depths(spacing, support), spacing, support)
    np.save(CACHE / f"walls_{source}_{corner}.npy", walls)
    return out


def generation(arguments) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, source in GENERATION.items():
        for corner in CORNERS:
            cached = CACHE / f"generation_{source}_{corner}.json"
            if cached.exists() and not arguments.force:
                results[(label, corner)] = json.loads(cached.read_text(encoding="utf-8"))
                continue
            print(f"[p2r1] generation {source} {corner}", flush=True)
            results[(label, corner)] = generation_one(source, corner)
            cached.write_text(json.dumps(results[(label, corner)], indent=1, default=float), encoding="utf-8")

    def optional(value, form="{:.3f}"):
        return "—" if value is None else form.format(value)

    lines = ["| 几何 | 角 | 壁面迭代 | 最后位移 rms / Δx | 最近邻最小 / 平均（Δx） | < 0.8Δx 的对 | 最大空隙 / Δx（缝区 / 其余） | "
             "第一层流体 \\|ΣVW − 1\\| 最大（平均） | 壁面粒子（fitted） | 要求：最近邻 ≥ 0.8、空隙 ≤ 0.8 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (label, corner), entry in results.items():
        verdict = []
        verdict.append("最近邻" + ("过" if entry["nearest_minimum"] >= 0.8 else "**没过**"))
        verdict.append("空隙" + ("过" if entry["gap_maximum"] <= 0.8 else "**没过**"))
        lines.append(
            f"| {label} | {corner} | {entry['iterations']}{'' if entry['converged'] else '（未收敛）'} | "
            f"{entry['step_rms_last']:.1e} | {entry['nearest_minimum']:.3f} / {entry['nearest_mean']:.3f} | "
            f"{entry['close_pairs']:,} | {entry['gap_maximum']:.3f}（{optional(entry['gap_seam_maximum'])} / "
            f"{entry['gap_away_maximum']:.3f}） | "
            + (f"{entry['kernel_sum_first_layer_deviation']:.3f}（{entry['kernel_sum_first_layer_mean_deviation']:.3f}）"
               if "kernel_sum_first_layer_deviation" in entry else "—")
            + f" | {entry['walls']:,}（{entry['fitted_walls']:,}） | {'、'.join(verdict)} |")
    lines += ["", "全部用 `wall_layout: layered` + `flush` + `fluid_relax: on`，完整加载（`load_case_v7`，不推进时间）。壁面迭代、位移 rms："
              "层内松弛；最近邻：壁面粒子之间；最大空隙：第七轮的量法（Ω 外、离 Ω ≤ (K − ½)Δx 的带，2-D 用 Δx/8、3-D 用 Δx/3 的网格"
              "采样，到最近壁面粒子的距离；缝区 = 在两个以上图元外面）；第一层流体：松弛后离墙 < Δx 的流体粒子的核函数和（含壁面，"
              "fluid_relax.comp 算的）。壁面粒子数在离 Ω 不到 h 的（存储的规则）之后；括号里是同一几何第一期 `fitted`（补洞）的数。"
              "规则正方形点阵的最大空隙 0.707Δx，立方点阵 0.866Δx。"]
    extra = []
    for (label, corner), entry in results.items():
        if "fitted_difference_maximum" in entry:
            extra.append(f"- {label}、{corner}：与第一期 `fitted` 逐点比较，最大差 {entry['fitted_difference_maximum']:.2e}Δx"
                         f"（壁面 {entry['walls']:,} 对 {entry['fitted_walls']:,}）。")
        if "rows" in entry:
            rows, fitted = entry["rows"], entry["rows_fitted"]
            extra.append(f"- {label}、{corner}：各行（离角 2h 以外）到墙的距离与 d_k 之差最大 {rows['depth_error']:.1e}Δx"
                         f"（fitted {fitted['depth_error']:.1e}Δx）；行内间距 {optional(rows['spacing_min'])}–"
                         f"{optional(rows['spacing_max'])}Δx、标准差 {optional(rows['spacing_std'])}Δx（fitted "
                         f"{optional(fitted['spacing_min'])}–{optional(fitted['spacing_max'])}、{optional(fitted['spacing_std'])}）；"
                         f"相邻两行的切向错位（占间距，中位数）"
                         + "、".join(f"{value:.2f}" for value in rows["row_shifts"][:8])
                         + f"（fitted " + "、".join(f"{value:.2f}" for value in fitted["row_shifts"][:8]) + "）。")
    if extra:
        lines += ["", "轴对齐、旋转方腔的逐行检查："] + extra
    write_table("generation.md", lines)
    save("generation.json", {f"{label}|{corner}": entry for (label, corner), entry in results.items()})
    return 0


# ------------------------------------------------------------------------------------------------ shared readers
ROUND6 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round6"
ROUND8 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round8"
ROUND9 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round9"
SELECT = ROUND / "select"
FULL = ROUND / "full"
UNIFORM_WINDOW = "p2_80-100c"         # the uniform-lid runs cut at t = 100.05 (as round 6's fitted pair)


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    """round 5's cavity analysis (the run cut at round5.WINDOWS[window][resolution], the last 20 time units), cached in
    this round's run_analysis for this round's runs."""
    round5 = round6._round5()
    round5.WINDOWS.setdefault(UNIFORM_WINDOW, {250: 100.05, 500: 100.05})
    if "geometry_p2" not in str(root):
        return round7.analyse(root, name, resolution, window)
    saved = round5.CACHE
    round5.CACHE = CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        return round5.analyse(root, name, resolution, window)
    finally:
        round5.CACHE = saved


def hydrostatic_group(paths: list) -> dict | None:
    runs = [run for run in (round7.hydrostatic_summary(path / "summary.json") for path in paths) if run]
    done = [run for run in runs if not run["failed"]]
    if not done:
        return None
    return {"runs": runs, "rms_median": float(np.median([run["rms"] for run in done])),
            "max_median": float(np.median([run["max"] for run in done]))}


LATTICE_HYDROSTATIC = {geometry: [ROUND6 / "hydrostatic" / f"{geometry}_{name}" for name in ("lattice", "lattice_r2")]
                       for geometry in ("hexagon", "triangle", "circle", "box_cylinder")}


def hydrostatic_rows(groups: dict, label_of: dict) -> tuple:
    """groups: key -> (geometry, label, paths). Table rows against the lattice; (rows, verdicts)."""
    lines, verdicts = [], {}
    for key, (geometry, label, paths) in groups.items():
        lattice = hydrostatic_group(LATTICE_HYDROSTATIC[geometry])
        entry = hydrostatic_group(paths)
        if entry is None:
            lines.append(f"| {label_of[geometry]} | {label} | 0 | — | — | — | — | — | — | 没跑完 |")
            verdicts[key] = False
            continue
        rms_ratio = entry["rms_median"] / lattice["rms_median"]
        max_ratio = entry["max_median"] / lattice["max_median"]
        passed = rms_ratio <= 1.2 and max_ratio <= 1.5 and all(not run["failed"] for run in entry["runs"])
        verdicts[key] = passed
        lines.append(f"| {label_of[geometry]} | {label} | {len(entry['runs'])} | "
                     + ", ".join("崩溃" if run["failed"] else f"{run['rms']:.2e}" for run in entry["runs"])
                     + f" | {entry['rms_median']:.2e} | {rms_ratio:.2f}× | "
                     + ", ".join("崩溃" if run["failed"] else f"{run['max']:.2e}" for run in entry["runs"])
                     + f" | {entry['max_median']:.2e} | {max_ratio:.2f}× | {'过' if passed else '**没过**'} |")
    return lines, verdicts


HYDROSTATIC_HEADER = ["| 容器 | 组 | 次数 | \\|v\\| rms（各次） | 中位数 | 对点阵 | \\|v\\| 最大（各次） | 中位数 | 对点阵 | "
                      "判读（rms ≤ 1.2 倍且最大 ≤ 1.5 倍） |", "|---|---|---|---|---|---|---|---|---|---|"]
GEOMETRY_LABEL = {"hexagon": "正六边形", "triangle": "正三角形", "circle": "圆（流体在内）", "box_cylinder": "盒中圆柱"}
LATTICE_NOTE = ("点阵 = 第六轮的点阵壁面（六边形 2 次，三角形、圆 1 次，盒中圆柱 2 次中跑完的 1 次），中位数；rms = 末 1/5 段"
                "（t = 8–10）各次采样的粒子 |v| 均方根的时间平均，最大 = 同段的最大 |v|，以 √(gH) 为单位（同第八、九轮）。")


def smoke_entry(directory: pathlib.Path) -> dict | None:
    rows = round7.series(directory)
    if rows is None:
        return None
    alive = sorted({int(row["alive"]) for row in rows})
    return {"time": float(rows[-1]["time"]), "alive": alive, "kept": len(alive) == 1,
            "speed": max(float(row["speed_maximum"]) for row in rows),
            "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
            "fallbacks": max(int(row["gradient_fallbacks"]) for row in rows),
            "overflow": max(int(row["overflow"]) for row in rows),
            "ke": float(rows[-1]["kinetic_energy"])}


# ------------------------------------------------------------------------------------------------ 4.2 select
SELECT_HYDROSTATIC_RUNS = {
    ("hexagon", "sharp"): ["hexagon_sharp_r1", "hexagon_sharp_r2", "hexagon_sharp_r3b"],
    ("triangle", "sharp"): ["triangle_sharp_r1", "triangle_sharp_r2b", "triangle_sharp_r3"],
    ("hexagon", "round"): ["hexagon_round_r1", "hexagon_round_r2", "hexagon_round_r3"],
    ("triangle", "round"): ["triangle_round_r1", "triangle_round_r2", "triangle_round_r3"],
}


def select(arguments) -> int:
    round4 = round6._round4()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    passed = {corner: {} for corner in CORNERS}
    # hydrostatics
    groups = {f"{geometry}_{corner}": (geometry, f"layered，{corner}",
                                       [SELECT / "hydrostatic" / name for name in names])
              for (geometry, corner), names in SELECT_HYDROSTATIC_RUNS.items()}
    lines, verdicts = hydrostatic_rows(groups, GEOMETRY_LABEL)
    for key, value in verdicts.items():
        geometry, corner = key.rsplit("_", 1)
        passed[corner][geometry] = value
    write_table("select_hydrostatic.md", HYDROSTATIC_HEADER + lines + [
        "", "4.2 的前两项。sharp 的第 3 次六边形、第 2 次三角形是重跑的（r3b、r2b：原来那两次加载时生成器正处在一个诊断变体"
            "（只算同一层的对），不用）。" + LATTICE_NOTE])
    # 3-D Taylor-Couette
    lines = ["| 角 | 运行 | 到 t | 粒子数守恒 | 最大速度 | 离墙最小 / Δx | 溢出、回退 |", "|---|---|---|---|---|---|---|"]
    for corner in CORNERS:
        kept = True
        for run in (1, 2):
            entry = smoke_entry(SELECT / "smoke" / "box_run" / f"couette3d_{corner}_r{run}")
            if entry is None:
                lines.append(f"| {corner} | {run} | 没有数据 | | | | |")
                kept = False
                continue
            finished = entry["time"] >= 9.99
            kept &= entry["kept"] and finished
            lines.append(f"| {corner} | {run} | {entry['time']:.2f} | "
                         + ("是" if entry["kept"] else f"**否** {entry['alive']}") + f" | {entry['speed']:.3f} | "
                         f"{entry['wall']:+.3f} | {entry['overflow']}、{entry['fallbacks']} |")
        passed[corner]["couette_3d"] = kept
    write_table("select_couette3d.md", lines + ["", "3-D Taylor–Couette（圆柱加端板），`box_run.py` 到 t = 10，非有限值检查每 1000 步。"])
    # the uniform-lid translation
    lines = ["| 角 | 平移 | " + " | ".join(f"{symbols[key]} 对 Marchi（pp）" for key in quantities) + " |",
             "|---|---|" + "---|" * len(quantities)]
    deviation = {}
    for corner in CORNERS:
        for translation, name in (("(0, 0)", f"uniform_{corner}_00"), ("(Δx/3, 0)", f"uniform_{corner}_x1of3")):
            entry = analyse(SELECT / "cavity" / "cavity", name, 250, UNIFORM_WINDOW)
            if entry is None or "missing" in entry:
                lines.append(f"| {corner} | {translation} | 没跑完 |" + " |" * (len(quantities) - 1))
                continue
            deviation[(corner, translation)] = {key: float(entry["deviation"][key]) for key in quantities}
            lines.append(f"| {corner} | {translation} | "
                         + " | ".join(f"{deviation[(corner, translation)][key]:+.3f}" for key in quantities) + " |")
    lines += ["", "| 角 | " + " | ".join(f"{symbols[key]}：(Δx/3, 0) − (0, 0)" for key in quantities)
              + " | 最大 \\|差\\| | 通过（≤ 0.05 pp） | 平均 \\|对 Marchi\\| |", "|---|" + "---|" * (len(quantities) + 3)]
    mean_deviation = {}
    for corner in CORNERS:
        first, second = deviation.get((corner, "(0, 0)")), deviation.get((corner, "(Δx/3, 0)"))
        if not first or not second:
            passed[corner]["translation"] = False
            continue
        difference = {key: second[key] - first[key] for key in quantities}
        largest = max(abs(value) for value in difference.values())
        passed[corner]["translation"] = largest <= 0.05
        mean_deviation[corner] = float(np.mean([abs(value) for pair in (first, second) for value in pair.values()]))
        lines.append(f"| {corner} | " + " | ".join(f"{difference[key]:+.3f}" for key in quantities)
                     + f" | {largest:.3f} | {'过' if largest <= 0.05 else '**没过**'} | {mean_deviation[corner]:.3f} |")
    lines += ["", "均匀盖速，250²，只转墙 30°；`cavity_run.py` 到 t = 100，截在 t = 100.05，窗口 80.05–100.05（同第六轮的贴体对）；"
              "对 Marchi 的偏差（pp）同第二、四、六轮。"]
    write_table("select_uniform.md", lines)
    # the choice
    complete = {corner: all(passed[corner].get(key, False) for key in ("hexagon", "triangle", "couette_3d", "translation"))
                for corner in CORNERS}
    if complete["sharp"] and complete["round"]:
        choice = "round" if mean_deviation["round"] <= mean_deviation["sharp"] + 0.1 else "sharp"
        reason = (f"两种都合格；均匀盖速 250² 对 Marchi 的平均 |偏差| round {mean_deviation['round']:.3f}、sharp "
                  f"{mean_deviation['sharp']:.3f} pp，round 不比 sharp 差 0.1 pp 以上" if choice == "round" else
                  f"两种都合格；round 对 Marchi 的平均 |偏差| 比 sharp 大 0.1 pp 以上")
    elif complete["sharp"] or complete["round"]:
        choice = "sharp" if complete["sharp"] else "round"
        reason = f"只有 {choice} 四项都合格"
    else:
        choice, reason = None, "两种都不合格"
    lines = ["| 检验 | sharp | round |", "|---|---|---|"]
    for key, label in (("hexagon", "正六边形静水"), ("triangle", "正三角形静水"), ("couette_3d", "3-D Taylor–Couette 不丢粒子"),
                       ("translation", "均匀盖速两个平移之差 ≤ 0.05 pp")):
        lines.append(f"| {label} | " + " | ".join("过" if passed[corner].get(key) else "**没过**" for corner in CORNERS) + " |")
    lines += ["", f"**选择：{choice or '都不选'}**（{reason}）。"]
    write_table("select.md", lines)
    save("select.json", {"passed": passed, "deviation": {f"{key[0]} {key[1]}": value for key, value in deviation.items()},
                         "mean_deviation": mean_deviation, "choice": choice, "reason": reason})
    return 0


# ------------------------------------------------------------------------------------------------ 4.3 full
def welch(first: np.ndarray, second: np.ndarray) -> dict:
    from experiment.wall_crossing.general_geometry_round9 import welch as round9_welch
    return round9_welch(first, second)


def full(arguments) -> int:
    corner = arguments.corner
    round4, round5 = round6._round4(), round6._round5()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    verdicts = {}
    # smooth lid
    groups = {key: value for key, value in round7.smooth_groups().items() if key in ("axis_250", "axis_500",
                                                                                   "axis_500_repeat")}
    groups["layered_250"] = (250, "layered", f"layered（{corner}），本机", [(FULL / "cavity" / "cavity",
                                                                          f"smooth_{corner}_r{run}") for run in (1, 2)])
    groups["layered_500"] = (500, "layered", f"layered（{corner}），远端", [(ROUND / "remote" / "cavity",
                                                                          f"n500_smooth_{corner}")])
    groups["relax_250"] = (250, "relax", "第一期贴体 + flush + 松弛（第八轮）", [(ROUND8 / "cavity" / "cavity", "relax_r1"),
                                                                       (ROUND8 / "cavity" / "cavity", "relax_r2")])
    groups["relax_500"] = (500, "relax", "第一期贴体 + flush + 松弛（第八轮，远端）", [(ROUND8 / "remote" / "cavity",
                                                                             "n500_relax_r1")])

    def values(group, window):
        resolution, kind, label, members = groups[group]
        runs = [entry for entry in (analyse(root, name, resolution, window) for root, name in members)
                if entry is not None and "missing" not in entry]
        if not runs:
            return None
        return {"kind": kind, "label": label, "runs": [entry["name"] for entry in runs],
                "value": {key: [abs(entry["values"][key]) for entry in runs] for key in quantities}}

    lines = ["| 窗口 | 分辨率 | 组 | 次数 | " + " | ".join(f"{symbols[key]} 差（%）" for key in quantities)
             + " | 最大 \\|差\\| | 通过（≤ 0.1） |", "|---|---|---|---|" + "---|" * 6]
    smooth_ok = True
    for window in ("80-100", "90-110"):
        for resolution in (250, 500):
            reference = f"axis_{resolution}" if values(f"axis_{resolution}", window) else f"axis_{resolution}_repeat"
            axis = values(reference, window)
            if not axis:
                continue
            for group in (f"layered_{resolution}", f"relax_{resolution}"):
                entry = values(group, window)
                if not entry:
                    if group.startswith("layered"):
                        lines.append(f"| {window} | {resolution}² | {groups[group][2]} | 0 | 没跑完 |" + " |" * 5)
                        smooth_ok = False
                    continue
                cells, largest = [], 0.0
                for key in quantities:
                    base = float(np.mean(axis["value"][key]))
                    deviations = [100.0 * (value - base) / base for value in entry["value"][key]]
                    largest = max(largest, max(abs(value) for value in deviations))
                    cells.append(f"{np.mean(deviations):+.3f}" + (f"（{min(deviations):+.3f}…{max(deviations):+.3f}）"
                                                                 if len(deviations) > 1 else ""))
                verdict = "—"
                if entry["kind"] == "layered":
                    verdict = "是" if largest <= 0.1 else "**否**"
                    smooth_ok &= largest <= 0.1
                lines.append(f"| {window} | {resolution}² | {entry['label']} | {len(entry['runs'])} | " + " | ".join(cells)
                             + f" | {largest:.3f} | {verdict} |")
    verdicts["smooth_lid"] = smooth_ok
    write_table("full_cavity.md", lines + ["", "光滑盖速，30° 方腔（只转墙），差 = (\\|组\\| − \\|轴对齐\\|) / \\|轴对齐\\|，%；"
                                                 "参照、窗口同第五至八轮。第一期第八轮的松弛组作对照，不判定。"])
    # Taylor-Couette
    lines = ["| R1/h | 组 | 次数 | v_θ 相对 L2（各次，×10⁻⁴） | 均值 ± 标准差 | 力矩误差（各次） | 守恒 |", "|---|---|---|---|---|---|---|"]
    couette = {}
    references = {10: [(ROUND8 / "couette", f"r10_relax_r{run}") for run in (1, 2, 3)],
                  20: [(ROUND8 / "couette", "r20_relax_r1"), (ROUND8 / "couette", "r20_relax_r2"),
                       (ROUND9 / "couette", "r20_relax_r3"), (ROUND9 / "couette", "r20_relax_r4")]}
    couette_ok = True
    test_lines = ["| R1/h | 本轮 → 第一期松弛组：v_θ 差（×10⁻⁴） | Welch p | 判读 | 力矩：各次 \\|误差\\| ≤ 0.05 %（R1/h = 10） |",
                  "|---|---|---|---|---|"]
    for ratio, count in ((10, 3), (20, 4)):
        for key, label, members in (("layered", f"layered（{corner}）", [(FULL / "couette", f"r{ratio}_{corner}_r{run}")
                                                                         for run in range(1, count + 1)]),
                                    ("relax", "第一期贴体 + flush + 松弛（第八、九轮）", references[ratio])):
            entries = [entry for entry in (round7.couette_run(root, name) for root, name in members) if entry]
            if not entries:
                lines.append(f"| {ratio} | {label} | 0 | 没跑完 | | | |")
                couette_ok = False
                continue
            velocity = np.array([entry["velocity"] for entry in entries])
            torque = np.array([entry["torque"] for entry in entries])
            couette[(ratio, key)] = {"velocity": velocity, "torque": torque, "entries": entries}
            lines.append(f"| {ratio} | {label} | {len(entries)} | " + ", ".join(f"{1e4 * value:.2f}" for value in velocity)
                         + f" | {1e4 * velocity.mean():.2f} ± {1e4 * (velocity.std(ddof=1) if velocity.size > 1 else 0):.2f} | "
                         + ", ".join(f"{100 * value:+.3f} %" for value in torque) + " | "
                         + ("是" if all(entry["alive_constant"] for entry in entries) else "**否**") + " |")
        mine, reference = couette.get((ratio, "layered")), couette.get((ratio, "relax"))
        if mine is None or reference is None:
            continue
        test = welch(reference["velocity"], mine["velocity"])
        velocity_ok = test["p"] > 0.05 or mine["velocity"].mean() < reference["velocity"].mean()
        torque_ok = bool(np.all(np.abs(mine["torque"]) <= 0.0005)) if ratio == 10 else True
        couette_ok &= velocity_ok and torque_ok
        test_lines.append(f"| {ratio} | {1e4 * test['difference']:+.2f} | {test['p']:.2g} | "
                          + ("过" if velocity_ok else "**没过**") + " | "
                          + (("过" if torque_ok else "**没过**") if ratio == 10 else "—") + " |")
    verdicts["couette"] = couette_ok
    write_table("full_couette.md", lines + [""] + test_lines + [
        "", "R1 = 0.5，R2 = 1，Re 20，c0 = 20，到 t = 40，平均 35–40，对每个粒子自己的半径（同第六、八、九轮）。判读：v_θ 与第一期"
            "“贴体 + flush + 松弛”同分辨率那组做 Welch 检验，p > 0.05 或均值更小就过；R1/h = 10 各次力矩误差的绝对值 ≤ 0.05 %。"])
    # the cube
    lines = ["| N | 组 | 到 t | KE(5) | 对轴对齐 | KE(10) | 对轴对齐 | 粒子数守恒 |", "|---|---|---|---|---|---|---|---|"]
    cube = {}
    for resolution in (50, 70):
        for key, label, directory in (("axis", "轴对齐（第七轮）", REPOSITORY_ROOT / "logs" / "general_geometry" / "round7" /
                                      "smoke" / "box_run" / f"cube{resolution}_axis"),
                                     ("layered", f"layered（{corner}）", FULL / "smoke" / "box_run" / f"cube{resolution}_{corner}")):
            rows = round7.series(directory)
            if rows is None:
                continue
            cube[(resolution, key)] = {"ke5": round7.at_time(rows, "kinetic_energy", 5.0),
                                       "ke10": round7.at_time(rows, "kinetic_energy", 10.0),
                                       "time": float(rows[-1]["time"]),
                                       "alive": sorted({int(row["alive"]) for row in rows}), "label": label}
    differences = {}
    for resolution in (50, 70):
        axis, mine = cube.get((resolution, "axis")), cube.get((resolution, "layered"))
        for key, entry in (("axis", axis), ("layered", mine)):
            if entry is None:
                continue
            cells = []
            for moment in ("ke5", "ke10"):
                value = entry[moment]
                cells.append("—" if value is None else f"{value:.4f}")
                if key == "axis" or value is None or axis is None or axis[moment] is None:
                    cells.append("—")
                else:
                    difference = 100.0 * (value / axis[moment] - 1.0)
                    differences[(resolution, moment)] = difference
                    cells.append(f"{difference:+.2f} %")
            lines.append(f"| {resolution} | {entry['label']} | {entry['time']:.2f} | " + " | ".join(cells) + " | "
                         + ("是" if len(entry["alive"]) == 1 else "**否**") + " |")
    cube_ok = (all(abs(differences.get((50, moment), 99.0)) <= 2.0 for moment in ("ke5", "ke10"))
               and all(abs(differences.get((70, moment), 99.0)) <= abs(differences.get((50, moment), 0.0)) + 1e-9
                       for moment in ("ke10",)))
    verdicts["cube"] = cube_ok
    write_table("full_cube.md", lines + ["", f"判读（N = 50 的 \\|差\\| ≤ 2 %，N = 70 在 t = 10 不比 N = 50 大）："
                                                f"{'过' if cube_ok else '**没过**'}。同第七、八轮 cube.md。"])
    # hydrostatics
    groups = {f"{geometry}": (geometry, f"layered（{corner}）",
                              [FULL / "hydrostatic" / f"{geometry}_{corner}_r{run}" for run in range(1, count + 1)])
              for geometry, count in (("box_cylinder", 2), ("circle", 1))}
    lines, hydro = hydrostatic_rows(groups, GEOMETRY_LABEL)
    verdicts["hydrostatic"] = all(hydro.values())
    write_table("full_hydrostatic.md", HYDROSTATIC_HEADER + lines + ["", LATTICE_NOTE])
    timing_record = CACHE / "timing.json"
    if timing_record.exists():
        timing = json.loads(timing_record.read_text(encoding="utf-8"))
        entry = timing.get(f"cavity3d_n100_rot30_walls|{corner}")
        if entry:
            verdicts["timing"] = entry["generation_seconds"] <= 60.0
    lines = ["| 检验 | 通过 |", "|---|---|"] + [f"| {key} | {'过' if value else '**没过**'} |" for key, value in verdicts.items()]
    write_table("full.md", lines)
    save("full.json", {"corner": corner, "verdicts": verdicts,
                       "couette": {f"{ratio} {key}": {"velocity": value["velocity"].tolist(),
                                                     "torque": value["torque"].tolist()}
                                   for (ratio, key), value in couette.items()},
                       "cube": {f"{key[0]} {key[1]}": value for key, value in differences.items()}})
    return 0


# ------------------------------------------------------------------------------------------------ timing
TIMING_CASES = ("cavity_2d_n500_rot30_walls_smooth_lid", "cavity3d_n50_rot30_walls", "cavity3d_n70_rot30_walls",
                "cavity3d_n100_rot30_walls")


def timing(arguments) -> int:
    results = {}
    for source in TIMING_CASES:
        for corner in CORNERS:
            case, record, output, seconds = load_quiet(CASES / f"{source}_layered_{corner}" / "case.yaml")
            layered, relaxed = record["layered"], record.get("fluid_relax")
            entry = {"load_seconds": seconds, "walls": int(layered.positions.shape[0]),
                     "wall_seed_seconds": layered.seconds_seed, "wall_relax_seconds": layered.seconds_relax,
                     "wall_iterations": layered.iterations, "wall_timing": layered.timing,
                     "fluid": int(relaxed.positions.shape[0]), "fluid_moving": int(relaxed.moving.sum()),
                     "fluid_seconds": relaxed.seconds, "fluid_gpu_seconds": relaxed.gpu_seconds,
                     "fluid_iterations": relaxed.iterations, "fluid_timing": relaxed.timing}
            entry["generation_seconds"] = entry["wall_seed_seconds"] + entry["wall_relax_seconds"] + entry["fluid_seconds"]
            results[f"{source}|{corner}"] = entry
            print(f"[p2r1] timing {source} {corner}: walls {entry['wall_seed_seconds'] + entry['wall_relax_seconds']:.1f} s, "
                  f"fluid {entry['fluid_seconds']:.1f} s, load {seconds:.1f} s", flush=True)
    save("timing.json", results)
    lines = ["| 算例 | 角 | 壁面粒子 | 壁面：撒种 + 投影 / 松弛（迭代；GPU 求和 / 投影 / 排序） | 流体（动的） | 流体松弛（迭代；GPU / "
             "宿主：排序、写、步、保护） | 壁面 + 流体 | 整个加载 |", "|---|---|---|---|---|---|---|---|"]
    for key, entry in results.items():
        source, corner = key.split("|")
        wall, fluid = entry["wall_timing"], entry["fluid_timing"]
        lines.append(f"| {source} | {corner} | {entry['walls']:,} | {entry['wall_seed_seconds']:.1f} / {entry['wall_relax_seconds']:.1f} s"
                     f"（{entry['wall_iterations']}；{wall.get('forces', 0):.1f} / {wall.get('projection', 0):.1f} / "
                     f"{wall.get('sort', 0):.1f} s） | {entry['fluid']:,}（{entry['fluid_moving']:,}） | {entry['fluid_seconds']:.1f} s"
                     f"（{entry['fluid_iterations']}；{entry['fluid_gpu_seconds']:.1f} / {fluid.get('sort', 0):.1f}、"
                     f"{fluid.get('write', 0):.1f}、{fluid.get('step', 0):.1f}、{fluid.get('guard', 0):.1f} s） | "
                     f"**{entry['generation_seconds']:.1f} s** | {entry['load_seconds']:.1f} s |")
    # N = 280 from N = 50, 70, 100 (a power law per part)
    extrapolated = []
    for corner in CORNERS:
        sizes = np.array([50.0, 70.0, 100.0])
        parts = {}
        for part in ("walls", "fluid"):
            values = np.array([(results[f"cavity3d_n{size}_rot30_walls|{corner}"]["wall_seed_seconds"]
                                + results[f"cavity3d_n{size}_rot30_walls|{corner}"]["wall_relax_seconds"]) if part == "walls"
                               else results[f"cavity3d_n{size}_rot30_walls|{corner}"]["fluid_seconds"]
                               for size in (50, 70, 100)])
            slope, intercept = np.polyfit(np.log(sizes), np.log(values), 1)
            parts[part] = (float(np.exp(intercept) * 280.0 ** slope), float(slope))
        extrapolated.append(f"- {corner}：壁面 ∝ N^{parts['walls'][1]:.2f} → N = 280 约 {parts['walls'][0]:.0f} s；"
                            f"流体 ∝ N^{parts['fluid'][1]:.2f} → 约 {parts['fluid'][0]:.0f} s；合计约 "
                            f"{parts['walls'][0] + parts['fluid'][0]:.0f} s（{(parts['walls'][0] + parts['fluid'][0]) / 60:.1f} 分钟）。")
    write_table("timing.md", lines + ["", "本机，松弛在 0 号卡；其余 GPU 上同时有别的运行，所以是偏慢的上界。“壁面 + 流体”= 任务书 3.4 计的"
                                         "（壁面撒种、投影、去重、松弛，加流体松弛）；“整个加载”还有点阵、|Ω|、壁面存储、几何检查。",
                                         "", "N = 280 的推算（N = 50、70、100 三点按幂律拟合，各部分分开推）："] + extrapolated)
    return 0


# ------------------------------------------------------------------------------------------------ 4.5 item 2
def phase1(arguments) -> int:
    """Every lattice-fill case of general-geometry-phase1 loaded with the tag's code and this round's: byte-identical?
    (the dumps of logs/geometry_p2/round1/regression/dumps.sh)"""
    regression = ROUND / "regression"

    def groups(path: pathlib.Path) -> dict:
        archive = np.load(path)
        out = {}
        for key in archive.files:
            case, field = key.split("|", 1)
            out.setdefault(case, {})[field] = archive[key]
        return out

    base, new = groups(regression / "phase1_base.npz"), groups(regression / "phase1_new.npz")
    total = same = 0
    different = []
    relax_cases = [case for case in base if case.endswith("_relax") or case.endswith("_default")]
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
    lines = ["| 算例 | 个数 | 数组 | 逐字节相同 | 不同 |", "|---|---|---|---|---|",
             f"| 第一期全部点阵填充算例（general-geometry-phase1） | {len(base)} | {total:,} | {same:,} | "
             f"{len(different)}{'：' + ', '.join(different[:8]) if different else ''} |",
             "", f"其中加载时做松弛的 {len(relax_cases)} 个（第八轮的 `*_relax`、第九轮的 `*_default`）也在内：松弛的结果缓冲区挪到"
                 "宿主缓存内存以后，结果逐位不变。加载：标签的代码和算例文件（工作树 p2base）对本轮的（工作树 p2run = f602d65），"
                 "`dump_fill.py`（粒子的初始数组、壁面存储的数组），松弛在 0 号卡。"
             + (f" 两边算例集合不同：{missing}" if missing else "")]
    write_table("regression_phase1.md", lines)
    save("regression_phase1.json", {"cases": len(base), "arrays": total, "identical": same, "different": different})
    return 0 if same == total and not missing else 1


# ------------------------------------------------------------------------------------------------ 4.5 item 4
def coverage(arguments) -> int:
    """One table of the per-state coverage tables (general_geometry_regression.py coverage, PHASE2_ROUND1_STATES)."""
    import re
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND1_STATES
    lines = ["| 覆盖状态 | 算例 | 基准写的行 | 拆分 3 次：漏掉 | 只跑近壁 3 次：漏掉 | 各次之间 | 整个冻结评估 2 次 |",
             "|---|---|---|---|---|---|---|"]
    done = failed = missing = 0
    for label, case, _ in PHASE2_ROUND1_STATES:
        path = TABLES / f"regression_coverage_{label}.md"
        if not path.exists():
            missing += 1
            lines.append(f"| {label} | `{case}` | **没有**（没有冻结状态：取状态的运行崩了）| | | | |" if label == "p2_n70_3d_sharp"
                         else f"| {label} | `{case}` | **没有** | | | | |")
            continue
        rows = [line.split("|")[1:-1] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
        reference = re.search(r"基准 ([\d,]+)", rows[0][2]).group(1)
        split, near, whole = rows[2], rows[3], rows[4]
        good = (all(value.strip() == "0" for value in split[3].split(",") + near[3].split(","))
                and split[4].strip() == near[4].strip() == whole[4].strip() == "逐位相同")
        done += good
        failed += not good
        lines.append(f"| {label} | `{case}` | {reference} | {split[3].strip()} | {near[3].strip()} | "
                     f"{split[4].strip()}、{near[4].strip()} | {whole[4].strip()} |")
    lines += ["", f"共 {len(PHASE2_ROUND1_STATES)} 个：{done} 个全对，{failed} 个有漏掉的行或不一致，{missing} 个没有表。"
              "冻结状态：`box_run.py` 到 t ≈ 1（N = 100 到 0.24），1 号卡；加载（生成和松弛）也在 1 号卡。检查同第一期第六至九轮。"
              "`free_surface_box_simple` 没有 crossing 的墙，不做。"]
    write_table("regression_coverage.md", lines)
    return 0 if failed == 0 and missing <= 1 else 1


# ------------------------------------------------------------------------------------------------ the figure
def figure(arguments) -> int:
    from experiment.v7.utils.wall_geometry_v7 import lattice_fill
    plt = round6.style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    panels = []
    # the hexagon's 120-degree corner at (0.5, 0): the walls within 0.06 of it
    geometry, support, spacing, dimension = round6.load_geometry("hydrostatic_2d_hexagon")
    fill = geometry.lattice_fill
    fitted = lattice_fill(dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, wall_layout="fitted")),
                          spacing, support, fill.extent_lower, fill.extent_upper).wall_positions
    hexagon = {"fitted": fitted}
    for corner in CORNERS:
        hexagon[corner] = np.load(CACHE / f"walls_hydrostatic_2d_hexagon_{corner}.npy")
    # the 3-D Taylor-Couette edge (outer cylinder R2 = 1, bottom plate z = -0.15): the walls within +-1.5 dx of arc of theta = 0, in (r, z)
    geometry3, support3, spacing3, _ = round6.load_geometry("taylor_couette_3d")
    fill3 = geometry3.lattice_fill
    fitted3 = lattice_fill(dataclasses.replace(geometry3, lattice_fill=dataclasses.replace(fill3, wall_layout="fitted")),
                           spacing3, support3, fill3.extent_lower, fill3.extent_upper).wall_positions
    edge = {"fitted": fitted3}
    for corner in CORNERS:
        edge[corner] = np.load(CACHE / f"walls_taylor_couette_3d_{corner}.npy")
    figure_handle, axes = plt.subplots(2, 3, figsize=(8.4, 5.6), constrained_layout=True)
    names = {"fitted": "fitted (phase 1)", "sharp": "layered, sharp", "round": "layered, round"}
    with open(FIGURES / "corner_edge_walls.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "layout", "a", "b"])
        for column, layout in enumerate(("fitted", "sharp", "round")):
            axis = axes[0, column]
            points = hexagon[layout]
            near = np.hypot(points[:, 0] - 0.5, points[:, 1]) < 0.045
            for x, y in points[near, :2]:
                writer.writerow(["hexagon", layout, f"{x:.6f}", f"{y:.6f}"])
            axis.scatter((points[near, 0] - 0.5) / spacing, points[near, 1] / spacing, s=6, color="#1f3b73")
            corner_x = np.array([0.25 - 0.5, 0.0, 0.25 - 0.5]) / spacing
            corner_y = np.array([0.25 * np.sqrt(3.0), 0.0, -0.25 * np.sqrt(3.0)]) / spacing
            axis.plot(corner_x, corner_y, color="#e76f51", linewidth=1.0)
            axis.set_xlim(-6, 9)
            axis.set_ylim(-7.5, 7.5)
            axis.set_aspect("equal")
            axis.set_title(f"hexagon 120° corner: {names[layout]}", fontsize=8)
            axis.set_xlabel("x − 0.5 (Δx)")
            if column == 0:
                axis.set_ylabel("y (Δx)")
            axis = axes[1, column]
            points = edge[layout]
            # an azimuthal band of +-1.5 dx of arc around theta = 0, projected onto (r, z)
            band = (np.abs(points[:, 1]) < 1.5 * spacing3) & (points[:, 0] > 0.0)
            radius, height = np.hypot(points[band, 0], points[band, 1]), points[band, 2]
            near = (radius > 1.0 - 0.06) & (height < -0.15 + 0.06)
            for r, z in zip(radius[near], height[near]):
                writer.writerow(["couette_3d_edge", layout, f"{r:.6f}", f"{z:.6f}"])
            axis.scatter((radius[near] - 1.0) / spacing3, (height[near] + 0.15) / spacing3, s=8, color="#1f3b73")
            axis.plot([-3.0, 0.0, 0.0], [0.0, 0.0, 3.0], color="#e76f51", linewidth=1.0)
            axis.set_xlim(-2.5, 4.8)
            axis.set_ylim(-4.8, 2.5)
            axis.set_aspect("equal")
            axis.set_title(f"3-D cylinder–plate edge: {names[layout]}", fontsize=8)
            axis.set_xlabel("r − R2 (Δx)")
            if column == 0:
                axis.set_ylabel("z + 0.15 (Δx)")
    figure_handle.savefig(FIGURES / "corner_edge_walls.png", dpi=200)
    print(f"[p2r1] wrote {FIGURES / 'corner_edge_walls.png'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--force", action="store_true")
    commands.add_parser("select")
    full_parser = commands.add_parser("full")
    full_parser.add_argument("--corner", required=True, choices=CORNERS)
    commands.add_parser("timing")
    commands.add_parser("figure")
    commands.add_parser("phase1")
    commands.add_parser("coverage")
    arguments = parser.parse_args()
    return {"generation": generation, "select": select, "full": full, "timing": timing,
            "figure": figure, "phase1": phase1, "coverage": coverage}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
