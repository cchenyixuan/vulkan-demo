"""
general_geometry_round7.py - round 7 of claude/general_geometry_report.md (第七轮): the hole fill of the fitted walls and
lattice_fill.fluid_fill. Tables in claude/general_geometry/round7/tables/, figures and their data in
claude/general_geometry/round7/.

    python -m experiment.wall_crossing.general_geometry_round7 generation   3.1: host-side checks of the generation
    python -m experiment.wall_crossing.general_geometry_round7 hydrostatic  3.2: the hydrostatic containers
    python -m experiment.wall_crossing.general_geometry_round7 cube         3.3: the turned 3-D cube, N = 50 and 70
    python -m experiment.wall_crossing.general_geometry_round7 cavity       3.4: the 30-degree cavity, smooth lid
    python -m experiment.wall_crossing.general_geometry_round7 couette      3.5: Taylor-Couette, c0 = 20
    python -m experiment.wall_crossing.general_geometry_round7 smoke        3.6: the 3-D Taylor-Couette smoke run

generation: per geometry, the fitted walls without and with the hole fill (lattice_fill.hole_fill false / true): the
walls put back, the largest gap of the wall band in the seam zone (outside two primitives or more: the corners, the
edges) and elsewhere (round 6's band sampling: spacing dx / 8 in 2-D, dx / 3 in 3-D), the smallest wall spacing
(overall and in the seam zone), and whether the walls with the hole fill are round 6's bit for bit; per fluid_fill:
N_f dx^d / |Omega|, the mass factor f, |Omega| (closed form, and against the chords).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import general_geometry_round6 as round6          # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "general_geometry" / "round7"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round7"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
ROUND6 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round6"

# label -> the fitted case (round 6's)
GEOMETRIES = {
    "正六边形（120° 角）": "hydrostatic_2d_hexagon_fitted",
    "正三角形（60° 角）": "hydrostatic_2d_triangle_fitted",
    "旋转方腔 30°，250²": "cavity_2d_n250_rot30_walls_smooth_lid_fitted",
    "旋转方腔 30°，500²": "cavity_2d_n500_rot30_walls_smooth_lid_fitted",
    "圆，流体在内": "hydrostatic_2d_circle_fitted",
    "盒中圆柱": "hydrostatic_2d_box_cylinder_fitted",
    "Taylor–Couette R1/h = 10": "taylor_couette_2d_r10_fitted",
    "Taylor–Couette R1/h = 20": "taylor_couette_2d_r20_fitted",
    "3-D 旋转立方体 N = 50": "cavity3d_n50_rot30_walls_fitted",
    "3-D 旋转立方体 N = 70": "cavity3d_n70_rot30_walls_fitted",
    "3-D 球，流体在内": "hydrostatic_3d_sphere_fitted",
    "3-D 圆柱（Taylor–Couette，带端板）": "taylor_couette_3d_fitted",
}


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def load_case(case: str):
    return round6.load_geometry(case)


# ------------------------------------------------------------------------------------------------ 3.1 generation
def generation_one(case: str) -> dict:
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import _calibrate_particle_volume
    from experiment.v7.utils.wall_geometry_v7 import (FLUID_FILLS, GEOMETRY_TOLERANCE, fitted_layer_count,
                                                      fluid_fill_factor, lattice_fill, length_scale, membership,
                                                      region_volume, region_volume_exact)
    geometry, support, spacing, dimension = load_case(case)
    fill = geometry.lattice_fill
    lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
    scale = length_scale(geometry, lower, upper)
    tolerance = GEOMETRY_TOLERANCE * scale
    volume = _calibrate_particle_volume(support, 0.5 * spacing, dimension, "grid")
    layers = fitted_layer_count(spacing, support)
    depth = (layers - 0.5) * spacing
    samples, _, sample_outside = round6.band_samples(geometry, lower, upper, depth,
                                                     spacing / (8.0 if dimension == 2 else 3.0), scale, support)
    seam_samples = sample_outside >= 2
    out = {"case": case, "dimension": dimension, "spacing": spacing, "support": support, "volume_over_cell":
           volume / spacing ** dimension, "seam_samples": int(seam_samples.sum()), "hole_fill": {}}
    walls_by_setting = {}
    for hole_fill in (False, True):
        setting = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, hole_fill=hole_fill,
                                                                                 fluid_fill="standoff"))
        started = time.perf_counter()
        filled = lattice_fill(setting, spacing, support, lower, upper)
        seconds = time.perf_counter() - started
        walls = filled.wall_positions.astype(np.float64)
        walls_by_setting[hole_fill] = filled.wall_positions
        tree = cKDTree(walls[:, :dimension])
        nearest, _ = tree.query(walls[:, :dimension], k=2)
        outside = (membership(setting, walls) < -tolerance).sum(axis=1)
        seam_walls = outside >= 2
        gap, _ = tree.query(samples[:, :dimension])
        restored = filled.fitted.restored
        restored_rows = np.arange(walls.shape[0] - restored, walls.shape[0])
        out["hole_fill"][str(hole_fill)] = {
            "walls": int(walls.shape[0]), "restored": int(restored), "seconds": seconds,
            "spacing_minimum": float(nearest[:, 1].min() / spacing),
            "seam_spacing_minimum": float(nearest[seam_walls, 1].min() / spacing) if seam_walls.any() else None,
            "restored_spacing_minimum": (float(nearest[restored_rows, 1].min() / spacing) if restored else None),
            "gap_seam_maximum": float(gap[seam_samples].max() / spacing) if seam_samples.any() else None,
            "gap_away_maximum": float(gap[~seam_samples].max() / spacing),
            "close_pairs": int(tree.query_pairs(0.75 * spacing, output_type="ndarray").shape[0])}
        print(f"[round7] {case} hole_fill {hole_fill}: {walls.shape[0]:,} walls ({restored} put back), seam gap "
              f"{out['hole_fill'][str(hole_fill)]['gap_seam_maximum']}, min spacing "
              f"{out['hole_fill'][str(hole_fill)]['spacing_minimum']:.3f}", flush=True)
    off, on = walls_by_setting[False], walls_by_setting[True]
    out["identical_to_round6"] = bool(off.shape == on.shape and off.tobytes() == on.tobytes())
    out["round6_prefix"] = bool(np.array_equal(on[:off.shape[0]], off))
    # |Omega| and the fluid fills
    started = time.perf_counter()
    exact = region_volume_exact(geometry, lower, upper)
    exact_seconds = time.perf_counter() - started
    chords = region_volume(geometry, lower, upper)
    out["region"] = {"value": exact[0], "method": exact[1], "relative_error": exact[2], "seconds": exact_seconds,
                     "chords": chords[0], "chords_change": chords[1]}
    out["fluid_fill"] = {}
    for mode in FLUID_FILLS:
        setting = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, fluid_fill=mode))
        filled = lattice_fill(setting, spacing, support, lower, upper)
        try:
            record = fluid_fill_factor(setting, filled.fluid_positions, spacing, support, lower, upper)
            out["fluid_fill"][mode] = {"fluid": record.fluid_count, "ratio": record.lattice_ratio,
                                       "factor": record.factor, "refused": None}
        except ValueError as error:
            out["fluid_fill"][mode] = {"fluid": int(filled.fluid_positions.shape[0]), "refused": str(error)}
    return out


def generation(arguments) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, case in GEOMETRIES.items():
        cached = CACHE / f"generation_{case}.json"
        if cached.exists() and not arguments.force:
            results[label] = json.loads(cached.read_text(encoding="utf-8"))
            continue
        results[label] = generation_one(case)
        cached.write_text(json.dumps(results[label], indent=1), encoding="utf-8")

    def optional(value, form="{:.3f}"):
        return "—" if value is None else form.format(value)

    lines = ["| 几何 | 壁面粒子（补洞前 → 后） | 补回 | 缝区最大空隙 / Δx（前 → 后） | 缝区以外 | 最小间距 / Δx（前 → 后） | "
             "缝区最小间距 / Δx（前 → 后） | 补回的点离最近壁面 / Δx（最小） | < 0.75Δx 的壁面对（前 → 后） | "
             "与第六轮逐位相同 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        before, after = entry["hole_fill"]["False"], entry["hole_fill"]["True"]
        lines.append(
            f"| {label} | {before['walls']:,} → {after['walls']:,} | {after['restored']:,} | "
            f"{optional(before['gap_seam_maximum'])} → {optional(after['gap_seam_maximum'])} | "
            f"{before['gap_away_maximum']:.3f} → {after['gap_away_maximum']:.3f} | "
            f"{before['spacing_minimum']:.3f} → {after['spacing_minimum']:.3f} | "
            f"{optional(before['seam_spacing_minimum'])} → {optional(after['seam_spacing_minimum'])} | "
            f"{optional(after['restored_spacing_minimum'])} | {before['close_pairs']:,} → {after['close_pairs']:,} | "
            + ("是" if entry["identical_to_round6"] else "否（前 " + f"{before['walls']:,} 行相同" * entry["round6_prefix"] + "）")
            + " |")
    lines += ["", "贴体壁面，`hole_fill: false`（= 第六轮）和 `true`（本轮默认）。壁面带、缝区同第六轮 seams.md：Ω 外、到 Ω 的距离 "
              "≤ (K − ½)Δx 的区域，用 Δx/8（2-D）、Δx/3（3-D）的网格采样；空隙 = 采样点到最近壁面粒子的距离；缝区 = 带里在两个"
              "以上图元外面的部分（凹角外、棱外）。规则正方形点阵的最大空隙 √2/2 = 0.707Δx，立方点阵 √3/2 = 0.866Δx。“与第六轮"
              "逐位相同”：补洞前后的壁面位置数组逐字节相同（补洞前就是第六轮的生成，回归 3.7 第 2 项另对 bbb7587 的代码核对过）。"]
    write_table("generation.md", lines)

    lines = ["| 几何 | V / Δx^d | \\|Ω\\| | 算法 | 估计相对误差 | 弦线法（第六轮加载器打印的） | 闭式对弦线 | "
             "standoff：N_f Δx^d / \\|Ω\\| | standoff_scaled：质量倍数 f | flush：N_f Δx^d / \\|Ω\\| | flush：f |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        region = entry["region"]
        fills = entry["fluid_fill"]

        def cell(mode, key, form):
            value = fills[mode]
            return "拒绝" if value.get("refused") else form.format(value[key])
        lines.append(f"| {label} | {entry['volume_over_cell']:.6f} | {region['value']:.10g} | {region['method']} | "
                     f"{region['relative_error']:.0e} | {region['chords']:.10g}（± {region['chords_change']:.1e}） | "
                     f"{(region['chords'] - region['value']) / region['value']:+.2e} | "
                     f"{cell('standoff', 'ratio', '{:.5f}')} | {cell('standoff_scaled', 'factor', '{:.5f}')} | "
                     f"{cell('flush', 'ratio', '{:.5f}')} | {cell('flush', 'factor', '{:.5f}')} |")
    lines += ["", "\\|Ω\\|：`wall_geometry_v7.region_volume_exact`（闭式：多边形用平面裁剪加鞋带公式，多面体用 scipy 的半空间交加"
              "凸包体积，圆、球、带端板的圆柱用解析式，再减去整个落在里面的固体圆、球、同轴圆柱；都不适用时用弦线法，加密到三种采样"
              "相差 ≤ 1e−6）。弦线法一列是第六轮加载器打印用的 `region_volume`（x 向精确弦长，y、z 中点法），括号里是它自己的"
              "误差估计（对线数减半的变化），在多边形的水平边上会低估（正六边形 5.7e−5 对估计 2e−16）。V / Δx^d：算例的标定体积"
              "（1 / Σ W，不含自身）对 Δx^d；求解器的体积约束量的是 Σ m/ρ，所以 scaled、flush 的目标 Σ m/ρ0 = \\|Ω\\| V / Δx^d。"
              "f = \\|Ω\\| / (N_f Δx^d)：standoff_scaled 用 standoff 的 N_f，flush 用 flush 的 N_f；standoff 时 f = 1。"]
    write_table("fluid_fill.md", lines)
    (CACHE / "generation.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    generation_figure()
    return 0


def generation_figure() -> None:
    """Corner zooms (hexagon 120°, triangle 60°): the fitted walls without (top) and with (bottom) the hole fill, the
    walls put back marked; the fluid of standoff (light) and the points flush adds (ringed)."""
    from experiment.v7.utils.wall_geometry_v7 import lattice_fill
    plt = round6.style()
    zooms = (("hydrostatic_2d_hexagon_fitted", "hexagon, 120° corner"),
             ("hydrostatic_2d_triangle_fitted", "triangle, 60° corner"))
    figure, axes = plt.subplots(2, len(zooms), figsize=(4.6, 4.4), constrained_layout=True)
    rows = []
    for column, (case, title) in enumerate(zooms):
        geometry, support, spacing, dimension = load_case(case)
        fill = geometry.lattice_fill
        corner = round6.corner_point(case, geometry)
        half = 5.0 * spacing
        flush = lattice_fill(dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, fluid_fill="flush")),
                             spacing, support, fill.extent_lower, fill.extent_upper).fluid_positions
        for row, hole_fill in enumerate((False, True)):
            setting = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, hole_fill=hole_fill))
            filled = lattice_fill(setting, spacing, support, fill.extent_lower, fill.extent_upper)
            restored = filled.fitted.restored
            walls = filled.wall_positions
            kept, put_back = walls[:walls.shape[0] - restored], walls[walls.shape[0] - restored:]
            axis = axes[row, column]
            standoff_keys = {tuple(np.round(point[:2] / spacing, 6)) for point in filled.fluid_positions}
            added = np.array([point for point in flush if tuple(np.round(point[:2] / spacing, 6)) not in standoff_keys])
            for kind, positions, colour, size, edge in (("fluid", filled.fluid_positions, "#9ecae1", 4.0, None),
                                                        ("flush_added", added, "none", 9.0, "#2a9d8f"),
                                                        ("wall", kept, "#1f3b73", 6.0, None),
                                                        ("wall_put_back", put_back, "#e76f51", 16.0, None)):
                if positions.size == 0:
                    continue
                near = (np.abs(positions[:, :2] - corner[:2]) <= half).all(axis=1)
                if edge:
                    axis.scatter(positions[near, 0], positions[near, 1], s=size, facecolors="none", edgecolors=edge,
                                 linewidths=0.7)
                else:
                    axis.scatter(positions[near, 0], positions[near, 1], s=size, color=colour, linewidths=0)
                for x, y in positions[near, :2]:
                    rows.append([case, hole_fill, kind, f"{x:.9f}", f"{y:.9f}"])
            round6.draw_boundary(axis, geometry, corner, half)
            axis.set_xlim(corner[0] - half, corner[0] + half)
            axis.set_ylim(corner[1] - half, corner[1] + half)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(title, fontsize=7)
            if column == 0:
                axis.set_ylabel("hole fill " + ("on (round 7)" if hole_fill else "off (round 6)"), fontsize=7)
    figure.savefig(FIGURES / "hole_fill.png", dpi=220)
    with open(FIGURES / "hole_fill.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "hole_fill", "kind", "x", "y"])
        writer.writerows(rows)


# ------------------------------------------------------------------------------------------------ 3.2 hydrostatic
HYDROSTATIC = ROUND / "hydrostatic"
HYDROSTATIC_GEOMETRIES = {"hexagon": ("正六边形", 3), "triangle": ("正三角形", 2), "box_cylinder": ("盒中圆柱", 2),
                          "circle": ("圆（流体在内）", 1)}
# round 6's runs (lattice walls; fitted without the hole fill) for the comparison
ROUND6_HYDROSTATIC = {"lattice": ("lattice", "lattice_r2"), "fitted": ("fitted", "fitted_r2")}


def hydrostatic_summary(path: pathlib.Path) -> dict | None:
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("failed"):
        return {"failed": True, "time": summary.get("time")}
    tail, final = summary["last_fifth"], summary["final"]
    return {"failed": False, "time": summary["time"], "max": tail["speed_maximum_over_scale"],
            "rms": tail["speed_root_mean_square_over_scale"], "pressure": final["pressure_error_root_mean_square_over_scale"],
            "level": final.get("pressure_level_over_scale"),
            "wall_distance": summary["whole_run"]["wall_distance_minimum_over_spacing"],
            "fallbacks": summary["whole_run"]["gradient_fallbacks"]}


def hydrostatic(arguments) -> int:
    lines = ["| 容器 | 布置 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 中位数 | 对点阵中位数 | \\|v\\| rms（各次） | 中位数 | "
             "对点阵中位数 | 压力误差 rms / ρgH（中位数） | 压力电平 / ρgH（中位数） | 离墙最小距离 / Δx（全程最小） | 跑完 | 通过 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for geometry, (label, _) in HYDROSTATIC_GEOMETRIES.items():
        groups = []
        for layout, names in ROUND6_HYDROSTATIC.items():
            runs = [hydrostatic_summary(ROUND6 / "hydrostatic" / f"{geometry}_{name}" / "summary.json") for name in names]
            groups.append((f"round6_{layout}", {"lattice": "点阵（第六轮）", "fitted": "贴体，不补洞（第六轮）"}[layout], runs))
        for mode, mode_label in (("scaled", "贴体 + 补洞 + standoff_scaled"),
                                 ("flush", "贴体 + 补洞 + flush（任务书外）"),
                                 ("fitted_holefill", "贴体 + 补洞 + standoff（任务书外）")):
            runs = [hydrostatic_summary(HYDROSTATIC / f"{geometry}_{mode}_r{index}" / "summary.json")
                    for index in (1, 2, 3)]
            groups.append((mode, mode_label, runs))
        lattice = [run for run in groups[0][2] if run and not run["failed"]]
        lattice_max = float(np.median([run["max"] for run in lattice])) if lattice else None
        lattice_rms = float(np.median([run["rms"] for run in lattice])) if lattice else None
        for key, group_label, runs in groups:
            present = [run for run in runs if run is not None]
            if not present:
                continue
            done = [run for run in present if not run["failed"]]
            entry = {"runs": present}
            if done:
                entry.update({"max_median": float(np.median([run["max"] for run in done])),
                              "rms_median": float(np.median([run["rms"] for run in done])),
                              "pressure_median": float(np.median([run["pressure"] for run in done])),
                              "level_median": (float(np.median([run["level"] for run in done]))
                                               if all(run["level"] is not None for run in done) else None)})
            results[f"{geometry}_{key}"] = entry
            ratio_max = entry["max_median"] / lattice_max if done and lattice_max else None
            ratio_rms = entry["rms_median"] / lattice_rms if done and lattice_rms else None
            verdict = "—" if key.startswith("round6_lattice") or ratio_max is None else ("是" if ratio_max <= 1.5 else "**否**")
            lines.append(
                f"| {label} | {group_label} | {len(present)} | "
                + ", ".join("崩溃" if run["failed"] else f"{run['max']:.2e}" for run in present) + " | "
                + (f"{entry['max_median']:.2e}" if done else "—") + " | "
                + ("—" if ratio_max is None else f"{ratio_max:.2f}×") + " | "
                + ", ".join("—" if run["failed"] else f"{run['rms']:.2e}" for run in present) + " | "
                + (f"{entry['rms_median']:.2e}" if done else "—") + " | "
                + ("—" if ratio_rms is None else f"{ratio_rms:.2f}×") + " | "
                + (f"{entry['pressure_median']:.2e}" if done else "—") + " | "
                + ("—" if not done or entry["level_median"] is None else f"{entry['level_median']:+.3f}") + " | "
                + (f"{min(run['wall_distance'] for run in done):+.3f}" if done else "—") + " | "
                + ("是" if len(done) == len(present) else f"{len(done)} / {len(present)}") + f" | {verdict} |")
    lines += ["", "|g| = 10，Δx 0.004，h = 0.02，c0 = 100，从静止到 t = 10（`hydrostatic.py`）；速度以 √(gH) 为单位，最大、rms 取"
              "末 1/5 段（t = 8–10）。“对点阵中位数”= 本组中位数 / 第六轮点阵的中位数（点阵：六边形、盒中圆柱 2 次——盒中圆柱"
              "那 2 次有 1 次在 t = 1.86 崩溃，只用跑完的那次；三角形、圆 1 次）。通过（任务书 3.2）：最大速度中位数 ≤ 点阵的 1.5 倍；"
              "flush 一组是任务书之外多跑的，不参加判定。压力电平：中心处的压力减去 ρg(高度) 的平均，对 ρgH，体积约束的目标定它。"]
    write_table("hydrostatic.md", lines)
    (CACHE / "hydrostatic.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ 3.3 the 3-D cube
SMOKE = ROUND / "smoke" / "box_run"
CUBE_RUNS = {   # name -> (N, label, root, case)
    "cube50_axis": (50, "轴对齐", SMOKE, "cavity3d_n50_box_half_spaces"),
    "cube_lattice": (50, "点阵（第六轮，到 t = 5）", ROUND6 / "smoke" / "box_run", "cavity3d_n50_rot30_walls"),
    "cube_fitted": (50, "贴体 + standoff（第六轮，到 t = 5）", ROUND6 / "smoke" / "box_run", "cavity3d_n50_rot30_walls_fitted"),
    "cube50_scaled": (50, "贴体 + 补洞 + standoff_scaled", SMOKE, "cavity3d_n50_rot30_walls_fitted_scaled"),
    "cube50_flush": (50, "贴体 + 补洞 + flush", SMOKE, "cavity3d_n50_rot30_walls_fitted_flush"),
    "cube70_axis": (70, "轴对齐", SMOKE, "cavity3d_n70_box_half_spaces"),
    "cube70_scaled": (70, "贴体 + 补洞 + standoff_scaled", SMOKE, "cavity3d_n70_rot30_walls_fitted_scaled"),
    "cube70_flush": (70, "贴体 + 补洞 + flush", SMOKE, "cavity3d_n70_rot30_walls_fitted_flush"),
}


def series(directory: pathlib.Path) -> list | None:
    path = directory / "series.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def at_time(rows: list, key: str, moment: float):
    times = np.array([float(row["time"]) for row in rows])
    values = np.array([float(row[key]) for row in rows])
    if moment > times.max() + 1e-9 or moment < times.min() - 1e-9:
        return None
    return float(np.interp(moment, times, values))


def near_wall_state(case: str, positions: np.ndarray, count_reference: int | None = None) -> dict:
    """The fluid's distances to the wall (sigma, from the primitives) at one moment: the first Delta-x strip's fill
    (the particles with 0 <= sigma < dx, times the mean volume per particle |Omega| / N_f, over the strip's volume
    |Omega| - |Omega shrunk by dx|; 1 = the axis-aligned lattice's first layer), the median and 5th percentile of sigma
    over sigma < 1.5 dx, the share closer than dx / 4, and any outside the region."""
    from experiment.v7.utils.wall_geometry_v7 import length_scale, region_volume_exact, signed_distance
    geometry, support, spacing, dimension = load_case(case)
    if geometry.lattice_fill is not None:
        lower, upper = np.asarray(geometry.lattice_fill.extent_lower), np.asarray(geometry.lattice_fill.extent_upper)
    else:
        lower, upper = positions.min(axis=0) - 2 * support, positions.max(axis=0) + 2 * support
    scale = length_scale(geometry, lower, upper)
    sigma = signed_distance(geometry, positions.astype(np.float64), reach=support, scale=scale) / spacing
    region = region_volume_exact(geometry, lower, upper)[0]
    shrunk = dataclasses.replace(geometry, primitives=tuple(dataclasses.replace(
        primitive, point=tuple(np.asarray(primitive.point) + spacing * np.asarray(primitive.direction)))
        for primitive in geometry.primitives))
    strip = region - region_volume_exact(shrunk, lower, upper)[0]
    mean_volume = region / positions.shape[0]
    near = sigma < 1.5
    return {"fill": float(((sigma >= 0.0) & (sigma < 1.0)).sum() * mean_volume / strip),
            "median": float(np.median(sigma[near])), "p5": float(np.percentile(sigma[near], 5)),
            "close": float((sigma[near] < 0.25).mean()), "outside": int((sigma < 0.0).sum()),
            "histogram": np.histogram(sigma, bins=np.linspace(-0.25, 2.0, 91))[0].tolist()}


def frame_at(directory: pathlib.Path, moment: float, timestep: float):
    best, best_gap = None, None
    for path in sorted((directory / "frames").glob("f*.npz")):
        gap = abs(int(path.stem[1:]) * timestep - moment)
        if best_gap is None or gap < best_gap:
            best, best_gap = path, gap
    if best is None or best_gap > 0.25:      # frames at multiples of the defrag cadence (N = 50: 0.96, 4.80)
        return None, None
    with np.load(best) as archive:
        return archive["positions"].astype(np.float64), int(best.stem[1:]) * timestep


def cube(arguments) -> int:
    results = {}
    for name, (resolution, label, root, case) in CUBE_RUNS.items():
        rows = series(root / name)
        if rows is None:
            continue
        summary_path = root / name / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        entry = {"resolution": resolution, "label": label, "time": float(rows[-1]["time"]),
                 "ke5": at_time(rows, "kinetic_energy", 5.0), "ke10": at_time(rows, "kinetic_energy", 10.0),
                 "alive": sorted({int(row["alive"]) for row in rows}),
                 "speed_maximum": max(float(row["speed_maximum"]) for row in rows),
                 "speed_maximum_after_1": max(float(row["speed_maximum"]) for row in rows if float(row["time"]) >= 1.0),
                 "overflow": max(int(row["overflow"]) for row in rows),
                 "fallbacks": max(int(row["gradient_fallbacks"]) for row in rows),
                 "outside_max": max(int(row["outside_box_count"]) for row in rows),
                 "ke_curve": [(float(row["time"]), float(row["kinetic_energy"])) for row in rows]}
        timestep = float(rows[1]["time"]) / int(rows[1]["step"]) if len(rows) > 1 else None
        entry["near_wall"] = {}
        for moment in (0.0, 1.0, 5.0):
            positions, actual = frame_at(root / name, moment, timestep) if timestep else (None, None)
            if positions is not None:
                entry["near_wall"][str(moment)] = dict(near_wall_state(case, positions), time=actual)
        results[name] = entry
        print(f"[round7] {name}: t = {entry['time']:.2f}, KE(5) {entry['ke5']}, KE(10) {entry['ke10']}", flush=True)
    lines = ["| N | 运行 | t | KE(t = 5) | 对轴对齐 | KE(t = 10) | 对轴对齐 | 粒子数守恒 | 最大速度（全程 / t ≥ 1） | "
             "溢出、回退 | 区域外（最多） |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, entry in results.items():
        axis = results.get(f"cube{entry['resolution']}_axis")
        cells = []
        for key in ("ke5", "ke10"):
            value = entry[key]
            base = axis[key] if axis else None
            cells.append("—" if value is None else f"{value:.4f}")
            cells.append("—（参照）" if name.endswith("_axis") else
                         ("—" if value is None or base is None else f"**{100 * (value / base - 1):+.2f} %**"))
        lines.append(f"| {entry['resolution']} | {entry['label']} | {entry['time']:.2f} | " + " | ".join(cells) + " | "
                     f"{'是' if len(entry['alive']) == 1 else '否'} | {entry['speed_maximum']:.3f} / "
                     f"{entry['speed_maximum_after_1']:.3f} | {entry['overflow']}、{entry['fallbacks']} | "
                     f"{entry['outside_max']} |")
    lines += ["", "3-D 立方腔 Re 1000（N = 50：盒子 [−0.51, 0.51]³，Δx 0.02；N = 70：[−a, a]³，a = 0.5 + Δx/2，Δx = 1/70；h = 4Δx，"
              "c0 = 100），墙绕 (1, 1, 1)/√3 转 30°、流体点阵不转；`box_run.py` 单卡，从静止到 t = 10。动能 KE = Σ ½ m v²（各粒子"
              "自己的质量：scaled 的流体质量 × f，flush × f），在 t = 5、10 处对采样线性插值；“对轴对齐”= KE / KE(同 N 的轴对齐) − 1。"
              "轴对齐 = 一般路径上的轴对齐盒子（`cavity3d_n{50,70}_box_half_spaces`，主系列的 OBJ 粒子）。第六轮的两次只到 t = 5.04，"
              "按任务书直接用、不重跑。通过（任务书 3.3）：N = 50 时 |差| ≤ 2 %，并且 N = 70 的 |差| 比 N = 50 小。"]
    write_table("cube.md", lines)
    lines = ["| N | 运行 | t | 第一层 Δx 带的填充率 | σ < 1.5Δx：中位数 / Δx | p5 | < 0.25Δx 的比例 | 区域外 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, entry in results.items():
        for moment, state in entry["near_wall"].items():
            lines.append(f"| {entry['resolution']} | {entry['label']} | {state['time']:.2f} | {state['fill']:.3f} | "
                         f"{state['median']:.3f} | {state['p5']:.3f} | {100 * state['close']:.2f} % | {state['outside']} |")
    lines += ["", "σ：流体粒子到墙的距离（由图元算）。填充率 = 0 ≤ σ < Δx 的粒子数 × 每个粒子的平均体积 \\|Ω\\| / N_f ÷ 这条带的体积 "
              "\\|Ω\\| − \\|Ω 往里缩 Δx\\|：轴对齐点阵的第一层（σ = 0.5Δx）正好是 1，流体点阵被斜墙切开、σ < 0.5Δx 留空时约 0.5。"
              "t = 0 是 box_run 的第 0 步帧（加载后的初始粒子）。"]
    write_table("cube_near_wall.md", lines)
    (CACHE / "cube.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    cube_figure(results)
    return 0


def cube_figure(results: dict) -> None:
    plt = round6.style()
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), constrained_layout=True)
    palette = {"axis": "#9a9a9a", "lattice": "#1f3b73", "fitted": "#8e5ea2", "scaled": "#e76f51", "flush": "#2a9d8f"}
    with open(FIGURES / "cube_kinetic_energy.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "N", "time", "kinetic_energy"])
        for axis, resolution in zip(axes[:2], (50, 70)):
            for name, entry in results.items():
                if entry["resolution"] != resolution:
                    continue
                kind = name.split("_")[-1]
                curve = np.array(entry["ke_curve"])
                for moment, value in curve:
                    writer.writerow([name, resolution, f"{moment:.4f}", f"{value:.6g}"])
                axis.plot(curve[:, 0], curve[:, 1], color=palette.get(kind, "0.3"), linewidth=1.0,
                          linestyle="--" if name.startswith("cube_") else "-",
                          label={"axis": "axis-aligned", "lattice": "lattice walls (round 6)",
                                 "fitted": "fitted, standoff (round 6)", "scaled": "fitted + standoff_scaled",
                                 "flush": "fitted + flush"}.get(kind, name))
            axis.set_title(f"3-D cube, walls turned 30°, N = {resolution}", fontsize=8)
            axis.set_xlabel("t")
            axis.set_xlim(0, 10)
            axis.grid(color="0.93", linewidth=0.5)
        axes[0].set_ylabel("kinetic energy Σ ½ m v²")
        axes[0].legend(fontsize=6)
    edges = np.linspace(-0.25, 2.0, 91)
    with open(FIGURES / "cube_first_layer.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "time", "bin_low_over_dx", "bin_high_over_dx", "count"])
        for name, style_ in (("cube50_axis", ("axis", "-")), ("cube50_scaled", ("scaled", "-")),
                             ("cube50_flush", ("flush", "-"))):
            entry = results.get(name)
            if not entry:
                continue
            for moment, line in (("0.0", ":"), ("5.0", "-")):
                state = entry["near_wall"].get(moment)
                if not state:
                    continue
                counts = np.asarray(state["histogram"])
                for low, high, value in zip(edges[:-1], edges[1:], counts):
                    writer.writerow([name, moment, f"{low:.4f}", f"{high:.4f}", int(value)])
                axes[2].step(edges[:-1], counts, where="post", color=palette[style_[0]], linewidth=0.9, linestyle=line,
                             label=f"{name.split('_')[1]}, t = {float(moment):g}")
    axes[2].set_xlim(-0.25, 2.0)
    axes[2].set_title("fluid near the walls, N = 50", fontsize=8)
    axes[2].set_xlabel("distance to the wall σ / dx")
    axes[2].set_ylabel("particles per bin (dx / 40)")
    axes[2].legend(fontsize=6)
    figure.savefig(FIGURES / "cube.png", dpi=200)


# ------------------------------------------------------------------------------------------------ 3.4 the cavity
LOCAL = ROUND / "cavity" / "cavity"


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    """round 5's analyse; this round's runs are cached in this round's run_analysis (round 6's wrapper does round 6's)."""
    round5 = round6._round5()
    if "round7" not in str(root):
        return round6.analyse(root, name, resolution, window)
    saved = round5.CACHE
    round5.CACHE = CACHE
    try:
        return round5.analyse(root, name, resolution, window)
    finally:
        round5.CACHE = saved


def smooth_groups() -> dict:
    round4 = round6._round4()
    round5 = round6._round5()
    return {
        "axis_250": (250, "axis", "轴对齐（第四轮）", [(round4.LOCAL, "box_smooth_r1"), (round4.LOCAL, "box_smooth_r2")]),
        "fitted_250": (250, "fitted", "贴体 + standoff（第六轮）",
                       [(round6.LOCAL, "fitted_smooth_r1"), (round6.LOCAL, "fitted_smooth_r2")]),
        "scaled_250": (250, "scaled", "贴体 + 补洞 + standoff_scaled（本轮）", [(LOCAL, "scaled_r1"), (LOCAL, "scaled_r2")]),
        "flush_250": (250, "flush", "贴体 + 补洞 + flush（本轮）", [(LOCAL, "flush_r1")]),
        "cut_cut_250": (250, "cut_cut", "点阵（只转墙，第四轮）",
                        [(round4.LOCAL, "walls_smooth_r1"), (round4.LOCAL, "walls_smooth_r2")]),
        "axis_500": (500, "axis", "轴对齐（第四轮）", [(round4.REMOTE, "n500_box_smooth_r1")]),
        "axis_500_repeat": (500, "axis", "轴对齐（第五轮重跑）", [(round5.EXTRA, "n500_box_smooth_r2")]),
        "fitted_500": (500, "fitted", "贴体 + standoff（第六轮，远端）", [(round6.REMOTE, "n500_fitted_smooth_r1")]),
        "scaled_500": (500, "scaled", "贴体 + 补洞 + standoff_scaled（本轮，本机）", [(LOCAL, "n500_scaled_r1")]),
        "flush_500": (500, "flush", "贴体 + 补洞 + flush（本轮，任务书外，本机）", [(LOCAL, "n500_flush_r1")]),
        "cut_cut_500": (500, "cut_cut", "点阵（只转墙，第四轮）", [(round4.REMOTE, "n500_walls_smooth_r1")]),
    }


def group_values(groups: dict, group: str, window: str):
    resolution, kind, label, members = groups[group]
    runs = [entry for entry in (analyse(root, name, resolution, window) for root, name in members)
            if entry is not None and "missing" not in entry]
    if not runs:
        return None
    out = {"resolution": resolution, "kind": kind, "label": label, "runs": [entry["name"] for entry in runs]}
    for key in round6._round4().QUANTITIES:
        values = np.array([abs(entry["values"][key]) for entry in runs], dtype=float)
        out.setdefault("value", {})[key] = {"mean": float(values.mean()), "min": float(values.min()),
                                            "max": float(values.max())}
    return out


def cavity(arguments) -> int:
    round4, round5 = round6._round4(), round6._round5()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    groups = smooth_groups()
    present = {window: {group: entry for group, entry in ((group, group_values(groups, group, window))
                                                         for group in groups) if entry}
               for window in round6.SMOOTH_WINDOWS}
    CACHE.mkdir(parents=True, exist_ok=True)
    lines = ["| 窗口 | 分辨率 | 组 | 次数 | " + " | ".join(f"{symbols[key]} 差（%）" for key in quantities)
             + " | 最大 \\|差\\| | 通过（≤ 0.1） |", "|---|---|---|---|" + "---|" * 6]
    gaps = {}
    for window in round6.SMOOTH_WINDOWS:
        for resolution in (250, 500):
            reference = (f"axis_{resolution}" if f"axis_{resolution}" in present[window] else f"axis_{resolution}_repeat")
            axis = present[window].get(reference)
            if not axis:
                continue
            for group in (f"scaled_{resolution}", f"flush_{resolution}", f"fitted_{resolution}",
                          f"cut_cut_{resolution}"):
                entry = present[window].get(group)
                if not entry:
                    continue
                cells, largest = [], 0.0
                for key in quantities:
                    base = axis["value"][key]["mean"]
                    mean, low, high = (100.0 * (entry["value"][key][kind] - base) / base for kind in ("mean", "min", "max"))
                    gaps.setdefault(window, {}).setdefault(group, {})[key] = (mean, low, high)
                    largest = max(largest, abs(low), abs(high))
                    cells.append(f"{mean:+.3f}" + (f"（{low:+.3f}…{high:+.3f}）" if len(entry["runs"]) > 1 else ""))
                verdict = "—" if entry["kind"] in ("fitted", "cut_cut") else ("是" if largest <= 0.1 else "**否**")
                lines.append(f"| {window} | {resolution}² | {entry['label']} | {len(entry['runs'])} | " + " | ".join(cells)
                             + f" | {largest:.3f} | {verdict} |")
    lines += ["", "光滑盖速，30° 方腔，流体是轴向点阵。差 = (\\|组\\| − \\|轴对齐\\|) / \\|轴对齐\\|，%（参照：第四轮的轴对齐；500² 的 "
              "90–110 用第五轮重跑的那次）；括号里是各次的范围；“最大 \\|差\\|”取各次、四个量里最大的。窗口同第五、六轮：80–100 截在 "
              "t = 100.65（250²）/ 100.0（500²），90–110 截在 110.05，各取最后 20 个时间单位。本轮的 500² 在本机跑（远端没有 D 盘，"
              "R7.0）。第六轮的贴体和第四轮的点阵列在下面作对照，不判定。"]
    write_table("cavity.md", lines)
    lines = ["| 运行 | 组 | 窗口 80–100 | " + " | ".join(f"\\|{symbols[key]}\\|" for key in quantities)
             + " | 窗口 90–110 | " + " | ".join(f"\\|{symbols[key]}\\|" for key in quantities) + " |",
             "|---|---|---|" + "---|" * 4 + "---|" + "---|" * 4]
    for group in ("scaled_250", "flush_250", "scaled_500", "flush_500"):
        resolution, _, label, members = groups[group]
        for root, name in members:
            cells = []
            for window in round6.SMOOTH_WINDOWS:
                entry = analyse(root, name, resolution, window)
                if entry is None:
                    cells += ["没跑完"] + ["—"] * 4
                elif "missing" in entry:
                    cells += [entry["missing"]] + ["—"] * 4
                else:
                    cells += [f"{entry['window'][0]:.1f}–{entry['window'][1]:.1f}"] + [
                        f"{abs(entry['values'][key]):.5f}" for key in quantities]
            lines.append(f"| {name} | {label}（{resolution}²） | " + " | ".join(cells) + " |")
    write_table("runs.md", lines)
    near = {}
    for group in ("axis_250", "fitted_250", "scaled_250", "flush_250", "axis_500", "fitted_500", "scaled_500", "flush_500"):
        resolution, kind, label, members = groups[group]
        entry = round6.near_wall_summary(resolution, members, round5.WINDOWS["80-100"][resolution])
        if entry:
            near[group] = dict(entry, label=label, resolution=resolution, kind=kind)
    lines = ["| 分辨率 | 组 | 快照 | 第一层中位数 / Δx | p5 | 最小 | < 0.25Δx | 每步穿进固体的壁面对，每单位墙长（每步共） | "
             "穿进固体的流体粒子，每单位墙长（最多） |", "|---|---|---|---|---|---|---|---|---|"]
    for group, entry in near.items():
        layer = entry["first_layer"]
        solid = ("—" if entry["solid_pairs_per_length"] is None else
                 f"{entry['solid_pairs_per_length']:.2f}（{entry['solid_pairs']:.1f}）")
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {entry['snapshots']} | {layer['median']:.3f} | "
                     f"{layer['p5']:.3f} | {layer['min']:.3f} | {100 * layer['below_floor']:.2f} % | {solid} | "
                     f"{entry['inside_per_length']:.2f}（{entry['inside_max']}） |")
    lines += ["", "窗口 80–100 的快照（盒子坐标），规则同第六轮 near_wall.md：第一层 = 离墙 1.5Δx 以内、离角 4Δx 以外的流体粒子到"
              "最近墙面的距离；壁面对已除以 2；周长 4L。"]
    write_table("near_wall.md", lines)
    (CACHE / "cavity.json").write_text(json.dumps({"gaps": gaps, "near": near}, indent=1, default=float),
                                       encoding="utf-8")
    cavity_figure(gaps)
    return 0


def cavity_figure(gaps: dict) -> None:
    from matplotlib.lines import Line2D
    round4 = round6._round4()
    plt = round6.style()
    colours = {"psi_min": "#1f3b73", "u_min": "#2a9d8f", "v_max": "#e76f51", "v_min": "#8e5ea2"}
    markers = {"psi_min": "o", "u_min": "s", "v_max": "^", "v_min": "D"}
    offsets = {"psi_min": -0.21, "u_min": -0.07, "v_max": 0.07, "v_min": 0.21}
    kinds = ("scaled", "flush", "fitted", "cut_cut")
    names = {"scaled": "fitted + hole fill\n+ standoff_scaled", "flush": "fitted + hole fill\n+ flush",
             "fitted": "fitted, standoff\n(round 6)", "cut_cut": "lattice walls\n(round 4)"}
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True, constrained_layout=True)
    with open(FIGURES / "cavity.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "resolution", "group", "quantity", "gap_percent", "low", "high"])
        for axis_plot, window in zip(axes, round6.SMOOTH_WINDOWS):
            for index, kind in enumerate(kinds):
                for resolution, filled in ((250, True), (500, False)):
                    cell = gaps.get(window, {}).get(f"{kind}_{resolution}")
                    if not cell:
                        continue
                    for key in round4.QUANTITIES:
                        mean, low, high = cell[key]
                        writer.writerow([window, resolution, f"{kind}_{resolution}", key, f"{mean:.5f}", f"{low:.5f}",
                                         f"{high:.5f}"])
                        x = index + offsets[key] + (0.0 if resolution == 250 else 0.035)
                        axis_plot.plot(x, mean, markers[key], color=colours[key], markersize=4.2,
                                       markerfacecolor=colours[key] if filled else "white",
                                       markeredgecolor=colours[key] if not filled else "white",
                                       markeredgewidth=0.7 if not filled else 0.5)
                        if high - low > 1e-9:
                            axis_plot.plot([x, x], [low, high], color=colours[key], linewidth=0.7)
            axis_plot.axhspan(-0.1, 0.1, color="0.93", zorder=0)
            axis_plot.axhline(0.0, color="0.7", linewidth=0.5)
            axis_plot.set_xticks(range(len(kinds)))
            axis_plot.set_xticklabels([names[kind] for kind in kinds], fontsize=6.3)
            axis_plot.set_title(f"smooth lid, window t = {window.replace('-', '–')}", fontsize=8)
            axis_plot.grid(axis="y", color="0.93", linewidth=0.5)
        axes[0].set_ylabel("(|turned| − |axis-aligned|) / |axis-aligned| (%)")
    handles = [Line2D([], [], marker=markers[key], color=colours[key], linestyle="none", markersize=4.5,
                      label=round4.SYMBOLS[key]) for key in round4.QUANTITIES]
    handles += [Line2D([], [], marker="o", color="0.35", linestyle="none", markersize=4.5, label="250²"),
                Line2D([], [], marker="o", color="0.35", markerfacecolor="white", linestyle="none", markersize=4.5,
                       label="500²")]
    figure.legend(handles=handles, loc="outside upper center", ncol=6, fontsize=7)
    figure.savefig(FIGURES / "cavity.png", dpi=200)


# ------------------------------------------------------------------------------------------------ 3.5 Taylor-Couette
COUETTE = ROUND / "couette"
COUETTE_GROUPS = {   # (ratio, key) -> (label, root, names)
    (10, "lattice"): ("点阵（第六轮）", ROUND6 / "couette", [f"r10_lattice_r{index}" for index in (1, 2, 3)]),
    (10, "fitted"): ("贴体 + standoff（第六轮）", ROUND6 / "couette", [f"r10_fitted_r{index}" for index in (1, 2, 3)]),
    (10, "scaled"): ("贴体 + 补洞 + standoff_scaled", COUETTE, [f"r10_scaled_r{index}" for index in (1, 2, 3)]),
    (10, "flush"): ("贴体 + 补洞 + flush（任务书外）", COUETTE, [f"r10_flush_r{index}" for index in (1, 2, 3)]),
    (20, "lattice"): ("点阵（第六轮）", ROUND6 / "couette", [f"r20_lattice_r{index}" for index in (1, 2)]),
    (20, "fitted"): ("贴体 + standoff（第六轮）", ROUND6 / "couette", [f"r20_fitted_r{index}" for index in (1, 2)]),
    (20, "scaled"): ("贴体 + 补洞 + standoff_scaled（任务书 1 次，多跑 2 次）", COUETTE,
                     [f"r20_scaled_r{index}" for index in (1, 2, 3)]),
    (20, "flush"): ("贴体 + 补洞 + flush（任务书外）", COUETTE, [f"r20_flush_r{index}" for index in (1, 2, 3)]),
    (10, "at_rest"): ("诊断：scaled，从 ρ0 起步（`V7_FLUID_FILL_START_AT_REST=1`）", COUETTE,
                      [f"r10_scaled_at_rest_r{index}" for index in (1, 2, 3)]),
    (10, "mass_only"): ("诊断：scaled，只放大质量（`V7_FLUID_FILL_MASS_ONLY=1`）", COUETTE,
                        [f"r10_scaled_mass_only_r{index}" for index in (1, 2)]),
}


def couette_run(root: pathlib.Path, name: str) -> dict | None:
    saved = round6.COUETTE
    round6.COUETTE = root
    try:
        return round6.couette_run(name)
    finally:
        round6.COUETTE = saved


def couette(arguments) -> int:
    results = {}
    lines = ["| R1/h | 组 | 次数 | 力矩误差（各次） | 均值 | v_θ 相对 L2（各次） | 均值 | 穿进固体的流体粒子：窗口平均（最多） | "
             "每步穿进固体的壁面对 | 通过 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (ratio, key), (label, root, names) in COUETTE_GROUPS.items():
        runs = [entry for entry in (couette_run(root, name) for name in names) if entry]
        if not runs:
            continue
        results[f"r{ratio}_{key}"] = runs
        torque = np.array([entry["torque"] for entry in runs])
        velocity = np.array([entry["velocity"] for entry in runs])
        verdict = "—"
        if key == "scaled":
            fitted = results.get(f"r{ratio}_fitted")
            fitted_velocity = float(np.mean([entry["velocity"] for entry in fitted])) if fitted else None
            if ratio == 10:
                torque_ok = bool(np.all(np.abs(torque) <= 0.0005))
            else:
                reference = [entry["torque"] for group in ("fitted", "lattice") for entry in results.get(f"r{ratio}_{group}", [])]
                torque_ok = bool(min(reference) - 1e-12 <= torque.mean() <= max(reference) + 1e-12) if reference else None
            velocity_ok = fitted_velocity is not None and velocity.mean() <= fitted_velocity
            verdict = ("力矩" + ("是" if torque_ok else "**否**") + "，v_θ " + ("是" if velocity_ok else "**否**"))
        lines.append(f"| {ratio} | {label} | {len(runs)} | " + ", ".join(f"{100 * value:+.3f} %" for value in torque)
                     + f" | {100 * torque.mean():+.3f} % | " + ", ".join(f"{value:.2e}" for value in velocity)
                     + f" | {velocity.mean():.2e} | "
                     + ", ".join(f"{entry['inside_mean']:.2f}（{entry['inside_max']}）" for entry in runs) + " | "
                     + ", ".join(f"{entry['solid_pairs']:.1f}" for entry in runs) + f" | {verdict} |")
    lines += ["", "R1 = 0.5，R2 = 1，Re 20，c0 = 20，到 t = 40，平均 35–40（`taylor_couette.py`，对计数开着）。力矩误差、v_θ 相对 L2 "
              "都对每个粒子自己半径上的解析值（主度量，同 R4.8、R6.4）。通过（任务书 3.5）：R1/h = 10 时各次力矩误差的绝对值 ≤ "
              "0.05 %；R1/h = 20 时在散布以内（这里取：均值落在第六轮贴体、点阵各次的范围里）；v_θ 误差的均值不比第六轮贴体的大。"
              "flush 一组是任务书之外多跑的，不参加判定。"]
    write_table("couette.md", lines)
    (CACHE / "couette.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    couette_figure()
    return 0


def couette_figure() -> None:
    plt = round6.style()
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True)
    palette = {"lattice": "#1f3b73", "fitted": "#8e5ea2", "scaled": "#e76f51", "flush": "#2a9d8f"}
    names = {"lattice": "lattice walls (round 6)", "fitted": "fitted, standoff (round 6)",
             "scaled": "fitted + standoff_scaled", "flush": "fitted + flush"}
    with open(FIGURES / "couette_profile.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ratio", "group", "runs", "r", "v_minus_exact"])
        for axis, ratio in zip(axes, (10, 20)):
            for key in ("lattice", "fitted", "scaled", "flush"):
                label, root, runs = COUETTE_GROUPS[(ratio, key)]
                profiles = [np.load(root / name / "profile.npz") for name in runs if (root / name / "profile.npz").exists()]
                if not profiles:
                    continue
                radius = profiles[0]["mean_radius"]
                error = np.mean([profile["velocity"] - profile["exact_velocity_particles"] for profile in profiles], axis=0)
                for value_r, value_e in zip(radius, error):
                    writer.writerow([ratio, key, len(profiles), f"{value_r:.6f}", f"{value_e:.6e}"])
                axis.plot(radius, 1e3 * error, color=palette[key], linewidth=1.0, label=f"{names[key]} ({len(profiles)})")
            axis.axhline(0.0, color="0.7", linewidth=0.5)
            axis.set_title(f"Taylor–Couette, R1/h = {ratio}", fontsize=8)
            axis.set_xlabel("r")
            axis.set_xlim(0.5, 1.0)
        axes[0].set_ylabel("v_θ − v_θ,exact (× 10⁻³)")
        axes[0].legend(fontsize=6)
    figure.savefig(FIGURES / "couette_profile.png", dpi=200)


# ------------------------------------------------------------------------------------------------ 3.6 the 3-D smoke
def smoke(arguments) -> int:
    saved = round6.SMOKE_RUNS, round6.SMOKE, round6.TABLES, round6.CACHE
    lines = []
    rows = {}
    for root, name, label in ((ROUND6 / "smoke" / "box_run", "couette3d_lattice", "点阵（第六轮）"),
                              (ROUND6 / "smoke" / "box_run", "couette3d_fitted", "贴体 + standoff（第六轮）"),
                              (SMOKE, "couette3d_scaled", "贴体 + 补洞 + standoff_scaled"),
                              (SMOKE, "couette3d_flush", "贴体 + 补洞 + flush（任务书外）")):
        data = series(root / name)
        if data is None:
            continue
        solid = None
        path = root / name / "pair_counters.jsonl"
        if path.exists():
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            steps = sum(record["steps"] for record in records)
            solid = sum(record["solid_side_pairs"] for record in records) / 2.0 / steps if steps else None
        rows[name] = {"label": label, "time": float(data[-1]["time"]), "alive": sorted({int(row["alive"]) for row in data}),
                      "ke": float(data[-1]["kinetic_energy"]), "speed": max(float(row["speed_maximum"]) for row in data),
                      "speed_after_1": max(float(row["speed_maximum"]) for row in data if float(row["time"]) >= 1.0),
                      "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in data),
                      "outside": max(int(row["outside_box_count"]) for row in data), "solid": solid,
                      "overflow": max(int(row["overflow"]) for row in data),
                      "fallbacks": max(int(row["gradient_fallbacks"]) for row in data)}
    lines = ["| 运行 | t | 粒子数守恒 | 末动能 | 最大速度（全程 / t ≥ 1） | 离墙最小距离 / Δx | 区域外（最多） | "
             "每步穿进固体的壁面对 | 溢出、回退 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, entry in rows.items():
        lines.append(f"| {entry['label']} | {entry['time']:.2f} | {'是' if len(entry['alive']) == 1 else '否'} | "
                     f"{entry['ke']:.4f} | {entry['speed']:.3f} / {entry['speed_after_1']:.3f} | {entry['wall']:+.3f} | "
                     f"{entry['outside']} | " + ("—" if entry["solid"] is None else f"{entry['solid']:.1f}")
                     + f" | {entry['overflow']}、{entry['fallbacks']} |")
    lines += ["", "3-D Taylor–Couette（R1 0.5、R2 1，z = ±0.15 两块端板，Δx 0.02，h = 4Δx，Re 20，c0 20），`box_run.py`，到 t = 10，"
              "非有限值检查和对计数每 1000 步（已除以 2）。"]
    write_table("smoke.md", lines)
    (CACHE / "smoke.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    round6.SMOKE_RUNS, round6.SMOKE, round6.TABLES, round6.CACHE = saved
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--force", action="store_true", help="recompute the cached geometries")
    for name in ("hydrostatic", "cube", "cavity", "couette", "smoke"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    return {"generation": generation, "hydrostatic": hydrostatic, "cube": cube, "cavity": cavity, "couette": couette,
            "smoke": smoke}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
