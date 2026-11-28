"""
general_geometry_round6.py - round 6 of claude/general_geometry_report.md (第六轮): lattice_fill.wall_layout fitted (the
walls in layers (k + 1/2) dx behind every surface). Tables in claude/general_geometry/round6/tables/, figures and their
data in claude/general_geometry/round6/.

    python -m experiment.wall_crossing.general_geometry_round6 generation   3.1: the host-side check of the generation
    python -m experiment.wall_crossing.general_geometry_round6 cavity       3.2: the 30-degree cavity, fitted
    python -m experiment.wall_crossing.general_geometry_round6 couette      3.3: Taylor-Couette, lattice and fitted
    python -m experiment.wall_crossing.general_geometry_round6 hydrostatic  3.4: the hydrostatic containers
    python -m experiment.wall_crossing.general_geometry_round6 smoke        3.4: the 3-D smoke runs

generation: per geometry, both layouts (the case's lattice_fill and its _fitted twin): the walls (count, the smallest
spacing, any inside the fluid region), the kernel sum sum_{j != i} V W_ij over fluid and walls at the first fluid layer
(sigma < 1.5 dx; V the calibrated volume 1 / sum W of the case's lattice), where the layers of two surfaces meet (the
"seam zone": the wall band outside two primitives or more) the largest gap (the largest distance from a point of the
band to its nearest wall; the band = outside the fluid region, within (K - 1/2) dx of it) and the densest spot (the
smallest wall spacing there), the ring / shell spacing against dx, and the time of the generation (lattice_fill) and of
the walls' nearest points and mirrors (mirror_points, the wall store's geometry).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "general_geometry" / "round6"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round6"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"

# label -> the lattice-layout case (its _fitted twin is the fitted one)
GEOMETRIES = {
    "对照：轴对齐方腔，250²": "cavity_2d_n250_box_lattice",
    "旋转方腔 30°，250²": "cavity_2d_n250_rot30_walls_smooth_lid",
    "正六边形（120° 角）": "hydrostatic_2d_hexagon",
    "正三角形（60° 角）": "hydrostatic_2d_triangle",
    "圆，流体在内": "hydrostatic_2d_circle",
    "圆，流体在外（盒中圆柱）": "hydrostatic_2d_box_cylinder",
    "Taylor–Couette 环形，R1/h = 10": "taylor_couette_2d_r10",
    "Taylor–Couette 环形，R1/h = 20": "taylor_couette_2d_r20",
    "3-D 旋转立方体 N = 50": "cavity3d_n50_rot30_walls",
    "3-D 球，流体在内": "hydrostatic_3d_sphere",
    "3-D 圆柱（Taylor–Couette，带端板）": "taylor_couette_3d",
}


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def style():
    from experiment.wall_crossing import general_geometry_round2 as round2
    return round2.style()


# ------------------------------------------------------------------------------------------------ 3.1 generation
def load_geometry(case: str):
    """(geometry, h, dx, dimension) of a case file's numerics.wall_crossing.geometry."""
    import yaml
    from experiment.v7.utils.wall_geometry_v7 import parse_wall_geometry
    mapping = yaml.safe_load((CASES / case / "case.yaml").read_text(encoding="utf-8"))
    physics = mapping["physics"]
    dimension = int(physics["dimension"])
    geometry = parse_wall_geometry(mapping["numerics"]["wall_crossing"]["geometry"], dimension)
    return geometry, float(physics["h"]), 2.0 * float(physics["particle_radius"]), dimension


def kernel(distances: np.ndarray, support: float, dimension: int) -> np.ndarray:
    """Wendland C4, the solver's (case_loader_v7._calibrate_particle_volume)."""
    coefficient = 9.0 / (math.pi * support ** 2) if dimension == 2 else 495.0 / (32.0 * math.pi * support ** 3)
    q = np.minimum(distances / support, 1.0)
    return coefficient * (1.0 - q) ** 6 * ((35.0 / 3.0) * q * q + 6.0 * q + 1.0)


def kernel_sums(points: np.ndarray, others: np.ndarray, volume: float, support: float, dimension: int) -> np.ndarray:
    """sum_{j != i} V W(|x_i - x_j|) over others (points are among others: the zero distance is left out)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(others[:, :dimension])
    result = np.zeros(points.shape[0])
    for row, neighbours in enumerate(tree.query_ball_point(points[:, :dimension], support)):
        distance = np.sqrt(((others[neighbours, :dimension] - points[row, :dimension]) ** 2).sum(axis=1))
        distance = distance[distance > 1e-12 * support]
        result[row] = volume * kernel(distance, support, dimension).sum()
    return result


def band_samples(geometry, lower, upper, depth: float, step: float, scale: float, support: float):
    """Points of a grid of spacing step over [lower, upper] outside the fluid region within depth of it: (points,
    their distance to the region, the number of primitives each lies outside of)."""
    from experiment.v7.utils.wall_geometry_v7 import GEOMETRY_TOLERANCE, membership, signed_distance
    dimension = geometry.dimension
    axes = [np.arange(lower[axis] + 0.5 * step, upper[axis], step) for axis in range(dimension)]
    tolerance = GEOMETRY_TOLERANCE * scale
    kept_points, kept_depth, kept_outside = [], [], []
    # chunks along the first axis (3-D grids are large)
    for first in np.array_split(axes[0], max(1, axes[0].size // 64)):
        grid = np.stack(np.meshgrid(first, *axes[1:], indexing="ij"), axis=-1).reshape(-1, dimension)
        points = np.zeros((grid.shape[0], 3))
        points[:, :dimension] = grid
        sigma_all = membership(geometry, points)
        smallest = sigma_all.min(axis=1)
        # outside, and |min sigma_k| <= the distance <= depth: a superset of the band
        candidate = (smallest < -tolerance) & (smallest >= -depth - tolerance)
        if not candidate.any():
            continue
        points, sigma_all = points[candidate], sigma_all[candidate]
        distance = -signed_distance(geometry, points, reach=support, scale=scale)
        inside_band = distance <= depth + tolerance
        kept_points.append(points[inside_band])
        kept_depth.append(distance[inside_band])
        kept_outside.append((sigma_all[inside_band] < -tolerance).sum(axis=1))
    return np.concatenate(kept_points), np.concatenate(kept_depth), np.concatenate(kept_outside)


def generation_one(case: str) -> dict:
    """Both layouts of one geometry."""
    import dataclasses
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import _calibrate_particle_volume
    from experiment.v7.utils.wall_geometry_v7 import (GEOMETRY_TOLERANCE, fitted_layer_count, lattice_fill,
                                                      length_scale, membership, minimum_primitive_distance,
                                                      mirror_points)
    geometry, support, spacing, dimension = load_geometry(case)
    fill = geometry.lattice_fill
    lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
    scale = length_scale(geometry, lower, upper)
    tolerance = GEOMETRY_TOLERANCE * scale
    volume = _calibrate_particle_volume(support, 0.5 * spacing, dimension, "grid")
    layers = fitted_layer_count(spacing, support)
    depth = (layers - 0.5) * spacing
    started = time.perf_counter()
    samples, sample_depth, sample_outside = band_samples(geometry, lower, upper, depth,
                                                         spacing / (8.0 if dimension == 2 else 3.0), scale, support)
    sampling_seconds = time.perf_counter() - started
    seam_samples = sample_outside >= 2
    out = {"case": case, "dimension": dimension, "spacing": spacing, "support": support, "layers": layers,
           "volume": volume, "band_samples": int(samples.shape[0]), "seam_samples": int(seam_samples.sum()),
           "sampling_seconds": sampling_seconds, "layouts": {}}
    for layout in ("lattice", "fitted"):
        layout_geometry = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, wall_layout=layout))
        started = time.perf_counter()
        filled = lattice_fill(layout_geometry, spacing, support, lower, upper)
        fill_seconds = time.perf_counter() - started
        walls = filled.wall_positions.astype(np.float64)
        fluid = filled.fluid_positions.astype(np.float64)
        started = time.perf_counter()
        mirror = mirror_points(layout_geometry, walls, reach=support, scale=scale)
        mirror_seconds = time.perf_counter() - started
        wall_tree = cKDTree(walls[:, :dimension])
        nearest, _ = wall_tree.query(walls[:, :dimension], k=2)
        spacing_to_nearest = nearest[:, 1]
        wall_sigma = minimum_primitive_distance(layout_geometry, walls)
        outside_count = (membership(layout_geometry, walls) < -tolerance).sum(axis=1)
        seam_walls = outside_count >= 2
        # the first fluid layer and its kernel sums (fluid + walls)
        fluid_sigma = minimum_primitive_distance(layout_geometry, fluid)
        first = fluid_sigma < 1.5 * spacing
        everything = np.concatenate([fluid, walls])
        sums = kernel_sums(fluid[first], everything, volume, support, dimension) - 1.0
        first_outside_near = (membership(layout_geometry, fluid[first]) < support).sum(axis=1) >= 2
        # the band's gaps: the distance from every band sample to its nearest wall
        gap, _ = wall_tree.query(samples[:, :dimension])
        seam_pairs = (wall_tree.query_pairs(0.75 * spacing, output_type="ndarray") if seam_walls.any()
                      else np.zeros((0, 2), dtype=np.int64))
        seam_close = int((seam_walls[seam_pairs[:, 0]] | seam_walls[seam_pairs[:, 1]]).sum()) if seam_pairs.size else 0
        entry = {"walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]),
                 "fill_seconds": fill_seconds, "mirror_seconds": mirror_seconds,
                 "fallbacks": int(mirror.fallback.sum()),
                 "spacing_minimum": float(spacing_to_nearest.min() / spacing),
                 "inside_region": int((wall_sigma > tolerance).sum()),
                 "on_boundary": int((np.abs(wall_sigma) <= tolerance).sum()),
                 "first_layer": int(first.sum()),
                 "kernel_sum": {"mean": float(sums.mean()), "minimum": float(sums.min()), "maximum": float(sums.max()),
                                "root_mean_square": float(np.sqrt((sums ** 2).mean())),
                                "beyond_one_percent": float((np.abs(sums) > 0.01).mean())},
                 "kernel_sum_corner": ({"count": int(first_outside_near.sum()),
                                        "minimum": float(sums[first_outside_near].min()),
                                        "maximum": float(sums[first_outside_near].max()),
                                        "mean": float(sums[first_outside_near].mean())}
                                       if first_outside_near.any() else None),
                 "gap_band_maximum": float(gap.max() / spacing),
                 "gap_seam_maximum": float(gap[seam_samples].max() / spacing) if seam_samples.any() else None,
                 "gap_away_maximum": float(gap[~seam_samples].max() / spacing),
                 "seam_walls": int(seam_walls.sum()),
                 "seam_spacing_minimum": (float(spacing_to_nearest[seam_walls].min() / spacing)
                                          if seam_walls.any() else None),
                 "seam_close_pairs": seam_close}
        if filled.fitted is not None:
            fitted = filled.fitted
            entry["fitted"] = {"candidates": fitted.candidates, "removed_owner": fitted.removed_owner,
                               "removed_depth": fitted.removed_depth, "removed_duplicate": fitted.removed_duplicate,
                               "spacing_deviation": {str(key): float(value)
                                                     for key, value in fitted.spacing_deviation.items()},
                               "per_primitive": {str(key): int(value) for key, value in fitted.per_primitive.items()}}
        out["layouts"][layout] = entry
        print(f"[round6] {case} {layout}: {entry['walls']:,} walls, min spacing {entry['spacing_minimum']:.3f} dx, "
              f"kernel sum {entry['kernel_sum']['minimum']:+.4f} .. {entry['kernel_sum']['maximum']:+.4f}, gap "
              f"{entry['gap_band_maximum']:.3f} dx, fill {fill_seconds:.2f} s, mirror {mirror_seconds:.2f} s",
              flush=True)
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

    def pair(entry, key, form):
        return " / ".join(form(entry["layouts"][layout][key]) for layout in ("lattice", "fitted"))

    lines = ["| 几何 | 壁面粒子数（点阵 / 贴体） | 最小间距 / Δx | Ω 内的壁面（点阵在边界上的） | 最近点回退 | "
             "生成耗时 s（点阵 / 贴体） | 最近点、镜像耗时 s | 环、壳间距对 Δx 的最大偏差 |",
             "|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        lattice, fitted = entry["layouts"]["lattice"], entry["layouts"]["fitted"]
        deviation = fitted.get("fitted", {}).get("spacing_deviation", {})
        lines.append(
            f"| {label} | {lattice['walls']:,} / {fitted['walls']:,}（{100 * (fitted['walls'] / lattice['walls'] - 1):+.1f} %） | "
            f"{pair(entry, 'spacing_minimum', lambda value: f'{value:.3f}')} | "
            f"{lattice['inside_region']}（{lattice['on_boundary']}） / {fitted['inside_region']}（{fitted['on_boundary']}） | "
            f"{pair(entry, 'fallbacks', str)} | "
            f"{pair(entry, 'fill_seconds', lambda value: f'{value:.2f}')} | "
            f"{pair(entry, 'mirror_seconds', lambda value: f'{value:.2f}')} | "
            + (", ".join(f"{100 * value:.3f} %" for value in deviation.values()) if deviation else "—") + " |")
    lines += ["", "生成耗时：`lattice_fill`（流体点阵加壁面，宿主，float64），不含加载器其余部分；最近点、镜像：壁面存储的 "
              "`mirror_points`。贴体的去重之前的候选点和被去掉的点数见 `generation_fitted.md`。"]
    write_table("generation.md", lines)

    lines = ["| 几何 | 层数 K | 候选点 | 归别的面 | 深度 ≥ h | 离已接受的点 < Δx/2 | 留下 | 各图元 |",
             "|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        fitted = entry["layouts"]["fitted"]
        record = fitted["fitted"]
        lines.append(f"| {label} | {entry['layers']} | {record['candidates']:,} | {record['removed_owner']:,} | "
                     f"{record['removed_depth']:,} | {record['removed_duplicate']:,} | {fitted['walls']:,} | "
                     + ", ".join(f"{value:,}" for value in record["per_primitive"].values()) + " |")
    write_table("generation_fitted.md", lines)

    lines = ["| 几何 | 第一层流体粒子 | Σ V W − 1：均值（点阵 / 贴体） | 最小 | 最大 | 均方根 | \\|·\\| > 1 % 的比例 | "
             "角附近（两个图元的 h 以内）：个数，最小 … 最大（点阵 / 贴体） |",
             "|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        cells = []
        for key in ("mean", "minimum", "maximum", "root_mean_square"):
            cells.append(" / ".join(f"{entry['layouts'][layout]['kernel_sum'][key]:+.4f}"
                                    for layout in ("lattice", "fitted")))
        cells.append(" / ".join(f"{100 * entry['layouts'][layout]['kernel_sum']['beyond_one_percent']:.1f} %"
                                for layout in ("lattice", "fitted")))
        corner = []
        for layout in ("lattice", "fitted"):
            value = entry["layouts"][layout]["kernel_sum_corner"]
            corner.append("—" if value is None else f"{value['count']:,}，{value['minimum']:+.3f} … {value['maximum']:+.3f}")
        lines.append(f"| {label} | {entry['layouts']['lattice']['first_layer']:,} / "
                     f"{entry['layouts']['fitted']['first_layer']:,} | " + " | ".join(cells) + " | "
                     + " / ".join(corner) + " |")
    lines += ["", "核函数和：第一层流体粒子（σ < 1.5Δx）处 Σ_{j≠i} V W_ij，j 取流体和壁面，V 是算例的标定体积（规则点阵上 1 / Σ W，"
              "所以内部正好是 1）；流体两种布置相同（轴向点阵），只有壁面不同。"]
    write_table("kernel_sum.md", lines)

    lines = ["| 几何 | 缝区的带内采样点 | 缝区壁面（点阵 / 贴体） | 最大空隙 / Δx：缝区（点阵 / 贴体） | 缝区以外 | "
             "缝区壁面最小间距 / Δx | 缝区 < 0.75Δx 的壁面对 |",
             "|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        lattice, fitted = entry["layouts"]["lattice"], entry["layouts"]["fitted"]

        def optional(value, form="{:.3f}"):
            return "—" if value is None else form.format(value)
        lines.append(f"| {label} | {entry['seam_samples']:,} | {lattice['seam_walls']:,} / {fitted['seam_walls']:,} | "
                     f"{optional(lattice['gap_seam_maximum'])} / {optional(fitted['gap_seam_maximum'])} | "
                     f"{lattice['gap_away_maximum']:.3f} / {fitted['gap_away_maximum']:.3f} | "
                     f"{optional(lattice['seam_spacing_minimum'])} / {optional(fitted['seam_spacing_minimum'])} | "
                     f"{lattice['seam_close_pairs']:,} / {fitted['seam_close_pairs']:,} |")
    lines += ["", "壁面带：Ω 外、到 Ω 的距离 ≤ (K − ½)Δx 的区域（贴体的最后一层就在这个深度），用间距 Δx/8（2-D）、Δx/3（3-D）"
              "的网格采样；空隙 = 采样点到最近壁面粒子的距离（正方形点阵是 √2/2 = 0.707Δx，3-D 立方点阵 √3/2 = 0.866Δx）。"
              "缝区：在两个以上图元外面的那部分带（凹角外、棱外），各图元的层在这里相遇。"]
    write_table("seams.md", lines)
    (CACHE / "generation.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    generation_figure()
    return 0


def generation_figure() -> None:
    """Corner zooms, 2-D: the lattice walls (top) and the fitted ones (bottom), the fluid lattice, the boundary."""
    import dataclasses
    from experiment.v7.utils.wall_geometry_v7 import lattice_fill
    plt = style()
    zooms = (("cavity_2d_n250_rot30_walls_smooth_lid", "30° cavity, lower corner", None),
             ("hydrostatic_2d_hexagon", "hexagon, 120° corner", None),
             ("hydrostatic_2d_triangle", "triangle, 60° corner", None),
             ("taylor_couette_2d_r10", "Taylor–Couette R1/h = 10, inner", None))
    figure, axes = plt.subplots(2, len(zooms), figsize=(7.6, 4.0), constrained_layout=True)
    rows = []
    for column, (case, title, _) in enumerate(zooms):
        geometry, support, spacing, dimension = load_geometry(case)
        fill = geometry.lattice_fill
        corner = corner_point(case, geometry)
        half = 7.0 * spacing
        for row, layout in enumerate(("lattice", "fitted")):
            layout_geometry = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(fill, wall_layout=layout))
            filled = lattice_fill(layout_geometry, spacing, support, fill.extent_lower, fill.extent_upper)
            axis = axes[row, column]
            for kind, positions, colour, size in (("fluid", filled.fluid_positions, "#9ecae1", 3.0),
                                                  ("wall", filled.wall_positions, "#1f3b73", 4.5)):
                near = (np.abs(positions[:, :2] - corner[:2]) <= half).all(axis=1)
                axis.scatter(positions[near, 0], positions[near, 1], s=size, color=colour, linewidths=0)
                for x, y in positions[near, :2]:
                    rows.append([case, layout, kind, f"{x:.9f}", f"{y:.9f}"])
            draw_boundary(axis, geometry, corner, half)
            axis.set_xlim(corner[0] - half, corner[0] + half)
            axis.set_ylim(corner[1] - half, corner[1] + half)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(title, fontsize=7)
            if column == 0:
                axis.set_ylabel(layout, fontsize=8)
    figure.savefig(FIGURES / "generation.png", dpi=220)
    with open(FIGURES / "generation.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "layout", "kind", "x", "y"])
        writer.writerows(rows)


def corner_point(case: str, geometry) -> np.ndarray:
    """The point the zoom centres on: the corner of the first two primitives (polygons), the inner circle's rightmost
    point (Taylor-Couette)."""
    from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE, _two_dimensional_pair_points
    first = geometry.primitives[0]
    if first.kind != PRIMITIVE_HALF_SPACE:
        return np.asarray(first.point) + np.array([first.radius, 0.0, 0.0])
    if case.startswith("cavity"):
        # the corner of the left and bottom walls
        return _two_dimensional_pair_points(geometry.primitives[0], geometry.primitives[2])[0]
    return _two_dimensional_pair_points(geometry.primitives[0], geometry.primitives[1])[0]


def draw_boundary(axis, geometry, centre: np.ndarray, half: float) -> None:
    """The boundary of the fluid region near centre: the points of a fine grid with |sigma| small."""
    from experiment.v7.utils.wall_geometry_v7 import minimum_primitive_distance
    grid = np.linspace(-half, half, 400)
    x_values, y_values = np.meshgrid(centre[0] + grid, centre[1] + grid)
    points = np.column_stack([x_values.ravel(), y_values.ravel(), np.zeros(x_values.size)])
    sigma = minimum_primitive_distance(geometry, points).reshape(x_values.shape)
    axis.contour(x_values, y_values, sigma, levels=[0.0], colors="#e76f51", linewidths=0.8)


# ------------------------------------------------------------------------------------------------ 3.2 the cavity
LOCAL = ROUND / "cavity" / "cavity"
REMOTE = ROUND / "remote" / "cavity"


def _round4():
    from experiment.wall_crossing import general_geometry_round4 as round4
    return round4


def _round5():
    from experiment.wall_crossing import general_geometry_round5 as round5
    return round5


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    """round 5's analyse (the run cut at round5.WINDOWS[window][resolution], the last 20 time units); this round's runs
    are cached in this round's run_analysis, the earlier rounds' in round 5's."""
    round5 = _round5()
    saved = round5.CACHE
    if "round6" in str(root):
        round5.CACHE = CACHE
    try:
        return round5.analyse(root, name, resolution, window)
    finally:
        round5.CACHE = saved


def smooth_groups() -> dict:
    """group -> (resolution, kind, label, [(root, run), ...]): the smooth-lid runs."""
    round4, round5 = _round4(), _round5()
    return {
        "axis_250": (250, "axis", "轴对齐（第四轮）", [(round4.LOCAL, "box_smooth_r1"), (round4.LOCAL, "box_smooth_r2")]),
        "fitted_250": (250, "fitted", "贴体（本轮）", [(LOCAL, "fitted_smooth_r1"), (LOCAL, "fitted_smooth_r2")]),
        "par_cut_250": (250, "par_cut", "壁面平行 + 流体切开（第五轮）",
                        [(round5.LOCAL, "wall_parallel_fluid_cut_r1"), (round5.LOCAL, "wall_parallel_fluid_cut_r2")]),
        "cut_cut_250": (250, "cut_cut", "点阵（只转墙，第四轮）",
                        [(round4.LOCAL, "walls_smooth_r1"), (round4.LOCAL, "walls_smooth_r2")]),
        "axis_500": (500, "axis", "轴对齐（第四轮）", [(round4.REMOTE, "n500_box_smooth_r1")]),
        "axis_500_repeat": (500, "axis", "轴对齐（第五轮重跑）", [(round5.EXTRA, "n500_box_smooth_r2")]),
        "fitted_500": (500, "fitted", "贴体（本轮，远端）", [(REMOTE, "n500_fitted_smooth_r1")]),
        "par_cut_500": (500, "par_cut", "壁面平行 + 流体切开（第五轮）",
                        [(round5.REMOTE, "n500_wall_parallel_fluid_cut_r1")]),
        "cut_cut_500": (500, "cut_cut", "点阵（只转墙，第四轮）", [(round4.REMOTE, "n500_walls_smooth_r1")]),
        "cut_cut_500_repeat": (500, "cut_cut", "点阵（只转墙，第五轮重跑）", [(round5.EXTRA, "n500_walls_smooth_r2")]),
    }


def group_values(groups: dict, group: str, window: str):
    resolution, kind, label, members = groups[group]
    runs = [entry for entry in (analyse(root, name, resolution, window) for root, name in members)
            if entry is not None and "missing" not in entry]
    if not runs:
        return None
    out = {"resolution": resolution, "kind": kind, "label": label, "runs": [entry["name"] for entry in runs]}
    for key in _round4().QUANTITIES:
        values = np.array([abs(entry["values"][key]) for entry in runs], dtype=float)
        deviation = np.array([entry["deviation"][key] for entry in runs], dtype=float)
        out.setdefault("value", {})[key] = {"mean": float(values.mean()), "min": float(values.min()),
                                            "max": float(values.max())}
        out.setdefault("deviation", {})[key] = {"mean": float(deviation.mean()), "min": float(deviation.min()),
                                                "max": float(deviation.max())}
    return out


def near_wall_summary(resolution: int, members: list, stop: float) -> dict | None:
    """round 5's near_wall for one group: window [stop - 20, stop]: the first layer (box frame), fluid inside the solid
    per snapshot per unit wall length, the pair counters (halved) per step per unit wall length."""
    round4, round5 = _round4(), _round5()
    spacing, half_width = {250: 0.004, 500: 0.002}[resolution], round5.HALF_WIDTH[resolution]
    perimeter = 8.0 * half_width
    distances, inside, snapshots, counters = [], [], 0, []
    for root, name in members:
        if not round5.finished(root, name):
            continue
        dt = round4.run_dt(root, name)
        for path in sorted((root / name / "snapshots").glob("t*.npz")):
            moment = int(path.stem[1:]) * dt
            if not (stop - 20.0 - 0.6 <= moment <= stop):
                continue
            with np.load(path) as archive:
                material = archive["material"]
                positions = archive["positions"].astype(np.float64)[:, :2]
            fluid = positions[material == 0]
            distances.append(round4.first_layer_distances(fluid, half_width, spacing))
            inside.append(int(((half_width - np.abs(fluid)).min(axis=1) < 0.0).sum()))
            snapshots += 1
        path = root / name / "pair_counters.jsonl"
        if path.exists():
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            window = [record for record in records if stop - 20.0 <= record["step"] * dt <= stop]
            if window:
                steps = sum(record["steps"] for record in window)
                counters.append({"pairs": sum(record["pairs"] for record in window) / 2.0 / steps,
                                 "floor": sum(record["floor_pairs"] for record in window) / 2.0 / steps,
                                 "solid": sum(record["solid_side_pairs"] for record in window) / 2.0 / steps})
    if not distances:
        return None
    values = np.concatenate(distances)
    return {"first_layer": round4.distance_summary(values), "snapshots": snapshots,
            "inside_per_length": float(np.mean(inside)) / perimeter, "inside_max": int(max(inside)),
            "solid_pairs": float(np.mean([entry["solid"] for entry in counters])) if counters else None,
            "solid_pairs_per_length": (float(np.mean([entry["solid"] for entry in counters])) / perimeter
                                       if counters else None),
            "floor_share": (float(np.mean([entry["floor"] / entry["pairs"] for entry in counters]))
                            if counters else None),
            "histogram": np.histogram(values, bins=np.linspace(-0.25, 1.5, 71), density=True)[0].tolist()}


def uniform_groups() -> dict:
    """The uniform-lid 250^2 runs: round 2's and round 4's references, this round's fitted pair."""
    round4 = _round4()
    groups = {key: value for key, value in round4.run_groups().items()
              if key in ("axis_250", "walls_250", "axis_x1of3_250", "walls_x1of3_250", "walls_x2of3_250",
                         "walls_y1of2_250")}
    groups["fitted_250"] = (250, "贴体，(0, 0)（本轮）", [(LOCAL, "fitted_uniform_r1")])
    groups["fitted_x1of3_250"] = (250, "贴体，平移 (Δx/3, 0)（本轮）", [(LOCAL, "fitted_uniform_x1of3_r1")])
    return groups


# the fitted uniform-lid pair: the (dx/3, 0) run judged itself steady earlier and stopped at t = 100.02, before round 4's
# cut at 100.65; both runs of the pair are cut at 100.05 (the window 80.05-100.05)
UNIFORM_WINDOW = "80-100c"
SMOOTH_WINDOWS = ("80-100", "90-110")


def uniform_statistics(groups: dict, group: str):
    if group.startswith("fitted"):
        resolution, label, members = groups[group]
        _round5().WINDOWS.setdefault(UNIFORM_WINDOW, {250: 100.05, 500: 100.05})
        runs = [entry for entry in (analyse(root, name, resolution, UNIFORM_WINDOW) for root, name in members)
                if entry is not None and "missing" not in entry]
        if not runs:
            return None
        return {"label": label, "runs": [entry["name"] for entry in runs],
                "deviation": {key: {"mean": float(np.mean([entry["deviation"][key] for entry in runs]))}
                              for key in _round4().QUANTITIES}}
    return _round4().group_statistics(groups, group)


def cavity(arguments) -> int:
    round4, round5 = _round4(), _round5()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    groups = smooth_groups()
    present = {window: {group: entry for group, entry in ((group, group_values(groups, group, window))
                                                         for group in groups) if entry}
               for window in SMOOTH_WINDOWS}
    CACHE.mkdir(parents=True, exist_ok=True)
    lines = ["| 窗口 | 分辨率 | 壁面 | 次数 | " + " | ".join(f"\\|{symbols[key]}\\|" for key in quantities) + " | "
             + " | ".join(f"{symbols[key]} 差（%）" for key in quantities) + " |", "|---|---|---|---|" + "---|" * 8]
    gaps = {}
    for window in SMOOTH_WINDOWS:
        for resolution in (250, 500):
            reference = (f"axis_{resolution}" if f"axis_{resolution}" in present[window] else f"axis_{resolution}_repeat")
            axis = present[window].get(reference)
            if not axis:
                continue
            rows = [reference] + [f"{kind}_{resolution}" for kind in ("fitted", "par_cut", "cut_cut")]
            rows += ([f"axis_{resolution}_repeat", f"cut_cut_{resolution}_repeat"] if reference == f"axis_{resolution}"
                     else [f"cut_cut_{resolution}_repeat"])
            for group in rows:
                entry = present[window].get(group)
                if not entry:
                    continue
                cells = []
                for key in quantities:
                    base = axis["value"][key]["mean"]
                    mean, low, high = (100.0 * (entry["value"][key][kind] - base) / base for kind in ("mean", "min", "max"))
                    gaps.setdefault(window, {}).setdefault(group, {})[key] = (mean, low, high)
                    cells.append("—（参照）" if group == reference else
                                 f"{mean:+.3f}" + (f"（{low:+.3f}…{high:+.3f}）" if len(entry["runs"]) > 1 else ""))
                lines.append(f"| {window} | {resolution}² | {entry['label']} | {len(entry['runs'])} | "
                             + " | ".join(f"{entry['value'][key]['mean']:.5f}" for key in quantities) + " | "
                             + " | ".join(cells) + " |")
    lines += ["", "光滑盖速，30° 方腔。差 = (\\|组\\| − \\|轴对齐\\|) / \\|轴对齐\\|，%；括号里是各次的范围。参照是第四轮的轴对齐，"
              "500² 的 90–110 用第五轮重跑的那次（第四轮那次停在 t = 109.4）。窗口同第五轮：80–100 截在 t = 100.65（250²）/ "
              "100.0（500²），90–110 截在 110.05，各取最后 20 个时间单位。贴体与第五轮的“壁面平行 + 流体切开”是同一组粒子"
              "（R6.1），所以两者之差就是运行间的散布。"]
    write_table("cavity.md", lines)
    (CACHE / "cavity_gaps.json").write_text(json.dumps(gaps, indent=1), encoding="utf-8")

    # per run
    lines = ["| 运行 | 组 | 窗口 80–100 | " + " | ".join(f"\\|{symbols[key]}\\|" for key in quantities)
             + " | 窗口 90–110 | " + " | ".join(f"\\|{symbols[key]}\\|" for key in quantities) + " |",
             "|---|---|---|" + "---|" * 4 + "---|" + "---|" * 4]
    for group in ("fitted_250", "fitted_500"):
        resolution, _, label, members = groups[group]
        for root, name in members:
            cells = []
            for window in SMOOTH_WINDOWS:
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

    # the uniform lid: against Marchi and the translations
    uniform = uniform_groups()
    statistics = {group: uniform_statistics(uniform, group) for group in uniform}
    statistics = {group: entry for group, entry in statistics.items() if entry}
    lines = ["| 组（250²，均匀盖速） | 次数 | " + " | ".join(f"{symbols[key]} 对 Marchi（%）" for key in quantities) + " |",
             "|---|---|---|---|---|---|"]
    order = ("axis_250", "axis_x1of3_250", "walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250",
             "fitted_250", "fitted_x1of3_250")
    for group in order:
        entry = statistics.get(group)
        if entry:
            lines.append(f"| {entry['label']} | {len(entry['runs'])} | "
                         + " | ".join(f"{entry['deviation'][key]['mean']:+.3f}" for key in quantities) + " |")
    lines += ["", "| 差（pp） | " + " | ".join(symbols[key] for key in quantities) + " |", "|---|---|---|---|---|"]
    translation = {}

    def difference(first, second):
        return {key: statistics[first]["deviation"][key]["mean"] - statistics[second]["deviation"][key]["mean"]
                for key in quantities}
    for label, first, second in (("贴体 (0, 0) − 轴对齐 (0, 0)", "fitted_250", "axis_250"),
                                 ("贴体 (Δx/3, 0) − 轴对齐 (0, 0)", "fitted_x1of3_250", "axis_250"),
                                 ("**贴体：(Δx/3, 0) − (0, 0)**", "fitted_x1of3_250", "fitted_250"),
                                 ("点阵（只转墙）：(Δx/3, 0) − (0, 0)（第四轮）", "walls_x1of3_250", "walls_250"),
                                 ("轴对齐：(Δx/3, 0) − (0, 0)（第四轮）", "axis_x1of3_250", "axis_250")):
        if first in statistics and second in statistics:
            translation[label] = difference(first, second)
            lines.append(f"| {label} | " + " | ".join(f"{translation[label][key]:+.3f}" for key in quantities) + " |")
    walls = [group for group in ("walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250")
             if group in statistics]
    if len(walls) == 4:
        spread = {key: max(statistics[group]["deviation"][key]["mean"] for group in walls)
                  - min(statistics[group]["deviation"][key]["mean"] for group in walls) for key in quantities}
        lines.append("| 点阵（只转墙）四种平移之间的极差（第四轮） | " + " | ".join(f"{spread[key]:.3f}" for key in quantities) + " |")
    lines += ["", "均匀盖速，250²。前几轮的运行：窗口 80.6–100.6（截在 t = 100.65 后取最后 20 个时间单位，同第四轮）；轴对齐、"
              "只转墙 (0, 0) 是第二轮的 3 次、5 次，三种平移是第四轮的各 1 次。本轮贴体的两次：(Δx/3, 0) 那次在 t = 70.56 判了平稳、"
              "停在 t = 100.02，所以两次都截在 t = 100.05，窗口 80.05–100.05（流动已平稳，差 0.6 个时间单位的窗口不影响比较）。"]
    write_table("uniform_lid.md", lines)
    (CACHE / "uniform_lid.json").write_text(json.dumps({"statistics": statistics, "translation": translation},
                                                       indent=1, default=float), encoding="utf-8")

    # near the walls: this round's runs against the lattice ones
    near = {}
    for group in ("axis_250", "fitted_250", "par_cut_250", "cut_cut_250", "axis_500", "fitted_500", "par_cut_500",
                  "cut_cut_500"):
        resolution, kind, label, members = groups[group]
        entry = near_wall_summary(resolution, members, round5.WINDOWS["80-100"][resolution])
        if entry:
            near[group] = dict(entry, label=label, resolution=resolution, kind=kind, lid="光滑")
    for group, (resolution, label, members) in uniform.items():
        if group in ("walls_250", "walls_x1of3_250", "fitted_250", "fitted_x1of3_250"):
            entry = near_wall_summary(resolution, members, 100.65)
            if entry:
                near["uniform_" + group] = dict(entry, label=label, resolution=resolution,
                                                kind="fitted" if group.startswith("fitted") else "cut_cut", lid="均匀")
    lines = ["| 盖速 | 分辨率 | 组 | 快照 | 第一层中位数 / Δx | p5 | 最小 | < 0.25Δx | 下限起作用的对 | "
             "每步穿进固体的壁面对，每单位墙长（每步共） | 穿进固体的流体粒子，每单位墙长（最多） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for group, entry in near.items():
        layer = entry["first_layer"]
        solid = ("—" if entry["solid_pairs_per_length"] is None else
                 f"{entry['solid_pairs_per_length']:.2f}（{entry['solid_pairs']:.1f}）")
        floor = "—" if entry["floor_share"] is None else f"{100 * entry['floor_share']:.2f} %"
        lines.append(f"| {entry['lid']} | {entry['resolution']}² | {entry['label']} | {entry['snapshots']} | "
                     f"{layer['median']:.3f} | {layer['p5']:.3f} | {layer['min']:.3f} | "
                     f"{100 * layer['below_floor']:.2f} % | {floor} | {solid} | "
                     f"{entry['inside_per_length']:.2f}（{entry['inside_max']}） |")
    lines += ["", "窗口 80–100 的快照（盒子坐标）；规则同第五轮 near_wall.md：第一层 = 离墙 1.5Δx 以内、离角 4Δx 以外的流体粒子到"
              "最近墙面的距离；壁面对是非有限值检查的计数（本机每 1000 步，远端每 2000 步），已除以 2；周长 4L。没有计数的"
              "（第二轮的运行没开计数）记“—”。"]
    write_table("near_wall.md", lines)
    (CACHE / "near_wall.json").write_text(json.dumps(near, indent=1, default=float), encoding="utf-8")
    cavity_figure(gaps, near)
    return 0


def cavity_figure(gaps: dict, near: dict) -> None:
    from matplotlib.lines import Line2D
    round4 = _round4()
    plt = style()
    colours = {"psi_min": "#1f3b73", "u_min": "#2a9d8f", "v_max": "#e76f51", "v_min": "#8e5ea2"}
    markers = {"psi_min": "o", "u_min": "s", "v_max": "^", "v_min": "D"}
    offsets = {"psi_min": -0.21, "u_min": -0.07, "v_max": 0.07, "v_min": 0.21}
    kinds = ("fitted", "par_cut", "cut_cut")
    names = {"fitted": "fitted walls\n(this round)", "par_cut": "walls parallel,\nfluid cut (round 5)",
             "cut_cut": "lattice walls\n(round 4)"}
    figure, axes = plt.subplots(1, 3, figsize=(9.4, 3.0), constrained_layout=True,
                                gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    with open(FIGURES / "round6_cavity.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "resolution", "group", "quantity", "gap_percent", "low", "high"])
        for axis_plot, window in zip(axes[:2], ("80-100", "90-110")):
            for index, kind in enumerate(kinds):
                for resolution, filled in ((250, True), (500, False)):
                    for suffix in ("", "_repeat"):
                        group = f"{kind}_{resolution}{suffix}"
                        cell = gaps.get(window, {}).get(group)
                        if not cell:
                            continue
                        for key in round4.QUANTITIES:
                            mean, low, high = cell[key]
                            writer.writerow([window, resolution, group, key, f"{mean:.5f}", f"{low:.5f}", f"{high:.5f}"])
                            x = index + offsets[key] + (0.0 if resolution == 250 else 0.035) + (0.035 if suffix else 0)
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
        axes[1].sharey(axes[0])
    handles = [Line2D([], [], marker=markers[key], color=colours[key], linestyle="none", markersize=4.5,
                      label=round4.SYMBOLS[key]) for key in round4.QUANTITIES]
    handles += [Line2D([], [], marker="o", color="0.35", linestyle="none", markersize=4.5, label="250²"),
                Line2D([], [], marker="o", color="0.35", markerfacecolor="white", linestyle="none", markersize=4.5,
                       label="500²")]
    figure.legend(handles=handles, loc="outside upper center", ncol=6, fontsize=7)
    # the first-layer distance distribution, 250^2 smooth lid
    edges = np.linspace(-0.25, 1.5, 71)
    palette = {"axis": "#9a9a9a", "fitted": "#2a9d8f", "cut_cut": "#1f3b73", "par_cut": "#e76f51"}
    labels = {"axis": "axis-aligned", "fitted": "fitted walls", "cut_cut": "lattice walls", "par_cut": "round 5 parallel"}
    with open(FIGURES / "round6_first_layer.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "bin_low_over_dx", "bin_high_over_dx", "density"])
        for group in ("axis_250", "cut_cut_250", "fitted_250"):
            entry = near.get(group)
            if not entry:
                continue
            density = np.asarray(entry["histogram"])
            for low, high, value in zip(edges[:-1], edges[1:], density):
                writer.writerow([group, f"{low:.4f}", f"{high:.4f}", f"{value:.6f}"])
            axes[2].step(edges[:-1], density, where="post", color=palette[entry["kind"]], linewidth=0.9,
                         label=labels[entry["kind"]])
    axes[2].axvline(0.25, color="0.6", linewidth=0.5, linestyle="--")
    axes[2].set_xlim(edges[0], edges[-1])
    axes[2].set_title("first fluid layer, 250², t = 80–100", fontsize=8)
    axes[2].set_xlabel("distance to the wall / dx")
    axes[2].set_ylabel("probability density")
    axes[2].legend(fontsize=6)
    figure.savefig(FIGURES / "round6_cavity.png", dpi=200)


# ------------------------------------------------------------------------------------------------ 3.3 Taylor-Couette
COUETTE = ROUND / "couette"
COUETTE_RUNS = {(10, "lattice"): [f"r10_lattice_r{index}" for index in (1, 2, 3)],
                (10, "fitted"): [f"r10_fitted_r{index}" for index in (1, 2, 3)],
                (20, "lattice"): [f"r20_lattice_r{index}" for index in (1, 2)],
                (20, "fitted"): [f"r20_fitted_r{index}" for index in (1, 2)]}


def couette_run(name: str) -> dict | None:
    directory = COUETTE / name
    if not (directory / "summary.json").exists():
        return None
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "history.csv", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    start = summary["average_window"][0]
    window = [row for row in history if float(row["time"]) >= start - 1e-9]
    # the counters of a sample cover the steps since the previous sample
    steps = [int(row["step"]) for row in history]
    sample_steps = [steps[0]] + [second - first for first, second in zip(steps, steps[1:])]
    steps_in_window = sum(sample_steps[index] for index, row in enumerate(history) if float(row["time"]) >= start - 1e-9)
    solid_pairs = sum(int(row["solid_side_pairs"]) for row in window) / 2.0 / steps_in_window
    counted = sum(int(row["counted_pairs"]) for row in window) / 2.0 / steps_in_window
    floor = sum(int(row["floor_pairs"]) for row in window) / 2.0 / steps_in_window
    perimeter = 2.0 * math.pi * (0.5 + 1.0)
    return {"name": name, "velocity": summary["velocity_l2_relative_particles"],
            "velocity_centre": summary["velocity_l2_relative"],
            "pressure": summary["pressure_l2_relative_particles"],
            "torque": summary["torque_relative_error_particles"], "torque_centre": summary["torque_relative_error"],
            "inside_mean": float(np.mean([int(row["inside_solid"]) for row in window])),
            "inside_max": max(int(row["inside_solid"]) for row in history),
            "solid_pairs": solid_pairs, "solid_pairs_per_length": solid_pairs / perimeter,
            "floor_share": floor / counted if counted else None, "walls": summary["walls"],
            "alive_constant": summary["alive_constant"], "fallbacks": summary["gradient_fallbacks"],
            "steps_per_second": summary.get("steps_per_second")}


def couette(arguments) -> int:
    results = {}
    lines = ["| R1/h | 壁面 | 次数 | v_θ 相对 L2（各次） | 均值 | 力矩误差（各次） | 力矩误差（箱中心拟合） | 壁面粒子 | "
             "穿进固体的流体粒子：窗口平均（全程最多） | 每步穿进固体的壁面对（每单位墙长） | 下限起作用的对 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ratio, layout), names in COUETTE_RUNS.items():
        runs = [entry for entry in (couette_run(name) for name in names) if entry]
        if not runs:
            continue
        results[f"r{ratio}_{layout}"] = runs
        lines.append(f"| {ratio} | {'贴体' if layout == 'fitted' else '点阵'} | {len(runs)} | "
                     + ", ".join(f"{entry['velocity']:.3e}" for entry in runs) + " | "
                     f"{np.mean([entry['velocity'] for entry in runs]):.3e} | "
                     + ", ".join(f"{100 * entry['torque']:+.4f} %" for entry in runs) + " | "
                     + ", ".join(f"{100 * entry['torque_centre']:+.3f} %" for entry in runs) + " | "
                     f"{runs[0]['walls']:,} | "
                     + ", ".join(f"{entry['inside_mean']:.2f}（{entry['inside_max']}）" for entry in runs) + " | "
                     + ", ".join(f"{entry['solid_pairs']:.1f}（{entry['solid_pairs_per_length']:.2f}）" for entry in runs)
                     + " | " + ", ".join("—" if entry["floor_share"] is None else f"{100 * entry['floor_share']:.2f} %"
                                         for entry in runs) + " |")
    lines += ["", "R1 = 0.5，R2 = 1，Re 20，c0 = 20，到 t = 40，平均 35–40（`taylor_couette.py`）。v_θ 相对 L2、力矩误差对每个"
              "粒子自己半径上的解析值（主度量，同 R4.8）；箱中心拟合是旧的度量（箱宽 Δx，平均半径偏离箱中心）。穿进固体的流体"
              "粒子：r < R1 或 r > R2，每 0.1 个时间单位采样一次；壁面对（`V7_WALL_CROSSING_PAIR_COUNTERS=1`）除以 2，"
              "周长 2π(R1 + R2)。点阵的几次是本轮同样设置重跑的（第二轮 3 次 8.82e−4、第四轮 3 次 7.78e−4，R1/h = 20 "
              "第二轮 8.55e−4）。"]
    write_table("couette.md", lines)
    (CACHE / "couette.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    couette_figure()
    return 0


def couette_figure() -> None:
    """v_theta - v_exact (the particles' own radii) against r, the mean over the runs of each (ratio, layout)."""
    plt = style()
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True)
    palette = {"lattice": "#1f3b73", "fitted": "#2a9d8f"}
    with open(FIGURES / "couette_profile.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ratio", "layout", "runs", "r", "v_minus_exact"])
        for axis, ratio in zip(axes, (10, 20)):
            for layout in ("lattice", "fitted"):
                profiles = [np.load(COUETTE / name / "profile.npz") for name in COUETTE_RUNS[(ratio, layout)]
                            if (COUETTE / name / "profile.npz").exists()]
                if not profiles:
                    continue
                radius = profiles[0]["mean_radius"]
                error = np.mean([profile["velocity"] - profile["exact_velocity_particles"] for profile in profiles],
                                axis=0)
                for value_r, value_e in zip(radius, error):
                    writer.writerow([ratio, layout, len(profiles), f"{value_r:.6f}", f"{value_e:.6e}"])
                axis.plot(radius, 1e3 * error, color=palette[layout], linewidth=1.0,
                          label=f"{'fitted' if layout == 'fitted' else 'lattice'} walls ({len(profiles)} runs)")
            axis.axhline(0.0, color="0.7", linewidth=0.5)
            axis.set_title(f"Taylor–Couette, R1/h = {ratio}", fontsize=8)
            axis.set_xlabel("r")
            axis.set_xlim(0.5, 1.0)
        axes[0].set_ylabel("v_θ − v_θ,exact (× 10⁻³, U = Ω1 R1 = 1)")
        axes[0].legend(fontsize=6.5)
    figure.savefig(FIGURES / "couette_profile.png", dpi=200)


# ------------------------------------------------------------------------------------------------ 3.4 hydrostatic, smoke
HYDROSTATIC = ROUND / "hydrostatic"
HYDROSTATIC_GEOMETRIES = {"hexagon": "正六边形", "triangle": "正三角形", "circle": "圆（流体在内）",
                          "box_cylinder": "盒中圆柱（流体在外）"}


def hydrostatic(arguments) -> int:
    lines = ["| 容器 | 壁面 | t | \\|v\\| 最大 / √(gH)（末 1/5 段） | \\|v\\| rms / √(gH)（末 1/5 段） | 末态 \\|v\\| 最大 | "
             "压力误差 rms（ρgH，去电平） | 离墙最小距离 / Δx（全程） | 粒子数守恒 | 梯度回退 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for geometry, label in HYDROSTATIC_GEOMETRIES.items():
        for layout, layout_label in (("lattice", "点阵"), ("lattice_r2", "点阵（第 2 次）"), ("fitted", "贴体"),
                                     ("fitted_r2", "贴体（第 2 次）"),
                                     ("fitted_first_rule", "贴体（第一版归属规则，7aa01ea）")):
            path = HYDROSTATIC / f"{geometry}_{layout}" / "summary.json"
            if not path.exists():
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            results[f"{geometry}_{layout}"] = summary
            final, tail = summary["final"], summary["last_fifth"]
            lines.append(f"| {label} | {layout_label} | {summary['time']:.1f} | "
                         f"{tail['speed_maximum_over_scale']:.2e} | {tail['speed_root_mean_square_over_scale']:.2e} | "
                         f"{final['speed_maximum_over_scale']:.2e} | "
                         f"{final['pressure_error_root_mean_square_over_scale']:.2e} | "
                         f"{summary['whole_run']['wall_distance_minimum_over_spacing']:+.3f} | "
                         f"{'是' if not summary.get('failed') else '否'} | {summary['whole_run']['gradient_fallbacks']} |")
    lines += ["", "|g| = 10，Δx 0.004，h = 0.02，c0 = 100，从静止跑到 t = 10（`hydrostatic.py`）；速度以 √(gH) 为单位，"
              "H 是容器沿 g 的高度。点阵的几次是本轮重跑的（R4.8 的数是第一、二、四轮的）。"]
    write_table("hydrostatic.md", lines)
    (CACHE / "hydrostatic.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    return 0


SMOKE = ROUND / "smoke" / "box_run"
SMOKE_RUNS = {"cube_lattice": "3-D 旋转立方体 N = 50（只转墙），点阵", "cube_fitted": "3-D 旋转立方体 N = 50（只转墙），贴体",
              "couette3d_lattice": "3-D Taylor–Couette（带端板），点阵",
              "couette3d_fitted": "3-D Taylor–Couette（带端板），贴体"}


def smoke(arguments) -> int:
    lines = ["| 运行 | t | 粒子数守恒 | 动能（末） | 最大速度（末） | 最大速度（全程） | 离墙最小距离 / Δx（全程最小） | "
             "流体在区域外（每次采样平均，最多） | 每步穿进固体的壁面对 | 溢出、回退 | 步 / s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for name, label in SMOKE_RUNS.items():
        directory = SMOKE / name
        if not (directory / "series.csv").exists():
            continue
        with open(directory / "series.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        first, last = rows[0], rows[-1]
        alive = {int(row["alive"]) for row in rows}
        outside = [int(row["outside_box_count"]) for row in rows]
        solid = None
        path = directory / "pair_counters.jsonl"
        if path.exists():
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            steps = sum(record["steps"] for record in records)
            solid = sum(record["solid_side_pairs"] for record in records) / 2.0 / steps if steps else None
        flags = max(int(row["overflow"]) for row in rows), max(int(row["gradient_fallbacks"]) for row in rows)
        results[name] = {"time": float(last["time"]), "alive": sorted(alive), "kinetic_energy": float(last["kinetic_energy"]),
                         "speed_last": float(last["speed_maximum"]),
                         "speed_maximum": max(float(row["speed_maximum"]) for row in rows),
                         "wall_distance_minimum": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
                         "outside_mean": float(np.mean(outside)), "outside_max": max(outside), "solid_pairs": solid,
                         "overflow": flags[0], "gradient_fallbacks": flags[1],
                         "steps_per_second": float(np.median([float(row["steps_per_second"]) for row in rows[1:]]))}
        entry = results[name]
        lines.append(f"| {label} | {entry['time']:.2f} | {'是' if len(alive) == 1 else '否 ' + str(sorted(alive))} | "
                     f"{entry['kinetic_energy']:.6g} | {entry['speed_last']:.4f} | {entry['speed_maximum']:.4f} | "
                     f"{entry['wall_distance_minimum']:+.3f} | {entry['outside_mean']:.2f}（{entry['outside_max']}） | "
                     + ("—" if solid is None else f"{solid:.1f}") + f" | {flags[0]}、{flags[1]} | "
                     f"{entry['steps_per_second']:.0f} |")
    for first, second in (("cube_fitted", "cube_lattice"), ("couette3d_fitted", "couette3d_lattice")):
        if first in results and second in results:
            ratio = results[first]["kinetic_energy"] / results[second]["kinetic_energy"] - 1.0
            lines.append(f"| 动能：{SMOKE_RUNS[first]} 对点阵 | | | {100 * ratio:+.3f} % | | | | | | | |")
    lines += ["", "`box_run.py`，单卡（本机 1 号卡之外的 0 号卡），非有限值检查每 1000 步（对计数开着，已除以 2）。"
              "立方体到 t = 5（同第二轮 5.1），3-D Taylor–Couette 到 t = 10。离墙距离、区域外的流体由图元算。"]
    write_table("smoke.md", lines)
    (CACHE / "smoke.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--force", action="store_true", help="recompute the cached geometries")
    for name in ("cavity", "couette", "hydrostatic", "smoke"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    return {"generation": generation, "cavity": cavity, "couette": couette, "hydrostatic": hydrostatic,
            "smoke": smoke}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
