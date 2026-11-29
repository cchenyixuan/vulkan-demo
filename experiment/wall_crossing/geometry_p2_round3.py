"""
geometry_p2_round3.py - general geometry phase 2, round 3 (claude/general_geometry_phase2_report.md 第三轮): the
layered walls' seeding independent of the lattice's turn (lattice_fill.layer_seeding poisson), then the defaults.
Tables in claude/general_geometry_phase2/round3/tables/, figure and data in claude/general_geometry_phase2/round3/.

    python -m experiment.wall_crossing.geometry_p2_round3 calibrate [--radius R ...]   3.2: r_min on flat walls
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

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round3"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round3"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 3.2 calibration
# flat walls: one half-space through the origin, the lattice not turned; 2-D: the wall at 0, 30, 45 degrees to the
# lattice; 3-D: normals (0, 0, 1), (1, 1, 0) / sqrt 2, (1, 1, 1) / sqrt 3 and a general one. dx = 1, h = 5 dx (2-D) /
# 4 dx (3-D, the 3-D cases' h / dx); the density of every layer in a centred window (2-D: a length of WINDOW_2D dx;
# 3-D: a square of WINDOW_3D dx), its seeds averaged over CALIBRATION_SEEDS (the generator uses POISSON_SEED alone)
ORIENTATIONS_2D = {"0°": 0.0, "30°": 30.0, "45°": 45.0}
ORIENTATIONS_3D = {"(0, 0, 1)": (0.0, 0.0, 1.0), "(1, 1, 0)/√2": (1.0, 1.0, 0.0), "(1, 1, 1)/√3": (1.0, 1.0, 1.0),
                   "一般方向 (0.31, −0.52, 0.79)": (0.31, -0.52, 0.79)}
HALF_EXTENT = {2: 800.0, 3: 60.0}
WINDOW_2D, WINDOW_3D = 1200.0, 70.0
SUPPORT = {2: 5.0, 3: 4.0}
CALIBRATION_SEEDS = (20261129, 1, 2)


def flat_wall(dimension: int, normal) -> tuple:
    """(geometry, lattice points, sigma, region) of the flat wall with the fluid on the side normal points to."""
    from experiment.v7.utils.wall_geometry_v7 import (lattice_points, parse_wall_geometry, rotation_matrix,
                                                      signed_distance)
    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    half = HALF_EXTENT[dimension]
    lower, upper = [-half] * dimension, [half] * dimension
    geometry = parse_wall_geometry({
        "primitives": [{"type": "half_space", "name": "wall", "point": [0.0] * dimension,
                        "normal": [float(value) for value in normal[:dimension]]}],
        "bodies": [{"name": "fixed", "velocity": [0.0] * dimension}],
        "lattice_fill": {"fluid_material": "water", "wall_material": "wall", "origin": [0.0] * dimension,
                         "extent": {"lower": lower, "upper": upper}, "wall_layout": "layered",
                         "layer_seeding": "poisson"}}, dimension)
    spacing, support = 1.0, SUPPORT[dimension]
    points = lattice_points(spacing, geometry.lattice_fill.origin, rotation_matrix(0.0), np.array(lower + [0.0] * (3 - dimension)),
                            np.array(upper + [0.0] * (3 - dimension)), dimension)
    region = AnalyticRegion(geometry, geometry.lattice_fill.extent_lower, geometry.lattice_fill.extent_upper, support,
                            spacing)
    # only the band matters (sigma beyond it is not used by poisson_seeds)
    depth_along = -(points[:, :dimension] @ normal[:dimension])
    band = (depth_along > -3.0) & (depth_along < support + 4.0)
    points = points[band]
    sigma = signed_distance(geometry, points, reach=region.reach, scale=region.scale)
    return geometry, points, sigma, region, normal


def window_density(positions: np.ndarray, layers: np.ndarray, layer_count: int, normal: np.ndarray,
                   dimension: int) -> list:
    if dimension == 2:
        tangent = np.array([-normal[1], normal[0], 0.0])
        inside = np.abs(positions @ tangent) < WINDOW_2D / 2
        return [float((inside & (layers == k)).sum() / WINDOW_2D) for k in range(layer_count)]
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, helper)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    inside = (np.abs(positions @ first) < WINDOW_3D / 2) & (np.abs(positions @ second) < WINDOW_3D / 2)
    return [float((inside & (layers == k)).sum() / WINDOW_3D ** 2) for k in range(layer_count)]


def calibrate(arguments) -> int:
    from experiment.v7.utils.wall_layers_v7 import POISSON_MINIMUM_DISTANCE, layer_depths, poisson_seeds
    record = {}
    lines = []
    # the literal half-spacing lattice (no jitter): the density by orientation, one seed
    plain = ["**不抖动的 Δx/2 点阵**（任务书 3.1 的字面做法，固定种子一次；每格是各层平均）：", "",
             "| 维 | r_min / Δx | 各朝向的密度 | 朝向之间最大差 |", "|---|---|---|---|"]
    for dimension, radii in ((2, (0.75, 0.70, 0.665)), (3, (0.83, 0.76, 0.747))):
        orientations = ORIENTATIONS_2D if dimension == 2 else ORIENTATIONS_3D
        walls = {name: flat_wall(dimension, (-np.sin(np.radians(value)), np.cos(np.radians(value)))
                                 if dimension == 2 else value) for name, value in orientations.items()}
        for radius in radii:
            means = {}
            for name, (geometry, points, sigma, region, normal) in walls.items():
                positions, layers, _ = poisson_seeds(region, points, sigma, np.eye(3), "round", minimum_distance=radius,
                                                     jitter=0.0)
                means[name] = float(np.mean(window_density(positions, layers,
                                                           layer_depths(1.0, SUPPORT[dimension]).size, normal,
                                                           dimension)))
                record[f"plain|{dimension}|{radius}|{name}"] = means[name]
            spread = (max(means.values()) - min(means.values())) / float(np.mean(list(means.values())))
            plain.append(f"| {dimension}-D | {radius:.3f} | " + "；".join(f"{name} {value:.3f}" for name, value in means.items())
                         + f" | {100 * spread:.0f} % |")
            print(plain[-1], flush=True)
    lines += plain + ["", "所以候选点在自己的 Δx/2 小格里均匀抖动一次（固定种子）；下面是抖动后的标定。", ""]
    for dimension in (2, 3):
        orientations = ORIENTATIONS_2D if dimension == 2 else ORIENTATIONS_3D
        radii = sorted(set([POISSON_MINIMUM_DISTANCE[dimension]] + [float(value) for value in
                                                                      (arguments.radius_2d if dimension == 2
                                                                       else arguments.radius_3d)]))
        walls = {}
        for name, orientation in orientations.items():
            if dimension == 2:
                angle = np.radians(orientation)
                normal = (-np.sin(angle), np.cos(angle))
            else:
                normal = orientation
            walls[name] = flat_wall(dimension, normal)
        header = (["| r_min / Δx | " + " | ".join(f"{name}：均值（各层）" for name in orientations)
                   + " | 各朝向均值对 1/Δx^(d−1) 最大偏差 | 朝向之间最大差 | 判读（≤ 2 %、≤ 3 %） |",
                   "|---|" + "---|" * (len(orientations) + 3)])
        rows = []
        for radius in radii:
            means, cells = {}, []
            for name, (geometry, points, sigma, region, normal) in walls.items():
                per_layer_all = []
                for seed in CALIBRATION_SEEDS:
                    positions, layers, _ = poisson_seeds(region, points, sigma, np.eye(3), "round",
                                                         minimum_distance=radius, seed=seed)
                    per_layer_all.append(window_density(positions, layers, layer_depths(1.0, SUPPORT[dimension]).size,
                                                        normal, dimension))
                per_layer = np.mean(per_layer_all, axis=0)
                fixed_seed = float(np.mean(per_layer_all[0]))
                means[name] = float(per_layer.mean())
                cells.append(f"{means[name]:.3f}（{per_layer.min():.3f}–{per_layer.max():.3f}；固定种子 {fixed_seed:.3f}）")
                record[f"{dimension}|{radius}|{name}"] = {"mean": means[name], "per_layer": per_layer.tolist(),
                                                          "fixed_seed": fixed_seed}
            deviation = max(abs(value - 1.0) for value in means.values())
            spread = (max(means.values()) - min(means.values())) / float(np.mean(list(means.values())))
            verdict = "过" if deviation <= 0.02 and spread <= 0.03 else "没过"
            rows.append(f"| {radius:.3f}{'（代码里的值）' if radius == POISSON_MINIMUM_DISTANCE[dimension] else ''} | "
                        + " | ".join(cells) + f" | {100 * deviation:.1f} % | {100 * spread:.1f} % | {verdict} |")
            print(rows[-1], flush=True)
        lines += [f"**{dimension}-D**（每层的点数 / 窗口{'长度' if dimension == 2 else '面积'}，单位 1/Δx^{dimension - 1}；"
                  f"{len(CALIBRATION_SEEDS)} 个种子平均）：", ""] + header + rows + [""]
    write_table("calibration.md", lines + [
        "平墙：一个半空间过原点，点阵不转；2-D 墙与点阵成 0°、30°、45°，3-D 墙的法向如表头。Δx = 1，h = 5Δx（2-D）/ 4Δx（3-D，"
        "与 3-D 算例相同）。用生成器自己的 `poisson_seeds`（候选、抖动、归层、投影、按 r_min 挑；不松弛，松弛不改点数）；"
        f"窗口：2-D 墙上居中 {WINDOW_2D:g}Δx 长，3-D 墙上居中 {WINDOW_3D:g}Δx 见方；每格是各层密度的平均（括号里各层的最小–最大，"
        f"和生成器用的固定种子单独一次的平均），{len(CALIBRATION_SEEDS)} 个种子平均。"])
    save("calibration.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 4.1 generation
GENERATION_LABELS = {
    "cavity_2d_n250_box_lattice": "轴对齐方腔 250²", "cavity_2d_n250_rot30_walls": "旋转方腔 30° 250²",
    "cavity_2d_n250_rot45_walls": "旋转方腔 45° 250²", "hydrostatic_2d_hexagon": "正六边形",
    "hydrostatic_2d_triangle": "正三角形（锐角）", "hydrostatic_2d_circle": "圆（流体在内）",
    "taylor_couette_2d_r10": "Taylor–Couette 环形 R1/h = 10", "taylor_couette_2d_r20": "Taylor–Couette 环形 R1/h = 20",
    "hydrostatic_2d_box_cylinder": "盒中圆柱", "cavity3d_n50_rot30_walls": "3-D 立方体 N = 50（转 30°）",
    "cavity3d_n50_rot45_walls": "3-D 立方体 N = 50（转 45°，法向 (1, 1, 0)/√2）", "taylor_couette_3d": "3-D 圆柱加端板"}


def layer_area(geometry, depth: float):
    """3-D: the area of the round layer at depth d behind the wall, analytic for a box of six half-spaces (Steiner:
    S + 2 pi (a + b + c) d + 4 pi d^2) and for the 3-D Taylor-Couette (two cylinders about z, two plates: the
    cylinder parts, the plates' rings and the four quarter-tori of the edges); None otherwise."""
    from experiment.v7.utils.wall_geometry_v7 import PRIMITIVE_HALF_SPACE
    primitives = geometry.primitives
    if len(primitives) == 6 and all(primitive.kind == PRIMITIVE_HALF_SPACE for primitive in primitives):
        normals = np.array([primitive.direction for primitive in primitives])
        points = np.array([primitive.point for primitive in primitives])
        sides = []
        used = set()
        for first in range(6):
            if first in used:
                continue
            second = next(index for index in range(6) if index != first and index not in used
                          and np.dot(normals[first], normals[index]) < -0.999)
            used |= {first, second}
            sides.append(abs(np.dot(points[second] - points[first], normals[first])))
        a, b, c = sides
        return 2.0 * (a * b + b * c + c * a) + 2.0 * np.pi * (a + b + c) * depth + 4.0 * np.pi * depth ** 2
    kinds = sorted(primitive.kind for primitive in primitives)
    cylinders = [primitive for primitive in primitives if primitive.kind != PRIMITIVE_HALF_SPACE]
    planes = [primitive for primitive in primitives if primitive.kind == PRIMITIVE_HALF_SPACE]
    if len(cylinders) == 2 and len(planes) == 2:
        radii = sorted(float(primitive.radius) for primitive in cylinders)
        inner, outer = radii
        height = abs(float(np.dot(np.asarray(planes[1].point) - np.asarray(planes[0].point), planes[0].direction)))
        d = depth
        return (2.0 * np.pi * (inner - d) * height + 2.0 * np.pi * (outer + d) * height
                + 2.0 * np.pi * (outer ** 2 - inner ** 2)
                + 2.0 * 2.0 * np.pi * d * (outer * np.pi / 2.0 + d) + 2.0 * 2.0 * np.pi * d * (inner * np.pi / 2.0 - d))
    del kinds
    return None


def layer_counts(geometry, walls: np.ndarray, layers: np.ndarray, layer_count: int, spacing: float) -> dict:
    """Per layer: the count against length / dx (2-D, the closed loops of wall_layers_v7.layer_loops: per layer and per
    loop) or area / dx^2 (3-D, layer_area)."""
    from experiment.v7.utils.wall_layers_v7 import layer_loops
    depths = (np.arange(layer_count) + 0.5) * spacing
    rows = []
    for k in range(layer_count):
        count = int((layers == k).sum())
        if geometry.dimension == 2:
            loops = layer_loops(walls, layers, k, spacing)
            length = float(sum(spacings.sum() for _, spacings in loops)) / spacing
            loop_deviation = [ordered.size / (spacings.sum() / spacing) - 1.0 for ordered, spacings in loops]
            rows.append({"layer": k, "count": count, "expected": length, "deviation": count / length - 1.0,
                         "loops": len(loops), "loop_deviation_maximum": max(loop_deviation, key=abs)})
        else:
            area = layer_area(geometry, float(depths[k]))
            expected = None if area is None else area / spacing ** 2
            rows.append({"layer": k, "count": count, "expected": expected,
                         "deviation": None if expected is None else count / expected - 1.0})
    return {"rows": rows,
            "maximum": max((abs(row["deviation"]) for row in rows if row["deviation"] is not None), default=None),
            "loop_maximum": max((abs(row["loop_deviation_maximum"]) for row in rows if "loop_deviation_maximum" in row),
                                default=None)}


def generation_one(case_name: str) -> dict:
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    from experiment.wall_crossing import general_geometry_round6 as round6
    from experiment.wall_crossing import geometry_p2_round1 as round1
    case, record, output, seconds = round1.load_quiet(CASES / case_name / "case.yaml")
    geometry = case.numerics.wall_crossing.geometry
    fill = geometry.lattice_fill
    dimension = geometry.dimension
    _, support, spacing, _ = round6.load_geometry(case_name)
    lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
    scale = length_scale(geometry, lower, upper)
    layered = record["layered"]
    walls = layered.positions
    tree = cKDTree(walls[:, :dimension])
    nearest, _ = tree.query(walls[:, :dimension], k=2)
    samples, _, outside = round6.band_samples(geometry, lower, upper, (layered.layer_count - 0.5) * spacing,
                                              spacing / (8.0 if dimension == 2 else 3.0), scale, support)
    gap, _ = tree.query(samples[:, :dimension])
    counts = layer_counts(geometry, walls, layered.layers, layered.layer_count, spacing)
    out = {"case": case_name, "dimension": dimension, "seeding": layered.seeding, "walls": int(walls.shape[0]),
           "candidates": layered.seeds, "skipped": layered.removed_duplicate, "removed_deep": layered.removed_deep,
           "iterations": layered.iterations, "converged": layered.converged,
           "nearest_minimum": float(nearest[:, 1].min() / spacing), "nearest_mean": float(nearest[:, 1].mean() / spacing),
           "close_pairs": int(tree.query_pairs(0.8 * spacing, output_type="ndarray").shape[0]),
           "gap_maximum": float(gap.max() / spacing), "counts": counts,
           "wall_seconds": layered.seconds_seed + layered.seconds_relax, "load_seconds": seconds}
    relaxed = record.get("fluid_relax")
    if relaxed is not None:
        out.update({"fluid_iterations": relaxed.iterations, "fluid_seconds": relaxed.seconds})
    np.save(CACHE / f"walls_{case_name}.npy", walls)
    np.save(CACHE / f"layers_{case_name}.npy", layered.layers)
    save(f"generation_{case_name}.json", out)
    return out


def generation(arguments) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    names = arguments.cases or ([f"{source}_layered_poisson" for source in GENERATION_LABELS]
                                + ["cavity_2d_n250_rot45_walls_layered_round", "taylor_couette_2d_r10_layered_round"])
    for name in names:
        if arguments.cached and (CACHE / f"generation_{name}.json").exists():
            continue
        entry = generation_one(name)
        print(f"{name}: walls {entry['walls']}, NN {entry['nearest_minimum']:.3f}, pairs {entry['close_pairs']}, gap "
              f"{entry['gap_maximum']:.3f}, layer deviation {entry['counts']['maximum']}, loops "
              f"{entry['counts']['loop_maximum']}, iterations {entry['iterations']}, wall {entry['wall_seconds']:.1f} s",
              flush=True)
    return 0


def generation_table(arguments) -> int:
    from experiment.wall_crossing import geometry_p2_round1 as round1
    old = json.loads((round1.CACHE / "generation.json").read_text(encoding="utf-8"))
    label_of_source = {source: label for label, source in round1.GENERATION.items()}
    lines = ["| 几何 | 撒种 | 最近邻最小 / Δx（≥ 0.8） | 最大空隙 / Δx（2-D ≤ 0.8，3-D ≤ 0.9） | 每层点数最大偏差（≤ 3 %） | "
             "2-D 最差的一个闭合环 | 壁面松弛次数 | 壁面粒子 | 判定 |", "|---|---|---|---|---|---|---|---|---|"]
    verdicts = {}
    for source, label in GENERATION_LABELS.items():
        path = CACHE / f"generation_{source}_layered_poisson.json"
        if not path.exists():
            lines.append(f"| {label} | poisson | 没算 | | | | | | |")
            verdicts[source] = False
            continue
        entry = json.loads(path.read_text(encoding="utf-8"))
        gap_limit = 0.8 if entry["dimension"] == 2 else 0.9
        layer_maximum = entry["counts"]["maximum"]
        passed = (entry["nearest_minimum"] >= 0.8 and entry["gap_maximum"] <= gap_limit
                  and layer_maximum is not None and layer_maximum <= 0.03)
        if source != "hydrostatic_2d_triangle":     # acute: out of the supported range, reported only
            verdicts[source] = passed
        failed = [item for item, ok in (("最近邻", entry["nearest_minimum"] >= 0.8),
                                        ("空隙", entry["gap_maximum"] <= gap_limit),
                                        ("层点数", layer_maximum is not None and layer_maximum <= 0.03)) if not ok]
        loop = entry["counts"]["loop_maximum"]
        lines.append(f"| {label} | **poisson** | {entry['nearest_minimum']:.3f} | {entry['gap_maximum']:.3f} | "
                     + ("—" if layer_maximum is None else f"{100 * layer_maximum:.1f} %") + " | "
                     + ("—" if loop is None else f"{100 * loop:.1f} %") + f" | {entry['iterations']} | {entry['walls']:,} | "
                     + ("过" if passed else "**没过**（" + "、".join(failed) + "）")
                     + ("（锐角，不计）" if source == "hydrostatic_2d_triangle" else "") + " |")
        # the old seeding: round 1's 4.1 numbers; the layer counts of the two comparisons (computed this round)
        lattice_path = CACHE / f"generation_{source}_layered_round.json"
        old_entry = old.get(f"{label_of_source.get(source, '')}|round")
        if lattice_path.exists():
            lattice = json.loads(lattice_path.read_text(encoding="utf-8"))
            lines.append(f"| | lattice（本轮算） | {lattice['nearest_minimum']:.3f} | {lattice['gap_maximum']:.3f} | "
                         + f"{100 * lattice['counts']['maximum']:.1f} % | "
                         + ("—" if lattice["counts"]["loop_maximum"] is None else
                            f"{100 * lattice['counts']['loop_maximum']:.1f} %")
                         + f" | {lattice['iterations']} | {lattice['walls']:,} | |")
        elif old_entry:
            lines.append(f"| | lattice（第一轮 4.1） | {old_entry['nearest_minimum']:.3f} | {old_entry['gap_maximum']:.3f} | "
                         f"没算 | | {old_entry['iterations']} | {old_entry['walls']:,} | |")
    all_passed = all(verdicts.values())
    write_table("generation.md", lines + [
        "", f"**4.1 的要求{'全部满足' if all_passed else '没有全部满足'}**（正三角形是锐角，不在支持范围，只列不判）。",
        "全部 `layered` + `round` + `flush` + 松弛，完整加载（不推进时间）。最大空隙：第七轮的量法（Ω 外离 Ω ≤ (K − ½)Δx 的带，"
        "2-D Δx/8、3-D Δx/3 的网格采样）。每层点数：2-D 是每层所有闭合环的点数之和对环长之和 / Δx（环长 = 绕环折线长，"
        "`wall_layers_v7.layer_loops`），另列最差的一个环；3-D 是每层点数对解析面积 / Δx²（立方体：S + 2π(a + b + c)d + 4πd²；"
        "圆柱加端板：两个圆柱面、两块端板的环、四段四分之一圆环面）。旧撒种：45° 方腔和 Taylor–Couette R1/h = 10 本轮重算"
        "（任务书 4.1 的对照），其余是第一轮 4.1 的数（第一轮没算层点数）。"])
    save("generation_verdict.json", {"verdicts": verdicts, "all": all_passed})
    return 0


# ------------------------------------------------------------------------------------------------ 4.2 runs
ROUND8 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round8"
ROUND7_LOGS = REPOSITORY_ROOT / "logs" / "general_geometry" / "round7"
REMOTE_CAVITY = ROUND / "remote" / "cavity"


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    from experiment.wall_crossing import geometry_p2_round1 as round1
    saved = round1.CACHE
    if "round3" in str(root):
        round1.CACHE = CACHE
    try:
        entry = round1.analyse(root, name, resolution, window)
    finally:
        round1.CACHE = saved
    return None if entry is None or "missing" in entry else entry


def full(arguments) -> int:
    from experiment.wall_crossing import general_geometry_round6 as round6
    from experiment.wall_crossing import general_geometry_round7 as round7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    round4 = round6._round4()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    rows, verdicts, record = [], {}, {}
    # Taylor-Couette R1/h = 10
    mine = [entry for entry in (round7.couette_run(ROUND / "couette", f"r10_poisson_r{run}") for run in (1, 2, 3)) if entry]
    reference = [entry for entry in (round7.couette_run(ROUND8 / "couette", f"r10_relax_r{run}") for run in (1, 2, 3))
                 if entry]
    if mine and reference:
        velocity = np.array([entry["velocity"] for entry in mine])
        base = np.array([entry["velocity"] for entry in reference])
        torque = np.array([entry["torque"] for entry in mine])
        test = round1.welch(base, velocity)
        torque_ok = bool(np.all(np.abs(torque) <= 0.0005))
        velocity_ok = test["p"] > 0.05 or velocity.mean() < base.mean()
        conserved = all(entry["alive_constant"] for entry in mine)
        verdicts["couette_r10"] = torque_ok and velocity_ok and conserved
        record["couette_r10"] = {"velocity": velocity.tolist(), "reference": base.tolist(), "torque": torque.tolist(),
                                 "welch": test}
        rows.append(f"| Taylor–Couette R1/h = 10（{len(mine)} 次） | 力矩 \\|误差\\| ≤ 0.05 %；v_θ 对第一期贴体 + flush + 松弛 "
                    f"({1e4 * base.mean():.2f} ± {1e4 * base.std(ddof=1):.2f}) × 10⁻⁴：p > 0.05 或均值更小 | 力矩 "
                    + "、".join(f"{100 * value:+.3f} %" for value in torque) + f"；v_θ ({1e4 * velocity.mean():.2f} ± "
                    f"{1e4 * (velocity.std(ddof=1) if velocity.size > 1 else 0):.2f}) × 10⁻⁴（各次 "
                    + "、".join(f"{1e4 * value:.2f}" for value in velocity) + f"），差 {1e4 * test['difference']:+.2f}，"
                    f"Welch p = {test['p']:.2g}；粒子数{'守恒' if conserved else '**不守恒**'} | "
                    + ("过" if verdicts["couette_r10"] else "**没过**") + " |")
    else:
        rows.append("| Taylor–Couette R1/h = 10 | | 没跑完 | 没判 |")
    # hexagon hydrostatics
    groups = {"hexagon": ("hexagon", "layered（round，poisson）",
                          [ROUND / "hydrostatic" / f"hexagon_poisson_r{run}" for run in (1, 2, 3)])}
    hydro_lines, hydro = round1.hydrostatic_rows(groups, round1.GEOMETRY_LABEL)
    entry = round1.hydrostatic_group(groups["hexagon"][2])
    lattice = round1.hydrostatic_group(round1.LATTICE_HYDROSTATIC["hexagon"])
    if entry:
        verdicts["hexagon"] = hydro["hexagon"]
        rows.append(f"| 正六边形静水，到 t = 10（{len(entry['runs'])} 次） | rms 中位数 ≤ 1.2 倍、最大中位数 ≤ 1.5 倍点阵 | "
                    f"rms {entry['rms_median'] / lattice['rms_median']:.2f} 倍、最大 {entry['max_median'] / lattice['max_median']:.2f}"
                    " 倍（各次 rms " + "、".join(f"{run['rms']:.2e}" for run in entry["runs"]) + "，最大 "
                    + "、".join(f"{run['max']:.2e}" for run in entry["runs"]) + "） | "
                    + ("过" if hydro["hexagon"] else "**没过**") + " |")
    else:
        rows.append("| 正六边形静水 | | 没跑完 | 没判 |")
    # 3-D Taylor-Couette
    smokes = [round1.smoke_entry(ROUND / "smoke" / "box_run" / f"couette3d_poisson_r{run}") for run in (1, 2)]
    if all(smokes):
        kept = all(entry["kept"] and entry["time"] >= 9.99 for entry in smokes)
        verdicts["couette_3d"] = kept
        rows.append("| 3-D Taylor–Couette，到 t = 10（2 次） | 不丢粒子 | "
                    + "；".join(f"到 t = {entry['time']:.2f}，粒子数{'守恒' if entry['kept'] else '变了 ' + str(entry['alive'])}"
                               f"，离墙最小 {entry['wall']:+.3f}Δx" for entry in smokes) + " | "
                    + ("过" if kept else "**没过**") + " |")
    else:
        rows.append("| 3-D Taylor–Couette | | 没跑完 | 没判 |")
    # smooth lids, 30 and 45 degrees, against the axis-aligned 250^2 (rounds 4-8's reference and windows)
    axis_group = round7.smooth_groups()["axis_250"]
    for degrees, name in ((30, "smooth30_poisson"), (45, "smooth45_poisson")):
        largest, cells = 0.0, []
        complete = True
        for window in ("80-100", "90-110"):
            axis = [analyse(root, run, 250, window) for root, run in axis_group[3]]
            axis = [entry for entry in axis if entry]
            mine_entry = analyse(REMOTE_CAVITY, name, 250, window)
            if not axis or mine_entry is None:
                complete = False
                continue
            differences = {key: 100.0 * (abs(mine_entry["values"][key]) - np.mean([abs(entry["values"][key]) for entry in axis]))
                           / np.mean([abs(entry["values"][key]) for entry in axis]) for key in quantities}
            largest = max(largest, max(abs(value) for value in differences.values()))
            cells.append(f"{window}：" + "、".join(f"{symbols[key]} {value:+.3f}" for key, value in differences.items()))
            record[f"smooth{degrees}_{window}"] = differences
        if complete:
            verdicts[f"smooth_{degrees}"] = largest <= 0.1
            rows.append(f"| 旋转方腔 {degrees}°，光滑盖速，250²（1 次，远端） | 与轴对齐之差 ≤ 0.1 % | " + "；".join(cells)
                        + f"（%）；最大 \\|差\\| {largest:.3f} % | " + ("过" if largest <= 0.1 else "**没过**") + " |")
        else:
            rows.append(f"| 旋转方腔 {degrees}°，光滑盖速，250² | 与轴对齐之差 ≤ 0.1 % | 没跑完 | 没判 |")
    # uniform lid translation
    pair = [analyse(REMOTE_CAVITY, name, 250, round1.UNIFORM_WINDOW) for name in ("uniform_poisson_00",
                                                                                 "uniform_poisson_x1of3")]
    if all(pair):
        first, second = ({key: float(entry["deviation"][key]) for key in quantities} for entry in pair)
        difference = {key: second[key] - first[key] for key in quantities}
        largest = max(abs(value) for value in difference.values())
        verdicts["translation"] = largest <= 0.2
        record["translation"] = {"first": first, "second": second, "difference": difference}
        rows.append("| 旋转方腔 30°，均匀盖速，250²，平移 (0, 0)、(Δx/3, 0)（远端） | 平移差 ≤ 0.2 pp | 对 Marchi："
                    + "；".join(f"{label} " + "、".join(f"{symbols[key]} {values[key]:+.3f}" for key in quantities)
                               for label, values in (("(0, 0)", first), ("(Δx/3, 0)", second)))
                    + "；差 " + "、".join(f"{symbols[key]} {value:+.3f}" for key, value in difference.items())
                    + f"；最大 \\|差\\| {largest:.3f} pp | " + ("过" if largest <= 0.2 else "**没过**") + " |")
    else:
        rows.append("| 旋转方腔 30°，均匀盖速，平移对 | 平移差 ≤ 0.2 pp | 没跑完 | 没判 |")
    # the cube
    axis_rows = round7.series(ROUND7_LOGS / "smoke" / "box_run" / "cube50_axis")
    cube_rows = round7.series(ROUND / "smoke" / "box_run" / "cube50_poisson")
    if axis_rows and cube_rows and float(cube_rows[-1]["time"]) >= 9.99:
        differences = {moment: 100.0 * (round7.at_time(cube_rows, "kinetic_energy", moment)
                                        / round7.at_time(axis_rows, "kinetic_energy", moment) - 1.0) for moment in (5.0, 10.0)}
        conserved = len({int(row["alive"]) for row in cube_rows}) == 1
        verdicts["cube"] = all(abs(value) <= 2.0 for value in differences.values()) and conserved
        record["cube"] = differences
        rows.append("| 3-D 旋转立方体 N = 50，到 t = 10（1 次） | 动能与轴对齐之差 ≤ 2 % | "
                    + "、".join(f"t = {moment:g}：{value:+.2f} %" for moment, value in differences.items())
                    + f"；粒子数{'守恒' if conserved else '**不守恒**'} | " + ("过" if verdicts["cube"] else "**没过**") + " |")
    else:
        rows.append("| 3-D 旋转立方体 N = 50 | | 没跑完 | 没判 |")
    timing_path = CACHE / "generation_cavity3d_n100_rot30_walls_layered_poisson.json"
    if timing_path.exists():
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        rows.append(f"| 生成用时，3-D N = 100 | 只报告 | 壁面 {timing['wall_seconds']:.1f} s + 流体松弛 "
                    f"{timing.get('fluid_seconds', 0.0):.1f} s = {timing['wall_seconds'] + timing.get('fluid_seconds', 0.0):.1f} s"
                    f"（整个加载 {timing['load_seconds']:.1f} s；第二轮 lattice 撒种 69.9 s） | — |")
    write_table("full.md", ["| 检验 | 通过线 | 本轮（`layered` + `round` + `poisson` + `flush` + 松弛） | 判读 |",
                            "|---|---|---|---|"] + rows + [
        "", "Taylor–Couette：R1 = 0.5、R2 = 1、Re 20、c0 = 20，到 t = 40，平均 35–40（同第六、八、九轮）。静水：点阵 = 第六轮的点阵"
            "壁面，rms = 末 1/5 段 |v| 均方根的时间平均，最大 = 同段最大 |v|。光滑盖速：差 = (|本组| − |轴对齐|) / |轴对齐|，%，窗口"
            " 80–100、90–110，轴对齐 = 第四轮的两次。均匀盖速：截在 t = 100.05，窗口 80.05–100.05，对 Marchi 的偏差（pp）。立方体：轴对齐"
            " = 第七轮的 `cube50_axis`。"])
    save("full.json", {"verdicts": verdicts, "record": record})
    return 0


def seeds(arguments) -> int:
    """The pick's seed: every layer's count against its analytic length (the circle: 2 pi (R + d); the hexagon:
    perimeter + 2 pi d) for the generator's seed and three others (the picked seeds; the relaxation keeps the counts)."""
    from experiment.wall_crossing import general_geometry_round6 as round6
    from experiment.v7.utils.wall_geometry_v7 import lattice_points, length_scale, rotation_matrix, signed_distance
    from experiment.v7.utils.wall_layers_v7 import POISSON_SEED, AnalyticRegion, layer_depths, poisson_seeds
    lines = ["| 几何 | 种子 | 各层点数对解析长度 / Δx 的偏差 | 最大 \\|偏差\\| |", "|---|---|---|---|"]
    record = {}
    for case, label in (("hydrostatic_2d_circle", "圆（R = 0.5）"), ("hydrostatic_2d_hexagon", "正六边形（边长 0.5）")):
        geometry, support, spacing, dimension = round6.load_geometry(case)
        fill = geometry.lattice_fill
        lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
        rotation = rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
        points = lattice_points(spacing, fill.origin, rotation, lower, upper, dimension)
        region = AnalyticRegion(geometry, lower, upper, support, spacing)
        sigma = signed_distance(geometry, points, reach=support, scale=length_scale(geometry, lower, upper))
        depths = layer_depths(spacing, support)
        expected = (2 * np.pi * (0.5 + depths) if case.endswith("circle") else 6 * 0.5 + 2 * np.pi * depths) / spacing
        for seed in (POISSON_SEED, 1, 2, 3):
            _, layers, _ = poisson_seeds(region, points, sigma, rotation, "round", seed=seed)
            deviation = np.bincount(layers, minlength=depths.size) / expected - 1.0
            record[f"{case}|{seed}"] = deviation.tolist()
            lines.append(f"| {label} | {seed}{'（生成器用的）' if seed == POISSON_SEED else ''} | "
                         + "、".join(f"{100 * value:+.2f} %" for value in deviation)
                         + f" | {100 * np.abs(deviation).max():.2f} % |")
    write_table("seed_spread.md", lines + ["", "只换挑点的种子（抖动和顺序），其余同生成器；各层从最里（第 0 层）到最深（第 4 层）。"])
    save("seed_spread.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 4.3 regression
def regression(arguments) -> int:
    """4.3 items 1-4 from logs/geometry_p2/round3/regression (regression.sh, states.sh)."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND3_STATES
    out = ROUND / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["new"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对 db7eaf3 | 相同 {spirv['identical']}（simple / adami 的 {spirv['identical_non_crossing']} 个在内），"
                     f"改 {spirv['changed']}、新 {spirv['new']}、少 {spirv['gone']} | " + ("过" if same else "**没过**") + " |")
    archive_base, archive_new = out / "dumps_base.npz", out / "dumps_new.npz"
    if archive_base.exists() and archive_new.exists():
        base, new = np.load(archive_base), np.load(archive_new)
        cases = {key.split("|")[0] for key in base.files}
        different = [key for key in base.files if key not in new.files or base[key].dtype != new[key].dtype
                     or base[key].shape != new[key].shape or base[key].tobytes() != new[key].tobytes()]
        extra = sorted(set(new.files) - set(base.files))
        passed = not different and not extra
        ok &= passed
        lines.append(f"| 2 | 以前各轮的点阵填充算例 {len(cases)} 个（第二轮的 144 个 + 第二轮新加的 8 个），基准与 ad25711 各加载一次 | "
                     f"{len(base.files):,} 个数组，逐字节相同 {len(base.files) - len(different):,}，不同 {len(different)}"
                     + (f"：{', '.join(different[:6])}" if different else "") + " | " + ("过" if passed else "**没过**") + " |")
    frozen = json.loads((out / "frozen.json").read_text(encoding="utf-8")) if (out / "frozen.json").exists() else None
    if frozen:
        rows = {label: sum(field["rows"] for comparison in entry.values() for field in comparison.values())
                for label, entry in frozen.items()}
        passed = all(value == 0 for value in rows.values())
        ok &= passed
        lines.append("| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场） | "
                     + "；".join(f"{label}：不同的行 {value}" for label, value in rows.items()) + " | "
                     + ("过" if passed else "**没过**") + " |")
    results = []
    for label, case, _ in PHASE2_ROUND3_STATES:
        path = out / f"coverage_{label}.out"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        rows = [line for line in text.splitlines() if line.startswith("| |")]
        written = next((line for line in text.splitlines() if "基准" in line), "")
        passed = (len(rows) == 3 and all(" 0, 0, 0 |" in row for row in rows[:2])
                  and all(row.rstrip().endswith("逐位相同 |") for row in rows))
        results.append((label, case, passed, bool(text), written))
    covered = all(passed for _, _, passed, _, _ in results)
    ok &= covered
    lines.append(f"| 4 | 本轮新算例的覆盖检查 {len(results)} 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | "
                 f"{sum(passed for _, _, passed, _, _ in results)} 个过"
                 + ("" if covered else "；没过 / 没跑：" + "、".join(label for label, _, passed, _, _ in results if not passed))
                 + " | " + ("过" if covered else "**没过**") + " |")
    write_table("regression.md", lines + ["", "覆盖检查各算例：" + "；".join(
        f"`{case}` {'过' if passed else ('**没过**' if present else '没跑')}" for _, case, passed, present, _ in results)])
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ figure
FIGURE_HALF_LENGTH = 12.0     # dx: the window along the wall, each side of its centre


def figure_panels() -> list:
    """(title, seeding, s / dx, depth / dx, layer) of the four panels: the 45-degree cavity's bottom wall at its middle
    (turned back by -45 degrees) and Taylor-Couette R1/h = 10's inner cylinder around the polar angle 45 degrees (s
    along the arc), old (lattice) and new (poisson) seeding, after the wall relaxation."""
    panels = []
    for seeding, case in (("lattice", "cavity_2d_n250_rot45_walls_layered_round"),
                          ("poisson", "cavity_2d_n250_rot45_walls_layered_poisson")):
        walls, layers, spacing = np.load(CACHE / f"walls_{case}.npy"), np.load(CACHE / f"layers_{case}.npy"), 0.004
        angle = np.radians(-45.0)
        turned = walls[:, :2] @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        along, depth = turned[:, 0] / spacing, (-0.502 - turned[:, 1]) / spacing
        inside = (np.abs(along) <= FIGURE_HALF_LENGTH) & (depth > -0.5) & (depth < 6.0)
        panels.append(("45° 平墙（方腔底边中段）", seeding, along[inside], depth[inside], layers[inside]))
    for seeding, case in (("lattice", "taylor_couette_2d_r10_layered_round"),
                          ("poisson", "taylor_couette_2d_r10_layered_poisson")):
        walls, layers, spacing, radius = (np.load(CACHE / f"walls_{case}.npy"), np.load(CACHE / f"layers_{case}.npy"),
                                          0.01, 0.5)
        r = np.hypot(walls[:, 0], walls[:, 1])
        theta = np.arctan2(walls[:, 1], walls[:, 0]) - np.radians(45.0)
        along, depth = radius * theta / spacing, (radius - r) / spacing
        inside = (np.abs(along) <= FIGURE_HALF_LENGTH) & (depth > -0.5) & (depth < 6.0)
        panels.append(("圆环 R1/h = 10 的内圆柱，极角 45° 附近", seeding, along[inside], depth[inside], layers[inside]))
    return panels


def figure(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from scipy.spatial import cKDTree
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(name in font.name for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    panels = figure_panels()
    figure_, axes = plt.subplots(2, 2, figsize=(11.0, 5.1), sharex=True, sharey=True)
    shades = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 5))
    rows = []
    for axis, (title, seeding, along, depth, layers) in zip(axes.ravel(), panels):
        points = np.column_stack([along, depth])
        pairs = cKDTree(points).query_pairs(0.8, output_type="ndarray")
        for first, second in pairs:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color="#d95f02", linewidth=2.0, zorder=1)
        for k in range(5):
            mask = layers == k
            axis.scatter(along[mask], depth[mask], s=26, color=shades[k], edgecolor="white", linewidth=0.6, zorder=2,
                         label=f"第 {k} 层" if axis is axes[0, 0] else None)
        nearest, _ = cKDTree(points).query(points, k=2)
        counts = [int((layers == k).sum()) for k in range(5)]
        axis.set_title(f"{title}：{seeding}\n窗口里各层点数 {counts}（每层应 ≈ {2 * FIGURE_HALF_LENGTH:.0f}），"
                       f"最近邻最小 {nearest[:, 1].min():.2f}Δx", fontsize=9)
        axis.axhline(0.0, color="#555555", linewidth=0.8)
        axis.set_xlim(-FIGURE_HALF_LENGTH - 0.6, FIGURE_HALF_LENGTH + 0.6)
        axis.set_ylim(5.4, -0.9)
        axis.set_aspect("equal")
        axis.grid(color="#e6e6e6", linewidth=0.5)
        for along_value, depth_value, layer in zip(along, depth, layers):
            rows.append(f"{title},{seeding},{along_value:.6f},{depth_value:.6f},{int(layer)}")
    for axis in axes[1]:
        axis.set_xlabel("沿墙 / Δx")
    for axis in axes[:, 0]:
        axis.set_ylabel("墙后深度 / Δx")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#d95f02", linewidth=2.0))
    labels.append("< 0.8Δx 的对")
    figure_.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
    figure_.suptitle("壁面松弛之后：旧撒种（lattice，左）与新撒种（poisson，右）", fontsize=11)
    figure_.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=1.8)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "seeding_45deg.png", dpi=160)
    (FIGURES / "seeding_45deg.csv").write_text("panel,seeding,along_over_dx,depth_over_dx,layer\n" + "\n".join(rows) + "\n",
                                              encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / 'seeding_45deg.png'}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate_parser = commands.add_parser("calibrate")
    calibrate_parser.add_argument("--radius-2d", nargs="*", default=[], help="more r_min values (dx) for 2-D")
    calibrate_parser.add_argument("--radius-3d", nargs="*", default=[], help="more r_min values (dx) for 3-D")
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--cases", nargs="*", default=None)
    generation_parser.add_argument("--cached", action="store_true", help="skip the cases with a record")
    for name in ("generation-table", "full", "figure", "seeds", "regression"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    return {"calibrate": calibrate, "generation": generation, "generation-table": generation_table,
            "full": full, "figure": figure, "seeds": seeds, "regression": regression}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
