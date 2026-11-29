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
        normals = np.array([primitive.normal for primitive in primitives])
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
        height = abs(float(np.dot(np.asarray(planes[1].point) - np.asarray(planes[0].point), planes[0].normal)))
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate_parser = commands.add_parser("calibrate")
    calibrate_parser.add_argument("--radius-2d", nargs="*", default=[], help="more r_min values (dx) for 2-D")
    calibrate_parser.add_argument("--radius-3d", nargs="*", default=[], help="more r_min values (dx) for 3-D")
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--cases", nargs="*", default=None)
    generation_parser.add_argument("--cached", action="store_true", help="skip the cases with a record")
    arguments = parser.parse_args()
    return {"calibrate": calibrate, "generation": generation}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
