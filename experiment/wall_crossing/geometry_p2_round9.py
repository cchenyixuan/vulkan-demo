"""
geometry_p2_round9.py - general geometry phase 2, round 9 (claude/general_geometry_phase2_report.md 第九轮): triangle
meshes, round 4: smooth normals and four small repairs of the unified crossing, then the end-to-end checks. Tables in
claude/general_geometry_phase2/round9/.

    python -m experiment.wall_crossing.geometry_p2_round9 compare [--device 1]     2.1, 2.3, 2.4 on the host
    python -m experiment.wall_crossing.geometry_p2_round9 reflex                   2.2 on the host (a square block)
    python -m experiment.wall_crossing.geometry_p2_round9 block                    3.2: the block case's own pairs

compare: round 8's pairs (the same cases, the same random choice). The unified crossing with round 8's planes (the
elements' own normals) and with this round's (smooth normals, the vertex plane), sigma_i exact and from the texture;
round 8's recorded numbers next to them; the mirror displacement rebuilt from the planes against the mesh's nearest
point and against the analytic geometry's.
"""

from __future__ import annotations

import argparse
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

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round9"
ROUND8 = round8.ROUND
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round9"
TABLES = FIGURES / "tables"
SMOOTH_LINE = 0.5                # 2.1: the 95 % quantile on the R1/h = 10 annulus, exact sigma_i, at most this x round 8's


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


cell = round8.cell


# ------------------------------------------------------------------------------------------------ 2.1, 2.3, 2.4
def compare_case(kernel, label: str, name: str, rng, fluid_limit: int) -> dict:
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    started = time.perf_counter()
    case = round6.load_case(name)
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
    if near.size > fluid_limit:
        near = np.sort(rng.choice(near, fluid_limit, replace=False))
    neighbours = tree.query_ball_point(fluid[near], support * (1.0 - 1e-9))
    counts = np.array([len(items) for items in neighbours])
    first_local = np.repeat(np.arange(near.size), counts)
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
    fluid_positions = fluid[near].astype(np.float32).astype(np.float64)
    wall_positions = walls[second].astype(np.float32).astype(np.float64)
    pair_fluid = fluid_positions[first_local]
    segment = wall_positions - pair_fluid
    exact = round6.exact_crossing(geometry, pair_fluid, wall_positions)
    cap = 1.0 + support / floor
    exact_coefficient = np.minimum(1.0 / np.maximum(exact, 1.0e-12), cap)
    everything = np.concatenate([walls, fluid])
    scale = length_scale(geometry, everything.min(axis=0), everything.max(axis=0))
    surface = geometry.mesh.surface()
    angle = geometry.mesh.feature_angle_degrees
    wall_feature = (surface.feature_distance(walls, angle) < support)[second]
    exact_sigma, _ = round7.analytic_sigma_gradient(geometry, fluid_positions, 2.0 * support, scale)
    _, corrected = round8.texture_sigma(kernel, source.sdf, fluid_positions, dimension)
    fallback = np.asarray(source.fallback, dtype=bool)
    stored = source.mirror.astype(np.float64)                 # these cases' walls come from the analytic primitives
    entry = {"label": label, "pairs": int(second.size), "fluid": int(near.size), "walls": int(walls.shape[0]),
             "dimension": dimension, "statistics": {}, "neither": {}, "mirror": {}, "group_pairs": {}}
    everyone = np.ones(second.size, dtype=bool)
    for key, smooth in (("facet", False), ("smooth", True)):
        raw = planes_module.wall_planes(surface, walls, support, angle, smooth=smooth)
        words, bits = planes_module.pack_planes(raw, support)
        decoded = planes_module.unpack_planes(words, bits, support, dimension)
        pair_planes = {name_: value[second] for name_, value in decoded.items()}
        groups = {"all": everyone, "壁面粒子离特征棱不到 h": wall_feature,
                  "最近点在三面顶点上的壁面粒子": raw["vertex"][second], "h 以内有三个或更多面": raw["several"][second]}
        if key == "smooth":
            entry["group_pairs"] = {group: int(mask.sum()) for group, mask in groups.items()}
            entry["walls_vertex"] = float(raw["vertex"].mean())
            entry["walls_reflex"] = float(raw["reflex"].mean())
        for source_key, values in (("exact", exact_sigma), ("texture", corrected)):
            outcome = planes_module.pair_crossing(pair_planes, segment, values[first_local])
            coefficient = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
            signed = (coefficient - exact_coefficient) / exact_coefficient
            entry["statistics"][f"{key}_{source_key}"] = {group: round7.statistics_of(np.abs(signed), mask, signed)
                                                          for group, mask in groups.items()}
            entry["neither"][f"{key}_{source_key}"] = float((outcome["plane"] == 0).mean())
        rebuilt = planes_module.mirror_from_planes(decoded, fallback)
        own = np.where(fallback[:, None], 1.0, 2.0) * (walls - raw["nearest"])
        if dimension == 2:
            own[:, 2] = 0.0
        to_own = np.linalg.norm(rebuilt - own, axis=1) / spacing
        to_analytic = np.linalg.norm(rebuilt - stored, axis=1) / spacing
        flat = decoded["curvature"] == 0.0               # as the record holds it (a flat face's is 1e-17 before)
        entry["mirror"][key] = {
            "own_maximum": float(to_own.max()), "own_maximum_flat": float(to_own[flat].max()) if flat.any() else 0.0,
            "own_above": int((to_own > planes_module.MIRROR_TOLERANCE).sum()),
            "own_above_flat": int((to_own[flat] > planes_module.MIRROR_TOLERANCE).sum()),
            "analytic_maximum": float(to_analytic.max()), "analytic_p99": float(np.percentile(to_analytic, 99)),
            "analytic_maximum_curved": float(to_analytic[~flat].max()) if (~flat).any() else 0.0,
            "flat_walls": int(flat.sum())}
    if raw["vertex"].any():
        # 2.4, a host check only: plane 2 = the deepest of the three faces instead of the nearest
        deepest = planes_module.wall_planes(surface, walls, support, angle, smooth=True, vertex_face="deepest")
        words, bits = planes_module.pack_planes(deepest, support)
        decoded = planes_module.unpack_planes(words, bits, support, dimension)
        outcome = planes_module.pair_crossing({name_: value[second] for name_, value in decoded.items()}, segment,
                                              exact_sigma[first_local])
        coefficient = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
        signed = (coefficient - exact_coefficient) / exact_coefficient
        entry["vertex_deepest"] = round7.statistics_of(np.abs(signed), deepest["vertex"][second], signed)
    entry["seconds"] = time.perf_counter() - started
    print(f"[compare] {name}: {second.size:,} pairs, {entry['seconds']:.0f} s", flush=True)
    return entry


def compare(arguments) -> int:
    kernel = round6.MeshKernel(arguments.device)
    rng = np.random.default_rng(round6.SEED)
    record = {}
    try:
        for label, name in round7.COMPARE_CASES:
            record[name] = compare_case(kernel, label, name, rng, arguments.fluid)
            save("compare.json", record)
    finally:
        kernel.close()
    compare_tables(record)
    return 0


def compare_tables(record: dict) -> None:
    old = json.loads((round8.CACHE / "compare.json").read_text(encoding="utf-8"))
    lines = ["| 算例 | 组 | 对数（占比） | 第八轮：σ_i 取精确值 | 第八轮：σ_i 取纹理 | 第八轮的平面、本轮的公式，σ_i 精确 | "
             "本轮（光滑法向）：σ_i 取精确值 | 本轮：σ_i 取纹理 |", "|---|---|---|---|---|---|---|---|"]
    order = ("all", "壁面粒子离特征棱不到 h", "h 以内有三个或更多面", "最近点在三面顶点上的壁面粒子")
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        for group in order:
            pairs = entry["group_pairs"].get(group, 0)
            if not pairs:
                continue
            before = old[name]["statistics"]
            before_cells = [cell(before[key].get(group)) if group in before[key] else "—"
                            for key in ("unified_exact", "unified_texture")]
            lines.append(f"| {entry['label']} | {'全部对' if group == 'all' else group} | {pairs:,}（"
                         f"{100.0 * pairs / entry['pairs']:.1f} %） | " + " | ".join(before_cells) + " | "
                         + " | ".join(cell(entry["statistics"][key][group])
                                      for key in ("facet_exact", "smooth_exact", "smooth_texture")) + " |")
    write_table("compare.md", lines + [
        "", "每格：系数 1 + d / max(φ, 0.25Δx) 对精确值 1 / s 的相对误差的 中位数 / 95 % / 99 % 分位；分号后是这一组里误差超过 10 % 的对"
            "占**全部**对的比例。粒子对与第七、八轮的 `compare.md` 相同，texel = Δx。“第八轮”两列是第八轮记下的数；"
            "“第八轮的平面、本轮的公式”= 面片自己的法向、顶点处留最近的两个面，配上 2.2、2.3 改过的公式。"
            "“最近点在三面顶点上”一组第八轮没有单列（—）。"])
    mirror = ["| 算例 | 重建的镜像位移对网格最近点：最大差 / Δx（全部壁面粒子），第八轮的平面 | 本轮 | 其中平的面上的（曲率 0），本轮：最大差；超过 10⁻³Δx 的个数 | "
              "对解析几何的镜像位移：最大差 / Δx，第八轮的平面 | 本轮 | 没有平面起作用的对（σ_i 精确）：第八轮记的 | 第八轮的平面、本轮的公式 | 本轮 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        facet, smooth = entry["mirror"]["facet"], entry["mirror"]["smooth"]
        mirror.append(
            f"| {entry['label']} | {facet['own_maximum']:.2e} | {smooth['own_maximum']:.2e} | "
            f"{smooth['own_maximum_flat']:.2e}；{smooth['own_above_flat']:,} / {smooth['flat_walls']:,} | "
            f"{facet['analytic_maximum']:.2e} | {smooth['analytic_maximum']:.2e} | "
            f"{100 * old[name]['second_plane']['unified_exact']['neither']:.3f} % | "
            f"{100 * entry['neither']['facet_exact']:.3f} % | {100 * entry['neither']['smooth_exact']:.3f} % |")
    write_table("compare_mirror.md", mirror + [
        "", "这些算例的粒子和原来存的镜像位移来自解析图元，所以“对解析几何”一栏就是重建值与解析镜像位移之差。"
            "“没有平面起作用” = 流体粒子被判在平面后面、走了保护值的对占全部对的比例。"])
    verdict = conditions(record, old)
    save("conditions.json", verdict)
    print(json.dumps(verdict, indent=1, default=float, ensure_ascii=False), flush=True)


def conditions(record: dict, old: dict) -> dict:
    names = dict(zip(("cavity", "r5", "r10", "r20", "sphere", "cube", "couette3d"),
                     (name for _, name in round7.COMPARE_CASES)))
    before = old[names["r10"]]["statistics"]["unified_exact"]["all"]["p95"]
    after = record[names["r10"]]["statistics"]["smooth_exact"]["all"]["p95"]
    cube = record[names["cube"]]
    return {"smooth": {"round8": before, "round9": after, "ratio": after / before, "passed": after <= SMOOTH_LINE * before},
            "vertex": {"walls": cube["walls_vertex"],
                       "mirror_flat_maximum": cube["mirror"]["smooth"]["own_maximum_flat"],
                       "mirror_flat_above": cube["mirror"]["smooth"]["own_above_flat"],
                       "pairs": cube["statistics"]["smooth_exact"]["最近点在三面顶点上的壁面粒子"],
                       "pairs_before": cube["statistics"]["facet_exact"]["最近点在三面顶点上的壁面粒子"],
                       "pairs_deepest": cube.get("vertex_deepest")},
            "convex": {"round8": old[names["r5"]]["second_plane"]["unified_exact"]["neither"],
                       "round9": record[names["r5"]]["neither"]["smooth_exact"]}}


# ------------------------------------------------------------------------------------------------ 2.2 a reflex edge
def block_statistics(surface, fluid: np.ndarray, walls: np.ndarray, support: float, spacing: float, half: float,
                     dimension: int = 2) -> dict:
    """The coefficient error of the pairs (fluid, wall within h) about a square solid block of half-width `half` at
    the origin, the walls inside it: the exact crossing = the segment's entry into the square (the latest crossing of
    the four half-planes the fluid end lies beyond); the unified crossing with the reflex bit and without it."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    floor = 0.25 * spacing
    tree = cKDTree(walls[:, :2])
    neighbours = tree.query_ball_point(fluid[:, :2], support * (1.0 - 1e-9))
    counts = np.array([len(items) for items in neighbours])
    first = np.repeat(np.arange(fluid.shape[0]), counts)
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours]).astype(np.int64)
    start, end = fluid[first], walls[second]
    segment = end - start
    entry = np.zeros(first.size)
    for normal in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        outside = start[:, 0] * normal[0] + start[:, 1] * normal[1] - half
        behind = half - (end[:, 0] * normal[0] + end[:, 1] * normal[1])
        crossing = np.where(outside > 0.0, outside / np.maximum(outside + behind, 1e-300), 0.0)
        entry = np.maximum(entry, crossing)
    exact_coefficient = np.minimum(1.0 / np.maximum(entry, 1e-12), 1.0 + support / floor)
    planes = planes_module.wall_planes(surface, walls, support, 30.0)
    words, bits = planes_module.pack_planes(planes, support)
    decoded = planes_module.unpack_planes(words, bits, support, dimension)
    sigma = surface.signed_distance(fluid)[first]
    near = (surface.feature_distance(walls, 30.0) < support)[second]
    record = {"pairs": int(first.size), "walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]),
              "walls_reflex": float(planes["reflex"].mean()), "groups": {}}
    for label, mask in (("全部对", np.ones(first.size, dtype=bool)), ("块的棱旁（壁面粒子离块的角不到 h）", near), ("其余", ~near)):
        cells = {}
        for key, flagged in (("last", True), ("first", False)):
            pair_planes = {name: value[second] for name, value in decoded.items()}
            if not flagged:
                pair_planes["reflex"] = np.zeros(first.size, dtype=bool)
            outcome = planes_module.pair_crossing(pair_planes, segment, sigma)
            coefficient = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
            signed = (coefficient - exact_coefficient) / exact_coefficient
            cells[key] = round7.statistics_of(np.abs(signed), mask, signed)
        record["groups"][label] = {"pairs": int(mask.sum()), **cells}
    return record


def block_lines(record: dict) -> list:
    lines = ["| 组 | 对数（占比） | 本轮（凸棱取后穿过的平面）：中位数 / 95 % / 99 %；超过 10 % 的对占全部对 | 不带这一位"
             "（第八轮：取先穿过的） |", "|---|---|---|---|"]
    for label, entry in record["groups"].items():
        lines.append(f"| {label} | {entry['pairs']:,}（{100.0 * entry['pairs'] / record['pairs']:.1f} %） | "
                     f"{cell(entry['last'])} | {cell(entry['first'])} |")
    return lines


def reflex(arguments) -> int:
    """2.2 on the host, round 8's geometry: a square solid (side 20 h) in the fluid as a polyline, fluid points on a
    lattice of dx outside within h, wall points on the lattice inside within h."""
    from experiment.v7.utils.wall_mesh_surface_v7 import MeshSurface
    spacing = 0.005
    support = 4.0 * spacing
    half = 10.0 * support
    vertices = np.array([[-half, -half, 0.0], [-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0]])
    surface = MeshSurface(dimension=2, vertices=vertices, elements=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))
    axis = (np.arange(-70, 70) + 0.5) * spacing
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    grid = np.column_stack([grid, np.zeros(grid.shape[0])])
    sigma = surface.signed_distance(grid)
    record = block_statistics(surface, grid[(sigma > 0.0) & (sigma < support)], grid[(sigma < 0.0) & (sigma > -support)],
                              support, spacing, half)
    write_table("reflex.md", block_lines(record) + [
        "", f"宿主上的检查，第八轮的那个几何：流体里一块方形固体（边长 20 h，Δx = h / 4，折线网格），四个角的流体角是 270°。"
            f"流体点 {record['fluid']:,} 个、壁面点 {record['walls']:,} 个（都在格点上），σ_i 取精确值；"
            f"带“凸进流体”一位的壁面粒子占 {100 * record['walls_reflex']:.1f} %。"])
    save("reflex.json", record)
    return 0


BLOCK_CASE = "hydrostatic_2d_box_block_mesh"
BLOCK_HALF = 0.102
BLOCK_SUPPORT = 0.02             # the block cases' h


def block(arguments) -> int:
    """3.2 on the host: the block case's own particles (the walls of the block and of the box as the loader makes
    them, the relaxed fluid): the pairs whose wall lies in the block against the exact entry into the square."""
    case = round6.load_case(BLOCK_CASE)
    source = case.wall_source
    geometry = case.numerics.wall_crossing.geometry
    support = float(source.smoothing_length)
    spacing = float(source.sdf.layer_spacing)
    surface = geometry.mesh.surface()
    fluid = np.asarray(case.initial.positions, dtype=np.float64)
    walls = source.positions.astype(np.float64)
    inside = np.abs(walls[:, :2]).max(axis=1) < BLOCK_HALF
    near_block = np.abs(fluid[:, :2]).max(axis=1) < BLOCK_HALF + support
    record = block_statistics(surface, fluid[near_block], walls[inside], support, spacing, BLOCK_HALF)
    record["block_walls"] = int(inside.sum())
    record["planes"] = {key: value for key, value in source.sdf.statistics["planes"].items() if key != "several_rows"}
    write_table("block_pairs.md", block_lines(record) + [
        "", f"`{BLOCK_CASE}` 加载出来的粒子（块里的壁面粒子 {record['walls']:,} 个，泊松撒种加按层松弛；块旁的流体粒子 "
            f"{record['fluid']:,} 个，松弛过）。σ_i 取网格的精确距离。精确交点 = 线段进入方块的位置。"])
    save("block_pairs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 2.5 the shift volume
ROUND7 = round7.ROUND
ROUND6 = round6.ROUND
HEXAGON_LATTICE = {"max": 4.89e-03, "rms": 3.16e-04}          # phase 1 round 6's two runs (the report's P6.16)


def rest_values(names: list, root: pathlib.Path) -> dict | None:
    runs = [run for run in round7.hydrostatic_runs(names, root) if not run["failed"]]
    if not runs:
        return None
    return {"runs": runs, "max": np.array([run["max"] for run in runs]), "rms": np.array([run["rms"] for run in runs]),
            "kept": all(run.get("alive") == run.get("particles") for run in runs)}


def volume_table(arguments) -> int:
    """2.5: wall_shift_volume relative on rule 7's walls with the local volume. The circle in a box at rest against the
    uniform volume (line: max and rms <= 1.1 x by the medians), the hexagon at rest against the lattice walls (line:
    max <= 0.6 x)."""
    rest = ROUND / "rest" / "hydrostatic"
    record = {}
    lines = ["| 算例 | 壁面体积 / 位移修正的权重 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 中位数 | \\|v\\| rms（各次） | 中位数 | "
             "对参照（中位数）：最大、rms | 线 |", "|---|---|---|---|---|---|---|---|---|"]

    def rows(label, sets, reference, line_text, judge):
        for key, mode_label, values in sets:
            if values is None:
                lines.append(f"| {label} | {mode_label} | 0 | 没跑完 | | | | | |")
                continue
            medians = (float(np.median(values["max"])), float(np.median(values["rms"])))
            ratios = (medians[0] / reference["max"], medians[1] / reference["rms"])
            entry = {"max": values["max"].tolist(), "rms": values["rms"].tolist(), "ratios": ratios,
                     "kept": values["kept"]}
            verdict = "—"
            if key == "relative":
                entry["passed"] = bool(judge(ratios) and values["kept"])
                verdict = ("过" if entry["passed"] else "**没过**") + f"（{line_text}）"
            record[f"{label}|{key}"] = entry
            lines.append(f"| {label} | {mode_label} | {values['max'].size} | "
                         + "、".join(f"{value:.2e}" for value in values["max"]) + f" | {medians[0]:.2e} | "
                         + "、".join(f"{value:.2e}" for value in values["rms"]) + f" | {medians[1]:.2e} | "
                         f"{ratios[0]:.3f}、{ratios[1]:.3f} | {verdict} |")

    def four(mode):
        runs = []
        for run in (1, 2, 3, 4):
            root = (ROUND7 if run <= 2 else ROUND8) / "volume" / "hydrostatic"
            runs += [entry for entry in round7.hydrostatic_runs([f"box_cylinder_{mode}_r{run}"], root)
                     if not entry["failed"]]
        return {"runs": runs, "max": np.array([run["max"] for run in runs]),
                "rms": np.array([run["rms"] for run in runs]),
                "kept": all(run.get("alive") == run.get("particles") for run in runs)}
    uniform = four("uniform")
    reference = {"max": float(np.median(uniform["max"])), "rms": float(np.median(uniform["rms"]))}
    rows("盒中圆柱静水", (("uniform", "统一体积（第七、八轮的 4 次）", uniform),
                    ("wall", "局部体积，`wall`（第七、八轮的 4 次）", four("local")),
                    ("relative", "局部体积，`relative`（本轮）",
                     rest_values([f"box_cylinder_relative_r{run}" for run in (1, 2, 3, 4)], rest))),
         reference, "对统一体积都 ≤ 1.1 倍", lambda ratios: max(ratios) <= 1.1)
    hexagon_volume = round6.WALL_VOLUME / "hydrostatic"
    rows("正六边形静水", (("uniform", "统一体积（第四轮的 3 次）",
                    rest_values([file.name for file in round6.HEXAGON_REFERENCE], round6.HEXAGON_REFERENCE[0].parent)),
                    ("wall", "局部体积，`wall`（第六轮的 2 次）",
                     rest_values([f"hexagon_ab_r{run}" for run in (1, 2)], hexagon_volume)),
                    ("relative", "局部体积，`relative`（本轮）",
                     rest_values([f"hexagon_relative_r{run}" for run in (1, 2)], rest))),
         HEXAGON_LATTICE, "最大速度 ≤ 点阵的 0.6 倍", lambda ratios: ratios[0] <= 0.6)
    write_table("volume.md", lines + [
        "", "规则 7 的壁面（`layered` + 圆角 + `structured`），`hydrostatic.py` 到 t = 10，|v| 取最后五分之一时间段，本机 1 号卡。"
            "盒中圆柱的参照是统一体积的中位数；正六边形的参照是点阵壁面（第一期第六轮的两次：最大 4.89e-03、rms 3.16e-04）。"
            "`relative`：位移修正对壁面邻居的权重 = 流体粒子自己的体积 × 壁面记录的体积 ÷ 壁面的统一体积。"])
    passed = bool(record.get("盒中圆柱静水|relative", {}).get("passed") and record.get("正六边形静水|relative", {}).get("passed"))
    save("volume.json", {"rows": record, "adopted": passed})
    print("adopted:", passed)
    return 0


# ------------------------------------------------------------------------------------------------ 3.1 the effect
def effect_table(arguments) -> int:
    """3.1: the unified crossing with smooth normals against analytic, the particles from the analytic primitives.
    Taylor-Couette R1/h = 10 (CFL 0.15, window 80-100; analytic = round 8's three runs), the turning sphere and the
    turned cube (analytic = round 8's)."""
    from scipy import stats
    from experiment.wall_crossing import thesis_check
    record = {}
    lines = ["| 交点和网格 | 次数 | v_θ 的 L2 误差 ×10⁻⁴（各次） | 平均 ± 标准差 | 力矩误差 %（各次） | 平均 | 对解析：v_θ 误差之比 | "
             "v_θ 的 Welch p | 力矩差（pp；解析各次之间最大差） | 力矩的 Welch p | 线 |", "|---|" + "---|" * 10]
    sets = (("analytic", "解析（第八轮的 3 次）", ROUND8 / "couette_a2", "r10_analytic", 3, False),
            ("unified8", "统一写法，面片自己的法向（第八轮的 3 次）", ROUND8 / "couette_a2", "r10_unified", 3, False),
            ("unified", "**统一写法，光滑法向（本轮）**", ROUND / "couette", "r10_unified", 3, True),
            ("equal_area", "统一写法，光滑法向，等面积的折线（加跑）", ROUND / "couette", "r10_equal_area", 3, False),
            ("equal_area_facet", "统一写法，面片自己的法向，等面积的折线（加跑）", ROUND / "couette", "r10_equal_area_facet", 3, False),
            ("exact8", "统一写法，平面和纹理取自解析式（第八轮，加跑）", ROUND8 / "couette_a2", "r10_unified_exact", 3, False),
            ("normals8", "第七轮的组合（第八轮，加跑）", ROUND8 / "couette_a2", "r10_normals", 3, False))
    reference = None
    for key, label, root, stem, count, judged in sets:
        runs = [entry for entry in (thesis_check.couette_entry(root, f"{stem}_r{run}") for run in range(1, count + 1))
                if entry]
        if not runs:
            lines.append(f"| {label} | 0 | 没跑完 |" + " |" * 8)
            continue
        velocity = np.array([1.0e4 * run["velocity"] for run in runs])
        torque = np.array([100.0 * run["torque"] for run in runs])
        entry = {"velocity": velocity.tolist(), "torque": torque.tolist(),
                 "alive": all(run["alive_constant"] for run in runs)}
        cells = ["—"] * 5
        if key == "analytic":
            reference = (velocity, torque)
        elif reference is not None:
            ratio = float(velocity.mean() / reference[0].mean())
            velocity_p = (float(stats.ttest_ind(velocity, reference[0], equal_var=False).pvalue)
                          if velocity.size > 1 else float("nan"))
            difference = float(torque.mean() - reference[1].mean())
            spread = float(reference[1].max() - reference[1].min())
            torque_p = (float(stats.ttest_ind(torque, reference[1], equal_var=False).pvalue)
                        if torque.size > 1 else float("nan"))
            velocity_passed = velocity_p > 0.05 or ratio <= 1.2
            torque_passed = abs(difference) <= spread or torque_p > 0.05
            entry.update({"ratio": ratio, "velocity_p": velocity_p, "torque_difference": difference,
                          "spread": spread, "torque_p": torque_p, "passed": bool(velocity_passed and torque_passed)})
            verdict = ("过" if entry["passed"] else "**没过**（" + "、".join(
                name for name, passed in (("v_θ", velocity_passed), ("力矩", torque_passed)) if not passed) + "）")
            cells = [f"{ratio:.3f}", f"{velocity_p:.3f}", f"{difference:+.4f}（{spread:.4f}）", f"{torque_p:.3f}",
                     verdict if judged else ("在线内" if entry["passed"] else "在线外")]
        record[f"couette_{key}"] = entry
        lines.append(f"| {label} | {len(runs)} | " + "、".join(f"{value:.3f}" for value in velocity)
                     + f" | {round7.mean_std(velocity, 3)} | " + "、".join(f"{value:+.4f}" for value in torque)
                     + f" | {torque.mean():+.4f} | " + " | ".join(cells) + " |")
    write_table("effect_couette.md", lines + [
        "", "2-D Taylor–Couette R₁/h = 10，R₂ = 2R₁，CFL 0.15，到 t = 100，窗口 80–100；同一组粒子（解析图元生成），纹理和记录里的平面"
            "来自两个圆的折线（段长约 Δx）。“等面积的折线” = 顶点不放在圆上，而放在半径 R√(2π / (N sin(2π/N))) 处，使多边形围住的面积等于圆的"
            "（顶点在圆上的内接多边形平均比圆小三分之二个弓高）。线：v_θ 分不出（Welch p > 0.05）或不超过解析的 1.2 倍；力矩之差不超过"
            "解析各次之间的最大差，或 p > 0.05。只有加粗的一行是任务书要判的。"])

    def rotor(root, name):
        file = root / "rotor" / name / "summary.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
    analytic = [run for run in (rotor(ROUND8, f"a5_analytic_r{index}") for index in (1, 2)) if run]
    sphere = ["| 交点和网格 | 力矩 | 窗口里的平均动能 | 粒子数守恒 | 力矩：对解析 %（解析两次之差 %） | 动能：同 | 线（都 ≤ 0.1 %） |",
              "|---|---|---|---|---|---|---|"]
    if analytic:
        base_torque = np.array([run["torque"] for run in analytic])
        base_energy = np.array([run["kinetic_energy_window_mean"] for run in analytic])
        sphere.append(f"| 解析（第八轮的 2 次） | " + "、".join(f"{value:.6f}" for value in base_torque) + " | "
                      + "、".join(f"{value:.6f}" for value in base_energy) + " | 是 | — | — | — |")
        for key, label, root, name, judged in (
                ("unified8", "统一写法，面片自己的法向，网格边长 ≈ Δx（第八轮）", ROUND8, "a5_unified_r1", False),
                ("unified", "**统一写法，光滑法向，网格边长 ≈ Δx（本轮）**", ROUND, "a5_unified_r1", True),
                ("equal_volume", "统一写法，光滑法向，等体积的网格（加跑）", ROUND, "a5_equal_volume_r1", False),
                ("fine8", "统一写法，网格边长 ≈ Δx/2（第八轮）", ROUND8, "a5_unified_fine_r1", False),
                ("exact8", "统一写法，纹理和平面取自球的解析式（第八轮）", ROUND8, "a5_unified_exact_r1", False)):
            run = rotor(root, name)
            if run is None:
                sphere.append(f"| {label} | 没跑完 | | | | | |")
                continue
            differences = (100.0 * (run["torque"] / base_torque.mean() - 1.0),
                           100.0 * (run["kinetic_energy_window_mean"] / base_energy.mean() - 1.0))
            scatter = (100.0 * (base_torque.max() - base_torque.min()) / base_torque.mean(),
                       100.0 * (base_energy.max() - base_energy.min()) / base_energy.mean())
            passed = max(abs(value) for value in differences) <= 0.1
            record[f"sphere_{key}"] = {"torque": run["torque"], "energy": run["kinetic_energy_window_mean"],
                                       "differences": differences, "passed": bool(passed)}
            sphere.append(f"| {label} | {run['torque']:.6f} | {run['kinetic_energy_window_mean']:.6f} | "
                          f"{'是' if run['alive_constant'] else '**否**'} | {differences[0]:+.4f}（{scatter[0]:.4f}） | "
                          f"{differences[1]:+.4f}（{scatter[1]:.4f}） | "
                          + (("过" if passed else "**没过**") if judged else ("在线内" if passed else "在线外")) + " |")
    write_table("effect_sphere.md", sphere + [
        "", "3-D 立方体里转动的球（R = 6 h，Re 48），`rotor_run.py` 到 t = 10，平均 8–10；同一时刻、同一窗口比。"
            "“等体积的网格” = 把球的三角网格整体放大到围住的体积等于球的体积（顶点在球面上的内接网格体积小 0.054 %）。"])
    cube = ["| 交点 | 动能（末） | 对解析 % | 动能（t = 8–10 的平均） | 对解析 % | 粒子数 | 离墙最小距离 / Δx | 线（0.5 % 以内） |",
            "|---|---|---|---|---|---|---|---|"]
    base = round7.cube_entry(ROUND8 / "a3" / "box_run" / "cube_analytic")
    for key, label, directory, judged in (("analytic", "解析（第八轮）", ROUND8 / "a3" / "box_run" / "cube_analytic", False),
                                          ("unified8", "统一写法（第八轮）", ROUND8 / "a3" / "box_run" / "cube_unified", False),
                                          ("unified", "**统一写法（本轮：2.2–2.4 之后）**", ROUND / "box" / "box_run" / "cube_unified", True)):
        entry = round7.cube_entry(directory)
        if entry is None or base is None:
            cube.append(f"| {label} | 没跑完 | | | | | | |")
            continue
        differences = (100.0 * (entry["final"] / base["final"] - 1.0), 100.0 * (entry["mean"] / base["mean"] - 1.0))
        record[f"cube_{key}"] = {"final": entry["final"], "mean": entry["mean"], "differences": differences}
        cube.append(f"| {label} | {entry['final']:.4f} | " + ("—" if key == "analytic" else f"{differences[0]:+.3f}")
                    + f" | {entry['mean']:.4f} | " + ("—" if key == "analytic" else f"{differences[1]:+.3f}")
                    + f" | {'、'.join(f'{count:,}' for count in entry['alive'])} | {entry['wall']:.3f} | "
                    + (("过" if max(abs(value) for value in differences) <= 0.5 else "**没过**") if judged else "—") + " |")
    write_table("effect_cube.md", cube + [
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速，`box_run.py` 到 t = 10，各 1 次。"])
    save("effect.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.2 the block's runs
def block_runs_table(arguments) -> int:
    """3.2: the block at rest and in the lid-driven cavity. No accuracy line (no analytic reference): the particle
    count, whether a fluid particle entered the solid, the speeds, where the fastest particle is."""
    import csv
    record = {}
    lines = ["| 算例 | 到 t | 粒子数（全程） | 离墙最小距离 / Δx（全程最小） | \\|v\\| 最大 / √(gH)（最后五分之一） | \\|v\\| rms | "
             "末时刻最快的粒子：位置；离块最近的角 / h；离墙 / Δx | 动能：t = 5 / t = 10 / 末 |", "|---|---|---|---|---|---|---|---|"]
    half = BLOCK_HALF
    for key, label, name in (("rest_v1", "静水，第一版几何（边长 1.0 和 0.2：壁面落在格点上，流体粒子少 1 %）", "block_rest"),
                             ("rest", "**静水（盒 1.004，块 0.204）**", "block_rest_v2"),
                             ("rest_long", "同上，跑到 t = 20（加跑）", "block_rest_v2_long"),
                             ("rest_normals", "同上，交点换成第七轮的组合（加跑）", "block_rest_normals")):
        directory = ROUND / "rest" / "hydrostatic" / name
        if not (directory / "summary.json").exists():
            lines.append(f"| {label} | 没跑完 | | | | | | |")
            continue
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        with open(directory / "series.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        corner_half = 0.1 if key == "rest_v1" else half
        last = rows[-1]
        position = np.array([float(last["fastest_x"]), float(last["fastest_y"])])
        corner = float(np.linalg.norm(np.abs(position) - corner_half)) / BLOCK_SUPPORT
        tail = rows[int(0.8 * len(rows)):]
        near_corner = float(np.mean([np.linalg.norm(np.abs([float(row["fastest_x"]), float(row["fastest_y"])]) - corner_half)
                                     < BLOCK_SUPPORT for row in tail]))
        alive = sorted({int(row["alive"]) for row in rows})
        moments = np.array([float(row["time"]) for row in rows])
        energies = np.array([float(row["kinetic_energy"]) for row in rows])
        entry = {"time": summary["time"], "alive": alive,
                 "wall_distance": summary["whole_run"]["wall_distance_minimum_over_spacing"],
                 "max": summary["last_fifth"]["speed_maximum_over_scale"],
                 "rms": summary["last_fifth"]["speed_root_mean_square_over_scale"], "fastest": position.tolist(),
                 "fastest_corner_distance_over_support": corner, "fastest_near_corner_share": near_corner,
                 "kinetic_energy": float(last["kinetic_energy"]),
                 "kinetic_energy_maximum": max(float(row["kinetic_energy"]) for row in rows)}
        record[key] = entry
        lines.append(f"| {label} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in alive)} | "
                     f"{entry['wall_distance']:.3f} | {entry['max']:.2e} | {entry['rms']:.2e} | "
                     f"({position[0]:+.3f}, {position[1]:+.3f})；{corner:.1f} h；{float(last['fastest_wall_distance_over_spacing']):.1f} Δx"
                     f"（最后五分之一的采样里 {100 * near_corner:.0f} % 在块的角旁 h 以内） | "
                     + " / ".join(f"{float(np.interp(moment, moments, energies)):.2e}" for moment in (5.0, 10.0)
                                  if moment <= moments[-1] + 0.1) + f" / {entry['kinetic_energy']:.2e} |")
    for key, label, name in (("cavity_v1", "盖驱动，块边长 0.2（转 30°）", "block_cavity"),
                             ("cavity", "**盖驱动（光滑盖速，250²，块 0.204，转 30°）**", "block_cavity_v2")):
        entry = round7.cube_entry(ROUND / "box" / "box_run" / name)
        if entry is None:
            lines.append(f"| {label} | 没跑完 | | | | | | |")
            continue
        record[key] = entry
        lines.append(f"| {label} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in entry['alive'])} | "
                     f"{entry['wall']:.3f} | 最大速度 {entry['speed']:.3f}（盖速 1） | — | — | {entry['final']:.4f} |")
    write_table("block_runs.md", lines + [
        "", "2-D 盒子中间一个方形固体块（折线给出，块的折线流体在外），泊松撒种加按层松弛的壁面（`structured` 不接受凸进流体的角），"
            "统一写法（默认）。静水：`hydrostatic.py`，g = 10，本机；盖驱动：`box_run.py`，Re 1000 的光滑盖速方腔。"
            "“离墙最小距离”大于 0 = 没有流体粒子进入固体。"])
    save("block_runs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.3 from the mesh
def mesh_table(arguments) -> int:
    """3.3: the particles made from the mesh too (unified, smooth normals, the defaults)."""
    rest = ROUND / "rest" / "hydrostatic"
    record = {}
    lines = ["| 算例 | 壁面和粒子 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 中位数 | \\|v\\| rms（各次） | 中位数 | 粒子数守恒 | "
             "对参照（中位数）：最大、rms | 线 |", "|---|" + "---|" * 9]
    reference = rest_values([f"hexagon_relative_r{run}" for run in (1, 2)], rest)
    mesh = rest_values([f"hexagon_mesh_unified_r{run}" for run in (1, 2)], rest)
    for key, label, values in (("analytic", "解析图元，规则 7（局部体积 + `relative`；本轮 2.5 的 2 次）", reference),
                               ("mesh", "**折线网格（默认：统一写法、局部体积、`relative`）**", mesh)):
        if values is None:
            lines.append(f"| 2-D 正六边形静水 | {label} | 0 | 没跑完 | | | | | | |")
            continue
        medians = (float(np.median(values["max"])), float(np.median(values["rms"])))
        cells = ["—", "—"]
        if key == "mesh" and reference is not None:
            ratios = (medians[0] / float(np.median(reference["max"])), medians[1] / float(np.median(reference["rms"])))
            passed = max(ratios) <= 1.2 and values["kept"]
            record["hexagon"] = {"max": values["max"].tolist(), "rms": values["rms"].tolist(), "ratios": ratios,
                                 "passed": bool(passed)}
            cells = [f"{ratios[0]:.2f} 倍、{ratios[1]:.2f} 倍", ("过" if passed else "**没过**") + "（都 ≤ 1.2 倍）"]
        lines.append(f"| 2-D 正六边形静水 | {label} | {values['max'].size} | "
                     + "、".join(f"{value:.2e}" for value in values["max"]) + f" | {medians[0]:.2e} | "
                     + "、".join(f"{value:.2e}" for value in values["rms"]) + f" | {medians[1]:.2e} | "
                     f"{'是' if values['kept'] else '**否**'} | " + " | ".join(cells) + " |")
    old = rest_values([f"torus_mesh_r{run}" for run in (1, 2)], ROUND6 / "b2" / "hydrostatic")
    new = rest_values(["torus_mesh_unified"], rest)
    for key, label, values in (("old", "三角网格，交点 `samples`（第六轮的 2 次）", old), ("new", "**三角网格（默认：统一写法）**", new)):
        if values is None:
            lines.append(f"| 3-D 圆环面静水 | {label} | 0 | 没跑完 | | | | | | |")
            continue
        medians = (float(np.median(values["max"])), float(np.median(values["rms"])))
        cells = ["—", "—"]
        if key == "new":
            record["torus"] = {"max": values["max"].tolist(), "rms": values["rms"].tolist(), "kept": values["kept"]}
            if old is not None:
                cells[0] = (f"对第六轮：{medians[0] / float(np.median(old['max'])):.2f} 倍、"
                            f"{medians[1] / float(np.median(old['rms'])):.2f} 倍")
            cells[1] = ("过" if values["kept"] else "**没过**") + "（不丢粒子）"
        lines.append(f"| 3-D 圆环面静水 | {label} | {values['max'].size} | "
                     + "、".join(f"{value:.2e}" for value in values["max"]) + f" | {medians[0]:.2e} | "
                     + "、".join(f"{value:.2e}" for value in values["rms"]) + f" | {medians[1]:.2e} | "
                     f"{'是' if values['kept'] else '**否**'} | " + " | ".join(cells) + " |")
    plates = round7.cube_entry(ROUND / "box" / "box_run" / "plates_mesh_unified")
    plate_lines = ["| 算例 | 到 t | 粒子数（全程） | 动能（末） | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | 线（不丢粒子） |",
                   "|---|---|---|---|---|---|---|---|"]
    if plates is None:
        plate_lines.append("| 3-D 圆柱加端板的 Taylor–Couette（三角网格，默认） | 没跑完 | | | | | | |")
    else:
        record["plates"] = plates
        plate_lines.append(f"| 3-D 圆柱加端板的 Taylor–Couette（三角网格，默认） | {plates['time']:.2f} | "
                           f"{'、'.join(f'{count:,}' for count in plates['alive'])} | {plates['final']:.5f} | "
                           f"{plates['speed']:.3f} | {plates['wall']:.3f} | {plates['fallbacks']} / {plates['overflow']} | "
                           + ("过" if len(plates["alive"]) == 1 else "**没过**") + " |")
    write_table("mesh.md", lines + [
        "", "壁面粒子和流体粒子都从网格生成（`mesh.use: region`），算例里不写交点和壁面体积的键（走默认）。`hydrostatic.py` 到 t = 10，"
            "|v| 取最后五分之一时间段。正六边形的参照是同样默认设置下的解析图元（规则 7）。", ""] + plate_lines + [
        "", "`box_run.py` 到 t = 10。"])
    save("mesh.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.4 cost, two cards
def cost_table(arguments) -> int:
    """3.4: the step time of analytic and unified on the N = 100 cube (remote, alone, no time stamps), and the
    two-card run of the N = 50 cube from a mesh against the one-card run."""
    import csv
    record = {}
    file = ROUND / "remote" / "timing" / "cube" / "summary.json"
    lines = ["| 算例 | 交点 | 每步（µs）：三轮的中位数（最小–最大） | 步 / 秒（中位数） | 对解析 | 线（不比解析慢 5 % 以上） |",
             "|---|---|---|---|---|---|"]
    if file.exists():
        summary = json.loads(file.read_text(encoding="utf-8"))
        reference = None
        for mode, label in (("analytic", "解析"), ("unified", "统一写法（本轮）")):
            rate = (summary["labels"].get(mode) or {}).get("steady_fps")
            if not rate:
                lines.append(f"| 3-D 立方体 N = 100 | {label} | 没测 | | | |")
                continue
            step = (1.0e6 / rate["median"], 1.0e6 / rate["maximum"], 1.0e6 / rate["minimum"])
            reference = reference or step
            ratio = step[0] / reference[0]
            record[mode] = {"step": step, "ratio": ratio}
            lines.append(f"| 3-D 立方体 N = 100（转 30°） | {label} | {step[0]:.1f}（{step[1]:.1f}–{step[2]:.1f}） | "
                         f"{rate['median']:.1f} | " + ("—" if mode == "analytic" else f"{100 * (ratio - 1):+.1f} %") + " | "
                         + ("" if mode == "analytic" else ("过" if ratio <= 1.05 else "**没过**")) + " |")
    write_table("cost.md", lines + [
        "", "`dual_timing.py --device-map 0 --no-anatomy`（一张卡，不带任何时间戳），三轮交错，3000 步（前 1000 步不计）；"
            "远端的 RTX 5090，这张卡上没有别的运行；冻结的 8b8f3616。"])
    dual = ["| 卡数 | 到 t | 粒子数（全程） | 溢出、出界、回退等计数（各项全程最大） | 离墙不到下限 0.25Δx 的流体粒子（一次采样里最多） | 末动能 | "
            "对单卡 % | 离墙最小距离 / Δx | 步 / 秒 | 线（守恒、计数为零、动能差 ≤ 0.1 %） |", "|---|---|---|---|---|---|---|---|---|---|"]
    energies = {}
    for key, label in (("dual_k1", "1（本机 1 号卡）"), ("dual_k2", "2（本机两张卡）")):
        directory = ROUND / "box" / "box_run" / key
        if not (directory / "series.csv").exists():
            dual.append(f"| {label} | 没跑完 | | | | | | | | |")
            continue
        with open(directory / "series.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        counters = {name: max(int(float(row[name])) for row in rows) for name in rows[0]
                    if name.startswith("overflow") or name in ("outside_box_count", "correction_fallbacks",
                                                               "gradient_fallbacks")}
        below_floor = max(int(float(row["below_floor_count"])) for row in rows)
        alive = sorted({int(row["alive"]) for row in rows})
        energy = float(rows[-1]["kinetic_energy"])
        energies[key] = energy
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        difference = 100.0 * (energy / energies["dual_k1"] - 1.0) if "dual_k1" in energies else float("nan")
        entry = {"alive": alive, "counters": counters, "energy": energy, "difference": difference,
                 "below_floor": below_floor,
                 "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
                 "rate": float(summary["steps_per_second"]), "time": float(rows[-1]["time"])}
        record[key] = entry
        verdict = "—"
        if key == "dual_k2":
            entry["passed"] = bool(len(alive) == 1 and not any(counters.values()) and abs(difference) <= 0.1)
            verdict = "过" if entry["passed"] else "**没过**"
        dual.append(f"| {label} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in alive)} | "
                    + ("全为 0" if not any(counters.values()) else "、".join(f"{name} {value}" for name, value in counters.items() if value))
                    + f" | {below_floor} | {energy:.6f} | " + ("—" if key == "dual_k1" else f"{difference:+.4f}")
                    + f" | {entry['wall']:.3f} | "
                    f"{entry['rate']:.0f} | {verdict} |")
    write_table("dual.md", dual + [
        "", "3-D 立方体方腔 N = 50（只转墙 30°，均匀盖速），壁面和粒子都从 12 个三角形的网格生成，统一写法（默认）；`box_run.py` 到 t = 2，"
            "冻结的 f8f555a8。两张卡 = 沿 x 切成两片的链。"])
    save("cost.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ the device check
VERIFY_CASES = (("旋转 30° 的方腔 250²", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_unified"),
                ("圆环 R₁/h = 10", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_unified"),
                ("圆环 R₁/h = 5", "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_unified"),
                ("球 R = 0.5", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_unified"),
                ("旋转 30° 的立方体 N = 50", "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_unified"),
                ("圆柱加端板", "taylor_couette_3d_layered_poisson_per_layer_sdf_unified"),
                ("盒中方块（凸进流体的角）", BLOCK_CASE))


def round8_command(function, arguments) -> int:
    """A command of round 8's tool (the device check, the branch count) with this round's cases and output."""
    saved = (round8.TABLES, round8.CACHE, round8.VERIFY_CASES)
    round8.TABLES, round8.CACHE, round8.VERIFY_CASES = TABLES, CACHE, VERIFY_CASES
    try:
        return function(arguments)
    finally:
        round8.TABLES, round8.CACHE, round8.VERIFY_CASES = saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("compare")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=30_000)
    for name in ("compare-tables", "reflex", "block", "branches", "volume", "effect", "block-runs", "mesh", "cost"):
        commands.add_parser(name)
    sub = commands.add_parser("verify")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=20_000)
    arguments = parser.parse_args()
    if arguments.command == "compare-tables":
        compare_tables(json.loads((CACHE / "compare.json").read_text(encoding="utf-8")))
        return 0
    if arguments.command in ("verify", "branches"):
        return round8_command({"verify": round8.verify, "branches": round8.branches}[arguments.command], arguments)
    return {"compare": compare, "reflex": reflex, "block": block, "volume": volume_table, "effect": effect_table,
            "block-runs": block_runs_table, "mesh": mesh_table, "cost": cost_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
