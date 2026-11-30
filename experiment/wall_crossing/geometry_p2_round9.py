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
BLOCK_HALF = 0.1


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
    for name in ("compare-tables", "reflex", "block", "branches"):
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
    return {"compare": compare, "reflex": reflex, "block": block}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
