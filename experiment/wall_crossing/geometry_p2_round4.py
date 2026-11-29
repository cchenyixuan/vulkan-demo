"""
geometry_p2_round4.py - general geometry phase 2, round 4 (claude/general_geometry_phase2_report.md 第四轮): every layer
laid out regularly - 2-D lattice_fill.layer_seeding structured (equal spacing piece by piece, no seeding, no relaxation),
3-D poisson seeding with lattice_fill.layer_relaxation per_layer - then the defaults.
Tables in claude/general_geometry_phase2/round4/tables/, figure and data in claude/general_geometry_phase2/round4/.

    python -m experiment.wall_crossing.geometry_p2_round4 regularity      section 2: the in-layer regularity of the
                                                                          existing layouts (fitted, lattice, poisson)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round4"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round4"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the walls
# layouts: fitted (phase 1, hole fill, tie 1e-6 dx: rule 1's walls), and layered (round corners) seeded by lattice,
# poisson or (this round) structured; poisson_per_layer: poisson with layer_relaxation per_layer
LAYOUTS = {"fitted": {"wall_layout": "fitted"},
           "lattice": {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "lattice"},
           "poisson": {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "poisson"},
           "structured": {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "structured"},
           "poisson_per_layer": {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "poisson",
                                 "layer_relaxation": "per_layer"}}
LAYOUT_LABELS = {"fitted": "`fitted`（第一期）", "lattice": "`layered` + `lattice`", "poisson": "`layered` + `poisson`",
                 "structured": "`layered` + `structured`（本轮）",
                 "poisson_per_layer": "`layered` + `poisson` + 按层松弛（本轮）"}


def geometry_of(source: str, translate=None):
    """(geometry, h, dx, dimension, lower, upper) of cases/general_geometry/<source>; translate: every primitive (and
    the extent) moved by that vector (4.1's translation of the geometry against the lattice)."""
    from experiment.wall_crossing import general_geometry_round6 as round6
    geometry, support, spacing, dimension = round6.load_geometry(source)
    fill = geometry.lattice_fill
    lower, upper = np.asarray(fill.extent_lower, dtype=np.float64), np.asarray(fill.extent_upper, dtype=np.float64)
    if translate is not None:
        shift = np.asarray(translate, dtype=np.float64)
        primitives = tuple(dataclasses.replace(primitive, point=tuple(float(value) for value in
                                                                      np.asarray(primitive.point) + shift))
                           for primitive in geometry.primitives)
        lower, upper = lower + shift, upper + shift
        fill = dataclasses.replace(fill, extent_lower=tuple(lower), extent_upper=tuple(upper))
        geometry = dataclasses.replace(geometry, primitives=primitives, lattice_fill=fill)
    return geometry, support, spacing, dimension, lower, upper


def make_walls(source: str, layout: str, translate=None, cached: bool = True) -> dict:
    """{positions, layers, pieces (structured), seconds, record fields} of one layout on one geometry; cached in CACHE
    as walls_<source>_<layout>[_translated].npz."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    tag = f"{source}_{layout}" + ("_translated" if translate is not None else "")
    path = CACHE / f"walls_{tag}.npz"
    if cached and path.exists():
        with np.load(path, allow_pickle=False) as archive:
            out = {key: archive[key] for key in archive.files}
        out["meta"] = json.loads(str(out["meta"]))
        return out
    geometry, support, spacing, dimension, lower, upper = geometry_of(source, translate)
    fill = dataclasses.replace(geometry.lattice_fill, fluid_fill="flush", fluid_relax="off", hole_fill=True,
                               **{key: value for key, value in LAYOUTS[layout].items()})
    geometry = dataclasses.replace(geometry, lattice_fill=fill)
    started = time.perf_counter()
    if layout == "fitted":
        walls = geometry_module.fitted_walls(geometry, spacing, support, lower, upper, hole_fill=True,
                                             tie_tolerance=fill.tie_tolerance)
        positions, layers, pieces = walls.positions, walls.layers, np.full(walls.positions.shape[0], -9)
        meta = {"iterations": 0, "converged": True}
    else:
        filled = geometry_module.lattice_fill(geometry, spacing, support, lower, upper)
        record = filled.layered
        positions, layers = record.positions, record.layers
        pieces = getattr(record, "pieces", None)
        pieces = np.full(positions.shape[0], -9) if pieces is None else pieces
        meta = {"iterations": record.iterations, "converged": record.converged, "seeds": record.seeds}
    meta.update({"seconds": time.perf_counter() - started, "spacing": spacing, "support": support,
                 "dimension": dimension})
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, positions=positions, layers=layers, pieces=pieces, meta=json.dumps(meta))
    return {"positions": positions, "layers": layers, "pieces": pieces, "meta": meta}


# ------------------------------------------------------------------------------------------------ section 2
def layer_chains(positions: np.ndarray, layers: np.ndarray, layer: int, spacing: float) -> list:
    """2-D: the pieces of one layer (points within LAYER_LOOP_LINK dx linked), each as (rows in angle order about the
    mean point of the WHOLE layer, the spacings along that order, the last to the first included). As
    wall_layers_v7.layer_loops, but the angle is taken about the layer's mean (the region's centre for the closed
    layers here), not each piece's own: an open straight piece (fitted's deepest rows, cut at the corners) sorted about
    its own mean point comes out scrambled."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_layers_v7 import LAYER_LOOP_LINK
    rows = np.flatnonzero(layers == layer)
    if rows.size == 0:
        return []
    centre = positions[rows, :2].mean(axis=0)
    pairs = cKDTree(positions[rows, :2]).query_pairs(LAYER_LOOP_LINK * spacing, output_type="ndarray")
    graph = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(rows.size, rows.size))
    count, labels = connected_components(graph, directed=False)
    chains = []
    for label in range(count):
        members = rows[labels == label]
        relative = positions[members, :2] - centre
        ordered = members[np.argsort(np.arctan2(relative[:, 1], relative[:, 0]), kind="stable")]
        points = positions[ordered, :2]
        chains.append((ordered, np.sqrt(((np.roll(points, -1, axis=0) - points) ** 2).sum(axis=1))))
    return chains


def regularity(positions: np.ndarray, layers: np.ndarray, spacing: float, dimension: int,
               pieces: np.ndarray | None = None) -> dict:
    """The in-layer regularity of every layer (labels of the layout itself: fitted's layer behind its own primitive,
    layered's layer). 2-D: the spacings of neighbours along the layer (its closed loops, wall_layers_v7.layer_loops:
    angle order about the loop's mean point); 3-D: each point's distance to the nearest point of its own layer. Per
    layer CV = std / mean and min / mean; with pieces (structured: face id >= 0, corner piece < 0) also the CV of the
    face pieces alone (the spacings of neighbours inside one face piece)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_layers_v7 import LAYER_LOOP_GAP_LIMIT
    rows = []
    for layer in np.unique(layers):
        ends = 0
        if dimension == 2:
            loops = layer_chains(positions, layers, int(layer), spacing)
            values = np.concatenate([spacings for _, spacings in loops]) if loops else np.zeros(0)
            # a spacing over LAYER_LOOP_GAP_LIMIT dx is the two ends of an open chain (fitted's deepest rows end where
            # their corner points lie h or farther from Omega), not neighbours
            ends = int((values > LAYER_LOOP_GAP_LIMIT * spacing).sum())
            values = values[values <= LAYER_LOOP_GAP_LIMIT * spacing]
            face_values = []
            if pieces is not None and (pieces >= 0).any():
                for ordered, spacings in loops:
                    owner = pieces[ordered]
                    following = np.roll(owner, -1)
                    face_values.append(spacings[(owner >= 0) & (owner == following)])
            face_values = np.concatenate(face_values) if face_values else np.zeros(0)
        else:
            members = positions[layers == layer, :3]
            values, _ = cKDTree(members).query(members, k=2)
            values = values[:, 1]
            face_values = np.zeros(0)
        if values.size < 2:
            continue
        entry = {"layer": int(layer), "count": int((layers == layer).sum()), "mean": float(values.mean() / spacing),
                 "cv": float(values.std() / values.mean()), "min_ratio": float(values.min() / values.mean()),
                 "max_ratio": float(values.max() / values.mean()), "chain_ends": ends}
        if face_values.size >= 2:
            entry["face_cv"] = float(face_values.std() / face_values.mean())
        rows.append(entry)
    return {"rows": rows, "cv_max": max(row["cv"] for row in rows), "min_ratio": min(row["min_ratio"] for row in rows),
            "face_cv_max": max((row["face_cv"] for row in rows if "face_cv" in row), default=None)}


REGULARITY_GEOMETRIES = {"cavity_2d_n250_rot30_walls": "旋转方腔 30° 250²",
                         "cavity_2d_n250_rot45_walls": "旋转方腔 45° 250²",
                         "taylor_couette_2d_r10": "Taylor–Couette R1/h = 10", "hydrostatic_2d_hexagon": "正六边形"}


def regularity_table(arguments) -> int:
    layouts = arguments.layouts or ["fitted", "lattice", "poisson"]
    record = {}
    lines = ["| 几何 | 排布 | 各层 CV（第 0 → 4 层） | 最大 CV | 最小间距 / 平均间距（最小的一层） | 平均间距 / Δx（各层） |",
             "|---|---|---|---|---|---|"]
    for source, label in REGULARITY_GEOMETRIES.items():
        for layout in layouts:
            walls = make_walls(source, layout, cached=not arguments.fresh)
            meta = walls["meta"]
            result = regularity(walls["positions"], walls["layers"], meta["spacing"], meta["dimension"],
                                walls["pieces"] if layout == "structured" else None)
            record[f"{source}|{layout}"] = result
            ends = sum(row["chain_ends"] for row in result["rows"])
            lines.append(f"| {label} | {LAYOUT_LABELS[layout]} | "
                         + "、".join(f"{100 * row['cv']:.1f} %" for row in result["rows"])
                         + f" | **{100 * result['cv_max']:.1f} %** | {result['min_ratio']:.3f} | "
                         + "、".join(f"{row['mean']:.3f}" for row in result["rows"])
                         + (f"（断开的链 {ends // 1} 处，不计）" if ends else "") + " |")
            print(lines[-1], flush=True)
    write_table(arguments.table or "regularity.md", lines + [
        "", "2-D：每层的点按 2Δx 内相连分段，按绕整层平均点（区域中心）的极角排序，相邻两点的距离；各层把该层所有段的间距放在一起算"
            " CV = 标准差 / 平均值，和最小间距 / 平均间距；大于 3Δx 的“间距”是一条不闭合的链的两端（`fitted` 最深一层的角点离 Ω 已有"
            " h 以上被去掉，那一层断成四段），不算相邻，不计入。3-D：每个点到同层最近点的距离。层用各排布自己的标号：`fitted` 是它在自己图元后面的"
            "第 k 层（角上补洞放回的点按生成它的图元算），`layered` 是它所在的层。壁面在本轮代码之前生成（不改代码，只算数）："
            "`fitted` = `fitted_walls`（补洞、tie 1e−6Δx，第一期规则 1 的壁面），`layered` = `lattice_fill` 的 `layered` + `round`。"])
    save(arguments.table.replace(".md", ".json") if arguments.table else "regularity.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 4.1 generation
GENERATION_2D = {"cavity_2d_n250_rot30_walls": "旋转方腔 30° 250²", "cavity_2d_n250_rot45_walls": "旋转方腔 45° 250²",
                 "hydrostatic_2d_hexagon": "正六边形", "hydrostatic_2d_circle": "圆（流体在内）",
                 "taylor_couette_2d_r10": "Taylor–Couette R1/h = 10", "hydrostatic_2d_box_cylinder": "盒中圆柱"}
GENERATION_3D = {"cavity3d_n50_rot30_walls": "3-D 立方体 N = 50（转 30°）",
                 "cavity3d_n50_rot45_walls": "3-D 立方体 N = 50（转 45°，法向 (1, 1, 0)/√2）",
                 "taylor_couette_3d": "3-D 圆柱加端板"}
TRANSLATION = (1.0 / 3.0, 0.0, 0.0)     # x dx: 4.1's translation of the geometry against the lattice


def matched(first: np.ndarray, second: np.ndarray) -> float:
    """The largest distance of a point of either set to the nearest of the other (inf when the counts differ)."""
    from scipy.spatial import cKDTree
    if first.shape[0] != second.shape[0]:
        return float("inf")
    one, _ = cKDTree(second[:, :3]).query(first[:, :3])
    two, _ = cKDTree(first[:, :3]).query(second[:, :3])
    return float(max(one.max(), two.max()))


def generation_one(case_name: str) -> dict:
    """The full load of a case (no time step): its walls' checks (round 3's) and section 2's regularity."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import length_scale
    from experiment.wall_crossing import general_geometry_round6 as round6
    from experiment.wall_crossing import geometry_p2_round1 as round1
    from experiment.wall_crossing import geometry_p2_round3 as round3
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
    samples, _, _ = round6.band_samples(geometry, lower, upper, (layered.layer_count - 0.5) * spacing,
                                        spacing / (8.0 if dimension == 2 else 3.0), scale, support)
    gap, _ = tree.query(samples[:, :dimension])
    counts = round3.layer_counts(geometry, walls, layered.layers, layered.layer_count, spacing)
    pieces = layered.pieces if layered.pieces is not None else None
    out = {"case": case_name, "dimension": dimension, "seeding": layered.seeding, "relaxation": layered.relaxation,
           "walls": int(walls.shape[0]), "iterations": layered.iterations, "converged": layered.converged,
           "nearest_minimum": float(nearest[:, 1].min() / spacing), "nearest_mean": float(nearest[:, 1].mean() / spacing),
           "close_pairs": int(tree.query_pairs(0.8 * spacing, output_type="ndarray").shape[0]),
           "gap_maximum": float(gap.max() / spacing), "counts": counts,
           "regularity": regularity(walls, layered.layers, spacing, dimension, pieces),
           "structure": layered.structure, "wall_seconds": layered.seconds_seed + layered.seconds_relax,
           "load_seconds": seconds}
    relaxed = record.get("fluid_relax")
    if relaxed is not None:
        out.update({"fluid_iterations": relaxed.iterations, "fluid_seconds": relaxed.seconds})
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"case_walls_{case_name}.npz", positions=walls, layers=layered.layers,
             pieces=np.full(walls.shape[0], -9) if pieces is None else pieces)
    save(f"generation_{case_name}.json", out)
    return out


def generation(arguments) -> int:
    """4.1: the full loads of the round's cases, and the comparisons of the 2-D structured walls (with fitted, and
    against a translation)."""
    names = arguments.cases or ([f"{source}_layered_structured" for source in GENERATION_2D]
                                + ["cavity_2d_n250_rot30_walls_translated_x1of3_layered_structured"]
                                + [f"{source}_layered_poisson_per_layer" for source in GENERATION_3D])
    for name in names:
        if arguments.cached and (CACHE / f"generation_{name}.json").exists():
            continue
        entry = generation_one(name)
        print(f"{name}: walls {entry['walls']}, NN {entry['nearest_minimum']:.3f}, gap {entry['gap_maximum']:.3f}, "
              f"layer deviation {entry['counts']['maximum']}, CV max {entry['regularity']['cv_max']:.4f}, face CV "
              f"{entry['regularity']['face_cv_max']}, iterations {entry['iterations']}, {entry['load_seconds']:.1f} s",
              flush=True)
    if arguments.cases:
        return 0
    comparisons = {}
    # the geometries without a vertex: structured = the fitted walls, point by point
    for source in ("hydrostatic_2d_circle", "taylor_couette_2d_r10"):
        structured = np.load(CACHE / f"case_walls_{source}_layered_structured.npz")["positions"]
        fitted = make_walls(source, "fitted")["positions"]
        spacing = make_walls(source, "fitted")["meta"]["spacing"]
        comparisons[source] = {"structured": int(structured.shape[0]), "fitted": int(fitted.shape[0]),
                               "largest_dx": matched(structured, fitted) / spacing}
    # the box with a cylinder: the cylinder's part
    source = "hydrostatic_2d_box_cylinder"
    archive = np.load(CACHE / f"case_walls_{source}_layered_structured.npz")
    structure = json.loads((CACHE / f"generation_{source}_layered_structured.json").read_text(encoding="utf-8"))["structure"]
    circle_faces = [index for index, face in enumerate(structure["faces"]) if face["kind"] == "circle"]
    cylinder = structure["faces"][circle_faces[0]]["primitive"]
    part = archive["positions"][np.isin(archive["pieces"], circle_faces)]
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    geometry, support, spacing, dimension, lower, upper = geometry_of(source)
    fitted = geometry_module.fitted_walls(geometry, spacing, support, lower, upper, hole_fill=True, tie_tolerance=1e-6)
    fitted_part = fitted.positions[fitted.primitives == cylinder]
    comparisons[source] = {"structured": int(part.shape[0]), "fitted": int(fitted_part.shape[0]),
                           "largest_dx": matched(part, fitted_part) / spacing}
    # the translation: (a) the case pair (the lattice origin moved by -dx/3: the walls must not move at all);
    # (b) the geometry itself moved by (dx/3, 0) against the lattice: the walls must move with it
    first = np.load(CACHE / "case_walls_cavity_2d_n250_rot30_walls_layered_structured.npz")["positions"]
    second = np.load(CACHE / "case_walls_cavity_2d_n250_rot30_walls_translated_x1of3_layered_structured.npz")["positions"]
    spacing = 0.004
    comparisons["translation_case_pair"] = {"largest_dx": matched(first, second) / spacing,
                                            "bitwise": bool(first.shape == second.shape and np.array_equal(first, second))}
    for source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot45_walls", "hydrostatic_2d_hexagon"):
        _, _, spacing, _, _, _ = geometry_of(source)
        shift = np.asarray(TRANSLATION) * spacing
        base = make_walls(source, "structured", cached=False)["positions"]
        moved = make_walls(source, "structured", translate=shift, cached=False)["positions"]
        comparisons[f"translation_geometry|{source}"] = {"largest_dx": matched(base + shift, moved) / spacing}
    for key, value in comparisons.items():
        print(key, value, flush=True)
    save("generation_comparisons.json", comparisons)
    return 0


def generation_table(arguments) -> int:
    from experiment.wall_crossing import geometry_p2_round3 as round3
    comparisons = json.loads((CACHE / "generation_comparisons.json").read_text(encoding="utf-8"))
    lines = ["| 几何 | 最近邻最小 / Δx（≥ 0.8） | 最大空隙 / Δx（≤ 0.8） | 每层点数最大偏差（≤ 3 %） | 面片各层 CV 最大（≤ 1 %） | "
             "整层 CV 最大 | 最小间距 / 平均间距 | 逐点比较（≤ 1e−6Δx） | 壁面粒子 | 判定 |", "|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = {}
    special = {"hydrostatic_2d_circle": ("与 `fitted`", comparisons.get("hydrostatic_2d_circle")),
               "taylor_couette_2d_r10": ("与 `fitted`", comparisons.get("taylor_couette_2d_r10")),
               "hydrostatic_2d_box_cylinder": ("圆柱部分与 `fitted`", comparisons.get("hydrostatic_2d_box_cylinder"))}
    for source, label in GENERATION_2D.items():
        path = CACHE / f"generation_{source}_layered_structured.json"
        if not path.exists():
            lines.append(f"| {label} | 没算 | | | | | | | | |")
            verdicts[source] = False
            continue
        entry = json.loads(path.read_text(encoding="utf-8"))
        result = entry["regularity"]
        face_cv = result["face_cv_max"]
        checks = [("最近邻", entry["nearest_minimum"] >= 0.8), ("空隙", entry["gap_maximum"] <= 0.8),
                  ("层点数", entry["counts"]["maximum"] <= 0.03),
                  ("面片 CV", face_cv is None or face_cv <= 0.01)]
        cell = "—"
        if source in special:
            what, comparison = special[source]
            same = comparison is not None and comparison["largest_dx"] <= 1e-6
            checks.append((what, same))
            cell = (f"{what}：{comparison['structured']} 对 {comparison['fitted']} 个，最大差 "
                    + (f"{comparison['largest_dx']:.1e}Δx" if np.isfinite(comparison["largest_dx"]) else "点数不同"))
        if source == "cavity_2d_n250_rot30_walls":
            pair = comparisons["translation_case_pair"]
            moved = comparisons[f"translation_geometry|{source}"]
            same = pair["largest_dx"] <= 1e-6 and moved["largest_dx"] <= 1e-6
            checks.append(("平移", same))
            pair_text = "逐位相同" if pair["bitwise"] else f"最大差 {pair['largest_dx']:.1e}Δx"
            cell = (f"平移：算例对（点阵原点移 −Δx/3）壁面{pair_text}；"
                    f"几何移 (Δx/3, 0)：对原壁面加同样平移最大差 {moved['largest_dx']:.1e}Δx")
        elif f"translation_geometry|{source}" in comparisons:
            moved = comparisons[f"translation_geometry|{source}"]
            cell = f"几何移 (Δx/3, 0)：最大差 {moved['largest_dx']:.1e}Δx（只报告）"
        passed = all(ok for _, ok in checks)
        verdicts[source] = passed
        lines.append(f"| {label} | {entry['nearest_minimum']:.3f} | {entry['gap_maximum']:.3f} | "
                     f"{100 * entry['counts']['maximum']:.2f} % | "
                     + ("—（没有面片）" if face_cv is None else f"{100 * face_cv:.3f} %") + " | "
                     f"{100 * result['cv_max']:.1f} % | {result['min_ratio']:.3f} | {cell} | {entry['walls']:,} | "
                     + ("过" if passed else "**没过**（" + "、".join(name for name, ok in checks if not ok) + "）") + " |")
    lines += ["", f"**2-D 的要求{'全部满足' if all(verdicts.values()) else '没有全部满足'}。**", ""]
    # 3-D: per layer against round 3's joint relaxation (made again here with the same code)
    lines += ["| 3-D 几何 | 松弛 | 最近邻最小 / Δx | 最大空隙 / Δx | 每层点数最大偏差 | 各层 CV（第 0 → 3 层） | 最小间距 / 平均间距 | "
              "壁面松弛次数 | 壁面粒子 |", "|---|---|---|---|---|---|---|---|---|"]
    for source, label in GENERATION_3D.items():
        for relaxation, case in (("按层（本轮）", f"{source}_layered_poisson_per_layer"),
                                 ("所有层一起（第三轮）", f"{source}_layered_poisson")):
            path = CACHE / f"generation_{case}.json"
            if not path.exists():
                lines.append(f"| {label} | {relaxation} | 没算 | | | | | | |")
                continue
            entry = json.loads(path.read_text(encoding="utf-8"))
            result = entry["regularity"]
            lines.append(f"| {label} | {relaxation} | {entry['nearest_minimum']:.3f} | {entry['gap_maximum']:.3f} | "
                         f"{100 * entry['counts']['maximum']:.2f} % | "
                         + "、".join(f"{100 * row['cv']:.1f} %" for row in result["rows"])
                         + f" | {result['min_ratio']:.3f} | {entry['iterations']} | {entry['walls']:,} |")
    write_table("generation.md", lines + [
        "", "全部完整加载（不推进时间）：2-D `layered` + `round` + `structured` + `flush` + 松弛，3-D `layered` + `round` + "
            "`poisson` + `flush` + 松弛。最大空隙、每层点数同第三轮的量法（2-D 每层闭合环的点数对环长 / Δx，3-D 对解析面积 / "
            "Δx²）。规整度同第 2 节；面片 CV = 只取同一面片内相邻两点的间距（角段除外）。逐点比较：两组点互相找最近点的最大距离"
            "（点数不同记“点数不同”）；`fitted` = `fitted_walls`（补洞、tie 1e−6Δx）。平移：(a) 算例对 "
            "`cavity_2d_n250_rot30_walls[_translated_x1of3]_layered_structured`（平移是把点阵原点移 −Δx/3，几何不动）；"
            "(b) 把四个图元和范围一起移 (Δx/3, 0)、点阵不动，生成的壁面与原壁面加 (Δx/3, 0) 比。3-D 第三轮那一行用第三轮的"
            "算例本轮重新加载。"])
    save("generation_verdict.json", {"verdicts": verdicts, "all": all(verdicts.values())})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    regularity_parser = commands.add_parser("regularity")
    regularity_parser.add_argument("--layouts", nargs="*", default=None)
    regularity_parser.add_argument("--table", default=None)
    regularity_parser.add_argument("--fresh", action="store_true", help="make the walls again (no cache)")
    generation_parser = commands.add_parser("generation")
    generation_parser.add_argument("--cases", nargs="*", default=None)
    generation_parser.add_argument("--cached", action="store_true", help="skip the cases with a record")
    commands.add_parser("generation-table")
    arguments = parser.parse_args()
    return {"regularity": regularity_table, "generation": generation,
            "generation-table": generation_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
