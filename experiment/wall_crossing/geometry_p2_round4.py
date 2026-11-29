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


# ------------------------------------------------------------------------------------------------ 4.2 runs
ROUND3 = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round3"
ROUND7_LOGS = REPOSITORY_ROOT / "logs" / "general_geometry" / "round7"
REMOTE_CAVITY = ROUND / "remote" / "cavity"
STEADY_WINDOW = (80.05, 100.05)         # the uniform lid's statistics window (round 1's UNIFORM_WINDOW)


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    from experiment.wall_crossing import geometry_p2_round1 as round1
    saved = round1.CACHE
    if "round4" in str(root):
        round1.CACHE = CACHE
    try:
        entry = round1.analyse(root, name, resolution, window)
    finally:
        round1.CACHE = saved
    return None if entry is None or "missing" in entry else entry


def kinetic_spread(run: pathlib.Path) -> dict | None:
    """The kinetic energy's mean and standard deviation over STEADY_WINDOW (samples.jsonl), the density's range and
    the runner's last convergence numbers (windows.jsonl)."""
    path = run / "samples.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    inside = [row for row in rows if STEADY_WINDOW[0] <= row["time"] <= STEADY_WINDOW[1]]
    if not inside:
        return None
    energy = np.array([row["kinetic_energy"] for row in inside])
    out = {"mean": float(energy.mean()), "std": float(energy.std()), "samples": len(inside),
           "density": [float(min(row["density_min"] for row in inside)), float(max(row["density_max"] for row in inside))],
           "end_time": float(rows[-1]["time"])}
    windows = run / "windows.jsonl"
    if windows.exists():
        entries = [json.loads(line) for line in windows.read_text(encoding="utf-8").splitlines() if line.strip()]
        if entries:
            out["last_window"] = entries[-1]
    return out


def full(arguments) -> int:
    from experiment.wall_crossing import general_geometry_round6 as round6
    from experiment.wall_crossing import general_geometry_round7 as round7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    from experiment.wall_crossing import geometry_p2_round2 as round2
    round4 = round6._round4()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    rows, verdicts, record = [], {}, {}
    # hydrostatics: the hexagon (3 runs) and the box with a cylinder (2 runs) against round 6's lattice walls
    for key, geometry, runs, label in (("hexagon", "hexagon", 3, "正六边形静水，到 t = 10"),
                                       ("box_cylinder", "box_cylinder", 2, "盒中圆柱静水，到 t = 10")):
        entry = round1.hydrostatic_group([ROUND / "hydrostatic" / f"{key}_structured_r{run}" for run in range(1, runs + 1)])
        lattice = round1.hydrostatic_group(round1.LATTICE_HYDROSTATIC[geometry])
        if entry is None:
            rows.append(f"| {label}（{runs} 次） | rms 中位数 ≤ 1.2 倍、最大中位数 ≤ 1.5 倍点阵 | 没跑完 | 没判 |")
            continue
        rms_ratio, max_ratio = entry["rms_median"] / lattice["rms_median"], entry["max_median"] / lattice["max_median"]
        failed = any(run["failed"] for run in entry["runs"])
        verdicts[key] = rms_ratio <= 1.2 and max_ratio <= 1.5 and not failed and len(entry["runs"]) == runs
        record[key] = {"rms_ratio": rms_ratio, "max_ratio": max_ratio, "runs": entry["runs"]}
        rows.append(f"| {label}（{len(entry['runs'])} 次） | rms 中位数 ≤ 1.2 倍、最大中位数 ≤ 1.5 倍点阵 | rms {rms_ratio:.2f} 倍、"
                    f"最大 {max_ratio:.2f} 倍（各次 rms " + "、".join(f"{run['rms']:.2e}" for run in entry["runs"]) + "，最大 "
                    + "、".join(f"{run['max']:.2e}" for run in entry["runs"]) + "） | "
                    + ("过" if verdicts[key] else "**没过**") + " |")
    # smooth lids, 30 and 45 degrees, against the axis-aligned 250^2 (rounds 4-8's reference and windows)
    axis_group = round7.smooth_groups()["axis_250"]
    for degrees, name in ((30, "smooth30_structured"), (45, "smooth45_structured")):
        largest, cells, complete = 0.0, [], True
        for window in ("80-100", "90-110"):
            axis = [entry for entry in (analyse(root, run, 250, window) for root, run in axis_group[3]) if entry]
            mine = analyse(REMOTE_CAVITY, name, 250, window)
            if not axis or mine is None:
                complete = False
                continue
            differences = {key: 100.0 * (abs(mine["values"][key]) - np.mean([abs(entry["values"][key]) for entry in axis]))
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
    # the uniform lid: translation and steadiness
    names = ("uniform_structured_00", "uniform_structured_x1of3")
    pair = [analyse(REMOTE_CAVITY, name, 250, round1.UNIFORM_WINDOW) for name in names]
    spreads = [kinetic_spread(REMOTE_CAVITY / name) for name in names]
    reference = kinetic_spread(ROUND3 / "remote" / "cavity" / "uniform_poisson_00")
    if all(pair) and all(spreads):
        first, second = ({key: float(entry["deviation"][key]) for key in quantities} for entry in pair)
        difference = {key: second[key] - first[key] for key in quantities}
        largest = max(abs(value) for value in difference.values())
        steady = [spread["std"] <= 10.0 * reference["std"] for spread in spreads]
        verdicts["translation"] = largest <= 0.2 and all(steady)
        record["translation"] = {"first": first, "second": second, "difference": difference, "spreads": spreads,
                                 "reference_spread": reference}
        rows.append("| 旋转方腔 30°，均匀盖速，250²，平移 (0, 0)、(Δx/3, 0)（远端） | 平移差 ≤ 0.2 pp；两次都定常（动能标准差与第三轮"
                    f"不平移那次 {reference['std']:.4f} 同一量级：≤ 10 倍） | 平移差 "
                    + "、".join(f"{symbols[key]} {value:+.3f}" for key, value in difference.items())
                    + f"，最大 \\|差\\| {largest:.3f} pp；动能标准差 " + "、".join(f"{spread['std']:.4f}" for spread in spreads)
                    + "（均值 " + "、".join(f"{spread['mean']:.2f}" for spread in spreads) + "），密度 "
                    + "、".join(f"{spread['density'][0]:.2f}–{spread['density'][1]:.2f}" for spread in spreads)
                    + "，结束于 t = " + "、".join(f"{spread['end_time']:.2f}" for spread in spreads) + " | "
                    + ("过" if verdicts["translation"] else "**没过**") + " |")
        # against Marchi, next to phase 1's fitted + standoff pair (round 6)
        fitted_pair = [round2.analyse(root, name, 250) for root, name in round2.CONTROL_CELLS[("fitted", "standoff")][1]]
        record["marchi"] = {"structured": [first, second],
                            "fitted_standoff": [{key: float(entry["deviation"][key]) for key in quantities}
                                                for entry in fitted_pair if entry]}
    else:
        rows.append("| 旋转方腔 30°，均匀盖速，平移对 | 平移差 ≤ 0.2 pp；两次都定常 | 没跑完 | 没判 |")
    # 3-D Taylor-Couette
    smokes = [round1.smoke_entry(ROUND / "smoke" / "box_run" / f"couette3d_per_layer_r{run}") for run in (1, 2)]
    if all(smokes):
        kept = all(entry["kept"] and entry["time"] >= 9.99 for entry in smokes)
        verdicts["couette_3d"] = kept
        rows.append("| 3-D Taylor–Couette（圆柱加端板），到 t = 10（2 次） | 不丢粒子 | "
                    + "；".join(f"到 t = {entry['time']:.2f}，粒子数{'守恒' if entry['kept'] else '变了 ' + str(entry['alive'])}"
                               f"，离墙最小 {entry['wall']:+.3f}Δx" for entry in smokes) + " | "
                    + ("过" if kept else "**没过**") + " |")
    else:
        rows.append("| 3-D Taylor–Couette | 不丢粒子 | 没跑完 | 没判 |")
    # the cube
    axis_rows = round7.series(ROUND7_LOGS / "smoke" / "box_run" / "cube50_axis")
    cube_rows = round7.series(ROUND / "smoke" / "box_run" / "cube50_per_layer")
    if axis_rows and cube_rows and float(cube_rows[-1]["time"]) >= 9.99:
        differences = {moment: 100.0 * (round7.at_time(cube_rows, "kinetic_energy", moment)
                                        / round7.at_time(axis_rows, "kinetic_energy", moment) - 1.0) for moment in (5.0, 10.0)}
        conserved = len({int(row["alive"]) for row in cube_rows}) == 1
        verdicts["cube"] = all(abs(value) <= 2.0 for value in differences.values()) and conserved
        record["cube"] = differences
        rows.append("| 3-D 旋转立方体 N = 50，到 t = 10（1 次） | 与轴对齐的动能差 ≤ 2 % | "
                    + "、".join(f"t = {moment:g}：{value:+.2f} %" for moment, value in differences.items())
                    + f"（第三轮所有层一起松弛：−0.74 %、−1.01 %）；粒子数{'守恒' if conserved else '**不守恒**'} | "
                    + ("过" if verdicts["cube"] else "**没过**") + " |")
    else:
        rows.append("| 3-D 旋转立方体 N = 50 | 与轴对齐的动能差 ≤ 2 % | 没跑完 | 没判 |")
    lines = ["| 检验 | 通过线 | 本轮（2-D `structured`，3-D `poisson` + 按层松弛；都是 `layered` + `round` + `flush` + 松弛） | 判读 |",
             "|---|---|---|---|"] + rows
    if "marchi" in record:
        lines += ["", "均匀盖速的两次对 Marchi 的偏差（pp），与第一期贴体 + standoff（第六轮的一对）并排：", "",
                  "| 组 | 平移 | " + " | ".join(symbols[key] for key in quantities) + " |", "|---|---|" + "---|" * len(quantities)]
        for label, entries in (("`structured`（本轮）", record["marchi"]["structured"]),
                               ("贴体 + standoff（第六轮）", record["marchi"]["fitted_standoff"])):
            for shift, values in zip(("(0, 0)", "(Δx/3, 0)"), entries):
                lines.append(f"| {label} | {shift} | " + " | ".join(f"{values[key]:+.3f}" for key in quantities) + " |")
    lines += ["", "静水：点阵 = 第六轮的点阵壁面，rms = 末 1/5 段 |v| 均方根的时间平均，最大 = 同段最大 |v|。光滑盖速：差 = (|本组| − "
                  "|轴对齐|) / |轴对齐|，%，窗口 80–100、90–110，轴对齐 = 第四轮的两次。均匀盖速：截在 t = 100.05，窗口 80.05–100.05，"
                  "对 Marchi 的偏差（pp）；“定常”：同一窗口里动能的标准差，第三轮不平移那次（`uniform_poisson_00`）是 "
                  + (f"{reference['std']:.4f}" if reference else "—") + "，不超过它的 10 倍算同一量级。立方体：轴对齐 = 第七轮的 "
                  "`cube50_axis`。"]
    write_table("full.md", lines)
    save("full.json", {"verdicts": verdicts, "record": record})
    return 0


# ------------------------------------------------------------------------------------------------ 4.3 regression
def regression(arguments) -> int:
    """4.3 items 1-4 from logs/geometry_p2/round4/regression (regression.sh, states.sh)."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND4_STATES
    out = ROUND / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["new"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对 1537ac5（3baf6ec 和 7054ea4 时各查一次，都一样） | 相同 {spirv['identical']}（simple / adami 的 {spirv['identical_non_crossing']} 个在内），"
                     f"改 {spirv['changed']}、新 {spirv['new']}、少 {spirv['gone']} | " + ("过" if same else "**没过**") + " |")
    def compare(first_path: pathlib.Path, second_path: pathlib.Path) -> tuple:
        first, second = np.load(first_path), np.load(second_path)
        different = [key for key in first.files if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        extra = sorted(set(second.files) - set(first.files))
        return len({key.split("|")[0] for key in first.files}), len(first.files), different, extra

    # item 2: the earlier rounds' cases, base against the runs' commit (new) and the final commit (final); the
    # round's own cases, the runs' commit against the final one (the 3-D defaults changed in between)
    pairs = [("dumps_base.npz", "dumps_new.npz", "以前各轮的点阵填充算例 {cases} 个（第三轮的 152 个 + 第三轮新加的 20 个），"
                                                 "基准 1537ac5 与 3baf6ec（跑实验的代码）各加载一次"),
             ("dumps_base.npz", "dumps_final.npz", "同上，基准与 7054ea4（最终代码，3-D 默认值改了，13 个算例写上了原来的值）"),
             ("dumps_r4_run.npz", "dumps_r4_final.npz", "本轮的 {cases} 个新算例，3baf6ec 与 7054ea4 各加载一次（默认值改动不影响跑过的算例）")]
    for first_name, second_name, what in pairs:
        if not ((out / first_name).exists() and (out / second_name).exists()):
            continue
        cases, arrays, different, extra = compare(out / first_name, out / second_name)
        passed = not different and not extra
        ok &= passed
        lines.append(f"| 2 | {what.format(cases=cases)} | {arrays:,} 个数组，逐字节相同 {arrays - len(different):,}，"
                     f"不同 {len(different)}" + (f"：{', '.join(different[:6])}" if different else "") + " | "
                     + ("过" if passed else "**没过**") + " |")
    frozen = json.loads((out / "frozen.json").read_text(encoding="utf-8")) if (out / "frozen.json").exists() else None
    if frozen:
        rows = {label: sum(field["rows"] for comparison in entry.values() for field in comparison.values())
                for label, entry in frozen.items()}
        passed = all(value == 0 for value in rows.values())
        ok &= passed
        lines.append("| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场；3baf6ec 和 7054ea4 时各查一次） | "
                     + "；".join(f"{label}：不同的行 {value}" for label, value in rows.items()) + " | "
                     + ("过" if passed else "**没过**") + " |")
    results = []
    for label, case, _ in PHASE2_ROUND4_STATES:
        path = out / f"coverage_{label}.out"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        rows = [line for line in text.splitlines() if line.startswith("| |")]
        passed = (len(rows) == 3 and all(" 0, 0, 0 |" in row for row in rows[:2])
                  and all(row.rstrip().endswith("逐位相同 |") for row in rows))
        results.append((label, case, passed, bool(text)))
    covered = all(passed for _, _, passed, _ in results)
    ok &= covered
    lines.append(f"| 4 | 本轮新算例的覆盖检查 {len(results)} 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | "
                 f"{sum(passed for _, _, passed, _ in results)} 个过"
                 + ("" if covered else "；没过 / 没跑：" + "、".join(label for label, _, passed, _ in results if not passed))
                 + " | " + ("过" if covered else "**没过**") + " |")
    write_table("regression.md", lines + ["", "覆盖检查各算例：" + "；".join(
        f"`{case}` {'过' if passed else ('**没过**' if present else '没跑')}" for _, case, passed, present in results)])
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ figure
FIGURE_CORNERS = (   # (row title, source, the vertex)
    ("正六边形 120° 角\n顶点 (0.25, −0.433)", "hydrostatic_2d_hexagon", (0.25, -0.4330127018922193)),
    ("30° 方腔 90° 角\n（左下角）", "cavity_2d_n250_rot30_walls", None))
FIGURE_LAYOUTS = (("fitted", "`fitted`（第一期）"), ("poisson", "`poisson`（第三轮）"), ("structured", "`structured`（本轮）"))
FIGURE_HALF = 9.0          # dx: the window along the corner's tangent, each side
FIGURE_DEPTH = 5.4         # dx: below the vertex (into the solid)


def corner_frame(source: str, vertex) -> tuple:
    """(vertex, the unit vector along the corner (x), the unit vector into the solid along the bisector (-y)) of one
    vertex of the structured boundary (the nearest to vertex; None: the one with the smallest x + y)."""
    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion, structured_boundary
    geometry, support, spacing, dimension, lower, upper = geometry_of(source)
    faces, vertices = structured_boundary(AnalyticRegion(geometry, lower, upper, support, spacing))
    points = np.array([point[:2] for point in vertices])
    index = int(np.argmin(points.sum(axis=1))) if vertex is None else int(np.argmin(
        ((points - np.asarray(vertex)) ** 2).sum(axis=1)))
    incoming = next(face for face in faces if face.end_vertex == index)
    outgoing = next(face for face in faces if face.start_vertex == index)
    bisector = incoming.outward_at(vertices[index])[:2] + outgoing.outward_at(vertices[index])[:2]
    down = bisector / np.linalg.norm(bisector)
    along = np.array([-down[1], down[0]])
    return points[index], along, down, spacing, (incoming, outgoing)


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
    figure_, axes = plt.subplots(2, 3, figsize=(12.0, 5.6), sharex=True, sharey=True)
    shades = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 5))
    rows = []
    for row_index, (title, source, vertex) in enumerate(FIGURE_CORNERS):
        origin, along, down, spacing, (incoming, outgoing) = corner_frame(source, vertex)
        for column, (layout, label) in enumerate(FIGURE_LAYOUTS):
            axis = axes[row_index, column]
            walls = make_walls(source, layout)
            relative = (walls["positions"][:, :2] - origin) / spacing
            x, y = relative @ along, -(relative @ down)
            inside = (np.abs(x) <= FIGURE_HALF) & (y >= -FIGURE_DEPTH) & (y <= 1.0)
            # the walls just outside the window too, for the neighbour counts
            points = np.column_stack([x, y])
            pairs = cKDTree(points[inside]).query_pairs(0.8, output_type="ndarray")
            chosen = points[inside]
            for first, second in pairs:
                axis.plot(chosen[[first, second], 0], chosen[[first, second], 1], color="#d95f02", linewidth=2.0, zorder=1)
            layers = walls["layers"][inside]
            for k in range(5):
                mask = layers == k
                axis.scatter(chosen[mask, 0], chosen[mask, 1], s=24, color=shades[k], edgecolor="white", linewidth=0.5,
                             zorder=2, label=f"第 {k} 层" if row_index == 0 and column == 0 else None)
            # the two faces of the corner (the fluid above them)
            for face, sign in ((incoming, -1.0), (outgoing, 1.0)):
                tangent = face.tangent[:2] if face.kind == "line" else None
                if tangent is None:
                    continue
                end = sign * 12.0 * tangent
                axis.plot([0.0, end @ along], [0.0, -(end @ down)], color="#444444", linewidth=1.0, zorder=0)
            nearest, _ = cKDTree(chosen).query(chosen, k=2)
            axis.set_title(f"{label.replace('`', '')}\n窗口里最近邻最小 {nearest[:, 1].min():.2f}Δx，< 0.8Δx 的对 {len(pairs)}",
                           fontsize=9)
            axis.set_xlim(-FIGURE_HALF - 0.5, FIGURE_HALF + 0.5)
            axis.set_ylim(-FIGURE_DEPTH - 0.3, 1.3)
            axis.set_aspect("equal")
            axis.grid(color="#e6e6e6", linewidth=0.5)
            for (x_value, y_value), layer in zip(chosen, layers):
                rows.append(f"{source},{layout},{x_value:.6f},{y_value:.6f},{int(layer)}")
        axes[row_index, 0].set_ylabel(f"{title}\n沿角平分线 / Δx", fontsize=9)
    for axis in axes[1]:
        axis.set_xlabel("沿角 / Δx（顶点在原点，固体在下）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#d95f02", linewidth=2.0))
    labels.append("< 0.8Δx 的对")
    handles.append(plt.Line2D([], [], color="#444444", linewidth=1.0))
    labels.append("Ω 的边界")
    figure_.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9)
    figure_.suptitle("角上的壁面：第一期 fitted、第三轮 poisson（松弛后）、本轮 structured", fontsize=11)
    figure_.tight_layout(rect=(0, 0.05, 1, 0.96), h_pad=1.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "corner_layouts.png", dpi=160)
    (FIGURES / "corner_layouts.csv").write_text("geometry,layout,along_over_dx,normal_over_dx,layer\n" + "\n".join(rows)
                                                + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / 'corner_layouts.png'}", flush=True)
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
    for name in ("generation-table", "full", "figure"):
        commands.add_parser(name)
    commands.add_parser("regression")
    arguments = parser.parse_args()
    return {"regularity": regularity_table, "generation": generation, "generation-table": generation_table,
            "full": full, "figure": figure, "regression": regression}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
