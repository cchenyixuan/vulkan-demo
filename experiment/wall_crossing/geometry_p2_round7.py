"""
geometry_p2_round7.py - general geometry phase 2, round 7 (claude/general_geometry_phase2_report.md 第七轮): triangle
meshes, round 2 (the crossing from the two ends' distances AND normals), the wall particles' local volume. Tables and
figures in claude/general_geometry_phase2/round7/.

    python -m experiment.wall_crossing.geometry_p2_round7 compare [--device 1]     2.3: C0-C4 x (a)(b)(c) on the host

compare: the pairs of round 6's pair test (the same cases, the same random choice) and the cylinder with end plates; per
pair the crossing s of five formulas from sigma_i, n_i (three sources) and the wall record's d_j, n_j; the coefficient
1 + d / max(phi, floor) against 1 / s of the exact crossing. The device only samples the texture (source (b), the
hardware's linear filter); every formula runs on the host in float64.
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

from experiment.wall_crossing import geometry_p2_round6 as round6                                      # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round7"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round7"
TABLES = FIGURES / "tables"
CASES = round6.CASES


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 2.3 the comparison
COMPARE_CASES = round6.PAIR_CASES + (
    ("圆柱加端板（曲面与平面相交的棱）", "taylor_couette_3d_layered_poisson_per_layer_sdf_level3"),)
CANDIDATES = (("C0", "二级：s = σ_i/(σ_i + d_j)"), ("C1", "全部对走三级（再取一次样）"),
              ("C2", "三次 Hermite，两步牛顿"), ("C3", "两个切平面取先穿过的"),
              ("C4", "棱旁 C3，其余 C2"))
SOURCES = (("a", "(a) 精确的 σ_i、n_i"), ("b", "(b) 硬件线性插值 + 中心差分"),
           ("c", "(c) 自己插值 + 插值式的导数"))
GROUPS = ("带标记的壁面粒子", "不带标记", "其中：不带标记，流体粒子离特征棱不到 h", "其中：不带标记，流体粒子离特征棱超过 h")


def analytic_sigma_gradient(geometry, positions: np.ndarray, reach: float, scale: float) -> tuple:
    """(sigma, grad sigma) of the analytic region at points inside it: the nearest primitive's distance and normal."""
    from experiment.v7.utils.wall_geometry_v7 import membership, primitive_gradient
    columns = membership(geometry, positions)
    nearest = columns.argmin(axis=1)
    gradient = np.zeros((positions.shape[0], 3))
    for index, primitive in enumerate(geometry.primitives):
        rows = nearest == index
        if rows.any():
            gradient[rows] = primitive_gradient(primitive, positions[rows])
    return columns.min(axis=1), gradient


def interpolant_with_gradient(grid, positions: np.ndarray) -> tuple:
    """Source (c): the 4 (2-D) / 8 grid points about every position, a linear interpolation with float32 weights and
    the same interpolant's derivative (what a shader does with texelFetch)."""
    axes = 2 if grid.dimension == 2 else 3
    counts = grid.counts
    texel = np.float32(grid.spacing)
    coordinate = ((positions[:, :axes].astype(np.float32) - grid.origin[:axes].astype(np.float32))
                  * (np.float32(1.0) / texel))
    base = np.clip(np.floor(coordinate).astype(np.int64), 0, np.maximum(counts[:axes] - 2, 0))
    weight = (coordinate - base.astype(np.float32)).astype(np.float32)
    values = grid.values
    sigma = np.zeros(positions.shape[0], dtype=np.float32)
    gradient = np.zeros((positions.shape[0], 3), dtype=np.float32)
    corners = ([(dx, dy) for dy in (0, 1) for dx in (0, 1)] if axes == 2
               else [(dx, dy, dz) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)])
    for corner in corners:
        index = [base[:, axis] + corner[axis] for axis in range(axes)]
        value = values[0, index[1], index[0]] if axes == 2 else values[index[2], index[1], index[0]]
        factors = [(weight[:, axis] if corner[axis] else np.float32(1.0) - weight[:, axis]) for axis in range(axes)]
        product = np.ones(positions.shape[0], dtype=np.float32)
        for factor in factors:
            product = product * factor
        sigma += product * value
        for axis in range(axes):
            others = np.ones(positions.shape[0], dtype=np.float32)
            for other in range(axes):
                if other != axis:
                    others = others * factors[other]
            gradient[:, axis] += (np.float32(1.0) if corner[axis] else np.float32(-1.0)) * others * value / texel
    return sigma.astype(np.float64), gradient.astype(np.float64)


def device_with_gradient(kernel, grid, positions: np.ndarray, dimension: int) -> tuple:
    """Source (b): the device's linear filter at the position, and central differences one texel either way."""
    axes = 2 if dimension == 2 else 3
    sigma = kernel.sample(grid, positions, dimension)
    gradient = np.zeros((positions.shape[0], 3))
    for axis in range(axes):
        step = np.zeros(3)
        step[axis] = grid.spacing
        gradient[:, axis] = (kernel.sample(grid, positions + step, dimension)
                             - kernel.sample(grid, positions - step, dimension)) / (2.0 * grid.spacing)
    return sigma, gradient


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1), 1e-300)[:, None]


def crossing_level2(sigma, depth):
    return np.clip(sigma / np.maximum(sigma + depth, 1e-300), 0.0, 1.0)


def crossing_level3(sigma, depth, start, middle_sigma):
    """One step of regula falsi from s0 with sigma at x_0 (wall_crossing_mesh_pair_geometry's level 3)."""
    positive = middle_sigma > 0.0
    forward = start + (1.0 - start) * middle_sigma / np.where(positive, middle_sigma + depth, 1.0)
    backward = start * sigma / np.where(positive, 1.0, np.maximum(sigma - middle_sigma, 1e-300))
    return np.where(positive, forward, backward)


def crossing_hermite(sigma, depth, slope_fluid, slope_wall, start, steps: int = 2) -> tuple:
    """C2: the zero of the cubic with H(0) = sigma_i, H(1) = -d_j, H'(0) = g_i, H'(1) = g_j, by Newton from s0; a step
    with H' >= 0 or a result outside (0, 1) falls back to s0. Returns (s, fell back)."""
    crossing = start.copy()
    fallback = np.zeros(start.shape[0], dtype=bool)
    for _ in range(steps):
        s = crossing
        value = ((2 * s ** 3 - 3 * s ** 2 + 1) * sigma + (s ** 3 - 2 * s ** 2 + s) * slope_fluid
                 + (-2 * s ** 3 + 3 * s ** 2) * (-depth) + (s ** 3 - s ** 2) * slope_wall)
        derivative = ((6 * s ** 2 - 6 * s) * sigma + (3 * s ** 2 - 4 * s + 1) * slope_fluid
                      + (-6 * s ** 2 + 6 * s) * (-depth) + (3 * s ** 2 - 2 * s) * slope_wall)
        fallback |= derivative >= 0.0
        updated = s - value / np.where(derivative < 0.0, derivative, -1.0)
        fallback |= (updated <= 0.0) | (updated >= 1.0)
        crossing = np.where(fallback, crossing, updated)
    return np.where(fallback, start, crossing), fallback


def crossing_planes(sigma, depth, slope_fluid, slope_wall, start) -> tuple:
    """C3: the tangent plane at i (s_A = sigma_i / -g_i) and at j (s_B = 1 + d_j / g_j), the one crossed first; a plane
    whose slope is not negative is not used; neither: s0. Returns (s, fell back, s_B <= 0)."""
    use_fluid = slope_fluid < 0.0
    use_wall = slope_wall < 0.0
    first = np.where(use_fluid, sigma / np.where(use_fluid, -slope_fluid, 1.0), np.inf)
    second = np.where(use_wall, 1.0 + depth / np.where(use_wall, slope_wall, -1.0), np.inf)
    crossing = np.minimum(first, second)
    neither = ~np.isfinite(crossing)
    return np.where(neither, start, np.clip(crossing, 0.0, 1.0)), neither, use_wall & (second <= 0.0)


def coefficient_of(crossing, sigma, depth, floor):
    """1 + d / max(phi, floor), phi = s (sigma_i + d_j), d = (1 - s)(sigma_i + d_j); sigma_i <= 0: phi = sigma_i,
    d = d_j (the shader's guard)."""
    span = sigma + depth
    inside = sigma > 0.0
    phi = np.where(inside, crossing * span, sigma)
    distance = np.where(inside, (1.0 - crossing) * span, depth)
    return 1.0 + distance / np.maximum(phi, floor)


def statistics_of(error: np.ndarray, mask: np.ndarray, signed: np.ndarray | None = None) -> dict | None:
    """error: |coefficient - exact| / exact; signed: the same with its sign (the bias: its mean over the group, and
    the share of the pairs with the coefficient too large / too small by more than 10 %, of all pairs)."""
    if not mask.any():
        return None
    value = error[mask]
    out = {"median": float(np.median(value)), "p95": float(np.percentile(value, 95)),
           "p99": float(np.percentile(value, 99)), "share": float((value > 0.1).sum() / mask.size)}
    if signed is not None:
        mine = signed[mask]
        out.update({"bias": float(mine.mean()), "mean_abs": float(value.mean()),
                    "share_high": float((mine > 0.1).sum() / mask.size),
                    "share_low": float((mine < -0.1).sum() / mask.size)})
    return out


def cell(entry: dict | None) -> str:
    if entry is None:
        return "—"
    return (f"{100 * entry['median']:.3f} / {100 * entry['p95']:.2f} / {100 * entry['p99']:.2f} %；"
            f"{100 * entry['share']:.3f} %")


def compare_case(kernel, label: str, name: str, rng, fluid_limit: int) -> dict:
    """Every candidate x source of one case; the half-texel grid is kept for the chosen pair (compare_half)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import length_scale, signed_distance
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
    first_local = np.repeat(np.arange(near.size), counts)             # the pair's fluid particle, a row of near
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
    # float32 positions, as the device holds them
    fluid_positions = fluid[near].astype(np.float32).astype(np.float64)
    wall_positions = walls[second].astype(np.float32).astype(np.float64)
    pair_fluid = fluid_positions[first_local]
    segment = wall_positions - pair_fluid
    identity = source.plane_ids[second].astype(np.uint32)
    depth = ((identity & 15).astype(np.float64) + 0.5) * spacing
    wall_normal = unit(-source.mirror[second].astype(np.float64))
    slope_wall = (wall_normal * segment).sum(axis=1)
    exact = round6.exact_crossing(geometry, pair_fluid, wall_positions)
    cap = 1.0 + support / floor
    exact_coefficient = np.minimum(1.0 / np.maximum(exact, 1.0e-12), cap)
    everything = np.concatenate([walls, fluid])
    scale = length_scale(geometry, everything.min(axis=0), everything.max(axis=0))
    reach = 2.0 * support
    surface = geometry.mesh.surface()
    angle_limit = geometry.mesh.feature_angle_degrees
    wall_feature = (surface.feature_distance(walls, angle_limit) < support)[second]
    fluid_feature = (surface.feature_distance(fluid[near], angle_limit) < support)[first_local]
    flagged = (identity & 16) != 0
    groups = dict(zip(GROUPS, (flagged, ~flagged, ~flagged & fluid_feature, ~flagged & ~fluid_feature)))

    def inputs(key: str, grid) -> tuple:
        if key == "a":
            return analytic_sigma_gradient(geometry, fluid_positions, reach, scale)
        if key == "b":
            return device_with_gradient(kernel, grid, fluid_positions, dimension)
        return interpolant_with_gradient(grid, fluid_positions)

    def evaluate(key: str, grid, normal_key: str | None = None) -> dict:
        """The five crossings of one source: {candidate: (s, sigma_i per pair)} and the counts of the fallbacks.
        normal_key: n_i from another source than sigma_i (the diagnosis of the texture's part)."""
        sigma_fluid, gradient = inputs(key, grid)
        if normal_key is not None:
            gradient = inputs(normal_key, grid)[1]
        sigma = sigma_fluid[first_local]
        slope_fluid = (unit(gradient)[first_local] * segment).sum(axis=1)
        start = crossing_level2(sigma, depth)
        middle = pair_fluid + start[:, None] * segment
        if key == "a":
            middle_sigma = signed_distance(geometry, middle, reach, scale)
        elif key == "b":
            middle_sigma = kernel.sample(grid, middle, dimension)
        else:
            middle_sigma = grid.sample(middle)             # float64 weights: the same interpolant
        hermite, hermite_fallback = crossing_hermite(sigma, depth, slope_fluid, slope_wall, start)
        planes, planes_fallback, plane_behind = crossing_planes(sigma, depth, slope_fluid, slope_wall, start)
        crossings = {"C0": start, "C1": crossing_level3(sigma, depth, start, middle_sigma), "C2": hermite,
                     "C3": planes, "C4": np.where(wall_feature, planes, hermite)}
        return {"crossings": crossings, "sigma": sigma,
                "counts": {"hermite_fallback": float(hermite_fallback.mean()),
                           "planes_neither": float(planes_fallback.mean()),
                           "planes_wall_plane_behind_fluid": float(plane_behind.mean()),
                           "fluid_slope_not_negative": float((slope_fluid >= 0.0).mean()),
                           "wall_slope_not_negative": float((slope_wall >= 0.0).mean()),
                           "sigma_not_positive": float((sigma <= 0.0).mean())}}

    entry = {"label": label, "pairs": int(second.size), "fluid": int(near.size), "dimension": dimension,
             "support": support, "spacing": spacing, "floor": floor,
             "group_pairs": {group: int(mask.sum()) for group, mask in groups.items()},
             "wall_feature_share": float(wall_feature.mean()), "statistics": {}, "counts": {}, "texture": {}}
    coefficients = {}
    for key, _ in SOURCES:
        result = evaluate(key, source.sdf)
        entry["counts"][key] = result["counts"]
        for candidate, crossing in result["crossings"].items():
            coefficient = coefficient_of(crossing, result["sigma"], depth, floor)
            coefficients[(candidate, key)] = coefficient
            signed = (coefficient - exact_coefficient) / exact_coefficient
            error = np.abs(signed)
            entry["statistics"][f"{candidate}|{key}"] = {
                "all": statistics_of(error, np.ones(error.shape[0], dtype=bool), signed),
                **{group: statistics_of(error, mask, signed) for group, mask in groups.items()}}
    # the texture's part: a candidate's coefficient with the texture's inputs against the same with the exact inputs
    for candidate, _ in CANDIDATES:
        for key in ("b", "c"):
            difference = np.abs(coefficients[(candidate, key)] - coefficients[(candidate, "a")]) / exact_coefficient
            entry["texture"][f"{candidate}|{key}"] = {
                "all": statistics_of(difference, np.ones(difference.shape[0], dtype=bool)),
                **{group: statistics_of(difference, mask) for group, mask in groups.items()}}
    # a texel of dx / 2 (the flags as they are)
    from experiment.v7.utils.wall_mesh_v7 import build_signed_distance_grid
    half_geometry = dataclasses.replace(geometry, mesh=dataclasses.replace(geometry.mesh, texture_spacing=0.5))
    half_grid = build_signed_distance_grid(half_geometry, everything.min(axis=0), everything.max(axis=0), spacing, support)
    entry["half"] = {}
    for key in ("b", "c"):
        result = evaluate(key, half_grid)
        for candidate, crossing in result["crossings"].items():
            coefficient = coefficient_of(crossing, result["sigma"], depth, floor)
            error = np.abs(coefficient - exact_coefficient) / exact_coefficient
            entry["half"][f"{candidate}|{key}"] = {
                "all": statistics_of(error, np.ones(error.shape[0], dtype=bool)),
                **{group: statistics_of(error, mask) for group, mask in groups.items()}}
    # which input carries the texture's part: sigma_i of the texture with the exact n_i, and the other way round
    entry["mixed"] = {}
    for label_key, sigma_key, normal_key in (("sigma_b_normal_a", "b", "a"), ("sigma_a_normal_b", "a", "b")):
        result = evaluate(sigma_key, source.sdf, normal_key)
        for candidate in ("C2", "C3", "C4"):
            coefficient = coefficient_of(result["crossings"][candidate], result["sigma"], depth, floor)
            error = np.abs(coefficient - exact_coefficient) / exact_coefficient
            entry["mixed"][f"{candidate}|{label_key}"] = {
                "all": statistics_of(error, np.ones(error.shape[0], dtype=bool)),
                **{group: statistics_of(error, mask) for group, mask in groups.items()}}
    # the texture's own error at the fluid particles of the pairs, / dx, and the angle between its normal and the exact
    exact_sigma, exact_gradient = inputs("a", source.sdf)
    entry["inputs"] = {}
    for key, grid, name_key in (("b", source.sdf, "b"), ("c", source.sdf, "c"), ("b", half_grid, "b_half")):
        sigma_texture, gradient_texture = inputs(key, grid)
        cosine = np.clip((unit(gradient_texture) * unit(exact_gradient)).sum(axis=1), -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine))
        near_edge = surface.feature_distance(fluid[near], angle_limit) < support
        entry["inputs"][name_key] = {
            part: {"sigma_p95": float(np.percentile(np.abs(sigma_texture - exact_sigma)[rows], 95) / spacing),
                   "sigma_max": float(np.abs(sigma_texture - exact_sigma)[rows].max() / spacing),
                   "angle_p95": float(np.percentile(angle[rows], 95)), "angle_max": float(angle[rows].max()),
                   "particles": int(rows.sum())}
            for part, rows in (("near_edge", near_edge), ("away", ~near_edge)) if rows.any()}
    entry["seconds"] = time.perf_counter() - started
    print(f"[compare] {name}: {second.size:,} pairs of {near.size:,} fluid particles, {entry['seconds']:.0f} s", flush=True)
    return entry


def choose(record: dict) -> dict:
    """The brief's rule (2.3): 1. curved (the R1/h = 10 annulus and the sphere, source (a)): C2 if its 95 % quantile is
    below C1's; 2. edges (the flagged group of the cavity and the cube, source (a)): C3 if its share of pairs with an
    error above 10 % is below C1's; 3. source (b) if (b) and (c) are within 20 % on the R1/h = 10 annulus' 95 %
    quantile (of the chosen formula), else (c)."""
    names = {name: key for key, (_, name) in zip(("cavity", "r5", "r10", "r20", "sphere", "cube", "couette3d"), COMPARE_CASES)}
    by_key = {key: record[name] for name, key in names.items() if name in record}
    curved = {key: (by_key[key]["statistics"]["C2|a"]["all"]["p95"], by_key[key]["statistics"]["C1|a"]["all"]["p95"])
              for key in ("r10", "sphere") if key in by_key}
    curved_choice = "C2" if curved and all(first < second for first, second in curved.values()) else "C1"
    edge = {key: (by_key[key]["statistics"]["C3|a"][GROUPS[0]]["share"], by_key[key]["statistics"]["C1|a"][GROUPS[0]]["share"])
            for key in ("cavity", "cube") if key in by_key}
    edge_choice = "C3" if edge and all(first < second for first, second in edge.values()) else "C1"
    overall = {("C2", "C3"): "C4", ("C2", "C1"): "C2（棱旁保留 C1）", ("C1", "C3"): "C3（棱旁）+ C1（曲面）",
               ("C1", "C1"): "C1"}[(curved_choice, edge_choice)]
    formula = "C4" if (curved_choice, edge_choice) == ("C2", "C3") else curved_choice
    source = None
    if "r10" in by_key:
        device = by_key["r10"]["statistics"][f"{formula}|b"]["all"]["p95"]
        own = by_key["r10"]["statistics"][f"{formula}|c"]["all"]["p95"]
        ratio = max(device, own) / max(min(device, own), 1e-300)
        source = {"b": device, "c": own, "ratio": ratio, "choice": "b" if ratio < 1.2 else "c"}
    return {"curved": curved, "curved_choice": curved_choice, "edge": edge, "edge_choice": edge_choice,
            "overall": overall, "formula": formula, "source": source}


def compare(arguments) -> int:
    kernel = round6.MeshKernel(arguments.device)
    rng = np.random.default_rng(round6.SEED)
    record = {}
    cache = CACHE / "compare.json"
    if cache.exists() and not arguments.force:
        record = json.loads(cache.read_text(encoding="utf-8"))
    try:
        for label, name in COMPARE_CASES:
            if arguments.only and name not in arguments.only:
                continue
            if name in record and not arguments.force:
                continue
            record[name] = compare_case(kernel, label, name, rng, arguments.fluid)
            save("compare.json", record)
    finally:
        kernel.close()
    compare_tables(record)
    return 0


def compare_tables(record: dict) -> None:
    lines = ["| 算例 | 组 | 对数（占比） | 写法 | " + " | ".join(text for _, text in SOURCES) + " |", "|---|---|---|---|---|---|---|"]
    for _, name in COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        for group in ("all",) + GROUPS:
            pairs = entry["pairs"] if group == "all" else entry["group_pairs"][group]
            if not pairs:
                continue
            for candidate, _ in CANDIDATES:
                lines.append(f"| {entry['label']} | {'全部对' if group == 'all' else group} | {pairs:,}（"
                             f"{100.0 * pairs / entry['pairs']:.1f} %） | {candidate} | "
                             + " | ".join(cell(entry["statistics"][f"{candidate}|{key}"][group]) for key, _ in SOURCES)
                             + " |")
    write_table("compare.md", lines + [
        "", "每格：系数 1 + d / max(φ, 0.25Δx) 对精确值 1 / s 的相对误差的 中位数 / 95 % / 99 % 分位；分号后是这一组里误差超过 10 % 的对"
            "占**全部**对的比例。粒子对与第六轮 `pairs_coefficient.md` 相同（同一批算例、同一个随机数种子），外加圆柱加端板。"
            "精确的 s = 连线离开解析区域的位置（二分）。texel = Δx。", "",
        "写法：" + "；".join(f"{key} = {text}" for key, text in CANDIDATES) + "。",
        "取法：(a) σ_i 和 n_i 取解析区域的精确值（C1 的第二次取样也取精确的 σ）；(b) 设备的线性插值取 σ_i，梯度 = 沿每个轴前后各一个 texel 的"
        "中心差分（设备取样）；(c) 周围 4 / 8 个格点的值，float32 权重的线性插值，梯度 = 同一个插值式的导数。n_j 都取壁面记录的镜像位移方向，"
        "d_j = (k + ½)Δx。公式都在宿主上用 float64 算。"])
    decision = choose(record)
    save("compare_choice.json", decision)
    print(json.dumps(decision, indent=1, default=float, ensure_ascii=False), flush=True)
    choice_tables(record, decision)


def short(entry: dict | None, bias: bool = False) -> str:
    if entry is None:
        return "—"
    out = f"{100 * entry['p95']:.2f} %；{100 * entry['share']:.3f} %"
    if bias and "bias" in entry:
        out += f"；{100 * entry['bias']:+.2f} %"
    return out


def choice_tables(record: dict, decision: dict) -> None:
    """The tables of the report: (1) the rule's three steps; (2) per case and group, the chosen formula's error with
    the exact inputs (the formula's part), with the texture's inputs (the whole), the difference of the two (the
    texture's part), at a texel of dx / 2, next to C0 and C1 with the texture; (3) the texture's own errors at the
    fluid particles; (4) which input carries the texture's part."""
    formula, source = decision["formula"], (decision["source"] or {}).get("choice", "b")
    labels = {name: label for label, name in COMPARE_CASES}
    rule = ["| 步 | 看什么 | 数（取法 (a)） | 结论 |", "|---|---|---|---|"]
    names = dict(zip(("cavity", "r5", "r10", "r20", "sphere", "cube", "couette3d"), (name for _, name in COMPARE_CASES)))
    rule.append("| 1 曲面 | 95 % 分位：C2 对 C1 | " + "；".join(
        f"{labels[names[key]]}：C2 {100 * first:.4f} %，C1 {100 * second:.3f} %" for key, (first, second) in decision["curved"].items())
        + f" | 曲面用 {decision['curved_choice']} |")
    rule.append("| 2 棱 | 带标记那一组里误差 > 10 % 的对占全部对的比例：C3 对 C1 | " + "；".join(
        f"{labels[names[key]]}：C3 {100 * first:.3f} %，C1 {100 * second:.3f} %" for key, (first, second) in decision["edge"].items())
        + f" | 棱旁用 {decision['edge_choice']}，整体是 {decision['overall']} |")
    if decision["source"]:
        rule.append(f"| 3 取法 | 圆环 R₁/h = 10 上 {formula} 的 95 % 分位：(b) 对 (c) | (b) {100 * decision['source']['b']:.3f} %，"
                    f"(c) {100 * decision['source']['c']:.3f} %，相差 {100 * (decision['source']['ratio'] - 1):.0f} % | "
                    f"相差不到两成，用 ({decision['source']['choice']}) |")
    lines = ["| 算例 | 组 | 对数（占比） | C0，纹理 (b) | C1，纹理 (b) | **" + formula + "，精确输入（公式的误差）** | **" + formula
             + f"，纹理 ({source})（合计）** | 两者之差（纹理带来的） | {formula}，纹理 ({source})，texel = Δx/2 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, name in COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        for group in ("all",) + GROUPS:
            pairs = entry["pairs"] if group == "all" else entry["group_pairs"][group]
            if not pairs:
                continue
            lines.append(
                f"| {entry['label']} | {'全部对' if group == 'all' else group} | {pairs:,}（{100.0 * pairs / entry['pairs']:.1f} %） | "
                + " | ".join([short(entry["statistics"][f"C0|{source}"][group], True),
                              short(entry["statistics"][f"C1|{source}"][group], True),
                              short(entry["statistics"][f"{formula}|a"][group], True),
                              short(entry["statistics"][f"{formula}|{source}"][group], True),
                              short(entry["texture"][f"{formula}|{source}"][group]),
                              short(entry["half"][f"{formula}|{source}"][group])]) + " |")
    inputs = ["| 算例 | 流体粒子 | 个数 | σ_i 的误差 / Δx：95 % / 最大，取法 (b) | n_i 与精确法向的夹角（度）：95 % / 最大，(b) | 同，(c) | "
              "同，(b)，texel = Δx/2 |", "|---|---|---|---|---|---|---|"]
    mixed = ["| 算例 | 组 | σ_i 和 n_i 都精确 | σ_i 取纹理、n_i 精确 | σ_i 精确、n_i 取纹理 | 都取纹理 |", "|---|---|---|---|---|---|"]
    for _, name in COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        for part, part_label in (("near_edge", "离特征棱不到 h"), ("away", "离特征棱超过 h")):
            if part not in entry["inputs"]["b"]:
                continue
            b, c, half = (entry["inputs"][key][part] for key in ("b", "c", "b_half"))
            inputs.append(f"| {entry['label']} | {part_label} | {b['particles']:,} | {b['sigma_p95']:.4f} / {b['sigma_max']:.3f} | "
                          f"{b['angle_p95']:.2f} / {b['angle_max']:.1f} | {c['angle_p95']:.2f} / {c['angle_max']:.1f} | "
                          f"{half['angle_p95']:.2f} / {half['angle_max']:.1f}（σ：{half['sigma_p95']:.4f} / {half['sigma_max']:.3f}） |")
        group = GROUPS[0]
        if entry["group_pairs"][group]:
            mixed.append(f"| {entry['label']} | {group} | " + " | ".join(
                short(item[group], False) for item in (entry["statistics"][f"{formula}|a"],
                                                       entry["mixed"][f"{formula}|sigma_b_normal_a"],
                                                       entry["mixed"][f"{formula}|sigma_a_normal_b"],
                                                       entry["statistics"][f"{formula}|b"])) + " |")
    # the four tables one by one (the report takes them apart) and together
    for name, part in (("choice_rule.md", rule), ("choice_parts.md", lines), ("choice_inputs.md", inputs),
                       ("choice_mixed.md", mixed)):
        (TABLES / name).write_text("\n".join(part) + "\n", encoding="utf-8", newline="\n")
    # the counts of the formulas' fallbacks (exact inputs and the texture's)
    counts = ["| 算例 | 取法 | C2 退回 C0 的对 | 流体端斜率 g_i ≥ 0 的对 | 壁面端斜率 g_j ≥ 0 的对 | C3 两个平面都不能用的对 | "
              "C3 里 s_B ≤ 0 的对 | σ_i ≤ 0 的对 |", "|---|---|---|---|---|---|---|---|"]
    for _, name in COMPARE_CASES:
        if name not in record:
            continue
        for key in ("a", "b"):
            item = record[name]["counts"][key]
            counts.append(f"| {record[name]['label']} | ({key}) | " + " | ".join(
                f"{100 * item[field]:.3f} %" for field in ("hermite_fallback", "fluid_slope_not_negative",
                                                           "wall_slope_not_negative", "planes_neither",
                                                           "planes_wall_plane_behind_fluid", "sigma_not_positive")) + " |")
    (TABLES / "choice_counts.md").write_text("\n".join(counts) + "\n", encoding="utf-8", newline="\n")
    write_table("compare_choice.md", rule + [
        "", "按任务书 2.3 的规则。(a) = σ_i、n_i 取解析区域的精确值。", ""] + lines + [
        "", "每格：系数的相对误差的 95 % 分位；这一组里误差超过 10 % 的对占**全部**对的比例；（有第三个数的）带符号的平均误差，"
            "正 = 系数偏大（交点偏向流体粒子）。“两者之差” = 同一写法用纹理的输入算出的系数与用精确输入算出的系数之差（除以精确系数）。", ""]
        + inputs + ["", "纹理自己的误差，在这批对的流体粒子处：σ_i 对精确的 σ，n_i 对精确的法向（最近的面的法向）。", ""]
        + mixed + ["", f"带标记的那一组里，把 {formula} 的两个输入分别换成纹理的（每格：95 % 分位；误差 > 10 % 的对占全部对的比例）。"])


# ------------------------------------------------------------------------------------------------ 2.4 the device check
VERIFY_CASES = (("旋转 30° 的方腔 250²", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_normals"),
                ("圆环 R₁/h = 10", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_normals"),
                ("球 R = 0.5", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_normals"),
                ("旋转 30° 的立方体 N = 50", "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_normals"))
FORMULAS = (("hermite", 0), ("planes", 1), ("normals", 2))


def verify(arguments) -> int:
    """The solver's own shader function (wall_crossing_mesh_normal_pair_geometry through _test_wall_mesh_normal.comp)
    on a case's near-wall pairs against the host's formula fed with the device's own sigma_i and n_i: the three
    formulas; and the flags of a crossing-normals case (feature edges only)."""
    import struct
    from scipy.spatial import cKDTree
    kernel = round6.MeshKernel(arguments.device, shader="_test_wall_mesh_normal.comp")
    rng = np.random.default_rng(round6.SEED)
    lines = ["| 算例 | 对数 | 写法（特化常量 162） | n_i：设备对宿主中心差分的最大夹角（度） | s：设备对宿主公式 最大 / 99.9 % 分位的差 | "
             "depth ratio 的相对差 最大 / 99.9 % | 两边分支不同的对 |", "|---|---|---|---|---|---|---|"]
    record = {}
    try:
        for label, name in VERIFY_CASES:
            case = round6.load_case(name)
            source = case.wall_source
            grid = source.sdf
            dimension = int(case.physics.dimension)
            support = float(source.smoothing_length)
            spacing = float(grid.layer_spacing)
            floor = float(case.numerics.wall_crossing.distance_floor(spacing / 2.0))
            fluid = np.asarray(case.initial.positions, dtype=np.float64)
            walls = source.positions.astype(np.float64)
            tree = cKDTree(walls)
            near = np.flatnonzero(tree.query(fluid, k=1)[0] < support)
            if near.size > arguments.fluid:
                near = np.sort(rng.choice(near, arguments.fluid, replace=False))
            neighbours = tree.query_ball_point(fluid[near], support * (1.0 - 1e-9))
            counts = np.array([len(items) for items in neighbours])
            first = np.repeat(near, counts)
            second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
            identity = source.plane_ids[second].astype(np.uint32)
            pairs = np.zeros((first.size, 3, 4), dtype=np.float32)
            pairs[:, 0, :3] = fluid[first]
            pairs[:, 0, 3] = identity.view(np.float32)
            pairs[:, 1, :3] = walls[second]
            pairs[:, 2, :3] = source.mirror[second]
            fluid_positions = pairs[:, 0, :3].astype(np.float64)
            segment = pairs[:, 1, :3].astype(np.float64) - fluid_positions
            depth = ((identity & 15).astype(np.float64) + 0.5) * np.float64(np.float32(spacing))
            flagged = (identity & 16) != 0
            wall_slope = (unit(-pairs[:, 2, :3].astype(np.float64)) * segment).sum(axis=1)
            entry = {"pairs": int(first.size), "crossing": grid.crossing, "flagged_pairs": float(flagged.mean()),
                     "statistics": dict(grid.statistics)}
            for formula, constant in FORMULAS:
                result = kernel.run(grid, pairs, dimension, floor, 0, result_rows=3, extra_entries=(
                    (162, struct.pack("<I", constant)), (163, struct.pack("<f", float(grid.spacing)))))
                sigma = result[:, 1, 0].astype(np.float64)
                normal = result[:, 2, :3].astype(np.float64)
                fluid_slope = (normal * segment).sum(axis=1)
                start = crossing_level2(sigma, depth)
                hermite, _ = crossing_hermite(sigma, depth, fluid_slope, wall_slope, start)
                planes, _, _ = crossing_planes(sigma, depth, fluid_slope, wall_slope, start)
                host = {"hermite": hermite, "planes": planes, "normals": np.where(flagged, planes, hermite)}[formula]
                host = np.where(sigma > 0.0, host, 0.0)
                device_crossing = result[:, 1, 1].astype(np.float64)
                difference = np.abs(device_crossing - host)
                host_ratio = coefficient_of(host, sigma, depth, floor) - 1.0
                ratio_difference = np.abs(result[:, 0, 3].astype(np.float64) - host_ratio) / (1.0 + host_ratio)
                # the host's own central differences of the device's samples (the shader's n_i)
                own_sigma, own_gradient = device_with_gradient(kernel_samples(arguments.device), grid, fluid[near]
                                                               .astype(np.float32).astype(np.float64), dimension)
                index = np.repeat(np.arange(near.size), counts)
                cosine = np.clip((unit(own_gradient)[index] * normal).sum(axis=1), -1.0, 1.0)
                angle = float(np.degrees(np.arccos(cosine)).max())
                branch = int((difference > 1e-3).sum())
                entry[formula] = {"crossing_max": float(difference.max()),
                                  "crossing_p999": float(np.percentile(difference, 99.9)),
                                  "ratio_max": float(ratio_difference.max()),
                                  "ratio_p999": float(np.percentile(ratio_difference, 99.9)),
                                  "normal_angle_max_degrees": angle, "different_branch": branch}
                lines.append(f"| {label} | {first.size:,} | {formula}（{constant}） | {angle:.4f} | "
                             f"{difference.max():.2e} / {np.percentile(difference, 99.9):.2e} | "
                             f"{ratio_difference.max():.2e} / {np.percentile(ratio_difference, 99.9):.2e} | {branch:,} |")
            record[name] = entry
    finally:
        kernel.close()
        if _SAMPLER:
            _SAMPLER.pop().close()
    write_table("verify.md", lines + [
        "", "设备 = 求解器自己的着色器函数（`_test_wall_mesh_normal.comp` 包含 `wall_boundary.glsl` 的 `WALL_CROSSING_MESH_NORMAL` 段），"
            "float32；宿主 = 同一公式的 float64，输入用设备返回的 σ_i 和 n_i。s 的差是绝对差。“两边分支不同” = s 差超过 10⁻³ 的对"
            "（牛顿步退回与否、两个切平面哪个在前，在 float32 和 float64 里判得不同）。"])
    save("verify.json", record)
    return 0


_SAMPLER = []


def kernel_samples(device: int):
    """A second harness with round 6's shader (it samples sigma at a point), made once."""
    if not _SAMPLER:
        _SAMPLER.append(round6.MeshKernel(device))
    return _SAMPLER[0]


# ------------------------------------------------------------------------------------------------ 2.5 the A layer
ROUND6 = round6.ROUND
A2_RUNS = {5: 2, 10: 3, 20: 2}
A2_ROOTS = {5: ROUND / "couette_a2", 10: ROUND / "couette_a2", 20: ROUND / "remote" / "couette_a2"}
A2_WHERE = {5: "本机", 10: "本机", 20: "远端"}
A2_MODES = (("analytic", "解析"), ("normals", "新写法（C4 + 取法 (b)）"))
ROUND6_MODES = (("analytic", "第六轮：解析"), ("level2", "第六轮：二级（C0）"), ("all", "第六轮：全部对走三级（C1）"))


def mean_std(values, digits: int = 2) -> str:
    values = np.asarray(values, dtype=float)
    return (f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}" if values.size > 1
            else f"{values.mean():.{digits}f}")


def couette_table(arguments) -> int:
    """A2: Taylor-Couette R1/h = 5, 10, 20, CFL 0.075, the same particles; analytic and crossing normals, both run in
    this round (R1/h = 5, 10 on the local card 1, 20 on the remote, as round 6); round 6's rows next to them. The line
    (R1/h >= 10), normals against analytic: |torque difference| <= 0.01 pp, and v_theta indistinguishable (Welch
    p > 0.05) or <= 1.2 x."""
    from scipy import stats
    from experiment.wall_crossing import thesis_check
    lines = ["| R₁/h | 交点 | 次数 | v_θ 的 L2 误差 ×10⁻⁴（各次） | 平均 ± 标准差 | 力矩误差 %（各次） | 平均 | 粒子数守恒 | "
             "对本轮的解析：力矩差（pp） | v_θ 误差之比 | Welch p（v_θ） | 线 |", "|---|" + "---|" * 11]
    record, verdicts = {}, {}
    for ratio in (5, 10, 20):
        groups = {mode: [entry for entry in (thesis_check.couette_entry(A2_ROOTS[ratio], f"r{ratio}_{mode}_r{run}")
                                             for run in range(1, A2_RUNS[ratio] + 1)) if entry]
                  for mode, _ in A2_MODES}
        old = {mode: round6.couette_runs(ratio, mode) for mode, _ in ROUND6_MODES}
        reference = groups["analytic"]
        for source, modes, runs_of in (("new", A2_MODES, groups), ("old", ROUND6_MODES, old)):
            for mode, label in modes:
                runs = runs_of[mode]
                if not runs:
                    lines.append(f"| {ratio} | {label} | 0 | 没跑完 |" + " |" * 8)
                    continue
                velocity = np.array([1.0e4 * run["velocity"] for run in runs])
                torque = np.array([100.0 * run["torque"] for run in runs])
                entry = {"runs": len(runs), "velocity": velocity.tolist(), "torque": torque.tolist(),
                         "alive": all(run["alive_constant"] for run in runs)}
                cells = ["—", "—", "—", "—"]
                if not (source == "new" and mode == "analytic") and reference:
                    reference_velocity = np.array([1.0e4 * run["velocity"] for run in reference])
                    reference_torque = np.array([100.0 * run["torque"] for run in reference])
                    difference = float(torque.mean() - reference_torque.mean())
                    ratio_value = float(velocity.mean() / reference_velocity.mean())
                    p_value = (float(stats.ttest_ind(velocity, reference_velocity, equal_var=False).pvalue)
                               if len(velocity) > 1 and len(reference_velocity) > 1 else float("nan"))
                    passed = abs(difference) <= 0.01 and (p_value > 0.05 or ratio_value <= 1.2)
                    entry.update({"torque_difference": difference, "velocity_ratio": ratio_value, "welch_p": p_value,
                                  "passed": passed})
                    verdict = "—"
                    if source == "new":
                        verdict = ("过" if passed else "**没过**") if ratio >= 10 else "不设线"
                        if ratio >= 10:
                            verdicts[ratio] = passed
                    cells = [f"{difference:+.4f}", f"{ratio_value:.2f}", f"{p_value:.3f}", verdict]
                record[f"{ratio}_{source}_{mode}"] = entry
                where = A2_WHERE[ratio] if source == "new" else "第六轮的运行"
                lines.append(
                    f"| {ratio} | {label} | {len(runs)}（{where}） | " + "、".join(f"{value:.2f}" for value in velocity)
                    + f" | {mean_std(velocity)} | " + "、".join(f"{value:+.4f}" for value in torque)
                    + f" | {torque.mean():+.4f} | {'是' if entry['alive'] else '**否**'} | " + " | ".join(cells) + " |")
        # the analytic runs of both rounds together (the same case, the same modules): the scatter of the reference,
        # and the new crossing against it
        pooled = reference + old["analytic"]
        new_runs = groups["normals"]
        if len(pooled) > len(reference) and new_runs:
            pooled_velocity = np.array([1.0e4 * run["velocity"] for run in pooled])
            pooled_torque = np.array([100.0 * run["torque"] for run in pooled])
            velocity = np.array([1.0e4 * run["velocity"] for run in new_runs])
            torque = np.array([100.0 * run["torque"] for run in new_runs])
            difference = float(torque.mean() - pooled_torque.mean())
            torque_p = float(stats.ttest_ind(torque, pooled_torque, equal_var=False).pvalue)
            velocity_p = float(stats.ttest_ind(velocity, pooled_velocity, equal_var=False).pvalue)
            record[f"{ratio}_pooled"] = {
                "runs": len(pooled), "velocity": pooled_velocity.tolist(), "torque": pooled_torque.tolist(),
                "torque_difference": difference, "torque_welch_p": torque_p,
                "velocity_ratio": float(velocity.mean() / pooled_velocity.mean()), "velocity_welch_p": velocity_p,
                "torque_range": [float(pooled_torque.min()), float(pooled_torque.max())],
                "new_torque_inside_range": bool(pooled_torque.min() <= torque.mean() <= pooled_torque.max())}
            lines.append(
                f"| {ratio} | 解析，本轮和第六轮合起来（新写法对它比） | {len(pooled)} | " + "、".join(f"{value:.2f}" for value in pooled_velocity)
                + f" | {mean_std(pooled_velocity)} | " + "、".join(f"{value:+.4f}" for value in pooled_torque)
                + f" | {pooled_torque.mean():+.4f} ± {pooled_torque.std(ddof=1):.4f} | 是 | {difference:+.4f}（力矩的 Welch p = {torque_p:.3f}） | "
                f"{velocity.mean() / pooled_velocity.mean():.2f} | {velocity_p:.3f} | — |")
    write_table("couette.md", lines + [
        "", "2-D Taylor–Couette，R₂ = 2R₁，CFL 0.075，到 t = 40，平均窗口 35–40；同一组粒子（解析图元生成，`layered` + `structured`），"
            "纹理来自两个圆的折线（段长约 Δx）。误差对粒子自己所在的半径算。本轮的解析和新写法都是本轮重跑的（冻结的 ef45a7a8；"
            "R₁/h = 5、10 在本机 1 号卡，R₁/h = 20 在远端，与第六轮各自的机器相同）；第六轮的三行是当时的运行，对本轮的解析比。"
            "线（R₁/h ≥ 10，新写法对解析）：力矩误差之差 ≤ 0.01 pp，且 v_θ 分不出（Welch p > 0.05）或不超过解析的 1.2 倍。"])
    save("couette.json", {"rows": record, "verdicts": verdicts})
    return 0


A1_RUNS = (("analytic", "解析（本轮）", ROUND / "remote" / "cavity", "a1_analytic"),
           ("normals", "新写法（C4 + 取法 (b)）", ROUND / "remote" / "cavity", "a1_normals"),
           ("analytic6", "第六轮：解析", ROUND6 / "remote" / "cavity", "a1_analytic"),
           ("level3_6", "第六轮：三级", ROUND6 / "remote" / "cavity", "a1_level3"),
           ("all_6", "第六轮：全部对走三级", ROUND6 / "a1" / "cavity", "a1_all"))


def cavity_values(root, name, window):
    from experiment.wall_crossing import geometry_p2_round1 as round1
    saved = round1.CACHE
    # the analysis is cached by the run's name: round 6's runs (the same names) keep round 6's cache
    round1.CACHE = round6.CACHE if ROUND6 in pathlib.Path(root).parents else CACHE
    try:
        entry = round1.analyse(root, name, 250, window)
    finally:
        round1.CACHE = saved
    return None if entry is None or "missing" in entry else entry


def cavity_table(arguments) -> int:
    """A1: the turned 250^2 cavity (walls only, smooth lid), one run each; the four quantities over the windows
    80-100 and 90-110; the line: normals against analytic within 0.05 % in all four."""
    from experiment.wall_crossing import general_geometry_round4 as general4
    quantities, symbols = general4.QUANTITIES, general4.SYMBOLS
    lines = ["| 交点 | 窗口 | " + " | ".join(symbols[key] for key in quantities) + " | 对本轮的解析的差 %："
             + "、".join(symbols[key] for key in quantities) + " | 最大 \\|差\\| % | 线（≤ 0.05 %） |",
             "|---|---|" + "---|" * (len(quantities) + 3)]
    record, values = {}, {}
    for key, label, root, name in A1_RUNS:
        for window in ("80-100", "90-110"):
            entry = cavity_values(root, name, window)
            if entry is not None:
                values[(key, window)] = {quantity: float(entry["values"][quantity]) for quantity in quantities}
    for key, label, root, name in A1_RUNS:
        largest_all, seen = 0.0, False
        for window in ("80-100", "90-110"):
            mine, reference = values.get((key, window)), values.get(("analytic", window))
            if mine is None:
                lines.append(f"| {label} | {window} | 没跑完 |" + " |" * (len(quantities) + 2))
                continue
            cells = " | ".join(f"{mine[quantity]:+.6f}" for quantity in quantities)
            if key == "analytic" or reference is None:
                lines.append(f"| {label} | {window} | {cells} | — | — | — |")
                continue
            differences = {quantity: 100.0 * (abs(mine[quantity]) - abs(reference[quantity])) / abs(reference[quantity])
                           for quantity in quantities}
            largest = max(abs(value) for value in differences.values())
            largest_all, seen = max(largest_all, largest), True
            record[f"{key}_{window}"] = {"values": mine, "differences": differences, "largest": largest}
            verdict = ("过" if largest <= 0.05 else "**没过**") if key == "normals" else "—"
            lines.append(f"| {label} | {window} | {cells} | " + "、".join(f"{differences[quantity]:+.4f}" for quantity in quantities)
                         + f" | {largest:.4f} | {verdict} |")
        if seen:
            record[key] = {"largest": largest_all, "passed": largest_all <= 0.05}
    write_table("cavity.md", lines + [
        "", "旋转 30° 的方腔 250²，只转墙，光滑盖速，Re 1000；同一组粒子（`layered` + `structured` + `flush` + 松弛），`cavity_run.py` 到 t = 110，"
            "各 1 次，远端的 5090（两个同时）。四个量和两个窗口同第四–八轮；差 = (|量| − |本轮解析的量|) / |本轮解析的量|。"
            "第六轮的三行是当时的运行（解析那一行给出解析自己两次之间的差）。"])
    save("cavity.json", record)
    return 0


A3_MODES = (("analytic", "解析"), ("normals", "新写法（C4 + 取法 (b)）"),
            ("hermite", "只用三次 Hermite（C2，诊断，加跑）"), ("planes", "只用切平面（C3，诊断，加跑）"),
            ("normals_texel_half", "新写法，texel = Δx/2（加跑）"),
            ("normals_texel_quarter", "新写法，texel = Δx/4（加跑）"))


def cube_entry(directory: pathlib.Path) -> dict | None:
    rows = round6.series_rows(directory)
    if not rows or not (directory / "summary.json").exists():
        return None
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    moments = np.array([float(row["time"]) for row in rows])
    energy = np.array([float(row["kinetic_energy"]) for row in rows])
    return {"time": float(moments[-1]), "final": float(energy[-1]), "mean": float(energy[moments >= 8.0].mean()),
            "middle": float(np.interp(5.0, moments, energy)),
            "alive": sorted({int(row["alive"]) for row in rows}),
            "speed": max(float(row["speed_maximum"]) for row in rows),
            "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
            "fallbacks": max(int(row["gradient_fallbacks"]) for row in rows),
            "overflow": max(int(row["overflow"]) for row in rows), "rate": float(summary["steps_per_second"])}


def cube_table(arguments) -> int:
    """A3: the turned N = 50 cube cavity (walls only, uniform lid), box_run to t = 10, one run each; reported only (the
    lid's edges carry a velocity jump)."""
    lines = ["| 交点 | 到 t | 动能（末） | 对解析 % | 动能（t = 8–10 的平均） | 对解析 % | 粒子数 | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | "
             "步 / 秒 |", "|---|" + "---|" * 10]
    record = {}
    groups = [(mode, label, ROUND / "a3" / "box_run" / f"cube_{mode}") for mode, label in A3_MODES]
    groups += [(f"round6_{mode}", label, ROUND6 / "a3" / "box_run" / f"cube_{mode}")
               for mode, label in (("analytic", "第六轮：解析"), ("level2", "第六轮：二级（C0）"),
                                   ("level3", "第六轮：三级（带标记的对）"), ("all", "第六轮：全部对走三级（C1）"))]
    reference = None
    for mode, label, directory in groups:
        entry = cube_entry(directory)
        if entry is None:
            lines.append(f"| {label} | 没跑完 |" + " |" * 9)
            continue
        if mode == "analytic":
            reference = entry
        cells = ["—", "—"]
        if reference is not None and mode != "analytic":
            entry["final_difference"] = 100.0 * (entry["final"] / reference["final"] - 1.0)
            entry["mean_difference"] = 100.0 * (entry["mean"] / reference["mean"] - 1.0)
            cells = [f"{entry['final_difference']:+.3f}", f"{entry['mean_difference']:+.3f}"]
        record[mode] = entry
        lines.append(f"| {label} | {entry['time']:.2f} | {entry['final']:.4f} | {cells[0]} | {entry['mean']:.4f} | {cells[1]} | "
                     f"{'、'.join(f'{count:,}' for count in entry['alive'])} | {entry['speed']:.3f} | {entry['wall']:.3f} | "
                     f"{entry['fallbacks']} / {entry['overflow']} | {entry['rate']:.0f} |")
    write_table("cube.md", lines + [
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速；同一组粒子（`layered` + `poisson` + 按层松弛 + `flush` + 松弛），纹理来自同一个立方体的"
            " 12 个三角形；`box_run.py` 到 t = 10，各 1 次，本机的无显示 5090。“对解析”都对本轮重跑的解析。只报告：盖边有速度跳变，不设线。"])
    save("cube.json", record)
    return 0


ROTOR_SETS = (("a4", "A4：2-D 盒中转动的圆柱（R = 10 h，Re 50，到 t = 60，平均 55–60）", 2, 2),
              ("a5", "A5：3-D 立方体里转动的球（R = 6 h，Re 48，到 t = 10，平均 8–10）", 2, 1))


def rotor_window_change(key: str, mode: str, run: int) -> float:
    """The kinetic energy's change over the averaging window of a rotor run (its history.csv)."""
    import csv
    directory = ROUND / "rotor" / f"{key}_{mode}_r{run}"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "history.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    moments = np.array([float(row["time"]) for row in rows])
    energy = np.array([float(row["kinetic_energy"]) for row in rows])
    return float(energy[-1] / np.interp(summary["average_window"][0], moments, energy) - 1.0)


def rotor_table(arguments) -> int:
    """A4 and A5: the torque on the turning body (the fit of rotor_run) and the kinetic energy at the end, analytic
    against crossing normals. The line: the difference of the means within the scatter of the two analytic runs, or
    <= 0.1 %."""
    lines = ["| 算例 | 交点 | 次数 | 力矩（各次） | 末动能（窗口平均；各次） | 最后 10 个时间单位的动能变化 % | 粒子数守恒 | "
             "力矩：新写法 − 解析（相对 %；解析两次之差 %） | 动能：同 | 线 |", "|---|" + "---|" * 9]
    record = {}
    for key, label, analytic_runs, normal_runs in ROTOR_SETS:
        groups = {}
        modes = list(A2_MODES) + ([("normals_texel_half", "新写法，texel = Δx/2（加跑）")] if key == "a5" else [])
        for mode, count in (("analytic", analytic_runs), ("normals", normal_runs), ("normals_texel_half", 1)):
            groups[mode] = [json.loads(path.read_text(encoding="utf-8")) for path in
                            (ROUND / "rotor" / f"{key}_{mode}_r{run}" / "summary.json" for run in range(1, count + 1))
                            if path.exists()]
        reference = groups["analytic"]
        for mode, mode_label in modes:
            runs = groups[mode]
            if not runs and mode == "normals_texel_half":
                continue
            if not runs:
                lines.append(f"| {label} | {mode_label} | 0 | 没跑完 |" + " |" * 6)
                continue
            torque = np.array([run["torque"] for run in runs])
            energy = np.array([run["kinetic_energy_window_mean"] for run in runs])
            entry = {"torque": torque.tolist(), "energy": energy.tolist(), "runs": len(runs),
                     "alive": all(run["alive_constant"] for run in runs), "time": runs[0]["time"],
                     "fluid": runs[0]["fluid_particles"], "walls": runs[0]["walls"], "timestep": runs[0]["timestep"],
                     "torque_over_scale": [run["torque_over_scale"] for run in runs]}
            cells = ["—", "—", "—"]
            if mode != "analytic" and len(reference) >= 1:
                reference_torque = np.array([run["torque"] for run in reference])
                reference_energy = np.array([run["kinetic_energy_window_mean"] for run in reference])
                out = {}
                for name, mine, base in (("torque", torque, reference_torque), ("energy", energy, reference_energy)):
                    difference = 100.0 * (mine.mean() / base.mean() - 1.0)
                    scatter = 100.0 * (base.max() - base.min()) / abs(base.mean()) if base.size > 1 else float("nan")
                    out[name] = (difference, scatter, abs(difference) <= scatter or abs(difference) <= 0.1)
                entry.update({"torque_difference": out["torque"][0], "torque_scatter": out["torque"][1],
                              "energy_difference": out["energy"][0], "energy_scatter": out["energy"][1],
                              "passed": out["torque"][2] and out["energy"][2]})
                cells = [f"{out['torque'][0]:+.4f}（{out['torque'][1]:.4f}）", f"{out['energy'][0]:+.4f}（{out['energy'][1]:.4f}）",
                         ("过" if entry["passed"] else "**没过**") if mode == "normals"
                         else ("（加跑）" + ("在线内" if entry["passed"] else "在线外"))]
            record[f"{key}_{mode}"] = entry
            lines.append(f"| {label} | {mode_label} | {len(runs)} | " + "、".join(f"{value:.6f}" for value in torque) + " | "
                         + "、".join(f"{value:.6f}" for value in energy) + " | "
                         + "、".join(f"{100 * run['kinetic_energy_last10_change']:+.4f}" if run["time"] > 20.0
                                    else "（" + f"{100 * rotor_window_change(key, mode, index):+.3f}" + "，窗口内）"
                                    for index, run in enumerate(runs, 1))
                         + f" | {'是' if entry['alive'] else '**否**'} | " + " | ".join(cells) + " |")
    write_table("rotor.md", lines + [
        "", "`rotor_run.py`（生产用的链，从静止起）。力矩 = 对离转动物体表面 2h 以内的流体粒子做最小二乘拟合（2-D：v_θ = a r + b/r，T = 4πμb；"
            "3-D：v_φ = aρ + bρ/r³，T = 8πμb），取平均窗口里的法方程之和；不是壁面力的求和（求解器不存壁面力）。动能 = 平均窗口里的平均。"
            "线：新写法与解析的均值之差在解析两次运行的差以内，或 ≤ 0.1 %。A5：任务书的 N = 50 与 R/h ≈ 6 不能同时成立"
            "（50Δx = 12.5h，球的直径是 12h），取 Δx = 1/50、立方体边长 80Δx、R = 0.48（球面离各面 4h）。"])
    save("rotor.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ the cost
COST_SETS = (("cube", "3-D 立方体 N = 100（转 30°）", "cavity3d_n100_rot30_walls_layered_poisson"),
             ("couette", "3-D 圆柱加端板", "taylor_couette_3d_layered_poisson_per_layer"))
COST_MODES = (("analytic", "解析", ""), ("level2", "C0（二级）", "_sdf_level2"),
              ("normals", "新写法（C4 + 取法 (b)）", "_sdf_normals"))


def cost_table(arguments) -> int:
    """The cost: the steady step time of the three pair geometries on the same particles (dual_timing.py with one
    device and --no-anatomy: no time stamps, the wall clock of the steps after the warm-up; 3 rounds interleaved), and
    the near-wall pipelines' registers. The line: normals at most 5 % slower than analytic over the whole step."""
    registers_path = CACHE / "registers.json"
    register_counts = json.loads(registers_path.read_text(encoding="utf-8")) if registers_path.exists() else {}
    timing = ROUND / "remote" / "timing"
    lines = ["| 算例 | 交点 | 每步（µs）：三轮的中位数（最小–最大） | 步 / 秒（中位数） | 对解析 | 近壁管线的寄存器：融合遍 / 受力 | "
             "线（新写法比解析慢 ≤ 5 %） |", "|---|" + "---|" * 6]
    record = {}
    for key, label, base in COST_SETS:
        path = timing / key / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"labels": {}}
        reference = None
        for mode, mode_label, suffix in COST_MODES:
            counts = register_counts.get(base + suffix, {})
            registers_cell = (f"{counts.get('correction_density_all_split_near_wall', '?')} / "
                              f"{counts.get('force_all_split_near_wall', '?')}") if counts else "—"
            rate = (summary["labels"].get(mode) or {}).get("steady_fps")
            if not rate:
                lines.append(f"| {label} | {mode_label} | 没测 | | | {registers_cell} | |")
                continue
            step = (1.0e6 / rate["median"], 1.0e6 / rate["maximum"], 1.0e6 / rate["minimum"])
            if mode == "analytic":
                reference = step
            ratio = step[0] / reference[0] if reference else float("nan")
            record[f"{key}_{mode}"] = {"step": step, "rate": rate, "ratio": ratio}
            verdict = ("过" if ratio <= 1.05 else "**没过**") if mode == "normals" else ""
            lines.append(f"| {label} | {mode_label} | {step[0]:.1f}（{step[1]:.1f}–{step[2]:.1f}） | {rate['median']:.1f} | "
                         + ("—" if mode == "analytic" else f"{100 * (ratio - 1):+.1f} %")
                         + f" | {registers_cell} | {verdict} |")
        record[f"{key}_settings"] = {name: summary.get(name) for name in ("max_steps", "warmup", "rounds")}
    write_table("cost.md", lines + [
        "", "`dual_timing.py --device-map 0 --no-anatomy`（一张卡；不带任何时间戳：热身之后那些步的墙上时间），三轮交错，各轮重新加载；"
            "立方体 3000 步（前 1000 步不计），圆柱 6000 步（前 2000 步不计）。在远端的 RTX 5090 上测（驱动 610.88；本轮远端的其他运行"
            "结束之后，这张卡上没有别的运行；冻结的 32ff1723，模块与 ef45a7a8 逐字节相同）。同一组粒子（解析图元生成），只换交点的算法。"
            "第六轮的代价表是按步打点量的（`kernel_timing.py`），与这张表的绝对值不能直接比。"])
    save("cost.json", record)
    return 0


REGISTER_CASES = (
    ("2-D 方腔 250² 转 30°：解析", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"),
    ("2-D 方腔 250² 转 30°：C0（二级）", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level2"),
    ("2-D 方腔 250² 转 30°：新写法", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_normals"),
    ("2-D Taylor–Couette R₁/h = 10：解析", "taylor_couette_2d_r10_layered_structured_cfl0p075"),
    ("2-D Taylor–Couette R₁/h = 10：新写法", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_normals"),
    ("3-D 立方体 N = 100 转 30°：解析", "cavity3d_n100_rot30_walls_layered_poisson"),
    ("3-D 立方体 N = 100 转 30°：C0（二级）", "cavity3d_n100_rot30_walls_layered_poisson_sdf_level2"),
    ("3-D 立方体 N = 100 转 30°：第六轮的三级", "cavity3d_n100_rot30_walls_layered_poisson_sdf_level3"),
    ("3-D 立方体 N = 100 转 30°：新写法", "cavity3d_n100_rot30_walls_layered_poisson_sdf_normals"),
    ("3-D 圆柱加端板：解析", "taylor_couette_3d_layered_poisson_per_layer"),
    ("3-D 圆柱加端板：C0（二级）", "taylor_couette_3d_layered_poisson_per_layer_sdf_level2"),
    ("3-D 圆柱加端板：第六轮的三级", "taylor_couette_3d_layered_poisson_per_layer_sdf_level3"),
    ("3-D 圆柱加端板：新写法", "taylor_couette_3d_layered_poisson_per_layer_sdf_normals"),
)


def registers(arguments) -> int:
    """The register count of the near-wall pipelines (pipeline_statistics.py, nothing dispatched)."""
    import os
    import subprocess
    from experiment.wall_crossing.wall_store_check import theoretical_occupancy
    out = ROUND / "registers"
    out.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
                   "V7_WALL_CROSSING_SPLIT_DISPATCH": "1", "V7_FLUID_RELAX_DEVICE": str(arguments.device)}
    wanted = (("correction_density_all_split_near_wall", "融合遍 近壁"), ("force_all_split_near_wall", "受力 近壁"),
              ("correction_density_all_split_interior", "融合遍 内部"), ("force_all_split_interior", "受力 内部"))
    lines = ["| 算例 | " + " | ".join(f"{label}：寄存器 / 理论占用率" for _, label in wanted) + " |",
             "|---|" + "---|" * len(wanted)]
    summary = {}
    for label, case in REGISTER_CASES:
        path = out / f"{case}.json"
        if not path.exists() or arguments.force:
            result = subprocess.run([sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" /
                                                         "pipeline_statistics.py"), "--case",
                                     f"cases/general_geometry/{case}/case.yaml", "--device", str(arguments.device),
                                     "--filter", "correction_density,force", "--out", str(path)],
                                    env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    cwd=str(REPOSITORY_ROOT))
            if result.returncode != 0:
                raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
        report = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        summary[case] = {}
        for pipeline, _ in wanted:
            entry = report["pipelines"].get(pipeline)
            if not entry:
                cells.append("—")
                continue
            count = int(entry[0]["statistics"]["Register Count"])
            summary[case][pipeline] = count
            cells.append(f"{count} / {100 * theoretical_occupancy(count):.1f} %")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
    write_table("registers.md", lines + [
        "", "`pipeline_statistics.py`（VK_KHR_pipeline_executable_properties，不派发），`V7_WALL_CROSSING_SPLIT_DISPATCH=1` 下的近壁 / 内部管线；"
            "占用率按 `wall_store_check.theoretical_occupancy`。"])
    save("registers.json", summary)
    return 0


# ------------------------------------------------------------------------------------------------ 3 the wall volume
VOLUME = ROUND / "volume"
VOLUME_LABELS = (("uniform", "统一体积（现在的默认）"), ("local", "局部体积"), ("local_s8", "局部体积，Δx/8 的采样（加跑）"))


def hydrostatic_runs(names: list, root: pathlib.Path = None) -> list:
    from experiment.wall_crossing import general_geometry_round7 as general7
    out = []
    for name in names:
        path = (root or VOLUME / "hydrostatic") / name / "summary.json"
        entry = general7.hydrostatic_summary(path)
        if entry is None:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        entry["alive"], entry["particles"], entry["name"] = summary.get("alive_at_last_sample"), summary.get("particles"), name
        out.append(entry)
    return out


def volume_table(arguments) -> int:
    """Section 3: the local wall volume (wall_volume local with wall_shift_volume wall) against the uniform one.
    3.1 (2-D, rule 7's walls): the circle in a box at rest (rms and max <= 1.1 x), the turned cavity with the smooth
    lid (the difference to the axis-aligned cavity <= the uniform one's + 0.02 pp); 3.2 (3-D, rule 6's walls): the
    turned cube (|kinetic energy difference to the axis-aligned cube| not larger), the hexagonal prism at rest
    (<= 1.1 x), the cylinders with end plates (no particle lost); a mesh's layers: the hexagon from a polyline."""
    from experiment.wall_crossing import general_geometry_round4 as general4
    from experiment.wall_crossing import general_geometry_round7 as general7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    from experiment.wall_crossing import geometry_p2_round4 as round4
    record, verdicts = {}, {}
    # --- the hydrostatic cases
    lines = ["| 算例 | 壁面粒子体积 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 均值 | \\|v\\| rms（各次） | 均值 | 压力误差 rms / ρgH | "
             "粒子数（末 / 初） | 对统一体积：最大、rms | 线 |", "|---|" + "---|" * 10]

    def rest_rows(key, label, groups, line_text, limit):
        reference = None
        for mode, mode_label, names, root in groups:
            runs = [run for run in hydrostatic_runs(names, root)]
            done = [run for run in runs if not run["failed"]]
            if not done:
                failures = "、".join(f"{float(run.get('time') or 0.0):.2f}" for run in runs)
                lines.append(f"| {label} | {mode_label} | {len(runs)} | "
                             + ("没跑" if not runs else f"都失败（丢粒子，停在 t = {failures}）") + " |" + " |" * 6
                             + (" **没过** |" if runs and limit is not None else " |"))
                if runs and limit is not None and mode == "local":
                    verdicts[key] = False
                continue
            maximum, rms = float(np.mean([run["max"] for run in done])), float(np.mean([run["rms"] for run in done]))
            entry = {"max": maximum, "rms": rms, "runs": done, "failed": len(runs) - len(done)}
            cells = ["—", "—"]
            if mode == "uniform":
                reference = entry
            elif reference is not None:
                ratios = (maximum / reference["max"], rms / reference["rms"])
                entry.update({"max_ratio": ratios[0], "rms_ratio": ratios[1]})
                kept = all(run.get("alive") == run.get("particles") for run in done)
                verdict = "—"
                if limit is not None and mode in ("local", "local_s4", "local_s8"):
                    passed = max(ratios) <= limit and kept and not entry["failed"]
                    entry["passed"] = passed
                    verdict = "过" if passed else "**没过**"
                    if mode == "local":
                        verdicts[key] = passed
                cells = [f"{ratios[0]:.2f} 倍、{ratios[1]:.2f} 倍", verdict]
            record[f"{key}_{mode}"] = entry
            lines.append(
                f"| {label} | {mode_label} | {len(done)}" + (f"（另 {entry['failed']} 次失败）" if entry["failed"] else "")
                + " | " + "、".join(f"{run['max']:.2e}" for run in done) + f" | {maximum:.2e} | "
                + "、".join(f"{run['rms']:.2e}" for run in done) + f" | {rms:.2e} | "
                + "、".join(f"{100 * run['pressure']:.3f} %" for run in done) + " | "
                + "、".join("?" if run.get("alive") is None else f"{run['alive']:,} / {run['particles']:,}" for run in done)
                + " | " + " | ".join(cells) + " |")
        if line_text:
            lines.append(f"| {label} | 线 | | | | | | | | {line_text} | |")

    rest_rows("box_cylinder", "3.1 盒中圆柱，静水（2-D，规则 7 的壁面）",
              [("uniform", "统一体积（现在的默认）", [f"box_cylinder_uniform_r{run}" for run in (1, 2)], None),
               ("local", "局部体积", [f"box_cylinder_local_r{run}" for run in (1, 2)], None)],
              "最大、rms 都 ≤ 1.1 倍", 1.1)
    rest_rows("prism", "3.2 正六棱柱，静水（3-D，规则 6 的壁面）",
              [("uniform", "统一体积（现在的默认）", [f"prism_uniform_r{run}" for run in (1, 2)], None),
               ("local", "局部体积（候选点，Δx/2）", [f"prism_local_r{run}" for run in (1, 2)], None),
               ("local_s4", "局部体积，Δx/4 的采样（加跑）", ["prism_local_s4_r1"], None),
               ("local_s8", "局部体积，Δx/8 的采样（加跑）", [f"prism_local_s8_r{run}" for run in (1, 2)], None)],
              "最大、rms 都 ≤ 1.1 倍", 1.1)
    rest_rows("hexagon_mesh", "网格的层：正六边形（折线），静水，交点用新写法",
              [("uniform", "统一体积", [f"hexagon_mesh_normals_uniform_r{run}" for run in (1, 2)], None),
               ("local", "局部体积", [f"hexagon_mesh_normals_local_r{run}" for run in (1, 2)], None)], "", None)
    # the hexagon against rule 7's analytic walls (round 6's B2 line, 1.2 x) and round 6's mesh run
    reference_runs = [run for run in hydrostatic_runs([path.name for path in round6.HEXAGON_REFERENCE],
                                                      round6.HEXAGON_REFERENCE[0].parent) if not run["failed"]]
    old_mesh = [run for run in hydrostatic_runs([f"hexagon_mesh_r{run}" for run in (1, 2)], ROUND6 / "b2" / "hydrostatic")
                if not run["failed"]]
    if reference_runs:
        base = {"max": float(np.median([run["max"] for run in reference_runs])),
                "rms": float(np.median([run["rms"] for run in reference_runs]))}
        cells = []
        for label, runs in (("第六轮的折线（交点 samples，统一体积）", old_mesh),
                            ("本轮折线，新写法，统一体积", record.get("hexagon_mesh_uniform", {}).get("runs", [])),
                            ("本轮折线，新写法，局部体积", record.get("hexagon_mesh_local", {}).get("runs", []))):
            if runs:
                ratios = (float(np.median([run["max"] for run in runs])) / base["max"],
                          float(np.median([run["rms"] for run in runs])) / base["rms"])
                record[f"hexagon_against_rule7_{label}"] = ratios
                cells.append(f"{label}：最大 {ratios[0]:.2f} 倍、rms {ratios[1]:.2f} 倍")
        lines.append("| 正六边形对规则 7 的解析壁面（第四轮 `structured` 的 3 次的中位数；第六轮 B2 的线 ≤ 1.2 倍） | | | | | | | | | "
                     + "；".join(cells) + " | |")
    write_table("volume_rest.md", lines + [
        "", "`hydrostatic.py` 到 t = 10；|v| 取最后五分之一时间段，√(gH) 用区域在重力方向的高度。局部体积 = `lattice_fill.wall_volume local` 加 "
            "`numerics.wall_crossing.wall_shift_volume wall`（两个开关一起）。3-D 的面积：每个采样点归给同层最近的壁面粒子；"
            "“候选点” = 撒种时的 Δx/2 候选点（任务书的做法，每个壁面粒子约 8 个点，平面上面积的散布 23 %），"
            "“Δx/8” = 层的薄壳里 Δx/8 的抖动点阵（约 512 个点，散布 4 %）。本机 1 号卡，冻结的 32ff1723。"])
    # --- 3.1 the turned cavity against the axis-aligned one
    quantities, symbols = general4.QUANTITIES, general4.SYMBOLS
    axis_group = general7.smooth_groups()["axis_250"]
    cavity_lines = ["| 壁面粒子体积 | 运行 | 窗口 | 与轴对齐之差 %：" + "、".join(symbols[key] for key in quantities) + " | 最大 \\|差\\| % |",
                    "|---|---|---|---|---|"]
    largest = {"uniform": [], "local": []}
    for mode, label, runs in (("uniform", "统一体积（现在的默认）", [(ROUND / "remote" / "cavity", "a1_analytic"),
                                                                (ROUND6 / "remote" / "cavity", "a1_analytic")]),
                              ("local", "局部体积", [(ROUND / "remote" / "cavity", f"a1_local_r{run}") for run in (1, 2)])):
        for root, name in runs:
            run_largest = 0.0
            for window in ("80-100", "90-110"):
                axis = [entry for entry in (round4.analyse(axis_root, run, 250, window) for axis_root, run in axis_group[3]) if entry]
                mine = cavity_values(root, name, window)
                if not axis or mine is None:
                    cavity_lines.append(f"| {label} | `{name}` | {window} | 没跑完 | |")
                    continue
                differences = {key: 100.0 * (abs(mine["values"][key]) - np.mean([abs(entry["values"][key]) for entry in axis]))
                               / np.mean([abs(entry["values"][key]) for entry in axis]) for key in quantities}
                window_largest = max(abs(value) for value in differences.values())
                run_largest = max(run_largest, window_largest)
                where = "第六轮" if "round6" in str(root) else "本轮"
                cavity_lines.append(f"| {label} | `{name}`（{where}） | {window} | "
                                    + "、".join(f"{value:+.3f}" for value in differences.values())
                                    + f" | {window_largest:.3f} |")
                record[f"cavity_{mode}_{where}_{name}_{window}"] = differences
            if run_largest:
                largest[mode].append(run_largest)
    if largest["uniform"] and largest["local"]:
        uniform_value, local_value = float(np.mean(largest["uniform"])), float(np.mean(largest["local"]))
        passed = local_value <= uniform_value + 0.02
        verdicts["cavity"] = passed
        record["cavity"] = {"uniform": largest["uniform"], "local": largest["local"], "passed": passed}
        cavity_lines.append(f"| 线：局部体积的最大 \\|差\\|（各次的平均）≤ 统一体积的 + 0.02 pp | | | 统一 {uniform_value:.3f}"
                            f"（{'、'.join(f'{value:.3f}' for value in largest['uniform'])}），局部 {local_value:.3f}"
                            f"（{'、'.join(f'{value:.3f}' for value in largest['local'])}） | " + ("过" if passed else "**没过**") + " |")
    write_table("volume_cavity.md", cavity_lines + [
        "", "旋转 30° 的方腔 250²，只转墙，光滑盖速，强制 `wall_layout: layered`（规则 7 的 `structured`）；`cavity_run.py` 到 t = 110，远端的 5090。"
            "差 = (|本组| − |轴对齐|) / |轴对齐|，窗口 80–100、90–110，轴对齐 = 第四轮的两次。统一体积的两次 = 本轮 A1 的解析和第六轮 A1 的解析。"])
    # --- 3.2 the cube and the cylinders with end plates
    axis_rows = general7.series(round4.ROUND7_LOGS / "smoke" / "box_run" / "cube50_axis")
    cube_lines = ["| 壁面粒子体积 | 运行 | 到 t | 动能与轴对齐之差：t = 5 | t = 10 | 粒子数 | 离墙最小距离 / Δx | 线（\\|差\\| 不变大） |",
                  "|---|---|---|---|---|---|---|---|"]
    cube_reference = None
    for mode, label, directory in (("uniform", "统一体积（现在的默认；本轮 A3 的解析）", ROUND / "a3" / "box_run" / "cube_analytic"),
                                   ("uniform6", "统一体积（第六轮 A3 的解析）", ROUND6 / "a3" / "box_run" / "cube_analytic"),
                                   ("local", "局部体积（候选点，Δx/2）", VOLUME / "box_run" / "cube_local"),
                                   ("local_s8", "局部体积，Δx/8 的采样（加跑）", VOLUME / "box_run" / "cube_local_s8")):
        rows = general7.series(directory)
        if not rows or not axis_rows or float(rows[-1]["time"]) < 9.99:
            stopped = (directory / "watch_stop.json")
            reason = ""
            if stopped.exists():
                summary = json.loads(stopped.read_text(encoding="utf-8"))
                reason = str(summary.get("reason") or "")
            cube_lines.append(f"| {label} | `{directory.name}` | 没跑到 t = 10"
                              + (f"（{reason}）" if reason else "") + " | | | | | " + ("**没过**" if mode == "local" else "") + " |")
            if mode == "local":
                verdicts["cube"] = False
            continue
        differences = {moment: 100.0 * (general7.at_time(rows, "kinetic_energy", moment)
                                        / general7.at_time(axis_rows, "kinetic_energy", moment) - 1.0) for moment in (5.0, 10.0)}
        alive = sorted({int(row["alive"]) for row in rows})
        entry = {"differences": differences, "alive": alive,
                 "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows)}
        verdict = "—"
        if mode == "uniform":
            cube_reference = entry
        elif mode in ("local", "local_s8") and cube_reference is not None:
            passed = abs(differences[10.0]) <= abs(cube_reference["differences"][10.0]) and len(alive) == 1
            entry["passed"] = passed
            verdict = "过" if passed else "**没过**"
            if mode == "local":
                verdicts["cube"] = passed
        record[f"cube_{mode}"] = entry
        cube_lines.append(f"| {label} | `{directory.name}` | {float(rows[-1]['time']):.2f} | {differences[5.0]:+.3f} % | "
                          f"{differences[10.0]:+.3f} % | {'、'.join(f'{count:,}' for count in alive)} | {entry['wall']:.3f} | {verdict} |")
    couette_lines = ["| 壁面粒子体积 | 次 | 到 t | 粒子数（全程出现过的值） | 动能（末） | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | 线（粒子不丢） |",
                     "|---|" + "---|" * 8]
    for mode, label, paths in (("uniform", "统一体积（第四轮的两次）", round6.COUETTE_3D_REFERENCE),
                               ("local", "局部体积（候选点，Δx/2）", [VOLUME / "box_run" / f"couette3d_local_r{run}" for run in (1, 2)]),
                               ("local_s8", "局部体积，Δx/8 的采样（加跑）",
                                [VOLUME / "box_run" / f"couette3d_local_s8_r{run}" for run in (1, 2)])):
        kept_all = True
        for index, path in enumerate(paths, 1):
            entry = round1.smoke_entry(path)
            if entry is None:
                couette_lines.append(f"| {label} | {index} | 没跑完 |" + " |" * 6)
                kept_all = False
                continue
            kept = entry["kept"] and entry["time"] >= 9.99
            kept_all = kept_all and kept
            record[f"couette3d_{mode}_{index}"] = entry
            couette_lines.append(f"| {label} | {index} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in entry['alive'])} | "
                                 f"{entry['ke']:.4f} | {entry['speed']:.3f} | {entry['wall']:.3f} | {entry['fallbacks']} / {entry['overflow']} | "
                                 + ("—" if mode == "uniform" else ("过" if kept else "**没过**")) + " |")
        if mode == "local":
            verdicts["couette_3d"] = kept_all
    write_table("volume_3d.md", cube_lines + [
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速，`box_run.py` 到 t = 10；轴对齐 = 第七轮（第一期）的 `cube50_axis`；"
            "第四轮的 −0.37 % 是当时的一次运行。", ""] + couette_lines + ["", "3-D 圆柱加端板（内筒转动），`box_run.py` 到 t = 10。"])
    decision = {"two_dimensional": {"box_cylinder": verdicts.get("box_cylinder"), "cavity": verdicts.get("cavity"),
                                    "default_local": bool(verdicts.get("box_cylinder") and verdicts.get("cavity"))},
                "three_dimensional": {"cube": verdicts.get("cube"), "prism": verdicts.get("prism"),
                                      "couette_3d": verdicts.get("couette_3d"),
                                      "default_local": bool(verdicts.get("cube") and verdicts.get("prism")
                                                            and verdicts.get("couette_3d"))}}
    print(json.dumps(decision, indent=1, ensure_ascii=False), flush=True)
    save("volume.json", {"rows": record, "verdicts": verdicts, "decision": decision})
    return 0


# ------------------------------------------------------------------------------------------------ 5 the regression
def regression_table(arguments) -> int:
    """Section 5 item 1 from logs/geometry_p2/round7/regression."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND7_NO_STATE, PHASE2_ROUND7_STATES
    out = ROUND / "regression"
    old = ROUND6 / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对起点（7d34c7b 的工作树） | 相同 {spirv['identical']}（simple / adami 的 "
                     f"{spirv['identical_non_crossing']} 个在内），改 {spirv['changed']}、少 {spirv['gone']}、新 {spirv['new']}"
                     "（12 个 `_mesh_normal`） | " + ("过" if same else "**没过**") + " |")
    else:
        lines.append("| 1 | SPIR-V 对起点 | 没做 | 没判 |")
        ok = False

    def compare(first_path, second_path, only_common=False):
        first, second = np.load(first_path), np.load(second_path)
        keys = [key for key in first.files if key in second.files] if only_common else list(first.files)
        different = [key for key in keys if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        return len({key.split("|")[0] for key in keys}), len(keys), different
    final = "本轮最终的代码（32ff1723）"
    for label, first, second, common in (
            ("以前各轮的点阵填充算例 185 个：第六轮最终的代码（4652661，到 7d34c7b 没有改 `experiment/v7`）对" + final,
             old / "dumps_final.npz", out / "dumps_final.npz", False),
            ("第五轮的 12 个新算例，同上", old / "dumps_round5_final.npz", out / "dumps_round5_final.npz", False),
            ("第六轮 30416e5 的 2 个算例（CFL 0.0375），同上", old / "dumps_first_final.npz", out / "dumps_first_final.npz", False),
            ("第六轮的 42 个新算例（网格、纹理、壁面体积实验；其中 31 个本轮写上了 `crossing: samples`，1 个写上了 "
             "`wall_shift_volume: fluid`），同上", old / "dumps_round6_final.npz", out / "dumps_round6_final.npz", False),
            ("本轮 A 层的 12 个算例：跑运行的 ef45a7a8 对" + final, out / "dumps_round7_run.npz",
             out / "dumps_round7_final.npz", True),
            ("本轮转动的球的 2 个算例：跑运行的 39a82bc3 对" + final, out / "dumps_round7_run_sphere.npz",
             out / "dumps_round7_final.npz", True)):
        if not (first.exists() and second.exists()):
            lines.append(f"| 2 | {label} | 没做 | 没判 |")
            ok = False
            continue
        cases, arrays, different = compare(first, second, common)
        passed = not different and cases > 0
        ok &= passed
        lines.append(f"| 2 | {label} | {cases} 个算例、{arrays:,} 个数组，逐字节相同 {arrays - len(different):,}，不同 {len(different)}"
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
    else:
        lines.append("| 3 | 旧写法盒子的冻结状态 | 没做 | 没判 |")
        ok = False
    results = []
    for label, case in PHASE2_ROUND7_STATES:
        path = out / f"coverage_{label}.out"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        rows = [line for line in text.splitlines() if line.startswith("| |")]
        passed = (len(rows) == 3 and all(" 0, 0, 0 |" in row for row in rows[:2])
                  and all(row.rstrip().endswith("逐位相同 |") for row in rows))
        results.append((label, case, passed, len(rows) == 3))
    done = [entry for entry in results if entry[3]]
    covered = all(passed for _, _, passed, _ in results)
    ok &= covered
    lines.append(f"| 4 | 本轮新算例的覆盖检查 {len(results)} 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | "
                 f"做完 {len(done)} 个，其中 {sum(passed for _, _, passed, _ in done)} 个过"
                 + ("" if len(done) == len(results) else "；没做完：" + "、".join(f"`{case}`" for _, case, _, finished in results if not finished))
                 + ("" if all(passed for _, _, passed, _ in done) else "；**没过**：" + "、".join(f"`{case}`" for _, case, passed, finished in results if finished and not passed))
                 + f"；另有 {len(PHASE2_ROUND7_NO_STATE)} 个算例没有状态可查（3-D 用候选点算局部体积的立方体、六棱柱和圆柱加端板，起步就丢粒子） | "
                 + ("过" if covered else ("**没过**" if any(not passed for _, _, passed, _ in done) else "没做完")) + " |")
    write_table("regression.md", lines)
    save("regression.json", {"ok": bool(ok), "coverage": [(case, passed, finished) for _, case, passed, finished in results]})
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("couette", "cavity", "cube", "rotor", "cost", "volume", "regression"):
        commands.add_parser(name)
    sub = commands.add_parser("registers")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--force", action="store_true")
    commands.add_parser("compare-tables")
    sub = commands.add_parser("verify")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=20_000)
    sub = commands.add_parser("compare")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=30_000, help="at most this many near-wall fluid particles per case")
    sub.add_argument("--only", nargs="*", default=[])
    sub.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "compare-tables":
        compare_tables(json.loads((CACHE / "compare.json").read_text(encoding="utf-8")))
        return 0
    return {"compare": compare, "verify": verify, "couette": couette_table, "cavity": cavity_table,
            "cube": cube_table, "rotor": rotor_table, "cost": cost_table, "volume": volume_table,
            "regression": regression_table,
            "registers": registers}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
