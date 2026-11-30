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


def statistics_of(error: np.ndarray, mask: np.ndarray) -> dict | None:
    if not mask.any():
        return None
    value = error[mask]
    return {"median": float(np.median(value)), "p95": float(np.percentile(value, 95)),
            "p99": float(np.percentile(value, 99)), "share": float((value > 0.1).sum() / mask.size)}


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
            error = np.abs(coefficient - exact_coefficient) / exact_coefficient
            entry["statistics"][f"{candidate}|{key}"] = {
                "all": statistics_of(error, np.ones(error.shape[0], dtype=bool)),
                **{group: statistics_of(error, mask) for group, mask in groups.items()}}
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("verify")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=20_000)
    sub = commands.add_parser("compare")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=30_000, help="at most this many near-wall fluid particles per case")
    sub.add_argument("--only", nargs="*", default=[])
    sub.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    return {"compare": compare, "verify": verify}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
