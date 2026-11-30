"""
geometry_p2_round8.py - general geometry phase 2, round 8 (claude/general_geometry_phase2_report.md 第八轮): triangle
meshes, round 3: the unified crossing (every wall carries one or two planes and a curvature bound, every pair runs
one branch-free piece of code; experiment/v7/utils/wall_planes_v7.py). Tables in claude/general_geometry_phase2/round8/.

    python -m experiment.wall_crossing.geometry_p2_round8 compare [--device 1]     section 3: the host comparison

compare: round 7's pairs (the same cases, the same random choice); per pair the unified crossing with the exact
sigma_i and with the texture's (the device's linear filter, with and without the second-order correction), next to
round 7's combination with the texture's inputs; the coefficient 1 + d / max(phi, floor) against 1 / s of the exact
crossing. The device only samples the texture; every formula runs on the host in float64, with the planes as the record
packs them.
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

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round8"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round8"
TABLES = FIGURES / "tables"
GROUPS = round7.GROUPS
KEYS = (("combination", "第七轮的组合，纹理"), ("unified_exact", "统一写法，σ_i 取精确值"),
        ("unified_texture", "统一写法，σ_i 取纹理"))


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 3 the comparison
def texture_sigma(kernel, grid, positions: np.ndarray, dimension: int) -> tuple:
    """(sigma_lin, sigma corrected) at the positions: the device's linear filter, and the second-order correction
    sigma_lin - 1/2 sum_k u_k (1 - u_k) D_k with D_k the second difference one texel either way and u_k the place of
    the point in its cell."""
    axes = 2 if dimension == 2 else 3
    texel = float(grid.spacing)
    linear = kernel.sample(grid, positions, dimension)
    correction = np.zeros(positions.shape[0])
    for axis in range(axes):
        step = np.zeros(3)
        step[axis] = texel
        second = (kernel.sample(grid, positions + step, dimension) - 2.0 * linear
                  + kernel.sample(grid, positions - step, dimension))
        place = (positions[:, axis] - float(grid.origin[axis])) / texel
        place = place - np.floor(place)
        correction += place * (1.0 - place) * second
    return linear, linear - 0.5 * correction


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
    identity = source.plane_ids[second].astype(np.uint32)
    depth = ((identity & 15).astype(np.float64) + 0.5) * spacing
    exact = round6.exact_crossing(geometry, pair_fluid, wall_positions)
    cap = 1.0 + support / floor
    exact_coefficient = np.minimum(1.0 / np.maximum(exact, 1.0e-12), cap)
    everything = np.concatenate([walls, fluid])
    scale = length_scale(geometry, everything.min(axis=0), everything.max(axis=0))
    reach = 2.0 * support
    surface = geometry.mesh.surface()
    angle = geometry.mesh.feature_angle_degrees
    wall_feature = (surface.feature_distance(walls, angle) < support)[second]
    fluid_feature = (surface.feature_distance(fluid[near], angle) < support)[first_local]
    flagged = (identity & 16) != 0
    groups = dict(zip(GROUPS, (flagged, ~flagged, ~flagged & fluid_feature, ~flagged & ~fluid_feature)))
    groups["壁面粒子离特征棱不到 h"] = wall_feature

    # ---- the walls' planes, packed as the record packs them and decoded as the shader decodes them
    plane_started = time.perf_counter()
    raw = planes_module.wall_planes(surface, source.positions.astype(np.float64), support, angle)
    plane_seconds = time.perf_counter() - plane_started
    words, bits = planes_module.pack_planes(raw, support)
    decoded = planes_module.unpack_planes(words, bits, support)
    cosine = np.clip((decoded["normal_1"] * raw["normal_1"]).sum(axis=1), -1.0, 1.0)
    cosine_2 = np.clip((decoded["normal_2"] * raw["normal_2"]).sum(axis=1), -1.0, 1.0)
    packing = {"normal_radians": float(max(np.arccos(cosine).max(), np.arccos(cosine_2).max())),
               "offset_over_spacing": float(max(np.abs(decoded["offset_1"] - raw["offset_1"]).max(),
                                                np.abs(decoded["offset_2"] - raw["offset_2"]).max()) / spacing),
               "curvature_support": float(np.abs(decoded["curvature"] - raw["curvature"]).max() * support),
               "curvature_support_maximum": float(raw["curvature"].max() * support)}
    # the mirror displacement rebuilt from the decoded planes against (1) the mesh's own nearest point with the
    # stored fallback flags and (2) what the source stores now (these cases' walls come from the analytic primitives)
    fallback = np.asarray(source.fallback, dtype=bool)
    rebuilt = planes_module.mirror_from_planes(decoded, fallback)
    own = np.where(fallback[:, None], 1.0, 2.0) * (source.positions.astype(np.float64) - raw["nearest"])
    stored = source.mirror.astype(np.float64)
    several = raw["several"]
    mirror = {"own_maximum": float(np.linalg.norm(rebuilt - own, axis=1)[~several].max() / spacing),
              "own_maximum_several": (float(np.linalg.norm(rebuilt - own, axis=1)[several].max() / spacing)
                                      if several.any() else 0.0),
              "stored_maximum": float(np.linalg.norm(rebuilt - stored, axis=1)[~several].max() / spacing),
              "stored_p99": float(np.percentile(np.linalg.norm(rebuilt - stored, axis=1)[~several], 99) / spacing),
              "stored_maximum_several": (float(np.linalg.norm(rebuilt - stored, axis=1)[several].max() / spacing)
                                         if several.any() else 0.0)}
    pair_planes = {key: value[second] for key, value in decoded.items()}
    pair_several = several[second]
    groups["h 以内有三个或更多面"] = pair_several

    # ---- sigma_i: exact, the texture's linear filter, the texture with the second-order correction
    exact_sigma, exact_gradient = round7.analytic_sigma_gradient(geometry, fluid_positions, reach, scale)
    linear, corrected = texture_sigma(kernel, source.sdf, fluid_positions, dimension)
    mesh_sigma = surface.signed_distance(fluid_positions)
    away = surface.feature_distance(fluid[near], angle) >= support

    def sigma_error(values: np.ndarray, reference: np.ndarray, rows: np.ndarray) -> dict:
        difference = (values - reference)[rows] / spacing
        return {"mean": float(difference.mean()), "rms": float(np.sqrt((difference ** 2).mean())),
                "p95": float(np.percentile(np.abs(difference), 95))}
    sigma_statistics = {"particles": int(near.size), "away": int(away.sum()),
                        "linear_against_exact": sigma_error(linear, exact_sigma, away),
                        "corrected_against_exact": sigma_error(corrected, exact_sigma, away),
                        "linear_against_mesh": sigma_error(linear, mesh_sigma, away),
                        "corrected_against_mesh": sigma_error(corrected, mesh_sigma, away),
                        "mesh_against_exact": sigma_error(mesh_sigma, exact_sigma, away)}

    # ---- the three crossings (and the unified one without the correction of sigma)
    results = {}
    wall_normal = round7.unit(-source.mirror[second].astype(np.float64))
    slope_wall = (wall_normal * segment).sum(axis=1)
    device_sigma, device_gradient = round7.device_with_gradient(kernel, source.sdf, fluid_positions, dimension)
    sigma = device_sigma[first_local]
    slope_fluid = (round7.unit(device_gradient)[first_local] * segment).sum(axis=1)
    start = round7.crossing_level2(sigma, depth)
    hermite, _ = round7.crossing_hermite(sigma, depth, slope_fluid, slope_wall, start)
    two_planes, _, _ = round7.crossing_planes(sigma, depth, slope_fluid, slope_wall, start)
    combination = np.where(wall_feature, two_planes, hermite)
    results["combination"] = round7.coefficient_of(combination, sigma, depth, floor)
    details = {}
    for key, values in (("unified_exact", exact_sigma), ("unified_texture", corrected), ("unified_linear", linear)):
        outcome = planes_module.pair_crossing(pair_planes, segment, values[first_local])
        results[key] = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
        details[key] = outcome
    entry = {"label": label, "pairs": int(second.size), "fluid": int(near.size), "walls": int(walls.shape[0]),
             "dimension": dimension, "support": support, "spacing": spacing,
             "group_pairs": {group: int(mask.sum()) for group, mask in groups.items()},
             "statistics": {}, "clamped": {}, "second_plane": {}, "packing": packing, "mirror": mirror,
             "sigma": sigma_statistics, "plane_seconds": plane_seconds,
             "walls_on_edge": float(raw["on_edge"].mean()), "walls_several": float(several.mean()),
             "walls_second_plane": float((raw["offset_2"] < 0.0).mean()),
             "curvature_support": [float(np.percentile(raw["curvature"] * support, q)) for q in (0, 50, 100)]}
    everyone = np.ones(second.size, dtype=bool)
    for key, coefficient in results.items():
        signed = (coefficient - exact_coefficient) / exact_coefficient
        error = np.abs(signed)
        entry["statistics"][key] = {"all": round7.statistics_of(error, everyone, signed),
                                    **{group: round7.statistics_of(error, mask, signed) for group, mask in groups.items()}}
    entry["clamped_moved"] = {}
    for key, outcome in details.items():
        entry["clamped"][key] = {"all": float(outcome["clamped"].mean()),
                                 **{group: (float(outcome["clamped"][mask].mean()) if mask.any() else None)
                                    for group, mask in groups.items()}}
        # the pairs whose correction the bound moved by more than 1e-3 dx (a wall on a flat face has the bound 0, a
        # pair along the normal has t = 0: those are "clamped" by rounding alone)
        moved = outcome["clamp_amount"] > 1.0e-3 * spacing
        entry["clamped_moved"][key] = {"all": float(moved.mean()),
                                       **{group: (float(moved[mask].mean()) if mask.any() else None)
                                          for group, mask in groups.items()}}
        entry["second_plane"][key] = {"crossed_second": float((outcome["plane"] == 2).mean()),
                                      "neither": float((outcome["plane"] == 0).mean())}
    # what keeping two faces only costs: the pairs of the walls with three or more faces within h, their share of the
    # pairs off by more than 10 %
    error = np.abs(results["unified_exact"] - exact_coefficient) / exact_coefficient
    entry["several"] = {"walls": float(several.mean()), "pairs": float(pair_several.mean()),
                        "pairs_above_10_percent": float(((error > 0.1) & pair_several).mean()),
                        "pairs_above_10_percent_others": float(((error > 0.1) & ~pair_several).mean())}
    entry["seconds"] = time.perf_counter() - started
    print(f"[compare] {name}: {second.size:,} pairs of {near.size:,} fluid particles, {entry['seconds']:.0f} s",
          flush=True)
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


def cell(entry: dict | None) -> str:
    if entry is None:
        return "—"
    return (f"{100 * entry['median']:.3f} / {100 * entry['p95']:.2f} / {100 * entry['p99']:.2f} %；"
            f"{100 * entry['share']:.3f} %")


def conditions(record: dict) -> dict:
    """The brief's three conditions (section 3)."""
    names = dict(zip(("cavity", "r5", "r10", "r20", "sphere", "cube", "couette3d"),
                     (name for _, name in round7.COMPARE_CASES)))
    cube = record[names["cube"]]["statistics"]
    edge = (cube["unified_texture"]["壁面粒子离特征棱不到 h"]["share"], cube["combination"]["壁面粒子离特征棱不到 h"]["share"])
    smooth = {key: (record[names[key]]["statistics"]["unified_texture"]["all"]["p95"],
                    record[names[key]]["statistics"]["combination"]["all"]["p95"]) for key in ("r10", "sphere")}
    sphere = record[names["sphere"]]["sigma"]
    bias = (sphere["linear_against_exact"]["mean"], sphere["corrected_against_exact"]["mean"])
    return {"edge": {"unified": edge[0], "round7": edge[1], "passed": edge[0] < edge[1]},
            "smooth": {key: {"unified": first, "round7": second, "ratio": first / second,
                             "passed": first <= 1.1 * second} for key, (first, second) in smooth.items()},
            "correction": {"linear": bias[0], "corrected": bias[1],
                           "against_mesh": [sphere["linear_against_mesh"]["mean"], sphere["corrected_against_mesh"]["mean"]],
                           "passed": abs(bias[1]) <= 0.5 * abs(bias[0])}}


def compare_tables(record: dict) -> None:
    lines = ["| 算例 | 组 | 对数（占比） | " + " | ".join(text for _, text in KEYS) + " | 统一写法，纹理，不做二阶修正 | ε 被夹住的对"
             "（σ_i 取精确值 / 取纹理） | 其中 ε 被改动超过 10⁻³Δx 的 |", "|---|---|---|---|---|---|---|---|---|"]
    order = ("all",) + GROUPS + ("壁面粒子离特征棱不到 h", "h 以内有三个或更多面")
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        for group in order:
            pairs = entry["pairs"] if group == "all" else entry["group_pairs"][group]
            if not pairs:
                continue
            clamped = [entry["clamped"][key][group] for key in ("unified_exact", "unified_texture")]
            moved = [entry["clamped_moved"][key][group] for key in ("unified_exact", "unified_texture")]
            lines.append(
                f"| {entry['label']} | {'全部对' if group == 'all' else group} | {pairs:,}（{100.0 * pairs / entry['pairs']:.1f} %） | "
                + " | ".join(cell(entry["statistics"][key][group]) for key, _ in KEYS)
                + f" | {cell(entry['statistics']['unified_linear'][group])} | "
                + " / ".join(f"{100 * value:.2f} %" for value in clamped) + " | "
                + " / ".join(f"{100 * value:.2f} %" for value in moved) + " |")
    write_table("compare.md", lines + [
        "", "每格：系数 1 + d / max(φ, 0.25Δx) 对精确值 1 / s 的相对误差的 中位数 / 95 % / 99 % 分位；分号后是这一组里误差超过 10 % 的对"
            "占**全部**对的比例。粒子对与第七轮 `compare.md` 相同。texel = Δx。统一写法用的平面是按记录的打包方式压缩再解出来的。"
            "“ε 被夹住” = 这一组里 |σ_i − a_1| 超过 0.75 κ_j t² 的对（平面 1 起作用的）占这一组的比例；平面上 κ_j = 0，上限是 0，"
            "所以平的壁面上的对全都算“被夹住”（ε 本来就该是 0），沿法向的对 t = 0 也是；最后一列只数 ε 因此被改动超过 10⁻³Δx 的对。"])
    # the walls: the layout's shares, the packing's errors, the mirror displacement
    walls = ["| 算例 | 壁面粒子 | 最近点在特征棱上 | 有第二个平面（c₂ < 0） | h 以内有三个或更多面 | κ_j h：最小 / 中位 / 最大 | "
             "解码误差：法向（弧度） / c（Δx） / κ_j h | 重建的镜像位移对网格自己的最近点：最大差 / Δx（三个面以上的除外；那些的最大差） | "
             "对现在存的值（由解析图元算的）：99 % 分位 / 最大 / Δx | 算平面的时间 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]
        walls.append(
            f"| {entry['label']} | {entry['walls']:,} | {100 * entry['walls_on_edge']:.2f} % | "
            f"{100 * entry['walls_second_plane']:.2f} % | {100 * entry['walls_several']:.2f} % | "
            + " / ".join(f"{value:.3f}" for value in entry["curvature_support"])
            + f" | {entry['packing']['normal_radians']:.1e} / {entry['packing']['offset_over_spacing']:.1e} / "
            f"{entry['packing']['curvature_support']:.1e} | {entry['mirror']['own_maximum']:.1e}（"
            f"{entry['mirror']['own_maximum_several']:.2f}） | {entry['mirror']['stored_p99']:.1e} / "
            f"{entry['mirror']['stored_maximum']:.1e} | {entry['plane_seconds']:.1f} s |")
    write_table("compare_walls.md", walls)
    sigma = ["| 算例 | 离棱超过 h 的流体粒子 | σ_i 的带符号平均误差 / Δx，对解析的几何：线性插值 | 二阶修正之后 | 对网格自己的精确距离：线性插值 | "
             "二阶修正之后 | 网格自己对解析的几何 | 95 % 分位（对解析）：线性 / 修正 |", "|---|---|---|---|---|---|---|---|"]
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]["sigma"]
        sigma.append(f"| {record[name]['label']} | {entry['away']:,} | {entry['linear_against_exact']['mean']:+.5f} | "
                     f"{entry['corrected_against_exact']['mean']:+.5f} | {entry['linear_against_mesh']['mean']:+.5f} | "
                     f"{entry['corrected_against_mesh']['mean']:+.5f} | {entry['mesh_against_exact']['mean']:+.5f} | "
                     f"{entry['linear_against_exact']['p95']:.4f} / {entry['corrected_against_exact']['p95']:.4f} |")
    write_table("compare_sigma.md", sigma)
    several = ["| 算例 | h 以内有三个或更多面的壁面粒子 | 它们的对占全部对 | 这些对里误差 > 10 % 的（占全部对） | 其余的对里误差 > 10 % 的"
               "（占全部对） |", "|---|---|---|---|---|"]
    for _, name in round7.COMPARE_CASES:
        if name not in record:
            continue
        entry = record[name]["several"]
        several.append(f"| {record[name]['label']} | {100 * entry['walls']:.2f} % | {100 * entry['pairs']:.2f} % | "
                       f"{100 * entry['pairs_above_10_percent']:.3f} % | {100 * entry['pairs_above_10_percent_others']:.3f} % |")
    write_table("compare_several.md", several + ["", "统一写法，σ_i 取精确值。"])
    verdict = conditions(record)
    save("conditions.json", verdict)
    print(json.dumps(verdict, indent=1, default=float, ensure_ascii=False), flush=True)


# ------------------------------------------------------------------------------------------------ 4 the device check
VERIFY_CASES = (("旋转 30° 的方腔 250²", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_unified"),
                ("圆环 R₁/h = 10", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_unified"),
                ("球 R = 0.5", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_unified"),
                ("旋转 30° 的立方体 N = 50", "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_unified"),
                ("圆柱加端板", "taylor_couette_3d_layered_poisson_per_layer_sdf_unified"),
                ("转动的球（平面和纹理取自解析式）", "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_unified_exact"))


def verify(arguments) -> int:
    """The solver's own shader functions (wall_crossing_sample_fluid_sigma_corrected and
    wall_crossing_mesh_planes_pair_geometry through _test_wall_mesh_planes.comp, float32) on a case's near-wall pairs,
    with the case's own records (plane words, identity bits), against the host's formula (wall_planes_v7, float64) fed
    with the device's sigma_i; the mirror displacement the shader rebuilds against the stored one."""
    import struct
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    kernel = round6.MeshKernel(arguments.device, shader="_test_wall_mesh_planes.comp")
    sampler = round6.MeshKernel(arguments.device)
    rng = np.random.default_rng(round6.SEED)
    lines = ["| 算例 | 对数 | σ_i（带二阶修正）：设备对宿主用设备样本算的，最大差 / Δx | s：设备对宿主公式 最大 / 99.9 % 分位的差 | "
             "depth ratio 的相对差 最大 / 99.9 % | 穿过的平面两边不同的对 | n_c 的最大夹角（弧度，平面相同的对） | "
             "重建的镜像位移：设备对宿主 / 设备对记录里原来存的（最大，Δx；三个面以上的壁面粒子除外） | 其中超过 10⁻³Δx 的壁面粒子 |",
             "|---|---|---|---|---|---|---|---|---|"]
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
            first_local = np.repeat(np.arange(near.size), counts)
            second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
            identity = source.plane_ids[second].astype(np.uint32)
            pairs = np.zeros((first.size, 3, 4), dtype=np.uint32)
            pairs[:, 0, :3] = fluid[first].astype(np.float32).view(np.uint32)
            pairs[:, 0, 3] = identity
            pairs[:, 1, :3] = source.positions[second].astype(np.float32).view(np.uint32)
            pairs[:, 2, :3] = source.plane_words[second]
            result = kernel.run(grid, pairs.view(np.float32), dimension, floor, 0, result_rows=3, extra_entries=(
                (163, struct.pack("<f", float(grid.spacing))), (0, struct.pack("<f", np.float32(support)))))
            fluid_positions = fluid[near].astype(np.float32).astype(np.float64)
            wall_positions = source.positions[second].astype(np.float64)
            if dimension == 2:
                fluid_positions[:, 2] = 0.0
                wall_positions[:, 2] = 0.0
            segment = wall_positions - fluid_positions[first_local]
            # sigma_i: the host's own second-order correction of the device's samples
            _, host_sigma = texture_sigma(sampler, grid, fluid_positions, dimension)
            device_sigma = result[:, 1, 0].astype(np.float64)
            sigma_difference = float(np.abs(device_sigma - host_sigma[first_local]).max() / spacing)
            decoded = planes_module.unpack_planes(source.plane_words, source.plane_ids, support, dimension)
            pair_planes = {key: value[second] for key, value in decoded.items()}
            host = planes_module.pair_crossing(pair_planes, segment, device_sigma)
            device_crossing = result[:, 1, 1].astype(np.float64)
            difference = np.abs(device_crossing - host["crossing"])
            host_ratio = host["depth"] / np.maximum(host["phi"], floor)
            ratio_difference = np.abs(result[:, 0, 3].astype(np.float64) - host_ratio) / (1.0 + host_ratio)
            device_normal = np.column_stack([result[:, 1, 2], result[:, 1, 3], result[:, 2, 3]]).astype(np.float64)
            cosine = np.clip((device_normal * host["normal"]).sum(axis=1), -1.0, 1.0)
            other_plane = cosine < 0.999
            angle = float(np.arccos(cosine[~other_plane]).max())
            # the mirror displacement: per wall (the first pair of every wall)
            wall_rows, pair_of_wall = np.unique(second, return_index=True)
            device_mirror = result[pair_of_wall, 2, :3].astype(np.float64)
            fallback = np.asarray(source.fallback, dtype=bool)
            host_mirror = planes_module.mirror_from_planes(decoded, fallback)[wall_rows]
            stored = np.asarray(source.mirror, dtype=np.float64)[wall_rows]
            several = np.asarray(source.sdf.statistics["planes"].get("several_rows", []), dtype=np.int64)
            keep = ~np.isin(wall_rows, several)
            to_host = np.linalg.norm(device_mirror - host_mirror, axis=1) / spacing
            to_stored = np.linalg.norm(device_mirror - stored, axis=1) / spacing
            above = int((to_stored[keep] > planes_module.MIRROR_TOLERANCE).sum())
            entry = {"pairs": int(first.size), "walls": int(wall_rows.size), "sigma_difference": sigma_difference,
                     "crossing_max": float(difference.max()), "crossing_p999": float(np.percentile(difference, 99.9)),
                     "ratio_max": float(ratio_difference.max()),
                     "ratio_p999": float(np.percentile(ratio_difference, 99.9)),
                     "other_plane": int(other_plane.sum()), "normal_angle": angle,
                     "mirror_to_host": float(to_host.max()), "mirror_to_stored": float(to_stored[keep].max()),
                     "mirror_to_stored_several": float(to_stored[~keep].max()) if (~keep).any() else 0.0,
                     "mirror_above": above, "several_walls": int((~keep).sum()),
                     "planes": {key: value for key, value in source.sdf.statistics["planes"].items()
                                if key != "several_rows"}}
            record[name] = entry
            lines.append(f"| {label} | {first.size:,} | {sigma_difference:.1e} | {difference.max():.2e} / "
                         f"{entry['crossing_p999']:.2e} | {entry['ratio_max']:.2e} / {entry['ratio_p999']:.2e} | "
                         f"{entry['other_plane']:,} | {angle:.1e} | {entry['mirror_to_host']:.1e} / "
                         f"{entry['mirror_to_stored']:.1e} | {above:,}（另有三个面以上的 {entry['several_walls']:,} 个，"
                         f"最大 {entry['mirror_to_stored_several']:.2f}） |")
            print(lines[-1], flush=True)
    finally:
        kernel.close()
        sampler.close()
    write_table("verify.md", lines + [
        "", "设备 = 求解器自己的着色器函数（`_test_wall_mesh_planes.comp` 包含 `wall_boundary.glsl` 的 `WALL_CROSSING_MESH_PLANES` 段），"
            "float32，记录里的平面和 identity 位就是算例加载出来的；宿主 = `wall_planes_v7.pair_crossing`，float64，σ_i 用设备返回的。"
            "s 的差是绝对差。“穿过的平面两边不同” = 两个平面的 s 几乎相等时 float32 和 float64 取了不同的一个（s 本身仍一致）。"
            "镜像位移一栏：A 层算例里记录原来存的是解析图元算的，平面来自网格，所以曲壁上“对原来存的”差的是网格与解析几何之差。"])
    save("verify.json", record)
    return 0


def branches(arguments) -> int:
    """The conditional branches of the pair path in SPIR-V: the test shader compiled without -O (functions kept), the
    function wall_crossing_mesh_planes_pair_geometry and what it calls; each OpBranchConditional's condition is a
    specialization-constant expression or a value computed from data."""
    import re
    import subprocess
    import tempfile
    from experiment.v7 import compile_shaders_v7
    shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
    tools = pathlib.Path(compile_shaders_v7.GLSLC).parent
    out = {}
    with tempfile.TemporaryDirectory() as temporary:
        for label, flags in (("no_optimization", ["-O0", "-g"]), ("solver_flags", ["-O"])):
            spirv = pathlib.Path(temporary) / f"{label}.spv"
            subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", *flags, "-I", str(shader_directory),
                            str(shader_directory / "_test_wall_mesh_planes.comp"), "-o", str(spirv)], check=True)
            listing = subprocess.run([str(tools / "spirv-dis.exe"), str(spirv)], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", check=True).stdout.splitlines()
            constants = set()
            for line in listing:
                match = re.match(r"\s*(%\S+) = OpSpecConstant", line)
                if match:
                    constants.add(match.group(1))
            functions, current = {}, None
            for line in listing:
                match = re.match(r"\s*(%\S+) = OpFunction ", line)
                if match:
                    current = match.group(1)
                    functions[current] = []
                elif "OpFunctionEnd" in line:
                    current = None
                elif current is not None:
                    functions[current].append(line)
            summary = {}
            for name, body in functions.items():
                conditions = [re.search(r"OpBranchConditional (%\S+)", line).group(1) for line in body
                              if "OpBranchConditional" in line]
                summary[name] = {"instructions": len(body), "selects": sum("OpSelect" in line for line in body),
                                 "branches_on_constants": sum(condition in constants for condition in conditions),
                                 "branches_on_data": sum(condition not in constants for condition in conditions),
                                 "switches": sum("OpSwitch" in line for line in body),
                                 "loops": sum("OpLoopMerge" in line for line in body)}
            out[label] = summary
    lines = ["| 编译 | 函数 | 指令数 | OpSelect | 条件分支：条件是特化常量 | 条件分支：条件由数据算出 | OpSwitch | 循环 |", "|---|---|---|---|---|---|---|---|"]
    wanted = ("wall_crossing_mesh_planes_pair_geometry", "wall_crossing_plane_normal",
              "wall_crossing_sample_fluid_sigma_corrected", "main")
    for label, summary in out.items():
        if label == "solver_flags":
            # -O strips the names and inlines everything: the module as a whole
            total = {key: sum(entry[key] for entry in summary.values()) for key in next(iter(summary.values()))}
            summary = {"the whole module": total}
        for name, entry in summary.items():
            short = name.lstrip("%").split("_vf3")[0].split("_u1")[0].rstrip("_")
            if label != "solver_flags" and not any(short.startswith(want) for want in wanted):
                continue
            lines.append(f"| {'不优化（-O0，函数保留）' if label == 'no_optimization' else '求解器的参数（-O，全部内联进 main）'} | "
                         f"`{short}` | {entry['instructions']} | {entry['selects']} | {entry['branches_on_constants']} | "
                         f"{entry['branches_on_data']} | {entry['switches']} | {entry['loops']} |")
    write_table("branches.md", lines + [
        "", "`_test_wall_mesh_planes.comp`（它只调用求解器的两个函数）的 SPIR-V，`spirv-dis` 反汇编后数的。"
            "`wall_crossing_mesh_planes_pair_geometry` 里由数据决定的两个条件分支都在调试用的粒子对计数块里"
            "（`if (WALL_CROSSING_COUNT_PAIRS)`，特化常量 122，运行时为 0，整块不执行）；计数块之外这个函数没有条件分支。"
            "`main` 的那一个是测试着色器自己的越界判断。"])
    save("branches.json", out)
    return 0


# ------------------------------------------------------------------------------------------------ 4 the A layer
ROUND7 = round7.ROUND
A2_SETS = ((10, "0.15", 100, "80–100", 3), (20, "0.075", 40, "20–40", 2))
A2_MODES = (("analytic", "解析"), ("unified", "统一写法"), ("unified_exact", "统一写法，平面和纹理取自解析式（加跑）"),
            ("normals", "第七轮的组合（加跑）"))


def couette_table(arguments) -> int:
    """A2: Taylor-Couette R1/h = 10 at CFL 0.15 to t = 100 (window 80-100, 3 runs each) and R1/h = 20 at CFL 0.075 to
    t = 40 (window 20-40, 2 runs each), the same particles, analytic against unified. The line: the torque error's
    difference <= the largest difference among the analytic runs, or Welch p > 0.05; v_theta indistinguishable (Welch
    p > 0.05) or <= 1.2 x."""
    from scipy import stats
    from experiment.wall_crossing import thesis_check
    lines = ["| R₁/h | CFL，窗口 | 交点 | 次数 | v_θ 的 L2 误差 ×10⁻⁴（各次） | 平均 ± 标准差 | 力矩误差 %（各次） | 平均 | 粒子数守恒 | "
             "对解析：力矩差（pp） | 解析各次之间最大的差（pp） | 力矩的 Welch p | v_θ 误差之比 | v_θ 的 Welch p | 线 |",
             "|---|" + "---|" * 14]
    record, verdicts = {}, {}
    for ratio, cfl, end, window, runs in A2_SETS:
        groups = {mode: [entry for entry in (thesis_check.couette_entry(ROUND / "couette_a2", f"r{ratio}_{mode}_r{run}")
                                             for run in range(1, runs + 1)) if entry] for mode, _ in A2_MODES}
        reference = groups["analytic"]
        for mode, label in A2_MODES:
            mine = groups[mode]
            if not mine:
                if mode in ("analytic", "unified"):
                    lines.append(f"| {ratio} | {cfl}，{window} | {label} | 0 | 没跑完 |" + " |" * 10)
                continue
            velocity = np.array([1.0e4 * run["velocity"] for run in mine])
            torque = np.array([100.0 * run["torque"] for run in mine])
            entry = {"runs": len(mine), "velocity": velocity.tolist(), "torque": torque.tolist(),
                     "alive": all(run["alive_constant"] for run in mine)}
            cells = ["—"] * 6
            if mode != "analytic" and reference:
                reference_velocity = np.array([1.0e4 * run["velocity"] for run in reference])
                reference_torque = np.array([100.0 * run["torque"] for run in reference])
                difference = float(torque.mean() - reference_torque.mean())
                spread = float(reference_torque.max() - reference_torque.min())
                torque_p = float(stats.ttest_ind(torque, reference_torque, equal_var=False).pvalue)
                velocity_ratio = float(velocity.mean() / reference_velocity.mean())
                velocity_p = float(stats.ttest_ind(velocity, reference_velocity, equal_var=False).pvalue)
                torque_passed = abs(difference) <= spread or torque_p > 0.05
                velocity_passed = velocity_p > 0.05 or velocity_ratio <= 1.2
                entry.update({"torque_difference": difference, "analytic_spread": spread, "torque_welch_p": torque_p,
                              "velocity_ratio": velocity_ratio, "velocity_welch_p": velocity_p,
                              "torque_passed": torque_passed, "velocity_passed": velocity_passed,
                              "passed": torque_passed and velocity_passed})
                verdict = ("过" if entry["passed"] else "**没过**（" + "、".join(
                    name for name, passed in (("力矩", torque_passed), ("v_θ", velocity_passed)) if not passed) + "）")
                if mode == "unified":
                    verdicts[ratio] = entry["passed"]
                else:
                    verdict = "（加跑）" + ("在线内" if entry["passed"] else "在线外")
                cells = [f"{difference:+.4f}", f"{spread:.4f}", f"{torque_p:.3f}", f"{velocity_ratio:.3f}",
                         f"{velocity_p:.3f}", verdict]
            record[f"{ratio}_{mode}"] = entry
            lines.append(f"| {ratio} | {cfl}，{window} | {label} | {len(mine)} | "
                         + "、".join(f"{value:.3f}" for value in velocity) + f" | {round7.mean_std(velocity, 3)} | "
                         + "、".join(f"{value:+.4f}" for value in torque) + f" | {torque.mean():+.4f} | "
                         f"{'是' if entry['alive'] else '**否**'} | " + " | ".join(cells) + " |")
    write_table("couette.md", lines + [
        "", "2-D Taylor–Couette，R₂ = 2R₁；同一组粒子（解析图元生成，`layered` + `structured`），纹理和记录里的平面来自两个圆的折线"
            "（段长约 Δx）。误差对粒子自己所在的半径算，取窗口里的平均。解析和统一写法都是本轮从冻结的 f98e9495 跑的，本机 1 号卡，"
            "两种交替着跑。线（统一写法对解析）：力矩误差之差不超过解析各次之间最大的差，或 Welch p > 0.05；且 v_θ 分不出"
            "（Welch p > 0.05）或不超过解析的 1.2 倍。"])
    save("couette.json", {"rows": record, "verdicts": verdicts})
    return 0


A1_RUNS = (("analytic", "解析（本轮）", ROUND / "remote" / "cavity", "a1_analytic"),
           ("unified", "统一写法", ROUND / "remote" / "cavity", "a1_unified"),
           ("analytic7", "第七轮：解析", ROUND7 / "remote" / "cavity", "a1_analytic"),
           ("normals7", "第七轮的组合（第七轮的运行）", ROUND7 / "remote" / "cavity", "a1_normals"))


def cavity_values(root, name, window):
    from experiment.wall_crossing import geometry_p2_round1 as round1
    saved = round1.CACHE
    # the analysis is cached by the run's name: round 7's runs (the same names) keep round 7's cache
    round1.CACHE = round7.CACHE if ROUND7 in pathlib.Path(root).parents else CACHE
    try:
        entry = round1.analyse(root, name, 250, window)
    finally:
        round1.CACHE = saved
    return None if entry is None or "missing" in entry else entry


def cavity_table(arguments) -> int:
    """A1: the turned 250^2 cavity (walls only, smooth lid), one run each; the four quantities over the windows
    80-100 and 90-110; the line: unified against analytic within 0.05 % in all four."""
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
            verdict = ("过" if largest <= 0.05 else "**没过**") if key == "unified" else "—"
            lines.append(f"| {label} | {window} | {cells} | " + "、".join(f"{differences[quantity]:+.4f}" for quantity in quantities)
                         + f" | {largest:.4f} | {verdict} |")
        if seen:
            record[key] = {"largest": largest_all, "passed": largest_all <= 0.05}
    write_table("cavity.md", lines + [
        "", "旋转 30° 的方腔 250²，只转墙，光滑盖速，Re 1000；同一组粒子（`layered` + `structured` + `flush` + 松弛），`cavity_run.py` 到 t = 110，"
            "各 1 次，远端的 5090（两个同时）。四个量和两个窗口同第四–八轮；差 = (|量| − |本轮解析的量|) / |本轮解析的量|。"
            "第七轮的两行是当时的运行，对本轮的解析比（解析那一行给出解析自己两次之间的差）。"])
    save("cavity.json", record)
    return 0


A3_RUNS = (("analytic", "解析（本轮）", ROUND / "a3" / "box_run" / "cube_analytic"),
           ("unified", "统一写法", ROUND / "a3" / "box_run" / "cube_unified"),
           ("analytic7", "第七轮：解析", ROUND7 / "a3" / "box_run" / "cube_analytic"),
           ("normals7", "第七轮的组合", ROUND7 / "a3" / "box_run" / "cube_normals"),
           ("hermite7", "第七轮：只用曲线法（诊断）", ROUND7 / "a3" / "box_run" / "cube_hermite"),
           ("planes7", "第七轮：只用两平面法（诊断）", ROUND7 / "a3" / "box_run" / "cube_planes"),
           ("level2_6", "第六轮：直线法", round7.ROUND6 / "a3" / "box_run" / "cube_level2"),
           ("level3_6", "第六轮：三级（带标记的对）", round7.ROUND6 / "a3" / "box_run" / "cube_level3"))


def cube_table(arguments) -> int:
    """A3: the turned N = 50 cube cavity (walls only, uniform lid), box_run to t = 10, one run each; no line (the lid's
    edges carry a velocity jump): expected within 0.5 % of analytic."""
    lines = ["| 交点 | 到 t | 动能（末） | 对本轮的解析 % | 动能（t = 8–10 的平均） | 对本轮的解析 % | 粒子数 | 最大速度 | 离墙最小距离 / Δx | "
             "回退 / 溢出 | 步 / 秒 |", "|---|" + "---|" * 10]
    record = {}
    reference = None
    for mode, label, directory in A3_RUNS:
        entry = round7.cube_entry(directory)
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
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速；同一组粒子（`layered` + `poisson` + 按层松弛 + `flush` + 松弛），纹理和记录里的平面"
            "来自同一个立方体的 12 个三角形；`box_run.py` 到 t = 10，各 1 次，本机的无显示 5090。第六、七轮的各行是当时的运行，对本轮的解析比。"
            "不设线：盖边有速度跳变；预期与解析相差 0.5 % 以内。"])
    save("cube.json", record)
    return 0


ROTOR_SETS = (("a4", "A4：2-D 盒中转动的圆（R = 10 h，Re 50，到 t = 60，平均 55–60）",
               (("analytic", "解析", 2), ("unified", "统一写法", 2))),
              ("a5", "A5：3-D 立方体里转动的球（R = 6 h，Re 48，到 t = 10，平均 8–10）",
               (("analytic", "解析", 2), ("unified", "统一写法，网格边长 ≈ Δx", 1),
                ("unified_fine", "统一写法，网格边长 ≈ Δx/2", 1),
                ("unified_exact", "统一写法，纹理和平面取自球的解析式", 1))))
ROTOR_ROUND7 = {"a4": (("normals", "第七轮的组合（第七轮的运行）", 2),),
                "a5": (("normals", "第七轮的组合（第七轮的运行）", 1),
                       ("normals_texel_half", "第七轮的组合，texel = Δx/2（第七轮的运行）", 1))}


def rotor_table(arguments) -> int:
    """A4 and A5: the torque on the turning body (rotor_run's fit) and the kinetic energy over the window, analytic
    against unified. The line (A4 as written; A5 the same): the difference of the means within the scatter of the two
    analytic runs, or <= 0.1 %."""
    lines = ["| 算例 | 交点 | 次数 | 力矩（各次） | 窗口里的平均动能（各次） | 粒子数守恒 | 力矩：对本轮解析的差 %（解析两次之差 %） | "
             "动能：同 | 线 |", "|---|" + "---|" * 8]
    record = {}

    def summaries(root, key, mode, count):
        return [json.loads(file.read_text(encoding="utf-8")) for file in
                (root / "rotor" / f"{key}_{mode}_r{run}" / "summary.json" for run in range(1, count + 1))
                if file.exists()]
    for key, label, modes in ROTOR_SETS:
        reference = summaries(ROUND, key, "analytic", 2)
        rows = [(mode, mode_label, summaries(ROUND, key, mode, count), True) for mode, mode_label, count in modes]
        rows += [(mode + "_round7", mode_label, summaries(ROUND7, key, mode, count), False)
                 for mode, mode_label, count in ROTOR_ROUND7[key]]
        for mode, mode_label, runs, judged in rows:
            if not runs:
                lines.append(f"| {label} | {mode_label} | 0 | 没跑完 |" + " |" * 5)
                continue
            torque = np.array([run["torque"] for run in runs])
            energy = np.array([run["kinetic_energy_window_mean"] for run in runs])
            entry = {"torque": torque.tolist(), "energy": energy.tolist(), "runs": len(runs),
                     "alive": all(run["alive_constant"] for run in runs)}
            cells = ["—", "—", "—"]
            if mode != "analytic" and reference:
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
                         ("过" if entry["passed"] else "**没过**") if judged else "—"]
            record[f"{key}_{mode}"] = entry
            lines.append(f"| {label} | {mode_label} | {len(runs)} | " + "、".join(f"{value:.6f}" for value in torque) + " | "
                         + "、".join(f"{value:.6f}" for value in energy)
                         + f" | {'是' if entry['alive'] else '**否**'} | " + " | ".join(cells) + " |")
    write_table("rotor.md", lines + [
        "", "`rotor_run.py`（生产用的链，从静止起），本机 0 号卡，冻结的 f98e9495。力矩 = 对离转动物体表面 2h 以内的流体粒子做最小二乘拟合，"
            "取平均窗口里的法方程之和；动能 = 平均窗口里的平均。线：与本轮解析的均值之差在解析两次运行的差以内，或 ≤ 0.1 %。"
            "第七轮的各行是当时的运行，对本轮的解析比。A5 的三个变体：网格的三角形边长约 Δx（第七轮的网格）、约 Δx/2、"
            "纹理和平面直接由球和立方体的解析式生成（`planes_source: primitives`，只为这个测试）。"])
    save("rotor.json", record)
    return 0


def plates_table(arguments) -> int:
    """The cylinders with end plates (3-D, a curved surface meeting planes), unified, two runs: no particle lost."""
    lines = ["| 算例 | 次 | 到 t | 粒子数（各采样时刻） | 动能（末） | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | 步 / 秒 |",
             "|---|" + "---|" * 8]
    record = {}
    for run in (1, 2):
        entry = round7.cube_entry(ROUND / "plates" / "box_run" / f"plates_unified_r{run}")
        if entry is None:
            lines.append(f"| 圆柱加端板，统一写法 | {run} | 没跑完 |" + " |" * 6)
            continue
        record[f"r{run}"] = entry
        lines.append(f"| 圆柱加端板，统一写法 | {run} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in entry['alive'])} | "
                     f"{entry['final']:.5f} | {entry['speed']:.3f} | {entry['wall']:.3f} | {entry['fallbacks']} / "
                     f"{entry['overflow']} | {entry['rate']:.0f} |")
    write_table("plates.md", lines + ["", "`box_run.py` 到 t = 10，本机 1 号卡。粒子数一栏只有一个数 = 全程没有丢粒子。"])
    save("plates.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 4 the cost
COST_SETS = (("cube", "3-D 立方体 N = 100（转 30°）", "cavity3d_n100_rot30_walls_layered_poisson"),
             ("couette", "3-D 圆柱加端板", "taylor_couette_3d_layered_poisson_per_layer"))
COST_MODES = (("analytic", "解析", ""), ("level2", "直线法", "_sdf_level2"), ("normals", "第七轮的组合", "_sdf_normals"),
              ("unified", "统一写法", "_sdf_unified"))
REGISTER_CASES = tuple((f"{label}：{mode_label}", base + suffix) for _, label, base in COST_SETS
                       for _, mode_label, suffix in COST_MODES) + (
    ("2-D 方腔 250² 转 30°：解析", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"),
    ("2-D 方腔 250² 转 30°：第七轮的组合", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_normals"),
    ("2-D 方腔 250² 转 30°：统一写法", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_unified"))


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
        file = out / f"{case}.json"
        if not file.exists() or arguments.force:
            result = subprocess.run([sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" /
                                                         "pipeline_statistics.py"), "--case",
                                     f"cases/general_geometry/{case}/case.yaml", "--device", str(arguments.device),
                                     "--filter", "correction_density,force", "--out", str(file)],
                                    env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    cwd=str(REPOSITORY_ROOT))
            if result.returncode != 0:
                raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
        report = json.loads(file.read_text(encoding="utf-8"))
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
            "占用率按 `wall_store_check.theoretical_occupancy`。本机的无显示 5090。"])
    save("registers.json", summary)
    return 0


def cost_table(arguments) -> int:
    """The cost: the steady step time of the four pair geometries on the same particles (dual_timing.py with one
    device and --no-anatomy: no time stamps, the wall clock of the steps after the warm-up; 3 rounds interleaved), and
    the near-wall pipelines' registers. The line: unified at most 5 % slower than analytic over the whole step."""
    registers_file = CACHE / "registers.json"
    register_counts = json.loads(registers_file.read_text(encoding="utf-8")) if registers_file.exists() else {}
    timing = ROUND / "remote" / "timing"
    lines = ["| 算例 | 交点 | 每步（µs）：三轮的中位数（最小–最大） | 步 / 秒（中位数） | 对解析 | 近壁管线的寄存器：融合遍 / 受力 | "
             "线（统一写法比解析慢 ≤ 5 %） |", "|---|" + "---|" * 6]
    record = {}
    for key, label, base in COST_SETS:
        file = timing / key / "summary.json"
        summary = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {"labels": {}}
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
            verdict = ("过" if ratio <= 1.05 else "**没过**") if mode == "unified" else ""
            lines.append(f"| {label} | {mode_label} | {step[0]:.1f}（{step[1]:.1f}–{step[2]:.1f}） | {rate['median']:.1f} | "
                         + ("—" if mode == "analytic" else f"{100 * (ratio - 1):+.1f} %")
                         + f" | {registers_cell} | {verdict} |")
        record[f"{key}_settings"] = {name: summary.get(name) for name in ("max_steps", "warmup", "rounds")}
    write_table("cost.md", lines + [
        "", "`dual_timing.py --device-map 0 --no-anatomy`（一张卡；不带任何时间戳：热身之后那些步的墙上时间），三轮交错，各轮重新加载；"
            "立方体 3000 步（前 1000 步不计），圆柱 6000 步（前 2000 步不计）。在远端的 RTX 5090 上测（本轮远端的其他运行结束之后，"
            "这张卡上没有别的运行；冻结的 f98e9495）。同一组粒子（解析图元生成），只换交点的算法。寄存器数在本机量。"])
    save("cost.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 5 the wall volume
VOLUME = ROUND / "volume"
VOLUME7 = ROUND7 / "volume"
SAMPLE_LEVELS = (8, 16, 32)
CUBE_LINE = 0.49                 # %: the largest |difference to the axis-aligned cube| of the earlier uniform runs


def area_scatter(out_file: pathlib.Path) -> dict | None:
    """The loader's line of a run's log: the walls' area ratio (min, max, mean, standard deviation)."""
    import re
    if not out_file.exists():
        return None
    match = re.search(r"which is ([0-9.]+) to ([0-9.]+) \(mean ([0-9.]+), standard deviation ([0-9.]+)\)",
                      out_file.read_text(encoding="utf-8", errors="replace"))
    if not match:
        return None
    return dict(zip(("minimum", "maximum", "mean", "deviation"), (float(value) for value in match.groups())))


def volume_table(arguments) -> int:
    """Section 5. 2-D (rule 7's structured walls): the circle in a box at rest, uniform against local, four runs each
    (round 7's two and this round's two); the line: rms and max, local / uniform <= 1.1 by the medians, or Welch
    p > 0.05. 3-D (rule 6's poisson walls): the local volume from area samples of dx / 8, dx / 16, dx / 32: the area
    scatter, the turned N = 50 cube (one run per level; |kinetic-energy difference to the axis-aligned cube| <= 0.49 %
    at the densest level), the hexagonal prism at rest (the densest level, two runs; rms and max <= 1.1 x uniform)."""
    from scipy import stats
    from experiment.wall_crossing import general_geometry_round7 as general7
    from experiment.wall_crossing import geometry_p2_round4 as round4
    record, verdicts = {}, {}
    # --- 2-D
    lines = ["| 壁面粒子体积 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 中位数 | \\|v\\| rms（各次） | 中位数 | 粒子数守恒 | "
             "局部 ÷ 统一（中位数）：最大、rms | Welch p：最大、rms | 线 |", "|---|" + "---|" * 9]
    groups = {}
    for mode, label in (("uniform", "统一体积"), ("local", "局部体积")):
        runs = []
        for run in (1, 2, 3, 4):
            runs += round7.hydrostatic_runs([f"box_cylinder_{mode}_r{run}"],
                                            (VOLUME7 if run <= 2 else VOLUME) / "hydrostatic")
        groups[mode] = [run for run in runs if not run["failed"]]
    if groups["uniform"] and groups["local"]:
        values = {mode: {key: np.array([run[key] for run in runs]) for key in ("max", "rms")}
                  for mode, runs in groups.items()}
        ratios = {key: float(np.median(values["local"][key]) / np.median(values["uniform"][key])) for key in ("max", "rms")}
        p_values = {key: float(stats.ttest_ind(values["local"][key], values["uniform"][key], equal_var=False).pvalue)
                    for key in ("max", "rms")}
        passed = {key: ratios[key] <= 1.1 or p_values[key] > 0.05 for key in ("max", "rms")}
        verdicts["box_cylinder"] = all(passed.values())
        record["box_cylinder"] = {"values": {mode: {key: array.tolist() for key, array in entry.items()}
                                             for mode, entry in values.items()},
                                  "ratios": ratios, "welch_p": p_values, "passed": passed}
        for mode, label in (("uniform", "统一体积"), ("local", "局部体积")):
            runs = groups[mode]
            kept = all(run.get("alive") == run.get("particles") for run in runs)
            cells = ["—", "—", "—"]
            if mode == "local":
                cells = [f"{ratios['max']:.3f}、{ratios['rms']:.3f}", f"{p_values['max']:.3f}、{p_values['rms']:.3f}",
                         ("过" if verdicts["box_cylinder"] else "**没过**") + "（最大："
                         + ("比值" if ratios["max"] <= 1.1 else "Welch p" if passed["max"] else "都不满足") + "；rms："
                         + ("比值" if ratios["rms"] <= 1.1 else "Welch p" if passed["rms"] else "都不满足") + "）"]
            lines.append(f"| {label} | {len(runs)} | " + "、".join(f"{run['max']:.3e}" for run in runs)
                         + f" | {np.median(values[mode]['max']):.3e} | " + "、".join(f"{run['rms']:.3e}" for run in runs)
                         + f" | {np.median(values[mode]['rms']):.3e} | {'是' if kept else '**否**'} | " + " | ".join(cells) + " |")
    write_table("volume_2d.md", lines + [
        "", "2-D 盒中圆柱静水（规则 7 的壁面：`layered` + 圆角 + `structured`），`hydrostatic.py` 到 t = 10，|v| 取最后五分之一时间段；"
            "局部体积 = `lattice_fill.wall_volume local` 加 `wall_shift_volume wall`。每种 4 次：第 1、2 次是第七轮的（冻结的 32ff1723），"
            "第 3、4 次是本轮的（冻结的 408886ec，`experiment/v7` 与 32ff1723 相同），都在本机 1 号卡。"
            "线：局部 ÷ 统一 ≤ 1.1（按中位数），或 Welch p > 0.05；最大速度和 rms 都要满足。"])
    # --- 3-D: the cube per level
    axis_rows = general7.series(round4.ROUND7_LOGS / "smoke" / "box_run" / "cube50_axis")
    cube_lines = ["| 壁面粒子体积 | 面积比的散布（全部壁面粒子的标准差） | 最小 – 最大 | 到 t | 动能与轴对齐之差：t = 5 | t = 10 | 粒子数 | "
                  "离墙最小距离 / Δx | 线（最密一档 \\|差\\| ≤ 0.49 %） |", "|---|" + "---|" * 8]
    cube_runs = [("uniform", "统一体积（本轮 A3 的解析）", ROUND / "a3" / "box_run" / "cube_analytic", None),
                 ("uniform7", "统一体积（第七轮 A3 的解析）", ROUND7 / "a3" / "box_run" / "cube_analytic", None),
                 ("local_s2", "局部体积，撒种的候选点（Δx/2；第七轮的运行）", VOLUME7 / "box_run" / "cube_local",
                  VOLUME7.parent / "volume_out" / "cube_local.out"),
                 ("local_s8_7", "局部体积，Δx/8（第七轮的运行）", VOLUME7 / "box_run" / "cube_local_s8",
                  VOLUME7.parent / "volume_out" / "cube_local_s8.out")]
    cube_runs += [(f"local_s{level}", f"局部体积，Δx/{level}", VOLUME / "box_run" / f"cube_local_s{level}",
                   ROUND / "volume_out" / f"cube_local_s{level}.out") for level in SAMPLE_LEVELS]
    for mode, label, directory, out_file in cube_runs:
        rows = general7.series(directory)
        scatter = area_scatter(out_file) if out_file is not None else None
        scatter_cells = ([f"{100 * scatter['deviation']:.2f} %", f"{scatter['minimum']:.3f} – {scatter['maximum']:.3f}"]
                         if scatter else ["—", "—"])
        if not rows or not axis_rows or float(rows[-1]["time"]) < 9.99:
            cube_lines.append(f"| {label} | {scatter_cells[0]} | {scatter_cells[1]} | 没跑到 t = 10 | | | | | |")
            record[f"cube_{mode}"] = {"scatter": scatter, "finished": False}
            if mode == f"local_s{SAMPLE_LEVELS[-1]}":
                verdicts["cube"] = False
            continue
        differences = {moment: 100.0 * (general7.at_time(rows, "kinetic_energy", moment)
                                        / general7.at_time(axis_rows, "kinetic_energy", moment) - 1.0) for moment in (5.0, 10.0)}
        alive = sorted({int(row["alive"]) for row in rows})
        entry = {"differences": differences, "alive": alive, "scatter": scatter, "finished": True,
                 "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows)}
        verdict = "—"
        if mode == f"local_s{SAMPLE_LEVELS[-1]}":
            entry["passed"] = abs(differences[10.0]) <= CUBE_LINE and len(alive) == 1
            verdicts["cube"] = entry["passed"]
            verdict = "过" if entry["passed"] else "**没过**"
        record[f"cube_{mode}"] = entry
        cube_lines.append(f"| {label} | {scatter_cells[0]} | {scatter_cells[1]} | {float(rows[-1]['time']):.2f} | "
                          f"{differences[5.0]:+.3f} % | {differences[10.0]:+.3f} % | {'、'.join(f'{count:,}' for count in alive)} | "
                          f"{entry['wall']:.3f} | {verdict} |")
    # --- 3-D: the prism at rest
    prism_lines = ["| 壁面粒子体积 | 次数 | 面积比的散布 | \\|v\\| 最大 / √(gH)（各次） | 均值 | \\|v\\| rms（各次） | 均值 | "
                   "粒子数（末 / 初） | 对本轮的统一体积：最大、rms | 线（都 ≤ 1.1 倍） |", "|---|" + "---|" * 9]
    prism_sets = [("uniform", "统一体积（规则 6；本轮）", [f"prism_uniform_r{run}" for run in (1, 2)], VOLUME, None),
                  ("uniform7", "统一体积（第七轮的两次）", [f"prism_uniform_r{run}" for run in (1, 2)], VOLUME7, None),
                  ("local_s2", "局部体积，候选点（Δx/2；第七轮）", [f"prism_local_r{run}" for run in (1, 2)], VOLUME7, None),
                  ("local_s8", "局部体积，Δx/8（第七轮）", [f"prism_local_s8_r{run}" for run in (1, 2)], VOLUME7,
                   VOLUME7.parent / "volume_out" / "prism_local_s8_r1.out"),
                  (f"local_s{SAMPLE_LEVELS[-1]}", f"局部体积，Δx/{SAMPLE_LEVELS[-1]}",
                   [f"prism_local_s{SAMPLE_LEVELS[-1]}_r{run}" for run in (1, 2)], VOLUME,
                   ROUND / "volume_out" / f"prism_local_s{SAMPLE_LEVELS[-1]}_r1.out")]
    reference = None
    for mode, label, names, root, out_file in prism_sets:
        runs = round7.hydrostatic_runs(names, root / "hydrostatic")
        done = [run for run in runs if not run["failed"]]
        scatter = area_scatter(out_file) if out_file is not None else None
        scatter_cell = f"{100 * scatter['deviation']:.2f} %" if scatter else "—"
        if not done:
            failures = "、".join(f"{float(run.get('time') or 0.0):.2f}" for run in runs)
            prism_lines.append(f"| {label} | {len(runs)} | {scatter_cell} | "
                               + ("没跑" if not runs else f"都失败（丢粒子，停在 t = {failures}）") + " |" + " |" * 6)
            if mode == f"local_s{SAMPLE_LEVELS[-1]}":
                verdicts["prism"] = False
            continue
        maximum, rms = float(np.mean([run["max"] for run in done])), float(np.mean([run["rms"] for run in done]))
        entry = {"max": maximum, "rms": rms, "runs": done, "failed": len(runs) - len(done), "scatter": scatter}
        cells = ["—", "—"]
        if mode == "uniform":
            reference = entry
        elif reference is not None:
            ratios = (maximum / reference["max"], rms / reference["rms"])
            entry.update({"max_ratio": ratios[0], "rms_ratio": ratios[1]})
            kept = all(run.get("alive") == run.get("particles") for run in done)
            cells = [f"{ratios[0]:.2f} 倍、{ratios[1]:.2f} 倍", "—"]
            if mode == f"local_s{SAMPLE_LEVELS[-1]}":
                entry["passed"] = max(ratios) <= 1.1 and kept and not entry["failed"]
                verdicts["prism"] = entry["passed"]
                cells[1] = "过" if entry["passed"] else "**没过**"
        record[f"prism_{mode}"] = entry
        prism_lines.append(f"| {label} | {len(done)} | {scatter_cell} | " + "、".join(f"{run['max']:.3e}" for run in done)
                           + f" | {maximum:.3e} | " + "、".join(f"{run['rms']:.3e}" for run in done) + f" | {rms:.3e} | "
                           + "、".join(f"{run.get('alive')} / {run.get('particles')}" for run in done) + " | "
                           + " | ".join(cells) + " |")
    write_table("volume_3d.md", cube_lines + [
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速（规则 6 的壁面：`layered` + 圆角 + `poisson` + 按层松弛），`box_run.py` 到 t = 10，每档 1 次，"
            "本机 0 号卡，冻结的 93156c8f；轴对齐 = 第一期第七轮的 `cube50_axis`。面积 = 层的薄壳里 Δx/N 的抖动点阵里归给这个壁面粒子的点数 / N³"
            "（Δx/8 用每个采样点的精确距离；Δx/16、Δx/32 的距离由父格子里 Δx/8 的精确节点三线性插值，见正文）。散布 = 全部壁面粒子的面积比的标准差"
            "（含棱和角附近的）。线的 0.49 % = 以前各次统一体积的 |差| 里最大的。", ""] + prism_lines + [
        "", "3-D 正六棱柱静水（规则 6 的壁面），`hydrostatic.py` 到 t = 10，本机 1 号卡。"])
    decision = {"two_dimensional": {"box_cylinder": verdicts.get("box_cylinder"),
                                    "default_local": bool(verdicts.get("box_cylinder"))},
                "three_dimensional": {"cube": verdicts.get("cube"), "prism": verdicts.get("prism"),
                                      "default_local": bool(verdicts.get("cube") and verdicts.get("prism"))}}
    print(json.dumps(decision, indent=1, ensure_ascii=False), flush=True)
    save("volume.json", {"rows": record, "verdicts": verdicts, "decision": decision})
    return 0


# ------------------------------------------------------------------------------------------------ 6 the long runs
LONG_RUNS = (("第七轮的那次（远端，跑到 t = 200）", ROUND7 / "remote" / "couette" / "r10_cfl0p15_long"),
             ("本轮，远端", ROUND / "remote" / "couette" / "r10_cfl0p15_long_remote"),
             ("本轮，本机 1 号卡", ROUND / "couette_long" / "r10_cfl0p15_long_local"))


def long_runs_table(arguments) -> int:
    """Section 6: Taylor-Couette R1/h = 10 at CFL 0.15 with the default settings to t = 120, three runs (round 7's and
    this round's remote and local repeats): the v_theta error and the torque error of every 20 time units."""
    from experiment.wall_crossing import thesis_check
    keys = ("velocity", "count", "exact_velocity", "radius", "inverse_radius")
    blocks = [(start, start + 20) for start in range(0, 120, 20)]
    lines = ["| 运行 | Δt | " + " | ".join(f"t = {first}–{last}：e × 10⁴ / 力矩误差 %" for first, last in blocks) + " |",
             "|---|---|" + "---|" * len(blocks)]
    record = {}
    for label, directory in LONG_RUNS:
        if not (directory / "windows.npz").exists():
            lines.append(f"| {label} | 没跑完 |" + " |" * (len(blocks) + 1))
            continue
        data = np.load(directory / "windows.npz")
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        length = float(data["length"])
        edges = data["edges"]
        total = min(int(round(summary["time"] / length)), data["samples"].size)
        windows = [{key: data[key][index] for key in keys} for index in range(total)]
        per = int(round(20.0 / length))
        cells, entry = [], []
        for index in range(len(blocks)):
            part = windows[index * per:(index + 1) * per]
            measures = thesis_check.window_measures({key: sum(window[key] for window in part) for key in keys}, edges)
            entry.append({"velocity": measures["velocity"], "torque": measures["torque"]})
            cells.append(f"{1e4 * measures['velocity']:.2f} / {100 * measures['torque']:+.3f}")
        record[directory.name] = {"label": label, "timestep": summary["timestep"], "time": summary["time"],
                                  "blocks": entry}
        lines.append(f"| {label} | {summary['timestep']:.3e} | " + " | ".join(cells) + " |")
    write_table("long_runs.md", lines + [
        "", "2-D Taylor–Couette R₁/h = 10，CFL 0.15，默认设置（`taylor_couette_2d_r10_fitted_flush_relax` 那一组默认壁面），"
            "`taylor_couette.py --windows 5`；e = v_θ 对粒子自己所在半径处解析值的相对 L2 误差，每 20 个时间单位把窗口的和加起来再算。"])
    save("long_runs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 7 the regression
def regression_table(arguments) -> int:
    """Section 7 from logs/geometry_p2/round8/regression."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND8_STATES
    out = ROUND / "regression"
    old = ROUND7 / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对起点（408886ec 的工作树） | 相同 {spirv['identical']}（simple / adami 的 "
                     f"{spirv['identical_non_crossing']} 个在内），改 {spirv['changed']}、少 {spirv['gone']}、新 {spirv['new']}"
                     "（12 个 `_mesh_planes`） | " + ("过" if same else "**没过**") + " |")
    else:
        lines.append("| 1 | SPIR-V 对起点 | 没做 | 没判 |")
        ok = False

    def compare(first_path, second_path, only_common=False):
        first, second = np.load(first_path), np.load(second_path)
        keys = [key for key in first.files if key in second.files] if only_common else list(first.files)
        different = [key for key in keys if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        return len({key.split("|")[0] for key in keys}), len(keys), different
    final = "本轮最终的代码"
    for label, first, second, common in (
            ("以前各轮的点阵填充算例 185 个：第七轮最终的代码（32ff1723，到 408886ec 没有改 `experiment/v7`）对" + final,
             old / "dumps_final.npz", out / "dumps_final.npz", False),
            ("第五轮的 12 个新算例，同上", old / "dumps_round5_final.npz", out / "dumps_round5_final.npz", False),
            ("第六轮 30416e5 的 2 个算例（CFL 0.0375），同上", old / "dumps_first_final.npz", out / "dumps_first_final.npz", False),
            ("第六轮的 42 个新算例（网格、纹理、壁面体积实验），同上", old / "dumps_round6_final.npz",
             out / "dumps_round6_final.npz", False),
            ("第七轮的 28 个新算例，同上", old / "dumps_round7_final.npz", out / "dumps_round7_final.npz", False),
            ("本轮 A 层的算例：跑运行的 f98e9495 对" + final, out / "dumps_round8_run_a.npz",
             out / "dumps_round8_final.npz", True),
            ("本轮第 5 节和加跑的算例：跑运行的 93156c8f 对" + final, out / "dumps_round8_run_b.npz",
             out / "dumps_round8_final.npz", True)):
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
    for label, case in PHASE2_ROUND8_STATES:
        file = out / f"coverage_{label}.out"
        content = file.read_text(encoding="utf-8", errors="replace") if file.exists() else ""
        rows = [line for line in content.splitlines() if line.startswith("| |")]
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
                 + " | " + ("过" if covered else ("**没过**" if any(not passed for _, _, passed, _ in done) else "没做完")) + " |")
    write_table("regression.md", lines)
    save("regression.json", {"ok": bool(ok), "coverage": [(case, passed, finished) for _, case, passed, finished in results]})
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ a reflex edge
def reflex(arguments) -> int:
    """The limit at a reflex feature edge, on the host: a square solid (side 20 h) in the fluid, as a polyline; the
    fluid angle at its four corners is 270 degrees, the solid is the intersection of the faces' half-planes there, so
    a segment enters it at the LAST of the two planes' crossings. The unified formula takes the first. Pairs: fluid
    points on a lattice of dx outside within h, wall points on the lattice inside within h, |r_j - r_i| < h. The exact
    crossing: the segment against the square (the latest entry over the four half-planes)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils import wall_planes_v7 as planes_module
    from experiment.v7.utils.wall_mesh_surface_v7 import MeshSurface
    spacing = 0.005
    support = 4.0 * spacing
    half = 10.0 * support
    floor = 0.25 * spacing
    # the square, counter-clockwise seen from the fluid's side: the normals point out of the fluid (into the square)
    vertices = np.array([[-half, -half, 0.0], [-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0]])
    elements = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    surface = MeshSurface(dimension=2, vertices=vertices, elements=elements)
    axis = (np.arange(-70, 70) + 0.5) * spacing
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    grid = np.column_stack([grid, np.zeros(grid.shape[0])])
    sigma = surface.signed_distance(grid)
    if sigma[np.argmin(np.abs(grid).sum(axis=1))] > 0.0:
        raise RuntimeError("the square's orientation: its inside should be the solid")
    fluid = grid[(sigma > 0.0) & (sigma < support)]
    walls = grid[(sigma < 0.0) & (sigma > -support)]
    tree = cKDTree(walls[:, :2])
    neighbours = tree.query_ball_point(fluid[:, :2], support * (1.0 - 1e-9))
    counts = np.array([len(items) for items in neighbours])
    first = np.repeat(np.arange(fluid.shape[0]), counts)
    second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
    start, end = fluid[first], walls[second]
    segment = end - start
    # the exact entry into the square: the latest crossing of the four half-planes n . x <= half the start lies outside
    entry = np.zeros(first.size)
    for normal in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        outside = start[:, 0] * normal[0] + start[:, 1] * normal[1] - half           # > 0: beyond this face
        behind = half - (end[:, 0] * normal[0] + end[:, 1] * normal[1])              # > 0: the wall is inside it
        crossing = np.where(outside > 0.0, outside / np.maximum(outside + behind, 1e-300), 0.0)
        entry = np.maximum(entry, crossing)
    exact_coefficient = np.minimum(1.0 / np.maximum(entry, 1e-12), 1.0 + support / floor)
    planes = planes_module.wall_planes(surface, walls, support, 30.0)
    words, bits = planes_module.pack_planes(planes, support)
    decoded = planes_module.unpack_planes(words, bits, support, 2)
    pair_planes = {key: value[second] for key, value in decoded.items()}
    exact_sigma = surface.signed_distance(fluid)[first]
    outcome = planes_module.pair_crossing(pair_planes, segment, exact_sigma)
    unified = 1.0 + outcome["depth"] / np.maximum(outcome["phi"], floor)
    # the same planes, the last crossing where the wall has a second plane (a plane the fluid end is behind counts 0)
    along_1 = (pair_planes["normal_1"] * segment).sum(axis=1)
    along_2 = (pair_planes["normal_2"] * segment).sum(axis=1)
    fluid_1 = pair_planes["offset_1"] - along_1
    fluid_2 = pair_planes["offset_2"] - along_2
    crossing_1 = np.where(fluid_1 > 0.0, fluid_1 / np.maximum(fluid_1 - pair_planes["offset_1"], 1e-300), 0.0)
    crossing_2 = np.where(fluid_2 > 0.0, fluid_2 / np.maximum(fluid_2 - pair_planes["offset_2"], 1e-300), 0.0)
    two = pair_planes["offset_2"] < 0.0
    last = np.where(two, np.maximum(crossing_1, crossing_2), crossing_1)
    last_coefficient = np.minimum(1.0 / np.maximum(last, 1e-12), 1.0 + support / floor)
    near = (surface.feature_distance(walls, 30.0) < support)[second]
    lines = ["| 组 | 对数（占比） | 统一写法（取先到的平面）：中位数 / 95 % / 99 %；超过 10 % 的对占全部对 | 同样的平面，取后到的："
             "中位数 / 95 % / 99 %；超过 10 % 的对占全部对 |", "|---|---|---|---|"]
    record = {"pairs": int(first.size), "walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]),
              "walls_second_plane": float((planes["offset_2"] < 0.0).mean())}
    everyone = np.ones(first.size, dtype=bool)
    for label, mask in (("全部对", everyone), ("壁面粒子离凹棱不到 h", near), ("其余", ~near)):
        cells = []
        for key, coefficient in (("first", unified), ("last", last_coefficient)):
            signed = (coefficient - exact_coefficient) / exact_coefficient
            entry_statistics = round7.statistics_of(np.abs(signed), mask, signed)
            record.setdefault(label, {})[key] = entry_statistics
            cells.append(cell(entry_statistics))
        lines.append(f"| {label} | {int(mask.sum()):,}（{100.0 * mask.mean():.1f} %） | " + " | ".join(cells) + " |")
    write_table("reflex.md", lines + [
        "", f"宿主上的检查，不跑算例：流体里一块方形固体（边长 20 h，Δx = h / 4，折线网格），四个角的流体角是 270°。"
            f"流体点 {fluid.shape[0]:,} 个、壁面点 {walls.shape[0]:,} 个（都在格点上，离壁面不到 h），σ_i 取精确值。"
            "精确交点 = 线段进入方形的位置（四个半平面里最后穿过的那个）。"])
    save("reflex.json", record)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("compare")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=30_000)
    commands.add_parser("compare-tables")
    sub = commands.add_parser("verify")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=20_000)
    commands.add_parser("branches")
    commands.add_parser("reflex")
    for name in ("couette", "cavity", "cube", "rotor", "plates", "cost", "volume", "long-runs", "regression"):
        commands.add_parser(name)
    sub = commands.add_parser("registers")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "compare-tables":
        compare_tables(json.loads((CACHE / "compare.json").read_text(encoding="utf-8")))
        return 0
    return {"compare": compare, "verify": verify, "branches": branches, "reflex": reflex, "couette": couette_table,
            "cavity": cavity_table, "cube": cube_table, "rotor": rotor_table,
            "plates": plates_table, "cost": cost_table, "registers": registers, "volume": volume_table,
            "long-runs": long_runs_table, "regression": regression_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
