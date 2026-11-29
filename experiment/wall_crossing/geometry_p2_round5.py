"""
geometry_p2_round5.py - general geometry phase 2, round 5 (claude/general_geometry_phase2_report.md 第五轮, the close of
the first half): 2.1 the 2-D defaults' table, 2.2 the hexagon's 120-degree corner (a diagnosis, no fix), 2.3 the
hexagonal prism, section 4's regression table. Tables and figures in claude/general_geometry_phase2/round5/.

    python -m experiment.wall_crossing.geometry_p2_round5 defaults          2.1
    python -m experiment.wall_crossing.geometry_p2_round5 diagnosis [--evaluate] [--device 1]   2.2
    python -m experiment.wall_crossing.geometry_p2_round5 prism             2.3
    python -m experiment.wall_crossing.geometry_p2_round5 regression        section 4
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round5"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round5"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
GENERAL = REPOSITORY_ROOT / "logs" / "general_geometry"
P2 = REPOSITORY_ROOT / "logs" / "geometry_p2"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def set_font(plt) -> None:
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(name in font.name for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------------------------------------ 2.1
HEXAGON_RUNS = {"fitted": [GENERAL / "round8" / "hydrostatic" / f"hexagon_relax_r{run}" for run in (1, 2, 3)],
                "structured": [P2 / "round4" / "hydrostatic" / f"hexagon_structured_r{run}" for run in (1, 2, 3)]}


def defaults(arguments) -> int:
    from experiment.wall_crossing import general_geometry_round7 as round7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    lattice = round1.hydrostatic_group(round1.LATTICE_HYDROSTATIC["hexagon"])
    groups = {key: [round7.hydrostatic_summary(path / "summary.json") for path in paths]
              for key, paths in HEXAGON_RUNS.items()}
    lines = ["| 壁面 | 运行 | \\|v\\| 均方根 / √(gH) | \\|v\\| 最大 / √(gH) |", "|---|---|---|---|"]
    for key, label, paths in (("fitted", "`fitted` + 补洞 + `flush` + 松弛（第一期默认，第八轮）", HEXAGON_RUNS["fitted"]),
                              ("structured", "`layered` + `round` + `structured` + `flush` + 松弛（第四轮）",
                               HEXAGON_RUNS["structured"])):
        for path, run in zip(paths, groups[key]):
            lines.append(f"| {label} | `{path.name}` | {run['rms']:.3e} | {run['max']:.3e} |")
    medians = {key: {"rms": float(np.median([run["rms"] for run in runs])),
                     "max": float(np.median([run["max"] for run in runs]))} for key, runs in groups.items()}
    max_ratio = medians["structured"]["max"] / medians["fitted"]["max"]
    rms_ratio = medians["structured"]["rms"] / medians["fitted"]["rms"]
    change = max_ratio <= 1.2 and medians["structured"]["rms"] <= medians["fitted"]["rms"]
    lines += ["", "| | `fitted` 中位数 | `structured` 中位数 | `structured` ÷ `fitted` | 线 | 判读 |", "|---|---|---|---|---|---|",
              f"| 最大速度 | {medians['fitted']['max']:.3e} | {medians['structured']['max']:.3e} | {max_ratio:.3f} | ≤ 1.2 | "
              + ("满足" if max_ratio <= 1.2 else "**不满足**") + " |",
              f"| 均方根速度 | {medians['fitted']['rms']:.3e} | {medians['structured']['rms']:.3e} | {rms_ratio:.3f} | ≤ 1（不比 `fitted` 大） | "
              + ("满足" if rms_ratio <= 1.0 else "**不满足**") + " |",
              "", f"对点阵（第六轮，2 次的中位数 rms {lattice['rms_median']:.3e}、最大 {lattice['max_median']:.3e}）："
                  f"`fitted` rms {medians['fitted']['rms'] / lattice['rms_median']:.2f} 倍、最大 "
                  f"{medians['fitted']['max'] / lattice['max_median']:.2f} 倍；`structured` rms "
                  f"{medians['structured']['rms'] / lattice['rms_median']:.2f} 倍、最大 {medians['structured']['max'] / lattice['max_median']:.2f} 倍。",
              "", f"**{'改默认' if change else '不改'}**：判断标准“不比现在的默认差”= `structured` 的最大速度中位数不超过 `fitted` 的 1.2 倍，"
                  "并且均方根中位数不比 `fitted` 大。量的定义：`hydrostatic.py` 的末 1/5 段（t = 8–10），均方根 = 各次采样的粒子 |v| "
                  "均方根的时间平均，最大 = 同段采样里的最大 |v|，以 √(gH) 为单位（H = 流体沿重力方向的范围）。"]
    write_table("defaults.md", lines)
    save("defaults.json", {"medians": medians, "max_ratio": max_ratio, "rms_ratio": rms_ratio, "change": change})
    return 0


# ------------------------------------------------------------------------------------------------ 2.2 diagnosis
SPACING, SUPPORT, GRAVITY = 0.004, 0.02, 10.0
VERTICES = np.array([[-0.25, -0.4330127018922193], [0.25, -0.4330127018922193]])
REFERENCE_POINT = np.array([0.0, -0.4330127018922193])
NEAR = 4.0                       # dx: the particles near a vertex (and near the middle of the bottom)
DIAGNOSIS = ROUND / "diagnosis"
LAYOUTS = {   # key: (label, case, the max-speed ratio to the lattice (rounds 8 / p2r1 / p2r3 / p2r4), the states)
    "fitted": ("`fitted` + 补洞 + `flush` + 松弛（第一期默认）", "hydrostatic_2d_hexagon_fitted_flush_relax", 1.92,
               {"t ≈ 0.99": GENERAL / "round8/regression/box_run/box_run/state_hexagon_relax/checkpoints/c0000033000.npz"}),
    "lattice": ("`layered`，`lattice` 撒种，所有层一起松弛", "hydrostatic_2d_hexagon_layered_round", 0.48,
                {"t ≈ 0.99": P2 / "round1/regression/box_run/box_run/state_p2_hexagon_round/checkpoints/c0000033000.npz"}),
    "poisson": ("`layered`，`poisson` 撒种", "hydrostatic_2d_hexagon_layered_poisson", 1.68,
                {"t ≈ 0.99": P2 / "round3/regression/box_run/box_run/state_p2r3_hexagon_poisson/checkpoints/c0000033000.npz"}),
    "structured": ("`layered`，`structured`", "hydrostatic_2d_hexagon_layered_structured", 2.03,
                   {"t ≈ 0.99": P2 / "round4/regression/box_run/box_run/state_p2r4_hexagon_structured/checkpoints/c0000033000.npz"}),
}
LATE_STATE = "t = 9.9"


def late_state(key: str) -> pathlib.Path:
    return DIAGNOSIS / "box_run" / f"hexagon_{key}" / "checkpoints" / "c0000330000.npz"


def kernel_gradient_factor(distance: np.ndarray, support: float) -> np.ndarray:
    """dW/dr / r of the 2-D Wendland C4 kernel (round6.kernel): W = 9 / (pi h^2) (1 - q)^6 (35/3 q^2 + 6 q + 1),
    dW/dr = -(9 / (pi h^3)) (56/3) q (5 q + 1) (1 - q)^5; grad_i W_ij = dW/dr (x_i - x_j) / r."""
    q = np.minimum(distance / support, 1.0)
    derivative = -(9.0 / (math.pi * support ** 3)) * (56.0 / 3.0) * q * (5.0 * q + 1.0) * (1.0 - q) ** 5
    return derivative / np.maximum(distance, 1e-30)


def asymmetry(fluid: np.ndarray, fluid_volume: np.ndarray, walls: np.ndarray, wall_volume: np.ndarray,
              rows: np.ndarray) -> dict:
    """b_i = h sum_j V_j grad_i W_ij over every neighbour, and its fluid and wall parts, for the fluid rows."""
    from scipy.spatial import cKDTree
    out = {}
    for label, others, volume in (("fluid", fluid, fluid_volume), ("wall", walls, wall_volume)):
        tree = cKDTree(others)
        total = np.zeros((rows.size, 2))
        for slot, row in enumerate(rows):
            near = np.asarray(tree.query_ball_point(fluid[row], SUPPORT), dtype=np.int64)
            difference = fluid[row] - others[near]
            distance = np.sqrt((difference ** 2).sum(axis=1))
            keep = distance > 1e-12
            factor = kernel_gradient_factor(distance[keep], SUPPORT)
            total[slot] = SUPPORT * (volume[near][keep, None] * factor[:, None] * difference[keep]).sum(axis=0)
        out[label] = total
    out["all"] = out["fluid"] + out["wall"]
    return out


def evaluate_state(key: str, label: str, state: pathlib.Path, device: int) -> pathlib.Path:
    """frozen_evaluate.py (this checkout's solver) on one state: acceleration, shift, kernel sum of every fluid row."""
    out = DIAGNOSIS / "evaluate" / f"{key}_{label.replace(' ', '').replace('≈', '').replace('=', '')}.npz"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    case = CASES / LAYOUTS[key][1] / "case.yaml"
    command = [sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"), "--repo",
               str(REPOSITORY_ROOT), "--case", str(case), "--state", str(state), "--device", str(device), "--out", str(out),
               "--sort-voxel-lists"]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError(f"frozen_evaluate {key} {label}: {completed.stdout[-1500:]} {completed.stderr[-1500:]}")
    return out


def walls_of(key: str) -> tuple:
    """(wall positions (W, 2), volumes (W,)) of a layout's case (the loader's wall store)."""
    cached = CACHE / f"walls_{key}.npz"
    if cached.exists():
        with np.load(cached) as archive:
            return archive["positions"], archive["volumes"]
    import contextlib
    import io
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    with contextlib.redirect_stdout(io.StringIO()):
        case = load_case_v7(CASES / LAYOUTS[key][1] / "case.yaml")
    positions = case.wall_source.positions[:, :2].astype(np.float64)
    volumes = case.wall_source.volumes.astype(np.float64)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cached, positions=positions, volumes=volumes)
    return positions, volumes


def diagnosis(arguments) -> int:
    rows, record = [], {}
    for key, (label, case, ratio, states) in LAYOUTS.items():
        walls, wall_volume = walls_of(key)
        all_states = dict(states)
        if late_state(key).exists():
            all_states[LATE_STATE] = late_state(key)
        for moment, state in all_states.items():
            with np.load(state) as archive:
                fluid = archive["position_voxel_id"][:, :2].astype(np.float64)
                mass = archive["velocity_mass"][:, 3].astype(np.float64)
                velocity = archive["velocity_mass"][:, :2].astype(np.float64)
                density = archive["density_pressure"][:, 0].astype(np.float64) + float(archive["_stored_density_offset"])
                material = archive["material"]
            keep = material == 0
            fluid, mass, velocity, density = fluid[keep], mass[keep], velocity[keep], density[keep]
            volume = mass / density
            near_vertex = np.min(np.linalg.norm(fluid[:, None, :] - VERTICES[None, :, :], axis=2), axis=1) < NEAR * SPACING
            near_middle = np.linalg.norm(fluid - REFERENCE_POINT, axis=1) < NEAR * SPACING
            entry = {"layout": key, "moment": moment, "near_vertex": int(near_vertex.sum()),
                     "near_middle": int(near_middle.sum())}
            for part, mask in (("vertex", near_vertex), ("middle", near_middle)):
                selected = np.flatnonzero(mask)
                b = asymmetry(fluid, volume, walls, wall_volume, selected)
                for component in ("all", "fluid", "wall"):
                    magnitude = np.linalg.norm(b[component], axis=1)
                    entry[f"b_{component}_{part}_max"] = float(magnitude.max())
                    entry[f"b_{component}_{part}_rms"] = float(np.sqrt((magnitude ** 2).mean()))
                entry[f"speed_{part}_max"] = float(np.linalg.norm(velocity[selected], axis=1).max())
            if arguments.evaluate:
                evaluation = np.load(evaluate_state(key, moment, state, arguments.device))
                acceleration = evaluation["acceleration"][:, :2].astype(np.float64)
                shift = evaluation["shift"][:, :2].astype(np.float64)
                positions = evaluation["positions"][:, :2].astype(np.float64)
                index = evaluation["row"] if "row" in evaluation.files else np.arange(positions.shape[0])
                with np.load(state) as archive:
                    state_material = archive["material"]
                    state_velocity = archive["velocity_mass"][:, :2].astype(np.float64)
                fluid_rows = state_material[index] == 0
                acceleration, shift, positions = acceleration[fluid_rows], shift[fluid_rows], positions[fluid_rows]
                row_velocity = state_velocity[index][fluid_rows]
                vertex_rows = np.min(np.linalg.norm(positions[:, None, :] - VERTICES[None, :, :], axis=2), axis=1) < NEAR * SPACING
                middle_rows = np.linalg.norm(positions - REFERENCE_POINT, axis=1) < NEAR * SPACING
                timestep = 0.15 * SUPPORT / 100.0
                for part, mask in (("vertex", vertex_rows), ("middle", middle_rows)):
                    magnitude = np.linalg.norm(acceleration[mask], axis=1) / GRAVITY
                    entry[f"a_{part}_max"] = float(magnitude.max())
                    entry[f"a_{part}_rms"] = float(np.sqrt((magnitude ** 2).mean()))
                    shift_length = np.linalg.norm(shift[mask], axis=1)
                    drift = np.linalg.norm(row_velocity[mask], axis=1) * timestep
                    entry[f"shift_{part}_max_dx"] = float(shift_length.max() / SPACING)
                    entry[f"shift_over_drift_{part}_median"] = float(np.median(shift_length / np.maximum(drift, 1e-30)))
                    fastest = int(np.argmax(np.linalg.norm(row_velocity[mask], axis=1)))
                    entry[f"fastest_{part}_shift_over_drift"] = float(shift_length[fastest] / max(drift[fastest], 1e-30))
            rows.append(entry)
            record[f"{key}|{moment}"] = entry
            print(key, moment, {name: value for name, value in entry.items() if name.startswith(("a_", "b_all", "shift"))},
                  flush=True)
    save("diagnosis.json", record)
    diagnosis_table(record)
    return 0


def diagnosis_table(record: dict) -> None:
    lines = ["| 排布 | 状态 | 最大速度 ÷ 点阵（t = 8–10） | \\|a\\|/g 最大（顶点旁；底边中段） | \\|a\\|/g 均方根（顶点旁；中段） | "
             "\\|b\\| 最大（顶点旁：全部 = 流体 + 壁面） | \\|b\\| 均方根（顶点旁；中段） | 每步位移修正 / (\\|v\\| Δt) 中位数（顶点旁；中段） |",
             "|---|---|---|---|---|---|---|---|"]
    for key, (label, case, ratio, states) in LAYOUTS.items():
        for name, entry in record.items():
            if entry["layout"] != key:
                continue
            accel = (f"{entry['a_vertex_max']:.2e}；{entry['a_middle_max']:.2e}" if "a_vertex_max" in entry else "没算")
            accel_rms = (f"{entry['a_vertex_rms']:.2e}；{entry['a_middle_rms']:.2e}" if "a_vertex_rms" in entry else "")
            shift = (f"{entry['shift_over_drift_vertex_median']:.2g}；{entry['shift_over_drift_middle_median']:.2g}"
                     if "shift_over_drift_vertex_median" in entry else "")
            lines.append(f"| {label} | {entry['moment']} | {ratio:.2f} | {accel} | {accel_rms} | "
                         f"{entry['b_all_vertex_max']:.3f}（流体 {entry['b_fluid_vertex_max']:.3f}，壁面 {entry['b_wall_vertex_max']:.3f}） | "
                         f"{entry['b_all_vertex_rms']:.3f}；{entry['b_all_middle_rms']:.3f} | {shift} |")
    write_table("diagnosis.md", lines + [
        "", f"顶点旁 = 离下面两个 120° 顶点 (±0.25, −0.433) {NEAR:g}Δx 以内的流体粒子；中段 = 离底边中点 (0, −0.433) {NEAR:g}Δx 以内。"
            "a = `frozen_evaluate.py` 在保存的状态上算一次的合加速度（压力 + 粘性 + 重力），静水平衡时应为零。"
            "b_i = h Σ_j V_j ∇W_ij（未修正的核梯度，Wendland C4，全部邻居；流体 V = m/ρ，壁面 V = 壁面记录的体积），排列均匀时为零。"
            "每步位移修正 = 同一次计算的 shift，与该粒子 |v| Δt 之比。"])


def initial_asymmetry(case_name: str) -> dict:
    """b_i = h sum_j V_j grad_i W_ij (as asymmetry) at generation: the loaded case's fluid (after flush and the fluid
    relaxation) and walls, no time step; the fluid particles within NEAR dx of a vertex of the boundary
    (wall_layers_v7.structured_boundary; 2-D) and every fluid particle closer than h to the wall. V of the fluid = the
    walls' calibrated volume (the flush factor f ~ 1.0002 is left out). 2.2's measure as a generation check (report
    only)."""
    import contextlib
    import io
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.wall_geometry_v7 import signed_distance
    from experiment.v7.utils.wall_layers_v7 import AnalyticRegion, structured_boundary
    from experiment.wall_crossing import general_geometry_round6 as round6
    with contextlib.redirect_stdout(io.StringIO()):
        case = load_case_v7(CASES / case_name / "case.yaml")
    fluid = case.initial.positions[:, :2].astype(np.float64)
    walls = case.wall_source.positions[:, :2].astype(np.float64)
    wall_volume = case.wall_source.volumes.astype(np.float64)
    fluid_volume = np.full(fluid.shape[0], float(np.median(wall_volume)))
    geometry, support, spacing, dimension = round6.load_geometry(case_name)
    fill = geometry.lattice_fill
    region = AnalyticRegion(geometry, fill.extent_lower, fill.extent_upper, support, spacing)
    _, vertices = structured_boundary(region)
    points = np.array([vertex[:2] for vertex in vertices]) if vertices else np.zeros((0, 2))
    out = {"case": case_name}
    sigma = signed_distance(geometry, np.column_stack([fluid, np.zeros(fluid.shape[0])]), reach=region.reach,
                            scale=region.scale)
    masks = {"near_wall": sigma < support}
    if points.size:
        masks["vertex"] = np.min(np.linalg.norm(fluid[:, None, :] - points[None, :, :], axis=2), axis=1) < NEAR * spacing
    for part, mask in masks.items():
        rows = np.flatnonzero(mask)
        b = asymmetry(fluid, fluid_volume, walls, wall_volume, rows)["all"]
        magnitude = np.linalg.norm(b, axis=1)
        out[f"{part}_max"] = float(magnitude.max())
        out[f"{part}_rms"] = float(np.sqrt((magnitude ** 2).mean()))
        out[f"{part}_count"] = int(rows.size)
    return out


def asymmetry_table(arguments) -> int:
    """The four hexagon layouts at generation (t = 0)."""
    lines = ["| 排布 | 最大速度 ÷ 点阵（t = 8–10） | 生成时 \\|b\\| 最大（顶点旁 4Δx） | 均方根（顶点旁） | 离墙 h 以内的流体：最大 / 均方根 |",
             "|---|---|---|---|---|"]
    record = {}
    for key, (label, case, ratio, states) in LAYOUTS.items():
        entry = initial_asymmetry(case)
        record[key] = entry
        lines.append(f"| {label} | {ratio:.2f} | {entry['vertex_max']:.3f} | {entry['vertex_rms']:.3f} | "
                     f"{entry['near_wall_max']:.3f} / {entry['near_wall_rms']:.3f} |")
    write_table("asymmetry_initial.md", lines + [
        "", "生成时 = 加载算例（`flush` 和开跑前的流体松弛之后），不推进时间；b 的定义同 `diagnosis.md`，流体体积取壁面的标定体积。"])
    save("asymmetry_initial.json", record)
    return 0


def trajectory(arguments) -> int:
    """2.2 item 3: the fastest fluid particle near a bottom vertex in the last frame (t ~ 10), traced back through the
    frames (every 0.03 from t = 8) by its nearest particle in the previous frame (accepted within 0.5 dx: a particle
    moves ~0.2 dx per frame, its neighbours are ~1 dx away); its speed, how it moves (net displacement over path
    length, the direction of its mean velocity against the vertex's bisector) and how bursty the speed is."""
    from scipy.spatial import cKDTree
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_font(plt)
    record, lines = {}, ["| 排布 | 顶点 | 末帧最快的粒子（t ≈ 10）\\|v\\| / √(gH) | 跟踪的帧数 | t = 8–10 的 \\|v\\|：最大 / 中位数 | "
                         "实际路程 / Δx | ∫\\|v\\|dt / Δx | 离顶点（初 → 末，Δx） | 平均速度方向（对角平分线，度） | 速度方向翻转次数 |",
                         "|---|---|---|---|---|---|---|---|---|---|"]
    figure_, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    colours = {"fitted": "#1f3b73", "lattice": "#2a9d8f", "poisson": "#e76f51", "structured": "#8e5ea2"}
    scale = math.sqrt(GRAVITY * 0.8660254037844386)
    rows = []
    for key, (label, case, ratio, states) in LAYOUTS.items():
        frames = sorted((DIAGNOSIS / "box_run" / f"hexagon_{key}" / "frames").glob("f*.npz"), key=lambda path: int(path.stem[1:]))
        if not frames:
            lines.append(f"| {label} | | 没跑完 | | | | | | |")
            continue
        data = []
        for path in frames:
            with np.load(path) as archive:
                data.append((float(archive["time"]), archive["positions"][:, :2].astype(np.float64),
                             archive["velocities"][:, :2].astype(np.float64)))
        time, positions, velocities = data[-1]
        distance_to_vertex = np.linalg.norm(positions[:, None, :] - VERTICES[None, :, :], axis=2)
        near = np.min(distance_to_vertex, axis=1) < NEAR * SPACING
        candidates = np.flatnonzero(near)
        start = candidates[int(np.argmax(np.linalg.norm(velocities[candidates], axis=1)))]
        vertex = int(np.argmin(distance_to_vertex[start]))
        track = [(time, positions[start], velocities[start])]
        current = positions[start]
        for moment, frame_positions, frame_velocities in reversed(data[:-1]):
            distance, index = cKDTree(frame_positions).query(current)
            if distance > 0.5 * SPACING:
                break
            current = frame_positions[index]
            track.append((moment, current, frame_velocities[index]))
        track.reverse()
        times = np.array([entry[0] for entry in track])
        points = np.array([entry[1] for entry in track])
        speeds_vectors = np.array([entry[2] for entry in track])
        speeds = np.linalg.norm(speeds_vectors, axis=1)
        path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        net = float(np.linalg.norm(points[-1] - points[0]))
        # the bisector into the fluid at the bottom vertices: from the vertex towards the centre
        bisector = -VERTICES[vertex] / np.linalg.norm(VERTICES[vertex])
        mean_velocity = speeds_vectors.mean(axis=0)
        angle = math.degrees(math.atan2(bisector[0] * mean_velocity[1] - bisector[1] * mean_velocity[0],
                                        float(bisector @ mean_velocity)))
        projected = speeds_vectors @ (mean_velocity / max(np.linalg.norm(mean_velocity), 1e-30))
        reversals = int((np.diff(np.sign(projected)) != 0).sum())
        drift = float(np.trapezoid(speeds, times))
        entry = {"vertex": VERTICES[vertex].tolist(), "final_speed": float(speeds[-1] / scale), "frames": len(track),
                 "speed_max_over_median": float(speeds.max() / np.median(speeds)), "net_over_path": net / max(path, 1e-30),
                 "path_dx": path / SPACING, "drift_dx": drift / SPACING,
                 "distance_first_dx": float(np.linalg.norm(points[0] - VERTICES[vertex]) / SPACING),
                 "distance_last_dx": float(np.linalg.norm(points[-1] - VERTICES[vertex]) / SPACING),
                 "mean_direction_degrees": angle, "reversals": reversals}
        record[key] = entry
        lines.append(f"| {label} | ({VERTICES[vertex][0]:+.2f}, −0.433) | {entry['final_speed']:.2e} | {len(track)} | "
                     f"{entry['speed_max_over_median']:.2f} | {entry['path_dx']:.3f} | {entry['drift_dx']:.1f} | "
                     f"{entry['distance_first_dx']:.2f} → {entry['distance_last_dx']:.2f} | {angle:+.0f} | {reversals} |")
        axes[0].plot(times, speeds / scale, color=colours[key], linewidth=1.0, label=label.replace("`", ""))
        relative = (points - VERTICES[vertex]) / SPACING
        axes[1].plot(relative[:, 0] * (1 if vertex == 1 else -1), relative[:, 1], color=colours[key], linewidth=1.0,
                     marker="o", markersize=1.5)
        for moment, point, speed in zip(times, points, speeds):
            rows.append(f"{key},{moment:.4f},{point[0]:.6f},{point[1]:.6f},{speed:.6e}")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("|v| / √(gH)")
    axes[0].set_title("末帧最快的近顶点粒子：速度随时间", fontsize=10)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xlabel("沿底边离顶点 / Δx（右顶点的方向）")
    axes[1].set_ylabel("离底边 / Δx")
    axes[1].set_title("它的轨迹（t = 8–10）", fontsize=10)
    axes[1].set_aspect("equal")
    for axis in axes:
        axis.grid(color="#e6e6e6", linewidth=0.5)
    figure_.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "hexagon_fastest.png", dpi=160)
    (FIGURES / "hexagon_fastest.csv").write_text("layout,time,x,y,speed\n" + "\n".join(rows) + "\n", encoding="utf-8",
                                                 newline="\n")
    # the shift against the velocity of the five fastest particles near a vertex in the t = 9.9 state (frozen_evaluate)
    lines += ["", "| 排布 | t = 9.9 时离顶点 4Δx 内最快的 5 个粒子：\\|v\\|（m/s） | \\|位移修正\\| / (\\|v\\| Δt) | cos(v, 位移修正) | \\|a\\|/g |",
              "|---|---|---|---|---|"]
    timestep = 0.15 * SUPPORT / 100.0
    for key, (label, case, ratio, states) in LAYOUTS.items():
        evaluated = DIAGNOSIS / "evaluate" / f"{key}_t9.9.npz"
        if not evaluated.exists() or not late_state(key).exists():
            continue
        with np.load(evaluated) as evaluation, np.load(late_state(key)) as state:
            index = evaluation["row"] if "row" in evaluation.files else np.arange(evaluation["positions"].shape[0])
            fluid = state["material"][index] == 0
            positions = evaluation["positions"][:, :2][fluid].astype(np.float64)
            shift = evaluation["shift"][:, :2][fluid].astype(np.float64)
            acceleration = evaluation["acceleration"][:, :2][fluid].astype(np.float64)
            velocity = state["velocity_mass"][:, :2][index][fluid].astype(np.float64)
        near = np.flatnonzero(np.min(np.linalg.norm(positions[:, None, :] - VERTICES[None, :, :], axis=2), axis=1)
                              < NEAR * SPACING)
        fastest = near[np.argsort(np.linalg.norm(velocity[near], axis=1))[::-1][:5]]
        speed = np.linalg.norm(velocity[fastest], axis=1)
        shift_length = np.linalg.norm(shift[fastest], axis=1)
        cosine = (velocity[fastest] * shift[fastest]).sum(axis=1) / np.maximum(speed * shift_length, 1e-30)
        record[key]["shift_against_velocity"] = {"speed": speed.tolist(), "ratio": (shift_length / (speed * timestep)).tolist(),
                                                 "cosine": cosine.tolist()}
        lines.append(f"| {label} | " + "、".join(f"{value:.4f}" for value in speed) + " | "
                     + "、".join(f"{value:.2f}" for value in shift_length / (speed * timestep)) + " | "
                     + "、".join(f"{value:+.3f}" for value in cosine) + " | "
                     + "、".join(f"{value:.1e}" for value in np.linalg.norm(acceleration[fastest], axis=1) / GRAVITY) + " |")
    write_table("trajectory.md", lines + [
        "", "`box_run.py` 各跑 1 次到 t = 10（本轮，冻结的工作树），t = 8 起每 0.03 存一帧流体。末帧里离下面两个顶点 4Δx 以内最快的"
            "粒子，逐帧往回找它（上一帧里离它最近、且不超过 0.5Δx 的粒子）。平均速度方向：对“从顶点指向六边形中心”的角平分线，"
            "逆时针为正；翻转次数 = 速度在平均方向上的投影变号的次数。"])
    save("trajectory.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 2.3 prism
PRISM_GROUPS = {
    "rule6": ("规则 6：`layered` + `round` + `poisson` + 按层松弛 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_default`）",
              # this machine's two (card 1; prism_rule6_local_r2 = a first try on card 0 refused by the uuid check) and
              # the remote chain's two
              [ROUND / "local_prism" / "hydrostatic" / "prism_rule6_local_r1",
               ROUND / "local_prism" / "hydrostatic" / "prism_rule6_local_r2b",
               ROUND / "remote" / "hydrostatic" / "prism_rule6_r1", ROUND / "remote" / "hydrostatic" / "prism_rule6_r2"]),
    "lattice": ("点阵 + `standoff`，不松弛（`hydrostatic_3d_hexagonal_prism`，对照）",
                [ROUND / "remote" / "hydrostatic" / "prism_lattice_r1",
                 ROUND / "local_prism" / "hydrostatic" / "prism_lattice_local"]),
    "fitted": ("规则 2 的壁面：`fitted` + 补洞 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_fitted_flush_relax`，加跑）",
               [ROUND / "local_prism" / "hydrostatic" / "prism_fitted_r1", ROUND / "local_prism" / "hydrostatic" / "prism_fitted_r2"]),
}


def prism(arguments) -> int:
    """2.3: the hexagonal prism (hydrostatic.py to t = 10); the line: no particle lost and the rms median <= 1.2 x the
    lattice control's."""
    lines = ["| 壁面 | 运行 | 在哪跑 | 到 t | 粒子 | \\|v\\| 最大 / √(gH)（t = 8–10） | \\|v\\| 均方根 / √(gH) | 压力水平 / ρgH | "
             "压力误差均方根 / ρgH（去掉水平） | 离墙最小 / Δx | 回退（梯度 / 修正） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for key, (label, paths) in PRISM_GROUPS.items():
        runs = []
        for path in paths:
            summary_path = path / "summary.json"
            if not summary_path.exists():
                # the remote lattice control: hydrostatic.py's pressure fit raised on the blown-up (non-finite) sample,
                # so no summary; its last volume-constraint record says how far it got
                records = path / "volume_constraint.jsonl"
                if records.exists() and records.read_text(encoding="utf-8").strip():
                    last = json.loads(records.read_text(encoding="utf-8").strip().splitlines()[-1])
                    where = "远端" if "remote" in path.parts else "本机 1 号卡"
                    lines.append(f"| {label} | `{path.name}` | {where} | **崩**（最后一次体积约束记录 t = {last['time']:.2f}，"
                                 f"下一次采样时 `hydrostatic.py` 的压力拟合报 SVD 不收敛，应是状态已非有限，没写 summary） | — | — | — | — | — | — | — |")
                    runs.append({"name": path.name, "failed": "crashed", "time": last["time"], "alive": 0,
                                 "particles": 1})
                else:
                    lines.append(f"| {label} | `{path.name}` | | 没跑完 | | | | | | | |")
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            where = "远端" if "remote" in path.parts else "本机 1 号卡"
            whole, final, fifth = summary["whole_run"], summary["final"], summary.get("last_fifth") or {}
            run = {"name": path.name, "time": summary["time"], "failed": summary.get("failed"),
                   "alive": summary["alive_at_last_sample"], "particles": summary["particles"],
                   "max": fifth.get("speed_maximum_over_scale"), "rms": fifth.get("speed_root_mean_square_over_scale"),
                   "level": final.get("pressure_level_over_scale"),
                   "pressure": final.get("pressure_error_root_mean_square_over_scale"),
                   "wall": whole.get("wall_distance_minimum_over_spacing"),
                   "fallbacks": (whole.get("gradient_fallbacks"), whole.get("correction_fallbacks"))}
            runs.append(run)
            if run["failed"]:
                lines.append(f"| {label} | `{run['name']}` | {where} | **{run['time']:.2f} 时失败** | **{run['alive']:,} / "
                             f"{run['particles']:,}** | — | — | — | — | {run['wall']:+.3f} | {run['fallbacks'][0]:,} / "
                             f"{run['fallbacks'][1]:,} |")
            else:
                lines.append(f"| {label} | `{run['name']}` | {where} | {run['time']:.2f} | {run['alive']:,} / {run['particles']:,} | "
                             f"{run['max']:.2e} | {run['rms']:.2e} | {run['level']:+.3f} | {run['pressure']:.2e} | "
                             f"{run['wall']:+.3f} | {run['fallbacks'][0]} / {run['fallbacks'][1]} |")
        record[key] = runs

    def finished(key):
        return [run for run in record.get(key, []) if not run["failed"] and run["alive"] == run["particles"]]

    rule6 = finished("rule6")
    verdict = {"rule6_runs": len(record.get("rule6", [])), "rule6_without_loss": len(rule6)}
    for key in ("lattice", "fitted"):
        reference = finished(key)
        if rule6 and reference:
            verdict[f"rms_over_{key}"] = float(np.median([run["rms"] for run in rule6])
                                               / np.median([run["rms"] for run in reference]))
            verdict[f"max_over_{key}"] = float(np.median([run["max"] for run in rule6])
                                               / np.median([run["max"] for run in reference]))
    notes = ["", "到 t = 10（`hydrostatic.py run --time 10`），量的定义同论文核对 3.3（末 1/5 段，单位 √(gH)，H = 流体的外包盒沿重力方向的范围）。",
             f"规则 6：{verdict['rule6_without_loss']} / {verdict['rule6_runs']} 次不丢粒子。"]
    for key, name in (("lattice", "点阵"), ("fitted", "规则 2 的 `fitted`")):
        if f"rms_over_{key}" in verdict:
            notes.append(f"规则 6 ÷ {name}（中位数）：均方根 {verdict[f'rms_over_{key}']:.2f}，最大 {verdict[f'max_over_{key}']:.2f}。")
        elif not finished(key):
            notes.append(f"规则 6 ÷ {name}：没有可比的运行（{name}没有一次跑完不丢粒子）。")
        else:
            notes.append(f"规则 6 ÷ {name}：规则 6 还没有跑完不丢粒子的运行。")
    write_table("prism.md", lines + notes)
    save("prism.json", {"runs": record, "verdict": verdict})
    return 0


# ------------------------------------------------------------------------------------------------ section 4
def regression(arguments) -> int:
    """Section 4 items 1-4 from logs/geometry_p2/round5/regression."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND5_STATES
    out = ROUND / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["new"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对 f1c9d93 | 相同 {spirv['identical']}（simple / adami 的 {spirv['identical_non_crossing']} 个在内），"
                     f"改 {spirv['changed']}、新 {spirv['new']}、少 {spirv['gone']} | " + ("过" if same else "**没过**") + " |")
    if (out / "dumps_base.npz").exists() and (out / "dumps_final.npz").exists():
        first, second = np.load(out / "dumps_base.npz"), np.load(out / "dumps_final.npz")
        different = [key for key in first.files if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        extra = sorted(set(second.files) - set(first.files))
        cases = len({key.split("|")[0] for key in first.files})
        passed = not different and not extra
        ok &= passed
        lines.append(f"| 2 | 以前各轮的点阵填充算例 {cases} 个（第四轮的 172 个 + 第四轮新加的 13 个；其中 17 个本轮写上了旧值；"
                     "旧值的写入在 20e9103，所以基准 f1c9d93 加载的是没写旧值的文件，比较的是“新默认 + 旧值”与“旧默认”），"
                     f"基准 f1c9d93 与 {arguments.commit} 各加载一次 | {len(first.files):,} 个数组，逐字节相同 "
                     f"{len(first.files) - len(different):,}，不同 {len(different)}" + (f"：{', '.join(different[:6])}" if different else "")
                     + " | " + ("过" if passed else "**没过**") + " |")
    if (out / "dumps_round5_run.npz").exists() and (out / "dumps_round5_final.npz").exists():
        first, second = np.load(out / "dumps_round5_run.npz"), np.load(out / "dumps_round5_final.npz")
        different = [key for key in first.files if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        extra = sorted(set(second.files) - set(first.files))
        cases = len({key.split("|")[0] for key in first.files})
        passed = not different and not extra
        ok &= passed
        lines.append(f"| 2 | 本轮的 {cases} 个新算例（加载器的输出），跑实验的 20e9103 与 {arguments.commit} 各加载一次 | "
                     f"{len(first.files):,} 个数组，逐字节相同 {len(first.files) - len(different):,}，不同 {len(different)}"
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
    for label, case, _ in PHASE2_ROUND5_STATES:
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
        f"`{case}` {'过' if passed else ('**没过**' if present else '没跑')}" for _, case, passed, present in results)
        + "。自由面的两个新算例（`free_surface_box_simple_dambreak_*`）是 simple 壁面，没有 crossing 的墙，不做（同第二期第一轮）。"])
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("defaults")
    regression_parser = commands.add_parser("regression")
    regression_parser.add_argument("--commit", default="the final commit")
    commands.add_parser("trajectory")
    commands.add_parser("asymmetry")
    commands.add_parser("prism")
    sub = commands.add_parser("diagnosis")
    sub.add_argument("--evaluate", action="store_true", help="also run frozen_evaluate on every state")
    sub.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"defaults": defaults, "diagnosis": diagnosis, "trajectory": trajectory,
            "asymmetry": asymmetry_table, "prism": prism, "regression": regression}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
