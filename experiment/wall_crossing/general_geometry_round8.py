"""
general_geometry_round8.py - round 8 of claude/general_geometry_report.md (第八轮): lattice_fill.fluid_relax (the flush
fluid relaxed by the solver's PST before the run) and the fitted walls' tie tolerance. Tables in
claude/general_geometry/round8/tables/, figures and their data in claude/general_geometry/round8/.

    python -m experiment.wall_crossing.general_geometry_round8 relax        3.1: the relaxation itself (no time step)
    python -m experiment.wall_crossing.general_geometry_round8 tie          2.1: N = 70 with the tie tolerance only
    python -m experiment.wall_crossing.general_geometry_round8 hydrostatic  3.2
    python -m experiment.wall_crossing.general_geometry_round8 cube         3.3
    python -m experiment.wall_crossing.general_geometry_round8 cavity       3.4
    python -m experiment.wall_crossing.general_geometry_round8 couette      3.5
    python -m experiment.wall_crossing.general_geometry_round8 smoke        3.6
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import general_geometry_round6 as round6          # noqa: E402
from experiment.wall_crossing import general_geometry_round7 as round7          # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "general_geometry" / "round8"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round8"
TABLES = FIGURES / "tables"
ROUND6 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round6"
ROUND7 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round7"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


# ------------------------------------------------------------------------------------------------ 3.1 the relaxation
# label -> (case with lattice_fill, made fitted + flush here)
RELAX_GEOMETRIES = {
    "轴对齐方腔，250²（对照）": "cavity_2d_n250_box_lattice",
    "正六边形": "hydrostatic_2d_hexagon",
    "正三角形": "hydrostatic_2d_triangle",
    "旋转方腔 30°，250²": "cavity_2d_n250_rot30_walls_smooth_lid",
    "圆，流体在内": "hydrostatic_2d_circle",
    "盒中圆柱": "hydrostatic_2d_box_cylinder",
    "Taylor–Couette 环形，R1/h = 10": "taylor_couette_2d_r10",
    "Taylor–Couette 环形，R1/h = 20": "taylor_couette_2d_r20",
    "旋转方腔 30°，500²": "cavity_2d_n500_rot30_walls_smooth_lid",
    "3-D 旋转立方体 N = 50": "cavity3d_n50_rot30_walls",
    "3-D 旋转立方体 N = 70": "cavity3d_n70_rot30_walls",
    "3-D 圆柱加端板（Taylor–Couette）": "taylor_couette_3d",
    "3-D 旋转立方体 N = 100（只计时）": "cavity3d_n100_rot30_walls",
}


def first_layer(geometry, positions: np.ndarray, spacing: float) -> dict:
    from experiment.v7.utils.wall_geometry_v7 import membership
    sigma = membership(geometry, positions).min(axis=1) / spacing
    near = sigma < 1.0
    return {"minimum": float(sigma.min()), "p5": float(np.percentile(sigma[near], 5)), "mean": float(sigma[near].mean()),
            "count": int(near.sum()), "below_quarter": int((sigma < 0.25).sum())}


def relax_one(case: str, device: int) -> dict:
    from experiment.v7.utils.case_loader_v7 import _calibrate_particle_volume
    from experiment.v7.utils.fluid_relax_v7 import relax
    from experiment.v7.utils.wall_geometry_v7 import fluid_fill_factor, lattice_fill
    import yaml
    mapping = yaml.safe_load((round6.CASES / case / "case.yaml").read_text(encoding="utf-8"))
    physics, numerics = mapping["physics"], mapping["numerics"]
    geometry, support, spacing, dimension = round6.load_geometry(case)
    fill = dataclasses.replace(geometry.lattice_fill, wall_layout="fitted", fluid_fill="flush", fluid_relax="on")
    geometry = dataclasses.replace(geometry, lattice_fill=fill)
    started = time.perf_counter()
    filled = lattice_fill(geometry, spacing, support, fill.extent_lower, fill.extent_upper)
    generation_seconds = time.perf_counter() - started
    record = fluid_fill_factor(geometry, filled.fluid_positions, spacing, support, fill.extent_lower, fill.extent_upper)
    volume = _calibrate_particle_volume(support, 0.5 * spacing, dimension, "grid")
    regularization = numerics["regularization"]
    result = relax(geometry, filled.fluid_positions, filled.wall_positions, volume * record.factor, volume, support,
                   spacing, dimension, float(physics["cfl"]), float(numerics.get("pst_main", 0.1)),
                   float(numerics.get("pst_anti", 0.005)), float(regularization.get("xi", 0.001)),
                   float(regularization["det_threshold"]), float(regularization["frobenius_max"]), device_index=device)
    before = first_layer(geometry, filled.fluid_positions, spacing)
    after = first_layer(geometry, result.positions, spacing)
    kernel_before, kernel_after = result.kernel_sum_before, result.kernel_sum_after
    out = {"case": case, "fluid": int(filled.fluid_positions.shape[0]), "moving": int(result.moving.sum()),
           "walls": int(filled.wall_positions.shape[0]), "iterations": result.iterations, "converged": result.converged,
           "step_rms_last": result.step_rms_history[-1] if result.step_rms_history else None,
           "step_rms_history": result.step_rms_history, "guard_total": result.guard_total,
           "guard_iterations": int(sum(1 for value in result.guard_history if value)),
           "guard_first_iteration": int(result.guard_history[0]) if result.guard_history else 0,
           "displacement_maximum": result.displacement_maximum, "first_before": before, "first_after": after,
           "kernel_before": float(np.abs(kernel_before - 1.0).max()), "kernel_after": float(np.abs(kernel_after - 1.0).max()),
           "kernel_before_mean": float(kernel_before.mean()), "kernel_after_mean": float(kernel_after.mean()),
           "seconds": result.seconds, "gpu_seconds": result.gpu_seconds, "generation_seconds": generation_seconds,
           "device": result.device_name}
    np.savez_compressed(CACHE / f"relax_{case}.npz", before=filled.fluid_positions.astype(np.float32),
                        after=result.positions.astype(np.float32), walls=filled.wall_positions.astype(np.float32))
    return out


def relax_table(arguments) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, case in RELAX_GEOMETRIES.items():
        cached = CACHE / f"relax_{case}.json"
        if cached.exists() and not arguments.force:
            results[label] = json.loads(cached.read_text(encoding="utf-8"))
            continue
        results[label] = relax_one(case, arguments.device)
        cached.write_text(json.dumps(results[label], indent=1), encoding="utf-8")
    lines = ["| 几何 | 流体（动的） | 迭代 | 最后的步长 rms / Δx | 保护触发（第 1 次迭代 / 共） | 最大位移 / Δx | "
             "第一层：最小 / Δx（前 → 后） | 5 % 分位（前 → 后） | 平均（前 → 后） | < 0.25Δx 的粒子（前 → 后） | "
             "\\|ΣVW − 1\\| 最大（前 → 后） | 用时 s（其中 GPU） |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        before, after = entry["first_before"], entry["first_after"]
        lines.append(
            f"| {label} | {entry['fluid']:,}（{entry['moving']:,}） | {entry['iterations']}"
            + ("" if entry["converged"] else "（未收敛）") + f" | {entry['step_rms_last']:.2e} | "
            f"{entry['guard_first_iteration']:,} / {entry['guard_total']:,} | {entry['displacement_maximum']:.3f} | "
            f"{before['minimum']:.3f} → {after['minimum']:.3f} | {before['p5']:.3f} → {after['p5']:.3f} | "
            f"{before['mean']:.3f} → {after['mean']:.3f} | {before['below_quarter']:,} → {after['below_quarter']:,} | "
            f"{entry['kernel_before']:.4f} → {entry['kernel_after']:.4f} | {entry['seconds']:.1f}（{entry['gpu_seconds']:.1f}） |")
    lines += ["", "每个几何用算例的 lattice_fill 改成 `fitted` + 补洞 + `flush` + `fluid_relax: on`，只做松弛（`fluid_relax_v7.relax`，"
              "0 号卡以外见 `--device`），不推进时间。第一层 = 流体中 σ < Δx 的粒子（σ 由图元算），最小值是全部流体的。"
              "核函数和：每个流体粒子处 Σ_{j≠i} V_j W_ij，j 取流体和壁面，V_j = 流体 m/ρ0（flush 的 f 倍标定体积）、壁面标定体积。"
              "动的 = 离墙 3h 以内的流体。保护：一次迭代后某个流体粒子对某个图元的 σ_k < 0.1Δx，沿该图元的法向推回到 0.1Δx，"
              "按“粒子 × 图元”计次。用时：整个松弛（宿主排序、保护、GPU）；N = 100 只为计时。"]
    write_table("relax.md", lines)
    (CACHE / "relax.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    relax_figure(results)
    return 0


def relax_figure(results: dict) -> None:
    """Corner zooms before (top) / after (bottom) the relaxation: hexagon 120°, triangle 60°, the 30° cavity's corner."""
    plt = round6.style()
    zooms = (("hydrostatic_2d_hexagon", "hexagon, 120° corner"), ("hydrostatic_2d_triangle", "triangle, 60° corner"),
             ("cavity_2d_n250_rot30_walls_smooth_lid", "30° cavity, lower corner"))
    figure, axes = plt.subplots(2, len(zooms), figsize=(6.9, 4.4), constrained_layout=True)
    rows = []
    for column, (case, title) in enumerate(zooms):
        path = CACHE / f"relax_{case}.npz"
        if not path.exists():
            continue
        archive = np.load(path)
        geometry, support, spacing, dimension = round6.load_geometry(case)
        corner = round6.corner_point(case, geometry)
        half = 5.0 * spacing
        for row, key in enumerate(("before", "after")):
            axis = axes[row, column]
            for kind, positions, colour, size in (("fluid", archive[key], "#2a9d8f", 5.0),
                                                  ("wall", archive["walls"], "#1f3b73", 5.0)):
                near = (np.abs(positions[:, :2] - corner[:2]) <= half).all(axis=1)
                axis.scatter(positions[near, 0], positions[near, 1], s=size, color=colour, linewidths=0)
                for x, y in positions[near, :2]:
                    rows.append([case, key, kind, f"{x:.9f}", f"{y:.9f}"])
            round6.draw_boundary(axis, geometry, corner, half)
            axis.set_xlim(corner[0] - half, corner[0] + half)
            axis.set_ylim(corner[1] - half, corner[1] + half)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(title, fontsize=7)
            if column == 0:
                axis.set_ylabel("flush, " + ("before" if key == "before" else "after the relaxation"), fontsize=7)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "relax.png", dpi=220)
    with open(FIGURES / "relax.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "stage", "kind", "x", "y"])
        writer.writerows(rows)


# ------------------------------------------------------------------------------------------------ 2.1 the tie tolerance
def tie(arguments) -> int:
    """N = 70 (and N = 50): the fitted walls' largest seam gap with the tie tolerance 0 / 1e-6 dx, the hole fill off /
    on (round 7's band sampling)."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import GEOMETRY_TOLERANCE, fitted_layer_count, lattice_fill, length_scale
    lines = ["| 几何 | 并列容差 / Δx | 补洞 | 壁面粒子 | 补回 | 缝区最大空隙 / Δx | 缝区以外 | 最小间距 / Δx |",
             "|---|---|---|---|---|---|---|---|"]
    results = []
    for case in ("cavity3d_n70_rot30_walls_fitted", "cavity3d_n50_rot30_walls_fitted"):
        geometry, support, spacing, dimension = round6.load_geometry(case)
        fill = geometry.lattice_fill
        lower, upper = np.asarray(fill.extent_lower), np.asarray(fill.extent_upper)
        scale = length_scale(geometry, lower, upper)
        depth = (fitted_layer_count(spacing, support) - 0.5) * spacing
        samples, _, outside = round6.band_samples(geometry, lower, upper, depth, spacing / 3.0, scale, support)
        seam = outside >= 2
        for tie_tolerance, hole_fill in ((0.0, False), (1.0e-6, False), (0.0, True), (1.0e-6, True)):
            setting = dataclasses.replace(geometry, lattice_fill=dataclasses.replace(
                fill, hole_fill=hole_fill, tie_tolerance=tie_tolerance))
            filled = lattice_fill(setting, spacing, support, lower, upper)
            walls = filled.wall_positions.astype(np.float64)
            tree = cKDTree(walls)
            gap, _ = tree.query(samples)
            nearest, _ = tree.query(walls, k=2)
            entry = {"case": case, "tie": tie_tolerance, "hole_fill": hole_fill, "walls": int(walls.shape[0]),
                     "restored": int(filled.fitted.restored), "gap_seam": float(gap[seam].max() / spacing),
                     "gap_away": float(gap[~seam].max() / spacing), "spacing_minimum": float(nearest[:, 1].min() / spacing)}
            results.append(entry)
            lines.append(f"| {case.replace('_fitted', '')} | {tie_tolerance:g} | {'开' if hole_fill else '关'} | "
                         f"{entry['walls']:,} | {entry['restored']:,} | {entry['gap_seam']:.3f} | {entry['gap_away']:.3f} | "
                         f"{entry['spacing_minimum']:.3f} |")
            print(f"[round8] {case} tie {tie_tolerance:g} hole_fill {hole_fill}: gap {entry['gap_seam']:.3f}", flush=True)
    lines += ["", "壁面带的采样同第七轮（Δx/3 的网格，缝区 = 在两个以上图元外面）。并列容差 0 = 第六、七轮的 10⁻⁹ L；1e−6 = 本轮默认，"
              "实际用 max(1e−6 Δx, 10⁻⁹ L)。"]
    write_table("tie.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tie.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ 3.2 hydrostatic
HYDROSTATIC = ROUND / "hydrostatic"


def hydrostatic(arguments) -> int:
    lines = ["| 容器 | 组 | 次数 | \\|v\\| 最大（各次） | 中位数 | 对点阵 | \\|v\\| rms 中位数 | 对点阵 | 压力误差 rms / ρgH | "
             "离墙最小距离 / Δx | 跑完 | 通过（≤ 1.5 倍） |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for geometry, (label, count) in round7.HYDROSTATIC_GEOMETRIES.items():
        groups = [("lattice", "点阵（第六轮）", [ROUND6 / "hydrostatic" / f"{geometry}_{name}" for name in ("lattice",
                                                                                                    "lattice_r2")]),
                  ("flush", "贴体 + 补洞 + flush（第七轮）", [ROUND7 / "hydrostatic" / f"{geometry}_flush_r{index}"
                                                       for index in (1, 2, 3)]),
                  ("relax", "贴体 + 补洞 + flush + 松弛", [HYDROSTATIC / f"{geometry}_relax_r{index}" for index in (1, 2, 3)])]
        lattice_max = lattice_rms = None
        for key, group_label, paths in groups:
            runs = [run for run in (round7.hydrostatic_summary(path / "summary.json") for path in paths) if run]
            if not runs:
                continue
            done = [run for run in runs if not run["failed"]]
            entry = {"runs": runs}
            if done:
                entry.update({"max_median": float(np.median([run["max"] for run in done])),
                              "rms_median": float(np.median([run["rms"] for run in done])),
                              "pressure_median": float(np.median([run["pressure"] for run in done])),
                              "wall_distance": float(min(run["wall_distance"] for run in done))})
            if key == "lattice":
                lattice_max, lattice_rms = entry.get("max_median"), entry.get("rms_median")
            results[f"{geometry}_{key}"] = entry
            ratio_max = entry["max_median"] / lattice_max if done and lattice_max else None
            ratio_rms = entry["rms_median"] / lattice_rms if done and lattice_rms else None
            verdict = "—" if key != "relax" or ratio_max is None else ("是" if ratio_max <= 1.5 else "**否**")
            lines.append(f"| {label} | {group_label} | {len(runs)} | "
                         + ", ".join("崩溃" if run["failed"] else f"{run['max']:.2e}" for run in runs) + " | "
                         + (f"{entry['max_median']:.2e}" if done else "—") + " | "
                         + ("—" if ratio_max is None else f"{ratio_max:.2f}×") + " | "
                         + (f"{entry['rms_median']:.2e}" if done else "—") + " | "
                         + ("—" if ratio_rms is None else f"{ratio_rms:.2f}×") + " | "
                         + (f"{entry['pressure_median']:.2e}" if done else "—") + " | "
                         + (f"{entry['wall_distance']:+.3f}" if done else "—") + " | "
                         + ("是" if len(done) == len(runs) else f"{len(done)} / {len(runs)}") + f" | {verdict} |")
    lines += ["", "|g| = 10，Δx 0.004，h = 0.02，c0 = 100，从静止到 t = 10；速度以 √(gH) 为单位，最大、rms 取末 1/5 段。对点阵 = 中位数 / "
              "第六轮点阵的中位数（盒中圆柱的点阵 2 次里崩了 1 次，只用跑完的那次）。通过（任务书 3.2）：松弛组的最大速度中位数 ≤ "
              "点阵的 1.5 倍。第七轮的 flush 直接用、不重跑。"]
    write_table("hydrostatic.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "hydrostatic.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ 3.3 the cube
SMOKE = ROUND / "smoke" / "box_run"
CUBE_RUNS = {
    "cube50_axis": (50, "轴对齐（第七轮）", ROUND7 / "smoke" / "box_run", "cavity3d_n50_box_half_spaces"),
    "cube50_flush": (50, "贴体 + 补洞 + flush（第七轮）", ROUND7 / "smoke" / "box_run", "cavity3d_n50_rot30_walls_fitted_flush"),
    "cube50_relax": (50, "贴体 + 补洞 + flush + 松弛", SMOKE, "cavity3d_n50_rot30_walls_fitted_flush_relax"),
    "cube70_axis": (70, "轴对齐（第七轮）", ROUND7 / "smoke" / "box_run", "cavity3d_n70_box_half_spaces"),
    "cube70_flush": (70, "贴体 + 补洞 + flush（第七轮）", ROUND7 / "smoke" / "box_run", "cavity3d_n70_rot30_walls_fitted_flush"),
    "cube70_relax": (70, "贴体 + 补洞 + flush + 松弛", SMOKE, "cavity3d_n70_rot30_walls_fitted_flush_relax"),
}


def cube(arguments) -> int:
    results = {}
    for name, (resolution, label, root, case) in CUBE_RUNS.items():
        rows = round7.series(root / name)
        if rows is None:
            continue
        entry = {"resolution": resolution, "label": label, "time": float(rows[-1]["time"]),
                 "ke5": round7.at_time(rows, "kinetic_energy", 5.0), "ke10": round7.at_time(rows, "kinetic_energy", 10.0),
                 "alive": sorted({int(row["alive"]) for row in rows}),
                 "speed_maximum": max(float(row["speed_maximum"]) for row in rows),
                 "overflow": max(int(row["overflow"]) for row in rows),
                 "fallbacks": max(int(row["gradient_fallbacks"]) for row in rows),
                 "outside_max": max(int(row["outside_box_count"]) for row in rows),
                 "wall_distance_minimum": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
                 "ke_curve": [(float(row["time"]), float(row["kinetic_energy"])) for row in rows]}
        timestep = float(rows[1]["time"]) / int(rows[1]["step"]) if len(rows) > 1 else None
        entry["near_wall"] = {}
        for moment in (0.0, 1.0, 5.0):
            positions, actual = round7.frame_at(root / name, moment, timestep) if timestep else (None, None)
            if positions is not None:
                entry["near_wall"][str(moment)] = dict(round7.near_wall_state(case, positions), time=actual)
        results[name] = entry
    lines = ["| N | 组 | t | KE(5) | 对轴对齐 | KE(10) | 对轴对齐 | 粒子数守恒 | 最大速度 | 离墙最小 / Δx | 溢出、回退 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, entry in results.items():
        axis = results.get(f"cube{entry['resolution']}_axis")
        cells = []
        for key in ("ke5", "ke10"):
            value, base = entry[key], (axis[key] if axis else None)
            cells.append("—" if value is None else f"{value:.4f}")
            cells.append("—（参照）" if name.endswith("_axis") else
                         ("—" if value is None or base is None else f"**{100 * (value / base - 1):+.2f} %**"))
        lines.append(f"| {entry['resolution']} | {entry['label']} | {entry['time']:.2f} | " + " | ".join(cells) + " | "
                     f"{'是' if len(entry['alive']) == 1 else '否'} | {entry['speed_maximum']:.3f} | "
                     f"{entry['wall_distance_minimum']:+.3f} | {entry['overflow']}、{entry['fallbacks']} |")
    lines += ["", "同第七轮 cube.md（KE = Σ ½ m v²，t = 5、10 插值；轴对齐、flush 是第七轮的运行，直接用）。通过（任务书 3.3）："
              "N = 50 的 \\|差\\| ≤ 2 %，并且 N = 70 不比 N = 50 大。"]
    write_table("cube.md", lines)
    lines = ["| N | 组 | t | 第一层 Δx 带的填充率 | σ < 1.5Δx 中位数 / Δx | p5 | < 0.25Δx |", "|---|---|---|---|---|---|---|"]
    for name, entry in results.items():
        for moment, state in entry["near_wall"].items():
            lines.append(f"| {entry['resolution']} | {entry['label']} | {state['time']:.2f} | {state['fill']:.3f} | "
                         f"{state['median']:.3f} | {state['p5']:.3f} | {100 * state['close']:.2f} % |")
    write_table("cube_near_wall.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "cube.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    plt = round6.style()
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), constrained_layout=True)
    palette = {"axis": "#9a9a9a", "flush": "#e76f51", "relax": "#2a9d8f"}
    with open(FIGURES / "cube_kinetic_energy.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "N", "time", "kinetic_energy"])
        for axis, resolution in zip(axes, (50, 70)):
            for name, entry in results.items():
                if entry["resolution"] != resolution:
                    continue
                kind = name.split("_")[-1]
                curve = np.array(entry["ke_curve"])
                for moment, value in curve:
                    writer.writerow([name, resolution, f"{moment:.4f}", f"{value:.6g}"])
                axis.plot(curve[:, 0], curve[:, 1], color=palette[kind], linewidth=1.0,
                          linestyle="--" if kind == "axis" else "-",
                          label={"axis": "axis-aligned", "flush": "flush (round 7)", "relax": "flush + relaxation"}[kind])
            axis.set_title(f"3-D cube, walls turned 30°, N = {resolution}", fontsize=8)
            axis.set_xlabel("t")
            axis.set_xlim(0, 10)
            axis.grid(color="0.93", linewidth=0.5)
        axes[0].set_ylabel("kinetic energy Σ ½ m v²")
        axes[0].legend(fontsize=6.5)
    figure.savefig(FIGURES / "cube.png", dpi=200)
    return 0


# ------------------------------------------------------------------------------------------------ 3.4 the cavity
LOCAL = ROUND / "cavity" / "cavity"
REMOTE = ROUND / "remote" / "cavity"


def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    round5 = round6._round5()
    if "round8" not in str(root):
        return round7.analyse(root, name, resolution, window)
    saved = round5.CACHE
    round5.CACHE = CACHE
    try:
        return round5.analyse(root, name, resolution, window)
    finally:
        round5.CACHE = saved


def cavity(arguments) -> int:
    round4, round5 = round6._round4(), round6._round5()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    groups = round7.smooth_groups()
    groups = {key: value for key, value in groups.items() if key in ("axis_250", "axis_500", "axis_500_repeat",
                                                                     "fitted_250", "fitted_500", "flush_250", "flush_500")}
    groups["flush_250"] = (250, "flush", "贴体 + 补洞 + flush（第七轮）", [(round7.LOCAL, "flush_r1")])
    groups["flush_500"] = (500, "flush", "贴体 + 补洞 + flush（第七轮，任务书外）", [(round7.LOCAL, "n500_flush_r1")])
    groups["relax_250"] = (250, "relax", "贴体 + 补洞 + flush + 松弛（本机）", [(LOCAL, "relax_r1"), (LOCAL, "relax_r2")])
    groups["relax_500"] = (500, "relax", "贴体 + 补洞 + flush + 松弛（远端）", [(REMOTE, "n500_relax_r1")])

    def values(group, window):
        resolution, kind, label, members = groups[group]
        runs = [entry for entry in (analyse(root, name, resolution, window) for root, name in members)
                if entry is not None and "missing" not in entry]
        if not runs:
            return None
        return {"kind": kind, "label": label, "runs": [entry["name"] for entry in runs],
                "value": {key: [abs(entry["values"][key]) for entry in runs] for key in quantities}}

    lines = ["| 窗口 | 分辨率 | 组 | 次数 | " + " | ".join(f"{symbols[key]} 差（%）" for key in quantities)
             + " | 最大 \\|差\\| | 通过（≤ 0.1） |", "|---|---|---|---|" + "---|" * 6]
    gaps = {}
    for window in round6.SMOOTH_WINDOWS:
        for resolution in (250, 500):
            reference = f"axis_{resolution}" if values(f"axis_{resolution}", window) else f"axis_{resolution}_repeat"
            axis = values(reference, window)
            if not axis:
                continue
            for group in (f"relax_{resolution}", f"flush_{resolution}", f"fitted_{resolution}"):
                entry = values(group, window)
                if not entry:
                    continue
                cells, largest = [], 0.0
                for key in quantities:
                    base = float(np.mean(axis["value"][key]))
                    deviations = [100.0 * (value - base) / base for value in entry["value"][key]]
                    gaps.setdefault(window, {}).setdefault(group, {})[key] = (float(np.mean(deviations)), min(deviations),
                                                                             max(deviations))
                    largest = max(largest, max(abs(value) for value in deviations))
                    cells.append(f"{np.mean(deviations):+.3f}" + (f"（{min(deviations):+.3f}…{max(deviations):+.3f}）"
                                                                 if len(deviations) > 1 else ""))
                verdict = ("是" if largest <= 0.1 else "**否**") if entry["kind"] == "relax" else "—"
                lines.append(f"| {window} | {resolution}² | {entry['label']} | {len(entry['runs'])} | " + " | ".join(cells)
                             + f" | {largest:.3f} | {verdict} |")
    lines += ["", "光滑盖速，30° 方腔，流体是轴向点阵。差 = (\\|组\\| − \\|轴对齐\\|) / \\|轴对齐\\|，%（参照同第五至七轮）；窗口同第五至七轮。"
              "第六轮的贴体 + standoff、第七轮的 flush 作对照，不判定。"]
    write_table("cavity.md", lines)
    near = {}
    for group in ("relax_250", "relax_500", "flush_250", "flush_500"):
        resolution, kind, label, members = groups[group]
        entry = round6.near_wall_summary(resolution, members, round5.WINDOWS["80-100"][resolution])
        if entry:
            near[group] = dict(entry, label=label, resolution=resolution)
    lines = ["| 分辨率 | 组 | 快照 | 第一层中位数 / Δx | p5 | 最小 | < 0.25Δx | 每步穿进固体的壁面对 | 穿进固体的流体粒子（最多） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for group, entry in near.items():
        layer = entry["first_layer"]
        solid = "—" if entry["solid_pairs"] is None else f"{entry['solid_pairs']:.1f}"
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {entry['snapshots']} | {layer['median']:.3f} | "
                     f"{layer['p5']:.3f} | {layer['min']:.3f} | {100 * layer['below_floor']:.2f} % | {solid} | "
                     f"{entry['inside_per_length']:.2f}（{entry['inside_max']}） |")
    write_table("near_wall.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "cavity.json").write_text(json.dumps({"gaps": gaps, "near": near}, indent=1, default=float),
                                       encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ 3.5 Taylor-Couette
COUETTE = ROUND / "couette"
COUETTE_GROUPS = {
    (10, "lattice"): ("点阵（第六轮）", ROUND6 / "couette", [f"r10_lattice_r{index}" for index in (1, 2, 3)]),
    (10, "fitted"): ("贴体 + standoff（第六轮）", ROUND6 / "couette", [f"r10_fitted_r{index}" for index in (1, 2, 3)]),
    (10, "flush"): ("贴体 + 补洞 + flush（第七轮）", ROUND7 / "couette", [f"r10_flush_r{index}" for index in (1, 2, 3)]),
    (10, "relax"): ("贴体 + 补洞 + flush + 松弛", COUETTE, [f"r10_relax_r{index}" for index in (1, 2, 3)]),
    (20, "lattice"): ("点阵（第六轮）", ROUND6 / "couette", [f"r20_lattice_r{index}" for index in (1, 2)]),
    (20, "fitted"): ("贴体 + standoff（第六轮）", ROUND6 / "couette", [f"r20_fitted_r{index}" for index in (1, 2)]),
    (20, "flush"): ("贴体 + 补洞 + flush（第七轮）", ROUND7 / "couette", [f"r20_flush_r{index}" for index in (1, 2, 3)]),
    (20, "relax"): ("贴体 + 补洞 + flush + 松弛", COUETTE, [f"r20_relax_r{index}" for index in (1, 2)]),
}


def couette(arguments) -> int:
    results = {}
    lines = ["| R1/h | 组 | 次数 | 力矩误差（各次） | 均值 | v_θ 相对 L2（各次） | 均值 | 穿进固体的粒子（最多） | 通过 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (ratio, key), (label, root, names) in COUETTE_GROUPS.items():
        runs = [entry for entry in (round7.couette_run(root, name) for name in names) if entry]
        if not runs:
            continue
        results[f"r{ratio}_{key}"] = runs
        torque = np.array([entry["torque"] for entry in runs])
        velocity = np.array([entry["velocity"] for entry in runs])
        verdict = "—"
        if key == "relax":
            fitted = results.get(f"r{ratio}_fitted")
            fitted_velocity = float(np.mean([entry["velocity"] for entry in fitted])) if fitted else None
            if ratio == 10:
                torque_ok = bool(np.all(np.abs(torque) <= 0.0005))
                torque_text = "力矩" + ("是" if torque_ok else "**否**")
            else:
                # "within the scatter": |mean| no larger than the largest |error| of round 6's fitted and lattice runs (a
                # smaller error than every earlier run counts as within)
                reference = [entry["torque"] for group in ("fitted", "lattice") for entry in results.get(f"r{ratio}_{group}", [])]
                bound = max(abs(value) for value in reference)
                torque_ok = bool(abs(torque.mean()) <= bound + 1e-12)
                torque_text = "力矩" + ("是" if torque_ok else "**否**") + f"（\\|均值\\| ≤ {100 * bound:.3f} %）"
            velocity_ok = fitted_velocity is not None and velocity.mean() <= fitted_velocity
            verdict = torque_text + "，v_θ " + ("是" if velocity_ok else "**否**")
        lines.append(f"| {ratio} | {label} | {len(runs)} | " + ", ".join(f"{100 * value:+.3f} %" for value in torque)
                     + f" | {100 * torque.mean():+.3f} % | " + ", ".join(f"{value:.2e}" for value in velocity)
                     + f" | {velocity.mean():.2e} | "
                     + ", ".join(f"{entry['inside_mean']:.2f}（{entry['inside_max']}）" for entry in runs) + f" | {verdict} |")
    lines += ["", "同第六、七轮 couette.md（R1 = 0.5，R2 = 1，Re 20，c0 = 20，到 t = 40，平均 35–40，对每个粒子自己的半径）。通过（任务书 3.5）："
              "R1/h = 10 各次 \\|力矩误差\\| ≤ 0.05 %；R1/h = 20 力矩误差均值的绝对值不超过第六轮贴体、点阵各次中最大的绝对值（比以前各次都小也算在散布以内）；v_θ 均值不比第六轮贴体 + standoff 的大。"]
    write_table("couette.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "couette.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    plt = round6.style()
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True)
    palette = {"lattice": "#1f3b73", "fitted": "#8e5ea2", "flush": "#e76f51", "relax": "#2a9d8f"}
    names = {"lattice": "lattice walls (round 6)", "fitted": "fitted, standoff (round 6)", "flush": "flush (round 7)",
             "relax": "flush + relaxation"}
    with open(FIGURES / "couette_profile.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ratio", "group", "runs", "r", "v_minus_exact"])
        for axis, ratio in zip(axes, (10, 20)):
            for key in ("lattice", "fitted", "flush", "relax"):
                label, root, run_names = COUETTE_GROUPS[(ratio, key)]
                profiles = [np.load(root / name / "profile.npz") for name in run_names if (root / name / "profile.npz").exists()]
                if not profiles:
                    continue
                radius = profiles[0]["mean_radius"]
                error = np.mean([profile["velocity"] - profile["exact_velocity_particles"] for profile in profiles], axis=0)
                for value_r, value_e in zip(radius, error):
                    writer.writerow([ratio, key, len(profiles), f"{value_r:.6f}", f"{value_e:.6e}"])
                # run counts differ between the panels (R1/h = 20: 2, 2, 3, 2), so they go to the caption / the csv,
                # not into the one legend
                axis.plot(radius, 1e3 * error, color=palette[key], linewidth=1.0, label=names[key])
            axis.axhline(0.0, color="0.7", linewidth=0.5)
            axis.set_title(f"Taylor–Couette, R1/h = {ratio}", fontsize=8)
            axis.set_xlabel("r")
            axis.set_xlim(0.5, 1.0)
        axes[0].set_ylabel("v_θ − v_θ,exact (× 10⁻³)")
        axes[0].legend(fontsize=6)
    figure.savefig(FIGURES / "couette_profile.png", dpi=200)
    return 0


# ------------------------------------------------------------------------------------------------ 3.6 3-D Taylor-Couette
def smoke(arguments) -> int:
    rows_out = {}
    for root, name, label in ((ROUND6 / "smoke" / "box_run", "couette3d_fitted", "贴体 + standoff（第六轮）"),
                              (ROUND7 / "smoke" / "box_run", "couette3d_flush", "贴体 + 补洞 + flush（第七轮）"),
                              (SMOKE, "couette3d_relax_r1", "贴体 + 补洞 + flush + 松弛，第 1 次"),
                              (SMOKE, "couette3d_relax_r2", "贴体 + 补洞 + flush + 松弛，第 2 次")):
        data = round7.series(root / name)
        if data is None:
            continue
        alive = sorted({int(row["alive"]) for row in data})
        rows_out[name] = {"label": label, "time": float(data[-1]["time"]), "alive": alive,
                          "ke": float(data[-1]["kinetic_energy"]), "speed": max(float(row["speed_maximum"]) for row in data),
                          "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in data),
                          "fallbacks": max(int(row["gradient_fallbacks"]) for row in data),
                          "overflow": max(int(row["overflow"]) for row in data)}
    lines = ["| 运行 | t | 粒子数守恒 | 末动能 | 最大速度 | 离墙最小 / Δx | 溢出、回退 | 通过（不丢粒子） |", "|---|---|---|---|---|---|---|---|"]
    for name, entry in rows_out.items():
        kept = len(entry["alive"]) == 1
        lines.append(f"| {entry['label']} | {entry['time']:.2f} | {'是' if kept else '否 ' + str(entry['alive'])} | "
                     f"{entry['ke']:.4f} | {entry['speed']:.3f} | {entry['wall']:+.3f} | {entry['overflow']}、{entry['fallbacks']} | "
                     + (("是" if kept else "**否**") if "relax" in name else "—") + " |")
    write_table("smoke.md", lines)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "smoke.json").write_text(json.dumps(rows_out, indent=1, default=float), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    relax_parser = commands.add_parser("relax")
    relax_parser.add_argument("--force", action="store_true")
    relax_parser.add_argument("--device", type=int, default=1)
    for name in ("tie", "hydrostatic", "cube", "cavity", "couette", "smoke"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    return {"relax": relax_table, "tie": tie, "hydrostatic": hydrostatic, "cube": cube, "cavity": cavity,
            "couette": couette, "smoke": smoke}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
