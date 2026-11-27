"""
general_geometry_smoke.py - the 3-D smoke test and the two-card check of the general geometry, phase 1
(claude/general_geometry_report.md 4.6):
  - the 3-D N = 50 cavity turned 30 degrees about (1, 1, 1) (general path) against the axis-aligned N = 50 cavity (box
    path) and the axis-aligned cavity written as six half-spaces (general path, the control that separates the path from
    the rotation), box_run.py to t = 5: the alive count, the counters (overflow, far migrations, stamp errors, gradient
    fallbacks), the kinetic energy history and its differences; the general runs with the junction rule of commit
    7233c43 (n50_*_fix) and, as extra rows, with the first version's rule (n50_half_spaces, n50_rot30: report section 7);
  - Taylor-Couette R1 / h = 20 to t = 5 on two cards (K = 2) against one card: the alive count, the kinetic energy history,
    the binned v_theta and pressure profiles (t = 4-5) and their difference.

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_smoke

Writes claude/general_geometry/tables/smoke.md and claude/general_geometry/cavity3d_kinetic_energy.png + .csv.
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
CAVITY3D = REPOSITORY_ROOT / "logs" / "general_geometry" / "cavity3d" / "box_run"
COUETTE = REPOSITORY_ROOT / "logs" / "general_geometry" / "taylor_couette"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "")   # round2: round 2
TABLES = FIGURES / "tables"


def series(path: pathlib.Path) -> list:
    with open(path, encoding="utf-8") as handle:
        return [{key: float(value) if value not in ("", None) else None for key, value in row.items()}
                for row in csv.DictReader(handle)]


def main() -> int:
    lines = ["### 3-D 方腔 N = 50，到 t = 5", "",
             "| 算例 | 路径 | 流体粒子 | 粒子数守恒 | 溢出 | 远迁移 / 戳错 | 梯度回退 | φ_min / dx | 低于下限的粒子（最大） | "
             "max abs(ρ − ρ0) | 末动能 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    runs = {}
    for name, label, path in (("n50_box", "轴对齐（盒子原路径）", "box"),
                              ("n50_half_spaces_fix", "轴对齐，写成 6 个半空间（一般路径）", "general"),
                              ("n50_rot30_fix", "转 30°（一般路径）", "general"),
                              ("n50_half_spaces", "轴对齐，6 个半空间，初版规则（k* 的物体）", "general"),
                              ("n50_rot30", "转 30°，初版规则", "general")):
        if not (CAVITY3D / name / "summary.json").exists():
            print(f"[smoke] {name}: no summary", flush=True)
            continue
        summary = json.loads((CAVITY3D / name / "summary.json").read_text(encoding="utf-8"))
        rows = series(CAVITY3D / name / "series.csv")
        runs[name] = rows
        whole = summary.get("whole_run", {})
        far = (int(max(row["far_migrations"] for row in rows)) if "far_migrations" in rows[0] else "-")
        stamp = (int(max(row["stamp_errors"] for row in rows)) if "stamp_errors" in rows[0] else "-")
        lines.append(f"| {label} | {path} | {summary['fluid_particles']:,} | "
                     f"{'是' if all(int(row['fluid_alive']) == summary['fluid_particles'] for row in rows) else '否'} | "
                     f"{whole.get('overflow', '-')} | {far} / {stamp} | {whole.get('gradient_fallbacks', '-')} | "
                     f"{whole.get('wall_distance_minimum_over_spacing', float('nan')):.3f} | "
                     f"{whole.get('below_floor_count_maximum', '-')} | {whole.get('density_deviation_maximum', float('nan')):.3f} | "
                     f"{summary['final']['kinetic_energy']:.5g} |")
    box, planes, turned = runs["n50_box"], runs["n50_half_spaces_fix"], runs["n50_rot30_fix"]
    first_planes, first_turned = runs.get("n50_half_spaces"), runs.get("n50_rot30")
    count = min(len(box), len(planes), len(turned))
    times = np.array([row["time"] for row in box[:count]])
    energy_box = np.array([row["kinetic_energy"] for row in box[:count]])
    energy_planes = np.array([row["kinetic_energy"] for row in planes[:count]])
    energy_turned = np.array([row["kinetic_energy"] for row in turned[:count]])
    relative = (energy_turned - energy_box) / np.maximum(energy_box, 1e-12)
    relative_path = (energy_planes - energy_box) / np.maximum(energy_box, 1e-12)
    relative_rotation = (energy_turned - energy_planes) / np.maximum(energy_planes, 1e-12)
    late = times >= 1.0
    lines += ["", "动能之差（t ≥ 1 上绝对值的最大 / 末时刻）：", "",
              "| 比较 | 分开的是 | t ≥ 1 最大 | 末时刻 |", "|---|---|---|---|",
              f"| 转 30° 对 盒子原路径 | 路径 + 转动 | {100 * np.abs(relative[late]).max():.3f} % | {100 * relative[-1]:+.3f} % |",
              f"| 半空间 对 盒子原路径 | 路径（同一几何、不转） | {100 * np.abs(relative_path[late]).max():.3f} % | "
              f"{100 * relative_path[-1]:+.3f} % |",
              f"| 转 30° 对 半空间 | 转动（同一路径） | {100 * np.abs(relative_rotation[late]).max():.3f} % | "
              f"{100 * relative_rotation[-1]:+.3f} % |"]
    if first_planes and first_turned:
        first_count = min(count, len(first_planes), len(first_turned))
        energy_first = np.array([row["kinetic_energy"] for row in first_planes[:first_count]])
        energy_first_turned = np.array([row["kinetic_energy"] for row in first_turned[:first_count]])
        first_path = (energy_first - energy_box[:first_count]) / np.maximum(energy_box[:first_count], 1e-12)
        first_rotation = (energy_first_turned - energy_first) / np.maximum(energy_first, 1e-12)
        first_late = times[:first_count] >= 1.0
        lines += [f"| 初版规则：半空间 对 盒子原路径 | 盖边的物体规则 | {100 * np.abs(first_path[first_late]).max():.3f} % | "
                  f"{100 * first_path[-1]:+.3f} % |",
                  f"| 初版规则：转 30° 对 半空间 | 转动 | {100 * np.abs(first_rotation[first_late]).max():.3f} % | "
                  f"{100 * first_rotation[-1]:+.3f} % |"]
    lines += [""]
    with open(FIGURES / "cavity3d_kinetic_energy.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "kinetic_energy_axis_aligned_box_path", "kinetic_energy_axis_aligned_half_spaces",
                         "kinetic_energy_turned30", "relative_turned30_vs_box", "relative_half_spaces_vs_box",
                         "relative_turned30_vs_half_spaces"])
        for values in zip(times, energy_box, energy_planes, energy_turned, relative, relative_path, relative_rotation):
            writer.writerow([f"{float(value):.8g}" for value in values])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    figure, axes = plt.subplots(1, 2, figsize=(6.0, 2.2), constrained_layout=True)
    axes[0].plot(times, energy_box, color="#08306b", linewidth=0.8, label="axis-aligned, box path")
    axes[0].plot(times, energy_planes, color="#3182bd", linewidth=0.8, label="axis-aligned, half-spaces")
    axes[0].plot(times, energy_turned, "--", color="#9ecae1", linewidth=0.8, label="turned 30 deg, general path")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("kinetic energy")
    axes[0].legend(frameon=False, fontsize=6)
    axes[1].plot(times[late], 100 * relative_path[late], color="#3182bd", linewidth=0.8, label="half-spaces vs box path")
    axes[1].plot(times[late], 100 * relative_rotation[late], "--", color="#9ecae1", linewidth=0.8,
                 label="turned 30 deg vs half-spaces")
    axes[1].axhline(0.0, color="0.6", linewidth=0.4)
    axes[1].legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("relative difference (%)")
    for axis in axes:
        axis.tick_params(direction="in", labelsize=6)
    figure.savefig(FIGURES / "cavity3d_kinetic_energy.png", dpi=200)

    # Taylor-Couette on two cards
    single = json.loads((COUETTE / "r20_k1_t5" / "summary.json").read_text(encoding="utf-8"))
    double = json.loads((COUETTE / "r20_k2_t5" / "summary.json").read_text(encoding="utf-8"))
    profile_single = dict(np.load(COUETTE / "r20_k1_t5" / "profile.npz"))
    profile_double = dict(np.load(COUETTE / "r20_k2_t5" / "profile.npz"))
    history_single = series(COUETTE / "r20_k1_t5" / "history.csv")
    history_double = series(COUETTE / "r20_k2_t5" / "history.csv")
    count = min(len(history_single), len(history_double))
    energy_single = np.array([row["kinetic_energy"] for row in history_single[:count]])
    energy_double = np.array([row["kinetic_energy"] for row in history_double[:count]])
    velocity_difference = profile_double["velocity"] - profile_single["velocity"]
    pressure_difference = profile_double["pressure_shifted"] - profile_single["pressure_shifted"]
    lines += ["### Taylor–Couette R1/h = 20，到 t = 5：双卡对单卡", "",
              "| | 单卡 | 双卡 | 差 |", "|---|---|---|---|",
              f"| 粒子数守恒 | {'是' if single['alive_constant'] else '否'} | {'是' if double['alive_constant'] else '否'} | |",
              f"| 溢出 / 远迁移（最大） | {single['overflow_max']} / {single['far_migration_max']} | "
              f"{double['overflow_max']} / {double['far_migration_max']} | |",
              f"| v_θ 相对 L2（t = 4–5 对解析解，尚未平稳） | {single['velocity_l2_relative']:.4e} | "
              f"{double['velocity_l2_relative']:.4e} | {double['velocity_l2_relative'] - single['velocity_l2_relative']:+.2e} |",
              f"| 压力剖面相对 L2 | {single['pressure_l2_relative']:.4e} | {double['pressure_l2_relative']:.4e} | "
              f"{double['pressure_l2_relative'] - single['pressure_l2_relative']:+.2e} |",
              f"| 末动能 | {energy_single[-1]:.6g} | {energy_double[-1]:.6g} | "
              f"{100 * (energy_double[-1] / energy_single[-1] - 1):+.4f} % |",
              f"| 动能历史的最大相对差 | | | {100 * np.max(np.abs(energy_double / energy_single - 1)):.4f} % |",
              f"| v_θ 剖面之差（分箱平均）L2 / L∞ | | | {np.sqrt(np.mean(velocity_difference ** 2)):.2e} / "
              f"{np.abs(velocity_difference).max():.2e} |",
              f"| 压力剖面之差 L2 / L∞（Pa） | | | {np.sqrt(np.mean(pressure_difference ** 2)):.2e} / "
              f"{np.abs(pressure_difference).max():.2e} |"]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "smoke.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
