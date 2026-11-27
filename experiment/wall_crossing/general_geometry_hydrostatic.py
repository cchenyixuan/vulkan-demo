"""
general_geometry_hydrostatic.py - the hydrostatic containers of the general geometry, phase 1
(claude/general_geometry_report.md 4.4): the runs of experiment/wall_crossing/hydrostatic.py (to t = 10, gravity -y,
|g| = 10, the dx / h / c0 of the 250^2 hydrostatic box) under logs/general_geometry/hydrostatic, with the box (this
code, the box path) and the box run of earlier rounds (logs/wall_crossing/hydrostatic/2d_n250_gy_crossing) in one
table: the largest and the rms speed (over sqrt(g H); final and the last fifth), the pressure error (level-free rms,
over rho g H), the mean pressure level and the mean density over time; the counters (gradient fallbacks = determinant
fallbacks + the guard's, cumulative); the triangle's nearest-point fallback walls from the run's loader log.

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_hydrostatic

Writes claude/general_geometry/tables/hydrostatic.md, claude/general_geometry/hydrostatic_history.png + .csv.
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
ROOT = REPOSITORY_ROOT / "logs" / "general_geometry" / "hydrostatic"
EARLIER = REPOSITORY_ROOT / "logs" / "wall_crossing" / "hydrostatic" / "2d_n250_gy_crossing"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "")   # round2: round 2
TABLES = FIGURES / "tables"
RUNS = (("box_gy", "盒子（原路径，本代码）"), ("circle_bw", "圆形"), ("square30", "倾斜 30° 的正方形"),
        ("hexagon_bw", "正六边形"), ("triangle", "正三角形"),
        ("circle", "圆形，任务书原规则（边界上的 28 个点留空）"),
        ("hexagon", "正六边形，任务书原规则（顶点留空）：爆炸"))


def load(directory: pathlib.Path) -> tuple:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "series.csv", encoding="utf-8") as handle:
        series = list(csv.DictReader(handle))
    return summary, series


def main() -> int:
    rows = []
    entries = {}
    for name, label in RUNS:
        directory = ROOT / "hydrostatic" / name
        if not (directory / "summary.json").exists():
            print(f"[hydrostatic] {name}: no summary", flush=True)
            continue
        summary, series = load(directory)
        log = (ROOT / f"{name}.out").read_text(encoding="utf-8", errors="replace") if (ROOT / f"{name}.out").exists() else ""
        fallback = re.search(r"walls with the nearest-point fallback \| ([\d,]+)", log)
        empty = re.search(r"([\d,]+) lattice points left empty", log)
        entries[name] = (label, summary, series, fallback.group(1) if fallback else "0", empty.group(1) if empty else "-")
    if (EARLIER / "summary.json").exists():
        summary, series = load(EARLIER)
        entries["earlier_box"] = ("盒子（以前的结果）", summary, series, "-", "0")
    lines = ["| 容器 | 流体粒子 | 留空点 | 回退壁面粒子 | 梯度回退 + 置零（累计） | 最大速度 / √(gH)：末时刻 / 后 1/5 最大 | "
             "均方根速度 / √(gH)：末时刻 / 后 1/5 平均 | 压力误差均方根 / ρgH | 压力水平 / ρgH | 丢粒子 | 来源 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (label, summary, series, fallback, empty) in entries.items():
        final = summary["final"]
        tail = summary["last_fifth"]
        lines.append(f"| {label} | {summary['fluid_particles']:,} | {empty} | {fallback} | "
                     f"{summary['whole_run']['gradient_fallbacks']} | {final['speed_maximum_over_scale']:.2e} / "
                     f"{tail['speed_maximum_over_scale']:.2e} | {final['speed_root_mean_square_over_scale']:.2e} / "
                     f"{tail['speed_root_mean_square_over_scale']:.2e} | "
                     f"{final['pressure_error_root_mean_square_over_scale']:.2e} | "
                     f"{final['pressure_level_over_scale']:+.2e} | {'否' if not summary.get('failed') else summary['failed']} | "
                     f"`{summary['run_id']}` |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "hydrostatic.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    # the figure: the default rule's runs and the earlier box (the brief-rule rows are in the table only)
    colours = {"box_gy": "#08306b", "circle_bw": "#08519c", "square30": "#3182bd", "hexagon_bw": "#6baed6",
               "triangle": "#9ecae1", "earlier_box": "grey"}
    figure, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), constrained_layout=True)
    with open(FIGURES / "hydrostatic_history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["container", "time", "speed_maximum_over_sqrt_gH", "speed_rms_over_sqrt_gH",
                         "pressure_level_over_rho_g_H", "density_mean"])
        for name, (label, summary, series, _, _) in entries.items():
            if name not in colours:
                continue
            velocity = summary["scales"]["velocity_sqrt_g_extent"]
            pressure = summary["scales"]["pressure_rho_g_extent"]
            time = np.array([float(row["time"]) for row in series])
            maximum = np.array([float(row["speed_maximum"]) for row in series]) / velocity
            rms = np.array([float(row["speed_root_mean_square"]) for row in series]) / velocity
            # the earlier box run's series has no pressure level or mean density (NaN: not drawn)
            level = np.array([float(row.get("pressure_level_at_centre") or "nan") for row in series]) / pressure
            density = np.array([float(row.get("density_mean") or "nan") for row in series])
            for values in zip(time, maximum, rms, level, density):
                writer.writerow([name, *[f"{float(value):.6g}" for value in values]])
            style = "--" if name == "earlier_box" else "-"
            axes[0].semilogy(time, maximum, style, color=colours[name], linewidth=0.7, label=name.replace("_", " "))
            axes[1].semilogy(time, rms, style, color=colours[name], linewidth=0.7)
            axes[2].plot(time, level, style, color=colours[name], linewidth=0.7)
    axes[0].set_ylabel(r"max $|v| / \sqrt{gH}$")
    axes[1].set_ylabel(r"rms $|v| / \sqrt{gH}$")
    axes[2].set_ylabel(r"pressure level / $\rho g H$")
    for axis in axes:
        axis.set_xlabel("t")
        axis.tick_params(direction="in", labelsize=6)
    axes[0].legend(frameon=False, fontsize=5.5)
    figure.savefig(FIGURES / "hydrostatic_history.png", dpi=200)
    return 0


if __name__ == "__main__":
    sys.exit(main())
