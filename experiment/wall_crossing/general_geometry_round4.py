"""
general_geometry_round4.py - the analyses of round 4 of claude/general_geometry_report.md (第四轮): the oblique-wall
deficit's two diagnostics, (a) the cavity translated against the lattice and (b) the smooth lid.

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_round4 <command>

lattice    per case (the loader, no GPU): fluid particles, empty lattice points, the fluid volume N dx^2 against the
           region's, and near each lid corner (within h of the corner point) the wall particles by their record's body
           (the lid's or the fixed walls'); the first layer of the initial lattice (the fluid particles within 1.5 dx of
           a wall, 4 dx from a corner: their distance to that wall / dx) -> tables lattice.md, corners.md
profile_unit  the smooth lid's v_w on the GPU (shaders/_test_wall_velocity.comp, the solver's
           wall_crossing_body_velocity) against the float64 formula -> table profile_unit.md
cavity     every run of (a) and (b) as the earlier rounds (round2.analyse_one's analysis: psi_min from the snapshots,
           u_min / v_max / v_min from the centre lines), round 4's runs over the fixed window 80-100 (FIXED_STOP: each run
           cut at t = 100.65 / 100.0, the last 20 time units; the runner's own windows as a check): (a) the deviation from
           Marchi et al. 2021 and walls-only - axis-aligned against round 2's 250^2 axis-aligned mean; (b) the values and
           walls-only - axis-aligned as a percentage of the axis-aligned value -> tables translated.md, smooth_lid.md,
           runs.md, figure round4_cavity.png + csv
first_layer  the first layer in the snapshots of t = 80-100 (the box frame after the turn back; corners out)
           -> table first_layer.md, figure first_layer.png + csv
pair_counters  the non-finite check's pair counters over t = 80-100 (round 4's runs; halved: each pair counts twice
           per step since 7f00442) -> table pair_counters.md
timing     logs/general_geometry/round4/timing (ca653b2 against f1a2f6a, the chain bench) -> table timing.md
Runs: logs/general_geometry/round4/cavity/cavity (local) and logs/general_geometry/round4/remote/cavity (500^2);
per-run analyses cached in logs/general_geometry/round4/run_analysis/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

LOCAL = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "cavity" / "cavity"
REMOTE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "remote" / "cavity"
CACHE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round4"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
QUANTITIES = ("psi_min", "u_min", "v_max", "v_min")
SYMBOLS = {"psi_min": "ψ_min", "u_min": "u_min", "v_max": "v_max", "v_min": "v_min"}

# the cases of the lattice statistics: name -> (label, half width of the box, degrees the walls are turned, dx, h)
LATTICE_CASES = {
    "cavity_2d_n250_box_lattice": ("轴对齐，(0, 0)", 0.502, 0.0, 0.004, 0.02),
    "cavity_2d_n250_box_lattice_translated_x1of3": ("轴对齐，(Δx/3, 0)", 0.502, 0.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls": ("只转墙，(0, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_x1of3": ("只转墙，(Δx/3, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_x2of3": ("只转墙，(2Δx/3, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_y1of2": ("只转墙，(0, Δx/2)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n500_box_half_spaces": ("轴对齐 500²，(0, 0)", 0.501, 0.0, 0.002, 0.01),
    "cavity_2d_n500_rot30_walls": ("只转墙 500²，(0, 0)", 0.501, 30.0, 0.002, 0.01),
}


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def turn_back(points: np.ndarray, degrees: float) -> np.ndarray:
    """Positions (N, >= 2) turned by -degrees about the origin (the box frame)."""
    angle = math.radians(-degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    out = np.array(points[:, :2], dtype=np.float64)
    return np.stack([cosine * out[:, 0] - sine * out[:, 1], sine * out[:, 0] + cosine * out[:, 1]], axis=1)


def first_layer_distances(box_positions: np.ndarray, half_width: float, spacing: float) -> np.ndarray:
    """round 2's first_layer: the distance to the nearest wall / dx of the fluid particles within 1.5 dx of a wall and
    not within 4 dx of two walls (the corners)."""
    gaps = half_width - np.abs(box_positions)
    nearest = gaps.min(axis=1)
    corner = (gaps < 4.0 * spacing).all(axis=1)
    keep = (nearest < 1.5 * spacing) & ~corner
    return nearest[keep] / spacing


def distance_summary(values: np.ndarray) -> dict:
    return {"samples": int(values.size), "median": float(np.median(values)), "p5": float(np.percentile(values, 5)),
            "p1": float(np.percentile(values, 1)), "min": float(values.min()),
            "below_floor": float((values < 0.25).mean()), "inside": float((values < 0.0).mean())}


def lattice(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    rows = []
    corner_rows = []
    for name, (label, half_width, degrees, spacing, h) in LATTICE_CASES.items():
        path = CASES / name / "case.yaml"
        case = load_case_v7(path)
        source = case.wall_source
        geometry = case.numerics.wall_crossing.geometry
        positions = np.asarray(case.initial.positions, dtype=np.float64)[np.asarray(case.initial.material_group) == 0]
        count = positions.shape[0]
        area, area_error = geometry_module.region_volume(geometry, (-0.75, -0.75, 0.0), (0.75, 0.75, 0.0))
        empty = None
        if geometry.lattice_fill is not None:
            fill = geometry.lattice_fill
            empty = geometry_module.lattice_fill(geometry, spacing, h, fill.extent_lower, fill.extent_upper).empty_count
        box = turn_back(positions, degrees)
        initial = distance_summary(first_layer_distances(box, half_width, spacing))
        rows.append({"name": name, "label": label, "fluid": count, "walls": source.count, "area": float(area),
                     "deficit": 1.0 - count * spacing * spacing / area, "first_layer": initial, "empty": empty})
        # the lid corners (box frame (-a, a) and (a, a)) and the wall particles within h of each, by body
        walls_box = turn_back(source.positions.astype(np.float64), degrees)
        bodies = np.asarray(source.body_ids)
        for corner_name, corner in (("左上（盖子的起点）", (-half_width, half_width)),
                                    ("右上（盖子的终点）", (half_width, half_width))):
            near = np.hypot(walls_box[:, 0] - corner[0], walls_box[:, 1] - corner[1]) < h
            corner_rows.append({"name": name, "label": label, "corner": corner_name, "walls": int(near.sum()),
                                "lid": int((near & (bodies == 1)).sum()), "fixed": int((near & (bodies == 0)).sum())})
        print(f"[round4] {name}: fluid {count:,}, walls {source.count:,}, deficit {100 * rows[-1]['deficit']:.3f} %",
              flush=True)
    lines = ["| 算例 | 流体粒子 | 空点 | 壁面粒子 | N Δx² 比区域面积少 | 第一层（起始点阵）中位数 / Δx | p5 | 最小 | "
             "< 0.25Δx |", "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        layer = row["first_layer"]
        empty = "—（OBJ）" if row["empty"] is None else f"{row['empty']:,}"
        lines.append(f"| {row['label']} | {row['fluid']:,} | {empty} | {row['walls']:,} | {100 * row['deficit']:.3f} % | "
                     f"{layer['median']:.3f} | {layer['p5']:.3f} | {layer['min']:.3f} | "
                     f"{100 * layer['below_floor']:.2f} % |")
    write_table("lattice.md", lines)
    lines = ["| 算例 | 盖角 | 距角点 h 以内的壁面粒子 | 归盖子（物体 1） | 归静止墙（物体 0） |", "|---|---|---|---|---|"]
    for row in corner_rows:
        lines.append(f"| {row['label']} | {row['corner']} | {row['walls']} | {row['lid']} | {row['fixed']} |")
    write_table("corners.md", lines)
    (TABLES / "lattice.json").write_text(json.dumps({"cases": rows, "corners": corner_rows}, indent=1),
                                         encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------------------ the cavity runs
def _round2():
    from experiment.wall_crossing import general_geometry_round2 as round2
    return round2


def run_groups() -> dict:
    """group -> (resolution, label, [(root, run), ...]); the round-2 references and round 4's runs."""
    round2 = _round2()
    local2, remote2 = round2.LOCAL, round2.REMOTE
    return {
        "axis_250": (250, "轴对齐（半空间，第二轮），均匀盖速", [(local2, f"half_spaces_final_r{i}") for i in (1, 2, 3)]),
        "walls_250": (250, "只转墙（第二轮），均匀盖速", [(local2, f"rot30_walls_g2_r{i}") for i in range(1, 6)]),
        "axis_500": (500, "轴对齐（半空间，第二轮），均匀盖速", [(local2, "n500_half_spaces_r1")]),
        "walls_500": (500, "只转墙（第二轮），均匀盖速", [(remote2, f"n500_rot30_walls_r{i}") for i in (1, 2)]),
        "walls_x1of3_250": (250, "只转墙，平移 (Δx/3, 0)", [(LOCAL, "walls_x1of3_r1")]),
        "walls_x2of3_250": (250, "只转墙，平移 (2Δx/3, 0)", [(LOCAL, "walls_x2of3_r1")]),
        "walls_y1of2_250": (250, "只转墙，平移 (0, Δx/2)", [(LOCAL, "walls_y1of2_r1")]),
        "axis_x1of3_250": (250, "轴对齐，平移 (Δx/3, 0)", [(LOCAL, "box_x1of3_r1")]),
        "axis_smooth_250": (250, "轴对齐，光滑盖速", [(LOCAL, "box_smooth_r1"), (LOCAL, "box_smooth_r2")]),
        "walls_smooth_250": (250, "只转墙，光滑盖速", [(LOCAL, "walls_smooth_r1"), (LOCAL, "walls_smooth_r2")]),
        "walls_x1of3_smooth_250": (250, "只转墙，平移 (Δx/3, 0)，光滑盖速", [(LOCAL, "walls_x1of3_smooth_r1")]),
        "axis_smooth_500": (500, "轴对齐，光滑盖速", [(REMOTE, "n500_box_smooth_r1")]),
        "walls_smooth_500": (500, "只转墙，光滑盖速", [(REMOTE, "n500_walls_smooth_r1")]),
    }


# The brief's window is t = 80-100. The runner stops at max(t_end, t_steady + 20): the smooth-lid runs were judged steady
# only at t = 90.7 (250^2; the 500^2 axis-aligned one at 89.5) and ran on, while the 500^2 walls-only run stopped at 100.
# Every round-4 run keeps its samples and snapshots from t = 80 on, so the analysis cuts each run at the same time and
# takes the last 20 time units (round2.analyse_one's window): 250^2 at 100.65 (the uniform-lid runs' last sample, 100.59),
# 500^2 at 100.0 (the walls-only run's last sample). analyse(..., runner_window=True) keeps the runner's own window.
FIXED_STOP = {250: 100.65, 500: 100.0}


def analyse(root: pathlib.Path, name: str, resolution: int = 250, runner_window: bool = False):
    """round2.analyse_one with the cache of the run's round; a round-4 run cut at FIXED_STOP[resolution] (cached as
    <name>_w80.json) unless runner_window."""
    round2 = _round2()
    if "round4" not in str(root):
        return round2.analyse_one(root, name)
    if runner_window:
        saved = round2.CACHE
        round2.CACHE = CACHE
        try:
            return round2.analyse_one(root, name)
        finally:
            round2.CACHE = saved
    cached = CACHE / f"{name}_w80.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    result = root / name / "result.json"
    if not result.exists() or json.loads(result.read_text(encoding="utf-8")).get("status") != "complete":
        print(f"[round4] {name}: not finished", flush=True)
        return None
    run = load_run(name, root=root)
    if run is None:
        return None
    keep = run["times"] <= FIXED_STOP[resolution]
    run = dict(run, times=run["times"][keep], kinetic_energy=run["kinetic_energy"][keep],
               arrays={key: value[keep] for key, value in run["arrays"].items()})
    reference = marchi2021()["extrema"]
    analysis = analyse_run(run, average_span=20.0, tolerance=1.0e-3, window=10.0, with_stream_function=True)
    stream = analysis["stream"] or {}
    values = {"psi_min": stream.get("psi_min_wall"), "u_min": analysis["extrema"]["u_min"]["value"],
              "v_max": analysis["extrema"]["v_max"]["value"], "v_min": analysis["extrema"]["v_min"]["value"]}
    deviation = {key: (100.0 * (abs(value) - abs(reference[key][0])) / abs(reference[key][0])
                       if value is not None else None) for key, value in values.items()}
    errors = analysis["errors"]
    entry = {"name": name, "root": str(root.relative_to(REPOSITORY_ROOT)).replace("\\", "/"), "values": values,
             "deviation": deviation, "l2_u": errors[("wall", "mls", "u")]["L2"], "l2_v": errors[("wall", "mls", "v")]["L2"],
             "window": analysis["window"], "samples": analysis["samples_in_window"], "snapshots": stream.get("snapshots"),
             "t_last": analysis["t_last"], "segments": len(run["segments"]), "cut_at": FIXED_STOP[resolution]}
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(entry, default=float), encoding="utf-8")
    print(f"[round4] {name}: window {analysis['window']}, {stream.get('snapshots')} snapshots, " + ", ".join(
        f"{key} {abs(values[key]):.5f}" for key in QUANTITIES if values[key] is not None), flush=True)
    return entry


def group_statistics(groups: dict, group: str, runner_window: bool = False):
    resolution, label, members = groups[group]
    runs = [entry for entry in (analyse(root, name, resolution, runner_window) for root, name in members)
            if entry is not None]
    if not runs:
        return None
    out = {"resolution": resolution, "label": label, "runs": [entry["name"] for entry in runs]}
    for key in QUANTITIES:
        for kind, source in (("deviation", lambda entry: entry["deviation"][key]),
                             ("value", lambda entry: abs(entry["values"][key]))):
            values = np.array([source(entry) for entry in runs], dtype=float)
            out.setdefault(kind, {})[key] = {"mean": float(values.mean()), "min": float(values.min()),
                                             "max": float(values.max()), "range": float(values.max() - values.min()),
                                             "values": values.tolist()}
    for key in ("l2_u", "l2_v"):
        values = np.array([entry[key] for entry in runs], dtype=float)
        out[key] = {"mean": float(values.mean()), "values": values.tolist()}
    return out


def mean_cell(entry: dict, kind: str, key: str, digits: int = 3) -> str:
    value = entry[kind][key]
    text = f"{value['mean']:+.{digits}f}" if kind == "deviation" else f"{value['mean']:.{digits + 2}f}"
    return text + (f"（{value['range']:.{digits}f}）" if len(value["values"]) > 1 and kind == "deviation" else
                   (f"（{value['range']:.{digits + 2}f}）" if len(value["values"]) > 1 else ""))


def cavity(arguments) -> int:
    groups = run_groups()
    present = {group: entry for group, entry in ((group, group_statistics(groups, group)) for group in groups) if entry}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "cavity_groups.json").write_text(json.dumps(present, indent=1, default=float), encoding="utf-8")
    axis = present.get("axis_250")

    # ---- (a) the translated cavity: per run the deviation from Marchi, and walls-only - axis-aligned (round 2's mean)
    lines = ["| 组（250²，均匀盖速） | 次数 | " + " | ".join(f"{SYMBOLS[key]}（%）" for key in QUANTITIES)
             + " | u(y) L2 | v(x) L2 |", "|---|---|---|---|---|---|---|---|"]
    order_a = ("axis_250", "axis_x1of3_250", "walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250")
    for group in order_a:
        entry = present.get(group)
        if entry:
            lines.append(f"| {entry['label']} | {len(entry['runs'])} | "
                         + " | ".join(mean_cell(entry, "deviation", key) for key in QUANTITIES)
                         + f" | {entry['l2_u']['mean']:.5f} | {entry['l2_v']['mean']:.5f} |")
    lines += ["", "对 Marchi 等 2021 的偏差（%）；括号里是组内极差（第二轮的轴对齐 3 次、只转墙 5 次）。", "",
              "| 只转墙 − 轴对齐（第二轮 250² 的平均），pp | " + " | ".join(SYMBOLS[key] for key in QUANTITIES) + " |",
              "|---|---|---|---|---|"]
    for group in ("walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250", "axis_x1of3_250"):
        entry = present.get(group)
        if entry and axis:
            label = entry["label"] + ("（对轴对齐 (0, 0)）" if group.startswith("axis") else "")
            lines.append(f"| {label} | " + " | ".join(
                f"{entry['deviation'][key]['mean'] - axis['deviation'][key]['mean']:+.3f}" for key in QUANTITIES) + " |")
    translated = [present[group] for group in ("walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250")
                  if group in present]
    if len(translated) > 1:
        lines.append("| 只转墙四种平移之间的极差（(0, 0) 取第二轮 5 次的平均） | " + " | ".join(
            f"{max(entry['deviation'][key]['mean'] for entry in translated) - min(entry['deviation'][key]['mean'] for entry in translated):.3f}"
            for key in QUANTITIES) + " |")
        if present.get("walls_250"):
            lines.append("| 对照：第二轮只转墙 (0, 0) 5 次的组内极差 | " + " | ".join(
                f"{present['walls_250']['deviation'][key]['range']:.3f}" for key in QUANTITIES) + " |")
    write_table("translated.md", lines)

    # ---- (b) the smooth lid: values and walls-only - axis-aligned in % of the axis-aligned value
    lines = ["| 分辨率 | 组 | 次数 | " + " | ".join(f"\\|{SYMBOLS[key]}\\|" for key in QUANTITIES) + " |",
             "|---|---|---|---|---|---|---|"]
    for group in ("axis_smooth_250", "walls_smooth_250", "walls_x1of3_smooth_250", "axis_smooth_500",
                  "walls_smooth_500"):
        entry = present.get(group)
        if entry:
            lines.append(f"| {entry['resolution']}² | {entry['label']} | {len(entry['runs'])} | "
                         + " | ".join(mean_cell(entry, "value", key, digits=3) for key in QUANTITIES) + " |")
    lines += ["", "四个极值的大小（窗口 80–100：每个运行截在 t = 100.65 / 100.0，取最后 20 个时间单位；运行器自己判定的"
              "窗口见最后两行和 runs.md。速度以盖子的最大速度为 1，ψ 以 U L 为单位）；括号里是两次之差。", "",
              "| (\\|只转墙\\| − \\|轴对齐\\|) / \\|轴对齐\\|（%） | 分辨率 | " + " | ".join(SYMBOLS[key] for key in QUANTITIES)
              + " | 散布（两组较大的极差，%） |", "|---|---|---|---|---|---|---|"]
    gaps = {}
    for label, first, second in (("光滑盖速", "walls_smooth", "axis_smooth"),
                                 ("光滑盖速，只转墙平移 (Δx/3, 0)", "walls_x1of3_smooth", "axis_smooth"),
                                 ("均匀盖速（第二轮，同一种算法）", "walls", "axis")):
        for resolution in (250, 500):
            one, two = present.get(f"{first}_{resolution}"), present.get(f"{second}_{resolution}")
            if not one or not two:
                continue
            cells, scatter = [], 0.0
            for key in QUANTITIES:
                gap = 100.0 * (one["value"][key]["mean"] - two["value"][key]["mean"]) / two["value"][key]["mean"]
                gaps.setdefault(label, {}).setdefault(key, {})[resolution] = gap
                cells.append(f"{gap:+.3f}")
                for entry in (one, two):
                    if len(entry["value"][key]["values"]) > 1:
                        scatter = max(scatter, 100.0 * entry["value"][key]["range"] / two["value"][key]["mean"])
            lines.append(f"| {label} | {resolution}² | " + " | ".join(cells) + f" | {scatter:.3f} |")
    # the same with the runner's own windows (250^2 smooth lid 90.7-110.7; the 500^2 pair's windows differ)
    for label, first, second in (("光滑盖速（运行器的窗口）", "walls_smooth", "axis_smooth"),
                                 ("光滑盖速，平移 (Δx/3, 0)（运行器的窗口）", "walls_x1of3_smooth", "axis_smooth")):
        for resolution in (250, 500):
            one = group_statistics(groups, f"{first}_{resolution}", runner_window=True) \
                if f"{first}_{resolution}" in groups else None
            two = group_statistics(groups, f"{second}_{resolution}", runner_window=True) \
                if f"{second}_{resolution}" in groups else None
            if not one or not two:
                continue
            windows = []
            for group_name in (f"{first}_{resolution}", f"{second}_{resolution}"):
                for root, name in groups[group_name][2]:
                    entry = analyse(root, name, resolution, runner_window=True)
                    if entry:
                        windows.append(f"{entry['window'][0]:.1f}–{entry['window'][1]:.1f}")
            cells = [f"{100.0 * (one['value'][key]['mean'] - two['value'][key]['mean']) / two['value'][key]['mean']:+.3f}"
                     for key in QUANTITIES]
            lines.append(f"| {label} | {resolution}² | " + " | ".join(cells)
                         + f" | 窗口 {', '.join(sorted(set(windows)))} |")
    lines += ["", "上面几行的窗口：每个本轮运行在 t = 100.65（250²）/ 100.0（500²）截断后取最后 20 个时间单位，"
              "即 80.6–100.6 / 79.8–99.8（任务书的 80–100）。"]
    write_table("smooth_lid.md", lines)
    (CACHE / "smooth_lid_gaps.json").write_text(json.dumps(gaps, indent=1), encoding="utf-8")

    # ---- the per-run table (every run of round 4, values and deviations)
    lines = ["| 运行 | 组 | t 窗口 | " + " | ".join(f"\\|{SYMBOLS[key]}\\|" for key in QUANTITIES) + " | "
             + " | ".join(f"{SYMBOLS[key]} 对 Marchi（%）" for key in QUANTITIES) + " |", "|---|---|---|" + "---|" * 8]
    for group, (resolution, label, members) in groups.items():
        for root, name in members:
            if "round4" not in str(root):
                continue
            entry = analyse(root, name, resolution)
            if entry:
                window = entry.get("window")
                window_text = f"{window[0]:.1f}–{window[1]:.1f}" if isinstance(window, (list, tuple)) else str(window)
                lines.append(f"| {name} | {label} | {window_text} | "
                             + " | ".join(f"{abs(entry['values'][key]):.5f}" for key in QUANTITIES) + " | "
                             + " | ".join(f"{entry['deviation'][key]:+.3f}" for key in QUANTITIES) + " |")
    write_table("runs.md", lines)

    # ---- figure: (a) every walls-only gap at 250^2, the uniform lid at four translations and the smooth lid at two (and
    # the axis-aligned cavity's own shift); (b) the gap at (0, 0) against the resolution, uniform and smooth lid
    from matplotlib.lines import Line2D
    plt = _round2().style()
    figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1.55, 1.0]},
                                constrained_layout=True)
    colours = {"psi_min": "#1f3b73", "u_min": "#2a9d8f", "v_max": "#e76f51", "v_min": "#8e5ea2"}
    markers = {"psi_min": "o", "u_min": "s", "v_max": "^", "v_min": "D"}
    offsets = {"psi_min": -0.18, "u_min": -0.06, "v_max": 0.06, "v_min": 0.18}

    def deviation_gap(group: str):
        entry = present.get(group)
        if not entry or not axis:
            return None
        return {key: (entry["deviation"][key]["mean"] - axis["deviation"][key]["mean"],
                      entry["deviation"][key]["min"] - axis["deviation"][key]["mean"],
                      entry["deviation"][key]["max"] - axis["deviation"][key]["mean"]) for key in QUANTITIES}

    def value_gap(first: str, second: str):
        one, two = present.get(first), present.get(second)
        if not one or not two:
            return None
        out = {}
        for key in QUANTITIES:
            base = two["value"][key]["mean"]
            out[key] = tuple(100.0 * (one["value"][key][kind] - base) / base for kind in ("mean", "min", "max"))
        return out

    categories = [("uniform\n(0, 0)", deviation_gap("walls_250")),
                  ("uniform\n(Δx/3, 0)", deviation_gap("walls_x1of3_250")),
                  ("uniform\n(2Δx/3, 0)", deviation_gap("walls_x2of3_250")),
                  ("uniform\n(0, Δx/2)", deviation_gap("walls_y1of2_250")),
                  ("smooth\n(0, 0)", value_gap("walls_smooth_250", "axis_smooth_250")),
                  ("smooth\n(Δx/3, 0)", value_gap("walls_x1of3_smooth_250", "axis_smooth_250")),
                  ("axis-aligned\n(Δx/3, 0)", deviation_gap("axis_x1of3_250"))]
    with open(FIGURES / "round4_cavity.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "series", "quantity", "x", "value", "low", "high"])
        for index, (text, cell) in enumerate(categories):
            if cell is None:
                continue
            for key in QUANTITIES:
                value, low, high = cell[key]
                writer.writerow(["a", text.replace("\n", " "), key, index, f"{value:.5f}", f"{low:.5f}", f"{high:.5f}"])
                x = index + offsets[key]
                axes[0].plot(x, value, markers[key], color=colours[key], markersize=4.2,
                             markeredgecolor="white", markeredgewidth=0.5)
                if high - low > 1e-9:
                    axes[0].plot([x, x], [low, high], color=colours[key], linewidth=0.7)
        axes[0].axhline(0.0, color="0.7", linewidth=0.5)
        axes[0].axvline(3.5, color="0.85", linewidth=0.6)
        axes[0].axvline(5.5, color="0.85", linewidth=0.6)
        axes[0].set_xticks(range(len(categories)))
        axes[0].set_xticklabels([text for text, _ in categories], fontsize=6.3)
        axes[0].set_ylabel("walls turned − axis-aligned (pp / %)")
        axes[0].set_title("(a) 250²: lattice translation, uniform and smooth lid", fontsize=8)
        axes[0].grid(axis="y", color="0.93", linewidth=0.5)
        series_b = [("均匀盖速（第二轮，同一种算法）", "-"), ("光滑盖速", "--")]
        for label, style in series_b:
            for key in QUANTITIES:
                by_resolution = gaps.get(label, {}).get(key, {})
                points = [(1.0 / resolution, by_resolution[resolution]) for resolution in (250, 500)
                          if resolution in by_resolution]
                if not points:
                    continue
                for x, value in points:
                    writer.writerow(["b", label, key, f"{x:.6f}", f"{value:.5f}", "", ""])
                axes[1].plot([x for x, _ in points], [value for _, value in points], style, marker=markers[key],
                             color=colours[key], markersize=3.8, linewidth=0.9, markeredgecolor="white",
                             markeredgewidth=0.5)
        axes[1].axhline(0.0, color="0.7", linewidth=0.5)
        axes[1].set_xlim(0.0, 0.0047)
        axes[1].set_xticks([0.002, 0.004])
        axes[1].set_xticklabels(["500²", "250²"])
        axes[1].set_ylabel("walls turned − axis-aligned, (0, 0) (%)")
        axes[1].set_title("(b) against the resolution", fontsize=8)
        axes[1].grid(axis="y", color="0.93", linewidth=0.5)
    handles = [Line2D([], [], marker=markers[key], color=colours[key], linestyle="none", markersize=4.5,
                      label=SYMBOLS[key]) for key in QUANTITIES]
    handles += [Line2D([], [], color="0.35", linestyle="-", linewidth=0.9, label="uniform lid (round 2)"),
                Line2D([], [], color="0.35", linestyle="--", linewidth=0.9, label="smooth lid")]
    figure.legend(handles=handles, loc="outside upper center", ncol=6, fontsize=7)
    figure.savefig(FIGURES / "round4_cavity.png", dpi=200)
    return 0


def timing(arguments) -> int:
    """logs/general_geometry/round4/timing/run_timing.sh: ca653b2 (this) against f1a2f6a (base), the chain bench,
    three rounds, base and this interleaved in every round -> table timing.md (steps / s, median of three)."""
    import re
    import statistics
    root = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "timing"
    trials = {}
    pattern = re.compile(r"\[throughput\] round \d+ (\S+) K=1: ([\d.]+) steps/s, drift (\S+), exit code (\d+)")
    for path in sorted(root.glob("*_r*_*.out")):
        build = path.name.split("_r")[0]
        for match in pattern.finditer(path.read_text(encoding="utf-8", errors="replace")):
            label, value, drift, code = match.groups()
            trials.setdefault(label, {}).setdefault(build, []).append((float(value), drift.rstrip(","), int(code)))
    names = {"n250": "2-D 250² 方腔（盒子写成半空间）", "couette_r20": "Taylor–Couette R1/h = 20",
             "n1000": "2-D 1000² 方腔（盒子写成半空间）", "n100_3d": "3-D N = 100 方腔（盒子写成半空间）"}
    lines = ["| 算例 | f1a2f6a：步/秒（三轮） | ca653b2：步/秒（三轮） | 中位数之比 − 1 | 漂移 / 退出码 |",
             "|---|---|---|---|---|"]
    for label in ("n250", "couette_r20", "n1000", "n100_3d"):
        entry = trials.get(label, {})
        base, this = entry.get("base", []), entry.get("this", [])
        if not base or not this:
            continue
        base_median = statistics.median(value for value, _, _ in base)
        this_median = statistics.median(value for value, _, _ in this)
        clean = all(drift == "0" and code == 0 for _, drift, code in base + this)
        lines.append(f"| {names[label]} | {base_median:,.1f}（{' / '.join(f'{v:,.1f}' for v, _, _ in base)}） | "
                     f"{this_median:,.1f}（{' / '.join(f'{v:,.1f}' for v, _, _ in this)}） | "
                     f"{100.0 * (this_median / base_median - 1.0):+.2f} % | {'全 0 / 0' if clean else '见日志'} |")
    lines += ["", "链式 bench（深度 2），设备 1，两张卡空闲；每一轮先 f1a2f6a（工作树 r4base）再 ca653b2；"
              "比值 > 0 表示本分支更快。"]
    write_table("timing.md", lines)
    return 0


def run_dt(root: pathlib.Path, name: str) -> float:
    heartbeat = json.loads((root / name / "heartbeat.json").read_text(encoding="utf-8"))
    return float(heartbeat["time"]) / float(heartbeat["step"])


def pair_counters(arguments) -> int:
    """The non-finite check's pair counters (pair_counters.jsonl: every 1000 or 2000 steps) over the window t = 80-100:
    per step the pairs, the share with phi below the floor, the pairs on the solid side (phi_k* < 0). Every pair counts
    twice per step (the fused pass and force both run the counted pair geometry, since 7f00442); the shares do not
    depend on it, the per-step counts are halved here."""
    groups = run_groups()
    lines = ["| 组 | 运行 | 每步壁面对 | 下限起作用的比例 | 每步穿进固体的壁面对（平均） | 最坏的计数间隔（每步） |",
             "|---|---|---|---|---|---|"]
    for group, (resolution, label, members) in groups.items():
        for root, name in members:
            path = root / name / "pair_counters.jsonl"
            if "round4" not in str(root) or not path.exists():
                continue                    # round 2's runs (be8ab10) counted every pair once: see its report
            dt = run_dt(root, name)
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            window = [record for record in records if 80.0 <= record["step"] * dt <= 100.5]
            if not window:
                continue
            steps = sum(record["steps"] for record in window)
            pairs = sum(record["pairs"] for record in window) / 2.0
            floor = sum(record["floor_pairs"] for record in window) / 2.0
            solid = sum(record["solid_side_pairs"] for record in window) / 2.0
            worst = max(record["solid_side_pairs"] / 2.0 / record["steps"] for record in window)
            lines.append(f"| {label} | {name} | {pairs / steps:,.0f} | {100 * floor / pairs:.2f} % | {solid / steps:.1f} | "
                         f"{worst:.1f} |")
    lines += ["", "窗口 t = 80–100 的计数（非有限值检查每 1000 步一条，远端 2000 步）。每对在融合遍和受力里各数一次，"
              "表里已除以 2。"]
    write_table("pair_counters.md", lines)
    return 0


def first_layer(arguments) -> int:
    """round 2's first_layer for round 4's groups (and round 2's references): the distance of the fluid particles
    within 1.5 dx of a wall (4 dx from a corner) to that wall / dx, window snapshots, the box frame."""
    groups = run_groups()
    half_widths = {250: 0.502, 500: 0.501}
    edges = np.linspace(-0.25, 1.5, 71)
    results = {}
    for group, (resolution, label, members) in groups.items():
        spacing = 1.0 / resolution
        distances = []
        for root, name in members:
            directory = root / name / "snapshots"                  # the runner keeps them from t = 80 on
            dt = run_dt(root, name) if (root / name / "heartbeat.json").exists() else None
            for path in sorted(directory.glob("t*.npz")):
                if dt is not None and "round4" in str(root) and int(path.stem[1:]) * dt > FIXED_STOP[resolution]:
                    continue                                       # the fixed window 80-100 (see analyse)
                with np.load(path) as archive:
                    material = archive["material"]
                    positions = archive["positions"].astype(np.float64)[:, :2]
                distances.append(first_layer_distances(positions[material == 0], half_widths[resolution], spacing))
        if distances:
            results[group] = (resolution, label, np.concatenate(distances))
    lines = ["| 分辨率 | 组 | 样本（快照 × 粒子） | 中位数 / Δx | p5 / Δx | p1 / Δx | 最小 / Δx | < 0.25 Δx 的比例 | < 0 的比例 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for group, (resolution, label, values) in results.items():
        summary = distance_summary(values)
        lines.append(f"| {resolution}² | {label} | {summary['samples']:,} | {summary['median']:.3f} | {summary['p5']:.3f} | "
                     f"{summary['p1']:.3f} | {summary['min']:.3f} | {100 * summary['below_floor']:.2f} % | "
                     f"{100 * summary['inside']:.3f} % |")
    lines += ["", "离墙 1.5 Δx 以内、离角 4 Δx 以外的流体粒子到最近墙面的距离；t = 80–100 的快照（盒子坐标，转回后）。"]
    write_table("first_layer.md", lines)
    plt = _round2().style()
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True, constrained_layout=True)
    palette = ["#1f3b73", "#2a9d8f", "#e76f51", "#8e5ea2", "#9a9a9a", "#c9a227"]
    with open(FIGURES / "first_layer.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "bin_low_over_dx", "bin_high_over_dx", "density"])
        for axis, chosen, title in ((axes[0], ("walls_250", "walls_x1of3_250", "walls_x2of3_250", "walls_y1of2_250",
                                               "axis_x1of3_250"), "(a) 250², uniform lid"),
                                    (axes[1], ("axis_smooth_250", "walls_smooth_250", "walls_x1of3_smooth_250",
                                               "walls_smooth_500"), "(b) smooth lid")):
            for colour, group in zip(palette, chosen):
                if group not in results:
                    continue
                density, _ = np.histogram(results[group][2], bins=edges, density=True)
                for low, high, value in zip(edges[:-1], edges[1:], density):
                    writer.writerow([group, f"{low:.4f}", f"{high:.4f}", f"{value:.6f}"])
                axis.step(edges[:-1], density, where="post", color=colour, linewidth=0.9, label=group)
            axis.axvline(0.25, color="0.6", linewidth=0.5, linestyle="--")
            axis.set_xlim(edges[0], edges[-1])
            axis.set_title(title)
            axis.set_xlabel("distance to the wall / dx")
            axis.legend(fontsize=6)
        axes[0].set_ylabel("probability density")
    figure.savefig(FIGURES / "first_layer.png", dpi=200)
    return 0


def run_velocity_kernel(device: int, bodies: np.ndarray, points: np.ndarray, body_ids: np.ndarray,
                        specialization: dict) -> np.ndarray:
    """shaders/_test_wall_velocity.comp (wall_crossing_body_velocity) on one device: the body table at set 1 binding
    13, the points at 30, the results at 31; spec consts from the dict. Returns (N, 3) float32."""
    import os
    import struct
    import subprocess
    import tempfile
    os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
    from experiment.v7 import compile_shaders_v7
    from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
    import vulkan as vk
    shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
    with tempfile.TemporaryDirectory() as temporary:
        spirv_path = pathlib.Path(temporary) / "test_wall_velocity.spv"
        result = subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", "-O", "-I", str(shader_directory),
                                 str(shader_directory / "_test_wall_velocity.comp"), "-o", str(spirv_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"glslc: {result.stderr}")
        code = spirv_path.read_bytes()
    context = VulkanContextV7.create(device_index=device, enable_validation=False, application_name="round4_profile")
    device_handle = context.device
    created = []

    def buffer(size: int, data: bytes | None = None):
        handle = vk.vkCreateBuffer(device_handle, vk.VkBufferCreateInfo(
            size=size, usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        requirements = vk.vkGetBufferMemoryRequirements(device_handle, handle)
        type_index = context.find_memory_type(requirements.memoryTypeBits, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                              | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        memory = vk.vkAllocateMemory(device_handle, vk.VkMemoryAllocateInfo(allocationSize=requirements.size,
                                                                            memoryTypeIndex=type_index), None)
        vk.vkBindBufferMemory(device_handle, handle, memory, 0)
        if data is not None:
            mapped = vk.vkMapMemory(device_handle, memory, 0, size, 0)
            np.frombuffer(mapped, dtype=np.uint8, count=size)[:] = np.frombuffer(data, dtype=np.uint8)
            vk.vkUnmapMemory(device_handle, memory)
        created.append((handle, memory))
        return handle, memory

    count = points.shape[0]
    inputs = np.zeros((count, 4), dtype=np.float32)
    inputs[:, :3] = points
    inputs[:, 3] = np.asarray(body_ids, dtype=np.uint32).view(np.float32)
    body_buffer = buffer(bodies.nbytes, np.ascontiguousarray(bodies, dtype=np.float32).tobytes())
    point_buffer = buffer(inputs.nbytes, inputs.tobytes())
    result_size = count * 16
    result_buffer = buffer(result_size)
    bindings = [vk.VkDescriptorSetLayoutBinding(binding=binding, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                for binding in (13, 30, 31)]
    empty_layout = vk.vkCreateDescriptorSetLayout(device_handle, vk.VkDescriptorSetLayoutCreateInfo(bindingCount=0), None)
    set_layout = vk.vkCreateDescriptorSetLayout(device_handle, vk.VkDescriptorSetLayoutCreateInfo(
        bindingCount=len(bindings), pBindings=bindings), None)
    pipeline_layout = vk.vkCreatePipelineLayout(device_handle, vk.VkPipelineLayoutCreateInfo(
        setLayoutCount=2, pSetLayouts=[empty_layout, set_layout]), None)
    module = vk.vkCreateShaderModule(device_handle, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
    entries = sorted(specialization.items())
    blob = b"".join(struct.pack("<I", value) for _, value in entries)
    map_entries = [vk.VkSpecializationMapEntry(constantID=constant, offset=4 * index, size=4)
                   for index, (constant, _) in enumerate(entries)]
    data = vk.ffi.new("uint8_t[]", blob)
    info = vk.VkSpecializationInfo(mapEntryCount=len(map_entries), pMapEntries=map_entries, dataSize=len(blob),
                                   pData=data)
    stage = vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName="main",
                                               pSpecializationInfo=info)
    pipeline = vk.vkCreateComputePipelines(device_handle, None, 1, [vk.VkComputePipelineCreateInfo(
        stage=stage, layout=pipeline_layout)], None)[0]
    pool = vk.vkCreateDescriptorPool(device_handle, vk.VkDescriptorPoolCreateInfo(
        maxSets=1, poolSizeCount=1, pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                                         descriptorCount=3)]), None)
    descriptor_set = vk.vkAllocateDescriptorSets(device_handle, vk.VkDescriptorSetAllocateInfo(
        descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[set_layout]))[0]
    writes = [vk.VkWriteDescriptorSet(dstSet=descriptor_set, dstBinding=binding, descriptorCount=1,
                                      descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=handle, offset=0, range=size)])
              for binding, (handle, _), size in ((13, body_buffer, bodies.nbytes), (30, point_buffer, inputs.nbytes),
                                                 (31, result_buffer, result_size))]
    vk.vkUpdateDescriptorSets(device_handle, len(writes), writes, 0, None)
    command = vk.vkAllocateCommandBuffers(device_handle, vk.VkCommandBufferAllocateInfo(
        commandPool=context.command_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
    vk.vkBeginCommandBuffer(command, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
    vk.vkCmdBindPipeline(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
    vk.vkCmdBindDescriptorSets(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1, 1, [descriptor_set], 0,
                               None)
    vk.vkCmdDispatch(command, (count + 63) // 64, 1, 1)
    vk.vkEndCommandBuffer(command)
    context.submit_and_wait(command)
    mapped = vk.vkMapMemory(device_handle, result_buffer[1], 0, result_size, 0)
    results = np.frombuffer(mapped, dtype=np.float32, count=count * 4).copy().reshape(count, 4)[:, :3]
    vk.vkUnmapMemory(device_handle, result_buffer[1])
    vk.vkFreeCommandBuffers(device_handle, context.command_pool, 1, [command])
    vk.vkDestroyDescriptorPool(device_handle, pool, None)
    vk.vkDestroyPipeline(device_handle, pipeline, None)
    vk.vkDestroyShaderModule(device_handle, module, None)
    vk.vkDestroyPipelineLayout(device_handle, pipeline_layout, None)
    vk.vkDestroyDescriptorSetLayout(device_handle, set_layout, None)
    vk.vkDestroyDescriptorSetLayout(device_handle, empty_layout, None)
    for handle, memory in created:
        vk.vkDestroyBuffer(device_handle, handle, None)
        vk.vkFreeMemory(device_handle, memory, None)
    context.destroy()
    return results


def profile_unit(arguments) -> int:
    """The smooth lid's v_w on the GPU (the solver's wall_crossing_body_velocity, spec const 153 = 1) against the
    float64 formula (wall_geometry_v7.body_velocity), for the 250^2 axis-aligned and walls-only smooth-lid cases: points
    along the lid (s from -0.1 to 1.1) and random points within h of it, both bodies; spec const 140 = 0 (the cases'
    translation-only path) and 1 (the general body formula). Also 153 = 0 on the same table: the uniform lid."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    rng = np.random.default_rng(4)
    lines = ["| 算例 | 特化常量 140 | 153 | 点 | 最大 \\|v_GPU − v_float64\\| | 最大 \\|f_GPU − f\\| | f 在两端（s = 0、1） | "
             "f 的最大（s = 1/2） |", "|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for name, degrees, half_width in (("cavity_2d_n250_box_half_spaces_smooth_lid", 0.0, 0.502),
                                      ("cavity_2d_n250_rot30_walls_smooth_lid", 30.0, 0.502)):
        case = load_case_v7(CASES / name / "case.yaml")
        geometry = case.numerics.wall_crossing.geometry
        table = geometry_module.body_table(geometry)
        angle = math.radians(degrees)
        turn = np.array([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
        along = np.concatenate([np.linspace(-0.1, 1.1, 1201), [0.0, 1.0, 0.5]])
        box = np.zeros((along.size, 3))
        box[:, 0] = -half_width + 2.0 * half_width * along
        box[:, 1] = half_width
        scatter = np.zeros((4000, 3))
        scatter[:, 0] = rng.uniform(-half_width - 0.02, half_width + 0.02, 4000)
        scatter[:, 1] = half_width + rng.uniform(-0.02, 0.02, 4000)
        points = np.concatenate([box, scatter]) @ turn.T
        bodies = np.concatenate([np.ones(points.shape[0], dtype=np.uint32),
                                 np.zeros(points.shape[0], dtype=np.uint32)])
        points = np.concatenate([points, points])
        points32 = points.astype(np.float32)
        reference = geometry_module.body_velocity(geometry, bodies, points32.astype(np.float64))
        lid = geometry.bodies[1]
        speed = float(np.linalg.norm(lid.velocity))
        for motion in (0, 1):
            for profile in (1, 0):
                gpu = run_velocity_kernel(arguments.device, table, points32, bodies,
                                          {30: 2, 140: motion, 143: 1, 153: profile})
                expected = reference if profile else geometry_module.body_velocity(
                    geometry_module.WallGeometry(primitives=geometry.primitives, bodies=tuple(
                        geometry_module.Body(velocity=body.velocity) for body in geometry.bodies), dimension=2),
                    bodies, points32.astype(np.float64))
                error = float(np.abs(gpu - expected).max())
                lid_rows = bodies == 1
                factor_gpu = np.linalg.norm(gpu[lid_rows], axis=1) / speed
                factor = np.linalg.norm(expected[lid_rows], axis=1) / speed
                ends = factor_gpu[along.size - 3:along.size - 1]
                middle = float(factor_gpu[along.size - 1])
                verdicts.append(error < 1e-5)
                lines.append(f"| {name} | {motion} | {profile} | {points.shape[0]:,} | {error:.2e} | "
                             f"{float(np.abs(factor_gpu - factor).max()):.2e} | {ends[0]:.2e}, {ends[1]:.2e} | "
                             f"{middle:.7f} |")
                print(lines[-1], flush=True)
    write_table("profile_unit.md", lines)
    return 0 if all(verdicts) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("lattice", "profile_unit", "cavity", "first_layer", "pair_counters",
                                            "timing"))
    parser.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"lattice": lattice, "profile_unit": profile_unit, "cavity": cavity, "first_layer": first_layer,
            "pair_counters": pair_counters, "timing": timing}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
