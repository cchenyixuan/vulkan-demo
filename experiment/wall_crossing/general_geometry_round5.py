"""
general_geometry_round5.py - the analyses of round 5 of claude/general_geometry_report.md (第五轮（诊断）): is the
oblique-wall deficit on the wall side or on the fluid side? The 30-degree cavity with the smooth lid, the wall particles
and the fluid particles each from the lattice turned with the cavity ("parallel") or the axis-aligned one ("cut").

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_round5 <command>

lattice      per case (the loader, no GPU): fluid and wall particles, N_f dx^2 / L^2, the first layer of the initial
             fluid (distance to the wall / dx, round 4's rule) and the depth of the first wall row; the checks that a
             mixed case's fluid is the other cases' fluid and its walls the other cases' walls, and that the 500^2
             lattice fill at (0, 0) gives the OBJ particles of the main series -> tables lattice.md, lattice_checks.md
cavity       the four extrema of every run (round 4's analysis: psi_min from the snapshots, u_min / v_max / v_min from the
             centre lines) over two fixed windows, 80-100 (each run cut at t = 100.65 / 100.0) and 90-110 (cut at
             110.05 at both resolutions), and each combination - axis-aligned in % of the axis-aligned value; the uniform-lid 500^2
             translation -> tables cavity.md, runs.md, translation.md, figure round5_cavity.png + csv
near_wall    the first layer in the window's snapshots (all four walls, corners out), the fluid particles inside the
             solid per unit wall length, the pair counters (pairs on the solid side per step per unit wall length)
             -> table near_wall.md, figure first_layer.png + csv
profile      250^2: the tangential velocity on the normal through the bottom wall's midpoint (the vertical centre line,
             the box frame), window 80-100, against the axis-aligned cavity, and the equivalent wall displacement e
             (u(d) ~ u_axis(d - e): e = -du / u_axis'), from the time-averaged MLS line and from particle bins (as
             claude/wall_store_report.md 16.4, 3.1) -> table profile.md, figure profile.png + csv; SUPPLEMENT: the same
             fit at the midpoints of the lid and the side walls -> table profile_walls.md
holes        the first fluid layer near the walls in checkpoints, by the depth of the nearest wall particle (where the cut
             wall rows lie deep, the fluid comes close) -> table wall_holes.md
Runs: logs/general_geometry/round5/cavity/cavity (250^2, local), logs/general_geometry/round5/remote/cavity (500^2) and
round 4's (cut + cut, axis-aligned); per-run analyses cached in logs/general_geometry/round5/run_analysis/.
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

from experiment.wall_crossing import general_geometry_round4 as round4  # noqa: E402

LOCAL = REPOSITORY_ROOT / "logs" / "general_geometry" / "round5" / "cavity" / "cavity"
REMOTE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round5" / "remote" / "cavity"
EXTRA = REPOSITORY_ROOT / "logs" / "general_geometry" / "round5" / "extra" / "cavity"
CACHE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round5" / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round5"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
QUANTITIES = round4.QUANTITIES
SYMBOLS = round4.SYMBOLS
HALF_WIDTH = {250: 0.502, 500: 0.501}
# the two windows: each run cut at this time, the last 20 time units (round 4's FIXED_STOP for 80-100; 90-110: the runs
# with t_end 110 stop at t = 110.01, their last sample at 109.8-110.0)
WINDOWS = {"80-100": {250: 100.65, 500: 100.0}, "90-110": {250: 110.05, 500: 110.05}}
COMBINATION_LABELS = {"cut_cut": "壁面切开 + 流体切开（只转墙）", "par_par": "壁面平行 + 流体平行（整体旋转）",
                      "par_cut": "壁面平行 + 流体切开", "cut_par": "壁面切开 + 流体平行"}


def groups() -> dict:
    """group -> (resolution, combination or 'axis', label, [(root, run), ...])."""
    local4, remote4 = round4.LOCAL, round4.REMOTE
    return {
        "axis_250": (250, "axis", "轴对齐（第四轮）", [(local4, "box_smooth_r1"), (local4, "box_smooth_r2")]),
        "cut_cut_250": (250, "cut_cut", COMBINATION_LABELS["cut_cut"] + "（第四轮）",
                        [(local4, "walls_smooth_r1"), (local4, "walls_smooth_r2")]),
        "par_par_250": (250, "par_par", COMBINATION_LABELS["par_par"], [(LOCAL, "all_smooth_r1"), (LOCAL, "all_smooth_r2")]),
        "par_cut_250": (250, "par_cut", COMBINATION_LABELS["par_cut"],
                        [(LOCAL, "wall_parallel_fluid_cut_r1"), (LOCAL, "wall_parallel_fluid_cut_r2")]),
        # every run of it failed (a lost particle or a collapse before t = 16): none in the statistics
        "cut_par_250": (250, "cut_par", COMBINATION_LABELS["cut_par"],
                        [(LOCAL, f"wall_cut_fluid_parallel_r{index}") for index in (1, 2, 3, 4)]),
        "axis_500": (500, "axis", "轴对齐（第四轮）", [(remote4, "n500_box_smooth_r1")]),
        "cut_cut_500": (500, "cut_cut", COMBINATION_LABELS["cut_cut"] + "（第四轮）", [(remote4, "n500_walls_smooth_r1")]),
        "par_par_500": (500, "par_par", COMBINATION_LABELS["par_par"], [(REMOTE, "n500_all_smooth_r1")]),
        "par_cut_500": (500, "par_cut", COMBINATION_LABELS["par_cut"], [(REMOTE, "n500_wall_parallel_fluid_cut_r1")]),
        # run locally (the remote ran the other three): the 250^2 runs gave no result
        "cut_par_500": (500, "cut_par", COMBINATION_LABELS["cut_par"], [(EXTRA, "n500_wall_cut_fluid_parallel_r1")]),
        # the 90-110 window of the 500^2 references: round 4's runs stopped at 109.5 / 100.0; repeated to t = 110
        "axis_500_repeat": (500, "axis", "轴对齐（本轮重跑到 t = 110）", [(EXTRA, "n500_box_smooth_r2")]),
        "cut_cut_500_repeat": (500, "cut_cut", COMBINATION_LABELS["cut_cut"] + "（本轮重跑到 t = 110）",
                               [(EXTRA, "n500_walls_smooth_r2")]),
    }


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def finished(root: pathlib.Path, name: str) -> bool:
    result = root / name / "result.json"
    return result.exists() and json.loads(result.read_text(encoding="utf-8")).get("status") == "complete"


# ------------------------------------------------------------------------------------------------ the cavity runs
def analyse(root: pathlib.Path, name: str, resolution: int, window: str):
    """round 4's analyse (round2.analyse_one's analysis: last 20 time units) with the run cut at WINDOWS[window]
    [resolution]; None when the run has not finished or stopped more than 0.3 time units before the cut. Cached in
    CACHE/<name>_<window>.json with the window means of the dense centre lines (for profile)."""
    stop = WINDOWS[window][resolution]
    cached = CACHE / (f"{name}_{window}.json" if window == "80-100" else f"{name}_{window}_cut{stop:g}.json")
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    if not finished(root, name):
        print(f"[round5] {name}: not finished", flush=True)
        return None
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    run = load_run(name, root=root)
    if run is None:
        return None
    if float(run["times"].max()) < stop - 0.3:
        entry = {"name": name, "missing": f"stopped at t = {float(run['times'].max()):.2f} < {stop}"}
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(entry), encoding="utf-8")
        return entry
    keep = run["times"] <= stop
    run = dict(run, times=run["times"][keep], kinetic_energy=run["kinetic_energy"][keep],
               arrays={key: value[keep] for key, value in run["arrays"].items()})
    reference = marchi2021()["extrema"]
    analysis = analyse_run(run, average_span=20.0, tolerance=1.0e-3, window=10.0, with_stream_function=True)
    stream = analysis["stream"] or {}
    values = {"psi_min": stream.get("psi_min_wall"), "u_min": analysis["extrema"]["u_min"]["value"],
              "v_max": analysis["extrema"]["v_max"]["value"], "v_min": analysis["extrema"]["v_min"]["value"]}
    deviation = {key: (100.0 * (abs(value) - abs(reference[key][0])) / abs(reference[key][0])
                       if value is not None else None) for key, value in values.items()}
    entry = {"name": name, "root": str(root.relative_to(REPOSITORY_ROOT)).replace("\\", "/"), "values": values,
             "deviation": deviation, "window": analysis["window"], "samples": analysis["samples_in_window"],
             "snapshots": stream.get("snapshots"), "t_last": analysis["t_last"], "cut_at": stop,
             "u_dense": analysis["statistics"]["u_dense_mls"]["mean"].tolist(),
             "v_dense": analysis["statistics"]["v_dense_mls"]["mean"].tolist(),
             "dense_reference": run["points"]["dense_reference"].tolist(),
             "spacing": float(run["spacing"])}
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(entry, default=float), encoding="utf-8")
    print(f"[round5] {name} {window}: window {analysis['window']}, {stream.get('snapshots')} snapshots, " + ", ".join(
        f"{key} {abs(values[key]):.5f}" for key in QUANTITIES if values[key] is not None), flush=True)
    return entry


def group_values(group: str, window: str):
    resolution, _, label, members = groups()[group]
    runs = [entry for entry in (analyse(root, name, resolution, window) for root, name in members)
            if entry is not None and "missing" not in entry]
    if not runs:
        return None
    out = {"resolution": resolution, "label": label, "runs": [entry["name"] for entry in runs],
           "windows": [entry["window"] for entry in runs]}
    for key in QUANTITIES:
        values = np.array([abs(entry["values"][key]) for entry in runs], dtype=float)
        out.setdefault("value", {})[key] = {"mean": float(values.mean()), "min": float(values.min()),
                                            "max": float(values.max()), "values": values.tolist()}
    return out


def gap(entry: dict, axis: dict, key: str) -> tuple:
    """(mean, low, high) of (|combination| - |axis|) / |axis| in %, low / high over the combination's runs."""
    base = axis["value"][key]["mean"]
    return tuple(100.0 * (entry["value"][key][kind] - base) / base for kind in ("mean", "min", "max"))


def cavity(arguments) -> int:
    table = groups()
    present = {window: {group: entry for group, entry in ((group, group_values(group, window)) for group in table)
                        if entry} for window in WINDOWS}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "cavity_groups.json").write_text(json.dumps(present, indent=1, default=float), encoding="utf-8")
    lines = ["| 窗口 | 分辨率 | 组合（壁面 + 流体） | 次数 | " + " | ".join(f"\\|{SYMBOLS[key]}\\|" for key in QUANTITIES)
             + " | " + " | ".join(f"{SYMBOLS[key]} 差（%）" for key in QUANTITIES) + " |", "|---|---|---|---|"
             + "---|" * 8]
    gaps = {}
    for window in WINDOWS:
        for resolution in (250, 500):
            # the reference: round 4's axis-aligned runs; where they lack the window (500^2, 90-110), the repeat
            reference = (f"axis_{resolution}" if f"axis_{resolution}" in present[window]
                         else f"axis_{resolution}_repeat")
            axis = present[window].get(reference)
            if not axis:
                continue
            rows = [reference] + [f"{combination}_{resolution}" for combination in ("cut_cut", "par_par", "par_cut",
                                                                                     "cut_par")]
            if reference == f"axis_{resolution}":
                rows += [f"axis_{resolution}_repeat", f"cut_cut_{resolution}_repeat"]   # the repeats, same reference
            else:
                rows += [f"cut_cut_{resolution}_repeat"]
            for group in rows:
                entry = present[window].get(group)
                if not entry:
                    continue
                cells = []
                for key in QUANTITIES:
                    mean, low, high = gap(entry, axis, key)
                    gaps.setdefault(window, {}).setdefault(group, {})[key] = (mean, low, high)
                    cells.append("—（参照）" if group == reference else
                                 f"{mean:+.3f}" + (f"（{low:+.2f}…{high:+.2f}）" if len(entry["runs"]) > 1 else ""))
                values = [f"{entry['value'][key]['mean']:.5f}" for key in QUANTITIES]
                lines.append(f"| {window} | {resolution}² | {entry['label']} | {len(entry['runs'])} | "
                             + " | ".join(values) + " | " + " | ".join(cells) + " |")
    lines += ["", "差 = (\\|组合\\| − \\|轴对齐\\|) / \\|轴对齐\\|，单位 %；括号里是各次运行的范围（对轴对齐两次的平均）。"
              "参照是第四轮的轴对齐；500² 的 90–110 窗口里第四轮的轴对齐（停在 t = 109.5）没有这个窗口，改用本轮重跑的"
              "那一次（标“—（参照）”的行）。"
              "窗口 80–100：每个运行在 t = 100.65（250²）/ 100.0（500²）截断后取最后 20 个时间单位；90–110 截在 "
              "110.05（两种分辨率）。本轮的运行只存 t ≥ 90 的快照（运行器从 t_end − 20 起存），所以它们在 80–100 里的 ψ_min 和近壁统计取自 t = 90–100 的快照，中线的采样覆盖整个窗口。光滑盖速，速度以盖子最大速度为 1，ψ 以 U L 为单位。"]
    write_table("cavity.md", lines)
    (CACHE / "cavity_gaps.json").write_text(json.dumps(gaps, indent=1), encoding="utf-8")

    # per run
    lines = ["| 运行 | 组 | 窗口 80–100 | " + " | ".join(f"\\|{SYMBOLS[key]}\\|" for key in QUANTITIES)
             + " | 窗口 90–110 | " + " | ".join(f"\\|{SYMBOLS[key]}\\|" for key in QUANTITIES) + " |",
             "|---|---|---|" + "---|" * 4 + "---|" + "---|" * 4]
    for group, (resolution, _, label, members) in table.items():
        for root, name in members:
            cells = []
            for window in WINDOWS:
                entry = analyse(root, name, resolution, window)
                if entry is None:
                    cells += ["没跑完"] + ["—"] * 4
                elif "missing" in entry:
                    cells += [entry["missing"]] + ["—"] * 4
                else:
                    cells += [f"{entry['window'][0]:.1f}–{entry['window'][1]:.1f}"] + [
                        f"{abs(entry['values'][key]):.5f}" for key in QUANTITIES]
            lines.append(f"| {name} | {label}（{resolution}²） | " + " | ".join(cells) + " |")
    write_table("runs.md", lines)

    # the uniform-lid 500^2 translation against round 4's 250^2 one
    translation(arguments)

    # figure: the gap of each combination, both windows, 250^2 (filled) and 500^2 (open)
    from matplotlib.lines import Line2D
    plt = round4._round2().style()
    colours = {"psi_min": "#1f3b73", "u_min": "#2a9d8f", "v_max": "#e76f51", "v_min": "#8e5ea2"}
    markers = {"psi_min": "o", "u_min": "s", "v_max": "^", "v_min": "D"}
    offsets = {"psi_min": -0.21, "u_min": -0.07, "v_max": 0.07, "v_min": 0.21}
    combinations = ("cut_cut", "par_par", "par_cut", "cut_par")
    names = {"cut_cut": "walls cut\nfluid cut", "par_par": "walls parallel\nfluid parallel",
             "par_cut": "walls parallel\nfluid cut", "cut_par": "walls cut\nfluid parallel"}
    figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True, constrained_layout=True)
    with open(FIGURES / "round5_cavity.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "resolution", "combination", "quantity", "gap_percent", "low", "high"])
        for axis_plot, window in zip(axes, WINDOWS):
            for index, combination in enumerate(combinations):
                for resolution, filled in ((250, True), (500, False)):
                    for suffix in ("", "_repeat"):
                        group = f"{combination}_{resolution}{suffix}"
                        cell = gaps.get(window, {}).get(group)
                        if not cell:
                            continue
                        for key in QUANTITIES:
                            mean, low, high = cell[key]
                            writer.writerow([window, resolution, combination + suffix, key, f"{mean:.5f}",
                                             f"{low:.5f}", f"{high:.5f}"])
                            x = index + offsets[key] + (0.0 if resolution == 250 else 0.035) + (0.035 if suffix else 0)
                            axis_plot.plot(x, mean, markers[key], color=colours[key], markersize=4.2,
                                           markerfacecolor=colours[key] if filled else "white",
                                           markeredgecolor=colours[key] if not filled else "white",
                                           markeredgewidth=0.7 if not filled else 0.5)
                            if high - low > 1e-9:
                                axis_plot.plot([x, x], [low, high], color=colours[key], linewidth=0.7)
            axis_plot.axhspan(-0.1, 0.1, color="0.93", zorder=0)
            axis_plot.axhline(0.0, color="0.7", linewidth=0.5)
            axis_plot.set_xticks(range(len(combinations)))
            axis_plot.set_xticklabels([names[combination] for combination in combinations], fontsize=6.3)
            axis_plot.set_title(f"window t = {window.replace('-', '–')}", fontsize=8)
            axis_plot.grid(axis="y", color="0.93", linewidth=0.5)
        axes[0].set_ylabel("(|turned| − |axis-aligned|) / |axis-aligned| (%)")
    handles = [Line2D([], [], marker=markers[key], color=colours[key], linestyle="none", markersize=4.5,
                      label=SYMBOLS[key]) for key in QUANTITIES]
    handles += [Line2D([], [], marker="o", color="0.35", linestyle="none", markersize=4.5, label="250²"),
                Line2D([], [], marker="o", color="0.35", markerfacecolor="white", linestyle="none", markersize=4.5,
                       label="500²")]
    figure.legend(handles=handles, loc="outside upper center", ncol=6, fontsize=7)
    figure.savefig(FIGURES / "round5_cavity.png", dpi=200)
    return 0


def translation(arguments) -> int:
    """The uniform-lid axis-aligned cavity translated by (dx/3, 0): 500^2 (this round's run against round 2's (0, 0) run
    of the same arithmetic, both over 80-100) beside round 4's 250^2 numbers (its table translated.md)."""
    from experiment.wall_crossing import general_geometry_round2 as round2
    rows = []
    for label, root, name in (("(0, 0)（第二轮，OBJ 粒子）", round2.LOCAL, "n500_half_spaces_r1"),
                              ("(Δx/3, 0)（本轮，点阵填充）", REMOTE, "n500_box_x1of3_r1")):
        entry = analyse(root, name, 500, "80-100")
        if entry and "missing" not in entry:
            rows.append((label, entry))
    lines = ["| 500²，均匀盖速，轴对齐 | 窗口 | " + " | ".join(f"{SYMBOLS[key]} 对 Marchi（%）" for key in QUANTITIES) + " |",
             "|---|---|---|---|---|---|"]
    for label, entry in rows:
        lines.append(f"| {label} | {entry['window'][0]:.1f}–{entry['window'][1]:.1f} | "
                     + " | ".join(f"{entry['deviation'][key]:+.3f}" for key in QUANTITIES) + " |")
    if len(rows) == 2:
        lines.append("| (Δx/3, 0) − (0, 0)，pp | | " + " | ".join(
            f"{rows[1][1]['deviation'][key] - rows[0][1]['deviation'][key]:+.3f}" for key in QUANTITIES) + " |")
    round4_table = (round4.TABLES / "translated.md").read_text(encoding="utf-8").splitlines()
    for line in round4_table:
        if line.startswith("| 轴对齐，平移 (Δx/3, 0)（对轴对齐 (0, 0)）"):
            # round 4's row: the label, then the four differences (pp)
            lines.append("| 对照：250²（第四轮 translated.md）的 (Δx/3, 0) − (0, 0)，pp | |" + line.split("|", 2)[2])
    lines += ["", "500² 的 (0, 0) 是第二轮的 n500_half_spaces_r1（7f00442，与本分支的一般路径算术相同：第三、四轮的冻结状态"
              "对比逐位相同）；它的粒子与本轮 cavity_2d_n500_box_lattice 的点阵填充相同（lattice_checks.md）。"]
    write_table("translation.md", lines)
    return 0


# ------------------------------------------------------------------------------------------------ lattice (no GPU)
LATTICE_CASES = {
    # name -> (resolution, combination, the walls turned by)
    "cavity_2d_n250_box_half_spaces_smooth_lid": (250, "axis", 0.0),
    "cavity_2d_n250_rot30_walls_smooth_lid": (250, "cut_cut", 30.0),
    "cavity_2d_n250_rot30_all_smooth_lid": (250, "par_par", 30.0),
    "cavity_2d_n250_rot30_wall_parallel_fluid_cut_smooth_lid": (250, "par_cut", 30.0),
    "cavity_2d_n250_rot30_wall_cut_fluid_parallel_smooth_lid": (250, "cut_par", 30.0),
    "cavity_2d_n500_box_half_spaces_smooth_lid": (500, "axis", 0.0),
    "cavity_2d_n500_rot30_walls_smooth_lid": (500, "cut_cut", 30.0),
    "cavity_2d_n500_rot30_all_smooth_lid": (500, "par_par", 30.0),
    "cavity_2d_n500_rot30_wall_parallel_fluid_cut_smooth_lid": (500, "par_cut", 30.0),
    "cavity_2d_n500_rot30_wall_cut_fluid_parallel_smooth_lid": (500, "cut_par", 30.0),
}


def wall_depths(geometry, positions: np.ndarray, spacing: float, support: float) -> np.ndarray:
    """-sigma / dx of wall particles (sigma < 0 in the solid)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    points = np.zeros((positions.shape[0], 3))
    points[:, :2] = positions[:, :2]
    scale = geometry_module.length_scale(geometry, (-0.75, -0.75, 0.0), (0.75, 0.75, 0.0))
    return -geometry_module.signed_distance(geometry, points, reach=support, scale=scale) / spacing


def lattice(arguments) -> int:
    import contextlib
    import io
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    rows, loaded = [], {}
    for name, (resolution, combination, degrees) in LATTICE_CASES.items():
        with contextlib.redirect_stdout(io.StringIO()):
            case = load_case_v7(CASES / name / "case.yaml")
        spacing, half_width = {250: 0.004, 500: 0.002}[resolution], HALF_WIDTH[resolution]
        support = 5.0 * spacing
        geometry = case.numerics.wall_crossing.geometry
        fluid = np.asarray(case.initial.positions, dtype=np.float64)
        fluid = fluid[np.asarray(case.initial.material_group) == 0]
        walls = case.wall_source.positions.astype(np.float64)
        loaded[name] = (fluid, walls)
        layer = round4.distance_summary(round4.first_layer_distances(round4.turn_back(fluid, degrees), half_width,
                                                                     spacing))
        depth = wall_depths(geometry, walls, spacing, support)
        first_row = depth[depth < 1.0]
        side = 2.0 * half_width
        rows.append({"name": name, "resolution": resolution, "combination": combination, "fluid": fluid.shape[0],
                     "walls": walls.shape[0], "fill": fluid.shape[0] * spacing * spacing / (side * side),
                     "first_layer": layer, "first_row": int(first_row.size),
                     "first_row_per_length": first_row.size / (4.0 * side),
                     "first_row_shallow": float((first_row < 0.25).mean()) if first_row.size else 0.0,
                     "first_row_min": float(first_row.min()) if first_row.size else None,
                     "first_row_median": float(np.median(first_row)) if first_row.size else None})
        print(f"[round5] {name}: fluid {fluid.shape[0]:,}, walls {walls.shape[0]:,}, N_f dx^2 / L^2 "
              f"{rows[-1]['fill']:.6f}", flush=True)
    lines = ["| 分辨率 | 组合 | 流体 N_f | 壁面（h 以内） | N_f Δx² / L² | 流体第一层中位数 / Δx | p5 | 最小 | < 0.25 Δx | "
             "第一排壁面（深 < Δx）每单位墙长 | 第一排深度中位数 / Δx | 最浅 / Δx | 深 < 0.25 Δx 的比例 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        layer = row["first_layer"]
        label = "轴对齐" if row["combination"] == "axis" else COMBINATION_LABELS[row["combination"]]
        lines.append(f"| {row['resolution']}² | {label} | {row['fluid']:,} | {row['walls']:,} | {row['fill']:.5f} | "
                     f"{layer['median']:.3f} | {layer['p5']:.3f} | {layer['min']:.3f} | "
                     f"{100 * layer['below_floor']:.2f} % | {row['first_row_per_length']:.1f} | "
                     f"{row['first_row_median']:.3f} | {row['first_row_min']:.4f} | "
                     f"{100 * row['first_row_shallow']:.1f} % |")
    lines += ["", "起始粒子（加载器的输出）。L = 方腔边长（250²：1.004，500²：1.002）；流体第一层：离墙 1.5 Δx 以内、离角 4 Δx "
              "以外的流体粒子到最近墙面的距离（盒子坐标）；第一排壁面：到墙面的深度小于 Δx 的壁面粒子（含角上的）。"]
    write_table("lattice.md", lines)
    (CACHE.mkdir(parents=True, exist_ok=True))
    (CACHE / "lattice.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")

    # the checks: a mixed case's fluid / walls are the other cases' (bit for bit, same order), and the 500^2 fill
    def same(first: np.ndarray, second: np.ndarray) -> str:
        if first.shape != second.shape:
            return f"不同（{first.shape[0]:,} 对 {second.shape[0]:,}）"
        return "逐位相同" if first.astype(np.float32).tobytes() == second.astype(np.float32).tobytes() else "不同"

    lines = ["| 检查 | 结果 |", "|---|---|"]
    for resolution in (250, 500):
        prefix = f"cavity_2d_n{resolution}_rot30_"
        cut_cut, par_par = loaded[prefix + "walls_smooth_lid"], loaded[prefix + "all_smooth_lid"]
        par_cut, cut_par = (loaded[prefix + "wall_parallel_fluid_cut_smooth_lid"],
                            loaded[prefix + "wall_cut_fluid_parallel_smooth_lid"])
        lines += [f"| {resolution}²：壁面平行 + 流体切开 的流体 = 只转墙的流体 | {same(par_cut[0], cut_cut[0])} |",
                  f"| {resolution}²：壁面平行 + 流体切开 的壁面 = 整体旋转的壁面 | {same(par_cut[1], par_par[1])} |",
                  f"| {resolution}²：壁面切开 + 流体平行 的流体 = 整体旋转的流体 | {same(cut_par[0], par_par[0])} |",
                  f"| {resolution}²：壁面切开 + 流体平行 的壁面 = 只转墙的壁面 | {same(cut_par[1], cut_cut[1])} |"]
    with contextlib.redirect_stdout(io.StringIO()):
        filled = load_case_v7(CASES / "cavity_2d_n500_box_lattice" / "case.yaml")
        obj = load_case_v7(CASES / "cavity_2d_n500_box_half_spaces" / "case.yaml")
    for what, first, second in (("流体", filled.initial.positions, obj.initial.positions),
                                ("壁面（h 以内）", filled.wall_source.positions, obj.wall_source.positions)):
        first = np.asarray(first, dtype=np.float32)[:, :2]
        second = np.asarray(second, dtype=np.float32)[:, :2]
        order_first = np.lexsort((first[:, 1], first[:, 0]))
        order_second = np.lexsort((second[:, 1], second[:, 0]))
        if first.shape == second.shape:
            largest = float(np.abs(first[order_first].astype(np.float64) - second[order_second]).max())
            verdict = ("位置逐位相同（排序后）" if largest == 0.0 else f"同样多，位置最大差 {largest:.2e}")
        else:
            verdict = f"个数不同（{first.shape[0]:,} 对 {second.shape[0]:,}）"
        lines.append(f"| 500² 轴对齐：点阵填充 (0, 0) 的{what} = 主系列 OBJ 的{what} | {verdict} |")
    write_table("lattice_checks.md", lines)
    return 0


# ------------------------------------------------------------------------------------------------ near the walls
def run_dt(root: pathlib.Path, name: str) -> float:
    return round4.run_dt(root, name)


def near_wall(arguments) -> int:
    """Window 80-100 (the 250^2 snapshots up to t = 100.65, 500^2 up to 100.0): the first layer (round 4's rule), the
    fluid particles inside the solid (sigma < 0, the box frame, corners in) per snapshot per unit wall length, and the
    pair counters (halved: every pair counts twice per step since 7f00442) per step per unit wall length."""
    table = groups()
    results = {}
    for group, (resolution, combination, label, members) in table.items():
        spacing, half_width = {250: 0.004, 500: 0.002}[resolution], HALF_WIDTH[resolution]
        perimeter = 8.0 * half_width
        stop = WINDOWS["80-100"][resolution]
        distances, inside, snapshots, counters = [], [], 0, []
        for root, name in members:
            if not finished(root, name):
                continue
            dt = run_dt(root, name)
            for path in sorted((root / name / "snapshots").glob("t*.npz")):
                time = int(path.stem[1:]) * dt
                if not (stop - 20.0 - 0.6 <= time <= stop):
                    continue
                with np.load(path) as archive:
                    material = archive["material"]
                    positions = archive["positions"].astype(np.float64)[:, :2]
                fluid = positions[material == 0]
                distances.append(round4.first_layer_distances(fluid, half_width, spacing))
                gaps = half_width - np.abs(fluid)
                inside.append(int((gaps.min(axis=1) < 0.0).sum()))
                snapshots += 1
            path = root / name / "pair_counters.jsonl"
            if path.exists():
                records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                window = [record for record in records if stop - 20.0 <= record["step"] * dt <= stop]
                if window:
                    steps = sum(record["steps"] for record in window)
                    counters.append({"pairs": sum(record["pairs"] for record in window) / 2.0 / steps,
                                     "floor": sum(record["floor_pairs"] for record in window) / 2.0 / steps,
                                     "solid": sum(record["solid_side_pairs"] for record in window) / 2.0 / steps})
        if not distances:
            continue
        values = np.concatenate(distances)
        results[group] = {"resolution": resolution, "label": label, "combination": combination,
                          "first_layer": round4.distance_summary(values), "snapshots": snapshots,
                          "inside_per_length": float(np.mean(inside)) / perimeter, "inside_max": int(max(inside)),
                          "solid_pairs_per_length": (float(np.mean([entry["solid"] for entry in counters])) / perimeter
                                                     if counters else None),
                          "solid_pairs": float(np.mean([entry["solid"] for entry in counters])) if counters else None,
                          "floor_share": (float(np.mean([entry["floor"] / entry["pairs"] for entry in counters]))
                                          if counters else None),
                          "histogram": np.histogram(values, bins=np.linspace(-0.25, 1.5, 71), density=True)[0].tolist()}
    lines = ["| 分辨率 | 组合 | 快照 | 第一层中位数 / Δx | p5 | p1 | 最小 | < 0.25 Δx | 下限起作用的对 | "
             "每步穿进固体的壁面对（每单位墙长） | 穿进固体的流体粒子（每单位墙长；最多） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for group, entry in results.items():
        layer = entry["first_layer"]
        solid = ("—" if entry["solid_pairs_per_length"] is None else
                 f"{entry['solid_pairs_per_length']:.2f}（每步 {entry['solid_pairs']:.1f}）")
        floor = "—" if entry["floor_share"] is None else f"{100 * entry['floor_share']:.2f} %"
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {entry['snapshots']} | {layer['median']:.3f} | "
                     f"{layer['p5']:.3f} | {layer['p1']:.3f} | {layer['min']:.3f} | {100 * layer['below_floor']:.2f} % | "
                     f"{floor} | {solid} | {entry['inside_per_length']:.2f}（{entry['inside_max']}） |")
    lines += ["", "窗口 80–100 的快照（盒子坐标，转回后）。第一层：离墙 1.5 Δx 以内、离角 4 Δx 以外的流体粒子到最近墙面的距离；"
              "穿进固体的流体粒子：到最近墙面的距离 < 0（含角），每个快照的个数取平均后除以周长 4L；壁面对：非有限值检查的计数"
              "（每 1000 步一条，远端 2000 步），每对在融合遍和受力里各数一次，已除以 2，再除以周长。"]
    write_table("near_wall.md", lines)
    (CACHE / "near_wall.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")

    plt = round4._round2().style()
    edges = np.linspace(-0.25, 1.5, 71)
    palette = {"axis": "#9a9a9a", "cut_cut": "#1f3b73", "par_par": "#2a9d8f", "par_cut": "#e76f51", "cut_par": "#8e5ea2"}
    names = {"axis": "axis-aligned", "cut_cut": "walls cut + fluid cut", "par_par": "walls parallel + fluid parallel",
             "par_cut": "walls parallel + fluid cut", "cut_par": "walls cut + fluid parallel"}
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True, constrained_layout=True)
    with open(FIGURES / "first_layer.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "bin_low_over_dx", "bin_high_over_dx", "density"])
        for axis_plot, resolution in zip(axes, (250, 500)):
            for group, entry in results.items():
                if entry["resolution"] != resolution or group.endswith("_repeat"):
                    continue
                density = np.asarray(entry["histogram"])
                for low, high, value in zip(edges[:-1], edges[1:], density):
                    writer.writerow([group, f"{low:.4f}", f"{high:.4f}", f"{value:.6f}"])
                axis_plot.step(edges[:-1], density, where="post", color=palette[entry["combination"]], linewidth=0.9,
                               label=names[entry["combination"]])
            axis_plot.axvline(0.25, color="0.6", linewidth=0.5, linestyle="--")
            axis_plot.set_xlim(edges[0], edges[-1])
            axis_plot.set_title(f"{resolution}², t = 80–100")
            axis_plot.set_xlabel("distance to the wall / dx")
        axes[0].set_ylabel("probability density")
        axes[1].legend(fontsize=6)
    figure.savefig(FIGURES / "first_layer.png", dpi=200)
    return 0


# ------------------------------------------------------------------------------------------------ the profile
FIT_RANGE = (1.5, 6.0)          # in dx from the bottom wall: the fit of e
FIT_RANGE_WIDE = (1.0, 10.0)


def profile(arguments) -> int:
    """250^2, window 80-100: u (box frame, along the wall) on the vertical centre line near the bottom wall."""
    table = groups()
    spacing, half_width = 0.004, HALF_WIDTH[250]
    lines_by_group, bins_by_group = {}, {}
    for group in ("axis_250", "cut_cut_250", "par_par_250", "par_cut_250", "cut_par_250"):
        resolution, combination, label, members = table[group]
        curves = []
        particles = []
        for root, name in members:
            entry = analyse(root, name, resolution, "80-100")
            if entry is None or "missing" in entry:
                continue
            dense = np.asarray(entry["dense_reference"])
            y = -0.504 + 1.008 * dense                      # the runner's wall frame (half width 0.504) -> box frame
            curves.append((y + half_width, np.asarray(entry["u_dense"])))
            dt = run_dt(root, name)
            for path in sorted((root / name / "snapshots").glob("t*.npz")):
                time = int(path.stem[1:]) * dt
                if not (80.0 <= time <= WINDOWS["80-100"][250]):
                    continue
                with np.load(path) as archive:
                    material = archive["material"]
                    positions = archive["positions"].astype(np.float64)[:, :2]
                    velocities = archive["velocities"].astype(np.float64)[:, :2]
                keep = (material == 0) & (np.abs(positions[:, 0]) < 1.5 * spacing) & \
                    (positions[:, 1] + half_width < 12.0 * spacing)
                particles.append(np.stack([(positions[keep, 1] + half_width) / spacing, velocities[keep, 0]], axis=1))
        if not curves:
            continue
        distance = curves[0][0]
        lines_by_group[group] = (label, combination, distance, np.mean([curve for _, curve in curves], axis=0))
        if particles:
            samples = np.concatenate(particles)
            bins = np.arange(0.0, 12.0 + 1e-9, 1.0)
            index = np.digitize(samples[:, 0], bins) - 1
            means = np.array([samples[index == k, 1].mean() if (index == k).any() else np.nan for k in range(11)])
            counts = np.array([(index == k).sum() for k in range(11)])
            bins_by_group[group] = (0.5 * (bins[:-1] + bins[1:])[:11], means, counts)
    if "axis_250" not in lines_by_group:
        print("[round5] profile: the axis-aligned runs are missing", flush=True)
        return 1
    _, _, distance, axis_curve = lines_by_group["axis_250"]
    slope = np.gradient(axis_curve, distance)
    d_over_dx = distance / spacing
    report = {}
    lines = ["| 组合 | Δu，d = 1 / 2 / 3 / 4 / 6 / 8 Δx（× 10⁻³） | e（MLS 线，d = 1.5–6 Δx） | e（1–10 Δx） | "
             "e（粒子分箱，1.5–5.5 Δx） |", "|---|---|---|---|---|"]
    for group, (label, combination, _, curve) in lines_by_group.items():
        if group == "axis_250":
            continue
        difference = curve - axis_curve
        cells = []
        for at in (1, 2, 3, 4, 6, 8):
            cells.append(f"{1e3 * float(np.interp(at, d_over_dx, difference)):+.2f}")
        fits = {}
        for name_range, (low, high) in (("narrow", FIT_RANGE), ("wide", FIT_RANGE_WIDE)):
            mask = (d_over_dx >= low) & (d_over_dx <= high)
            fits[name_range] = float(-np.sum(difference[mask] * slope[mask]) / np.sum(slope[mask] ** 2)) / spacing
        bin_fit = None
        if group in bins_by_group and "axis_250" in bins_by_group:
            centres, means, _ = bins_by_group[group]
            _, axis_means, _ = bins_by_group["axis_250"]
            bin_slope = np.gradient(axis_means, centres * spacing)
            mask = (centres >= 1.5) & (centres <= 5.5)
            bin_fit = float(np.mean(-(means[mask] - axis_means[mask]) / bin_slope[mask])) / spacing
        report[group] = {"label": label, "difference_at": cells, "e_narrow": fits["narrow"], "e_wide": fits["wide"],
                         "e_bins": bin_fit}
        lines.append(f"| {label} | {' / '.join(cells)} | {fits['narrow']:+.3f} Δx | {fits['wide']:+.3f} Δx | "
                     + ("—" if bin_fit is None else f"{bin_fit:+.3f} Δx") + " |")
    lines += ["", "底墙中点的法线 = 竖中线（盒子坐标 x = 0），d = 到底墙的距离；u = 沿墙的速度（流向 −x，所以 u < 0）。"
              "Δu = 组合 − 轴对齐，窗口 80–100 的时间平均（MLS 线：运行器每 7000 步的采样，1001 个点，相邻 0.25 Δx；"
              "粒子分箱：快照里 |x| < 1.5 Δx 的流体粒子，按 d 每 Δx 一箱）。等效壁面位移 e：u(d) ≈ u_轴对齐(d − e)，"
              "即 Δu ≈ −e u_轴对齐′(d)，在给定的 d 范围上最小二乘（分箱：逐箱 −Δu / u′ 的平均，同 wall_store_report 16.4 3.1）；"
              "e > 0 表示墙等效地往流体里挪了。"]
    lines.append("")
    lines.append(f"轴对齐的 u 与斜率：d = 1 / 2 / 4 / 6 Δx 处 u = " + " / ".join(
        f"{float(np.interp(at, d_over_dx, axis_curve)):+.4f}" for at in (1, 2, 4, 6)) + "，u′ = " + " / ".join(
        f"{float(np.interp(at, d_over_dx, slope)):+.2f}" for at in (1, 2, 4, 6)) + "（1/L）。")
    write_table("profile.md", lines)

    # SUPPLEMENT (beyond the brief): the same fit at the midpoints of the other three walls, from the time-averaged
    # centre lines (the lid: u on the vertical line, d = a - y; the side walls: v on the horizontal line, d = x + a and
    # a - x); the MLS lines only
    walls = {"bottom": ("u", lambda coordinate: coordinate + half_width),
             "lid": ("u", lambda coordinate: half_width - coordinate),
             "left": ("v", lambda coordinate: coordinate + half_width),
             "right": ("v", lambda coordinate: half_width - coordinate)}
    curves_by_group = {}
    for group in ("axis_250", "cut_cut_250", "par_par_250", "par_cut_250", "cut_par_250"):
        resolution, _, label, members = table[group]
        entries = [analyse(root, name, resolution, "80-100") for root, name in members]
        entries = [entry for entry in entries if entry is not None and "missing" not in entry]
        if entries:
            coordinate = -0.504 + 1.008 * np.asarray(entries[0]["dense_reference"])
            curves_by_group[group] = (label, coordinate, {line: np.mean([entry[f"{line}_dense"] for entry in entries],
                                                                        axis=0) for line in ("u", "v")})
    lines = ["| 组合 | " + " | ".join(f"e，{wall}（{line}，u′ 在 2 Δx 处）" for wall, (line, _) in walls.items()) + " |",
             "|---|---|---|---|---|"]
    walls_report = {}
    _, coordinate, axis_lines = curves_by_group["axis_250"]
    for group, (label, _, case_lines) in curves_by_group.items():
        if group == "axis_250":
            continue
        cells = []
        for wall, (line, to_distance) in walls.items():
            distance_wall = to_distance(coordinate)
            order = np.argsort(distance_wall)
            distance_sorted = distance_wall[order]
            axis_sorted = axis_lines[line][order]
            difference = (case_lines[line] - axis_lines[line])[order]
            wall_slope = np.gradient(axis_sorted, distance_sorted)
            scaled = distance_sorted / spacing
            mask = (scaled >= FIT_RANGE[0]) & (scaled <= FIT_RANGE[1])
            shift = float(-np.sum(difference[mask] * wall_slope[mask]) / np.sum(wall_slope[mask] ** 2)) / spacing
            walls_report.setdefault(group, {})[wall] = shift
            cells.append(f"{shift:+.3f} Δx（{float(np.interp(2.0, scaled, wall_slope)):+.1f}）")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "补充（任务书只要底墙）：四面墙中点法线上沿墙速度的等效壁面位移 e（MLS 线，d = 1.5–6 Δx，做法同上），"
              "括号里是轴对齐剖面在 d = 2 Δx 处的斜率（1/L）：斜率越大，e 定得越准。"]
    write_table("profile_walls.md", lines)
    report["walls"] = walls_report
    (CACHE / "profile.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")

    plt = round4._round2().style()
    palette = {"axis": "#9a9a9a", "cut_cut": "#1f3b73", "par_par": "#2a9d8f", "par_cut": "#e76f51", "cut_par": "#8e5ea2"}
    names = {"axis": "axis-aligned", "cut_cut": "walls cut + fluid cut", "par_par": "walls parallel + fluid parallel",
             "par_cut": "walls parallel + fluid cut", "cut_par": "walls cut + fluid parallel"}
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), constrained_layout=True)
    near = d_over_dx <= 12.0
    with open(FIGURES / "profile.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "distance_over_dx", "u", "u_minus_axis"])
        for group, (label, combination, _, curve) in lines_by_group.items():
            for value_d, value_u, value_difference in zip(d_over_dx[near], curve[near], (curve - axis_curve)[near]):
                writer.writerow([group, f"{value_d:.4f}", f"{value_u:.6f}", f"{value_difference:.6f}"])
            axes[0].plot(d_over_dx[near], curve[near], color=palette[combination], linewidth=0.9,
                         label=names[combination])
            if group != "axis_250":
                axes[1].plot(d_over_dx[near], 1e3 * (curve - axis_curve)[near], color=palette[combination],
                             linewidth=0.9)
                fit = report[group]["e_narrow"] * spacing
                axes[1].plot(d_over_dx[near], -1e3 * fit * slope[near], color=palette[combination], linewidth=0.6,
                             linestyle=":")
    axes[0].set_xlabel("distance to the bottom wall / dx")
    axes[0].set_ylabel("u (along the wall)")
    axes[0].legend(fontsize=5.8)
    axes[1].axhline(0.0, color="0.7", linewidth=0.5)
    axes[1].axvspan(*FIT_RANGE, color="0.94", zorder=0)
    axes[1].set_xlabel("distance to the bottom wall / dx")
    axes[1].set_ylabel("u − u axis-aligned (× 10⁻³)")
    axes[1].set_title("solid: difference; dotted: −e u′ (fit, grey band)", fontsize=7)
    figure.savefig(FIGURES / "profile.png", dpi=200)
    return 0


# the checkpoints of the holes check: (case, resolution, label, [checkpoint, ...])
HOLE_STATES = (
    ("cavity_2d_n250_rot30_walls_smooth_lid", 250, "壁面切开 + 流体切开，250²（第四轮 2 次）",
     [round4.LOCAL / "walls_smooth_r1" / "checkpoints" / "c0003024000.npz",
      round4.LOCAL / "walls_smooth_r2" / "checkpoints" / "c0003024000.npz"]),
    ("cavity_2d_n250_rot30_wall_cut_fluid_parallel_smooth_lid", 250, "壁面切开 + 流体平行，250²（第 1 次，崩溃前）",
     [LOCAL / "wall_cut_fluid_parallel_r1" / "checkpoints" / "c0000336000.npz"]),
    ("cavity_2d_n500_rot30_walls_smooth_lid", 500, "壁面切开 + 流体切开，500²（本轮重跑）",
     sorted((EXTRA / "n500_walls_smooth_r2" / "checkpoints").glob("c*.npz"))[-2:]),
    ("cavity_2d_n500_rot30_wall_cut_fluid_parallel_smooth_lid", 500, "壁面切开 + 流体平行，500²",
     sorted((EXTRA / "n500_wall_cut_fluid_parallel_r1" / "checkpoints").glob("c*.npz"))[-2:]),
    ("cavity_2d_n250_rot30_wall_parallel_fluid_cut_smooth_lid", 250, "壁面平行 + 流体切开，250²（2 次）",
     [LOCAL / f"wall_parallel_fluid_cut_r{index}" / "checkpoints" / "c0003024000.npz" for index in (1, 2)]),
)


def holes(arguments) -> int:
    """Where the first fluid layer comes close to a cut wall: every fluid particle within 1.5 dx of a wall (4 dx from a
    corner) in the checkpoints, binned by the depth of its nearest wall particle (the wall row's local depth): its
    distance to the wall and the share below 0.25 dx (the box frame after the turn back)."""
    import contextlib
    import io
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    lines = ["| 状态 | 最近壁面粒子的深度 / Δx | 第一层粒子 | 到墙的距离中位数 / Δx | < 0.25 Δx | 到最近壁面粒子的距离中位数 / Δx |",
             "|---|---|---|---|---|---|"]
    for case_name, resolution, label, paths in HOLE_STATES:
        paths = [path for path in paths if path.exists()]
        if not paths:
            continue
        spacing, half_width = {250: 0.004, 500: 0.002}[resolution], HALF_WIDTH[resolution]
        with contextlib.redirect_stdout(io.StringIO()):
            case = load_case_v7(CASES / case_name / "case.yaml")
        walls = round4.turn_back(case.wall_source.positions.astype(np.float64), 30.0)
        depth = -(half_width - np.abs(walls)).min(axis=1) / spacing
        tree = cKDTree(walls)
        rows = []
        for path in paths:
            with np.load(path) as archive:
                fluid = archive["position_voxel_id"][archive["material"] == 0][:, :2].astype(np.float64)
            fluid = round4.turn_back(fluid, 30.0)
            gaps = half_width - np.abs(fluid)
            sigma = gaps.min(axis=1) / spacing
            near = (sigma < 1.5) & ~(gaps < 4.0 * spacing).all(axis=1)
            distance, index = tree.query(fluid[near], k=1)
            rows.append(np.stack([sigma[near], depth[index], distance / spacing], axis=1))
        rows = np.concatenate(rows)
        timestep = {250: 3.0e-5, 500: 1.5e-5}[resolution]
        label = label + "，t = " + " / ".join(f"{value:.1f}" for value in sorted({int(path.stem[1:]) * timestep for path in paths}))
        for low, high in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 5.0)):
            mask = (rows[:, 1] >= low) & (rows[:, 1] < high)
            if mask.any():
                lines.append(f"| {label} | {low:.2f}–{high:.2f} | {int(mask.sum()):,} | {np.median(rows[mask, 0]):.3f} | "
                             f"{100 * (rows[mask, 0] < 0.25).mean():.1f} % | {np.median(rows[mask, 2]):.3f} |")
    lines += ["", "检查点里离墙 1.5 Δx 以内、离角 4 Δx 以外的流体粒子，按离它最近的壁面粒子的深度（该处壁面那一排的局部深度）"
              "分箱。平行壁面的深度都是 0.5 Δx（再往里 1.5、2.5……）；切开的壁面第一排的深度在 0–1 Δx 之间均匀分布。"]
    write_table("wall_holes.md", lines)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("lattice", "cavity", "translation", "near_wall", "profile", "holes"))
    arguments = parser.parse_args()
    return {"lattice": lattice, "cavity": cavity, "translation": translation, "near_wall": near_wall,
            "profile": profile, "holes": holes}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
