"""
general_geometry_round2.py - the cavity analyses of round 2 of claude/general_geometry_report.md (sections 2, 4, 5, 8).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_round2 all

Every run is analysed as the earlier 2-D cavity runs (experiment/validation/cavity_analysis.analyse_run: the window
80-100, psi_min in the wall frame from the snapshots, u_min / v_max / v_min from the dense centre lines, the profile L2
against Marchi et al. (2021), wall frame, MLS; a turned case was turned back by the runner before sampling). The deviation
of an extremum is 100 (|value| - |Marchi|) / |Marchi| (%). A run's analysis is cached in
logs/general_geometry/round2/run_analysis/<run>.json (delete it to redo).

section2   the walls-only turned cavity (250^2) five times with the guarded formula (rot30_walls_g2_r1..r5): status, the
           pair counters (pair_counters.jsonl, nonfinite_check.py), the extrema against round 1's walls-only group and the
           box -> tables section2_*.md, figure section2_pair_counters.png + csv
section45  the box path, the half-space box with junction_rule stationary and crossed, the walls-only turned cavity, at
           250^2 and 500^2: group means and ranges, the differences crossed - stationary and walls-only - box per
           resolution and their ratio 250 / 500 -> tables section4.md, section5.md, figure section45_extrema.png + csv
first_layer  the distance of the fluid particles next to a wall to that wall (the box frame after the turn back; corners
           left out: particles within 4 dx of a corner), from the window's snapshots: the walls-only turned cavity against
           the axis-aligned box at 250^2 and 500^2 -> table first_layer.md, figure first_layer.png + csv
section8   the half-space box on the final code (half_spaces_final_r1..r3) against the box path (round 1's box_r1..r3)
           -> table section8_cavity.md
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND1 = REPOSITORY_ROOT / "logs" / "general_geometry" / "cavity" / "cavity"
LOCAL = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "cavity" / "cavity"
REMOTE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "remote" / "cavity"
CACHE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round2"
TABLES = FIGURES / "tables"
QUANTITIES = ("psi_min", "u_min", "v_max", "v_min")
SYMBOLS = {"psi_min": "ψ_min", "u_min": "u_min", "v_max": "v_max", "v_min": "v_min"}
# group -> (resolution, label, [(root, run), ...])
GROUPS = {
    "box_250": (250, "盒子（原路径）", [(ROUND1, f"box_r{index}") for index in (1, 2, 3)]),
    "stationary_250": (250, "半空间，交界取静止物体", [(LOCAL, f"half_spaces_final_r{index}") for index in (1, 2, 3)]),
    "crossed_250": (250, "半空间，盖边跟着盖子（k* 的物体）", [(LOCAL, "half_spaces_crossed_r1")]),
    "walls_250": (250, "只转墙 30°（新公式）", [(LOCAL, f"rot30_walls_g2_r{index}") for index in range(1, 6)]),
    "walls_round1_250": (250, "只转墙 30°（第一轮）", [(ROUND1, f"rot30_walls_fix_r{index}") for index in (2, 3, 4)]),
    "box_500": (500, "盒子（原路径）", [(REMOTE, "n500_box_r1")]),
    "stationary_500": (500, "半空间，交界取静止物体", [(LOCAL, "n500_half_spaces_r1")]),
    "crossed_500": (500, "半空间，盖边跟着盖子（k* 的物体）", [(LOCAL, "n500_half_spaces_crossed_r1")]),
    "walls_500": (500, "只转墙 30°（新公式）", [(REMOTE, f"n500_rot30_walls_r{index}") for index in (1, 2)]),
}


def analyse_one(root: pathlib.Path, name: str) -> dict | None:
    """One run: the extrema deviations, the L2, the window (cached)."""
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{name}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    result = root / name / "result.json"
    if not result.exists() or json.loads(result.read_text(encoding="utf-8")).get("status") != "complete":
        print(f"[round2] {name}: not finished", flush=True)
        return None
    run = load_run(name, root=root)
    if run is None:
        return None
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
             "t_last": analysis["t_last"], "segments": len(run["segments"])}
    cached.write_text(json.dumps(entry, default=float), encoding="utf-8")
    print(f"[round2] {name}: window {analysis['window']}, " + ", ".join(
        f"{key} {deviation[key]:+.3f} %" for key in QUANTITIES if deviation[key] is not None), flush=True)
    return entry


def group_statistics(group: str) -> dict | None:
    resolution, label, members = GROUPS[group]
    runs = [entry for entry in (analyse_one(root, name) for root, name in members) if entry is not None]
    if not runs:
        return None
    out = {"resolution": resolution, "label": label, "runs": [entry["name"] for entry in runs]}
    for key in QUANTITIES + ("l2_u", "l2_v"):
        values = np.array([entry["deviation"][key] if key in QUANTITIES else entry[key] for entry in runs], dtype=float)
        out[key] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                    "range": float(values.max() - values.min()), "values": values.tolist()}
    return out


def difference(first: dict, second: dict, key: str) -> tuple:
    """first - second (pp) and the scatter: the larger range of the two groups (0 for a single run)."""
    return (first[key]["mean"] - second[key]["mean"], max(first[key]["range"], second[key]["range"]))


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def deviation_cells(entry: dict) -> list:
    cells = []
    for key in QUANTITIES:
        value = entry[key]
        cells.append(f"{value['mean']:+.3f}" + (f"（{value['range']:.3f}）" if len(value["values"]) > 1 else ""))
    return cells


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    return plt


# categorical colours (fixed order, never cycled): box, stationary, crossed, walls-only, round 1
COLOURS = {"box": "#1f3b73", "stationary": "#2a9d8f", "crossed": "#e76f51", "walls": "#8e5ea2", "walls_round1": "#9a9a9a"}


def section2(arguments) -> int:
    rows = []
    for index in range(1, 6):
        name = f"rot30_walls_g2_r{index}"
        directory = LOCAL / name
        result = json.loads((directory / "result.json").read_text(encoding="utf-8")) if (directory / "result.json").exists() else {}
        samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line]
        counters = [json.loads(line) for line in (directory / "pair_counters.jsonl").read_text(encoding="utf-8").splitlines()
                    if line] if (directory / "pair_counters.jsonl").exists() else []
        steps = np.array([row["steps"] for row in counters], dtype=float)
        solid = np.array([row["solid_side_pairs"] for row in counters], dtype=float)
        floor = np.array([row["floor_pairs"] for row in counters], dtype=float)
        pairs = np.array([row["pairs"] for row in counters], dtype=float)
        factor = np.array([row["largest_factor"] for row in counters], dtype=float)
        nonfinite = sorted((directory / "nonfinite").glob("*.json")) if (directory / "nonfinite").exists() else []
        rows.append({"name": name, "status": result.get("status", "running"), "t_last": samples[-1]["time"] if samples else 0,
                     "alive_min": min(row["alive"] for row in samples) if samples else None,
                     "checks": len(counters), "pairs_per_step": pairs.sum() / steps.sum() if steps.sum() else 0,
                     "solid_per_step": solid.sum() / steps.sum() if steps.sum() else 0,
                     "solid_worst_interval_per_step": float((solid / steps).max()) if steps.size else 0,
                     "solid_intervals_fraction": float((solid > 0).mean()) if solid.size else 0,
                     "floor_per_step": floor.sum() / steps.sum() if steps.sum() else 0,
                     "floor_fraction": floor.sum() / pairs.sum() if pairs.sum() else 0,
                     "largest_factor": float(factor.max()) if factor.size else 0, "nonfinite_dumps": len(nonfinite),
                     "counters": counters})
    lines = ["| 运行 | 状态 | 到 t | 粒子数最少 | 检查次数（每 100 步） | 每步壁面对 | 每步“穿进固体”的对（平均 / 最坏的 100 步） | 有穿进固体的对的检查 | 每步下限起作用的对（占比） | 最大系数（上界 21） | 非有限值转储 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['status']} | {row['t_last']:.2f} | {row['alive_min']:,} | {row['checks']:,} | "
                     f"{row['pairs_per_step']:,.0f} | {row['solid_per_step']:.1f} / {row['solid_worst_interval_per_step']:.1f} | "
                     f"{100 * row['solid_intervals_fraction']:.1f} % | {row['floor_per_step']:,.0f}（{100 * row['floor_fraction']:.2f} %） | "
                     f"{row['largest_factor']:.3f} | {row['nonfinite_dumps']} |")
    write_table("section2_runs.md", lines)
    groups = {group: group_statistics(group) for group in ("box_250", "walls_round1_250", "walls_250")}
    lines = ["| 组 | 次数 | " + " | ".join(f"{SYMBOLS[key]} 对 Marchi（%，极差）" for key in QUANTITIES) + " | u(y) L2 | v(x) L2 |",
             "|---|---|---|---|---|---|---|---|"]
    for group, entry in groups.items():
        if entry is None:
            continue
        lines.append(f"| {entry['label']} | {len(entry['runs'])} | " + " | ".join(deviation_cells(entry))
                     + f" | {entry['l2_u']['mean']:.5f} | {entry['l2_v']['mean']:.5f} |")
    if groups["walls_250"] and groups["box_250"] and groups["walls_round1_250"]:
        for other in ("box_250", "walls_round1_250"):
            cells = []
            for key in QUANTITIES:
                delta, scatter = difference(groups["walls_250"], groups[other], key)
                cells.append(f"{delta:+.3f} pp（{scatter:.3f}）")
            lines.append(f"| 新公式 − {groups[other]['label']} | | " + " | ".join(cells) + " | | |")
    write_table("section2_extrema.md", lines)
    # figure: the solid-side and floor pairs per step against time (two panels, one per measure)
    plt = style()
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True, constrained_layout=True)
    palette = ["#1f3b73", "#2a9d8f", "#e76f51", "#8e5ea2", "#c9a227"]
    with open(FIGURES / "section2_pair_counters.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "time_end_of_interval", "steps", "pairs", "solid_side_pairs", "floor_pairs",
                         "largest_factor"])
        for index, row in enumerate(rows):
            counters = row["counters"]
            if not counters:
                continue
            time = np.array([item["step"] for item in counters]) * 3.0e-5
            steps = np.array([item["steps"] for item in counters], dtype=float)
            solid = np.array([item["solid_side_pairs"] for item in counters], dtype=float) / steps
            floor = np.array([item["floor_pairs"] for item in counters], dtype=float) / steps
            for item, moment in zip(counters, time):
                writer.writerow([row["name"], f"{moment:.4f}", item["steps"], item["pairs"], item["solid_side_pairs"],
                                 item["floor_pairs"], f"{item['largest_factor']:.5f}"])
            # 1 time unit means (333 checks) for the plot
            bins = np.floor(time).astype(int)
            centres = np.unique(bins)
            solid_mean = [solid[bins == value].mean() for value in centres]
            floor_mean = [floor[bins == value].mean() for value in centres]
            axes[0].plot(centres + 0.5, solid_mean, color=palette[index], linewidth=0.9, label=row["name"].replace("rot30_walls_g2_", ""))
            axes[1].plot(centres + 0.5, floor_mean, color=palette[index], linewidth=0.9)
    axes[0].set_ylabel("solid-side pairs / step")
    axes[1].set_ylabel("floor-bound pairs / step")
    axes[1].set_xlabel("t (1-unit means of the 100-step counts)")
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=7)
    for axis in axes:
        axis.grid(axis="y", color="0.9", linewidth=0.5)
    figure.savefig(FIGURES / "section2_pair_counters.png", dpi=200)
    summary = {"runs": [{key: value for key, value in row.items() if key != "counters"} for row in rows],
               "groups": {key: value for key, value in groups.items() if value}}
    (CACHE.parent / "section2.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return 0


def section45(arguments) -> int:
    groups = {group: group_statistics(group) for group in GROUPS if group != "walls_round1_250"}
    present = {key: value for key, value in groups.items() if value}
    lines = ["| 分辨率 | 组 | 次数 | " + " | ".join(f"{SYMBOLS[key]}（%）" for key in QUANTITIES) + " | u(y) L2 | v(x) L2 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for group, entry in present.items():
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {len(entry['runs'])} | "
                     + " | ".join(deviation_cells(entry)) + f" | {entry['l2_u']['mean']:.5f} | {entry['l2_v']['mean']:.5f} |")
    lines.append("")
    lines.append("对 Marchi 等 2021 的偏差（%，组平均；括号里是组内极差）。")
    write_table("section45_groups.md", lines)

    def contrast(first: str, second: str, title: str, file_name: str) -> None:
        lines = [f"| {title} | " + " | ".join(f"{SYMBOLS[key]}（pp，散布）" for key in QUANTITIES) + " |",
                 "|---|---|---|---|---|"]
        deltas = {}
        for resolution in (250, 500):
            one, two = present.get(f"{first}_{resolution}"), present.get(f"{second}_{resolution}")
            if not one or not two:
                continue
            cells = []
            for key in QUANTITIES:
                delta, scatter = difference(one, two, key)
                deltas.setdefault(key, {})[resolution] = delta
                cells.append(f"{delta:+.3f}（{scatter:.3f}）")
            lines.append(f"| {resolution}² | " + " | ".join(cells) + " |")
        if all(len(value) == 2 for value in deltas.values()) and deltas:
            lines.append("| 250² / 500² 之比 | " + " | ".join(
                f"{deltas[key][250] / deltas[key][500]:.2f}" if abs(deltas[key][500]) > 1e-12 else "—" for key in QUANTITIES)
                + " |")
        write_table(file_name, lines)

    contrast("crossed", "stationary", "盖边跟着盖子 − 盖边属于静止墙", "section4.md")
    contrast("stationary", "box", "半空间（静止规则）− 盒子原路径", "section4_regression.md")
    contrast("walls", "box", "只转墙 − 轴对齐盒子", "section5.md")
    # figure: deviation against resolution, one panel per quantity
    plt = style()
    figure, axes = plt.subplots(1, 4, figsize=(8.6, 2.8), constrained_layout=True)
    series = (("box", "box path"), ("stationary", "half-spaces, junction at rest"), ("crossed", "half-spaces, lid edge moves"),
              ("walls", "walls turned 30°"))
    with open(FIGURES / "section45_extrema.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "resolution", "runs", *[f"{key}_deviation_percent_mean" for key in QUANTITIES],
                         *[f"{key}_deviation_percent_range" for key in QUANTITIES]])
        for group, entry in present.items():
            writer.writerow([group, entry["resolution"], len(entry["runs"]), *[f"{entry[key]['mean']:.5f}" for key in QUANTITIES],
                             *[f"{entry[key]['range']:.5f}" for key in QUANTITIES]])
    for axis, key in zip(axes, QUANTITIES):
        for prefix, label in series:
            points = [(present[f"{prefix}_{resolution}"]["resolution"], present[f"{prefix}_{resolution}"][key])
                      for resolution in (250, 500) if f"{prefix}_{resolution}" in present]
            if not points:
                continue
            x = [1.0 / resolution for resolution, _ in points]
            y = [value["mean"] for _, value in points]
            axis.plot(x, y, "-o", color=COLOURS[prefix], markersize=3.5, linewidth=1.0, label=label)
            for (resolution, value), position in zip(points, x):
                if len(value["values"]) > 1:
                    axis.plot([position, position], [value["min"], value["max"]], color=COLOURS[prefix], linewidth=0.6)
        axis.axhline(0.0, color="0.7", linewidth=0.5)
        axis.set_xlim(0.0, 0.0045)
        axis.set_xticks([0.002, 0.004])
        axis.set_xticklabels(["500²", "250²"])
        axis.set_title({"psi_min": r"$\psi_{min}$", "u_min": r"$u_{min}$", "v_max": r"$v_{max}$",
                        "v_min": r"$v_{min}$"}[key])
        axis.grid(axis="y", color="0.92", linewidth=0.5)
    axes[0].set_ylabel("deviation from Marchi et al. (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=7)
    figure.savefig(FIGURES / "section45_extrema.png", dpi=200)
    (CACHE.parent / "section45.json").write_text(json.dumps(present, indent=1, default=float), encoding="utf-8")
    return 0


def first_layer(arguments) -> int:
    """The distance of the first fluid layer to the wall (the box frame; corners left out), window snapshots."""
    runs = {250: {"box": [(ROUND1, f"box_r{index}") for index in (1, 2, 3)],
                  "walls": [(LOCAL, f"rot30_walls_g2_r{index}") for index in range(1, 6)]},
            500: {"box": [(REMOTE, "n500_box_r1")], "walls": [(REMOTE, f"n500_rot30_walls_r{index}") for index in (1, 2)]}}
    half_widths = {250: 0.502, 500: 0.501}
    results = {}
    edges = np.linspace(-0.25, 1.5, 71)
    for resolution, kinds in runs.items():
        spacing = 1.0 / resolution
        half = half_widths[resolution]
        for kind, members in kinds.items():
            distances = []
            for root, name in members:
                directory = root / name / "snapshots"
                for path in sorted(directory.glob("t*.npz")):
                    with np.load(path) as archive:
                        material = archive["material"]
                        positions = archive["positions"].astype(np.float64)[:, :2]
                    fluid = positions[material == 0]
                    gaps = half - np.abs(fluid)                                  # distance to the two walls of each axis
                    nearest = gaps.min(axis=1)
                    corner = (gaps < 4.0 * spacing).all(axis=1)
                    keep = (nearest < 1.5 * spacing) & ~corner
                    distances.append(nearest[keep] / spacing)
            if not distances:
                continue
            values = np.concatenate(distances)
            results[(resolution, kind)] = values
            print(f"[round2] first layer {resolution}^2 {kind}: {values.size:,} samples, median {np.median(values):.3f} dx",
                  flush=True)
    lines = ["| 分辨率 | 墙 | 样本（快照 × 粒子） | 中位数 / Δx | p5 / Δx | p1 / Δx | 最小 / Δx | < 0.25 Δx 的比例 | < 0 的比例 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (resolution, kind), values in results.items():
        lines.append(f"| {resolution}² | {'只转墙 30°（斜墙）' if kind == 'walls' else '轴对齐盒子'} | {values.size:,} | "
                     f"{np.median(values):.3f} | {np.percentile(values, 5):.3f} | {np.percentile(values, 1):.3f} | "
                     f"{values.min():.3f} | {100 * (values < 0.25).mean():.2f} % | {100 * (values < 0.0).mean():.3f} % |")
    lines.append("")
    lines.append("离墙 1.5 Δx 以内、离角 4 Δx 以外的流体粒子到最近墙面的距离；窗口 80–100 的快照（盒子坐标，转回后）。")
    write_table("first_layer.md", lines)
    plt = style()
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True, constrained_layout=True)
    with open(FIGURES / "first_layer.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["resolution", "wall", "bin_low_over_dx", "bin_high_over_dx", "density"])
        for axis, resolution in zip(axes, (250, 500)):
            for kind, label in (("box", "axis-aligned box"), ("walls", "walls turned 30°")):
                if (resolution, kind) not in results:
                    continue
                density, _ = np.histogram(results[(resolution, kind)], bins=edges, density=True)
                for low, high, value in zip(edges[:-1], edges[1:], density):
                    writer.writerow([resolution, kind, f"{low:.4f}", f"{high:.4f}", f"{value:.6f}"])
                axis.step(edges[:-1], density, where="post", color=COLOURS[kind], linewidth=0.9, label=label)
            axis.axvline(0.25, color="0.6", linewidth=0.5, linestyle="--")
            axis.axvline(0.5, color="0.8", linewidth=0.5)
            axis.set_xlim(edges[0], edges[-1])
            axis.set_title(f"{resolution}²")
            axis.set_xlabel("distance to the wall / dx")
        axes[0].set_ylabel("probability density")
        axes[0].legend(fontsize=7)
    figure.savefig(FIGURES / "first_layer.png", dpi=200)
    return 0


def section8(arguments) -> int:
    groups = {group: group_statistics(group) for group in ("box_250", "stationary_250")}
    if not all(groups.values()):
        print("[round2] section 8: runs missing")
        return 1
    lines = ["| 半空间（最终代码）− 盒子原路径，250² | " + " | ".join(f"{SYMBOLS[key]}" for key in QUANTITIES) + " | u(y) L2 | v(x) L2 |",
             "|---|---|---|---|---|---|---|"]
    cells = []
    for key in QUANTITIES:
        delta, scatter = difference(groups["stationary_250"], groups["box_250"], key)
        cells.append(f"{delta:+.3f} pp（散布 {scatter:.3f}）")
    l2 = [f"{groups['stationary_250'][key]['mean'] - groups['box_250'][key]['mean']:+.5f}" for key in ("l2_u", "l2_v")]
    lines.append("| 差 | " + " | ".join(cells) + f" | {l2[0]} | {l2[1]} |")
    write_table("section8_cavity.md", lines)
    return 0


TC_RESULTS = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "taylor_couette" / "results"
TC_FLOAT32 = REPOSITORY_ROOT.parent / "vulkan-demo-wall-crossing-f32" / "logs" / "general_geometry" / "taylor_couette"
# name -> (directory, c0, CFL, pst_main, delta, kick, panel)
TC_RUNS = {
    "r10": (TC_RESULTS / "r10", 20, 0.15, 0.1, 0.1, "float32", "ab"),
    "r10_rep2": (TC_RESULTS / "r10_rep2", 20, 0.15, 0.1, 0.1, "float32", "a"),
    "r10_rep3": (TC_RESULTS / "r10_rep3", 20, 0.15, 0.1, 0.1, "float32", "a"),
    "r10_cfl0p075": (TC_RESULTS / "r10_cfl0p075", 20, 0.075, 0.1, 0.1, "float32", "a"),
    "r10_compensated": (TC_FLOAT32 / "r10_compensated", 20, 0.15, 0.1, 0.1, "Kahan", "a"),
    "r10_cfl0p075_compensated": (TC_FLOAT32 / "r10_cfl0p075_compensated", 20, 0.075, 0.1, 0.1, "Kahan", "a"),
    "r10_pst_half": (TC_RESULTS / "r10_pst_half", 20, 0.15, 0.05, 0.1, "float32", "b"),
    "r10_c40": (TC_RESULTS / "r10_c40", 40, 0.15, 0.1, 0.1, "float32", "b"),
    "r10_c40_delta_half": (TC_RESULTS / "r10_c40_delta_half", 40, 0.15, 0.1, 0.05, "float32", "b"),
    "r10_c40_pst_half": (TC_RESULTS / "r10_c40_pst_half", 40, 0.15, 0.05, 0.1, "float32", "b"),
    "r10_c40_pst_quarter": (TC_RESULTS / "r10_c40_pst_quarter", 40, 0.15, 0.025, 0.1, "float32", "b"),
    "r10_c40_both": (TC_RESULTS / "r10_c40_both", 40, 0.15, 0.05, 0.05, "float32", "b"),
}


def section7(arguments) -> int:
    """Taylor-Couette R1/h = 10: the dt, kick, PST and delta variants (table section7.md, figure section7_profiles.png)."""
    loaded = {}
    for name, (directory, *_rest) in TC_RUNS.items():
        if (directory / "summary.json").exists():
            loaded[name] = (json.loads((directory / "summary.json").read_text(encoding="utf-8")),
                            dict(np.load(directory / "profile.npz")))
        else:
            print(f"[round2] {name}: no result in {directory}")
    lines = ["| 运行 | c0 | CFL | PST 主系数 | δ | 速度更新 | PST 每单位时间的位移 ∝ c0 × 系数（以基准为 1） | v_θ 相对 L2 | 压力相对 L2 | 力矩 | 平均径向速度 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (summary, profile) in loaded.items():
        _, c0, cfl, pst, delta, kick, _ = TC_RUNS[name]
        count = profile["count"].astype(float)
        radial = float((profile["radial"] * count).sum() / count.sum())
        lines.append(f"| {name} | {c0} | {cfl} | {pst} | {delta} | {kick} | {c0 * pst / 2.0:.2f} | "
                     f"{summary['velocity_l2_relative_particles']:.3e} | {summary['pressure_l2_relative_particles']:.3e} | "
                     f"{100 * summary['torque_relative_error_particles']:+.3f} % | {radial:+.1e} |")
    write_table("section7.md", lines)
    plt = style()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, constrained_layout=True)
    palette = ["#1f3b73", "#2a9d8f", "#e76f51", "#8e5ea2", "#c9a227", "#6c757d", "#a0522d"]
    with open(FIGURES / "section7_profiles.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "mean_radius", "velocity_error_against_particles", "count"])
        for panel, axis, title in (("a", axes[0], "c0 = 20: dt and the kick"), ("b", axes[1], "PST and delta, c0 = 20 / 40")):
            index = 0
            for name, (summary, profile) in loaded.items():
                if panel not in TC_RUNS[name][6]:
                    continue
                error = profile["velocity"] - profile["exact_velocity_particles"]
                keep = profile["count"] > 0
                for radius, value, number in zip(profile["mean_radius"][keep], error[keep], profile["count"][keep]):
                    writer.writerow([name, f"{radius:.6f}", f"{value:.6e}", int(number)])
                _, c0, cfl, pst, delta, kick, _ = TC_RUNS[name]
                label = {"a": f"{name.replace('r10_', '').replace('r10', 'base')}",
                         "b": f"c0 {c0}, PST {pst}, δ {delta}"}[panel]
                axis.plot(profile["mean_radius"][keep], error[keep], color=palette[index % len(palette)],
                          linewidth=0.9, label=label)
                index += 1
            axis.axhline(0.0, color="0.7", linewidth=0.5)
            axis.set_title(title)
            axis.set_xlabel("r")
            axis.legend(fontsize=6)
            axis.grid(axis="y", color="0.92", linewidth=0.5)
        axes[0].set_ylabel(r"$\langle v_\theta\rangle - \langle v_\theta^{exact}(r_p)\rangle$")
    figure.savefig(FIGURES / "section7_profiles.png", dpi=200)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("section2", "section45", "first_layer", "section7", "section8", "all"))
    arguments = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    commands = {"section2": section2, "section45": section45, "first_layer": first_layer, "section7": section7,
                "section8": section8}
    if arguments.command == "all":
        return max(function(arguments) for function in commands.values())
    return commands[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
