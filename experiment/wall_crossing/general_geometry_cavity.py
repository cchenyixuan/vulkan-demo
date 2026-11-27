"""
general_geometry_cavity.py - the 2-D 250^2 cavity runs of the general geometry, phase 1 (claude/general_geometry_report.md
4.1.3 and 4.3): every run from rest to t = 100 (cavity_run.py, the window 80-100), analysed as the earlier 2-D cavity
runs (experiment/validation/cavity_analysis.analyse_run: psi_min in the wall frame from the snapshots, u_min / v_max /
v_min from the dense centre lines, the profile L2 against Marchi et al. (2021), wall frame, MLS); a turned case was
turned back by the runner before sampling (numerics.wall_crossing.geometry.analysis_rotation).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_cavity

Groups: box (the box path, three runs: the axis-aligned reference and the run-to-run scatter), half_spaces (the box
as four half-spaces, the general path: 4.1.3), rot30_all and rot30_walls (4.3), three runs each with the junction rule
of commit 7233c43 (v_w of the record's body; runs *_fix_r*), and the same three groups with the first version's rule
(v_w of the crossed primitive's body; runs *_r*: the failed regression, report section 7). Per group
the mean and the range (max - min) of each quantity's deviation from Marchi (%), the difference of the group mean
from the box's in percentage points against the scatter, and the difference of the mean dense centre lines.
Each run's analysis is cached in logs/general_geometry/cavity/run_analysis/<run>.json (delete it to redo).
Writes logs/general_geometry/cavity/analysis.json, claude/general_geometry/tables/cavity_*.md,
claude/general_geometry/cavity_extrema.png + .csv, cavity_startup.png + .csv.
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROOT = REPOSITORY_ROOT / "logs" / "general_geometry" / "cavity" / "cavity"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "")   # round2: round 2
TABLES = FIGURES / "tables"
GROUPS = {"box": ("box_r1", "box_r2", "box_r3"),
          "half_spaces": ("half_spaces_fix_r1", "half_spaces_fix_r2", "half_spaces_fix_r3"),
          "rot30_all": ("rot30_all_fix_r1", "rot30_all_fix_r2", "rot30_all_fix_r3"),
          # rot30_walls_fix_r1 lost all but 30 particles within one sample interval at t = 40.1 (no precursor, no
          # driver event; report section 7.3), r4 replaces it
          "rot30_walls": ("rot30_walls_fix_r2", "rot30_walls_fix_r3", "rot30_walls_fix_r4"),
          "half_spaces_first": ("half_spaces_r1", "half_spaces_r2"),
          "rot30_all_first": ("rot30_all_r1", "rot30_all_r2", "rot30_all_r3"),
          "rot30_walls_first": ("rot30_walls_r1", "rot30_walls_r2", "rot30_walls_r3")}
LABELS = {"box": "盒子（原路径）", "half_spaces": "盒子写成半空间（一般路径）", "rot30_all": "整体转 30°",
          "rot30_walls": "只转墙 30°", "half_spaces_first": "盒子写成半空间，初版规则（k* 的物体）",
          "rot30_all_first": "整体转 30°，初版规则", "rot30_walls_first": "只转墙 30°，初版规则"}
TICKS = {"box": "box path", "half_spaces": "half-spaces", "rot30_all": "turned (all)", "rot30_walls": "turned (walls)",
         "half_spaces_first": "half-spaces, first rule", "rot30_all_first": "turned (all), first rule",
         "rot30_walls_first": "turned (walls), first rule"}
CACHE = REPOSITORY_ROOT / "logs" / "general_geometry" / "cavity" / "run_analysis"
QUANTITIES = ("psi_min", "u_min", "v_max", "v_min")


def analyse() -> dict:
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    reference = marchi2021()["extrema"]
    runs = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for group, names in GROUPS.items():
        for name in names:
            cached = CACHE / f"{name}.json"
            if cached.exists():
                runs[name] = json.loads(cached.read_text(encoding="utf-8"))
                runs[name]["group"] = group
                continue
            result = ROOT / name / "result.json"
            if not result.exists() or json.loads(result.read_text(encoding="utf-8")).get("status") != "complete":
                print(f"[cavity] {name}: not finished", flush=True)
                continue
            run = load_run(name, root=ROOT)
            if run is None:
                print(f"[cavity] {name}: no run", flush=True)
                continue
            analysis = analyse_run(run, average_span=20.0, tolerance=1.0e-3, window=10.0, with_stream_function=True)
            stream = analysis["stream"] or {}
            values = {"psi_min": stream.get("psi_min_wall"), "u_min": analysis["extrema"]["u_min"]["value"],
                      "v_max": analysis["extrema"]["v_max"]["value"], "v_min": analysis["extrema"]["v_min"]["value"]}
            deviation = {key: (100.0 * (abs(value) - abs(reference[key][0])) / abs(reference[key][0])
                               if value is not None else None) for key, value in values.items()}
            errors = analysis["errors"]
            rows = run["rows"]
            runs[name] = {"group": group, "values": values, "deviation": deviation,
                          "l2_u": errors[("wall", "mls", "u")]["L2"], "l2_v": errors[("wall", "mls", "v")]["L2"],
                          "window": analysis["window"], "samples": analysis["samples_in_window"],
                          "snapshots": stream.get("snapshots"), "t_last": analysis["t_last"],
                          "dense_u": analysis["statistics"]["u_dense_mls"]["mean"].tolist(),
                          "dense_v": analysis["statistics"]["v_dense_mls"]["mean"].tolist(),
                          "startup": [{"time": row["time"], "kinetic_energy": row["kinetic_energy"],
                                       "max_speed": row["max_speed"]} for row in rows[:25]],
                          "mls_fallbacks": int(sum(row.get("mls_fallbacks", 0) for row in rows))}
            cached.write_text(json.dumps(runs[name], default=float), encoding="utf-8")
            print(f"[cavity] {name}: window {analysis['window']}, " + ", ".join(
                f"{key} {deviation[key]:+.3f} %" for key in QUANTITIES if deviation[key] is not None)
                  + f", L2 {runs[name]['l2_u']:.5f} / {runs[name]['l2_v']:.5f}", flush=True)
    return runs


def summarise(runs: dict) -> dict:
    groups = {}
    for group, names in GROUPS.items():
        members = [runs[name] for name in names if name in runs]
        if not members:
            continue
        entry = {"runs": [name for name in names if name in runs]}
        for key in QUANTITIES:
            values = np.array([member["deviation"][key] for member in members if member["deviation"][key] is not None])
            entry[key] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                          "range": float(values.max() - values.min())}
        for key in ("l2_u", "l2_v"):
            values = np.array([member[key] for member in members])
            entry[key] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                          "range": float(values.max() - values.min())}
        entry["dense_u"] = np.mean([member["dense_u"] for member in members], axis=0)
        entry["dense_v"] = np.mean([member["dense_v"] for member in members], axis=0)
        groups[group] = entry
    return groups


def main() -> int:
    runs = analyse()
    groups = summarise(runs)
    box = groups["box"]
    lines = ["| 组 | 次数 | ψ_min | u_min | v_max | v_min | u(y) L2 | v(x) L2 |", "|---|---|---|---|---|---|---|---|"]
    for group, entry in groups.items():
        cells = [f"{entry[key]['mean']:+.3f} %（{entry[key]['min']:+.3f} … {entry[key]['max']:+.3f}）"
                 for key in QUANTITIES]
        cells += [f"{entry[key]['mean']:.5f}（{entry[key]['min']:.5f} … {entry[key]['max']:.5f}）"
                  for key in ("l2_u", "l2_v")]
        lines.append(f"| {LABELS[group]} | {len(entry['runs'])} | " + " | ".join(cells) + " |")
    lines += ["", "| 组 − 盒子（组平均之差） | ψ_min | u_min | v_max | v_min | u(y) L2 | v(x) L2 | 密中心线之差 L2 / L∞（u；v） |",
              "|---|---|---|---|---|---|---|---|"]
    comparison = {}
    for group, entry in groups.items():
        if group == "box":
            continue
        comparison[group] = {}
        cells = []
        for key in QUANTITIES + ("l2_u", "l2_v"):
            difference = entry[key]["mean"] - box[key]["mean"]
            scatter = max(box[key]["range"], entry[key]["range"])
            within = abs(difference) <= scatter
            comparison[group][key] = {"difference": difference, "scatter": scatter, "within": within}
            unit = " pp" if key in QUANTITIES else ""
            digits = 3 if key in QUANTITIES else 5
            cells.append(f"{difference:+.{digits}f}{unit}（散布 {scatter:.{digits}f}；{'以内' if within else '超出'}）")
        delta_u = entry["dense_u"] - box["dense_u"]
        delta_v = entry["dense_v"] - box["dense_v"]
        profile = (f"{np.sqrt(np.mean(delta_u ** 2)):.5f} / {np.abs(delta_u).max():.5f}；"
                   f"{np.sqrt(np.mean(delta_v ** 2)):.5f} / {np.abs(delta_v).max():.5f}")
        comparison[group]["profile_difference"] = profile
        lines.append(f"| {LABELS[group]} | " + " | ".join(cells) + f" | {profile} |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "cavity_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    # figures + CSV
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    colours = {"box": "#08306b", "half_spaces": "#3182bd", "rot30_all": "#6baed6", "rot30_walls": "#9ecae1",
               "half_spaces_first": "#969696", "rot30_all_first": "#969696", "rot30_walls_first": "#969696"}
    figure, axes = plt.subplots(1, 4, figsize=(8.6, 3.0), constrained_layout=True)
    with open(FIGURES / "cavity_extrema.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "group", "psi_min_deviation_percent", "u_min_deviation_percent",
                         "v_max_deviation_percent", "v_min_deviation_percent", "l2_u", "l2_v", "window_start",
                         "window_end"])
        for name, entry in runs.items():
            writer.writerow([name, entry["group"], *[f"{entry['deviation'][key]:.5f}" for key in QUANTITIES],
                             f"{entry['l2_u']:.6f}", f"{entry['l2_v']:.6f}", *entry["window"]])
    for axis_index, key in enumerate(QUANTITIES):
        axis = axes[axis_index]
        for position, (group, names) in enumerate(GROUPS.items()):
            values = [runs[name]["deviation"][key] for name in names if name in runs]
            axis.plot([position] * len(values), values, "o", markersize=3, color=colours[group])
        axis.set_xticks(range(len(GROUPS)))
        axis.set_xticklabels([TICKS[group] for group in GROUPS], fontsize=5, rotation=60, ha="right",
                             rotation_mode="anchor")
        axis.axvline(3.5, color="0.8", linewidth=0.5)
        axis.set_title({"psi_min": r"$\psi_{min}$", "u_min": r"$u_{min}$", "v_max": r"$v_{max}$",
                        "v_min": r"$v_{min}$"}[key] + " deviation (%)", fontsize=7)
        axis.tick_params(direction="in", labelsize=6)
    figure.savefig(FIGURES / "cavity_extrema.png", dpi=200)
    figure, axes = plt.subplots(1, 2, figsize=(6.0, 2.2), constrained_layout=True)
    with open(FIGURES / "cavity_startup.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "time", "kinetic_energy", "max_speed"])
        for group in list(GROUPS)[:4]:
            name = GROUPS[group][0]
            if name not in runs:
                continue
            startup = runs[name]["startup"]
            for row in startup:
                writer.writerow([name, row["time"], row["kinetic_energy"], row["max_speed"]])
            times = [row["time"] for row in startup]
            axes[0].plot(times, [row["kinetic_energy"] for row in startup], color=colours[group], linewidth=0.8,
                         label=group)
            axes[1].plot(times, [row["max_speed"] for row in startup], color=colours[group], linewidth=0.8)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("kinetic energy")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("max speed")
    axes[0].legend(frameon=False, fontsize=6)
    figure.savefig(FIGURES / "cavity_startup.png", dpi=200)
    serialisable = {name: {key: value for key, value in entry.items() if key not in ("dense_u", "dense_v")}
                    for name, entry in runs.items()}
    (ROOT.parent / "analysis.json").write_text(json.dumps({"runs": serialisable, "comparison": comparison,
                                                           "groups": {group: {key: value for key, value in entry.items()
                                                                              if key not in ("dense_u", "dense_v")}
                                                                      for group, entry in groups.items()}},
                                                          indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
