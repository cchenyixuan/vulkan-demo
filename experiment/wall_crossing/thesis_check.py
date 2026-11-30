"""
thesis_check.py - the thesis checks of phase 2 round 5 (claude/thesis_check_report.md): sections 3.1-3.9. Tables and
figures in claude/thesis_check/, logs in logs/geometry_p2/round5/.

    python -m experiment.wall_crossing.thesis_check bisect --ratio 40 --floor 0.25 --device 1 --uuid ... \
        --worktree ../vulkan-demo-wall-crossing-p2r5run2            3.7: the largest stable CFL (to 0.01)
    python -m experiment.wall_crossing.thesis_check trial --ratio 40 --floor 0.25 --cfl 0.15 --viscosity-factor 0.5 ...
                                                                    3.7.2: one run to t = 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round5"
CACHE = ROUND / "thesis_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "thesis_check"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
PYTHON = sys.executable


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 3.7 stability
BISECT = ROUND / "bisect"
UNSTABLE_SPEED = 1.5          # x the inner cylinder's speed (Omega1 R1 = 1): a larger speed by t = 2 is a blow-up
STABILITY_TIME = 2.0
# the trials' defrag cadence: one cadence must stay under the volume constraint's update interval (0.2) up to CFL 0.4,
# else the loader refuses the case (the first bisection of R1/h = 20 took those refusals for blow-ups: its records have
# no "cadence" and are not used)
TRIAL_CADENCE = {10: 200, 20: 250, 40: 500}
PHYSICAL_FAILURES = ("alive", "finite", "InvariantViolation", "overflow")


def trial_case(ratio: int, floor: float, cfl: float, viscosity_factor: float = 1.0) -> pathlib.Path:
    """BISECT/cases/<name>/case.yaml: taylor_couette_2d_r<ratio>_fitted_flush_relax_cfl0p075 (phase 1's default walls)
    with that CFL, numerics.wall_crossing.distance_floor_factor, the defrag cadence TRIAL_CADENCE and (factor != 1) the
    viscosity scaled (a case-local materials.yaml); the material library given by its absolute path."""
    cadence = TRIAL_CADENCE[ratio]
    name = (f"r{ratio}_floor{floor:g}_cfl{cfl:.3f}" + (f"_nu{viscosity_factor:g}" if viscosity_factor != 1.0 else "")
            + f"_d{cadence}")
    source = CASES / f"taylor_couette_2d_r{ratio}_fitted_flush_relax_cfl0p075" / "case.yaml"
    text = source.read_text(encoding="utf-8")
    cadence_line = next(line for line in text.splitlines(keepends=True) if line.startswith("  defrag_cadence: "))
    for old, new in (("  cfl: 0.075\n", f"  cfl: {cfl:.4f}\n"), (cadence_line, f"  defrag_cadence: {cadence}\n"),
                     ("  wall_crossing:\n    geometry:\n",
                      f"  wall_crossing:\n    distance_floor_factor: {floor:g}\n    geometry:\n")):
        if text.count(old) != 1:
            raise ValueError(f"{source}: expected one {old!r}")
        text = text.replace(old, new)
    directory = BISECT / "cases" / name
    directory.mkdir(parents=True, exist_ok=True)
    library_line = next(line for line in text.splitlines() if line.startswith("material_library: "))
    library = (source.parent / library_line.split(": ", 1)[1]).resolve()
    if viscosity_factor != 1.0:
        materials = library.read_text(encoding="utf-8")
        materials = materials.replace("  viscosity: 0.025\n", f"  viscosity: {0.025 * viscosity_factor:g}\n")
        (directory / "materials.yaml").write_text(f"# {library} with the viscosity x {viscosity_factor:g}\n" + materials,
                                                  encoding="utf-8", newline="\n")
        library = directory / "materials.yaml"
    text = text.replace(library_line, f"material_library: {library.as_posix()}")
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    return directory / "case.yaml"


def run_trial(ratio: int, floor: float, cfl: float, device: int, uuid: str, worktree: pathlib.Path,
              viscosity_factor: float = 1.0) -> dict:
    """One run to STABILITY_TIME from the frozen worktree; cached in BISECT/trials.jsonl."""
    case = trial_case(ratio, floor, cfl, viscosity_factor)
    name = case.parent.name
    record_path = BISECT / "trials.jsonl"
    if record_path.exists():
        for line in record_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["name"] == name:
                return entry
    environment = dict(os.environ, TAYLOR_COUETTE_OUT_ROOT=str(BISECT / "couette"),
                       WALL_CROSSING_LOG_ROOT=str(BISECT / "logs"), OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    log = BISECT / "logs" / f"{name}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as handle:
        completed = subprocess.run([PYTHON, "-m", "experiment.wall_crossing.taylor_couette", "run", "--ratio", str(ratio),
                                    "--case", str(case), "--name", name, "--device", str(device), "--uuid", uuid,
                                    "--time", f"{STABILITY_TIME:g}", "--average", "0.5", "--sample-time", "0.05"],
                                   cwd=worktree, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    summary_path = BISECT / "couette" / name / "summary.json"
    entry = {"name": name, "ratio": ratio, "floor": floor, "cfl": cfl, "viscosity_factor": viscosity_factor,
             "exit": completed.returncode, "cadence": TRIAL_CADENCE[ratio]}
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        import csv
        with open(BISECT / "couette" / name / "history.csv", encoding="utf-8") as history_handle:
            speeds = [float(row["speed_maximum"]) for row in csv.DictReader(history_handle)]
        entry.update({"time": summary["time"], "speed_maximum": max(speeds), "alive_constant": summary["alive_constant"],
                      "timestep": summary["timestep"]})
        entry["stable"] = bool(summary["alive_constant"] and max(speeds) <= UNSTABLE_SPEED
                               and summary["time"] >= STABILITY_TIME - 1e-6)
    else:
        text = log.read_text(encoding="utf-8", errors="replace")
        failure = [line for line in text.splitlines() if any(word in line for word in PHYSICAL_FAILURES)
                   and ("Error" in line or "error" in line or "invariant" in line)]
        if not failure:
            raise RuntimeError(f"{name}: the run failed for a reason other than a blow-up, see {log}")
        entry.update({"stable": False, "error": failure[-1][-400:]})
    with open(record_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(f"[thesis_check] {name}: {'stable' if entry['stable'] else 'UNSTABLE'} "
          f"(max speed {entry.get('speed_maximum', float('nan')):.3f}, exit {entry['exit']})", flush=True)
    return entry


def bisect(arguments) -> int:
    """The largest stable CFL to within 0.01: a stable lower and an unstable upper bound (the upper one doubled while
    it is stable), then halving."""
    worktree = pathlib.Path(arguments.worktree).resolve()

    def stable(cfl: float) -> bool:
        return run_trial(arguments.ratio, arguments.floor, round(cfl, 4), arguments.device, arguments.uuid, worktree)["stable"]

    low, high = arguments.low, arguments.high
    if not stable(low):
        print(f"[thesis_check] the lower bound {low} is unstable too", flush=True)
        while low > 0.005 and not stable(low / 2.0):
            low /= 2.0
        high, low = low, low / 2.0
    while stable(high):
        low, high = high, high * 2.0
        if high > 2.0:
            break
    while high - low > 0.01 + 1e-9:
        middle = round(0.5 * (low + high), 4)
        if stable(middle):
            low = middle
        else:
            high = middle
    result = {"ratio": arguments.ratio, "floor": arguments.floor, "largest_stable": low, "smallest_unstable": high,
              "cadence": TRIAL_CADENCE[arguments.ratio]}
    with open(BISECT / "bisect.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(f"[thesis_check] R1/h = {arguments.ratio}, floor {arguments.floor} dx: stable up to CFL {low:.4f}, unstable at "
          f"{high:.4f}", flush=True)
    return 0


def trial(arguments) -> int:
    entry = run_trial(arguments.ratio, arguments.floor, arguments.cfl, arguments.device, arguments.uuid,
                      pathlib.Path(arguments.worktree).resolve(), arguments.viscosity_factor)
    return 0 if entry["stable"] else 1


# ------------------------------------------------------------------------------------------------ 3.1 / 3.6 couette
GENERAL = REPOSITORY_ROOT / "logs" / "general_geometry"
COUETTE_CFL015 = {10: [(GENERAL / "round8" / "couette", f"r10_relax_r{run}") for run in (1, 2, 3)],
                  20: [(GENERAL / "round8" / "couette", "r20_relax_r1"), (GENERAL / "round8" / "couette", "r20_relax_r2"),
                       (GENERAL / "round9" / "couette", "r20_relax_r3"), (GENERAL / "round9" / "couette", "r20_relax_r4")]}
REMOTE_COUETTE = ROUND / "remote" / "couette"
CURVES = ROUND / "curves"
# the remote runs and this machine's curve run of the same case (taylor_couette.py run --time 40 --average 5, the same
# solver; the curve run also records every sample's error); R1/h = 40: the remote r1 and the curve run
COUETTE_CFL0075 = {10: [(REMOTE_COUETTE, f"r10_cfl0p075_r{run}") for run in (1, 2, 3)] + [(CURVES, "r10_cfl0p075_curve")],
                   20: [(REMOTE_COUETTE, f"r20_cfl0p075_r{run}") for run in (1, 2, 3)] + [(CURVES, "r20_cfl0p075_curve")],
                   40: [(REMOTE_COUETTE, "r40_cfl0p075_r1"), (CURVES, "r40_cfl0p075_curve")]}
CURVE_RUNS = {("0.15", 10): "r10_cfl0p15_curve", ("0.15", 20): "r20_cfl0p15_curve",
              ("0.075", 10): "r10_cfl0p075_curve", ("0.075", 20): "r20_cfl0p075_curve",
              ("0.075", 40): "r40_cfl0p075_curve"}


def couette_entry(root: pathlib.Path, name: str) -> dict | None:
    """One Taylor-Couette run: its window, the measures, the kinetic energy's change over the window and the last 10
    time units, the error profile (binned v_theta - the analytic value at the particles' radii, over the rms of the
    latter: the normalisation of the L2 measure)."""
    import csv
    directory = root / name
    if not (directory / "summary.json").exists():
        return None
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with open(directory / "history.csv", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    times = np.array([float(row["time"]) for row in history])
    energy = np.array([float(row["kinetic_energy"]) for row in history])
    start, end = summary["average_window"]

    def energy_at(moment: float) -> float:
        return float(np.interp(moment, times, energy))

    profile = dict(np.load(directory / "profile.npz"))
    exact = profile["exact_velocity_particles"]
    error = (profile["velocity"] - exact) / np.sqrt(np.mean(exact ** 2))
    middle = int(np.argmin(np.abs(profile["centres"] - 0.75)))
    curve = None
    if "velocity_l2_particles_sample" in history[0]:
        curve = [(float(row["time"]), float(row["velocity_l2_particles_sample"])) for row in history]
    return {"name": name, "time": summary["time"], "window": [start, end], "samples": summary["samples_averaged"],
            "timestep": summary["timestep"], "spacing": summary["spacing"],
            "velocity": summary["velocity_l2_relative_particles"], "pressure": summary["pressure_l2_relative_particles"],
            "torque": summary["torque_relative_error_particles"], "alive_constant": summary["alive_constant"],
            "energy_window_change": energy_at(end) / energy_at(start) - 1.0,
            "energy_last10_change": energy_at(end) / energy_at(end - 10.0) - 1.0,
            "energy_curve": [(float(t), float(e)) for t, e in zip(times, energy / energy[-1])],
            "error_profile": {"r": profile["centres"].tolist(), "error": error.tolist()},
            "error_inner": float(error[0]), "error_middle": float(error[middle]), "error_outer": float(error[-1]),
            "sample_curve": curve}


def couette_group(runs: list) -> list:
    return [entry for entry in (couette_entry(root, name) for root, name in runs) if entry]


def mean_std(values) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3g} ± {values.std(ddof=1):.2g}" if values.size > 1 else f"{values.mean():.3g}"


def couette_window(arguments) -> int:
    """3.1: the CFL 0.15 runs of R1/h = 10 (3) and 20 (4): windows, steadiness, error over time and radius."""
    record, lines = {}, ["| R₁/h | 运行 | Δt | 结束时间 | 取平均的窗口 | 窗口内样本 | 窗口内动能变化 | 最后 10 个时间单位的动能变化 | "
                         "v_θ 误差 × 10⁴ | 贴内筒一层 | 中间（r = 0.75） | 贴外筒一层 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ratio, runs in COUETTE_CFL015.items():
        entries = couette_group(runs)
        record[ratio] = entries
        for entry in entries:
            lines.append(f"| {ratio} | `{entry['name']}` | {entry['timestep']:.3g} | {entry['time']:.3f} | "
                         f"{entry['window'][0]:.4f}–{entry['window'][1]:.3f} | {entry['samples']} | "
                         f"{100 * entry['energy_window_change']:+.3f} % | {100 * entry['energy_last10_change']:+.3f} % | "
                         f"{1e4 * entry['velocity']:.2f} | {100 * entry['error_inner']:+.2f} % | "
                         f"{100 * entry['error_middle']:+.2f} % | {100 * entry['error_outer']:+.2f} % |")
        lines.append(f"| {ratio} | **均值 ± 标准差** | | | | | {mean_std([100 * e['energy_window_change'] for e in entries])} % | "
                     f"{mean_std([100 * e['energy_last10_change'] for e in entries])} % | "
                     f"{mean_std([1e4 * e['velocity'] for e in entries])} | "
                     f"{mean_std([100 * e['error_inner'] for e in entries])} % | {mean_std([100 * e['error_middle'] for e in entries])} % | "
                     f"{mean_std([100 * e['error_outer'] for e in entries])} % |")
    curves = {f"{cfl}|{ratio}": couette_entry(CURVES, name) for (cfl, ratio), name in CURVE_RUNS.items()}
    write_table("couette_window.md", lines + [
        "", "R1 = 0.5、R2 = 1、Re 20、c0 = 20、CFL 0.15，贴体 + 补洞 + `flush` + 松弛（第八、九轮的运行）。`taylor_couette.py` 跑到"
            " `--time 40`（取整到整理周期的整数倍），对最后 `--average 5` 个时间单位取平均；没有平稳判据，结束时间和窗口是固定的。"
            "动能变化 = 末 / 起 − 1。误差列 = (箱内 v_θ 均值 − 箱内粒子半径上解析值的均值) / 解析值的均方根（v_θ 相对 L2 的归一化），"
            "贴内筒一层 = 第一个 Δx 宽的箱，贴外筒一层 = 最后一个。"])
    save("couette_window.json", {"runs": record, "curves": curves})
    couette_figure("couette_window", {f"R₁/h = {ratio}，CFL 0.15": entries for ratio, entries in record.items()},
                   {f"R₁/h = {ratio}，CFL {cfl}（单独重跑，逐样本）": entry for (cfl, ratio), entry in
                    ((key, curves[f"{key[0]}|{key[1]}"]) for key in CURVE_RUNS) if entry and cfl == "0.15"})
    return 0


def couette_figure(stem: str, groups: dict, curves: dict) -> None:
    """Three panels: the kinetic energy over its final value (every run), the per-sample v_theta error (the curve
    runs), the error profile against (r - R1) / (R2 - R1) (the mean of each group)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_font(plt)
    figure_, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    # one colour per (R1/h, CFL) in every panel and figure (the colour follows the run set, not its place in a list);
    # CFL 0.075 dashed
    colours = {(10, "0.15"): "#1f3b73", (20, "0.15"): "#e76f51", (10, "0.075"): "#2a9d8f", (20, "0.075"): "#8e5ea2",
               (40, "0.075"): "#b08900"}

    def style(label: str) -> dict:
        import re
        match = re.search(r"= (\d+)，CFL ([0-9.]+)", label)
        key = (int(match.group(1)), match.group(2)) if match else None
        return {"color": colours.get(key, "#555555"), "linestyle": "--" if key and key[1] == "0.075" else "-"}

    rows = []
    plain = lambda value: value.replace("₁", "1").replace("₂", "2")   # the plot font has no subscripts
    for index, (label, entries) in enumerate(groups.items()):
        colour, dash = style(label)["color"], style(label)["linestyle"]
        for number, entry in enumerate(entries):
            times, values = zip(*entry["energy_curve"])
            axes[0].plot(times, np.abs(np.asarray(values) - 1.0) + 1e-7, color=colour, linestyle=dash, linewidth=0.8,
                         label=plain(label) if number == 0 else None)
        radius = np.asarray(entries[0]["error_profile"]["r"])
        errors = np.mean([entry["error_profile"]["error"] for entry in entries], axis=0)
        axes[2].plot((radius - 0.5) / 0.5, 100 * errors, color=colour, linestyle=dash, linewidth=1.2, marker="o",
                     markersize=2.5, label=plain(f"{label}（{len(entries)} 次平均）"))
        for r_value, e_value in zip(radius, errors):
            rows.append(f"profile,{label},{r_value:.6f},{e_value:.8e}")
        for entry in entries:
            for t_value, k_value in entry["energy_curve"]:
                rows.append(f"energy,{label}|{entry['name']},{t_value:.4f},{k_value:.8e}")
    for index, (label, entry) in enumerate(curves.items()):
        times, values = zip(*entry["sample_curve"])
        axes[1].plot(times, 1e4 * np.asarray(values), linewidth=0.9, label=plain(label), **style(label))
        for t_value, v_value in entry["sample_curve"]:
            rows.append(f"sample_error,{label},{t_value:.4f},{v_value:.8e}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("|动能 / 末值 − 1|")
    axes[0].set_title("动能趋于末值（所有运行）", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("单个样本的 v_θ 误差 × 10⁴")
    axes[1].set_title("v_θ 误差随时间（逐样本，单独重跑）", fontsize=10)
    axes[2].axhline(0.0, color="#888888", linewidth=0.6)
    axes[2].set_xlabel("(r − R1) / (R2 − R1)")
    axes[2].set_ylabel("v_θ 误差 / 解析值的均方根（%）")
    axes[2].set_title("误差沿半径（窗口平均）", fontsize=10)
    for number, axis in enumerate(axes):
        axis.grid(color="#e6e6e6", linewidth=0.5)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7, frameon=False, loc="lower right" if number == 2 else "best")
    for axis in axes[:2]:
        axis.axvspan(35.0, 40.0, color="#f2f2f2", zorder=0)
    figure_.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / f"{stem}.png", dpi=160)
    (FIGURES / f"{stem}.csv").write_text("kind,label,x,value\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / (stem + '.png')}", flush=True)


def set_font(plt) -> None:
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(name in font.name for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def couette_cfl(arguments) -> int:
    """3.6: R1/h = 10, 20, 40 at CFL 0.075 (remote), next to CFL 0.15 (R1/h = 10, 20)."""
    groups = {(0.075, ratio): couette_group(runs) for ratio, runs in COUETTE_CFL0075.items()}
    groups.update({(0.15, ratio): couette_group(runs) for ratio, runs in COUETTE_CFL015.items()})
    lines = ["| CFL | R₁/h | Δt | 次数 | 结束时间 / 窗口 | v_θ 误差 × 10⁴（均值 ± 标准差；各次） | 力矩误差（各次） | 压力误差 × 10³（均值） | "
             "贴内筒一层 | 中间 | 贴外筒一层 | 粒子数守恒 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for (cfl, ratio), entries in sorted(groups.items(), key=lambda item: (-item[0][0], item[0][1])):
        if not entries:
            lines.append(f"| {cfl:g} | {ratio} | | 0 | 没跑完 | | | | | | | |")
            continue
        velocity = np.array([entry["velocity"] for entry in entries])
        record[f"{cfl}|{ratio}"] = entries
        lines.append(f"| {cfl:g} | {ratio} | {entries[0]['timestep']:.3g} | {len(entries)} | {entries[0]['time']:.3f} / "
                     f"{entries[0]['window'][0]:.3f}–{entries[0]['window'][1]:.3f} | {mean_std(1e4 * velocity)}（"
                     + "、".join(f"{1e4 * value:.2f}" for value in velocity) + "） | "
                     + "、".join(f"{100 * entry['torque']:+.3f} %" for entry in entries)
                     + f" | {1e3 * np.mean([entry['pressure'] for entry in entries]):.2f} | "
                     f"{mean_std([100 * e['error_inner'] for e in entries])} % | {mean_std([100 * e['error_middle'] for e in entries])} % | "
                     f"{mean_std([100 * e['error_outer'] for e in entries])} % | "
                     + ("是" if all(entry["alive_constant"] for entry in entries) else "**否**") + " |")
    curves = {f"{cfl}|{ratio}": couette_entry(CURVES, name) for (cfl, ratio), name in CURVE_RUNS.items()}
    write_table("couette_cfl.md", lines + [
        "", "贴体 + 补洞 + `flush` + 松弛，c0 = 20，Re 20。CFL 0.075 的三级都跑到 t = 40、平均 35–40（取整到整理周期）："
            "R₁/h = 10、20 是远端 3 次加本机 1 次（逐样本记误差的那次，各级最后一个），R₁/h = 40 是远端 1 次加本机 1 次；"
            "CFL 0.15 的两级是第八、九轮的运行。v_θ 误差 = 对粒子半径上解析值的相对 L2；压力误差同法（减去 r = 0.75 处的值）；"
            "力矩误差由剖面拟合。R₁/h = 40 的运行用 `--ratio 20 --case …r40…` 起（`--ratio` 只选缺省算例和标签），名字里是 r40。"])
    save("couette_cfl.json", {"groups": record, "curves": curves})
    couette_figure("couette_cfl", {f"R₁/h = {ratio}，CFL {cfl:g}": entries for (cfl, ratio), entries in groups.items()
                                   if entries},
                   {f"R₁/h = {ratio}，CFL {cfl}": curves[f"{cfl}|{ratio}"] for (cfl, ratio) in CURVE_RUNS
                    if curves.get(f"{cfl}|{ratio}")})
    return 0


# ------------------------------------------------------------------------------------------------ 3.3 hydrostatics
REMOTE = ROUND / "remote"
HYDROSTATIC_CONTAINERS = {   # container: (label, {walls: [run directories]})
    "circle": ("圆（R = 0.5，流体在内）", {"lattice": [GENERAL / "round6/hydrostatic/circle_lattice"],
                                          "default": [GENERAL / "round8/hydrostatic/circle_relax_r1"]}),
    "square30": ("倾斜正方形（转 30°）", {"lattice": [REMOTE / "hydrostatic" / "square30_lattice"],
                                         "default": [REMOTE / "hydrostatic" / "square30_fitted"]}),
    "hexagon": ("正六边形（边长 0.5）", {"lattice": [GENERAL / "round6/hydrostatic/hexagon_lattice",
                                                    GENERAL / "round6/hydrostatic/hexagon_lattice_r2"],
                                        "default": [GENERAL / f"round8/hydrostatic/hexagon_relax_r{run}" for run in (1, 2, 3)]}),
    "triangle": ("正三角形（边长 1，锐角）", {"lattice": [GENERAL / "round6/hydrostatic/triangle_lattice"],
                                             "default": [GENERAL / f"round8/hydrostatic/triangle_relax_r{run}" for run in (1, 2)]}),
    "box": ("轴对齐的盒子（参照）", {"lattice": [REMOTE / "hydrostatic" / "box_lattice"],
                                   "default": [REMOTE / "hydrostatic" / "box_fitted"]}),
}


def hydrostatic_table(arguments) -> int:
    lines = ["| 容器 | H | 壁面 | 次数 | \\|v\\| 最大 / √(gH)（各次 → 中位数） | \\|v\\| 均方根 / √(gH)（各次 → 中位数） | 压力误差均方根 / ρgH（中位数） |",
             "|---|---|---|---|---|---|---|"]
    record = {}
    for container, (label, groups) in HYDROSTATIC_CONTAINERS.items():
        for walls, paths in groups.items():
            runs = []
            for path in paths:
                summary_path = path / "summary.json"
                if not summary_path.exists():
                    continue
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("failed"):
                    runs.append({"failed": True, "name": path.name})
                    continue
                scale = summary["scales"]["velocity_sqrt_g_extent"]
                runs.append({"name": path.name, "max": summary["last_fifth"]["speed_maximum_over_scale"],
                             "rms": summary["last_fifth"]["speed_root_mean_square_over_scale"],
                             "pressure": summary["final"]["pressure_error_root_mean_square_over_scale"],
                             "height": scale ** 2 / 10.0, "time": summary["time"]})
            record[f"{container}|{walls}"] = runs
            done = [run for run in runs if not run.get("failed")]
            wall_label = "点阵 + `standoff`" if walls == "lattice" else "第一期默认：贴体 + 补洞 + `flush` + 松弛"
            if not done:
                lines.append(f"| {label} | | {wall_label} | 0 | 没跑完 | | |")
                continue
            lines.append(f"| {label} | {done[0]['height']:.3f} | {wall_label} | {len(done)} | "
                         + "、".join(f"{run['max']:.2e}" for run in done) + f" → **{np.median([r['max'] for r in done]):.2e}** | "
                         + "、".join(f"{run['rms']:.2e}" for run in done) + f" → **{np.median([r['rms'] for r in done]):.2e}** | "
                         f"{np.median([r['pressure'] for r in done]):.2e} |")
    write_table("hydrostatic.md", lines + [
        "", "到 t = 10（`hydrostatic.py`，重力 −y，|g| = 10，c0 = 100）。量的定义同盒子的静水结果（`claude/wall_crossing_report.md` "
            "阶段 2）：末 1/5 段（t = 8–10）里，最大 = 各次采样的最大 |v| 再取最大，均方根 = 各次采样的粒子 |v| 均方根的时间平均；"
            "单位 √(gH)，H = 流体初始的外包盒沿重力方向的范围（表里的 H）。多次运行取中位数。点阵：圆、六边形、三角形是第六轮的运行，"
            "倾斜正方形、盒子本轮补跑（远端，各 1 次）；第一期默认：圆、六边形、三角形是第八轮的运行，倾斜正方形、盒子本轮补跑。"])
    save("hydrostatic.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.4 free surface
FREE_SURFACE_RUNS = {"simple（第二期第一轮，原设置）": REPOSITORY_ROOT / "logs" / "geometry_p2" / "round1" / "free_surface"
                     / "box_run" / "simple",
                     "simple，溃坝的数值设置，c0 = 100": ROUND / "free_surface" / "box_run" / "dambreak_numerics",
                     "simple，溃坝的数值设置和 c0 = 300": ROUND / "free_surface" / "box_run" / "dambreak_settings"}


def free_surface(arguments) -> int:
    """The particles more than h above the initial free surface (y = 0) in every frame (as phase 2 round 1, 4.4)."""
    lines = ["| 运行 | 第一次有粒子高出 h 以上 | 那一帧的个数 | t = 1 时高出 h 以上的个数 | 最高处（高出 / Δx） | 初始自由面下 2h 以内的最大速度（全程） | 全场最大速度 |",
             "|---|---|---|---|---|---|---|"]
    record = {}
    for label, run in FREE_SURFACE_RUNS.items():
        frames = sorted((run / "frames").glob("f*.npz")) if run is not None and (run / "frames").exists() else []
        if not frames:
            lines.append(f"| {label} | 没跑完 | | | | | |")
            continue
        first, count_at_first, surface_speed, field_speed, last = None, 0, 0.0, 0.0, None
        for path in frames:
            with np.load(path) as archive:
                positions = archive["positions"][:, :2].astype(np.float64)
                velocities = archive["velocities"][:, :2].astype(np.float64)
                moment = float(archive["time"])
            above = positions[:, 1] > SURFACE_Y + SUPPORT_2D
            speed = np.linalg.norm(velocities, axis=1)
            surface_speed = max(surface_speed, float(speed[positions[:, 1] > SURFACE_Y - 2.0 * SUPPORT_2D].max()))
            field_speed = max(field_speed, float(speed.max()))
            if above.any() and first is None:
                first, count_at_first = moment, int(above.sum())
            last = (moment, int(above.sum()), float((positions[:, 1].max() - SURFACE_Y) / SPACING_2D))
        record[label] = {"first_time": first, "count_at_first": count_at_first, "last": last,
                         "surface_speed": surface_speed, "field_speed": field_speed}
        lines.append(f"| {label} | " + ("没有" if first is None else f"t = {first:.2f}") + f" | {count_at_first} | "
                     f"{last[1]}（t = {last[0]:.2f}） | {last[2]:.0f} | {surface_speed:.3f} | {field_speed:.3f} |")
    write_table("free_surface.md", lines + [
        "", "封闭的 250² 盒子 [−0.502, 0.502]²（方腔的 OBJ 壁面，盖子静止）装到 y = 0，重力 −y（|g| = 10），体积约束关，simple 壁面，"
            "`box_run.py` 到 t = 1，帧存在整理的步上（每 1,000 步：c0 = 100 时每 0.03，c0 = 300 时每 0.01，所以“第一次”的时间分辨率不同）。“高出 h 以上”= 高出初始自由面（最上一行 y = −0.004）h = 0.02（5Δx）以上，同第二期第一轮 4.4。"])
    save("free_surface.json", record)
    return 0


SUPPORT_2D, SPACING_2D = 0.02, 0.004
SURFACE_Y = -0.004      # the initial free surface: the top row of domain_half.obj


# ------------------------------------------------------------------------------------------------ 3.10 step size
# Phase 2 round 6, 2.2: is the Taylor-Couette v_theta error a function of the time step alone? The five combinations of
# 3.6 and the new CFL 0.0375 runs (the remote, logs/geometry_p2/round6/remote/couette).
ROUND6_COUETTE = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round6" / "remote" / "couette"
STEP_SIZE_GROUPS = {   # (R1/h, CFL): (runs, new in round 6)
    (10, "0.15"): (COUETTE_CFL015[10], False),
    (10, "0.075"): (COUETTE_CFL0075[10], False),
    (10, "0.0375"): ([(ROUND6_COUETTE, f"r10_cfl0p0375_r{run}") for run in (1, 2, 3)], True),
    (20, "0.15"): (COUETTE_CFL015[20], False),
    (20, "0.075"): (COUETTE_CFL0075[20], False),
    (20, "0.0375"): ([(ROUND6_COUETTE, "r20_cfl0p0375_r1")], True),
    (40, "0.075"): (COUETTE_CFL0075[40], False),
}
STEP_SIZE_LINE = (7.8, 4.2)          # the brief's line through the five old points: e = (7.8 - 4.2 dt / dt0) x 1e-4
STEP_SIZE_PREDICTIONS = {(10, "0.0375"): "6.3–6.7", (20, "0.0375"): "约 7.3"}
STEP_SIZE_COLOURS = {10: "#1f3b73", 20: "#e76f51", 40: "#b08900"}


def step_size(arguments) -> int:
    """3.10 (phase 2 round 6, 2.2): every combination's error, actual time step, signed mean error in the inner /
    middle / outer third of the gap, and the trend of the per-sample error over t = 30-40; the figure e against
    dt / dt0."""
    lines = ["| R₁/h | CFL | Δt | Δt/Δt₀ | 次数 | v_θ 误差 e × 10⁴（均值 ± 标准差；各次） | 带符号的平均误差 ⟨v_θ − v_θ 解析⟩ / 解析值均方根："
             "内三分之一 | 中间三分之一 | 外三分之一 | t = 30–40 逐样本误差的走向（× 10⁴ 每单位时间；有逐样本记录的运行） | 直线的预言 × 10⁴ |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    record, points = {}, []
    reference_step = None
    for (ratio, cfl), (runs, new) in STEP_SIZE_GROUPS.items():
        entries = couette_group(runs)
        if not entries:
            lines.append(f"| {ratio} | {cfl} | | | 0 | 没跑完 | | | | | |")
            continue
        if reference_step is None:
            reference_step = entries[0]["timestep"]          # R1/h = 10, CFL 0.15
        step_ratio = entries[0]["timestep"] / reference_step
        velocity = np.array([entry["velocity"] for entry in entries])
        thirds = []
        for entry in entries:
            radius = (np.asarray(entry["error_profile"]["r"]) - 0.5) / 0.5
            error = np.asarray(entry["error_profile"]["error"])
            thirds.append([float(error[(radius >= low) & (radius < high)].mean())
                           for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.01))])
        thirds = np.asarray(thirds)
        slopes = []
        for entry in entries:
            if entry["sample_curve"]:
                times, values = np.asarray(entry["sample_curve"]).T
                window = (times >= 30.0) & (times <= 40.2)
                slopes.append(float(np.polyfit(times[window], 1e4 * values[window], 1)[0]))
        source = ""
        if not slopes and (cfl, ratio) in CURVE_RUNS:
            # the group's own runs carry no per-sample error (rounds 8-9): the separate run of the same case that does
            extra = couette_entry(CURVES, CURVE_RUNS[(cfl, ratio)])
            if extra and extra["sample_curve"]:
                times, values = np.asarray(extra["sample_curve"]).T
                window = (times >= 30.0) & (times <= 40.2)
                slopes.append(float(np.polyfit(times[window], 1e4 * values[window], 1)[0]))
                source = "，单独重跑的那一次"
        trend = "—"
        if slopes:
            mean_slope = float(np.mean(slopes))
            trend = (f"{'升' if mean_slope > 0 else '降'} {mean_slope:+.3f}（{len(slopes)} 次："
                     + "、".join(f"{slope:+.3f}" for slope in slopes) + source + "）")
        predicted = STEP_SIZE_LINE[0] - STEP_SIZE_LINE[1] * step_ratio
        record[f"{ratio}|{cfl}"] = {"timestep": entries[0]["timestep"], "step_ratio": step_ratio,
                                    "velocity": velocity.tolist(), "thirds": thirds.tolist(), "slopes": slopes,
                                    "new": new, "line": predicted}
        points.append((ratio, cfl, step_ratio, velocity, new))
        label = f"**{cfl}（新）**" if new else cfl
        lines.append(f"| {ratio} | {label} | {entries[0]['timestep']:.4g} | {step_ratio:.4g} | {len(entries)} | "
                     f"{mean_std(1e4 * velocity)}（" + "、".join(f"{1e4 * value:.2f}" for value in velocity) + "） | "
                     + " | ".join(f"{mean_std(100 * thirds[:, column])} %" for column in range(3))
                     + f" | {trend} | {predicted:.2f}"
                     + (f"（任务书的预言 {STEP_SIZE_PREDICTIONS[(ratio, cfl)]}）" if (ratio, cfl) in STEP_SIZE_PREDICTIONS
                        else "") + " |")
    # pairs of combinations with the same time step
    pairs = [("10|0.075", "20|0.15"), ("10|0.0375", "20|0.075"), ("20|0.0375", "40|0.075")]
    pair_lines = ["", "| 步长相同的两个组合 | Δt/Δt₀ | e × 10⁴（前者） | e × 10⁴（后者） | 后者 ÷ 前者 |", "|---|---|---|---|---|"]
    for first, second in pairs:
        if first in record and second in record:
            a, b = np.array(record[first]["velocity"]), np.array(record[second]["velocity"])
            pair_lines.append(f"| R₁/h = {first.replace('|', '，CFL ')} 与 R₁/h = {second.replace('|', '，CFL ')} | "
                              f"{record[first]['step_ratio']:.4g} | {mean_std(1e4 * a)} | {mean_std(1e4 * b)} | "
                              f"{b.mean() / a.mean():.2f} |")
    write_table("step_size.md", lines + pair_lines + [
        "", "贴体 + 补洞 + `flush` + 松弛，c0 = 20，Re 20，到 t = 40、平均 35–40。Δt₀ = R₁/h = 10、CFL 0.15 的步长。"
            "e = 对粒子半径上解析值的相对 L2。带符号的平均误差 = 各箱 (v_θ 均值 − 解析值均值) / 解析值的均方根，"
            "按 (r − R₁)/(R₂ − R₁) 分三段取箱的平均（多次运行：均值 ± 标准差）。走向 = t = 30–40 的逐样本误差的线性拟合斜率，"
            "只有记了逐样本误差的运行有（CFL 0.15 和 0.075 各级的本机那一次，CFL 0.0375 的全部）。"
            f"直线 = 任务书的 e ≈ ({STEP_SIZE_LINE[0]} − {STEP_SIZE_LINE[1]}·Δt/Δt₀) × 10⁻⁴。"])
    save("step_size.json", record)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_font(plt)
    figure_, axis = plt.subplots(figsize=(6.4, 4.2))
    ratios = np.linspace(0.1, 1.05, 50)
    axis.plot(ratios, STEP_SIZE_LINE[0] - STEP_SIZE_LINE[1] * ratios, color="#888888", linewidth=1.0, linestyle=":",
              label="e × 10⁴ = 7.8 − 4.2 Δt/Δt0（五个旧点的直线）", zorder=1)
    rows = []
    for ratio, cfl, step_ratio, velocity, new in points:
        colour = STEP_SIZE_COLOURS[ratio]
        axis.scatter(np.full(velocity.size, step_ratio), 1e4 * velocity, s=16, facecolors="none" if new else colour,
                     edgecolors=colour, linewidths=1.0, zorder=3)
        axis.errorbar(step_ratio, 1e4 * velocity.mean(), yerr=1e4 * velocity.std(ddof=1) if velocity.size > 1 else None,
                      fmt="s" if new else "o", color=colour, markersize=7, markerfacecolor="white" if new else colour,
                      capsize=3, linewidth=1.0, zorder=4)
        axis.annotate(f"R1/h {ratio}\nCFL {cfl}", (step_ratio, 1e4 * velocity.mean()), textcoords="offset points",
                      xytext=(7, 4), fontsize=7, color="#333333")
        for value in velocity:
            rows.append(f"{ratio},{cfl},{step_ratio:.6f},{value:.8e},{int(new)}")
    for ratio, colour in STEP_SIZE_COLOURS.items():
        axis.plot([], [], "o", color=colour, label=f"R1/h = {ratio}")
    axis.plot([], [], "s", color="#333333", markerfacecolor="white", label="本轮新跑（CFL 0.0375）")
    axis.set_xscale("log", base=2)
    axis.set_xticks([0.125, 0.25, 0.5, 1.0])
    axis.set_xticklabels(["1/8", "1/4", "1/2", "1"])
    axis.set_xlabel("Δt / Δt0（Δt0：R1/h = 10、CFL 0.15）")
    axis.set_ylabel("v_θ 误差 e × 10⁴（均值 ± 标准差，小点是各次）")
    axis.set_ylim(bottom=0.0)
    axis.grid(color="#e6e6e6", linewidth=0.5)
    axis.legend(fontsize=7, frameon=False, loc="lower left")
    figure_.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "step_size.png", dpi=160)
    (FIGURES / "step_size.csv").write_text("ratio,cfl,step_over_reference,velocity_error,new\n" + "\n".join(rows) + "\n",
                                           encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / 'step_size.png'}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ 3.11 long runs
ROUND7_COUETTE = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round7" / "remote" / "couette"
LONG_RUNS = ((10, "0.15", "r10_cfl0p15_long", COUETTE_CFL015[10]), (20, "0.075", "r20_cfl0p075_long", COUETTE_CFL0075[20]))
LONG_BLOCK = 4                 # windows in a block: 20 time units
LONG_TOLERANCE = 0.05          # "steady": successive blocks differ by less


def window_measures(sums: dict, edges: np.ndarray) -> dict:
    """The measures of one set of bin sums (taylor_couette.py's windows.npz, one window or several added): the v_theta
    error (relative L2 against the analytic value at the particles' own radii), the signed mean error in the inner /
    middle / outer third of the gap (over the rms of the analytic value), the torque error of the profile fit."""
    count = np.maximum(sums["count"], 1)
    velocity = sums["velocity"] / count
    exact = sums["exact_velocity"] / count
    scale = np.sqrt(np.mean(exact ** 2))
    error = (velocity - exact) / scale
    centres = 0.5 * (edges[:-1] + edges[1:])
    place = (centres - 0.5) / 0.5
    fit = np.linalg.lstsq(np.column_stack([sums["radius"] / count, sums["inverse_radius"] / count]), velocity,
                          rcond=None)[0]
    b_exact = (1.0 / 0.5) * 0.5 ** 2 * 1.0 ** 2 / (1.0 ** 2 - 0.5 ** 2)
    return {"velocity": float(np.sqrt(np.mean(error ** 2))),
            "thirds": [float(error[(place >= low) & (place < high)].mean())
                       for low, high in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.01))],
            "torque": float(fit[1] / b_exact - 1.0)}


def long_run(arguments) -> int:
    """3.11 (phase 2 round 7, section 4): the two long Taylor-Couette runs (the default walls; R1/h = 10 at CFL 0.15 to
    t = 200, R1/h = 20 at CFL 0.075 to t = 150), every 5 time units: the v_theta error, the signed mean error in the
    three thirds of the gap, the torque error; from when successive 20-unit blocks differ by less than 5 %, and the
    mean from then on."""
    keys = ("velocity", "count", "exact_velocity", "radius", "inverse_radius")
    lines = ["| R₁/h | CFL | 窗口 | v_θ 误差 e × 10⁴ | 带符号的平均误差 %：内 | 中 | 外 | 力矩误差 % | "
             "到本窗口为止 20 个单位的 e × 10⁴ | 与再往前 20 个单位之比 − 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    block_lines = ["| R₁/h | CFL | 时间段 | v_θ 误差 e × 10⁴ | 与前一段之比 − 1 | 带符号的平均误差 %：内 | 中 | 外 | 力矩误差 % |",
                   "|---|---|---|---|---|---|---|---|---|"]
    summary_lines = ["| R₁/h | CFL | Δt | 跑到 | t = 35–40 的 e × 10⁴：本次；以前跑到 t = 40 的各次 | 从哪个时刻起每 20 个单位的变化 < 5 % | "
                     "那以后的平均：e × 10⁴（整段剖面；各段的范围） | 带符号的平均误差 %（内 / 中 / 外） | 力矩误差 % | "
                     "每 5 个单位滑动一次再比（更严）：其后超过 5 % 的 |", "|---|---|---|---|---|---|---|---|---|---|"]
    record, curves = {}, {}
    for ratio, cfl, name, earlier in LONG_RUNS:
        directory = ROUND7_COUETTE / name
        if not (directory / "windows.npz").exists():
            summary_lines.append(f"| {ratio} | {cfl} | | 没跑完 | | | | | | |")
            continue
        data = np.load(directory / "windows.npz")
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        length = float(data["length"])
        edges = data["edges"]
        total = int(round(summary["time"] / length))            # whole windows (the last one may hold one stray sample)
        windows = [{key: data[key][index] for key in keys} for index in range(min(total, data["samples"].size))]
        single = [window_measures(window, edges) for window in windows]

        def added(first: int, last: int) -> dict:
            return window_measures({key: sum(window[key] for window in windows[first:last]) for key in keys}, edges)
        # sliding: the 20 units up to each window against the 20 units before them
        sliding, changes = [None] * len(windows), [None] * len(windows)
        for index in range(LONG_BLOCK - 1, len(windows)):
            sliding[index] = added(index - LONG_BLOCK + 1, index + 1)["velocity"]
            if index >= 2 * LONG_BLOCK - 1:
                changes[index] = sliding[index] / sliding[index - LONG_BLOCK] - 1.0
        for index, measures in enumerate(single):
            lines.append(f"| {ratio} | {cfl} | {index * length:g}–{(index + 1) * length:g} | {1e4 * measures['velocity']:.3f} | "
                         + " | ".join(f"{100 * value:+.4f}" for value in measures["thirds"])
                         + f" | {100 * measures['torque']:+.4f} | "
                         + (f"{1e4 * sliding[index]:.3f}" if sliding[index] is not None else "—") + " | "
                         + (f"{100 * changes[index]:+.1f} %" if changes[index] is not None else "—") + " |")
        # the blocks 0-20, 20-40, ... (a shorter last one is listed and left out of the verdict)
        blocks = []
        for first in range(0, len(windows), LONG_BLOCK):
            last = min(first + LONG_BLOCK, len(windows))
            blocks.append({"start": first * length, "end": last * length, "whole": last - first == LONG_BLOCK,
                           **added(first, last)})
        whole_blocks = [block for block in blocks if block["whole"]]
        for index, block in enumerate(blocks):
            change = (block["velocity"] / blocks[index - 1]["velocity"] - 1.0) if index else None
            block["change"] = change
            block_lines.append(
                f"| {ratio} | {cfl} | {block['start']:g}–{block['end']:g}" + ("" if block["whole"] else "（不满 20）")
                + f" | {1e4 * block['velocity']:.2f} | " + ("—" if change is None else f"{100 * change:+.1f} %") + " | "
                + " | ".join(f"{100 * value:+.4f}" for value in block["thirds"]) + f" | {100 * block['torque']:+.4f} |")
        # the first block from which the change to the next one is below the tolerance, and the later exceptions
        first_steady = next((index for index in range(1, len(whole_blocks))
                             if abs(whole_blocks[index]["change"]) < LONG_TOLERANCE), None)
        entry = {"timestep": summary["timestep"], "time": summary["time"], "length": length, "windows": single,
                 "sliding": sliding, "changes": changes, "blocks": blocks,
                 "window_35_40": single[7]["velocity"] if len(single) > 7 else None,
                 "earlier_35_40": [e["velocity"] for e in couette_group(earlier)]}
        steady_text, after_cells, sliding_text = "没有", ["—", "—", "—"], "—"
        if first_steady is not None:
            start_block = whole_blocks[first_steady - 1]
            start_window = int(round(start_block["start"] / length))
            late = [block for block in whole_blocks[first_steady:] if abs(block["change"]) >= LONG_TOLERANCE]
            after = added(start_window, len(windows))
            values = [block["velocity"] for block in whole_blocks[first_steady - 1:]]
            entry.update({"steady_from": start_block["start"], "steady": after, "steady_block_range": [min(values), max(values)],
                          "late_exceptions": [(block["start"], block["end"], block["change"]) for block in late]})
            steady_text = f"t = {start_block['start']:g}" + (
                "" if not late else "；但其后 " + "、".join(f"{block['start']:g}–{block['end']:g} 对前一段 {100 * block['change']:+.1f} %"
                                                       for block in late))
            after_cells = [f"{1e4 * after['velocity']:.2f}；{1e4 * min(values):.2f}–{1e4 * max(values):.2f}",
                           " / ".join(f"{100 * value:+.4f}" for value in after["thirds"]), f"{100 * after['torque']:+.4f}"]
            over = [(index, changes[index]) for index in range(start_window + 2 * LONG_BLOCK - 1, len(windows))
                    if abs(changes[index]) >= LONG_TOLERANCE]
            sliding_text = ("没有" if not over else "、".join(
                f"到 t = {(index + 1) * length:g} 的 20 个单位 {100 * change:+.1f} %" for index, change in over))
        summary_lines.append(
            f"| {ratio} | {cfl} | {summary['timestep']:.4g} | t = {summary['time']:.1f} | "
            + (f"{1e4 * entry['window_35_40']:.2f}" if entry["window_35_40"] else "—") + "；"
            + "、".join(f"{1e4 * value:.2f}" for value in entry["earlier_35_40"])
            + f" | {steady_text} | " + " | ".join(after_cells) + f" | {sliding_text} |")
        record[f"{ratio}|{cfl}"] = entry
        curves[(ratio, cfl)] = entry
    write_table("long_run.md", summary_lines + [
        "", "默认设置（贴体 + 补洞 + `flush` + 松弛；`taylor_couette_2d_r10_fitted_flush_relax`、`taylor_couette_2d_r20_fitted_flush_relax_cfl0p075`），"
            "各 1 次，远端的 5090，冻结的 e8d797a（`taylor_couette.py --windows 5`：每 5 个时间单位把分箱的和存一次）。"
            "“每 20 个单位的变化” = 把 0–20、20–40、… 各段的分箱和加起来算 e，后一段与前一段之比减 1；“从哪个时刻起” = "
            "第一对变化 < 5 % 的相邻段里前一段的起点。最后一栏是把 20 个单位的段每 5 个单位滑动一次再比的结果。", ""]
        + block_lines + [""] + lines)
    save("long_run.json", record)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_font(plt)
    figure_, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
    rows = []
    for (ratio, cfl), entry in curves.items():
        colour = STEP_SIZE_COLOURS[ratio]
        ends = entry["length"] * (np.arange(len(entry["windows"])) + 1)
        middles = ends - 0.5 * entry["length"]
        label = f"R1/h = {ratio}，CFL {cfl}"
        axes[0].plot(middles[1:], [1e4 * m["velocity"] for m in entry["windows"]][1:], "o-", color=colour, markersize=3,
                     linewidth=1.0, label=label)
        if entry.get("steady_from") is not None:
            axes[0].axvline(entry["steady_from"], color=colour, linewidth=0.8, linestyle=":")
        for third, style, name in ((0, "-", "内"), (1, "--", "中"), (2, ":", "外")):
            axes[1].plot(middles[1:], [100 * m["thirds"][third] for m in entry["windows"]][1:], style, color=colour,
                         linewidth=1.0, label=f"{label}，{name}三分之一")
        axes[2].plot(middles[1:], [100 * m["torque"] for m in entry["windows"]][1:], "o-", color=colour, markersize=3,
                     linewidth=1.0, label=label)
        for end, measures in zip(ends, entry["windows"]):
            rows.append(f"{ratio},{cfl},{end:g},{measures['velocity']:.8e},"
                        + ",".join(f"{value:.8e}" for value in measures["thirds"]) + f",{measures['torque']:.8e}")
    axes[0].set_ylabel("v_θ 误差 e × 10⁴（每 5 个时间单位一个窗口）")
    axes[1].set_ylabel("带符号的平均误差 %")
    axes[2].set_ylabel("力矩误差 %")
    axes[0].set_ylim(0.0, 10.0)
    axes[1].set_ylim(-0.13, 0.02)
    axes[2].set_ylim(-0.08, 0.0)
    for axis in axes:
        axis.set_xlabel("t（第一个窗口 0–5 是起动，不画）")
        axis.grid(color="#e6e6e6", linewidth=0.5)
        axis.legend(fontsize=6, frameon=False)
    figure_.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "long_run.png", dpi=160)
    (FIGURES / "long_run.csv").write_text("ratio,cfl,window_end,velocity_error,signed_inner,signed_middle,signed_outer,"
                                          "torque_error\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {FIGURES / 'long_run.png'}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ 3.7 table
def stability_table(arguments) -> int:
    trials = [json.loads(line) for line in (BISECT / "trials.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (BISECT / "trials.jsonl").exists() else []
    results = [json.loads(line) for line in (BISECT / "bisect.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (BISECT / "bisect.jsonl").exists() else []
    # only the records with the trials' own cadence (TRIAL_CADENCE): the first R1/h = 20 bisection's are not used
    trials = [entry for entry in trials if "cadence" in entry]
    results = [entry for entry in results if "cadence" in entry]
    lines = ["| R₁/h | 距离下限 | 最大稳定 CFL | 最小不稳定 CFL | 试过的 CFL（稳 / 爆） |", "|---|---|---|---|---|"]
    for result in results:
        tried = sorted((entry["cfl"], entry["stable"]) for entry in trials
                       if entry["ratio"] == result["ratio"] and entry["floor"] == result["floor"]
                       and entry.get("viscosity_factor", 1.0) == 1.0)
        lines.append(f"| {result['ratio']} | {result['floor']:g}Δx | **{result['largest_stable']:.4f}** | "
                     f"{result['smallest_unstable']:.4f} | " + "、".join(f"{cfl:.4f} {'稳' if ok else '爆'}" for cfl, ok in tried) + " |")
    lines += ["", "| 试验 | CFL | 结果 | 到 t = 2 的最大速度 |", "|---|---|---|---|"]
    for entry in trials:
        if entry.get("viscosity_factor", 1.0) != 1.0:
            lines.append(f"| R₁/h = {entry['ratio']}，下限 {entry['floor']:g}Δx，粘度 × {entry['viscosity_factor']:g}（Re = "
                         f"{20 / entry['viscosity_factor']:g}） | {entry['cfl']:.3f} | {'稳' if entry['stable'] else '**爆**'} | "
                         + (f"{entry['speed_maximum']:.3f}" if "speed_maximum" in entry else entry.get("error", "")[:120]) + " |")
    write_table("stability.md", lines + [
        "", "贴体 + 补洞 + `flush` + 松弛，c0 = 20，Re 20；`numerics.wall_crossing.distance_floor_factor` 取 0.25（默认）或 0.5。"
            "每次跑到 t = 2（`taylor_couette.py`，每 0.05 采样）；“爆”= 运行报错（粒子丢失或速度非有限）或到 t = 2 前最大速度超过 "
            f"{UNSTABLE_SPEED:g} 倍内筒壁速。二分到上下界相差不超过 0.01。"])
    return 0


# ------------------------------------------------------------------------------------------------ 3.8 timing
TIMING = ROUND / "timing"
OLD_TIMING = {"n250": (204.8, 218.7), "n500": (426.8, 391.5), "n1000": (1338.1, 1211.6), "dual_n1000": (896.9, 838.2),
              "c3d": (8980.3, 8234.0), "dual_c3d": (6553.1, 6207.3)}       # wall_store_report 11.7.3: simple, crossing
TIMING_LABELS = {"n250": "2-D 250²", "n500": "2-D 500²", "n1000": "2-D 1000²", "dual_n1000": "2-D 1000²，双卡",
                 "c3d": "3-D 1M（101³）", "dual_c3d": "3-D 1M，双卡"}


def timing_table(arguments) -> int:
    lines = ["| 算例 | 卡数 | simple µs | crossing µs | adami µs | crossing ÷ adami | crossing ÷ simple | adami ÷ simple | "
             "11.7.3 的 simple / crossing µs |", "|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for key, label in TIMING_LABELS.items():
        path = TIMING / key / "summary.json"
        if not path.exists():
            lines.append(f"| {label} | | 没跑完 | | | | | | |")
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        values = {}
        for entry in ("simple", "crossing", "adami"):
            data = summary["labels"].get(entry)
            if key.startswith("dual") and (data is None or data.get("steady_fps") is None):
                # the chain bench's own end check (vmax <= 1.05 x the lid speed) failed while the run itself finished:
                # its steady rate from the logs
                rates = []
                for log in sorted((TIMING / key).glob(f"{entry}_r*.log")):
                    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                        if "STEADY" in line and "fps" in line:
                            rates.append(float(line.rsplit("=", 1)[1].split("fps")[0]))
                if rates:
                    values[entry] = (1e6 / float(np.median(rates)), 1e6 / max(rates), 1e6 / min(rates))
                    record.setdefault("from_logs", []).append(f"{key}|{entry}")
                continue
            if data is None:
                continue
            if "steady_fps" in data:
                fps = data["steady_fps"]
                values[entry] = (1e6 / fps["median"], 1e6 / fps["maximum"], 1e6 / fps["minimum"])
            else:
                step = data["kernels"]["step_total_us"]
                values[entry] = (step["median_us"], step["minimum_us"], step["maximum_us"])
        record[key] = values

        def cell(entry: str) -> str:
            if entry not in values:
                return "—"
            median, low, high = values[entry]
            return f"{median:,.1f}（{low:,.1f}–{high:,.1f}）"

        def ratio(first: str, second: str) -> str:
            return f"{values[first][0] / values[second][0]:.3f}" if first in values and second in values else "—"

        old = OLD_TIMING[key]
        lines.append(f"| {label} | {'2' if key.startswith('dual') else '1'} | {cell('simple')} | {cell('crossing')} | "
                     f"{cell('adami')} | **{ratio('crossing', 'adami')}** | {ratio('crossing', 'simple')} | "
                     f"{ratio('adami', 'simple')} | {old[0]:,.1f} / {old[1]:,.1f} |")
    ab_path = TIMING / "ab_dual_n1000" / "summary.json"
    if ab_path.exists():
        ab = json.loads(ab_path.read_text(encoding="utf-8"))["labels"]
        lines += ["", "**双卡 crossing 比 11.7.3 慢：对照**（2-D 1000²，双卡，同法交错 3 轮）：", "",
                  "| 条目 | 提交 | 稳态步速（中位数，最小–最大） | 每步 µs |", "|---|---|---|---|"]
        for label, commit in (("crossing_0cad29a", "0cad29a（壁面存储第八至十轮之后，第一期之前）"),
                              ("crossing_final", "20e9103（本轮最终代码）"), ("simple_final", "20e9103，simple")):
            fps = ab[label]["steady_fps"]
            lines.append(f"| {label} | {commit} | {fps['median']:.1f}（{fps['minimum']:.1f}–{fps['maximum']:.1f}） | "
                         f"{1e6 / fps['median']:,.1f} |")
        record["ab"] = ab
    write_table("timing.md", lines + [
        "", "最终代码（20e9103，冻结的工作树）。方法同 `claude/wall_store_report.md` 11.7.3 / 10.8：单卡用 `kernel_timing.py`（无显示器的 "
            "5090，步级时间戳，2-D 4000 步丢前 2000，3-D 2000 步丢前 1000），双卡用 `dual_timing.py`（两张 5090，2-D 12000 步丢前 "
            "3000，3-D 5000 步丢前 1500，时间 = 1 / 稳态步速）；三种壁面交错跑 3 轮，取中位数，括号里是 3 轮的最小–最大。计时期间本机"
            "两张卡不跑别的。算例：`lid_driven_cavity_2d_n{250,500,1000}_xi0p001_eps0p0025{,_crossing,_adami}`、`cavity3d_1m{,_crossing,_adami}`。"])
    save("timing.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.9 PST strength
PST_RUNS = {"0.1": "pst0p1", "0.05": "pst0p05", "0.02": "pst0p02", "0.01": "pst0p01"}


def kernel_sum_spread(run: pathlib.Path) -> dict | None:
    """The kernel sum sum_j V_j W_ij (fluid and walls, the particle itself included) of the fluid particles: the
    solver's own value (density_gradient_kernel_sum.w) in the run's newest checkpoint (a checkpoint holds the fluid
    only); its mean and standard deviation over all fluid particles and over those h or more from the box. (A first
    version summed it in numpy from the last snapshot's positions and volumes; that gave a uniform 1.129 against the
    solver's 1.000 - the snapshot's volumes or the normalization differ - so the solver's own value is used.)"""
    checkpoints = sorted((run / "checkpoints").glob("c*.npz"))
    if not checkpoints:
        return None
    with np.load(checkpoints[-1]) as archive:
        sums = archive["density_gradient_kernel_sum"][:, 3].astype(np.float64)
        positions = archive["position_voxel_id"][:, :2].astype(np.float64)
        fluid = archive["material"] == 0
    sums, positions = sums[fluid], positions[fluid]
    interior = (np.abs(positions) <= 0.502 - SUPPORT_2D).all(axis=1)
    return {"snapshot": checkpoints[-1].name, "mean": float(sums.mean()), "std": float(sums.std()),
            "interior_mean": float(sums[interior].mean()), "interior_std": float(sums[interior].std())}


def run_status(run: pathlib.Path) -> tuple:
    """(status, last time): result.json's status when the runner finished; otherwise 'failed' when its log has an
    invariant violation or a lost particle, else 'stopped' (stopped by hand), with the heartbeat's time."""
    result = run / "result.json"
    if result.exists():
        status = json.loads(result.read_text(encoding="utf-8"))
        return status.get("status"), status.get("time")
    heartbeat = json.loads((run / "heartbeat.json").read_text(encoding="utf-8")) if (run / "heartbeat.json").exists() else {}
    log = (run / "run.log").read_text(encoding="utf-8", errors="replace") if (run / "run.log").exists() else ""
    failed = any(word in log for word in ("InvariantViolation", "alive", "overflow_inside"))
    if failed:
        import re
        match = re.search(r"at step (\d+)", log)
        if match and heartbeat.get("step") and heartbeat.get("time"):
            # the step of the failure, in time units (the heartbeat's step / time gives the time step)
            return "failed", int(match.group(1)) * float(heartbeat["time"]) / float(heartbeat["step"])
    return ("failed" if failed else "stopped"), heartbeat.get("time")


def analyse_cut(root: pathlib.Path, name: str, stop: float) -> dict | None:
    """general_geometry_round5.analyse without its 'finished' check (the PST runs were stopped at the time limit): the
    run cut at `stop`, the last 20 time units averaged, the four Marchi quantities."""
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    cached = CACHE / f"{name}_cut{stop:g}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    run = load_run(name, root=root)
    if run is None or float(run["times"].max()) < stop - 0.3:
        return None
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
    entry = {"name": name, "values": values, "deviation": deviation, "window": analysis["window"],
             "samples": analysis["samples_in_window"], "snapshots": stream.get("snapshots"), "cut_at": stop}
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(entry, default=float), encoding="utf-8")
    return entry


def pst_table(arguments) -> int:
    from experiment.wall_crossing import general_geometry_round6 as round6
    round4 = round6._round4()
    quantities, symbols = round4.QUANTITIES, round4.SYMBOLS
    stop = arguments.cut
    lines = ["| α_pst | 状态（到 t） | 稳定 | 窗口 | " + " | ".join(f"{symbols[key]}（pp）" for key in quantities)
             + " | 核函数和：均值 ± 标准差（全部流体，最后一个检查点） | 内部（离墙 ≥ h） |",
             "|---|---|---|---|" + "---|" * len(quantities) + "---|---|"]
    record = {}
    root = REMOTE / "cavity"
    status_label = {"complete": "跑完", "stopped": "到时限停下", "failed": "**失败**"}
    for value, name in PST_RUNS.items():
        if not (root / name).exists():
            lines.append(f"| {value} | 没拉回 | | | " + " | ".join("" for _ in quantities) + " | | |")
            continue
        status, last = run_status(root / name)
        entry = analyse_cut(root, name, stop) if status != "failed" else None
        spread = kernel_sum_spread(root / name)
        record[value] = {"analysis": entry, "kernel_sum": spread, "status": status, "last_time": last}
        deviation = entry["deviation"] if entry else {}
        window = f"{entry['window'][0]:.1f}–{entry['window'][1]:.1f}" if entry and entry.get("window") else "—"
        lines.append(f"| {value} | {status_label.get(status, status)}（{float(last or 0):.2f}） | "
                     f"{'否' if status == 'failed' else '是'} | {window} | "
                     + " | ".join(f"{float(deviation[key]):+.3f}" if deviation.get(key) is not None else "—" for key in quantities)
                     + (f" | {spread['mean']:.4f} ± {spread['std']:.4f} | {spread['interior_mean']:.4f} ± {spread['interior_std']:.4f} |"
                        if spread else " | — | — |"))
    write_table("pst.md", lines + [
        "", "轴对齐的 2-D 方腔，250²，Re 1000，旧写法的盒子（`lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing` 与它的 "
            f"`_pst0p05`、`_pst0p02`、`_pst0p01`），远端各跑 1 次（0.1 也在本轮同时重跑），1.5 小时时限到时停下；"
            f"四个指标对 Marchi 等 2021 的偏差，运行截到 t = {stop:g}，取最后 20 个时间单位的平均；"
            "核函数和 = Σ_j V_j W_ij（流体加壁面，含自身），取最后一个检查点里求解器自己算的值（检查点约每 10 个时间单位一个，停下前最后一个在 t ≈ 90.7）。ψ_min 只用窗口里的快照：运行器在 t_end − 20 = 80 之后才存快照，所以是 t = 80–96 的快照。"])
    save("pst.json", record)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("couette-window", "couette-cfl", "hydrostatic", "free-surface", "stability", "timing",
                 "step-size", "long-run"):
        commands.add_parser(name)
    commands.add_parser("pst").add_argument("--cut", type=float, default=100.0,
                                            help="cut every run at this time; the last 20 time units are averaged")
    for name in ("bisect", "trial"):
        sub = commands.add_parser(name)
        sub.add_argument("--ratio", type=int, required=True)
        sub.add_argument("--floor", type=float, required=True)
        sub.add_argument("--device", type=int, required=True)
        sub.add_argument("--uuid", required=True)
        sub.add_argument("--worktree", required=True)
        if name == "bisect":
            sub.add_argument("--low", type=float, required=True, help="a CFL expected stable")
            sub.add_argument("--high", type=float, required=True, help="a CFL expected unstable")
        else:
            sub.add_argument("--cfl", type=float, required=True)
            sub.add_argument("--viscosity-factor", type=float, default=1.0)
    arguments = parser.parse_args()
    return {"bisect": bisect, "trial": trial, "couette-window": couette_window, "couette-cfl": couette_cfl,
            "hydrostatic": hydrostatic_table, "free-surface": free_surface, "stability": stability_table,
            "timing": timing_table, "pst": pst_table, "step-size": step_size,
            "long-run": long_run}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
