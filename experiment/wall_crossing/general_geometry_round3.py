"""
general_geometry_round3.py - the analyses of round 3 of claude/general_geometry_report.md (第三轮, numerics.shift_correction).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_round3 all

cavity      4.2: the walls-only turned cavity and the axis-aligned one (the box as half-spaces, the general path) with A
            (and B, and the diagnostic: no correction, pst_main 0.05) at 250^2 (local) and 500^2 (remote), against round
            2's runs without the correction (the same analysis: general_geometry_round2.analyse_one, window 80-100,
            Marchi et al. 2021) -> tables cavity_groups.md, cavity_walls_minus_axis.md, cavity_axis.md, figure
            cavity_extrema.png + csv
volume      4.2.4: the stable value of the volume constraint's integral term I (volume_constraint.jsonl "integral",
            mean over t in [80, 100]) per run and group -> table volume_integral.md
correction  4.2.3: the rms of the correction |(grad v) . dr| and |(grad rho) . dr| near the walls (closer than h to a
            wall) and inside, from the checkpoints of one walls-only A run in the window (the pending correction is part
            of the restart state) -> table correction_magnitude.md
couette     4.3: Taylor-Couette R1/h = 10, 20 x c0 = 20, 40 with A against the runs without it -> table couette.md,
            figure couette_profiles.png + csv
Writes claude/general_geometry/round3/(tables/)*.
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

from experiment.wall_crossing import general_geometry_round2 as round2                              # noqa: E402

ROUND1 = round2.ROUND1
LOCAL2, REMOTE2 = round2.LOCAL, round2.REMOTE
LOCAL3 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "cavity" / "cavity"
REMOTE3 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "remote" / "cavity"
CACHE2 = round2.CACHE
CACHE3 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round3"
TABLES = FIGURES / "tables"
QUANTITIES, SYMBOLS = round2.QUANTITIES, round2.SYMBOLS
# group -> (resolution, label, [(root, run), ...])
GROUPS = {
    "axis_off_250": (250, "轴对齐（盒子原路径，第一轮），不修正", [(ROUND1, f"box_r{index}") for index in (1, 2, 3)]),
    "axis_general_off_250": (250, "轴对齐（半空间，一般路径，第二轮），不修正",
                             [(LOCAL2, f"half_spaces_final_r{index}") for index in (1, 2, 3)]),
    "walls_off_250": (250, "只转墙（第二轮），不修正", [(LOCAL2, f"rot30_walls_g2_r{index}") for index in range(1, 6)]),
    "axis_a_250": (250, "轴对齐（半空间），A", [(LOCAL3, f"box_a_r{index}") for index in (1, 2, 3)]),
    "walls_a_250": (250, "只转墙，A", [(LOCAL3, f"walls_a_r{index}") for index in (1, 2, 3)]),
    "walls_b_250": (250, "只转墙，B", [(LOCAL3, "walls_b_r1")]),
    "axis_pst_half_250": (250, "轴对齐（半空间），不修正、PST 减半（诊断）", [(LOCAL3, "box_pst_half_r1")]),
    "walls_pst_half_250": (250, "只转墙，不修正、PST 减半（诊断）", [(LOCAL3, "walls_pst_half_r1")]),
    "axis_off_500": (500, "轴对齐（盒子原路径，第二轮远端），不修正", [(REMOTE2, "n500_box_r1")]),
    "axis_general_off_500": (500, "轴对齐（半空间，第二轮），不修正", [(LOCAL2, "n500_half_spaces_r1")]),
    "walls_off_500": (500, "只转墙（第二轮），不修正", [(REMOTE2, f"n500_rot30_walls_r{index}") for index in (1, 2)]),
    "axis_a_500": (500, "轴对齐（半空间），A", [(REMOTE3, "n500_box_a_r1")]),
    "walls_a_500": (500, "只转墙，A", [(REMOTE3, "n500_walls_a_r1")]),
}


def analyse(root: pathlib.Path, name: str):
    """round2.analyse_one with the cache of the run's round (round 3's runs in logs/general_geometry/round3)."""
    round2.CACHE = CACHE3 if "round3" in str(root) else CACHE2
    try:
        return round2.analyse_one(root, name)
    finally:
        round2.CACHE = CACHE2


def group_statistics(group: str):
    resolution, label, members = GROUPS[group]
    runs = [entry for entry in (analyse(root, name) for root, name in members) if entry is not None]
    if not runs:
        return None
    out = {"resolution": resolution, "label": label, "runs": [entry["name"] for entry in runs]}
    for key in QUANTITIES + ("l2_u", "l2_v"):
        values = np.array([entry["deviation"][key] if key in QUANTITIES else entry[key] for entry in runs], dtype=float)
        out[key] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                    "range": float(values.max() - values.min()), "values": values.tolist()}
    excess = np.array([entry["deviation"]["psi_min"] - np.mean([entry["deviation"][key] for key in QUANTITIES[1:]])
                       for entry in runs])
    out["psi_excess"] = {"mean": float(excess.mean()), "range": float(excess.max() - excess.min()),
                         "values": excess.tolist()}
    return out


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def difference(first: dict, second: dict, key: str) -> tuple:
    return first[key]["mean"] - second[key]["mean"], max(first[key]["range"], second[key]["range"])


def cavity(arguments) -> int:
    groups = {group: group_statistics(group) for group in GROUPS}
    present = {key: value for key, value in groups.items() if value}
    lines = ["| 分辨率 | 组 | 次数 | " + " | ".join(f"{SYMBOLS[key]}（%）" for key in QUANTITIES)
             + " | ψ_min 多偏的一截（pp） | u(y) L2 | v(x) L2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for group, entry in present.items():
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {len(entry['runs'])} | "
                     + " | ".join(round2.deviation_cells(entry))
                     + f" | {entry['psi_excess']['mean']:+.3f} | {entry['l2_u']['mean']:.5f} | {entry['l2_v']['mean']:.5f} |")
    lines += ["", "对 Marchi 等 2021 的偏差（%，组平均；括号里是组内极差）。ψ_min 多偏的一截 = ψ_min 的偏差 − 三个速度极值偏差的平均。"]
    write_table("cavity_groups.md", lines)

    # walls-only minus axis-aligned: without the correction (round 2: against the box path, as its report), with A,
    # the diagnostic; B against A
    lines = ["| 只转墙 − 轴对齐（pp，散布） | 分辨率 | " + " | ".join(SYMBOLS[key] for key in QUANTITIES) + " |",
             "|---|---|---|---|---|---|"]
    deltas = {}
    for label, first, second in (("不修正（第二轮：只转墙 − 盒子原路径）", "walls_off", "axis_off"),
                                 ("不修正（第二轮：只转墙 − 半空间）", "walls_off", "axis_general_off"),
                                 ("A", "walls_a", "axis_a"),
                                 ("不修正、PST 减半（诊断）", "walls_pst_half", "axis_pst_half")):
        for resolution in (250, 500):
            one, two = present.get(f"{first}_{resolution}"), present.get(f"{second}_{resolution}")
            if not one or not two:
                continue
            cells = []
            for key in QUANTITIES:
                delta, scatter = difference(one, two, key)
                deltas.setdefault(label, {}).setdefault(key, {})[resolution] = delta
                cells.append(f"{delta:+.3f}（{scatter:.3f}）")
            lines.append(f"| {label} | {resolution}² | " + " | ".join(cells) + " |")
    for label, by_key in deltas.items():
        if all(len(value) == 2 for value in by_key.values()):
            lines.append(f"| {label} | 250² / 500² | " + " | ".join(
                f"{by_key[key][250] / by_key[key][500]:.2f}" if abs(by_key[key][500]) > 1e-12 else "—"
                for key in QUANTITIES) + " |")
    if present.get("walls_b_250") and present.get("walls_a_250"):
        lines.append("| B − A（只转墙） | 250² | " + " | ".join(
            "{:+.3f}（{:.3f}）".format(*difference(present["walls_b_250"], present["walls_a_250"], key))
            for key in QUANTITIES) + " |")
    write_table("cavity_walls_minus_axis.md", lines)

    # the axis-aligned cavity with and without the correction (the same general path)
    lines = ["| 轴对齐（半空间，一般路径） | 分辨率 | " + " | ".join(SYMBOLS[key] for key in QUANTITIES)
             + " | ψ_min 多偏的一截 |", "|---|---|---|---|---|---|---|"]
    for resolution in (250, 500):
        off, a = present.get(f"axis_general_off_{resolution}"), present.get(f"axis_a_{resolution}")
        if not off or not a:
            continue
        for label, entry in (("不修正", off), ("A", a)):
            lines.append(f"| {label} | {resolution}² | " + " | ".join(f"{entry[key]['mean']:+.3f}" for key in QUANTITIES)
                         + f" | {entry['psi_excess']['mean']:+.3f} |")
        lines.append(f"| A − 不修正 | {resolution}² | " + " | ".join(
            "{:+.3f}（{:.3f}）".format(*difference(a, off, key)) for key in QUANTITIES)
            + f" | {a['psi_excess']['mean'] - off['psi_excess']['mean']:+.3f} |")
    write_table("cavity_axis.md", lines)

    # figure: deviation against resolution
    plt = round2.style()
    figure, axes = plt.subplots(1, 4, figsize=(8.6, 2.9), constrained_layout=True)
    series = (("axis_general_off", "axis-aligned, no correction", "#1f3b73", "-"),
              ("walls_off", "walls turned, no correction", "#8e5ea2", "-"),
              ("axis_a", "axis-aligned, A", "#2a9d8f", "--"),
              ("walls_a", "walls turned, A", "#e76f51", "--"))
    with open(FIGURES / "cavity_extrema.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "resolution", "runs", *[f"{key}_deviation_percent_mean" for key in QUANTITIES],
                         *[f"{key}_deviation_percent_range" for key in QUANTITIES]])
        for group, entry in present.items():
            writer.writerow([group, entry["resolution"], len(entry["runs"]),
                             *[f"{entry[key]['mean']:.5f}" for key in QUANTITIES],
                             *[f"{entry[key]['range']:.5f}" for key in QUANTITIES]])
    for axis, key in zip(axes, QUANTITIES):
        for prefix, label, colour, style in series:
            points = [(resolution, present[f"{prefix}_{resolution}"][key]) for resolution in (250, 500)
                      if f"{prefix}_{resolution}" in present]
            if not points:
                continue
            x = [1.0 / resolution for resolution, _ in points]
            axis.plot(x, [value["mean"] for _, value in points], style, marker="o", color=colour, markersize=3.5,
                      linewidth=1.0, label=label)
            for (_, value), position in zip(points, x):
                if len(value["values"]) > 1:
                    axis.plot([position, position], [value["min"], value["max"]], color=colour, linewidth=0.6)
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
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "cavity_extrema.png", dpi=200)
    CACHE3.mkdir(parents=True, exist_ok=True)
    (CACHE3 / "cavity_groups.json").write_text(json.dumps(present, indent=1, default=float), encoding="utf-8")
    return 0


def volume(arguments) -> int:
    lines = ["| 组 | 分辨率 | 次数 | I 的稳定值（t = 80–100 平均） | 各次 |", "|---|---|---|---|---|"]
    for group, (resolution, label, members) in GROUPS.items():
        values = []
        for root, name in members:
            path = root / name / "volume_constraint.jsonl"
            if not path.exists():
                continue
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            window = [record["integral"] for record in records if 80.0 <= record["time"] <= 100.0 and "integral" in record]
            if window:
                values.append(float(np.mean(window)))
        if values:
            lines.append(f"| {label} | {resolution}² | {len(values)} | {np.mean(values):+.3e} | "
                         + ", ".join(f"{value:+.2e}" for value in values) + " |")
    lines += ["", "I = 体积约束的积分项（每单位时间的相对密度变化率，`volume_constraint.jsonl` 的 integral）。"]
    write_table("volume_integral.md", lines)
    return 0


def correction(arguments) -> int:
    """The pending correction of the checkpoints of one walls-only A run (and B, axis A) in the window."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.wall_geometry_v7 import primitive_signed_distance
    lines = ["| 运行 | t | 近壁粒子 | 近壁 \\|g_v\\| 均方根 | 内部 \\|g_v\\| 均方根 | 近壁 / 内部 | 近壁 \\|g_ρ\\| 均方根 | 内部 \\|g_ρ\\| 均方根 |"
             " 近壁 \\|δr\\|/Δx 均方根 | 内部 \\|δr\\|/Δx 均方根 |", "|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for run, case_path in (("walls_a_r1", "cases/general_geometry/cavity_2d_n250_rot30_walls_shift_directional/case.yaml"),
                           ("walls_b_r1", "cases/general_geometry/cavity_2d_n250_rot30_walls_shift_gradient/case.yaml"),
                           ("box_a_r1", "cases/general_geometry/cavity_2d_n250_box_half_spaces_shift_directional/case.yaml")):
        directory = LOCAL3 / run / "checkpoints"
        if not directory.exists():
            continue
        case = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
        primitives = case.numerics.wall_crossing.geometry.primitives
        support = float(case.physics.smoothing_length)
        spacing = 2.0 * float(case.materials[0].radius)
        dt = float(case.physics.timestep)
        for path in sorted(directory.glob("c*.npz")):
            with np.load(path) as archive:
                if "shift_correction" not in archive.files:
                    continue
                positions = archive["position_voxel_id"][:, :3].astype(np.float64)
                pending = archive["shift_correction"].astype(np.float64)
                shift = archive["shift"][:, :3].astype(np.float64)
                step = int(path.stem[1:])
            time = step * dt
            if time < 79.9:
                continue
            distance = np.min(np.stack([primitive_signed_distance(primitive, positions) for primitive in primitives],
                                       axis=1), axis=1)
            near = distance < support
            velocity = np.linalg.norm(pending[:, :3], axis=1)
            density = np.abs(pending[:, 3])
            moved = np.linalg.norm(shift, axis=1) / spacing

            def rms(values, mask):
                return float(np.sqrt(np.mean(values[mask] ** 2)))
            entry = {"t": time, "near": int(near.sum()), "velocity_near": rms(velocity, near),
                     "velocity_inside": rms(velocity, ~near), "density_near": rms(density, near),
                     "density_inside": rms(density, ~near), "shift_near": rms(moved, near),
                     "shift_inside": rms(moved, ~near), "timestep": dt}
            summary.setdefault(run, []).append(entry)
            lines.append(f"| {run} | {time:.1f} | {entry['near']:,} | {entry['velocity_near']:.2e} | "
                         f"{entry['velocity_inside']:.2e} | {entry['velocity_near'] / entry['velocity_inside']:.1f} | "
                         f"{entry['density_near']:.2e} | {entry['density_inside']:.2e} | {entry['shift_near']:.2e} | "
                         f"{entry['shift_inside']:.2e} |")
    lines += ["", "g_v、g_ρ 是一步的修正量（速度单位、密度单位 kg/m³）；近壁 = 离最近的墙不到 h。"]
    write_table("correction_magnitude.md", lines)
    CACHE3.mkdir(parents=True, exist_ok=True)
    (CACHE3 / "correction_magnitude.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    wall_normal(arguments)
    return 0


BIN_EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)


def wall_normal(arguments) -> int:
    """The steady wall-normal part of the shift and of the particle velocity near a wall (one wall within h, corners
    out), by distance to that wall, from the window's checkpoints: mean(dr . n) / dx per step and mean(v . n), n into the
    fluid, without the correction (round 2) and with A / B (round 3)."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.wall_geometry_v7 import primitive_signed_distance, surface_normal
    runs = (("只转墙，不修正", LOCAL2 / "rot30_walls_g2_r1", "cases/general_geometry/cavity_2d_n250_rot30_walls/case.yaml"),
            ("只转墙，A", LOCAL3 / "walls_a_r1", "cases/general_geometry/cavity_2d_n250_rot30_walls_shift_directional/case.yaml"),
            ("只转墙，B", LOCAL3 / "walls_b_r1", "cases/general_geometry/cavity_2d_n250_rot30_walls_shift_gradient/case.yaml"),
            ("轴对齐，不修正", LOCAL2 / "half_spaces_final_r1", "cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml"),
            ("轴对齐，A", LOCAL3 / "box_a_r1", "cases/general_geometry/cavity_2d_n250_box_half_spaces_shift_directional/case.yaml"))
    labels = [f"{BIN_EDGES[index]:g}–{BIN_EDGES[index + 1]:g}" for index in range(len(BIN_EDGES) - 1)]
    lines = ["| 运行 | 量 | " + " | ".join(f"d/Δx {label}" for label in labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    summary = {}
    for label, directory, case_path in runs:
        checkpoints = sorted((directory / "checkpoints").glob("c*.npz")) if (directory / "checkpoints").exists() else []
        if not checkpoints:
            continue
        case = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
        primitives = case.numerics.wall_crossing.geometry.primitives
        support = float(case.physics.smoothing_length)
        spacing = 2.0 * float(case.materials[0].radius)
        dt = float(case.physics.timestep)
        sums = {key: np.zeros(len(labels)) for key in ("shift", "velocity", "count")}
        for path in checkpoints:
            with np.load(path) as archive:
                if int(path.stem[1:]) * dt < 79.9:
                    continue
                positions = archive["position_voxel_id"][:, :3].astype(np.float64)
                velocities = archive["velocity_mass"][:, :3].astype(np.float64)
                shift = archive["shift"][:, :3].astype(np.float64)
            distances = np.stack([primitive_signed_distance(primitive, positions) for primitive in primitives], axis=1)
            near = distances < support
            single = near.sum(axis=1) == 1
            nearest = np.argmin(distances, axis=1)
            for index, primitive in enumerate(primitives):
                rows = single & (nearest == index)
                if not rows.any():
                    continue
                normal = surface_normal(primitive, positions[rows])
                distance = distances[rows, index] / spacing
                bins = np.digitize(distance, BIN_EDGES) - 1
                valid = (bins >= 0) & (bins < len(labels))
                shift_normal = np.sum(shift[rows] * normal, axis=1) / spacing
                velocity_normal = np.sum(velocities[rows] * normal, axis=1)
                sums["shift"] += np.bincount(bins[valid], weights=shift_normal[valid], minlength=len(labels))
                sums["velocity"] += np.bincount(bins[valid], weights=velocity_normal[valid], minlength=len(labels))
                sums["count"] += np.bincount(bins[valid], minlength=len(labels))
        count = np.maximum(sums["count"], 1)
        shift_mean, velocity_mean = sums["shift"] / count, sums["velocity"] / count
        summary[label] = {"bins": labels, "shift_normal_per_step_over_dx": shift_mean.tolist(),
                          "velocity_normal": velocity_mean.tolist(), "count": sums["count"].tolist(),
                          "shift_normal_velocity": (shift_mean * spacing / dt).tolist()}
        lines.append(f"| {label} | 位移·n / Δx（每步） | " + " | ".join(f"{value:+.1e}" for value in shift_mean) + " |")
        lines.append(f"| {label} | 位移速度·n = 位移·n / Δt | "
                     + " | ".join(f"{value * spacing / dt:+.1e}" for value in shift_mean) + " |")
        lines.append(f"| {label} | 粒子速度·n | " + " | ".join(f"{value:+.1e}" for value in velocity_mean) + " |")
    lines += ["", "n 指向流体；只取离一面墙不到 h、离其他墙都超过 h 的粒子（角落不算）；窗口里的检查点（t ≈ 80.6、90.7）合在一起。"]
    write_table("wall_normal_drift.md", lines)
    (CACHE3 / "wall_normal_drift.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


TC2 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "taylor_couette" / "results"
TC1 = REPOSITORY_ROOT / "logs" / "general_geometry" / "taylor_couette"
TC3 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "taylor_couette" / "results"
# label -> (directories, R1/h, c0, correction, source)
COUETTE_RUNS = {
    "r10_off": ([TC2 / "r10", TC2 / "r10_rep2", TC2 / "r10_rep3"], 10, 20, "不修正", "第二轮，3 次"),
    "r10_c40_off": ([TC2 / "r10_c40"], 10, 40, "不修正", "第二轮"),
    "r20_off_round1": ([TC1 / "r20"], 20, 20, "不修正", "第一轮的代码"),
    "r20_c40_off_round1": ([TC1 / "r20_c40"], 20, 40, "不修正", "第一轮的代码"),
    "r20_off": ([TC3 / "r20_off"], 20, 20, "不修正", "本轮重跑（d7eab62）"),
    "r20_c40_off": ([TC3 / "r20_c40_off"], 20, 40, "不修正", "本轮重跑（d7eab62）"),
    "r10_a": ([TC3 / "r10_a"], 10, 20, "A", "本轮"),
    "r10_c40_a": ([TC3 / "r10_c40_a"], 10, 40, "A", "本轮"),
    "r20_a": ([TC3 / "r20_a"], 20, 20, "A", "本轮"),
    "r20_c40_a": ([TC3 / "r20_c40_a"], 20, 40, "A", "本轮"),
}


def couette(arguments) -> int:
    loaded = {}
    lines = ["| R1/h | c0 | 修正 | 来源 | v_θ 相对 L2 | 压力相对 L2 | 力矩 | 平均径向速度 |", "|---|---|---|---|---|---|---|---|"]
    for label, (directories, ratio, c0, mode, source) in COUETTE_RUNS.items():
        found = [directory for directory in directories if (directory / "summary.json").exists()]
        if not found:
            print(f"[round3] {label}: no result")
            continue
        summaries = [json.loads((directory / "summary.json").read_text(encoding="utf-8")) for directory in found]
        profiles = [dict(np.load(directory / "profile.npz")) for directory in found]
        velocity = [summary["velocity_l2_relative_particles"] for summary in summaries]
        pressure = [summary["pressure_l2_relative_particles"] for summary in summaries]
        torque = [summary["torque_relative_error_particles"] for summary in summaries]
        radial = []
        for profile in profiles:
            count = profile["count"].astype(float)
            radial.append(float((profile["radial"] * count).sum() / count.sum()) if "radial" in profile else float("nan"))
        loaded[label] = {"ratio": ratio, "c0": c0, "mode": mode, "velocity": float(np.mean(velocity)),
                         "pressure": float(np.mean(pressure)), "torque": float(np.mean(torque)),
                         "velocity_runs": velocity, "profile": profiles[0]}
        lines.append(f"| {ratio} | {c0} | {mode} | {source} | {np.mean(velocity):.3e}"
                     + (f"（{', '.join(f'{value:.2e}' for value in velocity)}）" if len(velocity) > 1 else "")
                     + f" | {np.mean(pressure):.3e} | {100 * np.mean(torque):+.3f} % | {np.nanmean(radial):+.1e} |")
    lines.append("")
    lines.append("| 比 | 不修正 | A |")
    lines.append("|---|---|---|")

    def ratio_cell(first: str, second: str) -> str:
        if first in loaded and second in loaded:
            return f"{loaded[first]['velocity'] / loaded[second]['velocity']:.2f}"
        return "—"
    lines.append(f"| R1/h = 10：c0 40 / 20 | {ratio_cell('r10_c40_off', 'r10_off')} | {ratio_cell('r10_c40_a', 'r10_a')} |")
    lines.append(f"| R1/h = 20：c0 40 / 20 | {ratio_cell('r20_c40_off', 'r20_off')} | {ratio_cell('r20_c40_a', 'r20_a')} |")
    lines.append(f"| c0 = 20：R1/h 20 / 10 | {ratio_cell('r20_off', 'r10_off')} | {ratio_cell('r20_a', 'r10_a')} |")
    lines.append(f"| c0 = 40：R1/h 20 / 10 | {ratio_cell('r20_c40_off', 'r10_c40_off')} | {ratio_cell('r20_c40_a', 'r10_c40_a')} |")
    write_table("couette.md", lines)
    plt = round2.style()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, constrained_layout=True)
    colours = {("不修正", 20): "#1f3b73", ("不修正", 40): "#8e5ea2", ("A", 20): "#2a9d8f", ("A", 40): "#e76f51"}
    with open(FIGURES / "couette_profiles.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "mean_radius", "velocity_error_against_particles", "count"])
        for axis, ratio in zip(axes, (10, 20)):
            for label, entry in loaded.items():
                if entry["ratio"] != ratio or label.endswith("round1"):
                    continue
                profile = entry["profile"]
                error = profile["velocity"] - profile["exact_velocity_particles"]
                keep = profile["count"] > 0
                for radius, value, number in zip(profile["mean_radius"][keep], error[keep], profile["count"][keep]):
                    writer.writerow([label, f"{radius:.6f}", f"{value:.6e}", int(number)])
                axis.plot(profile["mean_radius"][keep], error[keep], color=colours[(entry["mode"], entry["c0"])],
                          linestyle="-" if entry["mode"] == "A" else ":", linewidth=1.0,
                          label=f"{'A' if entry['mode'] == 'A' else 'no correction'}, c0 = {entry['c0']}")
            axis.axhline(0.0, color="0.7", linewidth=0.5)
            axis.set_title(f"R1/h = {ratio}")
            axis.set_xlabel("r")
            axis.legend(fontsize=6)
            axis.grid(axis="y", color="0.92", linewidth=0.5)
        axes[0].set_ylabel(r"$\langle v_\theta\rangle - \langle v_\theta^{exact}(r_p)\rangle$")
    figure.savefig(FIGURES / "couette_profiles.png", dpi=200)
    return 0


def rigid(arguments) -> int:
    """The dynamic linear-field check: Taylor-Couette R1/h = 10 with both cylinders at Omega = 2 (the steady solution is
    the rigid rotation v_theta = Omega r): the bins' <v_theta> against Omega <r>, without the correction and with A."""
    omega = 2.0
    lines = ["| 运行 | v_θ 对刚体转动的相对 L2 | 最大偏差 | 平均径向速度 | I（体积约束，末值） |", "|---|---|---|---|---|"]
    summary = {}
    for label, name in (("不修正", "r10_rigid_off"), ("A", "r10_rigid_a")):
        directory = TC3 / name
        if not (directory / "profile.npz").exists():
            continue
        profile = dict(np.load(directory / "profile.npz"))
        keep = profile["count"] > 0
        count = profile["count"][keep].astype(float)
        exact = omega * profile["mean_radius"][keep]
        error = profile["velocity"][keep] - exact
        l2 = float(np.sqrt(np.sum(count * error ** 2) / np.sum(count * exact ** 2)))
        radial = float((profile["radial"][keep] * count).sum() / count.sum())
        records = [json.loads(line) for line in (directory / "volume_constraint.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()] if (directory / "volume_constraint.jsonl").exists() else []
        integral = records[-1].get("integral", float("nan")) if records else float("nan")
        summary[label] = {"l2": l2, "max": float(np.abs(error).max()), "radial": radial, "integral": integral}
        lines.append(f"| {label} | {l2:.3e} | {np.abs(error).max():.2e} | {radial:+.1e} | {integral:+.2e} |")
    write_table("couette_rigid.md", lines)
    return 0


RIGID = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "rigid" / "box_run"


def rigid_drift(arguments) -> int:
    """The rigid-rotation runs with checkpoints (box_run, rigid_off / rigid_a): per radial band, the mean of the particle
    velocity's radial part v_r, the shift per unit time u_s = dr / dt (radial, azimuthal), the particles' w_r = v_r + u_s,r,
    v_theta - Omega r, and with A the pending correction per unit time (g_theta / dt), from the newest two checkpoints."""
    omega = 2.0
    edges = np.array([0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
    labels = [f"{edges[index]:.2f}–{edges[index + 1]:.2f}" for index in range(edges.size - 1)]
    lines = ["| 运行 | 量（每单位时间，速度单位） | " + " | ".join(f"r {label}" for label in labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    summary = {}
    compact = ["| 运行 | Δt | 0.6 < r < 0.9 的平均：u_s,r | Ω²rΔt/2 | v_θ − Ωr | g_θ/Δt |", "|---|---|---|---|---|---|"]
    for label, name, timestep in (("CFL 0.15，不修正", "rigid_off", 3.75e-4), ("CFL 0.15，A", "rigid_a", 3.75e-4),
                                  ("CFL 0.075，不修正", "rigid_cfl0p075_off", 1.875e-4),
                                  ("CFL 0.075，A", "rigid_cfl0p075_a", 1.875e-4)):
        checkpoints = sorted((RIGID / name / "checkpoints").glob("c*.npz"))[-2:]
        if not checkpoints:
            continue
        sums = {}
        for path in checkpoints:
            with np.load(path) as archive:
                position = archive["position_voxel_id"][:, :2].astype(np.float64)
                velocity = archive["velocity_mass"][:, :2].astype(np.float64)
                shift = archive["shift"][:, :2].astype(np.float64)
                pending = (archive["shift_correction"][:, :2].astype(np.float64) if "shift_correction" in archive.files
                           else np.zeros_like(position))
            radius = np.linalg.norm(position, axis=1)
            radial = position / radius[:, None]
            azimuthal = np.stack([-radial[:, 1], radial[:, 0]], axis=1)
            middle = (radius > 0.6) & (radius < 0.9)
            compact_sums = sums.setdefault("_compact", np.zeros(5))
            compact_sums += [np.sum(np.sum(shift * radial, axis=1)[middle]) / timestep,
                             np.sum(omega ** 2 * radius[middle] * timestep / 2.0),
                             np.sum(np.sum(velocity * azimuthal, axis=1)[middle] - omega * radius[middle]),
                             np.sum(np.sum(pending * azimuthal, axis=1)[middle]) / timestep, middle.sum()]
            quantities = {
                "v_r": np.sum(velocity * radial, axis=1),
                "u_s,r = δr_r/Δt": np.sum(shift * radial, axis=1) / timestep,
                "w_r = v_r + u_s,r": np.sum(velocity * radial, axis=1) + np.sum(shift * radial, axis=1) / timestep,
                "u_s,θ = δr_θ/Δt": np.sum(shift * azimuthal, axis=1) / timestep,
                "v_θ − Ωr": np.sum(velocity * azimuthal, axis=1) - omega * radius,
                "g_θ/Δt": np.sum(pending * azimuthal, axis=1) / timestep,
                "g_r/Δt": np.sum(pending * radial, axis=1) / timestep,
            }
            band = np.digitize(radius, edges) - 1
            valid = (band >= 0) & (band < len(labels))
            for key, values in quantities.items():
                total = sums.setdefault(key, np.zeros((2, len(labels))))
                total[0] += np.bincount(band[valid], weights=values[valid], minlength=len(labels))
                total[1] += np.bincount(band[valid], minlength=len(labels))
        summary[label] = {}
        middle_sums = sums.pop("_compact")
        means = middle_sums[:4] / max(middle_sums[4], 1)
        summary[label]["middle"] = means.tolist()
        compact.append(f"| {label} | {timestep:.4g} | {means[0]:+.2e} | {means[1]:+.2e} | {means[2]:+.2e} | "
                       + (f"{means[3]:+.2e}" if "A" in label else "—") + " |")
        for key, (total, count) in sums.items():
            if "不修正" in label and key.startswith("g_"):
                continue
            mean = total / np.maximum(count, 1)
            summary[label][key] = mean.tolist()
            lines.append(f"| {label} | {key} | " + " | ".join(f"{value:+.1e}" for value in mean) + " |")
    lines += ["", "刚体转动 Ω = 2（两个筒同转），R1/h = 10，每次运行最新的两个检查点（t ≈ 33.75、37.5）合在一起；r 是半径带。"]
    write_table("rigid_drift.md", lines)
    write_table("rigid_drift_middle.md", compact)
    (CACHE3 / "rigid_drift.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


TIMING = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "timing" / "throughput"
# row -> (label, entries off, A, B; the time step for the per-unit-time column, or None)
TIMING_ROWS = (
    ("2-D 250²（盒子写成半空间）", "n250", 3.0e-5),
    ("2-D 1000²（盒子写成半空间）", "n1000", 7.5e-6),
    ("3-D N = 100（盒子写成半空间）", "n100_3d", None),
    ("3-D N = 100，S 的壁面对在存储之后（特化常量 142 = 1）", "n100_3d", None),
    ("Taylor–Couette R1/h = 20", "couette_r20", 1.875e-4),
)


def timing(arguments) -> int:
    lines = ["| 算例 | off：步/秒（三轮） | A | B | A 对 off | B 对 off | B 对 A | 每单位时间（off / A / B） |",
             "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for label, prefix, timestep in TIMING_ROWS:
        suffix = "_after_store" if "142 = 1" in label else ""
        values = {}
        for mode in ("off", "a", "b"):
            path = TIMING / f"{prefix}_{mode}{suffix}_k1.json"
            if path.exists():
                values[mode] = json.loads(path.read_text(encoding="utf-8"))["steps_per_second_trials"]
        if len(values) < 3:
            continue
        median = {mode: float(np.median(trials)) for mode, trials in values.items()}
        summary[label] = {"trials": values, "median": median}

        def cell(mode):
            return f"{median[mode]:,.1f}（" + " / ".join(f"{value:,.1f}" for value in values[mode]) + "）"
        per_unit = (" / ".join(f"{1.0 / (timestep * median[mode]):.2f} s" for mode in ("off", "a", "b"))
                    if timestep else "—")
        lines.append(f"| {label} | {cell('off')} | {cell('a')} | {cell('b')} | "
                     f"{100 * (median['off'] / median['a'] - 1):+.1f} % | {100 * (median['off'] / median['b'] - 1):+.1f} % | "
                     f"{100 * (median['a'] / median['b'] - 1):+.1f} % | {per_unit} |")
    lines += ["", "“A 对 off”= 整步时间之比 − 1（正 = 慢）；中位数。"]
    write_table("timing.md", lines)
    CACHE3.mkdir(parents=True, exist_ok=True)
    (CACHE3 / "timing.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("cavity", "volume", "correction", "couette", "rigid", "rigid_drift",
                                            "timing", "all"))
    arguments = parser.parse_args()
    commands = {"cavity": cavity, "volume": volume, "correction": correction, "couette": couette, "rigid": rigid,
                "rigid_drift": rigid_drift, "timing": timing}
    if arguments.command == "all":
        return max(command(arguments) for command in commands.values())
    return commands[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
