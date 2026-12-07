"""
hs2_flow.py - the candidate settings (xi 1e-6 + numerics.pressure_term difference) on flowing cases, the density
stored as rho - rho_ref (V7_DELTA_DENSITY=1) on the hydrostatic box, and the step times (claude/hs2_report.md).
Tools only: the runs are th554_hydrostatic.py run, cavity_run.py, taylor_couette.py run (--save-final), box_run.py
and dual_timing.py (--no-anatomy); this file measures them against the earlier rounds' runs (read only).

    .venv/Scripts/python.exe -m experiment.wall_crossing.hs2_flow hydro      # section 2
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs2_flow cavity     # 3.1
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs2_flow couette    # 3.2
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs2_flow cube       # 3.3
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs2_flow timing --dir logs/hs2/timing   # section 4

Every command writes a markdown table and a json record to claude/hs2/.

Arrangement measures of a final fluid state (every run of section 3):
  nearest      the smallest fluid-fluid distance / dx;
  kernel sum   sum_j V_j W_ij over the fluid (V = m / rho) and the wall store's records (the case's wall_source, or the
               cavity snapshot's wall rows), j = i included, times dx^d / V_material (hs1: = the fused pass's value);
               its coefficient of variation (std / mean) over all fluid particles and over those at least h from a wall
               (the arrangement's evenness); near_surface = kernel sum < 0.75;
  p > 0        the fraction of fluid particles with p > 0 (from the stored pressure, or from rho > rho0 when only the
               volume is stored);
  wall         the smallest wall distance / dx over the run (the series or the snapshots) and at the end;
  finite       all positions / velocities finite and the fluid count constant.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

LOGS = REPOSITORY_ROOT / "logs"
HS2 = LOGS / "hs2"
OUT = REPOSITORY_ROOT / "claude" / "hs2"


def write(name: str, lines: list, record) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(lines), flush=True)


def rms(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values ** 2))) if values.size else float("nan")


# ------------------------------------------------------------------------------------------------ arrangement
def arrangement(positions: np.ndarray, volumes: np.ndarray, wall_positions: np.ndarray, wall_volumes: np.ndarray,
                info: dict, phi: np.ndarray, positive: np.ndarray) -> dict:
    """The arrangement measures of one fluid state (module docstring); phi = each particle's wall distance."""
    from scipy.spatial import cKDTree
    from experiment.wall_crossing.hs1_hydrostatic import kernel, pairs_within
    dimension, dx, h = info["dimension"], info["spacing"], info["h"]
    points = positions[:, :dimension]
    count = points.shape[0]
    total = volumes * kernel(np.zeros(count), info)
    i, j, distance = pairs_within(points, points, h)
    keep = i != j
    total += np.bincount(i[keep], weights=volumes[j[keep]] * kernel(distance[keep], info), minlength=count)
    if wall_positions.shape[0]:
        i, j, distance = pairs_within(points, wall_positions[:, :dimension], h)
        total += np.bincount(i, weights=wall_volumes[j] * kernel(distance, info), minlength=count)
    total *= info["kernel_sum_scale"]
    interior = phi >= h
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    return {"fluid": int(count), "nearest_minimum_over_spacing": float(nearest.min() / dx),
            "kernel_sum_mean": float(total.mean()), "kernel_sum_cv": float(total.std() / total.mean()),
            "kernel_sum_cv_interior": float(total[interior].std() / total[interior].mean()),
            "kernel_sum_cv_near": float(total[~interior].std() / total[~interior].mean()) if (~interior).any() else None,
            "kernel_sum_minimum": float(total.min()), "near_surface": int((total < 0.75).sum()),
            "positive_fraction": float(np.mean(positive)),
            "wall_distance_final_minimum_over_spacing": float(phi.min() / dx),
            "finite": bool(np.isfinite(positions).all())}


def arrangement_cells(entry: dict | None) -> str:
    if not entry:
        return "— | — | — | — | — | —"
    return (f"{entry['wall_distance_minimum_over_spacing']:.3f} | {entry['nearest_minimum_over_spacing']:.3f} | "
            f"{100 * entry['kernel_sum_cv']:.3f} / {100 * entry['kernel_sum_cv_interior']:.3f} | "
            f"{entry['positive_fraction']:.3f} | {entry['near_surface']} | "
            + ("是" if entry.get("finite") and entry.get("count_constant", True) else "**否**"))


ARRANGEMENT_HEADER = ("离墙最小距离 / Δx（全程） | 最近邻最小 / Δx | 核函数和的变异系数 %（全体 / 离墙 ≥ h） | "
                      "p > 0 的比例 | near_surface | 粒子数不变、全有限")


# ------------------------------------------------------------------------------------------------ 2 hydrostatics
HYDRO_CASES = {250: "cases/wall_crossing/hydrostatic_2d_n250_g30_crossing_off_hs1_candidate/case.yaml",
               500: "cases/wall_crossing/hydrostatic_2d_n500_g30_crossing_off_hs1_candidate/case.yaml"}
HYDRO_CURRENT_CASES = {250: "cases/wall_crossing/hydrostatic_2d_n250_g30_crossing_off/case.yaml",
                       500: "cases/wall_crossing/hydrostatic_2d_n500_g30_crossing_off/case.yaml"}
HYDRO_RUNS = (  # (label, resolution, log root, run names)
    # th554's extra run with --save-acceleration (the current settings, t = 100; its r01-r12 kept no acceleration)
    ("现状（th554）", 250, LOGS / "wall_crossing", ("th554_check_acceleration_n250_r01",)),
    ("候选（hs1，3 次）", 250, LOGS / "wall_crossing", ("hs1_n250_candidate_r01", "hs1_n250_candidate_r02",
                                                      "hs1_n250_candidate_r03")),
    ("候选 + 差值存储", 250, HS2, ("hs2_n250_hydro_delta_r01",)),
    ("现状（th554）", 500, LOGS / "wall_crossing", ("th554_n500_crossing_r01",)),
    ("候选（hs1）", 500, LOGS / "wall_crossing", ("hs1_n500_candidate_r01",)),
    ("候选 + 差值存储", 500, HS2, ("hs2_n500_hydro_delta_r01",)))
HYDRO_WINDOW = (30.0, 40.0)


def hydro_case(label: str, resolution: int) -> str:
    path = HYDRO_CURRENT_CASES[resolution] if label.startswith("现状") else HYDRO_CASES[resolution]
    if not (REPOSITORY_ROOT / path).exists():
        # th554's runs: the crossing case without the constraint of that round
        path = path.replace("_crossing_off/", "_crossing_constraint_off/")
    return path


def hydro(arguments) -> int:
    import experiment.wall_crossing.hs1_hydrostatic as hs1
    record, rows = {}, []
    for label, resolution, root, names in HYDRO_RUNS:
        entries = []
        for name in names:
            directory = root / "hydrostatic" / name
            if not (directory / "final.npz").exists():
                print(f"[hs2] {name}: no final.npz", flush=True)
                continue
            hs1.LOG_ROOT = root
            info = hs1.case_info(hydro_case(label, resolution))
            measured = hs1.measure_run(name, info, None)
            # the window 30-40 s of every run from its series (th554's definition: own-volume reference, level-free)
            for key, column in (("e_rms_window", "pressure_error_root_mean_square"),
                                ("e_max_window", "pressure_error_maximum"),
                                ("speed_maximum_inside_window", "speed_maximum_inside"),
                                ("speed_rms_inside_window", "speed_root_mean_square_inside")):
                measured[key] = hs1.series_window(directory, *HYDRO_WINDOW, column)
            measured["window"] = list(HYDRO_WINDOW)
            final = np.load(directory / "final.npz")
            pressures = final["pressures"].astype(np.float64)
            for key, low, high in (("negative", -40.0, -20.0), ("positive", 20.0, 40.0)):
                mask = (pressures > low) & (pressures < high)
                measured[f"distinct_{key}"] = int(np.unique(pressures[mask]).size)
                measured[f"particles_{key}"] = int(mask.sum())
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            measured["final_time"] = summary.get("time")
            measured["delta_density_storage"] = (summary.get("run", {}) or {}).get("switches", {}) if False else None
            entries.append(measured)
            print(f"[hs2] {name}: e(30-40) {measured['e_rms_window']:.3f} Pa, residual p>0 "
                  f"{measured['residual_rms_positive']:.3f} / p<=0 {measured['residual_rms_nonpositive']:.3f}, distinct "
                  f"{measured['distinct_negative']} / {measured['distinct_positive']}", flush=True)
        if entries:
            record[f"{resolution}:{label}"] = entries
            rows.append((label, resolution, entries))

    def cell(entries, key, form):
        values = np.array([entry[key] for entry in entries if entry.get(key) is not None], dtype=float)
        if not values.size:
            return "—"
        if values.size == 1:
            return form.format(values[0])
        return form.format(np.median(values)) + "（" + "、".join(form.format(value) for value in values) + "）"

    quantities = (("e 均方根，30–40 s 窗口 (Pa)", "e_rms_window", "{:.3f}"),
                  ("剩余误差 p > 0 / 末态 (Pa)", "residual_rms_positive", "{:.3f}"),
                  ("剩余误差 p ≤ 0 / 末态 (Pa)", "residual_rms_nonpositive", "{:.3f}"),
                  ("倾斜 / ρ̄g，末态", "tilt_over_rho_g", "{:.1e}"),
                  ("(−40, −20) Pa：不同的压力值 / 粒子数", None, None),
                  ("(20, 40) Pa：不同的压力值 / 粒子数", None, None),
                  ("加速度均方根，末态 p > 0 (m/s²)", "acceleration_rms_final_positive", "{:.2e}"),
                  ("加速度均方根，末态 p ≤ 0 (m/s²)", "acceleration_rms_final_nonpositive", "{:.2e}"),
                  ("加速度均方根，窗口平均 p > 0 (m/s²)", "acceleration_rms_window_positive", "{:.2e}"),
                  ("加速度均方根，窗口平均 p ≤ 0 (m/s²)", "acceleration_rms_window_nonpositive", "{:.2e}"),
                  ("盒内最大速度，30–40 s (m/s)", "speed_maximum_inside_window", "{:.2e}"),
                  ("盒内均方根速度，30–40 s (m/s)", "speed_rms_inside_window", "{:.2e}"),
                  ("p > 0 的比例，末态", "positive_fraction", "{:.3f}"),
                  ("平均压力，末态 (Pa)", "pressure_mean", "{:.1f}"),
                  ("末态的时刻 (s)", "final_time", "{:.2f}"))
    lines = ["| 量 | " + " | ".join(f"{resolution}²：{label}" for label, resolution, _ in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for title, key, form in quantities:
        if key is None:
            side = "negative" if "−40" in title else "positive"
            cells = ["、".join(f"{entry[f'distinct_{side}']} / {entry[f'particles_{side}']}" for entry in entries)
                     for _, _, entries in rows]
        else:
            cells = [cell(entries, key, form) for _, _, entries in rows]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "e = 压力减去流体自身体积的精确 Tait 解、再减去平均（th554 的量法），窗口 30–40 s 从各次的序列算（hs1 的运行也取 30–40 s，"
              "不重跑）；剩余误差、压力值的个数、加速度、p > 0 的比例在末态上算（hs1 的末态是 t = 100，现状 th554 是 t = 100，"
              "本轮是 t = 40；加速度的窗口平均是各自窗口的平均）。密度按差值存储的运行，读回时存储值在 float64 里加回 ρ_ref。"]
    write("hydro", lines, record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.1 the cavity
CAVITY_RUNS = (  # (key, label, resolution, run directory, case)
    ("current_250", "现状（第一期第一轮 box_r1–r3）", 250,
     [LOGS / "general_geometry/cavity/cavity" / f"box_r{index}" for index in (1, 2, 3)],
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml"),
    ("candidate_250", "候选", 250, [HS2 / "cavity/hs2_n250_cavity_candidate_r01"],
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_hs2_candidate/case.yaml"),
    ("candidate_delta_250", "候选 + 差值存储", 250, [HS2 / "cavity/hs2_n250_cavity_candidate_delta_r01"],
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_hs2_candidate/case.yaml"),
    ("xi6_250", "只改 ξ", 250, [HS2 / "cavity/hs2_n250_cavity_xi6_r01"],
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_hs2_xi6/case.yaml"),
    ("difference_250", "只改压力项", 250, [HS2 / "cavity/hs2_n250_cavity_difference_r01"],
     "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_hs2_difference/case.yaml"),
    ("current_500", "现状（第一期第二轮 n500_box_r1，远端）", 500,
     [LOGS / "general_geometry/round2/remote/cavity/n500_box_r1"],
     "cases/lid_driven_cavity_2d_n500_xi0p001_eps0p0025_crossing/case.yaml"),
    ("candidate_500", "候选（远端）", 500, [HS2 / "cavity/hs2_n500_cavity_candidate_r01"],
     "cases/lid_driven_cavity_2d_n500_xi0p001_eps0p0025_crossing_hs2_candidate/case.yaml"))
CAVITY_QUANTITIES = ("psi_min", "u_min", "v_max", "v_min")
CAVITY_WINDOW = (80.0, 100.0)


def cavity_one(directory: pathlib.Path, case_path: str) -> dict | None:
    from experiment.validation.cavity_analysis import analyse_run, load_run
    from experiment.validation.cavity_reference import marchi2021
    result = directory / "result.json"
    if not result.exists() or json.loads(result.read_text(encoding="utf-8")).get("status") != "complete":
        return None
    cache = HS2 / "cavity_analysis" / (directory.parent.name + "__" + directory.name + ".json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    reference = marchi2021()["extrema"]
    run = load_run(directory.name, root=directory.parent)
    analysis = analyse_run(run, average_span=20.0, tolerance=1.0e-3, window=10.0, with_stream_function=True)
    stream = analysis["stream"] or {}
    values = {"psi_min": stream.get("psi_min_wall"), "u_min": analysis["extrema"]["u_min"]["value"],
              "v_max": analysis["extrema"]["v_max"]["value"], "v_min": analysis["extrema"]["v_min"]["value"]}
    deviation = {key: (100.0 * (abs(value) - abs(reference[key][0])) / abs(reference[key][0])
                       if value is not None else None) for key, value in values.items()}
    errors = analysis["errors"]
    entry = {"directory": str(directory.relative_to(REPOSITORY_ROOT)).replace("\\", "/"), "values": values,
             "deviation": deviation, "l2_u": errors[("wall", "mls", "u")]["L2"],
             "l2_v": errors[("wall", "mls", "v")]["L2"], "window": analysis["window"],
             "t_last": analysis["t_last"], "dense_u": analysis["statistics"]["u_dense_mls"]["mean"].tolist(),
             "dense_v": analysis["statistics"]["v_dense_mls"]["mean"].tolist()}
    # the pressure level and its fluctuation, the p > 0 share (field_history, the GPU's pressure) in the window
    history = [json.loads(line) for line in (directory / "field_history.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    inside = [row for row in history if CAVITY_WINDOW[0] - 1e-9 <= row["time"] <= CAVITY_WINDOW[1] + 1e-6]
    pressure = np.array([row["pressure_mean"] for row in inside])
    entry["pressure_mean_window"] = float(pressure.mean())
    entry["pressure_mean_std_window"] = float(pressure.std())
    entry["positive_fraction_window"] = float(1.0 - np.mean([row["pressure_negative_fraction"] for row in inside]))
    entry["density_mean_window"] = float(np.mean([row["density_mean"] for row in inside]))
    entry["pressure_range_window"] = [float(min(row["pressure_minimum"] for row in inside)),
                                      float(max(row["pressure_maximum"] for row in inside))]
    samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    entry["kinetic_energy"] = [[row["time"], row["kinetic_energy"]] for row in samples]
    entry["alive"] = sorted({int(row["alive"]) for row in samples})
    entry["mls_fallbacks"] = int(sum(row.get("mls_fallbacks", 0) for row in samples))
    entry["arrangement"] = cavity_arrangement(directory, case_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(entry, default=float), encoding="utf-8")
    return entry


def cavity_arrangement(directory: pathlib.Path, case_path: str) -> dict:
    """On the last snapshot at or before t = 100.1 (positions, volumes, material; fluid and the wall store's rows);
    the wall distance over every snapshot of the run (the box faces: the fluid's initial bounding box widened by one
    radius, as the loader takes it)."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.wall_crossing.hs1_hydrostatic import case_info
    from experiment.wall_crossing.hydrostatic import initial_box
    info = case_info(case_path)
    case = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
    lower, upper, _, dimension = initial_box(case)
    kinds = np.asarray([material.kind for material in case.materials])
    dt = json.loads((directory / "meta.json").read_text(encoding="utf-8"))["dt"]
    snapshots = sorted(glob.glob(str(directory / "snapshots" / "t*.npz")))
    smallest, chosen = np.inf, None
    for path in snapshots:
        step = int(pathlib.Path(path).stem[1:])
        data = np.load(path)
        fluid = kinds[np.minimum(data["material"], kinds.size - 1)] == KIND_FLUID
        points = data["positions"][fluid].astype(np.float64)
        phi = np.minimum((points - lower[:dimension]).min(axis=1), (upper[:dimension] - points).min(axis=1))
        smallest = min(smallest, float(phi.min()))
        if step * dt <= 100.1:
            chosen = (path, step)
    data = np.load(chosen[0])
    fluid = kinds[np.minimum(data["material"], kinds.size - 1)] == KIND_FLUID
    points = data["positions"][fluid].astype(np.float64)
    volumes = data["volumes"][fluid].astype(np.float64)
    phi = np.minimum((points - lower[:dimension]).min(axis=1), (upper[:dimension] - points).min(axis=1))
    rest_volume = info["mass"] / info["rest_density"]
    entry = arrangement(points, volumes, data["positions"][~fluid].astype(np.float64),
                        data["volumes"][~fluid].astype(np.float64), info, phi, volumes < rest_volume)
    entry["wall_distance_minimum_over_spacing"] = smallest / info["spacing"]
    entry["snapshot_time"] = chosen[1] * dt
    entry["finite"] = entry["finite"] and bool(np.isfinite(data["velocities"]).all())
    return entry


def cavity(arguments) -> int:
    record = {}
    for key, label, resolution, directories, case_path in CAVITY_RUNS:
        entries = []
        for directory in directories:
            entry = cavity_one(directory, case_path)
            if entry is None:
                print(f"[hs2] {directory.name}: not finished", flush=True)
                continue
            entries.append(entry)
            print(f"[hs2] {directory.name}: " + ", ".join(f"{name} {entry['deviation'][name]:+.3f} %"
                                                          for name in CAVITY_QUANTITIES)
                  + f", L2 {entry['l2_u']:.5f} / {entry['l2_v']:.5f}", flush=True)
        if entries:
            record[key] = {"label": label, "resolution": resolution, "runs": entries}
    lines = ["| 分辨率 | 设置 | 次数 | ψ_min | u_min | v_max | v_min | u(y) L2 | v(x) L2 | 平均压力 (Pa)，窗口内的标准差 | "
             "p > 0 的比例 | 动能，80–100 平均 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, entry in record.items():
        runs = entry["runs"]

        def spread(name):
            values = np.array([run["deviation"][name] for run in runs])
            text = f"{values.mean():+.3f} %"
            return text + (f"（{values.min():+.3f} … {values.max():+.3f}）" if values.size > 1 else "")
        kinetic = [np.mean([value for time, value in run["kinetic_energy"] if CAVITY_WINDOW[0] <= time <= CAVITY_WINDOW[1]])
                   for run in runs]
        lines.append(f"| {entry['resolution']}² | {entry['label']} | {len(runs)} | "
                     + " | ".join(spread(name) for name in CAVITY_QUANTITIES)
                     + f" | {np.mean([run['l2_u'] for run in runs]):.5f} | {np.mean([run['l2_v'] for run in runs]):.5f} | "
                     + "、".join(f"{run['pressure_mean_window']:+.2f}（{run['pressure_mean_std_window']:.2f}）" for run in runs)
                     + " | " + "、".join(f"{run['positive_fraction_window']:.3f}" for run in runs)
                     + " | " + "、".join(f"{value:.5f}" for value in kinetic) + " |")
    # differences from the current runs (pp), against the current runs' own range
    lines += ["", "| 分辨率 | 设置 − 现状 | ψ_min | u_min | v_max | v_min | u(y) L2 | v(x) L2 | 中心线之差 L2 / L∞（u；v） | "
              "动能历史：与现状平均之比 − 1，t = 5–100 的最大绝对值 / 80–100 的平均 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for resolution in (250, 500):
        base_key = f"current_{resolution}"
        if base_key not in record:
            continue
        base = record[base_key]["runs"]
        times = np.array([time for time, _ in base[0]["kinetic_energy"]])
        base_kinetic = np.mean([np.interp(times, *np.array(run["kinetic_energy"]).T) for run in base], axis=0)
        if len(base) > 1:
            late = (times >= 5.0) & (times <= 100.0)
            own = [100 * np.abs(np.interp(times, *np.array(run["kinetic_energy"]).T)[late] / base_kinetic[late] - 1.0).max()
                   for run in base]
            lines.append(f"| {resolution}² | （现状各次对自己平均的动能之比 − 1，t = 5–100 的最大绝对值） | | | | | | | | "
                         + "、".join(f"{value:.3f} %" for value in own) + " |")
        base_dense_u = np.mean([run["dense_u"] for run in base], axis=0)
        base_dense_v = np.mean([run["dense_v"] for run in base], axis=0)
        for key, entry in record.items():
            if entry["resolution"] != resolution or key == base_key:
                continue
            runs = entry["runs"]
            cells = []
            for name in CAVITY_QUANTITIES:
                difference = (np.mean([run["deviation"][name] for run in runs])
                              - np.mean([run["deviation"][name] for run in base]))
                scatter = (max(run["deviation"][name] for run in base) - min(run["deviation"][name] for run in base)
                           if len(base) > 1 else None)
                cells.append(f"{difference:+.3f} pp" + (f"（现状的散布 {scatter:.3f}）" if scatter is not None else ""))
            for name in ("l2_u", "l2_v"):
                cells.append(f"{np.mean([run[name] for run in runs]) - np.mean([run[name] for run in base]):+.5f}")
            dense_u = np.mean([run["dense_u"] for run in runs], axis=0) - base_dense_u
            dense_v = np.mean([run["dense_v"] for run in runs], axis=0) - base_dense_v
            cells.append(f"{rms(dense_u):.1e} / {np.abs(dense_u).max():.1e}；{rms(dense_v):.1e} / {np.abs(dense_v).max():.1e}")
            run_kinetic = np.mean([np.interp(times, *np.array(run["kinetic_energy"]).T) for run in runs], axis=0)
            ratio = run_kinetic / base_kinetic - 1.0
            late = (times >= 5.0) & (times <= 100.0)
            window = (times >= CAVITY_WINDOW[0]) & (times <= CAVITY_WINDOW[1])
            cells.append(f"{100 * np.abs(ratio[late]).max():.3f} % / {100 * ratio[window].mean():+.3f} %")
            lines.append(f"| {resolution}² | {entry['label']} | " + " | ".join(cells) + " |")
            entry[f"difference_from_current"] = {"kinetic_ratio_max_abs_5_100": float(np.abs(ratio[late]).max()),
                                                 "kinetic_ratio_mean_window": float(ratio[window].mean())}
    lines += ["", f"| 分辨率 | 设置 | 运行 | 快照时刻 | {ARRANGEMENT_HEADER} |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key, entry in record.items():
        for run in entry["runs"]:
            arrangement_entry = dict(run["arrangement"])
            arrangement_entry["count_constant"] = len(run["alive"]) == 1
            # the snapshot keeps only V = m / rho (float32 of the absolute density): rho - rho0 is ~1e-3 kg/m3 here,
            # below what that test resolves (the candidate's snapshot gave 0.013 against 0.53 from the GPU pressure),
            # so the p > 0 share is the GPU pressure's (field_history, window mean)
            arrangement_entry["positive_fraction"] = run["positive_fraction_window"]
            lines.append(f"| {entry['resolution']}² | {entry['label']} | `{pathlib.Path(run['directory']).name}` | "
                         f"{arrangement_entry['snapshot_time']:.2f} | {arrangement_cells(arrangement_entry)} |")
    lines += ["", "对 Marchi 等 2021 的偏差 = (|本组| − |参考|) / |参考|，窗口为各次最后 20 个时间单位（80–100），ψ_min 是 wall 帧"
              "（壁面在盒面），剖面 L2 是 wall 帧的 MLS（`cavity_analysis.analyse_run`，与第一期第一轮同一个工具、同样的参数）。"
              "平均压力和 p > 0 的比例取 field_history（GPU 的压力）在 80–100 的样本；排列的量在 t ≈ 100 的快照上算，"
              "离墙最小距离取全部快照。"]
    write("cavity", lines, record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.2 Taylor-Couette
COUETTE_RUNS = (
    ("现状：第七轮那次（远端）", LOGS / "geometry_p2/round7/remote/couette/r10_cfl0p15_long", None),
    ("现状：第八轮，远端", LOGS / "geometry_p2/round8/remote/couette/r10_cfl0p15_long_remote", None),
    ("现状：第八轮，本机", LOGS / "geometry_p2/round8/couette_long/r10_cfl0p15_long_local", None),
    ("现状：本轮重跑（为了排列的量）", HS2 / "couette/hs2_tc_r10_current_r01",
     "cases/general_geometry/taylor_couette_2d_r10_fitted_flush_relax/case.yaml"),
    ("候选", HS2 / "couette/hs2_tc_r10_candidate_r01",
     "cases/general_geometry/taylor_couette_2d_r10_fitted_flush_relax_hs2_candidate/case.yaml"))
INNER, OUTER = 0.5, 1.0


def couette_measures(sums: dict, edges: np.ndarray) -> dict:
    from experiment.wall_crossing import thesis_check
    measures = thesis_check.window_measures(sums, edges)
    count = np.maximum(sums["count"], 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    exact = sums["exact_velocity"] / count
    scale = np.sqrt(np.mean(exact ** 2))
    error = (sums["velocity"] / count - exact) / scale
    middle = int(np.argmin(np.abs(centres - 0.75)))
    measures["velocity_first_layer"] = float(error[0])
    measures["velocity_middle"] = float(error[middle])
    if "pressure" in sums:
        exact_pressure = sums["exact_pressure"] / count
        pressure_error = sums["pressure"] / count - exact_pressure
        pressure_error = pressure_error - np.interp(0.75, centres, pressure_error)
        exact_at_centres = exact_pressure - np.interp(0.75, centres, exact_pressure)
        pressure_scale = np.sqrt(np.mean(exact_at_centres ** 2))
        measures["pressure"] = float(np.sqrt(np.mean(pressure_error ** 2)) / pressure_scale)
        measures["pressure_first_layer"] = float(pressure_error[0] / pressure_scale)
        measures["pressure_outer_layer"] = float(pressure_error[-1] / pressure_scale)
        measures["pressure_mean"] = float(sums["pressure"].sum() / sums["count"].sum())
    return measures


def couette(arguments) -> int:
    keys = ("velocity", "count", "exact_velocity", "radius", "inverse_radius", "pressure", "exact_pressure")
    blocks = [(start, start + 20) for start in range(0, 120, 20)]
    record, lines = {}, []
    lines += ["| 运行 | " + " | ".join(f"t = {first}–{last}：e × 10⁴ / 力矩 %" for first, last in blocks) + " |",
              "|---|" + "---|" * len(blocks)]
    detail = ["| 运行 | e × 10⁴ | 力矩误差 % | 压力误差（相对 L2）% | 带符号 v_θ 误差 %：贴内筒一层 / 间隙中部 / 三段（内、中、外） | "
              "带符号压力误差 %：贴内筒一层 / 贴外筒一层 | 平均压力 (Pa) |", "|---|---|---|---|---|---|---|"]
    arrangement_lines = [f"| 运行 | {ARRANGEMENT_HEADER} |", "|---|---|---|---|---|---|---|"]
    for label, directory, case_path in COUETTE_RUNS:
        if not (directory / "windows.npz").exists() or not (directory / "summary.json").exists():
            lines.append(f"| {label} | 没跑完 |" + " |" * (len(blocks) - 1))
            continue
        data = np.load(directory / "windows.npz")
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        length = float(data["length"])
        edges = data["edges"]
        total = min(int(round(summary["time"] / length)), data["samples"].size)
        present = [key for key in keys if key in data.files]
        windows = [{key: data[key][index] for key in present} for index in range(total)]
        per = int(round(20.0 / length))
        entry = {"blocks": [], "time": summary["time"], "timestep": summary["timestep"],
                 "alive_constant": summary.get("alive_constant"), "fallbacks": summary.get("gradient_fallbacks")}
        cells = []
        for index in range(len(blocks)):
            part = windows[index * per:(index + 1) * per]
            if len(part) < per:
                cells.append("—")
                continue
            measures = couette_measures({key: sum(window[key] for window in part) for key in present}, edges)
            entry["blocks"].append(measures)
            cells.append(f"{1e4 * measures['velocity']:.2f} / {100 * measures['torque']:+.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        last = entry["blocks"][-1]
        detail.append(f"| {label} | {1e4 * last['velocity']:.2f} | {100 * last['torque']:+.4f} | "
                      + (f"{100 * last['pressure']:.3f}" if "pressure" in last else "—") + " | "
                      + f"{100 * last['velocity_first_layer']:+.3f} / {100 * last['velocity_middle']:+.3f} / "
                      + "、".join(f"{100 * value:+.3f}" for value in last["thirds"]) + " | "
                      + (f"{100 * last['pressure_first_layer']:+.3f} / {100 * last['pressure_outer_layer']:+.3f} | "
                         f"{last['pressure_mean']:+.2f}" if "pressure" in last else "— | —") + " |")
        if case_path and (directory / "final.npz").exists():
            from experiment.wall_crossing.hs1_hydrostatic import case_info
            info = case_info(case_path)
            final = np.load(directory / "final.npz")
            positions = final["positions"].astype(np.float64)
            radius = np.sqrt(positions[:, 0] ** 2 + positions[:, 1] ** 2)
            phi = np.minimum(radius - INNER, OUTER - radius)
            history = list(csv.DictReader(open(directory / "history.csv", encoding="utf-8")))
            smallest = min(min(float(row["radius_minimum"]) - INNER, OUTER - float(row["radius_maximum"]))
                           for row in history)
            arrangement_entry = arrangement(positions, final["masses"] / final["densities"], info["wall_positions"],
                                            info["wall_volumes"], info, phi, final["pressures"] > 0.0)
            arrangement_entry["wall_distance_minimum_over_spacing"] = smallest / info["spacing"]
            arrangement_entry["count_constant"] = bool(summary.get("alive_constant"))
            arrangement_entry["finite"] = arrangement_entry["finite"] and bool(np.isfinite(final["velocities"]).all())
            entry["arrangement"] = arrangement_entry
            arrangement_lines.append(f"| {label} | {arrangement_cells(arrangement_entry)} |")
        record[label] = entry
    lines = (lines + ["", "t = 100–120（四个 5 个单位的窗口加起来）："] + detail + ["", "排列（t = 120 的末态）："]
             + arrangement_lines
             + ["", "2-D Taylor–Couette R₁/h = 10，CFL 0.15，`taylor_couette_2d_r10_fitted_flush_relax`（第二期第八轮的设置），"
                "`taylor_couette.py --windows 5` 到 t = 120。e = v_θ 对粒子自己所在半径处解析值的相对 L2 误差（第八轮的量法，"
                "`thesis_check.window_measures`）；带符号误差除以解析 v_θ 的均方根；压力误差减去它在 r = 0.75 处的值，除以解析压力"
                "（同样减去 r = 0.75 的值）的均方根；“贴内筒一层”是 [R₁, R₁ + Δx) 那一个半径格。"])
    write("couette", lines, record)
    return 0


# ------------------------------------------------------------------------------------------------ 3.3 the cube
CUBE_PAIRS = (  # (label, turned run, axis-aligned run, turned case)
    ("现状：第八轮 A3 的解析", LOGS / "geometry_p2/round8/a3/box_run/cube_analytic",
     LOGS / "general_geometry/round7/smoke/box_run/cube50_axis",
     "cases/general_geometry/cavity3d_n50_rot30_walls_layered_poisson_per_layer/case.yaml",
     "cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml"),
    ("现状：第七轮 A3 的解析", LOGS / "geometry_p2/round7/a3/box_run/cube_analytic",
     LOGS / "general_geometry/round7/smoke/box_run/cube50_axis", None, None),
    ("候选", HS2 / "box_run/hs2_cube_turned_candidate_r01", HS2 / "box_run/hs2_cube_axis_candidate_r01",
     "cases/general_geometry/cavity3d_n50_rot30_walls_layered_poisson_per_layer_hs2_candidate/case.yaml",
     "cases/general_geometry/cavity3d_n50_box_half_spaces_hs2_candidate/case.yaml"))


def series(directory: pathlib.Path) -> dict | None:
    path = directory / "series.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]
            if key not in ("segment",) and all(row[key] not in ("", None) for row in rows[:1])}


def cube_arrangement(directory: pathlib.Path, case_path: str, data: dict) -> dict | None:
    if not (directory / "final.npz").exists():
        return None
    from experiment.wall_crossing.general_geometry_round7 import load_case
    from experiment.wall_crossing.hs1_hydrostatic import case_info
    from experiment.v7.utils.wall_geometry_v7 import signed_distance
    info = case_info(case_path)
    geometry, _, spacing, _ = load_case(pathlib.Path(case_path).parent.name)    # the round-7 helper takes the name
    final = np.load(directory / "final.npz")
    positions = final["positions"].astype(np.float64)
    phi = signed_distance(geometry, positions, 2.0 * info["h"], 1.0)
    entry = arrangement(positions, info["mass"] / final["densities"].astype(np.float64), info["wall_positions"],
                        info["wall_volumes"], info, phi, final["pressures"] > 0.0)
    entry["wall_distance_minimum_over_spacing"] = float(data["wall_distance_minimum_over_spacing"].min())
    entry["count_constant"] = bool(np.unique(data["alive"]).size == 1)
    entry["finite"] = entry["finite"] and bool(np.isfinite(final["velocities"]).all())
    entry["positive_fraction_series_last"] = float(1.0 - data["pressure_negative_fraction"][-1])
    return entry


def cube(arguments) -> int:
    record = {}
    lines = ["| 设置 | 转墙 / 轴对齐的运行 | 跑到 t | 动能差 t = 10 | 动能差 t = 8–10 平均 | 动能差 t = 5 | 末时刻的动能：转墙 / 轴对齐 |",
             "|---|---|---|---|---|---|---|"]
    arrangement_lines = [f"| 设置 | 运行 | {ARRANGEMENT_HEADER} |", "|---|---|---|---|---|---|---|---|"]
    axis_reference = None
    for label, turned_dir, axis_dir, turned_case, axis_case in CUBE_PAIRS:
        turned, axis = series(turned_dir), series(axis_dir)
        if turned is None or axis is None or turned["time"][-1] < 9.99 or axis["time"][-1] < 9.99:
            lines.append(f"| {label} | 没跑完 | | | | | |")
            continue
        times = np.linspace(8.0, 10.0, 201)
        ratio = (np.interp(times, turned["time"], turned["kinetic_energy"])
                 / np.interp(times, axis["time"], axis["kinetic_energy"]) - 1.0)

        def at(data, moment):
            return float(np.interp(moment, data["time"], data["kinetic_energy"]))
        entry = {"t10": at(turned, 10.0) / at(axis, 10.0) - 1.0, "t8_10": float(ratio.mean()),
                 "t5": at(turned, 5.0) / at(axis, 5.0) - 1.0,
                 "end": [float(turned["time"][-1]), float(turned["kinetic_energy"][-1]), float(axis["kinetic_energy"][-1])],
                 "axis_kinetic_t10": at(axis, 10.0), "turned_kinetic_t10": at(turned, 10.0)}
        if label.startswith("现状：第八轮"):
            axis_reference = (axis, turned)
        lines.append(f"| {label} | `{turned_dir.name}` / `{axis_dir.name}` | {turned['time'][-1]:.2f} | "
                     f"{100 * entry['t10']:+.3f} % | {100 * entry['t8_10']:+.3f} % | {100 * entry['t5']:+.3f} % | "
                     f"{entry['end'][1]:.5f} / {entry['end'][2]:.5f} |")
        for which, directory, case_path, data in (("转墙", turned_dir, turned_case, turned),
                                                  ("轴对齐", axis_dir, axis_case, axis)):
            if case_path is None:
                continue
            arrangement_entry = cube_arrangement(directory, case_path, data)
            if arrangement_entry:
                entry[f"arrangement_{which}"] = arrangement_entry
                arrangement_lines.append(f"| {label} | {which} `{directory.name}` | {arrangement_cells(arrangement_entry)} |")
        record[label] = entry
    if axis_reference is not None and "候选" in record:
        candidate_turned = series(CUBE_PAIRS[2][1])
        candidate_axis = series(CUBE_PAIRS[2][2])

        def at(data, moment):
            return float(np.interp(moment, data["time"], data["kinetic_energy"]))
        record["候选"]["axis_vs_current_axis_t10"] = at(candidate_axis, 10.0) / at(axis_reference[0], 10.0) - 1.0
        record["候选"]["turned_vs_current_turned_t10"] = at(candidate_turned, 10.0) / at(axis_reference[1], 10.0) - 1.0
        lines += ["", f"候选对现状本身（t = 10）：轴对齐 {100 * record['候选']['axis_vs_current_axis_t10']:+.3f} %，"
                      f"转墙 {100 * record['候选']['turned_vs_current_turned_t10']:+.3f} %（对第八轮那次）。"]
    lines += ["", "排列（t = 10.08 的末态；离墙最小距离取序列的全程）："] + arrangement_lines
    lines += ["", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速，规则 6 的壁面（`layered` + 圆角 + `poisson` + 按层松弛），"
                  "`box_run.py --time 10 --sample-time 0.1`（`SPH_NONFINITE_CHECK_STEPS=1000`）；动能差 = 转墙 / 轴对齐 − 1。"
                  "现状的轴对齐 = 第一期第七轮的 `cube50_axis`（第二期第七、八轮同样的比法）；候选的轴对齐是本轮同样两个键的那一次。"]
    write("cube", lines, record)
    return 0


# ------------------------------------------------------------------------------------------------ 4 timing
TIMING_CASES = (("n1000", "2-D 1000² 方腔"), ("cavity3d_1m", "3-D 1M 方腔（101³）"))
TIMING_LABELS = (("current", "现状"), ("candidate", "候选"), ("candidate_delta", "候选 + 差值存储"))


def timing(arguments) -> int:
    """dual_timing.py --no-anatomy (one card, three interleaved rounds; <dir>/<case>/<label>_r<k>.log): the wall-clock
    step time 1e6 / steady steps per second of every round, the median, the ratio of the medians to the current
    settings' and the per-round ratios (round k against round k of the current settings)."""
    import re
    pattern = re.compile(r"STEADY \(post-warmup (\d+)\): (\d+) steps in ([0-9.]+)s = ([0-9.]+) fps")
    directory = REPOSITORY_ROOT / arguments.dir
    record = {}
    lines = ["| 算例 | 设置 | 每步 µs：三轮 | 中位数 µs | 相对现状（中位数之比） | 每轮之比 |", "|---|---|---|---|---|---|"]
    for case_key, case_label in TIMING_CASES:
        per_label = {}
        for label, _ in TIMING_LABELS:
            values = []
            for path in sorted((directory / case_key).glob(f"{label}_r*.log")):
                if not re.fullmatch(rf"{label}_r\d+\.log", path.name):
                    continue
                match = pattern.search(path.read_text(encoding="utf-8", errors="replace"))
                if match:
                    values.append(1.0e6 / float(match.group(4)))
            per_label[label] = values
        record[case_key] = per_label
        base = per_label.get("current") or []
        for label, text in TIMING_LABELS:
            values = per_label.get(label) or []
            if not values:
                lines.append(f"| {case_label} | {text} | 没有 | | | |")
                continue
            median = float(np.median(values))
            ratio = median / float(np.median(base)) if base else float("nan")
            rounds = (" / ".join(f"{value / reference:.4f}" for value, reference in zip(values, base))
                      if base and label != "current" else "—")
            lines.append(f"| {case_label} | {text} | " + " / ".join(f"{value:.1f}" for value in values)
                         + f" | {median:.1f} | {ratio:.4f} | {rounds} |")
    lines += ["", "`dual_timing.py --device-map 1 --no-anatomy`（本机 1 号卡，无显示器的 5090，计时的时候这张卡上不跑别的），"
              "三种设置交错三轮；每步时间 = 10⁶ / 稳态步速（2-D 12,000 步、前 3,000 步不计；3-D 4,000 步、前 1,500 步不计），"
              "墙钟，不带时间戳、逐对计数和非有限值检查。算例照 `wall_store_report.md` 11.7.3 的单卡两行（盒子路径，crossing）。"]
    write("timing", lines, record)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hydro")
    sub.add_parser("cavity")
    sub.add_parser("couette")
    sub.add_parser("cube")
    timing_parser = sub.add_parser("timing")
    timing_parser.add_argument("--dir", required=True)
    arguments = parser.parse_args()
    return {"hydro": hydro, "cavity": cavity, "couette": couette, "cube": cube,
            "timing": timing}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
