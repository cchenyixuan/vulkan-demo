"""
hs1_hydrostatic.py - the hydrostatic box's pressure error, regularisation xi against the pressure term's pair form
(claude/hydrostatic_hs1_report.md). Tools only: the runs themselves are th554_hydrostatic.py run (--save-acceleration)
and, for the general-geometry cases, hydrostatic.py run (the tools of their earlier rounds); this file measures.

    # the quantities of the brief's section 3 on a run's final state (and its window values) -> OUT/<run>.json
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs1_hydrostatic measure --case CASE --run NAME [...] --out DIR
    # a table of groups of measured runs (medians over a group)
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs1_hydrostatic table --dir DIR --group LABEL=RUN,RUN ... --out MD
    # b = h sum_j V_j grad W_ij at rest (t = 0) in the layers next to a wall, normal / tangential
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs1_hydrostatic b-rest --case CASE --out MD
    # the block (4.5) and the hexagons (4.6) against their rounds' baselines
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs1_hydrostatic block --run DIR --baseline DIR --case CASE --out MD
    .venv/Scripts/python.exe -m experiment.wall_crossing.hs1_hydrostatic hexagon --run NAME ... --out MD

Definitions (s = r . g_hat; every quantity over the fluid particles inside the box, phi >= 0, unless said):
  e        p - p_ref(s) with p_ref the exact Tait state of the fluid's own volume sum m / rho (th554's reference;
           equal masses, so m = 1), minus its mean (th554's level-free error);
  tilt     the least-squares slope of e against s divided by mean(rho) g;
  residual e minus that line; its rms over all, p > 0, p <= 0, and each within 5 dx of a wall;
  first    the mean residual of the particles with phi < 1 dx and p > 0;
  speeds   the window-mean speed of every particle (final.npz window_mean_speed, th554's runs), rms over p > 0 / p <= 0
           x within 5 dx / interior;
  kernel sum   sum_j V_j W_ij over the fluid (V_j = m / rho_j, the case's particle mass) and the wall store's records
           (their volumes), j = i included, as the fused pass sums it; near_surface = kernel sum < 0.75;
  nearest  the smallest fluid-fluid distance / dx; six = the fraction of fluid particles with exactly 6 fluid neighbours
           within 1.25 dx (2-D only).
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

from experiment.wall_crossing.run_log import LOG_ROOT                                                 # noqa: E402
from experiment.wall_crossing.th551_hydrostatic import tait_reference                                 # noqa: E402

_CASE_CACHE: dict = {}


def case_info(case_path: str) -> dict:
    """The case's constants the host replicas need: kernel coefficients, h, dx, the fluid mass, the wall store."""
    if case_path in _CASE_CACHE:
        return _CASE_CACHE[case_path]
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    case = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
    fluid = next(material for material in case.materials if material.kind == 0)
    walls = case.wall_source
    info = {"h": float(case.physics.smoothing_length), "dimension": int(case.physics.dimension),
            "kernel": float(case.physics.kernel_coefficient),
            "kernel_gradient": float(case.physics.kernel_gradient_coefficient),
            "mass": float(fluid.volume) * float(fluid.rest_density) * float(getattr(fluid, "mass_factor", 1.0) or 1.0),
            # the fused pass's kernel sum is the host's sum with V_j = m_j / rho_j times dx^d / V_material (measured on
            # one state: host / GPU = 1.1294 = V_material / dx^2, to 1e-4)
            "kernel_sum_scale": (2.0 * float(fluid.radius)) ** int(case.physics.dimension) / float(fluid.volume),
            "spacing": 2.0 * float(fluid.radius), "rest_density": float(fluid.rest_density),
            "wall_positions": np.asarray(walls.positions, dtype=np.float64) if walls is not None else np.zeros((0, 3)),
            "wall_volumes": np.asarray(walls.volumes, dtype=np.float64) if walls is not None else np.zeros(0)}
    _CASE_CACHE[case_path] = info
    return info


def kernel(distance: np.ndarray, info: dict) -> np.ndarray:
    q = distance / info["h"]
    one = np.clip(1.0 - q, 0.0, None)
    return info["kernel"] * one ** 6 * (q * ((35.0 / 3.0) * q + 6.0) + 1.0)


def kernel_gradient_scalar(distance: np.ndarray, info: dict) -> np.ndarray:
    """|grad W| along r_ij / r (helpers.glsl evaluate_kernel_gradient's scalar; negative)."""
    q = distance / info["h"]
    one = np.clip(1.0 - q, 0.0, None)
    return info["kernel_gradient"] * one ** 5 * (q * ((-280.0 / 3.0) * q + (-56.0 / 3.0)))


def pairs_within(points: np.ndarray, others: np.ndarray, radius: float) -> tuple:
    """(i, j, distance) of every pair with |points_i - others_j| < radius."""
    from scipy.spatial import cKDTree
    matrix = cKDTree(points).sparse_distance_matrix(cKDTree(others), radius, output_type="coo_matrix")
    return matrix.row, matrix.col, matrix.data


def kernel_sum(positions: np.ndarray, densities: np.ndarray, info: dict) -> np.ndarray:
    count = positions.shape[0]
    volumes = info["mass"] / densities
    total = volumes * kernel(np.zeros(count), info)                     # the self term (j = i)
    i, j, distance = pairs_within(positions, positions, info["h"])
    keep = i != j
    total += np.bincount(i[keep], weights=volumes[j[keep]] * kernel(distance[keep], info), minlength=count)
    if info["wall_positions"].shape[0]:
        i, j, distance = pairs_within(positions, info["wall_positions"], info["h"])
        total += np.bincount(i, weights=info["wall_volumes"][j] * kernel(distance, info), minlength=count)
    return total * info["kernel_sum_scale"]


def rms(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values ** 2))) if values.size else float("nan")


def series_window(directory: pathlib.Path, start: float, end: float, column: str) -> float:
    with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [float(row[column]) for row in rows if start + 1e-9 < float(row["time"]) <= end + 1e-6 and column in row]
    return float(np.mean(values)) if values else float("nan")


def measure_run(name: str, info: dict, window: tuple | None) -> dict:
    directory = LOG_ROOT / "hydrostatic" / name
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    final = np.load(directory / "final.npz")
    dimension = info["dimension"]
    dx = info["spacing"]
    positions = final["positions"].astype(np.float64)
    densities = final["densities"].astype(np.float64)
    pressures = final["pressures"].astype(np.float64)
    phi = final["wall_distance"].astype(np.float64)
    inside = phi >= 0.0
    unit = np.asarray(summary["gravity_unit"], dtype=np.float64)
    gravity = float(np.linalg.norm(summary["gravity"]))
    coordinate = positions @ unit
    ones = np.ones(coordinate.size)
    reference, _, _ = tait_reference(coordinate, ones, summary["rest_density"], gravity, summary["speed_of_sound"],
                                     summary["power"], float((1.0 / densities).sum()))
    error = pressures - reference
    error = error - error[inside].mean()
    e, s, p, layer = error[inside], coordinate[inside], pressures[inside], phi[inside] / dx
    slope, intercept = np.polyfit(s, e, 1)
    residual = e - (slope * s + intercept)
    positive, near = p > 0.0, layer < 5.0
    out = {"name": name, "run_id": summary.get("run_id"), "commit": summary.get("commit"), "time": summary.get("time"),
           "failed": summary.get("failed"), "case": summary.get("case"),
           "e_rms_final": rms(e), "e_max_final": float(np.abs(e).max()),
           "tilt_over_rho_g": float(slope / (densities.mean() * gravity)),
           "line_rms": rms(slope * s + intercept - (slope * s + intercept).mean()),
           "residual_rms": rms(residual), "residual_rms_positive": rms(residual[positive]),
           "residual_rms_nonpositive": rms(residual[~positive]),
           "residual_rms_positive_near": rms(residual[positive & near]),
           "residual_rms_nonpositive_near": rms(residual[~positive & near]),
           "residual_rms_positive_interior": rms(residual[positive & ~near]),
           "residual_rms_nonpositive_interior": rms(residual[~positive & ~near]),
           "residual_mean_first_layer_positive": float(residual[positive & (layer < 1.0)].mean())
           if (positive & (layer < 1.0)).any() else float("nan"),
           "positive_fraction": float(positive.mean()), "pressure_mean": float(p.mean()),
           "wall_distance_minimum_over_spacing": summary.get("wall_distance_minimum_over_spacing"),
           "ever_outside": summary.get("ever_outside"), "fluid_lost": summary.get("fluid_lost")}
    if out["wall_distance_minimum_over_spacing"] is None:
        # th552 / th553's summaries: the series' smallest phi / dx and the list of ids seen outside
        with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
            column = [float(row["wall_distance_minimum_over_spacing"]) for row in csv.DictReader(handle)]
        out["wall_distance_minimum_over_spacing"] = float(min(column))
    if out["ever_outside"] is None:
        out["ever_outside"] = len(summary.get("ever_outside_ids", []))
    # the window: th554's runs carry the own-volume window values; th552 / th553's series the initial-volume ones
    if "pressure_error_root_mean_square_window_mean" in summary:
        out["e_rms_window"] = summary["pressure_error_root_mean_square_window_mean"]
        out["e_max_window"] = summary["pressure_error_maximum_window_mean"]
        out["speed_maximum_inside_window"] = summary["speed_maximum_inside_window_mean"]
        out["speed_rms_inside_window"] = summary["speed_root_mean_square_inside_window_mean"]
        out["window"] = [summary["window_start"], summary["window_end"]]
        out["window_reference"] = "own volume (th554)"
    elif window is not None:
        out["e_rms_window"] = series_window(directory, *window, "pressure_error_root_mean_square")
        out["e_max_window"] = series_window(directory, *window, "pressure_error_maximum")
        out["speed_maximum_inside_window"] = series_window(directory, *window, "speed_maximum_inside")
        out["speed_rms_inside_window"] = series_window(directory, *window, "speed_root_mean_square_inside")
        out["window"] = list(window)
        out["window_reference"] = "initial volume (th552 / th553 series)"
    if "window_mean_speed" in final.files:
        speed = final["window_mean_speed"].astype(np.float64)[inside]
        for key, mask in (("positive_near", positive & near), ("positive_interior", positive & ~near),
                          ("nonpositive_near", ~positive & near), ("nonpositive_interior", ~positive & ~near)):
            out[f"window_speed_rms_{key}"] = rms(speed[mask])
    if "acceleration" in final.files:
        for key, values in (("final", final["acceleration"]), ("window", final["window_mean_acceleration"])):
            magnitude = np.linalg.norm(values.astype(np.float64)[inside], axis=1)
            out[f"acceleration_rms_{key}_positive"] = rms(magnitude[positive])
            out[f"acceleration_rms_{key}_nonpositive"] = rms(magnitude[~positive])
    sums = kernel_sum(positions, densities, info)
    out["kernel_sum_minimum"] = float(sums.min())
    out["near_surface"] = int((sums < 0.75).sum())
    from scipy.spatial import cKDTree
    tree = cKDTree(positions[:, :dimension])
    distance, _ = tree.query(positions[:, :dimension], k=2)
    out["nearest_minimum_over_spacing"] = float(distance[:, 1].min() / dx)
    if dimension == 2:
        counts = np.array([len(neighbours) - 1 for neighbours in tree.query_ball_point(positions[:, :2], 1.25 * dx)])
        out["six_neighbour_fraction"] = float((counts == 6).mean())
        away = phi >= 2.0 * dx
        out["six_neighbour_fraction_away_2dx"] = float((counts[away] == 6).mean())
    return out


def measure(arguments) -> int:
    info = case_info(arguments.case)
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    window = tuple(float(value) for value in arguments.window.split("-")) if arguments.window else None
    for name in arguments.run:
        record = measure_run(name, info, window)
        (out / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
        print(f"[hs1] {name}: e window {record.get('e_rms_window', float('nan')):.3f} / final {record['e_rms_final']:.3f}"
              f" Pa, tilt {record['tilt_over_rho_g']:+.3e}, residual p>0 {record['residual_rms_positive']:.3f} / "
              f"p<=0 {record['residual_rms_nonpositive']:.3f}, p>0 fraction {record['positive_fraction']:.3f}, "
              f"near_surface {record['near_surface']}, nearest {record['nearest_minimum_over_spacing']:.3f} dx, six "
              f"{record.get('six_neighbour_fraction', float('nan')):.3f}", flush=True)
    return 0


TABLE_ROWS = (
    ("e_rms_window", "e 均方根，窗口平均 (Pa)", "{:.3g}"),
    ("e_max_window", "e 最大绝对值，窗口平均 (Pa)", "{:.3g}"),
    ("e_rms_final", "e 均方根，末态 (Pa)", "{:.3g}"),
    ("tilt_over_rho_g", "倾斜 / ρ̄g", "{:+.2e}"),
    ("line_rms", "倾斜那条直线本身的均方根 (Pa)", "{:.3g}"),
    ("residual_rms", "剩余误差均方根：全体 (Pa)", "{:.3g}"),
    ("residual_rms_positive", "剩余误差均方根：p > 0 (Pa)", "{:.3g}"),
    ("residual_rms_nonpositive", "剩余误差均方根：p ≤ 0 (Pa)", "{:.3g}"),
    ("residual_rms_positive_near", "剩余误差均方根：p > 0、贴壁 5Δx 内 (Pa)", "{:.3g}"),
    ("residual_rms_nonpositive_near", "剩余误差均方根：p ≤ 0、贴壁 5Δx 内 (Pa)", "{:.3g}"),
    ("residual_rms_positive_interior", "剩余误差均方根：p > 0、离壁 ≥ 5Δx (Pa)", "{:.3g}"),
    ("residual_rms_nonpositive_interior", "剩余误差均方根：p ≤ 0、离壁 ≥ 5Δx (Pa)", "{:.3g}"),
    ("residual_mean_first_layer_positive", "第一层（离壁 < 1Δx）p > 0 处剩余误差的平均 (Pa)", "{:+.3g}"),
    ("window_speed_rms_positive_near", "窗口平均速度均方根：p > 0、贴壁 (m/s)", "{:.2e}"),
    ("window_speed_rms_positive_interior", "窗口平均速度均方根：p > 0、内部 (m/s)", "{:.2e}"),
    ("window_speed_rms_nonpositive_near", "窗口平均速度均方根：p ≤ 0、贴壁 (m/s)", "{:.2e}"),
    ("window_speed_rms_nonpositive_interior", "窗口平均速度均方根：p ≤ 0、内部 (m/s)", "{:.2e}"),
    ("speed_maximum_inside_window", "盒内最大速度，窗口平均 (m/s)", "{:.2e}"),
    ("speed_rms_inside_window", "均方根速度（盒内），窗口平均 (m/s)", "{:.2e}"),
    ("positive_fraction", "p > 0 的粒子比例", "{:.3f}"),
    ("pressure_mean", "平均压力 (Pa)", "{:+.0f}"),
    ("near_surface", "near_surface 的粒子数（核函数和 < 0.75）", "{:.0f}"),
    ("kernel_sum_minimum", "核函数和的最小值", "{:.4f}"),
    ("nearest_minimum_over_spacing", "最近邻距离的最小值 / Δx", "{:.3f}"),
    ("six_neighbour_fraction", "1.25Δx 内正好 6 个流体邻居的比例（全体）", "{:.3f}"),
    ("six_neighbour_fraction_away_2dx", "同上，离壁 ≥ 2Δx 的粒子", "{:.3f}"),
    ("wall_distance_minimum_over_spacing", "φ_min / Δx", "{:.3f}"),
    ("ever_outside", "到过盒外的粒子", "{:.0f}"),
    ("fluid_lost", "丢失的粒子", "{:.0f}"),
    ("acceleration_rms_final_positive", "加速度均方根，末态，p > 0 (m/s²)", "{:.2e}"),
    ("acceleration_rms_final_nonpositive", "加速度均方根，末态，p ≤ 0 (m/s²)", "{:.2e}"),
    ("acceleration_rms_window_positive", "加速度均方根，窗口平均，p > 0 (m/s²)", "{:.2e}"),
    ("acceleration_rms_window_nonpositive", "加速度均方根，窗口平均，p ≤ 0 (m/s²)", "{:.2e}"),
)


def table(arguments) -> int:
    directory = pathlib.Path(arguments.dir)
    groups = []
    for item in arguments.group:
        label, names = item.split("=", 1)
        records = [json.loads((directory / f"{name}.json").read_text(encoding="utf-8")) for name in names.split(",")]
        groups.append((label, records))
    lines = ["| 量 | " + " | ".join(f"{label}（{len(records)} 次）" for label, records in groups) + " |",
             "|---|" + "---|" * len(groups)]
    for key, title, form in TABLE_ROWS:
        cells = []
        for _, records in groups:
            values = np.array([record.get(key, np.nan) if record.get(key) is not None else np.nan for record in records],
                              dtype=np.float64)
            values = values[np.isfinite(values)]
            if not values.size:
                cells.append("—")
            elif values.size == 1:
                cells.append(form.format(values[0]))
            else:
                cells.append(f"{form.format(np.median(values))}（{form.format(values.min())} … {form.format(values.max())}）")
        if all(cell == "—" for cell in cells):
            continue
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines.append("")
    for label, records in groups:
        lines.append(f"- {label}: " + "，".join(f"{record['name']}（{record['run_id']}，t = {record['time']:.2f}"
                                               f"{'，窗口参考：' + record['window_reference'] if 'window_reference' in record else ''}）"
                                               for record in records))
    text = "\n".join(lines) + "\n"
    print(text)
    pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def b_rest(arguments) -> int:
    """b = h sum_j V_j grad W_ij on the case's initial state (fluid at rho0: V = m / rho0; the wall store's records with
    their volumes), for the fluid particles next to the bottom wall (away from the side walls by more than 2h) and the
    left wall likewise, by layer; the normal component is along the wall's inward normal."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    info = case_info(arguments.case)
    h, dx, dimension = info["h"], info["spacing"], info["dimension"]
    if arguments.final:
        # a run's final state instead of t = 0: V_j = m / rho_j with the stored densities
        final = np.load(LOG_ROOT / "hydrostatic" / arguments.final / "final.npz")
        positions = final["positions"].astype(np.float64)
        fluid_volumes = info["mass"] / final["densities"].astype(np.float64)
        volume = float(fluid_volumes.mean())
        arguments.case = f"{arguments.case}, the final state of {arguments.final}"
    else:
        case = load_case_v7((REPOSITORY_ROOT / arguments.case).resolve())
        positions = np.asarray(case.initial.positions, dtype=np.float64)
        volume = info["mass"] / info["rest_density"]
        fluid_volumes = np.full(positions.shape[0], volume)
    b = np.zeros_like(positions)
    for others, volumes in ((positions, fluid_volumes),
                            (info["wall_positions"], info["wall_volumes"])):
        i, j, distance = pairs_within(positions, others, h)
        keep = distance > 1e-12
        i, j, distance = i[keep], j[keep], distance[keep]
        # grad W_ij taken at r_i - r_j (pointing from j to i), as force.comp's position_difference_neighbor_to_self
        direction = (positions[i] - others[j]) / distance[:, None]
        weight = volumes[j] * kernel_gradient_scalar(distance, info)
        for axis in range(3):
            b[:, axis] += np.bincount(i, weights=weight * direction[:, axis], minlength=positions.shape[0])
    b *= h
    lower = positions[:, :dimension].min(axis=0) - 0.5 * dx
    upper = positions[:, :dimension].max(axis=0) + 0.5 * dx
    if arguments.final:
        summary = json.loads((LOG_ROOT / "hydrostatic" / arguments.final / "summary.json").read_text(encoding="utf-8"))
        lower = np.asarray(summary["box_lower"], dtype=np.float64)[:dimension]
        upper = np.asarray(summary["box_upper"], dtype=np.float64)[:dimension]
    lines = [f"b = h Σ_j V_j ∇W_ij ({'t = 0, ' if not arguments.final else ''}{arguments.case}): fluid V = m / ρ (mean {volume:.6e}), the wall store's "
             f"{info['wall_positions'].shape[0]} records with their volumes ({np.unique(np.round(info['wall_volumes'], 12))[:3]});"
             " normal = along the wall's inward normal (positive = away from the wall), tangential = along the wall",
             "", "| 壁 | 层（离壁 / Δx） | 粒子数 | 法向分量：平均 / 均方根 | 切向分量：平均 / 均方根 |", "|---|---|---|---|---|"]
    for wall, axis, other in (("底壁 (y−)", 1, 0), ("左壁 (x−)", 0, 1)):
        distance_to_wall = positions[:, axis] - lower[axis]
        away = (positions[:, other] - lower[other] > 2 * h) & (upper[other] - positions[:, other] > 2 * h)
        for layer in range(5):
            mask = away & (distance_to_wall >= layer * dx) & (distance_to_wall < (layer + 1) * dx)
            if not mask.any():
                continue
            normal, tangent = b[mask, axis], b[mask, other]
            lines.append(f"| {wall} | [{layer}, {layer + 1}) | {mask.sum()} | {normal.mean():+.3e} / {rms(normal):.3e} | "
                         f"{tangent.mean():+.3e} / {rms(tangent):.3e} |")
    interior = np.all((positions[:, :dimension] - lower > 2 * h) & (upper - positions[:, :dimension] > 2 * h), axis=1)
    lines.append(f"| （内部，离壁 > 2h） | — | {interior.sum()} | |b| 最大 {np.abs(b[interior, :dimension]).max():.3e} | |")
    text = "\n".join(lines) + "\n"
    print(text)
    pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def block(arguments) -> int:
    """4.5: round 11's quantities (geometry_p2_round11.block_runs) for the candidate's run and the baseline (round 10's
    default walls), and the sign of p next to the block's edges in the baseline's final state."""
    from experiment.wall_crossing import geometry_p2_round10 as round10
    lines = ["| 运行 | 到 t = 2 为止离墙最小距离 / Δx（出现在 t）；为负的采样时刻 | 历史（每 0.36 一个，从 t = 0.36 起） | 末状态：墙后；"
             "离墙不到 0.25Δx 的（块的棱线上 / 块的面上 / 盒壁旁），末状态的时刻 | t = 1.6–2.0 的速度：rms / 最大（√(gH)） | "
             "动能：t = 1 / t = 2 |", "|---|---|---|---|---|---|"]
    for label, directory, case in (("现状（第十轮的默认壁面）", pathlib.Path(arguments.baseline), arguments.baseline_case),
                                   ("候选", pathlib.Path(arguments.run), arguments.case)):
        with open(directory / "series.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        scale = round10.rest_scale(summary)
        moments = np.array([float(row["time"]) for row in rows])
        distance = np.array([float(row["wall_distance_minimum"]) for row in rows]) / 0.02
        early = moments <= 2.05
        tail = [row for row in rows if 1.6 - 1e-6 <= float(row["time"]) <= 2.05]
        speed_rms = float(np.sqrt(np.mean([float(row["speed_root_mean_square"]) ** 2 for row in tail]))) / scale
        peak = max(float(row["speed_maximum"]) for row in tail) / scale
        where = round10.nearest_particles(case, directory, 0.02, 0.08)
        history = "，".join(f"{value:+.2f}" for value in distance[early][2::3])
        energy = " / ".join(f"{round10.value_at(rows, 'kinetic_energy', moment):.2e}" for moment in (1.0, 2.0))
        lines.append(f"| {label} | {distance[early].min():+.3f}（t = {moments[early][distance[early].argmin()]:.2f}）；"
                     f"{int((distance[early] < 0).sum())} / {int(early.sum())} | {history} | {where['behind']}；"
                     f"{where['below_floor']}（{where['block_edges']} / {where['block_faces']} / {where['box']}），"
                     f"t = {summary['time']:.1f} | {speed_rms:.2e} / {peak:.2e} | {energy} |")
    # p next to the block's edges in the baseline's final state (the block: the cube of side 0.48 at the centre)
    final = np.load(pathlib.Path(arguments.baseline) / "final.npz")
    positions = final["positions"].astype(np.float64)
    pressure = final["pressures"].astype(np.float64)
    half = 0.24
    outside_cube = np.abs(positions) - half                        # > 0 on the outside of the cube along an axis
    beyond = (outside_cube > 0).sum(axis=1)
    edge_distance = np.sqrt(np.sum(np.clip(outside_cube, 0, None) ** 2, axis=1))
    for label, mask in (("块的棱旁（在两面之外、到棱 < h）", (beyond == 2) & (edge_distance < 0.08)),
                        ("块的面旁（在一面之外、到面 < h）", (beyond == 1) & (edge_distance < 0.08)),
                        ("全体", np.ones(pressure.size, dtype=bool))):
        lines.append(f"- 现状末态 {label}：{int(mask.sum())} 个粒子，p > 0 的比例 {np.mean(pressure[mask] > 0):.3f}，"
                     f"p 的平均 {pressure[mask].mean():+.0f} Pa（最小 {pressure[mask].min():+.0f}，最大 {pressure[mask].max():+.0f}）")
    text = "\n".join(lines) + "\n"
    print(text)
    pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def hexagon(arguments) -> int:
    """4.6: hydrostatic.py's last fifth (|v| max and rms over sqrt(g H)) against round 9's baselines."""
    lattice = {"max": 4.89e-03, "rms": 3.16e-04}            # round 9 P9.3: the lattice walls (phase 1 round 6, 2 runs)
    baselines = {"uniform": ("统一体积（第四轮 3 次的中位数）", 9.94e-03, 2.69e-04),
                 "relative": ("局部体积 + relative（第九轮 2 次的中位数，现在的默认）", 2.74e-03, 3.18e-04)}
    lines = ["| 设置 | 现状：最大 / rms（√(gH)）；对点阵 | 候选：最大 / rms；对点阵 | 候选 / 现状 |", "|---|---|---|---|"]
    for item in arguments.run:
        key, name = item.split("=", 1)
        summary = json.loads((LOG_ROOT / "hydrostatic" / name / "summary.json").read_text(encoding="utf-8"))
        last = summary["last_fifth"]
        maximum, root = last["speed_maximum_over_scale"], last["speed_root_mean_square_over_scale"]
        label, base_max, base_rms = baselines[key]
        lines.append(f"| {label} | {base_max:.2e} / {base_rms:.2e}；{base_max / lattice['max']:.2f} / "
                     f"{base_rms / lattice['rms']:.2f} | {maximum:.2e} / {root:.2e}；{maximum / lattice['max']:.2f} / "
                     f"{root / lattice['rms']:.2f} | {maximum / base_max:.2f} / {root / base_rms:.2f} |")
        lines.append(f"  - {name}: {summary.get('run_id')}, t = {summary.get('time')}, failed {summary.get('failed')}, "
                     f"fluid lost {summary.get('fluid_lost', summary.get('lost'))}")
    text = "\n".join(lines) + "\n"
    print(text)
    pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def window(arguments) -> int:
    """4.3: the window mean of e's rms (series.csv's pressure_error_root_mean_square: th554's own-volume definition for
    th554-style runs) over the given windows, per run."""
    spans = [tuple(float(value) for value in item.split("-")) for item in arguments.window]
    lines = ["| 运行 | " + " | ".join(f"e 均方根 {low:g}–{high:g} s (Pa)" for low, high in spans) + " |",
             "|---|" + "---|" * len(spans)]
    for name in arguments.run:
        directory = LOG_ROOT / "hydrostatic" / name
        values = [series_window(directory, low, high, "pressure_error_root_mean_square") for low, high in spans]
        lines.append(f"| {name} | " + " | ".join(f"{value:.3g}" for value in values) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if arguments.out:
        pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("measure")
    command.add_argument("--case", required=True)
    command.add_argument("--run", nargs="+", required=True)
    command.add_argument("--window", default=None, help="START-END for runs whose summary has no window values")
    command.add_argument("--out", required=True)
    command = commands.add_parser("table")
    command.add_argument("--dir", required=True)
    command.add_argument("--group", action="append", required=True)
    command.add_argument("--out", required=True)
    command = commands.add_parser("b-rest")
    command.add_argument("--case", required=True)
    command.add_argument("--final", default=None, help="a run name: its final state instead of t = 0")
    command.add_argument("--out", required=True)
    command = commands.add_parser("block")
    command.add_argument("--run", required=True)
    command.add_argument("--case", required=True)
    command.add_argument("--baseline", required=True)
    command.add_argument("--baseline-case", required=True)
    command.add_argument("--out", required=True)
    command = commands.add_parser("hexagon")
    command.add_argument("--run", nargs="+", required=True, help="KEY=NAME, KEY uniform | relative")
    command.add_argument("--out", required=True)
    command = commands.add_parser("window")
    command.add_argument("--run", nargs="+", required=True)
    command.add_argument("--window", action="append", required=True)
    command.add_argument("--out", default=None)
    arguments = parser.parse_args()
    return {"measure": measure, "table": table, "b-rest": b_rest, "block": block, "hexagon": hexagon,
            "window": window}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
