"""
cavity_accuracy.py - the 2-D lid-driven cavity at Re = 1000 as an accuracy comparison: our solver with crossing walls
(one card, two cards) and DualSPHysics v6.0, at the same particle spacings, against the benchmark of Marchi et al.
(2021), all three measured the same way.

The measurement is the one of the thesis' cavity data (vulkan-demo-wall-crossing, experiment/wall_crossing/
ch5_cavity2d.py; its modules experiment/validation/cavity_sampling.py, cavity_analysis.py, cavity_reference.py are
imported from that checkout, --analysis-tree): every snapshot of the last 20 time units is interpolated by MLS (linear
basis, Wendland C4 weight, support 5 spacings, weight x particle volume) at the two centre lines (1001 points each),
at the benchmark's 28 + 28 points and on a 401 x 401 field; the time average gives
    u_min, v_max, v_min     parabola through the 7 points around the discrete extremum of the centre-line profile
    psi_min                 stream function of the mean field (u integrated upward from the bottom wall), quadratic
                            surface over the 5 x 5 nodes around its minimum
    L2                      rms of (SPH - benchmark) at the 28 points of each line; relative L2 = that over the rms
                            of the benchmark's 28 values (the paper's table 4)
with standard errors std sqrt(tau_int / n) over the snapshots.

The unit square: ours = box face to box face (walls half a spacing outside the outermost fluid rows, L = 1 + dx);
DualSPHysics = the mDBC boundary planes x, z = 0 and 1 (half a spacing outside the outermost fluid rows, L = 1).

    reduce-ours           snapshots of one of our runs (experiment/validation/cavity_runner.py)  -> cache of reductions
    reduce-dualsphysics   Part files of a DualSPHysics run (through its PartVTK tool, CSV)        -> cache of reductions
    summary               one cache -> JSON (extrema, errors, profiles) + profile CSVs
    check-thesis          the summary of the thesis' own caches against its extrema.json (the tool reproduces them)
    table                 the JSONs -> one Markdown table
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

DEFAULT_ANALYSIS_TREE = "C:/Users/cchen/PycharmProjects/vulkan-demo-wall-crossing"
FIELD_NODES = 401
LINE_POINTS = 1001
CHUNK = 40000
AVERAGE_SPAN = 20.0
SUPPORT_IN_SPACINGS = 5.0          # our cavity cases: h = 5 dx = the kernel's support radius
EXTREMA_SEARCH = {"u_min": ("u", "min", (0.05, 0.45)), "v_max": ("v", "max", (0.05, 0.45)),
                  "v_min": ("v", "min", (0.60, 0.99))}
REFERENCE_POSITION = {"u_min": "y_at_u_min", "v_max": "x_at_v_max", "v_min": "x_at_v_min"}
SNAPSHOT_NAME = re.compile(r"t(\d{10})\.npz")


def thesis_modules(tree: str):
    """cavity_analysis, cavity_reference, cavity_sampling of the thesis' checkout."""
    if tree not in sys.path:
        sys.path.insert(0, tree)
    from experiment.validation import cavity_analysis, cavity_reference, cavity_sampling
    if pathlib.Path(cavity_sampling.__file__).resolve().parents[2] != pathlib.Path(tree).resolve():
        raise SystemExit(f"experiment resolved to {cavity_sampling.__file__}, not to {tree}")
    return cavity_analysis, cavity_reference, cavity_sampling


def reduction_points(length: float, reference_module) -> dict:
    """Points (coordinates centred on the cavity) of every quantity a snapshot is reduced to."""
    half = 0.5 * length
    nodes = np.linspace(0.0, 1.0, FIELD_NODES) * length - half
    field_x, field_y = np.meshgrid(nodes, nodes)                    # [row = y, column = x]
    along = np.linspace(0.0, 1.0, LINE_POINTS) * length - half
    reference = reference_module.marchi2021()
    return {"field": np.stack([field_x.ravel(), field_y.ravel()], axis=1),
            "line_u": np.stack([np.zeros(LINE_POINTS), along], axis=1),
            "line_v": np.stack([along, np.zeros(LINE_POINTS)], axis=1),
            "points_u": np.stack([np.zeros(28), reference["u"][0] * length - half], axis=1),
            "points_v": np.stack([reference["v"][0] * length - half, np.zeros(28)], axis=1)}


def reduce_particles(positions: np.ndarray, velocities: np.ndarray, volumes: np.ndarray, support: float,
                     points: dict, sampling) -> dict:
    """The MLS values at every point set (ch5_cavity2d.reduce_snapshot without its second grid)."""
    particles = sampling.ParticleSet(positions.astype(np.float64), velocities.astype(np.float64),
                                     volumes.astype(np.float64))
    tree = sampling.cKDTree(particles.positions)

    def interpolate(set_points: np.ndarray) -> tuple:
        count = set_points.shape[0]
        mls = np.empty((count, 2))
        neighbours = np.empty(count, dtype=np.int32)
        fallback = np.empty(count, dtype=bool)
        for start in range(0, count, CHUNK):
            chunk = slice(start, start + CHUNK)
            result = sampling.interpolate(particles, set_points[chunk], support, tree=tree)
            mls[chunk], neighbours[chunk], fallback[chunk] = result["mls"], result["neighbours"], result["mls_fallback"]
        return mls, neighbours, fallback

    field, field_neighbours, field_fallback = interpolate(points["field"])
    line_u, line_u_neighbours, line_u_fallback = interpolate(points["line_u"])
    line_v, line_v_neighbours, line_v_fallback = interpolate(points["line_v"])
    points_u, _, points_u_fallback = interpolate(points["points_u"])
    points_v, _, points_v_fallback = interpolate(points["points_v"])
    return {"field_u": field[:, 0].reshape(FIELD_NODES, FIELD_NODES),
            "field_v": field[:, 1].reshape(FIELD_NODES, FIELD_NODES),
            "field_neighbours": field_neighbours.reshape(FIELD_NODES, FIELD_NODES),
            "field_fallback": field_fallback.reshape(FIELD_NODES, FIELD_NODES),
            "line_u": line_u[:, 0], "line_v": line_v[:, 1],
            "line_neighbours_minimum": np.int64(min(line_u_neighbours.min(), line_v_neighbours.min())),
            "line_fallbacks": np.int64(line_u_fallback.sum() + line_v_fallback.sum()),
            "points_u": points_u[:, 0], "points_v": points_v[:, 1],
            "points_fallbacks": np.int64(points_u_fallback.sum() + points_v_fallback.sum()),
            "particles": np.int64(particles.positions.shape[0]),
            "mean_square_speed": np.float64((particles.velocities ** 2).sum(axis=1).mean())}


def save_reduction(target: pathlib.Path, reduced: dict, **extra) -> None:
    temporary = target.with_name(target.stem + ".partial.npz")
    np.savez(temporary, **reduced, **extra)
    temporary.replace(target)


# ----------------------------------------------------------------------------------------------- our runs
def _reduce_our_snapshot(job: tuple) -> str:
    path, target, spacing, support, dt, tree = job
    _, reference_module, sampling = thesis_modules(tree)
    length = 1.0 + spacing
    points = reduction_points(length, reference_module)
    with np.load(path) as archive:
        reduced = reduce_particles(archive["positions"], archive["velocities"], archive["volumes"], support, points,
                                   sampling)
    step = int(SNAPSHOT_NAME.fullmatch(pathlib.Path(path).name).group(1))
    save_reduction(pathlib.Path(target), reduced, step=np.int64(step), time=np.float64(step * dt))
    return f"t = {step * dt:.3f}"


def reduce_ours(arguments) -> int:
    run_directory = pathlib.Path(arguments.run_dir)
    cache = pathlib.Path(arguments.cache)
    cache.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run_directory / "meta.json").read_text(encoding="utf-8"))
    spacing, support, dt = float(meta["spacing"]), float(meta["support_radius"]), float(meta["dt"])
    if abs(support / spacing - SUPPORT_IN_SPACINGS) > 1e-9:
        raise SystemExit(f"support {support} is not {SUPPORT_IN_SPACINGS} spacings")
    snapshots = sorted(path for path in (run_directory / "snapshots").glob("t*.npz") if SNAPSHOT_NAME.fullmatch(path.name))
    last = int(snapshots[-1].stem[1:]) * dt
    jobs = [(str(path), str(cache / path.name), spacing, support, dt, arguments.analysis_tree) for path in snapshots
            if int(path.stem[1:]) * dt > last - AVERAGE_SPAN + 1e-9 and not (cache / path.name).exists()]
    print(f"[cavity] {run_directory.name}: {len(snapshots)} snapshots, last t = {last:.3f}, {len(jobs)} to reduce", flush=True)
    run_jobs(_reduce_our_snapshot, jobs, arguments.workers)
    (cache / "source.json").write_text(json.dumps({
        "code": "ours", "run_directory": str(run_directory), "spacing": spacing, "length": 1.0 + spacing,
        "support": support, "dt": dt, "slabs": meta.get("slabs"), "device_map": meta.get("device_map"),
        "git": meta.get("git"), "case": meta.get("case")}, indent=1, default=str), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------------------------- DualSPHysics
def _reduce_dualsphysics_part(job: tuple) -> str:
    part, data_directory, target, cells, partvtk, tree, allowed_missing = job
    _, reference_module, sampling = thesis_modules(tree)
    spacing = 1.0 / cells
    points = reduction_points(1.0, reference_module)
    with tempfile.TemporaryDirectory(prefix="cavity_part_") as scratch:
        prefix = pathlib.Path(scratch) / "fluid"
        completed = subprocess.run([partvtk, "-dirdata", data_directory, "-savecsv", str(prefix),
                                    "-onlytype:-all,+fluid", "-vars:-all,+vel,+rhop", f"-first:{part}", f"-last:{part}"],
                                   capture_output=True, text=True)
        csv_path = pathlib.Path(scratch) / f"fluid_{part:04d}.csv"
        if completed.returncode != 0 or not csv_path.exists():
            raise RuntimeError(f"PartVTK failed for part {part}: {completed.stdout[-400:]} {completed.stderr[-400:]}")
        with open(csv_path, encoding="utf-8", errors="replace") as handle:
            handle.readline()
            part_time = float(handle.readline().split(";")[0])
        rows = np.loadtxt(csv_path, delimiter=";", skiprows=4, usecols=(0, 2, 3, 5, 6))
    if not cells * cells - allowed_missing <= rows.shape[0] <= cells * cells:
        raise RuntimeError(f"part {part}: {rows.shape[0]} fluid particles, expected {cells * cells}")
    positions = rows[:, 0:2] - 0.5                   # x, z of [0, 1]^2 -> centred
    velocities = rows[:, 2:4]
    density = rows[:, 4]
    volumes = spacing * spacing * 1000.0 / density   # m / rho, m = rho0 dp^2
    reduced = reduce_particles(positions, velocities, volumes, SUPPORT_IN_SPACINGS * spacing, points, sampling)
    outside = int(((np.abs(positions) > 0.5).any(axis=1)).sum())
    save_reduction(pathlib.Path(target), reduced, step=np.int64(part), time=np.float64(part_time),
                   density_minimum=np.float64(density.min()), density_maximum=np.float64(density.max()),
                   density_mean=np.float64(density.mean()), outside_unit_square=np.int64(outside),
                   fluid_particles=np.int64(rows.shape[0]))
    return f"part {part}, t = {part_time:.3f}"


def reduce_dualsphysics(arguments) -> int:
    data_directory = pathlib.Path(arguments.data_dir)
    cache = pathlib.Path(arguments.cache)
    cache.mkdir(parents=True, exist_ok=True)
    parts = sorted(int(path.stem.split("_")[1]) for path in data_directory.glob("Part_????.bi4"))
    if not parts:
        raise SystemExit(f"no Part files in {data_directory}")
    last = parts[-1]
    first = last - int(round(AVERAGE_SPAN / arguments.time_out)) + 1
    jobs = [(part, str(data_directory), str(cache / f"t{part:010d}.npz"), arguments.cells, arguments.partvtk,
             arguments.analysis_tree, arguments.allow_missing) for part in range(first, last + 1)
            if not (cache / f"t{part:010d}.npz").exists()]
    print(f"[cavity] {data_directory}: parts 0..{last}, window parts {first}..{last}, {len(jobs)} to reduce", flush=True)
    run_jobs(_reduce_dualsphysics_part, jobs, arguments.workers)
    (cache / "source.json").write_text(json.dumps({
        "code": "DualSPHysics v6.0", "data_directory": str(data_directory), "spacing": 1.0 / arguments.cells,
        "length": 1.0, "support": SUPPORT_IN_SPACINGS / arguments.cells, "time_out": arguments.time_out,
        "label": arguments.label, "allowed_missing_fluid_particles": arguments.allow_missing}, indent=1),
        encoding="utf-8")
    return 0


def run_jobs(function, jobs: list, workers: int) -> None:
    started = time.perf_counter()
    if workers <= 1:
        for index, job in enumerate(jobs):
            print(f"  {index + 1}/{len(jobs)} {function(job)}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for index, text in enumerate(pool.map(function, jobs)):
                if (index + 1) % 16 == 0 or index + 1 == len(jobs):
                    print(f"  {index + 1}/{len(jobs)} {text}", flush=True)
    if jobs:
        print(f"[cavity] {len(jobs)} reductions in {time.perf_counter() - started:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------- summary
def deviation_percent(value: float, reference: float) -> float:
    return 100.0 * (abs(value) / abs(reference) - 1.0)


def summarise(files: list, spacing: float, length: float, modules) -> dict:
    """The quantities of ch5_cavity2d.export_run from a window of reductions (same formulas)."""
    analysis_module, reference_module, sampling = modules
    reference = reference_module.marchi2021()
    nodes = np.linspace(0.0, 1.0, FIELD_NODES)
    along = np.linspace(0.0, 1.0, LINE_POINTS)
    physical = nodes * length - 0.5 * length
    node_x, node_y = np.meshgrid(physical, physical)
    interior = (np.abs(node_x) < 0.3) & (np.abs(node_y) < 0.3)
    sum_u = np.zeros((FIELD_NODES, FIELD_NODES))
    sum_v = np.zeros((FIELD_NODES, FIELD_NODES))
    lines_u, lines_v, points_u, points_v, psi_series, times, speeds = [], [], [], [], [], [], []
    counters = {"line_fallbacks": 0, "points_fallbacks": 0, "line_neighbours_minimum": None}
    for path in files:
        with np.load(path) as cached:
            sum_u += cached["field_u"]
            sum_v += cached["field_v"]
            lines_u.append(cached["line_u"])
            lines_v.append(cached["line_v"])
            points_u.append(cached["points_u"])
            points_v.append(cached["points_v"])
            times.append(float(cached["time"]))
            if "mean_square_speed" in cached:
                speeds.append(float(cached["mean_square_speed"]))
            counters["line_fallbacks"] += int(cached["line_fallbacks"])
            counters["points_fallbacks"] += int(cached["points_fallbacks"])
            value = int(cached["line_neighbours_minimum"])
            counters["line_neighbours_minimum"] = value if counters["line_neighbours_minimum"] is None \
                else min(value, counters["line_neighbours_minimum"])
            psi_snapshot = sampling.stream_function(cached["field_u"], nodes)
            psi_series.append(sampling.refine_grid_minimum(nodes, nodes, np.where(interior, psi_snapshot, np.nan)))
    count = len(files)
    mean_u = sum_u / count
    psi = sampling.stream_function(mean_u, nodes)
    half_spacing = 0.5 * spacing * (1.0 - 1e-9)
    lines_u, lines_v = np.array(lines_u), np.array(lines_v)
    points_u, points_v = np.array(points_u), np.array(points_v)
    psi_series = np.array(psi_series)
    line_valid = np.minimum(along, 1.0 - along) * length >= half_spacing
    profile = {"u": lines_u.mean(axis=0), "v": lines_v.mean(axis=0)}
    statistics = {"u": analysis_module.window_statistics(lines_u), "v": analysis_module.window_statistics(lines_v)}
    extrema = {}
    half = count // 2
    for key, (line, kind, search) in EXTREMA_SEARCH.items():
        series_all = lines_u if line == "u" else lines_v
        values = np.where(line_valid, profile[line], np.nan)
        position, value = sampling.refine_extremum(along, values, kind, search=search)
        index = int(np.argmin(np.abs(along - position)))
        per_snapshot = np.array([sampling.refine_extremum(along, np.where(line_valid, series, np.nan), kind,
                                                          search=search) for series in series_all])
        position_statistics = analysis_module.window_statistics(per_snapshot[:, :1])
        halves = [sampling.refine_extremum(along, np.where(line_valid, part.mean(axis=0), np.nan), kind, search=search)[1]
                  for part in (series_all[:half], series_all[half:])]
        extrema[key] = {"value": value, "sem": float(statistics[line]["sem"][index]),
                        "position": position, "position_sem": float(position_statistics["sem"][0]),
                        "deviation_percent": deviation_percent(value, reference["extrema"][key][0]),
                        "first_half": halves[0], "second_half": halves[1],
                        "marchi2021": {"value": reference["extrema"][key][0],
                                       "position": reference["extrema"][REFERENCE_POSITION[key]][0]}}
    x_min, y_min, psi_min = sampling.refine_grid_minimum(nodes, nodes, np.where(interior, psi, np.nan))
    psi_statistics = analysis_module.window_statistics(psi_series)
    extrema["psi_min"] = {"value": psi_min, "sem": float(psi_statistics["sem"][2]), "x": x_min, "y": y_min,
                          "x_sem": float(psi_statistics["sem"][0]), "y_sem": float(psi_statistics["sem"][1]),
                          "deviation_percent": deviation_percent(psi_min, reference["extrema"]["psi_min"][0]),
                          "first_half": float(psi_series[:half, 2].mean()), "second_half": float(psi_series[half:, 2].mean()),
                          "marchi2021": {"value": reference["extrema"]["psi_min"][0],
                                         "x": reference["extrema"]["x_at_psi_min"][0],
                                         "y": reference["extrema"]["y_at_psi_min"][0]}}
    errors = {}
    for line, values in (("u", points_u), ("v", points_v)):
        point_statistics = analysis_module.window_statistics(values)
        error = point_statistics["mean"] - reference[line][1]
        errors[line] = {"L2": float(np.sqrt(np.mean(error ** 2))), "Linf": float(np.abs(error).max()),
                        "L2_relative": float(np.sqrt(np.mean(error ** 2)) / np.sqrt(np.mean(reference[line][1] ** 2))),
                        "Linf_at": float(reference[line][0][int(np.argmax(np.abs(error)))]),
                        "position": [float(value) for value in reference[line][0]],
                        "marchi2021": [float(value) for value in reference[line][1]],
                        "sph": [float(value) for value in point_statistics["mean"]],
                        "error": [float(value) for value in error],
                        "sem": [float(value) for value in point_statistics["sem"]]}
    return {"snapshots": count, "window": [min(times), max(times)], "spacing": spacing, "length": length,
            "extrema": extrema, "errors": errors, "checks": counters,
            "mean_square_speed": {"first_half": float(np.mean(speeds[:half])), "second_half": float(np.mean(speeds[half:]))}
            if speeds else None,
            "profiles": {"position": along.tolist(), "valid": line_valid.tolist(),
                         "u": profile["u"].tolist(), "v": profile["v"].tolist()}}


def window_files(cache: pathlib.Path) -> list:
    files = sorted(path for path in cache.glob("t*.npz") if SNAPSHOT_NAME.fullmatch(path.name))
    times = []
    for path in files:
        with np.load(path) as cached:
            times.append(float(cached["time"]))
    last = max(times)
    return [path for path, value in zip(files, times) if value > last - AVERAGE_SPAN + 1e-9]


def summary(arguments) -> int:
    cache = pathlib.Path(arguments.cache)
    source = json.loads((cache / "source.json").read_text(encoding="utf-8"))
    result = summarise(window_files(cache), float(source["spacing"]), float(source["length"]),
                       thesis_modules(arguments.analysis_tree))
    result["source"] = source
    result["name"] = arguments.name
    output = pathlib.Path(arguments.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_summary(arguments.name, result)
    return 0


def print_summary(name: str, result: dict) -> None:
    extrema, errors = result["extrema"], result["errors"]
    print(f"{name}: {result['snapshots']} snapshots, t = {result['window'][0]:.2f}-{result['window'][1]:.2f}")
    for key in ("psi_min", "u_min", "v_max", "v_min"):
        item = extrema[key]
        print(f"  {key:8s} {item['value']:+.6f} ({item['deviation_percent']:+.2f} %)  sem {item['sem']:.1e}  "
              f"halves {item['first_half']:+.6f} / {item['second_half']:+.6f}")
    print(f"  L2 u / v {errors['u']['L2']:.4f} / {errors['v']['L2']:.4f}   Linf {errors['u']['Linf']:.4f} at "
          f"{errors['u']['Linf_at']:.4f} / {errors['v']['Linf']:.4f} at {errors['v']['Linf_at']:.4f}")
    print(f"  checks {result['checks']}  mean |v|^2 halves {result['mean_square_speed']}")


def check_thesis(arguments) -> int:
    """The thesis' own reductions (its caches) through this file's summary, against its extrema.json."""
    tree = pathlib.Path(arguments.analysis_tree)
    published = json.loads((tree / "claude/thesis_data/ch5_cavity2d/extrema.json").read_text(encoding="utf-8"))["runs"]
    modules = thesis_modules(arguments.analysis_tree)
    worst = 0.0
    for name, resolution in (("n250", 250), ("n500", 500), ("n1000", 1000)):
        cache = tree / "logs/ch5_cavity2d/cache" / f"ch5_{name}"
        if not cache.exists():
            print(f"{name}: no cache at {cache}")
            continue
        spacing = 1.0 / resolution
        result = summarise(window_files(cache), spacing, 1.0 + spacing, modules)
        for key in ("u_min", "v_max", "v_min", "psi_min"):
            difference = result["extrema"][key]["value"] - published[name][key]["value"]
            worst = max(worst, abs(difference))
            print(f"{name} {key}: {result['extrema'][key]['value']:+.10f}, thesis {published[name][key]['value']:+.10f}, "
                  f"difference {difference:+.1e}")
        print(f"{name} L2 u / v: {result['errors']['u']['L2']:.4f} / {result['errors']['v']['L2']:.4f}, "
              f"window {result['window'][0]:.2f}-{result['window'][1]:.2f}, {result['snapshots']} snapshots")
        if arguments.out:
            result["name"] = f"ours, one card (thesis data), {resolution}^2"
            result["source"] = {"code": "ours", "cache": str(cache), "spacing": spacing, "length": 1.0 + spacing,
                                "slabs": 1}
            output = pathlib.Path(arguments.out) / f"ours_k1_n{resolution}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"largest difference from the thesis' extrema.json: {worst:.1e}")
    return 0


def relative_l2(errors: dict) -> float:
    """rms of the point-wise error over the rms of the benchmark (the paper's 'relative L2 error')."""
    return float(np.sqrt(np.mean(np.square(errors["error"]))) / np.sqrt(np.mean(np.square(errors["marchi2021"]))))


def table(arguments) -> int:
    rows = ["| run | window | psi_min | u_min | v_max | v_min | L2 u / v | relative L2 u / v (%) |",
            "|---|---|---|---|---|---|---|---|"]
    for path in arguments.json:
        result = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        extrema, errors = result["extrema"], result["errors"]
        cells = [f"{extrema[key]['value']:+.5f} ({extrema[key]['deviation_percent']:+.2f} %)"
                 for key in ("psi_min", "u_min", "v_max", "v_min")]
        rows.append(f"| {result.get('name', path)} | {result['window'][0]:.2f}-{result['window'][1]:.2f} | "
                    + " | ".join(cells) + f" | {errors['u']['L2']:.4f} / {errors['v']['L2']:.4f} | "
                    + " / ".join(f"{100.0 * relative_l2(errors[line]):.3f}" for line in ("u", "v")) + " |")
    print("\n".join(rows))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-tree", default=DEFAULT_ANALYSIS_TREE)
    commands = parser.add_subparsers(dest="command", required=True)
    ours = commands.add_parser("reduce-ours")
    ours.add_argument("--run-dir", required=True)
    ours.add_argument("--cache", required=True)
    ours.add_argument("--workers", type=int, default=4)
    dual = commands.add_parser("reduce-dualsphysics")
    dual.add_argument("--data-dir", required=True, help="the run's data directory (Part_????.bi4)")
    dual.add_argument("--cells", type=int, required=True)
    dual.add_argument("--cache", required=True)
    dual.add_argument("--partvtk", required=True, help="path of PartVTK_win64.exe")
    dual.add_argument("--time-out", type=float, default=0.18, help="the run's TimeOut")
    dual.add_argument("--label", default="")
    dual.add_argument("--workers", type=int, default=4)
    dual.add_argument("--allow-missing", type=int, default=0,
                      help="accept parts with up to this many fluid particles excluded by DualSPHysics (default: none)")
    one = commands.add_parser("summary")
    one.add_argument("--cache", required=True)
    one.add_argument("--name", required=True)
    one.add_argument("--out", required=True)
    thesis = commands.add_parser("check-thesis")
    thesis.add_argument("--out", default=None, help="directory for the one-card JSONs")
    many = commands.add_parser("table")
    many.add_argument("json", nargs="+")
    arguments = parser.parse_args()
    return {"reduce-ours": reduce_ours, "reduce-dualsphysics": reduce_dualsphysics, "summary": summary,
            "check-thesis": check_thesis, "table": table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
