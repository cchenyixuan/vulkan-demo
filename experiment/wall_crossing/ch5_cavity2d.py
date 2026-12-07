"""
ch5_cavity2d.py - data of the thesis figure of section 5.5.2 (2-D lid-driven cavity, Re = 1000, crossing walls):
the time-averaged velocity field with its stream function and the continuous centre-line profiles.

The four runs behind table 5.4 no longer hold their window snapshots (claude/cavity2d_thesis_data_report.md), so
the three resolutions are run again with the final implementation (the th554 build of v7-crossing-geometry-p2,
frozen checkout), the default crossing cases with the volume constraint off (cases/*_crossing_constraint_off).

    # one run, from the frozen checkout (the script is started by its path so that `experiment` is the frozen one)
    cd <frozen checkout> && WALL_CROSSING_LOG_ROOT=<head>/logs/ch5_cavity2d \
        <python> <head>/experiment/wall_crossing/ch5_cavity2d.py run --tree . --resolution 1000 --device 1 \
        --uuid ae137c668a40f5acaab90a83f7cda175
    # export, analysis JSON (old format), checks, tables (from the head checkout)
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cavity2d export --run ch5_n1000
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cavity2d finish

run: experiment/validation/cavity_runner.py through cavity_runner_entry (the frozen checkout's), as
experiment/wall_crossing/cavity_run.py starts it (release environment, heartbeat watchdog, resume after a failure,
the run record), with protocol settings that cavity_run.py does not pass:
  --sample-time 0.18    a sample every 0.18 time units (6,000 / 12,000 / 24,000 steps at 250^2 / 500^2 / 1000^2):
                        112 in the 20-unit window (the runner's default 0.2 gives 98-99 at 1000^2; the brief asks
                        for at least 100);
  --snapshot-time 0.18  a snapshot on every sample step from t_end - 20 on;
  --t-end 100.08        = 556 x 0.18, a sample step: the run stops there (when the steady test passed by then; else
                        at t_steady + 20, at most --t-max 120.08, the runner's own rule), so the analysis window
                        (t_last - 20, t_last] = [80.10, 100.08] and every sample in it has its snapshot (with
                        t_end = 100 the window would start at 79.92, a sample before the first snapshot at 80.10).
                        The runner refuses t_max < t_end + average_span, so t = 100 cannot be forced.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time

import numpy as np

HEAD_ROOT = pathlib.Path(__file__).resolve().parents[2]

CASES = {resolution: f"cases/lid_driven_cavity_2d_n{resolution}_xi0p001_eps0p0025_crossing_constraint_off/case.yaml"
         for resolution in (250, 500, 1000)}
SAMPLE_TIME = 0.18
T_END = 100.08            # 556 sample intervals
AVERAGE_SPAN = 20.0
T_MAX = 120.08            # the runner's minimum: t_end + average_span


# ----------------------------------------------------------------------------------------------- run
def run(arguments) -> int:
    """One run from the frozen checkout `--tree` (its runner, its solver, its run record)."""
    tree = pathlib.Path(arguments.tree).resolve()
    sys.path.insert(0, str(tree))
    from experiment.validation import cavity_campaign                         # the frozen checkout's
    from experiment.wall_crossing import cavity_run                           # noqa: E402
    from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun         # noqa: E402
    if pathlib.Path(cavity_run.__file__).resolve().parents[2] != tree:
        sys.exit(f"[ch5] experiment resolved to {cavity_run.__file__}, not to the frozen checkout {tree}")
    if "WALL_CROSSING_LOG_ROOT" not in os.environ:
        sys.exit("[ch5] set WALL_CROSSING_LOG_ROOT (the runs and runs.jsonl go there, not into the frozen checkout)")
    case = CASES[arguments.resolution]
    name = arguments.name or f"ch5_n{arguments.resolution}"
    environment = cavity_campaign.environment("release", "v7")
    environment["OPENBLAS_NUM_THREADS"] = "1"
    root = LOG_ROOT / "cavity"
    run_directory = root / name
    root.mkdir(parents=True, exist_ok=True)
    output_path = root / f"{name}.out"
    base_command = [sys.executable, "-m", "experiment.wall_crossing.cavity_runner_entry", "--solver", "v7",
                    "--expect", "release", "--slabs", "1", "--device-map", str(arguments.device),
                    "--require-uuid", arguments.uuid, "--case", case, "--run-dir", str(run_directory),
                    "--t-end", f"{T_END:g}", "--t-max", f"{T_MAX:g}", "--average-span", f"{AVERAGE_SPAN:g}",
                    "--sample-time", f"{SAMPLE_TIME:g}", "--snapshot-time", f"{SAMPLE_TIME:g}"]
    if arguments.max_steps is not None:
        base_command += ["--max-steps", str(arguments.max_steps)]
    exit_code = None
    with LoggedRun(kind="cavity", case=case, gpu_uuids=[arguments.uuid]) as record:
        record.extra.update({"name": name, "t_end": T_END, "tool": "experiment/wall_crossing/ch5_cavity2d.py run",
                             "frozen_tree": str(tree), "run_directory": f"cavity/{name}"})
        attempts = []
        run_directory.mkdir(parents=True, exist_ok=True)
        (run_directory / "launcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        for attempt in range(arguments.retries + 1):
            holds_run = (run_directory / "samples.jsonl").exists() \
                or (run_directory / "checkpoints" / "manifest.jsonl").exists()
            command = base_command + (["--resume"] if holds_run else [])
            exit_code, reason = cavity_run.run_segment(command, environment, output_path, run_directory)
            attempts.append({"attempt": attempt, "resumed": holds_run, "exit_code": exit_code, "reason": reason})
            print(f"[ch5] {name}: segment {attempt} ended with exit code {exit_code} ({reason})", flush=True)
            if exit_code == 0 or exit_code == cavity_run.INVARIANT_EXIT_CODE:
                break
            time.sleep(30)
        record.extra["segments"] = attempts
        if exit_code == 0:
            record.extra["status"] = "ok"
        elif exit_code == cavity_run.INVARIANT_EXIT_CODE:
            record.extra["status"] = "failed: invariant violation (runner exit code 3)"
        else:
            record.extra["status"] = f"failed: runner exit code {exit_code} after {len(attempts)} segment(s)"
        record.record["command"] = " ".join(base_command[1:])
    return 0 if exit_code == 0 else 1


# ----------------------------------------------------------------------------------------------- reduction
FIELD_NODES = 401             # the exported field: 401 x 401 nodes on [0, 1]^2 (mid frame), boundary nodes included
LINE_POINTS = 1001            # the exported centre lines
OLD_GRID_POINTS = 513         # cavity_analysis.GRID_POINTS (psi_min of the analysis JSON)
CHUNK = 40000                 # cavity_analysis.stream_function_minimum's chunk of grid points
LOG_ROOT = HEAD_ROOT / "logs" / "ch5_cavity2d"
OUT = HEAD_ROOT / "claude" / "thesis_data" / "ch5_cavity2d"
RUNS = {"ch5_n250": 250, "ch5_n500": 500, "ch5_n1000": 1000}
SNAPSHOT_NAME = re.compile(r"t(\d{10})\.npz")


def head_imports():
    """The analysis modules of this (head) checkout; experiment/validation/cavity_analysis.py, cavity_sampling.py,
    cavity_reference.py and experiment/wall_crossing/cavity_tables.py are the same as in the th554 build."""
    if str(HEAD_ROOT) not in sys.path:
        sys.path.insert(0, str(HEAD_ROOT))
    from experiment.validation import cavity_analysis, cavity_reference, cavity_sampling
    from experiment.wall_crossing import cavity_tables
    return cavity_analysis, cavity_reference, cavity_sampling, cavity_tables


def mid_frame(spacing: float) -> tuple[float, float]:
    """(L, half width) of the mid frame: the unit square spans the box faces, half a spacing outside the outermost
    fluid rows (L = 1 + dx); the solver's fluid lattice fills [-0.5, 0.5]^2, so x/L = (x_solver + L / 2) / L."""
    length = 1.0 + spacing
    return length, 0.5 * length


def reduction_points(spacing: float) -> dict:
    """Solver-coordinate points of every quantity a snapshot is reduced to."""
    _, reference_module, _, _ = head_imports()
    length, half = mid_frame(spacing)
    nodes = np.linspace(0.0, 1.0, FIELD_NODES) * length - half
    field_x, field_y = np.meshgrid(nodes, nodes)                    # [row = y, column = x]
    old_half = 0.5 + spacing                                         # exactly cavity_analysis.stream_function_minimum
    old_axis = np.linspace(-old_half, old_half, OLD_GRID_POINTS)
    old_x, old_y = np.meshgrid(old_axis, old_axis)
    along = np.linspace(0.0, 1.0, LINE_POINTS) * length - half
    reference = reference_module.marchi2021()
    return {
        "field": np.stack([field_x.ravel(), field_y.ravel()], axis=1),
        "old": np.stack([old_x.ravel(), old_y.ravel()], axis=1),
        # the centre lines x / L = 1/2 and y / L = 1/2 are the solver's x = 0 and y = 0
        "line_u": np.stack([np.zeros(LINE_POINTS), along], axis=1),
        "line_v": np.stack([along, np.zeros(LINE_POINTS)], axis=1),
        "points_u": np.stack([np.zeros(28), reference["u"][0] * length - half], axis=1),
        "points_v": np.stack([reference["v"][0] * length - half, np.zeros(28)], axis=1)}


def reduce_snapshot(path: pathlib.Path, spacing: float, support: float, points: dict) -> dict:
    """MLS (the analysis tool's interpolation: linear basis, Wendland C4 weight, support h, every particle of the
    snapshot - fluid and the wall store's rows) at every point set; the old grid exactly as
    cavity_analysis.stream_function_minimum evaluates it (same points, same chunks, u only)."""
    _, _, sampling, _ = head_imports()
    with np.load(path) as archive:
        particles = sampling.ParticleSet(archive["positions"].astype(np.float64),
                                         archive["velocities"].astype(np.float64),
                                         archive["volumes"].astype(np.float64))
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
    old, _, _ = interpolate(points["old"])
    line_u, line_u_neighbours, line_u_fallback = interpolate(points["line_u"])
    line_v, line_v_neighbours, line_v_fallback = interpolate(points["line_v"])
    points_u, _, points_u_fallback = interpolate(points["points_u"])
    points_v, _, points_v_fallback = interpolate(points["points_v"])
    return {"field_u": field[:, 0].reshape(FIELD_NODES, FIELD_NODES),
            "field_v": field[:, 1].reshape(FIELD_NODES, FIELD_NODES),
            "field_neighbours": field_neighbours.reshape(FIELD_NODES, FIELD_NODES),
            "field_fallback": field_fallback.reshape(FIELD_NODES, FIELD_NODES),
            "old_u": old[:, 0], "line_u": line_u[:, 0], "line_v": line_v[:, 1],
            "line_neighbours_minimum": np.int64(min(line_u_neighbours.min(), line_v_neighbours.min())),
            "line_fallbacks": np.int64(line_u_fallback.sum() + line_v_fallback.sum()),
            "points_u": points_u[:, 0], "points_v": points_v[:, 1],
            "points_fallbacks": np.int64(points_u_fallback.sum() + points_v_fallback.sum()),
            "particles": np.int64(particles.positions.shape[0])}


def launcher_alive(run_directory: pathlib.Path) -> bool:
    pid_path = run_directory / "launcher.pid"
    if not pid_path.exists():
        return False
    head_imports()
    from experiment.validation.cavity_runner import process_alive
    try:
        return bool(process_alive(int(pid_path.read_text(encoding="utf-8").split()[0])))
    except (ValueError, IndexError):
        return False


def process(arguments) -> int:
    """Reduce every snapshot of a run to logs/ch5_cavity2d/cache/<run>/t<step>.npz (float64). --follow: keep going
    while the run lives (a snapshot is reduced once it is renamed into place); --delete: delete a snapshot once its
    reduction is written (1000^2: C: holds about 6 GB; a resumed run rewrites the snapshots after its checkpoint, and a
    rewritten snapshot - another modification time - is reduced again)."""
    run_directory = LOG_ROOT / "cavity" / arguments.run
    cache_directory = LOG_ROOT / "cache" / arguments.run
    cache_directory.mkdir(parents=True, exist_ok=True)
    meta = None
    points = None
    while True:
        if meta is None and (run_directory / "meta.json").exists():
            meta = json.loads((run_directory / "meta.json").read_text(encoding="utf-8"))
            points = reduction_points(float(meta["spacing"]))
        worked = False
        finished = (run_directory / "result.json").exists() or not launcher_alive(run_directory)
        snapshots = sorted(path for path in (run_directory / "snapshots").glob("t*.npz")
                           if SNAPSHOT_NAME.fullmatch(path.name)) if meta is not None else []
        for path in snapshots:
            try:
                source_time = path.stat().st_mtime_ns
            except FileNotFoundError:
                continue
            target = cache_directory / path.name
            if target.exists():
                with np.load(target) as cached:
                    done = int(cached["source_mtime_ns"]) == source_time
                if done:
                    if arguments.delete:
                        path.unlink(missing_ok=True)
                    continue
            started = time.perf_counter()
            reduced = reduce_snapshot(path, float(meta["spacing"]), float(meta["support_radius"]), points)
            step = int(SNAPSHOT_NAME.fullmatch(path.name).group(1))
            temporary = cache_directory / (path.stem + ".partial.npz")
            np.savez(temporary, step=np.int64(step), time=np.float64(step * float(meta["dt"])),
                     source_mtime_ns=np.int64(source_time), **reduced)
            os.replace(temporary, target)
            if arguments.delete:
                path.unlink(missing_ok=True)
            worked = True
            print(f"[ch5 {time.strftime('%H:%M:%S')}] {arguments.run} t = {step * float(meta['dt']):.3f}: reduced in "
                  f"{time.perf_counter() - started:.1f} s{' (snapshot deleted)' if arguments.delete else ''}", flush=True)
        if not arguments.follow or (finished and not worked):
            break
        if not worked:
            time.sleep(15)
    return 0


# ----------------------------------------------------------------------------------------------- export
# the runs of table 5.4 (crossing walls); none holds its window snapshots any more
OLD_RUNS = {
    "n250_reflection_full_volume": {"resolution": 250, "implementation": "first_version", "volume_constraint": "on",
                                    "root": "logs/wall_crossing/cavity",
                                    "analysis": "claude/wall_crossing/cavity/analysis/n250_reflection_full_volume.json"},
    "n500_reflection_full_volume": {"resolution": 500, "implementation": "first_version", "volume_constraint": "on",
                                    "root": "logs/wall_crossing/cavity",
                                    "analysis": "claude/wall_crossing/cavity/analysis/n500_reflection_full_volume.json"},
    "n1000_complete_volume": {"resolution": 1000, "implementation": "first_version", "volume_constraint": "on",
                              "root": "logs/wall_crossing/cavity",
                              "analysis": "claude/wall_crossing/cavity/analysis/n1000_complete_volume.json"},
    # wall store report 11.5 (remote; its snapshots were deleted there after the analysis, report 9.3 / 11.5)
    "r5_n500": {"resolution": 500, "implementation": "final", "volume_constraint": "on",
                "root": "logs/wall_store/round5/remote/cavity", "analysis": None},
}
EXTREMA_SEARCH = {"u_min": ("u", "min", (0.05, 0.45)), "v_max": ("v", "max", (0.05, 0.45)),
                  "v_min": ("v", "min", (0.60, 0.99))}           # cavity_analysis.EXTREMA_SEARCH


def window_cache(cache_directory: pathlib.Path, dt: float, window) -> list:
    """The reductions of the snapshots inside the analysis window (the rule of stream_function_minimum)."""
    files = sorted(path for path in cache_directory.glob("t*.npz") if SNAPSHOT_NAME.fullmatch(path.name))
    return [path for path in files if window[0] - 1e-9 <= int(path.stem[1:]) * dt <= window[1] + 1e-9]


def cached_stream_function_minimum(cache_directory: pathlib.Path):
    """cavity_analysis.stream_function_minimum with the snapshots' MLS u on its 513^2 grid read from the reduction
    cache: the same values (same points, same interpolation) summed in the same order; the rest is that function's
    code unchanged."""
    analysis, _, sampling, _ = head_imports()

    def stream_function_minimum(run: dict, window: tuple) -> dict | None:
        spacing = run["spacing"]
        dt = float(run["meta"]["dt"])
        selected = window_cache(cache_directory, dt, window)
        if not selected:
            return None
        half = 0.5 + spacing
        axis = np.linspace(-half, half, analysis.GRID_POINTS)
        xx, yy = np.meshgrid(axis, axis)
        total = np.zeros(xx.size)
        for path in selected:
            with np.load(path) as cached:
                total += cached["old_u"]
        u_grid = (total / len(selected)).reshape(analysis.GRID_POINTS, analysis.GRID_POINTS)
        psi_physical = sampling.stream_function(u_grid, axis + half)
        interior = (np.abs(xx) < 0.3) & (np.abs(yy) < 0.3)
        masked = np.where(interior, psi_physical, np.nan)
        x_min, y_min, psi_min = sampling.refine_grid_minimum(axis, axis, masked)
        length = 1.0 + 2.0 * spacing
        return {"snapshots": len(selected), "psi_min_wall": psi_min / length,
                "x_wall": (x_min + half) / length, "y_wall": (y_min + half) / length,
                "psi_min_fluid": psi_min - float(np.interp(-0.5, axis, psi_physical[:, int(np.argmin(np.abs(axis - x_min)))])),
                "x_fluid": x_min + 0.5, "y_fluid": y_min + 0.5,
                "psi_top_max_abs": float(np.abs(psi_physical[-1]).max())}

    return stream_function_minimum


def deviation_percent(value: float, reference: float) -> float:
    return 100.0 * (abs(value) / abs(reference) - 1.0)


def write_csv(path: pathlib.Path, comment: str, header: list, rows: list) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        for line in comment.strip().splitlines():
            handle.write(f"# {line}\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def short_name(run_name: str) -> str:
    return run_name.replace("ch5_", "")


def export_run(name: str) -> dict:
    """Analysis JSON (old format), field, profiles, 28 points and the checks of one run."""
    analysis_module, reference_module, sampling, tables = head_imports()
    from scipy.interpolate import CubicSpline
    root = LOG_ROOT / "cavity"
    cache_directory = LOG_ROOT / "cache" / name
    original_stream_function_minimum = analysis_module.stream_function_minimum
    cached_function = cached_stream_function_minimum(cache_directory)
    analysis_module.stream_function_minimum = cached_function
    try:
        record = tables.analyse(name, root, OUT / "analysis", True)
    finally:
        analysis_module.stream_function_minimum = original_stream_function_minimum
    if record is None or record.get("failed") or not record.get("complete"):
        raise SystemExit(f"[ch5] {name}: no complete run to export ({None if record is None else record.get('error')})")
    # where the snapshots are still on disk (not deleted after the reduction), the analysis tool's own function on
    # them must give exactly what the cached one gave
    run_for_check = analysis_module.load_run(name, root)
    identical = None
    on_disk = window_cache(root / name / "snapshots", float(run_for_check["meta"]["dt"]), record["window"])
    if on_disk and len(on_disk) == len(window_cache(cache_directory, float(run_for_check["meta"]["dt"]), record["window"])):
        identical = (original_stream_function_minimum(run_for_check, tuple(record["window"]))
                     == cached_function(run_for_check, tuple(record["window"])))
    meta = json.loads((root / name / "meta.json").read_text(encoding="utf-8"))
    spacing, dt = float(meta["spacing"]), float(meta["dt"])
    length, _ = mid_frame(spacing)
    reference = reference_module.marchi2021()
    window = record["window"]
    selected = window_cache(cache_directory, dt, window)
    sample_steps = [row["step"] for row in (json.loads(line) for line in
                    (root / name / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line)
                    if window[0] - 1e-9 <= row["time"] <= window[1] + 1e-9]
    snapshot_steps = [int(path.stem[1:]) for path in selected]
    nodes = np.linspace(0.0, 1.0, FIELD_NODES)
    along = np.linspace(0.0, 1.0, LINE_POINTS)

    # ---- time averages over the window's snapshots, and the per-snapshot series behind the standard errors
    sum_u = np.zeros((FIELD_NODES, FIELD_NODES))
    sum_v = np.zeros((FIELD_NODES, FIELD_NODES))
    lines_u, lines_v, points_u, points_v, psi_series = [], [], [], [], []
    fallback_nodes = np.zeros((FIELD_NODES, FIELD_NODES), dtype=bool)
    neighbours_minimum = None
    counters = {"line_fallbacks": 0, "points_fallbacks": 0, "line_neighbours_minimum": None}
    physical = nodes * length - 0.5 * length
    node_x, node_y = np.meshgrid(physical, physical)
    interior = (np.abs(node_x) < 0.3) & (np.abs(node_y) < 0.3)        # the analysis tool's psi search region
    for path in selected:
        with np.load(path) as cached:
            sum_u += cached["field_u"]
            sum_v += cached["field_v"]
            lines_u.append(cached["line_u"])
            lines_v.append(cached["line_v"])
            points_u.append(cached["points_u"])
            points_v.append(cached["points_v"])
            fallback_nodes |= cached["field_fallback"]
            minimum = cached["field_neighbours"]
            neighbours_minimum = minimum.copy() if neighbours_minimum is None else np.minimum(neighbours_minimum, minimum)
            counters["line_fallbacks"] += int(cached["line_fallbacks"])
            counters["points_fallbacks"] += int(cached["points_fallbacks"])
            value = int(cached["line_neighbours_minimum"])
            counters["line_neighbours_minimum"] = value if counters["line_neighbours_minimum"] is None \
                else min(value, counters["line_neighbours_minimum"])
            psi_snapshot = sampling.stream_function(cached["field_u"], nodes)
            psi_series.append(sampling.refine_grid_minimum(nodes, nodes, np.where(interior, psi_snapshot, np.nan)))
    count = len(selected)
    mean_u, mean_v = sum_u / count, sum_v / count
    speed = np.sqrt(mean_u ** 2 + mean_v ** 2)
    psi = sampling.stream_function(mean_u, nodes)                     # psi = 0 on the bottom box face, upward
    distance_x = np.minimum(nodes, 1.0 - nodes) * length              # physical distance from the nearest face
    half_spacing = 0.5 * spacing * (1.0 - 1e-9)
    valid_axis = distance_x >= half_spacing
    valid = valid_axis[None, :] & valid_axis[:, None] & np.isfinite(mean_u) & np.isfinite(mean_v) & ~fallback_nodes
    lines_u, lines_v = np.array(lines_u), np.array(lines_v)
    points_u, points_v = np.array(points_u), np.array(points_v)
    psi_series = np.array(psi_series)                                 # (snapshots, 3): x, y, psi
    line_valid = np.minimum(along, 1.0 - along) * length >= half_spacing
    profile = {"u": lines_u.mean(axis=0), "v": lines_v.mean(axis=0)}
    statistics = {"u": analysis_module.window_statistics(lines_u), "v": analysis_module.window_statistics(lines_v)}

    # ---- field
    short = short_name(name)
    (OUT / "fields").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "fields" / f"{short}.npz", x=nodes.astype(np.float32), y=nodes.astype(np.float32),
             u=mean_u.astype(np.float32), v=mean_v.astype(np.float32), speed=speed.astype(np.float32),
             psi=psi.astype(np.float32), valid=valid)

    # ---- profiles (the box-face values are in profiles/box_face_values.csv, written by finish)
    for line, label in (("u", "u_at_x_half"), ("v", "v_at_y_half")):
        rows = [[f"{position:.4f}", f"{value:.8f}" if ok else "", int(ok)]
                for position, value, ok in zip(along, profile[line], line_valid)]
        coordinate = "y" if line == "u" else "x"
        write_csv(OUT / "profiles" / f"{short}_{label}.csv",
                  f"""{name}: time-averaged {line}/U on the {'vertical' if line == 'u' else 'horizontal'} centre line
({'x' if line == 'u' else 'y'} = 1/2), {LINE_POINTS} equally spaced points, position = {coordinate}/L (mid frame: L = 1 + dx = box face to box face).
MLS (linear basis, Wendland C4, support h) from every particle of each snapshot (fluid + walls), averaged over {count}
snapshots, t = {window[0]:.2f}-{window[1]:.2f}. valid = 0: closer than dx/2 to the box face (beyond the outermost fluid particle):
no value (the box-face values are in box_face_values.csv, not extrapolated).""",
                  ["position", "value", "valid"], rows)

    # ---- 28 points
    rows = []
    for line, coordinate_name, values in (("u", "y", points_u), ("v", "x", points_v)):
        point_statistics = analysis_module.window_statistics(values)
        for index in range(28):
            mean = float(point_statistics["mean"][index])
            rows.append([line, coordinate_name, f"{reference[line][0][index]:.7f}", f"{reference[line][1][index]:.10f}",
                         f"{mean:.8f}", f"{mean - reference[line][1][index]:+.8f}", f"{point_statistics['sem'][index]:.2e}"])
    write_csv(OUT / "points28" / f"{short}.csv",
              f"""{name}: the 28 + 28 points of Marchi et al. (2021) (u on x = 1/2, v on y = 1/2), mid frame (position / L,
L = 1 + dx). sph = time-averaged MLS at the point (same interpolation and snapshots as the field), error = sph - marchi2021
(units of U), sph_sem = std sqrt(tau_int / n) over the {count} snapshots, t = {window[0]:.2f}-{window[1]:.2f}.""",
              ["line", "coordinate_name", "position", "marchi2021", "sph", "error", "sph_sem"], rows)

    # ---- extrema: from the 1001-point profiles (value, position) and from the 401^2 field (psi; check of the lines)
    extrema = {}
    for key, (line, kind, search) in EXTREMA_SEARCH.items():
        values = np.where(line_valid, profile[line], np.nan)
        position, value = sampling.refine_extremum(along, values, kind, search=search)
        index = int(np.argmin(np.abs(along - position)))
        per_snapshot = np.array([sampling.refine_extremum(along, np.where(line_valid, series, np.nan), kind,
                                                          search=search)
                                 for series in (lines_u if line == "u" else lines_v)])
        position_statistics = analysis_module.window_statistics(per_snapshot[:, :1])
        field_line = mean_u[:, FIELD_NODES // 2] if line == "u" else mean_v[FIELD_NODES // 2, :]
        field_position, field_value = sampling.refine_extremum(nodes, np.where(valid_axis, field_line, np.nan), kind,
                                                               search=search)
        reference_key = {"u_min": "y_at_u_min", "v_max": "x_at_v_max", "v_min": "x_at_v_min"}[key]
        extrema[key] = {"value": value, "sem": float(statistics[line]["sem"][index]),
                        "position": position, "position_sem": float(position_statistics["sem"][0]),
                        "deviation_percent": deviation_percent(value, reference["extrema"][key][0]),
                        "field_value": field_value, "field_position": field_position,
                        "marchi2021": {"value": reference["extrema"][key][0],
                                       "position": reference["extrema"][reference_key][0]}}
    x_min, y_min, psi_min = sampling.refine_grid_minimum(nodes, nodes, np.where(interior, psi, np.nan))
    psi_statistics = analysis_module.window_statistics(psi_series)
    extrema["psi_min"] = {"value": psi_min, "sem": float(psi_statistics["sem"][2]), "x": x_min, "y": y_min,
                          "x_sem": float(psi_statistics["sem"][0]), "y_sem": float(psi_statistics["sem"][1]),
                          "deviation_percent": deviation_percent(psi_min, reference["extrema"]["psi_min"][0]),
                          "marchi2021": {"value": reference["extrema"]["psi_min"][0],
                                         "x": reference["extrema"]["x_at_psi_min"][0],
                                         "y": reference["extrema"]["y_at_psi_min"][0]}}

    # ---- checks against the analysis JSON
    json_extrema = record["extrema"]
    checks = {"snapshots": count, "samples_in_window": record["samples_in_window"],
              "snapshot_steps_equal_sample_steps": snapshot_steps == sample_steps,
              "cached_psi_identical_to_analysis_tool": identical}
    profile_against_json, points_against_json = {}, {}
    for line, values in (("u", points_u), ("v", points_v)):
        spline = CubicSpline(along[line_valid], profile[line][line_valid])
        from_profile = spline(reference[line][0]) - reference[line][1]
        json_error = np.array(record["profiles"][line]["error_mid"])
        profile_against_json[line] = float(np.abs(from_profile - json_error).max())
        points_against_json[line] = float(np.abs(values.mean(axis=0) - reference[line][1] - json_error).max())
    checks["profile_spline_vs_json_error_mid_max"] = profile_against_json
    checks["points28_vs_json_error_mid_max"] = points_against_json
    checks["field_vs_json"] = {}
    for key in ("u_min", "v_max", "v_min"):
        checks["field_vs_json"][key] = {
            "value_difference": extrema[key]["field_value"] - json_extrema[key]["value"],
            "position_difference": extrema[key]["field_position"] - json_extrema[key]["position_mid"],
            "profile_value_difference": extrema[key]["value"] - json_extrema[key]["value"],
            "profile_position_difference": extrema[key]["position"] - json_extrema[key]["position_mid"]}
    json_psi = json_extrema["psi_min"]
    checks["field_vs_json"]["psi_min"] = {"value_difference": psi_min - json_psi["value_mid"],
                                          "x_difference": x_min - json_psi["x_mid"],
                                          "y_difference": y_min - json_psi["y_mid"]}
    analysis_stream = cached_function(run_for_check, tuple(window))
    checks["analysis_tool_psi_top_max_abs_mid"] = analysis_stream["psi_top_max_abs"] / length   # its psi at the lid row
    checks["field"] = {"invalid_nodes": int((~valid).sum()), "fallback_nodes": int(fallback_nodes.sum()),
                       "interior_neighbours_minimum": int(neighbours_minimum[valid].min()),
                       "psi_box_faces_max_abs": {"top": float(np.abs(psi[-1]).max()),
                                                 "left": float(np.abs(psi[:, 0]).max()),
                                                 "right": float(np.abs(psi[:, -1]).max())},
                       "line_fallbacks": counters["line_fallbacks"], "points_fallbacks": counters["points_fallbacks"],
                       "line_neighbours_minimum": counters["line_neighbours_minimum"]}
    windows_path = root / name / "windows.jsonl"
    checks["steady_windows"] = [json.loads(line) for line in windows_path.read_text(encoding="utf-8").splitlines()
                                if line] if windows_path.exists() else []
    summary = {"name": name, "resolution": RUNS[name], "spacing": spacing, "window": window, "snapshots": count,
               "extrema": extrema, "checks": checks, "record": record}
    (LOG_ROOT / "export").mkdir(parents=True, exist_ok=True)
    (LOG_ROOT / "export" / f"{name}.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"[ch5] {name}: exported ({count} snapshots, window {window[0]:.2f}-{window[1]:.2f})", flush=True)
    return summary


def old_run_row(name: str, settings: dict) -> dict:
    """runs.csv row of one of the table 5.4 runs (from its analysis JSON, or its run directory for r5_n500)."""
    analysis_module, _, _, tables = head_imports()
    directory = HEAD_ROOT / settings["root"] / name
    snapshots = len([path for path in (directory / "snapshots").glob("t*.npz")]) if (directory / "snapshots").exists() else 0
    if settings["analysis"]:
        record = json.loads((HEAD_ROOT / settings["analysis"]).read_text(encoding="utf-8"))
        git = record.get("git") or {}
        return {"run": name, "commit": git.get("head", "?"), "window": record["window"],
                "samples": record["samples_in_window"], "t_steady_online": record["t_steady_online"],
                "t_steady_sliding": record["t_steady_sliding"], "wall_hours": record["wall_hours"],
                "diagnostics": record["diagnostics"], "failed": record["failed"], "snapshots_on_disk": snapshots}
    run = analysis_module.load_run(name, HEAD_ROOT / settings["root"])
    remote = json.loads((HEAD_ROOT / "logs/wall_store/round5/remote/r5_n500_analysis.json").read_text(encoding="utf-8"))
    git = run["meta"].get("git") or {}
    return {"run": name, "commit": str(git.get("head", git.get("commit", "?"))).split()[0], "window": remote["window"],
            "samples": remote["samples_in_window"], "t_steady_online": remote["t_steady_online"],
            "t_steady_sliding": remote["t_steady_sliding"],
            "wall_hours": sum(float(segment.get("wall_s", 0.0)) for segment in run["segments"]) / 3600.0,
            "diagnostics": tables.run_diagnostics(run),
            "failed": any(segment.get("status") != "complete" for segment in run["segments"]),
            "snapshots_on_disk": snapshots}


def finish(arguments) -> int:
    """runs.csv, extrema.json, profiles/box_face_values.csv, README.md, and the report tables
    (logs/ch5_cavity2d/finish.md) from the exported runs."""
    summaries = {}
    for name in RUNS:
        path = LOG_ROOT / "export" / f"{name}.json"
        if path.exists():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    if not summaries:
        print("[ch5] nothing exported yet")
        return 1
    # ---- runs.csv
    rows = []

    _, _, _, tables = head_imports()
    new_records = {}
    if (LOG_ROOT / "runs.jsonl").exists():
        for line in (LOG_ROOT / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                new_records.setdefault(entry.get("name"), []).append(entry["run_id"])

    def run_id_of(name: str, used: bool) -> str:
        if used:
            return ", ".join(new_records.get(name, ["?"]))
        if name == "r5_n500":
            return "remote (wall store round 5; no run record on this machine)"
        return tables.run_record_ids(name)

    def row_of(name, resolution, implementation, constraint, data, used):
        crossing = data["diagnostics"].get("crossing", {})
        steady_online = data["t_steady_online"]
        return [name, run_id_of(f"ch5_{name}" if used else name, used), resolution, data["commit"], implementation,
                constraint, f"{data['window'][0]:.4f}",
                f"{data['window'][1]:.4f}", data["samples"], data["snapshots_on_disk"] if not used else data["samples"],
                "" if steady_online is None else f"{steady_online:.2f}",
                "" if data["t_steady_sliding"] is None else f"{data['t_steady_sliding']:.2f}",
                f"{data['wall_hours']:.2f}", f"{crossing.get('wall_distance_minimum_over_spacing', float('nan')):.3f}",
                crossing.get("outside_box_maximum"), int(bool(data["failed"])), int(used)]

    for name, summary in summaries.items():
        record = summary["record"]
        data = {"commit": (record.get("git") or {}).get("head", "?"), "window": record["window"],
                "samples": record["samples_in_window"], "t_steady_online": record["t_steady_online"],
                "t_steady_sliding": record["t_steady_sliding"], "wall_hours": record["wall_hours"],
                "diagnostics": record["diagnostics"], "failed": record["failed"], "snapshots_on_disk": summary["snapshots"]}
        rows.append(row_of(short_name(name), summary["resolution"], "final", "off", data, True))
    for name, settings in OLD_RUNS.items():
        rows.append(row_of(name, settings["resolution"], settings["implementation"], settings["volume_constraint"],
                           old_run_row(name, settings), False))
    write_csv(OUT / "runs.csv", """Runs of the 2-D lid-driven cavity, Re = 1000, crossing walls. used_for_data = 1: the runs this directory's data come
from (rerun 2026-12-07, frozen checkout of the th554 build 8fc99303 of v7-crossing-geometry-p2); 0: the four runs of
thesis table 5.4, which no longer hold their window snapshots. window_snapshots: used runs = snapshots of the window
reduced into the data (one per sample; the 1000^2 ones deleted after the reduction); old runs = snapshots still on disk.
window: the analysis window (t_last - 20, t_last]; samples = samples in it (each used one has its snapshot).
t_steady_online: the runner's test (consecutive windows of 10.08 time units (56 samples; 50 x 0.2025 for the old runs),
relative change of the mean profile and of the mean kinetic energy < 1e-3); t_steady_sliding: the same test on sliding
10-unit windows (cavity_analysis). phi_min_over_dx: smallest fluid distance from the wall planes over the run (position
readbacks); outside_box_count: largest number of fluid particles outside the box at a readback. run_id: the run record
(logs/ch5_cavity2d/runs.jsonl for the new runs, logs/wall_crossing/runs.jsonl for the old ones; local, not in git).""",
              ["run", "run_id", "resolution", "commit", "implementation", "volume_constraint", "window_start", "window_end",
               "samples", "window_snapshots", "t_steady_online", "t_steady_sliding", "wall_hours", "phi_min_over_dx",
               "outside_box_count", "failed", "used_for_data"], rows)
    # ---- extrema.json
    extrema = {"frame": "mid: x/L, y/L in [0, 1], L = 1 + dx (box face to box face), velocities / U, psi / (U L)",
               "runs": {}}
    for name, summary in summaries.items():
        entry = summary["extrema"]
        extrema["runs"][short_name(name)] = {
            "window": summary["window"], "snapshots": summary["snapshots"],
            "u_min": {"value": entry["u_min"]["value"], "sem": entry["u_min"]["sem"], "y": entry["u_min"]["position"],
                      "y_sem": entry["u_min"]["position_sem"], "deviation_percent": entry["u_min"]["deviation_percent"]},
            "v_max": {"value": entry["v_max"]["value"], "sem": entry["v_max"]["sem"], "x": entry["v_max"]["position"],
                      "x_sem": entry["v_max"]["position_sem"], "deviation_percent": entry["v_max"]["deviation_percent"]},
            "v_min": {"value": entry["v_min"]["value"], "sem": entry["v_min"]["sem"], "x": entry["v_min"]["position"],
                      "x_sem": entry["v_min"]["position_sem"], "deviation_percent": entry["v_min"]["deviation_percent"]},
            "psi_min": {key: entry["psi_min"][key] for key in ("value", "sem", "x", "x_sem", "y", "y_sem",
                                                               "deviation_percent")}}
    first = next(iter(summaries.values()))["extrema"]
    extrema["marchi2021"] = {"u_min": first["u_min"]["marchi2021"], "v_max": first["v_max"]["marchi2021"],
                             "v_min": first["v_min"]["marchi2021"], "psi_min": first["psi_min"]["marchi2021"]}
    extrema["notes"] = ("u_min, v_max, v_min: parabola through 7 points around the discrete extremum of the time-averaged "
                        "1001-point centre-line profile (profiles/); psi_min: least-squares quadratic surface over the 5 x 5 "
                        "nodes around the grid minimum of psi on the 401^2 field (fields/), searched in |x - 1/2|, |y - 1/2| "
                        "< 0.3 m. sem = std sqrt(tau_int / n) over the snapshots of the window (values and positions taken per "
                        "snapshot). deviation_percent = 100 (|value| / |Marchi| - 1).")
    (OUT / "extrema.json").write_text(json.dumps(extrema, indent=1), encoding="utf-8", newline="\n")
    write_csv(OUT / "profiles" / "box_face_values.csv",
              "Velocity on the box faces at the ends of the two centre lines (the wall condition; not sampled, not "
              "extrapolated): the lid moves with u = U at y/L = 1, every other face is at rest.",
              ["line", "position", "value"], [["u_at_x_half", "0", "0"], ["u_at_x_half", "1", "1"],
                                              ["v_at_y_half", "0", "0"], ["v_at_y_half", "1", "0"]])
    # ---- report tables
    lines = ["# ch5_cavity2d tables (generated)", ""]
    lines += ["| run | window | snapshots | psi_min (mid) | u_min | v_max | v_min | L2 mid u / v |", "|---|---|---|---|---|---|---|---|"]
    for name, summary in summaries.items():
        record = summary["record"]
        psi = record["extrema"]["psi_min"]
        lines.append(f"| {short_name(name)} | {summary['window'][0]:.2f}-{summary['window'][1]:.2f} | {summary['snapshots']} | "
                     f"{psi['value_mid']:.5f} ({psi['deviation_mid_percent']:+.2f} %) | "
                     + " | ".join(f"{record['extrema'][key]['value']:.5f} ({record['extrema'][key]['deviation_percent']:+.2f} %)"
                                  for key in ("u_min", "v_max", "v_min"))
                     + f" | {record['errors']['mid_u']['L2']:.4f} / {record['errors']['mid_v']['L2']:.4f} |")
    lines += ["", "| run | 28 points: profile spline vs JSON error_mid, max (u / v) | direct MLS vs JSON (u / v) | field u_min / v_max / v_min value diff | position diff | psi value / x / y diff | cached psi identical |",
              "|---|---|---|---|---|---|---|"]
    for name, summary in summaries.items():
        checks = summary["checks"]
        field = checks["field_vs_json"]
        lines.append(f"| {short_name(name)} | {checks['profile_spline_vs_json_error_mid_max']['u']:.1e} / "
                     f"{checks['profile_spline_vs_json_error_mid_max']['v']:.1e} | {checks['points28_vs_json_error_mid_max']['u']:.1e} / "
                     f"{checks['points28_vs_json_error_mid_max']['v']:.1e} | "
                     + " / ".join(f"{field[key]['value_difference']:+.1e}" for key in ("u_min", "v_max", "v_min")) + " | "
                     + " / ".join(f"{field[key]['position_difference']:+.1e}" for key in ("u_min", "v_max", "v_min")) + " | "
                     + f"{field['psi_min']['value_difference']:+.1e} / {field['psi_min']['x_difference']:+.1e} / "
                     f"{field['psi_min']['y_difference']:+.1e} | {checks['cached_psi_identical_to_analysis_tool']} |")
    lines += ["", "| run | profile-based extrema - JSON: value (u_min / v_max / v_min) | position |", "|---|---|---|"]
    for name, summary in summaries.items():
        field = summary["checks"]["field_vs_json"]
        lines.append(f"| {short_name(name)} | " + " / ".join(f"{field[key]['profile_value_difference']:+.1e}" for key in ("u_min", "v_max", "v_min"))
                     + " | " + " / ".join(f"{field[key]['profile_position_difference']:+.1e}" for key in ("u_min", "v_max", "v_min")) + " |")
    lines += ["", "| run | field: invalid nodes | fallback nodes | interior neighbours min | psi max abs top / left / right | line / point fallbacks |", "|---|---|---|---|---|---|"]
    for name, summary in summaries.items():
        field = summary["checks"]["field"]
        faces = field["psi_box_faces_max_abs"]
        lines.append(f"| {short_name(name)} | {field['invalid_nodes']} | {field['fallback_nodes']} | {field['interior_neighbours_minimum']} | "
                     f"{faces['top']:.1e} / {faces['left']:.1e} / {faces['right']:.1e} "
                     f"(analysis tool, lid row: {summary['checks'].get('analysis_tool_psi_top_max_abs_mid', float('nan')):.1e}) | "
                     f"{field['line_fallbacks']} / {field['points_fallbacks']} |")
    lines += ["", "| run | steady windows (end time: profile change / KE change) |", "|---|---|"]
    for name, summary in summaries.items():
        windows = summary["checks"]["steady_windows"]
        lines.append(f"| {short_name(name)} | " + "; ".join(f"{row['time']:.2f}: {row['profile_change']:.1e} / {row['kinetic_energy_change']:.1e}"
                                                             for row in windows[-4:]) + " |")
    # ---- against the first version
    lines += ["", "| resolution | quantity | new (final, constraint off) | first version | new - first |", "|---|---|---|---|---|"]
    for name, summary in summaries.items():
        resolution = summary["resolution"]
        old_name = next((key for key, value in OLD_RUNS.items()
                         if value["resolution"] == resolution and value["implementation"] == "first_version"), None)
        if old_name is None:
            continue
        old = json.loads((HEAD_ROOT / OLD_RUNS[old_name]["analysis"]).read_text(encoding="utf-8"))
        new = summary["record"]
        pairs = [("psi_min (mid) deviation %", new["extrema"]["psi_min"]["deviation_mid_percent"],
                  old["extrema"]["psi_min"]["deviation_mid_percent"], "pp")]
        for key in ("u_min", "v_max", "v_min"):
            pairs.append((f"{key} deviation %", new["extrema"][key]["deviation_percent"],
                          old["extrema"][key]["deviation_percent"], "pp"))
        for line in ("u", "v"):
            pairs.append((f"L2 mid {line}", new["errors"][f"mid_{line}"]["L2"], old["errors"][f"mid_{line}"]["L2"], "U"))
        for label, value_new, value_old, unit in pairs:
            precision = ".3f" if unit == "pp" else ".5f"
            lines.append(f"| {resolution}² | {label} | {value_new:{precision}} | {value_old:{precision}} | "
                         f"{value_new - value_old:+{precision}} {unit} |")
    (LOG_ROOT / "finish.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("finish", help="runs.csv, extrema.json, box-face values and the report tables")
    export_parser = commands.add_parser("export", help="analysis JSON, field, profiles, 28 points of a run")
    export_parser.add_argument("--run", required=True, choices=sorted(RUNS))
    process_parser = commands.add_parser("process", help="reduce a run's snapshots (cache under logs/ch5_cavity2d)")
    process_parser.add_argument("--run", required=True, choices=sorted(RUNS))
    process_parser.add_argument("--follow", action="store_true", help="keep going while the run lives")
    process_parser.add_argument("--delete", action="store_true", help="delete each snapshot once reduced")
    run_parser = commands.add_parser("run", help="one run from the frozen checkout")
    run_parser.add_argument("--tree", required=True, help="the frozen checkout (th554 build)")
    run_parser.add_argument("--resolution", type=int, required=True, choices=sorted(CASES))
    run_parser.add_argument("--name", default=None, help="run directory name (default ch5_n<resolution>)")
    run_parser.add_argument("--device", type=int, required=True, help="v7 device index (discrete-first order)")
    run_parser.add_argument("--uuid", required=True, help="Vulkan deviceUUID the device must have")
    run_parser.add_argument("--retries", type=int, default=3)
    run_parser.add_argument("--max-steps", type=int, default=None, help="a pilot: stop after this many steps")
    arguments = parser.parse_args()
    if arguments.command == "run":
        return run(arguments)
    if arguments.command == "process":
        return process(arguments)
    if arguments.command == "export":
        export_run(arguments.run)
        return 0
    if arguments.command == "finish":
        return finish(arguments)
    return 1


if __name__ == "__main__":
    sys.exit(main())
