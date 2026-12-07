"""
ch5_cube.py - data of the new figure of thesis chapter 5 section 5.5.3 (3-D lid-driven cavity, Re = 1000, crossing
walls): every level's centre-line profiles and extrema on the steady windows of claude/wall_store_report.md section 16
(the windows of claude/wall_store/thesis/table_levels.csv and extrema_convergence.csv), and N = 280's mid-plane field.
Export only: nothing is run, no solver code is touched.

    python -m experiment.wall_crossing.ch5_cube levels [--sizes 100,140,170,200,280]
    python -m experiment.wall_crossing.ch5_cube field
    python -m experiment.wall_crossing.ch5_cube finish

Frame (mid, as the existing material): position = (coordinate - box face) / L, L = the box-face distance = 1 + dx; lid
= the face y = 1 moving in +x; z spanwise; velocity / U.

levels: per level the window's tube records (cavity3d_round10_analysis.level_samples, i.e. exactly the records of
  table_levels.csv), then
  - profiles u(y) on (1/2, y, 1/2) and v(x) on (x, 1/2, 1/2) every dx / 8: quadratic MLS (Wendland C4, support h = 4 dx,
    weight W V_j) of each record's tube particles plus the case's wall particles, the records averaged - the method of
    centreline_profiles.csv (cavity3d_round9.fine_profiles, which samples every dx / 2); valid only up to the outermost
    fluid lattice row (half a spacing from the box face), no extrapolation;
  - extrema by the direct fit of report 15.2 on the pooled window (cavity3d_round9.extrema_of, method "fit": the values
    of table_levels.csv), per-record direct fits for the standard error, and the extrema of the mean profile.
  Written: claude/thesis_data/ch5_cube/profiles/ and logs/ch5_cube/levels/n<N>.json.
field: logs/wall_store/round10/box_run/L280/final.npz (else the checkpoint c0000598000.npz, else round 9's
  L200_cont/final.npz) cut at z = L/2: linear MLS (the analysis tool's interpolation: Wendland C4, support h, fluid and
  wall particles) on 401 x 401 nodes, written to field/midplane_n280.npz (or n200).
finish: extrema.csv, box_face_values.csv, the reference points and logs/ch5_cube/finish.md (the report's tables).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np

from experiment.wall_crossing import cavity3d_extrema as extrema_methods
from experiment.wall_crossing import cavity3d_round10_analysis as round10_analysis
from experiment.wall_crossing.cavity3d_benchmark import SEARCH, parabola_extremum
from experiment.wall_crossing.cavity3d_round9 import METHOD, deviation, extrema_of, reference

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch5_cube"
LOG = REPOSITORY_ROOT / "logs" / "ch5_cube"
THESIS = REPOSITORY_ROOT / "claude" / "wall_store" / "thesis"
SIZES = (100, 140, 170, 200, 280)
EXTREMA = ("u_min", "v_max", "v_min")
LINES = {"vertical": {"along": 1, "component": 0, "name": "u_on_vertical_line", "symbol": "u/U at (x, z) = (1/2, 1/2)",
                      "coordinate": "y"},
         "horizontal": {"along": 0, "component": 1, "name": "v_on_horizontal_line",
                        "symbol": "v/U at (y, z) = (1/2, 1/2)", "coordinate": "x"}}
PROFILE_SUBDIVISIONS = 8           # points per particle spacing (dx / 8)
SUPPORT_SPACINGS = 4.0             # h / dx of the round 9 / 10 cases
WALL_TUBE_SUPPORTS = 1.6           # the wall particles kept near the centre lines (cavity3d_round10_analysis)
FIELD_NODES = 401
FIELD_ROWS_PER_CHUNK = 16
ROUND9 = REPOSITORY_ROOT / "logs" / "wall_store" / "round9"
ROUND10 = REPOSITORY_ROOT / "logs" / "wall_store" / "round10"
FIELD_SOURCES = ((280, ROUND10 / "box_run" / "L280" / "final.npz"),
                 (280, ROUND10 / "box_run" / "L280" / "checkpoints" / "c0000598000.npz"),
                 (200, ROUND9 / "box_run" / "L200_cont" / "final.npz"))
RUN_SUMMARY = {280: ROUND10 / "box_run" / "L280" / "summary.json",
               200: ROUND9 / "box_run" / "L200_cont" / "summary.json"}
STEADY_TEXT = {100: "N = 100 long run's plateau (accumulated time t >= 44)",
               140: "result window (level time >= 12.46; its state was deleted, no continuation)",
               170: "continuation, level time > 12.36", 200: "continuation, level time > 12.25",
               280: "last 4 units of level time at the steadiness stop (L280.stop)"}
RUN_DIRECTORY = {100: "logs/wall_store/round9/box_run/L100_long", 140: "logs/wall_store/round9/remote/box_run/L140",
                 170: "logs/wall_store/round9/remote/box_run/L170_cont", 200: "logs/wall_store/round9/box_run/L200_cont",
                 280: "logs/wall_store/round10/box_run/L280"}


def case_of(size: int) -> pathlib.Path:
    return REPOSITORY_ROOT / f"cases/cavity3d_re1000_n{size}_hdx4_crossing/case.yaml"


def profile_coordinates(size: int) -> np.ndarray:
    intervals = PROFILE_SUBDIVISIONS * (size + 1)          # dx / L = 1 / (N + 1) in the mid frame
    return np.arange(intervals + 1) / intervals


def fluid_reach(size: int) -> float:
    """The outermost fluid lattice row's distance from the box face, normalised: half a spacing / L."""
    return 0.5 / (size + 1)


def wall_particles(size: int, volume: float, tube: float | None) -> tuple:
    """The case's wall and lid particles (positions, volumes, velocities); with tube, only those within tube of a
    centre line in two coordinates (cavity3d_round10_analysis.level_steady_values)."""
    walls = extrema_methods.boundary_particles(case_of(size), volume)
    if tube is None:
        return walls
    return tuple(array[(np.abs(walls[0]) <= tube).sum(axis=1) >= 2] for array in walls)


def write_csv(path: pathlib.Path, comments: list, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        for line in comments:
            handle.write(f"# {line}\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------------------------------------------------------------
# levels
# ---------------------------------------------------------------------------------------------------------------------

def level(size: int) -> dict:
    began = time.time()
    data = reference()
    samples = round10_analysis.level_samples(size)
    lower, upper = extrema_methods.box_of(size)
    support = SUPPORT_SPACINGS / size
    volume = float(np.median(samples[-1]["volumes"]))
    walls = wall_particles(size, volume, WALL_TUBE_SUPPORTS * support)
    coordinate = profile_coordinates(size)
    reach = fluid_reach(size)
    valid = (coordinate >= reach - 1e-12) & (coordinate <= 1.0 - reach + 1e-12)
    out = {"size": size, "records": len(samples), "run": RUN_DIRECTORY[size], "window_rule": STEADY_TEXT[size],
           "time": [min(sample["time"] for sample in samples), max(sample["time"] for sample in samples)],
           "level_time": [min(sample["level_time"] for sample in samples),
                          max(sample["level_time"] for sample in samples)],
           "record_times": [sample["time"] for sample in samples],
           "record_level_times": [sample["level_time"] for sample in samples],
           "windows": round10_analysis.window_count(samples), "support": support, "wall_particles": int(walls[0].shape[0]),
           "wall_volume": volume, "profiles": {}, "extrema": {}}
    # profiles: quadratic MLS of every record (tube fluid + walls), averaged
    for line, specification in LINES.items():
        points = extrema_methods.line_points(lower, upper, specification["along"], coordinate)
        per_record = []
        for sample in samples:
            positions = np.concatenate([sample["positions"], walls[0]])
            volumes = np.concatenate([sample["volumes"], walls[1]])
            values = np.concatenate([sample["velocities"][:, specification["component"]],
                                     walls[2][:, specification["component"]]])
            per_record.append(extrema_methods.moving_least_squares(positions, volumes, values, points, support, 2))
        per_record = np.array(per_record)
        mean = np.nanmean(per_record, axis=0)
        sem = np.nanstd(per_record, axis=0, ddof=1) / np.sqrt(np.isfinite(per_record).sum(axis=0))
        out["profiles"][line] = {"coordinate": coordinate.tolist(), "value": mean.tolist(), "sem": sem.tolist(),
                                 "valid": valid.tolist(),
                                 "nan_points_valid": int((~np.isfinite(mean) & valid).sum())}
    # extrema: the direct fit of the pooled window (= table_levels.csv), per-record fits, the mean profile's extrema
    methods = extrema_of(samples, lower, upper, size, support)
    spacing = float(upper[0] - lower[0]) / (size + 1)
    for quantity in EXTREMA:
        line, _along, component, kind, _transverse = extrema_methods.specification(quantity)
        fit = methods[quantity][METHOD]
        reference_value = data["extrema"][quantity]["value"]
        records = []
        for sample in samples:
            prepared = [{"positions": sample["positions"], "volumes": sample["volumes"],
                         "values": sample["velocities"][:, component]}]
            records.append(extrema_methods.method_fit(prepared, lower, upper, spacing, quantity,
                                                      extrema_methods.FIT_WINDOWS[quantity], fit["position"]))
        record_values = np.array([record["value"] for record in records])
        record_positions = np.array([record["position"] for record in records])
        profile_position, profile_value = parabola_extremum(coordinate, np.array(out["profiles"][line]["value"]), kind,
                                                            SEARCH[quantity][3])
        out["extrema"][quantity] = {
            "value": fit["value"], "position": fit["position"], "points": fit["points"], "at_edge": fit["at_edge"],
            "deviation_percent": 100.0 * deviation(fit["value"], reference_value),
            "record_values": record_values.tolist(), "record_positions": record_positions.tolist(),
            "sem": float(record_values.std(ddof=1) / np.sqrt(record_values.size)),
            "position_sem": float(record_positions.std(ddof=1) / np.sqrt(record_positions.size)),
            "records_at_edge": int(sum(record["at_edge"] for record in records)),
            "quadratic_mls": methods[quantity]["quadratic"], "linear_mls": methods[quantity]["linear"],
            "profile_value": profile_value, "profile_position": profile_position,
            "profile_deviation_percent": 100.0 * deviation(profile_value, reference_value),
            "reference_value": reference_value, "reference_position": data["extrema"][quantity]["position"]}
    out["seconds"] = time.time() - began
    return out


def write_profiles(result: dict) -> None:
    size = result["size"]
    for line, specification in LINES.items():
        profile = result["profiles"][line]
        rows = [[f"{position:.6f}", f"{value:.7f}" if valid else "", int(valid)]
                for position, value, valid in zip(profile["coordinate"], profile["value"], profile["valid"])]
        comments = [
            f"N = {size}: time-averaged {specification['symbol']}, position = {specification['coordinate']}/L (mid frame: "
            f"L = 1 + dx = box face to box face),",
            f"{len(rows)} points every dx/8. Quadratic MLS (Wendland C4, support h = 4 dx, weight W V_j) of the tube "
            f"particles plus the case's wall particles, per record,",
            f"averaged over the {result['records']} records of the steady window (t = {result['time'][0]:.2f}-"
            f"{result['time'][1]:.2f}, level time {result['level_time'][0]:.2f}-{result['level_time'][1]:.2f}; "
            f"{result['window_rule']}).",
            "valid = 0: closer than dx/2 to the box face (beyond the outermost fluid row); no value, no extrapolation. "
            "Box-face values: box_face_values.csv."]
        write_csv(OUT / "profiles" / f"n{size}_{specification['name']}.csv", comments, ["position", "value", "valid"],
                  rows)


def levels_main(arguments) -> int:
    sizes = [int(item) for item in arguments.sizes.split(",")] if arguments.sizes else list(SIZES)
    (LOG / "levels").mkdir(parents=True, exist_ok=True)
    for size in sizes:
        result = level(size)
        write_profiles(result)
        (LOG / "levels" / f"n{size}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"[ch5_cube] N = {size}: {result['records']} records, t {result['time'][0]:.2f}-{result['time'][1]:.2f}, "
              + ", ".join(f"{quantity} {result['extrema'][quantity]['deviation_percent']:+.4f} % (profile "
                          f"{result['extrema'][quantity]['profile_deviation_percent']:+.4f})" for quantity in EXTREMA)
              + f"; {result['seconds']:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# field
# ---------------------------------------------------------------------------------------------------------------------

def field_main(_arguments) -> int:
    began = time.time()
    size, source = next(((size, path) for size, path in FIELD_SOURCES if path.exists()), (None, None))
    if source is None:
        raise SystemExit("[ch5_cube] none of the field sources exists")
    with np.load(source) as archive:
        positions = archive["positions"].astype(np.float64)
        velocities = archive["velocities"].astype(np.float64)
        volumes = archive["masses"].astype(np.float64) / archive["densities"].astype(np.float64)
        stored = {key: archive[key].item() for key in ("time", "level_time", "step") if key in archive.files}
    summary = json.loads(RUN_SUMMARY[size].read_text(encoding="utf-8")) if RUN_SUMMARY[size].exists() else {}
    lower, upper = extrema_methods.box_of(size)
    support = SUPPORT_SPACINGS / size
    centre = 0.5 * (lower[2] + upper[2])
    slab = np.abs(positions[:, 2] - centre) <= support * 1.0001
    walls = wall_particles(size, float(np.median(volumes)), None)
    wall_slab = np.abs(walls[0][:, 2] - centre) <= support * 1.0001
    all_positions = np.concatenate([positions[slab], walls[0][wall_slab]])
    all_volumes = np.concatenate([volumes[slab], walls[1][wall_slab]])
    all_velocities = np.concatenate([velocities[slab], walls[2][wall_slab]])
    nodes = np.linspace(0.0, 1.0, FIELD_NODES)
    field = np.full((3, FIELD_NODES, FIELD_NODES), np.nan)
    for first_row in range(0, FIELD_NODES, FIELD_ROWS_PER_CHUNK):
        rows = nodes[first_row:first_row + FIELD_ROWS_PER_CHUNK]
        grid_y, grid_x = np.meshgrid(rows, nodes, indexing="ij")
        points = np.column_stack([lower[0] + grid_x.ravel() * (upper[0] - lower[0]),
                                  lower[1] + grid_y.ravel() * (upper[1] - lower[1]),
                                  np.full(grid_x.size, centre)])
        for component in range(3):
            values = extrema_methods.moving_least_squares(all_positions, all_volumes, all_velocities[:, component],
                                                          points, support, 1)
            field[component, first_row:first_row + rows.size] = values.reshape(rows.size, FIELD_NODES)
    reach = fluid_reach(size)
    near_face = np.minimum(np.minimum(nodes, 1.0 - nodes)[None, :], np.minimum(nodes, 1.0 - nodes)[:, None])
    valid = near_face >= reach - 1e-12
    speed = np.sqrt((field ** 2).sum(axis=0))
    name = f"midplane_n{size}.npz"
    (OUT / "field").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "field" / name, x=nodes.astype(np.float32), y=nodes.astype(np.float32),
                        u=field[0].astype(np.float32), v=field[1].astype(np.float32), w=field[2].astype(np.float32),
                        speed=speed.astype(np.float32), valid=valid)
    result = {"size": size, "source": str(source.relative_to(REPOSITORY_ROOT)).replace("\\", "/"), "stored": stored,
              "summary_time": summary.get("time"), "summary_level_time": summary.get("level_time"),
              "summary_steps": summary.get("steps"), "fluid_particles": int(positions.shape[0]),
              "slab_fluid_particles": int(slab.sum()), "slab_wall_particles": int(wall_slab.sum()),
              "support": support, "nodes": FIELD_NODES, "invalid_nodes": int((~valid).sum()),
              "nan_nodes": int((~np.isfinite(field).all(axis=0)).sum()),
              "nan_valid_nodes": int((~np.isfinite(field).all(axis=0) & valid).sum()),
              "speed_max": float(np.nanmax(np.where(valid, speed, np.nan))), "file": name,
              "centre_column_u": field[0][:, FIELD_NODES // 2].tolist(),
              "centre_row_v": field[1][FIELD_NODES // 2, :].tolist(),
              "w_max_abs": float(np.nanmax(np.abs(np.where(valid, field[2], np.nan)))),
              "seconds": time.time() - began}
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / "field.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"[ch5_cube] field N = {size} from {result['source']} (t = {stored.get('time')}): "
          f"{result['slab_fluid_particles']} + {result['slab_wall_particles']} particles, "
          f"NaN on valid nodes {result['nan_valid_nodes']}; {result['seconds']:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# finish
# ---------------------------------------------------------------------------------------------------------------------

def read_thesis_csv(name: str) -> list:
    with open(THESIS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finish_main(_arguments) -> int:
    data = reference()
    results = {size: json.loads((LOG / "levels" / f"n{size}.json").read_text(encoding="utf-8")) for size in SIZES}
    field = json.loads((LOG / "field.json").read_text(encoding="utf-8"))
    table = {int(row["N"]): row for row in read_thesis_csv("table_levels.csv")}
    convergence = {(row["quantity"], int(float(row["N"]))): row for row in read_thesis_csv("extrema_convergence.csv")
                   if row["series"] == "SPH"}
    checks = {"table": {}, "profile": {}}
    rows = []
    for size in SIZES:
        result = results[size]
        for quantity in EXTREMA:
            entry = result["extrema"][quantity]
            table_value = float(table[size][f"{quantity} deviation %"])
            convergence_row = convergence[(quantity, size)]
            convergence_value = float(convergence_row["deviation %"])
            checks["table"][f"{size} {quantity}"] = {
                "fit_minus_table_levels_pp": entry["deviation_percent"] - table_value,
                "fit_minus_extrema_convergence_pp": entry["deviation_percent"] - convergence_value,
                "profile_minus_table_levels_pp": entry["profile_deviation_percent"] - table_value,
                "profile_minus_extrema_convergence_pp": entry["profile_deviation_percent"] - convergence_value,
                "profile_minus_fit_position": entry["profile_position"] - entry["position"]}
            rows.append([size, quantity, f"{entry['value']:.6f}", f"{entry['position']:.5f}", f"{entry['sem']:.1e}",
                         f"{entry['position_sem']:.1e}", f"{entry['deviation_percent']:.4f}",
                         f"{float(convergence_row['uncertainty']):.4f}", f"{entry['reference_value']:.4f}",
                         f"{entry['reference_position']:.4f}", result["records"], f"{result['time'][0]:.3f}",
                         f"{result['time'][1]:.3f}", f"{result['level_time'][0]:.3f}", f"{result['level_time'][1]:.3f}",
                         result["run"].split("/")[-1], result["window_rule"]])
    write_csv(OUT / "extrema.csv", [
        "In-plane extrema of the 3-D cavity (Re = 1000, crossing walls) per level, mid frame (position / L, L = 1 + dx; "
        "velocity / U).",
        "value, position: direct fit of report 15.2 (quartic along the line + transverse terms, particles within 1.5 dx "
        "of the line, the window's records pooled) = table_levels.csv.",
        "sem, position_sem: std of the same fit on each record / sqrt(records) (records about 0.5 apart, correlated: "
        "may be small).",
        "uncertainty_pp: the uncertainty of extrema_convergence.csv (N = 100 plateau scatter of 4-unit means / "
        "sqrt(4-unit windows)), percentage points of the deviation.",
        "deviation_percent = 100 (|value| / |reference| - 1), negative = weaker than Albensoeder & Kuhlmann (2005) "
        "table 10. Window: first and last record (accumulated time t and level time)."],
        ["N", "quantity", "value", "position", "sem", "position_sem", "deviation_percent", "uncertainty_pp",
         "reference_value", "reference_position", "records", "window_time_first", "window_time_last",
         "window_level_time_first", "window_level_time_last", "run", "window_rule"], rows)
    write_csv(OUT / "box_face_values.csv", [
        "Box-face values of the two centre lines (no-slip; not sampled, not extrapolated). position / L in the mid "
        "frame: 0 and 1 are the box faces."],
        ["line", "quantity", "position", "value", "face"],
        [["vertical", "u/U", "0.0", "0.0", "bottom wall y = 0"], ["vertical", "u/U", "1.0", "1.0", "lid y = 1"],
         ["horizontal", "v/U", "0.0", "0.0", "wall x = 0"], ["horizontal", "v/U", "1.0", "0.0", "wall x = 1"]])
    reference_rows = [[line, f"{coordinate:.4f}", f"{value:.7f}"] for line in ("vertical", "horizontal")
                      for coordinate, value in zip(data[line]["coordinate"], data[line]["velocity"])]
    write_csv(OUT / "reference_albensoeder_kuhlmann_2005.csv", [
        "Albensoeder & Kuhlmann (2005) tables 5 (u on the vertical line) and 6 (v on the horizontal line), as in "
        "claude/wall_store/thesis/centreline_profiles.csv."],
        ["line", "position", "velocity"], reference_rows)
    # N = 280's profile against centreline_profiles.csv (its points every dx / 2 are every fourth point here)
    existing = {"vertical": [], "horizontal": []}
    with open(THESIS / "centreline_profiles.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["series"] == "SPH":
                existing[row["line"]].append((float(row["coordinate / L"]), float(row["velocity / U"])))
    for line in LINES:
        profile = results[280]["profiles"][line]
        coordinate, value, valid = (np.array(profile["coordinate"]), np.array(profile["value"]),
                                    np.array(profile["valid"]))
        differences, faces = [], []
        for index, (position, old_value) in enumerate(existing[line]):
            mine = PROFILE_SUBDIVISIONS // 2 * index
            assert abs(coordinate[mine] - position) < 1e-6, (line, index, coordinate[mine], position)
            (differences if valid[mine] else faces).append(value[mine] - old_value)
        checks["profile"][line] = {"points": len(differences), "max_abs_difference": float(np.max(np.abs(differences))),
                                   "outside_points": len(faces)}
    # the mid-plane field against N = 280's (or the field level's) time-averaged profiles
    profile_size = field["size"]
    nodes = np.linspace(0.0, 1.0, field["nodes"])
    field_check = {}
    for line, key in (("vertical", "centre_column_u"), ("horizontal", "centre_row_v")):
        profile = results[profile_size]["profiles"][line]
        coordinate = np.array(profile["coordinate"])
        mean = np.array(profile["value"])
        valid = np.array(profile["valid"])
        reach = fluid_reach(profile_size)
        inside = (nodes >= reach - 1e-12) & (nodes <= 1.0 - reach + 1e-12)
        interpolated = np.interp(nodes[inside], coordinate[valid], mean[valid])
        difference = np.array(field[key])[inside] - interpolated
        worst = int(np.nanargmax(np.abs(difference)))
        field_check[line] = {"nodes": int(inside.sum()), "max_abs_difference": float(np.nanmax(np.abs(difference))),
                             "at": float(nodes[inside][worst]), "rms_difference": float(np.sqrt(np.nanmean(difference ** 2)))}
    checks["field"] = field_check
    (LOG / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    # report tables
    lines = ["# ch5_cube tables (generated)", "",
             "| N | run | records | t | level time | u_min | v_max | v_min |", "|---|---|---|---|---|---|---|---|"]
    for size in SIZES:
        result = results[size]
        lines.append(f"| {size} | {result['run'].split('/')[-1]} | {result['records']} | {result['time'][0]:.2f}–"
                     f"{result['time'][1]:.2f} | {result['level_time'][0]:.2f}–{result['level_time'][1]:.2f} | "
                     + " | ".join(f"{result["extrema"][quantity]['value']:.5f} at {result["extrema"][quantity]['position']:.4f} "
                                  f"({result["extrema"][quantity]['deviation_percent']:+.3f} %)" for quantity in EXTREMA) + " |")
    lines += ["", "| N | quantity | fit − table_levels (pp) | fit − extrema_convergence (pp) | profile − table_levels (pp) "
              "| profile − fit position | sem value / position | records at the window edge |",
              "|---|---|---|---|---|---|---|---|"]
    for size in SIZES:
        for quantity in EXTREMA:
            check = checks["table"][f"{size} {quantity}"]
            entry = results[size]["extrema"][quantity]
            lines.append(f"| {size} | {quantity} | {check['fit_minus_table_levels_pp']:+.4f} | "
                         f"{check['fit_minus_extrema_convergence_pp']:+.6f} | "
                         f"{check['profile_minus_table_levels_pp']:+.4f} | {check['profile_minus_fit_position']:+.5f} | "
                         f"{entry['sem']:.1e} / {entry['position_sem']:.1e} | {entry['records_at_edge']} |")
    lines += ["", "| line | N = 280 profile vs centreline_profiles.csv: points, max abs difference | field vs profile: "
              "nodes, max abs difference (at), rms |", "|---|---|---|"]
    for line in LINES:
        profile_check, field_line = checks["profile"][line], checks["field"][line]
        lines.append(f"| {line} | {profile_check['points']}, {profile_check['max_abs_difference']:.2e} | "
                     f"{field_line['nodes']}, {field_line['max_abs_difference']:.4f} ({field_line['at']:.4f}), "
                     f"{field_line['rms_difference']:.4f} |")
    lines += ["", f"field: N = {field['size']} from {field['source']}, t = {field['stored'].get('time', field['summary_time'])}, "
              f"level time {field['summary_level_time']}, {field['slab_fluid_particles']} fluid + "
              f"{field['slab_wall_particles']} wall particles in the slab, invalid nodes {field['invalid_nodes']}, "
              f"NaN on valid nodes {field['nan_valid_nodes']}, speed max {field['speed_max']:.4f}, |w| max "
              f"{field['w_max_abs']:.4f}"]
    (LOG / "finish.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    levels_parser = commands.add_parser("levels", help="profiles and extrema of the levels")
    levels_parser.add_argument("--sizes", default=None, help="comma-separated N (default all five)")
    commands.add_parser("field", help="N = 280's mid-plane field")
    commands.add_parser("finish", help="extrema.csv, box-face values, checks, report tables")
    arguments = parser.parse_args()
    return {"levels": levels_main, "field": field_main, "finish": finish_main}[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
