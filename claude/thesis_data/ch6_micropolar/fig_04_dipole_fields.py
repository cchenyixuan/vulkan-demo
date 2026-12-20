"""
Figure 04 - the dipole-wall collision (Re = 625, normal incidence): the vorticity beside the wall x = W at four
times, the Newtonian control and the micropolar fluid (kappa / mu = 3, l = W / 50, j = l^2, w = 0 on the wall).

  row 1   omega W / U of the Newtonian control (the upper half; the flow is symmetric about y = 0)
  row 2   omega W / U of the micropolar run
  row 3   their difference, micropolar minus Newtonian
  row 4   w - omega / 2 of the micropolar run: where the micro-rotation departs from the fluid's rotation

The four times: the first collision, the rebound, the second approach, the second collision. Contours in rows 1, 2:
omega W / U = +-10, 30, 50, 90, 150, 250 (dashed: negative).

Runs: experiment/wall_crossing/micropolar_dipole.py (logs/micropolar_mechanism/dipole/<run>/fields/). The windows the
figure draws are kept as data/fig_04_dipole_fields.npz (2 x 2 nodes averaged).

The whole collision (export_evolution, 2026-12-20; no figure): data/dipole_evolution_<run>[_part<k>].npz for
<run> = control_n1000 (Newtonian) and mp_l50_n1000 (micropolar, l = W / 50, j = l^2, w = 0 on the walls,
w(0) = omega / 2), np.savez_compressed, every time the run stored, t U / W = 0, 0.025, ..., 1 (41 times):
    time        (T,) t U / W; t = 0 is not stored by the runs: there it is analytic_fields of
                experiment/wall_crossing/micropolar_dipole.py (the two monopoles of the initial condition) on the same
                nodes, and departure = 0 (w(0) = omega / 2)
    x           (X,) the nodes' centres in W, the window x from -0.3 to 1 (X = 650)
    y           (Y,) the same, y from 0 to 0.7 (Y = 350): the upper half, the flow is antisymmetric about y = 0
                (omega(x, -y) = -omega(x, y))
    vorticity   (T, X, Y) float16, omega W / U
    departure   (T, X, Y) float16, (w - omega / 2) W / U (the micropolar run only; "spin_departure" of the run)
The run's fields are on the cell-centred nodes of [-1, 1]^2 at the particle spacing (2000 x 2000, dx = W / 1000;
micropolar_dipole.Grid); the window takes 2 x 2 nodes averaged (COARSEN, as the figure). A file over 5 MB is
written as consecutive parts _part1, _part2, ... (each with time, x, y and the arrays of its times);
load_evolution(run) joins them.

The left strip (export_evolution_left, 2026-12-20): data/dipole_evolution_left_<run>_part<k>.npz, the same runs,
times, quantities, nodes and format with x from -1 to -0.3 (x = -0.999 .. -0.301, X = 350); its last column
x = -0.301 and the first column of the window above x = -0.299 are neighbours (no gap, no overlap).
load_evolution_full(run) joins the two along x: x from -0.999 to 0.999 W (1000 nodes), y from 0.001 to 0.699 W
(350), vorticity (and departure) [41, 1000, 350]. Checks in data/dipole_evolution_left_checks.json.

Another run, both windows at once (export_evolution_run, 2026-12-20): `evolution-run <run> <label>` writes
data/dipole_evolution_<run>[_part<k>].npz and data/dipole_evolution_left_<run>[_part<k>].npz in the same format and
data/dipole_evolution_<run>_checks.json; used for mp_l50_k10_n1000 (kappa / mu = 10, l = W / 50, j = l^2, w = 0 on the
walls, w(0) = omega / 2; label mp_l50_k10_n1000_k2: run on two cards). load_evolution_full(run) joins its windows.
Also used for mp_l10_j01_n1000, newt_mk_n1000 (report section 15.5) and the intermediate-viscosity Newtonian runs
newt_re500_n1000 / newt_re450_n1000 (section 16; labels <run>_k2); a Newtonian run has vorticity only.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py
                               python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution
                               python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution-left
                               python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution-run \
                                   mp_l50_k10_n1000 mp_l50_k10_n1000_k2
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_04_dipole_fields"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
CONTROL, MICROPOLAR = "control_n1000", "mp_l50_n1000"
ROW_LABELS = ["Newtonian", r"micropolar, $\ell = W/50$", "micropolar $-$ Newtonian", r"micropolar, $\ell = W/50$"]
TIMES = [0.35, 0.45, 0.55, 0.65]
WINDOW = (0.4, 1.0, 0.0, 0.6)          # x from, to; y from, to (in W)
LEVELS = [-250, -150, -90, -50, -30, -10, 10, 30, 50, 90, 150, 250]
COARSEN = 2


def window_of(field: np.ndarray, resolution: int) -> np.ndarray:
    """The window's nodes of a full field (index 0 = x), COARSEN x COARSEN nodes averaged."""
    first_x, last_x = int(round((WINDOW[0] + 1.0) * resolution)), int(round((WINDOW[1] + 1.0) * resolution))
    first_y, last_y = int(round((WINDOW[2] + 1.0) * resolution)), int(round((WINDOW[3] + 1.0) * resolution))
    part = field[first_x:last_x, first_y:last_y].astype(np.float32)
    factor = COARSEN if resolution >= 500 else 1
    if factor > 1:
        part = part.reshape(part.shape[0] // factor, factor, part.shape[1] // factor, factor).mean(axis=(1, 3))
    return part


def export() -> dict:
    """The windows of the fields (from the run logs when they are here, else the kept copy)."""
    def field_path(run: str, moment: float):
        step = int(round(moment / dipole.parameters(run)["timestep"]))
        return dipole.OUT_ROOT / run / "fields" / f"field_{step:08d}.npz"

    if all(field_path(run, moment).exists() for run in (CONTROL, MICROPOLAR) for moment in TIMES):
        data = {}
        for run in (CONTROL, MICROPOLAR):
            resolution = dipole.parameters(run)["resolution"]
            for moment in TIMES:
                stored = np.load(field_path(run, moment))
                data[f"{run}_{moment}_vorticity"] = window_of(stored["vorticity"], resolution)
                if run == MICROPOLAR:
                    data[f"{run}_{moment}_departure"] = window_of(stored["spin_departure"], resolution)
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


EVOLUTION_WINDOW = (-0.3, 1.0, 0.0, 0.7)
EVOLUTION_TIMES = [round(0.025 * index, 3) for index in range(41)]
EVOLUTION_FILE_LIMIT = 5_000_000


def evolution_path(run: str, part: int = 0, stem: str = "dipole_evolution"):
    return style.HERE / "data" / (f"{stem}_{run}" + (f"_part{part}" if part else "") + ".npz")


def window_nodes(field: np.ndarray, resolution: int, window: tuple) -> np.ndarray:
    """The nodes of a window of a full field (index 0 = x), float64, before averaging."""
    first_x, last_x = int(round((window[0] + 1.0) * resolution)), int(round((window[1] + 1.0) * resolution))
    first_y, last_y = int(round((window[2] + 1.0) * resolution)), int(round((window[3] + 1.0) * resolution))
    return field[first_x:last_x, first_y:last_y]


def coarsened(part: np.ndarray) -> np.ndarray:
    """COARSEN x COARSEN nodes averaged (float32, as window_of)."""
    part = part.astype(np.float32)
    return part.reshape(part.shape[0] // COARSEN, COARSEN, part.shape[1] // COARSEN, COARSEN).mean(axis=(1, 3))


def export_evolution() -> dict:
    """data/dipole_evolution_<run>[_part<k>].npz (module docstring) and the checks of the export: the share of the
    enstrophy 1/2 int omega^2 outside the window, the antisymmetry about y = 0, the windows of
    data/fig_04_dipole_fields.npz against the same region of the export. Returns the checks."""
    checks = {}
    figure_data = dict(np.load(EXPORT))
    for run in (CONTROL, MICROPOLAR):
        p = dipole.parameters(run)
        resolution = p["resolution"]
        grid = dipole.Grid(resolution)
        cell = grid.spacing ** 2
        vorticity, departure, times = [], [], []
        rows = []
        for moment in EVOLUTION_TIMES:
            if moment == 0.0:
                x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
                field = dipole.analytic_fields(x, y)["vorticity"]
                spin = np.zeros_like(field) if run == MICROPOLAR else None
                stored_time = 0.0
            else:
                step = int(round(moment / p["timestep"]))
                with np.load(dipole.OUT_ROOT / run / "fields" / f"field_{step:08d}.npz") as stored:
                    field = stored["vorticity"].astype(np.float64)
                    spin = stored["spin_departure"].astype(np.float64) if run == MICROPOLAR else None
                    stored_time = float(stored["time"])
            whole = 0.5 * cell * float((field ** 2).sum())
            upper = 0.5 * cell * float((field[:, resolution:] ** 2).sum())
            inside = 0.5 * cell * float((window_nodes(field, resolution, EVOLUTION_WINDOW) ** 2).sum())
            largest = float(np.abs(field).max())
            row = {"time": moment, "stored_time": stored_time, "enstrophy": whole,
                   "outside_share_upper_half": (upper - inside) / upper,
                   "outside_share_with_mirror": (whole - 2.0 * inside) / whole,
                   "antisymmetry_error": float(np.abs(field + field[:, ::-1]).max()) / largest,
                   "largest_vorticity": largest}
            rows.append(row)
            vorticity.append(coarsened(window_nodes(field, resolution, EVOLUTION_WINDOW)).astype(np.float16))
            if spin is not None:
                departure.append(coarsened(window_nodes(spin, resolution, EVOLUTION_WINDOW)).astype(np.float16))
            times.append(moment)
        size = COARSEN * grid.spacing
        x_nodes = EVOLUTION_WINDOW[0] + size * (np.arange(vorticity[0].shape[0]) + 0.5)
        y_nodes = EVOLUTION_WINDOW[2] + size * (np.arange(vorticity[0].shape[1]) + 0.5)
        arrays = {"time": np.asarray(times), "x": x_nodes, "y": y_nodes, "vorticity": np.asarray(vorticity)}
        if departure:
            arrays["departure"] = np.asarray(departure)
        written = write_evolution(run, arrays)
        # the figure's windows (x 0.4 .. 1, y 0 .. 0.6) against the same region of the export
        offset_x = int(round((WINDOW[0] - EVOLUTION_WINDOW[0]) / size))
        offset_y = int(round((WINDOW[2] - EVOLUTION_WINDOW[2]) / size))
        comparison = {}
        for moment in TIMES:
            index = EVOLUTION_TIMES.index(moment)
            for name, key in (("vorticity", "vorticity"), ("departure", "departure")):
                if name not in arrays:
                    continue
                kept = figure_data[f"{run}_{moment}_{key}"]
                mine = arrays[name][index, offset_x:offset_x + kept.shape[0], offset_y:offset_y + kept.shape[1]]
                rounding = np.abs(kept.astype(np.float16).astype(np.float32) - kept).max()
                comparison[f"{moment}_{name}"] = {"largest_difference": float(np.abs(mine.astype(np.float32) - kept).max()),
                                                  "largest_float16_rounding_of_the_kept": float(rounding),
                                                  "largest_value": float(np.abs(kept).max())}
        checks[run] = {"files": written, "times": rows, "figure_windows": comparison}
    return checks


def write_evolution(run: str, arrays: dict, stem: str = "dipole_evolution") -> list:
    """One file, or consecutive parts of whole times when one file would exceed EVOLUTION_FILE_LIMIT; the old files
    of the run are replaced. Returns [(name, bytes)]."""
    for old in list(style.HERE.joinpath("data").glob(f"{stem}_{run}*.npz")):
        old.unlink()
    count = arrays["time"].size
    parts = 1
    while True:
        bounds = np.linspace(0, count, parts + 1).round().astype(int)
        written = []
        for part in range(parts):
            path = evolution_path(run, part + 1 if parts > 1 else 0, stem)
            chosen = slice(bounds[part], bounds[part + 1])
            np.savez_compressed(path, time=arrays["time"][chosen], x=arrays["x"], y=arrays["y"],
                                **{key: arrays[key][chosen] for key in ("vorticity", "departure") if key in arrays})
            written.append((path.name, path.stat().st_size))
        if max(size for _, size in written) <= EVOLUTION_FILE_LIMIT:
            return written
        for name, _ in written:
            (style.HERE / "data" / name).unlink()
        parts += 1


def load_evolution(run: str, stem: str = "dipole_evolution") -> dict:
    """The arrays of data/<stem>_<run>.npz, or of its parts joined along time."""
    single = evolution_path(run, 0, stem)
    if single.exists():
        return dict(np.load(single))
    parts = sorted(style.HERE.joinpath("data").glob(f"{stem}_{run}_part*.npz"),
                   key=lambda path: int(path.stem.rsplit("_part", 1)[1]))
    loaded = [dict(np.load(path)) for path in parts]
    joined = {"x": loaded[0]["x"], "y": loaded[0]["y"]}
    for key in ("time", "vorticity", "departure"):
        if key in loaded[0]:
            joined[key] = np.concatenate([part[key] for part in loaded])
    return joined


LEFT_WINDOW = (-1.0, -0.3, 0.0, 0.7)
LEFT_STEM = "dipole_evolution_left"


def load_evolution_full(run: str) -> dict:
    """The left strip (data/dipole_evolution_left_<run>_part<k>.npz, x from -1 to -0.3) and the window of
    load_evolution (x from -0.3 to 1) joined along x: x from -0.999 to 0.999 W, 1000 nodes."""
    left, right = load_evolution(run, LEFT_STEM), load_evolution(run)
    if not np.array_equal(left["time"], right["time"]) or not np.array_equal(left["y"], right["y"]):
        raise ValueError(f"{run}: the left strip and the window differ in time or y")
    joined = {"time": right["time"], "y": right["y"], "x": np.concatenate([left["x"], right["x"]])}
    for key in ("vorticity", "departure"):
        if key in right:
            joined[key] = np.concatenate([left[key], right[key]], axis=1)
    return joined


def export_evolution_left() -> dict:
    """data/dipole_evolution_left_<run>_part<k>.npz: the strip x from -1 to -0.3 (LEFT_WINDOW) of every time of
    export_evolution, the same quantities, nodes and format (its nodes join those of the window at x = -0.3 without a
    gap or an overlap). Checks: the share of the upper half's enstrophy above y = 0.7 (outside the joined window
    x -1 .. 1, y 0 .. 0.7), the seam (the largest difference between the node columns x = -0.301 and -0.299 over
    the largest |omega| of the joined window at that time; the neighbouring column pairs beside it for comparison).
    Returns the checks."""
    checks = {}
    for run in (CONTROL, MICROPOLAR):
        p = dipole.parameters(run)
        resolution = p["resolution"]
        grid = dipole.Grid(resolution)
        cell = grid.spacing ** 2
        vorticity, departure, rows = [], [], []
        for moment in EVOLUTION_TIMES:
            if moment == 0.0:
                x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
                field = dipole.analytic_fields(x, y)["vorticity"]
                spin = np.zeros_like(field) if run == MICROPOLAR else None
            else:
                step = int(round(moment / p["timestep"]))
                with np.load(dipole.OUT_ROOT / run / "fields" / f"field_{step:08d}.npz") as stored:
                    field = stored["vorticity"].astype(np.float64)
                    spin = stored["spin_departure"].astype(np.float64) if run == MICROPOLAR else None
            upper = 0.5 * cell * float((field[:, resolution:] ** 2).sum())
            above = 0.5 * cell * float((field[:, int(round((0.7 + 1.0) * resolution)):] ** 2).sum())
            rows.append({"time": moment, "above_share_upper_half": above / upper})
            vorticity.append(coarsened(window_nodes(field, resolution, LEFT_WINDOW)).astype(np.float16))
            if spin is not None:
                departure.append(coarsened(window_nodes(spin, resolution, LEFT_WINDOW)).astype(np.float16))
        size = COARSEN * grid.spacing
        arrays = {"time": np.asarray(EVOLUTION_TIMES, dtype=np.float64),
                  "x": LEFT_WINDOW[0] + size * (np.arange(vorticity[0].shape[0]) + 0.5),
                  "y": LEFT_WINDOW[2] + size * (np.arange(vorticity[0].shape[1]) + 0.5),
                  "vorticity": np.asarray(vorticity)}
        if departure:
            arrays["departure"] = np.asarray(departure)
        written = write_evolution(run, arrays, LEFT_STEM)
        full = load_evolution_full(run)
        seam = int(np.nonzero(np.isclose(full["x"], LEFT_WINDOW[1] - 0.5 * size))[0][0])
        for index, row in enumerate(rows):
            values = full["vorticity"][index].astype(np.float32)
            largest = float(np.abs(values).max())
            for name, column in (("seam", seam), ("left_neighbour", seam - 1), ("right_neighbour", seam + 1)):
                row[f"{name}_difference_over_largest"] = float(np.abs(values[column + 1] - values[column]).max()) / largest
            row["largest_vorticity_joined"] = largest
        checks[run] = {"files": written, "x_first_last": [float(full["x"][0]), float(full["x"][-1])],
                       "nodes_x": int(full["x"].size), "seam_columns": [float(full["x"][seam]), float(full["x"][seam + 1])],
                       "largest_spacing_error": float(np.abs(np.diff(full["x"]) - size).max()),
                       "seam_largest_over_times": max(row["seam_difference_over_largest"] for row in rows),
                       "times": rows}
    return checks


def export_evolution_run(name: str, label: str) -> dict:
    """Both windows of another run (name: its run of micropolar_dipole.py, label: its log directory, e.g.
    mp_l50_k10_n1000 / mp_l50_k10_n1000_k2) at EVOLUTION_TIMES, the same quantities, nodes and format:
    data/dipole_evolution_<name>[_part<k>].npz (x -0.3 .. 1) and data/dipole_evolution_left_<name>[_part<k>].npz
    (x -1 .. -0.3); load_evolution_full(name) joins them. Checks: the share of the upper half's enstrophy above
    y = 0.7, the antisymmetry error max |omega(x, y) + omega(x, -y)| / max |omega|, the seam (as
    export_evolution_left). Returns the checks."""
    p = dipole.parameters(name)
    resolution = p["resolution"]
    grid = dipole.Grid(resolution)
    cell = grid.spacing ** 2
    micropolar = p["kind"] == "micropolar"
    windows = {"dipole_evolution": EVOLUTION_WINDOW, LEFT_STEM: LEFT_WINDOW}
    stacks = {stem: {"vorticity": [], "departure": []} for stem in windows}
    rows = []
    for moment in EVOLUTION_TIMES:
        if moment == 0.0:
            x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
            field = dipole.analytic_fields(x, y)["vorticity"]
            spin = np.zeros_like(field) if micropolar else None
            stored_time = 0.0
        else:
            step = int(round(moment / p["timestep"]))
            with np.load(dipole.run_directory(label) / "fields" / f"field_{step:08d}.npz") as stored:
                field = stored["vorticity"].astype(np.float64)
                spin = stored["spin_departure"].astype(np.float64) if micropolar else None
                stored_time = float(stored["time"])
        upper = 0.5 * cell * float((field[:, resolution:] ** 2).sum())
        above = 0.5 * cell * float((field[:, int(round((0.7 + 1.0) * resolution)):] ** 2).sum())
        largest = float(np.abs(field).max())
        rows.append({"time": moment, "stored_time": stored_time, "above_share_upper_half": above / upper,
                     "antisymmetry_error": float(np.abs(field + field[:, ::-1]).max()) / largest,
                     "largest_vorticity": largest})
        for stem, window in windows.items():
            stacks[stem]["vorticity"].append(coarsened(window_nodes(field, resolution, window)).astype(np.float16))
            if spin is not None:
                stacks[stem]["departure"].append(coarsened(window_nodes(spin, resolution, window)).astype(np.float16))
    size = COARSEN * grid.spacing
    written = {}
    for stem, window in windows.items():
        first = stacks[stem]["vorticity"][0]
        arrays = {"time": np.asarray(EVOLUTION_TIMES, dtype=np.float64),
                  "x": window[0] + size * (np.arange(first.shape[0]) + 0.5),
                  "y": window[2] + size * (np.arange(first.shape[1]) + 0.5),
                  "vorticity": np.asarray(stacks[stem]["vorticity"])}
        if stacks[stem]["departure"]:
            arrays["departure"] = np.asarray(stacks[stem]["departure"])
        written[stem] = write_evolution(name, arrays, stem)
    full = load_evolution_full(name)
    seam = int(np.nonzero(np.isclose(full["x"], LEFT_WINDOW[1] - 0.5 * size))[0][0])
    for index, row in enumerate(rows):
        values = full["vorticity"][index].astype(np.float32)
        row["seam_difference_over_largest"] = (float(np.abs(values[seam + 1] - values[seam]).max())
                                               / float(np.abs(values).max()))
    return {"run": name, "label": label, "files": written, "nodes_x": int(full["x"].size),
            "seam_largest_over_times": max(row["seam_difference_over_largest"] for row in rows), "times": rows}


def main() -> None:
    if sys.argv[1:] == ["evolution-left"]:
        import json
        checks = export_evolution_left()
        out = style.HERE / "data" / "dipole_evolution_left_checks.json"
        out.write_text(json.dumps(checks, indent=1), encoding="utf-8", newline="\n")
        for run, result in checks.items():
            print(run, result["files"], result["x_first_last"], result["nodes_x"], result["seam_columns"],
                  result["largest_spacing_error"], result["seam_largest_over_times"])
            for row in result["times"]:
                print(f"  t {row['time']:.3f}: above y = 0.7 {row['above_share_upper_half']:.2e}; seam "
                      f"{row['seam_difference_over_largest']:.3e} (left pair {row['left_neighbour_difference_over_largest']:.3e}, "
                      f"right pair {row['right_neighbour_difference_over_largest']:.3e}), max |omega| {row['largest_vorticity_joined']:.1f}")
        return
    if len(sys.argv) == 4 and sys.argv[1] == "evolution-run":
        import json
        checks = export_evolution_run(sys.argv[2], sys.argv[3])
        out = style.HERE / "data" / f"dipole_evolution_{sys.argv[2]}_checks.json"
        out.write_text(json.dumps(checks, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps({key: value for key, value in checks.items() if key != "times"}, indent=1))
        for row in checks["times"]:
            print(f"  t {row['time']:.3f} (stored {row['stored_time']:.4f}): above y = 0.7 {row['above_share_upper_half']:.2e}, "
                  f"antisymmetry {row['antisymmetry_error']:.2e}, max |omega| {row['largest_vorticity']:.1f}, seam "
                  f"{row['seam_difference_over_largest']:.2e}")
        return
    if sys.argv[1:] not in ([], ["evolution"]):
        raise SystemExit(f"arguments {sys.argv[1:]}: none (the figure), evolution, evolution-left or "
                         "evolution-run <run> <label>")
    if sys.argv[1:] == ["evolution"]:
        import json
        checks = export_evolution()
        out = style.HERE / "data" / "dipole_evolution_checks.json"
        out.write_text(json.dumps(checks, indent=1), encoding="utf-8", newline="\n")
        for run, result in checks.items():
            print(run, result["files"])
            for row in result["times"]:
                print(f"  t {row['time']:.3f} (stored {row['stored_time']:.4f}): outside {row['outside_share_upper_half']:.2e}"
                      f" (with the mirror {row['outside_share_with_mirror']:+.2e}), antisymmetry "
                      f"{row['antisymmetry_error']:.2e}, max |omega| {row['largest_vorticity']:.1f}")
            for key, value in result["figure_windows"].items():
                print(f"  fig_04 window {key}: {value}")
        return
    style.setup()
    data = export()
    rows, columns = 4, len(TIMES)
    figure, axes = plt.subplots(rows, columns, figsize=(style.WIDE, 0.88 * style.WIDE), sharex=True, sharey=True)
    extent = WINDOW
    norms = [TwoSlopeNorm(0.0, -300.0, 300.0), TwoSlopeNorm(0.0, -300.0, 300.0), TwoSlopeNorm(0.0, -150.0, 150.0),
             TwoSlopeNorm(0.0, -60.0, 60.0)]
    images = [None] * rows
    for column, moment in enumerate(TIMES):
        control = data[f"{CONTROL}_{moment}_vorticity"]
        micropolar = data[f"{MICROPOLAR}_{moment}_vorticity"]
        shown = [control, micropolar, micropolar - control, data[f"{MICROPOLAR}_{moment}_departure"]]
        for row, field in enumerate(shown):
            axis = axes[row, column]
            images[row] = axis.imshow(field.T, origin="lower", extent=extent, cmap=style.FIELD_SIGNED,
                                      norm=norms[row], interpolation="bilinear", rasterized=True)
            if row < 2:
                nodes_x = np.linspace(extent[0], extent[1], field.shape[0], endpoint=False) + 0.5 * (
                    extent[1] - extent[0]) / field.shape[0]
                nodes_y = np.linspace(extent[2], extent[3], field.shape[1], endpoint=False) + 0.5 * (
                    extent[3] - extent[2]) / field.shape[1]
                axis.contour(nodes_x, nodes_y, field.T, levels=LEVELS, colors=style.INK, linewidths=0.35,
                             linestyles=["--" if level < 0 else "-" for level in LEVELS])
        axes[0, column].set_title(style.math(rf"t\,U/W = {moment:g}"), fontsize=style.FONT_SIZE, pad=4.0)
        axes[-1, column].set_xlabel(style.math(r"x\,/\,W"))
    letters = iter("abcdefghijklmnop")
    for row in range(rows):
        axes[row, 0].set_ylabel(style.math(r"y\,/\,W"))
        for column in range(columns):
            axis = axes[row, column]
            axis.set_xticks([0.5, 0.7, 0.9])
            axis.set_yticks([0.1, 0.3, 0.5])
            axis.text(0.04, 0.95, f"({next(letters)})", transform=axis.transAxes, ha="left", va="top",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
        axes[row, 0].text(-0.42, 0.5, ROW_LABELS[row], transform=axes[row, 0].transAxes, rotation=90, ha="center",
                          va="center", fontsize=style.FONT_SIZE - 1.0)
    figure.subplots_adjust(left=0.115, right=0.885, bottom=0.065, top=0.965, wspace=0.06, hspace=0.06)
    upper, lower = axes[0, -1].get_position(), axes[1, -1].get_position()
    bars = [([upper.x1 + 0.015, lower.y0, 0.018, upper.y1 - lower.y0], images[0], [-300, -200, -100, 0, 100, 200, 300],
             r"\omega\,W\,/\,U")]
    third, last = axes[2, -1].get_position(), axes[3, -1].get_position()
    bars.append(([third.x1 + 0.015, third.y0, 0.018, third.height], images[2], [-100, 0, 100],
                 r"\Delta\omega\,W\,/\,U"))
    bars.append(([last.x1 + 0.015, last.y0, 0.018, last.height], images[3], [-50, 0, 50],
                 r"(w - \omega/2)\,W\,/\,U"))
    for box, image, ticks, label in bars:
        bar = figure.colorbar(image, cax=figure.add_axes(box), extend="both", ticks=ticks)
        bar.set_label(style.math(label))
    style.save(figure, STEM)
    for moment in TIMES:
        difference = data[f"{MICROPOLAR}_{moment}_vorticity"] - data[f"{CONTROL}_{moment}_vorticity"]
        print(f"  t = {moment:g}: largest |omega| control {np.abs(data[f'{CONTROL}_{moment}_vorticity']).max():.0f}, "
              f"micropolar {np.abs(data[f'{MICROPOLAR}_{moment}_vorticity']).max():.0f}, difference "
              f"{np.abs(difference).max():.0f}, w - omega/2 {np.abs(data[f'{MICROPOLAR}_{moment}_departure']).max():.0f}")


if __name__ == "__main__":
    main()
