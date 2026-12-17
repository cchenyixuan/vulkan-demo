"""
Figure 18 - the runs of figure 16 compared by the stream function psi (lap psi = -omega, psi = 0 on the walls; from
the stored vorticity by a sine transform): the coarse Newtonian run (W / dx = 250) and the runs with the micropolar
terms as a "vorticity store" (c > 2 nu, xi = 0, w(0) = 0) against the Newtonian run at W / dx = 1000.

  (a) the relative difference of psi to the reference in the L2 norm over the box, against time (every 0.025 W / U)
  (b) the largest psi of the upper half (the primary vortex; twice the kinetic energy is sum psi omega dx^2), as
      the deviation from the reference
  (c) the path of the primary vortex (the place of that maximum) from t U / W = 0.3 to 1; the dots are t = 1
  (d) streamlines at t U / W = 0.65 and 1 on [0.45 W, W] x [0, 0.55 W]: black the reference, coloured the run
      (the Newtonian run at W / dx = 250, run 1, run 3); the same levels in every panel, LEVELS; negative dashed

Runs 1, 2, 3 as in figure 16: c = 2 nu and c = 5 nu with tau = 10 W / U, and Bender's numbers c = 0.05 U W,
j = 2 W^2 with the viscosity kept. The grey line marked 500 is the Newtonian run at W / dx = 500.

Table claude/micropolar_crossing/dipole_role2.json (experiment/wall_crossing/micropolar_dipole_sensitivity.py
role2: "stream", "stream_series"). What the figure draws is kept as data/fig_18_dipole_role2_stream.json (lines)
and data/fig_18_dipole_role2_stream_fields.npz (the eight fields on the grid of W / dx = 250).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_18_dipole_role2_stream.py
With --wall free: the same figure of the repeats on the free wall of the micro-rotation: table
dipole_role2_free.json, outputs fig_18_dipole_role2_stream_free.*, data files of the same format.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole
from experiment.wall_crossing import micropolar_dipole_sensitivity as tool

STEM = "fig_18_dipole_role2_stream"
EXPORT = style.HERE / "data" / f"{STEM}.json"
FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
TABLE = "claude/micropolar_crossing/dipole_role2.json"
FREE = False
REFERENCE, FINE, COARSE = "control_n1000", "control_n500", "control_n250"
RUNS = ["role2_c2_tau10_n250", "role2_c5_tau10_n250", "bender_c005_nu_n250"]
COLUMNS = ((COARSE, "Newtonian, 250"), ("role2_c2_tau10_n250", "1 (the closest)"),
           ("bender_c005_nu_n250", "3 (Bender's numbers)"))
LABELS = {REFERENCE: r"reference: Newtonian, $W/\Delta x = 1000$", FINE: r"Newtonian, $W/\Delta x = 500$",
          COARSE: r"Newtonian, $W/\Delta x = 250$", "role2_c2_tau10_n250": r"1: $c = 2\nu,\ \tau = 10\,W/U$",
          "role2_c5_tau10_n250": r"2: $c = 5\nu,\ \tau = 10\,W/U$",
          "bender_c005_nu_n250": r"3: $c = 0.05\,UW,\ j = 2\,W^{2}$"}
MOMENTS = (0.65, 1.0)
WINDOW = ((0.45, 1.0), (0.0, 0.55))
LEVELS = (-0.25, -0.2, -0.15, -0.1, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
          0.5, 0.55)


def select_wall(wall: str) -> None:
    """--wall free: the repeats of the runs of part B on the free wall of the micro-rotation. The table is
    dipole_role2_free.json, a run of part B is read from <run>_free_n<N>, the outputs are <stem>_free; the keys of
    the data files stay the names of the runs of 2026-12-12 (the format of the original files), "labels" names
    the runs they hold."""
    global STEM, EXPORT, FIELDS, TABLE, FREE
    FREE = wall == "free"
    if FREE:
        STEM = f"{STEM}_free"
        EXPORT = style.HERE / "data" / f"{STEM}.json"
        FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
        TABLE = "claude/micropolar_crossing/dipole_role2_free.json"


def label_of(run: str) -> str:
    """The label of the run a key stands for."""
    return dipole.role_two_free_name(run) if FREE and run in dipole.ROLE_TWO_RUNS else run


def common_stream(run: str, moment: float) -> np.ndarray:
    """psi of a snapshot on the grid of W / dx = 250, the window's nodes."""
    directory = dipole.run_directory(label_of(run))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    resolution = int(summary["parameters"]["resolution"])
    with np.load(directory / "fields" / f"field_{int(round(moment / summary['timestep'])):08d}.npz") as archive:
        vorticity = archive["vorticity"].astype(np.float64)
    stream = tool.block_average(tool.stream_function(vorticity, dipole.HALF_WIDTH / resolution),
                                resolution // tool.COMMON_RESOLUTION)
    axis = window_axis(stream.shape[0])
    return stream[np.ix_(axis[0], axis[1])]


def window_axis(count: int) -> tuple:
    axis = -1.0 + (np.arange(count) + 0.5) * 2.0 / count
    return ((axis >= WINDOW[0][0]) & (axis <= WINDOW[0][1]), (axis >= WINDOW[1][0]) & (axis <= WINDOW[1][1]))


def export() -> tuple:
    names = [REFERENCE, FINE, COARSE] + RUNS
    if style.exists(TABLE) and all((dipole.run_directory(label_of(run)) / "summary.json").exists() for run in names):
        table = style.load_json(TABLE)["runs"]
        data = {"runs": names, "series": {run: table[run]["stream_series"] for run in names},
                "summary": {run: table[run]["stream"] for run in names}}
        if FREE:
            data.update(wall_micro_rotation="free", labels={run: label_of(run) for run in names})
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data), encoding="utf-8", newline="\n")
        fields = {}
        for run in [REFERENCE] + [name for name, _ in COLUMNS]:
            for moment in MOMENTS:
                fields[f"{run}_t{moment:.2f}"] = common_stream(run, moment).astype(np.float32)
        count = 2 * tool.COMMON_RESOLUTION
        axis = -1.0 + (np.arange(count) + 0.5) * 2.0 / count
        chosen = window_axis(count)
        np.savez_compressed(FIELDS, x=axis[chosen[0]], y=axis[chosen[1]], levels=np.array(LEVELS), **fields)
    return json.loads(EXPORT.read_text(encoding="utf-8")), dict(np.load(FIELDS))


def main() -> None:
    style.setup()
    data, fields = export()
    looks = {REFERENCE: {"color": style.INK, "linewidth": 1.1, "linestyle": "-"},
             FINE: {"color": style.MUTED, "linewidth": 0.8, "linestyle": (0, (1, 1.5))},
             COARSE: {"color": style.MUTED, "linewidth": 1.0, "linestyle": (0, (4, 2))}}
    for index, run in enumerate(RUNS):
        looks[run] = {"color": style.SERIES[index][0], "linewidth": 1.1, "linestyle": "-"}
    aspect = 1.0
    figure = plt.figure(figsize=(style.WIDE, aspect * style.WIDE))
    top, height = 0.76, 0.205
    difference_axis = figure.add_axes((0.085, top, 0.235, height))
    largest_axis = figure.add_axes((0.415, top, 0.235, height))
    path_axis = figure.add_axes((0.745, top, 0.24, height))
    reference = data["series"][REFERENCE]
    reference_times = np.asarray(reference["time"])
    for run in data["runs"]:
        entry = data["series"][run]
        times = np.asarray(entry["time"])
        if run != REFERENCE:
            difference_axis.plot(times, [100.0 * value for value in entry["difference"]], **looks[run])
            deviation = np.asarray(entry["largest"]) / np.interp(times, reference_times, reference["largest"]) - 1.0
            largest_axis.plot(times, 100.0 * deviation, **looks[run])
        if run != FINE:
            chosen = times >= 0.3 - 1e-9
            path_axis.plot(np.asarray(entry["x"])[chosen], np.asarray(entry["y"])[chosen], **looks[run])
            path_axis.plot(entry["x"][-1], entry["y"][-1], marker="o", markersize=2.6, color=looks[run]["color"])
    difference_axis.set_yscale("log")
    difference_axis.set_xlim(0.0, 1.0)
    difference_axis.set_ylim(0.3, 30.0)
    difference_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    difference_axis.set_ylabel(style.math(r"\|\psi - \psi_{\mathrm{ref}}\|_2\,/\,\|\psi_{\mathrm{ref}}\|_2") + " (%)")
    largest_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    largest_axis.set_xlim(0.0, 1.0)
    largest_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    largest_axis.set_ylabel(style.math(r"\psi_{\max}\,/\,\psi_{\max}^{\mathrm{ref}} - 1") + " (%)")
    path_axis.set_xlim(0.76, 0.93)
    path_axis.set_ylim(0.05, 0.31)
    path_axis.set_xlabel(style.math(r"x\,/\,W"))
    path_axis.set_ylabel(style.math(r"y\,/\,W"))
    handles = [plt.Line2D([], [], **looks[run]) for run in data["runs"]]
    figure.legend(handles, [LABELS[run] for run in data["runs"]], loc="center", bbox_to_anchor=(0.5, 0.672), ncol=3,
                  fontsize=style.FONT_SIZE - 1.5, handlelength=2.0, columnspacing=1.6, handletextpad=0.5,
                  labelspacing=0.3)
    # (d) streamlines: the reference in black under the run in colour
    side, gap = 0.262, 0.028
    left = 0.52 - 1.5 * side - gap
    bottoms = (0.058 + side / aspect + 0.018, 0.058)
    levels = [float(level) for level in fields["levels"]]
    styles = ["dashed" if level < 0.0 else "solid" for level in levels]
    colours = {COARSE: style.SERIES[4][0], "role2_c2_tau10_n250": style.SERIES[0][0],
               "bender_c005_nu_n250": style.SERIES[2][0]}
    for row, moment in enumerate(MOMENTS):
        for column, (run, title) in enumerate(COLUMNS):
            axis = figure.add_axes((left + column * (side + gap), bottoms[row], side, side / aspect))
            axis.contour(fields["x"], fields["y"], fields[f"{REFERENCE}_t{moment:.2f}"].T, levels=levels,
                         colors=style.INK, linewidths=0.6, linestyles=styles)
            axis.contour(fields["x"], fields["y"], fields[f"{run}_t{moment:.2f}"].T, levels=levels,
                         colors=colours[run], linewidths=0.9, linestyles=styles)
            axis.set_xlim(*WINDOW[0])
            axis.set_ylim(*WINDOW[1])
            axis.set_aspect("equal")
            axis.set_xticks((0.6, 0.8, 1.0))
            axis.set_yticks((0.0, 0.2, 0.4))
            axis.set_xticklabels(["0.6", "0.8", "1"] if row == len(MOMENTS) - 1 else [])
            axis.set_yticklabels(["0", "0.2", "0.4"] if column == 0 else [])
            if column == 0:
                axis.set_ylabel(style.math(r"y\,/\,W"))
            if row == len(MOMENTS) - 1:
                axis.set_xlabel(style.math(r"x\,/\,W"))
            if row == 0:
                axis.set_title(title, fontsize=style.FONT_SIZE - 1.8, pad=3.0)
            axis.text(0.04, 0.95, rf"$t\,U/W = {moment:g}$", transform=axis.transAxes, va="top",
                      fontsize=style.FONT_SIZE - 2.0)
            if row == 0 and column == 0:
                style.panel_letter(axis, "d", x=-0.2, y=1.02)
    for axis, letter in zip((difference_axis, largest_axis, path_axis), "abc"):
        style.panel_letter(axis, letter)
    style.save(figure, STEM)
    for run in data["runs"][1:]:
        summary = data["summary"][run]
        print(f"  {run:>22}: psi difference rms {100 * summary['difference_rms']:.2f} %, largest "
              f"{100 * summary['difference_largest']:.2f} %; psi_max at 0.65 / 1: "
              f"{100 * summary['at']['0.65']['largest_deviation']:+.2f} / {100 * summary['at']['1.0']['largest_deviation']:+.2f} %; "
              f"cells {summary['count_largest']}, at the end {summary['count_end']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wall", choices=("body", "free"), default="body",
                        help="free: the repeats on the free wall of the micro-rotation -> <stem>_free")
    select_wall(parser.parse_args().wall)
    main()
