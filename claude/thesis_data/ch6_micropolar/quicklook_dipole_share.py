"""
quicklook_dipole_share.py - quick-look figures and field data of the scan of kappa on the dipole-wall collision
(claude/micropolar_mechanism_report.md, section 9; experiment/wall_crossing/micropolar_dipole.py SHARE_RUNS, table
claude/micropolar_crossing/dipole_share.json by micropolar_dipole_sensitivity.py share). The thesis figures are drawn
elsewhere from the table and from data/.

The coefficient in front of lap v, nu = (mu + kappa) / rho = U W / 625, is kept; the share s = c / nu =
kappa / (mu + kappa) is 0.25, 0.5, 0.75, 1. Runs per s: the upper baseline (Newtonian, viscosity nu: the control),
the lower baseline (Newtonian, viscosity nu (1 - s / 2)), series A (xi = 0, w(0) = 0, tau = j / (2 c) = 0.001, 0.1,
1 W / U, the free wall) and series B (j = 6e-4 W^2, xi = (nu - c / 2) j, w(0) = omega / 2, walls without spin).

    quicklook_dipole_share_enstrophy   Z(t) at W / dx = RESOLUTION, one panel per s: the two baselines, series A, B
    quicklook_dipole_share_counts      against s: (a) the largest number of recirculation cells after t = 0.2 W / U
                                       (extrema of psi above 0.2 % of its first largest value), (b) the largest
                                       number of maxima of |omega| on the field smoothed by a Gaussian of 0.012 W
                                       (above 5 % of the initial largest |omega|), (c) the second maximum of Z,
                                       (d) the largest wall vorticity after t = 0.2; s = 0 is the upper baseline

    data/dipole_share_<run>_fields.npz   the runs of FIELD_RUNS (s = 0.75: upper and lower baseline, series A with
                                         tau = 0.001 and 1, series B; W / dx = 500 and 1000 when the run is there)
                                         at t U / W = 0.35, 0.45, 0.55, 0.65, 1:
        time [5]
        vorticity [5, 300, 300]          omega W / U on x_vorticity, y_vorticity: the window [0.4, 1] x [0, 0.6] W of
                                         figure 04 on the nodes of W / dx = 500 (a run at 1000: 2 x 2 nodes averaged)
        spin_departure [5, 300, 300]     w - omega / 2 on the same nodes (the micropolar runs only)
        stream_function [5, 250, 250]    psi / (U W) (lap psi = -omega, psi = 0 on the walls) on x_stream, y_stream:
                                         the quarter [0, 1] x [0, 1] W of the box on the nodes of W / dx = 250, the
                                         grid of figure 18 (whose window [0.45, 1] x [0, 0.55] W is a part of it)
      float32, np.savez_compressed; index 0 of a field = x, index 1 = y.

A field file that is already there is kept (--refresh writes every one again).

The second figure also carries the runs at W / dx = 1000 that the table holds (crosses, shifted right; the dotted
line is the upper baseline at that resolution).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/quicklook_dipole_share.py [--refresh]
"""
import json
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole
from experiment.wall_crossing import micropolar_dipole_sensitivity as tool

TABLE = "claude/micropolar_crossing/dipole_share.json"
RESOLUTION = 500
FINE_RESOLUTION = 1000                         # its runs: crosses in the second figure, shifted right by FINE_SHIFT
FINE_SHIFT = 0.035
FIELD_SHARE = "075"
FIELD_TIMES = (0.35, 0.45, 0.55, 0.65, 1.0)
VORTICITY_WINDOW = (0.4, 1.0, 0.0, 0.6)       # x from, to; y from, to (W): figure 04
VORTICITY_RESOLUTION = 500
STREAM_RESOLUTION = tool.COMMON_RESOLUTION     # 250: figure 18
TIME_TAGS = tuple(dipole.SHARE_RELAXATION_TIMES)


def field_runs(resolution: int) -> list:
    return [tool.SHARE_UPPER[resolution], f"share_low_s{FIELD_SHARE}_n{resolution}",
            f"share_a_s{FIELD_SHARE}_tau0001_n{resolution}", f"share_b_s{FIELD_SHARE}_n{resolution}",
            f"share_a_s{FIELD_SHARE}_tau1_n{resolution}"]


def window_of(field: np.ndarray, resolution: int) -> np.ndarray:
    """The window's nodes of a full field on the nodes of W / dx = VORTICITY_RESOLUTION."""
    first_x, last_x = (int(round((VORTICITY_WINDOW[index] + 1.0) * resolution)) for index in (0, 1))
    first_y, last_y = (int(round((VORTICITY_WINDOW[index] + 1.0) * resolution)) for index in (2, 3))
    part = field[first_x:last_x, first_y:last_y].astype(np.float32)
    factor = resolution // VORTICITY_RESOLUTION
    if factor > 1:
        part = part.reshape(part.shape[0] // factor, factor, part.shape[1] // factor, factor).mean(axis=(1, 3))
    return part


def export_fields(refresh: bool = False) -> list:
    """data/dipole_share_<run>_fields.npz of every run of field_runs that is finished here and has no file yet
    (refresh: every finished run)."""
    written = []
    for resolution in (500, 1000):
        for run in field_runs(resolution):
            directory = dipole.run_directory(run)
            path = style.HERE / "data" / f"dipole_share_{run}_fields.npz"
            if not (directory / "summary.json").exists() or (path.exists() and not refresh):
                continue
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            vorticity, departure, stream = [], [], []
            for moment in FIELD_TIMES:
                with np.load(directory / "fields" / f"field_{int(round(moment / summary['timestep'])):08d}.npz") as stored:
                    full = stored["vorticity"].astype(np.float64)
                    vorticity.append(window_of(full, resolution))
                    if "spin_departure" in stored.files:
                        departure.append(window_of(stored["spin_departure"], resolution))
                psi = tool.block_average(tool.stream_function(full, dipole.HALF_WIDTH / resolution),
                                         resolution // STREAM_RESOLUTION)
                stream.append(psi[psi.shape[0] // 2:, psi.shape[1] // 2:].astype(np.float32))
            count = 2 * VORTICITY_RESOLUTION
            axis = -1.0 + (np.arange(count) + 0.5) * 2.0 / count
            stream_count = 2 * STREAM_RESOLUTION
            stream_axis = -1.0 + (np.arange(stream_count) + 0.5) * 2.0 / stream_count
            data = {"time": np.array(FIELD_TIMES, dtype=np.float32),
                    "x_vorticity": axis[(axis > VORTICITY_WINDOW[0]) & (axis < VORTICITY_WINDOW[1])].astype(np.float32),
                    "y_vorticity": axis[(axis > VORTICITY_WINDOW[2]) & (axis < VORTICITY_WINDOW[3])].astype(np.float32),
                    "vorticity": np.stack(vorticity),
                    "x_stream": stream_axis[stream_count // 2:].astype(np.float32),
                    "y_stream": stream_axis[stream_count // 2:].astype(np.float32),
                    "stream_function": np.stack(stream)}
            if departure:
                data["spin_departure"] = np.stack(departure)
            np.savez_compressed(path, **data)
            written.append(path.name)
    return written


def label_of(row: dict) -> str:
    if row["series"] == "upper":
        return r"Newtonian, $\nu$"
    if row["series"] == "lower":
        return r"Newtonian, $\nu\,(1 - s/2)$"
    if row["series"] == "a":
        return rf"A: $\gamma = 0$, $\tau = {row['relaxation_time']:g}\,W/U$"
    return r"B: $\gamma = (\mu + \kappa/2)\,j$"


def looks() -> dict:
    """series key -> line keywords; the same key has the same look in both figures."""
    result = {"upper": {"color": style.INK, "linewidth": 1.1, "linestyle": "-"},
              "lower": {"color": style.INK, "linewidth": 1.1, "linestyle": (0, (4, 2))},
              "b": {"color": style.SERIES[3][0], "linewidth": 1.1, "linestyle": "-", "marker": style.SERIES[3][1]}}
    for index, tag in enumerate(TIME_TAGS):
        result[f"a_{tag}"] = {"color": style.SERIES[index][0], "linewidth": 1.1, "linestyle": "-",
                              "marker": style.SERIES[index][1]}
    return result


def key_of(row: dict) -> str:
    if row["series"] != "a":
        return row["series"]
    return "a_" + next(tag for tag, value in dipole.SHARE_RELAXATION_TIMES.items() if value == row["relaxation_time"])


def main() -> None:
    style.setup()
    written = export_fields(refresh="--refresh" in sys.argv[1:])
    print(f"[quicklook_dipole_share] fields: {len(written)} files" + (": " + ", ".join(written) if written else ""))
    if not style.exists(TABLE):
        return
    runs = style.load_json(TABLE)["runs"]
    chosen = {label: row for label, row in runs.items() if row["resolution"] == RESOLUTION}
    upper = next((row for row in chosen.values() if row["series"] == "upper"), None)
    fine = {label: row for label, row in runs.items() if row["resolution"] == FINE_RESOLUTION}
    styles = looks()

    # ---- Z(t), one panel per s
    figure, axes = plt.subplots(1, 4, figsize=(style.WIDE, 0.36 * style.WIDE), sharey=True)
    handles = {}
    for axis, (tag, share), letter in zip(axes, dipole.SHARE_VALUES.items(), "abcd"):
        rows = [upper] if upper is not None else []
        rows += [row for row in chosen.values() if row["share_tag"] == tag]
        for row in sorted(rows, key=lambda item: ("upper", "lower", "a", "b").index(item["series"])):
            keywords = {key: value for key, value in styles[key_of(row)].items() if key != "marker"}
            series = row["series_data"]
            # the baselines are drawn over the runs (series A with a small tau lies under the lower baseline)
            line, = axis.plot(series["time"], series["enstrophy"],
                              zorder=4 if row["series"] in ("upper", "lower") else 2, **keywords)
            handles.setdefault(label_of(row), line)
        axis.set_xlim(0.2, 1.0)
        axis.set_ylim(100.0, 2200.0)
        axis.set_yscale("log")
        axis.set_xlabel(style.math(r"t\,U\,/\,W"))
        axis.text(0.96, 0.95, rf"$s = {share:g}$", transform=axis.transAxes, ha="right", va="top",
                  fontsize=style.FONT_SIZE - 1.0)
        style.panel_letter(axis, letter)
    axes[0].set_ylabel(style.math(rf"{style.ENSTROPHY}\,/\,U^{{2}}"))
    figure.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=style.FONT_SIZE - 1.5,
                  handlelength=2.2, columnspacing=1.4, frameon=False)
    figure.tight_layout(rect=(0.0, 0.17, 1.0, 1.0))
    style.save(figure, "quicklook_dipole_share_enstrophy")
    print("[quicklook_dipole_share] quicklook_dipole_share_enstrophy.pdf, .png")

    # ---- the counts and two measures against s
    def second_peak(row: dict):
        peak = row["enstrophy_peaks"][1] or row["second_peak_any"]
        return np.nan if peak is None else peak[1]

    panels = (("cells", lambda row: row["stream"]["cells_largest"][0]),
              ("maxima of smoothed " + style.math(r"|\omega|"), lambda row: row["vortex_count_largest_smooth"][0]),
              ("second maximum of " + style.math(rf"{style.ENSTROPHY}\,/\,U^{{2}}"), second_peak),
              ("largest wall " + style.math(r"|\omega|\,W/U"), lambda row: row["wall_vorticity_largest_whole"]))
    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.72 * style.WIDE))
    handles = {}
    for axis, (title, value), letter in zip(axes.ravel(), panels, "abcd"):
        groups = {}
        for row in chosen.values():
            if row["series"] != "upper":
                groups.setdefault(key_of(row), []).append(row)
        if upper is not None:
            line = axis.axhline(value(upper), **{key: item for key, item in styles["upper"].items()})
            handles.setdefault(label_of(upper), line)
        for key, rows in groups.items():
            rows = sorted(rows, key=lambda item: item["share"])
            keywords = dict(styles[key])
            if key == "lower":
                # an open square over the runs' markers
                keywords.update(marker="s", markerfacecolor="none", markersize=style.MARKER_SIZE + 3.0, zorder=4)
            else:
                keywords.update(markersize=style.MARKER_SIZE)
            line, = axis.plot([row["share"] for row in rows], [value(row) for row in rows], **keywords)
            handles.setdefault(label_of(rows[0]), line)
        # the runs at the finer resolution: crosses in the series' colour beside the point they repeat
        for row in fine.values():
            if row["series"] == "upper":
                axis.axhline(value(row), color=style.INK, linewidth=0.7, linestyle=(0, (1, 2)), zorder=1)
                continue
            axis.plot([row["share"] + FINE_SHIFT], [value(row)], linestyle="none", marker="x",
                      color=styles[key_of(row)]["color"], markersize=style.MARKER_SIZE + 1.0, markeredgewidth=1.0,
                      zorder=5)
        if any(row["series"] != "upper" for row in fine.values()):
            cross, = axis.plot([], [], linestyle="none", marker="x", color=style.INK,
                               markersize=style.MARKER_SIZE + 1.0, markeredgewidth=1.0)
            handles.setdefault(style.math(rf"W/\Delta x = {FINE_RESOLUTION}") + " (crosses; dotted line)", cross)
        if title == "cells" or title.startswith("maxima"):
            axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.set_xlim(0.15, 1.1)
        axis.set_xticks([0.25, 0.5, 0.75, 1.0])
        axis.set_xlabel(style.math(r"s = \kappa\,/\,(\mu + \kappa)"))
        axis.set_ylabel(title)
        style.panel_letter(axis, letter)
    figure.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=style.FONT_SIZE - 1.5,
                  handlelength=2.2, columnspacing=1.4, frameon=False)
    figure.tight_layout(rect=(0.0, 0.1, 1.0, 1.0))
    style.save(figure, "quicklook_dipole_share_counts")
    print("[quicklook_dipole_share] quicklook_dipole_share_counts.pdf, .png")


if __name__ == "__main__":
    main()
