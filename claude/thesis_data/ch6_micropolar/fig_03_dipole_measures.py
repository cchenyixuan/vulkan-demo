"""
Figure 03 - the dipole-wall collision (Re = 625, normal incidence): the Newtonian control against the benchmark of
Clercx & Bruneau (2006), and what a micropolar fluid changes.

  (a) the energy E(t) = K + S: the kinetic energy and, in a micropolar run, the energy S = sum V j |w|^2 / 2 of the
      micro-rotation (the control: S = 0; a micropolar run starts from w = omega / 2, so E(0) = 2 + S(0))
  (b) the enstrophy Z(t)
  (c) the vorticity on the wall x = W at the first collision (the time of each run's largest wall vorticity)
  (d) the path of the positive primary vortex

Lines: the runs (the control, l = W / 100, l = W / 50; in (a), (b) also the control at W / dx = 500 and 250).
Black markers: the benchmark's values (spectral method, a Newtonian fluid): E and Z at t = 0.25, 0.5, 0.75, the two
enstrophy maxima, the vortex at t = 0.6 and 1.

Runs: experiment/wall_crossing/micropolar_dipole.py (logs/micropolar_mechanism/dipole/<run>/samples.npz). What the figure
draws is kept as data/fig_03_dipole_measures.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_03_dipole_measures.py
"""
import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_03_dipole_measures"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
MAIN = ["control_n1000", "mp_l100_n1000", "mp_l50_n1000"]
COARSER = ["control_n500", "control_n250"]
LABELS = {"control_n1000": "Newtonian", "mp_l100_n1000": r"$\ell = W/100$", "mp_l50_n1000": r"$\ell = W/50$",
          "control_n500": r"Newtonian, $W/\Delta x = 500$", "control_n250": r"Newtonian, $W/\Delta x = 250$"}
LINES = {"control_n1000": {"color": style.SERIES[0][0], "linestyle": "-", "linewidth": 1.1},
         "mp_l100_n1000": {"color": style.SERIES[1][0], "linestyle": (0, (5, 1.5)), "linewidth": 1.1},
         "mp_l50_n1000": {"color": style.SERIES[2][0], "linestyle": (0, (1.2, 1.2)), "linewidth": 1.3},
         "control_n500": {"color": style.MUTED, "linestyle": "-", "linewidth": 0.6},
         "control_n250": {"color": style.GRID, "linestyle": "-", "linewidth": 0.6}}
BENCHMARK = {"color": style.INK, "linestyle": "none", "marker": "s", "markersize": 4.2, "markerfacecolor": "white",
             "markeredgewidth": 0.8}
KEYS = ("time", "energy", "enstrophy", "positive_extrema", "wall_fit_vorticity", "fit_y")
# run -> the directories its samples may be in under the tool's output root, the first that exists is used (absent:
# the run's name)
DIRECTORIES = {}


def samples_path(run: str):
    candidates = [dipole.OUT_ROOT / directory / "samples.npz" for directory in DIRECTORIES.get(run, [run])]
    finished = [path for path in candidates if path.with_name("summary.json").exists()]
    present = [path for path in candidates if path.exists()]
    return (finished or present or candidates)[0]


def export() -> dict:
    """The runs' series (from the run logs when the main runs are here, else the kept copy)."""
    if all(samples_path(run).exists() for run in MAIN):
        data = {}
        for run in MAIN + COARSER:
            path = samples_path(run)
            if not path.exists():
                continue
            samples = np.load(path)
            for key in KEYS:
                values = samples[key]
                data[f"{run}__{key}"] = values.astype(np.float32) if values.dtype == np.float64 and key not in (
                    "time", "energy", "enstrophy") else values
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def core_track(times: np.ndarray, extrema: np.ndarray) -> np.ndarray:
    """The positive primary vortex: from the strongest positive extremum at the start, at every sample the kept
    extremum nearest to the last position (the strongest one is at times a wall layer)."""
    track = np.full((times.size, 3), np.nan)
    track[0] = extrema[0, 0]
    last = extrema[0, 0, 1:3]
    for index in range(1, times.size):
        candidates = extrema[index]
        valid = np.isfinite(candidates[:, 0]) & (candidates[:, 0] > 20.0)
        if not valid.any():
            continue
        distance = np.hypot(candidates[:, 1] - last[0], candidates[:, 2] - last[1])
        distance[~valid] = np.inf
        chosen = int(np.argmin(distance))
        if distance[chosen] < 0.08:
            track[index] = candidates[chosen]
            last = candidates[chosen, 1:3]
    # the node-scale jitter of the extremum's position: a running median over three samples
    smooth = track.copy()
    for index in range(1, times.size - 1):
        window = track[index - 1:index + 2, 1:3]
        if np.isfinite(window).all():
            smooth[index, 1:3] = np.median(window, axis=0)
    return smooth


def main() -> None:
    style.setup()
    data = export()
    runs = [run for run in MAIN + COARSER if f"{run}__time" in data]
    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.74 * style.WIDE))
    (energy_axis, enstrophy_axis), (wall_axis, track_axis) = axes
    reference = dipole.BENCHMARK
    for run in reversed(runs):
        times = data[f"{run}__time"]
        energy_axis.plot(times, data[f"{run}__energy"], label=LABELS[run], **LINES[run])
        enstrophy_axis.plot(times, data[f"{run}__enstrophy"], **LINES[run])
    moments = sorted(reference["global"]["SM"])
    energy_axis.plot([0.0] + moments, [reference["initial"]["energy"]] + [reference["global"]["SM"][moment][0]
                                                                         for moment in moments], zorder=5, **BENCHMARK)
    enstrophy_axis.plot([0.0] + moments, [reference["initial"]["enstrophy"]]
                        + [reference["global"]["SM"][moment][1] for moment in moments], zorder=5,
                        label="Clercx & Bruneau", **BENCHMARK)
    peaks = reference["enstrophy_peaks"]["SM"]
    enstrophy_axis.plot([peak[0] for peak in peaks], [peak[1] for peak in peaks], zorder=5,
                        label="their two maxima", **{**BENCHMARK, "marker": "D", "markersize": 4.0})
    energy_axis.set_ylabel(style.math(r"E\,/\,(U^{2} W^{2})") + ",  " + style.math("E = K + S"))
    enstrophy_axis.set_ylabel(style.math(rf"{style.ENSTROPHY}\,/\,U^{{2}}"))
    for axis in (energy_axis, enstrophy_axis):
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    energy_axis.set_ylim(0.4, 2.1)
    enstrophy_axis.set_ylim(0.0, 1000.0)
    handles, names = energy_axis.get_legend_handles_labels()
    order = [names.index(LABELS[run]) for run in runs]
    runs_legend = energy_axis.legend([handles[index] for index in order], [names[index] for index in order],
                                     loc="upper right", borderaxespad=0.6, handlelength=2.6)
    energy_axis.add_artist(runs_legend)
    benchmark_handles, benchmark_names = enstrophy_axis.get_legend_handles_labels()
    energy_axis.legend(benchmark_handles, benchmark_names, loc="lower left", borderaxespad=0.6, handletextpad=0.4)

    # (c) the wall at the first collision
    for run in [run for run in MAIN if run in runs]:
        times = data[f"{run}__time"]
        wall = data[f"{run}__wall_fit_vorticity"]
        window = np.nonzero((times >= dipole.WINDOWS[0][0] - 1e-9) & (times <= dipole.WINDOWS[0][1] + 1e-9))[0]
        sample = window[int(np.nanargmax(np.nanmax(np.abs(wall[window]), axis=1)))]
        along = data[f"{run}__fit_y"]
        upper = along > 0.0
        wall_axis.plot(along[upper], wall[sample][upper],
                       label=LABELS[run] + rf", $t = {times[sample]:.3f}$", **LINES[run])
    wall_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    wall_axis.set_xlim(0.0, 0.5)
    wall_axis.set_xlabel(style.math(r"y\,/\,W"))
    wall_axis.set_ylabel(style.math(r"\omega_{\mathrm{wall}}\,W\,/\,U"))
    wall_axis.legend(loc="lower right", borderaxespad=0.6, handlelength=2.6)

    # (d) the path of the positive primary vortex
    for run in [run for run in MAIN if run in runs]:
        times = data[f"{run}__time"]
        track = core_track(times, data[f"{run}__positive_extrema"])
        track_axis.plot(track[:, 1], track[:, 2], **LINES[run])
        for moment in (0.6, 1.0):
            sample = int(np.argmin(np.abs(times - moment)))
            track_axis.plot(track[sample, 1], track[sample, 2], marker="o", markersize=3.2, color=LINES[run]["color"],
                            linestyle="none")
    for moment, x, y, _ in reference["primary"]["SM"]:
        track_axis.plot(x, y, zorder=5, **BENCHMARK)
        track_axis.annotate(style.math(rf"t = {moment:g}"), (x, y), textcoords="offset points",
                            xytext=(-8, 5) if moment > 0.8 else (-8, -11), ha="right",
                            fontsize=style.FONT_SIZE - 1.0)
    track_axis.axvline(1.0, color=style.INK, linewidth=0.8)
    track_axis.set_xlim(0.55, 1.02)
    track_axis.set_ylim(0.0, 0.32)
    track_axis.set_xlabel(style.math(r"x_c\,/\,W"))
    track_axis.set_ylabel(style.math(r"y_c\,/\,W"))
    for axis, letter in zip(axes.flat, "abcd"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.1, right=0.985, bottom=0.085, top=0.955, wspace=0.27, hspace=0.3)
    style.save(figure, STEM)


if __name__ == "__main__":
    main()
