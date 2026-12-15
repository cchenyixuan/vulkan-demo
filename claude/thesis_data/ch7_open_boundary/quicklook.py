"""
quicklook.py - quick-look figures and the data of thesis chapter 7, cases C2 - C4 (open surfaces on mesh walls;
experiment/open_boundary/duct.py and junction.py, claude/open_boundary_report.md). The thesis figures are drawn
elsewhere from data/.

    fig_c2_nozzle_axis       the FDA nozzle, throat Reynolds number 500: the axis velocity along x; the runs as lines,
                             the five PIV sets as markers
    fig_c2_nozzle_profiles   u(r) at the PIV stations (one panel each)
    fig_c2_nozzle_pressure   the wall pressure from its value at x = 8 d; the PIV sets that give it
    fig_c3_stenosis_axis     the cosine stenosis: the axis velocity along x; the DNS at whole diameters
    fig_c3_stenosis_profiles u(r) at x / D = 0 .. 10
    fig_c4_junction          the pipe junction: the speed and the streamlines in the mid-plane, one panel per run
                             (the last window's mean; the run without offset is unsteady), with the left outlet's
                             share of the outflow and the power loss of that window

    data/<run>.json          written by `duct.py compare` (the run's axis velocity, wall pressure, profiles at the
                             stations, the reference values at the same stations)
    data/<run>_field.npz     the junction runs: the last window's means in the mid-plane slab (edges, u, v, w, p)
    data/<run>_summary.json  the junction runs' summaries

The runs are lines (continuous fields), the references markers or black lines, as in the other chapters' figures.

Run from the repository root:  python claude/thesis_data/ch7_open_boundary/quicklook.py
"""
import importlib.util
import json
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
specification = importlib.util.spec_from_file_location("style", HERE.parent / "ch6_micropolar" / "style.py")
style = importlib.util.module_from_spec(specification)
specification.loader.exec_module(style)

DATA = HERE / "data"
LOGS = REPOSITORY_ROOT / "logs" / "open_boundary"
# run -> the label of its line
# the nozzle: the run with the difference form of the pressure term (window t = 21 - 42), and the run with the
# default pressure term on the short outlet (window t = 42 - 63), which passes 0.905 of the flow rate
NOZZLE_RUNS = {"nozzle_re500_n20_long_difference": "pressure term: difference",
               "nozzle_re500_n20": "default pressure term"}
STENOSIS_RUNS = {"stenosis_re500_n40_difference": "pressure term: difference",
                 "stenosis_re500_n40": "default pressure term"}
JUNCTION_RUNS = {"junction_offset1_n32": "offset $D$", "junction_offset0_n32": "no offset",
                 "junction_offset1_n40": r"offset $D$, $D/\Delta x = 40$",
                 # c0 = 40 U: the replay from the checkpoint at t = 30.9 (the same trajectory as the first run up
                 # to there, failed at t = 85.1; the first run failed at t = 36.1)
                 "junction_offset0_n32_c40_replay": r"no offset, $c_0 = 40U$"}
REFERENCE_MARKERS = ("o", "s", "^", "D", "v")


def save(figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        figure.savefig(HERE / f"{stem}.{suffix}", dpi=style.RASTER_DPI)
    plt.close(figure)
    print(f"[ch7_open_boundary] {stem}.pdf, .png")


def load(runs: dict) -> dict:
    return {name: json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")) for name in runs
            if (DATA / f"{name}.json").exists()}


def run_line(index: int) -> dict:
    colour, _ = style.SERIES[index]
    return {"color": colour, "linewidth": 1.2, "linestyle": ("-", (0, (5, 2)), (0, (1, 1.5)))[index % 3]}


def reference_marker(index: int) -> dict:
    return {"linestyle": "none", "marker": REFERENCE_MARKERS[index % len(REFERENCE_MARKERS)], "markersize": 3.0,
            "markerfacecolor": "none", "markeredgecolor": style.INK, "markeredgewidth": 0.6}


def nozzle_figures() -> None:
    runs = load(NOZZLE_RUNS)
    if not runs:
        return
    first = next(iter(runs.values()))
    figure, axis = plt.subplots(figsize=(style.WIDE, 0.42 * style.WIDE), constrained_layout=True)
    for index, (code, (places, values)) in enumerate(sorted(first["reference_axis"].items())):
        axis.plot(places, values, label=f"PIV set {code}", **reference_marker(index))
    for index, (name, run) in enumerate(runs.items()):
        axis.plot(run["axis"]["x"], run["axis"]["velocity"], label=NOZZLE_RUNS[name], **run_line(index))
    axis.set_xlabel(style.math(r"x\,/\,d"))
    axis.set_ylabel(style.math(r"u(0, x)\,/\,U"))
    axis.set_xlim(-24.0, 24.0)
    axis.legend(frameon=False, fontsize=style.FONT_SIZE - 2, ncol=2)
    save(figure, "fig_c2_nozzle_axis")

    stations = sorted(first["stations"], key=float)
    columns = 4
    rows = int(np.ceil(len(stations) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(style.WIDE, 0.27 * style.WIDE * rows), constrained_layout=True,
                                squeeze=False)
    for panel, place in zip(axes.ravel(), stations):
        for index, (code, (radius, velocity)) in enumerate(sorted(first["stations"][place]["reference"].items())):
            radius, velocity = np.abs(np.array(radius)), np.array(velocity)
            panel.plot(radius, velocity, **reference_marker(index))
        for index, (name, run) in enumerate(runs.items()):
            if place in run["stations"]:
                panel.plot(run["stations"][place]["radius"], run["stations"][place]["velocity"], **run_line(index))
        panel.set_title(style.math(rf"x / d = {float(place):g}"), fontsize=style.FONT_SIZE - 1)
        panel.set_xlim(0.0, 1.5 if float(place) > 0.0 or float(place) < -10.0 else 0.75)
    for panel in axes.ravel()[len(stations):]:
        panel.set_visible(False)
    for panel in axes[-1]:
        panel.set_xlabel(style.math(r"r\,/\,d"))
    for panel in axes[:, 0]:
        panel.set_ylabel(style.math(r"u\,/\,U"))
    save(figure, "fig_c2_nozzle_profiles")

    figure, axis = plt.subplots(figsize=(style.NARROW * 1.3, style.NARROW), constrained_layout=True)
    for index, (code, (places, values)) in enumerate(sorted(first["reference_pressure"].items())):
        places, values = np.array(places), np.array(values)
        axis.plot(places, values - np.interp(8.0, places, values), label=f"PIV set {code}", **reference_marker(index))
    for index, (name, run) in enumerate(runs.items()):
        places, values = np.array(run["axis"]["x"]), np.array(run["wall_pressure"])
        axis.plot(places, values - np.interp(8.0, places, values), label=NOZZLE_RUNS[name], **run_line(index))
    axis.set_xlabel(style.math(r"x\,/\,d"))
    axis.set_ylabel(style.math(r"(p_w - p_w(8 d))\,/\,(\rho U^2)"))
    axis.set_xlim(-24.0, 12.0)
    axis.legend(frameon=False, fontsize=style.FONT_SIZE - 2)
    save(figure, "fig_c2_nozzle_pressure")


def stenosis_figures() -> None:
    runs = load(STENOSIS_RUNS)
    if not runs:
        return
    first = next(iter(runs.values()))
    figure, axis = plt.subplots(figsize=(style.WIDE, 0.42 * style.WIDE), constrained_layout=True)
    stations = sorted(first["stations"], key=float)
    axis.plot([float(place) for place in stations], [first["stations"][place]["axis_reference"] for place in stations],
              label="Varghese et al. 2007", **reference_marker(0))
    for index, (name, run) in enumerate(runs.items()):
        axis.plot(run["axis"]["x"], run["axis"]["velocity"], label=STENOSIS_RUNS[name], **run_line(index))
    axis.set_xlabel(style.math(r"x\,/\,D"))
    axis.set_ylabel(style.math(r"u(0, x)\,/\,U"))
    axis.set_xlim(-3.0, 16.0)
    axis.legend(frameon=False, fontsize=style.FONT_SIZE - 1)
    save(figure, "fig_c3_stenosis_axis")

    chosen = [place for place in stations if 0.0 <= float(place) <= 10.0 and float(place) % 2 == 0] \
        + [place for place in stations if float(place) in (1.0, 12.0)]
    chosen = sorted(set(chosen), key=float)
    columns = 4
    rows = int(np.ceil(len(chosen) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(style.WIDE, 0.27 * style.WIDE * rows), constrained_layout=True,
                                squeeze=False)
    for panel, place in zip(axes.ravel(), chosen):
        radius, velocity = (np.array(values) for values in first["stations"][place]["reference"])
        panel.plot(radius[radius >= 0.0], velocity[radius >= 0.0], **style.EXACT)
        for index, (name, run) in enumerate(runs.items()):
            panel.plot(run["stations"][place]["radius"], run["stations"][place]["velocity"], **run_line(index))
        panel.set_title(style.math(rf"x / D = {float(place):g}"), fontsize=style.FONT_SIZE - 1)
        panel.set_xlim(0.0, 0.5)
    for panel in axes.ravel()[len(chosen):]:
        panel.set_visible(False)
    for panel in axes[-1]:
        panel.set_xlabel(style.math(r"r\,/\,D"))
    for panel in axes[:, 0]:
        panel.set_ylabel(style.math(r"u\,/\,U"))
    save(figure, "fig_c3_stenosis_profiles")


def junction_figures() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    panels = []
    for name in JUNCTION_RUNS:
        directory = LOGS / "junction" / name
        windows = sorted((directory / "fields").glob("w*.npz")) if directory.exists() else []
        if windows and (directory / "summary.json").exists():
            shutil.copyfile(windows[-1], DATA / f"{name}_field.npz")
            shutil.copyfile(directory / "summary.json", DATA / f"{name}_summary.json")
        if (DATA / f"{name}_field.npz").exists():
            panels.append(name)
    if not panels:
        return
    figure, axes = plt.subplots(1, len(panels), figsize=(style.WIDE, 0.52 * style.WIDE), constrained_layout=True,
                                squeeze=False)
    image = None
    for panel, name in zip(axes[0], panels):
        with np.load(DATA / f"{name}_field.npz") as archive:
            edges = archive["edges"]
            count, first, second = archive["count"], archive["velocity_x"], archive["velocity_y"]
        centres = 0.5 * (edges[1:] + edges[:-1])
        speed = np.ma.masked_where(count < 0.5, np.hypot(first, second))
        image = panel.pcolormesh(edges, edges, speed.T, cmap=style.FIELD_MAGNITUDE, vmin=0.0, vmax=2.0,
                                 rasterized=True)
        filled = count >= 0.5
        panel.streamplot(centres, centres, np.where(filled, first, 0.0).T, np.where(filled, second, 0.0).T,
                         color="white", linewidth=0.4, density=1.6, arrowsize=0.4)
        summary = json.loads((DATA / f"{name}_summary.json").read_text(encoding="utf-8"))
        means = summary["window_means"]
        # two lines: the run; the left outlet's share of the outflow and the power loss over rho U^3 D^2 (a failed
        # run's last window takes in the failure, so its title gives the time of the failure; the field is the last
        # window written before it)
        second_line = (f"failed at t = {summary['time']:.1f}" if summary["end_reason"].startswith("failed")
                       else f"share {means['left_share']:.3f}, loss {means['power_loss']:.2f}")
        panel.set_title(f"{JUNCTION_RUNS[name]}\n{second_line}", fontsize=style.FONT_SIZE - 2)
        panel.set_aspect("equal")
        panel.set_xlim(-2.5, 2.5)
        panel.set_ylim(-2.5, 2.5)
        panel.set_xlabel(style.math(r"x\,/\,D"))
    axes[0][0].set_ylabel(style.math(r"y\,/\,D"))
    figure.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label=style.math(r"|u|\,/\,U"))
    save(figure, "fig_c4_junction")


def main() -> int:
    style.setup()
    nozzle_figures()
    stenosis_figures()
    junction_figures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
