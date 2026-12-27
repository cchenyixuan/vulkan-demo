"""
cavity_accuracy_figure.py JSON_DIRECTORY OUTPUT_PREFIX - the two figures of the cavity accuracy comparison, from the
JSONs of cavity_accuracy.py summary (ours_k1_n<N>.json, ours_k2_n<N>.json, ds_n<N>_v4.json = DualSPHysics with
density diffusion and no shifting, ds_n<N>_v1.json = DualSPHysics with the settings of its own laminar example):

    <prefix>_convergence.{png,pdf}   |deviation from Marchi et al. (2021)| of psi_min, u_min, v_max, v_min against the
                                     number of cells per side, one panel per quantity
    <prefix>_profiles_n<N>.{png,pdf} the two centre-line profiles with the benchmark's points, and the point-wise
                                     difference SPH - benchmark, at the finest resolution every code has

Colours: the validated categorical palette of the chart guidance (blue, orange, aqua, yellow, in this fixed order);
every series also has its own marker, and the numbers are in the report's table.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

SERIES = [                                # key, file pattern, label, colour, marker, filled
    ("ours_k1", "ours_k1_n{n}.json", "this work, one card", "#2a78d6", "o", True),
    ("ours_k2", "ours_k2_n{n}.json", "this work, two cards", "#eb6834", "s", False),
    ("ds_v4", "ds_n{n}_v4.json", "DualSPHysics, no shifting", "#1baf7a", "^", True),
    ("ds_v1", "ds_n{n}_v1.json", "DualSPHysics, ADV shifting", "#eda100", "D", True),
]
RESOLUTIONS = (250, 500, 1000)
QUANTITIES = (("psi_min", r"$\psi_{\min}$"), ("u_min", r"$u_{\min}$"), ("v_max", r"$v_{\max}$"), ("v_min", r"$v_{\min}$"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2dd"


def style() -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5,
                         "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.dpi": 220, "pdf.fonttype": 42})


def load(directory: pathlib.Path) -> dict:
    data = {}
    for key, pattern, *_ in SERIES:
        for resolution in RESOLUTIONS:
            path = directory / pattern.format(n=resolution)
            if path.exists():
                data[(key, resolution)] = json.loads(path.read_text(encoding="utf-8"))
    return data


def convergence(data: dict, prefix: str) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(7.4, 2.35), sharey=True)
    for axis, (quantity, label) in zip(axes, QUANTITIES):
        for key, _, name, colour, marker, filled in SERIES:
            points = [(resolution, abs(data[(key, resolution)]["extrema"][quantity]["deviation_percent"]))
                      for resolution in RESOLUTIONS if (key, resolution) in data]
            if not points:
                continue
            x, y = zip(*points)
            axis.plot(x, y, color=colour, marker=marker, markersize=5.5, linewidth=1.3,
                      markerfacecolor=colour if filled else "white", markeredgecolor=colour, markeredgewidth=1.2,
                      label=name, zorder=3 if filled else 4)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(RESOLUTIONS)
        axis.set_xticklabels([str(value) for value in RESOLUTIONS])
        axis.minorticks_off()
        axis.grid(True, axis="y")
        axis.set_title(label, fontsize=9, color=INK)
        axis.set_xlabel("cells per side")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("|deviation from benchmark| (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0), fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    for extension in ("png", "pdf"):
        figure.savefig(f"{prefix}_convergence.{extension}")
    plt.close(figure)


def profiles(data: dict, prefix: str) -> None:
    for resolution in RESOLUTIONS:
        present = [item for item in SERIES if (item[0], resolution) in data]
        if len({item[0][:2] for item in present}) < 2:           # needs ours and DualSPHysics
            continue
        figure, axes = plt.subplots(2, 2, figsize=(7.4, 4.6), sharex="col",
                                    gridspec_kw={"height_ratios": (1.5, 1.0)})
        for column, (line, coordinate, component) in enumerate((("u", "y", "u"), ("v", "x", "v"))):
            top, bottom = axes[0, column], axes[1, column]
            reference = None
            for key, _, name, colour, marker, filled in present:
                result = data[(key, resolution)]
                position = np.array(result["profiles"]["position"])
                valid = np.array(result["profiles"]["valid"])
                values = np.where(valid, np.array(result["profiles"][line]), np.nan)
                top.plot(position, values, color=colour, linewidth=1.3, label=name,
                         linestyle="-" if filled else (0, (4, 2)))
                errors = result["errors"][line]
                reference = (errors["position"], errors["marchi2021"])
                bottom.plot(errors["position"], errors["error"], color=colour, marker=marker, markersize=4.5,
                            linewidth=1.0, markerfacecolor=colour if filled else "white", markeredgecolor=colour,
                            markeredgewidth=1.1, label=name)
            top.plot(reference[0], reference[1], linestyle="none", marker="o", markersize=3.6, markerfacecolor="white",
                     markeredgecolor=INK, markeredgewidth=0.8, label="Marchi et al. (2021)", zorder=5)
            bottom.axhline(0.0, color=MUTED, linewidth=0.6)
            top.set_ylabel(f"${component}/U$")
            bottom.set_ylabel(f"${component}/U$ $-$ benchmark")
            bottom.set_xlabel(f"${coordinate}/L$")
            for axis in (top, bottom):
                axis.grid(True, axis="y")
                for side in ("top", "right"):
                    axis.spines[side].set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0), fontsize=8)
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        for extension in ("png", "pdf"):
            figure.savefig(f"{prefix}_profiles_n{resolution}.{extension}")
        plt.close(figure)


def main() -> int:
    directory, prefix = pathlib.Path(sys.argv[1]), sys.argv[2]
    pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    style()
    data = load(directory)
    print("found:", sorted(f"{key} {resolution}" for key, resolution in data))
    convergence(data, prefix)
    profiles(data, prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
