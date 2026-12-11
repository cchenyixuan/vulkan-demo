"""
Figure 09 - where a micropolar fluid differs from a Newtonian one: the relative change D of the torque between
concentric cylinders (R1 = 4 g, R2 = 5 g, w_b = 0) over the coupling number N_c = sqrt(kappa / (2 mu + kappa)) and
m_l = g / (2 l), from the closed form, with the runs on it.

D = T / T_N - 1: the torque on the turning cylinder over that of the Newtonian fluid of viscosity mu + kappa / 2,
minus one.

  (a) the map of D from the closed form (colours, white lines of equal D); the symbols mark the parameters of the
      twelve runs, one symbol per kappa / mu, the same as in (b)
  (b) D against m along the three columns of (a): closed form (lines) and what the runs give (symbols)

Runs: experiment/wall_crossing/micropolar_couette.py (logs/micropolar_mechanism/couette/<run>/summary.json); D of a run =
its torque from the profile fit over that of the Newtonian control of the same resolution, minus one. The numbers
the figure draws are kept as data/fig_09_effect_map.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_09_effect_map.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

import style
from experiment.validation import micropolar_couette_reference as reference
from experiment.wall_crossing import micropolar_couette as couette

STEM = "fig_09_effect_map"
EXPORT = style.HERE / "data" / f"{STEM}.json"
# (kappa / mu, m) -> the run drawn (the finest there is)
CHOSEN = {(3.0, 1): "n100_l50", (3.0, 2): "n200_l50", (3.0, 5): "n200_l20", (3.0, 10): "n200_l10",
          (1.0, 1): "n100_l50_k1", (1.0, 2): "n100_l25_k1", (1.0, 5): "n100_l10_k1", (1.0, 10): "n100_l05_k1",
          (0.5, 1): "n100_l50_k05", (0.5, 2): "n100_l25_k05", (0.5, 5): "n100_l10_k05", (0.5, 10): "n100_l05_k05"}
FALLBACK = {"n200_l50": "n100_l25"}
LEVELS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def plain_ticks(axis, values: list) -> None:
    """Ticks of a logarithmic axis written as plain numbers."""
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def coupling_number(ratio):
    return np.sqrt(ratio / (2.0 + ratio))


def exact_change(ratio: float, half_gap_over_length: float) -> float:
    """D of the closed form for kappa / mu = ratio and m = a / l."""
    far = couette.WALL_SPEED * 2.0 * couette.HALF_GAP / couette.REYNOLDS_NEWTONIAN_LIMIT
    solver = reference.solver_parameters_from_design(far, ratio, couette.HALF_GAP / half_gap_over_length)
    solution = reference.solve_micropolar_couette(
        couette.INNER, couette.OUTER, couette.DENSITY * (solver.viscosity - solver.coupling_coefficient),
        couette.DENSITY * solver.coupling_coefficient, couette.DENSITY * solver.viscosity_rotation,
        couette.WALL_SPEED, 0.0, 0.0, 0.0)
    newtonian = reference.newtonian_torque_per_unit_length(couette.DENSITY * far, couette.INNER, couette.OUTER,
                                                           couette.WALL_SPEED, 0.0)
    return reference.torque_per_unit_length_from_constant(solution) / newtonian - 1.0


def export() -> dict:
    """The runs' torque changes (from the run logs when they are here, else the kept copy)."""
    def summary(run: str):
        path = couette.OUT_ROOT / run / "summary.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    rows = []
    for (ratio, half_gap_over_length), run in CHOSEN.items():
        mine = summary(run) or summary(FALLBACK.get(run, ""))
        if mine is None:
            continue
        control = summary(f"n{mine['parameters']['resolution']:03d}_newtonian")
        if control is None:
            continue
        rows.append({"run": mine["name"], "coupling_ratio": ratio, "half_gap_over_length": half_gap_over_length,
                     "resolution": mine["parameters"]["resolution"],
                     "length_over_spacing": mine["parameters"]["length_over_spacing"],
                     "change": mine["torque_fit"] / control["torque_fit"] - 1.0,
                     "change_exact": mine["exact_torque_inner"] / control["exact_torque_inner"] - 1.0})
    if len(rows) == len(CHOSEN):
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
        return {"rows": rows}
    return {"rows": json.loads(EXPORT.read_text(encoding="utf-8"))}


def main() -> None:
    style.setup()
    rows = export()["rows"]
    numbers = np.linspace(0.04, 0.96, 70)
    ratios = 2.0 * numbers ** 2 / (1.0 - numbers ** 2)
    lengths = np.geomspace(0.7, 30.0, 70)
    change = np.array([[exact_change(ratio, half_gap_over_length) for ratio in ratios]
                       for half_gap_over_length in lengths])

    figure, (map_axis, line_axis) = plt.subplots(1, 2, figsize=(style.WIDE, 0.43 * style.WIDE))
    norm = LogNorm(vmin=0.3, vmax=80.0)
    image = map_axis.pcolormesh(numbers, lengths, 100.0 * change, norm=norm, cmap=style.FIELD_MAGNITUDE,
                                shading="gouraud", rasterized=True)
    lines = map_axis.contour(numbers, lengths, 100.0 * change, levels=LEVELS, colors="white", linewidths=0.6)
    # the labels on the right of the runs, each at its line's height there
    column = int(np.argmin(np.abs(numbers - 0.87)))
    labelled = LEVELS[2:-1]
    places = [(numbers[column], float(np.interp(level, 100.0 * change[::-1, column], lengths[::-1])))
              for level in labelled]
    map_axis.clabel(lines, levels=labelled, fmt=lambda value: f"{value:g} %", fontsize=style.FONT_SIZE - 2.0,
                    inline_spacing=2, manual=places)
    # where the twelve runs sit in the map: the symbols of (b), one per kappa / mu
    symbol_of = {3.0: 0, 1.0: 1, 0.5: 2}
    for row in rows:
        map_axis.plot(coupling_number(row["coupling_ratio"]), row["half_gap_over_length"],
                      **{**style.run_markers(symbol_of[row["coupling_ratio"]]), "markersize": 5.4,
                         "markeredgecolor": "white", "markeredgewidth": 0.8})
    key = map_axis.legend(
        [plt.Line2D([], [], color="white", linewidth=0.9),
         plt.Line2D([], [], linestyle="none", marker="o", markersize=5.0, markerfacecolor=style.MUTED,
                    markeredgecolor="white", markeredgewidth=0.8)],
        ["closed form: lines of equal " + style.math("D"), "the runs (symbols as in (b))"], loc="upper left",
        fontsize=style.FONT_SIZE - 2.5, frameon=True, framealpha=0.6, facecolor="#101018", edgecolor="none",
        fancybox=False, borderaxespad=0.3, handletextpad=0.4, labelcolor="white", handlelength=1.6)
    key.set_zorder(5)
    map_axis.set_yscale("log")
    plain_ticks(map_axis.yaxis, [1, 2, 5, 10, 20])
    map_axis.set_xlim(numbers[0], numbers[-1])
    map_axis.set_ylim(lengths[0], lengths[-1])
    map_axis.set_xlabel(style.math(r"N_c = \sqrt{\kappa\,/\,(2\mu + \kappa)}"))
    map_axis.set_ylabel(style.math(style.GAP_OVER_TWO_LENGTHS))
    upper = map_axis.secondary_xaxis("top", functions=(lambda value: value, lambda value: value))
    marks = [0.1, 0.5, 1.0, 3.0, 10.0]
    upper.set_xticks([float(coupling_number(mark)) for mark in marks])
    upper.set_xticklabels([f"{mark:g}" for mark in marks])
    upper.set_xlabel(style.math(r"\kappa\,/\,\mu"), labelpad=3.0)
    bar = figure.colorbar(image, ax=map_axis, pad=0.03, fraction=0.05, ticks=[0.5, 1, 2, 5, 10, 20, 50])
    bar.ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    bar.ax.minorticks_off()
    bar.set_label(style.math("D") + " (%)", labelpad=1.0)

    dense = np.geomspace(0.7, 30.0, 120)
    exact_styles = [style.EXACT, {**style.EXACT, **style.RULE}, {**style.EXACT, **style.FIRST_ORDER}]
    handles, names = [], []
    for index, ratio in enumerate((3.0, 1.0, 0.5)):
        line_axis.plot(dense, [100.0 * exact_change(ratio, value) for value in dense], **exact_styles[index])
        mine = sorted((row for row in rows if row["coupling_ratio"] == ratio),
                      key=lambda row: row["half_gap_over_length"])
        markers = {**style.run_markers(index), "markersize": 4.6}
        line_axis.plot([row["half_gap_over_length"] for row in mine], [100.0 * row["change"] for row in mine],
                       **markers)
        # one legend entry per kappa / mu: its line (closed form) with its symbol (runs) on it
        handles.append(plt.Line2D([], [], **{**markers, **exact_styles[index]}, markevery=None))
        handles[-1].set_markerfacecolor(markers["markerfacecolor"])
        handles[-1].set_markeredgecolor(markers["markeredgecolor"])
        names.append(style.math(rf"\kappa\,/\,\mu = {ratio:g}"))
    line_axis.set_xscale("log")
    line_axis.set_yscale("log")
    line_axis.set_xlim(0.7, 30.0)
    line_axis.set_ylim(0.3, 80.0)
    plain_ticks(line_axis.xaxis, [1, 2, 5, 10, 20])
    plain_ticks(line_axis.yaxis, [0.5, 1, 2, 5, 10, 20, 50])
    line_axis.set_xlabel(style.math(style.GAP_OVER_TWO_LENGTHS))
    line_axis.set_ylabel("torque increase " + style.math("D") + " (%)")
    line_axis.legend(handles, names, loc="lower left", handletextpad=0.5, borderaxespad=0.6, handlelength=3.0)
    line_axis.text(0.96, 0.95, "lines: closed form\nsymbols: the runs", transform=line_axis.transAxes, ha="right",
                   va="top", fontsize=style.FONT_SIZE - 1.0, linespacing=1.3)
    style.panel_letter(map_axis, "a", x=-0.2, y=1.16)
    style.panel_letter(line_axis, "b", x=-0.2, y=1.16)
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.8, wspace=0.5)
    style.save(figure, STEM)
    errors = [(row["change"] - row["change_exact"]) / row["change_exact"] for row in rows]
    print(f"  {len(rows)} runs; D of a run against the closed form: {100 * min(errors):+.1f} % to "
          f"{100 * max(errors):+.1f} % of D")


if __name__ == "__main__":
    main()
