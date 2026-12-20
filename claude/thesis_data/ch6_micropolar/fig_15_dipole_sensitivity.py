"""
Figure 15 - the dipole-wall collision against the micro-inertia over four decades and against the initial
micro-rotation (the sensitivity round, part A): W / dx = 500, Re = 625, changes against the Newtonian control.

  (a) the first maximum of the enstrophy Z       (b) the largest vorticity on the wall x = W
  (c) the exchange X integrated from 0 to the first maximum (t_1): the interior (filled, large) and the wall layer
      (open, small, dotted); the changes of (a) and (b) are relative to the Newtonian control

Abscissa: j / j*, j* = gamma / (mu + kappa / 2) the micro-inertia at which w = omega / 2 solves the equations
(j* = 1.5 l^2 at kappa / mu = 3). Filled circles joined by a line: l = W / 50, kappa / mu = 3, w(0) = omega / 2;
open circles: the same with w(0) = 0; squares: kappa / mu = 10, 1 and 0.5 (j = l^2; kappa / mu = 10, mp_l50_k10_n500,
added 2026-12-20); triangle: l = W / 25 (j = l^2).
Every point is a run; there is no reference for this case.

Table: claude/micropolar_crossing/dipole_sensitivity.json (experiment/wall_crossing/micropolar_dipole_sensitivity.py
sensitivity). What the figure draws is kept as data/fig_15_dipole_sensitivity.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_15_dipole_sensitivity.py
"""
import json

import matplotlib.pyplot as plt

import style

STEM = "fig_15_dipole_sensitivity"
EXPORT = style.HERE / "data" / f"{STEM}.json"
TABLE = "claude/micropolar_crossing/dipole_sensitivity.json"
# group -> the runs in the order of j / j*
GROUPS = {
    "half": ["mp_l50_j01_n500", "mp_l50_n500", "mp_l50_j10_n500", "mp_l50_j100_n500", "mp_l50_j1000_n500"],
    "zero": ["mp_l50_zero_n500", "mp_l50_j100_zero_n500", "mp_l50_j1000_zero_n500"],
    "ratio": ["mp_l50_k10_n500", "mp_l50_k1_n500", "mp_l50_k05_n500"],
    "length": ["mp_l25_n500"],
}
COLOUR = {"half": style.SERIES[0][0], "zero": style.SERIES[1][0], "ratio": style.SERIES[2][0],
          "length": style.SERIES[3][0]}
LOOKS = {
    "half": {"marker": "o", "linestyle": "-", "linewidth": 1.0, "markersize": style.MARKER_SIZE + 0.5,
             "color": COLOUR["half"], "markerfacecolor": COLOUR["half"], "markeredgecolor": COLOUR["half"]},
    "zero": {"marker": "o", "linestyle": (0, (4, 2)), "linewidth": 1.0, "markersize": style.MARKER_SIZE + 0.5,
             "color": COLOUR["zero"], "markerfacecolor": "white", "markeredgecolor": COLOUR["zero"],
             "markeredgewidth": 0.9},
    "ratio": {"marker": "s", "linestyle": "none", "markersize": style.MARKER_SIZE + 0.5, "color": COLOUR["ratio"],
              "markerfacecolor": COLOUR["ratio"], "markeredgecolor": COLOUR["ratio"]},
    "length": {"marker": "^", "linestyle": "none", "markersize": style.MARKER_SIZE + 1.0, "color": COLOUR["length"],
               "markerfacecolor": COLOUR["length"], "markeredgecolor": COLOUR["length"]},
}
LABELS = {"half": r"$w(0) = \omega/2$", "zero": r"$w(0) = 0$", "ratio": r"$\kappa/\mu = 10,\ 1,\ 0.5$",
          "length": r"$\ell = W/25$"}


def export() -> dict:
    if style.exists(TABLE):
        runs = style.load_json(TABLE)["runs"]
        data = {}
        for group, names in GROUPS.items():
            data[group] = []
            for name in names:
                if name not in runs:
                    continue
                row = runs[name]
                account = row["account"]["to_first_peak"]
                data[group].append({
                    "run": name, "micro_inertia_over_critical": row["micro_inertia_over_critical"],
                    "coupling_ratio": row["parameters"]["coupling_ratio"], "length": row["parameters"]["length"],
                    "initial_micro_rotation": row["parameters"]["initial_micro_rotation"],
                    "first_maximum_change": row["against_control"]["enstrophy_peak_1"]["value_change"],
                    "first_maximum_time": row["enstrophy_peaks"][0][0],
                    "wall_vorticity_change": row["against_control"]["wall_vorticity_change"],
                    "exchange_interior": account["exchange_interior"], "exchange_wall": account["exchange_wall"],
                    "initial_spin_over_kinetic": row["initial_spin_over_kinetic"]})
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def main() -> None:
    style.setup()
    data = export()
    figure, axes = plt.subplots(1, 3, figsize=(style.WIDE, 0.40 * style.WIDE))
    peak_axis, wall_axis, exchange_axis = axes
    small = {"markersize": style.MARKER_SIZE - 0.5, "linewidth": 0.8}
    for group, rows in data.items():
        ratio = [row["micro_inertia_over_critical"] for row in rows]
        peak_axis.plot(ratio, [100.0 * row["first_maximum_change"] for row in rows], label=LABELS[group],
                       **LOOKS[group])
        wall_axis.plot(ratio, [100.0 * row["wall_vorticity_change"] for row in rows], **LOOKS[group])
        exchange_axis.plot(ratio, [row["exchange_interior"] for row in rows], **LOOKS[group])
        dotted = (0, (1, 1.5)) if LOOKS[group]["linestyle"] != "none" else "none"
        exchange_axis.plot(ratio, [row["exchange_wall"] for row in rows],
                           **{**LOOKS[group], **small, "linestyle": dotted, "markerfacecolor": "white"})
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlim(0.03, 1500.0)
        axis.set_xticks((0.1, 1.0, 10.0, 100.0, 1000.0))
        axis.axvline(1.0, color=style.GRID, linewidth=0.6, zorder=0)
        axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
        axis.set_xlabel(style.math(rf"{style.MICRO_INERTIA}\,/\,{style.MICRO_INERTIA}^{{*}}"))
    peak_axis.set_ylabel(style.math(rf"\Delta {style.ENSTROPHY}_{{1}}\,/\,{style.ENSTROPHY}_{{1}}") + " (%)")
    wall_axis.set_ylabel(style.math(r"\Delta\omega_{\mathrm{wall}}\,/\,\omega_{\mathrm{wall}}") + " (%)")
    exchange_axis.set_ylabel(style.math(r"\int_0^{t_1}\! X\,\mathrm{d}t\,/\,(U^{2} W^{2})"))
    figure.legend(*peak_axis.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4,
                  handlelength=2.4, columnspacing=1.8)
    exchange_axis.legend([plt.Line2D([], [], color=style.MUTED, marker="o", markersize=style.MARKER_SIZE + 0.5),
                          plt.Line2D([], [], color=style.MUTED, marker="o", markerfacecolor="white",
                                     linestyle=(0, (1, 1.5)), **small)],
                         ["interior", "wall layer"], loc="lower left", borderaxespad=0.6,
                         fontsize=style.FONT_SIZE - 1.5, handlelength=2.0, labelspacing=0.3)
    for axis, letter in zip(axes, "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.165, top=0.83, wspace=0.47)
    style.save(figure, STEM)
    for group, rows in data.items():
        for row in rows:
            print(f"  {row['run']:>24}: j / j* {row['micro_inertia_over_critical']:8.3g}, first maximum "
                  f"{100 * row['first_maximum_change']:+6.1f} %, wall vorticity {100 * row['wall_vorticity_change']:+6.1f} %, "
                  f"int X interior {row['exchange_interior']:+.4f}, wall {row['exchange_wall']:+.4f}")


if __name__ == "__main__":
    main()
