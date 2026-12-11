"""
Figure 13 - the wall condition of the micro-rotation as a family (mechanism check M1): the Couette flow of figure 01
(m_l = 5, kappa / mu = 3, R1 = 4 g, R2 = 5 g) with w_b = s A on BOTH walls, A = -Omega R1^2 / (R2^2 - R1^2) the half
vorticity of the Newtonian flow (uniform over the gap), s = 0, 1, 2.

  (a) the departure r = w - omega / 2 of the micro-rotation from half the vorticity across the gap: the closed form
      (black lines) and the runs (symbols; the run's w with the solver's own curl v)
  (b) the torque change D = T / T_N - 1 against s: the closed form's straight line D(s) = (1 - s) D(0) and the runs
      (profile fit over that of the Newtonian control)
  (c) the closed form's power budget, as differences from the Newtonian flow in per cent of its power P_N: what the
      walls feed (the power of the force moment, the power of the couples) and what the fluid dissipates
      (Phi_N, Phi_r + Phi_gamma)

Runs: experiment/wall_crossing/micropolar_couette.py (n100_l10, n100_l10_s1, n100_l10_s2 and the control
n100_newtonian); table claude/micropolar_crossing/wall_family_chapter.json (micropolar_couette.py family). What the
figure draws is kept as data/fig_13_wall_family.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_13_wall_family.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.validation import micropolar_couette_reference as reference
from experiment.wall_crossing import micropolar_couette as couette

STEM = "fig_13_wall_family"
EXPORT = style.HERE / "data" / f"{STEM}.json"
TABLE = style.REPO_ROOT / "claude" / "micropolar_crossing" / "wall_family_chapter.json"
GAP = couette.OUTER - couette.INNER
EXACT_STYLES = [style.EXACT, {**style.EXACT, **style.RULE}, {**style.EXACT, **style.FIRST_ORDER}]
BUDGET = [("force", "walls: force moment", style.SERIES[0][0]),
          ("couple", "walls: couples", style.SERIES[1][0]),
          ("newtonian", "dissipated: " + style.math(r"\Phi_N"), style.SERIES[2][0]),
          ("micro", "dissipated: " + style.math(r"\Phi_r + \Phi_\gamma"), style.SERIES[3][0])]


def export() -> dict:
    """The table's rows the figure draws, with the closed form on a fine radius (from the table when it is here)."""
    if TABLE.exists():
        table = json.loads(TABLE.read_text(encoding="utf-8"))
        radius = np.linspace(couette.INNER, couette.OUTER, 401)
        rows = []
        for row in table["runs"]:
            p = couette.parameters(row["run"])
            solution, _ = couette.closed_form(p)
            exact = row["exact"]
            power = exact["newtonian_power"]
            rows.append({
                "run": row["run"], "wall_spin_factor": row["wall_spin_factor"], "omega": p["omega"],
                "radius": row["profile"]["radius"], "departure": row["profile"]["departure"],
                "exact_radius": radius.tolist(),
                "exact_departure": reference.spin_departure(solution, radius).tolist(),
                "change_fit": row["change_fit"], "change_exact": row["change_exact"],
                "budget_percent": {
                    "force": 100.0 * (exact["force_power"] / power - 1.0),
                    "couple": 100.0 * exact["couple_power"] / power,
                    "newtonian": 100.0 * (exact["dissipation_newtonian"] / power - 1.0),
                    "micro": 100.0 * (exact["dissipation_rotation"] + exact["dissipation_gradient"]) / power}})
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8", newline="\n")
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def main() -> None:
    style.setup()
    rows = sorted(export()["rows"], key=lambda row: row["wall_spin_factor"])
    figure, (profile_axis, change_axis, budget_axis) = plt.subplots(
        1, 3, figsize=(style.WIDE, 0.37 * style.WIDE), gridspec_kw={"width_ratios": [1.0, 0.85, 1.0]})

    # (a) the departure across the gap
    handles = []
    for index, row in enumerate(rows):
        omega = row["omega"]
        position = (np.asarray(row["exact_radius"]) - couette.INNER) / GAP
        profile_axis.plot(position, np.asarray(row["exact_departure"]) / omega, **EXACT_STYLES[index])
        markers = {**style.run_markers(index), "markersize": 3.2, "markeredgecolor": "white", "markeredgewidth": 0.3}
        run_position = (np.asarray(row["radius"]) - couette.INNER) / GAP
        profile_axis.plot(run_position[::3], np.asarray(row["departure"])[::3] / omega, **markers)
        handle = plt.Line2D([], [], **{**style.run_markers(index), **EXACT_STYLES[index], "markersize": 3.6})
        handle.set_markerfacecolor(style.SERIES[index][0])
        handles.append(handle)
    profile_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    profile_axis.set_xlim(0.0, 1.0)
    profile_axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    profile_axis.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    profile_axis.set_xlabel(style.math(style.RADIUS_IN_GAP))
    profile_axis.set_ylabel(style.math(r"(w - \frac{1}{2}\,\omega)\,/\,\Omega"))
    profile_axis.set_ylim(-1.35, 2.85)
    profile_axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    profile_axis.legend(handles, [style.math(rf"s = {row['wall_spin_factor']:g}") for row in rows],
                        loc="upper center", ncol=3, handlelength=1.9, handletextpad=0.25, columnspacing=0.6,
                        borderaxespad=0.4, fontsize=style.FONT_SIZE - 2.0,
                        title="lines: closed form\nsymbols: the runs", title_fontsize=style.FONT_SIZE - 1.5)

    # (b) the torque change against s
    factors = np.array([row["wall_spin_factor"] for row in rows])
    base = next(row["change_exact"] for row in rows if row["wall_spin_factor"] == 0.0)
    line = np.linspace(-0.25, 2.25, 2)
    change_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    change_axis.plot(line, 100.0 * (1.0 - line) * base, label="closed form", **style.EXACT)
    for index, row in enumerate(rows):
        change_axis.plot([row["wall_spin_factor"]], [100.0 * row["change_fit"]],
                         **{**style.run_markers(index), "markersize": 5.0},
                         label="the runs" if index == 0 else None)
    change_axis.set_xlim(-0.25, 2.25)
    change_axis.set_xticks([0, 1, 2])
    change_axis.set_xlabel(style.math(r"s = w_b\,/\,A"))
    change_axis.set_ylabel("torque change " + style.math(style.TORQUE_CHANGE) + " (%)")
    reach = 1.35 * abs(100.0 * base)
    change_axis.set_ylim(-reach, reach)
    change_axis.legend(loc="upper right", borderaxespad=0.5, handlelength=2.2)
    change_axis.text(0.04, 0.06, style.math(r"D(s) = (1 - s)\,D(0)"), transform=change_axis.transAxes,
                     fontsize=style.FONT_SIZE - 1.0)

    # (c) the closed form's power budget, differences from the Newtonian flow
    width = 0.19
    for position, (key, name, colour) in enumerate(BUDGET):
        offsets = factors + (position - 1.5) * width
        budget_axis.bar(offsets, [row["budget_percent"][key] for row in rows], width=width * 0.92, color=colour,
                        label=name, linewidth=0.0)
    budget_axis.axhline(0.0, color=style.INK, linewidth=0.6)
    budget_axis.set_xticks(factors)
    budget_axis.set_xticklabels([style.math(rf"s = {factor:g}") for factor in factors])
    budget_axis.tick_params(axis="x", length=0.0)
    budget_axis.set_ylabel("power minus Newtonian (% of " + style.math("P_N") + ")")
    low, high = budget_axis.get_ylim()
    budget_axis.set_ylim(low - 0.05 * (high - low), high + 0.5 * (high - low))
    budget_axis.legend(loc="upper left", ncol=1, borderaxespad=0.4, handlelength=1.0, handletextpad=0.5,
                       labelspacing=0.25, fontsize=style.FONT_SIZE - 2.0)
    for axis, letter in zip((profile_axis, change_axis, budget_axis), "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.9, wspace=0.5)
    style.save(figure, STEM)
    for row in rows:
        budget = row["budget_percent"]
        print(f"  s = {row['wall_spin_factor']:g}: D exact {100 * row['change_exact']:+.3f} %, fit "
              f"{100 * row['change_fit']:+.3f} %; walls {budget['force']:+.3f} + {budget['couple']:+.3f}, "
              f"dissipation {budget['newtonian']:+.3f} + {budget['micro']:+.3f} (% of P_N)")


if __name__ == "__main__":
    main()
