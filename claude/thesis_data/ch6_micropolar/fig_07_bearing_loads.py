"""
Figure 07 - the journal bearing (eccentricity ratio 0.6, Re = 1): what the micropolar fluid changes, against the
spectral solution of the creeping flow.

  (a) the pressure on a circle about the journal's axis, half-way across the narrowest gap: the Newtonian control and
      m = g / (2 l) = 5, 2
  (b) the micro-rotation on the same circle, m = 2, 5, 10
  (c) the load and the friction torque over the Newtonian fluid's, against m: the spectral solution (lines), the
      thin-film approximation (grey), the runs (markers; open: w_b = Omega on the journal)

Runs: experiment/wall_crossing/micropolar_eccentric.py (logs/micropolar/eccentric/<run>/). What the figure draws is
kept as data/fig_07_bearing_loads.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_07_bearing_loads.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.validation import micropolar_bearing_reference as bearing
from experiment.validation import micropolar_film as film
from experiment.wall_crossing import micropolar_eccentric as eccentric

STEM = "fig_07_bearing_loads"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
SUFFIX = eccentric.STORAGE_SUFFIX
CONTROL = "e06_n100_newtonian" + SUFFIX
RUNS = {2: "e06_n100_m2" + SUFFIX, 5: "e06_n100_m5" + SUFFIX, 10: "e06_n100_m10" + SUFFIX}
FOLLOW = {5: "e06_n100_m5_follow" + SUFFIX}
CIRCLE = 1                                   # the middle one of the tool's three circles
CURVE = np.geomspace(1.5, 14.0, 12)          # m of the reference curves


def export() -> dict:
    """The runs' circles and loads, the reference on the same circle and over m (from the run logs when they are
    here, else the kept copy)."""
    names = [CONTROL] + list(RUNS.values()) + list(FOLLOW.values())
    if all((eccentric.OUT_ROOT / name / "summary.json").exists() for name in names):
        data = {}
        for name in names:
            summary = json.loads((eccentric.OUT_ROOT / name / "summary.json").read_text(encoding="utf-8"))
            circles = np.load(eccentric.OUT_ROOT / name / "circles.npz")
            p = summary["parameters"]
            solved = eccentric.spectral_reference(p)
            angle = circles["angle"]
            radius = float(circles["radius"][CIRCLE])
            points = np.column_stack([p["offset"] + radius * np.cos(angle), radius * np.sin(angle)])
            exact = bearing.evaluate(solved, points)
            data[f"{name}__angle"] = angle
            data[f"{name}__pressure"] = circles["pressure"][CIRCLE]
            data[f"{name}__spin"] = circles["spin"][CIRCLE]
            data[f"{name}__exact_pressure"] = exact["pressure"] - exact["pressure"].mean()
            data[f"{name}__exact_spin"] = exact["spin"]
            data[f"{name}__loads"] = np.array([summary["force_y"], summary["torque"], solved["force"][1],
                                               solved["torque"]])
        base = eccentric.parameters("e06_n100_m5")
        newtonian = eccentric.exact_values(base)
        curves = {"zero": [], "follow": []}
        thin = []
        for half_gap_over_length in CURVE:
            length = eccentric.GAP / (2.0 * half_gap_over_length)
            solver = eccentric.reference.solver_parameters_from_design(eccentric.FAR_VISCOSITY,
                                                                       eccentric.COUPLING_RATIO, length)
            for key, wall_spin in (("zero", 0.0), ("follow", eccentric.OMEGA)):
                solved = bearing.solve(eccentric.INNER, eccentric.OUTER, base["offset"],
                                       eccentric.DENSITY * (solver.viscosity - solver.coupling_coefficient),
                                       eccentric.DENSITY * solver.coupling_coefficient,
                                       eccentric.DENSITY * solver.viscosity_rotation, eccentric.OMEGA,
                                       wall_spin=wall_spin, radial_points=28, angular_points=96)
                curves[key].append([solved["force"][1] / newtonian["force_y"] - 1.0,
                                    solved["torque"] / newtonian["torque"] - 1.0])
            displacement = film.displacement_over_length(eccentric.COUPLING_RATIO) * length
            plain = film.thin_film_bearing(base["eccentricity"], eccentric.GAP, eccentric.INNER, length, 0.0)
            micropolar = film.thin_film_bearing(base["eccentricity"], eccentric.GAP, eccentric.INNER, length,
                                                displacement)
            thin.append([micropolar["load"] / plain["load"] - 1.0, micropolar["torque"] / plain["torque"] - 1.0])
        data["curve_m"] = CURVE
        data["curve_zero"], data["curve_follow"], data["curve_thin_film"] = (np.array(curves["zero"]),
                                                                             np.array(curves["follow"]),
                                                                             np.array(thin))
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def main() -> None:
    style.setup()
    data = export()
    gap = eccentric.GAP
    pressure_scale = eccentric.DENSITY * eccentric.FAR_VISCOSITY * eccentric.WALL_SPEED * eccentric.INNER / gap ** 2
    figure, (pressure_axis, spin_axis, load_axis) = plt.subplots(1, 3, figsize=(style.WIDE, 0.37 * style.WIDE))
    line_styles = [style.EXACT, {**style.EXACT, **style.RULE}, {**style.EXACT, **style.FIRST_ORDER}]

    def around(name: str, key: str) -> tuple:
        """(angle / pi in [-1, 1), the run's values, the reference's), ordered by the angle."""
        angle = np.mod(data[f"{name}__angle"] + np.pi, 2.0 * np.pi) - np.pi
        order = np.argsort(angle)
        return angle[order] / np.pi, data[f"{name}__{key}"][order], data[f"{name}__exact_{key}"][order]

    shown = [(CONTROL, "Newtonian", {**style.run_markers(0, filled=False), "color": style.INK,
                                     "markeredgecolor": style.INK}),
             (RUNS[5], style.math("m = 5"), style.run_markers(1)), (RUNS[2], style.math("m = 2"), style.run_markers(2))]
    for index, (name, label, markers) in enumerate(shown):
        angle, values, exact = around(name, "pressure")
        pressure_axis.plot(angle, exact / pressure_scale, **line_styles[index])
        pressure_axis.plot(angle[6 + 4 * index::24], values[6 + 4 * index::24] / pressure_scale, label=label,
                           **{**markers, "markersize": 3.4})
    pressure_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    pressure_axis.set_xlim(-1.0, 1.0)
    pressure_axis.set_xlabel(style.math(r"\theta\,/\,\pi"))
    pressure_axis.set_ylabel(style.math(r"(p - \bar p)\,g^{2}\,/\,(\mu_\infty U R_1)"))
    pressure_axis.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.4, labelspacing=0.3,
                         fontsize=style.FONT_SIZE - 2.0, handlelength=1.6)

    for index, half_gap_over_length in enumerate((2, 5, 10)):
        angle, values, exact = around(RUNS[half_gap_over_length], "spin")
        spin_axis.plot(angle, exact / eccentric.OMEGA, **style.EXACT)
        spin_axis.plot(angle[6 + 4 * index::24], values[6 + 4 * index::24] / eccentric.OMEGA,
                       label=style.math(rf"m = {half_gap_over_length}"),
                       **{**style.run_markers((2, 1, 3)[index]), "markersize": 3.4})
    spin_axis.set_xlim(-1.0, 1.0)
    spin_axis.set_xlabel(style.math(r"\theta\,/\,\pi"))
    spin_axis.set_ylabel(style.math(style.SPIN))
    spin_axis.set_ylim(-5.4, -1.2)
    spin_axis.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.4, labelspacing=0.3,
                     fontsize=style.FONT_SIZE - 2.0, handlelength=1.6)

    curve = data["curve_m"]
    load_axis.plot(curve, 100.0 * data["curve_thin_film"][:, 0], color=style.MUTED, linewidth=0.8,
                   linestyle=style.FILM["linestyle"])
    load_axis.plot(curve, 100.0 * data["curve_zero"][:, 0], **style.EXACT)
    load_axis.plot(curve, 100.0 * data["curve_zero"][:, 1], **{**style.EXACT, **style.RULE})
    load_axis.plot(curve, 100.0 * data["curve_follow"][:, 0], color=style.INK, linewidth=0.5)
    load_axis.plot(curve, 100.0 * data["curve_follow"][:, 1], color=style.INK, linewidth=0.5,
                   linestyle=style.RULE["linestyle"])
    control = data[f"{CONTROL}__loads"]
    for half_gap_over_length, name in RUNS.items():
        loads = data[f"{name}__loads"]
        load_axis.plot(half_gap_over_length, 100.0 * (loads[0] / control[0] - 1.0),
                       label="load" if half_gap_over_length == 2 else None, **style.run_markers(0))
        load_axis.plot(half_gap_over_length, 100.0 * (loads[1] / control[1] - 1.0),
                       label="torque" if half_gap_over_length == 2 else None, **style.run_markers(1))
    for half_gap_over_length, name in FOLLOW.items():
        loads = data[f"{name}__loads"]
        load_axis.plot(half_gap_over_length, 100.0 * (loads[0] / control[0] - 1.0), **style.run_markers(0, filled=False))
        load_axis.plot(half_gap_over_length, 100.0 * (loads[1] / control[1] - 1.0), **style.run_markers(1, filled=False))
    load_axis.set_xscale("log")
    load_axis.set_xticks([2, 5, 10])
    load_axis.set_xticklabels(["2", "5", "10"])
    load_axis.minorticks_off()
    load_axis.set_xlim(1.5, 14.0)
    load_axis.set_ylim(0.0, None)
    load_axis.set_xlabel(style.math(style.GAP_OVER_TWO_LENGTHS))
    load_axis.set_ylabel("change (%)")
    load_axis.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.5)
    for axis, letter in zip((pressure_axis, spin_axis, load_axis), "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.91, wspace=0.4)
    style.save(figure, STEM)
    for name in [CONTROL] + list(RUNS.values()) + list(FOLLOW.values()):
        loads = data[f"{name}__loads"]
        print(f"  {name}: load {100 * (loads[0] / loads[2] - 1):+.2f} %, torque {100 * (loads[1] / loads[3] - 1):+.2f} % "
              f"of the spectral solution")


if __name__ == "__main__":
    main()
