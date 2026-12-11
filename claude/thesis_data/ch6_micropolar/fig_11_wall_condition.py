"""
Figure 11 - the wall condition of the micro-rotation on a turning wall: w_b = 0 against w_b = Omega (the wall's
angular velocity; micro_rotation: follow), in the three geometries of the chapter.

  (a) the journal bearing (eccentricity ratio 0.6, m_l = 5): w on the circle at 0.3 of the narrowest gap from the
      journal
  (b) the concentric spheres (m_l = 2): the radial functions A = w_r / cos and B = w_theta / sin
  (c) the change of the torque (and of the bearing's load) against the Newtonian fluid: reference (bars), runs
      (markers)

Lines: the references (closed form, spectral solution, radial problem); markers: the runs (filled: w_b = 0, open:
w_b = Omega). What the figure draws is kept as data/fig_11_wall_condition.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_11_wall_condition.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.validation import micropolar_bearing_reference as bearing
from experiment.validation import micropolar_spherical_couette_reference as sphere_reference
from experiment.wall_crossing import micropolar_couette as couette
from experiment.wall_crossing import micropolar_eccentric as eccentric
from experiment.wall_crossing import micropolar_spherical_couette as spherical

STEM = "fig_11_wall_condition"
EXPORT = style.HERE / "data" / f"{STEM}.json"
SUFFIX = eccentric.STORAGE_SUFFIX
BEARING = {"zero": "e06_n100_m5" + SUFFIX, "follow": "e06_n100_m5_follow" + SUFFIX,
           "control": "e06_n100_newtonian" + SUFFIX}
SPHERES = {"zero": "r10_m2", "follow": "r10_m2_follow", "control": "r10_newtonian"}
CYLINDERS = {"zero": "n100_l10", "follow": "n100_l10_follow", "control": "n100_newtonian"}
CIRCLE = 0                                   # the tool's circle nearest the journal


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def export() -> dict:
    """What the figure draws (from the run logs when they are here, else the kept copy)."""
    paths = ([eccentric.OUT_ROOT / name / "summary.json" for name in BEARING.values()]
             + [spherical.OUT_ROOT / name / "summary.json" for name in SPHERES.values()]
             + [couette.OUT_ROOT / name / "summary.json" for name in CYLINDERS.values()])
    if all(path.exists() for path in paths):
        data = {"bearing": {}, "spheres": {}, "changes": []}
        # the bearing: w on the circle, loads
        control = read(eccentric.OUT_ROOT / BEARING["control"] / "summary.json")
        newtonian = control["exact_stokes"]
        for key in ("zero", "follow"):
            summary = read(eccentric.OUT_ROOT / BEARING[key] / "summary.json")
            circles = np.load(eccentric.OUT_ROOT / BEARING[key] / "circles.npz")
            p = summary["parameters"]
            solved = eccentric.spectral_reference(p)
            angle = circles["angle"]
            radius = float(circles["radius"][CIRCLE])
            points = np.column_stack([p["offset"] + radius * np.cos(angle), radius * np.sin(angle)])
            data["bearing"][key] = {"angle": angle.tolist(), "spin": circles["spin"][CIRCLE].tolist(),
                                    "exact_spin": bearing.evaluate(solved, points, names=("spin",))["spin"].tolist()}
            data["changes"].append({"geometry": "bearing, torque", "condition": key,
                                    "run": summary["torque"] / control["torque"] - 1.0,
                                    "reference": solved["torque"] / newtonian["torque"] - 1.0})
            data["changes"].append({"geometry": "bearing, load", "condition": key,
                                    "run": summary["force_y"] / control["force_y"] - 1.0,
                                    "reference": solved["force"][1] / newtonian["force_y"] - 1.0})
        # the spheres: radial functions, torque
        control = read(spherical.OUT_ROOT / SPHERES["control"] / "summary.json")
        dense = np.linspace(spherical.INNER, spherical.OUTER, 201)
        for key in ("zero", "follow"):
            summary = read(spherical.OUT_ROOT / SPHERES[key] / "summary.json")
            solved, exact_torque = spherical.exact(summary["parameters"])
            exact = sphere_reference.profiles(solved, dense)
            data["spheres"][key] = {"radius": summary["profile"]["radius"],
                                    "radial_spin": summary["profile"]["radial_spin"],
                                    "polar_spin": summary["profile"]["polar_spin"], "exact_radius": dense.tolist(),
                                    "exact_radial_spin": exact["radial_spin"].tolist(),
                                    "exact_polar_spin": exact["polar_spin"].tolist()}
            data["changes"].append({"geometry": "spheres, torque", "condition": key,
                                    "run": summary["torque"] / control["torque"] - 1.0,
                                    "reference": exact_torque / control["exact_torque"] - 1.0})
        # the cylinders: torque (profiles: figure 01)
        control = read(couette.OUT_ROOT / CYLINDERS["control"] / "summary.json")
        for key in ("zero", "follow"):
            summary = read(couette.OUT_ROOT / CYLINDERS[key] / "summary.json")
            data["changes"].append({"geometry": "cylinders, torque", "condition": key,
                                    "run": summary["torque_fit"] / control["torque_fit"] - 1.0,
                                    "reference": summary["exact_torque_inner"] / control["exact_torque_inner"] - 1.0})
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return read(EXPORT)


def main() -> None:
    style.setup()
    data = export()
    figure, (bearing_axis, sphere_axis, change_axis) = plt.subplots(1, 3, figsize=(style.WIDE, 0.37 * style.WIDE))
    filled = {"zero": True, "follow": False}
    names = {"zero": style.math(r"w_b = 0"), "follow": style.math(r"w_b = \Omega")}

    for key in ("zero", "follow"):
        entry = data["bearing"][key]
        angle = np.mod(np.asarray(entry["angle"]) + np.pi, 2.0 * np.pi) - np.pi
        order = np.argsort(angle)
        bearing_axis.plot(angle[order] / np.pi, np.asarray(entry["exact_spin"])[order] / eccentric.OMEGA,
                          **style.EXACT)
        bearing_axis.plot(angle[order][8::24] / np.pi, np.asarray(entry["spin"])[order][8::24] / eccentric.OMEGA,
                          label=names[key], **{**style.run_markers(1, filled=filled[key]), "markersize": 3.6})
    bearing_axis.set_xlim(-1.0, 1.0)
    bearing_axis.set_xlabel(style.math(r"\theta\,/\,\pi"))
    bearing_axis.set_ylabel(style.math(style.SPIN))
    low, high = bearing_axis.get_ylim()
    bearing_axis.set_ylim(low, high + 0.62 * (high - low))          # room for the key above the curves
    bearing_axis.legend(loc="upper center", handletextpad=0.2, borderaxespad=0.5, labelspacing=0.3,
                        title="lines: references\nsymbols: the runs", title_fontsize=style.FONT_SIZE - 1.5)

    gap = spherical.GAP
    for key in ("zero", "follow"):
        entry = data["spheres"][key]
        position = (np.asarray(entry["radius"]) - spherical.INNER) / gap
        exact_position = (np.asarray(entry["exact_radius"]) - spherical.INNER) / gap
        for index, part in enumerate(("radial_spin", "polar_spin")):
            sphere_axis.plot(exact_position, np.asarray(entry[f"exact_{part}"]) / spherical.OMEGA, **style.EXACT)
            sphere_axis.plot(position[index::2], np.asarray(entry[part])[index::2] / spherical.OMEGA,
                             label=(style.math(("A", "B")[index] + r"\,/\,\Omega") + ", " + names[key]),
                             **{**style.run_markers((1, 2)[index], filled=filled[key]), "markersize": 3.4})
    sphere_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    sphere_axis.set_xlim(0.0, 1.0)
    sphere_axis.set_xlabel(style.math(style.RADIUS_IN_GAP))
    sphere_axis.set_ylabel(style.math(r"A\,/\,\Omega,\ B\,/\,\Omega"))
    sphere_axis.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.5, labelspacing=0.25,
                       fontsize=style.FONT_SIZE - 2.0)

    order = ["cylinders, torque", "bearing, torque", "bearing, load", "spheres, torque"]
    labels = ["cyl.\n$T$", "bearing\n$T$", "bearing\n$F$", "spheres\n$T$"]
    for row in data["changes"]:
        place = order.index(row["geometry"]) + (-0.17 if row["condition"] == "zero" else 0.17)
        change_axis.bar(place, 100.0 * row["reference"], width=0.3, facecolor="white" if row["condition"] == "follow"
                        else style.GRID, edgecolor=style.INK, linewidth=0.6, zorder=1)
        change_axis.plot(place, 100.0 * row["run"], zorder=3,
                         **{**style.run_markers(1, filled=filled[row["condition"]]), "markersize": 4.2})
    change_axis.set_xticks(range(len(order)))
    change_axis.set_xticklabels(labels, fontsize=style.FONT_SIZE - 2.0)
    change_axis.tick_params(axis="x", length=0.0)
    change_axis.set_xlim(-0.6, len(order) - 0.4)
    change_axis.set_ylabel("change vs. Newtonian (%)")
    key = [(plt.Rectangle((0, 0), 1, 1, facecolor=style.GRID, edgecolor=style.INK, linewidth=0.6),
            "reference, " + names["zero"]),
           (plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=style.INK, linewidth=0.6),
            "reference, " + names["follow"]),
           (plt.Line2D([], [], **{**style.run_markers(1), "markersize": 4.2}), "run, " + names["zero"]),
           (plt.Line2D([], [], **{**style.run_markers(1, filled=False), "markersize": 4.2}), "run, " + names["follow"])]
    change_axis.legend([handle for handle, _ in key], [label for _, label in key], loc="upper left",
                       handletextpad=0.4, borderaxespad=0.5, labelspacing=0.25, handlelength=1.2,
                       fontsize=style.FONT_SIZE - 2.0)
    for axis, letter in zip((bearing_axis, sphere_axis, change_axis), "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.91, wspace=0.44)
    style.save(figure, STEM)
    for row in data["changes"]:
        print(f"  {row['geometry']:>18}, {row['condition']:>6}: run {100 * row['run']:+.2f} %, reference "
              f"{100 * row['reference']:+.2f} %")


if __name__ == "__main__":
    main()
