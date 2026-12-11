"""
Figure 06 - the journal bearing (eccentricity ratio 0.6, kappa / mu = 3, w_b = 0, Re = 1), against the spectral
solution of the micropolar creeping flow (experiment/validation/micropolar_bearing_reference.py).

  (a) the pressure without its mean, m_l = g / (2 l) = 5: the run in colours, the reference's contours in black and
      the run's own as yellow dashes on them
  (b) the micro-rotation minus half the vorticity, the same run, with the narrowest gap enlarged
  (c) the pressure on a circle about the journal's axis, half-way across the narrowest gap: the Newtonian control and
      m_l = 5, 2; the reference (lines) and the runs (symbols)
  (d) the load and the friction torque over the Newtonian fluid's, against m_l: the spectral solution (lines), the
      thin-film approximation of the load (grey), the runs (symbols); thin lines and open symbols: w_b = Omega on
      the journal

Colours: the run's state (experiment/wall_crossing/micropolar_eccentric.py, logs/micropolar_mechanism/eccentric/
<run>/state.npz) by a quadratic moving-least-squares fit on a grid fitted to the two cylinders. The fields the figure
draws are kept as data/fig_06_bearing_fields.npz, the lines and the loads as data/fig_06_bearing.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_06_bearing.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

import fields
import style
from experiment.validation import micropolar_bearing_reference as bearing
from experiment.validation import micropolar_film as film
from experiment.wall_crossing import micropolar_eccentric as eccentric

STEM = "fig_06_bearing"
EXPORT_FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
EXPORT_LINES = style.HERE / "data" / f"{STEM}.json"
FIELD_RUN = "e06_n100_m5"
CONTROL = "e06_n100_newtonian"
RUNS = {2: "e06_n100_m2", 5: "e06_n100_m5", 10: "e06_n100_m10"}
FOLLOW = {5: "e06_n100_m5_follow"}
CIRCLE = 1                                   # the middle one of the tool's three circles
CURVE = np.geomspace(1.5, 14.0, 12)          # m_l of the reference curves
ACROSS, AROUND = 81, 1440
RUN_CONTOUR = "#f4d35e"
PRESSURE_LABEL = r"(p - \bar p)\,g^{2}\,/\,((\mu + \kappa/2)\,U R_1)"


def export_fields() -> dict:
    """The run's fields and the reference's on the fitted grid (from the run's state when it is here)."""
    state_path = eccentric.OUT_ROOT / FIELD_RUN / "state.npz"
    if state_path.exists():
        p = eccentric.parameters(FIELD_RUN)
        state = dict(np.load(state_path))
        angle = 2.0 * np.pi * np.arange(AROUND + 1) / AROUND
        across = np.linspace(0.0, 1.0, ACROSS)
        centre = np.array([p["offset"], 0.0])
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        # the distance from the journal's axis to the outer cylinder along every ray
        along = -(centre @ direction.T) + np.sqrt((centre @ direction.T) ** 2 - (centre @ centre)
                                                  + eccentric.OUTER ** 2)
        gap = along - eccentric.INNER
        radius = eccentric.INNER + across[:, None] * gap[None, :]
        grid_x = centre[0] + radius * direction[None, :, 0]
        grid_y = centre[1] + radius * direction[None, :, 1]
        points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        values = np.column_stack([state["velocities"], state["spin"], state["pressures"]])
        fitted, gradients = fields.fit(state["positions"], values, points, eccentric.FIT_SPACINGS * p["spacing"])
        shape = grid_x.shape
        vorticity = (gradients[:, 1, 0] - gradients[:, 0, 1]).reshape(shape)
        solved = eccentric.spectral_reference(p, radial_points=36, angular_points=128)
        # the reference is evaluated a hair inside the two walls (the map leaves the rectangle outside them)
        inside = eccentric.INNER + np.clip(across, 1e-6, 1.0 - 1e-6)[:, None] * gap[None, :]
        exact = bearing.evaluate(solved, np.column_stack([(centre[0] + inside * direction[None, :, 0]).ravel(),
                                                          (centre[1] + inside * direction[None, :, 1]).ravel()]))
        data = {"x": grid_x, "y": grid_y, "pressure": fitted[:, 3].reshape(shape), "spin": fitted[:, 2].reshape(shape),
                "vorticity": vorticity, "exact_pressure": exact["pressure"].reshape(shape),
                "exact_spin": exact["spin"].reshape(shape), "exact_vorticity": exact["vorticity"].reshape(shape),
                "offset": p["offset"]}
        EXPORT_FIELDS.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT_FIELDS, **{key: np.asarray(value, dtype=np.float32) for key, value in data.items()})
    return dict(np.load(EXPORT_FIELDS))


def export_lines() -> dict:
    """The runs' circles and loads, the reference on the same circle and over m_l (from the run logs when they are
    here, else the kept copy)."""
    names = [CONTROL] + list(RUNS.values()) + list(FOLLOW.values())
    if all((eccentric.OUT_ROOT / name / "summary.json").exists() for name in names):
        data = {"runs": {}}
        for name in names:
            summary = json.loads((eccentric.OUT_ROOT / name / "summary.json").read_text(encoding="utf-8"))
            circles = np.load(eccentric.OUT_ROOT / name / "circles.npz")
            p = summary["parameters"]
            solved = eccentric.spectral_reference(p)
            angle = circles["angle"]
            radius = float(circles["radius"][CIRCLE])
            exact = bearing.evaluate(solved, np.column_stack([p["offset"] + radius * np.cos(angle),
                                                              radius * np.sin(angle)]))
            data["runs"][name] = {
                "angle": angle.tolist(), "pressure": circles["pressure"][CIRCLE].tolist(),
                "exact_pressure": (exact["pressure"] - exact["pressure"].mean()).tolist(),
                "load": summary["force_y"], "torque": summary["torque"], "exact_load": float(solved["force"][1]),
                "exact_torque": float(solved["torque"])}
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
                curves[key].append([float(solved["force"][1] / newtonian["force_y"] - 1.0),
                                    float(solved["torque"] / newtonian["torque"] - 1.0)])
            displacement = film.displacement_over_length(eccentric.COUPLING_RATIO) * length
            plain = film.thin_film_bearing(base["eccentricity"], eccentric.GAP, eccentric.INNER, length, 0.0)
            micropolar = film.thin_film_bearing(base["eccentricity"], eccentric.GAP, eccentric.INNER, length,
                                                displacement)
            thin.append([float(micropolar["load"] / plain["load"] - 1.0),
                         float(micropolar["torque"] / plain["torque"] - 1.0)])
        data.update(curve_length_ratio=CURVE.tolist(), curve_zero=curves["zero"], curve_follow=curves["follow"],
                    curve_thin_film=thin)
        EXPORT_LINES.parent.mkdir(exist_ok=True)
        EXPORT_LINES.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return json.loads(EXPORT_LINES.read_text(encoding="utf-8"))


def outline(axis, offset: float) -> None:
    angle = np.linspace(0.0, 2.0 * np.pi, 721)
    for centre, radius in ((0.0, eccentric.OUTER), (offset, eccentric.INNER)):
        axis.plot((centre + radius * np.cos(angle)) / eccentric.GAP, radius * np.sin(angle) / eccentric.GAP,
                  color=style.INK, linewidth=0.6)


def main() -> None:
    style.setup()
    data = export_fields()
    lines = export_lines()
    gap = eccentric.GAP
    x, y = data["x"] / gap, data["y"] / gap
    offset = float(data["offset"])
    pressure_scale = eccentric.DENSITY * eccentric.FAR_VISCOSITY * eccentric.WALL_SPEED * eccentric.INNER / gap ** 2
    pressure = (data["pressure"] - data["pressure"].mean()) / pressure_scale
    exact_pressure = (data["exact_pressure"] - data["exact_pressure"].mean()) / pressure_scale
    excess = (data["spin"] - 0.5 * data["vorticity"]) / eccentric.OMEGA

    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.83 * style.WIDE))
    (pressure_axis, excess_axis), (circle_axis, load_axis) = axes

    def signed(axis, values, limit, label, ticks):
        image = axis.pcolormesh(x, y, values, cmap=style.FIELD_SIGNED, norm=TwoSlopeNorm(0.0, -limit, limit),
                                shading="gouraud", rasterized=True)
        bar = figure.colorbar(image, ax=axis, pad=0.02, fraction=0.046, ticks=ticks)
        bar.set_label(label, labelpad=2.0)

    # (a) the pressure, the reference's contours on it
    signed(pressure_axis, pressure, 6.0, style.math(PRESSURE_LABEL), [-6, -4, -2, 0, 2, 4, 6])
    levels = [-5, -3, -1, 1, 3, 5]
    pressure_axis.contour(x, y, exact_pressure, levels=levels, colors=style.INK, linewidths=0.7, linestyles="-")
    pressure_axis.contour(x, y, pressure, levels=levels, colors=RUN_CONTOUR, linewidths=0.7, linestyles=[(0, (3, 3))])
    pressure_axis.legend([plt.Line2D([], [], color=style.INK, linewidth=0.8),
                          plt.Line2D([], [], color=RUN_CONTOUR, linewidth=0.8, linestyle=(0, (3, 3)))],
                         ["spectral solution", "the run"], loc="center", bbox_to_anchor=(0.36, 0.5),
                         fontsize=style.FONT_SIZE - 2.0, handlelength=1.8, handletextpad=0.4, labelspacing=0.3,
                         frameon=True, framealpha=0.9, facecolor="#8f8f8f", edgecolor="none", labelcolor="white",
                         borderpad=0.4)

    # (b) w minus half the vorticity, the narrowest gap enlarged
    limit = 3.0
    signed(excess_axis, excess, limit, style.math(style.EXCESS_SPIN), [-3, -2, -1, 0, 1, 2, 3])
    window = (4.52, 5.04, -0.68, 0.68)
    inset = excess_axis.inset_axes([0.3, 0.27, 0.27, 0.46])
    inset.pcolormesh(x, y, excess, cmap=style.FIELD_SIGNED, norm=TwoSlopeNorm(0.0, -limit, limit), shading="gouraud",
                     rasterized=True)
    outline(inset, offset)
    inset.set_xlim(window[0], window[1])
    inset.set_ylim(window[2], window[3])
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)
    excess_axis.add_patch(Rectangle((window[0], window[2]), window[1] - window[0], window[3] - window[2],
                                    fill=False, edgecolor=style.INK, linewidth=0.5))
    excess_axis.indicate_inset_zoom(inset, edgecolor=style.INK, linewidth=0.5, alpha=1.0)
    for axis in (pressure_axis, excess_axis):
        outline(axis, offset)
        axis.set_aspect("equal")
        axis.set_xlim(-5.15, 5.15)
        axis.set_ylim(-5.15, 5.15)
        axis.set_xticks([-4, -2, 0, 2, 4])
        axis.set_yticks([-4, -2, 0, 2, 4])
        axis.set_xlabel(style.math(r"x\,/\,g"), labelpad=1.0)
    pressure_axis.set_ylabel(style.math(r"y\,/\,g"), labelpad=0.0)

    # (c) the pressure on the circle half-way across the narrowest gap
    line_styles = [style.EXACT, {**style.EXACT, **style.RULE}, {**style.EXACT, **style.FIRST_ORDER}]
    shown = [(CONTROL, "Newtonian", {**style.run_markers(0, filled=False), "color": style.INK,
                                     "markeredgecolor": style.INK}),
             (RUNS[5], style.math(r"m_\ell = 5"), style.run_markers(1)),
             (RUNS[2], style.math(r"m_\ell = 2"), style.run_markers(2))]
    handles = []
    for index, (name, label, markers) in enumerate(shown):
        entry = lines["runs"][name]
        angle = np.mod(np.asarray(entry["angle"]) + np.pi, 2.0 * np.pi) - np.pi
        order = np.argsort(angle)
        circle_axis.plot(angle[order] / np.pi, np.asarray(entry["exact_pressure"])[order] / pressure_scale,
                         **line_styles[index])
        circle_axis.plot(angle[order][6 + 4 * index::24] / np.pi,
                         np.asarray(entry["pressure"])[order][6 + 4 * index::24] / pressure_scale,
                         **{**markers, "markersize": 3.4})
        handle = plt.Line2D([], [], **{**markers, **line_styles[index], "markersize": 3.6})
        handle.set_markerfacecolor(markers["markerfacecolor"])
        handle.set_markeredgecolor(markers["markeredgecolor"])
        handles.append((handle, label))
    circle_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    circle_axis.set_xlim(-1.0, 1.0)
    circle_axis.set_xlabel(style.math(r"\theta\,/\,\pi"))
    circle_axis.set_ylabel(style.math(PRESSURE_LABEL))
    circle_axis.legend([handle for handle, _ in handles], [label for _, label in handles], loc="lower left",
                       handletextpad=0.4, borderaxespad=0.5, labelspacing=0.3, handlelength=3.0,
                       title="lines: spectral solution\nsymbols: the runs", title_fontsize=style.FONT_SIZE - 1.5)

    # (d) the load and the torque over the Newtonian fluid's
    curve = np.asarray(lines["curve_length_ratio"])
    zero, follow, thin = (np.asarray(lines[key]) for key in ("curve_zero", "curve_follow", "curve_thin_film"))
    load_axis.plot(curve, 100.0 * thin[:, 0], color=style.MUTED, linewidth=0.8, linestyle=style.FILM["linestyle"])
    load_axis.plot(curve, 100.0 * zero[:, 0], **style.EXACT)
    load_axis.plot(curve, 100.0 * zero[:, 1], **{**style.EXACT, **style.RULE})
    load_axis.plot(curve, 100.0 * follow[:, 0], color=style.INK, linewidth=0.5)
    load_axis.plot(curve, 100.0 * follow[:, 1], color=style.INK, linewidth=0.5, linestyle=style.RULE["linestyle"])
    control = lines["runs"][CONTROL]
    for filled, group in ((True, RUNS), (False, FOLLOW)):
        for half_gap_over_length, name in group.items():
            entry = lines["runs"][name]
            load_axis.plot(half_gap_over_length, 100.0 * (entry["load"] / control["load"] - 1.0),
                           **style.run_markers(0, filled=filled))
            load_axis.plot(half_gap_over_length, 100.0 * (entry["torque"] / control["torque"] - 1.0),
                           **style.run_markers(1, filled=filled))
    load_axis.set_xscale("log")
    load_axis.set_xticks([2, 5, 10])
    load_axis.set_xticklabels(["2", "5", "10"])
    load_axis.minorticks_off()
    load_axis.set_xlim(1.5, 14.0)
    load_axis.set_ylim(0.0, None)
    load_axis.set_xlabel(style.math(style.GAP_OVER_TWO_LENGTHS))
    load_axis.set_ylabel("change against the Newtonian fluid (%)")
    key = [(plt.Line2D([], [], **{**style.run_markers(0), **style.EXACT}), "load"),
           (plt.Line2D([], [], **{**style.run_markers(1), **style.EXACT, **style.RULE}), "torque"),
           (plt.Line2D([], [], **{**style.run_markers(0, filled=False), "linestyle": "-", "linewidth": 0.5,
                                  "color": style.INK}), style.math(r"w_b = \Omega") + " on the journal"),
           (plt.Line2D([], [], color=style.MUTED, linewidth=0.8, linestyle=style.FILM["linestyle"]),
            "load, thin film")]
    for handle, _ in key[:2]:
        handle.set_color(style.INK)
    load_axis.legend([handle for handle, _ in key], [label for _, label in key], loc="upper right",
                     handletextpad=0.4, borderaxespad=0.5, labelspacing=0.3, handlelength=3.0,
                     title="lines: spectral solution\nsymbols: the runs", title_fontsize=style.FONT_SIZE - 1.5)
    for axis, letter in zip(axes.flat, "abcd"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.085, right=0.925, bottom=0.075, top=0.965, wspace=0.42, hspace=0.24)
    # the line panels end where the field panels (with their colour bars) end
    for axis, above in ((circle_axis, pressure_axis), (load_axis, excess_axis)):
        position, field_position = axis.get_position(), above.get_position()
        axis.set_position([field_position.x0, position.y0, field_position.width + 0.055, position.height])
    style.save(figure, STEM)
    print(f"  pressure field (m_l = 5): largest {np.abs(exact_pressure).max():.2f}, run - reference rms "
          f"{np.sqrt(((pressure - exact_pressure) ** 2).mean()):.3f}")
    for name, entry in lines["runs"].items():
        print(f"  {name}: load {100 * (entry['load'] / entry['exact_load'] - 1):+.2f} %, torque "
              f"{100 * (entry['torque'] / entry['exact_torque'] - 1):+.2f} % of the spectral solution")


if __name__ == "__main__":
    main()
