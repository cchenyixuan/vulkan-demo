"""
Figure 02 - the lid-driven cavity of a micropolar fluid on wall_boundary crossing: centre lines against the
finite-difference solution, and the fields of the micro-rotation.

  (a) u on the vertical centre line, (b) v on the horizontal one: the runs (micropolar on one card and on two, the
      Newtonian control) on the finite-difference solutions of the micropolar fluid and of its two Newtonian
      relatives (viscosity mu + kappa / 2 and mu + kappa), with the benchmark of Marchi et al. at Re = 400
  (c) the micro-rotation w, (d) w minus half the vorticity, from the last state of the run on two cards (the
      dashed line is the cut between the two cards)

Kappa / mu = 3, l = L / 20, j = l^2, w = 0 on the four walls; Reynolds number 1000 on mu, 400 on mu + kappa / 2,
250 on mu + kappa; 250^2 particles.

Runs: experiment/wall_crossing/micropolar_cavity.py; reference: experiment/validation/micropolar_cavity_reference.py
(claude/micropolar_crossing/cavity_reference/). What the figure draws is kept as data/fig_02_cavity.json (lines) and
data/fig_02_cavity_fields.npz (the two fields on a grid), so it can be rebuilt without the run logs.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_02_cavity.py
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import TwoSlopeNorm

import style
from experiment.validation import micropolar_cavity_reference as reference
from experiment.wall_crossing import micropolar_cavity as cavity

STEM = "fig_02_cavity"
LINES = style.HERE / "data" / f"{STEM}.json"
FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
MARCHI = style.HERE / "reference" / "marchi_re400.csv"
TABLE = cavity.TABLES / "cavity_round1.json"
STATE_RUN = cavity.OUT_ROOT / "mp_n250_k2"          # the two-card run of the table, run with --save-state
REFERENCE_CASES = ("newtonian_far", "newtonian_wall", "micropolar")
GRID = 400
RUN_CONTOUR = "#f4d35e"                     # the run's own contour lines, over the reference's black ones
NEIGHBOURS = 64
MARKERS = 41


def fitted_fields(state) -> dict:
    """w and w - curl v / 2 on GRID^2 cell centres of the cavity: at every centre a quadratic moving-least-squares fit
    of the particles within 4 dx (the weights of micropolar_cavity.fitted_values); the fit's value of w and its
    gradients of u and v."""
    from scipy.spatial import cKDTree
    positions = state["positions"].astype(np.float64)
    fields = np.column_stack([state["velocities"].astype(np.float64), state["spin"].astype(np.float64)])
    tree = cKDTree(positions)
    centres = (np.arange(GRID) + 0.5) / GRID
    physical = -cavity.WALL + centres * cavity.SIDE
    grid_x, grid_y = np.meshgrid(physical, physical, indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    spin = np.empty(points.shape[0])
    vorticity = np.empty(points.shape[0])
    radius = cavity.FIT_RADIUS
    for start in range(0, points.shape[0], 20000):
        chunk = points[start:start + 20000]
        distance, index = tree.query(chunk, k=NEIGHBOURS, distance_upper_bound=radius)
        inside = np.isfinite(distance)
        index = np.where(inside, index, 0)
        offset = (positions[index] - chunk[:, None, :]) / radius
        scaled = np.where(inside, distance / radius, 1.0)
        weight = np.where(inside, (1.0 - scaled) ** 4 * (4.0 * scaled + 1.0), 0.0)
        basis = np.stack([np.ones_like(scaled), offset[..., 0], offset[..., 1], offset[..., 0] ** 2,
                          offset[..., 0] * offset[..., 1], offset[..., 1] ** 2], axis=-1)
        normal = np.einsum("pka,pk,pkb->pab", basis, weight, basis)
        right = np.einsum("pka,pk,pkf->paf", basis, weight, fields[index])
        coefficients = np.linalg.solve(normal, right)                   # (points, 6, 3)
        spin[start:start + 20000] = coefficients[:, 0, 2]
        vorticity[start:start + 20000] = (coefficients[:, 1, 1] - coefficients[:, 2, 0]) / radius
    scale = cavity.SIDE / cavity.LID_SPEED
    return {"spin": (spin * scale).reshape(GRID, GRID).astype(np.float32),
            "excess": ((spin - 0.5 * vorticity) * scale).reshape(GRID, GRID).astype(np.float32)}


def export() -> tuple:
    """(lines, fields): from the runs' table, the reference and the kept state when they are here, else the copies."""
    state_path = STATE_RUN / "state.npz"
    if TABLE.exists() and state_path.exists():
        table = json.loads(TABLE.read_text(encoding="utf-8"))
        lines = {"coordinate": table["coordinate"], "runs": table["lines"], "reference": {}}
        for case in REFERENCE_CASES:
            with np.load(cavity.REFERENCE / f"cavity_reference_{case}.npz") as stored:
                u, v = reference.centre_line_velocities(stored["stream"].astype(np.float64))
            lines["reference"][case] = {"coordinate": np.linspace(0.0, 1.0, u.size).tolist(), "u": u.tolist(),
                                        "v": v.tolist()}
        summary = json.loads((STATE_RUN / "summary.json").read_text(encoding="utf-8"))
        first, second = summary["slab_x_ranges"]
        lines["cut"] = (0.5 * (first[1] + second[0]) + cavity.WALL) / cavity.SIDE
        lines["state_time"] = summary["time"]
        LINES.parent.mkdir(exist_ok=True)
        LINES.write_text(json.dumps(lines), encoding="utf-8", newline="\n")
        with np.load(cavity.REFERENCE / "cavity_reference_micropolar.npz") as stored:
            reference_fields = {"reference_spin": stored["spin"].astype(np.float32),
                                "reference_excess": (stored["spin"].astype(np.float64)
                                                     - 0.5 * stored["vorticity"].astype(np.float64)).astype(np.float32)}
        with np.load(state_path) as state:
            np.savez_compressed(FIELDS, **fitted_fields(state), **reference_fields)
    with np.load(FIELDS) as stored:
        fields = {name: stored[name] for name in stored.files}
    return json.loads(LINES.read_text(encoding="utf-8")), fields


def main() -> None:
    style.setup()
    lines, fields = export()
    with open(MARCHI, encoding="utf-8") as handle:
        marchi = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    coordinate = np.asarray(lines["coordinate"])
    picks = np.linspace(0, coordinate.size - 1, MARKERS).round().astype(int)

    figure = plt.figure(figsize=(style.WIDE, 0.9 * style.WIDE))
    grid = figure.add_gridspec(2, 2, left=0.095, right=0.915, bottom=0.07, top=0.955, wspace=0.40, hspace=0.27)
    u_axis, v_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    spin_axis, excess_axis = figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[1, 1])

    reference_styles = {
        "newtonian_far": (dict(style.EXACT), "Newtonian, " + style.math(r"\mu + \kappa/2")),
        "newtonian_wall": ({"color": style.INK, **style.RULE}, "Newtonian, " + style.math(r"\mu + \kappa")),
        "micropolar": ({"color": style.INK, **style.FIRST_ORDER}, "micropolar"),
    }
    run_styles = {
        "newtonian_n250": ({"linestyle": "none", "marker": "o", "markersize": 3.6, "markeredgecolor": style.INK,
                            "markeredgewidth": 0.7, "markerfacecolor": "white", "color": style.INK},
                           "Newtonian, one card", picks[::2]),
        "mp_n250": ({**style.run_markers(0), "markersize": 3.6, "markeredgecolor": "white",
                     "markeredgewidth": 0.35}, "micropolar, one card", picks[::2]),
        "mp_n250_k2": ({"linestyle": "none", "marker": "x", "markersize": 3.8, "markeredgewidth": 0.9,
                        "color": style.SERIES[1][0]}, "micropolar, two cards", picks[1::2]),
    }
    for axis, component, marchi_keys in ((u_axis, "u", ("y", "u")), (v_axis, "v", ("x", "v"))):
        for case, (keywords, label) in reference_styles.items():
            axis.plot(lines["reference"][case]["coordinate"], lines["reference"][case][component], label=label,
                      zorder=2, **keywords)
        axis.plot([row[marchi_keys[0]] for row in marchi], [row[marchi_keys[1]] for row in marchi], linestyle="none",
                  marker="s", markersize=2.6, color=style.INK, label="Marchi et al., " + style.math("Re = 400"),
                  zorder=3)
        for run, (keywords, label, chosen) in run_styles.items():
            axis.plot(coordinate[chosen], np.asarray(lines["runs"][run][component])[chosen], label=label, zorder=4,
                      **keywords)
        axis.set_xlim(0.0, 1.0)
    u_axis.set_xlabel(style.math(r"y\,/\,L"))
    u_axis.set_ylabel(style.math(style.CAVITY_U))
    v_axis.set_xlabel(style.math(r"x\,/\,L"))
    v_axis.set_ylabel(style.math(style.CAVITY_V))
    handles, names = u_axis.get_legend_handles_labels()
    u_axis.legend(handles[:4], names[:4], loc="upper left", handletextpad=0.5, borderaxespad=0.5, labelspacing=0.35,
                  title="finite differences", title_fontsize=style.FONT_SIZE - 1.0, alignment="left")
    v_axis.legend(handles[4:], names[4:], loc="lower left", handletextpad=0.3, borderaxespad=0.5, labelspacing=0.35,
                  title="runs, " + style.math(r"250^2") + " particles", title_fontsize=style.FONT_SIZE - 1.0,
                  alignment="left")

    # colours: the run. Lines at the levels the colour bar marks: the finite differences (black) with the run's own
    # (light dashes) drawn over them, so the two show as one two-coloured line where they agree
    centres = (np.arange(GRID) + 0.5) / GRID
    nodes = np.linspace(0.0, 1.0, fields["reference_spin"].shape[0])
    for axis, name, label, limit, marked in (
            (spin_axis, "spin", style.CAVITY_SPIN, 2.5, [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0]),
            (excess_axis, "excess", style.CAVITY_EXCESS_SPIN, 10.0, [-6.0, -3.0, -1.0, 1.0, 3.0, 6.0])):
        image = axis.imshow(fields[name].T, origin="lower", extent=(0.0, 1.0, 0.0, 1.0), cmap=style.FIELD_SIGNED,
                            norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), interpolation="bilinear",
                            rasterized=True)
        axis.contour(nodes, nodes, fields[f"reference_{name}"].T, levels=marked, colors=style.INK, linewidths=0.7,
                     linestyles="solid")
        axis.contour(centres, centres, fields[name].T, levels=marked, colors=RUN_CONTOUR, linewidths=0.7,
                     linestyles=[(0, (2.2, 2.2))])
        axis.axvline(lines["cut"], color=style.MUTED, linewidth=0.7, linestyle=(0, (1, 1.8)))
        axis.set_aspect("equal")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel(style.math(r"x\,/\,L"))
        axis.set_xticks(np.linspace(0.0, 1.0, 6))
        axis.set_yticks(np.linspace(0.0, 1.0, 6))
        bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.035, extend="both",
                              ticks=sorted(marked + ([0.0] if name == "spin" else [])))
        bar.set_label(style.math(label))
        bar.ax.tick_params(direction="in", width=0.6)
        bar.outline.set_linewidth(0.6)
    spin_axis.set_ylabel(style.math(r"y\,/\,L"))
    # the key of the contour lines, in the featureless middle of (d): the reference's line with the run's dashes on it
    excess_axis.plot([], [], color=style.INK, linewidth=0.7, label="finite differences")
    excess_axis.plot([], [], color=RUN_CONTOUR, linewidth=0.7, linestyle=(0, (2.2, 2.2)), label="run, two cards",
                     path_effects=[patheffects.Stroke(linewidth=1.5, foreground=style.MUTED), patheffects.Normal()])
    excess_axis.legend(loc="center", handletextpad=0.5, labelspacing=0.3, handlelength=2.2,
                       title="lines at the marked levels", title_fontsize=style.FONT_SIZE - 1.0, alignment="left")
    for axis, letter in zip((u_axis, v_axis, spin_axis, excess_axis), "abcd"):
        style.panel_letter(axis, letter)
    style.save(figure, STEM)
    print(f"  the cut between the two cards at x / L = {lines['cut']:.4f}; fields of the state at t = "
          f"{lines['state_time']:.2f} L / U: |w| L / U up to {np.abs(fields['spin']).max():.2f}, |w - curl v / 2| "
          f"L / U up to {np.abs(fields['excess']).max():.1f}")


if __name__ == "__main__":
    main()
