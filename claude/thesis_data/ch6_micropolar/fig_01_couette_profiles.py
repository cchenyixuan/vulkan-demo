"""
Figure 01 - concentric cylinders on wall_boundary crossing: the profiles of the runs against the exact solution.

  (a) v_theta of the Newtonian control and of a micropolar run (m_l = 2), which differ by about a hundredth of U
  (b) that difference, v_theta minus the Newtonian profile, for m_l = g / (2 l) = 2, 5, 10
  (c) the micro-rotation w for the same three runs (walls hold w = 0)
  (d) the two wall conditions at m_l = 5: w_b = 0 and w_b = the cylinder's angular velocity

Runs: experiment/wall_crossing/micropolar_couette.py (logs/micropolar_mechanism/couette/<run>/summary.json). The binned
profiles the figure draws are kept beside it as data/fig_01_couette_profiles.json, so the figure can be rebuilt
without the run logs.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_01_couette_profiles.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.validation import micropolar_couette_reference as reference
from experiment.wall_crossing import micropolar_couette as couette

STEM = "fig_01_couette_profiles"
EXPORT = style.HERE / "data" / f"{STEM}.json"
CONTROL = "n200_newtonian"
SWEEP = [("n200_l50", 2), ("n200_l20", 5), ("n200_l10", 10)]          # run, m
WALL_PAIR = [("n100_l10", "zero"), ("n100_l10_follow", "follow")]
RUNS = [CONTROL] + [run for run, _ in SWEEP] + [run for run, _ in WALL_PAIR]
GAP = couette.OUTER - couette.INNER
MARKERS = 37


def export() -> dict:
    """The binned profiles of the runs (from the run logs when they are here, else the kept copy)."""
    logs = {run: couette.OUT_ROOT / run / "summary.json" for run in RUNS}
    if all(path.exists() for path in logs.values()):
        data = {}
        for run, path in logs.items():
            summary = json.loads(path.read_text(encoding="utf-8"))
            profile = summary["profile"]
            data[run] = {"parameters": summary["parameters"], "particles": summary["particles"],
                         "time": summary["time"], "radius": profile["radius"], "velocity": profile["velocity"],
                         "spin": profile["spin"], "count": profile["count"],
                         "torque_fit_deviation": summary["torque_fit_deviation"]}
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def exact(run: str, radius: np.ndarray) -> tuple:
    solution, _ = couette.closed_form(couette.parameters(run))
    if solution is None:
        return (reference.newtonian_couette_velocity(radius, couette.INNER, couette.OUTER, couette.WALL_SPEED, 0.0),
                np.zeros_like(radius))
    return reference.velocity(solution, radius), reference.micro_rotation(solution, radius)


def chosen(position: np.ndarray) -> np.ndarray:
    """Indices of the bins drawn as markers: MARKERS of them, closer together towards the two walls."""
    targets = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, MARKERS)))
    return np.unique(np.abs(position[:, None] - targets[None, :]).argmin(axis=0))


def markers(index: int, filled: bool = True) -> dict:
    """The run's markers: filled ones a little smaller with a thin white rim, so that crowded ones stay apart."""
    keywords = style.run_markers(index, filled=filled)
    keywords.update(markersize=3.4)
    if filled:
        keywords.update(markeredgecolor="white", markeredgewidth=0.35)
    return keywords


CONTROL_MARKERS = {"linestyle": "none", "marker": "o", "markersize": 3.6, "markeredgecolor": style.INK,
                   "markeredgewidth": 0.7, "markerfacecolor": "white", "color": style.INK}


def main() -> None:
    style.setup()
    data = export()
    omega = couette.WALL_SPEED / couette.INNER
    dense = np.linspace(couette.INNER, couette.OUTER, 801)
    dense_position = (dense - couette.INNER) / GAP
    newtonian_dense = exact(CONTROL, dense)[0]

    def binned(run: str) -> tuple:
        radius = np.asarray(data[run]["radius"])
        return radius, (radius - couette.INNER) / GAP, np.asarray(data[run]["velocity"]), np.asarray(data[run]["spin"])

    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.74 * style.WIDE), sharex=True)
    (velocity_axis, difference_axis), (spin_axis, wall_axis) = axes

    # (a) the velocity itself: the control and the run with the largest effect
    radius, position, velocity, _ = binned(CONTROL)
    picks = chosen(position)
    velocity_axis.plot(dense_position, newtonian_dense / couette.WALL_SPEED, **style.EXACT)
    velocity_axis.plot(position[picks][::2], velocity[picks][::2] / couette.WALL_SPEED, label="Newtonian",
                       **CONTROL_MARKERS)
    run, _ = SWEEP[0]
    radius, position, velocity, _ = binned(run)
    picks = chosen(position)
    velocity_axis.plot(dense_position, exact(run, dense)[0] / couette.WALL_SPEED, label="exact", **style.EXACT)
    velocity_axis.plot(position[picks][1::2], velocity[picks][1::2] / couette.WALL_SPEED,
                       label="micropolar, " + style.math(r"m_\ell = 2"), **markers(0))
    velocity_axis.set_ylabel(style.math(style.VELOCITY))
    velocity_axis.set_ylim(-0.04, 1.04)
    handles, names = velocity_axis.get_legend_handles_labels()
    order = [names.index(name) for name in ("exact", "Newtonian", "micropolar, " + style.math(r"m_\ell = 2"))]
    velocity_axis.legend([handles[index] for index in order], [names[index] for index in order], loc="lower left",
                         handletextpad=0.4, borderaxespad=0.6)

    # (b) the departure from the Newtonian profile, (c) the micro-rotation
    for index, (run, half_gap_over_length) in enumerate(SWEEP):
        radius, position, velocity, spin = binned(run)
        picks = chosen(position)
        exact_velocity, exact_spin = exact(run, dense)
        difference_axis.plot(dense_position, 100.0 * (exact_velocity - newtonian_dense) / couette.WALL_SPEED,
                             **style.EXACT)
        difference_axis.plot(position[picks],
                             100.0 * (velocity[picks] - exact(CONTROL, radius[picks])[0]) / couette.WALL_SPEED,
                             label=style.math(rf"m_\ell = {half_gap_over_length},\ \ell\,/\,\Delta x = "
                                              rf"{data[run]['parameters']['length_over_spacing']}"),
                             **markers(index))
        spin_axis.plot(dense_position, exact_spin / omega, **style.EXACT)
        spin_axis.plot(position[picks], spin[picks] / omega, **markers(index))
    difference_axis.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.6)
    difference_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    difference_axis.set_ylabel(style.math(r"10^{2}\,(v_\theta - v_\theta^{\mathrm{N}})\,/\,U"))
    spin_axis.set_ylabel(style.math(style.SPIN))

    # (d) the wall condition of w on the turning cylinder
    labels = {"zero": style.math(r"w_b = 0") + " on both cylinders",
              "follow": style.math(r"w_b = \Omega") + " on the inner cylinder"}
    for index, (run, condition) in enumerate(WALL_PAIR):
        radius, position, _, spin = binned(run)
        picks = chosen(position)
        wall_axis.plot(dense_position, exact(run, dense)[1] / omega, **style.EXACT)
        wall_axis.plot(position[picks], spin[picks] / omega, label=labels[condition],
                       **(markers(1) if condition == "zero" else {**style.run_markers(3, filled=False),
                                                                  "markersize": 3.4}))
    wall_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    wall_axis.set_ylabel(style.math(style.SPIN))
    wall_axis.legend(loc="upper center", handletextpad=0.3, borderaxespad=0.8)

    for axis in (spin_axis, wall_axis):
        axis.set_xlabel(style.math(style.RADIUS_IN_GAP))
        axis.set_xlim(0.0, 1.0)
    for axis, letter in zip(axes.flat, "abcd"):
        style.panel_letter(axis, letter)
    wall_axis.text(1.0, 1.03, style.math(r"m_\ell = 5,\ \ell\,/\,\Delta x = 10"), transform=wall_axis.transAxes,
                   ha="right", va="bottom")

    spin_axis.text(1.0, 1.03, style.math(r"w_b = 0"), transform=spin_axis.transAxes, ha="right", va="bottom")
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.955, wspace=0.27, hspace=0.2)
    style.save(figure, STEM)
    for run in RUNS:
        print(f"  {run}: torque from the profile fit {100.0 * data[run]['torque_fit_deviation']:+.3f} % of exact")


if __name__ == "__main__":
    main()
