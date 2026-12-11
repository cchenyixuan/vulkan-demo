"""
Figure 10 - the micro-inertia in a transient: the start-up of the Couette flow of figure 01 (m_l = 5, w_b = 0) from
rest for the micro-inertia j = l^2, 10 l^2, 100 l^2, against the time-dependent radial problem.

  (a) w(r) at four times, j = l^2 (the micro-rotation follows the vorticity)
  (b) the same times, j = 100 l^2 (it lags)
  (c) w in the middle of the gap against time for the three values, with the steady value

Runs and reference: experiment/wall_crossing/micropolar_startup.py (logs/micropolar_mechanism/startup/<run>/). What the figure
draws is kept as data/fig_10_micro_inertia.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_10_micro_inertia.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_couette as couette
from experiment.wall_crossing import micropolar_startup as startup

STEM = "fig_10_micro_inertia"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
RUNS = ["j001", "j010", "j100"]
PROFILE_TIMES = [0.015, 0.06, 0.15, 0.75]
GAP = couette.OUTER - couette.INNER


def factor_label(factor) -> str:
    return style.math(r"j = \ell^{2}" if float(factor) == 1.0 else rf"j = {float(factor):g}\,\ell^{{2}}")


def export() -> dict:
    """The runs' profiles and the reference at the runs' sample times (from the run logs when they are here)."""
    if all((startup.OUT_ROOT / run / "summary.json").exists() for run in RUNS):
        data = {}
        for run in RUNS:
            summary = json.loads((startup.OUT_ROOT / run / "summary.json").read_text(encoding="utf-8"))
            profiles = dict(np.load(startup.OUT_ROOT / run / "profiles.npz"))
            exact = startup.reference_transient(summary["parameters"], summary["micro_inertia_factor"],
                                                profiles["time"])
            data[f"{run}_factor"] = summary["micro_inertia_factor"]
            for key in ("time", "radius", "velocity", "spin"):
                data[f"{run}_{key}"] = profiles[key]
            data[f"{run}_exact_radius"] = exact["radius"][::4]
            data[f"{run}_exact_spin"] = exact["spin"][:, ::4].astype(np.float32)
            data[f"{run}_exact_velocity"] = exact["velocity"][:, ::4].astype(np.float32)
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def main() -> None:
    style.setup()
    data = export()
    omega = couette.WALL_SPEED / couette.INNER
    figure, axes = plt.subplots(1, 3, figsize=(style.WIDE, 0.36 * style.WIDE))
    for axis, run in zip(axes[:2], ("j001", "j100")):
        times = data[f"{run}_time"]
        exact_position = (data[f"{run}_exact_radius"] - couette.INNER) / GAP
        for index, moment in enumerate(PROFILE_TIMES):
            sample = int(np.argmin(np.abs(times - moment)))
            position = (data[f"{run}_radius"][sample] - couette.INNER) / GAP
            axis.plot(exact_position, data[f"{run}_exact_spin"][sample] / omega, **style.EXACT)
            axis.plot(position[1::4], data[f"{run}_spin"][sample][1::4] / omega,
                      label=style.math(rf"t\,U / g = {times[sample] * couette.WALL_SPEED / GAP:.3g}"),
                      **{**style.run_markers(index), "markersize": 3.2, "markeredgecolor": "white",
                         "markeredgewidth": 0.3})
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(-5.0, 0.3)
        axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axis.set_xticklabels(["0", "0.25", "0.5", "0.75", "1" if run == "j100" else ""])
        axis.set_xlabel(style.math(style.RADIUS_IN_GAP))
        axis.text(0.97, 0.05, factor_label(data[f"{run}_factor"]), transform=axis.transAxes, ha="right", va="bottom")
    axes[0].set_ylabel(style.math(style.SPIN))
    axes[1].set_yticklabels([])
    axes[1].legend(loc="lower left", handletextpad=0.2, borderaxespad=0.5, labelspacing=0.3)
    history_axis = axes[2]
    for index, run in enumerate(RUNS):
        times = data[f"{run}_time"] * couette.WALL_SPEED / GAP
        middle = data[f"{run}_radius"].shape[1] // 2
        exact_middle = data[f"{run}_exact_radius"].size // 2
        history_axis.plot(times, data[f"{run}_exact_spin"][:, exact_middle] / omega, **style.EXACT)
        run_middle = 0.5 * (data[f"{run}_spin"][:, middle - 1] + data[f"{run}_spin"][:, middle])
        history_axis.plot(times[::2], run_middle[::2] / omega,
                          label=factor_label(data[f"{run}_factor"]),
                          **{**style.run_markers(index), "markersize": 3.2})
    steady = data["j001_exact_spin"][-1, data["j001_exact_radius"].size // 2] / omega
    history_axis.axhline(steady, color=style.MUTED, linewidth=0.6, linestyle=(0, (1, 1.5)), zorder=0)
    history_axis.set_xlim(0.0, float(data["j001_time"][-1]) * couette.WALL_SPEED / GAP)
    history_axis.set_xlabel(style.math(r"t\,U\,/\,g"))
    history_axis.set_ylabel(style.math(r"w\,/\,\Omega") + " at mid-gap")
    history_axis.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), handletextpad=0.2, borderaxespad=0.5)
    history_axis.text(0.97, 0.96, "lines: radial problem\nsymbols: the runs", transform=history_axis.transAxes,
                      ha="right", va="top", fontsize=style.FONT_SIZE - 1.5, linespacing=1.3)
    for axis, letter in zip(axes, "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.9, wspace=0.08)
    position = history_axis.get_position()
    history_axis.set_position([position.x0 + 0.075, position.y0, position.width - 0.075, position.height])
    style.save(figure, STEM)


if __name__ == "__main__":
    main()
