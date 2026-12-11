"""
Figure 14 - the micro-inertia and the energy the micro-rotation holds (mechanism check M2): the Couette flow of
figure 01 (m_l = 5, w_b = 0 on both walls) brought to its steady state, then the inner cylinder stopped at t = 0;
micro-inertia j = l^2, 10 l^2, 100 l^2 and the Newtonian control.

  (a) the kinetic energy K(t) / K(0) of the spin-down
  (b) the energy of the micro-rotation S(t) / K(0), S = sum V j |w|^2 / 2
  (c) j = 100 l^2: the power X = kappa sum V (w - omega / 2) . omega the micro-rotation hands to the flow, in the core
      and in the two wall layers (within 2 l of a wall), in the start-up and in the spin-down

Black lines: the time-dependent radial problem (micropolar_startup.reference_transient); symbols: the runs, the terms
from the solver's own curl v. Energies per unit depth; K(0) is the steady flow's.

Runs: experiment/wall_crossing/micropolar_startup.py (logs/micropolar_mechanism/startup/<run>/). What the figure draws
is kept as data/fig_14_spin_down.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_14_spin_down.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_startup as startup

STEM = "fig_14_spin_down"
EXPORT = style.HERE / "data" / f"{STEM}.json"
RUNS = ["newtonian", "j001", "j010", "j100"]
EXCHANGE_RUN = "j100"
KEYS = ("kinetic", "spin", "exchange_core", "exchange_wall")
LABELS = {"newtonian": "Newtonian", "j001": style.math(r"j = \ell^{2}"), "j010": style.math(r"j = 10\,\ell^{2}"),
          "j100": style.math(r"j = 100\,\ell^{2}")}
MARKERS = {"newtonian": {**style.run_markers(4, filled=False), "color": style.MUTED, "markeredgecolor": style.MUTED},
           "j001": style.run_markers(0), "j010": style.run_markers(1), "j100": style.run_markers(2)}


def export() -> dict:
    """The runs' energy series and the reference's at the same times (from the run logs when they are here)."""
    labels = [run + startup.STOP_SUFFIX for run in RUNS] + [EXCHANGE_RUN]
    if all((startup.OUT_ROOT / label / "energy.npz").exists() for label in labels):
        data = {}
        for label in labels:
            summary = json.loads((startup.OUT_ROOT / label / "summary.json").read_text(encoding="utf-8"))
            energy = dict(np.load(startup.OUT_ROOT / label / "energy.npz"))
            p = summary["parameters"]
            exact = startup.reference_transient(p, None, energy["time"], summary["phase"])
            terms = startup.profile_energy_terms(exact["radius"], exact["velocity"], exact["spin"], p)
            steady = startup.profile_energy_terms(
                exact["radius"], *(values[None, :] for values in startup.steady_profiles(p, exact["radius"])), p)
            data[label] = {"phase": summary["phase"], "micro_inertia_factor": summary["micro_inertia_factor"],
                           "steady_kinetic": float(steady["kinetic"][0]),
                           "time_in_gap_times": (energy["time"] / startup.GAP_TIME).tolist(),
                           **{key: [None if not np.isfinite(value) else float(value) for value in energy[key]]
                              for key in KEYS},
                           **{f"exact_{key}": terms[key].tolist() for key in KEYS}}
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def series(entry: dict, key: str) -> np.ndarray:
    return np.array([np.nan if value is None else value for value in entry[key]], dtype=np.float64)


def main() -> None:
    style.setup()
    data = export()
    figure, (kinetic_axis, spin_axis, exchange_axis) = plt.subplots(1, 3, figsize=(style.WIDE, 0.37 * style.WIDE))
    floor = 3.0e-5
    for run in RUNS:
        entry = data[run + startup.STOP_SUFFIX]
        time = np.asarray(entry["time_in_gap_times"])
        scale = entry["steady_kinetic"]
        thin = max(1, time.size // 28)
        for axis, key in ((kinetic_axis, "kinetic"), (spin_axis, "spin")):
            if key == "spin" and run == "newtonian":
                continue
            exact = series(entry, f"exact_{key}") / scale
            mine = series(entry, key) / scale
            axis.plot(time[exact > floor], exact[exact > floor], **style.EXACT)
            shown = np.arange(time.size)[::thin]
            shown = shown[mine[shown] > floor]
            axis.plot(time[shown], mine[shown], label=LABELS[run], **{**MARKERS[run], "markersize": 3.2})
    for axis, name in ((kinetic_axis, r"K\,/\,K(0)"), (spin_axis, r"S\,/\,K(0)")):
        axis.set_yscale("log")
        axis.set_ylim(floor, 2.0)
        axis.set_xlim(0.0, 9.0)
        axis.set_xlabel(style.math(r"t\,U\,/\,g"))
        axis.set_ylabel(style.math(name))
    kinetic_axis.legend(loc="upper right", borderaxespad=0.4, handletextpad=0.2, labelspacing=0.3,
                        title="lines: radial problem\nsymbols: the runs", title_fontsize=style.FONT_SIZE - 1.5)

    # (c) the exchange in the core and in the wall layers, start-up and spin-down, j = 100 l^2
    stop = data[EXCHANGE_RUN + startup.STOP_SUFFIX]
    start = data[EXCHANGE_RUN]
    power = stop["steady_kinetic"]                       # X in units of K(0) U / g: energies over the gap time
    choices = [(start, "exchange_core", 0, False, "start-up, core"), (start, "exchange_wall", 1, False,
                                                                     "start-up, wall layers"),
               (stop, "exchange_core", 0, True, "spin-down, core"), (stop, "exchange_wall", 1, True,
                                                                    "spin-down, wall layers")]
    exchange_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    for entry, key, colour, filled, name in choices:
        time = np.asarray(entry["time_in_gap_times"])
        later = time > 0.08                              # the wall's jump: the first records are singular at the wall
        exchange_axis.plot(time[later], series(entry, f"exact_{key}")[later] / power, **style.EXACT)
        thin = max(1, int(later.sum()) // 26)
        exchange_axis.plot(time[later][::thin], series(entry, key)[later][::thin] / power, label=name,
                           **{**style.run_markers(colour, filled=filled), "markersize": 3.2})
    # X spans three decades and changes its sign in the core of the spin-down: linear between +-0.002, logarithmic
    # beyond
    exchange_axis.set_yscale("symlog", linthresh=2.0e-3, linscale=0.5)
    exchange_axis.set_ylim(-4000.0, 0.08)
    exchange_axis.set_yticks([-1.0, -0.1, -0.01, 0.0, 0.01])
    exchange_axis.set_yticklabels(["$-1$", "$-0.1$", "$-0.01$", "0", "0.01"])
    exchange_axis.minorticks_off()
    exchange_axis.set_xlim(0.0, 9.0)
    exchange_axis.set_xlabel(style.math(r"t\,U\,/\,g"))
    exchange_axis.set_ylabel(style.math(r"X\,g\,/\,(K(0)\,U)"))
    exchange_axis.legend(loc="lower right", borderaxespad=0.4, handletextpad=0.2, labelspacing=0.25,
                         fontsize=style.FONT_SIZE - 2.0)
    exchange_axis.text(1.0, 1.03, LABELS[EXCHANGE_RUN], transform=exchange_axis.transAxes, ha="right", va="bottom")
    for axis, letter in zip((kinetic_axis, spin_axis, exchange_axis), "abc"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.17, top=0.9, wspace=0.5)
    style.save(figure, STEM)


if __name__ == "__main__":
    main()
