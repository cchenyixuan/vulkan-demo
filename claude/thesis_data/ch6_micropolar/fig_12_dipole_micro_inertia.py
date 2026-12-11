"""
Figure 12 - the micro-inertia in the dipole-wall collision and the energy the micro-rotation exchanges with the flow
(mechanism check M3): l = W / 50, kappa / mu = 3, W / dx = 500, j = l^2 / 10, l^2, 10 l^2, and the Newtonian control.

  (a) the enstrophy Z(t)            (b) the largest vorticity on the wall x = W, against time
  (c) the energy of the micro-rotation S(t) = sum V j |w|^2 / 2
  (d) the power X = kappa sum V (w - omega / 2) . omega the micro-rotation hands to the flow: the interior (solid)
      and the wall layer, within 3 l of a wall (dashed)

Every line is a run; there is no reference for this case. Energies per unit depth and density, in U^2 W^2 (the
dipole's kinetic energy is 2 at t = 0); the terms of (d) from the solver's own curl v.

Runs: experiment/wall_crossing/micropolar_dipole.py (logs/micropolar_mechanism/dipole/<run>/samples.npz). What the
figure draws is kept as data/fig_12_dipole_micro_inertia.json.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_12_dipole_micro_inertia.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_12_dipole_micro_inertia"
EXPORT = style.HERE / "data" / f"{STEM}.json"
RUNS = ["control_n500", "mp_l50_j01_n500", "mp_l50_n500", "mp_l50_j10_n500"]
LABELS = {"control_n500": "Newtonian", "mp_l50_j01_n500": r"$j = \ell^{2}/10$", "mp_l50_n500": r"$j = \ell^{2}$",
          "mp_l50_j10_n500": r"$j = 10\,\ell^{2}$"}
LINES = {"control_n500": {"color": style.INK, "linestyle": "-", "linewidth": 0.9},
         "mp_l50_j01_n500": {"color": style.SERIES[1][0], "linestyle": "-", "linewidth": 1.1},
         "mp_l50_n500": {"color": style.SERIES[2][0], "linestyle": "-", "linewidth": 1.1},
         "mp_l50_j10_n500": {"color": style.SERIES[3][0], "linestyle": "-", "linewidth": 1.1}}
KEYS = ("time", "enstrophy", "energy", "kinetic_energy", "spin_energy", "exchange_interior", "exchange_wall")


def export() -> dict:
    if all((dipole.OUT_ROOT / run / "samples.npz").exists() for run in RUNS):
        data = {}
        for run in RUNS:
            samples = np.load(dipole.OUT_ROOT / run / "samples.npz")
            data[run] = {key: [None if not np.isfinite(value) else float(value) for value in samples[key]]
                         for key in KEYS}
            data[run]["wall"] = np.nanmax(np.abs(samples["wall_fit_vorticity"]), axis=1).astype(float).tolist()
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def series(entry: dict, key: str) -> np.ndarray:
    return np.array([np.nan if value is None else value for value in entry[key]], dtype=np.float64)


def main() -> None:
    style.setup()
    data = export()
    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.72 * style.WIDE))
    (enstrophy_axis, wall_axis), (spin_axis, exchange_axis) = axes
    for run in RUNS:
        entry = data[run]
        times = series(entry, "time")
        enstrophy_axis.plot(times, series(entry, "enstrophy"), label=LABELS[run], **LINES[run])
        wall_axis.plot(times, series(entry, "wall"), **LINES[run])
        if run == RUNS[0]:
            continue
        spin_axis.plot(times, series(entry, "spin_energy"), label=LABELS[run], **LINES[run])
        exchange_axis.plot(times, series(entry, "exchange_interior"), **LINES[run])
        exchange_axis.plot(times, series(entry, "exchange_wall"), **{**LINES[run], "linestyle": (0, (4, 1.6))})
    enstrophy_axis.set_ylim(100.0, 1000.0)
    enstrophy_axis.set_ylabel(style.math(rf"{style.ENSTROPHY}\,/\,U^{{2}}"))
    enstrophy_axis.legend(loc="upper right", borderaxespad=0.6, handlelength=2.6)
    wall_axis.set_ylim(0.0, None)
    wall_axis.set_ylabel(style.math(r"\max_y |\omega_{\mathrm{wall}}|\,W\,/\,U"))
    spin_axis.set_yscale("log")
    spin_axis.set_ylabel(style.math(r"S\,/\,(U^{2} W^{2})"))
    spin_axis.text(0.04, 0.05, "colours as in (a)", transform=spin_axis.transAxes,
                   fontsize=style.FONT_SIZE - 1.5)
    exchange_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    exchange_axis.set_ylabel(style.math(r"X\,/\,(U^{3} W)"))
    exchange_axis.legend([plt.Line2D([], [], color=style.MUTED, linewidth=1.1),
                          plt.Line2D([], [], color=style.MUTED, linewidth=1.1, linestyle=(0, (4, 1.6)))],
                         ["interior", "wall layer (" + style.math("3" + style.LENGTH) + ")"], loc="lower right",
                         borderaxespad=0.6, handlelength=1.8, handletextpad=0.5, labelspacing=0.3,
                         title="colours as in (a)", title_fontsize=style.FONT_SIZE - 1.5)
    for axis in (enstrophy_axis, wall_axis):
        axis.set_xlim(0.2, 1.0)
        axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    for axis in (spin_axis, exchange_axis):
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    for axis, letter in zip(axes.flat, "abcd"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.095, right=0.985, bottom=0.085, top=0.955, wspace=0.27, hspace=0.34)
    style.save(figure, STEM)
    control = series(data[RUNS[0]], "enstrophy")
    control_times = series(data[RUNS[0]], "time")
    control_peak = control[(control_times > 0.3) & (control_times < 0.44)].max()
    for run in RUNS[1:]:
        entry = data[run]
        times, enstrophy = series(entry, "time"), series(entry, "enstrophy")
        window = (times > 0.3) & (times < 0.44)
        print(f"  {run}: first enstrophy maximum {enstrophy[window].max():.1f} "
              f"({100 * (enstrophy[window].max() / control_peak - 1):+.1f} % of the control's); S(0) "
              f"{series(entry, 'spin_energy')[0]:.4f}, K(0) {series(entry, 'kinetic_energy')[0]:.4f}")


if __name__ == "__main__":
    main()
