"""
Figure 12 - the micro-inertia in the dipole-wall collision (l = W / 50, kappa / mu = 3, W / dx = 500): Theta =
l^2 / 10, l^2, 10 l^2 beside the Newtonian control of the same resolution.

  (a) the enstrophy Omega(t)        (b) the largest vorticity on the wall x = W, against time

Runs: experiment/wall_crossing/micropolar_dipole.py (control_n500, mp_l50_j01_n500, mp_l50_n500, mp_l50_j10_n500).
What the figure draws is kept as data/fig_12_dipole_micro_inertia.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_12_dipole_micro_inertia.py
"""
import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_12_dipole_micro_inertia"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
RUNS = ["control_n500", "mp_l50_j01_n500", "mp_l50_n500", "mp_l50_j10_n500"]
LABELS = {"control_n500": "Newtonian", "mp_l50_j01_n500": r"$\Theta = \ell^{2}/10$", "mp_l50_n500": r"$\Theta = \ell^{2}$",
          "mp_l50_j10_n500": r"$\Theta = 10\,\ell^{2}$"}
LINES = {"control_n500": {"color": style.INK, "linestyle": "-", "linewidth": 0.9},
         "mp_l50_j01_n500": {"color": style.SERIES[1][0], "linestyle": (0, (5, 1.5)), "linewidth": 1.1},
         "mp_l50_n500": {"color": style.SERIES[2][0], "linestyle": "-", "linewidth": 1.1},
         "mp_l50_j10_n500": {"color": style.SERIES[3][0], "linestyle": (0, (1.2, 1.2)), "linewidth": 1.3}}


def export() -> dict:
    if all((dipole.OUT_ROOT / run / "samples.npz").exists() for run in RUNS):
        data = {}
        for run in RUNS:
            samples = np.load(dipole.OUT_ROOT / run / "samples.npz")
            data[f"{run}__time"] = samples["time"]
            data[f"{run}__enstrophy"] = samples["enstrophy"]
            data[f"{run}__energy"] = samples["energy"]
            data[f"{run}__wall"] = np.nanmax(np.abs(samples["wall_fit_vorticity"]), axis=1)
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def main() -> None:
    style.setup()
    data = export()
    figure, (enstrophy_axis, wall_axis) = plt.subplots(1, 2, figsize=(style.WIDE, 0.38 * style.WIDE))
    for run in RUNS:
        times = data[f"{run}__time"]
        enstrophy_axis.plot(times, data[f"{run}__enstrophy"], label=LABELS[run], **LINES[run])
        wall_axis.plot(times, data[f"{run}__wall"], **LINES[run])
    enstrophy_axis.set_xlim(0.2, 1.0)
    enstrophy_axis.set_ylim(100.0, 1000.0)
    enstrophy_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    enstrophy_axis.set_ylabel(style.math(r"\Omega\,/\,U^{2}"))
    enstrophy_axis.legend(loc="upper right", borderaxespad=0.6, handlelength=2.6)
    wall_axis.set_xlim(0.2, 1.0)
    wall_axis.set_ylim(0.0, None)
    wall_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    wall_axis.set_ylabel(style.math(r"\max_y |\omega_{\mathrm{wall}}|\,W\,/\,U"))
    for axis, letter in zip((enstrophy_axis, wall_axis), "ab"):
        style.panel_letter(axis, letter)
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.91, wspace=0.27)
    style.save(figure, STEM)
    control = data["control_n500__enstrophy"].max()
    for run in RUNS[1:]:
        times, enstrophy = data[f"{run}__time"], data[f"{run}__enstrophy"]
        window = (times > 0.3) & (times < 0.44)
        print(f"  {run}: first enstrophy maximum {enstrophy[window].max():.1f} "
              f"({100 * (enstrophy[window].max() / control - 1):+.1f} % of the control's)")


if __name__ == "__main__":
    main()
