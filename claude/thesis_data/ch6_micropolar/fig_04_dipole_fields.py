"""
Figure 04 - the dipole-wall collision (Re = 625, normal incidence): the vorticity beside the wall x = W at four
times, the Newtonian control and the micropolar fluid (kappa / mu = 3, l = W / 50, j = l^2, w = 0 on the wall).

  row 1   omega W / U of the Newtonian control (the upper half; the flow is symmetric about y = 0)
  row 2   omega W / U of the micropolar run
  row 3   their difference, micropolar minus Newtonian
  row 4   w - omega / 2 of the micropolar run: where the micro-rotation departs from the fluid's rotation

The four times: the first collision, the rebound, the second approach, the second collision. Contours in rows 1, 2:
omega W / U = +-10, 30, 50, 90, 150, 250 (dashed: negative).

Runs: experiment/wall_crossing/micropolar_dipole.py (logs/micropolar_mechanism/dipole/<run>/fields/). The windows the
figure draws are kept as data/fig_04_dipole_fields.npz (2 x 2 nodes averaged).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_04_dipole_fields"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
CONTROL, MICROPOLAR = "control_n1000", "mp_l50_n1000"
ROW_LABELS = ["Newtonian", r"micropolar, $\ell = W/50$", "micropolar $-$ Newtonian", r"micropolar, $\ell = W/50$"]
TIMES = [0.35, 0.45, 0.55, 0.65]
WINDOW = (0.4, 1.0, 0.0, 0.6)          # x from, to; y from, to (in W)
LEVELS = [-250, -150, -90, -50, -30, -10, 10, 30, 50, 90, 150, 250]
COARSEN = 2


def window_of(field: np.ndarray, resolution: int) -> np.ndarray:
    """The window's nodes of a full field (index 0 = x), COARSEN x COARSEN nodes averaged."""
    first_x, last_x = int(round((WINDOW[0] + 1.0) * resolution)), int(round((WINDOW[1] + 1.0) * resolution))
    first_y, last_y = int(round((WINDOW[2] + 1.0) * resolution)), int(round((WINDOW[3] + 1.0) * resolution))
    part = field[first_x:last_x, first_y:last_y].astype(np.float32)
    factor = COARSEN if resolution >= 500 else 1
    if factor > 1:
        part = part.reshape(part.shape[0] // factor, factor, part.shape[1] // factor, factor).mean(axis=(1, 3))
    return part


def export() -> dict:
    """The windows of the fields (from the run logs when they are here, else the kept copy)."""
    def field_path(run: str, moment: float):
        step = int(round(moment / dipole.parameters(run)["timestep"]))
        return dipole.OUT_ROOT / run / "fields" / f"field_{step:08d}.npz"

    if all(field_path(run, moment).exists() for run in (CONTROL, MICROPOLAR) for moment in TIMES):
        data = {}
        for run in (CONTROL, MICROPOLAR):
            resolution = dipole.parameters(run)["resolution"]
            for moment in TIMES:
                stored = np.load(field_path(run, moment))
                data[f"{run}_{moment}_vorticity"] = window_of(stored["vorticity"], resolution)
                if run == MICROPOLAR:
                    data[f"{run}_{moment}_departure"] = window_of(stored["spin_departure"], resolution)
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def main() -> None:
    style.setup()
    data = export()
    rows, columns = 4, len(TIMES)
    figure, axes = plt.subplots(rows, columns, figsize=(style.WIDE, 0.88 * style.WIDE), sharex=True, sharey=True)
    extent = WINDOW
    norms = [TwoSlopeNorm(0.0, -300.0, 300.0), TwoSlopeNorm(0.0, -300.0, 300.0), TwoSlopeNorm(0.0, -150.0, 150.0),
             TwoSlopeNorm(0.0, -60.0, 60.0)]
    images = [None] * rows
    for column, moment in enumerate(TIMES):
        control = data[f"{CONTROL}_{moment}_vorticity"]
        micropolar = data[f"{MICROPOLAR}_{moment}_vorticity"]
        shown = [control, micropolar, micropolar - control, data[f"{MICROPOLAR}_{moment}_departure"]]
        for row, field in enumerate(shown):
            axis = axes[row, column]
            images[row] = axis.imshow(field.T, origin="lower", extent=extent, cmap=style.FIELD_SIGNED,
                                      norm=norms[row], interpolation="bilinear", rasterized=True)
            if row < 2:
                nodes_x = np.linspace(extent[0], extent[1], field.shape[0], endpoint=False) + 0.5 * (
                    extent[1] - extent[0]) / field.shape[0]
                nodes_y = np.linspace(extent[2], extent[3], field.shape[1], endpoint=False) + 0.5 * (
                    extent[3] - extent[2]) / field.shape[1]
                axis.contour(nodes_x, nodes_y, field.T, levels=LEVELS, colors=style.INK, linewidths=0.35,
                             linestyles=["--" if level < 0 else "-" for level in LEVELS])
        axes[0, column].set_title(style.math(rf"t\,U/W = {moment:g}"), fontsize=style.FONT_SIZE, pad=4.0)
        axes[-1, column].set_xlabel(style.math(r"x\,/\,W"))
    letters = iter("abcdefghijklmnop")
    for row in range(rows):
        axes[row, 0].set_ylabel(style.math(r"y\,/\,W"))
        for column in range(columns):
            axis = axes[row, column]
            axis.set_xticks([0.5, 0.7, 0.9])
            axis.set_yticks([0.1, 0.3, 0.5])
            axis.text(0.04, 0.95, f"({next(letters)})", transform=axis.transAxes, ha="left", va="top",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
        axes[row, 0].text(-0.42, 0.5, ROW_LABELS[row], transform=axes[row, 0].transAxes, rotation=90, ha="center",
                          va="center", fontsize=style.FONT_SIZE - 1.0)
    figure.subplots_adjust(left=0.115, right=0.885, bottom=0.065, top=0.965, wspace=0.06, hspace=0.06)
    upper, lower = axes[0, -1].get_position(), axes[1, -1].get_position()
    bars = [([upper.x1 + 0.015, lower.y0, 0.018, upper.y1 - lower.y0], images[0], [-300, -200, -100, 0, 100, 200, 300],
             r"\omega\,W\,/\,U")]
    third, last = axes[2, -1].get_position(), axes[3, -1].get_position()
    bars.append(([third.x1 + 0.015, third.y0, 0.018, third.height], images[2], [-100, 0, 100],
                 r"\Delta\omega\,W\,/\,U"))
    bars.append(([last.x1 + 0.015, last.y0, 0.018, last.height], images[3], [-50, 0, 50],
                 r"(w - \omega/2)\,W\,/\,U"))
    for box, image, ticks, label in bars:
        bar = figure.colorbar(image, cax=figure.add_axes(box), extend="both", ticks=ticks)
        bar.set_label(style.math(label))
    style.save(figure, STEM)
    for moment in TIMES:
        difference = data[f"{MICROPOLAR}_{moment}_vorticity"] - data[f"{CONTROL}_{moment}_vorticity"]
        print(f"  t = {moment:g}: largest |omega| control {np.abs(data[f'{CONTROL}_{moment}_vorticity']).max():.0f}, "
              f"micropolar {np.abs(data[f'{MICROPOLAR}_{moment}_vorticity']).max():.0f}, difference "
              f"{np.abs(difference).max():.0f}, w - omega/2 {np.abs(data[f'{MICROPOLAR}_{moment}_departure']).max():.0f}")


if __name__ == "__main__":
    main()
