"""
Figure 04 - the dipole-wall collision (Re = 625, normal incidence): the vorticity beside the wall x = W at four
times, the Newtonian control and two micropolar fluids (kappa / mu = 3, l = W / 100 and W / 50, w = 0 on the wall).

  rows 1-3   omega W / U of the control, l = W / 100, l = W / 50 (the upper half; the flow is symmetric about y = 0)
  row 4      w - omega / 2 of the run with l = W / 50: where the micro-rotation departs from the fluid's rotation

Runs: experiment/wall_crossing/micropolar_dipole.py (logs/micropolar/dipole/<run>/fields/). The windows the figure
draws are kept as data/fig_04_dipole_fields.npz (2 x 2 nodes averaged).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_04_dipole_fields"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
RUNS = ["control_n1000", "mp_l100_n1000", "mp_l50_n1000"]
# run -> the directories its fields may be in under logs/micropolar/dipole, the first that has them all is used
# (absent: the run's name). The control ran twice: the first run stopped at t = 0.675 when its machine restarted
# (every time drawn here lies before that), the second ran to t = 1.
DIRECTORIES = {"control_n1000": ["control_n1000_rerun", "control_n1000_interrupted"]}
ROW_LABELS = ["Newtonian", r"$\ell = W/100$", r"$\ell = W/50$"]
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
        candidates = [dipole.OUT_ROOT / directory / "fields" for directory in DIRECTORIES.get(run, [run])]
        steps = [int(round(other / dipole.parameters(run)["timestep"])) for other in TIMES]
        complete = [fields for fields in candidates
                    if all((fields / f"field_{number:08d}.npz").exists() for number in steps)]
        return (complete[0] if complete else candidates[0]) / f"field_{step:08d}.npz"

    if all(field_path(run, moment).exists() for run in RUNS for moment in TIMES):
        data = {}
        for run in RUNS:
            resolution = dipole.parameters(run)["resolution"]
            for moment in TIMES:
                stored = np.load(field_path(run, moment))
                data[f"{run}_{moment}_vorticity"] = window_of(stored["vorticity"], resolution)
                if "spin_departure" in stored and run == RUNS[-1]:
                    data[f"{run}_{moment}_departure"] = window_of(stored["spin_departure"], resolution)
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def main() -> None:
    style.setup()
    data = export()
    rows, columns = len(RUNS) + 1, len(TIMES)
    figure, axes = plt.subplots(rows, columns, figsize=(style.WIDE, 0.88 * style.WIDE), sharex=True, sharey=True)
    extent = WINDOW
    norm = TwoSlopeNorm(0.0, -300.0, 300.0)
    departure_norm = TwoSlopeNorm(0.0, -60.0, 60.0)
    image = departure_image = None
    for row, run in enumerate(RUNS):
        for column, moment in enumerate(TIMES):
            axis = axes[row, column]
            field = data[f"{run}_{moment}_vorticity"]
            image = axis.imshow(field.T, origin="lower", extent=extent, cmap=style.FIELD_SIGNED, norm=norm,
                                interpolation="bilinear", rasterized=True)
            nodes_x = np.linspace(extent[0], extent[1], field.shape[0], endpoint=False) + 0.5 * (
                extent[1] - extent[0]) / field.shape[0]
            nodes_y = np.linspace(extent[2], extent[3], field.shape[1], endpoint=False) + 0.5 * (
                extent[3] - extent[2]) / field.shape[1]
            axis.contour(nodes_x, nodes_y, field.T, levels=LEVELS, colors=style.INK, linewidths=0.35,
                         linestyles=["--" if level < 0 else "-" for level in LEVELS])
    for column, moment in enumerate(TIMES):
        axis = axes[-1, column]
        departure_image = axis.imshow(data[f"{RUNS[-1]}_{moment}_departure"].T, origin="lower", extent=extent,
                                      cmap=style.FIELD_SIGNED, norm=departure_norm, interpolation="bilinear",
                                      rasterized=True)
        axes[0, column].set_title(style.math(rf"t\,U/W = {moment:g}"), fontsize=style.FONT_SIZE, pad=4.0)
        axis.set_xlabel(style.math(r"x\,/\,W"))
    letters = iter("abcdefghijklmnop")
    for row in range(rows):
        axes[row, 0].set_ylabel(style.math(r"y\,/\,W"))
        for column in range(columns):
            axis = axes[row, column]
            axis.set_xticks([0.5, 0.7, 0.9])
            axis.set_yticks([0.1, 0.3, 0.5])
            axis.text(0.04, 0.95, f"({next(letters)})", transform=axis.transAxes, ha="left", va="top",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
    for row, label in enumerate(ROW_LABELS + [ROW_LABELS[-1]]):
        axes[row, 0].text(-0.42, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center")
    figure.subplots_adjust(left=0.115, right=0.885, bottom=0.065, top=0.965, wspace=0.06, hspace=0.06)
    upper = axes[0, -1].get_position()
    lower = axes[len(RUNS) - 1, -1].get_position()
    bar_axis = figure.add_axes([upper.x1 + 0.015, lower.y0, 0.018, upper.y1 - lower.y0])
    bar = figure.colorbar(image, cax=bar_axis, extend="both", ticks=[-300, -200, -100, 0, 100, 200, 300])
    bar.set_label(style.math(r"\omega\,W\,/\,U"))
    last = axes[-1, -1].get_position()
    bar_axis = figure.add_axes([last.x1 + 0.015, last.y0, 0.018, last.height])
    bar = figure.colorbar(departure_image, cax=bar_axis, extend="both", ticks=[-50, 0, 50])
    bar.set_label(style.math(r"(w - \omega/2)\,W\,/\,U"))
    style.save(figure, STEM)


if __name__ == "__main__":
    main()
