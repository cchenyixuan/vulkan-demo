"""
Figure 06 - the journal bearing (eccentricity ratio 0.6, kappa / mu = 3, m = g / (2 l) = 5, w_b = 0, Re = 1): the
fields of the run with the spectral solution of the micropolar creeping flow drawn on them.

  (a) the pressure, in mu_inf U R1 / g^2            (b) the speed with the run's streamlines
  (c) the micro-rotation w / Omega                  (d) w minus half the vorticity, with the narrowest gap enlarged

Colours: the run (experiment/wall_crossing/micropolar_eccentric.py, logs/micropolar/eccentric/<run>/state.npz) by a
quadratic moving-least-squares fit on a grid fitted to the two cylinders (s across the local gap, the angle about
the journal's axis). Black lines in (a), (c): the reference's contours at the colour bar's ticks; yellow dashes:
the run's own. What the figure draws is kept as data/fig_06_bearing_fields.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_06_bearing_fields.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

import fields
import style
from experiment.wall_crossing import micropolar_eccentric as eccentric

STEM = "fig_06_bearing_fields"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
RUN = "e06_n100_m5_delta"
ACROSS, AROUND = 81, 1440
RUN_CONTOUR = "#f4d35e"


def export() -> dict:
    """The run's fields and the reference's on the fitted grid (from the run's state when it is here)."""
    state_path = eccentric.OUT_ROOT / RUN / "state.npz"
    if state_path.exists():
        p = eccentric.parameters(RUN.removesuffix(eccentric.STORAGE_SUFFIX))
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
        velocity_x, velocity_y = fitted[:, 0].reshape(shape), fitted[:, 1].reshape(shape)
        vorticity = (gradients[:, 1, 0] - gradients[:, 0, 1]).reshape(shape)
        # the stream function: the flux across each ray from the journal outwards
        around = -velocity_x * direction[None, :, 1] + velocity_y * direction[None, :, 0]
        step = gap[None, :] * (across[1] - across[0])
        stream = np.concatenate([np.zeros((1, shape[1])),
                                 np.cumsum(0.5 * (around[1:] + around[:-1]) * step, axis=0)], axis=0)
        solved = eccentric.spectral_reference(p, radial_points=36, angular_points=128)
        from experiment.validation import micropolar_bearing_reference as bearing
        # the reference is evaluated a hair inside the two walls (the map leaves the rectangle outside them)
        exact = bearing.evaluate(solved, np.column_stack([
            (centre[0] + (eccentric.INNER + np.clip(across, 1e-6, 1.0 - 1e-6)[:, None] * gap[None, :])
             * direction[None, :, 0]).ravel(),
            (centre[1] + (eccentric.INNER + np.clip(across, 1e-6, 1.0 - 1e-6)[:, None] * gap[None, :])
             * direction[None, :, 1]).ravel()]))
        data = {"x": grid_x, "y": grid_y, "pressure": fitted[:, 3].reshape(shape), "spin": fitted[:, 2].reshape(shape),
                "speed": np.hypot(velocity_x, velocity_y), "vorticity": vorticity, "stream": stream,
                "exact_pressure": exact["pressure"].reshape(shape), "exact_spin": exact["spin"].reshape(shape),
                "exact_vorticity": exact["vorticity"].reshape(shape), "offset": p["offset"]}
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **{key: np.asarray(value, dtype=np.float32) for key, value in data.items()})
    return dict(np.load(EXPORT))


def outline(axis, offset: float) -> None:
    angle = np.linspace(0.0, 2.0 * np.pi, 721)
    for centre, radius in ((0.0, eccentric.OUTER), (offset, eccentric.INNER)):
        axis.plot((centre + radius * np.cos(angle)) / eccentric.GAP, radius * np.sin(angle) / eccentric.GAP,
                  color=style.INK, linewidth=0.6)


def main() -> None:
    style.setup()
    data = export()
    gap = eccentric.GAP
    x, y = data["x"] / gap, data["y"] / gap
    offset = float(data["offset"])
    pressure_scale = eccentric.DENSITY * eccentric.FAR_VISCOSITY * eccentric.WALL_SPEED * eccentric.INNER / gap ** 2
    pressure = (data["pressure"] - data["pressure"].mean()) / pressure_scale
    exact_pressure = (data["exact_pressure"] - data["exact_pressure"].mean()) / pressure_scale
    spin, exact_spin = data["spin"] / eccentric.OMEGA, data["exact_spin"] / eccentric.OMEGA
    excess = (data["spin"] - 0.5 * data["vorticity"]) / eccentric.OMEGA

    figure, axes = plt.subplots(2, 2, figsize=(style.WIDE, 0.8 * style.WIDE))
    (pressure_axis, speed_axis), (spin_axis, excess_axis) = axes

    def signed(axis, values, limit, label, ticks):
        image = axis.pcolormesh(x, y, values, cmap=style.FIELD_SIGNED, norm=TwoSlopeNorm(0.0, -limit, limit),
                                shading="gouraud", rasterized=True)
        bar = figure.colorbar(image, ax=axis, pad=0.02, fraction=0.046, ticks=ticks)
        bar.set_label(label, labelpad=2.0)
        return bar

    limit = 6.0
    ticks = [-6, -4, -2, 0, 2, 4, 6]
    signed(pressure_axis, pressure, limit, style.math(r"(p - \bar p)\,g^{2}\,/\,(\mu_\infty U R_1)"), ticks)
    levels = [-5, -3, -1, 1, 3, 5]
    pressure_axis.contour(x, y, exact_pressure, levels=levels, colors=style.INK, linewidths=0.7, linestyles="-")
    pressure_axis.contour(x, y, pressure, levels=levels, colors=RUN_CONTOUR, linewidths=0.7, linestyles=[(0, (3, 3))])

    image = speed_axis.pcolormesh(x, y, data["speed"] / eccentric.WALL_SPEED, cmap=style.FIELD_MAGNITUDE, vmin=0.0,
                                  vmax=1.0, shading="gouraud", rasterized=True)
    bar = figure.colorbar(image, ax=speed_axis, pad=0.02, fraction=0.046)
    bar.set_label(style.math(r"|\mathbf{v}|\,/\,U"), labelpad=2.0)
    stream = data["stream"] / (eccentric.WALL_SPEED * gap)
    through = float(stream[-1].mean())
    stream_levels = np.concatenate([np.linspace(0.0, through, 7)[1:-1], through + np.array([0.004, 0.012, 0.02])])
    speed_axis.contour(x, y, stream, levels=np.sort(stream_levels), colors="white", linewidths=0.6, linestyles="-")

    limit = 5.0
    signed(spin_axis, spin, limit, style.math(style.SPIN), [-4, -2, 0, 2, 4])
    levels = [-3, -2, -1]
    spin_axis.contour(x, y, exact_spin, levels=levels, colors=style.INK, linewidths=0.6, linestyles="-")
    spin_axis.contour(x, y, spin, levels=levels, colors=RUN_CONTOUR, linewidths=0.6, linestyles=[(0, (3, 3))])

    limit = 3.0
    signed(excess_axis, excess, limit, style.math(style.EXCESS_SPIN), [-3, -2, -1, 0, 1, 2, 3])
    # the narrowest gap enlarged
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

    for axis, letter in zip(axes.flat, "abcd"):
        outline(axis, offset)
        axis.set_aspect("equal")
        axis.set_xlim(-5.15, 5.15)
        axis.set_ylim(-5.15, 5.15)
        axis.set_xticks([-4, -2, 0, 2, 4])
        axis.set_yticks([-4, -2, 0, 2, 4])
        style.panel_letter(axis, letter)
    for axis in axes[1]:
        axis.set_xlabel(style.math(r"x\,/\,g"))
    for axis in axes[:, 0]:
        axis.set_ylabel(style.math(r"y\,/\,g"))
    for axis in axes[0]:
        axis.set_xticklabels([])
    figure.subplots_adjust(left=0.07, right=0.92, bottom=0.075, top=0.96, wspace=0.42, hspace=0.12)
    style.save(figure, STEM)
    difference = np.abs(pressure - exact_pressure)
    print(f"  pressure: largest {np.abs(exact_pressure).max():.2f}, run - reference rms "
          f"{np.sqrt((difference ** 2).mean()):.3f}; w: largest {np.abs(exact_spin).max():.2f} Omega, rms "
          f"{np.sqrt(((spin - exact_spin) ** 2).mean()):.3f}")


if __name__ == "__main__":
    main()
