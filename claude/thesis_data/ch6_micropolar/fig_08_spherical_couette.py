"""
Figure 08 - the 3-D example: a micropolar fluid between two concentric spheres, the inner one turning about z
(R2 = 2 R1, Re = 1, kappa / mu = 3, m_l = g / (2 l) = 2, w = 0 on both spheres), 1.9 million particles, against the
radial boundary-value solution of the creeping flow.

  (a) the gap cut open: the magnitude of the micro-rotation on two meridional planes
  (b) v_phi in a meridional plane          (c) |w| there, with the lines of the vector field w (it lies in the plane)
  (d) the radial functions f = v_phi / sin, A = w_r / cos, B = w_theta / sin

Colours: the run's averages over the azimuth and the last fifth of the time (bins of dx in r and 2 degrees in
theta). Black lines in (b), (c): the reference's contours at the colour bar's ticks; yellow dashes: the run's own.
(d): lines = reference, markers = runs (open = the Newtonian control).

Runs: experiment/wall_crossing/micropolar_spherical_couette.py (logs/micropolar_mechanism/spherical/<run>/). What the figure
draws is kept as data/fig_08_spherical_couette.npz.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_08_spherical_couette.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, Normalize

import style
from experiment.validation import micropolar_spherical_couette_reference as reference
from experiment.wall_crossing import micropolar_spherical_couette as spherical

STEM = "fig_08_spherical_couette"
EXPORT = style.HERE / "data" / f"{STEM}.npz"
RUN = "r10_m2"
CONTROL = "r10_newtonian"
RUN_CONTOUR = "#f4d35e"
GAP = spherical.GAP


def export() -> dict:
    """The run's meridional averages and radial functions (from the run logs when they are here)."""
    directory = spherical.OUT_ROOT / RUN
    control_directory = spherical.OUT_ROOT / CONTROL
    if (directory / "summary.json").exists() and (control_directory / "summary.json").exists():
        data = {}
        meridional = np.load(directory / "meridional.npz")
        for key in meridional.files:
            data[key] = meridional[key]
        for label, source in (("run", directory), ("control", control_directory)):
            summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
            for key, values in summary["profile"].items():
                data[f"{label}_{key}"] = np.asarray(values)
            data[f"{label}_torque_deviation"] = summary["torque_deviation"]
            data[f"{label}_particles"] = summary["particles"]
        EXPORT.parent.mkdir(exist_ok=True)
        np.savez_compressed(EXPORT, **data)
    return dict(np.load(EXPORT))


def half_plane(data: dict) -> tuple:
    """Bin centres (r, theta) with the poles and the two walls added, and a function that pads a field the same
    way (its values there from the neighbouring bins, the walls' given values where they are known)."""
    radius = 0.5 * (data["radius_edges"][1:] + data["radius_edges"][:-1])
    polar = 0.5 * (data["polar_edges"][1:] + data["polar_edges"][:-1])
    radius = np.concatenate([[spherical.INNER], radius, [spherical.OUTER]])
    polar = np.concatenate([[0.0], polar, [np.pi]])

    def padded(field: np.ndarray, inner=None, outer=None) -> np.ndarray:
        wide = np.empty((field.shape[0] + 2, field.shape[1] + 2))
        wide[1:-1, 1:-1] = field
        wide[0, 1:-1] = field[0] if inner is None else inner
        wide[-1, 1:-1] = field[-1] if outer is None else outer
        wide[:, 0], wide[:, -1] = wide[:, 1], wide[:, -2]
        return wide
    return radius, polar, padded


def main() -> None:
    style.setup()
    data = export()
    p = spherical.parameters(RUN)
    solved, _ = spherical.exact(p)
    radius, polar, padded = half_plane(data)
    grid_radius, grid_polar = np.meshgrid(radius, polar, indexing="ij")
    x, z = grid_radius * np.sin(grid_polar) / GAP, grid_radius * np.cos(grid_polar) / GAP
    centres = 0.5 * (data["polar_edges"][1:] + data["polar_edges"][:-1])
    wall_velocity = spherical.WALL_SPEED * np.sin(centres)
    velocity = padded(data["azimuthal_velocity"], inner=wall_velocity, outer=0.0) / spherical.WALL_SPEED
    radial_spin = padded(data["radial_spin"], inner=0.0, outer=0.0) / spherical.OMEGA
    polar_spin = padded(data["polar_spin"], inner=0.0, outer=0.0) / spherical.OMEGA
    magnitude = np.hypot(radial_spin, polar_spin)
    exact = reference.fields(solved, np.clip(grid_radius, spherical.INNER, spherical.OUTER), grid_polar)
    exact_velocity = exact["azimuthal_velocity"] / spherical.WALL_SPEED
    exact_magnitude = np.hypot(exact["radial_spin"], exact["polar_spin"]) / spherical.OMEGA

    figure = plt.figure(figsize=(style.WIDE, 0.86 * style.WIDE))
    spin_norm = Normalize(0.0, 0.3)
    spin_map = plt.get_cmap(style.FIELD_MAGNITUDE)

    # (a) the gap cut open: the octant x > 0, y < 0, z > 0 of the outer sphere and of the fluid taken away
    view = figure.add_axes([-0.03, 0.45, 0.53, 0.56], projection="3d", computed_zorder=False)
    light = LightSource(azdeg=315.0, altdeg=40.0)
    quarter = np.linspace(0.0, 0.5 * np.pi, 46)

    def sphere_patch(sphere_radius, azimuth, colatitude, colour, order):
        patch_azimuth, patch_polar = np.meshgrid(azimuth, colatitude, indexing="ij")
        view.plot_surface(sphere_radius * np.sin(patch_polar) * np.cos(patch_azimuth) / GAP,
                          sphere_radius * np.sin(patch_polar) * np.sin(patch_azimuth) / GAP,
                          sphere_radius * np.cos(patch_polar) / GAP, color=colour, lightsource=light, shade=True,
                          rstride=1, cstride=1, linewidth=0.0, antialiased=False, zorder=order, rasterized=True)

    sphere_patch(spherical.OUTER, np.linspace(0.0, 2.0 * np.pi, 181), np.linspace(0.5 * np.pi, np.pi, 46),
                 "#dfe4ea", 1)
    sphere_patch(spherical.OUTER, np.linspace(0.0, 1.5 * np.pi, 136), quarter, "#dfe4ea", 1)
    faces = spin_map(spin_norm(magnitude))
    upper = polar <= 0.5 * np.pi + 1e-9
    upper_x, upper_z, upper_faces = x[:, upper], z[:, upper], faces[:, upper]
    equator = int(np.argmin(np.abs(polar - 0.5 * np.pi)))
    ring_azimuth = np.linspace(-0.5 * np.pi, 0.0, 46)
    ring_radius, ring_angle = np.meshgrid(radius, ring_azimuth, indexing="ij")
    ring_faces = np.repeat(faces[:, equator][:, None, :], ring_azimuth.size, axis=1)
    view.plot_surface(ring_radius * np.cos(ring_angle) / GAP, ring_radius * np.sin(ring_angle) / GAP,
                      np.zeros_like(ring_radius), facecolors=ring_faces, shade=False, rstride=1, cstride=1,
                      linewidth=0.0, antialiased=False, zorder=2, rasterized=True)
    for face_azimuth in (-0.5 * np.pi, 0.0):
        view.plot_surface(upper_x * np.cos(face_azimuth), upper_x * np.sin(face_azimuth), upper_z,
                          facecolors=upper_faces, shade=False, rstride=1, cstride=1, linewidth=0.0,
                          antialiased=False, zorder=2, rasterized=True)
    sphere_patch(spherical.INNER, ring_azimuth, quarter, "#9aa5b1", 3)
    for edge_radius in (spherical.INNER, spherical.OUTER):
        for face_azimuth in (-0.5 * np.pi, 0.0):
            view.plot(edge_radius * np.sin(quarter) * np.cos(face_azimuth) / GAP,
                      edge_radius * np.sin(quarter) * np.sin(face_azimuth) / GAP,
                      edge_radius * np.cos(quarter) / GAP, color=style.INK, linewidth=0.5, zorder=4)
        view.plot(edge_radius * np.cos(ring_azimuth) / GAP, edge_radius * np.sin(ring_azimuth) / GAP,
                  np.zeros_like(ring_azimuth), color=style.INK, linewidth=0.5, zorder=4)
    for face_azimuth in (-0.5 * np.pi, 0.0):
        view.plot([spherical.INNER * np.cos(face_azimuth) / GAP, spherical.OUTER * np.cos(face_azimuth) / GAP],
                  [spherical.INNER * np.sin(face_azimuth) / GAP, spherical.OUTER * np.sin(face_azimuth) / GAP],
                  [0.0, 0.0], color=style.INK, linewidth=0.5, zorder=4)
    view.plot([0.0, 0.0], [0.0, 0.0], [spherical.INNER / GAP, spherical.OUTER / GAP], color=style.INK,
              linewidth=0.5, zorder=4)
    view.plot([0.0, 0.0], [0.0, 0.0], [spherical.OUTER / GAP, 1.16 * spherical.OUTER / GAP], color=style.INK,
              linewidth=0.7, zorder=5)
    view.text(0.0, 0.0, 1.2 * spherical.OUTER / GAP, style.math(r"\Omega"), ha="center", va="bottom", zorder=5)
    view.view_init(elev=24.0, azim=-38.0)
    view.set_box_aspect((1.0, 1.0, 1.0), zoom=1.2)
    view.set_xlim(-2.0, 2.0)
    view.set_ylim(-2.0, 2.0)
    view.set_zlim(-2.0, 2.0)
    view.set_axis_off()
    figure.text(0.03, 0.955, "(a)", ha="left", va="bottom")

    def section(position, values, exact_values, norm, colour_map, label, ticks, levels):
        axis = figure.add_axes(position)
        image = axis.pcolormesh(x, z, values, cmap=colour_map, norm=norm, shading="gouraud", rasterized=True)
        axis.contour(x, z, exact_values, levels=levels, colors=style.INK, linewidths=0.7, linestyles="-")
        axis.contour(x, z, values, levels=levels, colors=RUN_CONTOUR, linewidths=0.7, linestyles=[(0, (3, 3))])
        angle = np.linspace(0.0, np.pi, 181)
        for edge_radius in (spherical.INNER, spherical.OUTER):
            axis.plot(edge_radius * np.sin(angle) / GAP, edge_radius * np.cos(angle) / GAP, color=style.INK,
                      linewidth=0.6)
        axis.plot([0.0, 0.0], [-2.0, -1.0], color=style.INK, linewidth=0.6)
        axis.plot([0.0, 0.0], [1.0, 2.0], color=style.INK, linewidth=0.6)
        axis.set_aspect("equal")
        axis.set_xlim(0.0, 2.05)
        axis.set_ylim(-2.05, 2.05)
        axis.set_xticks([0, 1, 2])
        axis.set_yticks([-2, -1, 0, 1, 2])
        axis.set_xlabel(style.math(r"r \sin\theta\,/\,g"))
        place = axis.get_position()
        bar_axis = figure.add_axes([place.x1 + 0.008, place.y0, 0.012, place.height])
        bar = figure.colorbar(image, cax=bar_axis, ticks=ticks)
        bar.set_label(label, labelpad=2.0)
        return axis

    velocity_axis = section([0.49, 0.56, 0.16, 0.39], velocity, exact_velocity, Normalize(0.0, 1.0),
                            style.FIELD_MAGNITUDE, style.math(r"v_\varphi\,/\,(\Omega R_1)"),
                            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.1, 0.3, 0.5, 0.7, 0.9])
    velocity_axis.set_ylabel(style.math(r"r \cos\theta\,/\,g"))
    style.panel_letter(velocity_axis, "b")
    spin_axis = section([0.74, 0.56, 0.16, 0.39], magnitude, exact_magnitude, spin_norm, style.FIELD_MAGNITUDE,
                        style.math(r"|\mathbf{w}|\,/\,\Omega"), [0.0, 0.1, 0.2, 0.3], [0.1, 0.2])
    spin_axis.set_yticklabels([])
    style.panel_letter(spin_axis, "c")
    # the lines of w: its components along x (the axis distance) and z on a regular grid of the half plane
    count = 80
    line_x = np.linspace(0.0, 2.0, count)
    line_z = np.linspace(-2.0, 2.0, 2 * count)
    mesh_x, mesh_z = np.meshgrid(line_x, line_z)
    mesh_radius = np.hypot(mesh_x, mesh_z) * GAP
    mesh_polar = np.arctan2(mesh_x, mesh_z)
    inside = (mesh_radius > spherical.INNER) & (mesh_radius < spherical.OUTER)
    from scipy.interpolate import RegularGridInterpolator
    points = np.column_stack([np.clip(mesh_radius.ravel(), radius[0], radius[-1]), mesh_polar.ravel()])
    radial_values = RegularGridInterpolator((radius, polar), radial_spin)(points).reshape(mesh_x.shape)
    polar_values = RegularGridInterpolator((radius, polar), polar_spin)(points).reshape(mesh_x.shape)
    along_x = np.where(inside, radial_values * np.sin(mesh_polar) + polar_values * np.cos(mesh_polar), np.nan)
    along_z = np.where(inside, radial_values * np.cos(mesh_polar) - polar_values * np.sin(mesh_polar), np.nan)
    spin_axis.streamplot(line_x, line_z, along_x, along_z, color="white", linewidth=0.45, density=(0.45, 0.9),
                         arrowsize=0.5, broken_streamlines=False)

    # (d) the radial functions
    profile_axis = figure.add_axes([0.085, 0.085, 0.895, 0.34])
    dense = np.linspace(spherical.INNER, spherical.OUTER, 401)
    position = (dense - spherical.INNER) / GAP
    exact_profiles = reference.profiles(solved, dense)
    newtonian = reference.newtonian_profile(dense, spherical.INNER, spherical.OUTER, spherical.OMEGA)
    profile_axis.plot(position, newtonian / spherical.WALL_SPEED, **{**style.EXACT, **style.FIRST_ORDER})
    profile_axis.plot(position, exact_profiles["velocity"] / spherical.WALL_SPEED, **style.EXACT)
    profile_axis.plot(position, exact_profiles["radial_spin"] / spherical.OMEGA, **style.EXACT)
    profile_axis.plot(position, exact_profiles["polar_spin"] / spherical.OMEGA, **style.EXACT)
    run_position = (data["run_radius"] - spherical.INNER) / GAP
    control_position = (data["control_radius"] - spherical.INNER) / GAP
    profile_axis.plot(control_position[1::2], data["control_velocity"][1::2] / spherical.WALL_SPEED,
                      label=style.math(r"f\,/\,(\Omega R_1)") + ", Newtonian",
                      **{**style.run_markers(0, filled=False), "color": style.INK, "markeredgecolor": style.INK,
                         "markersize": 3.6})
    for index, (key, scale, label) in enumerate((("velocity", spherical.WALL_SPEED, r"f\,/\,(\Omega R_1)"),
                                                 ("radial_spin", spherical.OMEGA, r"A\,/\,\Omega"),
                                                 ("polar_spin", spherical.OMEGA, r"B\,/\,\Omega"))):
        profile_axis.plot(run_position[::2], data[f"run_{key}"][::2] / scale, label=style.math(label),
                          **{**style.run_markers(index), "markersize": 3.6, "markeredgecolor": "white",
                             "markeredgewidth": 0.3})
    profile_axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    profile_axis.set_xlim(0.0, 1.0)
    profile_axis.set_xlabel(style.math(style.RADIUS_IN_GAP))
    profile_axis.set_ylabel(style.math(r"f\,/\,(\Omega R_1),\ A\,/\,\Omega,\ B\,/\,\Omega"))
    profile_axis.legend(loc="upper right", ncol=2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.6,
                        title="lines: radial problem (dotted: Newtonian); symbols: the runs",
                        title_fontsize=style.FONT_SIZE - 1.0)
    style.panel_letter(profile_axis, "d")
    style.save(figure, STEM)
    print(f"  {RUN}: torque {100 * float(data['run_torque_deviation']):+.2f} % of the reference, control "
          f"{100 * float(data['control_torque_deviation']):+.2f} %; {int(data['run_particles'])} particles")


if __name__ == "__main__":
    main()
