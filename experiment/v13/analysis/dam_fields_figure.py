"""
dam_fields_figure.py - field figures of a two-card dam break for the reviewers' points on field output (reviewer 1,
point 4: pressure and density next to the velocity, with zooms at the seam; reviewer 2, point 5: a free-surface flow
with heavy migration across the seam).

Input: the state series of a run of _run_v13_chain_bench.py --dump-state-series DIR (DIR/step_<n>.npz: position,
velocity, density, pressure, material group and owning slab of every alive particle at a defrag boundary).

    python experiment/v13/analysis/dam_fields_figure.py --series logs/v13/dam_fields_dx222/series \
        --case cases/dambreak3d_dx222_adami/case.yaml --steps 2500 5000 8000 11500 --out claude/figures/r14_dam

Output:
    <out>_overview.{png,pdf}   rows = the chosen steps, columns = speed, pressure, density deviation in the vertical
                               mid-plane of the tank (Shepard interpolation of the fluid particles, Wendland C4,
                               support = the kernel radius), walls in grey, the cut between the two cards as a line,
                               the zoom windows outlined
    <out>_seam_surface.{png,pdf}, <out>_seam_bottom.{png,pdf}
                               the same fields in a window around the cut, at the free surface and at the bottom wall:
                               the mid-plane's cut through the particles, one cell per particle with the particle's own
                               value (every pixel takes the particle nearest to it in three dimensions; nothing is
                               averaged; white = no particle within 1.25 spacings), every panel with its own colour scale
    <out>_check.json           per step: time, cut, particles per card, field ranges, and the seam test below

Seam test (per field): the mean of the field over the fluid particles of each voxel column (the slice |y - y_mid| <
kernel radius), its second difference in x at the cut, and the same second difference at the 2 x 10 column boundaries
around it; reported is the cut's value divided by the robust spread (1.4826 x median absolute deviation) of the
others. A value of order one means the cut cannot be told from any other column boundary.

Dimensionless forms: speed / sqrt(g H), pressure / (rho0 g H), t* = time x sqrt(g / H), H = the initial column
height. The obstacle is a hollow shell of wall particles; its inside is shaded lighter than the walls.
Read only; nothing here is used by the solver.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import matplotlib.ticker                                 # noqa: E402
import numpy as np                                       # noqa: E402
import yaml                                              # noqa: E402
from matplotlib.cm import ScalarMappable                 # noqa: E402
from matplotlib.colors import Normalize, to_rgba         # noqa: E402
from matplotlib.patches import Rectangle                 # noqa: E402
from scipy.spatial import cKDTree                        # noqa: E402

INK, MUTED, WALL_GREY, OBSTACLE_GREY = "#0b0b0b", "#52514e", "#8c8b86", "#cfcec8"
FLUID_GROUP = 0
REST_DENSITY = 1000.0
GRAVITY = 9.81
NODE_CHUNK = 20000
PIXELS_PER_SPACING = 16                                  # resolution of the zooms' plane cut
EMPTY_RADIUS = 1.25                                      # spacings; a cubic lattice has at most 0.87 to its nearest particle
FIELDS = (                                               # key, colour map, label, symmetric about zero
    ("speed", "viridis", r"$|\mathbf{v}|/\sqrt{gH}$", False),
    ("pressure", "cividis", r"$p/(\rho_0 g H)$", False),
    ("density", "RdBu_r", r"$(\rho-\rho_0)/\rho_0$ (%)", True),
)


def wendland_c4(q: np.ndarray) -> np.ndarray:
    """Wendland C4 in three dimensions without its normalisation: (1 - q)^6 (1 + 6 q + 35 q^2 / 3), 0 beyond 1."""
    return np.where(q < 1.0, (1.0 - q) ** 6 * (1.0 + 6.0 * q + 35.0 / 3.0 * q * q), 0.0)


def load_case(case_path: pathlib.Path) -> dict:
    case = yaml.safe_load(case_path.read_text(encoding="utf-8"))
    physics = case["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    support = float(physics["h"])
    fluid = np.load(case_path.parent / "fluid.npy", mmap_mode="r")
    wall = np.load(case_path.parent / "wall.npy", mmap_mode="r")
    fluid_xyz = np.asarray(fluid[:, 0:3], dtype=np.float64)
    wall_xyz = np.asarray(wall[:, 0:3], dtype=np.float64)
    # the tank's interior faces: half a spacing inside the innermost wall layer of the outer box
    lower = wall_xyz.min(axis=0) + 3.5 * spacing
    upper = wall_xyz.max(axis=0) - 3.5 * spacing
    return {"spacing": spacing, "support": support,
            "time_step": float(physics["cfl"]) * support / float(physics["speed_of_sound"]),
            "column_height": float(fluid_xyz[:, 2].max() - fluid_xyz[:, 2].min() + spacing),
            "interior_lower": lower, "interior_upper": upper}


def load_frame(path: pathlib.Path) -> dict:
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def cut_position(frame: dict) -> float:
    """x of the plane between the two cards' own columns."""
    x = frame["position"][:, 0]
    return 0.5 * (float(x[frame["slab"] == 0].max()) + float(x[frame["slab"] == 1].min()))


def particle_values(frame: dict, selection: np.ndarray, case: dict) -> dict:
    scale_speed = np.sqrt(GRAVITY * case["column_height"])
    scale_pressure = REST_DENSITY * GRAVITY * case["column_height"]
    velocity = frame["velocity"][selection].astype(np.float64)
    return {"speed": np.sqrt((velocity ** 2).sum(axis=1)) / scale_speed,
            "pressure": frame["pressure"][selection].astype(np.float64) / scale_pressure,
            "density": 100.0 * (frame["density"][selection].astype(np.float64) / REST_DENSITY - 1.0)}


def midplane_fields(frame: dict, case: dict) -> dict:
    """Speed, pressure and density deviation on the nodes (i + 1/2) dx of the plane y = mid; NaN outside the fluid."""
    spacing, support = case["spacing"], case["support"]
    lower, upper = case["interior_lower"], case["interior_upper"]
    y_plane = 0.5 * (lower[1] + upper[1])
    position = frame["position"].astype(np.float64)
    near = np.abs(position[:, 1] - y_plane) < support
    is_fluid = frame["material"] == FLUID_GROUP
    fluid = is_fluid & near
    values = particle_values(frame, fluid, case)
    volume = REST_DENSITY * spacing ** 3 / frame["density"][fluid].astype(np.float64)
    x_nodes = np.arange(lower[0] - 4.0 * spacing + 0.5 * spacing, upper[0] + 4.0 * spacing, spacing)
    z_nodes = np.arange(lower[2] - 4.0 * spacing + 0.5 * spacing, upper[2], spacing)
    grid_x, grid_z = np.meshgrid(x_nodes, z_nodes)
    nodes = np.column_stack([grid_x.ravel(), np.full(grid_x.size, y_plane), grid_z.ravel()])
    normalisation = 495.0 / (32.0 * np.pi * support ** 3)
    fluid_tree = cKDTree(position[fluid])
    wall_tree = cKDTree(position[~is_fluid & near])
    kernel_sum = np.zeros(nodes.shape[0])
    wall_sum = np.zeros(nodes.shape[0])
    sums = {name: np.zeros(nodes.shape[0]) for name in values}
    for start in range(0, nodes.shape[0], NODE_CHUNK):
        block = nodes[start:start + NODE_CHUNK]
        block_tree = cKDTree(block)
        pairs = block_tree.sparse_distance_matrix(fluid_tree, support, output_type="coo_matrix")
        weight = normalisation * wendland_c4(pairs.data / support) * volume[pairs.col]
        kernel_sum[start:start + block.shape[0]] = np.bincount(pairs.row, weights=weight, minlength=block.shape[0])
        for name, value in values.items():
            sums[name][start:start + block.shape[0]] = np.bincount(pairs.row, weights=weight * value[pairs.col],
                                                                   minlength=block.shape[0])
        pairs = block_tree.sparse_distance_matrix(wall_tree, support, output_type="coo_matrix")
        weight = normalisation * wendland_c4(pairs.data / support) * spacing ** 3
        wall_sum[start:start + block.shape[0]] = np.bincount(pairs.row, weights=weight, minlength=block.shape[0])
    # a node is in the fluid when the particles around it (walls included, so that the kernel is not cut at a wall)
    # fill more than half of the kernel and the fluid's own share is not negligible
    inside = (kernel_sum + wall_sum > 0.5) & (kernel_sum > 0.15)
    result = {name: np.where(inside, total / np.where(inside, kernel_sum, 1.0), np.nan).reshape(grid_x.shape)
              for name, total in sums.items()}
    # the walls of the slice at their true thickness: nodes within 0.6 dx of a wall particle of the slice
    wall = ~is_fluid & (np.abs(position[:, 1] - y_plane) < 0.75 * spacing)
    wall_xz = position[wall][:, [0, 2]]
    distance, _ = cKDTree(wall_xz).query(nodes[:, [0, 2]], distance_upper_bound=0.6 * spacing)
    result["wall"] = np.isfinite(distance).reshape(grid_x.shape)
    # the obstacle is a hollow shell of wall particles: its inside (the box of the wall particles that stand inside
    # the tank) is marked so that the figure can shade it
    standing = ((wall_xz[:, 0] > lower[0] + 2.0 * spacing) & (wall_xz[:, 0] < upper[0] - 2.0 * spacing)
                & (wall_xz[:, 1] > lower[2] + 0.25 * spacing))
    result["obstacle"] = np.zeros(grid_x.shape, dtype=bool)
    if standing.any():
        box_low, box_high = wall_xz[standing].min(axis=0), wall_xz[standing].max(axis=0)
        result["obstacle"] = ((grid_x > box_low[0]) & (grid_x < box_high[0]) & (grid_z < box_high[1])
                              & ~result["wall"])
    for name in values:
        result[name][result["wall"] | result["obstacle"]] = np.nan
    result["x_nodes"], result["z_nodes"], result["y_plane"] = x_nodes, z_nodes, y_plane
    return result


def free_surface_height(fields: dict, x: float, spacing: float) -> float:
    """z of the highest fluid node of the mid-plane in the column of nodes nearest to x (0 when it is dry)."""
    column = int(np.argmin(np.abs(fields["x_nodes"] - x)))
    wet = np.flatnonzero(np.isfinite(fields["speed"][:, column]))
    return float(fields["z_nodes"][wet[-1]] + 0.5 * spacing) if wet.size else 0.0


def seam_test(frame: dict, case: dict, cut: float, y_plane: float) -> dict:
    """Second difference of the column means at the cut against the same at the neighbouring column boundaries."""
    support = case["support"]
    position = frame["position"].astype(np.float64)
    fluid = (frame["material"] == FLUID_GROUP) & (np.abs(position[:, 1] - y_plane) < support)
    column = np.floor((position[fluid, 0] - cut) / support).astype(np.int64)     # 0 = first column right of the cut
    values = particle_values(frame, fluid, case)
    reach = 11
    result = {}
    for name, value in values.items():
        keep = (column >= -reach - 1) & (column <= reach)
        count = np.bincount(column[keep] + reach + 1, minlength=2 * reach + 2)
        total = np.bincount(column[keep] + reach + 1, weights=value[keep], minlength=2 * reach + 2)
        if (count < 50).any():
            result[name] = None                                                 # a dry column in the window
            continue
        mean = total / count                                                   # index i = column i - reach - 1
        jump = np.diff(mean)                                                    # jump[i]: boundary between i, i + 1
        second = jump[1:-1] - 0.5 * (jump[:-2] + jump[2:])                      # at boundaries 1 .. len - 2
        at_cut = second[reach - 1]                                              # boundary between columns -1 and 0
        others = np.delete(second, reach - 1)
        spread = 1.4826 * np.median(np.abs(others - np.median(others)))
        result[name] = {"second_difference_at_cut": float(at_cut), "spread_of_others": float(spread),
                        "ratio": float(abs(at_cut - np.median(others)) / spread) if spread > 0 else None,
                        "jump_at_cut": float(jump[reach]), "particles_per_column_minimum": int(count.min())}
    return result


def colour_limits(name: str, arrays: list, symmetric: bool) -> tuple:
    """One scale for all panels of a field: the 0.5 - 99.5 % range of the finite values (symmetric: about zero)."""
    finite = np.concatenate([array[np.isfinite(array)].ravel() for array in arrays])
    low, high = np.percentile(finite, (0.5, 99.5))
    if symmetric:
        top = max(abs(low), abs(high))
        return -top, top
    return (0.0 if name == "speed" else min(low, 0.0)), high


def draw_cut(axis, cut: float, bottom: float, top: float) -> None:
    axis.plot((cut, cut), (bottom, top), color="white", linewidth=1.6, solid_capstyle="butt", zorder=6)
    axis.plot((cut, cut), (bottom, top), color=INK, linewidth=0.8, linestyle=(0, (4, 2)), zorder=7)


def style_axis(axis) -> None:
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor(MUTED)


def overview(frames: list, case: dict, prefix: str, windows: dict) -> None:
    lower, upper = case["interior_lower"], case["interior_upper"]
    spacing = case["spacing"]
    rows = len(frames)
    highest = max(float(entry["fields"]["z_nodes"][np.isfinite(entry["fields"]["speed"]).any(axis=1)].max())
                  for entry in frames)
    top_of_view = min(upper[2], max(highest + 0.05, 0.3))
    aspect = (upper[0] - lower[0] + 8 * spacing) / (top_of_view - lower[2] + 4 * spacing)
    panel_width, gap_x, gap_y, left, top_margin = 2.28, 0.06, 0.10, 0.42, 0.62
    panel_height = panel_width / aspect
    figure_width, figure_height = 7.4, top_margin + rows * (panel_height + gap_y) + 0.36
    figure = plt.figure(figsize=(figure_width, figure_height))
    for column_index, (name, colour_map_name, label, symmetric) in enumerate(FIELDS):
        low, high = colour_limits(name, [entry["fields"][name] for entry in frames], symmetric)
        normalisation = Normalize(low, high)
        colour_map = plt.get_cmap(colour_map_name).copy()
        colour_map.set_bad("white")
        x0 = left + column_index * (panel_width + gap_x)
        for row_index, entry in enumerate(frames):
            y0 = figure_height - top_margin - (row_index + 1) * panel_height - row_index * gap_y
            axis = figure.add_axes((x0 / figure_width, y0 / figure_height, panel_width / figure_width,
                                    panel_height / figure_height))
            fields = entry["fields"]
            extent = (fields["x_nodes"][0] - 0.5 * spacing, fields["x_nodes"][-1] + 0.5 * spacing,
                      fields["z_nodes"][0] - 0.5 * spacing, fields["z_nodes"][-1] + 0.5 * spacing)
            axis.imshow(fields[name], origin="lower", extent=extent, cmap=colour_map, norm=normalisation,
                        interpolation="nearest", aspect="equal")
            solid = np.zeros(fields["wall"].shape + (4,))
            solid[fields["obstacle"]] = to_rgba(OBSTACLE_GREY)
            solid[fields["wall"]] = to_rgba(WALL_GREY)
            axis.imshow(solid, origin="lower", extent=extent, interpolation="nearest", aspect="equal", zorder=3)
            draw_cut(axis, entry["cut"], lower[2], top_of_view)
            for window_name in ("surface", "bottom"):
                x_low, x_high, z_low, z_high = windows[window_name][row_index]
                axis.add_patch(Rectangle((x_low, max(z_low, extent[2])), x_high - x_low,
                                         min(z_high, top_of_view) - max(z_low, extent[2]), fill=False,
                                         edgecolor=INK, linewidth=0.45, zorder=8))
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(extent[2], top_of_view)
            axis.set_xticks(np.arange(0.0, upper[0] + 1e-9, 0.4))
            axis.set_yticks(np.arange(0.0, top_of_view, 0.2))
            axis.tick_params(length=2, width=0.5, labelsize=6.5, colors=MUTED,
                             labelbottom=row_index == rows - 1, labelleft=column_index == 0)
            style_axis(axis)
            if row_index == rows - 1:
                axis.set_xlabel("$x$ (m)", fontsize=7, color=INK, labelpad=1)
            if column_index == 0:
                axis.set_ylabel("$z$ (m)", fontsize=7, color=INK, labelpad=1)
                axis.text(0.988, 0.93, f"$t$ = {entry['time']:.3f} s\n$t^*$ = {entry['time_scaled']:.2f}",
                          transform=axis.transAxes, ha="right", va="top", fontsize=6.6, color=INK, linespacing=1.25)
            if row_index == 0 and column_index == 1:
                axis.text(0.988, 0.93, "dashed line: the cut,\ncard 0 left of it,\ncard 1 right of it",
                          transform=axis.transAxes, ha="right", va="top", fontsize=6.2, color=INK, linespacing=1.2)
        bar = figure.add_axes(((x0 + 0.25) / figure_width, (figure_height - 0.36) / figure_height,
                               (panel_width - 0.5) / figure_width, 0.075 / figure_height))
        colour_bar = figure.colorbar(ScalarMappable(norm=normalisation, cmap=colour_map), cax=bar,
                                     orientation="horizontal", extend="max" if name == "speed" else "both")
        colour_bar.outline.set_linewidth(0.4)
        bar.tick_params(length=2, width=0.5, labelsize=6.5, colors=MUTED, pad=1.5)
        bar.set_title(label, fontsize=7.6, color=INK, pad=3)
    for extension in ("png", "pdf"):
        figure.savefig(f"{prefix}_overview.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


def plane_cut(frame: dict, case: dict, y_plane: float, window: tuple) -> np.ndarray:
    """The cut of the particle set by the plane y = y_plane inside the window: every pixel belongs to the particle
    that is nearest to it in three dimensions (the plane's cut through the particles' Voronoi cells). Returned is
    the particle index per pixel, -1 where no particle lies within EMPTY_RADIUS spacings.

    A three-dimensional particle set cannot be shown by the particles of a thin slice: with a slice one spacing
    thick, a particle that sits just outside the slice leaves a gap in the picture although the fluid is full there
    (measured on the 4.44 mm run: gaps up to 1.6 dx in the slice, where the nearest particle in three dimensions is
    0.6 - 0.7 dx away, half a spacing off the plane)."""
    spacing = case["spacing"]
    x_low, x_high, z_low, z_high = window
    position = frame["position"]
    margin = (EMPTY_RADIUS + 1.0) * spacing
    candidates = np.flatnonzero((np.abs(position[:, 1] - y_plane) < margin)
                                & (position[:, 0] > x_low - margin) & (position[:, 0] < x_high + margin)
                                & (position[:, 2] > z_low - margin) & (position[:, 2] < z_high + margin))
    step = spacing / PIXELS_PER_SPACING
    grid_x, grid_z = np.meshgrid(np.arange(x_low + 0.5 * step, x_high, step), np.arange(z_low + 0.5 * step, z_high, step))
    nodes = np.column_stack([grid_x.ravel(), np.full(grid_x.size, y_plane), grid_z.ravel()])
    distance, index = cKDTree(position[candidates].astype(np.float64)).query(
        nodes, distance_upper_bound=EMPTY_RADIUS * spacing)
    owner = np.full(nodes.shape[0], -1, dtype=np.int64)
    found = np.isfinite(distance)
    owner[found] = candidates[index[found]]
    return owner.reshape(grid_x.shape)


def seam_zooms(frames: list, case: dict, prefix: str, window_name: str, windows: list) -> dict:
    """The plane's cut through the particles in the window around the cut between the cards (see plane_cut): one
    cell per particle with the particle's own value, nothing averaged, cell borders drawn, walls grey, white where
    no particle lies within EMPTY_RADIUS spacings; own colour scale per panel. Axes in kernel radii h: x from the
    cut, z from the window's reference height (the free surface at the cut, or the tank's floor)."""
    spacing, support = case["spacing"], case["support"]
    rows, columns = len(FIELDS), len(frames)
    figure_width, left, gap_x, gap_y, top_margin, bottom_margin = 7.4, 0.62, 0.50, 0.26, 0.42, 0.36
    panel = (figure_width - left - columns * gap_x + 0.12) / columns
    recorded = {}
    figure_height = top_margin + rows * panel + (rows - 1) * gap_y + bottom_margin
    figure = plt.figure(figsize=(figure_width, figure_height))
    for column_index, (entry, (x_low, x_high, z_low, z_high)) in enumerate(zip(frames, windows)):
        frame = entry["frame"]
        reference = entry["surface"] if window_name == "surface" else case["interior_lower"][2]
        owner = plane_cut(frame, case, entry["fields"]["y_plane"], (x_low, x_high, z_low, z_high))
        owned = owner >= 0
        fluid_pixel = owned & (frame["material"][np.maximum(owner, 0)] == FLUID_GROUP)
        wall_pixel = owned & ~fluid_pixel
        shown = np.unique(owner[fluid_pixel])                       # the fluid particles the plane cuts, each once
        pixel_to_shown = np.searchsorted(shown, owner[fluid_pixel])
        values = particle_values(frame, shown, case)
        border = np.zeros(owner.shape, dtype=bool)                  # pixels at which the owning particle changes
        border[1:, :] |= owner[1:, :] != owner[:-1, :]
        border[:, 1:] |= owner[:, 1:] != owner[:, :-1]
        border &= owned
        limits_x = ((x_low - entry["cut"]) / support, (x_high - entry["cut"]) / support)
        limits_z = ((z_low - reference) / support, (z_high - reference) / support)
        for row_index, (name, colour_map_name, label, symmetric) in enumerate(FIELDS):
            x0 = left + column_index * (panel + gap_x)
            y0 = figure_height - top_margin - (row_index + 1) * panel - row_index * gap_y
            axis = figure.add_axes((x0 / figure_width, y0 / figure_height, panel / figure_width, panel / figure_height))
            value = values[name]
            raw_low, raw_high = float(value.min()), float(value.max())
            low, high = (float(bound) for bound in np.percentile(value, (1.0, 99.0)))
            if symmetric:
                high = max(abs(low), abs(high), 1e-9)
                low = -high
            elif high - low < 1e-9:
                high = low + 1e-9
            clipped = 100.0 * float(((value < low) | (value > high)).mean())
            normalisation = Normalize(low, high)
            colour_map = plt.get_cmap(colour_map_name)
            picture = np.ones(owner.shape + (4,))                    # white where no particle is near
            picture[fluid_pixel] = colour_map(normalisation(value[pixel_to_shown]))
            picture[wall_pixel] = to_rgba(WALL_GREY)
            picture[border, :3] = 0.6 * picture[border, :3] + 0.4   # cell borders: 40 % towards white
            axis.imshow(picture, origin="lower", extent=(*limits_x, *limits_z), interpolation="antialiased",
                        aspect="equal", zorder=2)
            draw_cut(axis, 0.0, limits_z[0], limits_z[1])
            axis.set_xlim(*limits_x)
            axis.set_ylim(*limits_z)
            axis.set_aspect("equal")
            axis.set_xticks([-4, -2, 0, 2, 4])
            axis.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
            axis.tick_params(length=2, width=0.5, labelsize=6.3, colors=MUTED, labelbottom=row_index == rows - 1,
                             labelleft=column_index == 0)
            style_axis(axis)
            if row_index == rows - 1:
                axis.set_xlabel(r"$(x-x_\mathrm{cut})/h$", fontsize=6.8, color=INK, labelpad=1)
            if column_index == 0:
                axis.set_ylabel(r"$(z-z_\mathrm{s})/h$" if window_name == "surface" else "$z/h$", fontsize=6.8,
                                color=INK, labelpad=1)
                figure.text(0.085 / figure_width, (y0 + 0.5 * panel) / figure_height, label, rotation=90, ha="center",
                            va="center", fontsize=7.6, color=INK)
            if row_index == 0:
                axis.text(0.5, 1.13, f"$t$ = {entry['time']:.3f} s ($t^*$ = {entry['time_scaled']:.2f})",
                          transform=axis.transAxes, ha="center", va="bottom", fontsize=7.0, color=INK)
                if column_index == 0 and window_name == "surface":
                    axis.text(-0.35, limits_z[1] - 0.25, "card 0", ha="right", va="top", fontsize=6.4, color=INK)
                    axis.text(0.35, limits_z[1] - 0.25, "card 1", ha="left", va="top", fontsize=6.4, color=INK)
            axis.text(0.5, 1.025, f"{raw_low:.3g} to {raw_high:.3g}, {clipped:.0f} % off scale",
                      transform=axis.transAxes, ha="center", va="bottom", fontsize=5.6, color=MUTED)
            bar = figure.add_axes(((x0 + panel + 0.035) / figure_width, y0 / figure_height, 0.05 / figure_width,
                                   panel / figure_height))
            colour_bar = figure.colorbar(ScalarMappable(norm=normalisation, cmap=colour_map), cax=bar)
            colour_bar.outline.set_linewidth(0.4)
            bar.tick_params(length=1.5, width=0.4, labelsize=5.6, colors=MUTED, pad=1)
            bar.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            recorded.setdefault(str(entry["step"]), {})[name] = {
                "window_m": [float(x_low), float(x_high), float(z_low), float(z_high)],
                "fluid_particles_cut_by_the_plane": int(shown.size),
                "wall_particles_cut_by_the_plane": int(np.unique(owner[wall_pixel]).size),
                "fluid_particles_per_spacing_squared": float(shown.size * spacing ** 2
                                                             / (fluid_pixel.sum() * (spacing / PIXELS_PER_SPACING) ** 2)),
                "white_means_no_particle_within_spacings": EMPTY_RADIUS,
                "raw_minimum": raw_low, "raw_maximum": raw_high, "scale": [low, high],
                "percent_outside_scale": clipped}
    for extension in ("png", "pdf"):
        figure.savefig(f"{prefix}_seam_{window_name}.{extension}", dpi=300, facecolor="white")
    plt.close(figure)
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--series", required=True, help="directory of step_<n>.npz")
    parser.add_argument("--case", required=True, help="the run's case.yaml")
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True, help="output prefix")
    parser.add_argument("--window-columns", type=int, default=5, help="half width of the zoom in voxel columns")
    arguments = parser.parse_args()
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.5})
    case = load_case(pathlib.Path(arguments.case))
    pathlib.Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    half_width = arguments.window_columns * case["support"]
    frames, windows, check = [], {"surface": [], "bottom": []}, {"case": str(arguments.case), "steps": {}}
    for step in arguments.steps:
        frame = load_frame(pathlib.Path(arguments.series) / f"step_{step:06d}.npz")
        fields = midplane_fields(frame, case)
        cut = cut_position(frame)
        time = step * case["time_step"]
        surface = free_surface_height(fields, cut, case["spacing"])
        # square windows of 2 x half_width: the free surface at 70 % of the height, and from below the bottom wall up
        surface_low = surface - 1.4 * half_width
        windows["surface"].append((cut - half_width, cut + half_width, surface_low, surface_low + 2.0 * half_width))
        bottom_low = case["interior_lower"][2] - 4.0 * case["spacing"]
        windows["bottom"].append((cut - half_width, cut + half_width, bottom_low, bottom_low + 2.0 * half_width))
        frames.append({"step": step, "time": time, "time_scaled": time * np.sqrt(GRAVITY / case["column_height"]),
                       "frame": frame, "fields": fields, "cut": cut, "surface": surface})
        fluid = frame["material"] == FLUID_GROUP
        check["steps"][str(step)] = {
            "time_s": time, "cut_x_m": cut, "cut_column": round((cut - case["interior_lower"][0]) / case["support"], 3),
            "free_surface_at_cut_m": surface,
            "particles_per_card": [int((frame["slab"] == index).sum()) for index in (0, 1)],
            "fluid_per_card": [int(((frame["slab"] == index) & fluid).sum()) for index in (0, 1)],
            "fluid_range": {name: [float(np.nanmin(value)), float(np.nanmax(value))]
                            for name, value in particle_values(frame, fluid, case).items()},
            "seam_test": seam_test(frame, case, cut, fields["y_plane"])}
        print(f"[dam] step {step}: t = {time:.4f} s, cut at x = {cut:.4f} m, surface there {surface:.3f} m, "
              f"fluid per card {check['steps'][str(step)]['fluid_per_card']}", flush=True)
    overview(frames, case, arguments.out, windows)
    check["zooms"] = {name: seam_zooms(frames, case, arguments.out, name, windows[name]) for name in ("surface", "bottom")}
    check["scales"] = {"column_height_m": case["column_height"],
                       "speed_m_per_s": float(np.sqrt(GRAVITY * case["column_height"])),
                       "pressure_Pa": REST_DENSITY * GRAVITY * case["column_height"],
                       "time_step_s": case["time_step"], "spacing_m": case["spacing"], "support_m": case["support"]}
    pathlib.Path(f"{arguments.out}_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    for step, record in check["steps"].items():
        ratios = {name: (None if value is None or value["ratio"] is None else round(value["ratio"], 2))
                  for name, value in record["seam_test"].items()}
        print(f"[dam] step {step}: seam test ratios {ratios}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
