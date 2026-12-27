"""
dam_quicklook.py - quick-look renders of a box_run dam break: speed, pressure and vorticity in the vertical mid-plane
of the tank at the saved frames (box_run --frame-time), with the position of the two slabs' cut at each time.

    .venv/Scripts/python.exe -m experiment.wall_crossing.dam_quicklook --run dam_dx444_box_crossing_k2_npf_frames \
        --case cases/dambreak3d_dx444_box_crossing/case.yaml --log logs/v14/step0/<run>.out --out claude/v14/<name>.png

The fields: Shepard interpolation (Wendland C4, support radius h, V = m / rho) of the fluid particles onto the nodes
of a grid of spacing --node-spacing x dx in the plane y = (tank width) / 2; a node whose kernel sum is below --coverage of the
interior value is outside the fluid. Vorticity = du/dz - dw/dx by central differences of the interpolated velocity
(the component normal to the plane). Read only; frames/f<step>.npz hold positions, velocities, pressures, densities
and masses of the fluid.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import yaml

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]


def wendland_c4(q: np.ndarray) -> np.ndarray:
    """(1 - q)^6 (35 q^2 + 18 q + 3), 0 beyond q = 1 (not normalised: Shepard divides by the kernel sum)."""
    weight = (1.0 - q) ** 6 * (35.0 * q * q + 18.0 * q + 3.0)
    return np.where(q < 1.0, weight, 0.0)


def midplane_fields(frame: dict, h: float, dx: float, x_range, z_range, y_plane: float, coverage: float) -> dict:
    """The interpolated fields on a grid of spacing ``dx`` (the node spacing, not the particles')."""
    from scipy.spatial import cKDTree
    positions = frame["positions"].astype(np.float64)
    near = np.abs(positions[:, 1] - y_plane) < h
    positions = positions[near]
    velocities = frame["velocities"].astype(np.float64)[near]
    volumes = (frame["masses"].astype(np.float64) / frame["densities"].astype(np.float64))[near]
    pressures = frame["pressures"].astype(np.float64)[near]
    x_nodes = np.arange(x_range[0] + 0.5 * dx, x_range[1], dx)
    z_nodes = np.arange(z_range[0] + 0.5 * dx, z_range[1], dx)
    grid_x, grid_z = np.meshgrid(x_nodes, z_nodes)
    nodes = np.column_stack([grid_x.ravel(), np.full(grid_x.size, y_plane), grid_z.ravel()])
    pairs = cKDTree(nodes).sparse_distance_matrix(cKDTree(positions), h, output_type="coo_matrix")
    weights = wendland_c4(pairs.data / h) * volumes[pairs.col]
    count = nodes.shape[0]

    def shepard(values):
        return np.bincount(pairs.row, weights=weights * values[pairs.col], minlength=count)

    kernel_sum = np.bincount(pairs.row, weights=weights, minlength=count)
    inside = kernel_sum > coverage * np.percentile(kernel_sum[kernel_sum > 0], 90) if (kernel_sum > 0).any() else kernel_sum > 0
    safe = np.where(kernel_sum > 0, kernel_sum, 1.0)
    shape = grid_x.shape
    fields = {}
    for name, values in (("u", velocities[:, 0]), ("w", velocities[:, 2]), ("pressure", pressures),
                         ("speed", np.sqrt((velocities ** 2).sum(axis=1)))):
        fields[name] = np.where(inside, shepard(values) / safe, np.nan).reshape(shape)
    du_dz = np.gradient(fields["u"], dx, axis=0)
    dw_dx = np.gradient(fields["w"], dx, axis=1)
    fields["vorticity"] = du_dz - dw_dx
    fields["x"], fields["z"] = x_nodes, z_nodes
    return fields


def cut_history(log_path, origin_x: float, h: float) -> list:
    """[(step, x of the cut after that step's check)] from a run's [balance] lines; [] without them."""
    history = []
    if not log_path:
        return history
    for line in open(log_path, encoding="utf-8", errors="replace"):
        match = re.match(r"\[balance\] frame (\d+): cut (\d+) -> (\d+)", line)
        if match:
            history.append((int(match.group(1)), origin_x + int(match.group(3)) * h))
        else:
            match = re.match(r"\[balance\] mode=.* initial cut (\d+)", line)
            if match:
                history.append((0, origin_x + int(match.group(1)) * h))
    return sorted(history)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="box_run name (logs/wall_crossing/box_run/<name>)")
    parser.add_argument("--case", required=True)
    parser.add_argument("--log", default="", help="the run's console log (for the cut's position); empty: no cut line")
    parser.add_argument("--out", required=True, help="PNG to write")
    parser.add_argument("--steps", default="", help="comma-separated frame steps (default: every saved frame but step 0)")
    parser.add_argument("--height", type=float, default=0.36, help="top of the rendered window in z (m)")
    parser.add_argument("--coverage", type=float, default=0.3, help="kernel-sum share below which a node is outside "
                        "(a node on a wall or on the free surface has about half the interior sum)")
    parser.add_argument("--node-spacing", type=float, default=0.5, help="grid spacing in particle spacings")
    parser.add_argument("--title", default="")
    arguments = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    case = yaml.safe_load(open(arguments.case, encoding="utf-8"))
    physics = case["physics"]
    h, dx = float(physics["h"]), 2.0 * float(physics["particle_radius"])
    timestep = float(physics["cfl"]) * h / float(physics["speed_of_sound"])
    box = case["numerics"]["wall_crossing"]["box"]
    lower, upper = box["lower"], box["upper"]
    y_plane = 0.5 * (lower[1] + upper[1])
    run_dir = REPOSITORY_ROOT / "logs" / "wall_crossing" / "box_run" / arguments.run
    frames = sorted((run_dir / "frames").glob("f*.npz"))
    steps = ([int(step) for step in arguments.steps.split(",")] if arguments.steps
             else [int(path.stem[1:]) for path in frames if int(path.stem[1:]) > 0])
    cuts = cut_history(arguments.log, lower[0] - h, h)        # the grid starts one voxel (the wall) before the box

    rendered = []
    for step in steps:
        with np.load(run_dir / "frames" / f"f{step:010d}.npz") as data:
            frame = {name: data[name] for name in ("positions", "velocities", "pressures", "densities", "masses")}
        fields = midplane_fields(frame, h, arguments.node_spacing * dx, (lower[0], upper[0]),
                                 (lower[2], arguments.height), y_plane, arguments.coverage)
        cut_x = next((x for cut_step, x in reversed(cuts) if cut_step <= step), None)
        rendered.append((step, fields, cut_x, frame["positions"].shape[0]))
        print(f"[dam_quicklook] step {step}: {frame['positions'].shape[0]:,} particles, speed max "
              f"{np.nanmax(fields['speed']):.2f}, pressure {np.nanmin(fields['pressure']):.0f} .. "
              f"{np.nanmax(fields['pressure']):.0f}, |vorticity| 99 % {np.nanpercentile(np.abs(fields['vorticity']), 99):.0f}",
              flush=True)

    speed_top = float(np.ceil(max(np.nanpercentile(fields["speed"], 99.9) for _, fields, _, _ in rendered) * 2) / 2)
    pressure_top = float(np.ceil(max(np.nanpercentile(fields["pressure"], 99.5) for _, fields, _, _ in rendered) / 500) * 500)
    vorticity_top = float(np.ceil(max(np.nanpercentile(np.abs(fields["vorticity"]), 98) for _, fields, _, _ in rendered) / 10) * 10)
    columns = (("speed", "速度大小 (m/s)", "viridis", Normalize(0.0, speed_top)),
               ("pressure", "压力 (Pa)", "cividis", Normalize(0.0, pressure_top)),
               ("vorticity", "涡量 ∂u/∂z − ∂w/∂x (1/s)", "RdBu_r", Normalize(-vorticity_top, vorticity_top)))
    extent = (lower[0], upper[0], lower[2], arguments.height)
    panel_width, panel_height = 6.1, 6.1 * (arguments.height - lower[2]) / (upper[0] - lower[0])
    figure, axes = plt.subplots(len(rendered), 3, figsize=(3 * panel_width + 0.6, len(rendered) * (panel_height + 0.42) + 1.5),
                                squeeze=False)
    wall_colour, cut_colour = "#6b6b6b", "#d62728"
    for row, (step, fields, cut_x, _) in enumerate(rendered):
        for column, (name, label, colormap, normalization) in enumerate(columns):
            axis = axes[row][column]
            axis.set_facecolor("#ffffff")
            axis.imshow(fields[name], origin="lower", extent=extent, cmap=colormap, norm=normalization,
                        interpolation="nearest", aspect="equal")
            # the tank: floor and the two end walls (the mid-plane does not touch the side walls)
            axis.plot([lower[0], lower[0], upper[0], upper[0]], [arguments.height, lower[2], lower[2], arguments.height],
                      color=wall_colour, linewidth=1.6, solid_joinstyle="miter")
            if cut_x is not None:
                axis.plot([cut_x, cut_x], [lower[2], arguments.height], color=cut_colour, linewidth=1.1)
                if row == 0 and column == 0:
                    axis.text(cut_x + 0.012, arguments.height - 0.012, "两张卡的切面", color=cut_colour, fontsize=8.5,
                              va="top", ha="left")
            axis.set_xlim(lower[0] - 0.01, upper[0] + 0.01)
            axis.set_ylim(lower[2] - 0.008, arguments.height)
            axis.set_xticks(np.arange(0.0, upper[0] + 1e-9, 0.4))
            axis.set_yticks([0.0, 0.1, 0.2, 0.3])
            axis.tick_params(labelsize=8, length=3)
            for side in ("top", "right", "left", "bottom"):
                axis.spines[side].set_visible(False)
            if column == 0:
                axis.set_ylabel(f"t = {step * timestep:.3f} s\nz (m)", fontsize=9)
            else:
                axis.set_yticklabels([])
            if row == len(rendered) - 1:
                axis.set_xlabel("x (m)", fontsize=9)
            else:
                axis.set_xticklabels([])
            if row == 0:
                axis.set_title(label, fontsize=10.5, pad=6)
    figure.subplots_adjust(left=0.055, right=0.995, top=0.93, bottom=0.115, wspace=0.03, hspace=0.12)
    for column, (name, label, colormap, normalization) in enumerate(columns):
        position = axes[-1][column].get_position()
        colorbar_axis = figure.add_axes([position.x0 + 0.15 * position.width, 0.045, 0.7 * position.width, 0.014])
        colorbar = figure.colorbar(ScalarMappable(norm=normalization, cmap=colormap), cax=colorbar_axis,
                                   orientation="horizontal")
        colorbar.ax.tick_params(labelsize=8)
        colorbar.outline.set_visible(False)
    figure.suptitle(arguments.title or f"{arguments.run}：水箱中间的竖直截面 y = {y_plane:.3f} m", fontsize=12, y=0.985)
    out = pathlib.Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, facecolor="#ffffff")
    print(f"[dam_quicklook] {out} ({out.stat().st_size / 1e6:.1f} MB): speed 0..{speed_top}, pressure 0..{pressure_top}, "
          f"vorticity +-{vorticity_top}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
