"""
_demo_dambreak_case.py - build a 3-D dam-break case (the SPHERIC test 2 tank, the geometry of DualSPHysics'
examples/main/01_DamBreak/CaseDambreak) for experiment/v7 of the crossing branch. The v13 worktree's generator of
the same name writes the same lattice (there as .npy files for its loader).

Lengths in metres, z up, gravity (0, 0, -9.81):

  tank interior   x in [0, 1.6], y in [0, 0.67], open at the top (walls up to --height, default 0.72)
  water column    x in [0, 0.4], full width in y, z in [0, 0.3], at rest, uniform rest density
  obstacle        x in [0.9, 1.02], y in [0.24, 0.36], z in [0, 0.45]   (--no-obstacle leaves it out)

Everything sits on one cubic lattice of spacing dx with the particle centres at (i + 1/2) dx. The kernel radius is
h = 4 dx, walls and the obstacle's shell are 4 particle layers thick (= h). Lengths are rounded to whole cells; the
tank's interior is rounded to a multiple of 4 cells per axis.

--wall-boundary crossing: the tank is the axis-aligned box of numerics.wall_crossing.box (lower (0, 0, 0), upper =
the tank's interior and the top of the walls; no wall particles above the open top). The box is convex, so the
obstacle needs --no-obstacle here (a mesh case is a different generator).

Writes into --out: frame.obj, fluid.obj, wall.obj, materials.yaml (dam_water with --viscosity, dam_wall), case.yaml.

    .venv/Scripts/python.exe utils/geometry/_demo_dambreak_case.py --dx 0.00888 --no-obstacle \
        --wall-boundary crossing --out cases/dambreak3d_dx888_box_crossing
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

WALL_LAYERS = 4
CELLS_PER_VOXEL = 4            # h = 4 dx


def cells(length: float, dx: float) -> int:
    return int(round(length / dx))


def cells_multiple_of_four(length: float, dx: float) -> int:
    return CELLS_PER_VOXEL * int(round(length / dx / CELLS_PER_VOXEL))


def box_indices(low, high) -> np.ndarray:
    """All lattice cells (i, j, k) with low <= index < high per axis, as an (N, 3) int32 array."""
    axes = [np.arange(low[axis], high[axis], dtype=np.int32) for axis in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


def shell_indices(low, high, inner_low, inner_high) -> np.ndarray:
    """Cells of the box [low, high) that are not in [inner_low, inner_high)."""
    indices = box_indices(low, high)
    inside = np.all((indices >= np.asarray(inner_low)) & (indices < np.asarray(inner_high)), axis=1)
    return indices[~inside]


def write_points(path: pathlib.Path, points: np.ndarray, comment: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# {comment}\n")
        np.savetxt(handle, points, fmt="v %.9f %.9f %.9f")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dx", type=float, required=True, help="particle spacing in metres")
    parser.add_argument("--out", required=True, help="case directory to create")
    parser.add_argument("--height", type=float, default=0.72, help="wall height and top of the voxel grid")
    parser.add_argument("--speed-of-sound", type=float, default=34.2,
                        help="c0 (DualSPHysics: coefsound 20 x sqrt(g x 0.3) = 34.2)")
    parser.add_argument("--viscosity", type=float, default=1.0e-3, help="kinematic viscosity of the water")
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--wall-boundary", choices=("simple", "adami", "crossing"), default="simple")
    parser.add_argument("--no-obstacle", action="store_true", help="the plain tank, without the obstacle")
    parser.add_argument("--pool-margin", type=float, default=1.1)
    parser.add_argument("--format", choices=("obj", "npy"), default="obj",
                        help="particle files: .obj text, or .npy arrays (ten-million-particle cases)")
    arguments = parser.parse_args()
    if arguments.wall_boundary == "crossing" and not arguments.no_obstacle:
        parser.error("--wall-boundary crossing writes the axis-aligned box: add --no-obstacle")

    dx = arguments.dx
    tank = (cells_multiple_of_four(1.6, dx), cells_multiple_of_four(0.67, dx),
            cells_multiple_of_four(arguments.height, dx))
    water = (cells(0.4, dx), tank[1], cells(0.3, dx))
    fluid_cells = box_indices((0, 0, 0), water)
    # tank walls: the lattice box grown by WALL_LAYERS on five sides (open top) minus the interior
    wall_parts = [shell_indices((-WALL_LAYERS, -WALL_LAYERS, -WALL_LAYERS),
                                (tank[0] + WALL_LAYERS, tank[1] + WALL_LAYERS, tank[2]), (0, 0, 0), tank)]
    if not arguments.no_obstacle:
        obstacle_low = (cells(0.9, dx), cells(0.24, dx), 0)
        obstacle_high = (obstacle_low[0] + cells(0.12, dx), obstacle_low[1] + cells(0.12, dx), cells(0.45, dx))
        if min(obstacle_high[axis] - obstacle_low[axis] for axis in range(3)) <= 2 * WALL_LAYERS:
            inner_low = inner_high = (0, 0, 0)               # too small for a hollow core: solid
        else:
            inner_low = (obstacle_low[0] + WALL_LAYERS, obstacle_low[1] + WALL_LAYERS, 0)
            inner_high = (obstacle_high[0] - WALL_LAYERS, obstacle_high[1] - WALL_LAYERS, obstacle_high[2] - WALL_LAYERS)
        wall_parts.append(shell_indices(obstacle_low, obstacle_high, inner_low, inner_high))
    wall_cells = np.concatenate(wall_parts)

    def centres(index_array: np.ndarray) -> np.ndarray:
        return (index_array.astype(np.float64) + 0.5) * dx

    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    extension = arguments.format
    if extension == "npy":
        np.save(out / "fluid.npy", centres(fluid_cells).astype(np.float32))
        np.save(out / "wall.npy", centres(wall_cells).astype(np.float32))
    else:
        write_points(out / "fluid.obj", centres(fluid_cells), f"water column, {fluid_cells.shape[0]} particles")
        write_points(out / "wall.obj", centres(wall_cells), f"walls, {wall_cells.shape[0]} particles")

    h = CELLS_PER_VOXEL * dx
    lattice_low = np.array([-WALL_LAYERS, -WALL_LAYERS, -WALL_LAYERS]) * dx
    voxels = [(tank[0] + 2 * WALL_LAYERS) // CELLS_PER_VOXEL, (tank[1] + 2 * WALL_LAYERS) // CELLS_PER_VOXEL,
              (tank[2] + WALL_LAYERS) // CELLS_PER_VOXEL]
    # frame = the centres of the first and last voxel per axis (the v7 loaders: voxels = round(extent / h) + 1)
    frame_low = lattice_low + 0.5 * h
    frame_high = frame_low + (np.array(voxels) - 1) * h
    corners = np.array([(x, y, z) for x in (frame_low[0], frame_high[0]) for y in (frame_low[1], frame_high[1])
                        for z in (frame_low[2], frame_high[2])])
    write_points(out / "frame.obj", corners, "bounding box of the voxel grid (the loader reads the vertices' extent)")

    total = fluid_cells.shape[0] + wall_cells.shape[0]
    pool = 128 * int(np.ceil(total * arguments.pool_margin / 128))
    (out / "materials.yaml").write_text(
        "schema_version: 1\n\n"
        "dam_water:\n  kind: fluid\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n\n"
        "dam_wall:\n  kind: boundary\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n", encoding="utf-8")
    wall_lines = f"  wall_boundary: {arguments.wall_boundary}\n"
    if arguments.wall_boundary == "crossing":
        upper = [tank[axis] * dx for axis in range(3)]
        wall_lines += ("  volume_constraint:        # a free surface: the fluid's volume is not held\n"
                       "    enabled: false\n"
                       "  wall_crossing:\n"
                       "    continuity: extrapolate\n"
                       f"    box: {{lower: [0.0, 0.0, 0.0], upper: [{upper[0]:.9f}, {upper[1]:.9f}, {upper[2]:.9f}]}}\n")
    command = " ".join([".venv/Scripts/python.exe", "utils/geometry/_demo_dambreak_case.py"] + sys.argv[1:])
    obstacle_note = "no obstacle" if arguments.no_obstacle else "with the obstacle"
    (out / "case.yaml").write_text(f"""# 3-D dam break (SPHERIC test 2 tank, {obstacle_note}), generated by
#   {command}
# lattice spacing dx = {dx:g} m, h = 4 dx; tank interior {tank[0]} x {tank[1]} x {tank[2]} cells, water column
# {water[0]} x {water[1]} x {water[2]} = {fluid_cells.shape[0]:,} particles, walls {wall_cells.shape[0]:,}
# ({WALL_LAYERS} layers); voxel grid {voxels[0]} x {voxels[1]} x {voxels[2]}. The particle files (.{extension}) are not tracked.
schema_version: 2

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 3
  h: {h:.9f}
  particle_radius: {dx / 2:.9f}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {arguments.speed_of_sound}
  power: 7
  cfl: {arguments.cfl}
  gravity: [0.0, 0.0, -9.81]

numerics:
  use_density_diffusion: true
  delta_coefficient: 0.1
  use_kcg_correction: true
  regularization:
    xi: 0.001
    det_threshold: 1.0e-4
    frobenius_max: 10.0
  epsilon_squared_factor: 0.0025
  use_pst: true
  pst_main: 0.1
  pst_anti: 0.0005
  defrag_enabled: true
  defrag_cadence: 250
  defrag_order: prefix
{wall_lines}
capacities:
  pool_size: {pool}
  max_per_voxel: 128
  max_incoming: 32
  workgroup: 128

material_library: materials.yaml

geometry:
  frame: frame.obj
  particles:
    - {{file: fluid.{extension}, material: dam_water}}
    - {{file: wall.{extension},  material: dam_wall}}
""", encoding="utf-8")
    timestep = arguments.cfl * h / arguments.speed_of_sound
    print(f"[dambreak] dx {dx:g}: water {water[0]} x {water[1]} x {water[2]} = {fluid_cells.shape[0]:,}, walls "
          f"{wall_cells.shape[0]:,}, total {total:,}, pool {pool:,}; voxel grid {voxels} (h = {h:g}); "
          f"dt = {timestep:.4e} s ({1 / timestep:,.0f} steps per second of flow) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
