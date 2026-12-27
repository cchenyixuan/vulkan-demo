"""
_demo_dambreak_case.py - build a 3-D dam-break case (the SPHERIC test 2 tank with the obstacle, the geometry of
DualSPHysics' examples/main/01_DamBreak/CaseDambreak) for experiment/v13.

Lengths in metres, z up, gravity (0, 0, -9.81):

  tank interior   x in [0, 1.6], y in [0, 0.67], open at the top (walls up to --height, default 0.72)
  water column    x in [0, 0.4], full width in y, z in [0, 0.3], at rest, uniform rest density
  obstacle        x in [0.9, 1.02], y in [0.24, 0.36], z in [0, 0.45]

Everything sits on one cubic lattice of spacing dx with the particle centres at (i + 1/2) dx. The kernel radius is
h = 4 dx (the 3-D cases' ratio), walls and the obstacle's shell are 4 particle layers thick (= h), and the voxel
grid (cells of side h) starts at the outer face of the walls, so no particle lies on a voxel boundary. Lengths are
rounded to whole cells; the tank's interior is rounded to a multiple of 4 cells per axis so that the far walls end
on a voxel boundary too. With dx = 0.00222 (DualSPHysics' packaged two-GPU example uses 0.002, the comparison runs
0.00222) the water column is 180 x 300 x 135 = 7,290,000 particles, the count DualSPHysics generates.

Writes into --out: frame.obj (the grid's bounding box), fluid.npy, wall.npy ((N, 3) float32; the v13 loader reads
.npy sources), materials.yaml (dam_water with --viscosity, dam_wall) and case.yaml.

    .venv/Scripts/python.exe utils/geometry/_demo_dambreak_case.py --dx 0.00888 --out cases/dambreak3d_dx888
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


def write_frame(path: pathlib.Path, low, high) -> None:
    corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# bounding box of the voxel grid (the loader reads the vertices' extent)\n")
        for corner in corners:
            handle.write("v %.9f %.9f %.9f\n" % corner)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dx", type=float, required=True, help="particle spacing in metres")
    parser.add_argument("--out", required=True, help="case directory to create")
    parser.add_argument("--height", type=float, default=0.72, help="wall height and top of the voxel grid")
    parser.add_argument("--speed-of-sound", type=float, default=34.2,
                        help="c0 (DualSPHysics: coefsound 20 x sqrt(g x 0.3) = 34.2)")
    parser.add_argument("--viscosity", type=float, default=1.0e-3,
                        help="kinematic viscosity of the water (Morris operator); 1e-3 is near the artificial "
                             "viscosity alpha = 0.1 of the DualSPHysics case, alpha h c / 10 with their h")
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--wall-boundary", choices=("simple", "adami"), default="simple",
                        help="numerics.wall_boundary of the case (simple walls leak in this case: 0.1 - 2.8 %% of "
                             "the water by 0.45 s, more at smaller dx; adami keeps every particle)")
    parser.add_argument("--pool-margin", type=float, default=1.1)
    parser.add_argument("--initial-state", choices=("uniform", "hydrostatic"), default="uniform",
                        help="uniform (default): the water starts at its rest density, p = 0 under gravity; "
                             "hydrostatic: at the density of its hydrostatic pressure (physics.initial_state)")
    arguments = parser.parse_args()

    dx = arguments.dx
    tank = (cells_multiple_of_four(1.6, dx), cells_multiple_of_four(0.67, dx),
            cells_multiple_of_four(arguments.height, dx))
    water = (cells(0.4, dx), tank[1], cells(0.3, dx))
    obstacle_low = (cells(0.9, dx), cells(0.24, dx), 0)
    obstacle_high = (obstacle_low[0] + cells(0.12, dx), obstacle_low[1] + cells(0.12, dx), cells(0.45, dx))
    if min(obstacle_high[axis] - obstacle_low[axis] for axis in range(3)) <= 2 * WALL_LAYERS:
        obstacle_inner_low = obstacle_inner_high = (0, 0, 0)         # too small for a hollow core: solid
    else:
        obstacle_inner_low = (obstacle_low[0] + WALL_LAYERS, obstacle_low[1] + WALL_LAYERS, 0)
        obstacle_inner_high = (obstacle_high[0] - WALL_LAYERS, obstacle_high[1] - WALL_LAYERS,
                               obstacle_high[2] - WALL_LAYERS)

    fluid_cells = box_indices((0, 0, 0), water)
    # tank walls: the lattice box grown by WALL_LAYERS on five sides (open top) minus the interior
    wall_cells = [shell_indices((-WALL_LAYERS, -WALL_LAYERS, -WALL_LAYERS),
                                (tank[0] + WALL_LAYERS, tank[1] + WALL_LAYERS, tank[2]),
                                (0, 0, 0), tank),
                  shell_indices(obstacle_low, obstacle_high, obstacle_inner_low, obstacle_inner_high)]
    wall_cells = np.concatenate(wall_cells)

    def centres(index_array: np.ndarray) -> np.ndarray:
        return ((index_array.astype(np.float64) + 0.5) * dx).astype(np.float32)

    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fluid.npy", centres(fluid_cells))
    np.save(out / "wall.npy", centres(wall_cells))

    h = CELLS_PER_VOXEL * dx
    lattice_low = np.array([-WALL_LAYERS, -WALL_LAYERS, -WALL_LAYERS]) * dx
    voxels = [(tank[0] + 2 * WALL_LAYERS) // CELLS_PER_VOXEL, (tank[1] + 2 * WALL_LAYERS) // CELLS_PER_VOXEL,
              (tank[2] + WALL_LAYERS) // CELLS_PER_VOXEL]
    # the loader: origin = frame minimum - h / 2, voxels = round(extent / h) + 1
    frame_low = lattice_low + 0.5 * h
    frame_high = frame_low + (np.array(voxels) - 1) * h
    write_frame(out / "frame.obj", frame_low, frame_high)

    total = fluid_cells.shape[0] + wall_cells.shape[0]
    pool = 128 * int(np.ceil(total * arguments.pool_margin / 128))
    (out / "materials.yaml").write_text(
        "schema_version: 1\n\n"
        "dam_water:\n  kind: fluid\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n\n"
        "dam_wall:\n  kind: boundary\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n", encoding="utf-8")
    command = " ".join([".venv/Scripts/python.exe", "utils/geometry/_demo_dambreak_case.py"] + sys.argv[1:])
    initial_state_line = ("" if arguments.initial_state == "uniform"
                          else chr(10) + f"  initial_state: {arguments.initial_state}")
    (out / "case.yaml").write_text(f"""# 3-D dam break with the obstacle (SPHERIC test 2 tank), generated by
#   {command}
# lattice spacing dx = {dx:g} m, h = 4 dx; tank interior {tank[0]} x {tank[1]} x {tank[2]} cells, water column
# {water[0]} x {water[1]} x {water[2]} = {fluid_cells.shape[0]:,} particles, walls + obstacle shell {wall_cells.shape[0]:,}
# ({WALL_LAYERS} layers); voxel grid {voxels[0]} x {voxels[1]} x {voxels[2]}. The particle files (.npy) are not tracked.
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
  gravity: [0.0, 0.0, -9.81]{initial_state_line}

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
  defrag_cadence: 1000
  wall_boundary: {arguments.wall_boundary}

capacities:
  pool_size: {pool}
  max_per_voxel: 128
  max_incoming: 32
  workgroup: 128

material_library: materials.yaml

geometry:
  frame: frame.obj
  particles:
    - {{file: fluid.npy, material: dam_water}}
    - {{file: wall.npy,  material: dam_wall}}
""", encoding="utf-8")
    timestep = arguments.cfl * h / arguments.speed_of_sound
    print(f"[dambreak] dx {dx:g}: water {water[0]} x {water[1]} x {water[2]} = {fluid_cells.shape[0]:,}, walls "
          f"{wall_cells.shape[0]:,}, total {total:,}, pool {pool:,}; voxel grid {voxels} (h = {h:g}); "
          f"dt = {timestep:.4e} s ({1 / timestep:,.0f} steps per second of flow) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
