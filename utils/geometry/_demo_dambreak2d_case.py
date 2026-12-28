"""
_demo_dambreak2d_case.py - build a 2-D dam-break case for experiment/v13: a rectangular water column at rest
against the left wall of a rectangular tank, released at t = 0.

Lengths in metres, the flow is in the x-y plane, y up, gravity (0, -9.81, 0). The defaults are the tank of
DualSPHysics' examples/main/01_DamBreak/CaseDambreakVal2D, which is the experiment of Koshizuka & Oka (1996) scaled
to a column 1 m long:

  tank interior   x in [0, 4], y in [0, 3], open at the top      (--tank-length, --height)
  water column    x in [0, 1], y in [0, 2]                       (--water-length, --water-height)

Everything sits on one square lattice of spacing dx with the particle centres at (i + 1/2) dx. The kernel radius is
h = 5 dx (the 2-D cases' ratio), the walls are 5 particle layers thick (= h), and the voxel grid (cells of side h)
starts at the outer face of the walls, so no particle lies on a voxel boundary. Lengths are rounded to whole cells;
the tank's interior is rounded to a multiple of 5 cells per axis so that the far walls end on a voxel boundary too.

Writes into --out: frame.obj (the grid's bounding box), fluid.npy, wall.npy ((N, 3) float32, z = 0; the v13 loader
reads .npy sources), materials.yaml (dam_water with --viscosity, dam_wall) and case.yaml.

    .venv/Scripts/python.exe utils/geometry/_demo_dambreak2d_case.py --dx 0.01 --out cases/dambreak2d_dx10mm \\
        --wall-boundary adami --free-surface
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

CELLS_PER_VOXEL = 5            # h = 5 dx
WALL_LAYERS = 5


def cells(length: float, dx: float) -> int:
    return int(round(length / dx))


def cells_multiple_of_voxel(length: float, dx: float) -> int:
    return CELLS_PER_VOXEL * int(round(length / dx / CELLS_PER_VOXEL))


def box_indices(low, high) -> np.ndarray:
    """All lattice cells (i, j) with low <= index < high per axis, as an (N, 2) int32 array."""
    axes = [np.arange(low[axis], high[axis], dtype=np.int32) for axis in range(2)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dx", type=float, required=True, help="particle spacing in metres")
    parser.add_argument("--out", required=True, help="case directory to create")
    parser.add_argument("--tank-length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=3.0, help="wall height and top of the voxel grid")
    parser.add_argument("--water-length", type=float, default=1.0)
    parser.add_argument("--water-height", type=float, default=2.0)
    parser.add_argument("--speed-of-sound", type=float, default=None,
                        help="c0 (default 20 x sqrt(g x water height), DualSPHysics' coefsound 20)")
    parser.add_argument("--viscosity", type=float, default=1.0e-3,
                        help="kinematic viscosity of the water (Morris operator)")
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--wall-boundary", choices=("simple", "adami"), default="adami")
    parser.add_argument("--pool-margin", type=float, default=1.15)
    parser.add_argument("--initial-state", choices=("uniform", "hydrostatic", "dam_break"), default="uniform",
                        help="physics.initial_state of the case (see the 3-D generator)")
    parser.add_argument("--free-surface", action="store_true",
                        help="the free-surface scheme: numerics.free_surface: true, wall_slip: free, "
                             "wall_density_diffusion: none (adami walls), and --initial-state dam_break unless "
                             "another one is given")
    arguments = parser.parse_args()

    dx = arguments.dx
    tank = (cells_multiple_of_voxel(arguments.tank_length, dx), cells_multiple_of_voxel(arguments.height, dx))
    water = (min(cells(arguments.water_length, dx), tank[0]), min(cells(arguments.water_height, dx), tank[1]))
    speed_of_sound = (arguments.speed_of_sound if arguments.speed_of_sound is not None
                      else 20.0 * float(np.sqrt(9.81 * water[1] * dx)))

    fluid_cells = box_indices((0, 0), water)
    # walls: the lattice box grown by WALL_LAYERS on three sides (open top) minus the interior
    wall_cells = box_indices((-WALL_LAYERS, -WALL_LAYERS), (tank[0] + WALL_LAYERS, tank[1]))
    interior = np.all((wall_cells >= 0) & (wall_cells < np.asarray(tank)), axis=1)
    wall_cells = wall_cells[~interior]

    def centres(index_array: np.ndarray) -> np.ndarray:
        planar = (index_array.astype(np.float64) + 0.5) * dx
        return np.column_stack([planar, np.zeros(planar.shape[0])]).astype(np.float32)

    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fluid.npy", centres(fluid_cells))
    np.save(out / "wall.npy", centres(wall_cells))

    h = CELLS_PER_VOXEL * dx
    lattice_low = np.array([-WALL_LAYERS, -WALL_LAYERS]) * dx
    voxels = [(tank[0] + 2 * WALL_LAYERS) // CELLS_PER_VOXEL, (tank[1] + WALL_LAYERS) // CELLS_PER_VOXEL]
    # the loader: origin = frame minimum - h / 2, voxels = round(extent / h) + 1
    frame_low = lattice_low + 0.5 * h
    frame_high = frame_low + (np.array(voxels) - 1) * h
    with open(out / "frame.obj", "w", encoding="utf-8") as handle:
        handle.write("# bounding box of the voxel grid (the loader reads the vertices' extent)\n")
        for x in (frame_low[0], frame_high[0]):
            for y in (frame_low[1], frame_high[1]):
                handle.write("v %.9f %.9f %.9f\n" % (x, y, 0.0))

    total = fluid_cells.shape[0] + wall_cells.shape[0]
    pool = 128 * int(np.ceil(total * arguments.pool_margin / 128))
    (out / "materials.yaml").write_text(
        "schema_version: 1\n\n"
        "dam_water:\n  kind: fluid\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n\n"
        "dam_wall:\n  kind: boundary\n  rest_density: 1000.0\n"
        f"  viscosity: {arguments.viscosity:.6e}\n", encoding="utf-8")
    command = " ".join([".venv/Scripts/python.exe", "utils/geometry/_demo_dambreak2d_case.py"] + sys.argv[1:])
    initial_state = arguments.initial_state
    if arguments.free_surface and "--initial-state" not in sys.argv:
        initial_state = "dam_break"
    initial_state_line = "" if initial_state == "uniform" else chr(10) + f"  initial_state: {initial_state}"
    free_surface_lines = ""
    if arguments.free_surface:
        if arguments.wall_boundary == "adami":
            free_surface_lines += chr(10) + "  wall_density_diffusion: none"
        free_surface_lines += chr(10) + "  free_surface: true" + chr(10) + "  wall_slip: free"
    (out / "case.yaml").write_text(f"""# 2-D dam break (the tank of DualSPHysics' CaseDambreakVal2D by default), generated by
#   {command}
# lattice spacing dx = {dx:g} m, h = {CELLS_PER_VOXEL} dx; tank interior {tank[0]} x {tank[1]} cells, water column
# {water[0]} x {water[1]} = {fluid_cells.shape[0]:,} particles, walls {wall_cells.shape[0]:,} ({WALL_LAYERS} layers);
# voxel grid {voxels[0]} x {voxels[1]}. The particle files (.npy) are not tracked.
schema_version: 2

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 2
  h: {h:.9f}
  particle_radius: {dx / 2:.9f}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {speed_of_sound:.6f}
  power: 7
  cfl: {arguments.cfl}
  gravity: [0.0, -9.81, 0.0]{initial_state_line}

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
  wall_boundary: {arguments.wall_boundary}{free_surface_lines}

capacities:
  pool_size: {pool}
  max_per_voxel: 96
  max_incoming: 16
  workgroup: 128

material_library: materials.yaml

geometry:
  frame: frame.obj
  particles:
    - {{file: fluid.npy, material: dam_water}}
    - {{file: wall.npy,  material: dam_wall}}
""", encoding="utf-8")
    timestep = arguments.cfl * h / speed_of_sound
    print(f"[dambreak2d] dx {dx:g}: water {water[0]} x {water[1]} = {fluid_cells.shape[0]:,}, walls "
          f"{wall_cells.shape[0]:,}, total {total:,}, pool {pool:,}; voxel grid {voxels} (h = {h:g}); c0 = "
          f"{speed_of_sound:.3f} m/s, dt = {timestep:.4e} s ({1 / timestep:,.0f} steps per second of flow) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
