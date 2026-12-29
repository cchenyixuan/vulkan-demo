"""
_demo_dambreak_case.py - build a 3-D dam-break case with an obstacle for experiment/v13. Two tanks (--geometry):

  dualsphysics (default)   the geometry of DualSPHysics' examples/main/01_DamBreak/CaseDambreak: a short tank with
                           a tall square column. It is NOT the SPHERIC test 2 tank (earlier versions of this file
                           and of the case headers called it that); no measurements come with it.
  spheric2                 SPHERIC benchmark test 2, the experiment of Kleefsman et al. (J. Comput. Phys. 206, 2005)
                           at MARIN: a long tank with a low box, water heights measured at four probes and pressures
                           at eight sensors on the box (spheric-sph.org, tests, test 2). The published drawing has
                           the water at large x; here it is mirrored so that the column stands at x = 0.

Lengths in metres, z up, gravity (0, 0, -9.81):

                  dualsphysics                                   spheric2
  tank interior   x in [0, 1.6], y in [0, 0.67]                  x in [0, 3.22], y in [0, 1]
  walls           up to --height (0.72)                          up to 1.0, the grid reaches --height (1.6)
  water column    x in [0, 0.4], z in [0, 0.3]                   x in [0, 1.228], z in [0, 0.55]
  obstacle        x in [0.9, 1.02], y in [0.24, 0.36],           x in [2.3955, 2.5565], y in [0.2985, 0.7015],
                  z in [0, 0.45]                                 z in [0, 0.161]

The tank is open at the top, the water column spans the full width in y and starts at rest. --water-length /
--water-height change its size; --water-length 1.6 with the default tank fills it around the obstacle: the
still-water test.

Everything sits on one cubic lattice of spacing dx with the particle centres at (i + 1/2) dx. The kernel radius is
h = 4 dx (the 3-D cases' ratio), walls and the obstacle's shell are 4 particle layers thick (= h), and the voxel
grid (cells of side h) starts at the outer face of the walls, so no particle lies on a voxel boundary. Lengths are
rounded to whole cells; the default tank's interior is rounded to a multiple of 4 cells per axis so that the far walls
end on a voxel boundary too (the spheric2 tank keeps its length and width to the nearest cell, so that the probes'
distances are those of the experiment; its last voxel column is then partly empty). With dx = 0.00222 (DualSPHysics' packaged two-GPU example uses 0.002, the comparison runs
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
GEOMETRIES = {
    "dualsphysics": {"tank": (1.6, 0.67), "water": (0.4, 0.3), "obstacle_low": (0.9, 0.24),
                     "obstacle_size": (0.12, 0.12, 0.45), "height": 0.72, "wall_height": None,
                     "speed_of_sound": 34.2, "whole_voxels": True,
                     "title": "the tank of DualSPHysics' CaseDambreak; not SPHERIC test 2"},
    "spheric2": {"tank": (3.22, 1.0), "water": (1.228, 0.55), "obstacle_low": (2.3955, 0.2985),
                 "obstacle_size": (0.161, 0.403, 0.161), "height": 1.6, "wall_height": 1.0,
                 "speed_of_sound": 46.45, "whole_voxels": False,
                 "title": "SPHERIC test 2, Kleefsman et al. 2005, mirrored: water column at x = 0"},
}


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
    parser.add_argument("--geometry", choices=tuple(GEOMETRIES), default="dualsphysics",
                        help="the tank (see above); the defaults of --height, --wall-height, --speed-of-sound, "
                             "--water-length and --water-height follow it")
    parser.add_argument("--height", type=float, default=None,
                        help="wall height and top of the voxel grid (default 0.72; spheric2 1.6)")
    parser.add_argument("--speed-of-sound", type=float, default=None,
                        help="c0 (DualSPHysics: coefsound 20 x sqrt(g x water height): 34.2 for 0.3 m, "
                             "46.45 for the 0.55 m of spheric2)")
    parser.add_argument("--viscosity", type=float, default=1.0e-3,
                        help="kinematic viscosity of the water (Morris operator); 1e-3 is near the artificial "
                             "viscosity alpha = 0.1 of the DualSPHysics case, alpha h c / 10 with their h")
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--wall-boundary", choices=("simple", "adami"), default="simple",
                        help="numerics.wall_boundary of the case (simple walls leak in this case: 0.1 - 2.8 %% of "
                             "the water by 0.45 s, more at smaller dx; adami keeps every particle)")
    parser.add_argument("--pool-margin", type=float, default=1.1)
    parser.add_argument("--kernel-radius-cells", type=float, default=float(CELLS_PER_VOXEL),
                        help="kernel radius h in units of dx (default 4, the 3-D cases' ratio). The particles "
                             "do not change (walls stay 4 layers); only h and the voxel grid do. 3.4641 = "
                             "2 sqrt(3): the radius of DualSPHysics' packaged case (coefh 1)")
    parser.add_argument("--no-kernel-gradient-correction", action="store_true",
                        help="numerics.use_kcg_correction: false (the correction matrix is the identity)")
    parser.add_argument("--no-density-diffusion", action="store_true",
                        help="numerics.use_density_diffusion: false (plain continuity equation)")
    parser.add_argument("--no-particle-shifting", action="store_true", help="numerics.use_pst: false")
    parser.add_argument("--wall-layers", type=int, default=WALL_LAYERS,
                        help="particle layers of the tank walls and of the obstacle's shell (default 4 = the "
                             "kernel radius of the 3-D cases; 1 = dynamic boundary particles as in "
                             "DualSPHysics, for the one-sweep scheme of v16)")
    parser.add_argument("--wall-height", type=float, default=None,
                        help="top of the tank walls when lower than --height (the voxel grid still reaches "
                             "--height); DualSPHysics' packaged case has walls of 0.4 m (spheric2: 1.0)")
    parser.add_argument("--naive-volume", action="store_true",
                        help="physics.calibrate_volume: false - particle volume dx^3, mass rho0 dx^3")
    parser.add_argument("--initial-state", choices=("uniform", "hydrostatic", "dam_break"), default="uniform",
                        help="uniform (default): the water starts at its rest density, p = 0 under gravity; "
                             "hydrostatic: at the density of its hydrostatic pressure; dam_break: at the density of "
                             "the incompressible pressure of the column at release (physics.initial_state)")
    parser.add_argument("--free-surface", action="store_true",
                        help="the free-surface scheme: numerics.free_surface: true, wall_slip: free, "
                             "wall_density_diffusion: none (adami walls), and --initial-state dam_break unless "
                             "another one is given")
    parser.add_argument("--water-length", type=float, default=None,
                        help="length of the water body from the back wall (default 0.4, the dam-break column; "
                             "spheric2 1.228). Where it reaches the obstacle, the obstacle is cut out of it; 1.6 "
                             "with --initial-state hydrostatic is still water in the whole default tank")
    parser.add_argument("--water-height", type=float, default=None,
                        help="height of the water body (default 0.3; spheric2 0.55)")
    arguments = parser.parse_args()

    geometry = GEOMETRIES[arguments.geometry]
    if arguments.height is None:
        arguments.height = geometry["height"]
    if arguments.wall_height is None:
        arguments.wall_height = geometry["wall_height"]
    if arguments.speed_of_sound is None:
        arguments.speed_of_sound = geometry["speed_of_sound"]
    if arguments.water_length is None:
        arguments.water_length = geometry["water"][0]
    if arguments.water_height is None:
        arguments.water_height = geometry["water"][1]

    dx = arguments.dx
    wall_layers = arguments.wall_layers
    tank_cells = cells_multiple_of_four if geometry["whole_voxels"] else cells
    tank = (tank_cells(geometry["tank"][0], dx), tank_cells(geometry["tank"][1], dx),
            cells_multiple_of_four(arguments.height, dx))
    water = (min(cells(arguments.water_length, dx), tank[0]), tank[1], cells(arguments.water_height, dx))
    obstacle_size = geometry["obstacle_size"]
    obstacle_low = (cells(geometry["obstacle_low"][0], dx), cells(geometry["obstacle_low"][1], dx), 0)
    obstacle_high = (obstacle_low[0] + cells(obstacle_size[0], dx), obstacle_low[1] + cells(obstacle_size[1], dx),
                     cells(obstacle_size[2], dx))
    if min(obstacle_high[axis] - obstacle_low[axis] for axis in range(3)) <= 2 * wall_layers:
        obstacle_inner_low = obstacle_inner_high = (0, 0, 0)         # too small for a hollow core: solid
    else:
        obstacle_inner_low = (obstacle_low[0] + wall_layers, obstacle_low[1] + wall_layers, 0)
        obstacle_inner_high = (obstacle_high[0] - wall_layers, obstacle_high[1] - wall_layers,
                               obstacle_high[2] - wall_layers)

    fluid_cells = box_indices((0, 0, 0), water)
    # a water body that reaches the obstacle: without the obstacle's cells (none for the default column)
    in_obstacle = np.all((fluid_cells >= np.asarray(obstacle_low)) & (fluid_cells < np.asarray(obstacle_high)), axis=1)
    fluid_cells = fluid_cells[~in_obstacle]
    water_note = " minus the obstacle" if in_obstacle.any() else ""
    # tank walls: the lattice box grown by wall_layers on five sides (open top) minus the interior
    wall_top = tank[2] if arguments.wall_height is None else min(tank[2], cells(arguments.wall_height, dx))
    wall_cells = [shell_indices((-wall_layers, -wall_layers, -wall_layers),
                                (tank[0] + wall_layers, tank[1] + wall_layers, wall_top),
                                (0, 0, 0), tank),
                  shell_indices(obstacle_low, obstacle_high, obstacle_inner_low, obstacle_inner_high)]
    wall_cells = np.concatenate(wall_cells)

    def centres(index_array: np.ndarray) -> np.ndarray:
        return ((index_array.astype(np.float64) + 0.5) * dx).astype(np.float32)

    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "fluid.npy", centres(fluid_cells))
    np.save(out / "wall.npy", centres(wall_cells))

    lattice_low = np.array([-wall_layers, -wall_layers, -wall_layers]) * dx
    lattice_cells = (tank[0] + 2 * wall_layers, tank[1] + 2 * wall_layers, tank[2] + wall_layers)
    if (arguments.kernel_radius_cells == CELLS_PER_VOXEL and wall_layers == WALL_LAYERS
            and all(count % CELLS_PER_VOXEL == 0 for count in lattice_cells)):
        h = CELLS_PER_VOXEL * dx
        voxels = [count // CELLS_PER_VOXEL for count in lattice_cells]
    else:
        if arguments.kernel_radius_cells < 2.0 or (wall_layers == WALL_LAYERS
                                                   and arguments.kernel_radius_cells > WALL_LAYERS):
            parser.error("--kernel-radius-cells must lie in [2, 4]: the walls are 4 layers thick")
        # voxels of side h no longer end on lattice planes: enough of them to cover the lattice box
        h = arguments.kernel_radius_cells * dx
        voxels = [int(np.ceil(count / arguments.kernel_radius_cells - 1.0e-9)) for count in lattice_cells]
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
    initial_state = arguments.initial_state
    if arguments.free_surface and "--initial-state" not in sys.argv:
        initial_state = "dam_break"
    initial_state_line = "" if initial_state == "uniform" else chr(10) + f"  initial_state: {initial_state}"
    free_surface_lines = ""
    if arguments.free_surface:
        if arguments.wall_boundary == "adami":
            free_surface_lines += chr(10) + "  wall_density_diffusion: none"
        free_surface_lines += chr(10) + "  free_surface: true" + chr(10) + "  wall_slip: free"
    (out / "case.yaml").write_text(f"""# 3-D dam break with the obstacle ({geometry["title"]}), generated by
#   {command}
# lattice spacing dx = {dx:g} m, h = {arguments.kernel_radius_cells:g} dx; tank interior {tank[0]} x {tank[1]} x {tank[2]} cells, water column
# {water[0]} x {water[1]} x {water[2]}{water_note} = {fluid_cells.shape[0]:,} particles, walls + obstacle shell {wall_cells.shape[0]:,}
# ({wall_layers} layers); obstacle cells {obstacle_low[0]}-{obstacle_high[0]} x {obstacle_low[1]}-{obstacle_high[1]} x 0-{obstacle_high[2]}; voxel grid {voxels[0]} x {voxels[1]} x {voxels[2]}. The particle files (.npy) are not tracked.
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
  calibrate_volume: {str(not arguments.naive_volume).lower()}
  speed_of_sound: {arguments.speed_of_sound}
  power: 7
  cfl: {arguments.cfl}
  gravity: [0.0, 0.0, -9.81]{initial_state_line}

numerics:
  use_density_diffusion: {str(not arguments.no_density_diffusion).lower()}
  delta_coefficient: 0.1
  use_kcg_correction: {str(not arguments.no_kernel_gradient_correction).lower()}
  regularization:
    xi: 0.001
    det_threshold: 1.0e-4
    frobenius_max: 10.0
  epsilon_squared_factor: 0.0025
  use_pst: {str(not arguments.no_particle_shifting).lower()}
  pst_main: 0.1
  pst_anti: 0.0005
  defrag_enabled: true
  defrag_cadence: 1000
  wall_boundary: {arguments.wall_boundary}{free_surface_lines}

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
