"""still_water_series.py - does a tank of still water stay still? One line per state dump of a run of the still-water
case (cases/stillwater3d_dx444_adami: the tank of DualSPHysics' CaseDambreak with the obstacle, water 0.3 m deep
over the whole floor, four layers of wall particles).

    still_water_series.py --case CASE_DIR --series DIR [DIR ...]

CASE_DIR holds case.yaml, fluid.npy and wall.npy; each DIR holds the step_*.npz files of --dump-state-series.
Coordinates are taken from the inner faces of the tank (half a spacing inside the innermost wall layer), z up.

Per dump, over the fluid particles:

    fluid            how many are left
    centre rise      height of the centre of mass minus the one of the initial lattice (mm). Times g it is the gain of
                     potential energy per unit mass; a uniform vertical stretch e of the column lifts it by e H / 2
    stretch          2 x centre rise / H, the uniform stretch that would give this rise
    density - 1      mean stored density / rho0 - 1 in the interior window (the hydrostatic column starts at
                     g H / (2 c0^2) on average)
    p excess         mean of (pressure - rho0 g depth) / (rho0 g H) in the interior window, for the top 2 cm and for
                     depths of 20 cm and more
    top layer        mean height of the particles of the interior window within 0.75 spacings below the initial
                     level (mm). The layer stops being flat once the surface has risen by a spacing
    z 99.9 %         height below which 99.9 % of the particles of the interior window lie (mm)
    speed rms        root mean square speed (m/s)
    kinetic          mean of |v|^2 / 2 (J/kg)

The interior window is x 0.1-0.8 m, y 0.1-0.57 m: away from the tank walls and from the obstacle (x 0.9-1.02 m)."""
import argparse
import pathlib

import numpy as np
import yaml

REST_DENSITY = 1000.0
GRAVITY = 9.81
WALL_LAYERS = 4
INTERIOR_X = (0.1, 0.8)
INTERIOR_Y = (0.1, 0.57)
SHALLOW_DEPTH = 0.02
DEEP_DEPTH = 0.2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="case directory with case.yaml, fluid.npy, wall.npy")
    parser.add_argument("--series", nargs="+", required=True, help="directories with step_*.npz")
    arguments = parser.parse_args()

    case_directory = pathlib.Path(arguments.case)
    physics = yaml.safe_load((case_directory / "case.yaml").read_text(encoding="utf-8"))["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    sound_speed = float(physics["speed_of_sound"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / sound_speed
    wall_positions = np.load(case_directory / "wall.npy", mmap_mode="r")
    origin = np.asarray(wall_positions[:, 0:3].min(axis=0), dtype=np.float64) + (WALL_LAYERS - 0.5) * spacing
    initial_positions = np.asarray(np.load(case_directory / "fluid.npy", mmap_mode="r")[:, 0:3], dtype=np.float64) - origin
    water_level = initial_positions[:, 2].max() + 0.5 * spacing
    initial_centre_height = initial_positions[:, 2].mean()
    pressure_scale = REST_DENSITY * GRAVITY * water_level
    print(f"still water: level {1000 * water_level:.2f} mm, centre of mass {1000 * initial_centre_height:.3f} mm, "
          f"spacing {1000 * spacing:.2f} mm, rho0 g H = {pressure_scale:.0f} Pa, "
          f"g H / c0^2 = {GRAVITY * water_level / sound_speed ** 2:.2e}")

    for series in arguments.series:
        print(series)
        print("  step      t  fluid     centre    stretch    density-1   p excess  p excess   top layer  z 99.9 %   speed rms  kinetic")
        print("            s            rise mm   2 dz / H   interior    top 2 cm  >= 20 cm   mm         mm         m/s        J/kg")
        for path in sorted(pathlib.Path(series).glob("step_*.npz")):
            with np.load(path) as stored:
                is_fluid = stored["material"] == 0
                position = stored["position"][is_fluid].astype(np.float64) - origin
                velocity = stored["velocity"][is_fluid].astype(np.float64)
                pressure = stored["pressure"][is_fluid].astype(np.float64)
                density = stored["density"][is_fluid].astype(np.float64)
            speed_squared = (velocity ** 2).sum(axis=1)
            in_window = ((position[:, 0] > INTERIOR_X[0]) & (position[:, 0] < INTERIOR_X[1])
                         & (position[:, 1] > INTERIOR_Y[0]) & (position[:, 1] < INTERIOR_Y[1]))
            depth = water_level - position[in_window, 2]
            pressure_excess = (pressure[in_window] - REST_DENSITY * GRAVITY * depth) / pressure_scale
            density_excess = density[in_window] / REST_DENSITY - 1.0
            top_layer_heights = position[in_window & (position[:, 2] > water_level - 0.75 * spacing)][:, 2]
            centre_rise = position[:, 2].mean() - initial_centre_height
            step = int(path.stem.split("_")[1])
            print(f"  {step:5d}  {step * time_step:5.3f}  {position.shape[0]:7d}  {1000 * centre_rise:+8.4f}  "
                  f"{2 * centre_rise / water_level:+.2e}  {density_excess.mean():+.3e}  "
                  f"{pressure_excess[depth < SHALLOW_DEPTH].mean():+.4f}   {pressure_excess[depth >= DEEP_DEPTH].mean():+.4f}   "
                  f"{1000 * top_layer_heights.mean():8.3f}   {1000 * np.percentile(position[in_window, 2], 99.9):8.3f}   "
                  f"{np.sqrt(speed_squared.mean()):.2e}   {0.5 * speed_squared.mean():.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
