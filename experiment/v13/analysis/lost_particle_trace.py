"""lost_particle_trace.py - where the particles that a run lost were last seen.

A particle whose drift lands outside the voxel grid is removed (predict.comp, the open boundary); the runner only
reports how many. With the id-tagged state series of a run,

    _run_v13_chain_bench.py ... --dump-final OUT/final_ids.npz --dump-series OUT/ids --defrag-cadence N

this prints, for every particle that is missing from one dump on, its last sightings (step, time, position from
the inner faces of the tank, velocity, density) and the face of the grid it was heading for: the
first face a straight line from the last position along the last velocity (with gravity) reaches.

    lost_particle_trace.py --series OUT/ids --case CASE.yaml [--history 4] [--limit 60]
"""
import argparse
import pathlib

import numpy as np
import yaml


def heading(position: np.ndarray, velocity: np.ndarray, gravity: np.ndarray, low: np.ndarray, high: np.ndarray,
            duration: float) -> str:
    """The face of the box [low, high] a ballistic path from position reaches first within duration, else 'none'."""
    names = (("x low (back wall)", "x high (end wall)"), ("y low (side wall)", "y high (side wall)"),
             ("z low (floor)", "z high (open top)"))
    best_time, best_name = duration, "none within the interval"
    for axis in range(3):
        for side, bound in enumerate((low[axis], high[axis])):
            # position + velocity t + gravity t^2 / 2 = bound
            a, b, c = 0.5 * gravity[axis], velocity[axis], position[axis] - bound
            if abs(a) < 1e-12:
                roots = [-c / b] if abs(b) > 1e-12 else []
            else:
                discriminant = b * b - 4.0 * a * c
                roots = [] if discriminant < 0.0 else [(-b - np.sqrt(discriminant)) / (2.0 * a),
                                                       (-b + np.sqrt(discriminant)) / (2.0 * a)]
            for root in roots:
                if 0.0 <= root < best_time:
                    best_time, best_name = root, names[axis][side]
    return best_name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--history", type=int, default=4, help="sightings printed per lost particle")
    parser.add_argument("--limit", type=int, default=60, help="lost particles printed in full")
    arguments = parser.parse_args()

    case_path = pathlib.Path(arguments.case)
    case = yaml.safe_load(case_path.read_text(encoding="utf-8"))
    physics = case["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    kernel_radius = float(physics["h"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])
    gravity = np.asarray(physics.get("gravity", [0.0, 0.0, 0.0]), dtype=np.float64)
    wall = np.asarray(np.load(case_path.parent / "wall.npy", mmap_mode="r")[:, 0:3], dtype=np.float64)
    # coordinates from the inner faces of the walls (the walls are one kernel radius thick); the voxel grid is the
    # frame's box grown by half a kernel radius (case_loader_v13._compute_grid), one layer of voxels in 2-D
    origin = wall.min(axis=0) + (round(kernel_radius / spacing) - 0.5) * spacing
    frame = np.array([[float(value) for value in line.split()[1:4]]
                      for line in (case_path.parent / case["geometry"]["frame"]).read_text(encoding="utf-8").splitlines()
                      if line.startswith("v ")])
    grid_low = frame.min(axis=0) - 0.5 * kernel_radius - origin
    grid_high = frame.max(axis=0) + 0.5 * kernel_radius - origin
    if int(physics["dimension"]) == 2:
        origin[2], grid_low[2], grid_high[2] = 0.0, -np.inf, np.inf
    print(f"grid, from the inner faces: x {grid_low[0]:.4f} .. {grid_high[0]:.4f}, y {grid_low[1]:.4f} .. "
          f"{grid_high[1]:.4f}, z {grid_low[2]:.4f} .. {grid_high[2]:.4f} m; spacing {1000 * spacing:.2f} mm")

    paths = sorted(pathlib.Path(arguments.series).glob("step_*.npz"))
    steps = [int(path.stem.split("_")[1]) for path in paths]
    missing_before = np.empty(0, dtype=np.int64)
    first_missing = {}                      # id -> index of the first dump without it
    for index, path in enumerate(paths):
        with np.load(path) as stored:
            missing = stored["missing"].astype(np.int64)
        for particle_id in np.setdiff1d(missing, missing_before):
            first_missing[int(particle_id)] = index
        missing_before = missing
        print(f"  step {steps[index]:6d}: {missing.size} missing", flush=True)
    if not first_missing:
        print("no particle is missing")
        return 0

    wanted = np.array(sorted(first_missing), dtype=np.int64)
    sightings = {int(particle_id): [] for particle_id in wanted}
    needed = sorted({index for lost_at in first_missing.values()
                     for index in range(max(0, lost_at - arguments.history), lost_at)})
    for index in needed:
        with np.load(paths[index]) as stored:
            ids = stored["id"]
            rows = np.searchsorted(ids, wanted)
            rows[rows >= ids.size] = ids.size - 1
            found = ids[rows] == wanted
            position, velocity, density = stored["position"][rows], stored["velocity"][rows], stored["density"][rows]
        for particle_id, row_found, row_position, row_velocity, row_density in zip(wanted, found, position, velocity,
                                                                                    density):
            lost_at = first_missing[int(particle_id)]
            if row_found and lost_at - arguments.history <= index < lost_at:
                sightings[int(particle_id)].append((steps[index], row_position.astype(np.float64) - origin,
                                                    row_velocity.astype(np.float64), float(row_density)))

    tally = {}
    interval = (steps[1] - steps[0]) * time_step if len(steps) > 1 else 0.0
    for count, particle_id in enumerate(wanted):
        lost_at = first_missing[int(particle_id)]
        rows = sightings[int(particle_id)]
        if not rows:
            target = "lost before the first dump"
        else:
            _, last_position, last_velocity, _ = rows[-1]
            target = heading(last_position, last_velocity, gravity, grid_low, grid_high, interval)
        tally[target] = tally.get(target, 0) + 1
        if count >= arguments.limit:
            continue
        print(f"\nparticle {particle_id}: missing from step {steps[lost_at]} "
              f"(t = {steps[lost_at] * time_step:.4f} s); heading for: {target}")
        for step, position, velocity, density in rows:
            print(f"    step {step:6d} t {step * time_step:.4f} s  position ({position[0]:7.4f}, {position[1]:7.4f}, "
                  f"{position[2]:7.4f}) m  velocity ({velocity[0]:7.3f}, {velocity[1]:7.3f}, {velocity[2]:7.3f}) "
                  f"= {np.linalg.norm(velocity):6.3f} m/s  density {density:.2f} kg/m3")
    print(f"\n{wanted.size} particles lost; heading for:")
    for target, count in sorted(tally.items(), key=lambda item: -item[1]):
        print(f"  {count:5d}  {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
