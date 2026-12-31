"""free_surface_cases.py - whole-domain numbers of a run's state series (--dump-state-series) that need no case
geometry, and the numbers of the small free-surface test cases built on them.

    summary   --series DIR --out FILE.npz [--time-step DT] [--up-axis z|y]
    drop      --series DIR --out FILE.npz --time-step DT [--radius 0.1] [--stretch-rate 10] [--rest-density 1000]
    table     FILE.npz [FILE.npz ...]

summary, per state file, over the fluid particles (the material with the lowest index; a state holds the living
particles only):

    step                 the step number in the file name (time = step x DT when DT is given)
    fluid_particles      how many are left
    kinetic_energy       mean of |v|^2 / 2                                             (J/kg)
    centre               centre of mass, x y z                                         (m)
    velocity_rms         root mean square speed                                        (m/s)
    fastest              the largest speed                                             (m/s)
    highest, high_water  the highest particle and the height below which 99.9 % lie    (m, along the up axis)
    in_walls             particles deeper than half a spacing in a wall, or through it
    density_low/high, pressure_low/high   the extremes among the fluid

"Deeper than half a spacing in a wall" without the case's geometry: the wall particles stand on one lattice, so
they mark lattice cells. The open space is the cells without a wall particle that connect to the cells where the
fluid is (in the first state); everything else is solid - the wall layers, a hollow core behind them, the space
beyond the outer faces and below the lowest layer (above the highest lattice row, along the up axis, is open). A
particle is deeper than half a spacing when the cube of one spacing around it lies in solid cells only: at a flat
wall that is half a spacing beyond the face (the face is half a spacing outside the first wall layer), at the edge
of a box half a spacing from each of its faces. It is the measure dam_global_series.py and the film scripts of
2026-12-30 used, taken from the particles instead of from the drawing.

drop: the free ellipsoidal drop without gravity (cases/free_surface_drop: a sphere of radius R with the velocity
(A x, A y, -2 A z) and the pressure of the exact solution). The semi-axes a (x and y) and c (z) of an ellipsoid
that keeps the velocity field linear obey a a'' = c c'' = k, k = (2 a'^2 / a^2 + c'^2 / c^2) / (2 / a^2 + 1 / c^2);
the pressure is (rho0 k / 2) (1 - x^2/a^2 - y^2/a^2 - z^2/c^2) and the kinetic energy stays (2 a'^2 + c'^2) / 10.
From the particles: a = sqrt(5 <x^2>) (mean of x and y), c = sqrt(5 <z^2>) about the centre of mass, the kinetic
energy as above, and the centre pressure = mean pressure of the particles with s^2 = x^2/a^2 + y^2/a^2 + z^2/c^2
below 0.1 divided by their mean of 1 - s^2. error = the largest relative error of a, c and the kinetic energy at
the times 0.02, 0.04 and 0.06 s (each at the state nearest to it; the exact solution is taken at that state's time)."""
import argparse
import itertools
import pathlib

import numpy as np

HIGH_WATER_QUANTILE = 0.999
DROP_TIMES = (0.02, 0.04, 0.06)


def read_state(path: pathlib.Path) -> dict:
    with np.load(path) as stored:
        material = stored["material"]
        fluid = material == material.min()
        return {"fluid": fluid, "material": material,
                "position": stored["position"].astype(np.float64), "velocity": stored["velocity"].astype(np.float64),
                "density": stored["density"].astype(np.float64), "pressure": stored["pressure"].astype(np.float64)}


def lattice_spacing(wall_position: np.ndarray) -> float:
    """The lattice spacing of the wall particles: the smallest step between distinct x coordinates."""
    coordinate = np.unique(np.round(wall_position[:, 0], 6))
    steps = np.diff(coordinate)
    return float(np.median(steps[steps > 1e-5]))


class SolidCells:
    """The lattice cells a fluid particle should not be in (module text)."""

    def __init__(self, wall_position: np.ndarray, fluid_position: np.ndarray, spacing: float, up_axis: int):
        from scipy import ndimage
        self.spacing = spacing
        self.up_axis = up_axis
        self.axes = [axis for axis in range(3) if np.ptp(wall_position[:, axis]) > 0.5 * spacing]
        self.low = wall_position.min(axis=0)
        index = np.rint((wall_position[:, self.axes] - self.low[self.axes]) / spacing).astype(np.int64)
        shape = index.max(axis=0) + 1
        up = self.axes.index(up_axis)
        fluid_index = np.rint((fluid_position[:, self.axes] - self.low[self.axes]) / spacing).astype(np.int64)
        shape[up] = max(shape[up], int(fluid_index[:, up].max()) + 1) + 2
        wall = np.zeros(tuple(shape), dtype=bool)
        wall[tuple(index.T)] = True
        labels, _ = ndimage.label(~wall)
        inside = np.all((fluid_index >= 0) & (fluid_index < shape), axis=1)
        fluid_labels = labels[tuple(fluid_index[inside].T)]
        counts = np.bincount(fluid_labels[fluid_labels > 0])
        self.solid = labels != int(np.argmax(counts))
        self.shape = np.asarray(shape)
        self.up = up

    def deeper_than_half_spacing(self, position: np.ndarray) -> np.ndarray:
        base = np.floor((position[:, self.axes] - self.low[self.axes]) / self.spacing).astype(np.int64)
        deep = np.ones(position.shape[0], dtype=bool)
        for offset in itertools.product((0, 1), repeat=len(self.axes)):
            cell = base + np.asarray(offset)
            above = cell[:, self.up] >= self.shape[self.up]
            outside = np.any((cell < 0) | (cell >= self.shape), axis=1) & ~above
            clipped = np.clip(cell, 0, self.shape - 1)
            deep &= np.where(above, False, outside | self.solid[tuple(clipped.T)])
        return deep


def state_files(series: str) -> list:
    return sorted(pathlib.Path(series).glob("step_*.npz"), key=lambda path: int(path.stem.split("_")[1]))


def summary(series: str, out: str, time_step: float, up_axis_name: str) -> int:
    files = state_files(series)
    if not files:
        print(f"no state in {series}")
        return 1
    rows = {name: [] for name in ("step", "fluid_particles", "kinetic_energy", "centre", "velocity_rms", "fastest",
                                  "highest", "high_water", "in_walls", "density_low", "density_high",
                                  "pressure_low", "pressure_high")}
    solid = None
    up_axis = None
    for path in files:
        state = read_state(path)
        fluid = state["fluid"]
        position, velocity = state["position"][fluid], state["velocity"][fluid]
        wall_position = state["position"][~fluid]
        if up_axis is None:
            flat = np.ptp(state["position"][:, 2]) < 1e-9
            up_axis = {"z": 2, "y": 1}[up_axis_name] if up_axis_name else (1 if flat else 2)
        if solid is None and wall_position.shape[0] > 0 and position.shape[0] > 0:
            solid = SolidCells(wall_position, position, lattice_spacing(wall_position), up_axis)
        speed_squared = np.sum(velocity * velocity, axis=1)
        rows["step"].append(int(path.stem.split("_")[1]))
        rows["fluid_particles"].append(position.shape[0])
        if position.shape[0] == 0:
            for name in rows:
                if name not in ("step", "fluid_particles"):
                    rows[name].append(np.full(3, np.nan) if name == "centre" else np.nan)
            continue
        rows["kinetic_energy"].append(0.5 * speed_squared.mean())
        rows["centre"].append(position.mean(axis=0))
        rows["velocity_rms"].append(np.sqrt(speed_squared.mean()))
        rows["fastest"].append(np.sqrt(speed_squared.max()))
        rows["highest"].append(position[:, up_axis].max())
        rows["high_water"].append(np.quantile(position[:, up_axis], HIGH_WATER_QUANTILE))
        rows["in_walls"].append(int(solid.deeper_than_half_spacing(position).sum()) if solid is not None else 0)
        rows["density_low"].append(state["density"][fluid].min())
        rows["density_high"].append(state["density"][fluid].max())
        rows["pressure_low"].append(state["pressure"][fluid].min())
        rows["pressure_high"].append(state["pressure"][fluid].max())
    arrays = {name: np.asarray(values) for name, values in rows.items()}
    arrays["time"] = arrays["step"] * time_step if time_step else np.full(len(files), np.nan)
    arrays["up_axis"] = np.asarray(up_axis)
    arrays["spacing"] = np.asarray(solid.spacing if solid is not None else np.nan)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    print(f"{out}: {len(files)} states, fluid particles {arrays['fluid_particles'][0]:,} -> "
          f"{arrays['fluid_particles'][-1]:,}, most in walls {int(np.nanmax(arrays['in_walls']))}, "
          f"fastest {np.nanmax(arrays['fastest']):.3f} m/s")
    return 0


def drop_exact(times: np.ndarray, radius: float, stretch_rate: float) -> dict:
    """The semi-axes (a in x and y, c in z), their rates and the constant k of the exact solution at the given
    times (classical Runge-Kutta, 1e-5 s steps)."""
    def stretch_constant(equatorial: float, polar: float, equatorial_rate: float, polar_rate: float) -> float:
        return ((2.0 * equatorial_rate ** 2 / equatorial ** 2 + polar_rate ** 2 / polar ** 2)
                / (2.0 / equatorial ** 2 + 1.0 / polar ** 2))

    def rate(values: np.ndarray) -> np.ndarray:
        equatorial, polar, equatorial_rate, polar_rate = values
        constant = stretch_constant(equatorial, polar, equatorial_rate, polar_rate)
        return np.array([equatorial_rate, polar_rate, constant / equatorial, constant / polar])

    values = np.array([radius, radius, stretch_rate * radius, -2.0 * stretch_rate * radius])
    now = 0.0
    result = {name: [] for name in ("equatorial", "polar", "equatorial_rate", "polar_rate", "constant")}
    for target in times:
        while now < target - 1e-12:
            step = min(1e-5, target - now)
            slope_first = rate(values)
            slope_second = rate(values + 0.5 * step * slope_first)
            slope_third = rate(values + 0.5 * step * slope_second)
            slope_fourth = rate(values + step * slope_third)
            values = values + step / 6.0 * (slope_first + 2.0 * slope_second + 2.0 * slope_third + slope_fourth)
            now += step
        for name, value in zip(("equatorial", "polar", "equatorial_rate", "polar_rate"), values):
            result[name].append(value)
        result["constant"].append(stretch_constant(*values))
    return {name: np.asarray(values) for name, values in result.items()}


def drop(series: str, out: str, time_step: float, radius: float, stretch_rate: float, rest_density: float) -> int:
    files = state_files(series)
    rows = {name: [] for name in ("time", "fluid_particles", "equatorial_semi_axis", "polar_semi_axis",
                                  "kinetic_energy", "centre_pressure", "fastest", "density_low", "density_high",
                                  "pressure_low", "pressure_high")}
    for path in files:
        state = read_state(path)
        fluid = state["fluid"]
        position, velocity = state["position"][fluid], state["velocity"][fluid]
        relative = position - position.mean(axis=0)
        equatorial = np.sqrt(5.0 * 0.5 * (np.mean(relative[:, 0] ** 2) + np.mean(relative[:, 1] ** 2)))
        polar = np.sqrt(5.0 * np.mean(relative[:, 2] ** 2))
        scaled = (relative[:, 0] ** 2 + relative[:, 1] ** 2) / equatorial ** 2 + relative[:, 2] ** 2 / polar ** 2
        core = scaled < 0.1
        speed_squared = np.sum(velocity * velocity, axis=1)
        rows["time"].append(int(path.stem.split("_")[1]) * time_step)
        rows["fluid_particles"].append(position.shape[0])
        rows["equatorial_semi_axis"].append(equatorial)
        rows["polar_semi_axis"].append(polar)
        rows["kinetic_energy"].append(0.5 * speed_squared.mean())
        rows["centre_pressure"].append(state["pressure"][fluid][core].mean() / (1.0 - scaled[core]).mean())
        rows["fastest"].append(np.sqrt(speed_squared.max()))
        rows["density_low"].append(state["density"][fluid].min())
        rows["density_high"].append(state["density"][fluid].max())
        rows["pressure_low"].append(state["pressure"][fluid].min())
        rows["pressure_high"].append(state["pressure"][fluid].max())
    arrays = {name: np.asarray(values) for name, values in rows.items()}
    exact = drop_exact(arrays["time"], radius, stretch_rate)
    arrays["exact_equatorial_semi_axis"], arrays["exact_polar_semi_axis"] = exact["equatorial"], exact["polar"]
    arrays["exact_kinetic_energy"] = (2.0 * exact["equatorial_rate"] ** 2 + exact["polar_rate"] ** 2) / 10.0
    arrays["exact_centre_pressure"] = 0.5 * rest_density * exact["constant"]
    errors, pressure_errors = [], []
    print(f"{out}: t (s), a / R, c / R, kinetic energy (J/kg), centre pressure (Pa) - run | exact")
    for target in DROP_TIMES:
        index = int(np.argmin(np.abs(arrays["time"] - target)))
        if abs(arrays["time"][index] - target) > 0.002:
            print(f"  no state near {target} s")
            errors.append(np.nan)
            continue
        relative_errors = [abs(arrays[name][index] / arrays["exact_" + name][index] - 1.0)
                           for name in ("equatorial_semi_axis", "polar_semi_axis", "kinetic_energy")]
        errors.append(max(relative_errors))
        pressure_errors.append(arrays["centre_pressure"][index] / arrays["exact_centre_pressure"][index] - 1.0)
        print(f"  {arrays['time'][index]:.4f}  {arrays['equatorial_semi_axis'][index] / radius:.4f} | "
              f"{exact['equatorial'][index] / radius:.4f}  {arrays['polar_semi_axis'][index] / radius:.4f} | "
              f"{exact['polar'][index] / radius:.4f}  "
              f"{arrays['kinetic_energy'][index]:.4f} | {arrays['exact_kinetic_energy'][index]:.4f}  "
              f"{arrays['centre_pressure'][index]:8.1f} | {arrays['exact_centre_pressure'][index]:8.1f}  "
              f"errors a {relative_errors[0]:.4f} c {relative_errors[1]:.4f} kinetic {relative_errors[2]:.4f}")
    arrays["error"] = np.asarray(np.nanmax(errors) if not np.all(np.isnan(errors)) else np.nan)
    arrays["error_complete"] = np.asarray(not np.any(np.isnan(errors)))
    arrays["centre_pressure_error"] = np.asarray(pressure_errors)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    print(f"  error (largest of a, c, kinetic energy at {DROP_TIMES}) {float(arrays['error']):.4f}; "
          f"particles {arrays['fluid_particles'][0]:,} -> {arrays['fluid_particles'][-1]:,}")
    return 0


def table(paths: list) -> int:
    for path in paths:
        with np.load(path) as run:
            print(f"\n{path}")
            if "polar_semi_axis" in run.files:
                print(f"  drop: error {float(run['error']):.4f}, centre pressure error "
                      + " ".join(f"{value:+.3f}" for value in run["centre_pressure_error"]))
                continue
            print("    step   time s   fluid  in walls  fastest  rms speed  centre (up axis)  highest  pressure low")
            up_axis = int(run["up_axis"])
            for index in range(len(run["step"])):
                print(f"  {int(run['step'][index]):7d} {run['time'][index]:7.3f} {int(run['fluid_particles'][index]):8d} "
                      f"{run['in_walls'][index]:8.0f} {run['fastest'][index]:8.3f} {run['velocity_rms'][index]:9.5f} "
                      f"{run['centre'][index][up_axis]:12.6f} {run['highest'][index]:8.3f} "
                      f"{run['pressure_low'][index]:10.1f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    summary_parser = commands.add_parser("summary")
    summary_parser.add_argument("--series", required=True)
    summary_parser.add_argument("--out", required=True)
    summary_parser.add_argument("--time-step", type=float, default=0.0)
    summary_parser.add_argument("--up-axis", choices=("z", "y"), default=None)
    drop_parser = commands.add_parser("drop")
    drop_parser.add_argument("--series", required=True)
    drop_parser.add_argument("--out", required=True)
    drop_parser.add_argument("--time-step", type=float, required=True)
    drop_parser.add_argument("--radius", type=float, default=0.1)
    drop_parser.add_argument("--stretch-rate", type=float, default=10.0)
    drop_parser.add_argument("--rest-density", type=float, default=1000.0)
    table_parser = commands.add_parser("table")
    table_parser.add_argument("files", nargs="+")
    arguments = parser.parse_args()
    if arguments.command == "summary":
        return summary(arguments.series, arguments.out, arguments.time_step, arguments.up_axis)
    if arguments.command == "drop":
        return drop(arguments.series, arguments.out, arguments.time_step, arguments.radius, arguments.stretch_rate,
                    arguments.rest_density)
    return table(arguments.files)


if __name__ == "__main__":
    raise SystemExit(main())
