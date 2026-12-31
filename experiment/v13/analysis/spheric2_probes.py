"""spheric2_probes.py - SPHERIC benchmark test 2 (the dam break of Kleefsman et al. 2005 with the box): the water
heights at the probes H1-H4 and the pressures at the sensors P1-P8, with one definition for this solver and for
DualSPHysics, against the measurement (test_case_2_exp_data.xls of spheric-sph.org, exported to CSV).

    crop-ours             --series DIR --case CASE.yaml --out DIR2 [--follow RUN_LOG] [--keep-every N]
    reduce-ours           --regions DIR2 --case CASE.yaml --out FILE.npz
    reduce-dualsphysics   --data-dir DIR --spacing DP --partvtk PartVTK.exe --out FILE.npz [--strip-only]
    table                --experiment Experimental_data.csv --runs LABEL=FILE.npz [LABEL=FILE.npz ...]
    figure                --experiment Experimental_data.csv --runs LABEL=FILE.npz [...] --out PREFIX

Frame: x from the back wall of the reservoir (the published drawing mirrored), y from a side wall, z from the floor.

    heights     H4 x = 0.582 (in the reservoir), H1 1.732, H2 2.228 (0.17 m before the box), H3 2.724 (behind the
                box), all on the centre line y = 0.5. The names are those of the columns of the measured table: its
                H1 is reached by the water at 0.19 s, H2 at 0.36 s and H3 at 0.92 s, so H1 is the probe 0.5 m from
                the dam and H3 the one behind the box. The drawing of the test description has the labels H1 and H3
                the other way round. height = the fluid volume standing over the probe per unit area: the sum over
                the particles of spacing^3 x W2(horizontal distance to the probe), W2 the two-dimensional Wendland
                C2 kernel of radius 3 cm. It is what a wire probe reads when the water is in one piece, and no more
                than the water that is there when it is not. (Counting the particles in a square column of 4 cm
                was tried first: with lattice rows on the edge of the column the count jumps by a quarter.)
                top = the highest particle within that radius.
    pressures   P1-P4 on the face of the box towards the reservoir, 0.021, 0.061, 0.101 and 0.141 m above the floor;
                P5-P8 on its top, 0.021, 0.061, 0.101 and 0.141 m behind the front edge; 0.0255 m off the centre
                line. pressure = the kernel-weighted mean (Wendland C2, radius 4 spacings: the kernel radius of both
                codes) over the fluid particles around the sensor point on the face, each particle's pressure moved
                to the sensor's height by the hydrostatic gradient, p + rho0 g (z - z_sensor). fill = the kernel sum
                there relative to a half ball full of water; below FILL_DRY (0.05) the sensor counts as dry,
                pressure 0. DualSPHysics' dynamic boundary particles keep the water 1 to 2 spacings off the wall,
                so its fill is 0.1 to 0.35 under water where ours is near 1; the threshold is set below that. (A
                ball of fixed 3 cm was tried first and held too few of its particles.)

The box and the walls are where each code puts them: ours on the lattice (faces on whole spacings), DualSPHysics'
boundary particles on its lattice with the face taken half a spacing outside them (as for the tank walls in
dam_global_series.py). The pressure of a DualSPHysics particle is the Tait pressure of its density with the run's
Cs0 (read from Run.out).

crop-ours turns every state file of a run (--dump-state-series) into a small file DIR2/step_<n>.npz with the fluid
particles around the probes and the box (the regions DualSPHysics is told to write, spheric2_dualsphysics_case.py)
and the whole-tank numbers (fluid particles, kinetic energy, highest particle). With --follow RUN_LOG it does so
while the run goes on and deletes each state file afterwards unless its number in the series is a multiple of
--keep-every (default 10): 600 states of a run are tens of GB. A state counts as complete when a later one exists
or when RUN_LOG holds the run's last line. reduce-ours then needs the small files only, so the probe definitions
can change without a new run."""
import argparse
import csv
import pathlib
import re
import subprocess
import tempfile
import time

import numpy as np

REST_DENSITY = 1000.0
GRAVITY = 9.81
POLYTROPIC_POWER = 7.0
HEIGHT_PROBES = {"H1": 1.732, "H2": 2.228, "H3": 2.724, "H4": 0.582}
CENTRE_LINE = 0.5
HEIGHT_RADIUS = 0.03
BOX_FRONT = 2.3955
BOX_TOP = 0.161
SENSOR_OFFSETS = (0.021, 0.061, 0.101, 0.141)
SENSOR_SIDE = 0.0255
SENSOR_RADIUS_SPACINGS = 4.0
FILL_DRY = 0.05
HEIGHT_NAMES = tuple(HEIGHT_PROBES)
PRESSURE_NAMES = tuple(f"P{index}" for index in range(1, 9))
# the regions kept by crop-ours and written by DualSPHysics (spheric2_dualsphysics_case.py)
REGION_COLUMN = (0.05, 0.06)                              # half widths in x and y around a height probe
REGION_BOX = ((2.30, 2.62), (0.40, 0.60), 0.27)           # x range, y range, top


def sensor_points(box_front: float, box_top: float, floor: float) -> dict:
    points = {}
    for index, offset in enumerate(SENSOR_OFFSETS):
        points[f"P{index + 1}"] = (box_front, CENTRE_LINE - SENSOR_SIDE, floor + offset)
        points[f"P{index + 5}"] = (box_front + offset, CENTRE_LINE + SENSOR_SIDE, box_top)
    return points


def in_regions(position: np.ndarray) -> np.ndarray:
    keep = ((position[:, 0] >= REGION_BOX[0][0]) & (position[:, 0] <= REGION_BOX[0][1])
            & (position[:, 1] >= REGION_BOX[1][0]) & (position[:, 1] <= REGION_BOX[1][1])
            & (position[:, 2] <= REGION_BOX[2]))
    near_centre = np.abs(position[:, 1] - CENTRE_LINE) <= REGION_COLUMN[1]
    for x in HEIGHT_PROBES.values():
        keep |= near_centre & (np.abs(position[:, 0] - x) <= REGION_COLUMN[0])
    return keep


def column_weights(position: np.ndarray, probe_x: float) -> tuple:
    """The particles in the column over a height probe (mask) and their kernel weights per unit area."""
    ratio = np.hypot(position[:, 0] - probe_x, position[:, 1] - CENTRE_LINE) / HEIGHT_RADIUS
    column = ratio < 1.0
    weight = 7.0 / (np.pi * HEIGHT_RADIUS ** 2) * (1.0 - ratio[column]) ** 4 * (1.0 + 4.0 * ratio[column])
    return column, weight


def sensor_reading(position: np.ndarray, pressure: np.ndarray, point: tuple, radius: float, spacing: float) -> tuple:
    """(fill, pressure) of a sensor point: the kernel-weighted mean over the fluid particles within radius, each
    particle's pressure moved to the sensor's height by the hydrostatic gradient; fill = the kernel sum against
    that of a half space of the rest lattice."""
    normalisation = 21.0 / (2.0 * np.pi * radius ** 3)
    ratio = np.linalg.norm(position - np.asarray(point), axis=1) / radius
    inside = ratio < 1.0
    weight = normalisation * (1.0 - ratio[inside]) ** 4 * (1.0 + 4.0 * ratio[inside])
    weight_sum = float(weight.sum())
    at_sensor = pressure[inside] + REST_DENSITY * GRAVITY * (position[inside, 2] - point[2])
    return weight_sum * spacing ** 3 / 0.5, float((weight * at_sensor).sum() / weight_sum) if weight_sum > 0.0 else 0.0


def frame_probes(position: np.ndarray, pressure: np.ndarray, spacing: float, sensors: dict) -> dict:
    result = {}
    for name, x in HEIGHT_PROBES.items():
        column, weight = column_weights(position, x)
        result[name] = float(weight.sum()) * spacing ** 3
        result[f"{name}_top"] = float(position[column, 2].max()) if column.any() else 0.0
    for name, point in sensors.items():
        result[f"{name}_fill"], result[f"{name}_raw"] = sensor_reading(position, pressure, point,
                                                                        SENSOR_RADIUS_SPACINGS * spacing, spacing)
        result[name] = result[f"{name}_raw"] if result[f"{name}_fill"] >= FILL_DRY else 0.0
    return result


def collect(frames, spacing: float, sensors: dict, out: str) -> int:
    """frames: (time, positions, pressures, whole-tank numbers) with the particles of the probe regions."""
    rows = {}
    for time_value, position, pressure, whole in frames:
        values = frame_probes(position, pressure, spacing, sensors)
        values["time"] = time_value
        values.update(whole)
        for name, value in values.items():
            rows.setdefault(name, []).append(value)
        if len(rows["time"]) % 50 == 1:
            print(f"  t = {time_value:.3f} s: H2 {values['H2']:.3f} m, P1 {values['P1']:.0f} Pa", flush=True)
    np.savez_compressed(out, spacing=np.float64(spacing),
                        sensors=np.array([sensors[name] for name in PRESSURE_NAMES]),
                        **{name: np.asarray(column) for name, column in rows.items()})
    print(f"[spheric2] {len(rows['time'])} frames -> {out}", flush=True)
    return 0


def whole_tank(position: np.ndarray, velocity: np.ndarray) -> dict:
    """The numbers of a frame that holds every fluid particle."""
    return {"fluid_particles": position.shape[0],
            "kinetic_energy": 0.5 * float(np.sum(np.asarray(velocity, dtype=np.float64) ** 2, axis=1).mean()),
            "highest": float(position[:, 2].max()),
            "fastest": float(np.sqrt(np.sum(np.asarray(velocity, dtype=np.float64) ** 2, axis=1).max()))}


NO_WHOLE_TANK = {"fluid_particles": 0, "kinetic_energy": float("nan"), "highest": float("nan"),
                 "fastest": float("nan")}


def our_case(case: str):
    import yaml
    case_path = pathlib.Path(case)
    physics = yaml.safe_load(case_path.read_text(encoding="utf-8"))["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])
    wall = np.asarray(np.load(case_path.parent / "wall.npy", mmap_mode="r")[:, 0:3], dtype=np.float64)
    origin = wall.min(axis=0) + 3.5 * spacing                    # 4 wall layers: the inner faces of the tank
    box = wall[(wall[:, 2] > origin[2]) & (wall[:, 0] > origin[0] + 1.5) & (wall[:, 0] < origin[0] + 3.0)
               & (wall[:, 1] > origin[1] + 0.1) & (wall[:, 1] < origin[1] + 0.9)] - origin
    box_front = float(box[:, 0].min()) - 0.5 * spacing
    box_top = float(box[:, 2].max()) + 0.5 * spacing
    return spacing, time_step, origin, box_front, box_top


def crop_ours(arguments) -> int:
    spacing, time_step, origin, _, _ = our_case(arguments.case)
    series, out = pathlib.Path(arguments.series), pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(arguments.follow) if arguments.follow else None

    def run_finished() -> bool:
        return log_path is None or (log_path.exists() and "TOTAL" in log_path.read_text(errors="replace"))

    done, kept = set(), 0
    while True:
        finished = run_finished()
        ready = [path for path in sorted(series.glob("step_*.npz")) if path not in done]
        if not finished:
            ready = ready[:-1]                           # the newest file may still be written
        for path in ready:
            with np.load(path) as stored:
                fluid = stored["material"] == 0
                position = stored["position"][fluid].astype(np.float64) - origin
                velocity = stored["velocity"][fluid]
                keep = in_regions(position)
                step = int(path.stem.split("_")[1])
                np.savez(out / path.name, time=np.float64(step * time_step),
                         position=position[keep].astype(np.float32), velocity=velocity[keep],
                         pressure=stored["pressure"][fluid][keep], density=stored["density"][fluid][keep],
                         **whole_tank(position, velocity))
            done.add(path)
            if log_path is not None and (len(done) - 1) % arguments.keep_every != 0:
                path.unlink()
            else:
                kept += 1
            if len(done) % 50 == 1:
                print(f"  step {step}: {int(fluid.sum()):,} fluid particles, {int(keep.sum()):,} in the probe regions",
                      flush=True)
        if finished and not ready:
            break
        if not ready:
            time.sleep(2.0)
    print(f"[spheric2] {len(done)} states cropped into {out}, {kept} states kept in {series}", flush=True)
    return 0


def reduce_ours(arguments) -> int:
    spacing, time_step, _, box_front, box_top = our_case(arguments.case)
    sensors = sensor_points(box_front, box_top, 0.0)
    print(f"[spheric2] ours: spacing {spacing:g} m, box front {box_front:.4f} m, top {box_top:.4f} m, "
          f"dt {time_step:.4e} s", flush=True)

    def frames():
        for path in sorted(pathlib.Path(arguments.regions).glob("step_*.npz")):
            with np.load(path) as stored:
                yield (float(stored["time"]), stored["position"].astype(np.float64),
                       stored["pressure"].astype(np.float64),
                       {name: stored[name][()] for name in NO_WHOLE_TANK})

    return collect(frames(), spacing, sensors, arguments.out)


def partvtk_table(partvtk: str, data_directory: pathlib.Path, part: int, selection: list, variables: str):
    with tempfile.TemporaryDirectory(prefix="spheric2_part_") as scratch:
        prefix = pathlib.Path(scratch) / "particles"
        completed = subprocess.run([partvtk, "-dirdata", str(data_directory), "-savecsv", str(prefix), *selection,
                                    f"-vars:-all{variables}", f"-first:{part}", f"-last:{part}"],
                                   capture_output=True, text=True)
        csv_path = pathlib.Path(scratch) / f"particles_{part:04d}.csv"
        if completed.returncode != 0 or not csv_path.exists():
            raise RuntimeError(f"PartVTK failed for part {part}: {completed.stdout[-300:]}")
        with open(csv_path, encoding="utf-8", errors="replace") as handle:
            handle.readline()
            time_value = float(handle.readline().split(";")[0])
            handle.readline()
            header = [name.strip() for name in handle.readline().split(";")]
        wanted = [0, 1, 2] + [header.index(name) for name in ("Vel.x [m/s]", "Vel.y [m/s]", "Vel.z [m/s]",
                                                                "Rhop [kg/m^3]") if name in header]
        table = np.atleast_2d(np.loadtxt(csv_path, delimiter=";", skiprows=4, usecols=wanted))
    return time_value, table


def reduce_dualsphysics(arguments) -> int:
    data_directory = pathlib.Path(arguments.data_dir)
    spacing = arguments.spacing
    run_log = (data_directory.parent / "Run.out").read_text(encoding="utf-8", errors="replace")
    speed_of_sound = float(re.search(r"^Cs0=([0-9.eE+-]+)", run_log, flags=re.MULTILINE).group(1))
    eos_constant = speed_of_sound ** 2 * REST_DENSITY / POLYTROPIC_POWER
    parts = sorted(int(path.stem.split("_")[1]) for path in data_directory.glob("Part_????.bi4"))
    # the box: the boundary particles standing on the floor away from the tank walls (part 0 holds every particle)
    _, bound = partvtk_table(arguments.partvtk, data_directory, 0, ["-onlytype:-all,+bound"], "")
    box = bound[(bound[:, 0] > 1.5) & (bound[:, 0] < 3.0) & (bound[:, 1] > 0.1) & (bound[:, 1] < 0.9)
                & (bound[:, 2] > 0.5 * spacing)]
    box_front = float(box[:, 0].min()) - 0.5 * spacing
    box_top = float(box[:, 2].max()) + 0.5 * spacing
    sensors = sensor_points(box_front, box_top, 0.5 * spacing)
    print(f"[spheric2] {data_directory}: Cs0 = {speed_of_sound:.5f} m/s, {len(parts)} parts, box front "
          f"{box_front:.4f} m, top {box_top:.4f} m", flush=True)

    selection = ["-onlytype:-all,+fluid"]
    if arguments.strip_only:
        # the strip of the tank that holds every probe region: a fifth of the particles of a full part
        selection.append("-onlypos:0.5:0.39:-1:2.8:0.61:5")

    def frames():
        all_particles = None
        for part in parts:
            time_value, table = partvtk_table(arguments.partvtk, data_directory, part, selection, ",+vel,+rhop")
            pressure = eos_constant * ((table[:, 6] / REST_DENSITY) ** POLYTROPIC_POWER - 1.0)
            if all_particles is None:
                all_particles = table.shape[0]
            # only every tenth part holds every particle (the output filter of the case)
            whole = (whole_tank(table[:, 0:3], table[:, 3:6])
                     if table.shape[0] > 0.5 * all_particles and not arguments.strip_only else NO_WHOLE_TANK)
            keep = in_regions(table[:, 0:3])
            yield time_value, table[keep, 0:3], pressure[keep], whole

    return collect(frames(), spacing, sensors, arguments.out)


def load_experiment(path: str) -> dict:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header = [name.split(" (")[0].strip() for name in rows[0]]
    table = np.array([[float(value) if value != "" else np.nan for value in row] for row in rows[1:]])
    return {name: table[:, index] for index, name in enumerate(header) if name}


def load_runs(items) -> list:
    runs = []
    for item in items:
        label, path = item.split("=", 1)
        with np.load(path) as stored:
            runs.append((label, {name: stored[name] for name in stored.files}))
    return runs


def window_mean(time_values: np.ndarray, values: np.ndarray, centres: np.ndarray, half_width: float) -> np.ndarray:
    """Mean of a densely sampled signal over [centre - half_width, centre + half_width] for every centre."""
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    low = np.searchsorted(time_values, centres - half_width, side="left")
    high = np.searchsorted(time_values, centres + half_width, side="right")
    count = np.maximum(high - low, 1)
    return (cumulative[high] - cumulative[low]) / count


def first_crossing(time_values: np.ndarray, values: np.ndarray, level: float) -> float:
    above = np.nonzero(values > level)[0]
    return float(time_values[above[0]]) if above.size else float("nan")


def table(arguments) -> int:
    experiment = load_experiment(arguments.experiment)
    runs = load_runs(arguments.runs)
    end = arguments.end
    labels = ["measured"] + [label for label, _ in runs]
    width = max(16, max(len(label) for label in labels) + 2)

    def sampled(name: str):
        """Every run on its own output times; the measurement averaged over the same interval around them."""
        out = []
        for label, run in runs:
            keep = run["time"] <= end
            times = run["time"][keep]
            half = 0.5 * float(np.median(np.diff(run["time"])))
            measured = window_mean(experiment["Time"], experiment[name], times, half)
            out.append((label, times, run[name][keep], measured))
        return out

    print(f"SPHERIC test 2, 0 to {end:g} s. Measurement: {len(experiment['Time'])} samples to "
          f"{experiment['Time'][-1]:.2f} s.")
    for label, run in runs:
        steps = np.diff(run["time"])
        print(f"  {label}: {len(run['time'])} outputs every {1000 * np.median(steps):.2f} ms, spacing "
              f"{1000 * float(run['spacing']):g} mm, fluid particles {int(run['fluid_particles'].max()):,} at the "
              f"start; highest particle {np.nanmax(run['highest']):.2f} m, fastest {np.nanmax(run['fastest']):.1f} m/s")

    print("\nWater heights: rms difference to the measurement (mm) / mean difference (mm, + = too high)")
    print(f"{'':10s}" + "".join(f"{label:>{width}s}" for label in labels[1:]))
    for name in HEIGHT_NAMES:
        line = f"{name:10s}"
        for label, times, values, measured in sampled(name):
            line += f"{1000 * np.sqrt(np.mean((values - measured) ** 2)):>{width - 9}.1f} /{1000 * np.mean(values - measured):+7.1f}"
        print(line)

    print("\nArrival of the water (s): first time the height passes 2 cm (H4: falls below 0.45 m)")
    print(f"{'':10s}" + "".join(f"{label:>{width}s}" for label in labels))
    for name in HEIGHT_NAMES:
        if name == "H4":
            line = f"{name:10s}{first_crossing(experiment['Time'], -experiment[name], -0.45):>{width}.3f}"
            line += "".join(f"{first_crossing(run['time'], -run[name], -0.45):>{width}.3f}" for _, run in runs)
        else:
            line = f"{name:10s}{first_crossing(experiment['Time'], experiment[name], 0.02):>{width}.3f}"
            line += "".join(f"{first_crossing(run['time'], run[name], 0.02):>{width}.3f}" for _, run in runs)
        print(line)

    windows = [(0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    print("\nWater heights: mean over time windows (m)")
    print(f"{'':12s}" + "".join(f"{label:>{width}s}" for label in labels))
    for name in HEIGHT_NAMES:
        print(f"{name}")
        for low, high in windows:
            if high > end:
                continue
            inside = (experiment["Time"] >= low) & (experiment["Time"] < high)
            line = f"  {low:.1f}-{high:.1f} s{experiment[name][inside].mean():>{width}.3f}"
            for _, run in runs:
                inside_run = (run["time"] >= low) & (run["time"] < high)
                line += f"{run[name][inside_run].mean():>{width}.3f}"
            print(line)

    print("\nLargest height in a time span (m) and its time (s); the measurement averaged over 40 ms. H2 and H3 "
          "0.8-3 s: the water thrown back by the box and by the end wall; H4 3-5 s, H1 3.5-5.5 s, H2 3.5-6 s: the "
          "wave coming back from the reservoir")
    print(f"{'':16s}" + "".join(f"{label:>{width}s}" for label in labels))
    for name, low, high in (("H2", 0.8, 3.0), ("H3", 0.8, 3.0), ("H4", 3.0, 5.0), ("H1", 3.5, 5.5), ("H2", 3.5, 6.0)):
        if high > end:
            continue
        span = (experiment["Time"] >= low) & (experiment["Time"] <= high)
        smooth = window_mean(experiment["Time"], experiment[name], experiment["Time"], 0.02)
        index = np.argmax(np.where(span, smooth, -1.0))
        line = f"{name} {low:g}-{high:g} s".ljust(16) + f"{smooth[index]:>{width - 8}.3f} at {experiment['Time'][index]:.2f}"
        for _, run in runs:
            span_run = (run["time"] >= low) & (run["time"] <= high)
            index = np.argmax(np.where(span_run, run[name], -1.0))
            line += f"{run[name][index]:>{width - 8}.3f} at {run['time'][index]:.2f}"
        print(line)

    print("\nPressures: rms difference to the measurement (Pa) / mean difference (Pa)")
    print(f"{'':10s}" + "".join(f"{label:>{width}s}" for label in labels[1:]))
    for name in PRESSURE_NAMES:
        line = f"{name:10s}"
        for label, times, values, measured in sampled(name):
            line += f"{np.sqrt(np.mean((values - measured) ** 2)):>{width - 9}.0f} /{np.mean(values - measured):+7.0f}"
        print(line)

    print("\nPressures: first time above 500 Pa (s) | largest value (Pa; the measurement averaged over the first "
          "run's output interval) | mean 0.6-1.0 s | mean 1.0-2.0 s | mean 2.0-4.0 s (Pa) | share of the outputs "
          "with the sensor wet")
    half = 0.5 * float(np.median(np.diff(runs[0][1]["time"]))) if runs else 0.005
    spans = ((0.6, 1.0), (1.0, 2.0), (2.0, 4.0))
    for name in PRESSURE_NAMES:
        smooth = window_mean(experiment["Time"], experiment[name], experiment["Time"], half)
        inside = experiment["Time"] <= end
        means = "".join(f"{experiment[name][(experiment['Time'] >= low) & (experiment['Time'] < high)].mean():8.0f} |"
                        for low, high in spans)
        print(f"{name}")
        print(f"  {'measured':{width}s}{first_crossing(experiment['Time'], smooth, 500.0):8.3f} |"
              f"{smooth[inside].max():8.0f} |{means}")
        for label, run in runs:
            inside_run = run["time"] <= end
            means = "".join(f"{run[name][(run['time'] >= low) & (run['time'] < high)].mean():8.0f} |"
                            for low, high in spans)
            wet = np.mean(run[f"{name}_fill"][inside_run] >= FILL_DRY)
            print(f"  {label:{width}s}{first_crossing(run['time'], run[name], 500.0):8.3f} |"
                  f"{run[name][inside_run].max():8.0f} |{means}{wet:6.2f}")

    print("\nFluid particles left / kinetic energy (J/kg) at 0.5, 1, 2, 4, 6 s (outputs holding every particle)")
    for label, run in runs:
        complete = run["fluid_particles"] > 0
        line = f"  {label:{width}s}"
        for moment in (0.5, 1.0, 2.0, 4.0, 6.0):
            candidates = np.nonzero(complete & (np.abs(run["time"] - moment) < 0.06))[0]
            if candidates.size:
                index = candidates[np.argmin(np.abs(run["time"][candidates] - moment))]
                line += f"  {int(run['fluid_particles'][index]):,} / {run['kinetic_energy'][index]:.4f}"
            else:
                line += "  -"
        print(line)
    return 0


COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
DASHES = ("-", "-", "--", "-.", ":", "-")          # the colours of the third and fourth line are close for some eyes


def figure(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    experiment = load_experiment(arguments.experiment)
    runs = load_runs(arguments.runs)
    end = arguments.end
    inside = experiment["Time"] <= end
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.6})
    for group, names, unit, scale in (("heights", ("H4", "H1", "H2", "H3"), "water height (m)", 1.0),
                                      ("pressures", PRESSURE_NAMES, "pressure (kPa)", 1.0e-3)):
        rows = len(names) // 2
        figure_handle, axes = plt.subplots(rows, 2, figsize=(11.0, 2.6 * rows), sharex=True, constrained_layout=True)
        for axis, name in zip(axes.T.ravel() if group == "pressures" else axes.ravel(), names):
            axis.plot(experiment["Time"][inside], scale * experiment[name][inside], color="#222222", linewidth=1.0,
                      label="measured (MARIN)")
            for (label, run), colour, dashes in zip(runs, COLOURS, DASHES):
                keep = run["time"] <= end
                axis.plot(run["time"][keep], scale * run[name][keep], color=colour, linewidth=1.2, linestyle=dashes,
                          label=label)
            axis.set_title(name, loc="left", fontsize=9, fontweight="bold")
            axis.set_ylabel(unit)
            axis.set_xlim(0.0, end)
        for axis in axes[-1]:
            axis.set_xlabel("time (s)")
        axes.ravel()[0].legend(frameon=False, fontsize=8)
        for suffix in ("png", "pdf"):
            figure_handle.savefig(f"{arguments.out}_{group}.{suffix}", dpi=160)
        plt.close(figure_handle)
        print(f"[spheric2] {arguments.out}_{group}.png / .pdf")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    crop = commands.add_parser("crop-ours")
    crop.add_argument("--series", required=True)
    crop.add_argument("--case", required=True)
    crop.add_argument("--out", required=True)
    crop.add_argument("--follow", default=None, metavar="RUN_LOG")
    crop.add_argument("--keep-every", type=int, default=10)
    ours = commands.add_parser("reduce-ours")
    ours.add_argument("--regions", required=True)
    ours.add_argument("--case", required=True)
    ours.add_argument("--out", required=True)
    other = commands.add_parser("reduce-dualsphysics")
    other.add_argument("--data-dir", required=True)
    other.add_argument("--spacing", type=float, required=True)
    other.add_argument("--partvtk", required=True)
    other.add_argument("--out", required=True)
    other.add_argument("--strip-only", action="store_true",
                       help="read only the strip of the tank around the probes from every part (faster for runs of "
                            "millions of particles); the whole-tank numbers are then left out")
    for name in ("table", "figure"):
        sub = commands.add_parser(name)
        sub.add_argument("--experiment", required=True)
        sub.add_argument("--runs", nargs="+", required=True, metavar="LABEL=FILE.npz")
        sub.add_argument("--end", type=float, default=6.0)
        if name == "figure":
            sub.add_argument("--out", required=True)
    arguments = parser.parse_args()
    return {"crop-ours": crop_ours, "reduce-ours": reduce_ours, "reduce-dualsphysics": reduce_dualsphysics,
            "table": table, "figure": figure}[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
