"""spheric2_probe_sensitivity.py --regions DIR [DIR ...] --case CASE.yaml --experiment Experimental_data.csv

How much do the two readings that stand furthest from the measurement in SPHERIC test 2 depend on the way the
particles are sampled? From the cropped regions of runs (spheric2_probes.py crop-ours); nothing is rerun.

Pressure at the sensors P4, P5, P8 (two spacings from the box's upper front edge at 10 mm) and P1 for reference:
spheric2_probes.py takes the kernel-weighted mean of the fluid particles within 4 spacings of the sensor point (the
kernel radius), each particle's pressure moved to the sensor's height by the hydrostatic gradient. Here the same
with 4, 3, 2 and 1.5 spacings. Printed per radius: the mean over 0.6 to 1.0 s and the rms difference to the
measurement over 0 to 6 s.

Water height at H2: spheric2_probes.py takes the fluid volume standing over the probe per unit area (a column of
3 cm radius, kernel-weighted). Here also the height of the water that is connected to the floor in that column: the
column is cut into slices one spacing thick, a slice is wet when it holds at least half the particles of the rest
lattice, and the reading is the top of the unbroken run of wet slices from the floor (spray and overturning water
above a gap are left out). Printed: the peak 0.8 to 3 s and its time, the rms difference over 0 to 6 s, for both."""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import spheric2_probes  # noqa: E402

RADII_IN_SPACINGS = (4.0, 3.0, 2.0, 1.5)
PRESSURE_SENSORS = ("P1", "P4", "P5", "P8")
WET_FRACTION = 0.5


def sensor_pressure(position: np.ndarray, pressure: np.ndarray, point: tuple, radius: float, spacing: float) -> float:
    fill, reading = spheric2_probes.sensor_reading(position, pressure, point, radius, spacing)
    return reading if fill >= spheric2_probes.FILL_DRY else 0.0


def column_heights(position: np.ndarray, probe_x: float, spacing: float) -> tuple:
    """(volume per unit area, top of the water connected to the floor) in the column over a height probe."""
    column, weight = spheric2_probes.column_weights(position, probe_x)
    volume_height = float(weight.sum()) * spacing ** 3
    slices = np.floor(position[column, 2] / spacing).astype(np.int64)
    slices = slices[slices >= 0]
    counts = np.bincount(slices, minlength=1) if slices.size else np.zeros(1, dtype=np.int64)
    full = np.pi * spheric2_probes.HEIGHT_RADIUS ** 2 / spacing ** 2
    wet = counts >= WET_FRACTION * full
    dry = np.flatnonzero(~wet)
    connected_height = (int(dry[0]) if dry.size else int(wet.size)) * spacing
    return volume_height, connected_height


def rms_and_peak(times: np.ndarray, values: np.ndarray, experiment: dict, name: str, low: float, high: float):
    keep = times <= 6.0
    half = 0.5 * float(np.median(np.diff(times)))
    measured = spheric2_probes.window_mean(experiment["Time"], experiment[name], times[keep], half)
    rms = float(np.sqrt(np.mean((values[keep] - measured) ** 2)))
    span = (times >= low) & (times <= high)
    index = int(np.argmax(np.where(span, values, -np.inf)))
    return rms, float(values[index]), float(times[index])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--regions", nargs="+", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--experiment", required=True)
    arguments = parser.parse_args()
    spacing, _, _, box_front, box_top = spheric2_probes.our_case(arguments.case)
    sensors = spheric2_probes.sensor_points(box_front, box_top, 0.0)
    experiment = spheric2_probes.load_experiment(arguments.experiment)
    window = (experiment["Time"] >= 0.6) & (experiment["Time"] < 1.0)
    print(f"spacing {1000 * spacing:g} mm; measured: mean 0.6-1.0 s (Pa) "
          + ", ".join(f"{name} {experiment[name][window].mean():.0f}" for name in PRESSURE_SENSORS))
    for directory in arguments.regions:
        times, heights = [], {"volume": [], "connected": []}
        pressures = {(name, factor): [] for name in PRESSURE_SENSORS for factor in RADII_IN_SPACINGS}
        for path in sorted(pathlib.Path(directory).glob("step_*.npz")):
            with np.load(path) as stored:
                position = stored["position"].astype(np.float64)
                pressure = stored["pressure"].astype(np.float64)
                times.append(float(stored["time"]))
            for name in PRESSURE_SENSORS:
                for factor in RADII_IN_SPACINGS:
                    pressures[(name, factor)].append(sensor_pressure(position, pressure, sensors[name],
                                                                     factor * spacing, spacing))
            volume_height, connected_height = column_heights(position, spheric2_probes.HEIGHT_PROBES["H2"], spacing)
            heights["volume"].append(volume_height)
            heights["connected"].append(connected_height)
        times = np.asarray(times)
        label = "/".join(pathlib.Path(directory).parts[-3:-1])
        print(f"\n{label}: {len(times)} outputs")
        early = (times >= 0.6) & (times < 1.0)
        for name in PRESSURE_SENSORS:
            line = f"  {name}: mean 0.6-1.0 s / rms 0-6 s (Pa) by sampling radius"
            for factor in RADII_IN_SPACINGS:
                values = np.asarray(pressures[(name, factor)])
                rms, _, _ = rms_and_peak(times, values, experiment, name, 0.0, 6.0)
                line += f" | {factor:g} dx: {values[early].mean():6.0f} / {rms:5.0f}"
            print(line)
        for kind in ("volume", "connected"):
            rms, peak, when = rms_and_peak(times, np.asarray(heights[kind]), experiment, "H2", 0.8, 3.0)
            print(f"  H2, {kind:9s}: peak 0.8-3 s {peak:.3f} m at {when:.2f} s, rms 0-6 s {1000 * rms:.0f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
