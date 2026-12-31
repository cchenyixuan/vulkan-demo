"""spheric2_run_numbers.py - the numbers of one SPHERIC test 2 run that the comparison of scheme variants uses
(claude/free_surface_dam_break.md, section 8.8), in one JSON file per run.

    numbers   --run RUN_DIR --case CASE.yaml --experiment Experimental_data.csv [--out FILE.json]
    table     FILE.json [FILE.json ...] [--keys KEY ...]

RUN_DIR holds probes.npz (spheric2_probes.py reduce-ours), regions/ (crop-ours), series/ (the full states crop-ours
kept, one in ten) and run.log. The measured table is not in the repository (its licence is not stated).

From probes.npz and the measurement, with spheric2_probes.py table's definitions (the run on its own output times, the
measurement averaged over the same interval around each, 0 to 6 s):

    rms_H1 .. rms_H4 (m), rms_P1 .. rms_P8 (Pa)   root mean square difference to the measurement
    E_H      root mean square of the four height values / H0, H0 = 0.55 m (the initial depth)
    E_P      root mean square of rms_P1, P2, P3, P6, P7 / (rho0 g H0) = 5395.5 Pa
    E_edge   the same of rms_P4, P5, P8: the sensors two spacings (at 10 mm) from the box's upper front edge, whose
             sampling ball reaches round the edge
    arrival_H1 .. H3   first time the height passes 2 cm (s)
    peak_H2, peak_H3   largest height 0.8 to 3 s and its time; peak_H4: 3 to 5 s (the wave back in the reservoir)
    peak_H4_time_error  |time of the H4 peak - 3.83 s| (the measured peak, averaged over 40 ms)
    P1_impact          largest P1 before 1 s (Pa);  P4_mean_06_10: mean of P4 over 0.6 to 1.0 s;  P5_fill: mean of
                       the kernel fill at P5 over 0.6 to 1.0 s (1 = a half ball full of water), P5_wet its share of
                       outputs above the dry threshold over 0 to 6 s
    kinetic_05, _1, _2, _4   kinetic energy at 0.5, 1, 2, 4 s (J/kg)
    fastest, highest         over all outputs (every 10 ms)

From the kept full states (every 0.1 s from 0.01 s on), per fluid particle of the first state:

    energy_change_04   kinetic + potential + compression energy at the state nearest 0.4 s (0.41 s) minus that of
                       the first state (0.01 s); compression energy = p^2 / (2 rho0^2 c0^2)   (J/kg)
    above_1m           most water above 1.0 m, the rim of the real tank (litres = particles x spacing^3)
    in_walls           most particles deeper than half a spacing in a wall (free_surface_cases.SolidCells)

From regions/: edge_pressure_std = the standard deviation (Pa) of the pressures of the fluid particles within half a
kernel radius of the box's upper front edge (distance in the x-z plane, y inside the kept region), pooled over the
outputs before 0.61 s; edge_pressure_samples = how many.

From run.log: lost = particles missing at the end, overflow = voxel overflow count, seconds = wall time of the run."""
import argparse
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import free_surface_cases  # noqa: E402
import spheric2_probes  # noqa: E402

INITIAL_DEPTH = 0.55
PRESSURE_SCALE = spheric2_probes.REST_DENSITY * spheric2_probes.GRAVITY * INITIAL_DEPTH
ERROR_PRESSURES = ("P1", "P2", "P3", "P6", "P7")
EDGE_PRESSURES = ("P4", "P5", "P8")
MEASURED_H4_PEAK_TIME = 3.83
EDGE_END_TIME = 0.61
END_TIME = 6.0


def probe_numbers(run: dict, experiment: dict) -> dict:
    numbers = {}
    keep = run["time"] <= END_TIME
    times = run["time"][keep]
    half = 0.5 * float(np.median(np.diff(run["time"])))
    for name in spheric2_probes.HEIGHT_NAMES + spheric2_probes.PRESSURE_NAMES:
        measured = spheric2_probes.window_mean(experiment["Time"], experiment[name], times, half)
        numbers[f"rms_{name}"] = float(np.sqrt(np.mean((run[name][keep] - measured) ** 2)))
        numbers[f"mean_{name}"] = float(np.mean(run[name][keep] - measured))
    numbers["E_H"] = float(np.sqrt(np.mean([numbers[f"rms_{name}"] ** 2 for name in spheric2_probes.HEIGHT_NAMES]))
                           / INITIAL_DEPTH)
    numbers["E_P"] = float(np.sqrt(np.mean([numbers[f"rms_{name}"] ** 2 for name in ERROR_PRESSURES]))
                           / PRESSURE_SCALE)
    numbers["E_edge"] = float(np.sqrt(np.mean([numbers[f"rms_{name}"] ** 2 for name in EDGE_PRESSURES]))
                              / PRESSURE_SCALE)
    for name in ("H1", "H2", "H3"):
        numbers[f"arrival_{name}"] = spheric2_probes.first_crossing(run["time"], run[name], 0.02)
    for name, low, high in (("H2", 0.8, 3.0), ("H3", 0.8, 3.0), ("H4", 3.0, 5.0)):
        span = (run["time"] >= low) & (run["time"] <= high)
        if span.any():
            index = int(np.argmax(np.where(span, run[name], -1.0)))
            numbers[f"peak_{name}"] = float(run[name][index])
            numbers[f"peak_{name}_time"] = float(run["time"][index])
        else:
            numbers[f"peak_{name}"] = numbers[f"peak_{name}_time"] = float("nan")
    numbers["peak_H4_time_error"] = abs(numbers["peak_H4_time"] - MEASURED_H4_PEAK_TIME)
    numbers["P1_impact"] = float(run["P1"][run["time"] < 1.0].max())
    numbers["P1_arrival"] = spheric2_probes.first_crossing(run["time"], run["P1"], 500.0)
    window = (run["time"] >= 0.6) & (run["time"] < 1.0)
    numbers["P4_mean_06_10"] = float(run["P4"][window].mean()) if window.any() else float("nan")
    numbers["P5_fill"] = float(run["P5_fill"][window].mean()) if window.any() else float("nan")
    numbers["P5_wet"] = float(np.mean(run["P5_fill"][keep] >= spheric2_probes.FILL_DRY))
    complete = run["fluid_particles"] > 0
    for label, moment in (("05", 0.5), ("1", 1.0), ("2", 2.0), ("4", 4.0)):
        candidates = np.nonzero(complete & (np.abs(run["time"] - moment) < 0.006))[0]
        numbers[f"kinetic_{label}"] = (float(run["kinetic_energy"][candidates[0]]) if candidates.size
                                       else float("nan"))
    numbers["fastest"] = float(np.nanmax(run["fastest"]))
    numbers["highest"] = float(np.nanmax(run["highest"]))
    numbers["outputs"] = int(keep.sum())
    numbers["last_time"] = float(run["time"][-1])
    return numbers


def state_numbers(series: pathlib.Path, case: str) -> dict:
    import yaml
    spacing, time_step, origin, _, _ = spheric2_probes.our_case(case)
    speed_of_sound = float(yaml.safe_load(pathlib.Path(case).read_text(encoding="utf-8"))["physics"]["speed_of_sound"])
    files = free_surface_cases.state_files(str(series))
    if not files:
        return {"energy_change_04": float("nan"), "above_1m": float("nan"), "in_walls": float("nan"), "states": 0}
    times, energy, above, in_walls = [], [], [], []
    solid, first = None, None
    for path in files:
        state = free_surface_cases.read_state(path)
        fluid = state["fluid"]
        position = state["position"][fluid]
        if solid is None:
            solid = free_surface_cases.SolidCells(state["position"][~fluid], position, spacing, 2)
            first = position.shape[0]
        height = position[:, 2] - origin[2]
        kinetic = 0.5 * float(np.sum(state["velocity"][fluid] ** 2))
        potential = spheric2_probes.GRAVITY * float(height.sum())
        compression = float(np.sum(state["pressure"][fluid] ** 2)) / (
            2.0 * spheric2_probes.REST_DENSITY ** 2 * speed_of_sound ** 2)
        times.append(int(path.stem.split("_")[1]) * time_step)
        energy.append((kinetic + potential + compression) / first)
        above.append(float((height > 1.0).sum()) * spacing ** 3 * 1000.0)
        in_walls.append(int(solid.deeper_than_half_spacing(position).sum()))
    times = np.asarray(times)
    index = int(np.argmin(np.abs(times - 0.4)))
    return {"energy_first": energy[0], "energy_first_time": float(times[0]),
            "energy_change_04": (energy[index] - energy[0]) if abs(times[index] - 0.4) < 0.06 else float("nan"),
            "energy_change_04_time": float(times[index]),
            "above_1m": max(above), "in_walls": max(in_walls), "states": len(files)}


def edge_numbers(regions: pathlib.Path, case: str) -> dict:
    import yaml
    spacing, _, _, box_front, box_top = spheric2_probes.our_case(case)
    kernel_radius = float(yaml.safe_load(pathlib.Path(case).read_text(encoding="utf-8"))["physics"]["h"])
    samples = []
    for path in sorted(regions.glob("step_*.npz")):
        with np.load(path) as stored:
            if float(stored["time"]) >= EDGE_END_TIME:
                continue
            position = stored["position"]
            near = np.hypot(position[:, 0] - box_front, position[:, 2] - box_top) < 0.5 * kernel_radius
            near &= (position[:, 1] >= spheric2_probes.REGION_BOX[1][0]) & (
                position[:, 1] <= spheric2_probes.REGION_BOX[1][1])
            samples.append(stored["pressure"][near].astype(np.float64))
    pooled = np.concatenate(samples) if samples else np.zeros(0)
    return {"edge_pressure_std": float(pooled.std()) if pooled.size >= 50 else float("nan"),
            "edge_pressure_mean": float(pooled.mean()) if pooled.size >= 50 else float("nan"),
            "edge_pressure_samples": int(pooled.size)}


def log_numbers(log_path: pathlib.Path) -> dict:
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    final = re.search(r"final: total=([\d,]+) \(expected ([\d,]+)\) drift=(-?\d+).*?overflow_total=(\d+)", text)
    total = re.search(r"TOTAL: (\d+) steps in ([\d.]+)s", text)
    numbers = {"finished": final is not None}
    if final is not None:
        numbers["lost"] = -int(final.group(3))
        numbers["overflow"] = int(final.group(4))
    else:
        numbers["lost"] = numbers["overflow"] = float("nan")
    numbers["seconds"] = float(total.group(2)) if total else float("nan")
    # wall time per step with the state output in it: not a timing trial
    numbers["milliseconds_per_step"] = (1000.0 * float(total.group(2)) / int(total.group(1)) if total
                                        else float("nan"))
    return numbers


def numbers_of_run(run_directory: str, case: str, experiment_path: str) -> dict:
    run_path = pathlib.Path(run_directory)
    experiment = spheric2_probes.load_experiment(experiment_path)
    with np.load(run_path / "probes.npz") as stored:
        run = {name: stored[name] for name in stored.files}
    numbers = {"run": run_path.name, "spacing": float(run["spacing"])}
    numbers.update(probe_numbers(run, experiment))
    numbers.update(state_numbers(run_path / "series", case))
    numbers.update(edge_numbers(run_path / "regions", case))
    numbers.update(log_numbers(run_path / "run.log"))
    return numbers


def measured_numbers(experiment_path: str) -> dict:
    """The same peak and arrival numbers of the measurement (heights averaged over 40 ms, pressures over 10 ms)."""
    experiment = spheric2_probes.load_experiment(experiment_path)
    time_values = experiment["Time"]
    numbers = {"run": "measured"}
    for name in ("H1", "H2", "H3"):
        numbers[f"arrival_{name}"] = spheric2_probes.first_crossing(time_values, experiment[name], 0.02)
    for name, low, high in (("H2", 0.8, 3.0), ("H3", 0.8, 3.0), ("H4", 3.0, 5.0)):
        smooth = spheric2_probes.window_mean(time_values, experiment[name], time_values, 0.02)
        span = (time_values >= low) & (time_values <= high)
        index = int(np.argmax(np.where(span, smooth, -1.0)))
        numbers[f"peak_{name}"] = float(smooth[index])
        numbers[f"peak_{name}_time"] = float(time_values[index])
    smooth = spheric2_probes.window_mean(time_values, experiment["P1"], time_values, 0.005)
    numbers["P1_impact"] = float(smooth[time_values < 1.0].max())
    numbers["P1_arrival"] = spheric2_probes.first_crossing(time_values, smooth, 500.0)
    window = (time_values >= 0.6) & (time_values < 1.0)
    numbers["P4_mean_06_10"] = float(experiment["P4"][window].mean())
    return numbers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("numbers")
    one.add_argument("--run", required=True)
    one.add_argument("--case", required=True)
    one.add_argument("--experiment", required=True)
    one.add_argument("--out", default=None)
    listing = commands.add_parser("table")
    listing.add_argument("files", nargs="+")
    listing.add_argument("--keys", nargs="+", default=["E_H", "E_P", "E_edge", "peak_H4", "peak_H4_time", "peak_H2",
                                                       "kinetic_1", "energy_change_04", "edge_pressure_std",
                                                       "above_1m", "lost", "in_walls", "fastest", "overflow"])
    arguments = parser.parse_args()
    if arguments.command == "numbers":
        numbers = numbers_of_run(arguments.run, arguments.case, arguments.experiment)
        out = pathlib.Path(arguments.out) if arguments.out else pathlib.Path(arguments.run) / "numbers.json"
        out.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
        print(f"{out}: rms H4 / H1 / H2 / H3 "
              + " / ".join(f"{1000 * numbers['rms_' + name]:.0f}" for name in ("H4", "H1", "H2", "H3"))
              + f" mm, E_H {100 * numbers['E_H']:.2f} %, E_P {100 * numbers['E_P']:.2f} %, E_edge "
              f"{100 * numbers['E_edge']:.2f} %, H4 peak {numbers['peak_H4']:.3f} m at {numbers['peak_H4_time']:.2f} s, "
              f"lost {numbers['lost']}, in walls {numbers['in_walls']}, fastest {numbers['fastest']:.1f} m/s")
        return 0
    print(f"{'run':44s}" + "".join(f"{key[:17]:>18s}" for key in arguments.keys))
    for path in arguments.files:
        numbers = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        print(f"{numbers['run'][:43]:44s}" + "".join(f"{numbers.get(key, float('nan')):18.5g}" for key in arguments.keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
