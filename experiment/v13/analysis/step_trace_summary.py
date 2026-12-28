"""step_trace_summary.py LABEL=DIR [LABEL=DIR ...] [--bin 500] [--time-step 3.8946e-5]

Per-step times of one-card runs recorded with --step-trace (DIR/steps_device.csv, host clock in ns), averaged over
bins of steps: the step period (start of phase A to the start of the next one), the first neighbour sweep
(correction + density, start of phase B to its end tick) and the second one (wall pressure extrapolation + force,
to the end of phase B). Prints a markdown table, the first label is the reference of the ratios.
"""
import argparse
import csv
import json
import sys

import numpy as np


def read_trace(directory: str) -> dict:
    columns: dict = {}
    with open(f"{directory}/steps_device.csv", newline="") as handle:
        reader = csv.DictReader(handle)
        wanted = ("step", "a_start", "a_end", "b_start", "b_correction_density_interior_end", "b_end", "c_start",
                  "c_end")
        rows = {name: [] for name in wanted}
        for row in reader:
            if row["sim"] != "0":
                continue
            for name in wanted:
                rows[name].append(float(row[name]) if row[name] != "" else np.nan)
    for name, values in rows.items():
        columns[name] = np.asarray(values, dtype=np.float64)
    return columns


def binned(values: np.ndarray, steps: np.ndarray, bin_size: int, step_count: int) -> np.ndarray:
    result = []
    for first in range(0, step_count, bin_size):
        chosen = (steps >= first) & (steps < first + bin_size) & np.isfinite(values)
        result.append(values[chosen].mean() if chosen.any() else np.nan)
    return np.asarray(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--bin", type=int, default=500)
    parser.add_argument("--time-step", type=float, required=True)
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()

    summary = {}
    for run in arguments.runs:
        label, directory = run.split("=", 1)
        trace = read_trace(directory)
        steps = trace["step"]
        period = np.diff(trace["a_start"]) * 1.0e-6                       # ms, belongs to the earlier step
        first_sweep = (trace["b_correction_density_interior_end"] - trace["b_start"]) * 1.0e-6
        second_sweep = (trace["b_end"] - trace["b_correction_density_interior_end"]) * 1.0e-6
        phase_a = (trace["a_end"] - trace["a_start"]) * 1.0e-6
        phase_c = (trace["c_end"] - trace["c_start"]) * 1.0e-6
        step_count = int(steps.max()) + 1
        summary[label] = {
            "steps": step_count,
            "seconds_from_periods": float(period.sum() * 1.0e-3),
            "period": binned(period, steps[:-1], arguments.bin, step_count),
            "first_sweep": binned(first_sweep, steps, arguments.bin, step_count),
            "second_sweep": binned(second_sweep, steps, arguments.bin, step_count),
            "phase_a": binned(phase_a, steps, arguments.bin, step_count),
            "phase_c": binned(phase_c, steps, arguments.bin, step_count),
            "mean": {"period": float(period.mean()), "first_sweep": float(np.nanmean(first_sweep)),
                     "second_sweep": float(np.nanmean(second_sweep)), "phase_a": float(np.nanmean(phase_a)),
                     "phase_c": float(np.nanmean(phase_c))},
            "first_100": {"period": float(period[10:110].mean()), "first_sweep": float(np.nanmean(first_sweep[10:110])),
                          "second_sweep": float(np.nanmean(second_sweep[10:110]))},
        }

    labels = list(summary)
    reference = labels[0]
    for label in labels:
        entry = summary[label]
        print(f"{label}: {entry['steps']} steps, {entry['seconds_from_periods']:.1f} s; mean per step (ms): "
              + ", ".join(f"{name} {value:.2f}" for name, value in entry["mean"].items())
              + "; steps 10-109: " + ", ".join(f"{name} {value:.2f}" for name, value in entry["first_100"].items()))
    header = "| steps | t (s) |" + "".join(f" {label}: period / sweep 1 / sweep 2 (ms) |" for label in labels)
    header += "".join(f" {label} / {reference}: period, sweep 1, sweep 2 |" for label in labels[1:])
    print(header)
    print("|" + "---|" * (2 + len(labels) + len(labels) - 1))
    bin_count = len(summary[reference]["period"])
    for index in range(bin_count):
        first = index * arguments.bin
        line = f"| {first} - {first + arguments.bin} | {first * arguments.time_step:.3f} - " \
               f"{(first + arguments.bin) * arguments.time_step:.3f} |"
        for label in labels:
            entry = summary[label]
            if index < len(entry["period"]):
                line += f" {entry['period'][index]:.2f} / {entry['first_sweep'][index]:.2f} / " \
                        f"{entry['second_sweep'][index]:.2f} |"
            else:
                line += " - |"
        for label in labels[1:]:
            entry = summary[label]
            base = summary[reference]
            if index < len(entry["period"]):
                line += f" {entry['period'][index] / base['period'][index]:.3f}, " \
                        f"{entry['first_sweep'][index] / base['first_sweep'][index]:.3f}, " \
                        f"{entry['second_sweep'][index] / base['second_sweep'][index]:.3f} |"
            else:
                line += " - |"
        print(line)
    if arguments.json:
        with open(arguments.json, "w") as handle:
            json.dump({label: {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                               for name, value in entry.items()} for label, entry in summary.items()}, handle, indent=1)


if __name__ == "__main__":
    sys.exit(main())
