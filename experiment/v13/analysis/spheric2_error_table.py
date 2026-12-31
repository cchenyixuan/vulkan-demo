"""spheric2_error_table.py --experiment Experimental_data.csv --groups LABEL=FILE[,FILE...] [LABEL=...] [--markdown]

The error table of SPHERIC test 2 for groups of runs side by side (claude/free_surface_dam_break.md, section 8.8):
every number of spheric2_run_numbers.py as the mean over the group's runs, with the runs' lowest and highest value
when the group holds more than one. FILE is a run's numbers.json (free_surface_ablation_runs.py, or
spheric2_run_numbers.py numbers) or a probes.npz (DualSPHysics' reduced output: the gauge and sensor numbers only).
The first column is the measurement where it has the number."""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import spheric2_probes  # noqa: E402
import spheric2_run_numbers  # noqa: E402

ROWS = (
    [(f"rms_{name}", f"{name} rms difference (mm)", 1000.0, "{:.0f}") for name in ("H4", "H1", "H2", "H3")]
    + [(f"rms_{name}", f"{name} rms difference (Pa)", 1.0, "{:.0f}") for name in spheric2_probes.PRESSURE_NAMES]
    + [("E_H", "E_H (% of H0)", 100.0, "{:.2f}"), ("E_P", "E_P (% of rho g H0)", 100.0, "{:.2f}"),
       ("E_edge", "E_edge (% of rho g H0)", 100.0, "{:.1f}"),
       ("arrival_H1", "water at H1 (s)", 1.0, "{:.3f}"), ("arrival_H2", "water at H2 (s)", 1.0, "{:.3f}"),
       ("arrival_H3", "water at H3 (s)", 1.0, "{:.3f}"),
       ("peak_H2", "H2 peak 0.8-3 s (m)", 1.0, "{:.3f}"), ("peak_H2_time", "  at (s)", 1.0, "{:.2f}"),
       ("peak_H3", "H3 peak 0.8-3 s (m)", 1.0, "{:.3f}"), ("peak_H3_time", "  at (s)", 1.0, "{:.2f}"),
       ("peak_H4", "H4 peak 3-5 s (m)", 1.0, "{:.3f}"), ("peak_H4_time", "  at (s)", 1.0, "{:.2f}"),
       ("P1_arrival", "P1 above 500 Pa (s)", 1.0, "{:.3f}"), ("P1_impact", "P1 impact peak (Pa)", 1.0, "{:.0f}"),
       ("P4_mean_06_10", "P4 mean 0.6-1.0 s (Pa)", 1.0, "{:.0f}"), ("P5_fill", "P5 fill 0.6-1.0 s", 1.0, "{:.3f}"),
       ("kinetic_05", "kinetic energy 0.5 s (J/kg)", 1.0, "{:.4f}"), ("kinetic_1", "  1 s", 1.0, "{:.4f}"),
       ("kinetic_2", "  2 s", 1.0, "{:.4f}"), ("kinetic_4", "  4 s", 1.0, "{:.4f}"),
       ("energy_change_04", "energy change at 0.41 s (J/kg)", 1.0, "{:+.4f}"),
       ("above_1m", "most water above 1 m (L)", 1.0, "{:.2f}"), ("lost", "particles lost", 1.0, "{:.0f}"),
       ("in_walls", "deeper than half a spacing in walls", 1.0, "{:.0f}"),
       ("fastest", "fastest particle (m/s)", 1.0, "{:.1f}"),
       ("milliseconds_per_step", "wall time per step (ms, not a timing trial)", 1.0, "{:.2f}")])


def numbers_of(path: str, experiment_path: str) -> dict:
    if path.endswith(".json"):
        numbers = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        log = pathlib.Path(path).parent / "run.log"
        source = pathlib.Path(numbers.get("source", "").split(" ")[0]) if numbers.get("source") else None
        if source is not None:
            log = pathlib.Path(__file__).resolve().parents[3] / source / "run.log"
        if log.is_file():
            import re
            total = re.search(r"TOTAL: (\d+) steps in ([\d.]+)s", log.read_text(errors="replace"))
            if total:
                numbers["milliseconds_per_step"] = 1000.0 * float(total.group(2)) / int(total.group(1))
        return numbers
    experiment = spheric2_probes.load_experiment(experiment_path)
    with np.load(path) as stored:
        run = {name: stored[name] for name in stored.files}
    return spheric2_run_numbers.probe_numbers(run, experiment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--groups", nargs="+", required=True, metavar="LABEL=FILE[,FILE...]")
    arguments = parser.parse_args()
    measured = spheric2_run_numbers.measured_numbers(arguments.experiment)
    groups = []
    for item in arguments.groups:
        label, files = item.split("=", 1)
        groups.append((label, [numbers_of(path, arguments.experiment) for path in files.split(",")]))
    print("| | measured | " + " | ".join(f"{label} ({len(runs)})" for label, runs in groups) + " |")
    print("|---|---|" + "---|" * len(groups))
    for key, title, scale, form in ROWS:
        cells = [form.format(scale * measured[key]) if key in measured else "-"]
        for _, runs in groups:
            values = [scale * float(run[key]) for run in runs
                      if key in run and run[key] is not None and not np.isnan(float(run[key]))]
            if not values:
                cells.append("-")
            elif len(values) == 1:
                cells.append(form.format(values[0]))
            else:
                cells.append(f"{form.format(float(np.mean(values)))} ({form.format(min(values))} .. "
                             f"{form.format(max(values))})")
        print(f"| {title} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
