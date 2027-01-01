"""
dambreak_trials.py - repeated timings of the 3-D dam break on one card and on two cards (every number of the paper's
revision comes from at least three trials).

Configurations, interleaved inside a trial so that drift of the machine hits all alike:

    one_card      two runs AT THE SAME TIME, one per card (one slab each). This is the reference of the efficiency
                  definition: the mean over the cards of their simultaneous one-card throughput.
    two_static    both cards, the cut held where the initial particle counts are equal (--pool-safety 1.3: the right
                  slab has to take the fluid that arrives)
    two_balanced  both cards, --balance npf (the cut follows the fluid)

Every run: the whole case from t = 0 (--warmup 0), --defrag-cadence 500 unless given, the solver's defaults otherwise (no
transport extension, no state dump). A run counts when it reaches its last step with no overflow counter set; the
particles lost through the adami walls are recorded (drift), they are a property of the wall model. One nvidia-smi
sampler runs for the whole campaign (utilisation, power, temperature, clocks every 2 s -> gpu.csv); the summary
averages it over each run's time loop.

    .venv/Scripts/python.exe experiment/v13/analysis/dambreak_trials.py --out logs/v13/trials_dx222_adami \\
        --case cases/dambreak3d_dx222_adami --steps 11554 --trials 3
    .venv/Scripts/python.exe experiment/v13/analysis/dambreak_trials.py --out logs/v13/trials_dx222_adami --summary-only
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RUNNER = "experiment/v13/_run_v13_chain_bench.py"
# configuration -> list of (label, runner arguments); the entries of one configuration run at the same time
CONFIGURATIONS = {
    "one_card": [("gpu0", ["--weights", "1", "--device-map", "0"]), ("gpu1", ["--weights", "1", "--device-map", "1"])],
    "two_static": [("gpu01", ["--weights", "1,1", "--device-map", "0,1", "--pool-safety", "1.3"])],
    "two_balanced": [("gpu01", ["--weights", "1,1", "--device-map", "0,1", "--balance", "npf"])],
    # the same with the load looked at only at every K-th defrag boundary (--balance-every K of this tool): for a
    # short defrag cadence. Not in the default list of --configurations.
    "two_balanced_sparse": [("gpu01", ["--weights", "1,1", "--device-map", "0,1", "--balance", "npf",
                                       "--balance-every", "8"])],
}
DEFAULT_CONFIGURATIONS = ("one_card", "two_static", "two_balanced")
FIELDS = ("case", "trial", "configuration", "cards", "steps", "seconds", "steps_per_s", "lost", "overflow_total",
          "moves", "cut_first", "cut_last", "outside_domain_last", "loop_ended", "exit", "log")
TIMESTAMP = "%Y/%m/%d %H:%M:%S.%f"


def parse_log(text: str) -> dict:
    result = {}
    total = re.search(r"TOTAL: (\d+) steps in ([\d.]+)s = ([\d.]+) fps", text)
    if total:
        result["steps"], result["seconds"] = int(total.group(1)), float(total.group(2))
        result["steps_per_s"] = result["steps"] / result["seconds"]
    final = re.search(r"final: total=[\d,]+ \(expected [\d,]+\) drift=(-?\d+).*?overflow_total=(\d+)", text)
    if final:
        result["lost"], result["overflow_total"] = -int(final.group(1)), int(final.group(2))
    balance = re.search(r"\[balance\] summary: .*?moves=(\d+) .*?cut_first=(\d+) cut_last=(\d+).*?"
                        r"outside_domain_last=(\d+)", text)
    if balance:
        result["moves"], result["cut_first"], result["cut_last"], result["outside_domain_last"] = (
            int(value) for value in balance.groups())
    return result


def run_configuration(case_directory: pathlib.Path, configuration: str, trial: int, steps: int, out: pathlib.Path,
                      limit_seconds: float, case_file: str = "case.yaml", defrag_cadence: int = 500,
                      switches: dict | None = None) -> list[dict]:
    """Start every entry of the configuration at once, wait for all; one row per entry."""
    environment = dict(os.environ)
    for key in [key for key in environment if key.startswith("V13_")]:
        del environment[key]
    environment.update({"VK_LOADER_LAYERS_DISABLE": "VK_LAYER_KHRONOS_validation", "PYTHONIOENCODING": "utf-8",
                        "OPENBLAS_NUM_THREADS": "1"})
    environment.update(switches or {})
    entries = []
    for label, runner_arguments in CONFIGURATIONS[configuration]:
        log_path = out / "runs" / f"{case_directory.name}__{configuration}__{label}__t{trial}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, RUNNER, "--case", str(case_directory / case_file), "--warmup", "0",
                   "--max-steps", str(steps), "--defrag-cadence", str(defrag_cadence), "--no-seam-check"] + runner_arguments
        log = open(log_path, "w", encoding="utf-8")
        log.write("# " + "".join(f"{key}={value} " for key, value in (switches or {}).items())
                  + " ".join(command[1:]) + "\n")
        log.flush()
        process = subprocess.Popen(command, cwd=REPO_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        entries.append({"label": label, "log_path": log_path, "log": log, "process": process, "loop_ended": ""})
    deadline = time.monotonic() + limit_seconds
    while any(entry["process"].poll() is None for entry in entries):
        time.sleep(1.0)
        for entry in entries:
            if not entry["loop_ended"] and "TOTAL:" in entry["log_path"].read_text(encoding="utf-8", errors="replace"):
                entry["loop_ended"] = datetime.datetime.now().strftime(TIMESTAMP)
        if time.monotonic() > deadline:
            for entry in entries:
                if entry["process"].poll() is None:
                    entry["process"].kill()
    rows = []
    for entry in entries:
        entry["process"].wait()
        entry["log"].close()
        row = {"case": case_directory.name, "trial": trial, "configuration": configuration, "cards": entry["label"],
               "loop_ended": entry["loop_ended"], "exit": entry["process"].returncode,
               "log": str(entry["log_path"].relative_to(out)).replace("\\", "/")}
        row.update(parse_log(entry["log_path"].read_text(encoding="utf-8", errors="replace")))
        rows.append(row)
    return rows


def valid(row: dict) -> bool:
    return row.get("steps_per_s") not in (None, "") and str(row.get("overflow_total")) == "0"


def card_load(out: pathlib.Path, rows: list[dict]) -> dict:
    """(log, card index) -> mean utilisation, power, temperature and SM clock over the run's time loop."""
    path = out / "gpu.csv"
    if not path.exists():
        return {}
    samples = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 7 or not cells[0][:4].isdigit():
            continue
        try:
            samples.append((datetime.datetime.strptime(cells[0], TIMESTAMP), int(cells[1]),
                            [float(cells[index].split()[0]) for index in (2, 4, 5, 6)]))
        except ValueError:
            continue
    load = {}
    for row in rows:
        if not valid(row) or not row.get("loop_ended"):
            continue
        ended = datetime.datetime.strptime(row["loop_ended"], TIMESTAMP)
        started = ended - datetime.timedelta(seconds=float(row["seconds"]))
        for card in (0, 1):
            window = [values for moment, index, values in samples if index == card and started <= moment <= ended]
            if window:
                load[(row["log"], card)] = [statistics.fmean(column) for column in zip(*window)]
    return load


def mean_and_deviation(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summarize(out: pathlib.Path) -> str:
    with open(out / "runs.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    load = card_load(out, rows)
    trials = sorted({int(row["trial"]) for row in rows})
    lines = ["| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / "
             "card 1 (%) | power (W) | SM clock (MHz) |", "|---|---|---|---|---|---|---|---|---|"]
    for configuration, entries in CONFIGURATIONS.items():
        for label, _ in entries:
            selected = [row for row in rows if row["configuration"] == configuration and row["cards"] == label]
            good = [row for row in selected if valid(row)]
            if not selected:
                continue
            if not good:
                lines.append(f"| {configuration} | {label} | 0 of {len(selected)} | - | - | - | - | - | - |")
                continue
            seconds = mean_and_deviation([float(row["seconds"]) for row in good])
            speed = mean_and_deviation([float(row["steps_per_s"]) for row in good])
            lost = [int(row["lost"]) for row in good]
            cards = [0, 1] if label == "gpu01" else [int(label[-1])]
            columns = []
            for position in range(4):           # utilisation, power, temperature, clock
                per_card = []
                for card in (0, 1):
                    values = [load[(row["log"], card)][position] for row in good if (row["log"], card) in load]
                    per_card.append(f"{statistics.fmean(values):.0f}" if values and card in cards else "-")
                columns.append(" / ".join(per_card))
            lines.append(f"| {configuration} | {label} | {len(good)} of {len(selected)} | {seconds[0]:.1f} ± "
                         f"{seconds[1]:.1f} | {speed[0]:.2f} ± {speed[1]:.2f} | {min(lost):,} - {max(lost):,} | "
                         f"{columns[0]} | {columns[1]} | {columns[3]} |")
    lines += ["", "Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs "
                  "of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):", "",
              "| configuration | trials | speed-up | eta | eta_min | speed-up per trial |", "|---|---|---|---|---|---|"]
    for configuration in ("two_static", "two_balanced", "two_balanced_sparse"):
        speed_ups, minimum_based = [], []
        for trial in trials:
            reference = [float(row["steps_per_s"]) for row in rows
                         if int(row["trial"]) == trial and row["configuration"] == "one_card" and valid(row)]
            this = [float(row["steps_per_s"]) for row in rows
                    if int(row["trial"]) == trial and row["configuration"] == configuration and valid(row)]
            if len(reference) == 2 and this:
                speed_ups.append(this[0] / statistics.fmean(reference))
                minimum_based.append(this[0] / (2.0 * min(reference)))
        if speed_ups:
            mean, deviation = mean_and_deviation(speed_ups)
            lines.append(f"| {configuration} | {len(speed_ups)} | {mean:.3f} ± {deviation:.3f} | {mean / 2:.3f} ± "
                         f"{deviation / 2:.3f} | {statistics.fmean(minimum_based):.3f} | "
                         f"{', '.join(f'{value:.3f}' for value in speed_ups)} |")
    balanced = [row for row in rows if row["configuration"].startswith("two_balanced") and valid(row)
                and row.get("moves")]
    if balanced:
        lines += ["", "Balancing: " + "; ".join(
            f"trial {row['trial']} {row['configuration']}: {row['moves']} moves, cut {row['cut_first']} -> "
            f"{row['cut_last']}, "
            f"{row['outside_domain_last']} particles beyond the end wall at the end" for row in balanced)]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case", default="cases/dambreak3d_dx222_adami")
    parser.add_argument("--case-file", default="case.yaml",
                        help="the case variant inside --case (case_free_surface.yaml: the free-surface scheme)")
    parser.add_argument("--steps", type=int, default=11554)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--first-trial", type=int, default=1)
    parser.add_argument("--configurations", default=",".join(DEFAULT_CONFIGURATIONS))
    parser.add_argument("--balance-every", type=int, default=8,
                        help="K of the configuration two_balanced_sparse: the load is looked at at every K-th defrag "
                             "boundary")
    parser.add_argument("--limit-seconds", type=float, default=2400.0, help="a run still alive after this is killed")
    parser.add_argument("--static-pool-safety", type=float, default=1.3,
                        help="--pool-safety of the two_static runs: the slab the fluid flows into must hold what "
                             "arrives (1.3 for the tank of CaseDambreak; SPHERIC test 2, where the fluid is three "
                             "quarters of the particles and nearly all of it crosses the cut, needs more)")
    parser.add_argument("--defrag-cadence", type=int, default=500,
                        help="steps between two defrags (500: the campaigns up to 2026-12-31; a fast free-surface "
                             "flow loses the memory order of its particles within tens of steps and wants about 25)")
    parser.add_argument("--switch", action="append", default=[], metavar="V13_NAME=VALUE",
                        help="a V13_* switch for every run (all others stay unset), e.g. the four of the one-sweep "
                             "scheme: V13_SINGLE_SWEEP=1 V13_GHOST_LAYERS=1 V13_TRANSPORT_EXTENSION=1 "
                             "V13_DEEP_WALL_SKIP=0")
    parser.add_argument("--dynamic-grid", action="store_true",
                        help="the moving-cut configurations run with --dynamic-grid (run-time grids: the one-sweep "
                             "scheme has no anchored-pair build)")
    parser.add_argument("--summary-only", action="store_true")
    arguments = parser.parse_args()
    static_arguments = CONFIGURATIONS["two_static"][0][1]
    static_arguments[static_arguments.index("--pool-safety") + 1] = f"{arguments.static_pool_safety:g}"
    sparse_arguments = CONFIGURATIONS["two_balanced_sparse"][0][1]
    sparse_arguments[sparse_arguments.index("--balance-every") + 1] = str(arguments.balance_every)
    if arguments.dynamic_grid:
        for name in ("two_balanced", "two_balanced_sparse"):
            CONFIGURATIONS[name][0][1].append("--dynamic-grid")
    switches = dict(item.split("=", 1) for item in arguments.switch)
    if any(not name.startswith("V13_") for name in switches):
        parser.error("--switch takes V13_* names")
    out = pathlib.Path(arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not arguments.summary_only:
        configurations = [name.strip() for name in arguments.configurations.split(",") if name.strip()]
        unknown = [name for name in configurations if name not in CONFIGURATIONS]
        if unknown:
            parser.error(f"unknown configurations {unknown}")
        sampler_log = open(out / "gpu.csv", "a", encoding="utf-8")
        sampler = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu,"
                           "clocks.sm,clocks.mem", "--format=csv", "-l", "2"], stdout=sampler_log,
            stderr=subprocess.DEVNULL)
        csv_path = out / "runs.csv"
        new_file = not csv_path.exists()
        try:
            with open(csv_path, "a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                if new_file:
                    writer.writeheader()
                for trial in range(arguments.first_trial, arguments.first_trial + arguments.trials):
                    for configuration in configurations:
                        for row in run_configuration(REPO_ROOT / arguments.case, configuration, trial,
                                                     arguments.steps, out, arguments.limit_seconds,
                                                     arguments.case_file, arguments.defrag_cadence, switches):
                            writer.writerow({field: row.get(field, "") for field in FIELDS})
                            handle.flush()
                            print(f"trial {trial} {configuration} {row['cards']}: {row.get('seconds', '-')} s, "
                                  f"lost {row.get('lost', '-')}, overflow {row.get('overflow_total', '-')}, exit "
                                  f"{row['exit']}", flush=True)
        finally:
            sampler.terminate()
            sampler_log.close()
    print(summarize(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
