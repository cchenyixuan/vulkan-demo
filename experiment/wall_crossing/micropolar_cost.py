"""
micropolar_cost.py - the cost of the micropolar terms and the two-card speed-up (thesis chapter 6;
claude/micropolar_mechanism_report.md, step 4): steps per second of the Newtonian build and of the MICROPOLAR build on
one RTX 5090 and on two, for two cases of the chapter.

    cases    dipole     micropolar_dipole.py's W / dx = 500 (2-D, 1,000,000 particles), from the analytic dipole
             spheres    micropolar_spherical_couette.py's R1 / h = 10 (3-D, 1.88 million particles), from rest
    builds   newtonian  the control's case with physics.micropolar switched off: the Newtonian modules, nu = nu_inf
             control    the control as the chapter runs it: the MICROPOLAR modules with c = 0
             micropolar the micropolar fluid (dipole: l = W / 50; spheres: m = 2): the MICROPOLAR modules
    cards    1 (device 1, the card without a display) or 2 (devices 0 and 1, a chain of two slabs)

A timing run steps the case on the production path (chain_runner.run_chain, depth 2) with nothing read back: no
read-out (physics.micropolar.readout_bodies 0), no diagnostics, no samples; the callback at a defrag boundary only
takes the time. The first WARMUP_WINDOWS windows (one window = one defrag cadence, 1000 steps) are dropped; a run's
rate is the median of the other windows' rates. Every run is a process of its own; `all` runs every configuration
REPEATS times, the configurations interleaved, and `table` takes the median over the repeats.

    run     one timing run -> logs/micropolar_mechanism/cost/<label>.json
    all     every configuration, REPEATS times (nothing else may run on the two cards)
    table   claude/micropolar_crossing/cost_<tag>.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402

OUT_ROOT = chapter.LOGS / "cost"
TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
# case -> (the tool's module, the control run, the micropolar run, the windows a timing run takes)
CASES = {"dipole": ("micropolar_dipole", "control_n500", "mp_l50_n500", 20),
         "spheres": ("micropolar_spherical_couette", "r10_newtonian", "r10_m2", 9)}
BUILDS = ("newtonian", "control", "micropolar")
CARDS = {1: [1], 2: [0, 1]}
WARMUP_WINDOWS = {"dipole": 5, "spheres": 2}
REPEATS = 3


def label_of(case: str, build: str, cards: int, repeat: int) -> str:
    return f"{case}_{build}_k{cards}_r{repeat}"


def load(case_name: str, build: str):
    """The case of a timing run (module docstring), with nothing read back."""
    import importlib
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    module_name, control, micropolar, _ = CASES[case_name]
    tool = importlib.import_module(f"experiment.wall_crossing.{module_name}")
    run = micropolar if build == "micropolar" else control
    case = load_case_v7(tool.case_directory(run) / "case.yaml")
    physics = dataclasses.replace(case.physics, micropolar_readout_bodies=0)
    if build == "newtonian":
        physics = dataclasses.replace(physics, micropolar_enabled=False)
    case = dataclasses.replace(case, physics=physics)
    if case_name == "dipole":
        positions = case.initial.positions.astype(np.float64)
        fields = tool.analytic_fields(positions[:, 0], positions[:, 1])
        velocities = np.zeros_like(case.initial.velocities)
        velocities[:, 0], velocities[:, 1] = fields["u"], fields["v"]
        case.initial.velocities = velocities.astype(np.float32)
        if build == "micropolar":
            angular = np.zeros((positions.shape[0], 3), dtype=np.float32)
            angular[:, 2] = 0.5 * fields["vorticity"]
            case.initial.angular_velocities = angular
    return case


def command_run(arguments) -> int:
    from experiment.wall_crossing.chain_runner import run_chain
    os.environ["V7_DELTA_DENSITY"] = "1"
    case = load(arguments.case, arguments.build)
    devices = CARDS[arguments.cards]
    cadence = int(case.numerics.defrag_cadence)
    windows = arguments.windows or CASES[arguments.case][3]
    stamps = []

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        stamps.append((step, time.perf_counter()))

    outcome = run_chain(case, devices, windows * cadence, cadence, on_sample,
                        expected_uuids=[chapter.UUIDS[device] for device in devices],
                        application_name="micropolar_cost",
                        on_ready=lambda simulators, slab_cases: stamps.append((0, time.perf_counter())))
    rates = [(second[0] - first[0]) / (second[1] - first[1]) for first, second in zip(stamps[:-1], stamps[1:])]
    kept = rates[WARMUP_WINDOWS[arguments.case]:]
    particles = int(case.initial.positions.shape[0])
    label = label_of(arguments.case, arguments.build, arguments.cards, arguments.repeat)
    record = {"label": label, "case": arguments.case, "build": arguments.build, "cards": arguments.cards,
              "repeat": arguments.repeat, "devices": devices, "uuids": outcome["device_uuids"],
              "micropolar_modules": bool(case.physics.micropolar_enabled), "particles": particles,
              "window_steps": cadence, "window_rates": rates, "warmup_windows": WARMUP_WINDOWS[arguments.case],
              "steps_per_second": statistics.median(kept),
              "steps_per_second_spread": (max(kept) - min(kept)) / statistics.median(kept),
              "particle_steps_per_second": particles * statistics.median(kept),
              "epsilon_squared_factor": chapter.epsilon_squared_factor_of(case)}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{label}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_cost] {label}: {record['steps_per_second']:.2f} steps/s (median of {len(kept)} windows, "
          f"spread {100 * record['steps_per_second_spread']:.1f} %), {particles} particles, "
          f"{record['particle_steps_per_second'] / 1e6:.1f} M particle-steps/s", flush=True)
    return 0


def command_all(arguments) -> int:
    failed = 0
    for repeat in range(1, REPEATS + 1):
        for case in arguments.cases.split(","):
            for cards in (int(item) for item in arguments.cards.split(",")):
                for build in BUILDS:
                    if (OUT_ROOT / f"{label_of(case, build, cards, repeat)}.json").exists() and not arguments.fresh:
                        continue
                    result = subprocess.run([sys.executable, "-m", "experiment.wall_crossing.micropolar_cost", "run",
                                             "--case", case, "--build", build, "--cards", str(cards), "--repeat",
                                             str(repeat)], cwd=REPOSITORY_ROOT)
                    failed += int(result.returncode != 0)
    return 1 if failed else 0


def command_table(arguments) -> int:
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(OUT_ROOT.glob("*.json"))]
    rows = {}
    for case in CASES:
        for build in BUILDS:
            for cards in CARDS:
                mine = [record for record in records
                        if (record["case"], record["build"], record["cards"]) == (case, build, cards)]
                if not mine:
                    continue
                rates = [record["steps_per_second"] for record in mine]
                rows[f"{case}_{build}_k{cards}"] = {
                    "case": case, "build": build, "cards": cards, "repeats": len(mine),
                    "particles": mine[0]["particles"], "steps_per_second": statistics.median(rates),
                    "steps_per_second_of_the_repeats": rates,
                    "repeat_spread": (max(rates) - min(rates)) / statistics.median(rates),
                    "milliseconds_per_step": 1000.0 / statistics.median(rates),
                    "particle_steps_per_second": mine[0]["particles"] * statistics.median(rates)}
    ratios = {}
    for case in CASES:
        entry = {}
        for cards in CARDS:
            base = rows.get(f"{case}_newtonian_k{cards}")
            for build in ("control", "micropolar"):
                other = rows.get(f"{case}_{build}_k{cards}")
                if base and other:
                    # the time of a step over the Newtonian build's
                    entry[f"{build}_over_newtonian_time_k{cards}"] = (base["steps_per_second"]
                                                                      / other["steps_per_second"])
        for build in BUILDS:
            one, two = rows.get(f"{case}_{build}_k1"), rows.get(f"{case}_{build}_k2")
            if one and two:
                entry[f"two_card_speed_up_{build}"] = two["steps_per_second"] / one["steps_per_second"]
        ratios[case] = entry
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"cost_{arguments.tag}.json"
    path.write_text(json.dumps({"runs": rows, "ratios": ratios, "warmup_windows": WARMUP_WINDOWS,
                                "repeats": REPEATS}, indent=1), encoding="utf-8", newline="\n")
    for name, row in rows.items():
        print(f"{name:>26}: {row['steps_per_second']:8.2f} steps/s ({row['milliseconds_per_step']:.2f} ms per step, "
              f"{row['particle_steps_per_second'] / 1e6:6.1f} M particle-steps/s; {row['repeats']} repeats, spread "
              f"{100 * row['repeat_spread']:.1f} %)")
    for case, entry in ratios.items():
        print(f"{case}: " + ", ".join(f"{key} {value:.3f}" for key, value in entry.items()))
    print(f"[micropolar_cost] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--case", required=True, choices=sorted(CASES))
    run.add_argument("--build", required=True, choices=BUILDS)
    run.add_argument("--cards", type=int, required=True, choices=sorted(CARDS))
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--windows", type=int, default=0, help="defrag cadences a run takes (default: the case's)")
    everything = commands.add_parser("all")
    everything.add_argument("--cases", default=",".join(CASES))
    everything.add_argument("--cards", default="1,2", help="the card counts to time (1, 2 or 1,2)")
    everything.add_argument("--fresh", action="store_true", help="time again what already has a record")
    table = commands.add_parser("table")
    table.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    return {"run": command_run, "all": command_all, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
