"""
halo_baseline_campaign.py - the comparison asked for by reviewer 2, point 2: the paper's double-layer halo with one
exchange per step against the classical single-layer halo with two exchanges per step (V7_HALO_BASELINE=1, branch
v15-single-layer-baseline), same code otherwise, same cases, same two cards.

Configurations (one chain bench process each, interleaved inside a trial so that drift of the machine hits all alike):

    paper        the defaults of v7-rc4: two ghost layers, one exchange, pipeline depth 2 (two steps in flight)
    baseline     V7_HALO_BASELINE=1, depth 2 (two frames = one step in flight)
    baseline_d4  V7_HALO_BASELINE=1, depth 4 (two steps in flight, as the paper's scheme has)

Every run: weights 1,1, warmup 1000 steps (one defrag), then a whole number of defrag periods measured. A run counts
only with drift 0, no overflow and the runner's validation passing.

    .venv/Scripts/python.exe experiment/v7/analysis/halo_baseline_campaign.py --out logs/v15/campaign \\
        --cases cases/aligned/cavity2d_n1000 cases/aligned/cavity2d_n2000 --trials 3
    .venv/Scripts/python.exe experiment/v7/analysis/halo_baseline_campaign.py --out logs/v15/campaign --summary-only
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RUNNER = "experiment/v7/_run_v7_chain_bench.py"
CONFIGURATIONS = {
    "paper": ({}, 2),
    "baseline": ({"V7_HALO_BASELINE": "1"}, 2),
    "baseline_d4": ({"V7_HALO_BASELINE": "1"}, 4),
}
FIELDS = ("case", "particles", "dimension", "configuration", "trial", "warmup_steps", "measured_steps", "steps_per_s",
          "drift", "overflow_total", "validation", "host_copy_kib_per_step", "dma_kib_per_step",
          "host_copy_first_kib", "host_copy_second_kib", "dma_first_kib", "dma_second_kib",
          "worker_copy_p50_us", "worker_src_wait_p50_us", "wall_s", "log")


def particle_count(case_directory: pathlib.Path) -> tuple[int, int]:
    """(total particles, dimension) from the header comment of an aligned case."""
    text = (case_directory / "case.yaml").read_text(encoding="utf-8")
    total = re.search(r"total particles = ([\d,]+)", text)
    if total is None:
        raise ValueError(f"{case_directory}: no 'total particles = N' in case.yaml")
    dimension = 3 if re.search(r"^# 3D ", text, re.MULTILINE) else 2
    return int(total.group(1).replace(",", "")), dimension


def measured_steps(particles: int, dimension: int, defrag_cadence: int = 1000) -> int:
    """About 25 s of measurement, a whole number of defrag periods (1 to 8)."""
    steps_per_s = (1.1e9 if dimension == 2 else 0.4e9) / particles
    periods = max(1, min(8, round(25.0 * steps_per_s / defrag_cadence)))
    return periods * defrag_cadence


def parse_log(text: str, frames_per_step: int) -> dict:
    result = {}
    steady = re.search(r"STEADY \(post-warmup \d+\): (\d+) steps in [\d.]+s = ([\d.]+) fps", text)
    if steady:
        result["measured_steps"], result["steps_per_s"] = int(steady.group(1)), float(steady.group(2))
    final = re.search(r"final: total=[\d,]+ \(expected [\d,]+\) drift=(-?\d+).*?overflow_total=(\d+)", text)
    if final:
        result["drift"], result["overflow_total"] = int(final.group(1)), int(final.group(2))
    result["validation"] = "FAILED" if "VALIDATION FAILED" in text else "ok"
    links = re.findall(r"\[link \S+\] bytes/frame: host_copy=([\d.]+) KiB dma=([\d.]+) KiB", text)
    halo = re.findall(r"\[halo link \S+\] bytes/step: host_copy first ([\d.]+) KiB \+ second ([\d.]+) KiB; "
                      r"dma first ([\d.]+) KiB \+ second ([\d.]+) KiB", text)
    if halo:
        values = [[float(v) for v in row] for row in halo]
        mean = [statistics.fmean(column) for column in zip(*values)]
        result.update({"host_copy_first_kib": mean[0], "host_copy_second_kib": mean[1], "dma_first_kib": mean[2],
                       "dma_second_kib": mean[3], "host_copy_kib_per_step": mean[0] + mean[1],
                       "dma_kib_per_step": mean[2] + mean[3]})
    elif links:
        result["host_copy_kib_per_step"] = statistics.fmean(float(row[0]) for row in links) * frames_per_step
        result["dma_kib_per_step"] = statistics.fmean(float(row[1]) for row in links) * frames_per_step
    workers = re.findall(r"\[worker \S+\] us p50/p90/max: src_wait=(\d+)/\d+/\d+ .*? copy=(\d+)/\d+/\d+", text)
    if workers:
        result["worker_src_wait_p50_us"] = statistics.fmean(float(row[0]) for row in workers)
        result["worker_copy_p50_us"] = statistics.fmean(float(row[1]) for row in workers)
    return result


def run_one(case_directory: pathlib.Path, configuration: str, trial: int, out: pathlib.Path, device_map: str,
            warmup: int) -> dict:
    environment_changes, depth = CONFIGURATIONS[configuration]
    particles, dimension = particle_count(case_directory)
    steps = measured_steps(particles, dimension)
    log_path = out / "runs" / f"{case_directory.name}__{configuration}__t{trial}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    for key in [key for key in environment if key.startswith("V7_")]:
        del environment[key]
    environment.update(environment_changes)
    environment.update({"VK_LOADER_LAYERS_DISABLE": "VK_LAYER_KHRONOS_validation", "PYTHONIOENCODING": "utf-8",
                        "OPENBLAS_NUM_THREADS": "1"})
    command = [sys.executable, RUNNER, "--case", str(case_directory / "case.yaml"), "--weights", "1,1",
               "--device-map", device_map, "--warmup", str(warmup), "--max-steps", str(warmup + steps),
               "--depth", str(depth)]
    started = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("# " + " ".join(f"{key}={value}" for key, value in environment_changes.items()) + " "
                  + " ".join(command[1:]) + "\n")
        log.flush()
        completed = subprocess.run(command, cwd=REPO_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    row = {"case": case_directory.name, "particles": particles, "dimension": dimension,
           "configuration": configuration, "trial": trial, "warmup_steps": warmup,
           "wall_s": round(time.perf_counter() - started, 1), "log": str(log_path.relative_to(out))}
    row.update(parse_log(log_path.read_text(encoding="utf-8", errors="replace"),
                         2 if "V7_HALO_BASELINE" in environment_changes else 1))
    if completed.returncode != 0 and row.get("validation") == "ok":
        row["validation"] = f"exit {completed.returncode}"
    return row


def valid(row: dict) -> bool:
    return (row.get("validation") == "ok" and str(row.get("drift")) == "0" and str(row.get("overflow_total")) == "0"
            and row.get("steps_per_s") not in (None, ""))


def summarize(out: pathlib.Path) -> str:
    with open(out / "runs.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cases = []
    for row in rows:
        if row["case"] not in cases:
            cases.append(row["case"])
    cases.sort(key=lambda name: (int(next(r["dimension"] for r in rows if r["case"] == name)),
                                 int(next(r["particles"] for r in rows if r["case"] == name))))
    lines = ["| case | particles | per card | scheme | runs | steps/s (mean ± sd) | vs paper | host copy / step / link | "
             "DMA / step / link |", "|---|---|---|---|---|---|---|---|---|"]
    for name in cases:
        case_rows = [row for row in rows if row["case"] == name]
        particles = int(case_rows[0]["particles"])
        reference = [float(r["steps_per_s"]) for r in case_rows if r["configuration"] == "paper" and valid(r)]
        for configuration in CONFIGURATIONS:
            selected = [r for r in case_rows if r["configuration"] == configuration]
            good = [r for r in selected if valid(r)]
            if not selected:
                continue
            if not good:
                lines.append(f"| {name} | {particles:,} | {particles / 2e6:.2f}M | {configuration} | 0 of "
                             f"{len(selected)} valid | - | - | - | - |")
                continue
            speeds = [float(r["steps_per_s"]) for r in good]
            mean = statistics.fmean(speeds)
            deviation = statistics.stdev(speeds) if len(speeds) > 1 else 0.0
            ratio = f"{100.0 * (mean / statistics.fmean(reference) - 1.0):+.1f} %" if reference else "-"
            copy = statistics.fmean(float(r["host_copy_kib_per_step"]) for r in good)
            dma = statistics.fmean(float(r["dma_kib_per_step"]) for r in good)
            split = ""
            if good[0].get("host_copy_second_kib"):
                split = (f" ({float(good[0]['host_copy_first_kib']):.0f} + {float(good[0]['host_copy_second_kib']):.0f})",
                         f" ({float(good[0]['dma_first_kib']):.0f} + {float(good[0]['dma_second_kib']):.0f})")
            lines.append(f"| {name} | {particles:,} | {particles / 2e6:.2f}M | {configuration} | {len(good)} of "
                         f"{len(selected)} | {mean:.1f} ± {deviation:.1f} | {'' if configuration == 'paper' else ratio} | "
                         f"{copy:.0f} KiB{split[0] if split else ''} | {dma:.0f} KiB{split[1] if split else ''} |")
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--configurations", default=",".join(CONFIGURATIONS))
    parser.add_argument("--device-map", default="0,1")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--summary-only", action="store_true")
    arguments = parser.parse_args()
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    if not arguments.summary_only:
        configurations = [name.strip() for name in arguments.configurations.split(",") if name.strip()]
        unknown = [name for name in configurations if name not in CONFIGURATIONS]
        if unknown:
            parser.error(f"unknown configurations {unknown}")
        csv_path = out / "runs.csv"
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for trial in range(1, arguments.trials + 1):
                for case in arguments.cases:
                    for configuration in configurations:
                        row = run_one(REPO_ROOT / case, configuration, trial, out, arguments.device_map,
                                      arguments.warmup)
                        writer.writerow({field: row.get(field, "") for field in FIELDS})
                        handle.flush()
                        print(f"trial {trial} {row['case']} {configuration}: {row.get('steps_per_s', '-')} steps/s "
                              f"drift {row.get('drift', '-')} overflow {row.get('overflow_total', '-')} "
                              f"{row.get('validation')} ({row['wall_s']} s)", flush=True)
    print(summarize(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
