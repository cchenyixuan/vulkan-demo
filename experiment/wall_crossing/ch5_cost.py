"""
ch5_cost.py - data of the thesis section 5.5.4 (cost and several devices): the throughput of the crossing-wall solver
against chapter 4's halo solver on the same fluid lattices (A: one card, B: two cards, with the halo packets) and the
single- vs two-device steady state of the N = 100 cube (C). Nothing in either solver changes; this script only starts
the solvers' own benchmark entry points as subprocesses and reads what they print.

Builds (each run from its own checkout, the case files read from the crossing checkout):
  crossing     experiment/v7/_run_v7_chain_bench.py of the th554 build of v7-crossing-geometry-p2 (8fc99303, frozen
               checkout FROZEN_TREE), one slab for one card (the crossing walls have no single-device build), two slabs
               for two cards, depth 2, equal weights;
  halo, 1 card _run_single_baseline_bench.py --solver v7_single --in-flight 2 of chapter 4's single-device build
               (tag v7-single-rc4.1 = 786e2d47; checkout HALO_SINGLE_TREE, whose solver files equal the tag's);
  halo, 2 cards experiment/v7/_run_v7_chain_bench.py of chapter 4's chain (tag v7-rc4 = cb3c9f5c; checkout
               HALO_CHAIN_TREE, whose experiment/v7 tree equals the tag's, 37f99f2b).
Cases: chapter 4's aligned squares and cubes (cases/aligned/cavity2d_n<N>, cavity3d_n<N>; their case.yaml are the
v7-rc4 blobs, the particle OBJs are hard links of the ones the chapter-4 runs used); the crossing case of each is
the same file with numerics.wall_boundary crossing (written by `cases`; no volume constraint, the walls of the OBJs go
into the wall store, the fluid lattice is the same).

    # once: the crossing cases (head checkout + the frozen checkout)
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost cases
    # A, B (the cards must be free of other work; the tool checks before every run)
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost single
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost dual
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost packets
    # C: two box_run runs from the frozen checkout (commands in claude/cost_thesis_data_report.md), then
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost steady
    .venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost finish

Measurement (chapter 4, section 4.6): three trials interleaved (trial outer, case, then the two solvers in an order
that rotates by one every trial), two steps in flight, no per-kernel timing (the chain bench without --anatomy; the
single bench has no timers), warmup 1000 steps, measured steps a multiple of the defrag cadence 1000 and >= ~20 s.
Throughput = particle-steps per second, counted two ways: the particle pool (chapter 4's; the halo pool holds its wall
particles) and the fluid only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROJECTS = REPOSITORY_ROOT.parent
FROZEN_TREE = PROJECTS / "vulkan-demo-wall-crossing-th554run"          # crossing, th554 build (8fc99303)
HALO_SINGLE_TREE = PROJECTS / "vulkan-demo-v7-single"                  # v7-single-rc4.1 solver
HALO_CHAIN_TREE = PROJECTS / "vulkan-demo-e8"                          # experiment/v7 == v7-rc4's tree
PYTHON = str(PROJECTS / "vulkan-demo" / ".venv" / "Scripts" / "python.exe")
LOG_ROOT = REPOSITORY_ROOT / "logs" / "ch5_cost"
DATA = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch5_cost"

DISPLAY_UUID = "fb83f0dafd9e1d38dc05e7ae643e22a8"     # Vulkan / nvidia-smi index 0, drives the monitor
HEADLESS_UUID = "ae137c668a40f5acaab90a83f7cda175"    # index 1
MACHINE = "RTX 5090 x2, Ryzen 9 9950X, Windows 11"
TAGS = {"crossing": "th554 build 8fc99303 (v7-crossing-geometry-p2)",
        "halo_single": "v7-single-rc4.1 (786e2d47)", "halo_chain": "v7-rc4 (cb3c9f5c)"}

WARMUP = 1000
# label -> (aligned case directory, measured steps on one card, measured steps on two cards or None)
CASES = {
    "square_1000": ("cavity2d_n1000", 10000, None),
    "square_1440": ("cavity2d_n1440", 6000, None),
    "square_2000": ("cavity2d_n2000", 4000, None),
    "square_2840": ("cavity2d_n2840", 2000, 4000),
    "square_4000": ("cavity2d_n4000", 2000, None),
    "square_5640": ("cavity2d_n5640", 2000, 2000),
    "cube_152": ("cavity3d_n152", 2000, None),
    "cube_192": ("cavity3d_n192", 2000, None),
    "cube_244": ("cavity3d_n244", 1000, 1000),
    "cube_312": ("cavity3d_n312", 1000, 1000),
}
# two cards, ~32M particles: the bench's end-of-run seam check (a readback of whole buffers to the host, after the
# timed window and after the conservation, overflow and stamp checks) runs out of host memory on this machine (32 GB,
# about two thirds taken by other programs, page file cannot grow); it is switched off for both solvers there
NO_SEAM_CHECK = {"square_5640", "cube_312"}
# the halo-only checks against chapter 4's published numbers (cases of the single-device checkout, chapter 4's
# protocol): 2-D 8M of fig. single_gpu_throughput (two in flight 806.06 M/s, range 805.51-806.84) and the 3-D case of
# table kernelcost (9,129,329 particles, 58.4 ms per step at one in flight with GPU timestamps)
CHECKS = {
    "check_2d_8m": ("cases/lid_driven_cavity_2d_8m/case.yaml", 2000),
    "check_3d_8m_b4": ("cases/cavity3d_8m_b4/case.yaml", 2000),
}


# ------------------------------------------------------------------------------------------------------------ cases

def halo_case(directory: str) -> pathlib.Path:
    return FROZEN_TREE / "cases" / "aligned" / directory / "case.yaml"


def crossing_case(directory: str, root: pathlib.Path = FROZEN_TREE) -> pathlib.Path:
    return root / "cases" / "aligned" / f"{directory}_crossing" / "case.yaml"


def crossing_text(directory: str, base: str) -> str:
    """The halo case with numerics.wall_boundary crossing (continuity extrapolate) and the OBJs of the halo case."""
    lines = base.replace("\r\n", "\n").split("\n")
    out = []
    for line in lines:
        if line.startswith("  use_prefix_sum_defrag:"):
            out.append(line)
            out.append("  wall_boundary: crossing   # crossing-fraction walls (first order, axis-aligned box)")
            out.append("  wall_crossing:")
            out.append("    continuity: extrapolate   # extrapolate | wall_velocity")
            continue
        out.append(re.sub(r"(frame:|file:)\s*([\w.]+\.obj)",
                          lambda match: f"{match.group(1)} ../{directory}/{match.group(2)}", line))
    if "  wall_boundary: crossing" not in "\n".join(out):
        raise SystemExit(f"{directory}: no use_prefix_sum_defrag line to put the crossing keys after")
    header = (f"# 5.5.4 (A, B) crossing case of cases/aligned/{directory} (claude/cost_thesis_data_report.md, "
              f"2026-12-07): numerics.wall_boundary crossing (continuity extrapolate), no volume constraint; "
              f"everything else identical,\n# the OBJs are the halo case's (referenced, not copied): the same fluid "
              f"lattice; the loader keeps the wall particles within h of the fluid box in the wall store.\n")
    return header + "\n".join(out)


def command_cases(arguments) -> int:
    for label, (directory, _, _) in CASES.items():
        base = (REPOSITORY_ROOT / "cases" / "aligned" / directory / "case.yaml").read_text(encoding="utf-8")
        frozen_base = halo_case(directory).read_text(encoding="utf-8")
        if base.replace("\r\n", "\n") != frozen_base.replace("\r\n", "\n"):
            raise SystemExit(f"{directory}: the head and frozen checkouts' case.yaml differ")
        text = crossing_text(directory, base)
        for root in (REPOSITORY_ROOT, FROZEN_TREE):
            path = crossing_case(directory, root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"[ch5_cost] {label}: {crossing_case(directory, REPOSITORY_ROOT).relative_to(REPOSITORY_ROOT)}")
    return 0


# ----------------------------------------------------------------------------------------------------- counts

def header_counts(case_path: pathlib.Path) -> dict:
    """Fluid, wall and lid particle counts from the generator's header of a case.yaml."""
    text = case_path.read_text(encoding="utf-8")
    def number(pattern):
        match = re.search(pattern, text)
        if not match:
            raise SystemExit(f"{case_path}: no match for {pattern!r}")
        return int(match.group(1).replace(",", ""))
    fluid = number(r"domain\s*=\s*(?:[\d\sx]+=\s*)?([\d,]+)\s+fluid")
    wall = number(r"#\s+wall\s*=\s*([\d,]+)")
    lid = number(r"#\s+wall_top\s*=\s*([\d,]+)")
    return {"fluid": fluid, "wall": wall + lid}


# ------------------------------------------------------------------------------------------------- environment

def solver_environment(extra: dict | None = None) -> dict:
    """The caller's environment without any solver switch (V7_*, SPH_*), validation layers off, as chapter 4's
    campaign ran (its single bench only sets VK_LOADER_LAYERS_DISABLE)."""
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("V7_", "V6_", "SPH_", "WALL_CROSSING_"))}
    environment.update({"VK_LOADER_LAYERS_DISABLE": "VK_LAYER_KHRONOS_validation", "PYTHONIOENCODING": "utf-8",
                        "OPENBLAS_NUM_THREADS": "1"})
    environment.update(extra or {})
    return environment


def git_state(tree: pathlib.Path) -> dict:
    def git(*arguments):
        return subprocess.run(["git", "-C", str(tree), *arguments], capture_output=True, text=True).stdout.strip()
    return {"tree": str(tree), "commit": git("rev-parse", "HEAD"), "experiment_v7_tree": git("rev-parse",
            "HEAD:experiment/v7"), "dirty_tracked": [line for line in git("status", "--porcelain",
            "--untracked-files=no").splitlines() if line.strip()]}


def builds() -> dict:
    out = {"crossing": git_state(FROZEN_TREE), "halo_single": git_state(HALO_SINGLE_TREE),
           "halo_chain": git_state(HALO_CHAIN_TREE)}
    # the halo checkouts' solver files against chapter 4's tags
    out["halo_single"]["solver_equals_tag_v7_single_rc4_1"] = subprocess.run(
        ["git", "-C", str(HALO_SINGLE_TREE), "diff", "--quiet", "v7-single-rc4.1", "HEAD", "--",
         "experiment/v7", "experiment/v7_single/utils", "_run_single_baseline_bench.py"]).returncode == 0
    out["halo_chain"]["experiment_v7_equals_tag_v7_rc4"] = subprocess.run(
        ["git", "-C", str(HALO_CHAIN_TREE), "diff", "--quiet", "v7-rc4", "HEAD", "--", "experiment/v7"]).returncode == 0
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,power.limit,pcie.link.gen.max,"
                          "pcie.link.width.current", "--format=csv,noheader"], capture_output=True, text=True).stdout
    out["gpus"] = [line.strip() for line in smi.splitlines() if line.strip()]
    return out


def driver_version() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split()[0]


def start_telemetry(path: pathlib.Path):
    handle = open(path, "a", encoding="utf-8")
    process = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,"
                                "temperature.gpu,utilization.gpu,memory.used", "--format=csv", "-l", "1"],
                               stdout=handle, stderr=subprocess.STDOUT)
    return process, handle


def stop_telemetry(telemetry) -> None:
    process, handle = telemetry
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    handle.close()


def busy_reason(indices: tuple) -> str | None:
    """Another Python process with a GPU context (any card), or a measured card not idle."""
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout
    for line in apps.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[1].lower().endswith("python.exe") and parts[0] != str(os.getpid()):
            return f"python process {parts[0]} holds a GPU context"
    utilization = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
    for line in utilization.splitlines():
        index, value = (int(part.strip()) for part in line.split(","))
        if index in indices and index == 1 and value > 0:      # the display card always has a little desktop load
            return f"card {index} utilization {value} %"
    return None


def wait_until_free(indices: tuple) -> float:
    began = time.time()
    clean = 0
    last_message = 0.0
    while clean < 2:
        reason = busy_reason(indices)
        if reason is None:
            clean += 1
        else:
            clean = 0
            if time.time() - last_message > 60:
                print(f"[ch5_cost] waiting: {reason}", flush=True)
                last_message = time.time()
        time.sleep(1.0)
    return time.time() - began


# ------------------------------------------------------------------------------------------------------- runs

def run_process(command: list, cwd: pathlib.Path, log_path: pathlib.Path, environment: dict,
                timeout: float = 5400.0, memory: dict | None = None) -> tuple[int, str, float]:
    """memory (default None = off): a dict to fill with the host memory of the run (host_memory.Sampler: the
    system's available memory and commit before and during the run, the solver process's peaks); the samples go to
    log_path with the suffix .memory.csv."""
    began = time.time()
    if memory is None:
        try:
            completed = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=timeout)
            text, code = completed.stdout + completed.stderr, completed.returncode
        except subprocess.TimeoutExpired as error:
            text = f"{error.stdout or ''}{error.stderr or ''}\n[ch5_cost] TIMEOUT after {timeout} s\n"
            code = -1
        log_path.write_text(text, encoding="utf-8", newline="\n")
        return code, text, time.time() - began
    from experiment.wall_crossing import host_memory
    memory.update({f"start_{key}": value for key, value in host_memory.system_memory().items()})
    memory["start_disk_c_free_gib"] = host_memory.disk_free("C:\\")
    process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace")
    sampler = host_memory.Sampler(process.pid, log_path.with_suffix(".memory.csv"))
    sampler.start()
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        text, code = stdout + stderr, process.returncode
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        text, code = f"{stdout or ''}{stderr or ''}\n[ch5_cost] TIMEOUT after {timeout} s\n", -1
    memory.update(sampler.stop())
    memory["memory_error"] = "MemoryError" in text
    log_path.write_text(text, encoding="utf-8", newline="\n")
    return code, text, time.time() - began


def parse_chain(text: str) -> dict:
    out = {}
    steady = re.search(r"STEADY \(post-warmup (\d+)\): (\d+) steps in ([\d.]+)s = ([\d.]+) fps", text)
    if steady:
        out.update({"steps": int(steady.group(2)), "seconds": float(steady.group(3)),
                    "steps_per_second": int(steady.group(2)) / float(steady.group(3))})
    final = re.search(r"final: total=([\d,]+) \(expected ([\d,]+)\) drift=(-?\d+) stamp_errors gpu=(\d+) host=(\d+) "
                      r"overflow_total=(\d+) far_migration_total=(\d+)", text)
    if final:
        out.update({"alive": int(final.group(1).replace(",", "")), "expected": int(final.group(2).replace(",", "")),
                    "drift": int(final.group(3)), "stamp_errors": int(final.group(4)) + int(final.group(5)),
                    "overflow": int(final.group(6)), "far_migration": int(final.group(7))})
    out["validation_failed"] = "VALIDATION FAILED" in text
    out["links"] = [{"label": match.group(1), "host_copy_kib_per_step": float(match.group(2)),
                     "dma_kib": float(match.group(3)), "frames": int(match.group(4))}
                    for match in re.finditer(r"\[link (\S+)\] bytes/frame: host_copy=([\d.]+) KiB dma=([\d.]+) KiB "
                                             r"over (\d+) frames", text)]
    store = re.search(r"wall store: ([\d,]+) wall particles kept of ([\d,]+)", text)
    if store:
        out["wall_store_particles"] = int(store.group(1).replace(",", ""))
        out["wall_particles_of_case"] = int(store.group(2).replace(",", ""))
    devices = re.findall(r"sim(\d+) \(dev(\d+)\)", text)
    out["devices"] = sorted({int(device) for _, device in devices})
    return out


def parse_single(text: str) -> dict:
    record = None
    for line in text.splitlines():
        if line.startswith("RESULT "):
            record = json.loads(line[len("RESULT "):])
    return record or {}


def measure_one(solver: str, devices: int, label: str, trial: int, out: pathlib.Path,
                memory_trace: bool = False) -> dict:
    """One timed run. solver: halo | crossing; devices: 1 (the headless card) or 2 (both cards, weights 1:1)."""
    if label in CHECKS:
        case_path, measure = HALO_SINGLE_TREE / CHECKS[label][0], CHECKS[label][1]
    else:
        directory, measure_single, measure_dual = CASES[label]
        case_path = halo_case(directory) if solver == "halo" else crossing_case(directory)
        measure = measure_single if devices == 1 else measure_dual
    counts = header_counts(halo_case(CASES[label][0]) if label in CASES else case_path)
    log_path = out / "runs" / f"{label}_{solver}_k{devices}_t{trial}.log"
    environment = solver_environment()
    if solver == "halo" and devices == 1:
        tree = HALO_SINGLE_TREE
        command = [PYTHON, "_run_single_baseline_bench.py", "--solver", "v7_single", "--in-flight", "2",
                   "--case", str(case_path), "--gpu-uuid", HEADLESS_UUID, "--expect-gpu", "RTX 5090",
                   "--warmup", str(WARMUP), "--measure", str(measure), "--tag", label, "--trial", str(trial)]
    else:
        tree = FROZEN_TREE if solver == "crossing" else HALO_CHAIN_TREE
        command = [PYTHON, "experiment/v7/_run_v7_chain_bench.py", "--case", str(case_path),
                   "--weights", ",".join(["1"] * devices), "--device-map", "1" if devices == 1 else "0,1",
                   "--depth", "2", "--max-steps", str(WARMUP + measure), "--warmup", str(WARMUP)]
        if devices == 2 and label in NO_SEAM_CHECK:
            command.append("--no-seam-check")
    waited = wait_until_free((1,) if devices == 1 else (0, 1))
    epoch_start = time.time()
    memory = {} if memory_trace else None
    code, text, seconds = run_process(command, tree, log_path, environment, memory=memory)
    record = {"solver": solver, "devices": devices, "case": label, "trial": trial, "exit_code": code,
              **({"host_memory": memory} if memory is not None else {}),
              "wall_seconds": round(seconds, 1), "waited_seconds": round(waited, 1), "epoch_start": epoch_start,
              "epoch_end": time.time(), "build": TAGS["crossing" if solver == "crossing" else
                                                     ("halo_single" if devices == 1 else "halo_chain")],
              "tree": str(tree), "case_path": str(case_path), "command": " ".join(command[1:]),
              "log": str(log_path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
              "gpu": "headless 5090 (index 1, uuid ae137c66)" if devices == 1 else
              "both 5090 (index 0 = display fb83f0da, index 1 = headless ae137c66)",
              "fluid_particles": counts["fluid"], "warmup": WARMUP, "measure": measure}
    if solver == "halo" and devices == 1:
        result = parse_single(text)
        record.update({"steps": measure, "steps_per_second": result.get("fps"), "alive": result.get("alive"),
                       "drift": result.get("drift"), "status_bench": result.get("status"),
                       "pool_particles": result.get("particles"), "overflow": sum(
                           (result.get("overflow_all") or {}).values()) if result else None,
                       "gpu_name": result.get("gpu")})
        ok = code == 0 and result.get("status") == "ok"
        record["wall_particles"] = counts["wall"]
        record["wall_particles_where"] = "pool"
    else:
        result = parse_chain(text)
        record.update({key: result.get(key) for key in ("steps", "steps_per_second", "alive", "drift", "overflow",
                                                         "stamp_errors", "far_migration", "links",
                                                         "wall_store_particles")})
        record["device_indices"] = result.get("devices")
        record["pool_particles"] = result.get("expected")
        ok = code == 0 and not result.get("validation_failed") and result.get("drift") == 0 \
            and result.get("steps_per_second") is not None
        if solver == "crossing":
            record["wall_particles"] = result.get("wall_store_particles")
            record["wall_particles_where"] = "store"
        else:
            record["wall_particles"] = counts["wall"]
            record["wall_particles_where"] = "pool"
    record["status"] = "ok" if ok else "failed"
    if record.get("steps_per_second"):
        rate = record["steps_per_second"]
        record["ms_per_step"] = 1000.0 / rate
        record["throughput_pool"] = rate * (record.get("pool_particles") or 0)
        record["throughput_fluid"] = rate * counts["fluid"]
    return record


def load_records(path: pathlib.Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def campaign(arguments, devices: int) -> int:
    # --out-name (default off): another directory under LOG_ROOT, e.g. the follow-up's, so that nothing of the first
    # campaign is read as done or overwritten; finish reads it as a campaign of its own (SUPPLEMENT_PHASES)
    out = LOG_ROOT / (arguments.out_name or ("single" if devices == 1 else "dual"))
    (out / "runs").mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = {(record["case"], record["solver"], record["trial"]) for record in load_records(results)
            if record.get("status") == "ok"}
    labels = [label for label, entry in CASES.items() if devices == 1 or entry[2] is not None]
    if devices == 1:
        labels += list(CHECKS)
    if arguments.only:
        labels = [label for label in labels if label in arguments.only.split(",")]
    skipped = set(filter(None, arguments.skip.split(",")))
    (out / "builds.json").write_text(json.dumps({"written": datetime.datetime.now().isoformat(timespec="seconds"),
                                                 "driver": driver_version(), **builds()}, indent=1),
                                     encoding="utf-8", newline="\n")
    telemetry = start_telemetry(out / "telemetry.csv")
    began = time.time()
    try:
        for trial in range(1, arguments.trials + 1):
            solvers = ["halo", "crossing"]
            solvers = solvers[(trial - 1) % 2:] + solvers[:(trial - 1) % 2]
            for label in labels:
                for solver in (["halo"] if label in CHECKS else solvers):
                    if (label, solver, trial) in done or f"{label}:{solver}" in skipped:
                        continue
                    print(f"[ch5_cost] {time.time() - began:7.0f} s  trial {trial}  {label:14s} {solver:8s} "
                          f"K={devices} ...", end="", flush=True)
                    record = measure_one(solver, devices, label, trial, out, memory_trace=arguments.memory_trace)
                    record["driver"] = driver_version()
                    with open(results, "a", encoding="utf-8", newline="\n") as handle:
                        handle.write(json.dumps(record) + "\n")
                    memory = record.get("host_memory")
                    memory_text = "" if not memory else (
                        f"  host: peak private {memory.get('private_peak_gib', float('nan')):.2f} GiB, available "
                        f"{memory['start_physical_available_gib']:.1f} -> min {memory['physical_available_min_gib']:.1f}"
                        f" GiB, commit available {memory['start_commit_available_gib']:.1f} -> min "
                        f"{memory['commit_available_min_gib']:.1f} GiB")
                    if record["status"] == "ok":
                        print(f" {record['steps_per_second']:8.2f} steps/s  {record['ms_per_step']:8.3f} ms  "
                              f"{record['throughput_pool'] / 1e6:7.1f} M/s pool  drift {record['drift']}  "
                              f"({record['wall_seconds']} s){memory_text}", flush=True)
                    else:
                        print(f" FAILED exit {record['exit_code']}, see {record['log']}{memory_text}", flush=True)
                        # --stop-on-memory-error (default off): the follow-up's rule, a MemoryError ends the campaign
                        if arguments.stop_on_memory_error and memory and memory.get("memory_error"):
                            print("[ch5_cost] MemoryError: campaign stopped (--stop-on-memory-error)", flush=True)
                            return 1
    finally:
        stop_telemetry(telemetry)
    print(f"[ch5_cost] done in {(time.time() - began) / 60:.1f} min", flush=True)
    return 0



# ---------------------------------------------------------------------------------------------------- packets

def command_packets(arguments) -> int:
    """B, the halo packets: one untimed chain run per (case, solver) on both cards with V7_POOL_PEAKS=1, through
    ch5_cost_packets.py (the bench unchanged, its workers read after the run)."""
    out = LOG_ROOT / "packets"
    out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, arguments.only.split(",")))          # --only (default off): these case labels
    for label, (directory, _, measure_dual) in CASES.items():
        if measure_dual is None or (only and label not in only):
            continue
        for solver in ("halo", "crossing"):
            result_path = out / f"{label}_{solver}.json"
            if result_path.exists() and json.loads(result_path.read_text(encoding="utf-8")).get("exit_code") == 0:
                continue
            tree = HALO_CHAIN_TREE if solver == "halo" else FROZEN_TREE
            case_path = halo_case(directory) if solver == "halo" else crossing_case(directory)
            command = [PYTHON, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "ch5_cost_packets.py"),
                       str(tree), str(result_path), "--case", str(case_path), "--weights", "1,1", "--device-map",
                       "0,1", "--depth", "2", "--max-steps", str(arguments.steps), "--warmup", str(arguments.steps // 2)]
            if label in NO_SEAM_CHECK:
                command.append("--no-seam-check")
            if f"{label}:{solver}" in set(filter(None, arguments.skip.split(","))):
                continue
            wait_until_free((0, 1))
            memory = {} if arguments.memory_trace else None      # --memory-trace (default off)
            code, _, seconds = run_process(command, tree, out / f"{label}_{solver}.log",
                                           solver_environment({"V7_POOL_PEAKS": "1"}), memory=memory)
            if memory is not None:
                (out / f"{label}_{solver}.memory.json").write_text(json.dumps(memory, indent=1), encoding="utf-8",
                                                                   newline="\n")
            print(f"[ch5_cost] packets {label} {solver}: exit {code} ({seconds:.0f} s)"
                  + (f", host peak private {memory.get('private_peak_gib', float('nan')):.2f} GiB" if memory else ""),
                  flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------- steady

STEADY_RUNS = {1: "C_n100_single", 2: "C_n100_dual"}
STEADY_WINDOW = (44.0, 52.0)
STEADY_SIZE = 100
# chapter 5.5.3's N = 100 long run (volume constraint on): its plateau values, for the side-by-side row only
LONG_RUN_EXTREMA = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch5_cube" / "extrema.csv"
# the existing repeat: two runs of the same case (constraint on, build 2aa9c3d) on the same two cards, both from rest
REPEAT_RUNS = ("logs/wall_store/round9/box_run/L100_dual", "logs/wall_store/round9/box_run/L100_long")
EXTREMA = ("u_min", "v_max", "v_min")


def window_extrema(directory: pathlib.Path, lower_time: float, upper_time: float) -> dict:
    import numpy as np
    from experiment.wall_crossing import cavity3d_extrema as extrema_methods
    from experiment.wall_crossing.cavity3d_round9 import METHOD, deviation, extrema_of, reference
    data = reference()
    samples, _ = extrema_methods.tube_samples(directory / "tubes")
    samples = [sample for sample in samples if lower_time - 1e-6 <= sample["time"] <= upper_time + 1e-6]
    lower, upper = extrema_methods.box_of(STEADY_SIZE)
    support = 4.0 / STEADY_SIZE
    methods = extrema_of(samples, lower, upper, STEADY_SIZE, support)
    spacing = float(upper[0] - lower[0]) / (STEADY_SIZE + 1)
    out = {"records": len(samples), "time": [min(s["time"] for s in samples), max(s["time"] for s in samples)]}
    for quantity in EXTREMA:
        _line, _along, component, _kind, _transverse = extrema_methods.specification(quantity)
        fit = methods[quantity][METHOD]
        record_values = []
        for sample in samples:
            prepared = [{"positions": sample["positions"], "volumes": sample["volumes"],
                         "values": sample["velocities"][:, component]}]
            record_values.append(extrema_methods.method_fit(prepared, lower, upper, spacing, quantity,
                                                            extrema_methods.FIT_WINDOWS[quantity],
                                                            fit["position"])["value"])
        record_values = np.array(record_values)
        reference_value = data["extrema"][quantity]["value"]
        out[quantity] = {"value": fit["value"], "position": fit["position"], "at_edge": fit["at_edge"],
                         "deviation_percent": 100.0 * deviation(fit["value"], reference_value),
                         "sem": float(record_values.std(ddof=1) / np.sqrt(record_values.size)),
                         "sem_percent": float(100.0 * record_values.std(ddof=1) / np.sqrt(record_values.size)
                                              / abs(reference_value)),
                         "reference_value": reference_value}
    return out


def series_rows(directory: pathlib.Path) -> list:
    import csv
    with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def command_steady(arguments) -> int:
    import numpy as np
    out = {"window": list(STEADY_WINDOW), "runs": {}}
    for devices, name in STEADY_RUNS.items():
        directory = LOG_ROOT / "box_run" / name
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        rows = series_rows(directory)
        window_rows = [row for row in rows if STEADY_WINDOW[0] - 1e-9 <= float(row["time"]) <= STEADY_WINDOW[1] + 1e-9]
        kinetic = np.array([float(row["kinetic_energy"]) for row in window_rows])
        fluid_alive = [int(float(row["fluid_alive"])) for row in rows if row.get("fluid_alive")]
        result = window_extrema(directory, *STEADY_WINDOW)
        whole = summary.get("whole_run", {})
        result.update({
            "name": name, "run_id": summary.get("run_id"), "device_uuid": summary.get("device_uuid"),
            "end_reason": summary.get("end_reason"), "time_end": summary.get("time"), "steps": summary.get("steps"),
            "steps_per_second": summary.get("steps_per_second"), "fluid_particles": summary.get("fluid_particles"),
            "kinetic_energy_mean": float(kinetic.mean()), "kinetic_energy_rows": int(kinetic.size),
            "kinetic_energy_sem": float(kinetic.std(ddof=1) / np.sqrt(kinetic.size)),
            "fluid_alive_min": min(fluid_alive) if fluid_alive else None,
            "fluid_alive_last": fluid_alive[-1] if fluid_alive else None,
            "lost_particles": (summary.get("fluid_particles") - min(fluid_alive)) if fluid_alive else None,
            "outside_box_count_maximum": whole.get("outside_box_count_maximum"),
            "gradient_fallbacks": whole.get("gradient_fallbacks"), "correction_fallbacks": whole.get("correction_fallbacks"),
            "overflow": whole.get("overflow"), "watch_stop": (directory / "watch_stop.json").exists(),
            "volume_constraint": summary.get("volume_constraint"), "case": summary.get("case")})
        out["runs"][devices] = result
        print(f"[ch5_cost] steady K={devices}: {result['records']} records, " + ", ".join(
            f"{quantity} {result[quantity]['deviation_percent']:+.3f} %" for quantity in EXTREMA)
            + f", KE {result['kinetic_energy_mean']:.6f}, lost {result['lost_particles']}", flush=True)
    single, dual = out["runs"][1], out["runs"][2]
    out["difference"] = {quantity: {
        "dual_minus_single_pp": dual[quantity]["deviation_percent"] - single[quantity]["deviation_percent"],
        "relative": dual[quantity]["value"] / single[quantity]["value"] - 1.0} for quantity in EXTREMA}
    out["difference"]["kinetic_energy"] = {
        "dual_minus_single": dual["kinetic_energy_mean"] - single["kinetic_energy_mean"],
        "relative": dual["kinetic_energy_mean"] / single["kinetic_energy_mean"] - 1.0}
    # the existing repeat at two devices: the common last 8 units of L100_dual (its end) in both runs
    first, second = (REPOSITORY_ROOT / path for path in REPEAT_RUNS)
    end = float(json.loads((first / "summary.json").read_text(encoding="utf-8"))["time"])
    repeat_window = (end - (STEADY_WINDOW[1] - STEADY_WINDOW[0]), end)
    repeat_a = window_extrema(first, *repeat_window)
    repeat_b = window_extrema(second, *repeat_window)
    ke_a = np.mean([float(r["kinetic_energy"]) for r in series_rows(first)
                    if repeat_window[0] - 1e-9 <= float(r["time"]) <= repeat_window[1] + 1e-9])
    ke_b = np.mean([float(r["kinetic_energy"]) for r in series_rows(second)
                    if repeat_window[0] - 1e-9 <= float(r["time"]) <= repeat_window[1] + 1e-9])
    out["repeat"] = {"runs": list(REPEAT_RUNS), "window": list(repeat_window), "first": repeat_a, "second": repeat_b,
                     "difference": {quantity: {"second_minus_first_pp": repeat_b[quantity]["deviation_percent"]
                                               - repeat_a[quantity]["deviation_percent"],
                                               "relative": repeat_b[quantity]["value"] / repeat_a[quantity]["value"] - 1.0}
                                    for quantity in EXTREMA},
                     "kinetic_energy": {"first": float(ke_a), "second": float(ke_b), "relative": float(ke_b / ke_a - 1.0)}}
    import csv
    with open(LONG_RUN_EXTREMA, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(line for line in handle if not line.startswith("#"))
                if row["N"] == "100"]
    out["long_run_plateau"] = {row["quantity"]: float(row["deviation_percent"]) for row in rows}
    out["long_run_window"] = [rows[0]["window_time_first"], rows[0]["window_time_last"]] if rows else None
    (LOG_ROOT / "steady.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("[ch5_cost] steady differences: " + json.dumps(out["difference"]), flush=True)
    print("[ch5_cost] repeat (2 devices): " + json.dumps(out["repeat"]["difference"]), flush=True)
    return 0



# ----------------------------------------------------------------------------------------------------- finish

PUBLISHED = {"2d_two_in_flight_range": (768.0, 806.0), "check_2d_8m": (806.06, 805.51, 806.84),
             "check_3d_8m_b4_ms": 58.4}


def telemetry_rows(path: pathlib.Path) -> list:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("timestamp"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            moment = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            number = lambda text: float(re.sub(r"[^\d.]", "", text) or "nan")
            rows.append({"unix": moment, "index": int(parts[1]), "sm": number(parts[2]), "power": number(parts[4]),
                         "temperature": number(parts[5]), "utilization": number(parts[6]), "memory": number(parts[7])})
        except ValueError:
            continue
    return rows


def card_activity(rows: list, start: float, end: float) -> dict:
    out = {}
    for index in (0, 1):
        chosen = [row for row in rows if row["index"] == index and start <= row["unix"] <= end]
        if not chosen:
            continue
        busy = [row for row in chosen if row["utilization"] >= 50]
        out[index] = {"samples": len(chosen), "utilization_mean": statistics.mean(r["utilization"] for r in chosen),
                      "memory_max_mib": max(r["memory"] for r in chosen),
                      "sm_mhz_median_busy": statistics.median(r["sm"] for r in busy) if busy else None,
                      "power_w_median_busy": statistics.median(r["power"] for r in busy) if busy else None}
    return out


def write_csv(path: pathlib.Path, header: list, rows: list, comments: list = ()) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        for comment in comments:
            handle.write(f"# {comment}\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def number_text(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}"


def write_markdown(summary: dict, derived: dict, halo_out: dict, published: dict) -> None:
    """logs/ch5_cost/finish.md: the report's tables (A, B), from the same numbers as the CSV files."""
    def mean(key, index=0):
        return summary[key][index] if key in summary else None
    lines = ["# ch5_cost finish tables", "", "## A: one card (index 1)", "",
             "| case | fluid | halo walls (pool) | crossing walls (store) | ms/step halo | ms/step crossing | "
             "halo M/s pool / fluid | crossing M/s | crossing / halo pool (range) | fluid (range) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label in CASES:
        halo, crossing = summary.get(("halo", 1, label)), summary.get(("crossing", 1, label))
        if not halo:
            continue
        ratio = derived[("halo", 1, label)]["ratio"]
        lines.append(
            f"| {label} | {halo['fluid']:,} | {halo['wall']:,} | {crossing['wall']:,} | " if crossing else
            f"| {label} | {halo['fluid']:,} | {halo['wall']:,} | (not run) | ")
        lines[-1] += (f"{halo['ms'][0]:.3f} | " + (f"{crossing['ms'][0]:.3f} | " if crossing else "- | ")
                      + f"{halo['pool_rate'][0] / 1e6:.1f} / {halo['fluid_rate'][0] / 1e6:.1f} | "
                      + (f"{crossing['pool_rate'][0] / 1e6:.1f} | " if crossing else "- | ")
                      + (f"{ratio[0]:.4f} ({ratio[1]:.4f}-{ratio[2]:.4f}) | {ratio[3]:.4f} ({ratio[4]:.4f}-{ratio[5]:.4f}) |"
                         if ratio[0] is not None else "- | - |"))
    lines += ["", "## B: two cards", "",
              "| case | ms/step halo | ms/step crossing | halo M/s pool / fluid | crossing M/s | crossing / halo pool | "
              "fluid | efficiency halo (range) | efficiency crossing (range) |", "|---|---|---|---|---|---|---|---|---|"]
    for label, entry in CASES.items():
        if entry[2] is None:
            continue
        halo, crossing = summary.get(("halo", 2, label)), summary.get(("crossing", 2, label))
        ratio = derived[("halo", 2, label)]["ratio"]
        eff_h = derived[("halo", 2, label)]["efficiency"]
        eff_c = derived.get(("crossing", 2, label), {"efficiency": [None] * 3})["efficiency"]
        text = lambda e: f"{e[0]:.4f} ({e[1]:.4f}-{e[2]:.4f})" if e[0] is not None else "-"
        lines.append(f"| {label} | {halo['ms'][0]:.3f} | " + (f"{crossing['ms'][0]:.3f}" if crossing else "-")
                     + f" | {halo['pool_rate'][0] / 1e6:.1f} / {halo['fluid_rate'][0] / 1e6:.1f} | "
                     + (f"{crossing['pool_rate'][0] / 1e6:.1f}" if crossing else "-")
                     + (f" | {ratio[0]:.4f} | {ratio[3]:.4f}" if ratio[0] is not None else " | - | -")
                     + f" | {text(eff_h)} | {text(eff_c)} |")
    lines += ["", "## B: halo packets per step and direction (timed-run bytes; packet-run particles)", "",
              "| solver | case | direction | bytes (timed) | bytes (packet run) | modelled | particles |", "|---|---|---|---|---|---|---|"]
    for (solver, label, direction), value in halo_out.items():
        timed = statistics.mean(value["timed"]) if value["timed"] else float("nan")
        lines.append(f"| {solver} | {label} | {direction} | {timed:,.0f} | {value['packet']:,.0f} | "
                     f"{value['modelled']:,.0f} | {value['particles']:,.1f} |")
    lines += ["", "## checks against chapter 4", "", "```", json.dumps(published, indent=1), "```"]
    newline = chr(10)
    (LOG_ROOT / "finish.md").write_text(newline.join(lines) + newline, encoding="utf-8", newline=newline)


# the 2026-12-08 follow-up (the 32M crossing runs once the host memory was freed): its own run directories; the
# halo runs measured again there are kept apart as "halo_remeasured" (the first campaign's halo values stay as they
# are) and are the crossing runs' reference within the follow-up (the trials interleaved as in the first campaign)
FIRST_CAMPAIGN, SUPPLEMENT = "2026-12-07", "2026-12-08"
PHASES = (("single", 1, FIRST_CAMPAIGN), ("dual", 2, FIRST_CAMPAIGN),
          ("single_supplement", 1, SUPPLEMENT), ("dual_supplement", 2, SUPPLEMENT))
MEMORY_KEYS = ("start_physical_available_gib", "start_commit_available_gib", "start_commit_limit_gib",
               "start_disk_c_free_gib", "load_private_max_gib", "load_private_max_at_seconds", "load_end_seconds",
               "load_commit_available_min_gib", "load_physical_available_min_gib", "plateau_private_gib",
               "private_peak_gib", "working_set_peak_gib", "private_max_at_seconds",
               "physical_available_min_gib", "commit_available_min_gib")


def memory_phases(path: pathlib.Path) -> dict:
    """The loading phase of one run from its host-memory samples (every 0.5 s): the solver process's private commit
    rises while the case is built and uploaded, then drops to a plateau that holds while it steps (a bench may rise
    again at its end-of-run readback). plateau = the median private commit over the middle half of the run; the
    loading ends at the first sample after the loading maximum that is within 1 % of the plateau."""
    if not path.exists():
        return {}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) == 5 and parts[2]:
            rows.append([float(value) for value in parts])
    if len(rows) < 8:
        return {}
    middle = sorted(row[2] for row in rows[len(rows) // 4: 3 * len(rows) // 4])
    plateau = middle[len(middle) // 2]
    first_half = rows[: len(rows) // 2]
    peak_index = max(range(len(first_half)), key=lambda index: first_half[index][2])
    end_index = next((index for index in range(peak_index, len(rows)) if rows[index][2] <= 1.01 * plateau), len(rows) - 1)
    load = rows[: end_index + 1]
    return {"load_private_max_gib": rows[peak_index][2], "load_private_max_at_seconds": rows[peak_index][0],
            "load_end_seconds": rows[end_index][0], "plateau_private_gib": plateau,
            "load_commit_available_min_gib": min(row[4] for row in load),
            "load_physical_available_min_gib": min(row[3] for row in load)}


def command_finish(arguments) -> int:
    records = []
    supplement_records = []
    for phase, devices, campaign_name in PHASES:
        rows = telemetry_rows(LOG_ROOT / phase / "telemetry.csv")
        for record in load_records(LOG_ROOT / phase / "results.jsonl"):
            record["campaign"] = campaign_name
            if campaign_name == SUPPLEMENT:
                supplement_records.append(record)
                if record["solver"] == "halo":
                    record["solver"] = "halo_remeasured"
            if record.get("status") != "ok":
                continue
            # runs measured before the fix above carry the chain's device indices under "devices"
            if isinstance(record.get("devices"), list):
                record["device_indices"] = record["devices"]
            record["devices"] = devices
            record["activity"] = card_activity(rows, record["epoch_start"], record["epoch_end"])
            records.append(record)
    checks = {"runs": len(records)}
    # throughput.csv: every measurement
    header = ["solver", "machine", "driver", "gpu", "devices", "case", "fluid_particles", "wall_particles",
              "wall_particles_where", "pool_particles", "trial", "steps", "ms_per_step", "throughput_pool",
              "throughput_fluid"]
    order = {label: index for index, label in enumerate(list(CASES) + list(CHECKS))}
    records.sort(key=lambda r: (r["devices"], order[r["case"]], r["solver"], r["trial"]))
    rows = []
    def gpu_text(record):
        return "1 (headless, uuid ae137c66)" if record["devices"] == 1 else "0+1 (0 = display fb83f0da, 1 = headless ae137c66)"
    for record in records:
        if record["campaign"] != FIRST_CAMPAIGN:
            continue
        rows.append([record["solver"], MACHINE, record.get("driver", ""), gpu_text(record), record["devices"], record["case"],
                     record["fluid_particles"], record["wall_particles"], record["wall_particles_where"],
                     record["pool_particles"], record["trial"], record["steps"], f"{record['ms_per_step']:.5f}",
                     f"{record['throughput_pool']:.6e}", f"{record['throughput_fluid']:.6e}"])
    if supplement_records:
        supplement_rows = []
        for record in sorted(supplement_records, key=lambda r: (r["devices"], order[r["case"]], r["trial"], r["solver"])):
            ok = record.get("status") == "ok"
            memory = dict(record.get("host_memory") or {})
            memory.update(memory_phases((REPOSITORY_ROOT / record["log"]).with_suffix(".memory.csv")))
            supplement_rows.append([
                record["solver"], MACHINE, record.get("driver", ""), gpu_text(record), record["devices"], record["case"],
                record["fluid_particles"], record.get("wall_particles") or "", record.get("wall_particles_where", ""),
                record.get("pool_particles") or "", record["trial"], record.get("steps") or "",
                f"{record['ms_per_step']:.5f}" if ok else "", f"{record['throughput_pool']:.6e}" if ok else "",
                f"{record['throughput_fluid']:.6e}" if ok else "", record["campaign"], record.get("status"),
                record.get("exit_code"), int(bool(memory.get("memory_error"))), record.get("wall_seconds"),
                *(number_text(memory.get(key), 5) for key in MEMORY_KEYS)])
        write_csv(DATA / "throughput_supplement.csv", header + ["campaign", "status", "exit_code", "memory_error",
                                                                "wall_seconds", *MEMORY_KEYS], supplement_rows, [
            "5.5.4 follow-up (2026-12-08): the 32M runs once the host memory was freed (single: square_5640, cube_312; "
            "dual: cube_312), every run of that campaign (failed ones too); the columns of throughput.csv, then:",
            "solver halo_remeasured = the halo solver measured again in this campaign (interleaved with crossing as in "
            "the first; throughput.csv keeps the first campaign's values unchanged)",
            "host memory (GiB, Windows' figures, experiment/wall_crossing/host_memory.py): start_* = the system before the "
            "run (available physical memory, available commit, commit limit = RAM + page file, free space on C:); "
            "load_* = the loading phase from the samples (every 0.5 s): the solver process's largest private commit, "
            "when (seconds after the start), when the loading ended (the first sample after that maximum within 1 % of "
            "plateau_private = the median over the middle half of the run, i.e. stepping), the system's smallest "
            "available commit / physical memory in it; private_peak / working_set_peak = Windows' peaks of the solver "
            "process over the whole run (a one-card chain bench rises again at its end-of-run readback); "
            "private_max_at_seconds = when the sampled private commit was largest; *_min = the system's smallest "
            "available physical memory / commit during the whole run"])
    write_csv(DATA / "throughput.csv", header, rows, [
        "5.5.4 A (devices 1) and B (devices 2): one row per timed run; throughput in particle-steps per second "
        "(pool = particles in the solver's particle pool, the halo solver's walls included; fluid = fluid particles only)",
        "solver: crossing = th554 build 8fc99303 (chain bench, 1 or 2 slabs); halo = chapter 4 (1 card: v7-single-rc4.1 "
        "single-device bench, 2 cards: v7-rc4 chain bench); depth 2 (two steps in flight), warmup 1000, no per-kernel timing",
        "case check_2d_8m / check_3d_8m_b4: halo only, chapter 4's own cases, the check against its published numbers"])
    # summary
    groups = {}
    for record in records:
        groups.setdefault((record["solver"], record["devices"], record["case"]), []).append(record)
    def stats(values):
        return statistics.mean(values), min(values), max(values)
    summary_rows = []
    summary = {}
    for (solver, devices, label), group in sorted(groups.items(), key=lambda item: (item[0][1], order[item[0][2]], item[0][0])):
        if len({r["campaign"] for r in group}) != 1:
            raise SystemExit(f"{solver} K={devices} {label}: runs of two campaigns in one group")
        entry = {"trials": len(group), "fluid": group[0]["fluid_particles"], "wall": group[0]["wall_particles"],
                 "where": group[0]["wall_particles_where"], "pool": group[0]["pool_particles"],
                 "campaign": group[0]["campaign"],
                 "ms": stats([r["ms_per_step"] for r in group]),
                 "pool_rate": stats([r["throughput_pool"] for r in group]),
                 "fluid_rate": stats([r["throughput_fluid"] for r in group]),
                 "by_trial": {r["trial"]: r for r in group}}
        summary[(solver, devices, label)] = entry
    summary_header = ["solver", "devices", "case", "dimension", "fluid_particles", "wall_particles",
                      "wall_particles_where", "pool_particles", "trials", "ms_per_step_mean", "ms_per_step_min",
                      "ms_per_step_max", "throughput_pool_mean", "throughput_pool_min", "throughput_pool_max",
                      "throughput_fluid_mean", "throughput_fluid_min", "throughput_fluid_max",
                      "ratio_pool_crossing_over_halo", "ratio_pool_min", "ratio_pool_max",
                      "ratio_fluid_crossing_over_halo", "ratio_fluid_min", "ratio_fluid_max",
                      "efficiency_two_cards", "efficiency_min", "efficiency_max", "campaign",
                      "ratio_pool_vs_first_campaign_halo", "ratio_fluid_vs_first_campaign_halo"]
    derived = {}
    for (solver, devices, label), entry in summary.items():
        ratio = [None] * 6
        efficiency = [None] * 3
        first_halo_ratio = [None] * 2
        # the pair of one campaign: a crossing group against the halo of its own campaign (the follow-up's crossing
        # against halo_remeasured), a halo group against the crossing of its own campaign
        if solver == "crossing":
            crossing = entry
            halo = summary.get(("halo_remeasured" if entry["campaign"] == SUPPLEMENT else "halo", devices, label))
            first = summary.get(("halo", devices, label))
            if entry["campaign"] == SUPPLEMENT and first:
                first_halo_ratio = [entry["pool_rate"][0] / first["pool_rate"][0],
                                    entry["fluid_rate"][0] / first["fluid_rate"][0]]
        else:
            halo = entry
            crossing = summary.get(("crossing", devices, label))
            if crossing and crossing["campaign"] != entry["campaign"]:
                crossing = None
        if halo and crossing:
            trials = sorted(set(halo["by_trial"]) & set(crossing["by_trial"]))
            pool_ratios = [crossing["by_trial"][t]["throughput_pool"] / halo["by_trial"][t]["throughput_pool"] for t in trials]
            fluid_ratios = [crossing["by_trial"][t]["throughput_fluid"] / halo["by_trial"][t]["throughput_fluid"] for t in trials]
            ratio = [crossing["pool_rate"][0] / halo["pool_rate"][0], min(pool_ratios), max(pool_ratios),
                     crossing["fluid_rate"][0] / halo["fluid_rate"][0], min(fluid_ratios), max(fluid_ratios)]
        if devices == 2 and (solver, 1, label) in summary:
            single = summary[(solver, 1, label)]
            values = [r["throughput_pool"] / (2.0 * single["pool_rate"][0]) for r in entry["by_trial"].values()]
            efficiency = [entry["pool_rate"][0] / (2.0 * single["pool_rate"][0]), min(values), max(values)]
        derived[(solver, devices, label)] = {"ratio": ratio, "efficiency": efficiency,
                                             "first_halo_ratio": first_halo_ratio}
        summary_rows.append([solver, devices, label, 3 if label.startswith(("cube", "check_3d")) else 2, entry["fluid"],
                             entry["wall"], entry["where"], entry["pool"], entry["trials"],
                             *(f"{value:.5f}" for value in entry["ms"]), *(f"{value:.6e}" for value in entry["pool_rate"]),
                             *(f"{value:.6e}" for value in entry["fluid_rate"]),
                             *(number_text(value, 5) for value in ratio), *(number_text(value, 5) for value in efficiency),
                             entry["campaign"], *(number_text(value, 5) for value in first_halo_ratio)])
    write_csv(DATA / "throughput_summary.csv", summary_header, summary_rows, [
        "5.5.4 A/B: per (solver, devices, case) the mean and range (min, max) over the trials; throughput in "
        "particle-steps per second",
        "ratio_* = crossing / halo at the same devices and case (mean / mean; min, max of the trial-wise ratios, trial k "
        "of one solver against trial k of the other); on both solvers' rows",
        "efficiency_two_cards = two-card throughput / (2 x the same solver's one-card throughput of A), mean / mean; min, "
        "max = each two-card trial against the one-card mean (the fallback definition of the brief, not eq. mgpu-eta); "
        "pool and fluid counts give the same value",
        "campaign: 2026-12-07 = A/B as first measured; 2026-12-08 = the follow-up with the 32M crossing runs (host memory "
        "freed): its crossing rows' ratio_* are against halo_remeasured (the halo solver measured again, interleaved, in "
        "the same campaign; the first campaign's halo rows are unchanged), ratio_*_vs_first_campaign_halo against the "
        "first campaign's halo means; crossing square_5640 on two cards (2026-12-07) gets its efficiency from the "
        "follow-up's one-card run"])
    # halo.csv
    halo_rows = []
    halo_out = {}
    for label, (_, _, measure_dual) in CASES.items():
        if measure_dual is None:
            continue
        for solver in ("halo", "crossing"):
            packet_path = LOG_ROOT / "packets" / f"{label}_{solver}.json"
            packet = json.loads(packet_path.read_text(encoding="utf-8")) if packet_path.exists() else {"workers": []}
            timed = summary.get((solver, 2, label))
            for worker in packet["workers"]:
                timed_bytes = [link["host_copy_kib_per_step"] * 1024.0 for record in (timed["by_trial"].values() if timed else [])
                               for link in record.get("links") or [] if link["label"] == worker["label"]]
                regions = worker["regions"]
                halo_rows.append([solver, label, 2, worker["label"],
                                  number_text(statistics.mean(timed_bytes), 7) if timed_bytes else "",
                                  number_text(min(timed_bytes), 7) if timed_bytes else "",
                                  number_text(max(timed_bytes), 7) if timed_bytes else "",
                                  number_text(worker["host_copy_bytes_per_step"], 7),
                                  number_text(worker["particles_per_step"], 7),
                                  *(number_text((regions.get(name) or {}).get("particles_mean"), 7)
                                    for name in ("inner", "outer", "migrant")),
                                  (regions.get("inner") or {}).get("bytes_per_particle", ""),
                                  (regions.get("migrant") or {}).get("bytes_per_particle", ""),
                                  worker["fixed_bytes"], worker["dma_bytes"], worker["frames"]])
                halo_out[(solver, label, worker["label"])] = {
                    "timed": timed_bytes, "packet": worker["host_copy_bytes_per_step"],
                    "modelled": worker["modelled_bytes_per_step"], "particles": worker["particles_per_step"]}
    write_csv(DATA / "halo.csv", ["solver", "case", "devices", "direction", "bytes_per_step_mean",
                                  "bytes_per_step_min", "bytes_per_step_max", "bytes_per_step_packet_run",
                                  "particles_per_step", "particles_inner_layer", "particles_outer_layer",
                                  "particles_migrants", "bytes_per_layer_particle", "bytes_per_migrant",
                                  "fixed_bytes_per_step", "dma_bytes_per_step", "packet_run_steps"], halo_rows, [
        "5.5.4 B: the halo packet of each direction (s0_to_s1 = card 0 -> card 1) per step, equal weights",
        "bytes_per_step_*: the host copy of the timed runs (live bytes of the packet; mean, min, max over the trials, each "
        "the run's own mean over all its steps); bytes_per_step_packet_run and particles_*: one untimed run of "
        "packet_run_steps steps with V7_POOL_PEAKS=1 (particles per step = mean live slots of the packet's regions: two "
        "ghost layers (inner, outer) and the migrants)",
        "the halo solver's layers carry its wall particles (they are in its pool); the crossing solver's carry fluid only; "
        "fixed = voxel lists + count and stamp words (copied whole); dma = the whole staging buffer, read back and "
        "uploaded every step"])
    checks["halo_packets"] = {f"{solver} {label} {direction}": value for (solver, label, direction), value in halo_out.items()}
    # checks against chapter 4
    published = {}
    for label in [label for label in CASES if label.startswith("square")]:
        entry = summary.get(("halo", 1, label))
        if entry:
            published[label] = {"throughput_pool_mean_M": entry["pool_rate"][0] / 1e6,
                                "inside_768_806": PUBLISHED["2d_two_in_flight_range"][0] <= entry["pool_rate"][0] / 1e6
                                <= PUBLISHED["2d_two_in_flight_range"][1]}
    entry = summary.get(("halo", 1, "check_2d_8m"))
    if entry:
        published["check_2d_8m"] = {"throughput_pool_M": [value / 1e6 for value in entry["pool_rate"]],
                                    "published_M": PUBLISHED["check_2d_8m"],
                                    "difference_percent": 100.0 * (entry["pool_rate"][0] / 1e6 / PUBLISHED["check_2d_8m"][0] - 1.0)}
    entry = summary.get(("halo", 1, "check_3d_8m_b4"))
    if entry:
        published["check_3d_8m_b4"] = {"ms_per_step": list(entry["ms"]), "published_ms": PUBLISHED["check_3d_8m_b4_ms"],
                                       "difference_percent": 100.0 * (entry["ms"][0] / PUBLISHED["check_3d_8m_b4_ms"] - 1.0)}
    checks["published"] = published
    checks["bad_runs"] = [f"{r['solver']} K={r['devices']} {r['case']} t{r['trial']}" for r in records
                          if r.get("drift") not in (0, None) or (r.get("overflow") or 0) != 0]
    checks["activity"] = {f"{r['solver']} K={r['devices']} {r['case']} t{r['trial']}": r["activity"] for r in records}
    checks["wall_store"] = {f"{r['case']} K={r['devices']}": r["wall_particles"] for r in records if r["solver"] == "crossing"}
    checks["drivers"] = sorted({r.get("driver") for r in records})
    (LOG_ROOT / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8", newline="\n")
    # steady_devices.csv
    steady_path = LOG_ROOT / "steady.json"
    if steady_path.exists():
        steady = json.loads(steady_path.read_text(encoding="utf-8"))
        steady_rows = []
        for devices, run in sorted(steady["runs"].items()):
            steady_rows.append([devices, f"{steady['window'][0]:g}-{steady['window'][1]:g}", run["records"],
                                *(f"{run[q]['value']:.7f}" for q in EXTREMA),
                                *(f"{run[q]['deviation_percent']:.4f}" for q in EXTREMA),
                                f"{run['kinetic_energy_mean']:.6f}", run["lost_particles"],
                                f"{run['time'][0]:.2f}-{run['time'][1]:.2f}",
                                *(f"{run[q]['sem_percent']:.4f}" for q in EXTREMA), run["kinetic_energy_rows"],
                                run["gradient_fallbacks"], run["correction_fallbacks"], run["outside_box_count_maximum"],
                                run["overflow"], run["name"]])
        write_csv(DATA / "steady_devices.csv",
                  ["devices", "window", "records", "u_min", "v_max", "v_min", "u_min_deviation_percent",
                   "v_max_deviation_percent", "v_min_deviation_percent", "kinetic_energy_mean", "lost_particles",
                   "record_times", "u_min_sem_percent", "v_max_sem_percent", "v_min_sem_percent",
                   "kinetic_energy_samples", "gradient_fallbacks", "correction_fallbacks", "outside_box_maximum",
                   "overflow", "run"], steady_rows, [
            "5.5.4 C: the N = 100 cube (fluid 101^3, Re = 1000, h = 4 dx, crossing walls, volume constraint off), from rest "
            "to t = 52 L/U on one card (index 0) and on two cards (0 + 1, weights 1:1), th554 build",
            "u_min, v_max, v_min: the direct fit (ch5_cube / report 15.2, method iii) of all tube records with 44 <= t <= 52 "
            "pooled; deviation_percent = 100 (|value| / |Albensoeder & Kuhlmann 2005 table 10| - 1); *_sem_percent: "
            "per-record fits, standard deviation / sqrt(records), in percent of the reference (records are correlated)",
            "kinetic_energy_mean: the runs' sample rows in the window (every 2000 steps = 0.12: box_run's --sample-time 0.1 taken to a multiple of the defrag cadence), the solver's kinetic energy "
            "(sum m |v|^2 / 2 over the fluid, box_run's series.csv); lost_particles: initial fluid - the smallest alive "
            "count of the run; fallbacks: the solver's gradient / correction fallback counters over the whole run"])
    write_markdown(summary, derived, halo_out, published)
    print(json.dumps(published, indent=1))
    print(f"[ch5_cost] finish: {len(records)} runs, bad {checks['bad_runs']}, drivers {checks['drivers']}")
    return 0


# ------------------------------------------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cases")
    for name in ("single", "dual"):
        command = sub.add_parser(name)
        command.add_argument("--trials", type=int, default=3)
        command.add_argument("--only", default="", help="comma-separated case labels")
        command.add_argument("--skip", default="", help="comma-separated LABEL:SOLVER pairs not to run")
        command.add_argument("--out-name", default="", help="default off: the run directory under logs/ch5_cost "
                             "(default single / dual); the 2026-12-08 follow-up uses single_supplement / dual_supplement")
        command.add_argument("--memory-trace", action="store_true", help="default off: record the host memory")
        command.add_argument("--stop-on-memory-error", action="store_true",
                             help="default off: end the campaign at the first run that fails with MemoryError")
    packets = sub.add_parser("packets")
    packets.add_argument("--steps", type=int, default=2000)
    packets.add_argument("--skip", default="", help="comma-separated LABEL:SOLVER pairs not to run")
    packets.add_argument("--only", default="", help="default off: comma-separated case labels")
    packets.add_argument("--memory-trace", action="store_true", help="default off: record the host memory")
    sub.add_parser("steady")
    sub.add_parser("finish")
    arguments = parser.parse_args()
    if arguments.command == "cases":
        return command_cases(arguments)
    if arguments.command == "single":
        return campaign(arguments, 1)
    if arguments.command == "dual":
        return campaign(arguments, 2)
    if arguments.command == "packets":
        return command_packets(arguments)
    if arguments.command == "steady":
        return command_steady(arguments)
    return command_finish(arguments)


if __name__ == "__main__":
    sys.exit(main())
