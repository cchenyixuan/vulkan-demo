"""
supervised.py - a long run of an application case with a watchdog: the run is started again (it resumes from its
checkpoint) when its process fails or its heartbeat stops.

    .venv/Scripts/python.exe -m experiment.app_cases.supervised --tool rotating_lid --retries 5 -- \
        run --name re1854_n064 --device 1

Everything after "--" goes to the tool (experiment.app_cases.<tool>). One process is one segment; common.run_case
writes <run>/heartbeat.json at every sample. A segment without a heartbeat for --heartbeat-timeout seconds (before
the first one: --boot-timeout, the case generation of a large case takes minutes) is killed with its process tree.
Exit code 0: the run ended (converged, the maximum time, the stop file); 3: the run failed its own checks (a lost
particle, a non-finite value, the mean density): no retry; anything else (a crash, a stall): started again, at most
--retries times. Output: <run>/run.out (every segment), <run>/supervisor.jsonl (one line per segment).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.app_cases import common                               # noqa: E402
from experiment.wall_crossing.cavity_run import kill_process_tree     # noqa: E402

FAILED_EXIT_CODE = 3
POLL_SECONDS = 20.0


def run_segment(command: list, environment: dict, directory: pathlib.Path, heartbeat_timeout: float,
                boot_timeout: float) -> tuple:
    """One process. Returns (exit code, "exit" | "stalled")."""
    heartbeat = directory / "heartbeat.json"
    started = time.time()
    with open(directory / "run.out", "a", encoding="utf-8", newline="\n") as output:
        output.write(f"\n===== segment started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        output.flush()
        process = subprocess.Popen(command, cwd=REPOSITORY_ROOT, env=environment, stdout=output,
                                   stderr=subprocess.STDOUT)
        while True:
            try:
                return process.wait(timeout=POLL_SECONDS), "exit"
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if heartbeat.exists() and heartbeat.stat().st_mtime >= started:
                silent, limit = now - heartbeat.stat().st_mtime, heartbeat_timeout
            else:
                silent, limit = now - started, boot_timeout
            if silent > limit:
                output.write(f"\n===== no heartbeat for {silent:.0f} s: killing the process tree =====\n")
                output.flush()
                kill_process_tree(process.pid)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass
                return -1, "stalled"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tool", required=True, choices=("rotating_lid", "taylor_couette_cells", "wavy_taylor_couette"))
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--heartbeat-timeout", type=float, default=1800.0)
    parser.add_argument("--boot-timeout", type=float, default=3600.0)
    parser.add_argument("tool_arguments", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    forwarded = arguments.tool_arguments[1:] if arguments.tool_arguments[:1] == ["--"] else arguments.tool_arguments
    name = forwarded[forwarded.index("--name") + 1]
    devices = forwarded[forwarded.index("--device") + 1].split(",") if "--device" in forwarded else ["1"]
    suffix = forwarded[forwarded.index("--suffix") + 1] if "--suffix" in forwarded else ""
    label = name + (f"_k{len(devices)}" if len(devices) > 1 else "") + suffix
    directory = common.run_directory(arguments.tool, label)
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1")
    environment.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
    for attempt in range(arguments.retries + 1):
        command = [sys.executable, "-m", f"experiment.app_cases.{arguments.tool}",
                   *[item for item in forwarded if not (attempt > 0 and item == "--fresh")]]
        started = time.time()
        exit_code, reason = run_segment(command, environment, directory, arguments.heartbeat_timeout,
                                        arguments.boot_timeout)
        with open(directory / "supervisor.jsonl", "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"attempt": attempt, "exit_code": exit_code, "reason": reason,
                                     "started": started, "ended": time.time(), "command": command[2:]}) + "\n")
        print(f"[supervised] {label}: attempt {attempt} ended with exit code {exit_code} ({reason})", flush=True)
        if exit_code == 0 and reason == "exit":
            return 0
        if exit_code == FAILED_EXIT_CODE and reason == "exit":
            return FAILED_EXIT_CODE
    print(f"[supervised] {label}: giving up after {arguments.retries + 1} attempts", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
