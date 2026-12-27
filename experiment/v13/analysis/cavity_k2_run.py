"""cavity_k2_run.py RESOLUTION [RESOLUTION ...] - the 2-D lid-driven cavity, Re = 1000, crossing walls, on TWO cards
(two slabs), with the protocol of the thesis' one-card runs (experiment/wall_crossing/ch5_cavity2d.py run: sample and
snapshot every 0.18, t_end 100.08, window = the last 20 time units), from the same frozen build.

Run from the frozen checkout (vulkan-demo-wall-crossing-th554run, 8fc99303), with WALL_CROSSING_LOG_ROOT set:
the runs go to <log root>/cavity/k2_n<resolution>. The same command line as the one-card runs except
--slabs 2 --device-map 0,1 and both cards' UUIDs."""
import os
import pathlib
import sys
import time

tree = pathlib.Path.cwd().resolve()
sys.path.insert(0, str(tree))
from experiment.validation import cavity_campaign          # noqa: E402
from experiment.wall_crossing import cavity_run            # noqa: E402
from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun   # noqa: E402

if pathlib.Path(cavity_run.__file__).resolve().parents[2] != tree:
    sys.exit(f"experiment resolved to {cavity_run.__file__}, not to {tree}")
if "WALL_CROSSING_LOG_ROOT" not in os.environ:
    sys.exit("set WALL_CROSSING_LOG_ROOT")
UUIDS = ["fb83f0dafd9e1d38dc05e7ae643e22a8", "ae137c668a40f5acaab90a83f7cda175"]        # Vulkan device 0, 1
T_END, T_MAX, AVERAGE_SPAN, SAMPLE_TIME = 100.08, 120.08, 20.0, 0.18

status = 0
for resolution in (int(text) for text in sys.argv[1:]):
    case = f"cases/lid_driven_cavity_2d_n{resolution}_xi0p001_eps0p0025_crossing_constraint_off/case.yaml"
    name = f"k2_n{resolution}"
    environment = cavity_campaign.environment("release", "v7")
    environment["OPENBLAS_NUM_THREADS"] = "1"
    root = LOG_ROOT / "cavity"
    run_directory = root / name
    root.mkdir(parents=True, exist_ok=True)
    output_path = root / f"{name}.out"
    base_command = [sys.executable, "-m", "experiment.wall_crossing.cavity_runner_entry", "--solver", "v7",
                    "--expect", "release", "--slabs", "2", "--device-map", "0,1", "--require-uuid", ",".join(UUIDS),
                    "--case", case, "--run-dir", str(run_directory), "--t-end", f"{T_END:g}", "--t-max", f"{T_MAX:g}",
                    "--average-span", f"{AVERAGE_SPAN:g}", "--sample-time", f"{SAMPLE_TIME:g}",
                    "--snapshot-time", f"{SAMPLE_TIME:g}"]
    exit_code = None
    started = time.time()
    with LoggedRun(kind="cavity", case=case, gpu_uuids=UUIDS) as record:
        record.extra.update({"name": name, "t_end": T_END, "tool": "scratchpad cavity_k2_run.py (two slabs)",
                             "frozen_tree": str(tree), "run_directory": f"cavity/{name}"})
        run_directory.mkdir(parents=True, exist_ok=True)
        attempts = []
        for attempt in range(3):
            holds_run = ((run_directory / "samples.jsonl").exists()
                         or (run_directory / "checkpoints" / "manifest.jsonl").exists())
            command = base_command + (["--resume"] if holds_run else [])
            exit_code, reason = cavity_run.run_segment(command, environment, output_path, run_directory)
            attempts.append({"attempt": attempt, "resumed": holds_run, "exit_code": exit_code, "reason": reason})
            print(f"[k2] {name}: segment {attempt} ended with exit code {exit_code} ({reason})", flush=True)
            if exit_code == 0 or exit_code == cavity_run.INVARIANT_EXIT_CODE:
                break
            time.sleep(30)
        record.extra["segments"] = attempts
        record.extra["status"] = "ok" if exit_code == 0 else f"failed: runner exit code {exit_code}"
        record.record["command"] = " ".join(base_command[1:])
    print(f"[k2] {name}: exit {exit_code}, {(time.time() - started) / 3600:.2f} h", flush=True)
    if exit_code != 0:
        status = 1
        break
sys.exit(status)
