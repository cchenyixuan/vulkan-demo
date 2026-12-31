"""free_surface_ablation_runs.py - the runs behind section 8.8 of claude/free_surface_dam_break.md (free-surface
scheme variants, one rule taken away at a time), from a list, one run per card at a time.

    run      --manifest FILE [--devices 0,1] [--root logs/v13/ablation/runs] [--experiment Experimental_data.csv]
    status   --manifest FILE [--root ...]
    cases    (lists the case keys)

FILE: one run per line, "VARIANT CASE REPETITION" (# starts a comment). VARIANT as for
compile_free_surface_variants.py (A, D2, E1-R4, A-R9+R10 ...), with two additions handled here: the scheme B runs the
case file with numerics.use_kcg_correction: false (case*_nokgc.yaml), the pseudo-rule K1 (A-K1, D2-R4+K1) runs
the case file with physics.initial_state: hydrostatic (case*_hydrostatic.yaml; only the dam-break cases have one),
and the pseudo-rule C20 runs the case file with physics.cfl: 0.2 (case*_cfl020.yaml) for three quarters of the
steps and of the state cadence (the same physical time).
CASE: a key of CASES below. The run's folder is ROOT/VARIANT/CASE_r<REPETITION>.

A run that has its DONE file is skipped, so the same command continues an interrupted list; a folder without DONE
is moved aside (..._incomplete<n>) and the run starts again. The list is read again before every run: lines may be
added while it is being worked on. A file ROOT/STOP ends the work after the runs in progress. The work also ends
when the disk has less than 20 GB free.

Every run: the tracked single-card command (_run_v13_chain_bench.py --warmup 0 --no-seam-check --weights 1
--device-map CARD --dump-state-series), V13_SPV_DIR = the variant's folder (not set for A: the tracked SPIR-V), every
other V13_* variable unset. A run that takes more than twice its usual time (CASES) is stopped and counts as failed.
Afterwards the run's numbers go to numbers.json and the full states are deleted:

    film, still   free_surface_cases.py summary: most particles deeper than half a spacing in a wall, the fastest
                  particle (from --fastest-after on), and for the still tank the rise of the centre of mass and the
                  root mean square speed at 1.8 s
    tank          the same, and dam_global_series.py reduce-ours: the peak of the water level at the end wall and the
                  kinetic energy at 0.428 s
    drop          free_surface_cases.py drop: the error against the exact solution
    spheric       spheric2_probes.py crop-ours --follow while the run goes on (regions/, one full state in ten kept),
                  reduce-ours (probes.npz), spheric2_run_numbers.py (needs --experiment); the kept states are deleted
                  afterwards, regions/ stays
    all           lost particles and voxel overflows from run.log, the wall time

DONE holds the status: ok, failed (the solver ended without its last line, or the numbers could not be made) or
timeout."""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time

REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
PYTHON = sys.executable
ANALYSIS = "experiment/v13/analysis"
MINIMUM_FREE_BYTES = 20e9

# key: case file, steps, state cadence, kind, usual wall time of the whole run in seconds (one RTX 5090)
CASES = {
    "S1": ("cases/film_floor_1layer_dx10mm/case.yaml", 15484, 774, "film", 60.0),
    "S2": ("cases/film_floor_2layers_dx10mm/case.yaml", 15484, 774, "film", 60.0),
    "S3": ("cases/film_boxtop_1layer_dx10mm/case.yaml", 15484, 774, "film", 150.0),
    "S4": ("cases/stillwater3d_dx888_adami_free_surface/case.yaml", 12838, 642, "still", 120.0),
    "S5": ("cases/dambreak3d_dx444_adami_tall/case.yaml", 19257, 500, "tank", 330.0),
    "S6": ("cases/free_surface_drop_dx4mm/case.yaml", 501, 167, "drop", 40.0),
    "SPH10": ("cases/dambreak3d_spheric2_dx10mm/case_nu1e6.yaml", 46508, 77, "spheric", 720.0),
    "SPH20": ("cases/dambreak3d_spheric2_dx20mm/case_nu1e6.yaml", 23254, 39, "spheric", 150.0),
    "SPH5": ("cases/dambreak3d_spheric2_dx5mm/case_nu1e6.yaml", 92894, 155, "spheric", 7200.0),
    "STILL10S": ("cases/stillwater3d_dx888_adami_free_surface/case.yaml", 64190, 3210, "still", 480.0),
}
FASTEST_AFTER = {"S2": 0.7}
print_lock = threading.Lock()


def say(text: str) -> None:
    with print_lock:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def split_variant(variant: str) -> tuple:
    """(shader variant for compile_free_surface_variants, case file suffix, factor on the step numbers)."""
    scheme, _, rules = variant.partition("-")
    rule_list = [rule for rule in rules.split("+") if rule]
    suffix, step_factor = "", 1.0
    if scheme == "B":
        suffix += "_nokgc"
    if "K1" in rule_list:
        rule_list.remove("K1")
        suffix += "_hydrostatic"
    if "C20" in rule_list:
        rule_list.remove("C20")
        suffix += "_cfl020"
        step_factor = 0.15 / 0.20
    return scheme + ("-" + "+".join(rule_list) if rule_list else ""), suffix, step_factor


def case_file(key: str, suffix: str) -> pathlib.Path:
    base = REPOSITORY / CASES[key][0]
    return base.with_name(base.stem + suffix + base.suffix)


def read_manifest(path: pathlib.Path) -> list:
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("#")[0].split()
        if len(fields) == 3:
            runs.append((fields[0], fields[1], int(fields[2])))
    return runs


def run_folder(root: pathlib.Path, run: tuple) -> pathlib.Path:
    variant, key, repetition = run
    return root / variant / f"{key}_r{repetition}"


def time_step_of(case: pathlib.Path) -> float:
    import yaml
    physics = yaml.safe_load(case.read_text(encoding="utf-8"))["physics"]
    return float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])


def tool(arguments: list, log: pathlib.Path) -> int:
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(str(item) for item in arguments)}\n")
        handle.flush()
        return subprocess.run([PYTHON, "-X", "utf8", *[str(item) for item in arguments]], cwd=REPOSITORY,
                              env=environment, stdout=handle, stderr=subprocess.STDOUT).returncode


def log_numbers(log_path: pathlib.Path) -> dict:
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    final = re.search(r"final: total=([\d,]+) \(expected ([\d,]+)\) drift=(-?\d+).*?overflow_total=(\d+)", text)
    seconds = re.search(r"TOTAL: \d+ steps in ([\d.]+)s", text)
    return {"finished": final is not None,
            "lost": -int(final.group(3)) if final else float("nan"),
            "overflow": int(final.group(4)) if final else float("nan"),
            "seconds": float(seconds.group(1)) if seconds else float("nan")}


def small_case_numbers(folder: pathlib.Path, key: str, case: pathlib.Path) -> dict:
    import numpy as np
    kind = CASES[key][3]
    post = folder / "post.log"
    numbers = {}
    if kind == "drop":
        if tool([f"{ANALYSIS}/free_surface_cases.py", "drop", "--series", folder / "series", "--out",
                 folder / "drop.npz", "--time-step", time_step_of(case)], post) != 0:
            return {}
        with np.load(folder / "drop.npz") as stored:
            numbers["drop_error"] = float(stored["error"]) if bool(stored["error_complete"]) else float("nan")
            numbers["drop_centre_pressure_error"] = [float(value) for value in stored["centre_pressure_error"]]
            numbers["fastest"] = float(stored["fastest"].max())
            numbers["in_walls"] = 0
            numbers["states"] = int(len(stored["time"]))
        return numbers
    if tool([f"{ANALYSIS}/free_surface_cases.py", "summary", "--series", folder / "series", "--out",
             folder / "summary.npz", "--time-step", time_step_of(case)], post) != 0:
        return {}
    with np.load(folder / "summary.npz") as stored:
        late = stored["time"] >= FASTEST_AFTER.get(key, 0.0) - 1e-9
        numbers["in_walls"] = int(np.nanmax(stored["in_walls"]))
        numbers["fastest"] = float(np.nanmax(stored["fastest"][late])) if late.any() else float("nan")
        numbers["fastest_any_time"] = float(np.nanmax(stored["fastest"]))
        numbers["states"] = int(len(stored["time"]))
        numbers["last_time"] = float(stored["time"][-1])
        if kind == "still":
            index = int(np.argmin(np.abs(stored["time"] - 1.8)))
            first_height = float(np.load(case.parent / "fluid.npy", mmap_mode="r")[:, 2].mean())
            numbers["centre_rise_18"] = float(stored["centre"][index][2] - first_height)
            numbers["centre_rise_end"] = float(stored["centre"][-1][2] - first_height)
            numbers["velocity_rms_18"] = float(stored["velocity_rms"][index])
            numbers["velocity_rms_end"] = float(stored["velocity_rms"][-1])
    if kind == "tank":
        if tool([f"{ANALYSIS}/dam_global_series.py", "reduce-ours", "--series", folder / "series", "--case", case,
                 "--out", folder / "global.npz"], post) != 0:
            return {}
        with np.load(folder / "global.npz") as stored:
            index = int(np.argmin(np.abs(stored["time"] - 0.428)))
            numbers["end_wall_peak"] = float(np.nanmax(stored["end_wall_level"]))
            numbers["kinetic_0428"] = float(stored["kinetic_energy"][index])
            numbers["kinetic_end"] = float(stored["kinetic_energy"][-1])
    return numbers


def delete_states(series: pathlib.Path) -> None:
    for path in series.glob("step_*.npz"):
        path.unlink()
    if series.is_dir() and not any(series.iterdir()):
        series.rmdir()


def one_run(root: pathlib.Path, run: tuple, device: int, experiment: str) -> str:
    variant, key, repetition = run
    shader_variant, suffix, step_factor = split_variant(variant)
    case = case_file(key, suffix)
    case_path, steps, cadence, kind, usual = CASES[key]
    steps, cadence = int(round(steps * step_factor)), int(round(cadence * step_factor))
    folder = run_folder(root, run)
    if folder.exists():
        number = 1
        while folder.with_name(f"{folder.name}_incomplete{number}").exists():
            number += 1
        folder.rename(folder.with_name(f"{folder.name}_incomplete{number}"))
    (folder / "series").mkdir(parents=True)
    status = {"variant": variant, "case": key, "repetition": repetition, "device": device,
              "case_file": str(case.relative_to(REPOSITORY)).replace("\\", "/"), "status": "failed"}
    if not case.is_file():
        status["reason"] = f"no case file {case}"
        (folder / "DONE").write_text(json.dumps(status, indent=1), encoding="utf-8")
        return "failed"
    environment = {name: value for name, value in os.environ.items() if not name.startswith("V13_")}
    environment.update(PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1",
                       VK_LOADER_LAYERS_DISABLE="VK_LAYER_KHRONOS_validation")
    if shader_variant != "A":
        environment["V13_SPV_DIR"] = str(root.parent / "spv" / shader_variant)
    command = [PYTHON, "experiment/v13/_run_v13_chain_bench.py", "--case", str(case), "--warmup", "0", "--max-steps",
               str(steps), "--defrag-cadence", str(cadence), "--no-seam-check", "--weights", "1", "--device-map",
               str(device), "--dump-state-series", str(folder / "series")]
    log_path = folder / "run.log"
    follower = None
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=REPOSITORY, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if kind == "spheric":
            follower = subprocess.Popen(
                [PYTHON, "-X", "utf8", f"{ANALYSIS}/spheric2_probes.py", "crop-ours", "--series",
                 str(folder / "series"), "--case", str(case), "--out", str(folder / "regions"), "--follow",
                 str(log_path), "--keep-every", "10"],
                cwd=REPOSITORY, env=dict(environment, OPENBLAS_NUM_THREADS="1"),
                stdout=open(folder / "crop.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        try:
            exit_code = process.wait(timeout=2.0 * usual)
            timed_out = False
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            exit_code, timed_out = -1, True
    status["wall_seconds"] = round(time.time() - started, 1)
    status["exit_code"] = exit_code
    if "TOTAL" not in log_path.read_text(errors="replace"):
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\nTOTAL (run ended without its last line)\n")
    if follower is not None:
        follower.wait()
    numbers = log_numbers(log_path)
    if timed_out:
        status["status"] = "timeout"
        status["reason"] = f"more than twice the usual {usual:.0f} s"
    elif not numbers["finished"]:
        status["reason"] = "the solver ended without its final line"
    else:
        if kind == "spheric":
            post = folder / "post.log"
            made = tool([f"{ANALYSIS}/spheric2_probes.py", "reduce-ours", "--regions", folder / "regions", "--case",
                         case, "--out", folder / "probes.npz"], post) == 0
            made = made and tool([f"{ANALYSIS}/spheric2_run_numbers.py", "numbers", "--run", folder, "--case", case,
                                  "--experiment", experiment, "--out", folder / "spheric.json"], post) == 0
            extra = json.loads((folder / "spheric.json").read_text(encoding="utf-8")) if made else {}
        else:
            extra = small_case_numbers(folder, key, case)
        if extra:
            numbers.update(extra)
            status["status"] = "ok"
        else:
            status["reason"] = "the numbers could not be made (post.log)"
    numbers.update(status)
    (folder / "numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    if status["status"] == "ok" or timed_out or not numbers["finished"]:
        delete_states(folder / "series")
    (folder / "DONE").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status["status"]


def compile_missing(root: pathlib.Path, runs: list) -> bool:
    needed = sorted({split_variant(variant)[0] for variant, _, _ in runs} - {"A"})
    missing = [variant for variant in needed if not (root.parent / "spv" / variant / "MACROS.txt").is_file()]
    if not missing:
        return True
    result = subprocess.run([PYTHON, "-X", "utf8", "experiment/v13/compile_free_surface_variants.py", *missing,
                             "--out-root", str(root.parent / "spv")], cwd=REPOSITORY)
    return result.returncode == 0


def work(root: pathlib.Path, manifest: pathlib.Path, device: int, experiment: str, claimed: set,
         claim_lock: threading.Lock) -> None:
    while True:
        if (root / "STOP").exists():
            say(f"card {device}: STOP file, ending")
            return
        if shutil.disk_usage(root).free < MINIMUM_FREE_BYTES:
            say(f"card {device}: less than 20 GB free, ending")
            return
        with claim_lock:
            pending = [run for run in read_manifest(manifest)
                       if run not in claimed and not (run_folder(root, run) / "DONE").is_file()]
            if not pending:
                return
            run = pending[0]
            claimed.add(run)
            if not compile_missing(root, [run]):
                say(f"card {device}: {run[0]} does not compile, skipped")
                continue
        say(f"card {device}: {run[0]} {run[1]} r{run[2]} starts")
        try:
            status = one_run(root, run, device, experiment)
        except Exception as error:  # the list goes on; the run has no DONE file and shows as pending
            status = f"error: {error!r}"
        folder = run_folder(root, run)
        numbers = (json.loads((folder / "numbers.json").read_text(encoding="utf-8"))
                   if (folder / "numbers.json").is_file() else {})
        say(f"card {device}: {run[0]} {run[1]} r{run[2]} {status}, {numbers.get('wall_seconds', float('nan')):.0f} s, "
            f"lost {numbers.get('lost')}, in walls {numbers.get('in_walls')}, fastest "
            f"{numbers.get('fastest', float('nan')):.2f} m/s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status"):
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--root", default=str(REPOSITORY / "logs" / "v13" / "ablation" / "runs"))
        if name == "run":
            sub.add_argument("--devices", default="0,1")
            sub.add_argument("--experiment", default="")
    commands.add_parser("cases")
    arguments = parser.parse_args()
    if arguments.command == "cases":
        for key, (case, steps, cadence, kind, usual) in CASES.items():
            print(f"{key:9s} {case}  {steps} steps, state every {cadence}, {kind}, usual {usual:.0f} s")
        return 0
    root = pathlib.Path(arguments.root)
    manifest = pathlib.Path(arguments.manifest)
    runs = read_manifest(manifest)
    if arguments.command == "status":
        counts = {}
        for run in runs:
            done = run_folder(root, run) / "DONE"
            state = json.loads(done.read_text(encoding="utf-8"))["status"] if done.is_file() else "pending"
            counts[state] = counts.get(state, 0) + 1
            if state not in ("ok", "pending"):
                print(f"  {run[0]} {run[1]} r{run[2]}: {state}")
        print(f"{len(runs)} runs: " + ", ".join(f"{count} {state}" for state, count in sorted(counts.items())))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    unknown = sorted({key for _, key, _ in runs} - set(CASES))
    if unknown:
        raise SystemExit(f"unknown case key(s) {unknown}")
    if any(CASES[key][3] == "spheric" for _, key, _ in runs) and not pathlib.Path(arguments.experiment).is_file():
        raise SystemExit("the SPHERIC runs need --experiment (the measured table, outside the repository)")
    if not compile_missing(root, runs):
        raise SystemExit("a variant does not compile")
    claimed, claim_lock = set(), threading.Lock()
    threads = [threading.Thread(target=work, args=(root, manifest, int(device), arguments.experiment, claimed,
                                                   claim_lock))
               for device in arguments.devices.split(",")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    say("list done" if not (root / "STOP").exists() else "stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
