"""
thesis_check.py - the thesis checks of phase 2 round 5 (claude/thesis_check_report.md): sections 3.1-3.9. Tables and
figures in claude/thesis_check/, logs in logs/geometry_p2/round5/.

    python -m experiment.wall_crossing.thesis_check bisect --ratio 40 --floor 0.25 --device 1 --uuid ... \
        --worktree ../vulkan-demo-wall-crossing-p2r5run2            3.7: the largest stable CFL (to 0.01)
    python -m experiment.wall_crossing.thesis_check trial --ratio 40 --floor 0.25 --cfl 0.15 --viscosity-factor 0.5 ...
                                                                    3.7.2: one run to t = 2
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round5"
CACHE = ROUND / "thesis_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "thesis_check"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
PYTHON = sys.executable


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 3.7 stability
BISECT = ROUND / "bisect"
UNSTABLE_SPEED = 1.5          # x the inner cylinder's speed (Omega1 R1 = 1): a larger speed by t = 2 is a blow-up
STABILITY_TIME = 2.0


def trial_case(ratio: int, floor: float, cfl: float, viscosity_factor: float = 1.0) -> pathlib.Path:
    """BISECT/cases/<name>/case.yaml: taylor_couette_2d_r<ratio>_fitted_flush_relax_cfl0p075 (phase 1's default walls)
    with that CFL, numerics.wall_crossing.distance_floor_factor and (factor != 1) the viscosity scaled (a case-local
    materials.yaml); the material library given by its absolute path."""
    name = f"r{ratio}_floor{floor:g}_cfl{cfl:.3f}" + (f"_nu{viscosity_factor:g}" if viscosity_factor != 1.0 else "")
    source = CASES / f"taylor_couette_2d_r{ratio}_fitted_flush_relax_cfl0p075" / "case.yaml"
    text = source.read_text(encoding="utf-8")
    for old, new in (("  cfl: 0.075\n", f"  cfl: {cfl:.4f}\n"),
                     ("  wall_crossing:\n    geometry:\n",
                      f"  wall_crossing:\n    distance_floor_factor: {floor:g}\n    geometry:\n")):
        if text.count(old) != 1:
            raise ValueError(f"{source}: expected one {old!r}")
        text = text.replace(old, new)
    directory = BISECT / "cases" / name
    directory.mkdir(parents=True, exist_ok=True)
    library_line = next(line for line in text.splitlines() if line.startswith("material_library: "))
    library = (source.parent / library_line.split(": ", 1)[1]).resolve()
    if viscosity_factor != 1.0:
        materials = library.read_text(encoding="utf-8")
        materials = materials.replace("  viscosity: 0.025\n", f"  viscosity: {0.025 * viscosity_factor:g}\n")
        (directory / "materials.yaml").write_text(f"# {library} with the viscosity x {viscosity_factor:g}\n" + materials,
                                                  encoding="utf-8", newline="\n")
        library = directory / "materials.yaml"
    text = text.replace(library_line, f"material_library: {library.as_posix()}")
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    return directory / "case.yaml"


def run_trial(ratio: int, floor: float, cfl: float, device: int, uuid: str, worktree: pathlib.Path,
              viscosity_factor: float = 1.0) -> dict:
    """One run to STABILITY_TIME from the frozen worktree; cached in BISECT/trials.jsonl."""
    case = trial_case(ratio, floor, cfl, viscosity_factor)
    name = case.parent.name
    record_path = BISECT / "trials.jsonl"
    if record_path.exists():
        for line in record_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["name"] == name:
                return entry
    environment = dict(os.environ, TAYLOR_COUETTE_OUT_ROOT=str(BISECT / "couette"),
                       WALL_CROSSING_LOG_ROOT=str(BISECT / "logs"), OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    log = BISECT / "logs" / f"{name}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as handle:
        completed = subprocess.run([PYTHON, "-m", "experiment.wall_crossing.taylor_couette", "run", "--ratio", str(ratio),
                                    "--case", str(case), "--name", name, "--device", str(device), "--uuid", uuid,
                                    "--time", f"{STABILITY_TIME:g}", "--average", "0.5", "--sample-time", "0.05"],
                                   cwd=worktree, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    summary_path = BISECT / "couette" / name / "summary.json"
    entry = {"name": name, "ratio": ratio, "floor": floor, "cfl": cfl, "viscosity_factor": viscosity_factor,
             "exit": completed.returncode}
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        import csv
        with open(BISECT / "couette" / name / "history.csv", encoding="utf-8") as history_handle:
            speeds = [float(row["speed_maximum"]) for row in csv.DictReader(history_handle)]
        entry.update({"time": summary["time"], "speed_maximum": max(speeds), "alive_constant": summary["alive_constant"],
                      "timestep": summary["timestep"]})
        entry["stable"] = bool(summary["alive_constant"] and max(speeds) <= UNSTABLE_SPEED
                               and summary["time"] >= STABILITY_TIME - 1e-6)
    else:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
        entry.update({"stable": False, "error": " / ".join(tail)[-400:]})
    with open(record_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(f"[thesis_check] {name}: {'stable' if entry['stable'] else 'UNSTABLE'} "
          f"(max speed {entry.get('speed_maximum', float('nan')):.3f}, exit {entry['exit']})", flush=True)
    return entry


def bisect(arguments) -> int:
    """The largest stable CFL to within 0.01: a stable lower and an unstable upper bound (the upper one doubled while
    it is stable), then halving."""
    worktree = pathlib.Path(arguments.worktree).resolve()

    def stable(cfl: float) -> bool:
        return run_trial(arguments.ratio, arguments.floor, round(cfl, 4), arguments.device, arguments.uuid, worktree)["stable"]

    low, high = arguments.low, arguments.high
    if not stable(low):
        print(f"[thesis_check] the lower bound {low} is unstable too", flush=True)
        while low > 0.005 and not stable(low / 2.0):
            low /= 2.0
        high, low = low, low / 2.0
    while stable(high):
        low, high = high, high * 2.0
        if high > 2.0:
            break
    while high - low > 0.01 + 1e-9:
        middle = round(0.5 * (low + high), 4)
        if stable(middle):
            low = middle
        else:
            high = middle
    result = {"ratio": arguments.ratio, "floor": arguments.floor, "largest_stable": low, "smallest_unstable": high}
    with open(BISECT / "bisect.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(f"[thesis_check] R1/h = {arguments.ratio}, floor {arguments.floor} dx: stable up to CFL {low:.4f}, unstable at "
          f"{high:.4f}", flush=True)
    return 0


def trial(arguments) -> int:
    entry = run_trial(arguments.ratio, arguments.floor, arguments.cfl, arguments.device, arguments.uuid,
                      pathlib.Path(arguments.worktree).resolve(), arguments.viscosity_factor)
    return 0 if entry["stable"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("bisect", "trial"):
        sub = commands.add_parser(name)
        sub.add_argument("--ratio", type=int, required=True)
        sub.add_argument("--floor", type=float, required=True)
        sub.add_argument("--device", type=int, required=True)
        sub.add_argument("--uuid", required=True)
        sub.add_argument("--worktree", required=True)
        if name == "bisect":
            sub.add_argument("--low", type=float, required=True, help="a CFL expected stable")
            sub.add_argument("--high", type=float, required=True, help="a CFL expected unstable")
        else:
            sub.add_argument("--cfl", type=float, required=True)
            sub.add_argument("--viscosity-factor", type=float, default=1.0)
    arguments = parser.parse_args()
    return {"bisect": bisect, "trial": trial}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
