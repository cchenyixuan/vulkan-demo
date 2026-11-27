"""
general_geometry_guard.py - the limit of the general geometry's gradient guard (spec const 144, shaders/
wall_boundary.glsl; claude/general_geometry_report.md section 3.2): the distribution of the condition estimate
||A_f||_F ||A_f^-1||_F of the near-wall fluid particles on frozen states of the box and of the 60 degree triangle,
the limit = 10 x the box's largest value, and how many particles of each state the limit would trigger.

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_guard measure --device 1
    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_guard late --device 1

measure: frozen_evaluate.py --fluid-inverse (the guard off: the default limit was 0 when it was run) on every state of
BOX_STATES and TRIANGLE_STATES; writes logs/general_geometry/guard/guard.json and
claude/general_geometry/tables/guard.md (the limit = 10 x the box's largest estimate).
late: the same on the last checkpoint of each general-path cavity group, the guard on (the limit of guard.json);
writes guard_late.json and claude/general_geometry/tables/guard_late.md.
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

OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "guard"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "") / "tables"   # round2: round 2
BOX_STATES = (
    ("cavity box (half-spaces), t = 1.5", "cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml",
     "logs/general_geometry/regression/box_run/state_n250/checkpoints/c0000050000.npz"),
    ("hydrostatic box (half-spaces), t = 2.04", "cases/general_geometry/hydrostatic_2d_box_half_spaces/case.yaml",
     "logs/general_geometry/guard/box_run/hydrostatic_2d_box_half_spaces/checkpoints/c0000068000.npz"),
    ("hydrostatic box (half-spaces), t = 2.55", "cases/general_geometry/hydrostatic_2d_box_half_spaces/case.yaml",
     "logs/general_geometry/guard/box_run/hydrostatic_2d_box_half_spaces/checkpoints/c0000085000.npz"),
)
TRIANGLE_STATES = (
    ("triangle, t = 2.04", "cases/general_geometry/hydrostatic_2d_triangle/case.yaml",
     "logs/general_geometry/guard/box_run/hydrostatic_2d_triangle/checkpoints/c0000068000.npz"),
    ("triangle, t = 2.55", "cases/general_geometry/hydrostatic_2d_triangle/case.yaml",
     "logs/general_geometry/guard/box_run/hydrostatic_2d_triangle/checkpoints/c0000085000.npz"),
)
PERCENTILES = (50.0, 90.0, 99.0, 99.9, 100.0)


def estimates(case: str, state: str, device: int, out: pathlib.Path) -> tuple:
    command = [sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"),
               "--repo", str(REPOSITORY_ROOT), "--case", str(REPOSITORY_ROOT / case), "--state",
               str(REPOSITORY_ROOT / state), "--device", str(device), "--out", str(out), "--sort-voxel-lists",
               "--split", "--fluid-inverse"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env={**__import__("os").environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
    if result.returncode != 0:
        raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
    data = np.load(out)
    inverse = data["fluid_inverse"]
    near = (inverse[:, 7] != 0.0) | (inverse[:, 6] != 0.0)
    return inverse[near, 6].astype(np.float64), data["positions"][near].astype(np.float64)


def measure(arguments) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for group, states in (("box", BOX_STATES), ("triangle", TRIANGLE_STATES)):
        for label, case, state in states:
            values, positions = estimates(case, state, arguments.device, OUT / "evaluation.npz")
            order = np.argsort(values)[::-1][:5]
            results[label] = {"group": group, "count": int(values.size),
                              "percentiles": {f"{p:g}": float(np.percentile(values, p)) for p in PERCENTILES},
                              "largest_at": [[float(v), positions[i, :2].round(5).tolist()]
                                             for v, i in zip(values[order], order)],
                              "values": values.tolist()}
            print(f"[guard] {label}: {values.size:,} near-wall particles, condition estimate "
                  + ", ".join(f"p{p:g} {np.percentile(values, p):.4g}" for p in PERCENTILES), flush=True)
    box_maximum = max(results[label]["percentiles"]["100"] for label, *_ in BOX_STATES)
    limit = 10.0 * box_maximum
    lines = ["| 状态 | 近壁粒子 | 中位数 | p90 | p99 | p99.9 | 最大 | 超过界限的粒子 |", "|---|---|---|---|---|---|---|---|"]
    for label, entry in results.items():
        values = np.asarray(entry["values"])
        entry["above_limit"] = int((values > limit).sum())
        percentiles = entry["percentiles"]
        lines.append(f"| {label} | {entry['count']:,} | {percentiles['50']:.4g} | {percentiles['90']:.4g} | "
                     f"{percentiles['99']:.4g} | {percentiles['99.9']:.4g} | {percentiles['100']:.4g} | "
                     f"{entry['above_limit']} |")
    lines.append(f"\n界限 = 10 × 盒子的最大值 {box_maximum:.4g} = **{limit:.4g}**")
    summary = {"box_maximum": box_maximum, "limit": limit,
               "states": {label: {key: value for key, value in entry.items() if key != "values"}
                          for label, entry in results.items()}}
    (OUT / "guard.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "guard.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    (OUT / "evaluation.npz").unlink(missing_ok=True)
    return 0


CAVITY = "logs/general_geometry/cavity/cavity"


def late_states() -> tuple:
    """The last checkpoint of the first run of each general-path cavity group (4.1.3 / 4.3; the runs after the junction
    rule of commit 7233c43)."""
    states = []
    for name, case in (("half_spaces_fix_r1", "cavity_2d_n250_box_half_spaces"),
                       ("rot30_all_fix_r1", "cavity_2d_n250_rot30_all"),
                       ("rot30_walls_fix_r2", "cavity_2d_n250_rot30_walls")):
        checkpoints = sorted((REPOSITORY_ROOT / CAVITY / name / "checkpoints").glob("c*.npz"))
        if checkpoints:
            last = checkpoints[-1]
            states.append((f"cavity {name}, step {int(last.stem[1:]):,}", f"cases/general_geometry/{case}/case.yaml",
                           str(last.relative_to(REPOSITORY_ROOT)).replace("\\", "/")))
    return tuple(states)


def late(arguments) -> int:
    """The condition estimates on the late states of the cavity runs, against the limit of guard.json (the guard is on
    in these evaluations, so a trigger shows as a value above the limit: the estimate is stored before the inverse is
    replaced)."""
    limit = json.loads((OUT / "guard.json").read_text(encoding="utf-8"))["limit"]
    lines = ["| 状态 | 近壁粒子 | 中位数 | p99 | p99.9 | 最大 | 超过界限的粒子 |", "|---|---|---|---|---|---|---|"]
    results = {}
    for label, case, state in late_states():
        values, positions = estimates(case, state, arguments.device, OUT / "evaluation.npz")
        order = np.argsort(values)[::-1][:5]
        results[label] = {"count": int(values.size), "above_limit": int((values > limit).sum()),
                          "percentiles": {f"{p:g}": float(np.percentile(values, p)) for p in PERCENTILES},
                          "largest_at": [[float(v), positions[i, :2].round(5).tolist()]
                                         for v, i in zip(values[order], order)]}
        percentiles = results[label]["percentiles"]
        lines.append(f"| {label} | {values.size:,} | {percentiles['50']:.4g} | {percentiles['99']:.4g} | "
                     f"{percentiles['99.9']:.4g} | {percentiles['100']:.4g} | {results[label]['above_limit']} |")
        print(f"[guard] {label}: max {percentiles['100']:.4g}, above limit {results[label]['above_limit']}", flush=True)
    lines.append(f"\n界限 {limit:.4g}（guard.json）")
    (OUT / "guard_late.json").write_text(json.dumps({"limit": limit, "states": results}, indent=1), encoding="utf-8")
    (TABLES / "guard_late.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    (OUT / "evaluation.npz").unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    measure_parser = commands.add_parser("measure")
    measure_parser.add_argument("--device", type=int, default=1)
    late_parser = commands.add_parser("late")
    late_parser.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"measure": measure, "late": late}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
