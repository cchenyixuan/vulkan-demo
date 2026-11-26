"""
general_geometry_regression.py - the regression of the general geometry, phase 1 (claude/general_geometry_report.md
section 4.1): the box keeps its code path and its results bit for bit; the box written as half-spaces goes the general
path and differs by rounding (and by what the general path defines differently).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression spirv --base <checkout>
    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression frozen --base <checkout> --device 1
    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression half-spaces --device 1

spirv        every SPIR-V file of experiment/v7/shaders/spv against the base checkout's: byte-identical, changed, new,
             gone; every simple / adami module must be byte-identical (the non-crossing builds).
frozen       the frozen states (logs/general_geometry/regression/box_run/state_*/checkpoints): frozen_evaluate.py
             --sort-voxel-lists --split by the base checkout twice and by this checkout twice (the fused pass and force
             once, recorded as the step records them); every output field compared bit for bit (base vs base again,
             this vs this again, base vs this).
half-spaces  the 2-D frozen state evaluated with the box case (box path) and with the box as four half-spaces
             (cases/general_geometry/cavity_2d_n250_box_half_spaces: the general path) by this checkout: rows that
             differ, the largest difference over the field's rms, all rows and the rows farther than h from the two lid
             corners (where the general path takes v_w from the crossed primitive's body, the lid, while the case files
             make the corner walls static).
Writes logs/general_geometry/regression/*.json and claude/general_geometry/tables/regression_*.md.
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

OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "regression"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / "tables"
FIELDS = ("density_rate", "acceleration", "shift", "correction_inverse", "density_gradient_kernel_sum")
STATES = {
    "n250": ("cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml",
             "box_run/state_n250/checkpoints/c0000050000.npz"),
    "n50_3d": ("cases/cavity3d_re1000_n50_hdx4_crossing/case.yaml", "box_run/state_n50/checkpoints/c0000008000.npz"),
}
HALF_SPACE_CASE = "cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml"
PYTHON = sys.executable


def environment() -> dict:
    values = dict(os.environ)
    values.update({"OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
    return values


def evaluate(repo: pathlib.Path, case: str, state: pathlib.Path, device: int, out: pathlib.Path,
             fluid_inverse: bool = False) -> None:
    command = [PYTHON, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"), "--repo", str(repo),
               "--case", str((REPOSITORY_ROOT / case).resolve()), "--state", str(state), "--device", str(device),
               "--out", str(out), "--sort-voxel-lists", "--split"] + (["--fluid-inverse"] if fluid_inverse else [])
    result = subprocess.run(command, env=environment(), capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"frozen_evaluate {repo.name} {case}: exit {result.returncode}\n{result.stdout[-3000:]}\n"
                           f"{result.stderr[-3000:]}")
    print(f"[regression] {(result.stdout.strip().splitlines() or [''])[-1]}", flush=True)


def compare(first: dict, second: dict, rows=None) -> dict:
    result = {}
    for field in FIELDS:
        a, b = np.asarray(first[field]), np.asarray(second[field])
        if rows is not None:
            a, b = a[rows], b[rows]
        if a.dtype == np.float32:
            differs = (a.view(np.uint32) != b.view(np.uint32)).reshape(a.shape[0], -1)
        else:
            differs = (a != b).reshape(a.shape[0], -1)
        difference = np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(a.shape[0], -1)
        scale = float(np.sqrt(np.mean(np.asarray(first[field], dtype=np.float64) ** 2))) or 1.0
        result[field] = {"rows": int(differs.any(axis=1).sum()), "of": int(a.shape[0]),
                         "largest": float(difference.max()) if difference.size else 0.0,
                         "largest_over_rms": float(difference.max() / scale) if difference.size else 0.0,
                         "rms": scale}
    return result


def cell(entry: dict) -> str:
    if entry["rows"] == 0:
        return "逐位相同"
    return f"{entry['rows']:,} / {entry['of']:,} 行；最大差 {entry['largest_over_rms']:.1e} 均方根"


def spirv(arguments) -> int:
    base = pathlib.Path(arguments.base).resolve() / "experiment" / "v7" / "shaders" / "spv"
    this = REPOSITORY_ROOT / "experiment" / "v7" / "shaders" / "spv"
    names = sorted({path.name for path in base.glob("*.spv")} | {path.name for path in this.glob("*.spv")})
    result = {"identical": [], "changed": [], "new": [], "gone": []}
    for name in names:
        old, new = base / name, this / name
        if not old.exists():
            result["new"].append(name)
        elif not new.exists():
            result["gone"].append(name)
        elif old.read_bytes() == new.read_bytes():
            result["identical"].append(name)
        else:
            result["changed"].append(name)
    crossing_changed = [name for name in result["changed"] if "wall_crossing" in name]
    other_changed = [name for name in result["changed"] if "wall_crossing" not in name]
    summary = {key: len(value) for key, value in result.items()}
    summary.update({"changed_crossing": len(crossing_changed), "changed_other": other_changed,
                    "identical_non_crossing": len([name for name in result["identical"] if "wall_crossing" not in name]),
                    "files": result})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spirv.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "files"}, indent=1))
    return 0 if not other_changed and not result["gone"] else 1


def frozen(arguments) -> int:
    base = pathlib.Path(arguments.base).resolve()
    out = OUT / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    lines = ["| 冻结状态 | 比较 | " + " | ".join(FIELDS) + " |", "|---|---|" + "---|" * len(FIELDS)]
    for label in arguments.labels.split(","):
        case, state = STATES[label]
        state_path = OUT / state
        paths = {}
        for build, repo in (("base", base), ("base_again", base), ("this", REPOSITORY_ROOT),
                            ("this_again", REPOSITORY_ROOT)):
            paths[build] = out / f"{label}_{build}.npz"
            evaluate(repo, case, state_path, arguments.device, paths[build])
        loaded = {build: dict(np.load(path)) for build, path in paths.items()}
        summary[label] = {}
        for name, (first, second) in (("base vs base_again", ("base", "base_again")),
                                      ("this vs this_again", ("this", "this_again")),
                                      ("base vs this", ("base", "this"))):
            entry = compare(loaded[first], loaded[second])
            summary[label][name] = entry
            lines.append(f"| {label} | {name} | " + " | ".join(cell(entry[field]) for field in FIELDS) + " |")
    (OUT / "frozen.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "regression_frozen.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    identical = all(entry["rows"] == 0 for label in summary for entry in summary[label]["base vs this"].values())
    return 0 if identical else 1


def half_spaces(arguments) -> int:
    out = OUT / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    case, state = STATES["n250"]
    state_path = OUT / state
    box_path, general_path = out / "n250_this_box.npz", out / "n250_this_half_spaces.npz"
    evaluate(REPOSITORY_ROOT, case, state_path, arguments.device, box_path)
    evaluate(REPOSITORY_ROOT, HALF_SPACE_CASE, state_path, arguments.device, general_path, fluid_inverse=True)
    box, general = dict(np.load(box_path)), dict(np.load(general_path))
    positions = box["positions"].astype(np.float64)
    support = 0.02
    corners = np.array([[-0.502, 0.502], [0.502, 0.502]])
    corner_distance = np.min(np.linalg.norm(positions[:, None, :2] - corners[None, :, :], axis=2), axis=1)
    away = corner_distance >= support
    summary = {"all rows": compare(box, general), f"rows >= h from the lid corners": compare(box, general, away),
               "rows < h from the lid corners": int((~away).sum())}
    lines = ["| 行 | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for name in ("all rows", "rows >= h from the lid corners"):
        lines.append(f"| {name} | " + " | ".join(cell(summary[name][field]) for field in FIELDS) + " |")
    (OUT / "half_spaces.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "regression_half_spaces.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"rows within h of the lid corners: {summary['rows < h from the lid corners']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    spirv_parser = commands.add_parser("spirv")
    spirv_parser.add_argument("--base", required=True)
    frozen_parser = commands.add_parser("frozen")
    frozen_parser.add_argument("--base", required=True)
    frozen_parser.add_argument("--device", type=int, default=1)
    frozen_parser.add_argument("--labels", default="n250,n50_3d")
    half_parser = commands.add_parser("half-spaces")
    half_parser.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"spirv": spirv, "frozen": frozen, "half-spaces": half_spaces}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
