"""
general_geometry_registers.py - the registers and theoretical occupancy of crossing's near-wall pipelines with the
general geometry (spec const 143 = 1) against the box path (claude/general_geometry_report.md section 5).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_registers --device 1

pipeline_statistics.py (VK_KHR_pipeline_executable_properties; nothing dispatched) on: the 2-D 250^2 box (box path),
the same box as half-spaces (general path, translation only), the 2-D Taylor-Couette R1/h = 20 (general path, a
rotating body: spec const 140 = 1), the 3-D N = 50 box (box path) and the 3-D N = 50 cavity turned 30 degrees
(general path). Rows: the near-wall fused pass and force (organisation (B)'s dispatch class 2) and the interior ones.
Occupancy as wall_store_check.theoretical_occupancy (GB202: 8-register steps, workgroups of 4 warps, 48 warps / SM).
Writes logs/general_geometry/registers/*.json and claude/general_geometry/tables/registers.md.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "registers"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "") / "tables"   # round2: round 2
CASES = (
    ("2-D 250² 盒子（原路径）", "box_2d", "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml"),
    ("2-D 250² 盒子写成半空间（一般路径）", "general_box_2d", "cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml"),
    ("2-D Taylor–Couette R1/h = 20（一般路径，转动物体）", "couette_2d", "cases/general_geometry/taylor_couette_2d_r20/case.yaml"),
    ("3-D N = 50 盒子（原路径）", "box_3d", "cases/cavity3d_re1000_n50_hdx4_crossing/case.yaml"),
    ("3-D N = 50 转 30°（一般路径）", "general_3d", "cases/general_geometry/cavity3d_n50_rot30/case.yaml"),
)
PIPELINES = (("correction_density_all_split_near_wall", "融合遍 近壁"), ("force_all_split_near_wall", "受力 近壁"),
             ("correction_density_all_split_interior", "融合遍 内部"), ("force_all_split_interior", "受力 内部"))
# round 3 (--round3; numerics.shift_correction off / A / B; GENERAL_GEOMETRY_OUTPUT=round3): the cases of the timing
# and of the unit tests, each with its _shift_directional / _shift_gradient copy, and predict as well
ROUND3_BASES = (
    ("2-D 250² 盒子写成半空间", "r3_box_2d", "cases/general_geometry/cavity_2d_n250_box_half_spaces"),
    ("2-D 250² 只转墙", "r3_walls_2d", "cases/general_geometry/cavity_2d_n250_rot30_walls"),
    ("2-D Taylor–Couette R1/h = 20", "r3_couette_2d", "cases/general_geometry/taylor_couette_2d_r20"),
    ("3-D N = 50 转 30°", "r3_rot30_3d", "cases/general_geometry/cavity3d_n50_rot30"),
    ("3-D N = 100 盒子写成半空间", "r3_box_3d", "cases/general_geometry/cavity3d_n100_box_half_spaces"),
)
ROUND3_PIPELINES = PIPELINES + (("predict", "predict"),)
# round 4 (--round4; GENERAL_GEOMETRY_OUTPUT=round4, logs/general_geometry/round4/registers): the round-3 cases with
# the correction off (the new spec const 153 left at 0: must be round 3's off rows) and the smooth-lid cases (153 = 1)
ROUND4_CASES = tuple((f"{label}，off", f"r4_{key[3:]}_off", f"{base}/case.yaml") for label, key, base in ROUND3_BASES) + (
    ("2-D 250² 盒子写成半空间，光滑盖速", "r4_box_2d_smooth_lid",
     "cases/general_geometry/cavity_2d_n250_box_half_spaces_smooth_lid/case.yaml"),
    ("2-D 250² 只转墙，光滑盖速", "r4_walls_2d_smooth_lid",
     "cases/general_geometry/cavity_2d_n250_rot30_walls_smooth_lid/case.yaml"),
)


def round3_cases() -> tuple:
    rows = []
    for label, key, base in ROUND3_BASES:
        for mode, suffix in (("off", ""), ("A", "_shift_directional"), ("B", "_shift_gradient")):
            rows.append((f"{label}，{mode}", f"{key}_{mode}", f"{base}{suffix}/case.yaml"))
    return tuple(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--round3", action="store_true")
    parser.add_argument("--round4", action="store_true")
    arguments = parser.parse_args()
    from experiment.wall_crossing.wall_store_check import theoretical_occupancy
    global OUT
    if arguments.round4:
        OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "registers"
    OUT.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
                   "V7_WALL_CROSSING_SPLIT_DISPATCH": "1"}
    cases = round3_cases() if arguments.round3 else (ROUND4_CASES if arguments.round4 else CASES)
    pipelines = ROUND3_PIPELINES if (arguments.round3 or arguments.round4) else PIPELINES
    lines = ["| 算例 | " + " | ".join(f"{label}：寄存器 / 理论占用率" for _, label in pipelines) + " | 近壁 k |",
             "|---|" + "---|" * (len(pipelines) + 1)]
    summary = {}
    for label, key, case in cases:
        if not (REPOSITORY_ROOT / case).exists():
            continue
        out = OUT / f"{key}.json"
        result = subprocess.run([sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" /
                                                     "pipeline_statistics.py"), "--case", case, "--device",
                                 str(arguments.device), "--filter",
                                 "correction_density,force" + (",predict" if (arguments.round3 or arguments.round4) else ""), "--out", str(out)],
                                env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
        lanes = next((line for line in result.stdout.splitlines() if "NEAR_WALL_LANES=auto" in line), "")
        report = json.loads(out.read_text(encoding="utf-8"))
        cells = []
        summary[key] = {}
        for pipeline, _ in pipelines:
            entry = report["pipelines"].get(pipeline)
            if not entry:
                cells.append("—")
                continue
            registers = int(entry[0]["statistics"]["Register Count"])
            occupancy = theoretical_occupancy(registers)
            summary[key][pipeline] = {"registers": registers, "occupancy": occupancy}
            cells.append(f"{registers} / {100 * occupancy:.1f} %")
        k_value = lanes.split(": ", 1)[1].split(" ")[0] if ": " in lanes else "?"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {k_value} |")
        print(lines[-1], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    table = "registers_round3.md" if arguments.round3 else ("registers_round4.md" if arguments.round4 else "registers.md")
    (TABLES / table).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
