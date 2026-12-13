"""
export_running.py - a snapshot of a rotating-lid run that is still under way (no summary yet): its latest block and
the history of its blocks, for a first look. quicklook.py replaces these by the final files when the run has ended.

    data/<run>_running_block.npz      the latest block's means (the arrays of quicklook.py's <run>_block.npz) and
                                      the time it ends at
    data/<run>_running_blocks.json    every block: its end time, the stagnation points (from the rotating lid and
                                      from the stationary lid), the stream function's extreme, the comparison with
                                      the block before

Run from the repository root:  python claude/thesis_data/ch7_rotating_lid/export_running.py re1854_n096
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.app_cases import common, rotating_lid as tool                                # noqa: E402

DATA = HERE / "data"
BLOCK_KEYS = ("axis_heights", "axis_velocity", "radial_edges", "axial_edges", "stream_function",
              "azimuthal_velocity", "radial_velocity", "axial_velocity")


def main() -> int:
    for name in sys.argv[1:]:
        directory = common.LOGS / tool.TOOL / name
        if (directory / "summary.json").exists():
            print(f"[export_running] {name}: the run has ended, quicklook.py exports it")
            continue
        block = common.last_block(directory)
        if block is None:
            print(f"[export_running] {name}: no block yet")
            continue
        history = [json.loads(line) for line in (directory / "convergence.jsonl").read_text(encoding="utf-8")
                   .splitlines() if line.strip()]
        height = float(np.asarray(block["axial_edges"]).max())
        for row in history:
            measures = row["block"]["measures"]
            measures["stagnation_points_from_stationary_lid"] = sorted(
                height - value for value in measures["stagnation_points"])
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / f"{name}_running_block.npz",
                            **{key: np.asarray(block[key]).astype(np.float32) for key in BLOCK_KEYS})
        (DATA / f"{name}_running_blocks.json").write_text(
            json.dumps({"run": name, "state": "running, not converged", "blocks": history}, indent=1),
            encoding="utf-8", newline="\n")
        last = history[-1]["block"]
        print(f"[export_running] {name}: {len(history)} blocks, the latest to t = {last['end_time']:.0f}: "
              f"stagnation points from the stationary lid "
              + ", ".join(f"{value:.3f}" for value in last["measures"]["stagnation_points_from_stationary_lid"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
