"""defrag_cadence_summary.py RUN_DIR [RUN_DIR ...] - how the step time depends on the steps since the last defrag.

A defrag puts the particles back into voxel order. Between two defrags every particle keeps its place in memory
while it moves through the voxels, so the neighbour loops gather from further and further apart. In a fast
free-surface flow (a dam break runs at Mach 0.1: a hundredth of a voxel per step) that costs tens of per cent within
a hundred steps; in a closed cavity it does not show.

RUN_DIR: the folder of a run of _run_v13_chain_bench.py with --step-trace RUN_DIR/trace and its output in
RUN_DIR/run.log (one slab). For each run:
  - the cadence (from the command line in run.log), the steps, the wall time of the time loop and the mean period;
  - the median period by the number of steps since the last defrag (the step that carries the defrag is left out),
    over the whole run;
  - the cost of one defrag: the mean period of the steps that carry one, minus the median of the step before;
  - from these two, the mean period another cadence N would give, (sum of the first N medians + the defrag cost) / N,
    for the N not above this run's cadence: the cadence to choose is the N with the lowest value.
"""
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import step_trace_summary  # noqa: E402

SHOWN_STEPS = (0, 1, 2, 5, 10, 15, 20, 25, 35, 50, 75, 100, 150, 200, 300, 400, 499)
CANDIDATES = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500)


def summary(run_directory: pathlib.Path) -> dict:
    log = (run_directory / "run.log").read_text(encoding="utf-8", errors="replace")
    meta_path = run_directory / "trace" / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if meta.get("defrag_cadence"):
        cadence = int(meta["defrag_cadence"])
    elif "--defrag-cadence" in log:
        cadence = int(re.search(r"--defrag-cadence (\d+)", log).group(1))
    else:
        cadence = int(re.search(r"_[cn](\d+)_", run_directory.name).group(1))
    total = re.search(r"TOTAL: (\d+) steps in ([\d.]+)s", log)
    trace = step_trace_summary.read_trace(str(run_directory / "trace"))
    start = np.asarray(trace["a_start"], dtype=np.float64)
    period = np.diff(start) * 1.0e-6                                   # ms, the period that begins with step n
    step = np.arange(period.size)
    since_defrag = step % cadence
    carries_defrag = since_defrag == cadence - 1                       # the defrag follows step k * cadence - 1
    by_age = np.array([np.median(period[(since_defrag == age) & ~carries_defrag]) if age < cadence - 1 else np.nan
                       for age in range(cadence)])
    by_age[cadence - 1] = np.median(period[since_defrag == cadence - 2]) if cadence > 1 else np.nan
    defrag_cost = float(np.mean(period[carries_defrag][1:]) - by_age[cadence - 1]) if carries_defrag.sum() > 1 else float("nan")
    without_defrag = np.where(carries_defrag, by_age[cadence - 1], period)
    return {"name": run_directory.name, "cadence": cadence, "steps": int(total.group(1)) if total else period.size,
            "seconds": float(total.group(2)) if total else float("nan"), "mean_period": float(period.mean()),
            # the same mean with every step that carries a defrag counted as the step before it
            "mean_period_without_defrag": float(without_defrag.mean()),
            # the first ten steps after a defrag: the cost of the arrangement itself, which a defrag does not undo
            "first_ten_steps": float(np.nanmean(by_age[:min(10, cadence - 1)])),
            "defrags": int(carries_defrag.sum()), "by_age": by_age, "defrag_cost": defrag_cost}


def predicted_mean(by_age: np.ndarray, defrag_cost: float, interval: int) -> float:
    """Mean period a defrag every ``interval`` steps would give, from a run with a longer interval."""
    return float((np.nansum(by_age[:interval]) + defrag_cost) / interval)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for item in sys.argv[1:]:
        result = summary(pathlib.Path(item))
        by_age, cadence = result["by_age"], result["cadence"]
        print(f"{result['name']}: defrag every {cadence} steps, {result['steps']} steps in {result['seconds']:.1f} s, "
              f"mean period {result['mean_period']:.3f} ms, one defrag {result['defrag_cost']:.1f} ms")
        print("  median period (ms) by steps since the defrag: "
              + "  ".join(f"{age}: {by_age[age]:.2f}" for age in SHOWN_STEPS if age < cadence))
        print("  mean period (ms) another cadence would give: "
              + "  ".join(f"{count}: {predicted_mean(by_age, result['defrag_cost'], count):.2f}"
                          for count in CANDIDATES if count <= cadence))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
