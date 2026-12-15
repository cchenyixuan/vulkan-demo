"""
export_runs.py - copies the small result files of the open-surface runs out of logs/ (not in the repository) into
data/, so that the thesis figures can be drawn without the run directories.

    data/c1/<tool>_<label>/            the tests T1 - T5 as first run (report sections 2 - 5): summary.json,
                                       profile.json, series.jsonl
    data/c1_fixed_inlet/<tool>_<label>/ the tests run again after the inlet fix (report 11.5); from the worktree
                                       vulkan-demo-open-boundary-fix if it is there
    data/closed_vessel/<name>.json     the closed pipe at rest with a density excess (report 11.2): every sample
    data/runs/<tool>_<label>/          C2 - C4: series.jsonl (every sample: counters, flow rates, pressure drop),
                                       convergence.jsonl, summary.json; for the nozzle run of the short outlet also
                                       the series up to its two failures after a resume; for the run without offset
                                       at c0 = 40 U (failed at t = 36.1) also its replay from the checkpoint at
                                       t = 30.9 (junction_offset0_n32_c40_replay; to 41.25, then continued
                                       towards 120 from its checkpoint, failed at t = 85.1)

Run from the repository root:  python claude/thesis_data/ch7_open_boundary/export_runs.py
"""
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
LOGS = REPOSITORY_ROOT / "logs" / "open_boundary"
FIXED_LOGS = REPOSITORY_ROOT.parent / "vulkan-demo-open-boundary-fix" / "logs" / "open_boundary"
DATA = HERE / "data"
SMALL_FILES = ("summary.json", "profile.json", "series.jsonl", "convergence.jsonl", "comparison.json")
# the runs of C2 - C4 that the report uses
RUNS = {"duct": ("nozzle_re500_n20", "nozzle_re500_n20_delta003", "nozzle_re500_n20_long",
                 "nozzle_re500_n20_long_delta003", "nozzle_re500_n20_long_difference", "stenosis_re500_n40",
                 "stenosis_re500_n40_difference", "check_pipe_mesh", "check_pipe_mach001", "check_pipe8_delta0.03",
                 "check_pipe8_delta0.1", "check_pipe8_delta0.3", "check_pipe8_difference", "smoke_nozzle",
                 "check_nozzle_delta0.03", "check_nozzle_delta0.3", "check_nozzle_difference"),
        "junction": ("junction_offset1_n32", "junction_offset0_n32", "junction_offset1_n40",
                     "junction_offset0_n32_c40", "junction_offset0_n32_c40_replay")}
# the tests after the inlet fix (the runs without the harmonic's ramp are left out: they fail by design)
FIXED = {"channel": ("base",), "pipe": ("t2", "t3_a4_ramp", "t3_a8_ramp", "t4_m5_developed", "t5_k2")}


def copy_small(source: pathlib.Path, target: pathlib.Path, extra: tuple = ()) -> int:
    copied = 0
    for name in SMALL_FILES + extra:
        path = source / name
        if path.exists() and path.stat().st_size < 5_000_000:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / name)
            copied += 1
    return copied


def main() -> int:
    counts = {}
    for tool in ("channel", "pipe"):
        for directory in sorted((LOGS / tool).glob("*")):
            if directory.is_dir():
                counts[f"c1/{tool}_{directory.name}"] = copy_small(directory, DATA / "c1" / f"{tool}_{directory.name}")
    for tool, labels in FIXED.items():
        for label in labels:
            directory = FIXED_LOGS / tool / label
            if directory.is_dir():
                counts[f"c1_fixed_inlet/{tool}_{label}"] = copy_small(
                    directory, DATA / "c1_fixed_inlet" / f"{tool}_{label}")
    target = DATA / "closed_vessel"
    for path in sorted(LOGS.glob("closed_*.json")):
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / path.name[len("closed_"):])
        counts[f"closed_vessel/{path.name}"] = 1
    for tool, labels in RUNS.items():
        for label in labels:
            directory = LOGS / tool / label
            if directory.is_dir():
                counts[f"runs/{tool}_{label}"] = copy_small(
                    directory, DATA / "runs" / f"{tool}_{label}",
                    extra=("series_to_failure_t122.jsonl", "series_to_failure_t121_fine.jsonl"))
    for name, count in counts.items():
        print(f"[export_runs] {name}: {count} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
