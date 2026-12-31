"""free_surface_ablation_table.py - the tables and verdicts of section 8.8 of claude/free_surface_dam_break.md from
the numbers.json files of free_surface_ablation_runs.py.

    table     --base VARIANT [--variants V ...] [--root logs/v13/ablation/runs] [--sigma-from VARIANT] [--json OUT]
    compare   --base VARIANT --variant V --sigma-from A        (one variant against another, the five items of step 3)

The criteria are those of section 8.8.4 (written before the first run):

hard conditions, per run and per case:
    finished, no voxel overflow; SPHERIC: the mechanical energy at 0.41 s not above the first state's;
    particles deeper than half a spacing in a wall: at most 10 (a case where the base itself has more: at most 1.5
    times the base's largest run); lost: at most 1.5 times the base's largest run (5 where the base loses none);
    fastest particle: at most 1.5 times the base's fastest run.
criteria, small cases (means over a variant's runs):
    S4 |rise of the centre of mass at 1.8 s| <= 0.15 mm; S4 root mean square speed <= 1.2 x the base's mean;
    S2 fastest particle <= 1.5 x the base's fastest run; S6 error <= 1.2 x the base's mean.
criteria, SPHERIC 10 mm: E_H, E_P and |time of the H4 peak - 3.83 s|: worse when the variant's mean exceeds the
    base's by more than 2 sigma sqrt(1/n1 + 1/n2), better when it is lower by more; sigma = the sample standard
    deviation of the base's runs (of --sigma-from when given), n1, n2 the numbers of runs.
verdict of a rule taken away:
    no effect seen   every run passes the hard conditions and no criterion is worse
    needed           a hard condition fails, or a criterion is worse
    uncertain        exactly one criterion is worse and only just: within 1.5 times its bound (2-sigma criteria), or
                     the excess over the base within 1.5 times the allowed excess (ratio criteria), or S4's rise
                     at most 0.225 mm
the five items of step 3 ("better" by the same 2-sigma rule): S2 fastest, S4 speed, S6 error, the pressure
standard deviation at the box's edge, E_P."""
import argparse
import json
import math
import pathlib

SMALL_CASES = ("S1", "S2", "S3", "S4", "S5", "S6")
SPHERIC = "SPH10"
RISE_LIMIT = 0.15e-3
FIVE_ITEMS = (("S2", "fastest"), ("S4", "velocity_rms_18"), ("S6", "drop_error"), (SPHERIC, "edge_pressure_std"),
              (SPHERIC, "E_P"))
SPHERIC_CRITERIA = ("E_H", "E_P", "peak_H4_time_error")


def load(root: pathlib.Path, variant: str) -> dict:
    """case key -> list of numbers (one per run, repetition order); failed runs carry status != ok."""
    runs = {}
    folder = root / variant
    if not folder.is_dir():
        return runs
    for path in sorted(folder.glob("*_r*/numbers.json")):
        if "_incomplete" in path.parent.name:
            continue
        key = path.parent.name.rsplit("_r", 1)[0]
        runs.setdefault(key, []).append(json.loads(path.read_text(encoding="utf-8")))
    return runs


def values(runs: dict, key: str, name: str) -> list:
    return [float(run[name]) for run in runs.get(key, []) if run.get("status") == "ok" and name in run
            and run[name] is not None and not (isinstance(run[name], float) and math.isnan(run[name]))]


def mean(items: list) -> float:
    return sum(items) / len(items) if items else float("nan")


def sample_deviation(items: list) -> float:
    if len(items) < 2:
        return float("nan")
    centre = mean(items)
    return math.sqrt(sum((item - centre) ** 2 for item in items) / (len(items) - 1))


def bound(sigma: float, first_count: int, second_count: int) -> float:
    if first_count < 1 or second_count < 1:
        return float("nan")
    return 2.0 * sigma * math.sqrt(1.0 / first_count + 1.0 / second_count)


def hard_conditions(variant_runs: dict, base_runs: dict) -> list:
    """The failures, as text; empty when every run of every case passes."""
    failures = []
    for key, runs in variant_runs.items():
        base_lost = values(base_runs, key, "lost")
        base_fastest = values(base_runs, key, "fastest")
        base_in_walls = values(base_runs, key, "in_walls")
        lost_limit = (1.5 * max(base_lost) if max(base_lost) > 0 else 5.0) if base_lost else float("inf")
        fastest_limit = 1.5 * max(base_fastest) if base_fastest else float("inf")
        in_walls_limit = max(10.0, 1.5 * max(base_in_walls)) if base_in_walls and max(base_in_walls) > 10 else 10.0
        for index, run in enumerate(runs):
            label = f"{key} run {index + 1}"
            if run.get("status") != "ok" or not run.get("finished", False):
                failures.append(f"{label}: {run.get('status')} ({run.get('reason', 'no numbers')})")
                continue
            if run.get("overflow", 0) > 0:
                failures.append(f"{label}: {run['overflow']} voxel overflows")
            if key.startswith("SPH") and run.get("energy_change_04", 0.0) > 0.0:
                failures.append(f"{label}: energy at 0.41 s {run['energy_change_04']:+.4f} J/kg above the first state")
            if run.get("in_walls", 0) > in_walls_limit:
                failures.append(f"{label}: {run['in_walls']} particles in walls (limit {in_walls_limit:.0f})")
            if run.get("lost", 0) > lost_limit:
                failures.append(f"{label}: {run['lost']} lost (limit {lost_limit:.0f})")
            if run.get("fastest", 0.0) > fastest_limit:
                failures.append(f"{label}: fastest {run['fastest']:.2f} m/s (limit {fastest_limit:.2f})")
    return failures


def criteria(variant_runs: dict, base_runs: dict, sigma_runs: dict) -> list:
    """(name, value, reference, limit, worse, only just, better) for every criterion that can be evaluated."""
    rows = []
    rise = [abs(item) for item in values(variant_runs, "S4", "centre_rise_18")]
    if rise:
        rows.append(("S4 rise (mm)", 1e3 * mean(rise), 1e3 * mean([abs(item) for item in
                                                                   values(base_runs, "S4", "centre_rise_18")]),
                     1e3 * RISE_LIMIT, mean(rise) > RISE_LIMIT, mean(rise) <= 1.5 * RISE_LIMIT, False))
    for label, key, name, factor, reference_of in (
            ("S4 rms speed (mm/s)", "S4", "velocity_rms_18", 1.2, mean),
            ("S2 fastest (m/s)", "S2", "fastest", 1.5, max),
            ("S6 error (%)", "S6", "drop_error", 1.2, mean)):
        own, reference = values(variant_runs, key, name), values(base_runs, key, name)
        if own and reference:
            scale = {"S4": 1e3, "S2": 1.0, "S6": 100.0}[key]
            base_value = reference_of(reference)
            rows.append((label, scale * mean(own), scale * base_value, scale * factor * base_value,
                         mean(own) > factor * base_value,
                         mean(own) <= (1.0 + 1.5 * (factor - 1.0)) * base_value, False))
    for name in SPHERIC_CRITERIA:
        own, reference = values(variant_runs, SPHERIC, name), values(base_runs, SPHERIC, name)
        sigma = sample_deviation(values(sigma_runs, SPHERIC, name))
        if own and reference:
            limit = bound(sigma, len(reference), len(own))
            difference = mean(own) - mean(reference)
            scale = 1.0 if name == "peak_H4_time_error" else 100.0
            unit = " (s)" if name == "peak_H4_time_error" else " (%)"
            rows.append((name + unit, scale * mean(own), scale * mean(reference), scale * limit,
                         difference > limit, difference <= 1.5 * limit, difference < -limit))
    return rows


def five_items(variant_runs: dict, base_runs: dict, sigma_runs: dict) -> list:
    """(case, name, variant mean, base mean, bound, better, worse) for the five items of step 3."""
    rows = []
    for key, name in FIVE_ITEMS:
        own, reference = values(variant_runs, key, name), values(base_runs, key, name)
        sigma = sample_deviation(values(sigma_runs, key, name))
        if own and reference:
            limit = bound(sigma, len(reference), len(own))
            difference = mean(own) - mean(reference)
            rows.append((key, name, mean(own), mean(reference), limit, difference < -limit, difference > limit))
    return rows


def verdict(failures: list, rows: list) -> str:
    worse = [row for row in rows if row[4]]
    if failures:
        return "needed (hard condition)"
    if not worse:
        return "no effect seen"
    if len(worse) == 1 and worse[0][5]:
        return f"uncertain ({worse[0][0]})"
    return "needed (" + ", ".join(row[0] for row in worse) + ")"


def describe(variant: str, variant_runs: dict, base_runs: dict, sigma_runs: dict, verbose: bool) -> dict:
    failures = hard_conditions(variant_runs, base_runs)
    rows = criteria(variant_runs, base_runs, sigma_runs)
    items = five_items(variant_runs, base_runs, sigma_runs)
    counts = " ".join(f"{key}x{len(variant_runs[key])}" for key in sorted(variant_runs))
    print(f"\n=== {variant}: {verdict(failures, rows)}   [{counts}]")
    for failure in failures[:12]:
        print(f"    hard condition: {failure}")
    if len(failures) > 12:
        print(f"    ... {len(failures) - 12} more")
    for label, value, reference, limit, worse, just, better in rows:
        flag = "WORSE" + (" (only just)" if just else "") if worse else ("better" if better else "")
        print(f"    {label:28s} {value:9.4f}   base {reference:9.4f}   bound {limit:9.4f}   {flag}")
    better_items = [f"{key} {name}" for key, name, _, _, _, better, _ in items if better]
    worse_items = [f"{key} {name}" for key, name, _, _, _, _, worse in items if worse]
    print(f"    five items: better {better_items or 'none'}; worse {worse_items or 'none'}")
    if verbose:
        for key in sorted(variant_runs):
            for index, run in enumerate(variant_runs[key]):
                keep = {name: run.get(name) for name in (
                    "status", "lost", "in_walls", "fastest", "overflow", "centre_rise_18", "velocity_rms_18",
                    "end_wall_peak", "kinetic_0428", "drop_error", "E_H", "E_P", "E_edge", "peak_H4",
                    "peak_H4_time", "peak_H2", "peak_H2_time", "kinetic_1", "energy_change_04",
                    "edge_pressure_std", "above_1m") if name in run}
                print(f"      {key} r{index + 1}: " + ", ".join(
                    f"{name} {value:.5g}" if isinstance(value, float) else f"{name} {value}"
                    for name, value in keep.items()))
    return {"variant": variant, "verdict": verdict(failures, rows), "hard_failures": failures,
            "criteria": [dict(zip(("name", "value", "base", "bound", "worse", "only_just", "better"), row))
                         for row in rows],
            "five_items": [dict(zip(("case", "name", "value", "base", "bound", "better", "worse"), row))
                           for row in items],
            "runs": variant_runs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("table", "compare"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--sigma-from", default=None)
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[3] / "logs" / "v13"
                                              / "ablation" / "runs"))
    parser.add_argument("--json", default=None)
    parser.add_argument("--verbose", action="store_true")
    arguments = parser.parse_args()
    root = pathlib.Path(arguments.root)
    base_runs = load(root, arguments.base)
    sigma_runs = load(root, arguments.sigma_from) if arguments.sigma_from else base_runs
    print(f"base {arguments.base}: " + " ".join(f"{key}x{len(base_runs[key])}" for key in sorted(base_runs))
          + (f"; sigma from {arguments.sigma_from}" if arguments.sigma_from else ""))
    for name in SPHERIC_CRITERIA + ("edge_pressure_std",):
        own = values(base_runs, SPHERIC, name)
        sigma = sample_deviation(values(sigma_runs, SPHERIC, name))
        if own:
            print(f"    {name}: mean {mean(own):.5g}, runs {' '.join(f'{item:.5g}' for item in own)}, sigma {sigma:.4g}; "
                  f"smallest difference told apart with 3 runs: {bound(sigma, len(own), 3):.4g}")
    for key, name in (("S2", "fastest"), ("S4", "velocity_rms_18"), ("S4", "centre_rise_18"), ("S6", "drop_error"),
                      ("S5", "end_wall_peak"), ("S5", "kinetic_0428")):
        own = values(base_runs, key, name)
        if own:
            print(f"    {key} {name}: {' '.join(f'{item:.5g}' for item in own)}")
    if arguments.command == "compare":
        names = [arguments.variant]
    else:
        names = arguments.variants if arguments.variants else sorted(
            path.name for path in root.iterdir() if path.is_dir() and path.name != arguments.base)
    results = [describe(arguments.base, base_runs, base_runs, sigma_runs, arguments.verbose)]
    for name in names:
        results.append(describe(name, load(root, name), base_runs, sigma_runs, arguments.verbose))
    if arguments.json:
        pathlib.Path(arguments.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
