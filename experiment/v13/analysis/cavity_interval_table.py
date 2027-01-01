"""cavity_interval_table.py ROOT [--json FILE] - the tables of the defrag-interval study on the lid-driven cavity
(claude/reorder_interval.md, section 3), from the traced runs of one folder.

Run folders: <dimension>_<state>_n<interval>_r<repeat>_k1_card<card> and ..._k2, with dimension 2d or 3d, state
developed or rest, each holding run.log and trace/ (--step-trace). K = 1 runs come in pairs (both cards at the same
time); the K = 2 run of the same name is the two-card run with a fixed cut.

Symbols: n = defrag interval in steps, T = mean step time, eta = T(K=1) / (2 T(K=2)) with T(K=1) the mean over the two
cards of the same repeat, T_B = duration of the interior phase B, r = transport time / T_B on the worse link (the transport time of
step_trace_model.py: from the end of the sender's pack to the end of the receiver's upload, which holds the waits for
a receiver that lags; "r without the waits" leaves those out).

Printed (markdown):
  1. per dimension, state, n and K: T with and without the defrags, the cost of one defrag, the mean step time of
     the first ten steps after a defrag, T_B and r (mean over the runs, lowest .. highest);
  2. eta with and without the defrags, per state and n, repeat by repeat;
  3. the check of the prediction: the mean step time a shorter interval should give according to the n = 1000 run
     (defrag_cadence_summary.predicted_mean) against the run with that interval;
  4. the best interval by that prediction and what it saves against n = 1000;
  5. the extrapolation to 8 cards with 8 M particles each (--eight-card-step-ms per step): the extra time per step,
     relative to "no loss of order and no defrag", for all cards at once and for one card after the other.
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))      # the repository: experiment.v13...
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import defrag_cadence_summary  # noqa: E402
import step_trace_model  # noqa: E402

NAME = re.compile(r"^(2d|3d)_(developed|rest)_n(\d+)_r(\d+)_(?:k1_card(\d)|k2)$")
CURVE_AGES = (0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 700, 999)


def read_runs(root: pathlib.Path) -> list:
    runs = []
    for folder in sorted(root.iterdir()):
        match = NAME.match(folder.name)
        if match is None or not (folder / "trace" / "steps_device.csv").is_file():
            continue
        log = (folder / "run.log").read_text(encoding="utf-8", errors="replace")
        if "TOTAL" not in log:
            continue
        record = defrag_cadence_summary.summary(folder)
        record.update(dimension=match.group(1), state=match.group(2), interval=int(match.group(3)),
                      repeat=int(match.group(4)), cards=1 if match.group(5) is not None else 2,
                      card=int(match.group(5)) if match.group(5) is not None else None,
                      overflow=int(re.search(r"overflow_total=(\d+)", log).group(1)),
                      drift=int(re.search(r"drift=(-?\d+)", log).group(1)))
        trace = step_trace_model.run_summary(step_trace_model.load_run(folder / "trace"))
        record["interior_phase_milliseconds"] = statistics.fmean(sim["T_B_p50_us"] for sim in trace["sims"]) / 1000.0
        record["transport_ratio"] = trace.get("r_worst_p50", float("nan")) if record["cards"] == 2 else float("nan")
        record["chain_ratio"] = trace.get("r_chain_worst_p50", float("nan")) if record["cards"] == 2 else float("nan")
        runs.append(record)
    return runs


def spread(values: list, digits: int = 3) -> str:
    values = [value for value in values if np.isfinite(value)]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.fmean(values):.{digits}f} ({min(values):.{digits}f} .. {max(values):.{digits}f})"


def selection(runs: list, **keys) -> list:
    return [run for run in runs if all(run[key] == value for key, value in keys.items())]


def efficiency(runs: list, dimension: str, state: str, interval: int, key: str) -> list:
    values = []
    for repeat in sorted({run["repeat"] for run in runs}):
        one = selection(runs, dimension=dimension, state=state, interval=interval, repeat=repeat, cards=1)
        two = selection(runs, dimension=dimension, state=state, interval=interval, repeat=repeat, cards=2)
        if len(one) == 2 and len(two) == 1:
            values.append(statistics.fmean(run[key] for run in one) / (2.0 * two[0][key]))
    return values


def mean_curve(runs: list) -> tuple:
    """(by_age averaged over the runs, mean cost of one defrag)."""
    return np.nanmean(np.vstack([run["by_age"] for run in runs]), axis=0), statistics.fmean(run["defrag_cost"] for run in runs)


def best_interval(by_age: np.ndarray, defrag_cost: float) -> tuple:
    candidates = list(range(10, by_age.shape[0] + 1, 10))
    means = [defrag_cadence_summary.predicted_mean(by_age, defrag_cost, count) for count in candidates]
    index = int(np.argmin(means))
    return candidates[index], means[index], means[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root")
    parser.add_argument("--json", default=None)
    parser.add_argument("--eight-card-step-ms", type=float, default=10.8)
    arguments = parser.parse_args()
    runs = read_runs(pathlib.Path(arguments.root))
    export = {"curves": {}, "rows": [], "efficiency": [], "best": [], "eight_cards": []}
    bad = [run["name"] for run in runs if run["overflow"] != 0 or run["drift"] != 0]
    print(f"{len(runs)} runs; overflow counters or particle drift not zero in: {bad if bad else 'none'}\n")
    for dimension in sorted({run["dimension"] for run in runs}):
        print(f"### {dimension}: step time (ms)\n")
        print("| state | n | K | runs | T with defrags | T without | one defrag | first ten steps after a defrag | T_B | r | "
              "r without the waits |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for state in ("developed", "rest"):
            for interval in sorted({run["interval"] for run in selection(runs, dimension=dimension, state=state)}, reverse=True):
                for cards in (1, 2):
                    group = selection(runs, dimension=dimension, state=state, interval=interval, cards=cards)
                    if not group:
                        continue
                    row = {"dimension": dimension, "state": state, "interval": interval, "cards": cards, "runs": len(group)}
                    for key in ("mean_period", "mean_period_without_defrag", "defrag_cost", "first_ten_steps",
                                "interior_phase_milliseconds", "transport_ratio", "chain_ratio"):
                        row[key] = [run[key] for run in group]
                    export["rows"].append(row)
                    print(f"| {state} | {interval} | {cards} | {len(group)} | {spread(row['mean_period'])} | "
                          f"{spread(row['mean_period_without_defrag'])} | {spread(row['defrag_cost'], 2)} | "
                          f"{spread(row['first_ten_steps'])} | {spread(row['interior_phase_milliseconds'])} | "
                          f"{spread(row['transport_ratio'])} | {spread(row['chain_ratio'])} |")
        print(f"\n### {dimension}: efficiency eta = T(K=1) / (2 T(K=2)), repeat by repeat\n")
        print("| state | n | eta with defrags | eta without |")
        print("|---|---|---|---|")
        for state in ("developed", "rest"):
            for interval in sorted({run["interval"] for run in selection(runs, dimension=dimension, state=state)}, reverse=True):
                with_defrag = efficiency(runs, dimension, state, interval, "mean_period")
                without = efficiency(runs, dimension, state, interval, "mean_period_without_defrag")
                if with_defrag:
                    export["efficiency"].append({"dimension": dimension, "state": state, "interval": interval,
                                                 "with": with_defrag, "without": without})
                    print(f"| {state} | {interval} | {spread(with_defrag, 4)} | {spread(without, 4)} |")
        print(f"\n### {dimension}: developed flow, the n = 1000 runs' prediction for shorter intervals\n")
        print("| K | n | predicted T | measured T | measured / predicted |")
        print("|---|---|---|---|---|")
        for cards in (1, 2):
            long_runs = selection(runs, dimension=dimension, state="developed", interval=1000, cards=cards)
            if not long_runs:
                continue
            by_age, defrag_cost = mean_curve(long_runs)
            for interval in (200, 100, 50):
                measured = [run["mean_period"] for run in selection(runs, dimension=dimension, state="developed",
                                                                    interval=interval, cards=cards)]
                if measured:
                    predicted = defrag_cadence_summary.predicted_mean(by_age, defrag_cost, interval)
                    print(f"| {cards} | {interval} | {predicted:.3f} | {spread(measured)} | "
                          f"{statistics.fmean(measured) / predicted:.4f} |")
        print(f"\n### {dimension}: the best interval by the n = 1000 runs\n")
        print("| state | K | step just after a defrag | after 100 | after 500 | after 999 | one defrag | best n | T at best n | "
              "T at n = 1000 | saving |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for state in ("developed", "rest"):
            for cards in (1, 2):
                long_runs = selection(runs, dimension=dimension, state=state, interval=1000, cards=cards)
                if not long_runs:
                    continue
                by_age, defrag_cost = mean_curve(long_runs)
                count, best, at_thousand = best_interval(by_age, defrag_cost)
                export["best"].append({"dimension": dimension, "state": state, "cards": cards, "best_interval": count,
                                       "best_mean": best, "mean_at_1000": at_thousand, "defrag_cost": defrag_cost})
                export["curves"][f"{dimension}_{state}_k{cards}"] = [float(value) for value in by_age]
                print(f"| {state} | {cards} | {float(np.mean(by_age[:3])):.3f} | {by_age[100]:.3f} | {by_age[500]:.3f} | "
                      f"{by_age[999]:.3f} | {defrag_cost:.2f} | {count} | {best:.3f} | {at_thousand:.3f} | "
                      f"{100.0 * (1.0 - best / at_thousand):.2f} % |")
        one_card = selection(runs, dimension=dimension, state="developed", interval=1000, cards=1)
        if one_card:
            by_age, defrag_cost = mean_curve(one_card)
            excess = by_age / float(np.mean(by_age[:3])) - 1.0
            step = arguments.eight_card_step_ms
            print(f"\n### {dimension}: 8 cards with 8 M particles each, {step:g} ms per step (extrapolated: the loss of "
                  f"order of the one-card developed run, one defrag = {defrag_cost:.2f} ms per card)\n")
            print("| defrags | one boundary in steps | best n | extra time at best n | at n = 1000 | at n = 25 |")
            print("|---|---|---|---|---|---|")
            for label, boundaries in (("all cards at once", 1), ("one card after the other", 8)):
                cost = boundaries * defrag_cost / step

                def extra(count: int) -> float:
                    return float(np.nanmean(excess[:count]) + cost / count)
                candidates = list(range(10, 1001, 10))
                best = min(candidates, key=extra)
                export["eight_cards"].append({"dimension": dimension, "defrags": label, "boundary_steps": cost,
                                              "best_interval": best, "extra_best": extra(best),
                                              "extra_1000": extra(1000), "extra_25": extra(25)})
                print(f"| {label} | {cost:.2f} | {best} | {100 * extra(best):.1f} % | {100 * extra(1000):.1f} % | "
                      f"{100 * extra(25):.1f} % |")
        print()
    if arguments.json:
        pathlib.Path(arguments.json).write_text(json.dumps(export, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
