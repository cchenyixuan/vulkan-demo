"""free_surface_ablation_figure.py --table TABLE.json --out PREFIX [--runs-per-rule 3]

The overview of the rule ablation (claude/free_surface_dam_break.md, section 8.8): one row per rule taken away, the
change of the two error measures of SPHERIC test 2 at 10 mm against the base's mean, every run as a small mark and
the mean as a large one, and the band inside which a difference of the means is not told apart from the run-to-run
spread (2 sigma sqrt(1/n1 + 1/n2), sigma = the base's sample standard deviation).

TABLE.json: free_surface_ablation_table.py table --json (the first entry is the base)."""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "R1": "R1  plain sums at the free surface",
    "R2": "R2  singular matrix = free surface",
    "R3": "R3  symmetric pressure pair",
    "R4": "R4  no shift below lambda 0.4",
    "R5": "R5  tangential shift at the surface",
    "R6": "R6  no shift where thinned (C < 0.98)",
    "R7": "R7  no shift below C = 1 at a wall",
    "R8": "R8  density reinitialisation",
    "R9": "R9  no deficit, surface particle at a wall",
    "R10": "R10  no deficit, interior particle at a wall",
    "R9+R10": "R9 + R10",
    "R11": "R11  wall pair clamped at zero",
    "R11b": "R11b  wall pressure clamped instead",
    "R12": "R12  wall not entered",
    "P": "P  reduced shift law",
    "K1": "K1  hydrostatic start",
}
COLOURS = {"no effect seen": "#0072B2", "uncertain": "#E69F00", "needed": "#D55E00", "recorded only": "#666666"}
MARKERS = {"no effect seen": "o", "uncertain": "s", "needed": "D", "recorded only": "^"}
RECORD_ONLY = ("P", "K1")


def rule_of(variant: str) -> str:
    return variant.partition("-")[2]


def kind_of(entry: dict) -> str:
    if rule_of(entry["variant"]) in RECORD_ONLY:
        return "recorded only"
    for kind in ("no effect seen", "uncertain", "needed"):
        if entry["verdict"].startswith(kind):
            return kind
    return "needed"


def run_values(entry: dict, name: str) -> list:
    return [100.0 * run[name] for run in entry["runs"].get("SPH10", [])
            if run.get("status") == "ok" and name in run and not math.isnan(run[name])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs-per-rule", type=int, default=3)
    arguments = parser.parse_args()
    with open(arguments.table, encoding="utf-8") as handle:
        entries = json.load(handle)
    base, rules = entries[0], entries[1:]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 0.36 * (len(rules) + 1) + 1.7), sharey=True,
                                constrained_layout=True)
    figure.get_layout_engine().set(wspace=0.08)
    rows = list(range(len(rules) + 1, 0, -1))
    for axis, name, title, limit in (
            (axes[0], "E_H", "a  Water heights, E_H", 2.0),
            (axes[1], "E_P", "b  Pressures, E_P", 7.0)):
        base_runs = run_values(base, name)
        centre = sum(base_runs) / len(base_runs)
        sigma = math.sqrt(sum((value - centre) ** 2 for value in base_runs) / (len(base_runs) - 1))
        band = 2.0 * sigma * math.sqrt(1.0 / len(base_runs) + 1.0 / arguments.runs_per_rule)
        axis.axvspan(-band, band, color="#E6E6E6", zorder=0)
        axis.axvline(0.0, color="#888888", linewidth=0.8, zorder=1)
        axis.plot([value - centre for value in base_runs], [rows[0]] * len(base_runs), linestyle="none", marker="o",
                  markersize=4, markerfacecolor="none", markeredgecolor="#222222", zorder=3)
        for row, entry in zip(rows[1:], rules):
            kind = kind_of(entry)
            own = run_values(entry, name)
            if not own:
                axis.text(0.0, row, "no run", color="#666666", fontsize=8, ha="center", va="center")
                continue
            difference = sum(own) / len(own) - centre
            if abs(difference) > limit:
                # off the scale: an arrow head at the edge and the value
                edge = math.copysign(0.97 * limit, difference)
                axis.plot([edge], [row], linestyle="none", marker=">" if difference > 0 else "<", markersize=7,
                          color=COLOURS[kind], zorder=4)
                axis.text(edge - math.copysign(0.05 * limit, difference), row, f"{difference:+.1f}", fontsize=8,
                          color="#222222", ha="right" if difference > 0 else "left", va="center")
                continue
            axis.plot([value - centre for value in own], [row] * len(own), linestyle="none", marker="o", markersize=4,
                      markerfacecolor="none", markeredgecolor=COLOURS[kind], zorder=3)
            axis.plot([difference], [row], linestyle="none", marker=MARKERS[kind], markersize=7,
                      color=COLOURS[kind], markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        axis.set_xlim(-limit, limit)
        axis.set_title(title, loc="left", fontsize=9, fontweight="bold")
        axis.set_xlabel(f"difference to the base's mean of {centre:.2f} %\n(percentage points)")
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.6)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([f"base ({base['variant']}), {len(run_values(base, 'E_H'))} runs"]
                            + [LABELS.get(rule_of(entry["variant"]), entry["variant"]) for entry in rules])
    for row, entry in zip(rows[1:], rules):
        kind = kind_of(entry)
        hard = " (hard condition)" if entry["hard_failures"] and kind == "needed" else ""
        axes[1].annotate(kind + hard, xy=(1.01, row), xycoords=("axes fraction", "data"), fontsize=8,
                         color="#222222", va="center", annotation_clip=False)
    handles = [plt.Line2D([], [], linestyle="none", marker=MARKERS[kind], markersize=7, color=COLOURS[kind],
                          label=kind) for kind in COLOURS]
    handles.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="none",
                              markeredgecolor="#222222", label="single runs"))
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#E6E6E6", label="not told apart from the spread"))
    figure.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, fontsize=8)
    for suffix in (".png", ".pdf"):
        figure.savefig(arguments.out + suffix, dpi=200)
    print("wrote", arguments.out + ".png / .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
