"""spheric2_timing_tables.py --ours DIR --single-sweep DIR --dualsphysics DIR [--rounds 1 2 3] [--json FILE]

The timing tables of the comparison on SPHERIC test 2 at 5 mm (claude/free_surface_dam_break.md, section 8.11):

  settings  A  this solver, the free-surface configuration          (--ours: a folder of dambreak_trials.py)
            B  DualSPHysics v6.0, the settings of its packaged dam-break example
            C  B with Fourtakas' density diffusion
            D  DualSPHysics, the equal settings with the laminar viscosity 1e-6
            E  this solver's framework with the one-sweep scheme, B's algorithm  (--single-sweep)
  DualSPHysics runs: --dualsphysics is its run folder; the runs are T1<setting>5_t<round>_{g0,g1,mg}_out/Run.out
  (one card on card 0 and on card 1 at the same time, then its multi-GPU solver), the particle counts come from
  records/gencase_<run>.txt and the GPU samples from records/T1<setting>5_t<round>_{single,dual}.gpu.csv. The
  step count printed is the one-card one (its multi-GPU solver takes a slightly different number of steps; both are
  in the JSON file).

Every time is the time loop alone (DualSPHysics: "Simulation Runtime"; ours: the runner's TOTAL line). Printed per
setting: the particles, the steps, the one-card time on each card, the two-card time, the speed-up per round
(two cards against the mean of the two one-card runs of the same round), the time per particle and step on one card,
the particles lost (ours) or excluded (DualSPHysics), and the mean GPU utilisation and power of the one-card runs.
"""
import argparse
import csv
import json
import pathlib
import re
import statistics

OURS_PARTICLES = {"A": (5_412_000, 1_939_552), "E": (5_412_000, 478_366)}      # fluid, wall (the case files)
TWO_CARD_CONFIGURATION = "two_balanced_sparse"


def mean_spread(values: list, digits: int = 1) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:,.{digits}f}"
    return f"{statistics.fmean(values):,.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def ours_rows(folder: pathlib.Path, rounds: list) -> dict:
    with open(folder / "runs.csv", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["seconds"] and int(row["trial"]) in rounds
                and row["overflow_total"] == "0"]
    result = {"rounds": {}, "steps": int(rows[0]["steps"]) if rows else 0}
    for row in rows:
        entry = result["rounds"].setdefault(int(row["trial"]), {})
        key = {"one_card": row["cards"], TWO_CARD_CONFIGURATION: "two", "two_static": "two_fixed"}.get(row["configuration"])
        if key:
            entry[key] = float(row["seconds"])
            entry[key + "_lost"] = int(row["lost"])
    return result


BUSY_UTILISATION = 50.0     # per cent; the samples before the first and after the last busy one are left out


def gpu_means(path: pathlib.Path) -> dict:
    """Mean utilisation (%) and power (W) per card of an nvidia-smi sample file, over the card's busy window (from
    its first to its last sample at or above BUSY_UTILISATION: the case generation and the loading are left out,
    idle samples in between are kept)."""
    samples = {}
    if not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 5 or not cells[0][:4].isdigit():
            continue
        try:
            samples.setdefault(int(cells[1]), []).append((float(cells[2].split()[0]), float(cells[4].split()[0])))
        except ValueError:
            continue
    means = {}
    for card, values in samples.items():
        busy = [index for index, value in enumerate(values) if value[0] >= BUSY_UTILISATION]
        if not busy:
            continue
        window = values[busy[0]:busy[-1] + 1]
        means[card] = (statistics.fmean(value[0] for value in window), statistics.fmean(value[1] for value in window))
    return means


def dualsphysics_rows(folder: pathlib.Path, setting: str, rounds: list) -> dict:
    result = {"rounds": {}, "steps": None, "particles": None, "gpu": {}}
    for number in rounds:
        entry = {}
        for key, name in (("gpu0", "g0"), ("gpu1", "g1"), ("two", "mg")):
            run = f"T1{setting}5_t{number}_{name}"
            run_out = folder / f"{run}_out" / "Run.out"
            if not run_out.is_file():
                continue
            text = run_out.read_text(encoding="utf-8", errors="replace")
            runtime = re.search(r"^Simulation Runtime\.+: ([\d.]+) sec", text, flags=re.MULTILINE)
            steps = re.search(r"^Steps of simulation\.+: ([\d,]+)", text, flags=re.MULTILINE)
            excluded = re.search(r"^Excluded particles\.+: ([\d,]+)", text, flags=re.MULTILINE)
            if runtime is None or steps is None:
                continue
            entry[key] = float(runtime.group(1))
            entry[key + "_steps"] = int(steps.group(1).replace(",", ""))
            entry[key + "_lost"] = int(excluded.group(1).replace(",", "")) if excluded else 0
            gencase = folder / "records" / f"gencase_{run}.txt"
            if result["particles"] is None and gencase.is_file():
                counts = re.search(r"Total particles: [\d,]+ \(bound=(\d+).*?fluid=(\d+)\)",
                                   gencase.read_text(encoding="utf-8", errors="replace"))
                if counts:
                    result["particles"] = (int(counts.group(2)), int(counts.group(1)))
        if entry:
            result["rounds"][number] = entry
            result["steps"] = result["steps"] or entry.get("gpu0_steps") or entry.get("gpu1_steps")
            result["gpu"][number] = {
                "single": gpu_means(folder / "records" / f"T1{setting}5_t{number}_single.gpu.csv"),
                "dual": gpu_means(folder / "records" / f"T1{setting}5_t{number}_dual.gpu.csv")}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ours", required=True)
    parser.add_argument("--single-sweep", required=True)
    parser.add_argument("--dualsphysics", required=True)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()
    settings = {"A": ours_rows(pathlib.Path(arguments.ours), arguments.rounds),
                "E": ours_rows(pathlib.Path(arguments.single_sweep), arguments.rounds)}
    for name in ("A", "E"):
        settings[name]["particles"] = OURS_PARTICLES[name]
    for name in ("B", "C", "D"):
        settings[name] = dualsphysics_rows(pathlib.Path(arguments.dualsphysics), name, arguments.rounds)
    export = {}
    print("| setting | fluid + wall particles | steps | one card, card 0 (s) | one card, card 1 (s) | two cards (s) | "
          "speed-up per round | speed-up | ns per particle and step (one card) | lost or excluded (one card; two cards) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in ("A", "B", "C", "D", "E"):
        data = settings[name]
        rounds = sorted(data["rounds"])
        if not rounds:
            continue
        card0 = [data["rounds"][number]["gpu0"] for number in rounds if "gpu0" in data["rounds"][number]]
        card1 = [data["rounds"][number]["gpu1"] for number in rounds if "gpu1" in data["rounds"][number]]
        two = [data["rounds"][number]["two"] for number in rounds if "two" in data["rounds"][number]]
        speed_ups = [statistics.fmean([data["rounds"][number]["gpu0"], data["rounds"][number]["gpu1"]])
                     / data["rounds"][number]["two"] for number in rounds
                     if all(key in data["rounds"][number] for key in ("gpu0", "gpu1", "two"))]
        fluid, wall = data["particles"] or (0, 0)
        one_card = statistics.fmean(card0 + card1)
        per_particle_step = 1.0e9 * one_card / (data["steps"] * (fluid + wall)) if fluid else float("nan")
        lost_one = [data["rounds"][number].get(key + "_lost") for number in rounds for key in ("gpu0", "gpu1")
                    if data["rounds"][number].get(key + "_lost") is not None]
        lost_two = [data["rounds"][number].get("two_lost") for number in rounds
                    if data["rounds"][number].get("two_lost") is not None]
        export[name] = {"rounds": rounds, "card0": card0, "card1": card1, "two": two, "speed_ups": speed_ups,
                        "particles": [fluid, wall], "steps": data["steps"], "per_particle_step_ns": per_particle_step,
                        "fixed_cut": [data["rounds"][number]["two_fixed"] for number in rounds
                                      if "two_fixed" in data["rounds"][number]],
                        "lost_one_card": lost_one, "lost_two_cards": lost_two, "gpu": data.get("gpu", {}),
                        "steps_two_cards": [data["rounds"][number].get("two_steps") for number in rounds
                                            if data["rounds"][number].get("two_steps") is not None]}
        print(f"| {name} | {fluid:,} + {wall:,} | {data['steps']:,} | {mean_spread(card0)} | {mean_spread(card1)} | "
              f"{mean_spread(two)} | {', '.join(f'{value:.3f}' for value in speed_ups)} | {mean_spread(speed_ups, 3)} | "
              f"{per_particle_step:.2f} | {min(lost_one):,} .. {max(lost_one):,}; "
              + (f"{min(lost_two):,} .. {max(lost_two):,}" if lost_two else "-") + " |")
    if export.get("A", {}).get("fixed_cut"):
        fixed = export["A"]["fixed_cut"]
        reference = statistics.fmean(export["A"]["card0"][:len(fixed)] + export["A"]["card1"][:len(fixed)])
        print(f"\nA with a fixed cut: {mean_spread(fixed)} s, speed-up {reference / statistics.fmean(fixed):.3f}")
    for name in ("B", "C", "D"):
        for number, windows in export.get(name, {}).get("gpu", {}).items():
            for label, cards in (("one-card runs", windows.get("single", {})), ("two-card run", windows.get("dual", {}))):
                if cards:
                    print(f"{name} round {number}, {label}: " + "; ".join(
                        f"card {card} utilisation {values[0]:.0f} %, {values[1]:.0f} W"
                        for card, values in sorted(cards.items())))
    if arguments.json:
        pathlib.Path(arguments.json).write_text(json.dumps(export, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
