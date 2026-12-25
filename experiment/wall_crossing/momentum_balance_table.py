"""
momentum_balance_table.py - the tables of momentum_balance.py's runs (claude/momentum_balance_report.md):
claude/momentum_balance/momentum_balance.json (one row per run) and claude/momentum_balance/<name>.csv (the time series).

Scaled values: couette: torques over |T_inner| (the window's mean of the read-out), forces over |T_inner| / R1; cavity:
forces over M U^2 / L, torques over M U^2 (M = sum m of the fluid, L = the side, U = the lid's speed = 1).
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.momentum_balance import BODY_NAMES, GROUPS, OUT_ROOT, RUNS, TABLES      # noqa: E402

BLOCKS = 10                                 # blocks of the window for the standard error of a mean
RAW_KEYS = ("mass", "momentum_x", "momentum_y", "angular_momentum", "sum_ma_x", "sum_ma_y", "sum_m_r_cross_a",
            "internal_force_x", "internal_force_y", "internal_torque")
FAMILIES = {"couette_newtonian": ("couette_n050_newtonian", "couette_n100_newtonian", "couette_n200_newtonian"),
            "cavity_newtonian": ("cavity_newtonian_n250", "cavity_newtonian_n500", "cavity_newtonian_n1000"),
            "cavity_mp": ("cavity_mp_n250", "cavity_mp_n500", "cavity_mp_n1000")}


def statistics(values: np.ndarray) -> dict:
    blocks = np.array([block.mean() for block in np.array_split(values, BLOCKS)])
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "standard_error_of_mean": float(blocks.std(ddof=1) / math.sqrt(BLOCKS))}


PARTS_RUNS = ("cavity_newtonian_n250", "cavity_newtonian_n1000", "cavity_mp_n250", "couette_n100_newtonian")
PART_TERMS = ("pressure", "viscous", "coupling")


def parts_row(name: str) -> dict:
    """Part 2: the terms of F_int and T_int, scaled as the run's own row, and their sum against F_int of the same samples
    (the largest difference over the window, scaled, and over the largest |F_int|)."""
    row = table_row(name, "_parts")
    with open(OUT_ROOT / f"{name}_parts" / "samples.csv", encoding="utf-8") as handle:
        window = [{key: float(value) for key, value in item.items()} for item in csv.DictReader(handle)
                  if float(item["window"]) == 1.0]
    row["parts"], row["sum_check"] = {}, {}
    for axis, internal, unit in (("x", "internal_force_x", row["force_unit"]), ("y", "internal_force_y", row["force_unit"]),
                                 ("torque", "internal_torque", row["torque_unit"])):
        total = np.array([item[internal] for item in window]) / unit
        summed = np.zeros(len(window))
        for term in PART_TERMS:
            for label in ("corrected", "raw"):
                values = np.array([item[f"{term}_{label}_{axis}"] for item in window]) / unit
                row["parts"][f"{term}_{label}_{axis}"] = statistics(values)
                for group in GROUPS:
                    row["parts"][f"{term}_{label}_{axis}_{group}"] = statistics(
                        np.array([item[f"{term}_{label}_{axis}_{group}"] for item in window]) / unit)
                if label == "corrected":
                    summed += values
        row["sum_check"][axis] = {"largest_difference": float(np.abs(summed - total).max()),
                                  "over_largest_value": float(np.abs(summed - total).max() / np.abs(total).max())}
    # F_int, T_int (the corrected terms together) and the raw sums together, by group
    for axis, unit in (("x", row["force_unit"]), ("y", row["force_unit"]), ("torque", row["torque_unit"])):
        for label in ("corrected", "raw"):
            for ending in ("", *(f"_{group}" for group in GROUPS)):
                row["parts"][f"total_{label}_{axis}{ending}"] = statistics(np.array(
                    [sum(item[f"{term}_{label}_{axis}{ending}"] for term in PART_TERMS) for item in window]) / unit)
    row["group_fractions"] = {group: statistics(np.array([item[f"fraction_{group}"] for item in window]))
                              for group in GROUPS}
    deep_path = OUT_ROOT / f"{name}_parts" / "deep_pairs.csv"
    if deep_path.exists():
        with open(deep_path, encoding="utf-8") as handle:
            deep = [{key: float(value) for key, value in item.items()} for item in csv.DictReader(handle)]
        assert [item["step"] for item in deep] == [item["step"] for item in window]
        row["deep_pairs"] = {"samples": len(deep), "particles": statistics(np.array([d["particles"] for d in deep])),
                             "pairs": statistics(np.array([d["pairs"] for d in deep]))}
        for key in deep[0]:
            if key not in ("step", "particles", "pairs"):
                unit = row["torque_unit"] if key.endswith("torque") else row["force_unit"]
                row["deep_pairs"][key] = statistics(np.array([d[key] for d in deep]) / unit)
    row["negative_pressure_fraction"] = statistics(np.array([item["negative_pressure_fraction"] for item in window]))
    return row


def table_row(name: str, suffix: str = "") -> dict:
    out = OUT_ROOT / (name + suffix)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    with open(out / "samples.csv", encoding="utf-8") as handle:
        samples = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    window = [row for row in samples if row["window"] == 1.0]

    def column(key: str) -> np.ndarray:
        return np.array([row[key] for row in window])

    names, p = BODY_NAMES[summary["kind"]], summary["parameters"]
    row = {"name": name, "kind": summary["kind"], "fluid": p["kind"], "original_run": summary["run"],
           "source": summary["source"], "particles": summary["particles"], "timestep": summary["timestep"],
           "spacing": p["spacing"], "samples": len(window), "sample_steps": summary["sample_steps"],
           "window_steps": summary["window_steps"], "window_time": [window[0]["time"], window[-1]["time"]],
           "steps_per_second": summary["steps_per_second"], "device": summary["device"]}
    keys = RAW_KEYS + tuple(f"{part}_{body}{axis}" for body in names for part, axis in
                            (("force", "_x"), ("force", "_y"), ("torque", ""), ("torque_readout", "")))
    row["si"] = {key: statistics(column(key)) for key in keys}
    scaled = row["scaled"] = {}
    if summary["kind"] == "couette":
        inner = abs(row["si"]["torque_inner"]["mean"])
        force_unit, torque_unit = inner / summary["scales"]["radius"], inner
        both, exact = column("torque_inner") + column("torque_outer"), summary["exact_torque"]
        scaled["torque_inner_plus_outer"] = statistics(both / inner)
        row["exact_torque"] = exact
        original = summary["original_samples"]
        chapter_rows = json.loads((REPOSITORY_ROOT / "claude" / "micropolar_crossing" / "couette_chapter.json")
                                  .read_text(encoding="utf-8"))["runs"]
        entry = next(item for item in chapter_rows if item["run"] == summary["run"])
        row["torque_balance_over_exact"] = {
            **statistics(both / abs(exact)),
            "mean_at_the_original_samples": float(np.mean([s["torque_inner"] + s["torque_outer"] for s in original])
                                                  / abs(exact)), "original_samples": len(original),
            "couette_chapter": (entry["readout_torque_inner"] + entry["readout_torque_outer"]) / abs(exact)}
    else:
        mass, side = row["si"]["mass"]["mean"], summary["scales"]["side"]
        force_unit, torque_unit = mass / side, mass
        for axis in ("x", "y"):
            scaled[f"bodies_force_{axis}"] = statistics(sum(column(f"force_{body}_{axis}") for body in names) / force_unit)
            scaled[f"lid_force_{axis}"] = statistics(column(f"force_lid_{axis}") / force_unit)
    row["force_unit"], row["torque_unit"] = force_unit, torque_unit
    for axis in ("x", "y"):
        scaled[f"internal_force_{axis}"] = statistics(column(f"internal_force_{axis}") / force_unit)
        scaled[f"sum_ma_{axis}"] = statistics(column(f"sum_ma_{axis}") / force_unit)
    scaled["internal_force_magnitude"] = statistics(
        np.hypot(column("internal_force_x"), column("internal_force_y")) / force_unit)
    scaled["internal_torque"] = statistics(column("internal_torque") / torque_unit)
    scaled["sum_m_r_cross_a"] = statistics(column("sum_m_r_cross_a") / torque_unit)
    if (out / "verify.json").exists():
        row["verify"] = json.loads((out / "verify.json").read_text(encoding="utf-8"))
    return row


def order(coarse: dict, fine: dict, key: str, spacing_ratio: float) -> dict:
    a, b = coarse["scaled"][key], fine["scaled"][key]
    entry = {"order": None if a["mean"] * b["mean"] <= 0.0
             else math.log(abs(a["mean"]) / abs(b["mean"])) / math.log(spacing_ratio)}
    weak = [row["name"] for row, value in ((coarse, a), (fine, b))
            if abs(value["mean"]) < 2.0 * value["standard_error_of_mean"]]
    notes = (["the mean changes sign"] if entry["order"] is None else []) + (
        ["|mean| < 2 standard errors: " + ", ".join(weak)] if weak else [])
    if notes:
        entry["note"] = "; ".join(notes)
    return entry


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = {name: table_row(name) for name in RUNS if (OUT_ROOT / name / "summary.json").exists()}
    orders = {}
    for members in FAMILIES.values():
        done = [name for name in members if name in rows]
        for coarse, fine in zip(done, done[1:]):
            one, two = rows[coarse], rows[fine]
            ratio = one["spacing"] / two["spacing"]
            keys = ["internal_force_x", "internal_force_y", "internal_force_magnitude", "internal_torque",
                    *(["torque_inner_plus_outer"] if one["kind"] == "couette" else ["bodies_force_x", "bodies_force_y"])]
            orders[f"{coarse} -> {fine}"] = {"spacing_ratio": ratio, **{key: order(one, two, key, ratio) for key in keys}}
    parts = {name: parts_row(name) for name in PARTS_RUNS if (OUT_ROOT / f"{name}_parts" / "summary.json").exists()}
    for name in [*rows, *(f"{name}_parts" for name in parts)]:
        kind = RUNS[name.removesuffix("_parts")][0]
        head = (f"# momentum_balance.py, {name}: SI per unit depth, sums over the fluid particles in float64; time in "
                f"{'s' if kind == 'couette' else 'L / U'}; window 1 = in the statistics; internal_force = sum m a + the "
                f"forces on the bodies ({', '.join(BODY_NAMES[kind])}), internal_torque about the origin the same way; "
                "torque_<body> = sum r x F of the wall pairs, torque_readout_<body> = with the pairs' couple of the "
                "micro-rotation; internal_force_absolute = sum |m a_ff|; <term>_corrected / _raw (part 2) = sum m times the "
                "fluid pairs' term with M_i grad W / with grad W\n")
        text = (OUT_ROOT / name / "samples.csv").read_text(encoding="utf-8")
        (TABLES / f"{name}.csv").write_text(head + text, encoding="utf-8", newline="\n")
    for name in parts:
        deep_path = OUT_ROOT / f"{name}_parts" / "deep_pairs.csv"
        if deep_path.exists():
            (TABLES / f"{name}_deep_pairs.csv").write_text(
                f"# momentum_balance.py deep-pairs, {name}: SI per unit depth, the fluid pairs with both particles farther than "
                "2 h from every wall, float64 on the host; total = pressure + viscous + coupling\n"
                + deep_path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (TABLES / "momentum_balance.json").write_text(json.dumps({
        "definitions": "F_int = sum_i m_i a_i^ff = sum m a + sum_b F_b; T_int = sum_i m_i (r_i x a_i^ff)_z = sum m (r x a)_z "
                       "+ sum_b T_b; r from the axis / the centre of the cavity; order = log(|mean coarse| / |mean fine|) / "
                       "log(dx coarse / dx fine)",
        "units": "si: N/m, N, kg/m, s; scaled: couette torques / |T_inner|, forces / (|T_inner| / R1); cavity forces / "
                 "(M U^2 / L), torques / (M U^2)",
        "statistics": f"over the window's samples: mean, std (ddof 1); standard_error_of_mean from {BLOCKS} consecutive "
                      "blocks of the window", "runs": list(rows.values()), "orders": orders, "parts": parts}, indent=1),
        encoding="utf-8", newline="\n")
    for name, row in rows.items():
        print(name)
        for key, value in row["scaled"].items():
            print(f"    {key:28s} {value['mean']:+.4e}  std {value['std']:.2e}  se {value['standard_error_of_mean']:.1e}")
        if "torque_balance_over_exact" in row:
            print("    (T_i + T_o) / |exact|:", {k: (f"{100 * v:+.4f} %" if isinstance(v, float) else v)
                                                 for k, v in row["torque_balance_over_exact"].items()})
    for name, row in parts.items():
        print(f"{name}_parts: p < 0 fraction {row['negative_pressure_fraction']['mean']:.4f}; sum check", row["sum_check"])
        for key, value in {**{k: v for k, v in row["parts"].items() if not k.endswith(GROUPS)},
                           **{f"deep pairs {k}": v for k, v in row.get("deep_pairs", {}).items() if k.startswith("total")}
                           }.items():
            print(f"    {key:28s} {value['mean']:+.4e}  std {value['std']:.2e}  se {value['standard_error_of_mean']:.1e}")
    for key, entry in orders.items():
        print(key)
        for quantity, value in entry.items():
            if quantity != "spacing_ratio":
                print(f"    {quantity:28s} {value['order'] if value['order'] is None else round(value['order'], 2)} "
                      f"{value.get('note', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
