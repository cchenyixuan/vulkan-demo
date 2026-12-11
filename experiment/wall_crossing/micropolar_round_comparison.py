"""
micropolar_round_comparison.py - the key numbers of thesis chapter 6 before and after the change of epsilon_h
(claude/micropolar_mechanism_report.md, 2.7): the tables of this checkout (epsilon_squared_factor 1e-6,
V7_DELTA_DENSITY=1) beside those of a checkout at the tag ch6-eps005 (0.0025).

    python -m experiment.wall_crossing.micropolar_round_comparison --base <checkout at ch6-eps005> [--tag chapter]

Writes claude/micropolar_crossing/epsilon_comparison_<tag>.json (rows: case, quantity, old, new, unit) and prints
the rows as a Markdown table. A table that one of the two checkouts lacks is left out.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLES = pathlib.Path("claude") / "micropolar_crossing"


def load(root: pathlib.Path, name: str):
    path = root / TABLES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def percent(value) -> float | None:
    return None if value is None else 100.0 * value


def couette_rows(old, new) -> list:
    rows = []
    old_runs, new_runs = ({row["run"]: row for row in table["runs"]} for table in (old, new))
    old_change, new_change = ({row["run"]: row for row in table["torque_change"]} for table in (old, new))
    for run in new_runs:
        if run not in old_runs or run.endswith("_eps"):
            continue
        rows.append(("Couette " + run, "fit torque against exact", percent(old_runs[run]["fit_deviation"]),
                     percent(new_runs[run]["fit_deviation"]), "%"))
        if run in new_change and run in old_change:
            rows.append(("Couette " + run, "error of D (fit) over D", percent(old_change[run]["fit_error_over_change"]),
                         percent(new_change[run]["fit_error_over_change"]), "%"))
        if new_runs[run]["kind"] == "micropolar":
            rows.append(("Couette " + run, "w rms over Omega", old_runs[run]["spin_rms_over_omega"],
                         new_runs[run]["spin_rms_over_omega"], ""))
    return rows


def startup_rows(old, new) -> list:
    rows = []
    new_runs = {row["name"]: row for row in new}
    for row in old:
        mine = new_runs.get(row["name"])
        if mine is None:
            continue
        for key, name in (("velocity_rms_over_wall_speed", "v rms over U"), ("spin_rms_over_omega", "w rms over Omega")):
            rows.append(("start-up " + row["name"], name, row[key], mine[key], ""))
    return rows


def cavity_rows(old, new) -> list:
    rows = []
    new_runs = {row["run"]: row for row in new["runs"]}
    for row in old["runs"]:
        mine = new_runs.get(row["run"])
        if mine is None:
            continue
        for key in ("u_min", "v_max", "v_min"):
            rows.append(("cavity " + row["run"], f"{key} against the reference", percent(row[f"{key}_deviation"]),
                         percent(mine[f"{key}_deviation"]), "%"))
        for key in ("u_rms_difference", "v_rms_difference"):
            rows.append(("cavity " + row["run"], key.replace("_", " ") + " (U)", row[key], mine[key], ""))
    return rows


def sphere_rows(old, new) -> list:
    rows = []
    for run, row in old.items():
        mine = new.get(run)
        if mine is None:
            continue
        rows.append(("spheres " + run, "torque against the reference", percent(row["torque_deviation"]),
                     percent(mine["torque_deviation"]), "%"))
        if "torque_change" in row and "torque_change" in mine:
            rows.append(("spheres " + run, f"torque change (reference {100 * mine['torque_change_exact']:+.2f} %)",
                         percent(row["torque_change"]), percent(mine["torque_change"]), "%"))
        rows.append(("spheres " + run, "v_phi rms over U", row["velocity_rms_error_over_wall_speed"],
                     mine["velocity_rms_error_over_wall_speed"], ""))
        if row["parameters"]["kind"] == "micropolar":
            rows.append(("spheres " + run, "w rms over Omega", row["spin_rms_error_over_omega"],
                         mine["spin_rms_error_over_omega"], ""))
    return rows


def bearing_rows(old, new) -> list:
    """The old table's runs with V7_DELTA_DENSITY=1 carry the label's ending _delta; the new ones none."""
    rows = []
    for label, row in old.items():
        if not label.endswith("_delta"):
            continue
        mine = new.get(label[:-len("_delta")])
        if mine is None:
            continue
        for key, name in (("force_y_deviation", "load against the reference"),
                          ("torque_deviation", "torque against the reference"),
                          ("load_change", "load change against the control"),
                          ("torque_change", "torque change against the control")):
            if row.get(key) is not None and mine.get(key) is not None:
                rows.append(("bearing " + mine["name"], name, percent(row[key]), percent(mine[key]), "%"))
    return rows


def dipole_rows(old, new) -> list:
    rows = []
    aliases = {"control_n1000_rerun": "control_n1000"}
    for label, row in old["runs"].items():
        mine = new["runs"].get(aliases.get(label, label))
        if mine is None or label.endswith("_delta"):
            continue
        name = "dipole " + mine["name"]
        for index in (0, 1):
            first, second = row["enstrophy_peaks"][index], mine["enstrophy_peaks"][index]
            if first is not None and second is not None:
                rows.append((name, f"enstrophy maximum {index + 1}", first[1], second[1], ""))
        benchmark_old = (row.get("against_benchmark") or {}).get("SM", {})
        benchmark_new = (mine.get("against_benchmark") or {}).get("SM", {})
        for key in ("enstrophy_peak_1", "enstrophy_peak_2"):
            if key in benchmark_old and key in benchmark_new:
                rows.append((name, key.replace("_", " ") + " against the benchmark",
                             percent(benchmark_old[key]["value_deviation"]),
                             percent(benchmark_new[key]["value_deviation"]), "%"))
        control_old, control_new = row.get("against_control"), mine.get("against_control")
        if control_old and control_new:
            if control_old["enstrophy_peak_1"] and control_new["enstrophy_peak_1"]:
                rows.append((name, "enstrophy maximum 1 against the control",
                             percent(control_old["enstrophy_peak_1"]["value_change"]),
                             percent(control_new["enstrophy_peak_1"]["value_change"]), "%"))
            rows.append((name, "wall vorticity against the control", percent(control_old["wall_vorticity_change"]),
                         percent(control_new["wall_vorticity_change"]), "%"))
    return rows


SECTIONS = (("couette_chapter.json", couette_rows), ("startup_chapter.json", startup_rows),
            ("cavity_round1.json", cavity_rows), ("spherical_chapter.json", sphere_rows),
            ("eccentric_chapter.json", bearing_rows), ("dipole_chapter.json", dipole_rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="a checkout at the tag ch6-eps005")
    parser.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    base = pathlib.Path(arguments.base)
    rows = []
    for name, function in SECTIONS:
        old, new = load(base, name), load(REPOSITORY_ROOT, name)
        if old is None or new is None:
            print(f"[micropolar_round_comparison] {name}: left out ({'old' if old is None else 'new'} table absent)")
            continue
        if old == new:
            print(f"[micropolar_round_comparison] {name}: left out (this checkout still holds the old table)")
            continue
        rows += [{"case": case, "quantity": quantity, "old": first, "new": second, "unit": unit}
                 for case, quantity, first, second, unit in function(old, new)]
    path = REPOSITORY_ROOT / TABLES / f"epsilon_comparison_{arguments.tag}.json"
    path.write_text(json.dumps({"old": "tag ch6-eps005: epsilon_squared_factor 0.0025",
                                "new": "epsilon_squared_factor 1e-6, V7_DELTA_DENSITY=1", "rows": rows}, indent=1),
                    encoding="utf-8", newline="\n")

    def shown(value, unit: str) -> str:
        if value is None:
            return "-"
        return f"{value:+.2f} %" if unit == "%" else f"{value:.3g}"
    print("| case | quantity | old (0.0025) | new (1e-6) |")
    print("|---|---|---|---|")
    for row in rows:
        print(f"| {row['case']} | {row['quantity']} | {shown(row['old'], row['unit'])} | "
              f"{shown(row['new'], row['unit'])} |")
    print(f"[micropolar_round_comparison] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
