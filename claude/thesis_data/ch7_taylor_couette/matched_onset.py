"""
matched_onset.py - the onset Reynolds number of the micropolar groups of case B3 with the SPH bias of case B1 taken
off at a matched fitting range (claude/app_cases_report.md, section 4.1).

The straight line through A^2 against Re bends down, so its zero depends on how far above the onset the fitted runs
lie (B1: 70.66 from Re 72, 73 and 68.00 from Re 75, 80). The bias of B1 is taken off only when B1 is fitted at the
same Re / Re_c as the micropolar group: for a micropolar fit with zero Re_m through runs at Re_i, the Newtonian A^2 is
interpolated (piecewise linear between the B1 runs with vortices) at Re_c,N * Re_i / Re_m, and Re_c,N is iterated
until it is the zero of the line through those interpolated points. The corrected onset is Re_m * 68.19 / Re_c,N.

A group with a single run above the onset (m_l = 2 follow) gets an estimate from its amplitude alone (see the end of
main()).

    data/matched_onset.json   per group and fitting set: runs, zero, matched Newtonian points and zero, corrected
                              onset, deviation from the linear theory; for a single run above the onset, the
                              estimate from each group with a line

    data/matched_onset_follow.json   (the command follow; claude/app_cases_report.md, section 9) the same fits of the
                              two groups whose inner cylinder turns with the micro-structure (micro_rotation: follow,
                              2026-12-24), and ratio_to_newtonian = zero / matched Newtonian zero, the measured
                              Re_c / Re_c,N. data/matched_onset.json keeps the 16 runs of case B3 (of the follow runs
                              only Re 85 and 109, d / l = 2). fits_twelve_cells: the same three sets taken only from
                              the runs whose 12 cells fill the height (Re 100 and 104 of d / l = 2 pass the torque
                              criterion with 10 cells); "fits" stays the rule of section 4.1. A set whose matched
                              Newtonian iteration does not settle has "matched": what it did, and no corrected onset.

Run from the repository root after quicklook.py:  python claude/thesis_data/ch7_taylor_couette/matched_onset.py [follow]
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TABLE = HERE / "data" / "taylor_couette.json"
OUTPUT = HERE / "data" / "matched_onset.json"
VORTEX_THRESHOLD = 1.01        # the criterion of the tool: middle torque over the laminar value
# linear theory for infinite cylinders, kappa / mu = 3, j = l^2, Re with mu + kappa / 2, outer cylinder no-spin
# (supplement of 2026-12-13); the key is (d / l, inner cylinder rotation)
THEORY = {(2, "zero"): 102.1, (4, "zero"): 91.8, (2, "follow"): 94.9, (4, "follow"): 84.1}
# the command follow: the values given for this round (2026-12-24), one digit more
FOLLOW_THEORY = {(2, "follow"): 94.85, (4, "follow"): 84.15}
FOLLOW_OUTPUT = HERE / "data" / "matched_onset_follow.json"
B3_FOLLOW_RUNS = ("re085_n20_m2_follow", "re109_n20_m2_follow")      # the follow runs of case B3 (2026-12-15)
FULL_HEIGHT_CELLS = 12         # end plates at z = +-6 d: twelve cells fill the height


def group_key(row: dict) -> tuple:
    parameters = row["parameters"]
    return parameters["resolution"], parameters["gap_over_length"], parameters["inner_rotation"]


def line_zero(reynolds_numbers, squared_amplitudes) -> float:
    slope, intercept = np.polyfit(np.asarray(reynolds_numbers, float), np.asarray(squared_amplitudes, float), 1)
    return float(-intercept / slope)


def matched_newtonian_zero(ratios, newtonian_reynolds, newtonian_squared_amplitudes, first_guess: float) -> tuple:
    """(zero, points, failure). failure is None when the iteration settled; otherwise it says what the iteration did
    and the zero means nothing: the matched points left the Newtonian runs with vortices (outside them the
    interpolation is flat), or the iteration kept alternating (the Newtonian A^2 has a kink at Re 73)."""
    newtonian_zero, history = first_guess, []
    for iteration_index in range(200):
        points = ratios * newtonian_zero
        if points.min() < newtonian_reynolds[0] or points.max() > newtonian_reynolds[-1]:
            return newtonian_zero, points, ("the matched points leave the Newtonian runs with vortices (Re "
                                            f"{newtonian_reynolds[0]:g} to {newtonian_reynolds[-1]:g}): points "
                                            + ", ".join(f"{value:.2f}" for value in points) + " after zeros "
                                            + ", ".join(f"{value:.2f}" for value in [first_guess] + history))
        values = np.interp(points, newtonian_reynolds, newtonian_squared_amplitudes)
        updated = line_zero(points, values)
        if abs(updated - newtonian_zero) < 1e-9:
            return newtonian_zero, points, None
        history.append(updated)
        newtonian_zero = updated
    return newtonian_zero, points, ("not converged in 200 iterations: the zero alternates between "
                                    f"{min(history[-2:]):.2f} and {max(history[-2:]):.2f}")


def fit_sets(above: list, follow: bool, theory: float, theory_newtonian: float, newtonian_reynolds,
             newtonian_squared_amplitudes, title: str) -> dict:
    """The three fitting sets of the runs `above` (sorted by Re): first two, first three, second and third."""
    # (runs taken, number of runs the set needs)
    fitting_sets = {"first_two": (above[:2], 2), "first_three": (above[:3], 3), "second_and_third": (above[1:3], 2)}
    entries = {}
    for label, (fitted, needed) in fitting_sets.items():
        if len(fitted) < needed:
            continue
        reynolds_numbers = np.array([row["parameters"]["reynolds"] for row in fitted], float)
        micropolar_zero = line_zero(reynolds_numbers, [row["amplitude"] ** 2 for row in fitted])
        ratios = reynolds_numbers / micropolar_zero
        newtonian_zero, newtonian_points, failure = matched_newtonian_zero(
            ratios, newtonian_reynolds, newtonian_squared_amplitudes, theory_newtonian)
        if failure is not None:
            entries[label] = {"runs": [row["name"] for row in fitted], "zero": micropolar_zero,
                              "ratios": ratios.tolist(), "matched": failure}
            print(f"{title} {label:16s} Re {reynolds_numbers.astype(int).tolist()}: zero {micropolar_zero:7.2f}; "
                  f"no matched Newtonian zero - {failure}")
            continue
        corrected = micropolar_zero * theory_newtonian / newtonian_zero
        entries[label] = {"runs": [row["name"] for row in fitted], "zero": micropolar_zero,
                          "ratios": ratios.tolist(), "newtonian_points": newtonian_points.tolist(),
                          "newtonian_zero": newtonian_zero,
                          "newtonian_bias": newtonian_zero / theory_newtonian - 1.0,
                          "corrected": corrected, "deviation_from_theory": corrected / theory - 1.0}
        if follow:
            entries[label]["ratio_to_newtonian"] = micropolar_zero / newtonian_zero
        print(f"{title} {label:16s} Re {reynolds_numbers.astype(int).tolist()}: "
              f"zero {micropolar_zero:7.2f}; Newtonian at {np.round(newtonian_points, 1).tolist()} -> "
              f"{newtonian_zero:6.2f} ({100 * (newtonian_zero / theory_newtonian - 1):+.2f} %); corrected "
              f"{corrected:7.2f}, theory {theory}, {100 * (corrected / theory - 1):+.2f} %")
    return entries


def main(follow: bool = False) -> None:
    theories, output = (FOLLOW_THEORY, FOLLOW_OUTPUT) if follow else (THEORY, OUTPUT)
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    theory_newtonian = table["critical_reynolds_linear_theory"]
    groups = {}
    for row in table["runs"].values():
        if follow or row["parameters"]["inner_rotation"] != "follow" or row["name"] in B3_FOLLOW_RUNS:
            groups.setdefault(group_key(row), []).append(row)
    newtonian = sorted((row for row in groups[(20, None, "zero")] if row["torque_middle_over_laminar"] > VORTEX_THRESHOLD),
                       key=lambda row: row["parameters"]["reynolds"])
    newtonian_reynolds = np.array([row["parameters"]["reynolds"] for row in newtonian], float)
    newtonian_squared_amplitudes = np.array([row["amplitude"] ** 2 for row in newtonian])
    result = {"newtonian_runs": [row["name"] for row in newtonian], "theory_newtonian": theory_newtonian, "groups": {}}
    above_by_group = {}
    for (resolution, gap_over_length, inner_rotation), rows in sorted(groups.items(), key=str):
        if gap_over_length is None or resolution != 20 or (gap_over_length, inner_rotation) not in theories:
            continue
        theory = theories[(gap_over_length, inner_rotation)]
        above = sorted((row for row in rows if row["torque_middle_over_laminar"] > VORTEX_THRESHOLD),
                       key=lambda row: row["parameters"]["reynolds"])
        selections = [("fits", above, "")]
        if follow:
            selections.append(("fits_twelve_cells", [row for row in above if row["cells"] >= FULL_HEIGHT_CELLS],
                               " (12 cells)"))
        fits = {}
        for fits_key, taken, note in selections:
            fits[fits_key] = fit_sets(taken, follow, theory, theory_newtonian, newtonian_reynolds,
                                      newtonian_squared_amplitudes, f"m{gap_over_length} {inner_rotation:6s}{note}")
        result["groups"][f"m{gap_over_length}_{inner_rotation}"] = {"theory": theory, **fits,
                                                                     "above": [row["name"] for row in above]}
        above_by_group[f"m{gap_over_length}_{inner_rotation}"] = above
    # a group with a single run above the onset has no line; its onset is estimated by the amplitude alone: the
    # Re at which a group with a line reaches the same A^2, over that group's corrected onset (first-three fit), gives
    # Re / Re_c at that amplitude, and the single run's Re divided by that ratio is the estimate. This
    # assumes A^2 against Re / Re_c is the same curve in both groups (m_l = 2 and 4 no-spin agree to 0.3 %).
    for key, above in above_by_group.items():
        if len(above) != 1:
            continue
        single = above[0]
        estimates = {}
        for reference_key, reference_above in above_by_group.items():
            reference_fit = result["groups"][reference_key]["fits"].get("first_three")
            if reference_fit is None or "corrected" not in reference_fit:
                continue
            reference_reynolds = [row["parameters"]["reynolds"] for row in reference_above]
            reference_squared_amplitudes = [row["amplitude"] ** 2 for row in reference_above]
            matched_reynolds = float(np.interp(single["amplitude"] ** 2, reference_squared_amplitudes,
                                               reference_reynolds))
            ratio = matched_reynolds / reference_fit["corrected"]
            estimate = single["parameters"]["reynolds"] / ratio
            theory = result["groups"][key]["theory"]
            estimates[reference_key] = {"matched_reynolds": matched_reynolds, "ratio": ratio, "estimate": estimate,
                                        "deviation_from_theory": estimate / theory - 1.0}
            print(f"{key} single run {single['name']} (A^2 {single['amplitude'] ** 2:.5f}): {reference_key} reaches it "
                  f"at Re {matched_reynolds:.2f}, Re / Re_c {ratio:.4f} -> estimate {estimate:.2f}, theory {theory}, "
                  f"{100 * (estimate / theory - 1):+.2f} %")
        result["groups"][key]["single_run_estimates"] = estimates
    output.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"[ch7_taylor_couette] {output.relative_to(HERE.parents[2])}")


if __name__ == "__main__":
    main(follow=sys.argv[1:] == ["follow"])
