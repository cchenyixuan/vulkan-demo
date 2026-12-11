"""
micropolar_reference_resolution.py - how far the reference solutions of thesis chapter 6 are resolved: every reference
at two resolutions (or tolerances), with the chapter's own parameters (claude/micropolar_mechanism_report.md, the
notes on the references; appendix G of the thesis).

    couette     the closed form (micropolar_couette_reference.py): the torque through 401 circles, the budget's
                integrals on 400 against 800 panels, for the family s = 0, 1, 2
    transient   the radial start-up / spin-down problem (micropolar_startup.reference_transient): 2001 nodes and
                step 2e-5 against 1001 nodes and 4e-5, j = l^2, 10 l^2, 100 l^2
    cavity      the finite-difference cavity (micropolar_cavity_reference.py; its stored numbers): the finest grid
                against the value extrapolated to zero spacing
    spheres     the radial boundary-value problem (micropolar_spherical_couette_reference.py): tolerance 1e-8
                against the runs' 1e-10 (1e-12 needs more than the solver's 400000 nodes); the torque through 41
                spheres
    bearing     the spectral solution (micropolar_bearing_reference.py): 28 x 96 (the tables) and 36 x 128 (the
                figures' fields) against 44 x 160; the thin film (micropolar_film.py): 20000 against 40000 angles

Writes claude/micropolar_crossing/reference_resolution_<tag>.json.

    python -m experiment.wall_crossing.micropolar_reference_resolution [--tag chapter]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.validation import micropolar_bearing_reference as bearing                     # noqa: E402
from experiment.validation import micropolar_couette_reference as closed_form                 # noqa: E402
from experiment.validation import micropolar_film as film                                     # noqa: E402
from experiment.validation import micropolar_spherical_couette_reference as spheres_reference  # noqa: E402
from experiment.wall_crossing import micropolar_couette as couette                            # noqa: E402
from experiment.wall_crossing import micropolar_eccentric as eccentric                        # noqa: E402
from experiment.wall_crossing import micropolar_spherical_couette as spheres                  # noqa: E402
from experiment.wall_crossing import micropolar_startup as startup                            # noqa: E402

TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"


def couette_rows() -> list:
    rows = []
    for factor, name in sorted(couette.FAMILY.items()):
        p = couette.parameters(name)
        solution, torque = couette.closed_form(p)
        radius = np.linspace(couette.INNER, couette.OUTER, 401)
        through = closed_form.torque_per_unit_length(solution, radius)
        momentum, angular = closed_form.equation_residuals(solution, radius)
        coarse = closed_form.budget(solution, couette.WALL_SPEED, 0.0, panels=400)
        fine = closed_form.budget(solution, couette.WALL_SPEED, 0.0, panels=800)
        scale = abs(coarse["force_power"])
        rows.append({"run": name, "wall_spin_factor": factor,
                     "system_condition_number": solution.system_condition_number,
                     "equation_residual_largest": float(max(momentum.max(), angular.max())),
                     "torque_through_circles_spread": float(np.ptp(through) / abs(torque)),
                     "budget_400_against_800_panels": float(max(
                         abs(coarse[key] - fine[key]) for key in ("dissipation_newtonian", "dissipation_rotation",
                                                                  "dissipation_gradient")) / scale),
                     "power_balance_over_power": float(abs(fine["power_balance"]) / scale)})
    return rows


def transient_rows() -> list:
    rows = []
    omega = couette.WALL_SPEED / couette.INNER
    for name in ("j001", "j010", "j100"):
        p = startup.run_parameters(name)
        for phase in ("start", "stop"):
            end = startup.START_TIMES[name] if phase == "start" else startup.stop_time(p)
            times = np.linspace(0.0, end, 41)[1:]
            fine = startup.reference_transient(p, None, times, phase)
            coarse = startup.reference_transient(p, None, times, phase, nodes=1001, step=4.0e-5)
            terms_fine = startup.profile_energy_terms(fine["radius"], fine["velocity"], fine["spin"], p)
            terms_coarse = startup.profile_energy_terms(coarse["radius"], coarse["velocity"], coarse["spin"], p)
            steady = startup.profile_energy_terms(
                fine["radius"], *(values[None, :] for values in startup.steady_profiles(p, fine["radius"])), p)
            scale = float(steady["kinetic"][0])
            later = times > 0.25 * startup.GAP_TIME     # the wall's jump is a sheet of vorticity at first
            row = {"run": name, "phase": phase, "end_time_in_gap_times": float(end / startup.GAP_TIME),
                   "velocity_difference_over_wall_speed": float(np.abs(
                       fine["velocity"][:, ::2] - coarse["velocity"]).max() / couette.WALL_SPEED),
                   "spin_difference_over_omega": float(np.abs(fine["spin"][:, ::2] - coarse["spin"]).max() / omega),
                   "spin_difference_later_over_omega": float(np.abs(
                       fine["spin"][later][:, ::2] - coarse["spin"][later]).max() / omega)}
            for key in ("kinetic", "spin"):
                row[f"{key}_difference_over_steady_kinetic"] = float(
                    np.abs(terms_fine[key] - terms_coarse[key]).max() / scale)
            for key in ("exchange_core", "exchange_wall", "dissipation_rotation", "dissipation_gradient"):
                row[f"{key}_difference_later_over_scale"] = float(
                    np.abs(terms_fine[key][later] - terms_coarse[key][later]).max() / (scale / startup.GAP_TIME))
            rows.append(row)
    return rows


def cavity_rows() -> list:
    path = TABLES / "cavity_reference" / "cavity_reference.json"
    stored = json.loads(path.read_text(encoding="utf-8"))["cases"]
    rows = []
    for case in ("newtonian_far", "micropolar"):
        entry = stored[case]
        finest = entry["grids"][-1]
        row = {"case": case, "resolutions": entry["resolutions"]}
        for key in ("u_min", "v_max", "v_min"):
            extrapolated = entry["extrapolated"][key]
            value = extrapolated["extrapolated"] if isinstance(extrapolated, dict) else extrapolated
            row[key] = {"finest_grid": finest[key], "extrapolated": value,
                        "finest_against_extrapolated": finest[key] / value - 1.0,
                        "observed_order": extrapolated.get("order") if isinstance(extrapolated, dict) else None}
        rows.append(row)
    return rows


def sphere_rows() -> list:
    rows = []
    for name in ("r10_m2", "r10_m2_follow"):
        p = spheres.parameters(name)
        arguments = (spheres.INNER, spheres.OUTER, spheres.DENSITY * (p["viscosity"] - p["coupling"]),
                     spheres.DENSITY * p["coupling"], spheres.DENSITY * p["viscosity_rotation"], spheres.OMEGA)
        wall_spin = spheres.OMEGA if p["micro_rotation"] == "follow" else 0.0
        loose = spheres_reference.solve(*arguments, inner_wall_spin=wall_spin, tolerance=1.0e-8)
        tight = spheres_reference.solve(*arguments, inner_wall_spin=wall_spin)           # the runs' 1e-10
        radius = np.linspace(spheres.INNER, spheres.OUTER, 41)
        through = np.asarray(spheres_reference.torque_at(tight, radius))
        first, second = spheres_reference.profiles(loose, radius), spheres_reference.profiles(tight, radius)
        rows.append({"run": name, "torque": tight["torque"],
                     "torque_tolerance_1e-8_against_1e-10": loose["torque"] / tight["torque"] - 1.0,
                     "torque_through_spheres_spread": float(np.ptp(through) / abs(tight["torque"])),
                     "mesh_nodes": [int(loose["solution"].x.size), int(tight["solution"].x.size)],
                     "profile_difference_largest": float(max(
                         np.abs(first[key] - second[key]).max() for key in ("velocity", "radial_spin", "polar_spin")))})
    return rows


def bearing_rows() -> list:
    rows = []
    for name in ("e06_n100_m2", "e06_n100_m5", "e06_n100_m10", "e06_n100_m5_follow"):
        p = eccentric.parameters(name)
        solved = {points: eccentric.spectral_reference(p, radial_points=points[0], angular_points=points[1])
                  for points in ((28, 96), (36, 128), (44, 160))}
        finest = solved[(44, 160)]
        row = {"run": name, "load": float(finest["force"][1]), "torque": float(finest["torque"])}
        for points in ((28, 96), (36, 128)):
            row[f"{points[0]}x{points[1]}_against_44x160"] = {
                "load": float(solved[points]["force"][1] / finest["force"][1] - 1.0),
                "torque": float(solved[points]["torque"] / finest["torque"] - 1.0)}
        length = p["length"]
        displacement = film.displacement_over_length(eccentric.COUPLING_RATIO) * length
        coarse = film.thin_film_bearing(p["eccentricity"], eccentric.GAP, eccentric.INNER, length, displacement)
        fine = film.thin_film_bearing(p["eccentricity"], eccentric.GAP, eccentric.INNER, length, displacement,
                                      points=40000)
        row["thin_film_20000_against_40000_angles"] = {"load": coarse["load"] / fine["load"] - 1.0,
                                                       "torque": coarse["torque"] / fine["torque"] - 1.0}
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="chapter")
    arguments = parser.parse_args()
    table = {"couette": couette_rows(), "transient": transient_rows(), "cavity": cavity_rows(),
             "spheres": sphere_rows(), "bearing": bearing_rows()}
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"reference_resolution_{arguments.tag}.json"
    path.write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
    for section, rows in table.items():
        for row in rows:
            print(section, json.dumps(row))
    print(f"[micropolar_reference_resolution] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
