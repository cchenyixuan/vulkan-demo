"""
taylor_couette_cells.py - thesis chapter 7, case B: Taylor-Couette flow between a turning inner cylinder and an outer
cylinder at rest, closed by end plates at rest, through the onset of Taylor cells; on wall_boundary crossing with
analytic primitives.

Setting: R_i = 1 turning at Omega_i = 1 about z (body 1), R_o = 2 (body 0), d = R_o - R_i = 1, radius ratio 0.5,
end plates z = +-6 (body 2; height 12 d); Re = Omega_i R_i d / nu; from rest; c0 = 10 Omega_i R_i. The time unit is
d^2 / nu = Re / Omega_i. Micropolar runs: kappa / mu = 3, m = d / l (2 or 4), j = l^2, w(0) = 0, Re on (mu + kappa /
2), the walls no-spin or the inner cylinder `follow` (w_b = Omega_i e_z).

A run's name: re<Re>_n<d / dx>[_m<d / l>][_follow], e.g. re100_n20, re110_n20_m2, re090_n20_m2_follow; a Reynolds
number that is not a whole number is written with p for the point (re074p286_n20).

The scan of kappa at one rotation rate (claude/app_cases_report.md; the thesis' chapter 6): the coefficient in front
of lap v, nu = (mu + kappa) / rho, is kept, Re' = Omega_i R_i d / nu, and the share s = c / nu = kappa / (mu + kappa)
is raised; the Reynolds number of this tool (on mu + kappa / 2) is then Re = Re' / (1 - s / 2). Names
share_<series>_s<100 s>_n<d / dx>[_rp<Re'>] (Re' = SHARE_REYNOLDS_PRIME without the ending):

    low   the Newtonian fluid of viscosity nu (1 - s / 2) (the lower baseline; the upper one is re<Re'>_n<d / dx>)
    a     xi = 0, Theta = 2 c SHARE_RELAXATION_TIME (= 0.1 c / Omega_i), w(0) = 0, the free wall of the micro-rotation
          (physics.micropolar.wall_micro_rotation: free)
    b     Theta = SHARE_MICRO_INERTIA (0.09375 d^2 = 1.5 l^2 with l = d / 4), xi = (nu - c / 2) Theta, w(0) = 0,
          no-spin walls

share_material(Re', s, rule, Theta) gives the coefficients of any such fluid (rule: "none" = xi 0, "bound" =
xi = (nu - c / 2) Theta).

    cases     cases/app_cases/taylor_couette_<name>/ for the names given (default: the planned Newtonian runs)
    run       one run -> logs/app_cases/taylor_couette_cells/<label>/ (common.run_case): series.jsonl (every 0.1
              d^2 / nu), fields/ (means over 1 d^2 / nu), blocks/ (means over 2 d^2 / nu), final.npz, slab.npz
    smoke     the checks of a smoke run
    analyse   the measures of a run's last block -> <run>/analysis.json
    table     claude/app_cases/taylor_couette.json (with the onset from A^2 against Re)
    share-table   claude/app_cases/taylor_couette_share.json (the share runs and their upper baseline)

Series: energy, the torque on the fluid from the inner cylinder (whole height, and in bins of 0.5 d along z), from
the outer cylinder and from the plates, the amplitude A = max |u_r| of the azimuthal mean at mid-gap within |z| < 3 d,
the mid-gap profile of u_r(z) (the mean over the cells within 2 dx of r = 1.5), max |v|, the particle count.

Torques from the binned azimuthal means: the inner cylinder's traction on the fluid is -[mu r d(u_theta / r)/dr +
kappa (d u_theta / dr - w_b)] with d u_theta / dr at the wall from a quadratic through the wall's velocity over the
4 cells beside it; the micropolar couple -gamma d w_z / d s is added. On a free wall (series a) the wall's value of w
is the fluid's own, a free quadratic through the same cells (w_z on the cylinders, w_r on the plates, whose traction
is (mu + kappa) d u_theta / dz + kappa w_r), and there is no couple. T_C = 4 pi mu Omega_i R_i^2 R_o^2 H / (R_o^2 -
R_i^2) = 64 pi mu is the laminar Couette torque of the whole height (mu = the Newtonian control's viscosity
(mu + kappa / 2) for a micropolar run).

The volume constraint is on (relaxation time 6 defrag cadences, the integral term on): the density diffusion term's
wall pairs on the turning cylinder are a steady density sink (the pressure's normal gradient falls from rho Omega^2
R_i at the wall to a fraction of it within one support; without the constraint the mean density falls by 1.4e-3 per
1 / Omega_i at d / dx = 20 and the run fails). The constraint returns that density uniformly, which leaves a steady
radial drift towards the inner cylinder; `mid_gap_mean` is the mean of u_r(z) at mid-gap over the height (0 for a
solenoidal flow), and the amplitude A is taken after subtracting it.

Convergence (blocks of 2 d^2 / nu): the block means of A and of the inner torque within 0.5 %, twice in a row; at
least 10, at most 60 d^2 / nu.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.app_cases import common                                                     # noqa: E402

TOOL = "taylor_couette_cells"
INNER, OUTER, HALF_HEIGHT, OMEGA = 1.0, 2.0, 6.0, 1.0
GAP = OUTER - INNER
HEIGHT = 2.0 * HALF_HEIGHT
CRITICAL_REYNOLDS = 68.2                    # infinite cylinders, radius ratio 0.5 (linear theory)
CRITICAL_WAVELENGTH = 2.0 * math.pi / 3.16
NEWTONIAN_NAMES = [f"re{value:03d}_n20" for value in (50, 60, 65, 70, 75, 80, 90, 100, 120, 150)]
NAME_PATTERN = re.compile(r"re(\d+(?:p\d+)?)_n(\d+)(?:_m(\d+))?(_follow)?$")
# the scan of kappa at one rotation rate (module docstring)
SHARE_NAME_PATTERN = re.compile(r"share_(low|a|b)_s(\d{3})_n(\d+)(?:_rp(\d+(?:p\d+)?))?$")
SHARE_REYNOLDS_PRIME = 65.0
SHARE_RELAXATION_TIME = 0.05 / OMEGA        # tau = Theta / (2 c) of series a: Theta = 0.1 c / Omega_i
SHARE_MICRO_INERTIA = 0.09375 * GAP ** 2    # Theta of series b
SHARE_NAMES = [f"share_{series}_s{tag}_n20" for tag in ("075", "050", "025") for series in ("low", "a", "b")]
TORQUE_BIN = 0.5 * GAP
LARGEST_CADENCE = 250.0                     # defrag (and volume constraint update) at most every this many steps
MIDDLE = 3.0 * GAP                          # the amplitude and the middle section's torque: |z| < MIDDLE


def share_material(reynolds_prime: float, share: float, rule: str, micro_inertia: float) -> dict:
    """The solver's coefficients of the micropolar fluid with nu = (mu + kappa) / rho = Omega_i R_i d / Re',
    c = share nu, Theta = micro_inertia and xi by the rule: "none" (0; the free wall) or "bound"
    ((nu - c / 2) Theta, so that Theta is the critical micro-inertia; no-spin walls). far_viscosity = nu - c / 2;
    length: l with l^2 = xi nu / (c (2 nu - c)), None for xi = 0."""
    if rule not in ("none", "bound"):
        raise ValueError(f"rule {rule!r}: none | bound")
    viscosity = OMEGA * INNER * GAP / reynolds_prime
    coupling = share * viscosity
    far_viscosity = viscosity - 0.5 * coupling
    rotation = 0.0 if rule == "none" else far_viscosity * micro_inertia
    return {"kind": "micropolar", "viscosity": viscosity, "wall_viscosity": viscosity,
            "viscosity_transfer": coupling - viscosity, "viscosity_rotation": rotation, "micro_inertia": micro_inertia,
            "coupling": coupling, "far_viscosity": far_viscosity,
            "length": None if rule == "none" else math.sqrt(rotation * viscosity
                                                           / (coupling * (2.0 * viscosity - coupling))),
            "wall_rule": "free" if rule == "none" else "body"}


def share_parameters(name: str) -> dict:
    match = SHARE_NAME_PATTERN.match(name)
    series, share, resolution = match.group(1), int(match.group(2)) / 100.0, int(match.group(3))
    reynolds_prime = SHARE_REYNOLDS_PRIME if match.group(4) is None else float(match.group(4).replace("p", "."))
    viscosity = OMEGA * INNER * GAP / reynolds_prime
    far_viscosity = viscosity * (1.0 - 0.5 * share)
    spacing = GAP / resolution
    p = {"name": name, "reynolds": OMEGA * INNER * GAP / far_viscosity, "reynolds_prime": reynolds_prime,
         "share": share, "series": series, "resolution": resolution, "gap_over_length": None,
         "inner_rotation": "zero", "far_viscosity": far_viscosity, "upper_viscosity": viscosity}
    p.update(common.discretisation(spacing, OMEGA * INNER))
    if series == "low":
        p.update(common.material_parameters(far_viscosity, None))
    elif series == "a":
        p.update(share_material(reynolds_prime, share, "none", 2.0 * share * viscosity * SHARE_RELAXATION_TIME))
    else:
        p.update(share_material(reynolds_prime, share, "bound", SHARE_MICRO_INERTIA))
        p["gap_over_length"] = GAP / p["length"]
    p["far_viscosity"] = far_viscosity
    return finish_parameters(p)


def finish_parameters(p: dict) -> dict:
    """The sampling plan, the volume constraint's time and the Couette torque of a run's parameters."""
    far_viscosity = p["far_viscosity"]
    p["cadence"], p["cadences_per_sample"] = common.sample_plan(0.1 * GAP ** 2 / far_viscosity, p["timestep"],
                                                                LARGEST_CADENCE)
    # the volume constraint (module docstring): its updates happen at defrags, at most a fifth of its relaxation time
    p["volume_constraint"] = 6.0 * p["cadence"] * p["timestep"]
    p["couette_torque"] = 4.0 * math.pi * far_viscosity * OMEGA * INNER ** 2 * OUTER ** 2 * HEIGHT \
        / (OUTER ** 2 - INNER ** 2)
    return p


def parameters(name: str) -> dict:
    if SHARE_NAME_PATTERN.match(name):
        return share_parameters(name)
    match = NAME_PATTERN.match(name)
    if match is None:
        raise ValueError(f"run name {name!r}: re<Re>_n<d / dx>[_m<d / l>][_follow] or "
                         "share_<low|a|b>_s<100 s>_n<d / dx>[_rp<Re'>]")
    reynolds = float(match.group(1).replace("p", ".")) if "p" in match.group(1) else int(match.group(1))
    resolution = int(match.group(2))
    lengths = None if match.group(3) is None else int(match.group(3))
    spacing = GAP / resolution
    far_viscosity = OMEGA * INNER * GAP / reynolds
    p = {"name": name, "reynolds": reynolds, "resolution": resolution, "gap_over_length": lengths,
         "inner_rotation": "follow" if match.group(4) else "zero", "far_viscosity": far_viscosity}
    p.update(common.discretisation(spacing, OMEGA * INNER))
    p.update(common.material_parameters(far_viscosity, None if lengths is None else GAP / lengths))
    return finish_parameters(p)


def case_directory(name: str) -> pathlib.Path:
    return common.CASES / f"taylor_couette_{name}"


def write_case(name: str) -> dict:
    p = parameters(name)
    reach = 2.0 * p["support"]
    micropolar = p["kind"] == "micropolar"
    title = (f"Taylor-Couette flow with end plates {name}, Re = {p['reynolds']}, d / dx = {p['resolution']}"
             + (f", micropolar d / l = {p['gap_over_length']} (the inner cylinder {p['inner_rotation']})"
                if micropolar and "series" not in p else "")
             + (f", the scan of kappa: Re' = {p['reynolds_prime']}, s = {p['share']}, series {p['series']}"
                + (" (the free wall of the micro-rotation)" if p.get("wall_rule") == "free" else "")
                if "series" in p else ""))
    description = (
        f"# The inner cylinder R_i = {INNER} turns about z at Omega_i = {OMEGA} (body 1), the outer cylinder R_o = "
        f"{OUTER}\n# (body 0) and the end plates z = +-{HALF_HEIGHT} (body 2) are at rest. Re = Omega_i R_i d / nu = "
        f"{p['reynolds']} (nu = {p['far_viscosity']!r}"
        + (f";\n# micropolar: nu = {p['viscosity']!r}, nu_t = {p['viscosity_transfer']!r}, xi = "
           f"{p['viscosity_rotation']!r}, Theta = {p['micro_inertia']!r}" if micropolar else "") + ").")
    spin = ", micro_rotation: follow" if p["inner_rotation"] == "follow" else (", micro_rotation: 0" if micropolar
                                                                              else "")
    primitives = [
        f"{{type: cylinder, name: inner, centre: [0.0, 0.0, 0.0], radius: {INNER!r}, fluid: outside, "
        f"axis: [0.0, 0.0, 1.0], body: 1}}",
        f"{{type: cylinder, name: outer, centre: [0.0, 0.0, 0.0], radius: {OUTER!r}, fluid: inside, "
        f"axis: [0.0, 0.0, 1.0], body: 0}}",
        f"{{type: half_space, name: bottom, point: [0.0, 0.0, {-HALF_HEIGHT!r}], normal: [0.0, 0.0, 1.0], body: 2}}",
        f"{{type: half_space, name: top, point: [0.0, 0.0, {HALF_HEIGHT!r}], normal: [0.0, 0.0, -1.0], body: 2}}",
    ]
    bodies = [
        "{name: outer cylinder, velocity: [0.0, 0.0, 0.0]}",
        f"{{name: inner cylinder, velocity: [0.0, 0.0, 0.0], angular_velocity: [0.0, 0.0, {OMEGA!r}], "
        f"centre: [0.0, 0.0, 0.0]{spin}}}",
        "{name: end plates, velocity: [0.0, 0.0, 0.0]}",
    ]
    files = common.case_files(TOOL, title, description, p, primitives, bodies,
                              [-OUTER - reach, -OUTER - reach, -HALF_HEIGHT - reach],
                              [OUTER + reach, OUTER + reach, HALF_HEIGHT + reach])
    common.write_case(case_directory(name), files)
    print(f"[{TOOL}] {case_directory(name).relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt {p['timestep']:g}, "
          f"a sample every {p['cadences_per_sample']} x {p['cadence']} steps", flush=True)
    return p


def command_cases(arguments) -> int:
    for name in arguments.names or NEWTONIAN_NAMES:
        write_case(name)
    return 0


# ------------------------------------------------------------------------------------------------ measures
def wall_torques(means: dict, grid: common.MeridionalGrid, p: dict) -> dict:
    """The torque about z on the fluid from each wall, per unit density (module docstring)."""
    bins = common.WALL_FIT_BINS
    micropolar = p["kind"] == "micropolar"
    viscosity, coupling = p["wall_viscosity"], p["coupling"]
    count, velocity, radius, height = (means[key] for key in ("count", "azimuthal_velocity", "radius", "height"))
    heights = np.diff(grid.axial_edges)
    ring = math.pi * (grid.radial_edges[1:] ** 2 - grid.radial_edges[:-1] ** 2)
    inner_spin = OMEGA if p["inner_rotation"] == "follow" else 0.0
    free_wall = micropolar and p.get("wall_rule") == "free"
    outer_spin = bottom_spin = top_spin = 0.0
    if free_wall:
        # the free wall: the wall's value of w is the fluid's own (w_z on the cylinders, w_r on the plates)
        inner_spin = np.nan_to_num(common.wall_extrapolation(radius[:bins, :] - INNER, means["axial_spin"][:bins, :],
                                                             count[:bins, :]))
        outer_spin = np.nan_to_num(common.wall_extrapolation(
            OUTER - radius[:-bins - 1:-1, :], means["axial_spin"][:-bins - 1:-1, :], count[:-bins - 1:-1, :]))
        bottom_spin = np.nan_to_num(common.wall_extrapolation(
            height[:, :bins].T + HALF_HEIGHT, means["radial_spin"][:, :bins].T, count[:, :bins].T))
        top_spin = np.nan_to_num(common.wall_extrapolation(
            HALF_HEIGHT - height[:, :-bins - 1:-1].T, means["radial_spin"][:, :-bins - 1:-1].T,
            count[:, :-bins - 1:-1].T))
    # the inner cylinder: G = d u_theta / dr at the wall, S = r d(u_theta / r)/dr = G - Omega_i
    gradient = common.wall_derivative(radius[:bins, :] - INNER, velocity[:bins, :], OMEGA * INNER, count[:bins, :])
    traction = -((viscosity - coupling) * (gradient - OMEGA) + coupling * (gradient - inner_spin))
    inner = traction * INNER * 2.0 * math.pi * INNER * heights
    # the outer cylinder (at rest): t_r_theta = (mu + kappa) d u_theta / dr - kappa w_z; the plates: +-t_z_theta,
    # t_z_theta = (mu + kappa) d u_theta / dz + kappa w_r (the wall's w is 0 on a no-spin wall)
    outer = (-viscosity * common.wall_derivative(OUTER - radius[:-bins - 1:-1, :], velocity[:-bins - 1:-1, :], 0.0,
                                                 count[:-bins - 1:-1, :])
             - coupling * outer_spin) * OUTER * 2.0 * math.pi * OUTER * heights
    bottom = (-viscosity * common.wall_derivative(height[:, :bins].T + HALF_HEIGHT, velocity[:, :bins].T, 0.0,
                                                  count[:, :bins].T)
              - coupling * bottom_spin) * grid.radial_centres * ring
    top = (-viscosity * common.wall_derivative(HALF_HEIGHT - height[:, :-bins - 1:-1].T, velocity[:, :-bins - 1:-1].T,
                                               0.0, count[:, :-bins - 1:-1].T)
           + coupling * top_spin) * grid.radial_centres * ring
    out = {}
    if micropolar and not free_wall:
        spin = means["axial_spin"]
        rotation = p["viscosity_rotation"]
        couple_inner = -rotation * common.wall_derivative(radius[:bins, :] - INNER, spin[:bins, :], inner_spin,
                                                          count[:bins, :]) * 2.0 * math.pi * INNER * heights
        couple_outer = -rotation * common.wall_derivative(OUTER - radius[:-bins - 1:-1, :], spin[:-bins - 1:-1, :],
                                                          0.0, count[:-bins - 1:-1, :]) * 2.0 * math.pi * OUTER * heights
        couple_plates = -rotation * (
            common.wall_derivative(height[:, :bins].T + HALF_HEIGHT, spin[:, :bins].T, 0.0, count[:, :bins].T)
            + common.wall_derivative(HALF_HEIGHT - height[:, :-bins - 1:-1].T, spin[:, :-bins - 1:-1].T, 0.0,
                                     count[:, :-bins - 1:-1].T)) * ring
        out.update(couple_inner=float(couple_inner.sum()), couple_outer=float(couple_outer.sum()),
                   couple_plates=float(couple_plates.sum()))
        inner, outer = inner + couple_inner, outer + couple_outer
        bottom = bottom + 0.5 * couple_plates
        top = top + 0.5 * couple_plates
    group = np.clip(((grid.axial_centres + HALF_HEIGHT) / TORQUE_BIN).astype(np.int64), 0,
                    int(round(HEIGHT / TORQUE_BIN)) - 1)
    middle = np.abs(grid.axial_centres) < MIDDLE
    out.update(torque_inner=float(inner.sum()), torque_outer=float(outer.sum()),
               torque_plates=float(bottom.sum() + top.sum()),
               torque_inner_middle=float(inner[middle].sum()), torque_outer_middle=float(outer[middle].sum()),
               torque_inner_bins=[float(value) for value in np.bincount(group, weights=inner)])
    out["torque_sum"] = out["torque_inner"] + out["torque_outer"] + out["torque_plates"]
    return out


def mid_gap(means: dict, grid: common.MeridionalGrid, p: dict) -> np.ndarray:
    """u_r(z) of the azimuthal mean at mid-gap: the count-weighted mean over the cells within 2 dx of r = 1.5."""
    chosen = np.abs(grid.radial_centres - 0.5 * (INNER + OUTER)) < 2.0 * p["spacing"]
    weight = means["count"][chosen]
    return (means["radial_velocity"][chosen] * weight).sum(axis=0) / np.maximum(weight.sum(axis=0), 1.0)


def cells(grid: common.MeridionalGrid, stream: np.ndarray) -> dict:
    """The cells from psi(z) at mid-gap: the number of sign changes (of the values above 2 % of the largest) plus
    one, the zeros, and the wavelength of the pair of cells around z = 0 (the distance between the zeros on either
    side of the two zeros nearest the middle)."""
    edge = int(np.argmin(np.abs(grid.radial_edges - 0.5 * (INNER + OUTER))))
    profile = stream[edge]
    strong = np.abs(profile) > 0.02 * np.abs(profile).max()
    signs = np.sign(profile[strong])
    zeros = common.zero_crossings(grid.axial_centres, profile)
    wavelength = None
    if len(zeros) >= 3:
        order = np.argsort(np.abs(np.asarray(zeros)))
        centre = int(order[0])
        if 0 < centre < len(zeros) - 1:
            wavelength = float(zeros[centre + 1] - zeros[centre - 1])
    return {"cells": int((signs[:-1] * signs[1:] < 0).sum()) + 1, "zeros": zeros, "wavelength": wavelength,
            "stream_extreme": float(np.abs(profile).max())}


def specification(name: str) -> common.RunSpecification:
    p = parameters(name)
    grid = common.MeridionalGrid(INNER, OUTER, -HALF_HEIGHT, HALF_HEIGHT, p["spacing"])
    middle = np.abs(grid.axial_centres) < MIDDLE

    def sample_measures(state: dict, means: dict) -> dict:
        profile = mid_gap(means, grid, p)
        out = wall_torques(means, grid, p)
        out["mid_gap_mean"] = float(profile.mean())
        out["amplitude"] = float(np.abs(profile[middle] - profile.mean()).max())
        out["mid_gap_radial_velocity"] = [round(float(value), 7) for value in profile]
        return out

    def block_measures(means: dict, stream: np.ndarray, axis: np.ndarray) -> dict:
        profile = mid_gap(means, grid, p)
        return {"amplitude": float(np.abs(profile[middle] - profile.mean()).max()),
                "mid_gap_mean": float(profile.mean()), **cells(grid, stream)}

    return common.RunSpecification(
        tool=TOOL, name=name, case_directory=case_directory(name), parameters=p, grid=grid,
        fluid_volume=math.pi * (OUTER ** 2 - INNER ** 2) * HEIGHT, time_unit=GAP ** 2 / p["far_viscosity"],
        sample_time=0.1, window_samples=10, block_windows=2, minimum_time=10.0, maximum_time=60.0,
        criteria=(("amplitude", "relative", 0.005), ("torque_inner", "relative", 0.005)),
        sample_measures=sample_measures, block_measures=block_measures, axis_heights=None, mode_heights=(0.0,),
        largest_speed=OMEGA * INNER)


def command_run(arguments) -> int:
    if not (case_directory(arguments.name) / "case.yaml").exists():
        write_case(arguments.name)
    return common.run_case(specification(arguments.name), arguments)


def command_smoke(arguments) -> int:
    directory = common.run_directory(TOOL, arguments.label)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    with np.load(sorted((directory / "fields").glob("w*.npz"))[-1]) as archive:
        fields = {key: archive[key] for key in archive.files}
    bins = common.WALL_FIT_BINS
    count, velocity, radius, height = (fields[key] for key in ("count", "azimuthal_velocity", "radius", "height"))
    centres = 0.5 * (fields["axial_edges"][1:] + fields["axial_edges"][:-1])
    middle = np.abs(centres) < HALF_HEIGHT - p["support"]
    inner = common.wall_extrapolation(radius[:bins, :] - INNER, velocity[:bins, :], count[:bins, :])
    outer = common.wall_extrapolation(OUTER - radius[:-bins - 1:-1, :], velocity[:-bins - 1:-1, :],
                                      count[:-bins - 1:-1, :])
    plate = common.wall_extrapolation(height[:, :bins].T + HALF_HEIGHT, velocity[:, :bins].T, count[:, :bins].T)
    rows = common.read_series(directory)
    last = rows[-1]
    report = {"label": arguments.label,
              "inner_velocity_relative_error_maximum": float(np.nanmax(np.abs(inner[middle] / (OMEGA * INNER) - 1.0))),
              "outer_velocity_over_wall_speed_maximum": float(np.nanmax(np.abs(outer[middle])) / (OMEGA * INNER)),
              "plate_velocity_over_wall_speed_maximum": float(np.nanmax(np.abs(plate[bins:-bins])) / (OMEGA * INNER)),
              "alive": last["alive"], "particles": summary["particles"], "end_reason": summary["end_reason"],
              "speed_maximum_over_sound": max(row["speed_maximum"] for row in rows) / p["sound"],
              "density_error_maximum": max(row["density_error_maximum"] for row in rows),
              "gradient_fallbacks": last["gradient_fallbacks"], "correction_fallbacks": last["correction_fallbacks"],
              "overflow": last["overflow"],
              "torques_over_couette": {key: last[key] / p["couette_torque"] for key in
                                       ("torque_inner", "torque_outer", "torque_plates", "torque_sum")},
              "middle_torque_over_couette": last["torque_inner_middle"] / (p["couette_torque"] * 2.0 * MIDDLE / HEIGHT),
              "amplitude": last["amplitude"], "last_block": summary["last_block"]["measures"]
              if summary["last_block"] else None, "steps_per_second": last["steps_per_second"]}
    if p["kind"] == "micropolar":
        spin = common.wall_extrapolation(radius[:bins, :] - INNER, fields["axial_spin"][:bins, :], count[:bins, :])
        report["inner_spin_over_omega"] = [float(np.nanmin(spin[middle]) / OMEGA), float(np.nanmax(spin[middle]) / OMEGA)]
    (directory / "smoke.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


def analyse(directory: pathlib.Path) -> dict:
    """The measures of a run's last block (the mean over 2 d^2 / nu)."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    block = common.last_block(directory)
    result = {"name": summary["name"], "parameters": p, "particles": summary["particles"],
              "devices": summary["devices"], "end_reason": summary["end_reason"],
              "converged_at": summary["converged_at"], "time_units": summary["time_units"]}
    if block is None:
        return result
    grid = common.MeridionalGrid(INNER, OUTER, -HALF_HEIGHT, HALF_HEIGHT, p["spacing"])
    means = {key: block[key] for key in ("count", "radial_velocity")}
    profile = mid_gap(means, grid, p)
    rows = common.read_series(directory)
    span = summary["sample_steps"] * summary["window_samples"] * summary["block_windows"]
    block_rows = [row for row in rows if int(block["step"]) - span < row["step"] <= int(block["step"])]

    def mean(key: str) -> float:
        return float(np.mean([row[key] for row in block_rows]))

    couette = p["couette_torque"]
    laminar = laminar_torque_over_couette(p)
    asymmetry = np.array([row["asymmetry"] for row in block_rows])
    result.update(
        block_end=float(block["time"]) / summary["time_unit"], samples=int(block["samples"]),
        amplitude=float(np.abs(profile[np.abs(grid.axial_centres) < MIDDLE] - profile.mean()).max()),
        amplitude_whole_height=float(np.abs(profile - profile.mean()).max()), mid_gap_mean=float(profile.mean()),
        density_error_mean=mean("density_error_mean"),
        **cells(grid, block["stream_function"]),
        torque_inner_over_couette=mean("torque_inner") / couette,
        torque_outer_over_couette=mean("torque_outer") / couette,
        torque_plates_over_couette=mean("torque_plates") / couette,
        torque_middle_over_couette=mean("torque_inner_middle") / (couette * 2.0 * MIDDLE / HEIGHT),
        torque_outer_middle_over_couette=mean("torque_outer_middle") / (couette * 2.0 * MIDDLE / HEIGHT),
        laminar_torque_over_couette=laminar,
        torque_middle_over_laminar=mean("torque_inner_middle") / (laminar * couette * 2.0 * MIDDLE / HEIGHT),
        torque_sum_over_inner=mean("torque_sum") / mean("torque_inner"),
        torque_inner_bins_over_couette=(np.mean([row["torque_inner_bins"] for row in block_rows], axis=0)
                                        / (couette * TORQUE_BIN / HEIGHT)).tolist(),
        energy=mean("energy"),
        asymmetry_instant_mean=asymmetry.mean(axis=0).tolist(),
        asymmetry_of_mean_field=common.mode_ratios(block["modes"], block["radial_edges"]).tolist(),
        # the modes' amplitudes of the block's mean u_z at z = 0 over Omega_i R_i: [plane][m], m = 0 .. 4 (the mean
        # u_z vanishes on z = 0 between two cells, so the ratio above means nothing there)
        mode_amplitudes_of_mean_field=(common.mode_amplitudes(block["modes"], block["radial_edges"])
                                       / (OMEGA * INNER)).tolist(),
        mid_gap_radial_velocity=profile.tolist(), axial_centres=grid.axial_centres.tolist(),
        speed_maximum=max(row["speed_maximum"] for row in rows),
        density_error_maximum=max(row["density_error_maximum"] for row in rows),
        gradient_fallbacks=rows[-1]["gradient_fallbacks"], steps_per_second=summary["steps_per_second"],
        comparisons=summary["comparisons"][-2:])
    if p["kind"] == "micropolar":
        result.update(spin_energy=mean("spin_energy"))
        if "couple_inner" in block_rows[0]:
            result.update(couple_inner_over_couette=mean("couple_inner") / couette)
    return result


def command_analyse(arguments) -> int:
    directory = common.run_directory(TOOL, arguments.label)
    result = analyse(directory)
    (directory / "analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("parameters", "comparisons", "mid_gap_radial_velocity", "axial_centres")},
                     indent=1))
    return 0


def laminar_torque_over_couette(p: dict) -> float:
    """The torque of the laminar flow between infinite cylinders over T_C (the Newtonian one of viscosity
    far_viscosity): 1 for the Newtonian fluid; for the micropolar fluid the closed form of
    experiment/validation/micropolar_couette_reference.py with the walls' micro-rotation (the inner cylinder 0 or
    Omega_i, the outer 0). It depends on l / d and kappa / mu only, not on Re."""
    if p["kind"] != "micropolar" or p["viscosity_rotation"] == 0.0:
        # xi = 0: w = curl v / 2 in the steady flow, the Newtonian fluid of viscosity nu - c / 2 = far_viscosity
        return 1.0
    from experiment.validation import micropolar_couette_reference as couette_reference
    material = couette_reference.eringen_parameters_from_solver_parameters(
        1.0, p["viscosity"], p["coupling"], p["viscosity_rotation"])
    inner_spin = OMEGA if p["inner_rotation"] == "follow" else 0.0
    solution = couette_reference.solve_micropolar_couette(
        INNER, OUTER, material.shear_viscosity, material.coupling_viscosity, material.spin_viscosity,
        OMEGA * INNER, 0.0, inner_spin, 0.0)
    # the solution's torque is the moment of the outer fluid on the inner one (negative); T_C is per height HEIGHT
    return float(-couette_reference.torque_per_unit_length_from_constant(solution) * HEIGHT / p["couette_torque"])


def onset(rows: list) -> dict:
    """Re_c from the straight line of A^2 against Re through the runs just above the onset. A run is above the onset
    when the torque on the middle part of the inner cylinder (|z| < 3 d) exceeds the laminar value
    (laminar_torque_over_couette: T_C for the Newtonian fluid) by more than 1 %: Taylor vortices in the middle raise
    it, the end plates' cells alone do not. The line takes the first three such runs (the amplitude law holds near
    the onset only); the bracket is the largest Re without vortices and the smallest Re with them."""
    rows = sorted(rows, key=lambda row: row["parameters"]["reynolds"])
    reynolds = np.array([row["parameters"]["reynolds"] for row in rows], dtype=np.float64)
    square = np.array([row["amplitude"] ** 2 for row in rows])
    above = np.array([row["torque_middle_over_laminar"] > 1.01 for row in rows])
    bracket = [float(reynolds[~above].max()) if (~above).any() else None,
               float(reynolds[above].min()) if above.any() else None]
    chosen = np.nonzero(above)[0][:3]
    if chosen.size < 2:
        return {"critical_reynolds": None, "runs": int(chosen.size), "bracket": bracket}
    slope, intercept = np.polyfit(reynolds[chosen], square[chosen], 1)
    nearest = np.polyfit(reynolds[chosen[:2]], square[chosen[:2]], 1)
    return {"critical_reynolds": float(-intercept / slope), "slope": float(slope),
            "critical_reynolds_nearest_two": float(-nearest[1] / nearest[0]),
            "fitted_reynolds": reynolds[chosen].tolist(), "runs": int(chosen.size), "bracket": bracket}


def command_share_table(arguments) -> int:
    """The scan of kappa at one rotation rate -> claude/app_cases/taylor_couette_share.json: the upper baseline
    (re<Re'>_n<d / dx>) and the finished share runs. Per run the series, s, Re', Re, nu, c, xi, Theta, the cells, the
    amplitude, and the middle section's torque over (a) the upper baseline's laminar Couette torque, T_C of the
    viscosity nu, and (b) the torque this fluid has without vortices (laminar_torque_over_couette x T_C of its own
    nu - c / 2)."""
    rows = {}
    for directory in sorted((common.LOGS / TOOL).glob("*")):
        match = SHARE_NAME_PATTERN.match(directory.name)
        upper = NAME_PATTERN.match(directory.name)
        if not (directory / "summary.json").exists() or (match is None and upper is None):
            continue
        row = analyse(directory)
        # the smoke runs (d / dx = 10) are left out, as in the main table
        if "amplitude" not in row or row["parameters"]["resolution"] <= 10:
            continue
        p = row["parameters"]
        if match is None:
            # an upper baseline: a Newtonian run whose Re is the Re' of a share run of the same resolution
            if p["kind"] != "newtonian" or p["gap_over_length"] is not None:
                continue
            row.update(series="upper", share=0.0, reynolds_prime=float(p["reynolds"]),
                       upper_viscosity=p["far_viscosity"])
        else:
            row.update(series=p["series"], share=p["share"], reynolds_prime=p["reynolds_prime"],
                       upper_viscosity=p["upper_viscosity"])
        row.update(reynolds=p["reynolds"], viscosity=p["viscosity"], coupling=p["coupling"],
                   viscosity_rotation=p.get("viscosity_rotation", 0.0), micro_inertia=p.get("micro_inertia"),
                   wall_rule=p.get("wall_rule", "body" if p["kind"] == "micropolar" else None),
                   torque_middle_over_upper_couette=row["torque_middle_over_couette"] * p["far_viscosity"]
                   / row["upper_viscosity"],
                   torque_inner_over_upper_couette=row["torque_inner_over_couette"] * p["far_viscosity"]
                   / row["upper_viscosity"])
        rows[directory.name] = row
    primes = {(row["reynolds_prime"], row["parameters"]["resolution"]) for row in rows.values()
              if row["series"] != "upper"}
    rows = {name: row for name, row in rows.items()
            if (row["reynolds_prime"], row["parameters"]["resolution"]) in primes}
    common.TABLES.mkdir(parents=True, exist_ok=True)
    path = common.TABLES / "taylor_couette_share.json"
    path.write_text(json.dumps({"critical_reynolds_linear_theory": CRITICAL_REYNOLDS,
                                "relaxation_time_series_a": SHARE_RELAXATION_TIME,
                                "micro_inertia_series_b": SHARE_MICRO_INERTIA, "runs": rows}, indent=1),
                    encoding="utf-8", newline="\n")
    order = {"upper": 0, "low": 1, "a": 2, "b": 3}
    for label, row in sorted(rows.items(), key=lambda item: (item[1]["reynolds_prime"], item[1]["share"],
                                                             order[item[1]["series"]])):
        print(f"{label:>22}: series {row['series']:>5}, s {row['share']:.2f}, Re' {row['reynolds_prime']:g}, Re "
              f"{row['reynolds']:.3f}, t = {row['time_units']:5.1f} ({row['end_reason']}); A {row['amplitude']:.5f}, "
              f"cells {row['cells']:2d}; middle torque over the upper T_C "
              f"{row['torque_middle_over_upper_couette']:.4f}, over the fluid's own laminar torque "
              f"{row['torque_middle_over_laminar']:.4f}; whole height {row['torque_inner_over_upper_couette']:.4f}; "
              f"sum of the walls' torques / inner {row['torque_sum_over_inner']:+.4f}")
    print(f"[{TOOL}] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def command_table(arguments) -> int:
    rows = {}
    for directory in sorted((common.LOGS / TOOL).glob("*")):
        # only the runs under their own names (no smoke run at d / dx = 10, no probe, drift or timing run)
        if not (directory / "summary.json").exists() or NAME_PATTERN.match(directory.name) is None \
                or directory.name.endswith("_n10"):
            continue
        row = analyse(directory)
        if "amplitude" in row:
            rows[directory.name] = row
    groups = {}
    for row in rows.values():
        p = row["parameters"]
        key = f"n{p['resolution']}" + ("" if p["gap_over_length"] is None else f"_m{p['gap_over_length']}") \
            + ("_follow" if p["inner_rotation"] == "follow" else "")
        groups.setdefault(key, []).append(row)
    onsets = {key: onset(group) for key, group in groups.items()}
    common.TABLES.mkdir(parents=True, exist_ok=True)
    path = common.TABLES / "taylor_couette.json"
    path.write_text(json.dumps({"critical_reynolds_linear_theory": CRITICAL_REYNOLDS,
                                "critical_wavelength_linear_theory": CRITICAL_WAVELENGTH, "onsets": onsets,
                                "runs": rows}, indent=1), encoding="utf-8", newline="\n")
    for label, row in sorted(rows.items(), key=lambda item: (item[1]["parameters"]["resolution"],
                                                             item[1]["parameters"]["gap_over_length"] or 0,
                                                             item[1]["parameters"]["reynolds"])):
        wavelength = "-" if row["wavelength"] is None else f"{row['wavelength']:.3f}"
        print(f"{label:>24}: Re {row['parameters']['reynolds']:4g}, t = {row['time_units']:5.1f} "
              f"({row['end_reason']}); A {row['amplitude']:.5f}, cells {row['cells']:2d}, wavelength {wavelength} d; "
              f"T / T_C {row['torque_inner_over_couette']:.4f} (middle {row['torque_middle_over_couette']:.4f}, "
              f"{row['torque_middle_over_laminar']:.4f} of the laminar value; outer "
              f"{row['torque_outer_over_couette']:+.4f}, plates {row['torque_plates_over_couette']:+.4f}); "
              f"m = 1 .. 4 of the mean u_z at z = 0 "
              + ", ".join(f"{value:.1e}" for value in row["mode_amplitudes_of_mean_field"][0][1:]) + " U")
    for key, value in onsets.items():
        print(f"onset {key}: {value}")
    print(f"[{TOOL}] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cases = commands.add_parser("cases")
    cases.add_argument("names", nargs="*")
    run = commands.add_parser("run")
    run.add_argument("--name", required=True)
    common.add_run_options(run)
    for name in ("smoke", "analyse"):
        sub = commands.add_parser(name)
        sub.add_argument("--label", required=True)
    commands.add_parser("table")
    commands.add_parser("share-table")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "smoke": command_smoke, "analyse": command_analyse,
            "table": command_table, "share-table": command_share_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
