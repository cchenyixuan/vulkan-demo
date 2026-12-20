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
from typing import Optional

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


def write_case(name: str, p: dict = None, directory: pathlib.Path = None, note: str = "") -> dict:
    """The case of a run (parameters(name)), or, given p and directory, of the decay command (p["inner_angular_velocity"]
    = 0: every wall at rest; note: a line added to the title and the description)."""
    p = parameters(name) if p is None else p
    directory = case_directory(name) if directory is None else directory
    inner_angular_velocity = p.get("inner_angular_velocity", OMEGA)
    reach = 2.0 * p["support"]
    micropolar = p["kind"] == "micropolar"
    title = (f"Taylor-Couette flow with end plates {name}, Re = {p['reynolds']}, d / dx = {p['resolution']}"
             + (f", micropolar d / l = {p['gap_over_length']} (the inner cylinder {p['inner_rotation']})"
                if micropolar and "series" not in p else "")
             + (f", the scan of kappa: Re' = {p['reynolds_prime']}, s = {p['share']}, series {p['series']}"
                + (" (the free wall of the micro-rotation)" if p.get("wall_rule") == "free" else "")
                if "series" in p else "") + note)
    description = (
        f"# The inner cylinder R_i = {INNER} turns about z at Omega_i = {OMEGA} (body 1), the outer cylinder R_o = "
        f"{OUTER}\n# (body 0) and the end plates z = +-{HALF_HEIGHT} (body 2) are at rest. Re = Omega_i R_i d / nu = "
        f"{p['reynolds']} (nu = {p['far_viscosity']!r}"
        + (f";\n# micropolar: nu = {p['viscosity']!r}, nu_t = {p['viscosity_transfer']!r}, xi = "
           f"{p['viscosity_rotation']!r}, Theta = {p['micro_inertia']!r}" if micropolar else "") + ")."
        + (f"\n# {note.strip(' ,')}: the inner cylinder at rest (angular velocity {inner_angular_velocity!r})."
           if note else ""))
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
        f"{{name: inner cylinder, velocity: [0.0, 0.0, 0.0], "
        f"angular_velocity: [0.0, 0.0, {inner_angular_velocity!r}], centre: [0.0, 0.0, 0.0]{spin}}}",
        "{name: end plates, velocity: [0.0, 0.0, 0.0]}",
    ]
    files = common.case_files(TOOL, title, description, p, primitives, bodies,
                              [-OUTER - reach, -OUTER - reach, -HALF_HEIGHT - reach],
                              [OUTER + reach, OUTER + reach, HALF_HEIGHT + reach])
    common.write_case(directory, files)
    print(f"[{TOOL}] {directory.relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt {p['timestep']:g}, "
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
    omega = p.get("inner_angular_velocity", OMEGA)       # 0 in the decay command (every wall at rest)
    inner_spin = omega if p["inner_rotation"] == "follow" else 0.0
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
    gradient = common.wall_derivative(radius[:bins, :] - INNER, velocity[:bins, :], omega * INNER, count[:bins, :])
    traction = -((viscosity - coupling) * (gradient - omega) + coupling * (gradient - inner_spin))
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


# ------------------------------------------------------------------------------------------------ decay
DECAY_TOOL = "taylor_couette_decay"
DECAY_NAME_PATTERN = re.compile(r"(re\d+_n\d+(?:_m\d+)?)_(a|b1|b2)(?:_f(\d+))?(?:_j(\d+(?:p\d+)?))?(?:_dt(\d+))?$")
DECAY_SAMPLE_TIME = 0.002                   # d^2 / nu: the defrag cadence and the sample interval of a decay run
DECAY_FIELD_TIMES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0)
DECAY_LEVELS = {"one_over_e": math.exp(-1.0), "e_minus_three": math.exp(-3.0), "one_percent": 0.01}
# the brief's linear theory (infinite cylinders, from the onset mode, the azimuthal flow taken off as in method b):
# the times (d^2 / nu) at which A / A_0 falls to 1 / e, e^-3 and 1 %; a Newtonian viscosity x f divides them by f
DECAY_LINEAR_THEORY = {"newtonian": (0.0263, 0.0783, 0.120),
                       "m4_j0p1": (0.0191, 0.0567, 0.0869), "m4_j1": (0.0205, 0.0647, 0.101),
                       "m4_j10": (0.0221, 0.191, 0.444),
                       "m2_j0p1": (0.0175, 0.0520, 0.0796), "m2_j1": (0.0180, 0.0573, 0.0936),
                       "m2_j10": (0.0183, 0.0842, 0.439)}


def decay_parameters(label: str) -> dict:
    """The parameters of a decay run <source>_<method>[_f<1000 f>][_j<j / l^2>][_dt<1000 g>], e.g. re075_n20_b2,
    re075_n20_b2_f1116, re101_n20_m4_b2_j0p1, re112_n20_m2_a: the source run's parameters with every wall at rest,
    a sample (and a defrag) every DECAY_SAMPLE_TIME, the Newtonian viscosity x f (fluid and wall) or j = factor x l^2.
    c0, dt, the volume constraint's relaxation time and the time unit d^2 / nu (nu of the source) are the source's;
    _dt<1000 g> multiplies dt (and the cfl number) by g (2026-12-20: re101_n20_m4_b2_j0p1_dt950, whose near-wall
    step number N_ang at the source's dt is above the loader's limit). source_timestep: the source's dt (the half kick
    of decay_start)."""
    match = DECAY_NAME_PATTERN.match(label)
    if match is None:
        raise ValueError(f"decay run {label!r}: <source>_<a|b1|b2>[_f<1000 f>][_j<j / l^2>][_dt<1000 g>]")
    source, method = match.group(1), match.group(2)
    factor = None if match.group(3) is None else int(match.group(3)) / 1000.0
    inertia_factor = None if match.group(4) is None else float(match.group(4).replace("p", "."))
    timestep_factor = 1.0 if match.group(5) is None else int(match.group(5)) / 1000.0
    p = dict(parameters(source))
    p["source_timestep"] = p["timestep"]
    if match.group(5) is not None:
        p.update(timestep=p["timestep"] * timestep_factor, cfl=p["cfl"] * timestep_factor,
                 timestep_factor=timestep_factor)
    if factor is not None and p["kind"] != "newtonian":
        raise ValueError(f"{label}: the viscosity factor is for a Newtonian source")
    if inertia_factor is not None and p["kind"] != "micropolar":
        raise ValueError(f"{label}: the micro-inertia factor is for a micropolar source")
    unit = GAP ** 2 / p["far_viscosity"]
    p.update(name=label, source=source, method=method, viscosity_factor=1.0 if factor is None else factor,
             micro_inertia_factor=inertia_factor, inner_angular_velocity=0.0, time_unit=unit,
             cadence=max(1, int(round(DECAY_SAMPLE_TIME * unit / p["timestep"]))), cadences_per_sample=1,
             source_viscosity=p["viscosity"], source_micro_inertia=p.get("micro_inertia"))
    if factor is not None:
        p["viscosity"] *= factor
        p["wall_viscosity"] *= factor
    if inertia_factor is not None:
        p["micro_inertia"] = inertia_factor * p["length"] ** 2
    return p


def decay_case_directory(label: str) -> pathlib.Path:
    return common.CASES / f"taylor_couette_decay_{label}"


def write_decay_case(label: str) -> dict:
    p = decay_parameters(label)
    write_case(p["source"], p=p, directory=decay_case_directory(label),
               note=f", decay run {label} (method {p['method']}, viscosity x {p['viscosity_factor']!r}"
                    + (f", j = {p['micro_inertia_factor']!r} l^2" if p["micro_inertia_factor"] is not None else "")
                    + (f", dt x {p['timestep_factor']!r}" if "timestep_factor" in p else "") + ")")
    return p


def decay_start(p: dict) -> dict:
    """The start of a decay run from the source's last checkpoint (its final step): x_n, v_n = v_(n-1/2) + dt / 2 a_n,
    w_n = w_(n-1/2) + dt / 2 alpha_n, rho_n. Method b: every fluid particle keeps u_r and u_z (u_theta = 0) and w_theta
    (w_r = w_z = 0); b2 also sets every density to the mean density. Method a: nothing changes."""
    from experiment.wall_crossing import micropolar_chapter as chapter
    path = common.LOGS / TOOL / p["source"] / "checkpoint.npz"
    saved = chapter.read_checkpoint(path)
    restart = saved["restart"]
    state = restart["state"]
    half = 0.5 * p.get("source_timestep", p["timestep"])        # the checkpoint's leapfrog state is at the source's dt
    positions = state["position_voxel_id"][:, :3].astype(np.float64)
    velocities = state["velocity_mass"][:, :3].astype(np.float64) + half * state["acceleration"][:, :3].astype(np.float64)
    densities = state["density_pressure"][:, 0].astype(np.float64) + float(restart["stored_offset"])
    spin = None
    if p["kind"] == "micropolar":
        spin = (state["angular_velocity"][:, :3].astype(np.float64)
                + half * state["angular_acceleration"][:, :3].astype(np.float64))
    radius, radial, azimuthal, axial = common.cylindrical_components(positions, velocities)
    volume = math.pi * (OUTER ** 2 - INNER ** 2) * HEIGHT / positions.shape[0]
    report = {"source_checkpoint": str(path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
              "source_step": int(restart["step"]), "particles": int(positions.shape[0]),
              "source_density_mean": float(densities.mean()), "source_density_standard_deviation": float(densities.std()),
              "source_energy_meridional": float(0.5 * volume * (radial ** 2 + axial ** 2).sum()),
              "source_energy_azimuthal": float(0.5 * volume * (azimuthal ** 2).sum())}
    if spin is not None:
        report["source_spin_energy"] = float(0.5 * volume * p["source_micro_inertia"] * (spin ** 2).sum())
    if p["method"] in ("b1", "b2"):
        cosine, sine = positions[:, 0] / radius, positions[:, 1] / radius
        velocities = np.column_stack([radial * cosine, radial * sine, axial])
        if spin is not None:
            spin_azimuthal = common.cylindrical_components(positions, spin)[2]
            spin = np.column_stack([-spin_azimuthal * sine, spin_azimuthal * cosine, np.zeros_like(spin_azimuthal)])
        if p["method"] == "b2":
            densities = np.full_like(densities, densities.mean())
    return {"positions": positions, "velocities": velocities, "densities": densities, "spin": spin,
            "material": state["material"].astype(np.uint32), "report": report}


def fitted_wave(heights: np.ndarray, values: np.ndarray, wavenumber: float) -> tuple:
    """(a, b, residual) of the least squares values = a cos kz + b sin kz."""
    design = np.column_stack([np.cos(wavenumber * heights), np.sin(wavenumber * heights)])
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1]), values - design @ coefficients


def wavenumber_of(heights: np.ndarray, values: np.ndarray) -> float:
    """k of the least squares a cos kz + b sin kz with the smallest residual: wavelengths 1.4 .. 2.6 d by 1e-3 d, then
    by 1e-6 d around the best."""
    def residual(wavelength: float) -> float:
        return float((fitted_wave(heights, values, 2.0 * math.pi / wavelength)[2] ** 2).sum())
    coarse = np.arange(1.4, 2.6 + 1e-12, 1e-3)
    best = float(coarse[int(np.argmin([residual(value) for value in coarse]))])
    fine = np.arange(best - 1e-3, best + 1e-3 + 1e-12, 1e-6)
    return 2.0 * math.pi / float(fine[int(np.argmin([residual(value) for value in fine]))])


def decay_measures(state: dict, grid: common.MeridionalGrid, p: dict, wavenumber: Optional[float]) -> tuple:
    """(the sample's row, the cells' means) of a decay run (the brief's measures, per unit density): within the middle
    |z| < MIDDLE the amplitude A = max |u_r(z) - its middle mean| at mid-gap (mid_gap), A_fit = sqrt(a^2 + b^2) of
    a cos kz + b sin kz fitted to the same curve, the middle mean of u_r(z), the kinetic energies of the particles
    (meridional 1/2 (u_r^2 + u_z^2), azimuthal 1/2 u_theta^2, micropolar 1/2 j |w|^2 and 1/2 j w_theta^2; the volume of a
    particle times these) and of the cells' means; the walls' torques (wall_torques, every wall at rest)."""
    sums = grid.sums(state)
    means = grid.means(sums)
    profile = mid_gap(means, grid, p)
    middle = np.abs(grid.axial_centres) < MIDDLE
    heights = grid.axial_centres[middle]
    centred = profile[middle] - profile[middle].mean()
    row = {"amplitude": float(np.abs(centred).max()), "mid_gap_mean_middle": float(profile[middle].mean()),
           "mid_gap_mean": float(profile.mean())}
    if wavenumber is not None:
        cosine, sine, _ = fitted_wave(heights, centred, wavenumber)
        row.update(amplitude_fit=math.hypot(cosine, sine), fit_cosine=cosine, fit_sine=sine)
    positions = state["positions"]
    inside = np.abs(positions[:, 2]) < MIDDLE
    _, radial, azimuthal, axial = common.cylindrical_components(positions, state["velocities"])
    volume = math.pi * (OUTER ** 2 - INNER ** 2) * HEIGHT / max(state["alive"], 1)
    row.update(energy_meridional=float(0.5 * volume * (radial[inside] ** 2 + axial[inside] ** 2).sum()),
               energy_azimuthal=float(0.5 * volume * (azimuthal[inside] ** 2).sum()))
    cells_inside = means["count"][:, middle]
    row.update(energy_meridional_mean_field=float(0.5 * volume * (cells_inside * (
                   means["radial_velocity"][:, middle] ** 2 + means["axial_velocity"][:, middle] ** 2)).sum()),
               energy_azimuthal_mean_field=float(0.5 * volume * (cells_inside
                                                                * means["azimuthal_velocity"][:, middle] ** 2).sum()))
    if "spin" in state:
        spin = state["spin"]
        spin_azimuthal = common.cylindrical_components(positions, spin)[2]
        row.update(energy_spin=float(0.5 * volume * p["micro_inertia"] * (spin[inside] ** 2).sum()),
                   energy_spin_azimuthal=float(0.5 * volume * p["micro_inertia"] * (spin_azimuthal[inside] ** 2).sum()))
    torques = wall_torques(means, grid, p)
    row.update({key: torques[key] for key in ("torque_inner", "torque_outer", "torque_plates", "torque_inner_middle",
                                              "torque_outer_middle")})
    row["mid_gap_radial_velocity"] = profile
    return row, means


def command_decay(arguments) -> int:
    """One decay run -> logs/app_cases/taylor_couette_decay/<label>/: series.jsonl (every sample), series.npz,
    fields.npz (the cells' means of single samples at DECAY_FIELD_TIMES), summary.json. The run starts by the
    solver's bootstrap from decay_start's state (correction, density and force of that state, then the half kick
    back), so a_0 and v_(-1/2) belong to the changed state with every wall at rest. No convergence rule: it ends at
    --time (d^2 / nu), at the first sample after the file <run>/stop exists, or when a check fails."""
    import os
    os.environ["V7_DELTA_DENSITY"] = "1"
    import time as clock
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    label = arguments.label
    p = write_decay_case(label)
    micropolar = p["kind"] == "micropolar"
    out = common.LOGS / DECAY_TOOL / label
    out.mkdir(parents=True, exist_ok=True)
    for name in ("series.jsonl", "series.npz", "fields.npz", "summary.json", "volume_constraint.jsonl", "stop"):
        (out / name).unlink(missing_ok=True)
    os.environ["SPH_VOLUME_CONSTRAINT_LOG"] = str(out / "volume_constraint.jsonl")
    tag = f"[{DECAY_TOOL}] {label}"
    summary = {"name": label, "tool": DECAY_TOOL, "parameters": p, "time_asked": arguments.time,
               "devices": [int(arguments.device)]}
    try:
        case = load_case_v7(decay_case_directory(label) / "case.yaml")
    except ValueError as error:
        summary.update(end_reason=f"refused by the case loader: {error}")
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        print(f"{tag}: {summary['end_reason']}", flush=True)
        return 4
    start = decay_start(p)
    particles = int(start["positions"].shape[0])
    if case.initial.positions.shape[0] != particles:
        raise RuntimeError(f"{label}: the case fills {case.initial.positions.shape[0]} particles, the state has "
                           f"{particles}")
    case.initial.positions = start["positions"].astype(np.float32)
    case.initial.velocities = start["velocities"].astype(np.float32)
    case.initial.material_group = start["material"]
    if micropolar:
        case.initial.angular_velocities = start["spin"].astype(np.float32)
    case.initial.densities = start["densities"]                  # float64: the simulator subtracts its offset first
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    if abs(timestep - p["timestep"]) > 1e-12 * p["timestep"] or cadence != p["cadence"]:
        raise RuntimeError(f"{label}: dt {timestep} / cadence {cadence} differ from {p['timestep']} / {p['cadence']}")
    unit = p["time_unit"]
    total_steps = max(1, int(round(arguments.time * unit / timestep / cadence))) * cadence
    field_steps = sorted({int(round(moment * unit / timestep / cadence)) * cadence for moment in DECAY_FIELD_TIMES
                          if moment <= arguments.time + 1e-9})
    grid = common.MeridionalGrid(INNER, OUTER, -HALF_HEIGHT, HALF_HEIGHT, p["spacing"])
    viscous_number = 11.5 * p["wall_viscosity"] * timestep / p["spacing"] ** 2
    summary.update(start=start["report"], particles=particles, timestep=timestep, cadence=cadence,
                   total_steps=total_steps, viscous_number=viscous_number,
                   sample_time=cadence * timestep / unit)
    print(f"{tag}: {particles} particles, dt {timestep:g}, a sample every {cadence} steps "
          f"({cadence * timestep / unit:.6f} d^2 / nu), {total_steps} steps to t = {total_steps * timestep / unit:.4f}; "
          f"N_v {viscous_number:.4f}; start {json.dumps(start['report'])}", flush=True)
    rows, profiles, fields = [], [], {}
    context = {"wavenumber": None, "end_reason": None, "began": None}

    def take(step: int, simulators: list) -> None:
        state = common.read_state(simulators, micropolar)
        row, means = decay_measures(state, grid, p, context["wavenumber"])
        if context["wavenumber"] is None:                    # t = 0: k of the start, then A_fit of the start
            middle = np.abs(grid.axial_centres) < MIDDLE
            profile = row["mid_gap_radial_velocity"]
            context["wavenumber"] = wavenumber_of(grid.axial_centres[middle], profile[middle] - profile[middle].mean())
            row, means = decay_measures(state, grid, p, context["wavenumber"])
        speed = np.sqrt((state["velocities"] ** 2).sum(axis=1))
        elapsed = clock.perf_counter() - context["began"]
        row = {"step": step, "time": step * timestep / unit, "alive": state["alive"],
               "density_error_maximum": float(np.abs(state["densities"] / common.DENSITY - 1.0).max()),
               "density_error_mean": float(state["densities"].mean() / common.DENSITY - 1.0),
               "speed_maximum": float(speed.max()), "elapsed_seconds": elapsed, **row}
        profiles.append(row.pop("mid_gap_radial_velocity"))
        rows.append(row)
        with open(out / "series.jsonl", "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        if step in field_steps:
            fields[step] = {"radial_velocity": means["radial_velocity"], "azimuthal_velocity": means["azimuthal_velocity"],
                            "axial_velocity": means["axial_velocity"], "stream_function": grid.stream_function(means),
                            "count": means["count"], **({"azimuthal_spin": means["azimuthal_spin"]} if micropolar else {})}
        if step % (25 * cadence) == 0 or step == total_steps:
            print(f"{tag} t = {row['time']:.4f}: A {row['amplitude']:.4e}, A_fit {row.get('amplitude_fit', 0.0):.4e}, "
                  f"mean u_r {row['mid_gap_mean_middle']:+.2e}, E_m {row['energy_meridional']:.4e}, E_theta "
                  f"{row['energy_azimuthal']:.4e}, drho {row['density_error_maximum']:.2e}, T_i {row['torque_inner']:+.4e}"
                  f"; {elapsed:.0f} s", flush=True)
        failed = (state["alive"] != particles or not np.isfinite(speed).all()
                  or abs(row["density_error_mean"]) > common.MEAN_DENSITY_LIMIT)
        if failed:
            context["end_reason"] = (f"failed at step {step}: {state['alive']} alive of {particles}, finite "
                                     f"{bool(np.isfinite(speed).all())}, mean density error "
                                     f"{row['density_error_mean']:+.4f}")
            raise common.EndOfRun(context["end_reason"])
        if (out / "stop").exists() and step < total_steps:
            context["end_reason"] = "stopped by the stop file"
            raise common.EndOfRun(context["end_reason"])

    def on_ready(simulators: list, slab_cases: list) -> None:
        context["began"] = clock.perf_counter()
        take(0, simulators)

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        take(step, simulators)

    began = clock.perf_counter()
    outcome = {}
    try:
        outcome = run_chain(case, [int(arguments.device)], total_steps, cadence, on_sample,
                            expected_uuids=None if arguments.any_device else [common.UUIDS[int(arguments.device)]],
                            application_name=DECAY_TOOL, on_ready=on_ready)
        context["end_reason"] = context["end_reason"] or "reached the given time"
    except common.EndOfRun as end:
        print(f"{tag}: {end}", flush=True)
    elapsed = clock.perf_counter() - began
    if rows:
        keys = [key for key in rows[0] if isinstance(rows[0][key], (int, float))]
        np.savez(out / "series.npz", axial_centres=grid.axial_centres, wavenumber=np.float64(context["wavenumber"]),
                 mid_gap_radial_velocity=np.asarray(profiles, dtype=np.float32),
                 **{key: np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64) for key in keys})
    if fields:
        steps = sorted(fields)
        np.savez(out / "fields.npz", time=np.asarray([step * timestep / unit for step in steps]),
                 step=np.asarray(steps, dtype=np.int64), radial_edges=grid.radial_edges, axial_edges=grid.axial_edges,
                 **{key: np.asarray([fields[step][key] for step in steps], dtype=np.float32) for key in fields[steps[0]]})
    summary.update(end_reason=context["end_reason"], wavenumber=context["wavenumber"],
                   wavelength=None if context["wavenumber"] is None else 2.0 * math.pi / context["wavenumber"],
                   samples=len(rows), steps=rows[-1]["step"] if rows else 0,
                   time=rows[-1]["time"] if rows else 0.0, elapsed_seconds=elapsed,
                   steps_per_second=outcome.get("steps_per_second"), uuids=outcome.get("device_uuids"),
                   field_times=[step * timestep / unit for step in sorted(fields)])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"{tag}: ended ({context['end_reason']}) at t = {summary['time']:.4f}, {summary['steps']} steps in "
          f"{elapsed:.0f} s", flush=True)
    return 3 if str(context["end_reason"]).startswith("failed") else 0


def level_time(times: np.ndarray, ratio: np.ndarray, level: float) -> Optional[float]:
    """The first time ratio falls to level, by linear interpolation of ln ratio between the two samples around it."""
    below = np.nonzero(ratio <= level)[0]
    if below.size == 0 or below[0] == 0:
        return None
    after = int(below[0])
    before = after - 1
    low, high = math.log(max(ratio[after], 1e-300)), math.log(max(ratio[before], 1e-300))
    fraction = (high - math.log(level)) / (high - low) if high != low else 0.0
    return float(times[before] + fraction * (times[after] - times[before]))


def decay_curve(times: np.ndarray, values: np.ndarray) -> dict:
    """The measures of one amplitude curve (A or A_fit) of a decay run: A_0, the times of DECAY_LEVELS, the slopes of
    ln A against t over the samples between the first passages of e^-1 and e^-3 and of e^-3 and 1 %, the rms departure
    of ln A from its straight line between the first passages of 0.5 and 1 % (a single exponential: 0), and the level
    A stops at (the median and the smallest value over the last 0.05 d^2 / nu)."""
    ratio = values / values[0]
    out = {"initial": float(values[0]),
           "times": {name: level_time(times, ratio, level) for name, level in DECAY_LEVELS.items()},
           "half_time": level_time(times, ratio, 0.5)}

    def line(first: Optional[float], last: Optional[float]) -> Optional[dict]:
        if first is None or last is None:
            return None
        chosen = (times >= first - 1e-12) & (times <= last + 1e-12)
        if chosen.sum() < 3:
            return None
        slope, intercept = np.polyfit(times[chosen], np.log(values[chosen]), 1)
        residual = np.log(values[chosen]) - (slope * times[chosen] + intercept)
        return {"slope": float(slope), "samples": int(chosen.sum()), "from": first, "to": last,
                "rms_residual": float(np.sqrt((residual ** 2).mean()))}
    out["window_early"] = line(out["times"]["one_over_e"], out["times"]["e_minus_three"])
    out["window_late"] = line(out["times"]["e_minus_three"], out["times"]["one_percent"])
    whole = line(out["half_time"], out["times"]["one_percent"])
    out["single_exponential_rms_residual"] = None if whole is None else whole["rms_residual"]
    out["single_exponential_slope"] = None if whole is None else whole["slope"]
    last = times > times[-1] - 0.05
    out["last_median"] = float(np.median(values[last]))
    out["smallest"] = float(values.min())
    out["smallest_at"] = float(times[int(np.argmin(values))])
    return out


def decay_linear_theory(p: dict) -> Optional[dict]:
    """The brief's linear theory times of the run (method b only), divided by f for a Newtonian viscosity x f."""
    if p["method"] == "a":
        return None
    if p["kind"] == "newtonian":
        values = [value / p["viscosity_factor"] for value in DECAY_LINEAR_THEORY["newtonian"]]
    else:
        factor = p["micro_inertia_factor"] if p["micro_inertia_factor"] is not None else 1.0
        key = f"m{p['gap_over_length']}_j{factor:g}".replace(".", "p")
        if key not in DECAY_LINEAR_THEORY:
            return None
        values = list(DECAY_LINEAR_THEORY[key])
    return dict(zip(DECAY_LEVELS, values))


def decay_analysis(directory: pathlib.Path) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    row = {"name": summary["name"], "source": p["source"], "method": p["method"], "kind": p["kind"],
           "viscosity_factor": p["viscosity_factor"], "micro_inertia_factor": p["micro_inertia_factor"],
           "micro_inertia": p.get("micro_inertia"), "length": p.get("length"), "gap_over_length": p["gap_over_length"],
           "reynolds": p["reynolds"], "time_unit": p["time_unit"], "timestep": p["timestep"],
           "time_asked": summary.get("time_asked"), "end_reason": summary["end_reason"],
           "linear_theory_times": decay_linear_theory(p)}
    if not (directory / "series.npz").exists():
        return row
    with np.load(directory / "series.npz") as archive:
        series = {key: archive[key] for key in archive.files}
    times = series["time"]
    profile = series["mid_gap_radial_velocity"][0].astype(np.float64)
    middle = np.abs(series["axial_centres"]) < MIDDLE
    row.update(time=float(times[-1]), samples=int(times.size), sample_time=summary["sample_time"],
               steps_per_second=summary["steps_per_second"], elapsed_seconds=summary["elapsed_seconds"],
               start=summary["start"], wavenumber=summary["wavenumber"], wavelength=summary["wavelength"],
               # A(0) as taylor_couette.json takes it (the mean over the whole height taken off), of the t = 0 sample
               amplitude_initial_table_definition=float(np.abs(profile[middle] - profile.mean()).max()),
               amplitude=decay_curve(times, series["amplitude"]),
               amplitude_fit=decay_curve(times, series["amplitude_fit"]))
    for key in ("mid_gap_mean_middle", "mid_gap_mean"):
        values = series[key]
        row[key] = {"initial": float(values[0]), "standard_deviation": float(values.std()),
                    "largest_departure": float(np.abs(values - values[0]).max()),
                    "standard_deviation_first_0p05": float(values[times <= 0.05 + 1e-9].std())}
    meridional = series["energy_meridional"]
    row["energy"] = {"meridional_initial": float(meridional[0]), "azimuthal_initial": float(series["energy_azimuthal"][0]),
                     "azimuthal_over_meridional_largest": float((series["energy_azimuthal"] / meridional).max()),
                     "azimuthal_largest": float(series["energy_azimuthal"].max()),
                     "azimuthal_largest_at": float(times[int(np.argmax(series["energy_azimuthal"]))])}
    if "energy_spin" in series:
        row["energy"]["spin_initial"] = float(series["energy_spin"][0])
        row["energy"]["spin_over_meridional"] = {f"{moment:g}": float(
            series["energy_spin"][int(np.argmin(np.abs(times - moment)))]
            / meridional[int(np.argmin(np.abs(times - moment)))]) for moment in DECAY_FIELD_TIMES
            if moment <= times[-1] + 1e-9}
    row["torque_initial"] = {key: float(series[key][0]) for key in ("torque_inner", "torque_outer", "torque_plates")}
    row["density_error_maximum_largest"] = float(series["density_error_maximum"].max())
    return row


def command_decay_table(arguments) -> int:
    """claude/app_cases/taylor_decay.json and the copies claude/thesis_data/ch7_taylor_couette/data/decay/
    <run>_series.npz, <run>_fields.npz (compressed) of every decay run; the slopes over the Newtonian control's of the
    same method and window (re075_n20_<method>)."""
    rows = {}
    for directory in sorted((common.LOGS / DECAY_TOOL).glob("*")):
        if (directory / "summary.json").exists() and DECAY_NAME_PATTERN.match(directory.name):
            rows[directory.name] = decay_analysis(directory)
    for row in rows.values():
        control = rows.get(f"re075_n20_{row['method']}")
        row["control"] = None if control is None else control["name"]
        for curve in ("amplitude", "amplitude_fit"):
            if curve not in row or control is None or curve not in control:
                continue
            for window in ("window_early", "window_late"):
                mine, theirs = row[curve][window], control[curve][window]
                if mine is not None and theirs is not None:
                    mine["slope_over_control"] = mine["slope"] / theirs["slope"]
    data = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch7_taylor_couette" / "data" / "decay"
    data.mkdir(parents=True, exist_ok=True)
    for name in rows:
        for part in ("series", "fields"):
            source = common.LOGS / DECAY_TOOL / name / f"{part}.npz"
            if source.exists():
                target = data / f"{name}_{part}.npz"
                with np.load(source) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                if target.exists():          # a copy with the same arrays stays as it is (the zip holds a date)
                    with np.load(target) as archive:
                        if (set(archive.files) == set(arrays)
                                and all(np.array_equal(archive[key], arrays[key]) for key in arrays)):
                            continue
                np.savez_compressed(target, **arrays)
    common.TABLES.mkdir(parents=True, exist_ok=True)
    path = common.TABLES / "taylor_decay.json"
    path.write_text(json.dumps({"levels": DECAY_LEVELS, "linear_theory_given": DECAY_LINEAR_THEORY,
                                "middle": MIDDLE, "runs": rows}, indent=1), encoding="utf-8", newline="\n")
    for name, row in rows.items():
        if "amplitude" not in row:
            print(f"{name:>26}: {row['end_reason']}")
            continue
        curve = row["amplitude"]
        times = ", ".join("-" if value is None else f"{value:.4f}" for value in curve["times"].values())
        slopes = ", ".join("-" if curve[window] is None else f"{curve[window]['slope']:.2f}"
                           + (f" ({curve[window]['slope_over_control']:.3f})" if "slope_over_control" in curve[window]
                              else "") for window in ("window_early", "window_late"))
        print(f"{name:>26}: t = {row['time']:.3f} ({row['end_reason']}); A0 {curve['initial']:.5f}; times {times}; "
              f"slopes {slopes}; single exp rms {curve['single_exponential_rms_residual']}; floor "
              f"{curve['last_median']:.2e}; mean u_r sd {row['mid_gap_mean_middle']['standard_deviation']:.2e}")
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
    decay = commands.add_parser("decay")
    decay.add_argument("--label", required=True, help="<source>_<a|b1|b2>[_f<1000 f>][_j<j / l^2>][_dt<1000 g>]")
    decay.add_argument("--time", type=float, required=True, help="the end (d^2 / nu of the source)")
    decay.add_argument("--device", default="1")
    decay.add_argument("--any-device", action="store_true")
    commands.add_parser("decay-table")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "smoke": command_smoke, "analyse": command_analyse,
            "table": command_table, "share-table": command_share_table,
            "decay": command_decay, "decay-table": command_decay_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
