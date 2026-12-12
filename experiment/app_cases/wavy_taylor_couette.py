"""
wavy_taylor_couette.py - thesis chapter 7, case D: wavy Taylor vortices between a turning inner cylinder and an
outer cylinder at rest (radius ratio 0.868), closed by end plates at rest; Newtonian; on wall_boundary crossing with
analytic primitives.

Setting: d = R_o - R_i = 1, R_i = eta / (1 - eta) = 6.576, U = Omega_i R_i = 1, height 20 d (plates z = +-10);
Re = U d / nu; Re_c = 115.1 (King et al. 1984). c0 = 10 U. The volume constraint is on, as in
taylor_couette_cells.py (the turning cylinder is a density sink of the density diffusion term). The run starts from
the Couette profile v_theta = A r + B / r with a small m = 6 disturbance u_z = 0.01 U sin 6 theta sin(pi (r - R_i) /
d) (divergence free), written through the restart path. The time unit is one turn of the inner cylinder, 2 pi R_i /
U = 41.3 d / U.

A run's name: re<Re>_n<d / dx>, e.g. re458_n20 (D1), re458_n16 (D2), re687_n20 (D3), re458_n10 (smoke).

    cases     cases/app_cases/wavy_taylor_<name>/
    run       one run -> logs/app_cases/wavy_taylor_couette/<label>/ (common.run_case): series.jsonl (every 0.5 d /
              U; the azimuthal means and the torques from them every tenth sample), modes.npz (every sample: the azimuthal Fourier amplitudes m = 0 .. 12 of u_r on the mid-gap
              cylinder at 21 heights of the middle half), maps/ (every 10 turns: u_r(theta, z) on the mid-gap
              cylinder), fields/ and blocks/ (azimuthal means over 10 turns), final.npz, slab.npz
    analyse   the measures of a run -> <run>/analysis.json
    table     claude/app_cases/wavy_taylor.json

The wave speed: on the mid-gap cylinder u_r = sum_m 2 Re(a_m(z, t) exp(i m theta)); a travelling wave of the
azimuthal wave number m and the angular speed c has a_m ~ exp(-i m c t), so c = -(d arg a_m / dt) / m, from a
straight-line fit of the unwrapped phase at every height whose amplitude is at least 30 % of the largest; the
median over those heights, over Omega_i. m is the mode (m >= 1) of the largest amplitude.

Convergence (blocks of 10 turns): the wave speed within 0.2 %, the wave's amplitude within 2 %, the inner
cylinder's torque within 0.5 %, twice in a row; at least 30 turns, at most 300.

Reference (King et al. 1984, Marcus 1984, as quoted by Willis & Barenghi 2002, table 4; m = 6):
Re / Re_c = 3.98: c / Omega_i = 0.3443 at a vortex-pair length of 2.40 d, 0.3344 at 3.00 d; 5.97: 0.3370 at 2.20 d.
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

TOOL = "wavy_taylor_couette"
RADIUS_RATIO = 0.868
GAP, SPEED = 1.0, 1.0
INNER = RADIUS_RATIO / (1.0 - RADIUS_RATIO) * GAP
OUTER = INNER + GAP
OMEGA = SPEED / INNER
HALF_HEIGHT = 10.0 * GAP
HEIGHT = 2.0 * HALF_HEIGHT
TURN = 2.0 * math.pi * INNER / SPEED                 # one turn of the inner cylinder
CRITICAL_REYNOLDS = 115.1
NAME_PATTERN = re.compile(r"re(\d+)_n(\d+)$")
NAMES = ("re458_n16", "re458_n20", "re687_n20", "re458_n10")
SAMPLE_TIME = 0.5 * GAP / SPEED
MODES = 12
MODE_HEIGHTS = np.arange(-0.25 * HEIGHT, 0.25 * HEIGHT + 1e-9, 0.5 * GAP)
DISTURBANCE_WAVE_NUMBER, DISTURBANCE_AMPLITUDE = 6, 0.01
# (Re / Re_c, vortex-pair length / d, c / Omega_i) of the reference
REFERENCE = ((3.98, 2.40, 0.3443), (3.98, 3.00, 0.3344), (5.97, 2.20, 0.3370))


def parameters(name: str) -> dict:
    match = NAME_PATTERN.match(name)
    if match is None:
        raise ValueError(f"run name {name!r}: re<Re>_n<d / dx>")
    reynolds, resolution = int(match.group(1)), int(match.group(2))
    far_viscosity = SPEED * GAP / reynolds
    p = {"name": name, "reynolds": reynolds, "resolution": resolution, "far_viscosity": far_viscosity,
         "reynolds_over_critical": reynolds / CRITICAL_REYNOLDS}
    p.update(common.discretisation(GAP / resolution, SPEED))
    p.update(common.material_parameters(far_viscosity, None))
    p["cadence"], p["cadences_per_sample"] = common.sample_plan(SAMPLE_TIME, p["timestep"], 250.0)
    p["volume_constraint"] = 6.0 * p["cadence"] * p["timestep"]
    p["sample_time"] = p["cadence"] * p["cadences_per_sample"] * p["timestep"]
    p["window_samples"] = int(round(10.0 * TURN / p["sample_time"]))
    p["couette_torque"] = 4.0 * math.pi * far_viscosity * OMEGA * INNER ** 2 * OUTER ** 2 * HEIGHT \
        / (OUTER ** 2 - INNER ** 2)
    return p


def case_directory(name: str) -> pathlib.Path:
    return common.CASES / f"wavy_taylor_{name}"


def write_case(name: str) -> dict:
    p = parameters(name)
    reach = 2.0 * p["support"]
    title = (f"wavy Taylor vortices {name}, radius ratio {RADIUS_RATIO}, Re = {p['reynolds']} "
             f"({p['reynolds_over_critical']:.2f} Re_c), d / dx = {p['resolution']}")
    description = (
        f"# The inner cylinder R_i = {INNER!r} turns about z at Omega_i = {OMEGA!r} (U = 1; body 1), the outer\n"
        f"# cylinder R_o = {OUTER!r} (body 0) and the end plates z = +-{HALF_HEIGHT} (body 2) are at rest. Re = U d / nu\n"
        f"# = {p['reynolds']} (nu = {p['far_viscosity']!r}). The run starts from the Couette profile with an m = 6\n"
        f"# disturbance (the tool's restart state), not from this file's fluid at rest.")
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
        f"centre: [0.0, 0.0, 0.0]}}",
        "{name: end plates, velocity: [0.0, 0.0, 0.0]}",
    ]
    files = common.case_files(TOOL, title, description, p, primitives, bodies,
                              [-OUTER - reach, -OUTER - reach, -HALF_HEIGHT - reach],
                              [OUTER + reach, OUTER + reach, HALF_HEIGHT + reach])
    common.write_case(case_directory(name), files)
    print(f"[{TOOL}] {case_directory(name).relative_to(REPOSITORY_ROOT)}: dx {p['spacing']:g}, dt {p['timestep']:g}, "
          f"a sample every {p['cadences_per_sample']} x {p['cadence']} steps, {TURN / p['timestep']:.0f} steps a turn",
          flush=True)
    return p


def command_cases(arguments) -> int:
    for name in arguments.names or NAMES:
        write_case(name)
    return 0


def initial_restart(case) -> dict:
    """The step-0 restart state: the case's own particles with the Couette profile and the m = 6 disturbance, at the
    rest density (the layout of cavity3d_refine.interpolated_restart)."""
    positions = np.asarray(case.initial.positions, dtype=np.float64)
    groups = np.asarray(case.initial.material_group).astype(np.int64)
    count = positions.shape[0]
    radius = np.hypot(positions[:, 0], positions[:, 1])
    cosine, sine = positions[:, 0] / radius, positions[:, 1] / radius
    linear = -OMEGA * RADIUS_RATIO ** 2 / (1.0 - RADIUS_RATIO ** 2)
    inverse = OMEGA * INNER ** 2 / (1.0 - RADIUS_RATIO ** 2)
    azimuthal = linear * radius + inverse / radius
    angle = np.arctan2(positions[:, 1], positions[:, 0])
    axial = DISTURBANCE_AMPLITUDE * SPEED * np.sin(DISTURBANCE_WAVE_NUMBER * angle) \
        * np.sin(math.pi * np.clip((radius - INNER) / GAP, 0.0, 1.0))
    velocities = np.column_stack([-azimuthal * sine, azimuthal * cosine, axial])
    masses = np.array([case.materials[group].rest_density * case.materials[group].volume
                       * case.materials[group].mass_factor for group in groups])
    densities = np.array([case.materials[group].rest_density for group in groups])
    state = {
        "position_voxel_id": np.column_stack([positions, np.zeros(count)]).astype(np.float32),
        "velocity_mass": np.column_stack([velocities, masses]).astype(np.float32),
        "density_pressure": np.column_stack([densities, np.zeros(count)]).astype(np.float32),
        "acceleration": np.zeros((count, 4), dtype=np.float32),
        "shift": np.zeros((count, 4), dtype=np.float32),
        "material": groups.astype(np.uint32),
        "correction_inverse": np.zeros((count, 8), dtype=np.float32),
        "density_gradient_kernel_sum": np.zeros((count, 4), dtype=np.float32),
        "extension_fields": np.zeros((count, 4), dtype=np.float32),
    }
    return {"state": state, "stored_offset": 0.0, "step": 0, "volume_constraint": None}


# ------------------------------------------------------------------------------------------------ measures
class ModeSeries:
    """The mid-gap amplitudes a_m(z_k, t) of every sample, kept in <run>/modes.npz across checkpoints."""

    def __init__(self) -> None:
        self.steps: list = []
        self.times: list = []
        self.amplitudes: list = []

    def start(self, out: pathlib.Path, start_step: int) -> None:
        self.steps, self.times, self.amplitudes = [], [], []
        path = out / "modes.npz"
        if start_step > 0 and path.exists():
            with np.load(path) as archive:
                keep = archive["steps"] <= start_step
                self.steps = archive["steps"][keep].tolist()
                self.times = archive["times"][keep].tolist()
                self.amplitudes = list(archive["amplitudes"][keep])

    def add(self, step: int, time_value: float, amplitudes: np.ndarray) -> None:
        self.steps.append(int(step))
        self.times.append(float(time_value))
        self.amplitudes.append(amplitudes.astype(np.complex64))

    def save(self, out: pathlib.Path) -> None:
        if self.steps:
            temporary = out / "modes.partial.npz"
            np.savez(temporary, steps=np.asarray(self.steps), times=np.asarray(self.times),
                     amplitudes=np.asarray(self.amplitudes), heights=MODE_HEIGHTS)
            temporary.replace(out / "modes.npz")

    def arrays(self) -> tuple:
        return np.asarray(self.times), np.asarray(self.amplitudes)


def shell_particles(state: dict, spacing: float) -> tuple:
    """(theta, z, u_r) of the fluid particles within two spacings of the mid-gap cylinder."""
    positions, velocities = state["positions"], state["velocities"]
    radius = np.hypot(positions[:, 0], positions[:, 1])
    chosen = np.abs(radius - 0.5 * (INNER + OUTER)) < 2.0 * spacing
    position, velocity, radius = positions[chosen], velocities[chosen], radius[chosen]
    radial = (velocity[:, 0] * position[:, 0] + velocity[:, 1] * position[:, 1]) / radius
    return np.arctan2(position[:, 1], position[:, 0]), position[:, 2], radial


def mid_gap_modes(angle: np.ndarray, height: np.ndarray, radial: np.ndarray) -> np.ndarray:
    """(heights, MODES + 1) complex: the mean of u_r exp(-i m theta) over the shell's particles within 0.25 d of
    every height of MODE_HEIGHTS."""
    index = np.floor((height - MODE_HEIGHTS[0] + 0.25 * GAP) / (0.5 * GAP)).astype(np.int64)
    inside = (index >= 0) & (index < MODE_HEIGHTS.size)
    index, angle, radial = index[inside], angle[inside], radial[inside]
    count = np.maximum(np.bincount(index, minlength=MODE_HEIGHTS.size), 1)
    out = np.zeros((MODE_HEIGHTS.size, MODES + 1), dtype=np.complex128)
    for mode in range(MODES + 1):
        phase = np.exp(-1j * mode * angle) * radial
        out[:, mode] = (np.bincount(index, weights=phase.real, minlength=MODE_HEIGHTS.size)
                        + 1j * np.bincount(index, weights=phase.imag, minlength=MODE_HEIGHTS.size)) / count
    return out


def mode_amplitudes(amplitudes: np.ndarray) -> np.ndarray:
    """The rms over the heights of every mode's amplitude (m = 0: |a_0|; m >= 1: 2 |a_m|); the last axis is m."""
    out = np.sqrt((np.abs(amplitudes) ** 2).mean(axis=-2))
    out[..., 1:] *= 2.0
    return out


def wave_speed(times: np.ndarray, amplitudes: np.ndarray) -> dict:
    """The dominant azimuthal wave number and its angular speed over Omega_i from samples (times in d / U; amplitudes
    (samples, heights, modes)), module docstring."""
    strength = mode_amplitudes(amplitudes).mean(axis=0)
    wave_number = int(np.argmax(strength[1:])) + 1
    series = amplitudes[:, :, wave_number]
    size = np.abs(series).mean(axis=0)
    chosen = np.nonzero(size >= 0.3 * size.max())[0]
    speeds, residuals = [], []
    for height in chosen:
        phase = np.unwrap(np.angle(series[:, height]))
        slope, intercept = np.polyfit(times, phase, 1)
        speeds.append(-slope / (wave_number * OMEGA))
        residuals.append(float(np.sqrt(((phase - slope * times - intercept) ** 2).mean())))
    speeds = np.asarray(speeds)
    return {"wave_number": wave_number, "wave_speed": float(np.median(speeds)),
            "wave_speed_spread": float(speeds.std()), "wave_speed_heights": int(speeds.size),
            "phase_residual": float(np.mean(residuals)), "wave_amplitude": float(strength[wave_number]),
            "taylor_amplitude": float(strength[0]),
            "mode_amplitudes": [float(value) for value in strength]}


def cells(grid: common.MeridionalGrid, stream: np.ndarray) -> dict:
    """The cells from psi(z) at mid-gap: their number, and the mean vortex-pair length within |z| < H / 4 (twice the
    mean distance between consecutive zeros there)."""
    edge = int(np.argmin(np.abs(grid.radial_edges - 0.5 * (INNER + OUTER))))
    profile = stream[edge]
    strong = np.abs(profile) > 0.02 * np.abs(profile).max()
    signs = np.sign(profile[strong])
    zeros = np.asarray(common.zero_crossings(grid.axial_centres, profile))
    middle = zeros[np.abs(zeros) < 0.25 * HEIGHT]
    wavelength = float(2.0 * np.diff(middle).mean()) if middle.size >= 2 else None
    return {"cells": int((signs[:-1] * signs[1:] < 0).sum()) + 1, "wavelength": wavelength}


def inner_torque(means: dict, grid: common.MeridionalGrid, p: dict) -> dict:
    """The torque about z on the fluid from the two cylinders (wall-derivative fits, as taylor_couette_cells)."""
    bins = common.WALL_FIT_BINS
    count, velocity, radius = (means[key] for key in ("count", "azimuthal_velocity", "radius"))
    heights = np.diff(grid.axial_edges)
    gradient = common.wall_derivative(radius[:bins, :] - INNER, velocity[:bins, :], OMEGA * INNER, count[:bins, :])
    inner = -p["wall_viscosity"] * (gradient - OMEGA) * INNER * 2.0 * math.pi * INNER * heights
    outer = -p["wall_viscosity"] * common.wall_derivative(
        OUTER - radius[:-bins - 1:-1, :], velocity[:-bins - 1:-1, :], 0.0, count[:-bins - 1:-1, :]) \
        * OUTER * 2.0 * math.pi * OUTER * heights
    middle = np.abs(grid.axial_centres) < 0.25 * HEIGHT
    return {"torque_inner": float(inner.sum()), "torque_outer": float(outer.sum()),
            "torque_inner_middle": float(inner[middle].sum())}


def specification(name: str) -> common.RunSpecification:
    p = parameters(name)
    grid = common.MeridionalGrid(INNER, OUTER, -HALF_HEIGHT, HALF_HEIGHT, p["spacing"])
    modes = ModeSeries()
    window_samples = p["window_samples"]
    spec_holder = {}

    def sample_measures(state: dict, means: dict) -> dict:
        context = spec_holder["spec"].context
        angle, height, radial = shell_particles(state, p["spacing"])
        amplitudes = mid_gap_modes(angle, height, radial)
        modes.add(context["step"], context["time"], amplitudes)
        strength = mode_amplitudes(amplitudes)
        wave_number = int(np.argmax(strength[1:])) + 1
        if len(modes.steps) % window_samples == 0:
            # u_r(theta, z) on the mid-gap cylinder, in cells of 2 pi / 256 by two spacings
            directory = context["out"] / "maps"
            directory.mkdir(exist_ok=True)
            axial_edges = np.arange(-HALF_HEIGHT, HALF_HEIGHT + 1e-9, 2.0 * p["spacing"])
            angular = np.clip(((angle + math.pi) / (2.0 * math.pi) * 256).astype(np.int64), 0, 255)
            axial = np.clip(np.searchsorted(axial_edges, height, side="right") - 1, 0, axial_edges.size - 2)
            flat = angular * (axial_edges.size - 1) + axial
            size = 256 * (axial_edges.size - 1)
            total = np.bincount(flat, weights=radial, minlength=size)
            number = np.maximum(np.bincount(flat, minlength=size), 1)
            np.savez_compressed(directory / f"m{context['step']:010d}.npz", time=np.float64(context["time"]),
                                axial_edges=axial_edges,
                                radial_velocity=(total / number).reshape(256, -1).astype(np.float32))
        return {**(inner_torque(means, grid, p) if means is not None else {}),
                "taylor_amplitude": float(strength[0]), "wave_amplitude": float(strength[wave_number]),
                "wave_number": wave_number}

    def block_measures(means: dict, stream: np.ndarray, axis: np.ndarray) -> dict:
        times, amplitudes = modes.arrays()
        recent = times >= times[-1] - 10.0 * TURN + 1e-9
        return {**{key: value for key, value in wave_speed(times[recent], amplitudes[recent]).items()
                   if key != "mode_amplitudes"}, **cells(grid, stream)}

    spec = common.RunSpecification(
        tool=TOOL, name=name, case_directory=case_directory(name), parameters=p, grid=grid,
        fluid_volume=math.pi * (OUTER ** 2 - INNER ** 2) * HEIGHT, time_unit=TURN,
        sample_time=p["sample_time"] / TURN, window_samples=window_samples, block_windows=1, minimum_time=30.0,
        maximum_time=300.0,
        criteria=(("wave_speed", "absolute", 0.002 * 0.34), ("wave_amplitude", "relative", 0.02),
                  ("torque_inner", "relative", 0.005)),
        sample_measures=sample_measures, block_measures=block_measures, axis_heights=None, mode_heights=(),
        largest_speed=SPEED, initial_restart=initial_restart, checkpoint_samples=100, grid_samples=10,
        on_start=modes.start, on_checkpoint=lambda out, step: modes.save(out), on_end=modes.save)
    spec_holder["spec"] = spec
    return spec


def command_run(arguments) -> int:
    if not (case_directory(arguments.name) / "case.yaml").exists():
        write_case(arguments.name)
    return common.run_case(specification(arguments.name), arguments)


def reference_speed(reynolds_over_critical: float, wavelength: float | None) -> float | None:
    """The reference c / Omega_i: at Re / Re_c = 3.98 interpolated in the vortex-pair length between 2.40 and 3.00 d
    (held at the ends); at 5.97 the one value."""
    if abs(reynolds_over_critical - 3.98) < 0.05 and wavelength is not None:
        fraction = float(np.clip((wavelength - 2.40) / (3.00 - 2.40), 0.0, 1.0))
        return 0.3443 + fraction * (0.3344 - 0.3443)
    if abs(reynolds_over_critical - 5.97) < 0.05:
        return 0.3370
    return None


def analyse(directory: pathlib.Path, turns: float = 20.0) -> dict:
    """The measures of a run over its last `turns` turns."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    result = {"name": summary["name"], "parameters": p, "particles": summary["particles"],
              "devices": summary["devices"], "end_reason": summary["end_reason"],
              "converged_at": summary["converged_at"], "time_units": summary["time_units"]}
    if not (directory / "modes.npz").exists():
        return result
    with np.load(directory / "modes.npz") as archive:
        times, amplitudes = archive["times"], archive["amplitudes"]
    recent = times >= times[-1] - turns * TURN + 1e-9
    wave = wave_speed(times[recent], amplitudes[recent])
    halves = [wave_speed(times[part], amplitudes[part])["wave_speed"] for part in
              (recent & (times < times[-1] - 0.5 * turns * TURN), times >= times[-1] - 0.5 * turns * TURN)]
    rows = common.read_series(directory)
    window = [row for row in rows if row["time"] >= rows[-1]["time"] - turns * TURN and "torque_inner" in row]
    block = common.last_block(directory)
    grid = common.MeridionalGrid(INNER, OUTER, -HALF_HEIGHT, HALF_HEIGHT, p["spacing"])
    structure = cells(grid, block["stream_function"]) if block is not None else {"cells": None, "wavelength": None}
    reference = reference_speed(p["reynolds_over_critical"], structure["wavelength"])
    torque = float(np.mean([row["torque_inner"] for row in window]))
    result.update(
        turns_fitted=float((times[recent][-1] - times[recent][0]) / TURN), **wave, wave_speed_halves=halves,
        **structure, reference_wave_speed=reference,
        wave_speed_deviation=None if reference is None else wave["wave_speed"] / reference - 1.0,
        torque_inner_over_couette=torque / p["couette_torque"],
        torque_middle_over_couette=float(np.mean([row["torque_inner_middle"] for row in window]))
        / (0.5 * p["couette_torque"]),
        energy=float(np.mean([row["energy"] for row in window])),
        density_error_mean=float(np.mean([row["density_error_mean"] for row in window])),
        speed_maximum=max(row["speed_maximum"] for row in rows),
        gradient_fallbacks=rows[-1]["gradient_fallbacks"], steps_per_second=summary["steps_per_second"])
    return result


def command_analyse(arguments) -> int:
    directory = common.run_directory(TOOL, arguments.label)
    result = analyse(directory)
    (directory / "analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items() if key != "parameters"}, indent=1))
    return 0


def command_table(arguments) -> int:
    rows = {}
    for directory in sorted((common.LOGS / TOOL).glob("*")):
        if not (directory / "summary.json").exists() or NAME_PATTERN.match(directory.name) is None \
                or directory.name.endswith("_n10"):
            continue
        rows[directory.name] = analyse(directory)
    common.TABLES.mkdir(parents=True, exist_ok=True)
    path = common.TABLES / "wavy_taylor.json"
    path.write_text(json.dumps({"reference": [list(row) for row in REFERENCE],
                                "critical_reynolds": CRITICAL_REYNOLDS, "runs": rows}, indent=1),
                    encoding="utf-8", newline="\n")
    for label, row in rows.items():
        if "wave_speed" not in row:
            print(f"{label:>12}: no samples ({row['end_reason']})")
            continue
        reference = row["reference_wave_speed"]
        print(f"{label:>12}: Re {row['parameters']['reynolds']}, {row['time_units']:.1f} turns ({row['end_reason']}); "
              f"m = {row['wave_number']}, amplitude {row['wave_amplitude']:.4f} U (Taylor vortices "
              f"{row['taylor_amplitude']:.4f} U), cells {row['cells']}, vortex-pair length {row['wavelength']} d; "
              f"c / Omega_i = {row['wave_speed']:.4f} (spread over {row['wave_speed_heights']} heights "
              f"{row['wave_speed_spread']:.1e}, two halves {row['wave_speed_halves'][0]:.4f} / "
              f"{row['wave_speed_halves'][1]:.4f})"
              + ("" if reference is None else f", reference {reference:.4f}: "
                 f"{100 * row['wave_speed_deviation']:+.2f} %")
              + f"; T / T_C {row['torque_inner_over_couette']:.3f}")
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
    sub = commands.add_parser("analyse")
    sub.add_argument("--label", required=True)
    commands.add_parser("table")
    arguments = parser.parse_args()
    return {"cases": command_cases, "run": command_run, "analyse": command_analyse,
            "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
