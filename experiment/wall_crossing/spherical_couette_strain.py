"""
spherical_couette_strain.py - the conservation moments of the meridional velocity in the spherical Couette runs
(the F20 strain brief, 2026-12-09; report claude/spherical_couette_strain_report.md, data
claude/thesis_data/ch5_spherical_couette/strain).

A flow that conserves mass and does not cross the two spheres has, for every phi, the volume integral of
v . grad(phi) equal to zero. With phi = rho, rho^2 / 2 and z^2 / 2 (rho = the distance to the z axis, origin = the
spheres' centre) and equal particle volumes:

    mean_radial    <v_rho>                                   in Omega R1
    radial_moment  <rho v_rho> / <rho^2>                     in Omega R1 / R1
    axial_moment   <z v_z> / <z^2>                           in Omega R1 / R1
    strain         <rho v_rho - 2 z v_z> / <rho^2 + 4 z^2>   in Omega R1 / R1   (the fit of a (rho e_rho - 2 z e_z))

Every moment is computed for four vectors of a state at a step boundary (x_n, v_(n-1/2), a_n, shift_n), time-centred
at x_n (state_vectors has the reason):
    velocity  v_n = v_(n-1/2) + a_n dt / 2
    shift     shift_n / dt
    intended  velocity + shift (+ the carried displacement / dt with V7_POSITION_COMPENSATION)
    actual    (x_(n+1) - x_n) / dt - a_n dt / 2, with x_(n+1) the float32 result of predict.comp's kick and drift,
              worked out on the host
(the interval and slab commands only have the stored v_(n-1/2), which they use as it is)

    intervals   the runs' interval sums (every fluid particle of every sample; logs/.../intervals) -> intervals.csv
    slabs       the runs' saved slab samples (|y| < h; weighted by the inverse of the ring's share inside the slab)
    state       a full restart state (the F20 checkpoint): counts, duplicates, the moments by card / hemisphere /
                azimuth, the float32 drift by |z| binade
    run         a run (from rest, or from a checkpoint of another run: no checkpoint is written) with the moments of
                the full state at every sample; --consecutive: two read-backs one step apart, the drift measured
    figures     the figures of the report

Nothing here changes a default; the run command's build of predict.comp is the environment's (V7_POSITION_COMPENSATION).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.spherical_couette import (                                      # noqa: E402
    DATA, INNER, OUT_ROOT, OUTER, case_directory, exact_vphi, load_case_cached, parameters)

STRAIN = DATA / "strain"
VECTOR_KINDS = ("velocity", "shift", "intended", "actual")
MOMENT_NAMES = ("mean_radial", "radial_moment", "axial_moment", "strain", "mean_axial")
AZIMUTH_SECTORS = 8


# ------------------------------------------------------------------------------------------------------------ moments

def conservation_moments(positions: np.ndarray, vectors: np.ndarray, omega: float, weights=None) -> dict:
    """The moments of the module text for the vectors (m/s) at the positions (float64); weights default to 1."""
    rho = np.hypot(positions[:, 0], positions[:, 1])
    z = positions[:, 2]
    radial = (positions[:, 0] * vectors[:, 0] + positions[:, 1] * vectors[:, 1]) / np.maximum(rho, 1e-300)
    axial = vectors[:, 2]
    speed, rate = omega * INNER, omega
    if weights is None:
        def mean(values):
            return float(values.mean())
    else:
        total = float(weights.sum())

        def mean(values):
            return float((weights * values).sum() / total)
    return {"mean_radial": mean(radial) / speed,
            "radial_moment": mean(rho * radial) / mean(rho * rho) / rate,
            "axial_moment": mean(z * axial) / mean(z * z) / rate,
            "strain": mean(rho * radial - 2.0 * z * axial) / mean(rho * rho + 4.0 * z * z) / rate,
            "mean_axial": mean(axial) / speed}


def emulate_drift(position: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray, shift: np.ndarray,
                  timestep: float, carried=None) -> tuple:
    """predict.comp's kick and drift in float32 on the host: (v_(n+1/2), x_(n+1), the displacement still carried).
    carried None = the default build, x + v dt + shift; an array = the POSITION_COMPENSATION build."""
    step = np.float32(timestep)
    new_velocity = velocity + acceleration * step
    if carried is None:
        new_position = (position + new_velocity * step) + shift
        return new_velocity, new_position, None
    wanted = (new_velocity * step + shift) + carried
    new_position = position + wanted
    realised = new_position - position
    return new_velocity, new_position, wanted - realised


def state_vectors(position: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray, shift: np.ndarray,
                  timestep: float, carried=None) -> dict:
    """The four vectors (float64, m/s) of a state given as float32 arrays, and the float32 x_(n+1).

    Time-centred at x_n: velocity = v_(n+1/2) - a_n dt / 2 and actual = (x_(n+1) - x_n) / dt - a_n dt / 2. A half-step
    velocity taken at x_n has the chord's radial part -/+ v_phi^2 dt / (2 rho) (v_(n+1/2) inward, v_(n-1/2) outward),
    which is not a flow through anything; the half kick removes it from both (2.4e-5 Omega R1 in <v_rho> at
    dt = 1.5e-3 s, 1.5e-6 at 9.375e-5 s)."""
    new_velocity, new_position, _ = emulate_drift(position, velocity, acceleration, shift, timestep, carried)
    step = float(np.float32(timestep))
    half_kick = 0.5 * step * acceleration.astype(np.float64)
    velocity64 = new_velocity.astype(np.float64) - half_kick
    shift64 = shift.astype(np.float64) / step
    intended = velocity64 + shift64
    if carried is not None:
        intended = intended + carried.astype(np.float64) / step
    actual = (new_position.astype(np.float64) - position.astype(np.float64)) / step - half_kick
    return {"velocity": velocity64, "shift": shift64, "intended": intended, "actual": actual,
            "new_position": new_position, "half_kick": half_kick}


def group_masks(positions: np.ndarray, cards=None) -> dict:
    masks = {"all": np.ones(positions.shape[0], dtype=bool), "north": positions[:, 2] > 0.0,
             "south": positions[:, 2] < 0.0, "x_negative": positions[:, 0] < 0.0, "x_positive": positions[:, 0] >= 0.0}
    if cards is not None:
        for card in np.unique(cards):
            masks[f"card{int(card)}"] = cards == card
    return masks


def moment_row(positions: np.ndarray, vectors: dict, mask: np.ndarray, omega: float) -> dict:
    row = {"particles": int(mask.sum())}
    chosen = positions[mask]
    for kind in VECTOR_KINDS:
        if kind not in vectors:
            continue
        for name, value in conservation_moments(chosen, vectors[kind][mask], omega).items():
            row[f"{kind}_{name}"] = value
    rho2 = chosen[:, 0] ** 2 + chosen[:, 1] ** 2
    row["rho_squared_mean"] = float(rho2.mean())
    row["z_squared_mean"] = float((chosen[:, 2] ** 2).mean())
    return row


def write_rows(path: pathlib.Path, rows: list, comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# {comment}\n")
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.6e}" if isinstance(value, float) else value) for key, value in row.items()})


UNITS = ("mean_radial, mean_axial in Omega R1; radial_moment = <rho v_rho>/<rho^2>, axial_moment = <z v_z>/<z^2>, "
         "strain = <rho v_rho - 2 z v_z>/<rho^2 + 4 z^2> in Omega R1 / R1 (origin = the spheres' centre)")


# ---------------------------------------------------------------------------------------------------------- intervals

def command_intervals(arguments) -> int:
    rows = []
    for item in arguments.runs.split(","):
        # "name" or "name=case": a run directory whose case is another key of spherical_couette.RUNS
        run, _, case_name = item.partition("=")
        p = parameters(case_name or run)
        spacing, omega = p["spacing"], p["omega"]
        rho_bins = int(math.ceil(OUTER / spacing))
        z_bins = 2 * rho_bins
        rho_centre = (np.arange(rho_bins) + 0.5) * spacing
        z_centre = -OUTER + (np.arange(z_bins) + 0.5) * spacing
        rho, z = np.meshgrid(rho_centre, z_centre, indexing="ij")
        for path in sorted((OUT_ROOT / run / "intervals").glob("interval_*.npz")):
            with np.load(path) as archive:
                count = archive["array_bin_count"].reshape(rho_bins, z_bins)
                radial = archive["array_bin_vrho"].reshape(rho_bins, z_bins)
                axial = archive["array_bin_vz"].reshape(rho_bins, z_bins)
                scalars = json.loads(str(archive["scalars"]))
            total = count.sum()
            speed, rate = omega * INNER, omega
            row = {"run": run, "interval": int(path.stem.split("_")[1]), "time_first": scalars["first_time"],
                   "time_last": scalars["last_time"], "samples": scalars["samples"],
                   "particle_samples": int(total),
                   "mean_radial": float(radial.sum() / total / speed),
                   "radial_moment": float((rho * radial).sum() / (rho * rho * count).sum() / rate),
                   "axial_moment": float((z * axial).sum() / (z * z * count).sum() / rate),
                   "strain": float((rho * radial - 2.0 * z * axial).sum() / ((rho * rho + 4.0 * z * z) * count).sum()
                                   / rate),
                   "mean_axial": float(axial.sum() / total / speed)}
            for label, half in (("north", z > 0.0), ("south", z < 0.0)):
                row[f"axial_moment_{label}"] = float((z * axial)[half].sum() / (z * z * count)[half].sum() / rate)
                row[f"radial_moment_{label}"] = float((rho * radial)[half].sum() / (rho * rho * count)[half].sum() / rate)
            row["rho_squared_mean_binned"] = float((rho * rho * count).sum() / total)
            row["z_squared_mean_binned"] = float((z * z * count).sum() / total)
            row["vphi_error_particles"] = math.sqrt(scalars["sse"] / scalars["exact2"])
            row["meridional_rms_particles"] = math.sqrt(scalars["meridional2"] / scalars["particles"]) / speed
            rows.append(row)
    write_rows(STRAIN / "intervals.csv", rows,
               "spherical Couette: every 10 s interval of the runs, every fluid particle of every sample of the interval "
               "(the run's (rho, z) bin sums, rho and z of a particle taken at its bin's centre); " + UNITS +
               "; *_binned = the second moments of the particle counts per bin (m^2)")
    for row in rows:
        print(f"{row['run']:>4} {row['interval']}  <v_rho> {row['mean_radial']:+.3e}  rho {row['radial_moment']:+.3e}  "
              f"z {row['axial_moment']:+.3e}  a {row['strain']:+.3e}  rho2 {row['rho_squared_mean_binned']:.7f}  "
              f"z2 {row['z_squared_mean_binned']:.7f}", flush=True)
    return 0


# -------------------------------------------------------------------------------------------------------------- slabs

def slab_weights(rho: np.ndarray, support: float) -> np.ndarray:
    """1 / (the share of the ring of radius rho that lies inside |y| < support)."""
    share = np.ones_like(rho)
    outside = rho > support
    share[outside] = (2.0 / math.pi) * np.arcsin(support / rho[outside])
    return 1.0 / share


def command_slabs(arguments) -> int:
    for item in arguments.runs.split(","):
        # "name" or "name=case": a run directory whose case is another key of spherical_couette.RUNS
        run, _, case_name = item.partition("=")
        p = parameters(case_name or run)
        rows = []
        for path in sorted((OUT_ROOT / run / "slab_samples").glob("slab_*.npz")):
            with np.load(path) as archive:
                positions = archive["positions"].astype(np.float64)
                velocities = archive["velocities"].astype(np.float64)
                when, step = float(archive["time"]), int(archive["step"])
            rho = np.hypot(positions[:, 0], positions[:, 1])
            weights = slab_weights(rho, p["support"])
            for group, mask in group_masks(positions).items():
                row = {"run": run, "step": step, "time": when, "group": group, "particles": int(mask.sum())}
                row.update(conservation_moments(positions[mask], velocities[mask], p["omega"], weights[mask]))
                total = weights[mask].sum()
                row["rho_squared_mean"] = float((weights[mask] * rho[mask] ** 2).sum() / total)
                row["z_squared_mean"] = float((weights[mask] * positions[mask, 2] ** 2).sum() / total)
                # the v_phi error and the meridional rms of the sample, per particle with the same weights
                radius = np.linalg.norm(positions[mask], axis=1)
                safe = np.maximum(rho[mask], 1e-300)
                v_phi = (positions[mask, 0] * velocities[mask, 1] - positions[mask, 1] * velocities[mask, 0]) / safe
                v_rho = (positions[mask, 0] * velocities[mask, 0] + positions[mask, 1] * velocities[mask, 1]) / safe
                exact = exact_vphi(radius, rho[mask] / radius, p["omega"])
                row["vphi_error_particles"] = float(math.sqrt((weights[mask] * (v_phi - exact) ** 2).sum()
                                                              / (weights[mask] * exact ** 2).sum()))
                row["vphi_deviation_mean"] = float((weights[mask] * (v_phi - exact)).sum() / (weights[mask] * exact).sum())
                row["meridional_rms"] = float(math.sqrt((weights[mask] * (v_rho ** 2 + velocities[mask, 2] ** 2)).sum()
                                                        / total) / (p["omega"] * INNER))
                rows.append(row)
        write_rows(STRAIN / f"slab_samples_{run}.csv", rows,
                   f"spherical Couette {run}: every saved slab sample (the fluid with |y| < h; stored velocity "
                   "v_(n-1/2)), each particle weighted by the inverse of the share of its ring inside the slab; " + UNITS)
        whole = [row for row in rows if row["group"] == "all"]
        print(f"{run}: {len(whole)} slab samples, strain {whole[0]['strain']:+.3e} at t = {whole[0]['time']:g} ... "
              f"{whole[-1]['strain']:+.3e} at t = {whole[-1]['time']:g}", flush=True)
    return 0


# -------------------------------------------------------------------------------------------------------------- state

def load_checkpoint_state(directory: pathlib.Path) -> tuple:
    """(step, stored density offset, merged state, card of every row) of <run>/checkpoint."""
    latest = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    step = int(latest["step"])
    with np.load(directory / f"state_{step:09d}.npz") as archive:
        fields = sorted({key.split("_", 1)[1] for key in archive.files if key.startswith("slab")})
        parts = sorted({int(key.split("_", 1)[0][4:]) for key in archive.files if key.startswith("slab")})
        state = {field: np.concatenate([archive[f"slab{part}_{field}"] for part in parts]) for field in fields}
        cards = np.concatenate([np.full(archive[f"slab{part}_material"].shape[0], part, dtype=np.int8)
                                for part in parts])
        offset = float(archive["_stored_density_offset"])
        extra = {key: float(archive[key]) for key in archive.files if key.startswith("_volume_constraint_")} or None
    return step, offset, state, cards, extra


def binade_rows(position: np.ndarray, vectors: dict, timestep: float) -> list:
    """The z drift by the binade of |z|: how many particles keep their z in one step, the mean toward-pole parts."""
    z = position[:, 2].astype(np.float64)
    spacing = np.spacing(np.abs(position[:, 2])).astype(np.float64)
    moved = vectors["new_position"][:, 2] != position[:, 2]
    step = float(np.float32(timestep))
    rows = []
    bounds = [0.0] + [2.0 ** -power for power in range(5, -1, -1)]
    for low, high in zip(bounds[:-1], bounds[1:]):
        mask = (np.abs(z) >= low) & (np.abs(z) < high)
        if not mask.any():
            continue
        sign = np.sign(z[mask])
        rows.append({"z_low": low, "z_high": high, "particles": int(mask.sum()),
                     "spacing_median": float(np.median(spacing[mask])),
                     "share_velocity_below_half_spacing":
                         float((np.abs(vectors["velocity"][mask, 2]) * step < 0.5 * spacing[mask]).mean()),
                     "share_shift_below_half_spacing":
                         float((np.abs(vectors["shift"][mask, 2]) * step < 0.5 * spacing[mask]).mean()),
                     "share_intended_below_half_spacing":
                         float((np.abs(vectors["intended"][mask, 2]) * step < 0.5 * spacing[mask]).mean()),
                     "share_z_unchanged": float(1.0 - moved[mask].mean()),
                     "toward_pole_velocity": float((sign * vectors["velocity"][mask, 2]).mean()),
                     "toward_pole_shift": float((sign * vectors["shift"][mask, 2]).mean()),
                     "toward_pole_intended": float((sign * vectors["intended"][mask, 2]).mean()),
                     "toward_pole_actual": float((sign * vectors["actual"][mask, 2]).mean())})
    return rows


def command_state(arguments) -> int:
    p = parameters(arguments.run)
    step, _, state, cards, _ = load_checkpoint_state(OUT_ROOT / arguments.run / "checkpoint")
    position = state["position_voxel_id"][:, :3]
    velocity = state["velocity_mass"][:, :3]
    summary = {"run": arguments.run, "step": step, "time": step * p["timestep"], "rows": int(position.shape[0]),
               "rows_per_card": [int((cards == card).sum()) for card in np.unique(cards)],
               "materials": sorted(int(value) for value in np.unique(state["material"])),
               "masses": sorted(float(value) for value in np.unique(state["velocity_mass"][:, 3]))[:4],
               "x_range_per_card": [[float(position[cards == card, 0].min()), float(position[cards == card, 0].max())]
                                    for card in np.unique(cards)],
               "position_dtype": str(position.dtype), "velocity_dtype": str(velocity.dtype)}
    packed = np.ascontiguousarray(position).view(np.dtype((np.void, 12))).ravel()
    summary["distinct_positions"] = int(np.unique(packed).size)
    summary["duplicate_positions"] = summary["rows"] - summary["distinct_positions"]
    del packed
    vectors = state_vectors(position, velocity, state["acceleration"][:, :3], state["shift"][:, :3], p["timestep"])
    positions = position.astype(np.float64)
    rows = []
    masks = group_masks(positions, cards)
    for card in np.unique(cards):
        for label in ("north", "south"):
            masks[f"card{int(card)}_{label}"] = masks[f"card{int(card)}"] & masks[label]
    azimuth = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
    width = 360.0 / AZIMUTH_SECTORS
    for sector in range(AZIMUTH_SECTORS):
        low = -180.0 + sector * width
        masks[f"azimuth_{low:+.0f}_{low + width:+.0f}"] = (azimuth >= low) & (azimuth < low + width)
    for group, mask in masks.items():
        row = {"run": arguments.run, "step": step, "group": group}
        row.update(moment_row(positions, vectors, mask, p["omega"]))
        rows.append(row)
        print(f"{group:>22} N {row['particles']:>9}  strain: velocity {row['velocity_strain']:+.3e}  shift "
              f"{row['shift_strain']:+.3e}  intended {row['intended_strain']:+.3e}  actual {row['actual_strain']:+.3e}",
              flush=True)
    write_rows(STRAIN / f"state_{arguments.run}_groups.csv", rows,
               f"spherical Couette {arguments.run}, the restart state of step {step} (every fluid particle): the moments "
               "of four vectors by group (card = the slab that held the particle; azimuth sectors in degrees): velocity = "
               "v_n = v_(n-1/2) + a_n dt / 2, shift = shift_n / dt, intended = their sum, actual = (x_(n+1) - x_n) / dt - "
               "a_n dt / 2 with x_(n+1) the float32 kick and drift worked out on the host; " + UNITS)
    spacing = np.spacing(np.abs(position)).astype(np.float64)
    step_seconds = float(np.float32(p["timestep"]))
    moved = vectors["new_position"] != position
    radial_speed = np.abs((positions[:, 0] * vectors["velocity"][:, 0] + positions[:, 1] * vectors["velocity"][:, 1])
                          / np.maximum(np.hypot(positions[:, 0], positions[:, 1]), 1e-300))
    summary["drift"] = {
        "share_velocity_step_below_half_spacing_xyz":
            [float(value) for value in (np.abs(vectors["velocity"]) * step_seconds < 0.5 * spacing).mean(axis=0)],
        "share_shift_below_half_spacing_xyz":
            [float(value) for value in (np.abs(vectors["shift"]) * step_seconds < 0.5 * spacing).mean(axis=0)],
        "share_intended_below_half_spacing_xyz":
            [float(value) for value in (np.abs(vectors["intended"]) * step_seconds < 0.5 * spacing).mean(axis=0)],
        "share_coordinate_unchanged_xyz": [float(value) for value in 1.0 - moved.mean(axis=0)],
        "median_axial_velocity_step": float(np.median(np.abs(vectors["velocity"][:, 2])) * step_seconds),
        "median_radial_velocity_step": float(np.median(radial_speed) * step_seconds),
        "median_shift_xyz": [float(value) for value in np.median(np.abs(state["shift"][:, :3]), axis=0)],
        "rms_shift_xyz": [float(value) for value in np.sqrt((state["shift"][:, :3].astype(np.float64) ** 2).mean(axis=0))],
        "median_spacing_xyz": [float(value) for value in np.median(spacing, axis=0)]}
    write_rows(STRAIN / f"state_{arguments.run}_binades.csv", binade_rows(position, vectors, p["timestep"]),
               f"spherical Couette {arguments.run}, step {step}: the z drift by the binade of |z| (m): spacing_median = the "
               "float32 spacing of z; the shares of the particles whose v_z dt, shift_z and their sum are below half "
               "that spacing and whose z the drift leaves unchanged; toward_pole_* = the mean of sign(z) times the z "
               "component (m/s)")
    (STRAIN / f"state_{arguments.run}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------- run

STRAIN_BUFFERS = ("position_voxel_id", "velocity_mass", "acceleration", "shift", "extension_fields")


def read_own_rows(simulator, with_density: bool = False) -> dict:
    """The own rows (pool order, dead rows included) of the buffers a drift reads, float32, and the alive mask;
    with_density: also stored_density, density_pressure.x as the GPU holds it (rho, or rho - rho_ref with
    V7_DELTA_DENSITY)."""
    names = list(STRAIN_BUFFERS) + (["density_pressure"] if with_density else [])
    raw = simulator.readback_buffers_batch(names, density="stored")
    capacities = simulator.case.capacities
    capacity = capacities.total_pool_capacity()
    first = simulator.own_first_pid()
    rows = {}
    for name in STRAIN_BUFFERS:
        rows[name] = np.array(np.frombuffer(raw[name], dtype=np.float32)[:capacity * 4]
                              .reshape(capacity, 4)[first:first + capacities.own_pool_size])
    if with_density:
        rows["stored_density"] = np.array(np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2]
                                          .reshape(capacity, 2)[first:first + capacities.own_pool_size, 0])
    rows["alive"] = (rows["velocity_mass"][:, 3] > 0.0) & (rows["position_voxel_id"][:, 3] > 0.5)
    return rows


def command_run(arguments) -> int:
    from experiment.wall_crossing.chain_runner import run_chain

    p = parameters(arguments.run)
    devices = [int(item) for item in str(arguments.device).split(",")]
    out = OUT_ROOT / arguments.name
    out.mkdir(parents=True, exist_ok=True)
    compensation = os.environ.get("V7_POSITION_COMPENSATION", "0") == "1"
    case, case_source = load_case_cached(arguments.run, case_directory(arguments.run) / "case.yaml", arguments.case_cache)
    timestep = float(case.physics.timestep)
    if abs(timestep / p["timestep"] - 1.0) > 1e-6:
        raise SystemExit(f"the case's dt {timestep} is not {p['timestep']}")
    cadence = int(case.numerics.defrag_cadence)
    sample_steps = cadence * max(1, int(arguments.sample_cadences))
    omega = p["omega"]
    restart = None
    start_step = 0
    if arguments.restart_run:
        start_step, offset, state, _, extra = load_checkpoint_state(OUT_ROOT / arguments.restart_run / "checkpoint")
        if arguments.clear_carried:
            state["extension_fields"][:] = 0.0
        restart = {"state": state, "stored_offset": offset, "step": start_step, "volume_constraint": extra}
    total_steps = start_step + int(math.ceil((arguments.end_time - start_step * timestep) / timestep / sample_steps
                                              - 1e-6)) * sample_steps
    print(f"[strain] {arguments.name}: case {case_source}, dt {timestep:g}, steps {start_step} -> {total_steps}, a sample "
          f"every {sample_steps} steps, position compensation {compensation}, devices {devices}", flush=True)
    rows: list = []
    consecutive: dict = {}
    clock = {"began": time.perf_counter(), "sampling": 0.0}

    def merged_state(simulators: list) -> tuple:
        parts = [read_own_rows(simulator) for simulator in simulators]
        alive = [part["alive"] for part in parts]
        merged = {name: np.concatenate([part[name][keep][:, :3] for part, keep in zip(parts, alive)])
                  for name in STRAIN_BUFFERS}
        cards = np.concatenate([np.full(int(keep.sum()), number, dtype=np.int8) for number, keep in enumerate(alive)])
        return merged, cards, parts

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        began = time.perf_counter()
        merged, cards, _ = merged_state(simulators)
        position = merged["position_voxel_id"]
        vectors = state_vectors(position, merged["velocity_mass"], merged["acceleration"], merged["shift"], timestep,
                                merged["extension_fields"] if compensation else None)
        positions = position.astype(np.float64)
        stored = merged["velocity_mass"].astype(np.float64)
        rho = np.hypot(positions[:, 0], positions[:, 1])
        radius = np.linalg.norm(positions, axis=1)
        v_phi = (positions[:, 0] * stored[:, 1] - positions[:, 1] * stored[:, 0]) / np.maximum(rho, 1e-300)
        exact = exact_vphi(radius, rho / radius, omega)
        v_rho = (positions[:, 0] * stored[:, 0] + positions[:, 1] * stored[:, 1]) / np.maximum(rho, 1e-300)
        shared = {"vphi_error_particles": float(math.sqrt(((v_phi - exact) ** 2).sum() / (exact ** 2).sum())),
                  "meridional_rms": float(math.sqrt((v_rho ** 2 + stored[:, 2] ** 2).mean()) / (omega * INNER)),
                  "share_z_unchanged": float((vectors["new_position"][:, 2] == position[:, 2]).mean()),
                  "carried_rms_z": float(np.sqrt((merged["extension_fields"][:, 2].astype(np.float64) ** 2).mean()))}
        for group, mask in group_masks(positions, cards if len(simulators) > 1 else None).items():
            row = {"run": arguments.name, "step": step, "time": step * timestep, "group": group}
            row.update(moment_row(positions, vectors, mask, omega))
            if group == "all":
                row.update(shared)
            rows.append(row)
        whole = next(row for row in rows[::-1] if row["group"] == "all")
        clock["sampling"] += time.perf_counter() - began
        print(f"[strain] t = {step * timestep:8.4f}  strain: velocity {whole['velocity_strain']:+.3e} shift "
              f"{whole['shift_strain']:+.3e} intended {whole['intended_strain']:+.3e} actual {whole['actual_strain']:+.3e}"
              f"  e {whole['vphi_error_particles']:.4e}  z unchanged {whole['share_z_unchanged']:.3f}", flush=True)
        write_rows(out / "strain_samples.csv", rows,
                   f"spherical Couette {arguments.name} (case {arguments.run}"
                   + (f", from the checkpoint of {arguments.restart_run} at step {start_step}" if restart else "")
                   + f", position compensation {compensation}): the moments of the full state at every sample; velocity = "
                   "v_n = v_(n-1/2) + a_n dt / 2, shift = shift_n / dt, intended = their sum (+ the carried displacement / "
                   "dt), actual = (x_(n+1) - x_n) / dt - a_n dt / 2 with the float32 kick and drift worked out on the host; "
                   + UNITS)

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        # --consecutive: the states after the first and the second step of the run (no defrag between them: the pool
        # rows stay where they are), the drift between them measured and compared with the host's
        # (a run from a checkpoint: its first two steps; a run from rest: the two steps after the last defrag but one)
        first_check = start_step + 1 if restart is not None else total_steps - cadence + 1
        if step == first_check:
            consecutive["before"] = [read_own_rows(simulator, with_density=True) for simulator in simulators]
        elif step == first_check + 1:
            after = [read_own_rows(simulator, with_density=True) for simulator in simulators]
            fields = {name: [] for name in ("position", "velocity", "acceleration", "shift", "carried", "after",
                                            "density", "density_after")}
            for before_part, after_part in zip(consecutive.pop("before"), after):
                keep = before_part["alive"] & after_part["alive"]
                fields["density"].append(before_part["stored_density"][keep])
                fields["density_after"].append(after_part["stored_density"][keep])
                fields["position"].append(before_part["position_voxel_id"][keep][:, :3])
                fields["velocity"].append(before_part["velocity_mass"][keep][:, :3])
                fields["acceleration"].append(before_part["acceleration"][keep][:, :3])
                fields["shift"].append(before_part["shift"][keep][:, :3])
                fields["carried"].append(before_part["extension_fields"][keep][:, :3])
                fields["after"].append(after_part["position_voxel_id"][keep][:, :3])
            merged = {name: np.concatenate(parts) for name, parts in fields.items()}
            measured = merged["after"].astype(np.float64) - merged["position"].astype(np.float64)
            # a row whose slot was taken over by another particle between the two reads (a migrant) is left out
            same = np.abs(measured).max(axis=1) < 0.5 * p["spacing"]
            merged = {name: values[same] for name, values in merged.items()}
            measured = measured[same]
            vectors = state_vectors(merged["position"], merged["velocity"], merged["acceleration"], merged["shift"],
                                    timestep, merged["carried"] if compensation else None)
            step_seconds = float(np.float32(timestep))
            vectors["measured"] = measured / step_seconds - vectors["half_kick"]
            positions = merged["position"].astype(np.float64)
            # the density over the same step: how many particles keep the stored value, the change in units of the
            # stored value's float32 spacing
            density_spacing = np.spacing(np.abs(merged["density"])).astype(np.float64)
            density_change = merged["density_after"].astype(np.float64) - merged["density"].astype(np.float64)
            in_spacings = np.abs(density_change) / density_spacing
            density_result = {"delta_density_storage": os.environ.get("V7_DELTA_DENSITY", "0") == "1",
                              "stored_mean": float(merged["density"].astype(np.float64).mean()),
                              "spacing_median": float(np.median(density_spacing)),
                              "share_unchanged": float((density_change == 0.0).mean()),
                              "share_changed_by_one_spacing": float((np.abs(in_spacings - 1.0) < 1e-6).mean()),
                              "share_changed_by_more": float((in_spacings > 1.0 + 1e-6).mean()),
                              "change_rms": float(np.sqrt((density_change ** 2).mean())),
                              "change_mean": float(density_change.mean()),
                              "change_median_in_spacings": float(np.median(in_spacings))}
            result = {"step_before": first_check, "step_after": first_check + 1, "rows": int(same.size),
                      "density": density_result,
                      "rows_compared": int(same.sum()),
                      "share_rows_host_drift_equals_measured_xyz":
                          [float(value) for value in (vectors["new_position"] == merged["after"]).mean(axis=0)],
                      "share_coordinate_unchanged_measured_xyz":
                          [float(value) for value in (merged["after"] == merged["position"]).mean(axis=0)]}
            for kind in ("velocity", "shift", "intended", "actual", "measured"):
                result[kind] = conservation_moments(positions, vectors[kind], omega)
            spacing = np.spacing(np.abs(merged["position"][:, 2])).astype(np.float64)
            result["share_axial_velocity_step_below_half_spacing"] = float(
                (np.abs(vectors["velocity"][:, 2]) * step_seconds < 0.5 * spacing).mean())
            rows_binade = binade_rows(merged["position"], {**vectors, "actual": vectors["measured"],
                                                           "new_position": merged["after"]}, timestep)
            result["binades_measured"] = rows_binade
            consecutive["result"] = result
            (out / "consecutive.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
            print("[strain] consecutive steps: " + json.dumps({key: value for key, value in result.items()
                                                               if key != "binades_measured"}), flush=True)

    uuids = [value for value in (arguments.uuid or [])] or None
    if arguments.consecutive:
        outcome = run_chain(case, devices, total_steps, sample_steps, on_sample, expected_uuids=uuids, restart=restart,
                            application_name="spherical_couette_strain", check_cadence=1, on_check=on_check)
    else:
        outcome = run_chain(case, devices, total_steps, sample_steps, on_sample, expected_uuids=uuids, restart=restart,
                            application_name="spherical_couette_strain")
    summary = {"name": arguments.name, "run": arguments.run, "devices": devices, "uuids": outcome["device_uuids"],
               "restart_run": arguments.restart_run, "start_step": start_step, "steps": total_steps,
               "timestep": timestep, "sample_steps": sample_steps, "position_compensation": compensation,
               "transport_extension": os.environ.get("V7_TRANSPORT_EXTENSION", "0") == "1",
               "consecutive": bool(arguments.consecutive), "case_source": case_source,
               "fluid_particles": int(case.initial.positions.shape[0]),
               "steps_per_second": outcome["steps_per_second"], "elapsed_seconds": outcome["elapsed_seconds"],
               "sampling_seconds": clock["sampling"], "samples": len([row for row in rows if row["group"] == "all"])}
    (out / "strain_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print("[strain] " + json.dumps(summary), flush=True)
    return 0


def command_collect(arguments) -> int:
    """The runs' strain_samples.csv (and consecutive.json, strain_summary.json) into the data directory."""
    import shutil
    target = STRAIN / "runs"
    target.mkdir(parents=True, exist_ok=True)
    for name in arguments.names.split(","):
        source = OUT_ROOT / name
        shutil.copyfile(source / "strain_samples.csv", target / f"{name}.csv")
        for extra, label in (("strain_summary.json", "summary"), ("consecutive.json", "consecutive")):
            if (source / extra).exists():
                shutil.copyfile(source / extra, target / f"{name}_{label}.json")
        print(f"[strain] {name} -> {target.relative_to(REPOSITORY_ROOT)}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------ figures

BLUE, VERMILLION, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B6B6B"


def read_rows(path: pathlib.Path, group: str | None = "all") -> list:
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    return [row for row in rows if group is None or row.get("group", group) == group]


def column(rows: list, name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows])


def style_axes(axes, ylabel: str) -> None:
    axes.set_ylabel(ylabel)
    axes.grid(True, color="#DDDDDD", linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def command_figures(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 1.4})
    figures = STRAIN / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    unit = r"$\Omega R_1/R_1$"

    # 1. the three final runs: the strain of the stored velocity per interval (every particle) and per slab sample
    intervals = read_rows(STRAIN / "intervals.csv", None)
    figure, (upper, lower) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
    for run, colour, marker in (("f20", VERMILLION, "o"), ("f10", BLUE, "s"), ("f5", GREEN, "^")):
        rows = [row for row in intervals if row["run"] == run]
        middle = 0.5 * (column(rows, "time_first") + column(rows, "time_last"))
        slab = read_rows(STRAIN / f"slab_samples_{run}.csv")
        upper.plot(column(slab, "time"), column(slab, "strain"), color=colour, linewidth=0.7, alpha=0.6)
        upper.plot(middle, column(rows, "strain"), color=colour, marker=marker, markersize=5, linestyle="none",
                   label=f"{run.upper()}: intervals (all particles); thin line: slab samples")
        lower.plot(middle, column(rows, "vphi_error_particles"), color=colour, marker=marker, markersize=5,
                   label=run.upper())
    upper.set_yscale("log")
    lower.set_yscale("log")
    style_axes(upper, f"strain a of the stored velocity ({unit})")
    style_axes(lower, r"$v_\varphi$ error e (per particle)")
    lower.set_xlabel("t (s)")
    upper.set_ylim(1.0e-7, 3.0e-4)
    upper.legend(loc="lower left", fontsize=7.5)
    lower.legend(loc="upper right")
    upper.set_title("Final runs: the strain a and the $v_\\varphi$ error over time")
    figure.tight_layout()
    figure.savefig(figures / "history_final_runs.png", dpi=160)
    plt.close(figure)

    # 2. R1/h = 5 at three time steps, with the position compensation and with the density stored as a difference
    series = (("strain_f5", "dt = 1.5e-3 s (F5)", GREY, "-"), ("strain_f5_dt4", "dt / 4", GREEN, "-"),
              ("strain_f5_dt16", "dt / 16 (F20's dt)", VERMILLION, "-"),
              ("strain_f5_dt16_compensated", "dt / 16, position compensation", PURPLE, "--"),
              ("strain_f5_dt16_delta_density", "dt / 16, density stored as rho - rho0", BLUE, "-"))
    figure, panels = plt.subplots(3, 1, figsize=(6.4, 8.0), sharex=True)
    for name, label, colour, line in series:
        path = STRAIN / "runs" / f"{name}.csv"
        if not path.exists():
            continue
        rows = read_rows(path)
        time_axis = column(rows, "time")
        panels[0].plot(time_axis, column(rows, "velocity_strain"), color=colour, linestyle=line, label=label)
        panels[1].plot(time_axis, column(rows, "shift_strain"), color=colour, linestyle=line, label=label)
        panels[2].plot(time_axis, column(rows, "actual_strain"), color=colour, linestyle=line, label=label)
    for axes, label in zip(panels, ("the velocity", "the shift / dt", "the actual displacement / dt")):
        style_axes(axes, f"a ({unit})")
        axes.set_ylim(-2.0e-4, 2.0e-4)
        axes.axhline(0.0, color="#888888", linewidth=0.6)
        axes.text(0.99, 0.04, "strain a of " + label, transform=axes.transAxes, ha="right", va="bottom", fontsize=8.5)
    panels[0].legend(loc="upper right", fontsize=7.5)
    panels[2].set_xlabel("t (s)")
    panels[0].set_title("$R_1/h = 5$, one card, from rest: the time step and the two float32 switches")
    figure.tight_layout()
    figure.savefig(figures / "time_step_series_f5.png", dpi=160)
    plt.close(figure)

    # 3. F20 and its continuation from the checkpoint at t = 60 s with the density stored as rho - rho0: the slab
    # samples of both (stored velocity), and the first second of the continuation from the full state
    figure, (upper, middle, lower) = plt.subplots(3, 1, figsize=(6.4, 8.0))
    original = [row for row in read_rows(STRAIN / "slab_samples_f20.csv") if float(row["time"]) >= 40.0]
    series = [(original, "F20 (density stored as rho)", VERMILLION, "o")]
    if (STRAIN / "slab_samples_f20d.csv").exists():
        series.append((read_rows(STRAIN / "slab_samples_f20d.csv"), "continuation (density stored as rho - rho0)",
                       BLUE, "s"))
    for rows, label, colour, marker in series:
        upper.plot(column(rows, "time"), column(rows, "strain"), color=colour, marker=marker, markersize=3, label=label)
        middle.plot(column(rows, "time"), column(rows, "vphi_error_particles"), color=colour, marker=marker,
                    markersize=3, label=label)
    for axes in (upper, middle):
        axes.axvline(60.0, color="#888888", linewidth=0.6, linestyle=":")
        axes.set_xlabel("t (s)")
    style_axes(upper, f"a, slab samples ({unit})")
    style_axes(middle, r"$v_\varphi$ error, slab samples")
    upper.axhline(0.0, color="#888888", linewidth=0.6)
    upper.legend(loc="center left", fontsize=7.5)
    upper.set_title("F20 and its continuation from t = 60 s (two cards)")
    path = STRAIN / "runs" / "strain_f20_delta_density.csv"
    if path.exists():
        rows = read_rows(path)
        lower.plot(np.concatenate([[60.0], column(rows, "time")]),
                   np.concatenate([[float(read_rows(STRAIN / "state_f20_groups.csv")[0]["velocity_strain"])],
                                   column(rows, "velocity_strain")]),
                   color=BLUE, marker="s", markersize=3, label="continuation, every particle, each 0.094 s")
    style_axes(lower, f"a of the velocity ({unit})")
    lower.axhline(0.0, color="#888888", linewidth=0.6)
    lower.set_xlabel("t (s)")
    lower.legend(loc="upper right", fontsize=7.5)
    figure.tight_layout()
    figure.savefig(figures / "f20_restart.png", dpi=160)
    plt.close(figure)
    print(f"[strain] figures -> {figures.relative_to(REPOSITORY_ROOT)}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    intervals = commands.add_parser("intervals")
    intervals.add_argument("--runs", default="f5,f10,f20")
    slabs = commands.add_parser("slabs")
    slabs.add_argument("--runs", default="f5,f10,f20")
    state = commands.add_parser("state")
    state.add_argument("--run", default="f20")
    run = commands.add_parser("run")
    run.add_argument("--run", required=True, help="the case (a key of spherical_couette.RUNS)")
    run.add_argument("--name", required=True, help="the run directory under logs/spherical_couette")
    run.add_argument("--device", default="1")
    run.add_argument("--uuid", action="append")
    run.add_argument("--end-time", type=float, required=True)
    run.add_argument("--sample-cadences", type=int, default=1, help="a sample every this many defrag cadences")
    run.add_argument("--restart-run", default="", help="start from the checkpoint of this run (none is written)")
    run.add_argument("--clear-carried", action="store_true", help="zero extension_fields of the restart state")
    run.add_argument("--case-cache", default="")
    run.add_argument("--consecutive", action="store_true",
                     help="read the state after the first and the second step and measure the drift between them")
    collect = commands.add_parser("collect")
    collect.add_argument("--names", required=True)
    commands.add_parser("figures")
    arguments = parser.parse_args()
    return {"intervals": command_intervals, "slabs": command_slabs, "state": command_state, "run": command_run,
            "collect": command_collect, "figures": command_figures}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
