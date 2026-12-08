"""
spherical_couette_pole.py - the local flow at the poles of the inner sphere in the spherical Couette runs (thesis 5.6,
pole brief 2026-12-08). Reads the logs of spherical_couette.py; writes claude/thesis_data/ch5_spherical_couette/pole/.

    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole intervals   # every run, every interval
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole window      # r10_re1, r10_re1_k2 slabs
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole walls       # the walls and the mesh
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole early       # the rerun to t = 20 s
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole support     # the walls' support
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole field       # the field with v_x, v_z

The cap of a pole: the angle to the z axis on that side (theta for the north pole z > 0, 180 deg - theta for the south)
below CAP_DEGREES and the signed distance to the inner mesh (the solver's own MeshSurface.signed_distance, positive in
the fluid) below CAP_DEPTH dx. Spherical components with theta from +z: v_r, v_theta, v_phi (positive along Omega x r).
A mirror image in z = 0 keeps v_r and v_phi and changes the sign of v_theta; the tables also give v_toward_axis =
-v_theta in the north, +v_theta in the south (positive towards the z axis), comparable between the poles.
Density of a slab sample = the particle's mass / its stored volume (m / rho, float32); the pressure from the solver's
Tait equation P = rho0 c0^2 / 7 ((rho / rho0)^7 - 1). The rerun's samples carry the density and pressure as read back.
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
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

from experiment.wall_crossing.spherical_couette import (DATA, DENSITY, INNER, OUT_ROOT, OUTER,  # noqa: E402
                                                        SPEED_OF_SOUND, case_directory, exact_vphi, linear_mls)

POLE = DATA / "pole"
CAP_DEGREES = 10.0
CAP_DEPTH = 4.0
FAST = 1.0e-2                  # a particle is "fast" when its meridional speed exceeds this x Omega R1
REFERENCE_BAND = (40.0, 50.0)  # walls / mesh between these angles to the axis: the typical sphere, for comparison
RERUN = "r10_re1_pole_t20"
LARGE_TABLE_BYTES = 5_000_000


def inner_surface(mesh_run: str = "r10_re1"):
    from experiment.v7.utils.wall_mesh_surface_v7 import load_mesh
    return load_mesh([{"file": "inner.obj", "fluid": "outside", "body": 1}], 3, case_directory(mesh_run))


def summary_of(name: str) -> dict:
    return json.loads((OUT_ROOT / name / "summary.json").read_text(encoding="utf-8"))


def spherical(positions: np.ndarray, velocities: np.ndarray, omega: float) -> dict:
    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    rho = np.hypot(x, y)
    radius = np.linalg.norm(positions, axis=1)
    theta = np.arctan2(rho, z)
    phi = np.arctan2(y, x)
    unit_r = positions / radius[:, None]
    unit_theta = np.column_stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
    unit_phi = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)])
    v_r = (velocities * unit_r).sum(axis=1)
    v_theta = (velocities * unit_theta).sum(axis=1)
    v_phi = (velocities * unit_phi).sum(axis=1)
    north = z > 0.0
    return {"rho": rho, "radius": radius, "theta": theta, "phi": phi, "north": north,
            "angle_to_axis": np.degrees(np.where(north, theta, math.pi - theta)),
            "v_r": v_r, "v_theta": v_theta, "v_phi": v_phi, "v_toward_axis": np.where(north, -v_theta, v_theta),
            "v_meridional": np.hypot(v_r, v_theta),
            "v_phi_exact": exact_vphi(radius, rho / radius, omega)}


def tait_pressure(density: np.ndarray, sound: float) -> np.ndarray:
    return DENSITY * sound ** 2 / 7.0 * ((density / DENSITY) ** 7 - 1.0)


def write_table(path: pathlib.Path, header: list, rows: list, comment: str, compress: bool = False) -> pathlib.Path:
    """CSV with a comment line; gzipped (path + .gz) when it would exceed LARGE_TABLE_BYTES, or with compress."""
    lines = [f"# {comment}\n", ",".join(header) + "\n"]
    lines += [",".join(_text(value) for value in row) + "\n" for row in rows]
    text = "".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compress or len(text.encode("utf-8")) > LARGE_TABLE_BYTES:
        target = path.with_name(path.name + ".gz")
        with gzip.open(target, "wt", encoding="utf-8", newline="") as handle:
            handle.write(text)
        path.unlink(missing_ok=True)
        return target
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _text(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "" if not np.isfinite(value) else f"{float(value):.6g}"
    return str(value)


# ------------------------------------------------------------------------------------------------------- intervals

def command_intervals(arguments) -> int:
    """Every run's 10-s intervals (the binned sums of spherical_couette.py run): the (rho, z) bins of dx whose centre
    is within CAP_DEGREES of the axis and -dx/2 .. CAP_DEPTH dx from the sphere R1, per pole: the largest binned
    meridional speed |(<v_rho>, <v_z>)| / (Omega R1), its bin and v_z, and the count-weighted rms over the cap's bins."""
    rows = []
    for directory in sorted(pathlib.Path(OUT_ROOT).iterdir()):
        if not (directory / "summary.json").exists() or not (directory / "intervals").is_dir():
            continue
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        p = summary["parameters"]
        spacing, scale = p["spacing"], p["omega"] * INNER
        rho_bins = int(math.ceil(OUTER / spacing))
        z_bins = 2 * rho_bins
        rho_centre = (np.arange(rho_bins) + 0.5) * spacing
        z_centre = -OUTER + (np.arange(z_bins) + 0.5) * spacing
        rho_grid, z_grid = np.meshgrid(rho_centre, z_centre, indexing="ij")
        radius = np.hypot(rho_grid, z_grid)
        angle = np.degrees(np.arctan2(rho_grid, np.abs(z_grid)))
        depth = (radius - INNER) / spacing
        for path in sorted((directory / "intervals").glob("interval_*.npz")):
            with np.load(path) as archive:
                count = archive["array_bin_count"].reshape(rho_bins, z_bins)
                with np.errstate(invalid="ignore", divide="ignore"):
                    v_rho = archive["array_bin_vrho"].reshape(rho_bins, z_bins) / count
                    v_z = archive["array_bin_vz"].reshape(rho_bins, z_bins) / count
                scalars = json.loads(str(archive["scalars"]))
            speed = np.hypot(v_rho, v_z) / scale
            index = int(path.stem.split("_")[1])
            for pole, side in (("N", z_grid > 0.0), ("S", z_grid < 0.0)):
                chosen = side & (angle < CAP_DEGREES) & (depth > -0.5) & (depth < CAP_DEPTH) & (count > 0)
                values = np.where(chosen, speed, -1.0)
                flat = int(np.argmax(values))
                row_index, column_index = np.unravel_index(flat, values.shape)
                rms = math.sqrt(float((count[chosen] * speed[chosen] ** 2).sum() / count[chosen].sum()))
                rows.append([directory.name, index, scalars["first_time"], scalars["last_time"], scalars["samples"], pole,
                             float(values[row_index, column_index]), float(v_z[row_index, column_index] / scale),
                             float(rho_centre[row_index] / spacing), float(z_centre[column_index]),
                             float(depth[row_index, column_index]), float(angle[row_index, column_index]),
                             float(count[row_index, column_index] / max(scalars["samples"], 1)), rms])
    header = ["run", "interval", "time_first", "time_last", "samples", "pole", "bin_meridional_max_over_omega_R1",
              "bin_v_z_at_max_over_omega_R1", "bin_rho_centre_over_dx", "bin_z_centre", "bin_centre_depth_over_dx",
              "bin_centre_angle_to_axis_deg", "bin_particles_per_sample", "cap_bins_meridional_rms_over_omega_R1"]
    target = write_table(POLE / "intervals_polar_bins.csv", header, rows,
                         f"spherical Couette, every run's 10-s intervals: the (rho, z) bins of dx with the centre within "
                         f"{CAP_DEGREES:g} deg of the axis and -0.5..{CAP_DEPTH:g} dx from R1, per pole; meridional = "
                         f"|(<v_rho>, <v_z>)| of the interval's time average")
    print(f"[pole] intervals: {len(rows)} rows -> {target}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- caps

def cap_rows(positions: np.ndarray, velocities: np.ndarray, densities: np.ndarray, pressures: np.ndarray,
             surface, p: dict, time_value: float, run: str) -> tuple:
    """(rows, per-pole summary rows) of the fluid in the two caps of one sample."""
    spacing, scale, omega = p["spacing"], p["omega"] * INNER, p["omega"]
    coarse = (np.linalg.norm(positions, axis=1) < INNER + (CAP_DEPTH + 1.0) * spacing) & \
        (np.degrees(np.arctan2(np.hypot(positions[:, 0], positions[:, 1]), np.abs(positions[:, 2]))) < CAP_DEGREES + 1.0)
    positions, velocities = positions[coarse], velocities[coarse]
    densities, pressures = densities[coarse], pressures[coarse]
    distance = surface.signed_distance(positions) / spacing
    s = spherical(positions, velocities, omega)
    chosen = (s["angle_to_axis"] < CAP_DEGREES) & (distance < CAP_DEPTH)
    rows, summaries = [], []
    for index in np.flatnonzero(chosen):
        rows.append([run, time_value, "N" if s["north"][index] else "S", *positions[index],
                     s["radius"][index], s["angle_to_axis"][index], math.degrees(s["phi"][index]), distance[index],
                     s["v_r"][index], s["v_theta"][index], s["v_phi"][index], s["v_toward_axis"][index],
                     s["v_phi_exact"][index], s["v_meridional"][index] / scale, densities[index], pressures[index]])
    for pole, side in (("N", s["north"]), ("S", ~s["north"])):
        cap = chosen & side
        if not cap.any():
            continue
        meridional = s["v_meridional"][cap] / scale
        fastest = np.flatnonzero(cap)[int(np.argmax(meridional))]
        closest = np.flatnonzero(cap)[int(np.argmin(distance[cap]))]
        summaries.append([run, time_value, pole, int(cap.sum()), float(meridional.max()), int((meridional > FAST).sum()),
                          float(np.sqrt(np.mean(meridional ** 2))),
                          float(np.mean(s["v_r"][cap]) / scale), float(np.mean(s["v_toward_axis"][cap]) / scale),
                          float(np.sqrt(np.mean((s["v_phi"][cap] - s["v_phi_exact"][cap]) ** 2)) / scale),
                          float(s["angle_to_axis"][fastest]), float(distance[fastest]), float(s["v_r"][fastest] / scale),
                          float(s["v_toward_axis"][fastest] / scale), float(densities[fastest]),
                          float(pressures[fastest]),
                          float(distance[closest]), float(s["angle_to_axis"][closest]),
                          float(s["v_meridional"][closest] / scale),
                          float(np.nanmin(densities[cap])), float(np.nanmax(densities[cap])),
                          float(np.nanmin(pressures[cap])), float(np.nanmax(pressures[cap]))])
    return rows, summaries


CAP_HEADER = ["run", "time", "pole", "x", "y", "z", "r", "angle_to_axis_deg", "phi_deg", "signed_distance_over_dx",
              "v_r", "v_theta", "v_phi", "v_toward_axis", "v_phi_exact", "v_meridional_over_omega_R1", "density",
              "pressure"]
SUMMARY_HEADER = ["run", "time", "pole", "particles", "meridional_max_over_omega_R1", "fast_particles",
                  "meridional_rms_over_omega_R1", "mean_v_r_over_omega_R1", "mean_v_toward_axis_over_omega_R1",
                  "v_phi_minus_exact_rms_over_omega_R1", "fastest_angle_deg", "fastest_distance_over_dx",
                  "fastest_v_r_over_omega_R1", "fastest_v_toward_axis_over_omega_R1", "fastest_density",
                  "fastest_pressure", "closest_distance_over_dx", "closest_angle_deg",
                  "closest_meridional_over_omega_R1", "density_min", "density_max", "pressure_min", "pressure_max"]


def fluid_mass() -> float:
    """The fluid particles' mass from the rerun's readback (all equal; checked)."""
    with np.load(OUT_ROOT / RERUN / "poles.npz") as archive:
        masses = np.concatenate([archive[name] for name in archive.files if name.startswith("masses_")
                                 and np.isfinite(archive[name]).all()]).astype(np.float64)
    if masses.size == 0 or masses.max() != masses.min():
        raise SystemExit(f"the fluid masses are not all equal ({masses.min()} .. {masses.max()})")
    return float(masses[0])


def command_window(arguments) -> int:
    surface = inner_surface()
    mass = fluid_mass()
    for run in arguments.runs.split(","):
        p = summary_of(run)["parameters"]
        p.setdefault("c0", SPEED_OF_SOUND)          # the runs before the c0 key: all at the default
        rows, summaries = [], []
        with np.load(OUT_ROOT / run / "slabs.npz") as archive:
            times = archive["times"]
            for index, time_value in enumerate(times):
                positions = archive[f"positions_{index:03d}"].astype(np.float64)
                velocities = archive[f"velocities_{index:03d}"].astype(np.float64)
                densities = mass / archive[f"volumes_{index:03d}"].astype(np.float64)
                found, summary = cap_rows(positions, velocities, densities, tait_pressure(densities, p["c0"]),
                                          surface, p, float(time_value), run)
                rows += found
                summaries += summary
        comment = (f"spherical Couette {run}: the window's slab samples (|y| < h, every other sample, "
                   f"t = {times[0]:g}-{times[-1]:g} s), the fluid within {CAP_DEGREES:g} deg of the z axis and "
                   f"{CAP_DEPTH:g} dx of the inner mesh; SI units; theta from +z, v_toward_axis > 0 towards the axis; "
                   f"density = m / stored volume (m = {mass:.9g} kg), pressure from Tait (c0 = {p['c0']:g})")
        first = write_table(POLE / f"window_particles_{run}.csv", CAP_HEADER, rows, comment)
        second = write_table(POLE / f"window_summary_{run}.csv", SUMMARY_HEADER, summaries, comment)
        print(f"[pole] window {run}: {len(rows)} particle rows -> {first}; {len(summaries)} -> {second}", flush=True)
    return 0


def command_early(arguments) -> int:
    """The rerun to t = 20 s (spherical_couette run --pole-cap): every sample's caps; its intervals against r10_re1's."""
    surface = inner_surface()
    summary = summary_of(RERUN)
    p = summary["parameters"]
    rows, summaries = [], []
    with np.load(OUT_ROOT / RERUN / "poles.npz") as archive:
        times = archive["times"]
        for index, time_value in enumerate(times):
            found, summary_rows = cap_rows(archive[f"positions_{index:03d}"].astype(np.float64),
                                           archive[f"velocities_{index:03d}"].astype(np.float64),
                                           archive[f"densities_{index:03d}"].astype(np.float64),
                                           archive[f"pressures_{index:03d}"].astype(np.float64),
                                           surface, p, float(time_value), RERUN)
            rows += found
            summaries += summary_rows
    comment = (f"spherical Couette {RERUN} (r10_re1 rerun from rest to t = 20 s, every sample = every 1000 steps = "
               f"0.75 s; t = 0 = the loaded state, no density read back): the fluid within {CAP_DEGREES:g} deg of the "
               f"z axis and {CAP_DEPTH:g} dx of the inner mesh; SI units; density and pressure as read back")
    first = write_table(POLE / f"early_particles_{RERUN}.csv", CAP_HEADER, rows, comment)
    second = write_table(POLE / f"early_summary_{RERUN}.csv", SUMMARY_HEADER, summaries, comment)
    # the rerun's first intervals against the original run's: the same dynamics?
    comparison = {}
    for index in (0, 1):
        own = OUT_ROOT / RERUN / "intervals" / f"interval_{index:03d}.npz"
        original = OUT_ROOT / "r10_re1" / "intervals" / f"interval_{index:03d}.npz"
        if not (own.exists() and original.exists()):
            continue
        with np.load(own) as first_archive, np.load(original) as second_archive:
            item = {}
            for name in ("array_bin_count", "array_bin_v", "array_bin_vrho", "array_bin_vz"):
                difference = np.abs(first_archive[name] - second_archive[name])
                item[name] = {"identical": bool((difference == 0).all()), "max_abs_difference": float(difference.max())}
            first_scalars = json.loads(str(first_archive["scalars"]))
            second_scalars = json.loads(str(second_archive["scalars"]))
            item["sse"] = [first_scalars["sse"], second_scalars["sse"]]
            item["samples"] = [first_scalars["samples"], second_scalars["samples"]]
        comparison[f"interval_{index}"] = item
    (POLE / f"early_rerun_vs_r10_re1.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8",
                                                       newline="\n")
    print(f"[pole] early: {len(rows)} rows -> {first}; {len(summaries)} -> {second}; rerun vs r10_re1 "
          f"{json.dumps(comparison)}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- walls

def command_walls(arguments) -> int:
    """The inner sphere's walls in the two caps (from the rerun's dump of the loaded walls) and the inner mesh at the
    poles; the same quantities over the reference band for comparison."""
    from scipy.spatial import cKDTree
    p = summary_of("r10_re1")["parameters"]           # the rerun's are the same (its summary comes at its end)
    spacing, support = p["spacing"], p["support"]
    surface = inner_surface()
    with np.load(OUT_ROOT / RERUN / "pole_walls.npz") as archive:
        walls = {name: archive[name] for name in archive.files}
    positions = walls["positions"].astype(np.float64)
    inner = walls["body_ids"] == 1
    tree = cKDTree(positions)
    distance, neighbour = tree.query(positions, k=2)
    nearest_wall = distance[:, 1] / spacing
    # the nearest wall of the same layer
    layer = (walls["plane_ids"] & np.uint32(0xF)).astype(np.int64)
    same_layer = np.full(positions.shape[0], np.nan)
    for value in np.unique(layer[inner]):
        rows = np.flatnonzero(inner & (layer == value))
        if rows.size > 1:
            layer_distance, _ = cKDTree(positions[rows]).query(positions[rows], k=2)
            same_layer[rows] = layer_distance[:, 1] / spacing
    s = spherical(positions, np.zeros_like(positions), p["omega"])
    depth = -surface.signed_distance(positions) / spacing
    offset_1, offset_2 = walls["decoded_offset_1"], walls["decoded_offset_2"]
    planes = (offset_1 < 0.0).astype(np.int64) + (offset_2 < 0.0).astype(np.int64)
    curvature_support = walls["decoded_curvature"] * support
    mirror_length = np.linalg.norm(walls["mirror"].astype(np.float64), axis=1) / spacing
    nearest_point_angle = np.degrees(np.arctan2(np.hypot(walls["nearest_points"][:, 0], walls["nearest_points"][:, 1]),
                                                np.abs(walls["nearest_points"][:, 2])))
    edge = walls["decoded_on_edge"].astype(bool)
    fallback = walls["decoded_fallback"].astype(bool)
    reflex = walls["decoded_reflex"].astype(bool)
    volume = walls["volumes"].astype(np.float64) / spacing ** 3
    rows = []
    for index in np.flatnonzero(inner & (s["angle_to_axis"] < CAP_DEGREES)):
        rows.append(["N" if s["north"][index] else "S", *positions[index], s["angle_to_axis"][index],
                     math.degrees(s["phi"][index]), depth[index], layer[index], nearest_wall[index], same_layer[index],
                     planes[index], offset_1[index] / spacing, offset_2[index] / spacing, curvature_support[index],
                     curvature_support[index] * INNER / support, bool(edge[index]), bool(fallback[index]),
                     bool(reflex[index]), mirror_length[index], nearest_point_angle[index], volume[index]])
    header = ["pole", "x", "y", "z", "angle_to_axis_deg", "phi_deg", "depth_behind_mesh_over_dx", "layer",
              "nearest_wall_over_dx", "nearest_wall_same_layer_over_dx", "planes_acting", "c1_over_dx", "c2_over_dx",
              "kappa_h", "kappa_R1", "on_edge", "fallback", "reflex", "mirror_length_over_dx",
              "nearest_point_angle_deg", "volume_over_dx3"]
    first = write_table(POLE / "walls_caps.csv", header, rows,
                        f"spherical Couette r10_re1: the inner sphere's walls (body 1) within {CAP_DEGREES:g} deg of the z "
                        f"axis, as loaded (dumped by the rerun {RERUN}; the loader is deterministic: fixed seed); "
                        f"planes_acting = planes with c_k < 0 (plane 2 absent: c_2 = +h); kappa_h = kappa_j h as the "
                        f"record stores it (kappa_R1 = kappa_j R1, 1 on the exact sphere)")
    # per pole and the reference band
    summary_rows = []
    groups = {"N": inner & s["north"] & (s["angle_to_axis"] < CAP_DEGREES),
              "S": inner & ~s["north"] & (s["angle_to_axis"] < CAP_DEGREES),
              "band_N": inner & s["north"] & (s["angle_to_axis"] >= REFERENCE_BAND[0])
              & (s["angle_to_axis"] < REFERENCE_BAND[1]),
              "band_S": inner & ~s["north"] & (s["angle_to_axis"] >= REFERENCE_BAND[0])
              & (s["angle_to_axis"] < REFERENCE_BAND[1])}
    for label, chosen in groups.items():
        # the walls per unit area of the sphere, so that the cap and the band compare
        low, high = (0.0, CAP_DEGREES) if label in ("N", "S") else REFERENCE_BAND
        area = 2.0 * math.pi * INNER ** 2 * (math.cos(math.radians(low)) - math.cos(math.radians(high)))
        layers = {int(value): int((layer[chosen] == value).sum()) for value in np.unique(layer[chosen])}
        summary_rows.append([label, int(chosen.sum()), float(chosen.sum() * spacing ** 2 / area),
                             json.dumps(layers).replace(",", ";"),
                             float(nearest_wall[chosen].min()), float(np.median(nearest_wall[chosen])),
                             float(nearest_wall[chosen].max()), float(np.nanmin(same_layer[chosen])),
                             float(np.nanmedian(same_layer[chosen])),
                             json.dumps({int(v): int((planes[chosen] == v).sum()) for v in np.unique(planes[chosen])})
                             .replace(",", ";"),
                             float(curvature_support[chosen].min()), float(np.median(curvature_support[chosen])),
                             float(curvature_support[chosen].max()), int(edge[chosen].sum()), int(fallback[chosen].sum()),
                             int(reflex[chosen].sum()), float(depth[chosen].min()), float(depth[chosen].max()),
                             float(volume[chosen].min()), float(volume[chosen].max()), float(volume[chosen].sum())])
    summary_header = ["group", "walls", "walls_per_dx2_of_sphere", "walls_per_layer", "nearest_wall_min_over_dx",
                      "nearest_wall_median_over_dx", "nearest_wall_max_over_dx", "same_layer_nearest_min_over_dx",
                      "same_layer_nearest_median_over_dx", "planes_acting_counts", "kappa_h_min", "kappa_h_median",
                      "kappa_h_max", "on_edge", "fallback", "reflex", "depth_min_over_dx", "depth_max_over_dx",
                      "volume_min_over_dx3", "volume_max_over_dx3", "volume_sum_over_dx3"]
    second = write_table(POLE / "walls_summary.csv", summary_header, summary_rows,
                         f"spherical Couette r10_re1: the inner sphere's walls within {CAP_DEGREES:g} deg of each pole "
                         f"(N, S) and in the band {REFERENCE_BAND[0]:g}-{REFERENCE_BAND[1]:g} deg of each hemisphere "
                         f"(band_N, band_S) for comparison")
    # the mirror test: is the south cap the north cap's mirror image in z = 0?
    mirror_test = {}
    for label, source_group, target_group in (("walls N -> S", groups["N"], groups["S"]),):
        mirrored = positions[source_group] * np.array([1.0, 1.0, -1.0])
        gap, _ = cKDTree(positions[target_group]).query(mirrored)
        mirror_test[label] = {"walls": int(source_group.sum()), "mirror_distance_median_over_dx":
                              float(np.median(gap) / spacing), "mirror_distance_max_over_dx": float(gap.max() / spacing),
                              "within_1e-6_dx": int((gap / spacing < 1e-6).sum())}
    # the mesh at the poles
    vertices, elements = surface.vertices, surface.elements
    vertex_angle = np.degrees(np.arctan2(np.hypot(vertices[:, 0], vertices[:, 1]), np.abs(vertices[:, 2])))
    valence = np.bincount(elements.reshape(-1), minlength=len(vertices))
    centroid = vertices[elements].mean(axis=1)
    element_angle = np.degrees(np.arctan2(np.hypot(centroid[:, 0], centroid[:, 1]), np.abs(centroid[:, 2])))
    sides = np.stack([np.linalg.norm(vertices[elements[:, k]] - vertices[elements[:, (k + 1) % 3]], axis=1)
                      for k in range(3)], axis=1) / spacing
    mesh_rows = []
    for index in np.flatnonzero(vertex_angle < CAP_DEGREES):
        mesh_rows.append(["N" if vertices[index, 2] > 0 else "S", int(index), *vertices[index],
                          float(vertex_angle[index]), float(math.degrees(math.atan2(vertices[index, 1], vertices[index, 0]))),
                          float(np.linalg.norm(vertices[index]) / INNER), int(valence[index])])
    third = write_table(POLE / "mesh_cap_vertices.csv", ["pole", "vertex", "x", "y", "z", "angle_to_axis_deg", "phi_deg",
                                                          "radius_over_R1", "valence"], mesh_rows,
                        f"the inner mesh (cases/general_geometry/spherical_couette_r10_re1/inner.obj, icosphere, equal "
                        f"volume) within {CAP_DEGREES:g} deg of the z axis")
    mesh = {}
    for label, chosen_vertices, chosen_elements in (
            ("N", (vertex_angle < CAP_DEGREES) & (vertices[:, 2] > 0), (element_angle < CAP_DEGREES) & (centroid[:, 2] > 0)),
            ("S", (vertex_angle < CAP_DEGREES) & (vertices[:, 2] < 0), (element_angle < CAP_DEGREES) & (centroid[:, 2] < 0)),
            ("all", np.ones(len(vertices), bool), np.ones(len(elements), bool))):
        mesh[label] = {"vertices": int(chosen_vertices.sum()), "triangles": int(chosen_elements.sum()),
                       "valence_counts": {int(v): int((valence[chosen_vertices] == v).sum())
                                          for v in np.unique(valence[chosen_vertices])},
                       "edge_min_over_dx": float(sides[chosen_elements].min()),
                       "edge_median_over_dx": float(np.median(sides[chosen_elements])),
                       "edge_max_over_dx": float(sides[chosen_elements].max()),
                       "vertex_radius_over_R1": [float(np.linalg.norm(vertices[chosen_vertices], axis=1).min() / INNER),
                                                 float(np.linalg.norm(vertices[chosen_vertices], axis=1).max() / INNER)],
                       "vertex_nearest_to_axis": None if label == "all" else
                       [float(v) for v in vertices[np.flatnonzero(chosen_vertices)[
                           int(np.argmin(vertex_angle[chosen_vertices]))]]]}
    mirrored = vertices * np.array([1.0, 1.0, -1.0])
    gap, _ = cKDTree(vertices).query(mirrored)
    mesh["mirror_z_vertex_distance_max_over_dx"] = float(gap.max() / spacing)
    out = {"mirror_test": mirror_test, "mesh": mesh, "elements_total": int(len(elements)),
           "walls_total": int(positions.shape[0]), "inner_walls_total": int(inner.sum())}
    (POLE / "walls_mesh_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"[pole] walls: {len(rows)} -> {first}; {second}; {third}; {json.dumps(out)}", flush=True)
    return 0


# -------------------------------------------------------------------------------------------------------- support

SUPPORT_HEIGHT = 0.35          # dx above the sphere (into the fluid): where the wall support is evaluated
FAST_SPEED = 0.15              # m/s: the fast particles looked up in the slabs (|v| > 1.5 Omega R1 of the Re 1 runs)


def wall_support(tree, positions: np.ndarray, volumes: np.ndarray, points: np.ndarray, support: float) -> np.ndarray:
    """sum_j V_j W(|x - x_j|, h) over the walls, W the solver's 3-D Wendland C4 (support h), normalized (a point deep in
    a full wall would give 1, a point on a flat full wall about 0.5)."""
    normalization = 165.0 / (32.0 * math.pi * support ** 3)
    out = np.zeros(points.shape[0])
    for start in range(0, points.shape[0], 20000):
        lists = tree.query_ball_point(points[start:start + 20000], support)
        for offset, items in enumerate(lists):
            q = np.linalg.norm(positions[items] - points[start + offset], axis=1) / support
            weight = np.where(q < 1.0, (1.0 - q) ** 6 * (35.0 * q * q + 18.0 * q + 3.0), 0.0)
            out[start + offset] = normalization * float((volumes[items] * weight).sum())
    return out


def command_support(arguments) -> int:
    """The walls' support sum_j V_j W at SUPPORT_HEIGHT dx above each sphere: (1) a (theta, phi) map of the two caps
    of the inner sphere, (2) the lowest spots of the whole inner and outer spheres (Fibonacci points, dx / 4 apart),
    (3) its value under every fast particle of the stored slabs (all runs at R1 / h = 10), (4) the first-layer fluid's
    distance against the support under it (the rerun's caps, t >= 3 s)."""
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    p = summary_of("r10_re1")["parameters"]
    spacing, support = p["spacing"], p["support"]
    with np.load(OUT_ROOT / RERUN / "pole_walls.npz") as archive:
        positions = archive["positions"].astype(np.float64)
        volumes = archive["volumes"].astype(np.float64)
        bodies = archive["body_ids"]
    surface = inner_surface()
    inner_radius = float(np.linalg.norm(surface.vertices, axis=1).max())       # the icosphere's vertices (equal volume)
    outer_radius = inner_radius / INNER * OUTER
    spheres = {"inner": (inner_radius, bodies == 1, +1.0), "outer": (outer_radius, bodies == 0, -1.0)}
    trees = {name: cKDTree(positions[chosen]) for name, (_, chosen, _) in spheres.items()}
    out = {"height_over_dx": SUPPORT_HEIGHT}
    # (2) the whole spheres
    spot_rows = []
    for name, (radius, chosen, sign) in spheres.items():
        count = int(4.0 * math.pi * radius ** 2 / (spacing / 4.0) ** 2)
        index = np.arange(count) + 0.5
        z = 1.0 - 2.0 * index / count
        azimuth = math.pi * (1.0 + math.sqrt(5.0)) * index
        unit = np.column_stack([np.sqrt(1.0 - z * z) * np.cos(azimuth), np.sqrt(1.0 - z * z) * np.sin(azimuth), z])
        points = unit * (radius + sign * SUPPORT_HEIGHT * spacing)
        values = wall_support(trees[name], positions[chosen], volumes[chosen], points, support)
        median = float(np.median(values))
        out[name] = {"points": count, "median": median, "percentile_1": float(np.percentile(values, 1)),
                     "minimum": float(values.min()), "maximum": float(values.max())}
        picked = []
        for candidate in np.argsort(values):
            if all(np.linalg.norm(points[candidate] - points[other]) > 2.0 * spacing for other in picked):
                picked.append(int(candidate))
            if len(picked) >= arguments.spots:
                break
        for rank, candidate in enumerate(picked):
            spot_rows.append([name, rank + 1, float(np.degrees(np.arccos(unit[candidate, 2]))),
                              float(np.degrees(np.arctan2(unit[candidate, 1], unit[candidate, 0]))),
                              float(values[candidate]), 100.0 * (float(values[candidate]) / median - 1.0),
                              100.0 * float((values < values[candidate]).mean())])
        spheres[name] = (radius, chosen, sign, median)
    first = write_table(POLE / "support_low_spots.csv", ["sphere", "rank", "theta_deg", "phi_deg", "support",
                                                          "percent_of_median", "percentile"], spot_rows,
                        f"the walls' support sum_j V_j W (Wendland C4, h, normalized) at {SUPPORT_HEIGHT:g} dx above each "
                        f"sphere (into the fluid), Fibonacci points dx/4 apart: the {arguments.spots} lowest spots "
                        f"(at least 2 dx apart) of each sphere; the walls of r10_re1 as loaded")
    # (1) the two caps of the inner sphere
    radius, chosen, sign, median = spheres["inner"]
    map_rows = []
    for pole, pole_sign in (("N", 1.0), ("S", -1.0)):
        theta, phi = np.meshgrid(np.radians(np.linspace(0.05, CAP_DEGREES, 60)), np.radians(np.arange(-180.0, 180.0, 2.0)),
                                 indexing="ij")
        height = radius + SUPPORT_HEIGHT * spacing
        points = np.column_stack([(height * np.sin(theta) * np.cos(phi)).ravel(),
                                  (height * np.sin(theta) * np.sin(phi)).ravel(),
                                  (pole_sign * height * np.cos(theta)).ravel()])
        values = wall_support(trees["inner"], positions[chosen], volumes[chosen], points, support)
        lowest = int(np.argmin(values))
        out[f"cap_{pole}"] = {"median": float(np.median(values)), "minimum": float(values.min()),
                              "minimum_angle_to_axis_deg": float(np.degrees(theta.ravel()[lowest])),
                              "minimum_phi_deg": float(np.degrees(phi.ravel()[lowest])),
                              "minimum_percent_of_sphere_median": 100.0 * (float(values.min()) / median - 1.0)}
        map_rows += [[pole, float(np.degrees(a)), float(np.degrees(b)), float(v)]
                     for a, b, v in zip(theta.ravel(), phi.ravel(), values)]
    second = write_table(POLE / "support_caps_map.csv", ["pole", "angle_to_axis_deg", "phi_deg", "support"], map_rows,
                         f"the inner sphere's wall support (as support_low_spots.csv) at {SUPPORT_HEIGHT:g} dx above it, "
                         f"on a (angle to the axis, phi) grid over the two caps; the sphere's median {median:.6f}")
    # (3) under the fast particles of the slabs
    fast_rows = []
    for run in arguments.runs.split(","):
        with np.load(OUT_ROOT / run / "slabs.npz") as archive:
            for index, time_value in enumerate(archive["times"]):
                sample = archive[f"positions_{index:03d}"].astype(np.float64)
                speed = np.linalg.norm(archive[f"velocities_{index:03d}"].astype(np.float64), axis=1)
                for row in np.flatnonzero(speed > FAST_SPEED):
                    point_radius = float(np.linalg.norm(sample[row]))
                    name = "inner" if point_radius < 0.5 * (INNER + OUTER) else "outer"
                    sphere_radius, sphere_rows, sphere_sign, sphere_median = spheres[name]
                    foot = sample[row] / point_radius * (sphere_radius + sphere_sign * SUPPORT_HEIGHT * spacing)
                    value = float(wall_support(trees[name], positions[sphere_rows], volumes[sphere_rows], foot[None],
                                               support)[0])
                    distance = (point_radius - sphere_radius) / spacing * sphere_sign
                    fast_rows.append([run, float(time_value), name, float(np.degrees(np.arccos(sample[row, 2] / point_radius))),
                                      float(np.degrees(np.arctan2(sample[row, 1], sample[row, 0]))), distance,
                                      float(speed[row]), value, 100.0 * (value / sphere_median - 1.0)])
    third = write_table(POLE / "support_under_fast_particles.csv",
                        ["run", "time", "sphere", "theta_deg", "phi_deg", "distance_over_dx", "speed", "support",
                         "percent_of_median"], fast_rows,
                        f"every fluid particle faster than {FAST_SPEED:g} m/s in the stored slabs (|y| < h) of the runs "
                        f"{arguments.runs}: the wall support at {SUPPORT_HEIGHT:g} dx above the sphere under it "
                        f"(distance = to the sphere of the mesh's vertex radius)")
    # (4) the first fluid layer against the support under it
    distances, supports = [], []
    with np.load(OUT_ROOT / RERUN / "poles.npz") as archive:
        for index, time_value in enumerate(archive["times"]):
            if time_value < 3.0:
                continue
            sample = archive[f"positions_{index:03d}"].astype(np.float64)
            distance = surface.signed_distance(sample) / spacing
            first_layer = distance < 0.6
            angle = np.degrees(np.arctan2(np.hypot(sample[:, 0], sample[:, 1]), np.abs(sample[:, 2])))
            first_layer &= angle < CAP_DEGREES + 2.0
            foot = sample[first_layer] / np.linalg.norm(sample[first_layer], axis=1)[:, None] \
                * (radius + SUPPORT_HEIGHT * spacing)
            supports += list(wall_support(trees["inner"], positions[chosen], volumes[chosen], foot, support))
            distances += list(distance[first_layer])
    distances, supports = np.array(distances), np.array(supports)
    correlation, p_value = spearmanr(supports, distances)
    edges = np.percentile(supports, [0, 1, 5, 25, 50, 75, 100])
    band_rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        chosen_rows = (supports >= low) & (supports <= high)
        band_rows.append([float(low), float(high), int(chosen_rows.sum()), float(np.median(distances[chosen_rows])),
                          float(np.percentile(distances[chosen_rows], 5))])
    fourth = write_table(POLE / "first_layer_vs_support.csv",
                         ["support_low", "support_high", "particle_samples", "distance_median_over_dx",
                          "distance_5th_percentile_over_dx"], band_rows,
                         f"{RERUN}: the fluid within {CAP_DEGREES + 2.0:g} deg of the axis and 0.6 dx of the inner mesh "
                         f"(the first layer), samples t >= 3 s, in bands of the wall support under it (percentiles 0, "
                         f"1, 5, 25, 50, 75, 100); Spearman rank correlation {correlation:.3f}")
    out["first_layer"] = {"particle_samples": int(distances.size), "spearman": float(correlation),
                          "p_value": float(p_value)}
    (POLE / "support_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"[pole] support: {first}; {second}; {third} ({len(fast_rows)} rows); {fourth}; {json.dumps(out)}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- field

FIELD_NODES = 401


def command_field(arguments) -> int:
    """The meridional field again (as spherical_couette.py export: linear MLS of the stored slab samples, averaged)
    with the time-averaged Cartesian components kept; plus, at the nodes of the north and south caps, the same field
    without the fast particles (meridional speed > arguments.without x Omega R1 in that sample)."""
    for run in arguments.runs.split(","):
        summary = summary_of(run)
        p = summary["parameters"]
        spacing, support, omega = p["spacing"], p["support"], p["omega"]
        scale = omega * INNER
        coordinate = np.linspace(-OUTER, OUTER, FIELD_NODES)
        grid_x, grid_z = np.meshgrid(coordinate, coordinate)
        radius = np.hypot(grid_x, grid_z)
        reach = (radius > INNER - support) & (radius < OUTER + support)
        nodes = np.column_stack([grid_x[reach], np.zeros(int(reach.sum())), grid_z[reach]])
        node_angle = np.degrees(np.arctan2(np.abs(nodes[:, 0]), np.abs(nodes[:, 2])))
        node_radius = np.linalg.norm(nodes, axis=1)
        cap_nodes = (node_angle < CAP_DEGREES) & (node_radius < INNER + CAP_DEPTH * spacing)
        sums, counts = np.zeros((nodes.shape[0], 3)), np.zeros(nodes.shape[0])
        cap_sums, cap_counts = np.zeros((int(cap_nodes.sum()), 3)), np.zeros(int(cap_nodes.sum()))
        removed = []
        began = time.time()
        with np.load(OUT_ROOT / run / "slabs.npz") as archive:
            times = archive["times"]
            for index in range(len(times)):
                positions = archive[f"positions_{index:03d}"].astype(np.float64)
                velocities = archive[f"velocities_{index:03d}"].astype(np.float64)
                volumes = archive[f"volumes_{index:03d}"].astype(np.float64)
                interpolated = np.full((nodes.shape[0], 3), np.nan)
                for chunk in range(0, nodes.shape[0], 20000):
                    interpolated[chunk:chunk + 20000] = linear_mls(positions, volumes, velocities,
                                                                   nodes[chunk:chunk + 20000], support)
                finite = np.isfinite(interpolated).all(axis=1)
                sums[finite] += interpolated[finite]
                counts[finite] += 1
                s = spherical(positions, velocities, omega)
                keep = s["v_meridional"] / scale <= arguments.without
                removed.append(int((~keep).sum()))
                cap_values = linear_mls(positions[keep], volumes[keep], velocities[keep], nodes[cap_nodes], support)
                finite = np.isfinite(cap_values).all(axis=1)
                cap_sums[finite] += cap_values[finite]
                cap_counts[finite] += 1
        components = np.full((FIELD_NODES, FIELD_NODES, 3), np.nan)
        with np.errstate(invalid="ignore"):
            components[reach] = sums / counts[:, None]
            cap_components = cap_sums / cap_counts[:, None]
        valid = (radius >= INNER + spacing / 2.0) & (radius <= OUTER - spacing / 2.0)
        v_phi = np.sign(grid_x) * components[:, :, 1]
        v_meridional = np.hypot(components[:, :, 0], components[:, :, 2])
        # v_r and v_theta on the plane (theta from +z; on y = 0 the unit vectors are in the x-z plane)
        theta = np.arctan2(np.abs(grid_x), grid_z)
        sign = np.sign(grid_x)
        v_r = (components[:, :, 0] * grid_x + components[:, :, 2] * grid_z) / np.maximum(radius, 1e-300)
        v_theta = sign * components[:, :, 0] * np.cos(theta) - components[:, :, 2] * np.sin(theta)
        np.savez_compressed(
            POLE / f"meridional_components_{run}.npz", x=coordinate.astype(np.float32), z=coordinate.astype(np.float32),
            v_x=components[:, :, 0].astype(np.float32), v_y=components[:, :, 1].astype(np.float32),
            v_z=components[:, :, 2].astype(np.float32), v_r=v_r.astype(np.float32), v_theta=v_theta.astype(np.float32),
            v_phi=v_phi.astype(np.float32), v_meridional=v_meridional.astype(np.float32), valid=valid,
            description=np.array(
                f"spherical Couette {run}: the x-z plane (y = 0), index [j, i] = (z_j, x_i), metres, m/s; v_x, v_y, v_z "
                f"= the time average of the linear MLS (Wendland C4, support h = {support:g}, fluid only) of the fluid "
                f"in |y| < h, every stored slab sample ({len(times)}, t = {times[0]:g}-{times[-1]:g} s: the run kept "
                f"every other sample of the window); v_r, v_theta (theta from +z), v_phi = sign(x) v_y, "
                f"v_meridional = |(v_x, v_z)| from them; valid = R1 + dx/2 <= r <= R2 - dx/2"))
        # the cap nodes: with and without the fast particles
        rows = []
        cap_index = np.flatnonzero(reach.reshape(-1))[cap_nodes]
        full = components.reshape(-1, 3)[cap_index]
        for k, node in enumerate(nodes[cap_nodes]):
            node_r = float(np.linalg.norm(node))
            if node_r < INNER + spacing / 2.0:
                continue
            node_theta = math.atan2(abs(node[0]), node[2])
            unit_r = node / node_r
            unit_theta = np.array([math.copysign(1.0, node[0]) * math.cos(node_theta), 0.0, -math.sin(node_theta)])
            rows.append(["N" if node[2] > 0 else "S", node[0], node[2], (node_r - INNER) / spacing,
                         float(np.degrees(math.atan2(abs(node[0]), abs(node[2])))),
                         float(full[k] @ unit_r / scale), float(full[k] @ unit_theta / scale),
                         float(math.hypot(full[k][0], full[k][2]) / scale),
                         float(cap_components[k] @ unit_r / scale), float(cap_components[k] @ unit_theta / scale),
                         float(math.hypot(cap_components[k][0], cap_components[k][2]) / scale)])
        target = write_table(POLE / f"field_caps_{run}.csv",
                             ["pole", "x", "z", "depth_over_dx", "angle_to_axis_deg", "v_r_over_omega_R1",
                              "v_theta_over_omega_R1", "v_meridional_over_omega_R1", "without_fast_v_r_over_omega_R1",
                              "without_fast_v_theta_over_omega_R1", "without_fast_v_meridional_over_omega_R1"], rows,
                             f"spherical Couette {run}: the field's nodes (y = 0) within {CAP_DEGREES:g} deg of the axis "
                             f"and dx/2..{CAP_DEPTH:g} dx from R1 (over the radius R1), time-averaged MLS of the "
                             f"{len(times)} slab samples; without_fast = the same with the particles whose meridional "
                             f"speed exceeds {arguments.without:g} Omega R1 left out of that sample "
                             f"({sum(removed)} particle-samples left out: {removed})")
        print(f"[pole] field {run}: {time.time() - began:.0f} s -> {POLE / f'meridional_components_{run}.npz'}; "
              f"{target}; left out per sample {removed}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("intervals")
    window = sub.add_parser("window")
    window.add_argument("--runs", default="r10_re1,r10_re1_k2")
    sub.add_parser("walls")
    sub.add_parser("early")
    support = sub.add_parser("support")
    support.add_argument("--runs", default="r10_re1,r10_re1_k2,r10_re0p25,r10_re0p25_c2p5,r10_re0p25_t70p5")
    support.add_argument("--spots", type=int, default=40)
    field = sub.add_parser("field")
    field.add_argument("--runs", default="r10_re1,r10_re1_k2")
    field.add_argument("--without", type=float, default=0.05,
                       help="the cap nodes again without the particles faster than this x Omega R1 (meridional)")
    arguments = parser.parse_args()
    return {"intervals": command_intervals, "window": command_window, "walls": command_walls, "early": command_early,
            "support": command_support, "field": command_field}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
