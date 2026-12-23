"""
spherical_couette.py - thesis 5.6: Couette flow between two concentric spheres in 3-D, the region given by two triangle
meshes only (no analytic primitive): the inner sphere R1 = 0.5 turns about z at Omega, the outer R2 = 2 R1 is at rest.
The Stokes solution (Re -> 0):
    v_phi(r, theta) = Omega R1^3 (R2^3 / r^2 - r) sin(theta) / (R2^3 - R1^3),   the other components 0,
    torque on the inner sphere  T = 8 pi mu Omega R1^3 R2^3 / (R2^3 - R1^3).

    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette cases
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette check --run r5_re1       # the loader items
    V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
        .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run r10_re1 --device 1 --uuid ...
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run r10_re1
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish

cases: the meshes (mesh_shapes.sphere_3d: an icosphere, no edge longer than dx, vertices scaled so that the mesh
encloses the sphere's volume - phase 2's "equal volume" mesh) and case.yaml of every run under
cases/general_geometry/spherical_couette_r<R1/h>[_re<Re>]: geometry.mesh.files = outer.obj (fluid inside, body 0) and
inner.obj (fluid outside: the loader reverses it; body 1 = the turning body, angular velocity (0, 0, Omega) about the
origin); the loader's mesh defaults (layered walls, poisson + per-layer relaxation, flush fluid + relaxation, crossing
unified); the numerics of table 5.2, no volume constraint. OBJ files are not tracked: `cases` writes them again.

run: the production chain (chain_runner.run_chain), from rest; at every defrag boundary (a sample) the fluid is read
back. Per interval of INTERVAL_VISCOUS viscous times ((R2 - R1)^2 / nu), sums of:
  - the axisymmetric bins (rho, z) of dx x dx: count, sum v_phi, sum of the exact value at each particle, its square,
    sum v_rho, sum v_z;
  - per particle: (v_phi - exact)^2, exact^2, v_rho^2 + v_z^2 (instantaneous, particle noise included);
  - the torque fits' normal equations: (1) phase 2's rotating-sphere measure (rotor_run.py): the fluid in the shell
    R1 < r < R1 + 2 h, v_phi = a rho + b rho / r^3, T = 8 pi mu b; (2) the profile fit: every particle's angular
    velocity omega = v_phi / (r sin theta) = A + B / r^3 over the fluid with rho >= 2 h (off the axis), T = 8 pi mu B;
  - the profiles' bins (Delta x / 2 in r): equator |z| < h, the cone theta = 45 deg (z > 0, distance to the cone < h);
  - kinetic energy, counters, the smallest distance of the fluid to each sphere.
The steady test (as the Taylor-Couette long runs, claude/thesis_check_report.md 3.11): e of every interval (the binned
error below); steady from the start of the earliest interval after which every next interval changes e by less than
5 %; the run stops at the end of an interval once t >= MIN_VISCOUS viscous times and the last pair passes (at most
MAX_VISCOUS). The window = the steady intervals. In the window the fluid in |y| < h (the meridional slab) of every
sample is kept for the field.
Errors: e (vphi_error) = sqrt(sum_b N_b (<v_phi>_b - <exact>_b)^2 / sum_b N_b <exact^2>_b) over the (rho, z) bins of the
window (the Taylor-Couette definition: each bin's mean against the exact value averaged over the bin's particles,
relative to the exact field's rms over the particles); vmerid_rms = sqrt(sum_b N_b (<v_rho>_b^2 + <v_z>_b^2) /
sum_b N_b) / (Omega R1); the per-particle versions are kept as *_particles.

export: profiles/<run>_{equator,theta45}.csv and field/meridional_<run>.npz (x-z plane, 401^2: linear MLS of every
window sample's slab, averaged; v_phi and the meridional speed, the exact v_phi, valid = R1 + dx/2 <= r <= R2 - dx/2).
finish: runs.csv, history_<run>.csv, README tables (logs -> claude/thesis_data/ch5_spherical_couette).

Counter-rotating spheres (2026-12-23 brief, thesis 5.6.2; runs cr_*): the outer sphere turns too (OUTER_OMEGA, body 0),
Stokes: omega(r) = A + B / r^3, B = (Omega_1 - Omega_2) R1^3 R2^3 / (R2^3 - R1^3), A = Omega_1 - B / R1^3, torque 8 pi mu B.
For these runs only: every velocity statistic uses the time-centred velocity v_n = v_(n-1/2) + a_n dt / 2 at the
sample's positions (the stored v_(n-1/2) carries v_phi^2 dt / (2 rho) in v_rho there); the (rho, z) bins also sum
v_rho v_phi, v_z v_phi, the particles' own rho and z and the half kick's radial part; the window's samples are summed in
8 azimuthal sectors as well (sectors.npz, two halves). Analysis: spherical_couette_counter.py.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import pathlib
import shutil
import sys
import time
import zipfile

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.run_log import LoggedRun                                      # noqa: E402

CASE_ROOT = REPOSITORY_ROOT / "cases" / "general_geometry"
OUT_ROOT = REPOSITORY_ROOT / os.environ.get("SPHERICAL_COUETTE_OUT_ROOT", "logs/spherical_couette")
DATA = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch5_spherical_couette"
INNER, OUTER = 0.5, 1.0
DENSITY = 1000.0
SPEED_OF_SOUND = 10.0
CFL = 0.15
SUPPORT_SPACINGS = 4
INTERVAL_VISCOUS = 2.0          # an interval = 2 viscous times (the Taylor-Couette long runs: 20 time units = 2 of theirs)
MIN_VISCOUS = 10.0
MAX_VISCOUS = 30.0
STEADY_CHANGE = 0.05
# run -> (R1 / h, Omega, nu); Re = Omega R1 (R2 - R1) / nu
RUNS = {
    "r10_re1": (10, 0.2, 0.05),
    "r10_re0p25": (10, 0.05, 0.05),          # Re = 0.25 by Omega: dt, nu dt / dx^2 and the viscous time unchanged
    "r5_re1": (5, 0.2, 0.05),
    "r10_re0p25_c2p5": (10, 0.05, 0.05),     # (2026-12-08 follow-up) Re = 0.25 at the main run's Mach number
    # (2026-12-08 fast-particle brief) short runs with the defrag cadence 1001 (odd: a sample every 1001 steps):
    "r10_re1_d1001": (10, 0.2, 0.05),                # A: the main case otherwise
    "r10_re1_d1001_cfl0p075": (10, 0.2, 0.05),       # B: C_CFL 0.075, dt halved, nu dt / dx^2 = 0.12
    "r5_re1_d1001_c5": (5, 0.2, 0.05),               # B': R1 / h = 5 with c0 = 5: dt doubled, nu dt / dx^2 = 0.24
    "r10_re1_d1001_walls": (10, 0.2, 0.05),          # C: as A with the wall layers made again (WALL_VARIANT)
    # (2026-12-08 final brief, thesis 5.6.3) three levels at nu dt / dx^2 = 0.12, Re = 1, the main case otherwise
    "f20": (20, 0.2, 0.05),                          # dx 6.25e-3 m, dt 9.375e-5 s (C_CFL 0.0375)
    "f10": (10, 0.2, 0.05),                          # dx 1.25e-2 m, dt 3.75e-4 s (C_CFL 0.075)
    "f5": (5, 0.2, 0.05),                            # dx 2.5e-2 m, dt 1.5e-3 s (C_CFL 0.15, r5_re1's)
    # (2026-12-09 strain brief, spherical_couette_strain.py) the coarse levels at smaller time steps: the displacement of
    # one step against the float32 spacing of the position, at a fixed resolution
    "f5_dt4": (5, 0.2, 0.05),                        # dt 3.75e-4 s (F10's)
    "f5_dt16": (5, 0.2, 0.05),                       # dt 9.375e-5 s (F20's)
    "f10_dt4": (10, 0.2, 0.05),                      # dt 9.375e-5 s (F20's)
    # (2026-12-23 counter-rotating brief, thesis 5.6.2) the outer sphere turns too (OUTER_OMEGA): Munson & Joseph 1971
    # figure 7, Omega_1 R2^2 / nu = 500; the meshes, walls and fluid fill of f5 / f10 / f20, C_CFL 0.15 at every level
    "cr_f5": (5, 2.0, 0.004),                        # dt 1.5e-3 s, nu dt / dx^2 0.0096
    "cr_f10": (10, 2.0, 0.004),                      # dt 7.5e-4 s, 0.0192
    "cr_f20": (20, 2.0, 0.004),                      # dt 3.75e-4 s, 0.0384
}
# run -> the outer sphere's angular velocity Omega_2 about z (rad/s) where it turns (0 = at rest in every other run)
OUTER_OMEGA = {"cr_f5": -1.0, "cr_f10": -1.0, "cr_f20": -1.0}
# run -> (c0, C_CFL) where not (SPEED_OF_SOUND, CFL): c0 / 4 and CFL / 4 keep dt = CFL h / c0 = 7.5e-4 s and bring
# Omega R1 / c0 back to the main run's 0.01
SOUND = {"r10_re0p25_c2p5": (2.5, 0.0375), "r10_re1_d1001_cfl0p075": (SPEED_OF_SOUND, 0.075),
         "r5_re1_d1001_c5": (5.0, CFL), "f20": (SPEED_OF_SOUND, 0.0375), "f10": (SPEED_OF_SOUND, 0.075),
         "f5": (SPEED_OF_SOUND, CFL), "f5_dt4": (SPEED_OF_SOUND, CFL / 4.0), "f5_dt16": (SPEED_OF_SOUND, CFL / 16.0),
         "f10_dt4": (SPEED_OF_SOUND, 0.075 / 4.0)}
DEFRAG_CADENCE = 1000
# run -> how its wall layers are made where not the loader's own way (run C of the fast-particle brief): constants of
# utils/wall_layers_v7's relaxation, set for the time of this run's load only (wall_variant below; the module's
# values, the loader's defaults, are put back afterwards). max_iterations = layered_walls' argument.
WALL_VARIANT = {"r10_re1_d1001_walls": {"seeding": "fibonacci", "fibonacci_offset": 0.36, "LAYER_TOLERANCE": 0.0,
                                        "max_iterations": 30}}
# run -> the defrag cadence where not DEFRAG_CADENCE
# (f5: 500 steps = 0.75 s, the final brief's sample interval; the defrag order changes the round-off only)
CADENCE = {"r10_re1_d1001": 1001, "r10_re1_d1001_cfl0p075": 1001, "r5_re1_d1001_c5": 1001, "r10_re1_d1001_walls": 1001,
           "f5": 500,
           "cr_f5": 250, "cr_f10": 500}      # cr_*: a sample every 0.375 s at every level (cr_f20: 1000 steps)
MESH_DIRECTORY = {10: "spherical_couette_r10_re1", 5: "spherical_couette_r5_re1", 20: "spherical_couette_f20"}


def case_directory(run: str) -> pathlib.Path:
    return CASE_ROOT / f"spherical_couette_{run}"


def parameters(run: str) -> dict:
    ratio, omega, nu = RUNS[run]
    omega_outer = OUTER_OMEGA.get(run, 0.0)
    sound, cfl = SOUND.get(run, (SPEED_OF_SOUND, CFL))
    support = INNER / ratio
    spacing = support / SUPPORT_SPACINGS
    timestep = cfl * support / sound
    viscous_time = (OUTER - INNER) ** 2 / nu
    mu = DENSITY * nu
    outer = {} if not omega_outer else {
        "omega_outer": omega_outer, "stokes_a": stokes_constants(omega, omega_outer)[0],
        "stokes_b": stokes_constants(omega, omega_outer)[1], "reynolds_munson_joseph": omega * OUTER ** 2 / nu,
        "mach_outer": abs(omega_outer) * OUTER / sound}
    return {"run": run, "ratio": ratio, "omega": omega, "nu": nu, "mu": mu, "support": support, "spacing": spacing,
            "c0": sound, "cfl": cfl, "timestep": timestep, "viscous_time": viscous_time,
            "reynolds": omega * INNER * (OUTER - INNER) / nu, "mach": omega * INNER / sound,
            "viscous_number": nu * timestep / spacing ** 2,
            "torque_exact": 8.0 * math.pi * mu * (omega - omega_outer) * INNER ** 3 * OUTER ** 3
            / (OUTER ** 3 - INNER ** 3), **outer}


def stokes_constants(omega: float, omega_outer: float) -> tuple:
    """(A, B) of the Stokes solution omega(r) = A + B / r^3 between spheres turning at omega and omega_outer."""
    b = (omega - omega_outer) * INNER ** 3 * OUTER ** 3 / (OUTER ** 3 - INNER ** 3)
    return omega - b / INNER ** 3, b


def exact_vphi(radius: np.ndarray, sin_theta: np.ndarray, omega: float, omega_outer: float = 0.0) -> np.ndarray:
    if omega_outer:
        a, b = stokes_constants(omega, omega_outer)
        return radius * sin_theta * (a + b / radius ** 3)
    return omega * INNER ** 3 * (OUTER ** 3 / radius ** 2 - radius) * sin_theta / (OUTER ** 3 - INNER ** 3)


# ------------------------------------------------------------------------------------------------------------ cases

CASE_TEXT = """schema_version: 2

# {title}
# GENERATED by experiment/wall_crossing/spherical_couette.py cases ({provenance}): two concentric spheres,
# R1 = {inner} (turning about z at Omega = {omega} rad/s, body 1), R2 = {outer} ({outer_motion}), the region given by the two
# triangle meshes only ({mesh_directory}/outer.obj, inner.obj: icospheres, no edge longer than dx, vertices scaled so
# that each mesh encloses its sphere's volume). R1 / h = {ratio}, h = {support:g} = 4 dx, dx = {spacing:g};
# nu = {nu:g} m^2/s, Re = Omega R1 (R2 - R1) / nu = {reynolds:g}; c0 = {c0:g} m/s, CFL {cfl:g}: dt = {timestep:g} s,
# Mach Omega R1 / c0 = {mach:g}, nu dt / dx^2 = {viscous_number:.3f}. Numerics of table 5.2, no volume constraint;
# the walls, the fluid fill and the crossing are the loader's mesh defaults (keys not written).

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: 3
  h: {support!r}
  particle_radius: {radius!r}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {c0!r}
  power: 7
  cfl: {cfl!r}
  gravity: [0.0, 0.0, 0.0]

numerics:
  use_density_diffusion: true
  delta_coefficient: 0.1
  use_kcg_correction: true
  regularization:
    xi: 0.001
    det_threshold: 1.0e-4
    frobenius_max: 10.0
  epsilon_squared_factor: 0.0025
  use_pst: true
  pst_main: 0.1
  pst_anti: 0.0005
  defrag_enabled: true
  defrag_cadence: {cadence}
  defrag_order: prefix
  wall_boundary: crossing
  wall_crossing:
    geometry:
      mesh:
        files:
          - {{file: {mesh_prefix}outer.obj, fluid: inside, body: 0}}
          - {{file: {mesh_prefix}inner.obj, fluid: outside, body: 1}}
        use: region
      bodies:
        - {{{outer_body}}}
        - {{name: inner_sphere, velocity: [0.0, 0.0, 0.0], angular_velocity: [0.0, 0.0, {omega!r}], centre: [0.0, 0.0, 0.0]}}
      lattice_fill:
        fluid_material: couette_fluid
        wall_material: couette_wall
        extent: {{lower: [{low!r}, {low!r}, {low!r}], upper: [{high!r}, {high!r}, {high!r}]}}

capacities:
  pool_size: auto
  max_per_voxel: 128
  max_incoming: 32
  workgroup: 128

material_library: {material_prefix}materials.yaml

geometry:
  particles: []
"""

MATERIALS_TEXT = """# spherical Couette (thesis 5.6): kinematic viscosity nu = {nu:g} m^2/s
couette_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {nu!r}

couette_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {nu!r}
"""


def command_cases(arguments) -> int:
    from experiment.wall_crossing import mesh_shapes
    for run in RUNS:
        p = parameters(run)
        directory = case_directory(run)
        directory.mkdir(parents=True, exist_ok=True)
        mesh_directory = MESH_DIRECTORY[p["ratio"]]
        own_mesh = directory.name == mesh_directory
        turning_outer = "omega_outer" in p
        if own_mesh:
            for name, radius in (("outer.obj", OUTER), ("inner.obj", INNER)):
                path = directory / name
                if not path.exists() or arguments.force:
                    vertices, elements, groups = mesh_shapes.sphere_3d(radius, p["spacing"], equal_volume=True)
                    mesh_shapes.write_obj(path, vertices, elements, groups, 3)
                    edges = np.concatenate([np.linalg.norm(vertices[elements[:, k]] - vertices[elements[:, (k + 1) % 3]],
                                                           axis=1) for k in range(3)])
                    print(f"[spherical_couette] {path.relative_to(REPOSITORY_ROOT)}: {len(elements):,} triangles, "
                          f"edges {edges.min() / p['spacing']:.3f}-{edges.max() / p['spacing']:.3f} dx", flush=True)
            (directory / "materials.yaml").write_text(MATERIALS_TEXT.format(nu=p["nu"]), encoding="utf-8", newline="\n")
        prefix = "" if own_mesh else f"../{mesh_directory}/"
        if turning_outer:
            # the mesh of the level's directory, its own viscosity
            (directory / "materials.yaml").write_text(MATERIALS_TEXT.format(nu=p["nu"]), encoding="utf-8", newline="\n")
        reach = OUTER + 2.0 * p["support"]
        text = CASE_TEXT.format(
            title=f"spherical Couette, run {run}", inner=INNER, outer=OUTER, omega=p["omega"], mesh_directory=mesh_directory,
            ratio=p["ratio"], support=p["support"], spacing=p["spacing"], nu=p["nu"], reynolds=p["reynolds"],
            c0=p["c0"], cfl=p["cfl"], timestep=p["timestep"], mach=p["mach"], viscous_number=p["viscous_number"],
            radius=p["spacing"] / 2.0, mesh_prefix=prefix, material_prefix="" if turning_outer else prefix,
            low=-reach, high=reach, cadence=CADENCE.get(run, DEFRAG_CADENCE),
            provenance="thesis 5.6.2, counter-rotating, 2026-12-23" if turning_outer else "thesis 5.6, 2026-12-08",
            outer_motion=f"turning about z at {p['omega_outer']} rad/s, body 0" if turning_outer else "at rest",
            outer_body=("name: outer_sphere, velocity: [0.0, 0.0, 0.0], angular_velocity: [0.0, 0.0, "
                        f"{p['omega_outer']!r}], centre: [0.0, 0.0, 0.0]") if turning_outer
            else "name: fixed, velocity: [0.0, 0.0, 0.0]")
        (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
        print(f"[spherical_couette] {directory.relative_to(REPOSITORY_ROOT)}/case.yaml: dt {p['timestep']:g}, "
              f"nu dt/dx^2 {p['viscous_number']:.3f}, Mach {p['mach']:g}, Re {p['reynolds']:g}, viscous time "
              f"{p['viscous_time']:g} s, exact torque {p['torque_exact']:.6f}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------ check

def command_check(arguments) -> int:
    """The loader items of the brief: the inner mesh on a turning body (its walls' body row, v_w = Omega x x and the
    body table that gives a_w = Omega x (Omega x x) in the shader), and the two meshes as one region (normals out of the
    fluid on both: no fluid inside the inner sphere or outside the outer, the walls behind each surface)."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    p = parameters(arguments.run)
    if arguments.geometry_cache:
        # --geometry-cache PKL --geometry-run RUN (default off): the cache of a run with the same meshes, spacing and
        # numerics gives the walls, the signed-distance texture and the fluid fill (retarget_case)
        import pickle
        with open(arguments.geometry_cache, "rb") as handle:
            store_case(retarget_case(pickle.load(handle), arguments.geometry_run, arguments.run), arguments.run,
                       pathlib.Path(arguments.case_cache))
    # --case-cache (default off): the loaded case kept for the run that follows (load_case_cached)
    case = load_case_v7(case_directory(arguments.run) / "case.yaml") if not arguments.case_cache         else load_case_cached(arguments.run, case_directory(arguments.run) / "case.yaml", arguments.case_cache)[0]
    source = case.wall_source
    fluid = case.initial.positions.astype(np.float64)
    walls = source.positions.astype(np.float64)
    fluid_r = np.linalg.norm(fluid, axis=1)
    wall_r = np.linalg.norm(walls, axis=1)
    inner_walls = wall_r < 0.5 * (INNER + OUTER)
    omega_vector = np.array([0.0, 0.0, p["omega"]])
    omega_outer = p.get("omega_outer", 0.0)
    expected_velocity = np.where(inner_walls[:, None], np.cross(omega_vector, walls),
                                 np.cross(np.array([0.0, 0.0, omega_outer]), walls) if omega_outer else 0.0)
    bodies = np.asarray(source.bodies, dtype=np.float64)
    out = {"run": arguments.run, "fluid": int(fluid.shape[0]), "walls": int(walls.shape[0]),
           "walls_loaded": int(source.loaded_count), "fluid_expected_volume": (4.0 / 3.0) * math.pi
           * (OUTER ** 3 - INNER ** 3) / p["spacing"] ** 3,
           "fluid_radius_range": [float(fluid_r.min()), float(fluid_r.max())],
           "fluid_inside_inner_sphere": int((fluid_r < INNER).sum()), "fluid_outside_outer_sphere": int((fluid_r > OUTER).sum()),
           "inner_walls": int(inner_walls.sum()), "outer_walls": int((~inner_walls).sum()),
           "inner_wall_radius_range_over_dx": [float((INNER - wall_r[inner_walls].max()) / p["spacing"]),
                                               float((INNER - wall_r[inner_walls].min()) / p["spacing"])],
           "outer_wall_radius_range_over_dx": [float((wall_r[~inner_walls].min() - OUTER) / p["spacing"]),
                                               float((wall_r[~inner_walls].max() - OUTER) / p["spacing"])],
           "inner_wall_body_ids": sorted(int(value) for value in np.unique(source.body_ids[inner_walls])),
           "outer_wall_body_ids": sorted(int(value) for value in np.unique(source.body_ids[~inner_walls])),
           "wall_velocity_max_error": float(np.abs(source.velocities.astype(np.float64) - expected_velocity).max()),
           "body_table": bodies.tolist(),
           "body_table_meaning": "per row: V (xyz, 0), omega (xyz, 0), centre (xyz, 0), A (xyz, 0), alpha (xyz, 0); "
                                 "shader: a_w = A + alpha x (r - c) + omega x (omega x (r - c))"}
    if omega_outer:
        # both spheres turn: each sphere's walls against its own Omega x x, and the case's step and viscosity
        # (the loader stores the velocity of the surface point nearest to the wall particle, the point the pair terms
        # use: x = that point; against the particle's own place the difference is |Omega| times its depth)
        stored = source.velocities.astype(np.float64)
        surface = np.asarray(source.nearest_points, dtype=np.float64)
        surface_r = np.linalg.norm(surface, axis=1)
        for label, chosen, turning, radius in (("inner", inner_walls, p["omega"], INNER),
                                               ("outer", ~inner_walls, omega_outer, OUTER)):
            at_surface = np.cross(np.array([0.0, 0.0, turning]), surface[chosen])
            out[f"{label}_wall_velocity_max_error_at_surface_point"] = float(np.abs(stored[chosen] - at_surface).max())
            out[f"{label}_wall_velocity_max_error_at_particle"] = float(np.abs(stored[chosen] - expected_velocity[chosen]).max())
            out[f"{label}_wall_speed_max"] = float(np.linalg.norm(stored[chosen], axis=1).max())
            out[f"{label}_surface_point_radius_over_sphere"] = [float(surface_r[chosen].min() / radius),
                                                               float(surface_r[chosen].max() / radius)]
            # the sense of rotation: v . (e_z x x) / |e_z x x|^2 = the angular velocity each wall particle carries
            arm = np.column_stack([-surface[chosen, 1], surface[chosen, 0]])
            square = (arm ** 2).sum(axis=1)
            off_axis = square > (0.1 * radius) ** 2
            carried = (stored[chosen][:, :2] * arm).sum(axis=1)[off_axis] / square[off_axis]
            out[f"{label}_wall_angular_velocity_range"] = [float(carried.min()), float(carried.max())]
        out["omega_outer"] = omega_outer
        out["timestep"] = float(case.physics.timestep)
        out["viscosities"] = [float(material.viscosity) for material in case.materials]
        out["defrag_cadence"] = int(case.numerics.defrag_cadence)
    print(json.dumps(out, indent=1), flush=True)
    path = OUT_ROOT / "check"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{arguments.run}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return 0


# -------------------------------------------------------------------------------------------------------------- run

class Finished(Exception):
    """The steady test passed (or the time limit): the run ends at this sample."""


def centred_state_pieces(simulators: list, slab_cases: list, timestep: float, piece_rows: int):
    """hydrostatic.read_fluid_state_of_chain for the counter runs, in pieces of piece_rows pool rows, slab after slab
    (host memory: one slab's float32 read-back and one piece in float64 at a time), with the velocities at the step
    boundary the positions belong to, v_n = v_(n-1/2) + a_n dt / 2 (the leapfrog stores v_(n-1/2)), and "half_kick" =
    a_n dt / 2."""
    from experiment.v7.utils.case_v7 import KIND_FLUID
    for simulator, case in zip(simulators, slab_cases):
        raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure", "material",
                                                "acceleration"], density="stored")
        capacity = case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + case.capacities.own_pool_size)
        all_positions = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        all_velocities = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        all_densities = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
        all_accelerations = np.frombuffer(raw["acceleration"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        all_materials = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
        kinds = np.asarray([entry.kind for entry in case.materials])
        density_offset = float(simulator.stored_density_offset())
        for start in range(0, all_positions.shape[0], piece_rows):
            piece = slice(start, start + piece_rows)
            position, velocity, density = all_positions[piece], all_velocities[piece], all_densities[piece]
            alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
            if not alive.any():
                continue
            fluid = alive & (kinds[np.minimum(all_materials[piece], kinds.size - 1)] == KIND_FLUID)
            half_kick = 0.5 * timestep * all_accelerations[piece][fluid, 0:3].astype(np.float64)
            yield {"alive": int(alive.sum()), "positions": position[fluid, 0:3].astype(np.float64),
                   "velocities": velocity[fluid, 0:3].astype(np.float64) + half_kick, "half_kick": half_kick,
                   "masses": velocity[fluid, 3].astype(np.float64),
                   "densities": density[fluid, 0].astype(np.float64) + density_offset,
                   "pressures": density[fluid, 1].astype(np.float64)}
        del raw, all_positions, all_velocities, all_densities, all_accelerations, all_materials


def write_restart_state(path: pathlib.Path, simulators: list, expected_rows: int, entries: dict) -> None:
    """The restart state of every slab to the .npz at path: the same entries, byte for byte, as
    np.savez(path, **entries, slab<k>_<field>=...) with cavity_runner.read_restart_state (the alive own rows of the restart
    fields, the density as stored), but one field read back at a time and written in pieces of SAMPLE_ROWS rows, so that at
    most one field's device buffer is in host memory (R1/h = 20: 0.6 GiB instead of 4.5)."""
    def own_rows(simulator, name: str) -> np.ndarray:
        components, element_type = simulator.RESTART_FIELD_LAYOUT[name]
        raw = simulator.readback_buffers_batch([name], density="stored")[name]
        capacities = simulator.case.capacities
        pool, first = capacities.total_pool_capacity(), simulator.own_first_pid()
        values = np.frombuffer(raw, dtype=element_type)[:pool * components]
        if components > 1:
            values = values.reshape(pool, components)
        return values[first:first + capacities.own_pool_size]

    alive = [(own_rows(simulator, "velocity_mass")[:, 3] > 0) & (own_rows(simulator, "position_voxel_id")[:, 3] > 0.5)
             for simulator in simulators]
    rows = sum(int(mask.sum()) for mask in alive)
    if rows != expected_rows:
        raise RuntimeError(f"checkpoint: {rows} rows of {expected_rows}")
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for key, value in entries.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asanyarray(value))
        for number, (simulator, mask) in enumerate(zip(simulators, alive)):
            count = int(mask.sum())
            for name, (components, element_type) in simulator.RESTART_FIELD_LAYOUT.items():
                values = own_rows(simulator, name)
                with archive.open(f"slab{number}_{name}.npy", "w", force_zip64=True) as handle:
                    np.lib.format.write_array_header_1_0(handle, {
                        "descr": np.lib.format.dtype_to_descr(np.dtype(element_type)), "fortran_order": False,
                        "shape": (count, components) if components > 1 else (count,)})
                    for start in range(0, values.shape[0], SAMPLE_ROWS):
                        piece = slice(start, start + SAMPLE_ROWS)
                        handle.write(values[piece][mask[piece]].tobytes())
                del values


class RestartField:
    """One field of a saved restart state, the slabs' parts one after the other, in a file at path instead of in host memory
    (R1/h = 20: the merged state and the slabs' rows of it are 2 GiB each while they are uploaded). An array of rows as the
    index gives those rows, again as a file mapped read-only; any other index reads into memory."""

    def __init__(self, path: pathlib.Path, parts, rows: int):
        self.path, self.selections = path, 0
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(path, "wb") as handle:
            for number, part in enumerate(parts):
                if number == 0:
                    self.shape, self.dtype = (rows,) + part.shape[1:], part.dtype
                    self._header(handle, self.shape)
                handle.write(np.ascontiguousarray(part).tobytes())
                written += part.shape[0]
        if written != rows:
            raise SystemExit(f"the checkpoint's {path.stem} has {written} rows, not {rows}")

    def _header(self, handle, shape: tuple) -> None:
        np.lib.format.write_array_header_1_0(handle, {"descr": np.lib.format.dtype_to_descr(self.dtype),
                                                      "fortran_order": False, "shape": shape})

    def __getitem__(self, index):
        values = np.load(self.path, mmap_mode="r")
        if not (isinstance(index, np.ndarray) and index.ndim == 1 and index.dtype.kind in "iu"):
            return np.array(values[index])
        path = self.path.with_name(f"{self.path.stem}_rows{self.selections}.npy")
        self.selections += 1
        with open(path, "wb") as handle:
            self._header(handle, (index.size,) + self.shape[1:])
            for start in range(0, index.size, SAMPLE_ROWS):
                handle.write(np.array(values[index[start:start + SAMPLE_ROWS]]).tobytes())
        return np.load(path, mmap_mode="r")


class ReleasedArray:
    """Stands for a host array the bootstrap has uploaded: its shape. Reading the values raises."""

    def __init__(self, shape: tuple):
        self.shape = tuple(shape)

    def __array__(self, *_, **__):
        raise RuntimeError("this host array was released after the bootstrap")

    def __getitem__(self, _):
        raise RuntimeError("this host array was released after the bootstrap")


def release_initial_arrays(case, slab_cases: list) -> None:
    """The initial particles' host arrays (the case's and the slabs' copies) released, their shapes kept."""
    for holder in {id(item): item for item in [case.initial] + [slab.initial for slab in slab_cases]}.values():
        for field in ("positions", "velocities", "material_group"):
            setattr(holder, field, ReleasedArray(getattr(holder, field).shape))


def host_memory_record() -> dict:
    """This process' private bytes (now, and the peak so far) and the system's available commit and physical memory in
    GiB; empty where experiment/wall_crossing/host_memory.py cannot measure."""
    try:
        from experiment.wall_crossing import host_memory
        own, system = host_memory.process_memory(-1), host_memory.system_memory()
        return {"private_gib": own["private_gib"], "private_peak_gib": own["private_peak_gib"],
                "commit_available_gib": system["commit_available_gib"],
                "physical_available_gib": system["physical_available_gib"]}
    except Exception:
        return {}


def host_memory_text() -> str:
    record = host_memory_record()
    return "" if not record else (f"private {record['private_gib']:.2f} GiB (peak {record['private_peak_gib']:.2f}), commit "
                                  f"available {record['commit_available_gib']:.2f}, physical "
                                  f"{record['physical_available_gib']:.2f}")


class Accumulator:
    """The sums of one interval (or of a window: sum of intervals)."""

    FIELDS = ("bin_count", "bin_v", "bin_exact", "bin_exact2", "bin_vrho", "bin_vz",
              "equator_count", "equator_v", "equator_exact", "theta45_count", "theta45_v", "theta45_exact")

    # the counter-rotating runs' further columns: the products of the angular momentum flux, the particles' own (rho, z)
    # and a_rho dt / 2 (v_rho as stored = bin_vrho - bin_halfkick)
    COUNTER_FIELDS = ("bin_vrho_vphi", "bin_vz_vphi", "bin_rho", "bin_z", "bin_halfkick")

    def __init__(self, bins: int, profile_bins: int, counter: bool = False):
        self.arrays = {name: np.zeros(bins if name.startswith("bin_") else profile_bins)
                       for name in self.FIELDS + (self.COUNTER_FIELDS if counter else ())}
        self.scalars = {"samples": 0, "particles": 0, "sse": 0.0, "exact2": 0.0, "meridional2": 0.0, "energy": 0.0,
                        "shell_particles": 0, "fit_particles": 0, "wall_distance_inner_min": math.inf,
                        "wall_distance_outer_min": math.inf, "alive_min": None, "first_time": None, "last_time": None,
                        "gradient_fallbacks": 0, "correction_fallbacks": 0, "overflow": 0}
        self.shell_normal, self.shell_moment = np.zeros((2, 2)), np.zeros(2)
        self.fit_normal, self.fit_moment = np.zeros((2, 2)), np.zeros(2)

    def add(self, other: "Accumulator") -> None:
        for name in self.arrays:
            self.arrays[name] += other.arrays[name]
        for name in ("samples", "particles", "sse", "exact2", "meridional2", "energy", "shell_particles", "fit_particles"):
            self.scalars[name] += other.scalars[name]
        for name in ("wall_distance_inner_min", "wall_distance_outer_min"):
            self.scalars[name] = min(self.scalars[name], other.scalars[name])
        for name in ("gradient_fallbacks", "correction_fallbacks", "overflow"):
            self.scalars[name] = max(self.scalars[name], other.scalars[name])
        if other.scalars["alive_min"] is not None:
            self.scalars["alive_min"] = other.scalars["alive_min"] if self.scalars["alive_min"] is None \
                else min(self.scalars["alive_min"], other.scalars["alive_min"])
        if self.scalars["first_time"] is None:
            self.scalars["first_time"] = other.scalars["first_time"]
        self.scalars["last_time"] = other.scalars["last_time"]
        self.shell_normal += other.shell_normal
        self.shell_moment += other.shell_moment
        self.fit_normal += other.fit_normal
        self.fit_moment += other.fit_moment

    def measures(self, p: dict) -> dict:
        a, s = self.arrays, self.scalars
        count = a["bin_count"]
        used = count > 0
        mean_v = a["bin_v"][used] / count[used]
        mean_exact = a["bin_exact"][used] / count[used]
        mean_exact2 = a["bin_exact2"][used] / count[used]
        error = math.sqrt(float((count[used] * (mean_v - mean_exact) ** 2).sum() / (count[used] * mean_exact2).sum()))
        meridional = math.sqrt(float((((a["bin_vrho"][used] / count[used]) ** 2 + (a["bin_vz"][used] / count[used]) ** 2)
                                      * count[used]).sum() / count[used].sum())) / (p["omega"] * INNER)
        out = {"samples": s["samples"], "time_first": s["first_time"], "time_last": s["last_time"],
               "vphi_error": error, "vphi_error_particles": math.sqrt(s["sse"] / s["exact2"]),
               "vmerid_rms": meridional,
               "vmerid_rms_particles": math.sqrt(s["meridional2"] / max(s["particles"], 1)) / (p["omega"] * INNER),
               "kinetic_energy_mean": s["energy"] / max(s["samples"], 1),
               "wall_distance_inner_min_over_dx": s["wall_distance_inner_min"] / p["spacing"],
               "wall_distance_outer_min_over_dx": s["wall_distance_outer_min"] / p["spacing"],
               "alive_min": s["alive_min"], "gradient_fallbacks": s["gradient_fallbacks"],
               "correction_fallbacks": s["correction_fallbacks"], "overflow": s["overflow"]}
        for label, normal, moment in (("wall", self.shell_normal, self.shell_moment),
                                      ("fit", self.fit_normal, self.fit_moment)):
            try:
                coefficients = np.linalg.solve(normal, moment)
                torque = 8.0 * math.pi * p["mu"] * float(coefficients[1])
            except np.linalg.LinAlgError:
                torque = float("nan")
            out[f"torque_{label}"] = torque
            out[f"torque_{label}_deviation_percent"] = 100.0 * (torque / p["torque_exact"] - 1.0)
        return out

    def save(self, path: pathlib.Path) -> None:
        np.savez(path, **{f"array_{name}": value for name, value in self.arrays.items()},
                 shell_normal=self.shell_normal, shell_moment=self.shell_moment, fit_normal=self.fit_normal,
                 fit_moment=self.fit_moment, scalars=json.dumps(self.scalars))

    @classmethod
    def load(cls, path: pathlib.Path) -> "Accumulator":
        with np.load(path) as archive:
            names = [name for name in archive.files if name.startswith("array_")]
            bins = archive["array_bin_count"].size
            profile_bins = archive["array_equator_count"].size
            accumulator = cls(bins, profile_bins)
            for name in names:
                accumulator.arrays[name[len("array_"):]] = archive[name].copy()
            accumulator.shell_normal = archive["shell_normal"].copy()
            accumulator.shell_moment = archive["shell_moment"].copy()
            accumulator.fit_normal = archive["fit_normal"].copy()
            accumulator.fit_moment = archive["fit_moment"].copy()
            accumulator.scalars = json.loads(str(archive["scalars"]))
        return accumulator


def steady_start(errors: list) -> int | None:
    """The earliest interval k such that every following pair of intervals changes e by less than STEADY_CHANGE (at
    least one pair); None when the last pair does not pass."""
    if len(errors) < 2 or abs(errors[-1] / errors[-2] - 1.0) >= STEADY_CHANGE:
        return None
    start = len(errors) - 2
    while start > 0 and abs(errors[start] / errors[start - 1] - 1.0) < STEADY_CHANGE:
        start -= 1
    return start


POLE_DEPTH = 8.0                # --pole-cap: the fluid kept within this many dx of the inner sphere


def pole_cap_rows(positions: np.ndarray, p: dict, cap_degrees: float) -> np.ndarray:
    """The rows within cap_degrees of the z axis (either pole) and r < R1 + POLE_DEPTH dx."""
    radius = np.linalg.norm(positions, axis=1)
    angle = np.degrees(np.arctan2(np.hypot(positions[:, 0], positions[:, 1]), np.abs(positions[:, 2])))
    return (angle < cap_degrees) & (radius < INNER + POLE_DEPTH * p["spacing"])


def dump_pole_walls(case, p: dict, cap_degrees: float, path: pathlib.Path) -> None:
    """Every wall of the case as loaded (the record's fields and the decoded planes, the shader's view) to path."""
    from experiment.v7.utils import wall_planes_v7
    source = case.wall_source
    out = {"positions": np.asarray(source.positions, dtype=np.float32),
           "volumes": np.asarray(source.volumes, dtype=np.float32),
           "plane_ids": np.asarray(source.plane_ids, dtype=np.uint32),
           "body_ids": np.asarray(source.body_ids, dtype=np.uint32),
           "velocities": np.asarray(source.velocities, dtype=np.float32)}
    for name in ("mirror", "nearest_points", "fallback", "plane_words"):
        value = getattr(source, name, None)
        if value is not None:
            out[name] = np.asarray(value)
    if "plane_words" in out:
        decoded = wall_planes_v7.unpack_planes(out["plane_words"], out["plane_ids"], p["support"], 3)
        for key, value in decoded.items():
            out[f"decoded_{key}"] = np.asarray(value)
    np.savez_compressed(path, pole_cap_degrees=np.array(cap_degrees), support=np.array(p["support"]),
                        spacing=np.array(p["spacing"]), **out)
    print(f"[spherical_couette] --pole-cap: {source.count:,} walls -> {path}", flush=True)


FAST_HIGH = 0.2                 # m/s: the second count of --fast-speed
SAMPLE_ROWS = 1 << 20           # counter runs: the pool rows of one piece of a sample (centred_state_pieces)
FAST_HIGH_COUNTER = 2.0         # the same for the counter-rotating runs: 2 Omega_1 R1 again
SECTORS = 8                     # counter-rotating runs: azimuthal sectors of the window's sums
FAST_KEEP = 20000               # --fast-speed: at most this many fast particles kept per sample (the fastest)


def dump_signed_distance(case, path: pathlib.Path) -> None:
    """The signed-distance texture the pair pass samples for sigma_i (the loader's grid), for the trace's analysis."""
    grid = getattr(case.wall_source, "sdf", None)
    if grid is None:
        return
    np.savez_compressed(path, values=np.asarray(grid.values, dtype=np.float32), origin=np.asarray(grid.origin),
                        spacing=np.array(grid.spacing), layer_spacing=np.array(grid.layer_spacing),
                        refine=np.array(grid.refine), crossing=np.array(str(grid.crossing)))
    print(f"[spherical_couette] signed-distance texture {np.asarray(grid.values).shape} -> {path}", flush=True)


FIBONACCI_OFFSET = 0.5          # fibonacci_seeds: z_i = 1 - 2 (i + offset) / (N - 1 + 2 offset); 0.5 = equal areas


def fibonacci_seeds(region, lattice, sigma, rotation, corner, minimum_distance=None, seed=None, jitter=None,
                    return_candidates: bool = False) -> tuple:
    """In place of wall_layers_v7.poisson_seeds for the two concentric spheres (run C): layer k of each sphere =
    round(4 pi R_k^2 / dx^2) points of a Fibonacci set on the sphere of radius R_k = R1 - d_k (R2 + d_k), each layer's
    set turned by its own fixed rotation (the sets' two ends do not line up across the layers), projected onto the
    mesh's layer. The same returns as poisson_seeds (the area samples = the points themselves)."""
    from experiment.v7.utils.wall_layers_v7 import layer_depths
    spacing = region.spacing
    depths = layer_depths(spacing, region.support)
    positions, layers = [], []
    for k, depth in enumerate(depths):
        for sphere, radius in enumerate((INNER - depth, OUTER + depth)):
            count = int(round(4.0 * math.pi * radius ** 2 / spacing ** 2))
            index = np.arange(count)
            z = 1.0 - 2.0 * (index + FIBONACCI_OFFSET) / (count - 1.0 + 2.0 * FIBONACCI_OFFSET)
            azimuth = math.pi * (1.0 + math.sqrt(5.0)) * index
            ring = np.sqrt(np.maximum(1.0 - z * z, 0.0))
            unit = np.column_stack([ring * np.cos(azimuth), ring * np.sin(azimuth), z])
            first, second = math.radians(37.0 * k + 11.0 * sphere), math.radians(23.0 * k + 53.0 * sphere + 17.0)
            about_x = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(first), -math.sin(first)],
                                [0.0, math.sin(first), math.cos(first)]])
            about_y = np.array([[math.cos(second), 0.0, math.sin(second)], [0.0, 1.0, 0.0],
                                [-math.sin(second), 0.0, math.cos(second)]])
            positions.append(radius * unit @ (about_y @ about_x).T)
            layers.append(np.full(count, k, dtype=np.int64))
    positions, layers = np.concatenate(positions), np.concatenate(layers)
    projected = region.project_to_layer(positions, depths[layers], corner)
    if return_candidates:
        return projected, layers, int(projected.shape[0]), projected, layers, np.asarray(lattice)[:1]
    return projected, layers, int(projected.shape[0])


class wall_variant:
    """With-block: utils/wall_layers_v7's relaxation constants (LAYER_TOLERANCE, LAYER_CUTOFF, LAYER_GAIN, ...),
    layered_walls' max_iterations and the seeding ("seeding": "fibonacci" = fibonacci_seeds above in place of
    poisson_seeds) as `settings` gives them, for the loads inside the block; restored on exit. An empty `settings`
    changes nothing."""

    def __init__(self, settings: dict | None):
        self.settings = dict(settings or {})
        self.saved: dict = {}

    def __enter__(self):
        from experiment.v7.utils import wall_layers_v7
        for key, value in self.settings.items():
            if key == "max_iterations":
                original = wall_layers_v7.layered_walls
                self.saved["layered_walls"] = original

                def layered_walls(*positional, _original=original, _limit=int(value), **named):
                    named.setdefault("max_iterations", _limit)
                    return _original(*positional, **named)
                wall_layers_v7.layered_walls = layered_walls
            elif key == "seeding":
                if value != "fibonacci":
                    raise KeyError(f"wall variant seeding {value!r}")
                self.saved["poisson_seeds"] = wall_layers_v7.poisson_seeds
                wall_layers_v7.poisson_seeds = fibonacci_seeds
            elif key == "fibonacci_offset":
                self.offset = globals()["FIBONACCI_OFFSET"]
                globals()["FIBONACCI_OFFSET"] = float(value)
            else:
                if not hasattr(wall_layers_v7, key):
                    raise KeyError(f"wall_layers_v7 has no constant {key}")
                self.saved[key] = getattr(wall_layers_v7, key)
                setattr(wall_layers_v7, key, value)
        if self.settings:
            print(f"[spherical_couette] wall variant: {self.settings}", flush=True)
        return self

    def __exit__(self, *_):
        from experiment.v7.utils import wall_layers_v7
        for key, value in self.saved.items():
            setattr(wall_layers_v7, key, value)
        if hasattr(self, "offset"):
            globals()["FIBONACCI_OFFSET"] = self.offset
        return False


def mesh_triangles(ratio: int) -> int:
    """The triangles of the two meshes of a spacing (the OBJ files' face lines)."""
    total = 0
    for name in ("inner.obj", "outer.obj"):
        with open(CASE_ROOT / MESH_DIRECTORY[int(ratio)] / name, "rb") as handle:
            total += sum(1 for line in handle if line.startswith(b"f "))
    return total


def retarget_case(case, source_run: str, run: str):
    """The loaded case of source_run turned into the case of run, without loading again: allowed only where the two
    case.yaml are equal except for C_CFL, the defrag cadence, the bodies' turning and the viscosity (the walls, the
    signed-distance texture and the fluid fill depend on none of them). Every other key must be equal."""
    import yaml
    from experiment.v7.utils import wall_geometry_v7

    def comparable(name: str) -> tuple:
        directory = case_directory(name)
        content = yaml.safe_load((directory / "case.yaml").read_text(encoding="utf-8"))
        library = yaml.safe_load((directory / content.pop("material_library")).read_text(encoding="utf-8"))
        geometry = content["numerics"]["wall_crossing"]["geometry"]
        taken = {"cfl": content["physics"].pop("cfl"), "cadence": content["numerics"].pop("defrag_cadence"),
                 "bodies": geometry.pop("bodies"), "viscosity": {key: row.pop("viscosity") for key, row in library.items()}}
        for entry in geometry["mesh"]["files"]:
            entry["file"] = str((directory / entry["file"]).resolve())
        return content, library, taken
    old_content, old_library, _ = comparable(source_run)
    content, library, taken = comparable(run)
    if content != old_content or library != old_library or WALL_VARIANT.get(run) != WALL_VARIANT.get(source_run):
        raise SystemExit(f"{run} and {source_run} differ in more than C_CFL, the defrag cadence, the turning and nu")
    if len(set(taken["viscosity"].values())) != 1:
        raise SystemExit(f"{run}: the materials' viscosities differ")

    def complete(item):
        # a pickle of an older version lacks the fields its class has gained: their defaults
        for field in dataclasses.fields(item):
            if field.name not in vars(item):
                default = field.default if field.default is not dataclasses.MISSING else field.default_factory()
                object.__setattr__(item, field.name, default)
        return item
    crossing = complete(case.numerics.wall_crossing)
    geometry = complete(crossing.geometry)
    bodies = tuple(dataclasses.replace(complete(body), angular_velocity=tuple(
        float(value) for value in entry.get("angular_velocity", (0.0, 0.0, 0.0))))
        for body, entry in zip(geometry.bodies, taken["bodies"]))
    if len(bodies) != len(taken["bodies"]) or any(tuple(map(float, entry["velocity"])) != body.velocity
                                                  for body, entry in zip(bodies, taken["bodies"])):
        raise SystemExit(f"{run}: the bodies differ in more than their angular velocity")
    geometry = dataclasses.replace(geometry, bodies=bodies)
    case.numerics = dataclasses.replace(complete(case.numerics), defrag_cadence=int(taken["cadence"]),
                                        wall_crossing=dataclasses.replace(crossing, geometry=geometry))
    physics = complete(case.physics)
    case.physics = dataclasses.replace(physics, cfl_number=float(taken["cfl"]), timestep=float(taken["cfl"])
                                       * physics.smoothing_length / physics.speed_of_sound)
    viscosity = float(next(iter(taken["viscosity"].values())))
    case.materials = [dataclasses.replace(complete(material), viscosity=viscosity) for material in case.materials]
    complete(case.initial)
    source = complete(case.wall_source)
    source.bodies = wall_geometry_v7.body_table(geometry)
    source.velocities = wall_geometry_v7.body_velocity(geometry, source.body_ids, source.nearest_points).astype(np.float32)
    return complete(case)


def store_case(case, run: str, cache_path: pathlib.Path) -> None:
    """case as run's cache, in the form load_case_cached takes."""
    import hashlib
    import pickle
    case_path = case_directory(run) / "case.yaml"
    temporary = cache_path.with_name(cache_path.name + ".partial")
    with open(temporary, "wb") as handle:
        pickle.dump(case, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, cache_path)
    cache_path.with_name(cache_path.name + ".json").write_text(json.dumps(
        {"run": run, "case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
         "wall_variant": WALL_VARIANT.get(run)}), encoding="utf-8", newline="\n")


def load_case_cached(run: str, case_path: pathlib.Path, cache: str) -> tuple:
    """(case, how): the loaded case; with cache (default off: '') a pickle of it, made at the first load and taken
    instead of loading as long as case.yaml's bytes and the run's wall variant are the ones it was made from."""
    import hashlib
    import pickle
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    key = {"run": run, "case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
           "wall_variant": WALL_VARIANT.get(run)}
    if cache:
        cache_path = pathlib.Path(cache)
        key_path = cache_path.with_name(cache_path.name + ".json")
        if cache_path.exists() and key_path.exists() and json.loads(key_path.read_text(encoding="utf-8")) == key:
            with open(cache_path, "rb") as handle:
                return pickle.load(handle), f"cache {cache_path.name}"
    with wall_variant(WALL_VARIANT.get(run)):
        case = load_case_v7(case_path)
    if cache:
        temporary = cache_path.with_name(cache_path.name + ".partial")
        with open(temporary, "wb") as handle:
            pickle.dump(case, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, cache_path)
        key_path.write_text(json.dumps(key), encoding="utf-8", newline="\n")
    return case, "loaded"


def run(arguments) -> int:
    import pickle
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.hydrostatic import read_fluid_state_of_chain

    p = parameters(arguments.run)
    devices = [int(item) for item in str(arguments.device).split(",")]
    name = arguments.name or (arguments.run if len(devices) == 1 else f"{arguments.run}_k{len(devices)}")
    out = OUT_ROOT / name
    (out / "intervals").mkdir(parents=True, exist_ok=True)
    case_path = case_directory(arguments.run) / "case.yaml"
    load_began = time.perf_counter()
    case, case_source = load_case_cached(arguments.run, case_path, arguments.case_cache)
    load_seconds = time.perf_counter() - load_began
    print(f"[spherical_couette] case: {case_source} in {load_seconds:.1f} s", flush=True)
    timestep = float(case.physics.timestep)
    if abs(timestep / p["timestep"] - 1.0) > 1e-6:
        raise SystemExit(f"the case's dt {timestep} is not the brief's {p['timestep']}")
    cadence = int(case.numerics.defrag_cadence)
    sample_steps = cadence
    if arguments.sample_time:
        # --sample-time (default off: every defrag boundary): a sample every this many seconds, a multiple of the cadence
        sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
        if abs(sample_steps * timestep / arguments.sample_time - 1.0) > 1e-6:
            raise SystemExit(f"--sample-time {arguments.sample_time} is not a multiple of the defrag cadence "
                             f"({cadence} steps = {cadence * timestep:g} s)")
    interval = INTERVAL_VISCOUS * p["viscous_time"]
    maximum_time = arguments.max_time if arguments.max_time else MAX_VISCOUS * p["viscous_time"]
    minimum_time = arguments.min_time if arguments.min_time is not None else MIN_VISCOUS * p["viscous_time"]
    interval = arguments.interval if arguments.interval else interval
    # --end-time (default off): run to this time whatever the steady test says (the test is still evaluated and
    # recorded); the sample at the end time closes the run as the steady stop does
    end_time = arguments.end_time if arguments.end_time else None
    if end_time is not None:
        maximum_time = end_time
        total_steps = int(math.ceil(maximum_time / timestep / sample_steps - 1e-6)) * sample_steps
    else:
        total_steps = int(math.ceil(maximum_time / timestep / sample_steps)) * sample_steps
    spacing, support, omega = p["spacing"], p["support"], p["omega"]
    omega_outer = p.get("omega_outer", 0.0)
    counter = bool(omega_outer)             # both spheres turn: v_n, the further bin columns, the sectors
    fast_high = FAST_HIGH_COUNTER if counter else FAST_HIGH
    if counter and (arguments.window_start is None or end_time is None):
        raise SystemExit("a counter-rotating run needs --end-time, --window-start and --interval (the steady test "
                         "counts in viscous times)")
    if counter and (arguments.pole_cap or arguments.trace_steps):
        raise SystemExit("a counter-rotating run takes its samples in pieces: no --pole-cap, no --trace-steps")
    if counter and case.wall_source.sdf is not None:
        # the loader's curvature arrays (six float64 grids, made again on demand); the solver takes the values only
        case.wall_source.sdf.__dict__.pop("_hessian", None)
    fluid_count = int(case.initial.positions.shape[0])
    wall_count = int(case.wall_source.count)
    rho_bins = int(math.ceil(OUTER / spacing))
    z_bins = 2 * rho_bins
    profile_width = spacing / 2.0
    profile_bins = int(round((OUTER - INNER) / profile_width))
    # counter runs: the window's samples in SECTORS azimuthal sectors, [half of the window, quantity, sector, bin]
    sector_names = ("count", "vphi", "exact", "vrho", "vz")
    sector_sums = np.zeros((2, len(sector_names), SECTORS, rho_bins * z_bins)) if counter else None
    sector_samples = np.zeros(2, dtype=np.int64)
    intervals: list = []
    slabs: list = []
    history: list = []
    clock = {"last_end": None, "stepping": 0.0, "stepped_steps": 0, "previous_step": None, "sampling": 0.0}
    # --pole-cap (default off; 2026-12-08 pole brief): the walls as loaded (every wall: the record's fields) and the fluid
    # of the two polar caps (angle to the z axis < pole_cap degrees, r < R1 + POLE_DEPTH dx) at t = 0 and at every sample
    pole_samples: list = []
    if arguments.pole_cap:
        dump_pole_walls(case, p, arguments.pole_cap, out / "pole_walls.npz")
        initial = case.initial.positions.astype(np.float64)
        chosen = pole_cap_rows(initial, p, arguments.pole_cap)
        pole_samples.append({"time": 0.0, "step": 0, "positions": initial[chosen].astype(np.float32),
                             "velocities": case.initial.velocities[chosen].astype(np.float32),
                             "densities": np.full(int(chosen.sum()), np.nan, np.float32),
                             "pressures": np.full(int(chosen.sum()), np.nan, np.float32),
                             "masses": np.full(int(chosen.sum()), np.nan, np.float32)})
    # --fast-speed (default off; 2026-12-08 fast-particle brief): at every sample the particle of the largest |v| and
    # of the largest meridional speed |(v_rho, v_z)|, the counts above --fast-speed and FAST_HIGH, the per-particle
    # meridional rms with and without the particles whose meridional speed exceeds --fast-speed, and those particles
    fast_rows: list = []
    fast_samples: list = []
    # --slab-files (default off): every slab sample to slab_samples/slab_<step>.npz when taken (the list keeps the file)
    slab_directory = out / "slab_samples"
    if arguments.slab_files:
        slab_directory.mkdir(exist_ok=True)
    # --checkpoint (default off): at the first sample of every interval the restart state of every slab (merged) and
    # everything the run has summed so far (checkpoint/state_<step>.npz, progress_<step>.pkl, latest.json); --resume
    # continues from the latest one
    checkpoint_directory = out / "checkpoint"
    restart_directory = out / "restart_state"      # only while a resumed run uploads its state (RestartField)
    restart = None
    resumed_from = []
    if arguments.resume or arguments.resume_from:
        # --resume-from NAME (default off): continue from the latest checkpoint of the run NAME, which is only read;
        # this run's own checkpoints, if any, go to its own directory
        source_directory = OUT_ROOT / arguments.resume_from / "checkpoint" if arguments.resume_from \
            else checkpoint_directory
        latest = json.loads((source_directory / "latest.json").read_text(encoding="utf-8"))
        start_step = int(latest["step"])
        with np.load(source_directory / f"state_{start_step:09d}.npz") as archive:
            # the slabs' parts (slab<k>_<field>) merged in slab order
            fields = sorted({key.split("_", 1)[1] for key in archive.files if key.startswith("slab")})
            parts = sorted({int(key.split("_", 1)[0][4:]) for key in archive.files if key.startswith("slab")})
            state = {field: RestartField(restart_directory / f"{field}.npy",
                                         (archive[f"slab{part}_{field}"] for part in parts), fluid_count)
                     for field in fields}
            stored_offset = float(archive["_stored_density_offset"])
            volume_constraint = {key: float(archive[key]) for key in archive.files
                                 if key.startswith("_volume_constraint_")} or None
            if int(archive["_step"]) != start_step:
                raise SystemExit(f"checkpoint state of step {int(archive['_step'])}, latest.json says {start_step}")
        with open(source_directory / f"progress_{start_step:09d}.pkl", "rb") as handle:
            progress = pickle.load(handle)
        if progress["step"] != start_step or state["position_voxel_id"].shape[0] != fluid_count:
            raise SystemExit("the checkpoint's progress or state does not match")
        intervals.extend(progress["intervals"])
        history.extend(progress["history"])
        slabs.extend(progress["slabs"])
        fast_rows.extend(progress["fast_rows"])
        fast_samples.extend(progress["fast_samples"])
        if arguments.resume_drop_open_interval:
            # --resume-drop-open-interval (default off): the checkpoint is taken at the first sample of an interval;
            # that sample is dropped, so a continuation under another switch starts the interval with its own samples
            if intervals and intervals[-1].scalars["samples"] == 1:
                intervals.pop()
            history[:] = [row for row in history if row["step"] != start_step]
            fast_rows[:] = [row for row in fast_rows if row["step"] != start_step]
            fast_samples[:] = [row for row in fast_samples if row.get("step") != start_step]
            slabs[:] = [slab for slab in slabs if slab.get("file") != f"slab_{start_step:09d}.npz"]
        if counter and progress.get("sector_sums") is not None:
            sector_sums[:] = progress["sector_sums"]
            sector_samples[:] = progress["sector_samples"]
        clock.update(progress["clock"])
        clock["last_end"] = None
        clock["previous_step"] = None
        resumed_from = progress.get("resumed_from", []) + [start_step]
        restart = {"state": state, "stored_offset": stored_offset, "step": start_step,
                   "volume_constraint": volume_constraint}
        print(f"[spherical_couette] resume from step {start_step} (t = {start_step * timestep:g} s), "
              f"{len(intervals)} intervals, {len(history)} samples so far", flush=True)

    def save_checkpoint(step: int, simulators: list) -> None:
        began = time.perf_counter()
        # every slab's part as it is (no merged copy), field by field (write_restart_state); the previous checkpoint is
        # removed only when latest.json names the new one, so a run stopped while writing still has it
        checkpoint_directory.mkdir(exist_ok=True)
        earlier = list(checkpoint_directory.glob("*_*.*"))
        temporary = checkpoint_directory / f"state_{step:09d}.partial.npz"
        write_restart_state(temporary, simulators, fluid_count,
                            {"_stored_density_offset": np.float64(simulators[0].stored_density_offset()),
                             "_step": np.int64(step), **simulators[0].volume_constraint_checkpoint_entries()})
        os.replace(temporary, checkpoint_directory / f"state_{step:09d}.npz")
        saved_clock = {key: clock[key] for key in ("stepping", "stepped_steps", "sampling", "checkpoint_seconds")}
        saved_clock["elapsed_before"] = clock["elapsed_before"] + (time.perf_counter() - clock["segment_start"])
        progress = {"step": step, "intervals": intervals, "history": history, "slabs": slabs, "fast_rows": fast_rows,
                    "fast_samples": fast_samples, "resumed_from": resumed_from, "clock": saved_clock,
                    "sector_sums": sector_sums, "sector_samples": sector_samples}
        temporary = checkpoint_directory / f"progress_{step:09d}.partial.pkl"
        with open(temporary, "wb") as handle:
            pickle.dump(progress, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, checkpoint_directory / f"progress_{step:09d}.pkl")
        (checkpoint_directory / "latest.json.partial").write_text(json.dumps({"step": step, "time": step * timestep}),
                                                                   encoding="utf-8", newline="\n")
        os.replace(checkpoint_directory / "latest.json.partial", checkpoint_directory / "latest.json")
        current = {f"state_{step:09d}.npz", f"progress_{step:09d}.pkl"}
        for old in earlier:
            if old.name not in current:
                old.unlink(missing_ok=True)
        clock["checkpoint_seconds"] += time.perf_counter() - began
        print(f"[spherical_couette] checkpoint at step {step} (t = {step * timestep:g} s) in "
              f"{time.perf_counter() - began:.1f} s", flush=True)
    clock.setdefault("elapsed_before", 0.0)
    clock.setdefault("checkpoint_seconds", 0.0)
    # --trace-steps (default off): the step-by-step read-back of spherical_couette_trace.py
    tracer = None
    if arguments.trace_steps:
        from experiment.wall_crossing.spherical_couette_trace import Tracer
        if len(devices) != 1:
            raise SystemExit("--trace-steps: one device")
        tracer = Tracer(out, timestep, spacing, support, arguments.trace_steps, arguments.trace_speed,
                        arguments.trace_events, cadence)
        if not arguments.pole_cap:
            dump_pole_walls(case, p, 0.0, out / "pole_walls.npz")
        dump_signed_distance(case, out / "signed_distance.npz")

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        began = time.perf_counter()
        if clock["last_end"] is not None:
            clock["stepping"] += began - clock["last_end"]
            clock["stepped_steps"] += step - clock["previous_step"]
        clock["previous_step"] = step
        now = step * timestep
        index = int(now / interval + 1e-9)
        # an interval ends at the first sample at or after its end: close the finished intervals first
        while len(intervals) <= index:
            intervals.append(Accumulator(rho_bins * z_bins, profile_bins, counter))
        statuses = [simulator.readback_global_status() for simulator in simulators]
        accumulator = intervals[index]
        a, s = accumulator.arrays, accumulator.scalars
        size = rho_bins * z_bins
        # the meridional slab |y| < h of every other sample (--slab-every) from the second interval on (the field)
        # (--slab-start T, default off: only the samples from T on)
        keep_slab = index >= 1 and (step // sample_steps) % arguments.slab_every == 0 \
            and (arguments.slab_start is None or now >= arguments.slab_start - 1e-6)
        in_window = counter and arguments.window_start - 1e-6 <= now < end_time - 1e-6
        half = 1 if in_window and now >= 0.5 * (arguments.window_start + end_time) - 1e-6 else 0
        alive, particles, energy, meridional2, speed_maximum, finite = 0, 0, 0.0, 0.0, 0.0, True
        inner_distance = outer_distance = math.inf
        fast_counts, fast_squares, slow_count, largest = np.zeros(4, dtype=np.int64), np.zeros(2), 0, {}
        fast_parts, slab_parts = [], []
        # the whole state at once; the counter runs take it in pieces of SAMPLE_ROWS rows
        for state in (centred_state_pieces(simulators, slab_cases, timestep, SAMPLE_ROWS) if counter
                      else iter([read_fluid_state_of_chain(simulators, slab_cases)])):
            positions = state["positions"].astype(np.float64)
            velocities = state["velocities"].astype(np.float64)
            masses = state["masses"]
            rho = np.hypot(positions[:, 0], positions[:, 1])
            radius = np.linalg.norm(positions, axis=1)
            safe_rho = np.maximum(rho, 1e-300)
            e_phi = np.column_stack([-positions[:, 1] / safe_rho, positions[:, 0] / safe_rho])
            v_phi = e_phi[:, 0] * velocities[:, 0] + e_phi[:, 1] * velocities[:, 1]
            v_rho = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / safe_rho
            v_z = velocities[:, 2]
            sin_theta = rho / radius
            exact = exact_vphi(radius, sin_theta, omega, omega_outer)
            rho_index = np.clip((rho / spacing).astype(np.int64), 0, rho_bins - 1)
            z_index = np.clip(((positions[:, 2] + OUTER) / spacing).astype(np.int64), 0, z_bins - 1)
            flat = rho_index * z_bins + z_index
            a["bin_count"] += np.bincount(flat, minlength=size)
            a["bin_v"] += np.bincount(flat, weights=v_phi, minlength=size)
            a["bin_exact"] += np.bincount(flat, weights=exact, minlength=size)
            a["bin_exact2"] += np.bincount(flat, weights=exact ** 2, minlength=size)
            a["bin_vrho"] += np.bincount(flat, weights=v_rho, minlength=size)
            a["bin_vz"] += np.bincount(flat, weights=v_z, minlength=size)
            if counter:
                a["bin_vrho_vphi"] += np.bincount(flat, weights=v_rho * v_phi, minlength=size)
                a["bin_vz_vphi"] += np.bincount(flat, weights=v_z * v_phi, minlength=size)
                a["bin_rho"] += np.bincount(flat, weights=rho, minlength=size)
                a["bin_z"] += np.bincount(flat, weights=positions[:, 2], minlength=size)
                a["bin_halfkick"] += np.bincount(flat, weights=(positions[:, 0] * state["half_kick"][:, 0]
                                                                + positions[:, 1] * state["half_kick"][:, 1]) / safe_rho,
                                                 minlength=size)
            if in_window:
                sector = np.floor((np.arctan2(positions[:, 1], positions[:, 0]) + math.pi)
                                  / (2.0 * math.pi / SECTORS)).astype(np.int64) % SECTORS
                sector_flat = sector * size + flat
                for column, weights in enumerate((None, v_phi, exact, v_rho, v_z)):
                    sector_sums[half, column] += np.bincount(sector_flat, weights=weights,
                                                             minlength=SECTORS * size).reshape(SECTORS, size)
            radial = np.clip(((radius - INNER) / profile_width).astype(np.int64), 0, profile_bins - 1)
            for label, chosen in (("equator", np.abs(positions[:, 2]) < support),
                                  ("theta45", (positions[:, 2] > 0.0) & (np.abs(positions[:, 2] - rho) / math.sqrt(2.0)
                                                                         < support))):
                a[f"{label}_count"] += np.bincount(radial[chosen], minlength=profile_bins)
                a[f"{label}_v"] += np.bincount(radial[chosen], weights=v_phi[chosen], minlength=profile_bins)
                a[f"{label}_exact"] += np.bincount(radial[chosen], weights=exact[chosen], minlength=profile_bins)
            particles += int(positions.shape[0])
            s["sse"] += float(((v_phi - exact) ** 2).sum())
            s["exact2"] += float((exact ** 2).sum())
            meridional2 += float((v_rho ** 2 + v_z ** 2).sum())
            energy += float(0.5 * (masses * (velocities ** 2).sum(axis=1)).sum())
            inner_distance = min(inner_distance, float((radius - INNER).min()))
            outer_distance = min(outer_distance, float((OUTER - radius).min()))
            alive += int(state["alive"])
            shell = (radius > INNER) & (radius < INNER + 2.0 * support)
            regressors = np.column_stack([rho[shell], rho[shell] / radius[shell] ** 3])
            accumulator.shell_normal += regressors.T @ regressors
            accumulator.shell_moment += regressors.T @ v_phi[shell]
            s["shell_particles"] += int(shell.sum())
            off_axis = rho >= 2.0 * support
            regressors = np.column_stack([np.ones(int(off_axis.sum())), 1.0 / radius[off_axis] ** 3])
            accumulator.fit_normal += regressors.T @ regressors
            accumulator.fit_moment += regressors.T @ (v_phi[off_axis] / rho[off_axis])
            s["fit_particles"] += int(off_axis.sum())
            speed = np.sqrt((velocities ** 2).sum(axis=1))
            speed_maximum = max(speed_maximum, float(speed.max()))
            finite = finite and bool(np.isfinite(velocities).all())
            if arguments.pole_cap:             # not with a counter run: the state is one piece here
                chosen = pole_cap_rows(positions, p, arguments.pole_cap)
                pole_samples.append({"time": now, "step": step, "positions": positions[chosen].astype(np.float32),
                                     "velocities": velocities[chosen].astype(np.float32),
                                     "densities": state["densities"][chosen].astype(np.float32),
                                     "pressures": state["pressures"][chosen].astype(np.float32),
                                     "masses": masses[chosen].astype(np.float32)})
            if arguments.fast_speed or tracer is not None:
                meridional = np.hypot(v_rho, v_z)
            if arguments.fast_speed:
                fast = meridional > arguments.fast_speed
                fast_counts += (int((speed > arguments.fast_speed).sum()), int((speed > fast_high).sum()),
                                int(fast.sum()), int((meridional > fast_high).sum()))
                fast_squares += (float((meridional ** 2).sum()), float((meridional[~fast] ** 2).sum()))
                slow_count += int((~fast).sum())
                for label, values in (("speed", speed), ("meridional", meridional)):
                    chosen_row = int(np.argmax(values))
                    if label not in largest or values[chosen_row] > largest[label][f"{label}_maximum"]:
                        entry = {f"{label}_maximum": float(values[chosen_row])}
                        for axis, axis_name in enumerate("xyz"):
                            entry[f"{label}_{axis_name}"] = float(positions[chosen_row, axis])
                        for axis, axis_name in enumerate("xyz"):
                            entry[f"{label}_v{axis_name}"] = float(velocities[chosen_row, axis])
                        entry[f"{label}_density"] = float(state["densities"][chosen_row])
                        entry[f"{label}_pressure"] = float(state["pressures"][chosen_row])
                        largest[label] = entry
                keep = np.flatnonzero(fast)
                fast_parts.append({"meridional": meridional[keep], "positions": positions[keep].astype(np.float32),
                                   "velocities": velocities[keep].astype(np.float32),
                                   "densities": state["densities"][keep].astype(np.float32),
                                   "pressures": state["pressures"][keep].astype(np.float32)})
            if tracer is not None:             # not with a counter run either
                tracer.consider(step, positions, velocities, meridional)
            if keep_slab:
                in_slab = np.abs(positions[:, 1]) < support
                slab_parts.append({"positions": positions[in_slab].astype(np.float32),
                                   "volumes": (masses[in_slab] / state["densities"][in_slab]).astype(np.float32),
                                   "velocities": velocities[in_slab].astype(np.float32),
                                   "densities": state["densities"][in_slab].astype(np.float32),
                                   "pressures": state["pressures"][in_slab].astype(np.float32)})
        if in_window:
            sector_samples[half] += 1
        s["samples"] += 1
        s["particles"] += particles
        s["meridional2"] += meridional2
        s["energy"] += energy
        s["wall_distance_inner_min"] = min(s["wall_distance_inner_min"], inner_distance)
        s["wall_distance_outer_min"] = min(s["wall_distance_outer_min"], outer_distance)
        s["alive_min"] = alive if s["alive_min"] is None else min(s["alive_min"], alive)
        gradient = int(sum(status.get("wall_crossing_gradient_fallback_count", 0) for status in statuses))
        correction = int(sum(status.get("correction_fallback_count", 0) for status in statuses))
        overflow = int(sum(value for status in statuses for key, value in status.items() if key.startswith("overflow_")))
        s["gradient_fallbacks"] = max(s["gradient_fallbacks"], gradient)
        s["correction_fallbacks"] = max(s["correction_fallbacks"], correction)
        s["overflow"] = max(s["overflow"], overflow)
        s["first_time"] = now if s["first_time"] is None else s["first_time"]
        s["last_time"] = now
        history.append({"step": step, "time": now, "alive": alive, "kinetic_energy": energy,
                        "speed_maximum": speed_maximum,
                        "wall_distance_inner_over_dx": inner_distance / spacing,
                        "wall_distance_outer_over_dx": outer_distance / spacing,
                        "gradient_fallbacks": gradient, "correction_fallbacks": correction, "overflow": overflow,
                        **({"meridional_rms_particles": math.sqrt(meridional2 / particles)} if counter else {})})
        if arguments.fast_speed:
            fast_rows.append({"step": step, "time": now, "particles": particles,
                              "count_speed_above_fast": int(fast_counts[0]), "count_speed_above_high": int(fast_counts[1]),
                              "count_meridional_above_fast": int(fast_counts[2]),
                              "count_meridional_above_high": int(fast_counts[3]),
                              "meridional_rms": float(np.sqrt(fast_squares[0] / particles)),
                              "meridional_rms_without_fast": float(np.sqrt(fast_squares[1] / max(slow_count, 1))),
                              **largest["speed"], **largest["meridional"]})
            kept = {key: np.concatenate([part[key] for part in fast_parts]) for key in fast_parts[0]}
            strongest = kept.pop("meridional")
            if strongest.size > FAST_KEEP:
                order = np.argsort(strongest)[-FAST_KEEP:]
                kept = {key: values[order] for key, values in kept.items()}
            fast_samples.append({"time": now, "step": step, **kept})
        if alive != fluid_count or not finite:
            raise RuntimeError(f"step {step}: alive {alive} of {fluid_count}, finite {finite}")
        if keep_slab:
            whole = {key: np.concatenate([part[key] for part in slab_parts]) for key in slab_parts[0]}
            slab = {"time": now, "interval": index, **{key: whole[key] for key in ("positions", "volumes", "velocities")}}
            if arguments.slab_files:
                file_name = f"slab_{step:09d}.npz"
                np.savez_compressed(slab_directory / file_name, time=np.array(now), step=np.array(step),
                                    interval=np.array(index), densities=whole["densities"], pressures=whole["pressures"],
                                    **{key: slab[key] for key in ("positions", "volumes", "velocities")})
                slab = {"time": now, "interval": index, "file": file_name}
            slabs.append(slab)
        # a file named "stop" in the run's directory ends the run at this sample
        if (out / "stop").exists():
            clock["sampling"] += time.perf_counter() - began
            raise Finished(f"stop file at t = {now:g} s")
        # the steady test at the first sample of a new interval (the intervals before it are complete)
        complete = index
        if end_time is not None and now >= end_time - 1e-6:
            if arguments.checkpoint and index >= 1 and s["samples"] == 1:
                # the end time is the first sample of an interval: its checkpoint is written as at every other
                # interval, so a later --resume with a later --end-time goes on from here
                clock["sampling"] += time.perf_counter() - began
                save_checkpoint(step, simulators)
                began = time.perf_counter()
            if s["samples"] == 1:
                intervals.pop()            # this sample opened an interval that will not be completed
            errors = [intervals[k].measures(p)["vphi_error"] for k in range(len(intervals))]
            clock["sampling"] += time.perf_counter() - began
            raise Finished(f"end time {end_time:g} s; steady test start {steady_start(errors)}; "
                           f"e = {', '.join(f'{value:.4e}' for value in errors)}")
        if complete >= 2 and s["samples"] == 1:
            errors = [intervals[k].measures(p)["vphi_error"] for k in range(complete)]
            start = steady_start(errors)
            if start is not None and complete * interval >= minimum_time - 1e-9 and end_time is None:
                intervals.pop()            # this sample opened an interval that will not be completed
                clock["sampling"] += time.perf_counter() - began
                raise Finished(f"steady from interval {start} (t = {start * interval:g}); "
                               f"e = {', '.join(f'{value:.4e}' for value in errors)}")
            if counter:
                print(f"[spherical_couette] t = {now:.3f}: e {errors[-1]:.4e}, kinetic energy {energy:.6f} J, meridional "
                      f"rms {intervals[complete - 1].measures(p)['vmerid_rms']:.5f}, largest |v| "
                      f"{history[-1]['speed_maximum']:.4f} m/s; {host_memory_text()}", flush=True)
            else:
                print(f"[spherical_couette] t = {now:.2f}: e per interval {['%.4e' % value for value in errors]}, "
                      f"steady start {start}", flush=True)
        clock["sampling"] += time.perf_counter() - began
        if arguments.checkpoint and index >= 1 and s["samples"] == 1 and index % arguments.checkpoint_every == 0:
            save_checkpoint(step, simulators)
        clock["last_end"] = time.perf_counter()

    def on_ready(simulators: list, slab_cases: list) -> None:
        if restart is not None:
            restart["state"].clear()           # uploaded; nothing reads the saved state again
            shutil.rmtree(restart_directory, ignore_errors=True)
            if restart_directory.exists():
                print(f"[spherical_couette] could not remove {restart_directory}", flush=True)
        if counter:
            release_initial_arrays(case, slab_cases)
            print(f"[spherical_couette] bootstrapped, the initial host arrays released: {host_memory_text()}", flush=True)

    end_reason = "time limit"
    started = time.perf_counter()
    clock["segment_start"] = started
    with LoggedRun(kind="spherical_couette", case=str(case_path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
                   gpu_uuids=arguments.uuid or None) as log:
        log.extra["name"] = name
        try:
            run_chain(case, devices, total_steps, sample_steps, on_sample, expected_uuids=arguments.uuid or None,
                      application_name="spherical_couette", check_cadence=1 if tracer is not None else 0,
                      on_check=tracer.on_check if tracer is not None else None, restart=restart,
                      on_ready=on_ready if counter or restart is not None else None)
        except Finished as finished:
            end_reason = str(finished) if end_time is not None else f"steady: {finished}"
        log.extra["end_reason"] = end_reason
    elapsed = time.perf_counter() - started
    errors = [accumulator.measures(p)["vphi_error"] for accumulator in intervals]
    steady_test = steady_start(errors)
    start = steady_test
    if arguments.window_start is not None:
        # --window-start (default off): a fixed window from this time on, whatever the steady test gives
        start = int(round(arguments.window_start / interval))
        end_reason += f"; window fixed from interval {start} (steady test: " + \
            ("not passed" if steady_test is None else f"from interval {steady_test}") + ")"
    elif arguments.window_intervals:
        # --window-intervals (default off): the window = the last N complete intervals
        start = max(0, len(intervals) - arguments.window_intervals)
        end_reason += f"; window = the last {arguments.window_intervals} intervals (steady test: " + \
            ("not passed" if steady_test is None else f"from interval {steady_test}") + ")"
    elif start is None:
        start = max(0, len(intervals) - 2)
        end_reason += "; steady test not passed, window = the last two intervals"
    window = Accumulator(rho_bins * z_bins, profile_bins, counter)
    if counter:
        np.savez_compressed(out / "sectors.npz", samples=sector_samples, half_boundaries=np.array(
            [arguments.window_start, 0.5 * (arguments.window_start + end_time), end_time]),
            **{name: sector_sums[:, column] for column, name in enumerate(sector_names)})
    for k, accumulator in enumerate(intervals):
        accumulator.save(out / "intervals" / f"interval_{k:03d}.npz")
        if k >= start:
            window.add(accumulator)
    window.save(out / "window.npz")
    window_slabs = [slab for slab in slabs if start <= slab["interval"] < len(intervals)]
    if not arguments.slab_files:
        np.savez_compressed(out / "slabs.npz", **{f"{key}_{index:03d}": value for index, slab in enumerate(window_slabs)
                                                  for key, value in slab.items() if key not in ("time", "interval")},
                            times=np.array([slab["time"] for slab in window_slabs]))
    if arguments.pole_cap:
        np.savez_compressed(out / "poles.npz", times=np.array([sample["time"] for sample in pole_samples]),
                            steps=np.array([sample["step"] for sample in pole_samples]),
                            pole_cap_degrees=np.array(arguments.pole_cap), pole_depth_spacings=np.array(POLE_DEPTH),
                            **{f"{key}_{index:03d}": value for index, sample in enumerate(pole_samples)
                               for key, value in sample.items() if key not in ("time", "step")})
    if arguments.fast_speed:
        np.savez_compressed(out / "fast.npz", times=np.array([sample["time"] for sample in fast_samples]),
                            steps=np.array([sample["step"] for sample in fast_samples]),
                            fast_speed=np.array(arguments.fast_speed), fast_high=np.array(fast_high),
                            **{f"{key}_{index:03d}": value for index, sample in enumerate(fast_samples)
                               for key, value in sample.items() if key not in ("time", "step")})
        with open(out / "fast_samples.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fast_rows[0].keys()))
            writer.writeheader()
            writer.writerows(fast_rows)
    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    elapsed_total = elapsed + clock["elapsed_before"]
    summary = {"run": arguments.run, "name": name, "case": str(case_path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
               "devices": devices, "uuids": arguments.uuid, "parameters": p, "fluid_particles": fluid_count,
               "wall_particles": wall_count, "steps": history[-1]["step"], "t_end": history[-1]["time"],
               "interval": interval, "intervals": [accumulator.measures(p) for accumulator in intervals],
               "steady_start_interval": start, "steady_test_start_interval": steady_test,
               "window_fixed": arguments.window_start is not None, "end_time": end_time,
               "window": [start * interval, history[-1]["time"]],
               "window_measures": window.measures(p), "end_reason": end_reason, "load_seconds": load_seconds,
               "elapsed_seconds": elapsed, "stepping_seconds": clock["stepping"], "sampling_seconds": clock["sampling"],
               "steps_per_second": clock["stepped_steps"] / clock["stepping"] if clock["stepping"] else None,
               "throughput_fluid": fluid_count * clock["stepped_steps"] / clock["stepping"] if clock["stepping"] else None,
               "lost": fluid_count - min(row["alive"] for row in history), "window_slab_samples": len(window_slabs),
               "environment": {key: value for key, value in os.environ.items() if key.startswith("V7_")},
               "defrag_cadence": cadence, "fast_speed": arguments.fast_speed or None,
               "wall_variant": WALL_VARIANT.get(arguments.run),
               "sample_steps": sample_steps, "sample_time": sample_steps * timestep, "slab_every": arguments.slab_every,
               "slab_files": [slab["file"] for slab in slabs] if arguments.slab_files else None,
               "window_slab_files": [slab["file"] for slab in window_slabs] if arguments.slab_files else None,
               "window_intervals": arguments.window_intervals or None, "case_source": case_source,
               "resumed_from": resumed_from, "elapsed_seconds_all_segments": elapsed_total,
               "checkpoint_seconds": clock["checkpoint_seconds"], "mesh_triangles": mesh_triangles(p["ratio"]),
               **({"host_memory_at_end": host_memory_record(), "sample_rows": SAMPLE_ROWS} if counter else {}),
               "trace": None if tracer is None else {"steps": arguments.trace_steps, "trigger": arguments.trace_speed,
                                                     "events": tracer.summaries, "check_cadence": 1}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    w = summary["window_measures"]
    print(f"[spherical_couette] {name}: {end_reason}; t_end {summary['t_end']:.2f}, window {summary['window']}; "
          f"e {w['vphi_error']:.4e}, torque wall {w['torque_wall_deviation_percent']:+.3f} %, fit "
          f"{w['torque_fit_deviation_percent']:+.3f} %, meridional {w['vmerid_rms']:.2e}, lost {summary['lost']}, "
          f"{summary['steps_per_second']:.1f} steps/s", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------- export

FIELD_NODES = 401


def wendland_c4(q: np.ndarray) -> np.ndarray:
    return np.where(q < 1.0, (1.0 - q) ** 6 * (35.0 * q ** 2 + 18.0 * q + 3.0), 0.0)


def linear_mls(positions: np.ndarray, volumes: np.ndarray, values: np.ndarray, points: np.ndarray,
               support: float) -> np.ndarray:
    """Linear MLS (basis 1, dx, dy, dz; Wendland C4 weight times the particle volume) of values (M, k) at points (P, 3);
    NaN where a node has fewer than 6 neighbours or a singular moment matrix (as cavity3d_extrema.moving_least_squares,
    several value columns at once)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(positions)
    # SPHERICAL_COUETTE_WORKERS: the k-d tree's threads (default all; fewer while a run shares the machine)
    workers = int(os.environ.get("SPHERICAL_COUETTE_WORKERS", "-1"))
    lists = tree.query_ball_point(points, r=support, workers=workers, return_sorted=False)
    lengths = np.fromiter((len(item) for item in lists), dtype=np.int64, count=len(lists))
    result = np.full((points.shape[0], values.shape[1]), np.nan)
    if lengths.sum() == 0:
        return result
    particle = np.concatenate([np.asarray(item, dtype=np.int64) for item in lists if len(item)])
    point = np.repeat(np.arange(points.shape[0]), lengths)
    offset = (positions[particle] - points[point]) / support
    weight = wendland_c4(np.sqrt((offset ** 2).sum(axis=1))) * volumes[particle]
    basis = np.column_stack([np.ones(offset.shape[0]), offset])
    moment = np.zeros((points.shape[0], 4, 4))
    right = np.zeros((points.shape[0], 4, values.shape[1]))
    for row in range(4):
        for column in range(row, 4):
            entry = np.bincount(point, weights=weight * basis[:, row] * basis[:, column], minlength=points.shape[0])
            moment[:, row, column] = entry
            moment[:, column, row] = entry
        for value in range(values.shape[1]):
            right[:, row, value] = np.bincount(point, weights=weight * basis[:, row] * values[particle, value],
                                               minlength=points.shape[0])
    good = lengths >= 6
    if good.any():
        with np.errstate(all="ignore"):
            condition = np.linalg.cond(moment[good])
        usable = np.flatnonzero(good)[np.isfinite(condition) & (condition < 1e10)]
        result[usable] = np.linalg.solve(moment[usable], right[usable])[:, 0, :]
    return result


def export_bins(name: str, summary: dict, window: "Accumulator", data: pathlib.Path) -> None:
    """The (rho, z) bins the v_phi error is computed on, time-averaged over the window: data/bins_<name>.npz."""
    p = summary["parameters"]
    spacing, omega = p["spacing"], p["omega"]
    rho_bins = int(math.ceil(OUTER / spacing))
    z_bins = 2 * rho_bins
    a = window.arrays
    count = a["bin_count"].reshape(rho_bins, z_bins)
    counter = "omega_outer" in p
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {key: (a[f"bin_{key}"].reshape(rho_bins, z_bins) / count) for key in ("v", "exact", "exact2", "vrho", "vz")}
        further = {} if not counter else {
            name: (a[f"bin_{key}"].reshape(rho_bins, z_bins) / count).astype(np.float32)
            for name, key in (("v_rho_v_phi", "vrho_vphi"), ("v_z_v_phi", "vz_vphi"), ("rho_mean", "rho"),
                              ("z_mean", "z"), ("v_rho_half_kick", "halfkick"))}
    np.savez_compressed(
        data / f"bins_{name}.npz", rho_centre=((np.arange(rho_bins) + 0.5) * spacing).astype(np.float64),
        z_centre=(-OUTER + (np.arange(z_bins) + 0.5) * spacing).astype(np.float64), particle_samples=count.astype(np.int64),
        samples=np.array(window.scalars["samples"]), v_phi=mean["v"].astype(np.float32),
        v_phi_exact=mean["exact"].astype(np.float32), v_phi_exact_squared=mean["exact2"].astype(np.float32),
        v_rho=mean["vrho"].astype(np.float32), v_z=mean["vz"].astype(np.float32),
        description=np.array(
            f"spherical Couette {name}: the axisymmetric (rho, z) bins of dx = {spacing:g} m (index [rho, z]) the v_phi "
            f"error is computed on, time averages over the window t = {summary['window'][0]:g}-{summary['window'][1]:g} s "
            f"({window.scalars['samples']} samples): particle_samples = fluid particles summed over the samples; v_phi, "
            f"v_rho, v_z = the bins' mean (m/s); v_phi_exact, v_phi_exact_squared = the mean of the Stokes value and of "
            f"its square at the particles' own (r, theta); vphi_error = sqrt(sum N (v_phi - v_phi_exact)^2 / "
            f"sum N v_phi_exact_squared); Omega R1 = {omega * INNER:g} m/s; empty bins NaN"
            + ("" if not counter else
               f". Counter-rotating: Omega_1 = {omega:g}, Omega_2 = {p['omega_outer']:g} rad/s, Stokes v_phi = r sin(theta) "
               f"(A + B / r^3), A = {p['stokes_a']:.9g}, B = {p['stokes_b']:.9g}. v_rho_v_phi, v_z_v_phi = the means of the "
               f"particles' products (the angular momentum flux). Every velocity here is time-centred, v_n = v_(n-1/2) + "
               f"a_n dt / 2 at the sample's positions; v_rho - v_rho_half_kick = the mean of v_rho as the leapfrog "
               f"stores it, the definition of final/. rho_mean, z_mean = the mean position of the bin's particles (m)")),
        **further)


def export_samples(name: str, out: pathlib.Path, summary: dict, data: pathlib.Path) -> None:
    """Every sample's largest |v| (and, with --fast-speed, where it is and the fast counts): data/samples_<name>.csv."""
    with open(out / "samples.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fast = {}
    if (out / "fast_samples.csv").exists():
        with open(out / "fast_samples.csv", newline="", encoding="utf-8") as handle:
            fast = {row["step"]: row for row in csv.DictReader(handle)}
    p = summary["parameters"]
    counter = "omega_outer" in p
    high, low = ("2", "0p5") if counter else ("0p2", "0p05")
    header = ["step", "time", "alive", "speed_maximum", "speed_maximum_over_omega_R1", "speed_maximum_x",
              "speed_maximum_y", "speed_maximum_z", "meridional_maximum", f"count_speed_above_{high}",
              f"count_meridional_above_{low}", f"count_meridional_above_{high}", "wall_distance_inner_over_dx",
              "wall_distance_outer_over_dx", "kinetic_energy", "gradient_fallbacks", "correction_fallbacks", "overflow"] \
        + (["meridional_rms_particles"] if counter else [])
    with open(data / f"samples_{name}.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write(f"# spherical Couette {name}: every sample (every {summary.get('sample_time', 0):g} s): the largest |v| "
                     f"of the whole fluid (m/s) and where it is; meridional_maximum = the largest |(v_rho, v_z)|; the "
                     f"counts of the particles above {high.replace('p', '.')} m/s (|v|) and above {low.replace('p', '.')} / "
                     f"{high.replace('p', '.')} m/s (meridional speed); the "
                     f"smallest distance to each sphere (exact radii, dx); Omega R1 = {p['omega'] * INNER:g} m/s\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            extra = fast.get(row["step"], {})
            writer.writerow([row["step"], row["time"], row["alive"], row["speed_maximum"],
                             f"{float(row['speed_maximum']) / (p['omega'] * INNER):.6g}",
                             extra.get("speed_x", ""), extra.get("speed_y", ""), extra.get("speed_z", ""),
                             extra.get("meridional_maximum", ""), extra.get("count_speed_above_high", ""),
                             extra.get("count_meridional_above_fast", ""), extra.get("count_meridional_above_high", ""),
                             row["wall_distance_inner_over_dx"], row["wall_distance_outer_over_dx"],
                             row["kinetic_energy"], row["gradient_fallbacks"], row["correction_fallbacks"],
                             row["overflow"], *([row["meridional_rms_particles"]] if counter else [])])


def command_export(arguments) -> int:
    name = arguments.name or arguments.run
    out = OUT_ROOT / name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    p = summary["parameters"]
    window = Accumulator.load(out / "window.npz")
    a = window.arrays
    spacing, support, omega = p["spacing"], p["support"], p["omega"]
    omega_outer = p.get("omega_outer", 0.0)
    # --data (default off): a subdirectory of DATA for this run's files (the final brief: final/<level>)
    data = DATA / arguments.data if arguments.data else DATA
    (data / "profiles").mkdir(parents=True, exist_ok=True)
    (data / "field").mkdir(parents=True, exist_ok=True)
    width = spacing / 2.0
    centres = INNER + width * (np.arange(a["equator_count"].size) + 0.5)
    for label, sin_theta in (("equator", 1.0), ("theta45", math.sqrt(0.5))):
        count = a[f"{label}_count"]
        with open(data / "profiles" / f"{name}_{label}.csv", "w", newline="", encoding="utf-8") as handle:
            handle.write(f"# spherical Couette {name}: v_phi (m/s) in radial bins of dx/2 = {width:g} m, time average "
                         f"over the window t = {summary['window'][0]:g}-{summary['window'][1]:g} s "
                         f"({window.scalars['samples']} samples), every fluid particle "
                         + ("with |z| < h (the equator)" if label == "equator" else
                            "with z > 0 within h of the cone theta = 45 deg")
                         + f"; exact_particles = the Stokes value at each particle's own (r, theta) averaged as the "
                         f"particles, exact_centre = the Stokes value at the bin centre and theta = "
                         + ("90" if label == "equator" else "45") + " deg; Omega R1 = "
                         f"{omega * INNER:g} m/s\n")
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["r", "r_over_R1", "particle_samples", "v_phi", "exact_particles", "exact_centre",
                             "difference_over_omega_R1"])
            for index, centre in enumerate(centres):
                if count[index] == 0:
                    writer.writerow([f"{centre:.6f}", f"{centre / INNER:.6f}", 0, "", "",
                                     f"{float(exact_vphi(np.array([centre]), np.array([sin_theta]), omega, omega_outer)[0]):.8e}",
                                     ""])
                    continue
                mean = a[f"{label}_v"][index] / count[index]
                exact_mean = a[f"{label}_exact"][index] / count[index]
                writer.writerow([f"{centre:.6f}", f"{centre / INNER:.6f}", int(count[index]), f"{mean:.8e}",
                                 f"{exact_mean:.8e}",
                                 f"{float(exact_vphi(np.array([centre]), np.array([sin_theta]), omega, omega_outer)[0]):.8e}",
                                 f"{(mean - exact_mean) / (omega * INNER):.6e}"])
    if arguments.data:
        export_bins(name, summary, window, data)
        export_samples(name, out, summary, data)
    # the meridional field: x-z plane (y = 0), linear MLS of every kept sample's slab, averaged
    began = time.time()
    coordinate = np.linspace(-OUTER, OUTER, FIELD_NODES)
    grid_x, grid_z = np.meshgrid(coordinate, coordinate)          # index [j, i] = (z_j, x_i)
    radius = np.hypot(grid_x, grid_z)
    reach = (radius > INNER - support) & (radius < OUTER + support)
    nodes = np.column_stack([grid_x[reach], np.zeros(int(reach.sum())), grid_z[reach]])
    sums = np.zeros((nodes.shape[0], 3))
    counts = np.zeros(nodes.shape[0])
    files = summary.get("window_slab_files")

    def slab_sample(index: int) -> tuple:
        """(time, positions, volumes, velocities) of the window's slab sample index (slab_samples/ or slabs.npz)."""
        if files:
            with np.load(out / "slab_samples" / files[index]) as archive:
                return (float(archive["time"]), archive["positions"].astype(np.float64),
                        archive["volumes"].astype(np.float64), archive["velocities"].astype(np.float64))
        with np.load(out / "slabs.npz") as archive:
            return (float(archive["times"][index]), archive[f"positions_{index:03d}"].astype(np.float64),
                    archive[f"volumes_{index:03d}"].astype(np.float64),
                    archive[f"velocities_{index:03d}"].astype(np.float64))
    if files:
        available = len(files)
    else:
        with np.load(out / "slabs.npz") as archive:
            available = len(archive["times"])
    step = max(1, int(math.ceil(available / arguments.field_samples)))
    used = list(range(0, available, step))
    times = {}
    for index in used:
        # the Cartesian components (v_x, v_y, v_z), interpolated; on the plane y = 0: v_phi = sign(x) v_y and the
        # meridional speed = |(v_x, v_z)| (a scalar v_phi or |v_m| per particle would carry each particle's own
        # e_phi into the interpolation: wrong near the axis, and |v_m| rectifies the particle noise)
        times[index], positions, volumes, values = slab_sample(index)
        interpolated = np.full((nodes.shape[0], 3), np.nan)
        for chunk in range(0, nodes.shape[0], 20000):
            interpolated[chunk:chunk + 20000] = linear_mls(positions, volumes, values, nodes[chunk:chunk + 20000],
                                                           support)
        finite = np.isfinite(interpolated).all(axis=1)
        sums[finite] += interpolated[finite]
        counts[finite] += 1
    components = np.full((FIELD_NODES, FIELD_NODES, 3), np.nan)
    with np.errstate(invalid="ignore"):
        components[reach] = sums / counts[:, None]
    field = np.stack([np.sign(grid_x) * components[:, :, 1], np.hypot(components[:, :, 0], components[:, :, 2])], axis=2)
    valid = (radius >= INNER + spacing / 2.0) & (radius <= OUTER - spacing / 2.0)
    sin_theta = np.abs(grid_x) / np.maximum(radius, 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = np.where(valid, exact_vphi(np.maximum(radius, 1e-300), sin_theta, omega, omega_outer), np.nan)
    np.savez_compressed(data / "field" / f"meridional_{name}.npz",
                        x=coordinate.astype(np.float32), z=coordinate.astype(np.float32),
                        v_phi=field[:, :, 0].astype(np.float32), v_meridional=field[:, :, 1].astype(np.float32),
                        v_phi_exact=exact.astype(np.float32), valid=valid,
                        description=np.array(
                            f"spherical Couette {name}: the x-z plane (y = 0), index [j, i] = (z_j, x_i), metres; "
                            f"v_phi = the azimuthal velocity (positive along Omega x r) = sign(x) v_y, v_meridional = "
                            f"|(v_x, v_z)| = |(v_r, v_theta)| (m/s), from the interpolated Cartesian components; "
                            f"linear MLS (Wendland C4, support h = {support:g}, fluid only) of the fluid in "
                            f"|y| < h of {len(used)} samples in t = {times[used[0]]:.2f}-{times[used[-1]]:.2f} s, "
                            f"averaged; v_phi_exact = the Stokes solution; valid = R1 + dx/2 <= r <= R2 - dx/2"))
    vphi_valid = field[:, :, 0][valid]
    summary_export = {"field_samples": len(used), "field_seconds": time.time() - began,
                      "field_nan_valid": int((~np.isfinite(vphi_valid)).sum()),
                      "field_vphi_error_rms_over_exact_rms": float(np.sqrt(np.nanmean((vphi_valid - exact[valid]) ** 2))
                                                                  / np.sqrt(np.mean(exact[valid] ** 2))),
                      "field_meridional_max_over_omega_R1": float(np.nanmax(field[:, :, 1][valid]) / (omega * INNER))}
    (out / "export.json").write_text(json.dumps(summary_export, indent=1), encoding="utf-8", newline="\n")
    print(f"[spherical_couette] export {name}: {json.dumps(summary_export)}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- compare

COMPARE_RUNS = ("r10_re1", "r10_re0p25_c2p5", "r10_re0p25_t70p5")
NEAR_WALL_SPACINGS = 2.0


def meridional_split(accumulator: Accumulator, p: dict) -> dict:
    """The binned meridional speed |(<v_rho>_b, <v_z>_b)| (the time-averaged flow of each (rho, z) bin), its rms over
    the bins weighted by their particle counts, split by the bin centre's distance to the nearer sphere: within
    NEAR_WALL_SPACINGS dx and beyond. In m/s and over Omega R1."""
    a = accumulator.arrays
    spacing = p["spacing"]
    rho_bins = int(math.ceil(OUTER / spacing))
    z_bins = a["bin_count"].size // rho_bins
    rho_centre = (np.arange(rho_bins) + 0.5) * spacing
    z_centre = -OUTER + (np.arange(z_bins) + 0.5) * spacing
    radius = np.hypot(rho_centre[:, None], z_centre[None, :]).ravel()
    distance = np.minimum(radius - INNER, OUTER - radius)
    count = a["bin_count"]
    used = count > 0
    speed2 = np.zeros_like(count)
    speed2[used] = (a["bin_vrho"][used] / count[used]) ** 2 + (a["bin_vz"][used] / count[used]) ** 2
    out = {}
    for label, chosen in (("near", used & (distance < NEAR_WALL_SPACINGS * spacing)),
                          ("far", used & (distance >= NEAR_WALL_SPACINGS * spacing))):
        value = math.sqrt(float((count[chosen] * speed2[chosen]).sum() / count[chosen].sum()))
        out[f"vmerid_{label}"] = value
        out[f"vmerid_{label}_over_omega_R1"] = value / (p["omega"] * INNER)
        out[f"particle_fraction_{label}"] = float(count[chosen].sum() / count[used].sum())
        # how much a few bins carry: the share of the five largest count x speed^2 terms in the rms, and the
        # count-weighted median of the bins' speed (m/s), which the few bins do not move
        terms = count[chosen] * speed2[chosen]
        out[f"vmerid_{label}_top5_share"] = float(np.sort(terms)[::-1][:5].sum() / terms.sum())
        speeds = np.sqrt(speed2[chosen])
        order = np.argsort(speeds)
        cumulative = np.cumsum(count[chosen][order])
        out[f"vmerid_{label}_median"] = float(speeds[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])
    return out


def command_compare(arguments) -> int:
    """B, C and the main run on one window (2026-12-08 follow-up): the intervals [start, end) of each run's own
    interval files, summed; and every interval on its own (the history)."""
    rows, interval_rows = [], []
    keys = ["vphi_error", "vphi_error_particles", "torque_wall", "torque_wall_deviation_percent", "torque_fit",
            "torque_fit_deviation_percent", "vmerid_rms", "vmerid_rms_particles"]
    split_keys = ["vmerid_near", "vmerid_near_over_omega_R1", "vmerid_far", "vmerid_far_over_omega_R1",
                  "particle_fraction_near", "vmerid_near_top5_share", "vmerid_near_median", "vmerid_far_median"]
    for name in arguments.runs.split(","):
        directory = OUT_ROOT / name
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        p = summary["parameters"]
        interval = summary["interval"]
        first, last = int(round(arguments.start / interval)), int(round(arguments.end / interval))
        files = sorted((directory / "intervals").glob("interval_*.npz"))
        if len(files) < last:
            raise SystemExit(f"{name}: {len(files)} intervals, the window needs {last}")
        window = None
        for index, path in enumerate(files):
            accumulator = Accumulator.load(path)
            measures = accumulator.measures(p)
            split = meridional_split(accumulator, p)
            interval_rows.append([name, index, f"{measures['time_first']:.2f}", f"{measures['time_last']:.2f}",
                                  measures["samples"], *[f"{measures[key]:.6g}" for key in keys],
                                  *[f"{split[key]:.6g}" for key in split_keys], int(first <= index < last)])
            if first <= index < last:
                if window is None:
                    window = Accumulator.load(path)
                else:
                    window.add(accumulator)
        measures = window.measures(p)
        split = meridional_split(window, p)
        meridional_scale = p["omega"] * INNER
        rows.append([name, f"{p['reynolds']:g}", f"{p['omega']:g}", f"{p.get('c0', SPEED_OF_SOUND):g}",
                     f"{p.get('cfl', CFL):g}", f"{p['mach']:g}", f"{summary['t_end']:.3f}",
                     f"{measures['time_first']:.2f}-{measures['time_last']:.2f}", measures["samples"],
                     *[f"{measures[key]:.6g}" for key in keys], f"{measures['vmerid_rms'] * meridional_scale:.6g}",
                     *[f"{split[key]:.6g}" for key in split_keys],
                     summary.get("steady_test_start_interval", summary["steady_start_interval"]),
                     summary["lost"], measures["gradient_fallbacks"], measures["correction_fallbacks"]])
        print(f"[spherical_couette] compare {name}: e {measures['vphi_error']:.4e} (particles "
              f"{measures['vphi_error_particles']:.4e}), torque {measures['torque_wall_deviation_percent']:+.3f} / "
              f"{measures['torque_fit_deviation_percent']:+.3f} %, meridional near {split['vmerid_near']:.3e} m/s "
              f"({split['vmerid_near_over_omega_R1']:.3e}), far {split['vmerid_far']:.3e} m/s "
              f"({split['vmerid_far_over_omega_R1']:.3e})", flush=True)
    header = ["run", "Re", "Omega", "c0", "C_CFL", "Mach", "t_end", "samples_time", "samples", *keys,
              "vmerid_rms_m_per_s", *split_keys, "steady_test_start_interval", "lost", "gradient_fallbacks",
              "correction_fallbacks"]
    comment = (f"# spherical Couette, one window for every run: the intervals of t = {arguments.start:g}-{arguments.end:g} s "
               f"(the samples in it; each run stops at the sample t = 70.5 s); vphi_error, vmerid_rms as runs.csv "
               f"(binned (rho, z), over Omega R1); vmerid_near / vmerid_far = the same binned meridional speed (m/s; "
               f"also over Omega R1) over the bins whose centre is within {NEAR_WALL_SPACINGS:g} dx of the nearer "
               f"sphere / beyond; particle_fraction_near = the share of the particle samples in those bins; "
               f"vmerid_near_top5_share = the share of the five largest bins (count x speed^2) in vmerid_near; "
               f"vmerid_near_median / vmerid_far_median = the particle-count-weighted median of the bins' speed (m/s); "
               f"steady_test_start_interval = the steady test (adjacent intervals change e by < 5 %) over the run's "
               f"intervals, empty = not passed\n")
    with open(DATA / "same_window.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write(comment)
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    with open(DATA / "same_window_intervals.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write(comment.replace("one window for every run", "every interval (10 s) of every run; in_window = in "
                                     "the common window"))
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run", "interval", "time_first", "time_last", "samples", *keys, *split_keys, "in_window"])
        writer.writerows(interval_rows)
    print(f"[spherical_couette] compare: {len(rows)} runs -> same_window.csv, same_window_intervals.csv", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------- finish

def command_finish(arguments) -> int:
    # --data / --runs (default off): only these runs, their runs.csv and histories in a subdirectory of DATA
    data = DATA / arguments.data if arguments.data else DATA
    data.mkdir(parents=True, exist_ok=True)
    chosen = set(arguments.runs.split(",")) if arguments.runs else None
    rows = []
    for directory in sorted(path for path in OUT_ROOT.iterdir() if (path / "summary.json").exists()
                            and (chosen is None or path.name in chosen)):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        summary["name"] = directory.name          # a run directory renamed afterwards keeps its own label
        p, w = summary["parameters"], summary["window_measures"]
        # the smallest wall distances over the whole run (every interval), not only the window
        inner_min = min(m["wall_distance_inner_min_over_dx"] for m in summary["intervals"])
        outer_min = min(m["wall_distance_outer_min_over_dx"] for m in summary["intervals"])
        rows.append([summary["name"], len(summary["devices"]), p["ratio"], f"{p['reynolds']:g}", f"{p['nu']:g}",
                     f"{p['omega']:g}", f"{p.get('c0', SPEED_OF_SOUND):g}", f"{p.get('cfl', CFL):g}",
                     f"{p['timestep']:g}", summary["steps"],
                     summary["fluid_particles"], summary["wall_particles"], f"{summary['t_end']:.3f}",
                     f"{summary['window'][0]:g}-{summary['window'][1]:.3f}", f"{p['torque_exact']:.6f}",
                     f"{w['torque_wall']:.6f}", f"{w['torque_fit']:.6f}", f"{w['torque_wall_deviation_percent']:.4f}",
                     f"{w['torque_fit_deviation_percent']:.4f}", f"{w['vphi_error']:.5e}", f"{w['vmerid_rms']:.5e}",
                     summary["lost"], f"{min(inner_min, outer_min):.4f}",
                     f"{summary['steps_per_second']:.3f}", f"{summary['throughput_fluid']:.6e}",
                     f"{w['vphi_error_particles']:.5e}", f"{w['vmerid_rms_particles']:.5e}",
                     f"{inner_min:.4f}", f"{outer_min:.4f}",
                     w["gradient_fallbacks"], w["correction_fallbacks"], w["overflow"], summary["end_reason"]]
                    + ([summary.get("mesh_triangles") or mesh_triangles(p["ratio"])] if arguments.data else []))
        history = data / f"history_{summary['name']}.csv"
        with open(history, "w", newline="", encoding="utf-8") as handle:
            counter = "omega_outer" in p
            handle.write(f"# spherical Couette {summary['name']}: every interval of {summary['interval']:g} s"
                         + ("" if counter else " (2 viscous times)") + f"; vphi_error = the binned (rho, z) error (Taylor-Couette definition), "
                         f"*_particles = per particle; change = this interval's vphi_error / the previous one - 1; "
                         + ("counter-rotating spheres: vphi_error = the flow's own difference from the Stokes solution; "
                            "torque_wall and torque_fit assume omega = A + B / r^3, which does not hold here (use "
                            "torque_flux_*.csv); " if counter else "")
                         + (f"window fixed from interval {summary['steady_start_interval']} (steady test: "
                            + ("not passed" if summary.get("steady_test_start_interval") is None
                               else f"from interval {summary['steady_test_start_interval']}") + ")\n"
                            if summary.get("window_fixed") else
                            f"steady from interval {summary['steady_start_interval']}\n"))
            writer = csv.writer(handle, lineterminator="\n")
            keys = ["time_first", "time_last", "samples", "vphi_error", "vphi_error_particles", "vmerid_rms",
                    "vmerid_rms_particles", "torque_wall", "torque_wall_deviation_percent", "torque_fit",
                    "torque_fit_deviation_percent", "kinetic_energy_mean", "wall_distance_inner_min_over_dx",
                    "wall_distance_outer_min_over_dx", "alive_min", "gradient_fallbacks", "correction_fallbacks",
                    "overflow"]
            writer.writerow(["interval", *keys, "change", "in_window"])
            previous = None
            for index, measures in enumerate(summary["intervals"]):
                change = "" if previous is None else f"{measures['vphi_error'] / previous - 1.0:.4f}"
                previous = measures["vphi_error"]
                writer.writerow([index, *[measures[key] if not isinstance(measures[key], float) else f"{measures[key]:.6g}"
                                          for key in keys], change, int(index >= summary["steady_start_interval"])])
    header = ["run", "devices", "R1_over_h", "Re", "nu", "Omega", "c0", "C_CFL", "dt", "steps", "fluid_particles",
              "wall_particles", "t_end", "window", "torque_exact", "torque_wall", "torque_fit",
              "torque_wall_deviation_percent", "torque_fit_deviation_percent", "vphi_error", "vmerid_rms", "lost",
              "min_wall_distance", "steps_per_second", "throughput_fluid", "vphi_error_particles",
              "vmerid_rms_particles", "min_wall_distance_inner", "min_wall_distance_outer", "gradient_fallbacks",
              "correction_fallbacks", "overflow", "end_reason"] + (["mesh_triangles"] if arguments.data else [])
    with open(data / "runs.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write("# spherical Couette (thesis 5.6): one row per run; torques in N m (exact = Stokes, 8 pi mu Omega R1^3 "
                     "R2^3 / (R2^3 - R1^3)); torque_wall = the fit of v_phi = a rho + b rho / r^3 over the fluid within 2h "
                     "of the inner sphere (phase 2's rotating-sphere measure), torque_fit = the fit of omega = A + B / r^3 "
                     "over the fluid with rho >= 2h; vphi_error, vmerid_rms: binned (rho, z), the window's time average "
                     "(see README); min_wall_distance in dx over the whole run (the smaller of the two spheres; exact radii); throughput_fluid "
                     "in particle-steps per second (the pool holds the fluid only)"
                     + ("; counter-rotating runs (cr_*): Omega = the inner sphere's, the outer sphere turns at Omega_2 = "
                        "-1 rad/s, torque_exact = 8 pi mu B with B of both; torque_wall and torque_fit do not hold (omega is "
                        "not A + B / r^3), see torque_flux_*.csv; vphi_error = the flow's own difference from the Stokes "
                        "solution" if any(str(row[0]).startswith("cr") for row in rows) else "") + "\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[spherical_couette] finish: {len(rows)} runs -> {data}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cases = sub.add_parser("cases")
    cases.add_argument("--force", action="store_true")
    check = sub.add_parser("check")
    check.add_argument("--run", choices=sorted(RUNS), required=True)
    check.add_argument("--case-cache", default="", help="default off: keep the loaded case for the run (see run)")
    check.add_argument("--geometry-cache", default="", help="default off: make --case-cache from this cache of another "
                                                            "run (--geometry-run) with the same meshes and spacing")
    check.add_argument("--geometry-run", choices=sorted(RUNS), default=None)
    runner = sub.add_parser("run")
    runner.add_argument("--run", choices=sorted(RUNS), required=True)
    runner.add_argument("--device", default="1")
    runner.add_argument("--uuid", action="append", default=[])
    runner.add_argument("--name", default="")
    runner.add_argument("--max-time", type=float, default=0.0, help="SMOKE TEST only: another time limit (s)")
    runner.add_argument("--min-time", type=float, default=None, help="SMOKE TEST only: another minimum time (s)")
    runner.add_argument("--interval", type=float, default=0.0,
                        help="another interval (s): smoke tests and the counter-rotating runs")
    runner.add_argument("--end-time", type=float, default=0.0,
                        help="default off: run to this time (s) whatever the steady test says (2026-12-08 follow-up)")
    runner.add_argument("--window-start", type=float, default=None,
                        help="default off: the window from this time (s) on instead of the steady start")
    runner.add_argument("--pole-cap", type=float, default=0.0,
                        help="default off: keep the fluid within this angle (degrees) of the z axis and POLE_DEPTH dx "
                             "of the inner sphere at t = 0 and every sample (poles.npz), and every wall (pole_walls.npz)")
    runner.add_argument("--fast-speed", type=float, default=0.0,
                        help="default off: at every sample the fastest particle, the counts and the particles whose "
                             "meridional speed exceeds this (m/s) -> fast_samples.csv, fast.npz")
    runner.add_argument("--trace-steps", type=int, default=0,
                        help="default off: when a sample's largest meridional speed exceeds --trace-speed, read that "
                             "particle and its neighbourhood back after each of the next N steps (trace_event<k>.npz)")
    runner.add_argument("--trace-speed", type=float, default=0.05, help="--trace-steps: the trigger (m/s)")
    runner.add_argument("--trace-events", type=int, default=3, help="--trace-steps: at most this many traces")
    runner.add_argument("--sample-time", type=float, default=0.0,
                        help="default off: a sample every this many seconds (a multiple of the defrag cadence)")
    runner.add_argument("--slab-every", type=int, default=2, help="the slab |y| < h of every N-th sample (default 2)")
    runner.add_argument("--slab-files", action="store_true",
                        help="default off: every slab sample to slab_samples/ when taken, not slabs.npz at the end")
    runner.add_argument("--window-intervals", type=int, default=0,
                        help="default off: the window = the last N complete intervals")
    runner.add_argument("--checkpoint", action="store_true",
                        help="default off: the restart state and the sums at the first sample of every interval")
    runner.add_argument("--checkpoint-every", type=int, default=1,
                        help="--checkpoint: at the first sample of every N-th interval (default 1)")
    runner.add_argument("--slab-start", type=float, default=None,
                        help="default off: keep the slabs |y| < h of the samples from this time (s) on only")
    runner.add_argument("--resume", action="store_true", help="continue from the run's latest checkpoint")
    runner.add_argument("--resume-from", default="",
                        help="default off: continue from the latest checkpoint of this other run (only read)")
    runner.add_argument("--resume-drop-open-interval", action="store_true",
                        help="default off: drop the checkpoint's own sample, the first of its interval")
    runner.add_argument("--case-cache", default="",
                        help="default off: a pickle of the loaded case (made at the first load, taken afterwards)")
    export = sub.add_parser("export")
    export.add_argument("--run", choices=sorted(RUNS), required=True)
    export.add_argument("--name", default="")
    export.add_argument("--field-samples", type=int, default=24, help="at most this many slab samples for the field")
    export.add_argument("--data", default="", help="default off: write into this subdirectory of the data directory "
                                                   "(and the bins and samples files)")
    compare = sub.add_parser("compare")
    compare.add_argument("--runs", default=",".join(COMPARE_RUNS))
    compare.add_argument("--start", type=float, default=50.0)
    compare.add_argument("--end", type=float, default=70.0)
    finish = sub.add_parser("finish")
    finish.add_argument("--data", default="", help="default off: runs.csv and histories in this subdirectory")
    finish.add_argument("--runs", default="", help="default off (every run): only these run directories, comma list")
    arguments = parser.parse_args()
    return {"cases": command_cases, "check": command_check, "run": run, "export": command_export,
            "compare": command_compare, "finish": command_finish}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
