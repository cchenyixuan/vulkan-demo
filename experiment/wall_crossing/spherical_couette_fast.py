"""
spherical_couette_fast.py - the fast near-wall particles of the spherical Couette runs (thesis 5.6, fast-particle brief
2026-12-08). Reads the logs of spherical_couette.py; writes claude/thesis_data/ch5_spherical_couette/fast/.

    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast support     # part 1.2
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast existing    # part 1.1, 1.3
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast short       # part 2
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast trace       # part 3
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast stability   # the viscous step number

Words used in the tables:
  sphere            the nearer of the two spheres (inner: R1, turning; outer: R2)
  distance          the signed distance to that sphere's mesh (the solver's MeshSurface.signed_distance), in dx
  v_away            the velocity component along the wall's normal into the fluid (inner: +v_r, outer: -v_r), m/s
  meridional speed  |(v_rho, v_z)|: what is left of |v| without the azimuthal part (the flow's own is ~1e-4 m/s)
  fast              meridional speed > FAST (0.05 m/s); FAST_HIGH = 0.2 m/s. The brief's counts of |v| are given too:
                    in a Re = 1 run |v| > 0.05 m/s also holds for the regular flow next to the inner sphere
                    (Omega R1 = 0.1 m/s), so the meridional speed is what marks a fast particle
  support           sum_j V_j W(|x - x_j|, h) over the walls (Wendland C4, normalized) at SUPPORT_HEIGHT dx above the
                    sphere under the particle; percent = relative to that sphere's median
  K dt              the explicit viscous step number of one particle (spherical_couette_terms.viscous_stiffness):
                    a_v = -K (v_i - v_ref) with the neighbours held, K = K_fluid + K_wall (3 x 3); the kick
                    v += dt a_v multiplies a velocity difference by (1 - K dt): |1 - K dt| > 1, i.e. K dt > 2, grows,
                    changing sign every step. S = K dx^2 / nu does not depend on dt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import spherical_couette_terms as terms                                   # noqa: E402
from experiment.wall_crossing.spherical_couette import (CASE_ROOT, DATA, DENSITY, INNER, MESH_DIRECTORY,  # noqa: E402
                                                        OUT_ROOT, OUTER, SPEED_OF_SOUND, exact_vphi)
from experiment.wall_crossing.spherical_couette_pole import wall_support, write_table                    # noqa: E402

FAST_DATA = DATA / "fast"
FAST, FAST_HIGH = 0.05, 0.2
SUPPORT_HEIGHT = 0.35
EXISTING_RUNS = ("r10_re1", "r10_re1_first", "r10_re1_k2", "r10_re0p25", "r10_re0p25_c2p5", "r10_re0p25_t70p5", "r5_re1")
SHORT_RUNS = ("r10_re1_d1001", "r10_re1_d1001_cfl0p075", "r5_re1_d1001_c5", "r10_re1_d1001_walls")
WALL_FILES = {10: ("r10_re1_d1001", "r10_re1_pole_t20"), 5: ("r5_re1_d1001_c5",)}
FIRST_LAYER = 0.6               # dx: a fluid particle nearer than this to a wall is in the first layer
# the per-step table of every neighbour (about 4 MB a trace before gzip) is written for these events only: run A's
# three traces, the first trace of the other runs
NEIGHBOUR_TABLES = {"r10_re1_d1001": (0, 1, 2)}


def summary_of(name: str) -> dict:
    summary = json.loads((OUT_ROOT / name / "summary.json").read_text(encoding="utf-8"))
    summary["parameters"].setdefault("c0", SPEED_OF_SOUND)
    return summary


class Resolution:
    """The meshes and the loaded walls of one spacing (R1 / h = ratio); walls_run = another run's walls (run C)."""

    _cache: dict = {}

    def __init__(self, ratio: int, walls_run: str | None = None):
        from scipy.spatial import cKDTree
        from experiment.v7.utils.wall_mesh_surface_v7 import load_mesh
        self.ratio = int(ratio)
        self.support = INNER / ratio
        self.spacing = self.support / 4.0
        directory = CASE_ROOT / MESH_DIRECTORY[self.ratio]
        self.surfaces = {"inner": load_mesh([{"file": "inner.obj", "fluid": "outside", "body": 1}], 3, directory),
                         "outer": load_mesh([{"file": "outer.obj", "fluid": "inside", "body": 0}], 3, directory)}
        self.radii = {name: float(np.linalg.norm(surface.vertices, axis=1).max())
                      for name, surface in self.surfaces.items()}
        candidates = (walls_run,) if walls_run else WALL_FILES[self.ratio]
        self.walls_path = next(OUT_ROOT / name / "pole_walls.npz" for name in candidates
                               if (OUT_ROOT / name / "pole_walls.npz").exists())
        with np.load(self.walls_path) as archive:
            self.wall_positions = archive["positions"].astype(np.float64)
            self.wall_volumes = archive["volumes"].astype(np.float64)
            self.wall_bodies = archive["body_ids"].astype(np.int64)
        self.rows = {"inner": self.wall_bodies == 1, "outer": self.wall_bodies == 0}
        self.trees = {name: cKDTree(self.wall_positions[rows]) for name, rows in self.rows.items()}
        self.medians: dict = {}

    @classmethod
    def get(cls, ratio: int, walls_run: str | None = None) -> "Resolution":
        key = (int(ratio), walls_run)
        if key not in cls._cache:
            cls._cache[key] = cls(ratio, walls_run)
        return cls._cache[key]

    def support_at(self, sphere: str, points: np.ndarray) -> np.ndarray:
        rows = self.rows[sphere]
        return wall_support(self.trees[sphere], self.wall_positions[rows], self.wall_volumes[rows], points, self.support)

    def sphere_points(self, sphere: str, step: float) -> np.ndarray:
        """Unit vectors of a Fibonacci set about `step` apart on the sphere."""
        count = int(4.0 * math.pi * self.radii[sphere] ** 2 / step ** 2)
        index = np.arange(count) + 0.5
        z = 1.0 - 2.0 * index / count
        azimuth = math.pi * (1.0 + math.sqrt(5.0)) * index
        return np.column_stack([np.sqrt(1.0 - z * z) * np.cos(azimuth), np.sqrt(1.0 - z * z) * np.sin(azimuth), z])

    def foot(self, sphere: str, unit: np.ndarray) -> np.ndarray:
        sign = 1.0 if sphere == "inner" else -1.0
        return unit * (self.radii[sphere] + sign * SUPPORT_HEIGHT * self.spacing)

    def median(self, sphere: str) -> float:
        if sphere not in self.medians:
            self.medians[sphere] = float(np.median(self.support_at(sphere, self.foot(sphere, self.sphere_points(
                sphere, self.spacing)))))
        return self.medians[sphere]

    def locate(self, positions: np.ndarray, velocities: np.ndarray | None = None) -> dict:
        """Per position: the nearer sphere, theta, phi (degrees), the signed distance to its mesh (dx), the support
        under it (and percent of the sphere's median), the unit normal into the fluid, v_away."""
        positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        radius = np.linalg.norm(positions, axis=1)
        unit = positions / radius[:, None]
        inner = radius < 0.5 * (INNER + OUTER)
        out = {"sphere": np.where(inner, "inner", "outer"),
               "theta": np.degrees(np.arccos(np.clip(unit[:, 2], -1.0, 1.0))),
               "phi": np.degrees(np.arctan2(positions[:, 1], positions[:, 0])),
               "distance": np.full(positions.shape[0], np.nan), "support": np.full(positions.shape[0], np.nan),
               "support_percent": np.full(positions.shape[0], np.nan), "normal": np.where(inner[:, None], unit, -unit)}
        for sphere, chosen in (("inner", inner), ("outer", ~inner)):
            if chosen.any():
                out["distance"][chosen] = self.surfaces[sphere].signed_distance(positions[chosen]) / self.spacing
                out["support"][chosen] = self.support_at(sphere, self.foot(sphere, unit[chosen]))
                out["support_percent"][chosen] = 100.0 * (out["support"][chosen] / self.median(sphere) - 1.0)
        if velocities is not None:
            out["v_away"] = (np.atleast_2d(velocities) * out["normal"]).sum(axis=1)
        return out


def fluid_mass(ratio: int) -> float:
    for name in WALL_FILES[ratio]:
        path = OUT_ROOT / name / "poles.npz"
        if path.exists():
            with np.load(path) as archive:
                return float(archive["masses_001"][0])
    raise SystemExit(f"no poles.npz for R1 / h = {ratio}")


def tait(density, sound: float):
    return DENSITY * sound ** 2 / 7.0 * ((np.asarray(density) / DENSITY) ** 7 - 1.0)


# -------------------------------------------------------------------------------------------------------- support

def command_support(arguments) -> int:
    """Part 1.2: the walls' support at SUPPORT_HEIGHT dx above each sphere, both spacings (Fibonacci points dx / 4
    apart): the distribution and the weakest spots (at least 2 dx apart)."""
    percentiles = (0.01, 0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9, 99.99)
    distribution, weakest, summary = [], [], {}
    for ratio, walls_run in ((10, None), (5, None)) + (((10, arguments.walls_run),) if arguments.walls_run else ()):
        resolution = Resolution.get(ratio, walls_run)
        label = f"R1/h={ratio}" + (f" ({walls_run})" if walls_run else "")
        for sphere in ("inner", "outer"):
            unit = resolution.sphere_points(sphere, resolution.spacing / 4.0)
            points = resolution.foot(sphere, unit)
            values = resolution.support_at(sphere, points)
            median = float(np.median(values))
            relative = 100.0 * (values / median - 1.0)
            distribution.append([label, sphere, len(values), int(resolution.rows[sphere].sum()), median,
                                 float(relative.min()), *[float(np.percentile(relative, q)) for q in percentiles],
                                 float(relative.max()), float(relative.std()),
                                 100.0 * float((relative < -1.5).mean()), 100.0 * float((relative < -3.0).mean()),
                                 100.0 * float((relative < -4.0).mean()), 100.0 * float((np.abs(relative) > 1.5).mean())])
            picked = []
            for candidate in np.argsort(values):
                if all(np.linalg.norm(points[candidate] - points[other]) > 2.0 * resolution.spacing for other in picked):
                    picked.append(int(candidate))
                if len(picked) >= arguments.spots:
                    break
            for rank, candidate in enumerate(picked):
                weakest.append([label, sphere, rank + 1, float(np.degrees(np.arccos(unit[candidate, 2]))),
                                float(np.degrees(np.arctan2(unit[candidate, 1], unit[candidate, 0]))),
                                float(values[candidate]), float(relative[candidate])])
            summary[f"{label} {sphere}"] = {"median": median, "minimum_percent": float(relative.min()),
                                            "maximum_percent": float(relative.max()),
                                            "walls_file": str(resolution.walls_path.relative_to(REPOSITORY_ROOT))}
    header = ["walls", "sphere", "points", "wall_particles", "median", "minimum_percent",
              *[f"p{str(q).replace('.', '_')}_percent" for q in percentiles], "maximum_percent", "std_percent",
              "share_below_minus_1p5_percent", "share_below_minus_3_percent", "share_below_minus_4_percent",
              "share_beyond_1p5_percent"]
    comment = (f"the walls' support sum_j V_j W (Wendland C4, support h, normalized) at {SUPPORT_HEIGHT:g} dx above each "
               f"sphere (into the fluid), Fibonacci points dx/4 apart; *_percent = relative to the sphere's median; "
               f"share_* = percent of the sphere's points")
    first = write_table(FAST_DATA / "support_distribution.csv", header, distribution, comment)
    second = write_table(FAST_DATA / "support_weakest.csv", ["walls", "sphere", "rank", "theta_deg", "phi_deg", "support",
                                                             "percent_of_median"], weakest,
                         comment + f"; the {arguments.spots} weakest spots of each sphere, at least 2 dx apart")
    (FAST_DATA / "support_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(f"[fast] support -> {first}, {second}", flush=True)
    for row in distribution:
        print("   ", row[0], row[1], f"median {row[4]:.4f} min {row[5]:+.2f} % p1 {row[8]:+.2f} % max {row[17]:+.2f} % "
              f"std {row[18]:.2f} %", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------- existing

def command_existing(arguments) -> int:
    """Part 1.1 and 1.3 from what the seven runs kept: samples.csv (every sample's largest |v|: the value only), the
    intervals' sums, and the window's slab samples (|y| < h, every other sample: positions and velocities)."""
    sample_rows, interval_rows, slab_rows, particle_rows, sign_rows = [], [], [], [], []
    for run in EXISTING_RUNS:
        summary = summary_of(run)
        p = summary["parameters"]
        resolution = Resolution.get(p["ratio"])
        scale = p["omega"] * INNER
        interval = summary["interval"]
        with open(OUT_ROOT / run / "samples.csv", newline="", encoding="utf-8") as handle:
            samples = list(csv.DictReader(handle))
        speed_at = {round(float(row["time"]), 6): float(row["speed_maximum"]) for row in samples}
        for row in samples:
            sample_rows.append([run, int(row["step"]), float(row["time"]), int(float(row["time"]) / interval + 1e-9),
                                float(row["speed_maximum"]), float(row["speed_maximum"]) / scale,
                                float(row["wall_distance_inner_over_dx"]), float(row["wall_distance_outer_over_dx"])])
        for index, measures in enumerate(summary["intervals"]):
            inside = [float(row["speed_maximum"]) for row in samples
                      if int(float(row["time"]) / interval + 1e-9) == index]
            interval_rows.append([run, index, measures["time_first"], measures["time_last"], measures["samples"],
                                  max(inside), float(np.median(inside)), min(inside),
                                  sum(value > FAST_HIGH for value in inside),
                                  measures["vmerid_rms_particles"] * scale, measures["vmerid_rms_particles"],
                                  measures["vmerid_rms"]])
        # the slab samples
        mass = fluid_mass(p["ratio"])
        quadrants = {"away_low": 0, "away_high": 0, "toward_low": 0, "toward_high": 0}
        with np.load(OUT_ROOT / run / "slabs.npz") as archive:
            times = archive["times"]
            vector = "velocities_000" in archive.files
            for index, time_value in enumerate(times):
                positions = archive[f"positions_{index:03d}"].astype(np.float64)
                volumes = archive[f"volumes_{index:03d}"].astype(np.float64)
                if vector:
                    velocities = archive[f"velocities_{index:03d}"].astype(np.float64)
                    speed = np.linalg.norm(velocities, axis=1)
                    rho = np.hypot(positions[:, 0], positions[:, 1])
                    v_rho = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / np.maximum(rho, 1e-300)
                    meridional = np.hypot(v_rho, velocities[:, 2])
                else:                         # the first main run kept |v_phi| and the meridional speed per particle
                    velocities = None
                    meridional = np.abs(archive[f"v_meridional_{index:03d}"].astype(np.float64))
                    speed = np.hypot(archive[f"v_phi_{index:03d}"].astype(np.float64), meridional)
                densities = mass / volumes
                pressures = tait(densities, p["c0"])
                background = float(np.median(pressures))
                top = int(np.argmax(speed))
                where = resolution.locate(positions[top], None if velocities is None else velocities[top])
                fast = meridional > FAST
                global_maximum = speed_at.get(round(float(time_value), 6), float("nan"))
                slab_rows.append([run, float(time_value), int(positions.shape[0]), global_maximum, float(speed[top]),
                                  int(abs(speed[top] - global_maximum) < 1e-5 * max(global_maximum, 1e-12)),
                                  where["sphere"][0], float(where["theta"][0]), float(where["phi"][0]),
                                  float(where["distance"][0]), float(where["support_percent"][0]),
                                  float(where["v_away"][0]) if velocities is not None else float("nan"),
                                  float(densities[top]), float(pressures[top]), background,
                                  int((speed > FAST).sum()), int((speed > FAST_HIGH).sum()), int(fast.sum()),
                                  int((meridional > FAST_HIGH).sum()), float(np.sqrt(np.mean(meridional ** 2))),
                                  float(np.sqrt(np.mean(meridional[~fast] ** 2))),
                                  float(np.sqrt(np.mean(meridional ** 2)) / scale),
                                  float(np.sqrt(np.mean(meridional[~fast] ** 2)) / scale)])
                chosen = np.flatnonzero(fast)
                if chosen.size:
                    located = resolution.locate(positions[chosen], None if velocities is None else velocities[chosen])
                    for k, row in enumerate(chosen):
                        v_away = float(located["v_away"][k]) if velocities is not None else float("nan")
                        particle_rows.append([run, float(time_value), located["sphere"][k], float(located["theta"][k]),
                                              float(located["phi"][k]), float(located["distance"][k]),
                                              float(located["support_percent"][k]), float(speed[row]),
                                              float(meridional[row]), v_away, float(densities[row]),
                                              float(pressures[row]), float(pressures[row] - background)])
                        if velocities is not None and abs(v_away) > FAST:
                            key = ("away" if v_away > 0 else "toward") + ("_low" if pressures[row] < background else "_high")
                            quadrants[key] += 1
        sign_rows.append([run, int(vector), quadrants["away_low"], quadrants["toward_high"], quadrants["away_high"],
                          quadrants["toward_low"]])
    comment = "spherical Couette, the runs kept before the fast-particle brief"
    write_table(FAST_DATA / "existing_samples.csv",
                ["run", "step", "time", "interval", "speed_maximum", "speed_maximum_over_omega_R1",
                 "wall_distance_inner_over_dx", "wall_distance_outer_over_dx"], sample_rows,
                comment + ": every sample (samples.csv): the largest |v| of the whole fluid (m/s; its place was not kept) "
                "and the smallest distance to each sphere (exact radii)")
    write_table(FAST_DATA / "existing_intervals.csv",
                ["run", "interval", "time_first", "time_last", "samples", "speed_maximum_max", "speed_maximum_median",
                 "speed_maximum_min", "samples_above_0p2", "meridional_rms_particles", "meridional_rms_particles_over_omega_R1",
                 "meridional_rms_binned_over_omega_R1"], interval_rows,
                comment + ": every 10-s interval: the samples' largest |v| (m/s; max, median, min over the interval's "
                "samples; samples_above_0p2 = samples whose largest |v| exceeds 0.2 m/s), the per-particle meridional rms "
                "of the whole fluid (m/s and over Omega R1; every particle of every sample) and the binned one")
    write_table(FAST_DATA / "existing_slab_samples.csv",
                ["run", "time", "slab_particles", "global_speed_maximum", "slab_speed_maximum", "slab_holds_global_maximum",
                 "sphere", "theta_deg", "phi_deg", "distance_over_dx", "support_percent", "v_away", "density", "pressure",
                 "background_pressure", "count_speed_above_0p05", "count_speed_above_0p2", "count_meridional_above_0p05",
                 "count_meridional_above_0p2", "meridional_rms", "meridional_rms_without_fast",
                 "meridional_rms_over_omega_R1", "meridional_rms_without_fast_over_omega_R1"], slab_rows,
                comment + f": the stored slab samples (|y| < h of every other sample of the window; about 6 % of the fluid): "
                f"the slab's fastest particle and where it is; slab_holds_global_maximum = 1 when it is the whole "
                f"fluid's fastest of that sample; counts within the slab; the slab's per-particle meridional rms with "
                f"and without the particles whose meridional speed exceeds {FAST:g} m/s; density = m / stored volume, "
                f"pressure from Tait, background = the slab's median pressure")
    write_table(FAST_DATA / "existing_fast_particles.csv",
                ["run", "time", "sphere", "theta_deg", "phi_deg", "distance_over_dx", "support_percent", "speed",
                 "meridional_speed", "v_away", "density", "pressure", "pressure_minus_background"], particle_rows,
                comment + f": every particle of the stored slabs with a meridional speed above {FAST:g} m/s")
    write_table(FAST_DATA / "existing_fast_signs.csv",
                ["run", "has_velocity_components", "away_and_low_pressure", "toward_and_high_pressure",
                 "away_and_high_pressure", "toward_and_low_pressure"], sign_rows,
                comment + f": the particle-samples of the stored slabs with |v_away| > {FAST:g} m/s by the sign of v_away "
                f"(away from the wall > 0) and of the pressure against the slab's median")
    print(f"[fast] existing: {len(sample_rows)} samples, {len(interval_rows)} intervals, {len(slab_rows)} slab samples, "
          f"{len(particle_rows)} fast particle-samples", flush=True)
    for row in sign_rows:
        print("   ", row, flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- short

def _sites(points: np.ndarray, order: np.ndarray, radius: float) -> np.ndarray:
    """Greedy clusters of foot points: the points in `order`, each to the first site within `radius`, else a new one."""
    centres, site = [], np.full(points.shape[0], -1, dtype=np.int64)
    for index in order:
        for number, centre in enumerate(centres):
            if np.linalg.norm(points[index] - centre) < radius:
                site[index] = number
                break
        else:
            centres.append(points[index])
            site[index] = len(centres) - 1
    return site


def command_short(arguments) -> int:
    """Part 2: the short runs (defrag cadence 1001; --fast-speed, --pole-cap): every sample's fastest particle and
    where it is, the counts, the rms with and without the fast particles; the fast particles grouped into sites (wall
    places 2 dx across) and, per site, whether v_away and the pressure change sign between adjacent samples."""
    summary_rows = []
    for run in arguments.runs.split(","):
        directory = OUT_ROOT / run
        if not (directory / "summary.json").exists():
            print(f"[fast] short: {run} has not finished", flush=True)
            continue
        summary = summary_of(run)
        p = summary["parameters"]
        resolution = Resolution.get(p["ratio"], run if run.endswith("_walls") else None)
        scale = p["omega"] * INNER
        with open(directory / "fast_samples.csv", newline="", encoding="utf-8") as handle:
            samples = list(csv.DictReader(handle))
        with np.load(directory / "poles.npz") as archive:
            background = {int(step): float(np.nanmedian(archive[f"pressures_{index:03d}"]))
                          for index, step in enumerate(archive["steps"]) if index > 0}
        rows = []
        for row in samples:
            line = [run, int(row["step"]), float(row["time"])]
            for label in ("speed", "meridional"):
                position = np.array([float(row[f"{label}_{axis}"]) for axis in "xyz"])
                velocity = np.array([float(row[f"{label}_v{axis}"]) for axis in "xyz"])
                where = resolution.locate(position, velocity)
                line += [float(row[f"{label}_maximum"]), where["sphere"][0], float(where["theta"][0]),
                         float(where["phi"][0]), float(where["distance"][0]), float(where["support_percent"][0]),
                         float(where["v_away"][0]), float(row[f"{label}_density"]), float(row[f"{label}_pressure"])]
            line += [background.get(int(row["step"]), float("nan")),
                     int(row["count_speed_above_fast"]), int(row["count_speed_above_high"]),
                     int(row["count_meridional_above_fast"]), int(row["count_meridional_above_high"]),
                     float(row["meridional_rms"]), float(row["meridional_rms_without_fast"]),
                     float(row["meridional_rms"]) / scale, float(row["meridional_rms_without_fast"]) / scale]
            rows.append(line)
        header = ["run", "step", "time"]
        for label in ("speed", "meridional"):
            header += [f"{label}_maximum", f"{label}_sphere", f"{label}_theta_deg", f"{label}_phi_deg",
                       f"{label}_distance_over_dx", f"{label}_support_percent", f"{label}_v_away", f"{label}_density",
                       f"{label}_pressure"]
        header += ["background_pressure", "count_speed_above_0p05", "count_speed_above_0p2",
                   "count_meridional_above_0p05", "count_meridional_above_0p2", "meridional_rms",
                   "meridional_rms_without_fast", "meridional_rms_over_omega_R1",
                   "meridional_rms_without_fast_over_omega_R1"]
        comment = (f"spherical Couette {run} (R1/h {p['ratio']}, c0 {p['c0']:g}, C_CFL {p['cfl']:g}, dt {p['timestep']:g} s, "
                   f"nu dt/dx^2 {p['viscous_number']:.3f}, defrag cadence {summary.get('defrag_cadence')}): every sample "
                   f"(a defrag boundary), the whole fluid: speed_* = the particle of the largest |v|, meridional_* = of "
                   f"the largest meridional speed (m/s; where it is, v_away, its density and pressure); background = the "
                   f"polar caps' median pressure; the per-particle meridional rms with and without the particles whose "
                   f"meridional speed exceeds {FAST:g} m/s")
        write_table(FAST_DATA / f"short_samples_{run}.csv", header, rows, comment)
        # the sites
        site_rows, site_sample_rows = [], []
        flips = pairs = 0
        with np.load(directory / "fast.npz") as archive:
            steps = archive["steps"]
            positions = [archive[f"positions_{index:03d}"].astype(np.float64) for index in range(len(steps))]
            velocities = [archive[f"velocities_{index:03d}"].astype(np.float64) for index in range(len(steps))]
            densities = [archive[f"densities_{index:03d}"].astype(np.float64) for index in range(len(steps))]
            pressures = [archive[f"pressures_{index:03d}"].astype(np.float64) for index in range(len(steps))]
        sample_of = np.concatenate([np.full(len(block), index) for index, block in enumerate(positions)]) \
            if positions else np.zeros(0, dtype=np.int64)
        if sample_of.size:
            everything = np.concatenate(positions)
            every_velocity = np.concatenate(velocities)
            located = resolution.locate(everything, every_velocity)
            first_layer = located["distance"] < FIRST_LAYER
            feet = np.empty_like(everything)
            for sphere in ("inner", "outer"):
                chosen = located["sphere"] == sphere
                unit = everything[chosen] / np.linalg.norm(everything[chosen], axis=1)[:, None]
                feet[chosen] = unit * resolution.radii[sphere]
            away = located["v_away"]
            # sites from the first-layer particles that move fast along the normal, the fastest first
            driving = np.flatnonzero(first_layer & (np.abs(away) > FAST))
            site = np.full(everything.shape[0], -1, dtype=np.int64)
            site[driving] = _sites(feet[driving], np.argsort(-np.abs(away[driving])), 2.0 * resolution.spacing)
            every_density, every_pressure = np.concatenate(densities), np.concatenate(pressures)
            for number in range(int(site.max()) + 1 if driving.size else 0):
                members = np.flatnonzero(site == number)
                series = {}
                for member in members:                              # per sample: the fastest member
                    sample = int(sample_of[member])
                    if sample not in series or abs(away[member]) > abs(away[series[sample]]):
                        series[sample] = member
                ordered = sorted(series)
                signs = ""
                site_flips = site_pairs = 0
                for position_in_list, sample in enumerate(ordered):
                    member = series[sample]
                    step = int(steps[sample])
                    signs += "+" if away[member] > 0 else "-"
                    site_sample_rows.append([run, number, step, step * p["timestep"], float(away[member]),
                                             float(located["distance"][member]), float(every_density[member]),
                                             float(every_pressure[member]),
                                             float(every_pressure[member] - background.get(step, float("nan")))])
                    if position_in_list and ordered[position_in_list - 1] == sample - 1:
                        site_pairs += 1
                        site_flips += int(np.sign(away[member]) != np.sign(away[series[sample - 1]]))
                flips += site_flips
                pairs += site_pairs
                strongest = members[int(np.argmax(np.abs(away[members])))]
                site_rows.append([run, number, located["sphere"][strongest], float(located["theta"][strongest]),
                                  float(located["phi"][strongest]), float(located["support_percent"][strongest]),
                                  len(ordered), float(steps[ordered[0]] * p["timestep"]),
                                  float(steps[ordered[-1]] * p["timestep"]), float(np.abs(away[members]).max()),
                                  float(np.min(located["distance"][members])), site_pairs, site_flips, signs])
        write_table(FAST_DATA / f"short_sites_{run}.csv",
                    ["run", "site", "sphere", "theta_deg", "phi_deg", "support_percent", "samples_active", "time_first",
                     "time_last", "v_away_maximum", "distance_minimum_over_dx", "adjacent_pairs", "sign_changes",
                     "signs_of_v_away"], site_rows,
                    f"spherical Couette {run}: the sites of the fast first-layer particles (distance < {FIRST_LAYER:g} dx, "
                    f"|v_away| > {FAST:g} m/s; a site = the foot points within 2 dx of its fastest member); adjacent_pairs "
                    f"= pairs of consecutive samples ({summary.get('defrag_cadence')} steps apart) in which the site is "
                    f"active, sign_changes = those in which v_away changed sign; signs_of_v_away = one sign per active "
                    f"sample (+ away from the wall)")
        write_table(FAST_DATA / f"short_site_samples_{run}.csv",
                    ["run", "site", "step", "time", "v_away", "distance_over_dx", "density", "pressure",
                     "pressure_minus_background"], site_sample_rows,
                    f"spherical Couette {run}: per site and active sample, its fastest first-layer particle")
        maximum = [float(row["speed_maximum"]) for row in samples]
        fast_counts = [int(row["count_meridional_above_fast"]) for row in samples]
        high_counts = [int(row["count_meridional_above_high"]) for row in samples]
        opposite = same = 0
        for row in site_sample_rows:
            if abs(row[4]) > FAST and np.isfinite(row[8]):
                if (row[4] > 0) == (row[8] < 0):
                    opposite += 1
                else:
                    same += 1
        summary_rows.append([run, p["ratio"], p["c0"], p["cfl"], p["timestep"], p["viscous_number"],
                             summary.get("defrag_cadence"), len(samples), summary["t_end"], max(maximum),
                             float(np.median(maximum)), sum(count > 0 for count in fast_counts),
                             sum(count > 0 for count in high_counts), max(fast_counts), float(np.median(fast_counts)),
                             max(high_counts), len(site_rows), pairs, flips, opposite, same,
                             float(np.median([float(row["meridional_rms"]) for row in samples]) / scale),
                             float(np.median([float(row["meridional_rms_without_fast"]) for row in samples]) / scale),
                             summary["lost"], summary["steps_per_second"]])
        print(f"[fast] short {run}: {summary_rows[-1]}", flush=True)
    if summary_rows:
        write_table(FAST_DATA / "short_summary.csv",
                    ["run", "R1_over_h", "c0", "C_CFL", "dt", "nu_dt_over_dx2", "defrag_cadence", "samples", "t_end",
                     "speed_maximum_max", "speed_maximum_median", "samples_with_fast", "samples_with_above_0p2",
                     "fast_count_max", "fast_count_median", "above_0p2_count_max", "sites", "adjacent_pairs",
                     "sign_changes", "away_low_or_toward_high", "away_high_or_toward_low",
                     "meridional_rms_median_over_omega_R1", "meridional_rms_without_fast_median_over_omega_R1", "lost",
                     "steps_per_second"], summary_rows,
                    f"spherical Couette, the short runs: fast = meridional speed > {FAST:g} m/s; sites, adjacent_pairs, "
                    f"sign_changes as short_sites_<run>.csv (summed); away_low_or_toward_high = site samples with "
                    f"v_away > 0 and pressure below the background or v_away < 0 and above; steps_per_second includes "
                    f"the per-step drain of --trace-steps")
    return 0


# ---------------------------------------------------------------------------------------------------------- trace

def _scheme(p: dict) -> terms.Scheme:
    return terms.Scheme(support=p["support"], spacing=p["spacing"], timestep=p["timestep"], sound=p["c0"],
                        viscosity=p["nu"], omega=p["omega"])


def command_trace(arguments) -> int:
    """Part 3: every trace_event<k>.npz of the runs: per step the target's state, the GPU's acceleration and density
    change against the host's terms, the wall pairs' 1 / t_ij, the matrices, K dt; the neighbours; the one-step
    Jacobian's eigenvalues."""
    summary_rows, layer_rows = [], []
    for run in arguments.runs.split(","):
        directory = OUT_ROOT / run
        events = sorted(directory.glob("trace_event*.npz"))
        if not events:
            continue
        p = summary_of(run)["parameters"] if (directory / "summary.json").exists() else None
        if p is None:
            from experiment.wall_crossing.spherical_couette import parameters
            p = parameters(run)
        scheme = _scheme(p)
        walls = terms.Walls(directory / "pole_walls.npz")
        with np.load(directory / "signed_distance.npz") as archive:
            texture = terms.SignedDistanceTexture(archive["values"], archive["origin"], float(archive["spacing"]))
        dt, dx = scheme.timestep, scheme.spacing
        for path in events:
            event = int(path.stem[-2:])
            with np.load(path) as archive:
                steps = archive["steps"]
                targets = archive["targets"]
                records = []
                for k in range(len(steps)):
                    records.append({name: archive[f"{name}_{k:03d}"] for name in
                                    ("rows", "position_voxel_id", "velocity_mass", "density_pressure", "acceleration",
                                     "shift", "correction_inverse", "density_gradient_kernel_sum",
                                     "wall_crossing_fluid_inverse", "density")})
            rows, neighbour_rows = [], []
            previous = None
            closure_force, closure_density = [], []
            amplitudes: dict = {}
            for k, record in enumerate(records):
                target = int(targets[k])
                x = record["position_voxel_id"][:, :3].astype(np.float64)
                v = record["velocity_mass"][:, :3].astype(np.float64)
                mass = record["velocity_mass"][:, 3].astype(np.float64)
                density = record["density"]
                pressure = record["density_pressure"][:, 1].astype(np.float64)
                others = np.arange(len(x)) != target
                g = terms.geometry(scheme, walls, texture, x[target], x[others], mass[others] / density[others])
                stored = terms.unpack_stored_inverse(record["correction_inverse"][target])
                stored_fluid = terms.unpack_stored_inverse(record["wall_crossing_fluid_inverse"][target])
                kernel_sum = float(record["density_gradient_kernel_sum"][target, 3])
                force = terms.force_terms(scheme, g, v[target], float(density[target]), float(pressure[target]),
                                          float(mass[target]), v[others], density[others], pressure[others],
                                          correction=stored, fluid_inverse=stored_fluid, kernel_sum=kernel_sum)
                radius = float(np.linalg.norm(x[target]))
                inner = radius < 0.5 * (INNER + OUTER)
                normal = (x[target] / radius) * (1.0 if inner else -1.0)
                gpu = record["acceleration"][target, :3].astype(np.float64)
                shift = record["shift"][target, :3].astype(np.float64)
                stiffness = terms.viscous_stiffness(scheme, g, float(mass[target]), density[others], correction=stored)
                total_stiffness = stiffness["fluid"] + stiffness["wall"]
                eigenvalue = float(np.max(np.real(np.linalg.eigvals(total_stiffness)))) * dt
                # the wall's velocity where the particle is (the body's rotation), for the relative velocity
                wall_here = np.cross([0.0, 0.0, scheme.omega], x[target]) if inner else np.zeros(3)
                relative = v[target] - wall_here
                weights = g["wall_volumes"] * np.linalg.norm(g["wall_gradient"], axis=1)
                line = [run, event, int(steps[k]), float(steps[k] * dt), "inner" if inner else "outer",
                        float(g["sigma"] / dx), float(v[target] @ normal), float(np.linalg.norm(relative - (relative @ normal) * normal)),
                        float(density[target]), float(pressure[target]), float(gpu @ normal),
                        float(force["total"] @ normal), float(force["pressure_fluid"] @ normal),
                        float(force["pressure_wall"] @ normal), float(force["pressure_wall_self"] @ normal),
                        float(force["viscous_fluid"] @ normal), float(force["viscous_wall"] @ normal),
                        float(np.linalg.norm(gpu - force["total"]) / max(np.linalg.norm(gpu), 1e-300)),
                        int(force["sum_form"])]
                closure_force.append(line[-2])
                # the density pass of this step: rho of the step before
                if previous is not None:
                    index_of = {int(row): position for position, row in enumerate(previous["rows"])}
                    before = np.array([previous["density"][index_of[int(row)]] if int(row) in index_of else density[position]
                                       for position, row in enumerate(record["rows"])])
                    rate = terms.density_terms(scheme, g, v[target], float(before[target]), v[others], before[others],
                                               mass[others], correction=stored, fluid_inverse=stored_fluid)
                    change = float(density[target] - before[target])
                    line += [change, rate["total"] * dt, rate["drift_fluid"] * dt, rate["drift_wall"] * dt,
                             rate["diffusion_fluid"] * dt, rate["diffusion_wall"] * dt]
                    closure_density.append(abs(change - rate["total"] * dt) / max(abs(change), 1e-12))
                    moved = x[target] - previous["position_voxel_id"][index_of[int(record["rows"][target])], :3].astype(np.float64)
                    line += [float(np.linalg.norm(moved) / dx), float(moved @ normal / dx)]
                else:
                    line += [float("nan")] * 8
                line += [float(shift @ normal / dx), float(np.linalg.norm(shift) / dx), int(g["factor"].size),
                         float(g["factor"].min()), float((g["factor"] * weights).sum() / weights.sum()),
                         float(g["factor"].max()), float(g["phi"].min() / dx), float(g["determinant"]),
                         float(g["condition"]), float(g["fluid_determinant"]), float(g["fluid_condition"]),
                         float(record["wall_crossing_fluid_inverse"][target, 6]), kernel_sum, int(g["inside"].sum()),
                         float(normal @ stiffness["fluid"] @ normal * dt), float(normal @ stiffness["wall"] @ normal * dt),
                         eigenvalue, float(-(gpu @ normal) * dt / (v[target] @ normal)),
                         abs(float(v[target] @ normal) / rows[-2][6]) if len(rows) >= 2 else float("nan")]
                rows.append(line)
                # the neighbours within h: their state, and the size of their step-to-step velocity change
                distance = np.linalg.norm(x - x[target], axis=1)
                near = np.flatnonzero(distance < scheme.support)
                sigma_near = [texture.corrected(x[row]) / dx for row in near]
                for position, row in enumerate(near):
                    identity = int(record["rows"][row])
                    neighbour_rows.append([int(steps[k]), identity, int(row == target),
                                           *[float(value) for value in x[row]], float(distance[row] / dx),
                                           float(sigma_near[position]), *[float(value) for value in v[row]],
                                           float(v[row] @ normal), float(density[row]), float(pressure[row])])
                    if previous is not None and identity in index_of:
                        jump = float(np.linalg.norm(v[row] - previous["velocity_mass"][index_of[identity], :3].astype(np.float64)))
                        entry = amplitudes.setdefault(identity, {"jumps": [], "distance": [], "sigma": []})
                        entry["jumps"].append(jump)
                        entry["distance"].append(float(distance[row] / dx))
                        entry["sigma"].append(float(sigma_near[position]))
                previous = record
            header = ["run", "event", "step", "time", "sphere", "distance_over_dx", "v_away", "v_tangential_relative",
                      "density", "pressure", "a_away_gpu", "a_away_host", "a_away_pressure_fluid", "a_away_pressure_wall",
                      "a_away_pressure_wall_own_pressure_part", "a_away_viscous_fluid", "a_away_viscous_wall",
                      "acceleration_closure", "pressure_sum_form", "density_change_gpu", "density_change_host",
                      "density_change_drift_fluid", "density_change_drift_wall", "density_change_diffusion_fluid",
                      "density_change_diffusion_wall", "displacement_over_dx", "displacement_away_over_dx",
                      "shift_away_over_dx", "shift_over_dx", "wall_pairs", "inverse_t_minimum", "inverse_t_weighted_mean",
                      "inverse_t_maximum", "phi_minimum_over_dx", "matrix_determinant", "matrix_condition",
                      "fluid_matrix_determinant", "fluid_matrix_condition", "fluid_matrix_condition_estimate_gpu",
                      "kernel_sum", "fluid_neighbours", "viscous_step_number_fluid_normal",
                      "viscous_step_number_wall_normal", "viscous_step_number_largest_eigenvalue",
                      "effective_step_number", "growth_over_two_steps"]
            comment = (f"spherical Couette {run}, trace event {event}: one fluid particle after each of {len(steps)} steps "
                       f"from step {int(steps[0])} (dt {dt:g} s): the state as read back (x_(n+1), v_(n+1/2), rho_(n+1), "
                       f"P_(n+1)); distance = the pair pass's sigma_i (the texture's sample, corrected) in dx; *_away = "
                       f"along the wall's normal into the fluid; a_away_gpu = force's result read back (m/s^2), "
                       f"a_away_host and its four parts = the host's float64 terms on the same state (the wall's "
                       f"pressure part includes own_pressure_part = the 2 p_i term of the sum form); acceleration_closure "
                       f"= |a_gpu - a_host| / |a_gpu| (vectors); density_change_* = this step's change (kg/m^3), the GPU's "
                       f"and the host's dt x terms (x, v of this step, rho of the step before); displacement = from the "
                       f"step before; shift = the particle shifting vector force stored (applied in the next step); "
                       f"inverse_t = 1 + d / max(phi, floor) over the wall pairs (weighted by V_j |grad W|); matrix_* = "
                       f"the regularized correction matrix (all neighbours) and A_f (fluid only): determinant, 2-norm "
                       f"condition number; viscous_step_number = K dt (see the module comment), the normal-normal part "
                       f"of the fluid and of the wall pairs, and the largest eigenvalue of K dt; effective_step_number "
                       f"= -a_away_gpu dt / v_away (every term: 2 = the kick reverses v_away exactly); "
                       f"growth_over_two_steps = |v_away| / |v_away two steps before|")
            write_table(FAST_DATA / f"trace_{run}_event{event:02d}.csv", header, rows, comment)
            if event in NEIGHBOUR_TABLES.get(run, (0,)):
                write_table(FAST_DATA / f"trace_{run}_event{event:02d}_neighbours.csv",
                            ["step", "row", "is_target", "x", "y", "z", "distance_to_target_over_dx",
                             "distance_over_dx", "v_x", "v_y", "v_z", "v_along_target_normal", "density", "pressure"],
                            neighbour_rows,
                            f"spherical Couette {run}, trace event {event}: every fluid particle within h of the traced "
                            f"one, every step (row = its pool row, constant within the trace; distance_over_dx = its own "
                            f"sigma)", compress=True)
            amplitude_rows = [[run, event, identity, float(np.mean(entry["distance"])), float(np.mean(entry["sigma"])),
                               float(np.mean(entry["jumps"])), float(np.max(entry["jumps"])), len(entry["jumps"])]
                              for identity, entry in amplitudes.items()]
            amplitude_rows.sort(key=lambda row: -row[5])
            write_table(FAST_DATA / f"trace_{run}_event{event:02d}_neighbour_summary.csv",
                        ["run", "event", "row", "distance_to_target_over_dx_mean", "distance_over_dx_mean",
                         "velocity_jump_mean", "velocity_jump_max", "steps"], amplitude_rows,
                        f"spherical Couette {run}, trace event {event}: per particle within h of the traced one, the "
                        f"mean and largest |v_(k) - v_(k-1)| between consecutive steps (m/s), largest first")
            # the one-step Jacobian with the neighbours held: at the first two steps (the two phases), at their mean,
            # and at the mean with dt / 2
            jacobian_rows = []

            def eigen(label: str, position, velocity, density_value, record, target, timestep=None):
                x = record["position_voxel_id"][:, :3].astype(np.float64)
                others = np.arange(len(x)) != target
                jacobian = terms.one_step_jacobian(
                    scheme, walls, texture, position, velocity, density_value,
                    float(record["velocity_mass"][target, 3]), x[others],
                    record["velocity_mass"][others, :3].astype(np.float64), record["density"][others],
                    record["density_pressure"][others, 1].astype(np.float64),
                    record["velocity_mass"][others, 3].astype(np.float64), timestep=timestep)
                values = np.linalg.eigvals(jacobian)
                order = np.argsort(-np.abs(values))
                here = terms.geometry(scheme, walls, texture, position, x[others],
                                      record["velocity_mass"][others, 3].astype(np.float64) / record["density"][others])
                stiff = terms.viscous_stiffness(scheme, here, float(record["velocity_mass"][target, 3]),
                                                record["density"][others])
                number = float(np.max(np.real(np.linalg.eigvals(stiff["fluid"] + stiff["wall"])))) * dx ** 2 / scheme.viscosity
                jacobian_rows.append([run, event, label, dt if timestep is None else timestep,
                                      float(here["sigma"] / dx), float(np.abs(values[order[0]])),
                                      float(np.real(values[order[0]])), float(np.imag(values[order[0]])),
                                      float(np.real(values).min()), number,
                                      number * scheme.viscosity * (dt if timestep is None else timestep) / dx ** 2,
                                      float(here["factor"].max())])
                return values

            # S = K dx^2 / nu of every particle within h of the target at the first traced step, by its distance to the
            # wall (their neighbours are all inside the kept ball of 2 h)
            start = records[0]
            start_x = start["position_voxel_id"][:, :3].astype(np.float64)
            start_mass = start["velocity_mass"][:, 3].astype(np.float64)
            for row in np.flatnonzero(np.linalg.norm(start_x - start_x[int(targets[0])], axis=1) < 0.999 * scheme.support):
                rest = np.arange(len(start_x)) != row
                g = terms.geometry(scheme, walls, texture, start_x[row], start_x[rest], start_mass[rest] / start["density"][rest])
                stiffness = terms.viscous_stiffness(scheme, g, float(start_mass[row]), start["density"][rest])
                layer_rows.append([run, event, float(g["sigma"] / dx), int(g["factor"].size),
                                   float(np.max(np.real(np.linalg.eigvals(stiffness["fluid"] + stiffness["wall"])))
                                         * dx ** 2 / scheme.viscosity),
                                   float(np.max(np.real(np.linalg.eigvals(stiffness["fluid"]))) * dx ** 2 / scheme.viscosity)])
            first, second = records[0], records[1]
            t0, t1 = int(targets[0]), int(targets[1])
            x0 = first["position_voxel_id"][t0, :3].astype(np.float64)
            x1 = second["position_voxel_id"][t1, :3].astype(np.float64)
            v0 = first["velocity_mass"][t0, :3].astype(np.float64)
            v1 = second["velocity_mass"][t1, :3].astype(np.float64)
            rho0, rho1 = float(first["density"][t0]), float(second["density"][t1])
            eigen("step 0 state", x0, v0, rho0, first, t0)
            eigen("step 1 state", x1, v1, rho1, second, t1)
            middle = (0.5 * (x0 + x1), 0.5 * (v0 + v1), 0.5 * (rho0 + rho1))
            eigen("mean of steps 0 and 1", *middle, first, t0)
            eigen("mean, dt / 2", *middle, first, t0, timestep=0.5 * dt)
            eigen("mean, dt x 0.75", *middle, first, t0, timestep=0.75 * dt)
            normal = (x0 / np.linalg.norm(x0)) * (1.0 if np.linalg.norm(x0) < 0.5 * (INNER + OUTER) else -1.0)
            for offset in (-0.05, 0.05, 0.1, 0.15, 0.2, -0.1, -0.15, -0.2, -0.3, 0.3):
                eigen(f"mean moved {offset:+.2f} dx along the normal", middle[0] + offset * dx * normal, middle[1], middle[2],
                      first, t0)
            write_table(FAST_DATA / f"trace_{run}_event{event:02d}_jacobian.csv",
                        ["run", "event", "state", "dt", "distance_over_dx", "largest_modulus", "its_real_part",
                         "its_imaginary_part", "most_negative_real_part", "S_largest_eigenvalue",
                         "viscous_step_number", "inverse_t_maximum"], jacobian_rows,
                        f"spherical Couette {run}, trace event {event}: the eigenvalues of one step of the traced particle "
                        f"with its neighbours held, (x, v, rho) -> (x', v', rho') (the host's terms, central "
                        f"differences): a modulus above 1 grows; a real part below -1 changes sign every step; S and "
                        f"the viscous step number K dt at the same place (phi's floor is 0.25 dx: nearer than that "
                        f"1 / t_ij no longer grows)")
            v_away = np.array([row[6] for row in rows])
            changes = int((np.sign(v_away[1:]) != np.sign(v_away[:-1])).sum())
            viscous = np.array([row[15] + row[16] for row in rows])
            total = np.array([row[10] for row in rows])
            summary_rows.append([run, event, int(steps[0]), len(steps), rows[0][4], float(np.mean([row[5] for row in rows])),
                                 float(np.min([row[5] for row in rows])), float(np.max([row[5] for row in rows])),
                                 float(np.abs(v_away).max()), float(np.abs(v_away[:10]).mean()),
                                 float(np.abs(v_away[-10:]).mean()), changes, len(steps) - 1,
                                 float(np.median(np.abs(viscous) / np.maximum(np.abs(total), 1e-300))),
                                 float(np.median(-total * dt / v_away)), float(np.median([row[43] for row in rows])),
                                 float(np.median(closure_force)), float(np.max(closure_force)),
                                 float(np.median(closure_density)) if closure_density else float("nan"),
                                 jacobian_rows[0][8], jacobian_rows[1][8], jacobian_rows[2][8], jacobian_rows[3][8],
                                 jacobian_rows[4][8]])
            print(f"[fast] trace {run} event {event}: {summary_rows[-1]}", flush=True)
    if layer_rows:
        write_table(FAST_DATA / "stability_by_layer.csv",
                    ["run", "event", "distance_over_dx", "wall_pairs", "S_largest_eigenvalue", "S_fluid_pairs_only"],
                    layer_rows,
                    "spherical Couette, the traces' first step: S = K dx^2 / nu (the largest eigenvalue) of every fluid "
                    "particle within h of the traced one, with its distance to the wall (sigma_i; beyond h = 4 dx no wall "
                    "pair is left: the interior's value) and the number of its wall pairs")
    if summary_rows:
        write_table(FAST_DATA / "trace_summary.csv",
                    ["run", "event", "first_step", "steps", "sphere", "distance_mean_over_dx", "distance_min_over_dx",
                     "distance_max_over_dx", "v_away_abs_maximum", "v_away_abs_first_10", "v_away_abs_last_10",
                     "sign_changes", "step_pairs", "viscous_share_of_a_away_median", "minus_a_dt_over_v_median",
                     "viscous_step_number_eigenvalue_median", "acceleration_closure_median", "acceleration_closure_max",
                     "density_closure_median", "eigenvalue_step_0_state", "eigenvalue_step_1_state", "eigenvalue_mean_state",
                     "eigenvalue_mean_state_half_dt", "eigenvalue_mean_state_0p75_dt"], summary_rows,
                    "spherical Couette, the traces: sign_changes = consecutive steps between which v_away changed sign; "
                    "viscous_share = |viscous parts| / |a_away_gpu|; minus_a_dt_over_v = -a_away dt / v_away (2 = the "
                    "velocity is exactly reversed by the kick); closures: host against GPU; eigenvalue_* = the most "
                    "negative real eigenvalue of the one-step map of the traced particle with its neighbours held "
                    "(trace_<run>_event<k>_jacobian.csv): below -1 = grows, changing sign every step")
    return 0


# ------------------------------------------------------------------------------------------------------ stability

def command_stability(arguments) -> int:
    """The viscous step number K dt of every first-layer fluid particle of the polar caps (poles.npz of a run with
    --pole-cap; the caps are 15 degrees wide, the particles within 10 degrees have all their neighbours in them):
    S = K dx^2 / nu (the largest eigenvalue and the normal-normal part) against the particle's distance to the wall."""
    from scipy.spatial import cKDTree
    rows, band_rows = [], []
    for run in arguments.runs.split(","):
        directory = OUT_ROOT / run
        if not (directory / "poles.npz").exists() or not (directory / "summary.json").exists():
            continue
        p = summary_of(run)["parameters"]
        scheme = _scheme(p)
        walls = terms.Walls(directory / "pole_walls.npz")
        signed = directory / "signed_distance.npz"
        if not signed.exists():
            signed = next(OUT_ROOT / name / "signed_distance.npz" for name in WALL_FILES[p["ratio"]]
                          if (OUT_ROOT / name / "signed_distance.npz").exists())
        with np.load(signed) as archive:
            texture = terms.SignedDistanceTexture(archive["values"], archive["origin"], float(archive["spacing"]))
        resolution = Resolution.get(p["ratio"], run if run.endswith("_walls") else None)
        dx, dt = scheme.spacing, scheme.timestep
        run_rows = []
        with np.load(directory / "poles.npz") as archive:
            times = archive["times"]
            chosen_samples = [index for index in range(1, len(times)) if (index - 1) % arguments.every == 0]
            for index in chosen_samples:
                positions = archive[f"positions_{index:03d}"].astype(np.float64)
                velocities = archive[f"velocities_{index:03d}"].astype(np.float64)
                densities = archive[f"densities_{index:03d}"].astype(np.float64)
                masses = archive[f"masses_{index:03d}"].astype(np.float64)
                radius = np.linalg.norm(positions, axis=1)
                angle = np.degrees(np.arctan2(np.hypot(positions[:, 0], positions[:, 1]), np.abs(positions[:, 2])))
                tree = cKDTree(positions)
                candidates = np.flatnonzero((angle < 10.0) & (radius < INNER + 0.75 * dx))
                located = resolution.locate(positions[candidates], velocities[candidates])
                for position_in_list, row in enumerate(candidates):
                    if located["distance"][position_in_list] >= FIRST_LAYER:
                        continue
                    near = np.asarray(tree.query_ball_point(positions[row], scheme.support), dtype=np.int64)
                    near = near[near != row]
                    g = terms.geometry(scheme, walls, texture, positions[row], positions[near], masses[near] / densities[near])
                    stiffness = terms.viscous_stiffness(scheme, g, float(masses[row]), densities[near])
                    total = stiffness["fluid"] + stiffness["wall"]
                    normal = located["normal"][position_in_list]
                    unit = dx ** 2 / scheme.viscosity
                    rho = math.hypot(positions[row, 0], positions[row, 1])
                    v_rho = (positions[row, 0] * velocities[row, 0] + positions[row, 1] * velocities[row, 1]) / max(rho, 1e-300)
                    run_rows.append([run, float(times[index]), "N" if positions[row, 2] > 0 else "S",
                                     float(angle[row]), float(located["phi"][position_in_list]),
                                     float(g["sigma"] / dx), float(located["support_percent"][position_in_list]),
                                     float(np.max(np.real(np.linalg.eigvals(total))) * unit),
                                     float(normal @ stiffness["fluid"] @ normal * unit),
                                     float(normal @ stiffness["wall"] @ normal * unit),
                                     float(np.max(np.real(np.linalg.eigvals(total))) * dt),
                                     float(math.hypot(v_rho, velocities[row, 2])), float(located["v_away"][position_in_list])])
        rows += run_rows
        if run_rows:
            sigma = np.array([row[5] for row in run_rows])
            number = np.array([row[7] for row in run_rows])
            fast = np.array([row[11] for row in run_rows]) > FAST
            edges = np.arange(0.28, 0.62, 0.02)
            for low, high in zip(edges[:-1], edges[1:]):
                inside = (sigma >= low) & (sigma < high)
                if inside.sum() == 0:
                    continue
                band_rows.append([run, p["ratio"], p["viscous_number"], float(low), float(high), int(inside.sum()),
                                  float(np.median(number[inside])), float(number[inside].min()), float(number[inside].max()),
                                  float(np.median(number[inside]) * p["viscous_number"]),
                                  float(number[inside].max() * p["viscous_number"]),
                                  100.0 * float((number[inside] * p["viscous_number"] > 2.0).mean()), int(fast[inside].sum())])
            print(f"[fast] stability {run}: {len(run_rows)} first-layer particle-samples; K dt > 2: "
                  f"{int((number * p['viscous_number'] > 2.0).sum())}; fast among them "
                  f"{int((fast & (number * p['viscous_number'] > 2.0)).sum())} of {int(fast.sum())} fast", flush=True)
    write_table(FAST_DATA / "stability_first_layer.csv",
                ["run", "time", "pole", "angle_to_axis_deg", "phi_deg", "distance_over_dx", "support_percent",
                 "S_largest_eigenvalue", "S_fluid_normal", "S_wall_normal", "K_dt_largest_eigenvalue", "meridional_speed",
                 "v_away"], rows,
                f"spherical Couette: every fluid particle within 10 deg of the z axis and {FIRST_LAYER:g} dx of the inner "
                f"mesh (distance = the pair pass's sigma_i), every {arguments.every} sample(s) of the runs' polar caps: "
                f"S = K dx^2 / nu (K: a_v = -K (v_i - v_ref), the neighbours held; the largest eigenvalue; the "
                f"normal-normal part of the fluid pairs and of the wall pairs), K dt = S x nu dt / dx^2 of that run")
    write_table(FAST_DATA / "stability_by_distance.csv",
                ["run", "R1_over_h", "nu_dt_over_dx2", "distance_low_over_dx", "distance_high_over_dx", "particle_samples",
                 "S_median", "S_minimum", "S_maximum", "K_dt_median", "K_dt_maximum", "percent_with_K_dt_above_2",
                 "fast_particle_samples"], band_rows,
                "spherical Couette: stability_first_layer.csv in bands of the distance to the wall")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    support = sub.add_parser("support")
    support.add_argument("--spots", type=int, default=20)
    support.add_argument("--walls-run", default="", help="one more set of walls: the pole_walls.npz of this run (run C)")
    sub.add_parser("existing")
    short = sub.add_parser("short")
    short.add_argument("--runs", default=",".join(SHORT_RUNS))
    trace = sub.add_parser("trace")
    trace.add_argument("--runs", default=",".join(SHORT_RUNS))
    stability = sub.add_parser("stability")
    stability.add_argument("--runs", default=",".join(SHORT_RUNS))
    stability.add_argument("--every", type=int, default=2)
    arguments = parser.parse_args()
    return {"support": command_support, "existing": command_existing, "short": command_short, "trace": command_trace,
            "stability": command_stability}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
