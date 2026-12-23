"""
spherical_couette_counter.py - thesis 5.6.2: the two spheres turning against each other (2026-12-23 brief; the runs cr_* of
spherical_couette.py, Omega_1 = 2, Omega_2 = -1 rad/s, Munson & Joseph 1971 figure 7). The analysis of a finished run:

    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_counter selftest --run cr_f10 --case-cache <pkl>
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_counter gate --name cr_f10
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_counter export --name cr_f10
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_counter table

Input: logs/spherical_couette/<name>/ (summary.json, window.npz, intervals/, sectors.npz, samples.csv). Every velocity is
the time-centred one (spherical_couette.py's docstring).

gate - the two conditions of the brief's section 3:
  steady         the kinetic energy (mean over the samples) and the binned meridional rms of the window's first and second
                 half differ by less than 0.5 %;
  axisymmetric   the binned meridional rms of the 8 azimuthal sectors (each its own (rho, z) averages over the window)
                 lie within 5 % of each other: (largest - smallest) / mean.
export - into claude/thesis_data/ch5_spherical_couette/counter/<name>/:
  sectors_<name>.csv      per sector: the meridional rms (window, each half), the rms of v_phi minus the full circle's
                          average, over Omega_1 R1 (as the brief defines it, and with the bins' different particle positions
                          taken out through the Stokes value at the particles);
  sectors_<name>.npz      the sectors' (rho, z) averages on the occupied bins;
  torque_flux_<name>.csv  the angular momentum flux through 9 spheres r / R1 = 1.1 ... 1.9,
                          T(r) = oint r sin(theta) [rho_0 <v_r v_phi> - mu r d(<v_phi> / r) / dr] dA;
  comparison_<name>.csv   the measured numbers against the reference solution's (the brief's section 4);
  analysis_<name>.json    everything above, with the settings of the fits.

Torque: <v_phi> = the Stokes value + a difference; the Stokes part gives 8 pi mu B exactly. The difference and the product
<v_r v_phi> are fitted over all bins (weights = particle counts, each bin at its particles' mean position) by
sin(theta) sum c_jk T_k(s) P_j(cos theta), s = the gap's radial coordinate in [-1, 1] (Chebyshev x Legendre); the integral
over the sphere is Gauss-Legendre. Second way ("local"): at every node of the sphere a weighted quadratic polynomial through
the bins within 3 dx.
Stream function: psi = sum c_nk (1 - s^2) T_k(s) (1 - mu^2) P_n'(mu) (zero on both spheres and on the axis), fitted to the
bins' (v_rho, v_z): v_r = (d psi / d theta) / (r^2 sin theta), v_theta = -(d psi / d r) / (r sin theta).
A bin's mean is not the value at a point: in both fits a bin's row is the basis averaged over SUBPOINTS^2 points spread over
the bin (those inside the shell), moved so that their mean is the particles' mean position.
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

from experiment.wall_crossing import spherical_couette as sc                                 # noqa: E402

COUNTER_DATA = sc.DATA / "counter"
TORQUE_RADII = np.arange(1.1, 1.95, 0.1)              # r / R1
STEADY_LIMIT = 0.005
SECTOR_LIMIT = 0.05
# the reference solution (axisymmetric spectral method, the brief's section 4): Re -> values; torque over the Stokes
# torque, meridional speeds over Omega_1 R1, psi over Omega_1 R2^3 (northern hemisphere), v_phi's rms difference from Stokes
REFERENCE = {
    125: {"torque_over_stokes": 1.1475, "vmerid_rms": 0.0391, "vmerid_max": 0.0910, "psi_outer": 25.75e-4,
          "psi_inner": -7.47e-4, "vphi_difference": 0.187},
    25: {"torque_over_stokes": 1.0093, "vmerid_rms": 0.0172, "vmerid_max": 0.0359, "psi_outer": 13.24e-4,
         "psi_inner": -0.93e-4, "vphi_difference": 0.0265},
}
LABELS = {
    "torque_over_stokes": "torque / Stokes torque (flux through 9 spheres, mean)",
    "vmerid_rms": "meridional speed, rms of the (rho, z) bins' averages / (Omega_1 R1)",
    "vmerid_rms_of_fit": "the same of the stream-function fit (volume rms)",
    "vmerid_max": "meridional speed, largest bin average / (Omega_1 R1)",
    "vmerid_max_of_fit": "the same of the stream-function fit",
    "psi_outer": "outer vortex, extreme psi / (Omega_1 R2^3), mean of the hemispheres",
    "psi_inner": "inner vortex, extreme psi / (Omega_1 R2^3), mean of the hemispheres",
    "vphi_difference": "rms of v_phi - Stokes over the rms of Stokes, (rho, z) bins' averages weighted by particles",
    "vphi_difference_of_fit": "the same of the fit of v_phi - Stokes (volume rms)",
}


def reference_value(reference: dict | None, key: str) -> float | None:
    """The reference's value of a row of LABELS (the fits' rows compare with the same quantity)."""
    return (reference or {}).get(key.removesuffix("_of_fit"))


# ------------------------------------------------------------------------------------------------------------- bases

def legendre(order: int, mu: np.ndarray) -> tuple:
    """(P, P'): P_n(mu) and dP_n/dmu for n = 0 .. order, arrays [n, ...]."""
    values = np.zeros((order + 1,) + mu.shape)
    slopes = np.zeros_like(values)
    values[0] = 1.0
    if order >= 1:
        values[1], slopes[1] = mu, 1.0
    for n in range(2, order + 1):
        values[n] = ((2 * n - 1) * mu * values[n - 1] - (n - 1) * values[n - 2]) / n
        slopes[n] = slopes[n - 2] + (2 * n - 1) * values[n - 1]
    return values, slopes


def chebyshev(order: int, s: np.ndarray) -> tuple:
    """(T, T'): T_k(s) and dT_k/ds for k = 0 .. order."""
    values = np.zeros((order + 1,) + s.shape)
    slopes = np.zeros_like(values)
    values[0] = 1.0
    if order >= 1:
        values[1], slopes[1] = s, 1.0
    for k in range(2, order + 1):
        values[k] = 2.0 * s * values[k - 1] - values[k - 2]
        slopes[k] = 2.0 * values[k - 1] + 2.0 * s * slopes[k - 1] - slopes[k - 2]
    return values, slopes


def gap_coordinate(radius: np.ndarray) -> tuple:
    scale = 2.0 / (sc.OUTER - sc.INNER)
    return scale * (radius - sc.INNER) - 1.0, scale


SUBPOINTS = 4
CHUNK = 4000


def bin_points(rho: np.ndarray, z: np.ndarray, spacing: float) -> list:
    """SUBPOINTS^2 arrays (rho, z, weight): points spread over each bin of size spacing (weight 0 outside the shell),
    moved so that each bin's weighted mean is its particles' mean position (rho, z)."""
    offsets = ((np.arange(SUBPOINTS) + 0.5) / SUBPOINTS - 0.5) * spacing
    centre_rho = (np.floor(rho / spacing) + 0.5) * spacing
    centre_z = (np.floor((z + sc.OUTER) / spacing) + 0.5) * spacing - sc.OUTER
    points = [(centre_rho + a, centre_z + b) for a in offsets for b in offsets]
    weights = [((np.hypot(x, y) >= sc.INNER) & (np.hypot(x, y) <= sc.OUTER)).astype(np.float64) for x, y in points]
    total = sum(weights)
    lone = total == 0.0
    weights = [np.where(lone, 1.0, weight) for weight in weights]
    total = np.where(lone, float(len(points)), total)
    shift_rho = rho - sum(w * x for w, (x, _) in zip(weights, points)) / total
    shift_z = z - sum(w * y for w, (_, y) in zip(weights, points)) / total
    return [(x + shift_rho, y + shift_z, w / total) for w, (x, y) in zip(weights, points)]


def solve_weighted(matrix_blocks, columns: int) -> tuple:
    """Least squares by the normal equations of column-scaled blocks (matrix, target): coefficients, rms residual."""
    normal, moment, square, rows = np.zeros((columns, columns)), np.zeros(columns), 0.0, 0.0
    for matrix, target, weight in matrix_blocks:
        weighted = matrix * weight[:, None]
        normal += weighted.T @ matrix
        moment += weighted.T @ target
        square += float((weight * target ** 2).sum())
        rows += float(weight.sum())
    scale = 1.0 / np.sqrt(np.maximum(np.diag(normal), 1e-300))
    solution = np.linalg.lstsq(normal * scale[:, None] * scale[None, :], moment * scale, rcond=1e-13)[0] * scale
    residual = max(square - 2.0 * float(solution @ moment) + float(solution @ normal @ solution), 0.0)
    return solution, math.sqrt(residual / rows)


class ShellFit:
    """f(r, theta) = sin(theta) sum_jk c_jk T_k(s) P_j(mu), fitted to bin values at the bins' mean positions."""

    def __init__(self, rho, z, values, count, radial: int, angular: int, spacing: float):
        self.radial, self.angular = radial, angular

        def blocks():
            for start in range(0, rho.size, CHUNK):
                rows = slice(start, start + CHUNK)
                matrix = 0.0
                for x, y, weight in bin_points(rho[rows], z[rows], spacing):
                    radius = np.hypot(x, y)
                    matrix = matrix + weight[:, None] * self._matrix(radius, y / radius)[0]
                yield matrix, values[rows], count[rows]
        self.coefficients, self.residual = solve_weighted(blocks(), (radial + 1) * (angular + 1))

    def _matrix(self, radius, mu) -> tuple:
        s, scale = gap_coordinate(radius)
        t, dt = chebyshev(self.radial, s)
        p, _ = legendre(self.angular, mu)
        sine = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
        shape = (radius.size, -1)
        value = np.einsum("ki,ji,i->ikj", t, p, sine).reshape(shape)
        slope = np.einsum("ki,ji,i->ikj", dt * scale, p, sine).reshape(shape)
        return value, slope

    def __call__(self, radius, mu) -> tuple:
        """(f, df/dr) at points."""
        value, slope = self._matrix(np.asarray(radius, float).ravel(), np.asarray(mu, float).ravel())
        return value @ self.coefficients, slope @ self.coefficients


class StreamFunction:
    """psi of the bins' meridional means (docstring): psi, v_r and v_theta at points."""

    def __init__(self, rho, z, v_rho, v_z, count, radial: int, angular: int, spacing: float):
        self.radial, self.angular = radial, angular

        def blocks():
            for start in range(0, rho.size, CHUNK):
                rows = slice(start, start + CHUNK)
                matrix_rho, matrix_z = 0.0, 0.0
                for x, y, weight in bin_points(rho[rows], z[rows], spacing):
                    radius = np.hypot(x, y)
                    mu, sine = y / radius, x / radius
                    _, matrix_r, matrix_theta = self._matrices(radius, mu)
                    matrix_rho = matrix_rho + weight[:, None] * (matrix_r * sine[:, None] + matrix_theta * mu[:, None])
                    matrix_z = matrix_z + weight[:, None] * (matrix_r * mu[:, None] - matrix_theta * sine[:, None])
                yield matrix_rho, v_rho[rows], count[rows]
                yield matrix_z, v_z[rows], count[rows]
        self.coefficients, self.residual = solve_weighted(blocks(), (radial + 1) * angular)

    def _matrices(self, radius, mu) -> tuple:
        s, scale = gap_coordinate(radius)
        t, dt = chebyshev(self.radial, s)
        g = (1.0 - s * s) * t
        dg = scale * (-2.0 * s * t + (1.0 - s * s) * dt)
        p, dp = legendre(self.angular, mu)
        n = np.arange(1, self.angular + 1)
        sine = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
        shape = (radius.size, -1)
        psi = np.einsum("ki,ni->ikn", g, (1.0 - mu * mu) * dp[1:]).reshape(shape)
        v_r = np.einsum("ki,ni->ikn", g / radius ** 2, (n * (n + 1.0))[:, None] * p[1:]).reshape(shape)
        v_theta = np.einsum("ki,ni->ikn", -dg / radius, sine * dp[1:]).reshape(shape)
        return psi, v_r, v_theta

    def __call__(self, radius, mu) -> tuple:
        psi, v_r, v_theta = self._matrices(np.asarray(radius, float).ravel(), np.asarray(mu, float).ravel())
        return psi @ self.coefficients, v_r @ self.coefficients, v_theta @ self.coefficients

    def extremes(self) -> dict:
        """The largest and smallest psi of each hemisphere with their places, and the largest meridional speed, on a
        grid of 401 radii x 721 angles."""
        radius = np.linspace(sc.INNER, sc.OUTER, 401)
        theta = np.linspace(0.0, math.pi, 721)
        grid_r, grid_theta = np.meshgrid(radius, theta, indexing="ij")
        values = [np.concatenate(parts) for parts in
                  zip(*[self(grid_r[k:k + 40], np.cos(grid_theta[k:k + 40])) for k in range(0, radius.size, 40)])]
        psi = values[0].reshape(grid_r.shape)
        speed = np.hypot(values[1], values[2]).reshape(grid_r.shape)
        out = {}
        for label, rows in (("north", slice(0, 361)), ("south", slice(360, 721))):
            part = psi[:, rows]
            for kind, index in (("max", int(np.argmax(part))), ("min", int(np.argmin(part)))):
                i, j = np.unravel_index(index, part.shape)
                out[f"psi_{label}_{kind}"] = float(part[i, j])
                out[f"psi_{label}_{kind}_r"] = float(radius[i])
                out[f"psi_{label}_{kind}_theta_degrees"] = float(np.degrees(theta[rows][j]))
        # the volume's rms of the fitted meridional speed
        volume_r, volume_mu, volume = shell_volume()
        _, v_r, v_theta = self(volume_r, volume_mu)
        out["speed_rms"] = math.sqrt(float((volume * (v_r ** 2 + v_theta ** 2)).sum() / volume.sum()))
        i, j = np.unravel_index(int(np.argmax(speed)), speed.shape)
        out.update(speed_max=float(speed[i, j]), speed_max_r=float(radius[i]),
                   speed_max_theta_degrees=float(np.degrees(theta[j])))
        return out


# ------------------------------------------------------------------------------------------------------ measurements

def local_fits(points: np.ndarray, places: np.ndarray, count: np.ndarray, columns: list, reach: float) -> list:
    """Weighted quadratic fits of the bin values (columns) at points: per column (value, d/drho, d/dz)."""
    from scipy.spatial import cKDTree
    lists = cKDTree(places).query_ball_point(points, r=reach)
    out = [np.full((points.shape[0], 3), np.nan) for _ in columns]
    for index, neighbours in enumerate(lists):
        if len(neighbours) < 10:
            continue
        offset = (places[neighbours] - points[index]) / reach
        weight = count[neighbours] * (1.0 - (offset ** 2).sum(axis=1)) ** 2
        x, y = offset[:, 0], offset[:, 1]
        basis = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        normal = (basis * weight[:, None]).T @ basis
        for column, values in enumerate(columns):
            solution = np.linalg.lstsq(normal, (basis * weight[:, None]).T @ values[neighbours], rcond=1e-12)[0]
            out[column][index] = solution[0], solution[1] / reach, solution[2] / reach
    return out


def shell_volume(nodes: int = 80) -> tuple:
    """Gauss-Legendre over the fluid's volume: radii, mu = cos(theta) and weights r^2 dr dmu (flat arrays)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    half = 0.5 * (sc.OUTER - sc.INNER)
    radius = half * x + 0.5 * (sc.OUTER + sc.INNER)
    grid_r, grid_mu = np.meshgrid(radius, x, indexing="ij")
    return grid_r.ravel(), grid_mu.ravel(), ((half * w * radius ** 2)[:, None] * w[None, :]).ravel()


def torque_flux(bins: dict, p: dict, radial: int, angular: int, nodes: int = 96) -> tuple:
    """(per sphere of TORQUE_RADII the convective, viscous and total flux, by the shell fit and by local fits; the volume
    rms of the fitted v_phi - Stokes over the volume rms of Stokes)."""
    mu_nodes, weights = np.polynomial.legendre.leggauss(nodes)
    sine = np.sqrt(1.0 - mu_nodes ** 2)
    radius_b = np.hypot(bins["rho"], bins["z"])
    v_r_v_phi = (bins["vrho_vphi"] * bins["rho"] + bins["vz_vphi"] * bins["z"]) / radius_b
    difference = bins["vphi"] - bins["exact"]
    shell_product = ShellFit(bins["rho"], bins["z"], v_r_v_phi, bins["count"], radial, angular, p["spacing"])
    shell_difference = ShellFit(bins["rho"], bins["z"], difference, bins["count"], radial, angular, p["spacing"])
    places = np.column_stack([bins["rho"], bins["z"]])
    stokes_torque = 8.0 * math.pi * p["mu"] * p["stokes_b"]
    rows = []
    for ratio in TORQUE_RADII:
        radius = ratio * sc.INNER
        area = 2.0 * math.pi * radius ** 2 * weights
        at = np.full(nodes, radius)
        product, _ = shell_product(at, mu_nodes)
        value, slope = shell_difference(at, mu_nodes)
        row = {"r_over_R1": float(ratio),
               "convective": float((area * radius * sine * sc.DENSITY * product).sum()),
               "viscous": stokes_torque - float((area * radius * sine * p["mu"] * (slope - value / radius)).sum())}
        points = np.column_stack([radius * sine, radius * mu_nodes])
        fit_product, fit_difference = local_fits(points, places, bins["count"], [v_r_v_phi, difference],
                                                 3.0 * p["spacing"])
        slope = fit_difference[:, 1] * sine + fit_difference[:, 2] * mu_nodes
        row["convective_local"] = float((area * radius * sine * sc.DENSITY * fit_product[:, 0]).sum())
        row["viscous_local"] = stokes_torque - float((area * radius * sine * p["mu"]
                                                      * (slope - fit_difference[:, 0] / radius)).sum())
        row["total"] = row["convective"] + row["viscous"]
        row["total_local"] = row["convective_local"] + row["viscous_local"]
        rows.append(row)
    volume_r, volume_mu, volume = shell_volume()
    stokes = sc.exact_vphi(volume_r, np.sqrt(1.0 - volume_mu ** 2), p["omega"], p["omega_outer"])
    fitted = shell_difference(volume_r, volume_mu)[0]
    return rows, math.sqrt(float((volume * fitted ** 2).sum() / (volume * stokes ** 2).sum()))


def spread(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "standard_deviation": float(values.std()), "smallest": float(values.min()),
            "largest": float(values.max()), "range_over_mean": float((values.max() - values.min()) / values.mean())}


def bins_of(accumulator: sc.Accumulator) -> dict:
    """The occupied bins' means, at the particles' mean position."""
    a = accumulator.arrays
    used = a["bin_count"] > 0
    count = a["bin_count"][used]
    names = {"rho": "rho", "z": "z", "vphi": "v", "exact": "exact", "exact2": "exact2", "vrho": "vrho", "vz": "vz",
             "vrho_vphi": "vrho_vphi", "vz_vphi": "vz_vphi", "halfkick": "halfkick"}
    return {"count": count, "used": used, **{key: a[f"bin_{column}"][used] / count for key, column in names.items()}}


def rms(count, *components) -> float:
    return math.sqrt(float((count * sum(component ** 2 for component in components)).sum() / count.sum()))


def fit_orders(p: dict) -> tuple:
    """(radial, angular) orders of the fits (chosen with the self test; the coarsest level has 20 bins across the gap)."""
    return (18, 16) if p["ratio"] <= 5 else (24, 24)


def load_run(name: str) -> tuple:
    out = sc.OUT_ROOT / name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    return out, summary, summary["parameters"]


def halves(out: pathlib.Path, summary: dict) -> list:
    """The window's intervals summed per half."""
    first, last = summary["steady_start_interval"], len(summary["intervals"])
    middle = (first + last) // 2
    if (last - first) % 2:
        raise SystemExit(f"the window has {last - first} intervals: not two equal halves")
    result = []
    for rows in (range(first, middle), range(middle, last)):
        total = None
        for index in rows:
            part = sc.Accumulator.load(out / "intervals" / f"interval_{index:03d}.npz")
            if total is None:
                total = part
            else:
                total.add(part)
        result.append(total)
    return result


def steadiness(out: pathlib.Path, summary: dict, p: dict) -> dict:
    scale = p["omega"] * sc.INNER
    rows = []
    for part in halves(out, summary):
        bins = bins_of(part)
        rows.append({"time_first": part.scalars["first_time"], "time_last": part.scalars["last_time"],
                     "samples": part.scalars["samples"],
                     "kinetic_energy": part.scalars["energy"] / part.scalars["samples"],
                     "vmerid_rms": rms(bins["count"], bins["vrho"], bins["vz"]) / scale,
                     "vphi_difference": part.measures(p)["vphi_error"]})
    out = {"halves": rows}
    for key in ("kinetic_energy", "vmerid_rms", "vphi_difference"):
        out[f"{key}_change"] = rows[1][key] / rows[0][key] - 1.0
    out["passed"] = abs(out["kinetic_energy_change"]) < STEADY_LIMIT and abs(out["vmerid_rms_change"]) < STEADY_LIMIT
    return out


def sector_measures(path: pathlib.Path, p: dict) -> tuple:
    """(the sectors' numbers, the arrays [quantity][sector, bin] of the window)."""
    scale = p["omega"] * sc.INNER
    with np.load(path) as archive:
        per_half = {key: archive[key] for key in ("count", "vphi", "exact", "vrho", "vz")}
        samples = archive["samples"].tolist()
    window = {key: value.sum(axis=0) for key, value in per_half.items()}

    def sector_rms(sums: dict, sector: int) -> float:
        used = sums["count"][sector] > 0
        count = sums["count"][sector][used]
        return rms(count, sums["vrho"][sector][used] / count, sums["vz"][sector][used] / count) / scale
    circle = {key: value.sum(axis=0) for key, value in window.items()}
    rows = []
    for sector in range(sc.SECTORS):
        used = window["count"][sector] > 0
        count, whole = window["count"][sector][used], circle["count"][used]
        difference = window["vphi"][sector][used] / count - circle["vphi"][used] / whole
        # the part of the difference that is only the particles' different places inside the bin
        places = window["exact"][sector][used] / count - circle["exact"][used] / whole
        rows.append({"sector": sector, "phi_from_degrees": -180.0 + 360.0 / sc.SECTORS * sector,
                     "phi_to_degrees": -180.0 + 360.0 / sc.SECTORS * (sector + 1),
                     "particle_samples": int(count.sum()), "vmerid_rms": sector_rms(window, sector),
                     "vmerid_rms_first_half": sector_rms({k: v[0] for k, v in per_half.items()}, sector),
                     "vmerid_rms_second_half": sector_rms({k: v[1] for k, v in per_half.items()}, sector),
                     "vphi_difference_rms": rms(count, difference) / scale,
                     "vphi_difference_rms_places_removed": rms(count, difference - places) / scale})
    summary = {"samples_per_half": samples, "sectors": rows}
    for key in ("vmerid_rms", "vmerid_rms_first_half", "vmerid_rms_second_half"):
        summary[f"{key}_spread"] = spread([row[key] for row in rows])["range_over_mean"]
    summary["vphi_difference_rms_largest"] = max(row["vphi_difference_rms"] for row in rows)
    summary["vphi_difference_rms_places_removed_largest"] = max(row["vphi_difference_rms_places_removed"] for row in rows)
    summary["passed"] = summary["vmerid_rms_spread"] < SECTOR_LIMIT
    return summary, window


def flow_measures(bins: dict, p: dict) -> dict:
    """The numbers of the comparison table from one set of bins."""
    scale, psi_scale = p["omega"] * sc.INNER, p["omega"] * sc.OUTER ** 3
    radial, angular = fit_orders(p)
    stream = StreamFunction(bins["rho"], bins["z"], bins["vrho"], bins["vz"], bins["count"], radial, angular, p["spacing"])
    extremes = stream.extremes()
    flux, vphi_difference_of_fit = torque_flux(bins, p, radial, angular)
    totals, local = spread([row["total"] for row in flux]), spread([row["total_local"] for row in flux])
    speed = np.hypot(bins["vrho"], bins["vz"])
    # the largest bin mean over the bins that hold at least a tenth of the median count (a thin bin is particle noise)
    full = bins["count"] >= 0.1 * np.median(bins["count"])
    top = np.flatnonzero(full)[int(np.argmax(speed[full]))]
    result = {
        "torque_over_stokes": totals["mean"] / p["torque_exact"],
        "vmerid_rms": rms(bins["count"], bins["vrho"], bins["vz"]) / scale,
        "vmerid_max": float(speed[top]) / scale,
        "psi_outer": 0.5 * (extremes["psi_north_max"] - extremes["psi_south_min"]) / psi_scale,
        "psi_inner": 0.5 * (extremes["psi_north_min"] - extremes["psi_south_max"]) / psi_scale,
        "vphi_difference": math.sqrt(float((bins["count"] * (bins["vphi"] - bins["exact"]) ** 2).sum()
                                           / (bins["count"] * bins["exact2"]).sum())),
        "vphi_difference_of_fit": vphi_difference_of_fit,
        "torque": totals, "torque_local": local, "torque_rows": flux, "torque_stokes": p["torque_exact"],
        "vmerid_max_place": [float(bins["rho"][top]), float(bins["z"][top])],
        "vmerid_max_of_fit": extremes["speed_max"] / scale, "vmerid_rms_of_fit": extremes["speed_rms"] / scale,
        "stream_extremes": extremes,
        "stream_residual_over_scale": stream.residual / scale,
        "fit_orders": {"radial": radial, "angular": angular},
        "vmerid_rms_stored_velocity": rms(bins["count"], bins["vrho"] - bins["halfkick"], bins["vz"]) / scale}
    return result


def analyse(name: str) -> dict:
    out, summary, p = load_run(name)
    window = sc.Accumulator.load(out / "window.npz")
    sectors, _ = sector_measures(out / "sectors.npz", p)
    result = {"name": name, "parameters": p, "window": summary["window"], "samples": window.scalars["samples"],
              "steady": steadiness(out, summary, p), "sectors": sectors, "flow": flow_measures(bins_of(window), p)}
    reference = REFERENCE.get(int(round(p["reynolds"])))
    result["reference"] = reference
    if reference:
        result["against_reference"] = {key: result["flow"][key] / reference_value(reference, key) - 1.0 for key in LABELS}
    return result


# ------------------------------------------------------------------------------------------------------------ commands

def command_gate(arguments) -> int:
    out, summary, p = load_run(arguments.name)
    steady = steadiness(out, summary, p)
    sectors, _ = sector_measures(out / "sectors.npz", p)
    first, second = steady["halves"]
    print(f"[counter] {arguments.name}: window {summary['window']}, {first['samples']} + {second['samples']} samples")
    print(f"[counter] steady: kinetic energy {first['kinetic_energy']:.6f} -> {second['kinetic_energy']:.6f} "
          f"({100 * steady['kinetic_energy_change']:+.3f} %), meridional rms {first['vmerid_rms']:.6f} -> "
          f"{second['vmerid_rms']:.6f} ({100 * steady['vmerid_rms_change']:+.3f} %): "
          f"{'PASS' if steady['passed'] else 'FAIL'} (limit {100 * STEADY_LIMIT:g} %)")
    print(f"[counter] sectors: meridional rms {', '.join(f'{row['vmerid_rms']:.6f}' for row in sectors['sectors'])}; "
          f"(largest - smallest) / mean {100 * sectors['vmerid_rms_spread']:.3f} %: "
          f"{'PASS' if sectors['passed'] else 'FAIL'} (limit {100 * SECTOR_LIMIT:g} %)")
    print(f"[counter] sectors: rms of v_phi - circle over Omega_1 R1 "
          f"{', '.join(f'{row['vphi_difference_rms']:.2e}' for row in sectors['sectors'])}; places removed "
          f"{', '.join(f'{row['vphi_difference_rms_places_removed']:.2e}' for row in sectors['sectors'])}")
    print(f"[counter] gate {'PASS' if steady['passed'] and sectors['passed'] else 'FAIL'}", flush=True)
    return 0 if steady["passed"] and sectors["passed"] else 3


def write_table(path: pathlib.Path, comment: str, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        handle.write(f"# {comment}\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def command_export(arguments) -> int:
    name = arguments.name
    result = analyse(name)
    out, summary, p = load_run(name)
    data = COUNTER_DATA / name
    data.mkdir(parents=True, exist_ok=True)
    flow, sectors, steady = result["flow"], result["sectors"], result["steady"]
    window_text = f"t = {summary['window'][0]:g}-{summary['window'][1]:g} s ({result['samples']} samples)"

    keys = list(sectors["sectors"][0])
    rows = [[row[key] if not isinstance(row[key], float) else f"{row[key]:.6g}" for key in keys]
            for row in sectors["sectors"]]
    write_table(data / f"sectors_{name}.csv",
                f"counter-rotating spheres {name}: {sc.SECTORS} azimuthal sectors, each with its own (rho, z) averages over "
                f"{window_text}; vmerid_rms = the rms of the binned meridional velocity over Omega_1 R1 (window, first half, "
                f"second half); vphi_difference_rms = the rms over the sector's particles of <v_phi>_sector - <v_phi>_full "
                f"circle per bin, over Omega_1 R1; _places_removed = the same after subtracting the difference of the Stokes "
                f"values at the particles' places (the sector's and the circle's particles sit at slightly different places in "
                f"a bin); (largest - smallest) / mean of vmerid_rms = {sectors['vmerid_rms_spread']:.5f}", keys, rows)
    _, window = sector_measures(out / "sectors.npz", p)
    occupied = np.flatnonzero(window["count"].sum(axis=0) > 0)
    z_bins = 2 * int(math.ceil(sc.OUTER / p["spacing"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = {key: (window[key][:, occupied] / window["count"][:, occupied]).astype(np.float32)
                 for key in ("vphi", "vrho", "vz")}
    np.savez_compressed(
        data / f"sectors_{name}.npz", rho_index=(occupied // z_bins).astype(np.int16),
        z_index=(occupied % z_bins).astype(np.int16), particle_samples=window["count"][:, occupied].astype(np.int32),
        v_phi=means["vphi"], v_rho=means["vrho"], v_z=means["vz"],
        description=np.array(f"counter-rotating spheres {name}: the (rho, z) averages of each of the {sc.SECTORS} azimuthal "
                             f"sectors over {window_text}; arrays [sector, occupied bin]; sector k = azimuth -180 + 45 k to "
                             f"-135 + 45 k degrees; bin (rho_index, z_index) of bins_{name}.npz's grid (rho = (i + 0.5) dx, "
                             f"z = -1 + (j + 0.5) dx, dx = {p['spacing']:g} m); m/s, NaN where the sector has no particle"))

    stokes = p["torque_exact"]
    write_table(data / f"torque_flux_{name}.csv",
                f"counter-rotating spheres {name}: the angular momentum flux through spheres of radius r, T(r) = oint r "
                f"sin(theta) [rho_0 <v_r v_phi> - mu r d(<v_phi>/r)/dr] dA in N m, over {window_text}; Stokes torque "
                f"{stokes:.6f} N m; convective + viscous = total from the fit over the whole gap (Chebyshev x Legendre, orders "
                f"{flow['fit_orders']['radial']} x {flow['fit_orders']['angular']}), *_local from local quadratic fits within "
                f"3 dx; mean {flow['torque']['mean']:.5f} (local {flow['torque_local']['mean']:.5f}), standard deviation "
                f"{flow['torque']['standard_deviation']:.5f}, smallest {flow['torque']['smallest']:.5f}, largest "
                f"{flow['torque']['largest']:.5f}",
                ["r_over_R1", "convective", "viscous", "total", "total_over_stokes", "convective_local", "viscous_local",
                 "total_local", "total_local_over_stokes"],
                [[f"{row['r_over_R1']:.1f}", *[f"{row[key]:.6f}" for key in ("convective", "viscous", "total")],
                  f"{row['total'] / stokes:.6f}", *[f"{row[key]:.6f}" for key in ("convective_local", "viscous_local",
                                                                                  "total_local")],
                  f"{row['total_local'] / stokes:.6f}"] for row in flow["torque_rows"]])
    reference = {key: reference_value(result["reference"], key) for key in LABELS} if result["reference"] else {}
    write_table(data / f"comparison_{name}.csv",
                f"counter-rotating spheres {name}, {window_text}, against the reference solution (axisymmetric spectral "
                f"method, the brief's section 4, Re = {p['reynolds']:g}); difference = value / reference - 1",
                ["quantity", "value", "reference", "difference_percent", "meaning"],
                [[key, f"{flow[key]:.6g}", f"{reference[key]:g}" if key in reference else "",
                  f"{100.0 * (flow[key] / reference[key] - 1.0):.3f}" if key in reference else "", LABELS[key]]
                 for key in LABELS])
    (data / f"analysis_{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"[counter] export {name} -> {data.relative_to(REPOSITORY_ROOT)}")
    for key in LABELS:
        extra = f" (reference {reference[key]:g}, {100.0 * (flow[key] / reference[key] - 1.0):+.2f} %)" if key in reference else ""
        print(f"[counter]   {key} = {flow[key]:.6g}{extra}")
    print(f"[counter]   torque {flow['torque']['mean']:.4f} N m, standard deviation "
          f"{flow['torque']['standard_deviation']:.4f}, range {flow['torque']['smallest']:.4f}-"
          f"{flow['torque']['largest']:.4f}; local {flow['torque_local']['mean']:.4f}, "
          f"{flow['torque_local']['smallest']:.4f}-{flow['torque_local']['largest']:.4f}")
    print(f"[counter]   of the fit: largest speed {flow['vmerid_max_of_fit']:.5f}, rms {flow['vmerid_rms_of_fit']:.6f}; "
          f"rms of the bins with the stored velocity "
          f"{flow['vmerid_rms_stored_velocity']:.6f}, fit residual {flow['stream_residual_over_scale']:.2e}")
    print(f"[counter]   steady {steady['passed']} ({100 * steady['kinetic_energy_change']:+.3f} %, "
          f"{100 * steady['vmerid_rms_change']:+.3f} %), sectors {sectors['passed']} "
          f"({100 * sectors['vmerid_rms_spread']:.3f} %)", flush=True)
    return 0


def command_table(arguments) -> int:
    """Every exported level side by side: counter/comparison.csv."""
    results = {}
    for path in sorted(COUNTER_DATA.glob("*/analysis_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        results[result["name"]] = result
    order = sorted(results, key=lambda name: (-results[name]["parameters"]["reynolds"], -results[name]["parameters"]["ratio"]))
    rows = []
    for key in LABELS:
        for name in order:
            flow, known = results[name]["flow"], results[name]["reference"]
            reference = {key: reference_value(known, key)} if known else {}
            rows.append([key, name, results[name]["parameters"]["ratio"], f"{flow[key]:.6g}",
                         f"{reference[key]:g}" if key in reference else "",
                         f"{100.0 * (flow[key] / reference[key] - 1.0):.3f}" if key in reference else "", LABELS[key]])
    write_table(COUNTER_DATA / "comparison.csv",
                "counter-rotating spheres: every level against the reference solution (axisymmetric spectral method); "
                "difference = value / reference - 1",
                ["quantity", "run", "R1_over_h", "value", "reference", "difference_percent", "meaning"], rows)
    print(f"[counter] table: {', '.join(order)} -> {(COUNTER_DATA / 'comparison.csv').relative_to(REPOSITORY_ROOT)}")
    return 0


# ------------------------------------------------------------------------------------------------------------ self test

EVEN_PART = 0.02          # of the made-up stream function's angular shape: small enough that psi's extremes stay off the equator


def made_up_flow(radius: np.ndarray, mu: np.ndarray, p: dict) -> tuple:
    """A smooth flow of the reference's size with wall layers of 0.045-0.06 m: (v_phi, v_r, v_theta, psi)."""
    sine = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    s, scale = gap_coordinate(radius)
    inner, outer = np.exp(-(radius - sc.INNER) / 0.045), np.exp(-(sc.OUTER - radius) / 0.06)
    # the difference from Stokes in angular velocity: zero on both spheres
    shape = (1.0 - s * s) * (0.25 + 0.30 * mu * mu + 0.4 * inner - 0.35 * outer * (1.0 - mu * mu))
    v_phi = sc.exact_vphi(radius, sine, p["omega"], p["omega_outer"]) + radius * sine * shape
    # psi = F(r) G(mu), G = (1 - mu^2) mu (+ a small even part), F = 0 and F' = 0 on both spheres, two signs across the gap
    base = (1.0 - s * s) ** 2
    d_base = -4.0 * s * (1.0 - s * s) * scale
    q = 0.010 * (s + 0.35) + 0.012 * np.exp(-((s - 0.55) / 0.25) ** 2)
    d_q = (0.010 - 0.012 * 2.0 * (s - 0.55) / 0.25 ** 2 * np.exp(-((s - 0.55) / 0.25) ** 2)) * scale
    function, d_function = base * q, d_base * q + base * d_q
    g = (1.0 - mu * mu) * (mu + EVEN_PART)
    d_g = -2.0 * mu * (mu + EVEN_PART) + (1.0 - mu * mu)
    # v_r = psi_theta / (r^2 sin) = -F G'(mu) / r^2; v_theta = -F' G / (r sin) = -F' sin (mu + EVEN_PART) / r
    return v_phi, -function * d_g / radius ** 2, -d_function * sine * (mu + EVEN_PART) / radius, function * g


def command_selftest(arguments) -> int:
    """The bins of the made-up flow on the run's own particle places (the loaded case's fluid, each of 28 samples displaced
    by a random 0.2 dx and turned about z), with velocity noise, through the same analysis: every number against the
    flow's own (fine quadrature)."""
    p = sc.parameters(arguments.run)
    case, _ = sc.load_case_cached(arguments.run, sc.case_directory(arguments.run) / "case.yaml", arguments.case_cache)
    places = case.initial.positions                   # float32; one piece in float64 at a time
    del case
    generator = np.random.default_rng(20261223)
    rho_bins = int(math.ceil(sc.OUTER / p["spacing"]))
    z_bins = 2 * rho_bins
    size = rho_bins * z_bins
    window = sc.Accumulator(size, 4, True)
    for piece in range(arguments.samples * (1 + (places.shape[0] - 1) // sc.SAMPLE_ROWS)):
        start = piece // arguments.samples * sc.SAMPLE_ROWS
        moved = places[start:start + sc.SAMPLE_ROWS].astype(np.float64)
        moved = moved + generator.normal(0.0, 0.2 * p["spacing"], moved.shape)
        radius = np.linalg.norm(moved, axis=1)
        moved = moved[(radius > sc.INNER + 0.2 * p["spacing"]) & (radius < sc.OUTER - 0.2 * p["spacing"])]
        rho, z = np.hypot(moved[:, 0], moved[:, 1]), moved[:, 2]
        radius = np.hypot(rho, z)
        mu, sine = z / radius, rho / radius
        v_phi, v_r, v_theta, _ = made_up_flow(radius, mu, p)
        v_rho = v_r * sine + v_theta * mu + generator.normal(0.0, arguments.noise, rho.size)
        v_z = v_r * mu - v_theta * sine + generator.normal(0.0, arguments.noise, rho.size)
        v_phi = v_phi + generator.normal(0.0, arguments.noise, rho.size)
        exact = sc.exact_vphi(radius, sine, p["omega"], p["omega_outer"])
        flat = np.clip((rho / p["spacing"]).astype(np.int64), 0, rho_bins - 1) * z_bins \
            + np.clip(((z + sc.OUTER) / p["spacing"]).astype(np.int64), 0, z_bins - 1)
        for key, weights in (("count", None), ("v", v_phi), ("exact", exact), ("exact2", exact ** 2), ("vrho", v_rho),
                             ("vz", v_z), ("vrho_vphi", v_rho * v_phi), ("vz_vphi", v_z * v_phi), ("rho", rho), ("z", z)):
            window.arrays[f"bin_{key}"] += np.bincount(flat, weights=weights, minlength=size)
    measured = flow_measures(bins_of(window), p)
    # the flow's own numbers on a fine grid
    mu_nodes, weights = np.polynomial.legendre.leggauss(400)
    r_nodes, r_weights = np.polynomial.legendre.leggauss(400)
    r_nodes = 0.5 * (sc.OUTER - sc.INNER) * r_nodes + 0.5 * (sc.OUTER + sc.INNER)
    r_weights = 0.5 * (sc.OUTER - sc.INNER) * r_weights
    grid_r, grid_mu = np.meshgrid(r_nodes, mu_nodes, indexing="ij")
    volume = (r_weights * r_nodes ** 2)[:, None] * weights[None, :]
    v_phi, v_r, v_theta, _ = made_up_flow(grid_r, grid_mu, p)
    exact = sc.exact_vphi(grid_r, np.sqrt(1.0 - grid_mu ** 2), p["omega"], p["omega_outer"])
    scale, psi_scale = p["omega"] * sc.INNER, p["omega"] * sc.OUTER ** 3
    fine_r, fine_mu = np.meshgrid(np.linspace(sc.INNER, sc.OUTER, 1501), np.cos(np.linspace(0.0, math.pi, 1801)), indexing="ij")
    _, fine_vr, fine_vt, fine_psi = made_up_flow(fine_r, fine_mu, p)
    north, south = fine_mu >= 0.0, fine_mu <= 0.0
    truth = {"vmerid_rms": math.sqrt(float((volume * (v_r ** 2 + v_theta ** 2)).sum() / volume.sum())) / scale,
             "vmerid_max": float(np.hypot(fine_vr, fine_vt).max()) / scale,
             "psi_outer": 0.5 * (fine_psi[north].max() - fine_psi[south].min()) / psi_scale,
             "psi_inner": 0.5 * (fine_psi[north].min() - fine_psi[south].max()) / psi_scale,
             "vphi_difference": math.sqrt(float((volume * (v_phi - exact) ** 2).sum() / (volume * exact ** 2).sum()))}
    step = 1e-5
    print(f"[counter] self test {arguments.run}: {arguments.samples} samples of {places.shape[0]:,} places, noise "
          f"{arguments.noise:g} m/s, fit orders {measured['fit_orders']}")
    worst = {"total": 0.0, "total_local": 0.0}
    for row in measured["torque_rows"]:
        radius = np.full(mu_nodes.size, row["r_over_R1"] * sc.INNER)
        sine = np.sqrt(1.0 - mu_nodes ** 2)
        value, v_r, _, _ = made_up_flow(radius, mu_nodes, p)
        slope = (made_up_flow(radius + step, mu_nodes, p)[0] - made_up_flow(radius - step, mu_nodes, p)[0]) / (2.0 * step)
        area = 2.0 * math.pi * radius ** 2 * weights
        true = float((area * radius * sine * (sc.DENSITY * v_r * value - p["mu"] * (slope - value / radius))).sum())
        for key in worst:
            worst[key] = max(worst[key], abs(row[key] - true) / p["torque_exact"])
        print(f"[counter]   r/R1 {row['r_over_R1']:.1f}: true {true:9.4f}, shell fit {row['total']:9.4f} "
              f"({100 * (row['total'] - true) / p['torque_exact']:+.3f} % of Stokes), local {row['total_local']:9.4f} "
              f"({100 * (row['total_local'] - true) / p['torque_exact']:+.3f} %)")
    print(f"[counter]   largest torque error over the Stokes torque: shell fit {100 * worst['total']:.3f} %, local "
          f"{100 * worst['total_local']:.3f} %")
    for key, value in truth.items():
        print(f"[counter]   {key}: true {value:.6g}, measured {measured[key]:.6g} ({100 * (measured[key] / value - 1):+.3f} %)")
    print(f"[counter]   of the fit: largest speed {measured['vmerid_max_of_fit']:.6g} "
          f"({100 * (measured['vmerid_max_of_fit'] / truth['vmerid_max'] - 1):+.3f} %), rms {measured['vmerid_rms_of_fit']:.6g} "
          f"({100 * (measured['vmerid_rms_of_fit'] / truth['vmerid_rms'] - 1):+.3f} %), v_phi - Stokes "
          f"{measured['vphi_difference_of_fit']:.6g} "
          f"({100 * (measured['vphi_difference_of_fit'] / truth['vphi_difference'] - 1):+.3f} %)", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("selftest")
    test.add_argument("--run", default="cr_f10")
    test.add_argument("--case-cache", required=True)
    test.add_argument("--samples", type=int, default=28)
    test.add_argument("--noise", type=float, default=0.005, help="m/s, normal, every component")
    for command in ("gate", "export"):
        sub.add_parser(command).add_argument("--name", required=True)
    sub.add_parser("table")
    arguments = parser.parse_args()
    return {"selftest": command_selftest, "gate": command_gate, "export": command_export,
            "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
