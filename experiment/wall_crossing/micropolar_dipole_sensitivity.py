"""
micropolar_dipole_sensitivity.py - the tables of the sensitivity round (claude/micropolar_sensitivity_report.md) from
the dipole runs of micropolar_dipole.py:

    sensitivity   part A: the collision against the micro-inertia Theta / Theta*, the initial micro-rotation, kappa / mu
                  and l (W / dx = 500, Re = 625)            -> claude/micropolar_crossing/dipole_sensitivity.json
    sensitivity-add <label> ...: add rows to that table (the same measures), the rows already there unchanged
                  (2026-12-20: mp_l50_k10_n500)
    role2         part B: coefficients outside the admissible range (c > 2 nu), the "vorticity store" of Bender et al.
                  (IEEE TVCG 25 (2019) 2284), at W / dx = 250 against the Newtonian run at W / dx = 1000 and
                  the benchmark of Clercx & Bruneau         -> claude/micropolar_crossing/dipole_role2.json;
                  --wall free: the repeats of these runs on the free wall of the micro-rotation, under the same
                  keys ("labels" names the runs)            -> claude/micropolar_crossing/dipole_role2_free.json
    share         the coupling-share round (claude/micropolar_mechanism_report.md, the scan of kappa): nu kept, the
                  share s = c / nu = 0.25 .. 1 raised; the Newtonian baselines of viscosity nu (upper) and
                  nu (1 - s / 2) (lower), series A (xi = 0, w(0) = 0, tau = 0.001, 0.1, 1 W / U, the free wall) and
                  series B (Theta = 6e-4, xi = (nu - c / 2) Theta, w(0) = omega / 2, walls without spin), at
                  W / dx = 500 and 1000                    -> claude/micropolar_crossing/dipole_share.json
    counts        the vortex counts of one run from its field snapshots (cached in <run>/vortex_counts.json)
    linear-check  the linear problem of one Fourier mode (growth_rate, mode_solution) against its two closed cases

Measures (all on the grid the enstrophy is read on, one node per particle spacing):

    palinstrophy P = 1/2 int |grad omega|^2 and P / Z (Z the enstrophy): 1 / (P / Z) is the square of a length of the
        vorticity's gradients;
    vortex count N_v: the local maxima of |omega| over the eight neighbours of a node, above a threshold (0.05 and
        0.1 of the initial largest |omega|); nodes of one plateau (equal values, the snapshots are float16) count
        once. Counted on the field as it is ("own": on a grid of one particle spacing this counts the ripples of
        the particle noise inside every region above the threshold, and grows with the number of nodes), and on
        the field smoothed by a Gaussian of the fixed width SMOOTHING_WIDTH ("smooth": the same for the three
        resolutions of the Newtonian run between t = 0.2 and 0.8);
    the primary vortex: the positive extremum of the upper half followed from (0, 0.1 W): the strongest of the six
        extrema a sample keeps that lies near the last position and off the walls;
    the stream function psi of a snapshot (lap psi = -omega, psi = 0 on the walls; u = d psi / dy, v = -d psi / dx),
        from the stored vorticity by a sine transform (stream_function; 1/2 sum psi omega dx^2 gives the kinetic
        energy back). Of it: the largest value of the upper half (the primary vortex: its strength and, as the
        place of the maximum, its centre), the count of its extrema above a fraction of its initial largest value
        (the recirculation cells; psi is smooth, so this count needs no smoothing and does not depend on the
        resolution), and the relative difference to the reference's psi in the L2 norm on the grid of
        W / dx = 250 (finer fields averaged over blocks).

Energy account of a run (per unit density and depth; E = K + S with the spin energy S = 1/2 Theta sum V |w|^2):

    E(0) - E(t) = int (Phi_N + Phi_r + Phi_gamma) dt + numerical dissipation,
    Phi_N = (nu - c / 2) sum V |omega|^2 (negative outside the admissible range: energy is fed in),
    Phi_r = 2 c sum V |w - omega / 2|^2, Phi_gamma = -xi sum V w . lap w, X = c sum V (w - omega / 2) . omega
    (K: dK/dt = -Phi_N + X; S: dS/dt = -X - Phi_r - Phi_gamma).

The store's filling f = sum V w . omega / (1/2 sum V |omega|^2) = 1 + 2 X / (c sum V |omega|^2): the kinetic energy
obeys dK/dt = -(nu - f c / 2) sum V |omega|^2, so nu - f c / 2 is the viscosity the flow feels at that moment; a
micro-rotation that only relaxes towards omega / 2 of a frozen vorticity would give f = 1 - exp(-t / tau),
tau = Theta / (2 c).

The solver's sums exist from the first force pass on; at t = 0 the terms are those of the initial fields
(sum V |omega|^2 = 2 Z(0), all of it in the interior; w = 0: X = -c Z(0), Phi_r = c Z(0); w = omega / 2: X = Phi_r = 0,
Phi_gamma = xi P(0) / 2).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_dipole as dipole                              # noqa: E402

TABLES = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
VORTEX_THRESHOLDS = (0.05, 0.1)                # of the initial largest |omega| (omega_e)
SMOOTHING_WIDTH = 0.012 * dipole.HALF_WIDTH    # sigma of the Gaussian of the smoothed count (3 dx at W / dx = 250)
STREAM_THRESHOLDS = (0.002, 0.01)              # of the largest |psi| of the first snapshot: the cells counted
COMMON_RESOLUTION = 250                        # the grid the stream functions of different resolutions are compared on
REFERENCE_RUN = "control_n1000"
TERMS = ("exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian", "vorticity_square")
SENSITIVITY_LABELS = ("control_n500", "mp_l50_j01_n500", "mp_l50_n500", "mp_l50_j10_n500") + tuple(dipole.SENSITIVITY_RUNS)
BASELINE_LABELS = ("control_n1000", "control_n500", "control_n250")


# ------------------------------------------------------------------------------------------------ measures
def vortex_count(vorticity: np.ndarray, threshold: float) -> int:
    """The local maxima of |omega| over the eight neighbours (the nodes on the box's edge compare with the nodes
    they have), above threshold; a plateau counts once."""
    from scipy import ndimage
    magnitude = np.abs(vorticity.astype(np.float64))
    peak = (magnitude == ndimage.maximum_filter(magnitude, size=3, mode="nearest")) & (magnitude > threshold)
    return int(ndimage.label(peak, structure=np.ones((3, 3), dtype=bool))[1])


def snapshot_measures(label: str, refresh: bool = False) -> dict:
    """{"time", "count_own" [per threshold], "count_smooth" [per threshold], "enstrophy", "palinstrophy"} from the
    field snapshots of a run (every SNAPSHOT_INTERVAL), cached in <run>/vortex_counts.json."""
    from scipy import ndimage
    directory = dipole.run_directory(label)
    files = sorted((directory / "fields").glob("field_*.npz"))
    cache = directory / "vortex_counts.json"
    if cache.exists() and not refresh:
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if (stored.get("files") == len(files) and stored.get("thresholds") == list(VORTEX_THRESHOLDS)
                and stored.get("smoothing_width") == SMOOTHING_WIDTH):
            return stored
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    resolution = int(summary["parameters"]["resolution"])
    spacing = dipole.HALF_WIDTH / resolution
    limits = [fraction * dipole.EXTREMUM_VORTICITY for fraction in VORTEX_THRESHOLDS]
    result = {"files": len(files), "thresholds": list(VORTEX_THRESHOLDS), "smoothing_width": SMOOTHING_WIDTH,
              "time": [], "count_own": [], "count_smooth": [], "enstrophy": [], "palinstrophy": []}
    for path in files:
        with np.load(path) as archive:
            moment = float(archive["time"])
            vorticity = archive["vorticity"].astype(np.float64)
        if not np.isfinite(vorticity).all():
            continue
        smooth = ndimage.gaussian_filter(vorticity, SMOOTHING_WIDTH / spacing, mode="nearest")
        result["time"].append(moment)
        result["count_own"].append([vortex_count(vorticity, limit) for limit in limits])
        result["count_smooth"].append([vortex_count(smooth, limit) for limit in limits])
        gradient_x, gradient_y = np.gradient(vorticity, spacing)
        result["enstrophy"].append(0.5 * spacing ** 2 * float((vorticity ** 2).sum()))
        result["palinstrophy"].append(0.5 * spacing ** 2 * float((gradient_x ** 2 + gradient_y ** 2).sum()))
    cache.write_text(json.dumps(result), encoding="utf-8", newline="\n")
    return result


def stream_function(vorticity: np.ndarray, spacing: float) -> np.ndarray:
    """psi at the cell-centred nodes of the box with lap psi = -omega (five-point Laplacian) and psi = 0 on the
    four walls (half a cell beyond the outer nodes): a sine transform of the second kind in both directions."""
    from scipy import fft
    count = vorticity.shape[0]
    eigenvalue = -(4.0 / spacing ** 2) * np.sin(0.5 * np.pi * (np.arange(count) + 1) / count) ** 2
    transform = fft.dstn(-vorticity.astype(np.float64), type=2)
    transform /= eigenvalue[:, None] + eigenvalue[None, :]
    return fft.idstn(transform, type=2)


def block_average(field: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return field
    count = field.shape[0] // factor
    return field[:count * factor, :count * factor].reshape(count, factor, count, factor).mean(axis=(1, 3))


def refined_maximum(field: np.ndarray, column: int, row: int) -> tuple:
    """(value, column offset, row offset) of the maximum by a parabola through the node and its two neighbours on
    each axis (offsets in nodes, within half a node)."""
    value, offsets = float(field[column, row]), []
    for axis in (0, 1):
        index = column if axis == 0 else row
        if index == 0 or index == field.shape[axis] - 1:
            offsets.append(0.0)
            continue
        low = field[column - 1, row] if axis == 0 else field[column, row - 1]
        high = field[column + 1, row] if axis == 0 else field[column, row + 1]
        curvature = low - 2.0 * field[column, row] + high
        shift = float(np.clip(0.5 * (low - high) / curvature, -0.5, 0.5)) if curvature < 0.0 else 0.0
        offsets.append(shift)
        value -= 0.25 * float(low - high) * shift
    return value, offsets[0], offsets[1]


def stream_series(label: str, reference: dict | None = None, keep_fields: bool = False,
                  control: dict | None = None) -> dict:
    """The stream function of every field snapshot of a run: time; largest (the largest psi of the upper half, the
    primary vortex) with its place x, y; energy = 1/2 sum psi omega dx^2 beside the particles' kinetic energy of
    that moment; count: the extrema of psi above STREAM_THRESHOLDS of the first snapshot's largest |psi|;
    difference: |psi - psi_ref|_2 / |psi_ref|_2 on the grid of COMMON_RESOLUTION, with reference = {time: field}
    (the "fields" of the reference run's series, keep_fields = True); difference_control: the same against
    another run's fields (the Newtonian run of the same resolution)."""
    directory = dipole.run_directory(label)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    samples = np.load(directory / "samples.npz")
    resolution = int(summary["parameters"]["resolution"])
    spacing = dipole.HALF_WIDTH / resolution
    factor = resolution // COMMON_RESOLUTION
    result = {"time": [], "largest": [], "x": [], "y": [], "energy": [], "kinetic_energy": [], "count": [],
              "difference": [], "difference_control": [], "fields": {}}
    scale = None
    for path in sorted((directory / "fields").glob("field_*.npz")):
        with np.load(path) as archive:
            moment = float(archive["time"])
            vorticity = archive["vorticity"].astype(np.float64)
        if not np.isfinite(vorticity).all():
            continue
        stream = stream_function(vorticity, spacing)
        scale = float(np.abs(stream).max()) if scale is None else scale
        half = stream.shape[1] // 2
        column, row = np.unravel_index(int(np.argmax(stream[:, half:])), stream[:, half:].shape)
        value, shift_x, shift_y = refined_maximum(stream, column, row + half)
        coarse = block_average(stream, factor)
        key = round(moment, 6)
        result["time"].append(moment)
        result["largest"].append(value)
        result["x"].append(-dipole.HALF_WIDTH + (column + 0.5 + shift_x) * spacing)
        result["y"].append(-dipole.HALF_WIDTH + (row + half + 0.5 + shift_y) * spacing)
        result["energy"].append(0.5 * spacing ** 2 * float((stream * vorticity).sum()))
        result["kinetic_energy"].append(float(samples["kinetic_energy"][int(np.argmin(np.abs(samples["time"] - moment)))]))
        result["count"].append([vortex_count(stream, fraction * scale) for fraction in STREAM_THRESHOLDS])
        for name, other in (("difference", reference), ("difference_control", control)):
            if other is not None and key in other:
                result[name].append(float(np.sqrt(((coarse - other[key]) ** 2).sum() / (other[key] ** 2).sum())))
            else:
                result[name].append(None)
        if keep_fields:
            result["fields"][key] = coarse
    result["scale"] = scale
    return result


def stream_summary(series: dict, reference: dict) -> dict:
    """The numbers of the table from a run's stream_series and the reference run's."""
    times = np.asarray(series["time"])
    reference_times = np.asarray(reference["time"])
    difference = np.array([np.nan if value is None else value for value in series["difference"]], dtype=np.float64)
    later = times >= 0.2 - 1e-9
    summary = {"until": float(times[-1]), "snapshots": int(times.size),
               "difference_rms": float(np.sqrt(np.nanmean(difference ** 2))),
               "difference_largest": float(np.nanmax(difference)),
               "difference_largest_time": float(times[int(np.nanargmax(difference))]),
               "energy_check": float(np.max(np.abs(np.asarray(series["energy"]) / np.asarray(series["kinetic_energy"])
                                                   - 1.0))),
               "count_largest": [int(max(column)) for column in zip(*[series["count"][index]
                                                                     for index in np.nonzero(later)[0]])]
               if later.any() else series["count"][-1],
               "count_end": series["count"][-1], "at": {}}
    against_control = np.array([np.nan if value is None else value for value in series["difference_control"]],
                               dtype=np.float64)
    if np.isfinite(against_control).any():
        summary["difference_control_rms"] = float(np.sqrt(np.nanmean(against_control ** 2)))
    for moment in (0.35, 0.5, 0.6, 0.65, 0.8, 1.0):
        index = int(np.argmin(np.abs(times - moment)))
        other = int(np.argmin(np.abs(reference_times - moment)))
        if abs(times[index] - moment) > 1e-6:
            continue
        summary["at"][str(moment)] = {
            "difference": None if np.isnan(difference[index]) else float(difference[index]),
            "largest": series["largest"][index],
            "largest_deviation": series["largest"][index] / reference["largest"][other] - 1.0,
            "distance": math.hypot(series["x"][index] - reference["x"][other],
                                   series["y"][index] - reference["y"][other]),
            "x": series["x"][index], "y": series["y"][index], "count": series["count"][index]}
        if np.isfinite(against_control[index]):
            summary["at"][str(moment)]["difference_control"] = float(against_control[index])
    return summary


def primary_trajectory(samples: dict, jump: float = 0.08, wall_margin: float = 0.03) -> np.ndarray:
    """(samples, 3): x, y, omega of the primary positive vortex of the upper half, followed from (0, 0.1 W): at
    every sample the strongest of the kept extrema that lies within `jump` of the last position and farther than
    `wall_margin` from every wall (the extrema on a wall belong to its boundary layer); NaN when there is none."""
    table = samples["positive_extrema"]
    position = np.array([dipole.MONOPOLES[0][0], dipole.MONOPOLES[0][1]])
    rows = np.full((table.shape[0], 3), np.nan)
    for index in range(table.shape[0]):
        candidates = table[index][np.isfinite(table[index][:, 0])]
        if candidates.shape[0] == 0:
            continue
        inside = np.abs(candidates[:, 1:3]).max(axis=1) < dipole.HALF_WIDTH - wall_margin
        near = np.hypot(candidates[:, 1] - position[0], candidates[:, 2] - position[1]) < jump
        candidates = candidates[inside & near]
        if candidates.shape[0] == 0:
            continue
        chosen = candidates[int(np.argmax(candidates[:, 0]))]
        position = chosen[1:3].copy()
        rows[index] = (chosen[1], chosen[2], chosen[0])
    return rows


def growth_rate(wavenumber: float, viscosity: float, coupling: float, micro_inertia: float,
                rotation: float = 0.0) -> float:
    """The largest real part of the eigenvalues of d(Omega, W)/dt for one Fourier mode of the linear problem,
    dOmega/dt = -nu K^2 Omega + c K^2 W, Theta dW/dt = -xi K^2 W + c (Omega - 2 W). With nu = xi = 0 it is
    (c / Theta) (sqrt(1 + Theta K^2) - 1); with nu > 0 = xi it tends to c (c - 2 nu) / (Theta nu) for large K."""
    return float(np.linalg.eigvals(mode_matrix(wavenumber, viscosity, coupling, micro_inertia, rotation)).real.max())


def mode_matrix(wavenumber: float, viscosity: float, coupling: float, micro_inertia: float,
                rotation: float = 0.0) -> np.ndarray:
    square = wavenumber ** 2
    return np.array([[-viscosity * square, coupling * square],
                     [coupling / micro_inertia, -(rotation * square + 2.0 * coupling) / micro_inertia]])


def mode_solution(times: np.ndarray, vorticity: float, micro_rotation: float, wavenumber: float, viscosity: float,
                  coupling: float, micro_inertia: float, rotation: float = 0.0) -> np.ndarray:
    """(len(times), 2): the amplitudes (Omega, W) of one mode of wavenumber K whose vorticity and micro-rotation
    have the same shape (the advection of both vanishes, as in the Taylor-Green vortex): exact for any coefficients."""
    from scipy.linalg import expm
    matrix = mode_matrix(wavenumber, viscosity, coupling, micro_inertia, rotation)
    start = np.array([vorticity, micro_rotation])
    return np.array([expm(matrix * moment) @ start for moment in times])


def command_linear_check(arguments) -> int:
    """The two closed cases: c = 0 gives Omega = exp(-nu K^2 t); Theta = Theta* = xi / (nu - c / 2) with
    W(0) = Omega(0) / 2 keeps W = Omega / 2 and Omega = exp(-(nu - c / 2) K^2 t). And the growth rate against its
    closed forms outside the admissible range."""
    times = np.linspace(0.0, 2.0, 41)
    wavenumber, far_viscosity = 2.0 * math.pi * math.sqrt(2.0), 0.01
    newtonian = mode_solution(times, 1.0, 0.0, wavenumber, far_viscosity, 0.0, 1.0)
    error = np.abs(newtonian[:, 0] - np.exp(-far_viscosity * wavenumber ** 2 * times)).max()
    print(f"c = 0: largest |Omega - exp(-nu K^2 t)| = {error:.2e}")
    from experiment.validation import micropolar_couette_reference as reference
    solver = reference.solver_parameters_from_design(far_viscosity, 3.0, 0.5 / wavenumber)
    critical = solver.viscosity_rotation / far_viscosity
    matched = mode_solution(times, 1.0, 0.5, wavenumber, solver.viscosity, solver.coupling_coefficient, critical,
                            solver.viscosity_rotation)
    print(f"Theta = Theta* = {critical / solver.micro_inertia:.4f} l^2, W(0) = Omega(0) / 2: largest |W - Omega / 2| = "
          f"{np.abs(matched[:, 1] - 0.5 * matched[:, 0]).max():.2e}, largest |Omega - exp(-nu_eff K^2 t)| = "
          f"{np.abs(matched[:, 0] - np.exp(-far_viscosity * wavenumber ** 2 * times)).max():.2e}")
    for coupling, micro_inertia in ((0.05, 2.0), (0.4, 2.0), (0.008, 0.0016)):
        for wave in (10.0, 100.0, 785.0):
            closed = coupling / micro_inertia * (math.sqrt(1.0 + micro_inertia * wave ** 2) - 1.0)
            print(f"nu = xi = 0, c = {coupling:g}, Theta = {micro_inertia:g}, K = {wave:g}: growth rate "
                  f"{growth_rate(wave, 0.0, coupling, micro_inertia):.6g}, closed form {closed:.6g}")
    viscosity, coupling, micro_inertia = 1.0 / 625.0, 0.008, 0.0016
    print(f"nu = {viscosity:g}, c = {coupling:g}, Theta = {micro_inertia:g}: growth rate at K = 1e2, 1e3, 1e4: "
          + ", ".join(f"{growth_rate(wave, viscosity, coupling, micro_inertia):.5g}" for wave in (1e2, 1e3, 1e4))
          + f"; limit c (c - 2 nu) / (Theta nu) = {coupling * (coupling - 2 * viscosity) / (micro_inertia * viscosity):.5g}")
    return 0


# ------------------------------------------------------------------------------------------------ energy account
def filled_terms(samples: dict, p: dict) -> dict:
    """The energy terms' series with the first sample (t = 0) set from the initial fields (module docstring)."""
    square = 2.0 * float(samples["enstrophy"][0])
    half = p["kind"] == "micropolar" and p["initial_micro_rotation"] == "half_vorticity"
    first = {"vorticity_square": square,
             "dissipation_newtonian": (p["viscosity"] - 0.5 * p["coupling"]) * square,
             "exchange": 0.0 if half else -0.5 * p["coupling"] * square,
             "dissipation_rotation": 0.0 if half else 0.5 * p["coupling"] * square,
             "dissipation_gradient": 0.5 * p["viscosity_rotation"] * float(samples["palinstrophy"][0]) if half else 0.0}
    terms = {}
    for name in TERMS:
        for region in ("", "_wall", "_interior"):
            if name + region in samples:
                values = np.array(samples[name + region], dtype=np.float64)
            else:        # the chapter's runs did not record it: Phi_N / (nu - c / 2), which is not 0 there
                values = (np.array(samples["dissipation_newtonian" + region], dtype=np.float64)
                          / (p["viscosity"] - 0.5 * p["coupling"]))
            values[0] = 0.0 if region == "_wall" else first[name]
            terms[name + region] = values
    return terms


def energy_account(samples: dict, p: dict, until: float) -> dict:
    """The account of the module docstring from t = 0 to the last sample at or before `until`."""
    times = np.asarray(samples["time"], dtype=np.float64)
    chosen = times <= until + 1e-9
    time = times[chosen]
    terms = {name: values[chosen] for name, values in filled_terms(samples, p).items()}
    integral = {name: float(np.trapezoid(values, time)) for name, values in terms.items()}
    energy = np.asarray(samples["energy"], dtype=np.float64)[chosen]
    kinetic = np.asarray(samples["kinetic_energy"], dtype=np.float64)[chosen]
    spin = np.asarray(samples["spin_energy"], dtype=np.float64)[chosen]
    physical = (integral["dissipation_newtonian"] + integral["dissipation_rotation"]
                + integral["dissipation_gradient"])
    viscous = p["viscosity"] * integral["vorticity_square"]            # what a Newtonian fluid of viscosity nu loses
    return {"until": float(time[-1]), "energy_initial": float(energy[0]), "energy_drop": float(energy[0] - energy[-1]),
            "kinetic_drop": float(kinetic[0] - kinetic[-1]), "spin_change": float(spin[-1] - spin[0]),
            "dissipation_newtonian": integral["dissipation_newtonian"],
            "dissipation_rotation": integral["dissipation_rotation"],
            "dissipation_gradient": integral["dissipation_gradient"],
            "exchange": integral["exchange"], "exchange_wall": integral["exchange_wall"],
            "exchange_interior": integral["exchange_interior"],
            "viscous_loss": viscous,
            # the power of the micro-rotation terms in E beyond the Newtonian fluid of viscosity nu:
            # 2 c sum V w . (omega - w) + xi sum V w . lap w, integrated
            "micropolar_input": viscous - physical,
            "numerical_dissipation": float(energy[0] - energy[-1]) - physical,
            # the two budgets apart: K loses Phi_N - X, S gains -X - Phi_r - Phi_gamma
            "kinetic_residual": float(kinetic[0] - kinetic[-1]) - integral["dissipation_newtonian"]
                                + integral["exchange"],
            "spin_residual": float(spin[-1] - spin[0]) + integral["exchange"] + integral["dissipation_rotation"]
                             + integral["dissipation_gradient"]}


# ------------------------------------------------------------------------------------------------ one run
def all_peaks(times: np.ndarray, values: np.ndarray, after: float = 0.2, prominence: float = 0.01) -> list:
    """The local maxima of dipole.peaks_of that stand out by `prominence` of their value above the lower of the
    two minima beside them (to the next higher sample on each side)."""
    kept = []
    for moment, value in dipole.peaks_of(times, values, after):
        left = values[(times < moment) & (times >= after - 0.05)]
        right = values[times > moment]
        if left.size == 0 or right.size == 0:
            continue
        if value - max(left.min(), right.min()) > prominence * value:
            kept.append((moment, value))
    return kept


def describe(label: str) -> dict:
    """What both tables need of one run."""
    run = dipole.load_run(label)
    summary, samples = run["summary"], run["samples"]
    p = summary["parameters"]
    p.setdefault("initial_micro_rotation", "zero" if p["kind"] == "newtonian" else "half_vorticity")
    times = np.asarray(samples["time"], dtype=np.float64)
    enstrophy = np.asarray(samples["enstrophy"], dtype=np.float64)
    row = dipole.analyse(label)
    row["parameters"] = {key: p.get(key) for key in ("viscosity", "coupling", "viscosity_rotation", "micro_inertia",
                                                     "length", "initial_micro_rotation", "coupling_ratio",
                                                     "far_viscosity", "relaxation_time", "group", "series", "share",
                                                     "wall_rule", "wall_layer")}
    row["diverged"] = summary.get("diverged")
    row["largest_speed_seen"] = summary.get("largest_speed_seen")
    row["all_enstrophy_peaks"] = all_peaks(times, enstrophy)
    row["enstrophy_largest"] = [float(times[int(np.argmax(enstrophy))]), float(enstrophy.max())]
    ratio = np.asarray(samples["palinstrophy"], dtype=np.float64) / enstrophy
    row["palinstrophy_over_enstrophy_largest"] = [float(times[int(np.argmax(ratio))]), float(ratio.max())]
    row["palinstrophy_over_enstrophy_initial"] = float(ratio[0])
    row["palinstrophy_largest"] = float(np.max(samples["palinstrophy"]))
    whole = np.abs(np.asarray(samples["wall_fit_vorticity"], dtype=np.float64)[times >= 0.2])
    row["wall_vorticity_largest_whole"] = float(np.nanmax(whole)) if whole.size else None
    counts = snapshot_measures(label)
    # the largest counts after t = 0.2 (the first snapshots hold the start's acoustic transient)
    later = [index for index, moment in enumerate(counts["time"]) if moment >= 0.2 - 1e-9] or [len(counts["time"]) - 1]
    for kind in ("own", "smooth"):
        columns = list(zip(*[counts[f"count_{kind}"][index] for index in later]))
        row[f"vortex_count_largest_{kind}"] = [int(max(column)) for column in columns]
        row[f"vortex_count_mean_{kind}"] = [float(np.mean(column)) for column in columns]
        row[f"vortex_count_end_{kind}"] = counts[f"count_{kind}"][-1]
    trajectory = primary_trajectory(samples)
    row["primary_tracked"] = {}
    for moment in (0.6, 1.0):
        index = int(np.argmin(np.abs(times - moment)))
        if abs(times[index] - moment) < 1e-6 and np.isfinite(trajectory[index, 0]):
            row["primary_tracked"][str(moment)] = {"x": float(trajectory[index, 0]), "y": float(trajectory[index, 1]),
                                                   "vorticity": float(trajectory[index, 2])}
    if "exchange" in samples:
        first_peak = row["enstrophy_peaks"][0]
        row["account"] = {"to_end": energy_account(samples, p, float(times[-1]))}
        if first_peak is not None:
            row["account"]["to_first_peak"] = energy_account(samples, p, first_peak[0])
    return row


def series_of(label: str) -> dict:
    """The time series a figure needs (JSON-ready)."""
    run = dipole.load_run(label)
    samples = run["samples"]
    times = np.asarray(samples["time"], dtype=np.float64)
    trajectory = primary_trajectory(samples)
    counts = snapshot_measures(label)
    return {"time": times.tolist(), "enstrophy": np.asarray(samples["enstrophy"], dtype=np.float64).tolist(),
            "palinstrophy": np.asarray(samples["palinstrophy"], dtype=np.float64).tolist(),
            "energy": np.asarray(samples["energy"], dtype=np.float64).tolist(),
            "kinetic_energy": np.asarray(samples["kinetic_energy"], dtype=np.float64).tolist(),
            "spin_energy": np.asarray(samples["spin_energy"], dtype=np.float64).tolist(),
            "primary_x": trajectory[:, 0].tolist(), "primary_y": trajectory[:, 1].tolist(),
            "snapshot_time": counts["time"], "count_own": counts["count_own"], "count_smooth": counts["count_smooth"]}


def against(row: dict, other: dict) -> dict:
    """The changes of a run against another of the same resolution (its control)."""
    entry = {"control": other["name"]}
    for index in (0, 1):
        mine, theirs = row["enstrophy_peaks"][index], other["enstrophy_peaks"][index]
        entry[f"enstrophy_peak_{index + 1}"] = (None if mine is None or theirs is None else
                                                {"time_difference": mine[0] - theirs[0],
                                                 "value_change": mine[1] / theirs[1] - 1.0})
    entry["wall_vorticity_change"] = (None if row["wall_vorticity_largest"] is None else
                                      row["wall_vorticity_largest"] / other["wall_vorticity_largest"] - 1.0)
    entry["energy_end_change"] = row["energy_end"] / other["energy_end"] - 1.0
    entry["kinetic_end_change"] = ((row["energy_end"] - row.get("spin_end", 0.0))
                                   / (other["energy_end"] - other.get("spin_end", 0.0)) - 1.0)
    return entry


def finished(label: str) -> bool:
    return (dipole.run_directory(label) / "summary.json").exists()


# ------------------------------------------------------------------------------------------------ part A
def sensitivity_row(label: str) -> dict:
    """One row of dipole_sensitivity.json without the changes against the control."""
    row = describe(label)
    samples = dipole.load_run(label)["samples"]
    row["spin_end"] = float(samples["spin_energy"][-1])
    # the stream function: the recirculation cells (extrema of psi) and the primary vortex's psi at the end
    stream = stream_series(label)
    later = [index for index, moment in enumerate(stream["time"]) if moment >= 0.2 - 1e-9]
    row["stream"] = {"cells_largest": [int(max(column)) for column in zip(*[stream["count"][index]
                                                                          for index in later])],
                     "cells_end": stream["count"][-1], "largest_end": stream["largest"][-1],
                     "energy_check": float(np.max(np.abs(np.asarray(stream["energy"])
                                                         / np.asarray(stream["kinetic_energy"]) - 1.0)))}
    p = row["parameters"]
    if row["kind"] == "micropolar":
        critical = p["viscosity_rotation"] / p["far_viscosity"]             # Theta* = xi / nu_eff
        row["critical_micro_inertia"] = critical
        row["micro_inertia_over_critical"] = p["micro_inertia"] / critical
        row["relaxation_time"] = p["micro_inertia"] / (2.0 * p["coupling"])
        row["initial_spin_over_kinetic"] = row["initial"]["spin_energy"] / row["initial"]["kinetic_energy"]
    return row


def sensitivity_against(row: dict, control: dict) -> dict:
    entry = against(row, control)
    entry["stream_largest_end_change"] = row["stream"]["largest_end"] / control["stream"]["largest_end"] - 1.0
    return entry


def command_sensitivity_add(arguments) -> int:
    """Add rows to dipole_sensitivity.json, the rows already there left as they are (their control: the table's
    control_n500 row)."""
    path = TABLES / "dipole_sensitivity.json"
    table = json.loads(path.read_text(encoding="utf-8"))
    control = table["runs"][table["control"]]
    for label in arguments.labels:
        if label in table["runs"]:
            raise SystemExit(f"{label} is in {path.name} already: rows there are not changed")
        if not finished(label):
            raise SystemExit(f"{label}: not finished")
        row = sensitivity_row(label)
        # the parameter keys of the rows already there (describe has gained keys of other rounds since, all None here)
        row["parameters"] = {key: row["parameters"].get(key) for key in control["parameters"]}
        if row["kind"] == "micropolar":
            row["against_control"] = sensitivity_against(row, control)
        table["runs"][label] = row
        entry = row.get("against_control", {})
        account = row.get("account", {}).get("to_first_peak")
        print(f"{label}: j / j* {row.get('micro_inertia_over_critical', float('nan')):.3g}, first peak "
              f"{row['enstrophy_peaks'][0]}, change {100 * entry['enstrophy_peak_1']['value_change']:+.1f} %, wall "
              f"{100 * entry['wall_vorticity_change']:+.1f} %, int X to t1 interior {account['exchange_interior']:+.4f} "
              f"wall {account['exchange_wall']:+.4f}")
    path.write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
    print(f"[micropolar_dipole_sensitivity] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def command_sensitivity(arguments) -> int:
    rows = {}
    for label in SENSITIVITY_LABELS:
        if not finished(label):
            print(f"[micropolar_dipole_sensitivity] {label}: not finished, left out")
            continue
        rows[label] = sensitivity_row(label)
    control = rows["control_n500"]
    for label, row in rows.items():
        if row["kind"] == "micropolar":
            row["against_control"] = sensitivity_against(row, control)
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "dipole_sensitivity.json"
    path.write_text(json.dumps({"control": "control_n500", "vortex_thresholds": list(VORTEX_THRESHOLDS),
                                "runs": rows}, indent=1), encoding="utf-8", newline="\n")
    print(f"{'run':>24} {'j/j*':>7} {'w(0)':>5} {'S0/K0':>6} | {'t1':>6} {'Z1':>6} {'dZ1 %':>6} {'peak 2':>14} "
          f"{'wall %':>6} {'E(1)':>6} {'K(1)':>6} | {'Nv own':>9} {'Nv smo':>7} {'P/Z max':>8} | "
          f"{'X int/wall to peak':>18} {'X int/wall to end':>18}")
    for label, row in rows.items():
        p = row["parameters"]
        first, second = row["enstrophy_peaks"]
        entry = row.get("against_control", {})
        change = entry.get("enstrophy_peak_1")
        account = row.get("account", {})
        peak_account, end_account = account.get("to_first_peak"), account.get("to_end")
        print(f"{label:>24} {row.get('micro_inertia_over_critical', float('nan')):7.3g} "
              f"{'w/2' if p['initial_micro_rotation'] == 'half_vorticity' else '0':>5} "
              f"{row.get('initial_spin_over_kinetic', 0.0):6.2f} | "
              + (f"{first[0]:6.4f} {first[1]:6.1f} " if first else f"{'none':>13} ")
              + (f"{100 * change['value_change']:+6.1f} " if change else f"{'':>6} ")
              + (f"({second[0]:.3f}, {second[1]:5.1f})" if second else f"{'none':>14}")
              + (f" {100 * entry['wall_vorticity_change']:+6.1f}" if entry else f" {'':>6}")
              + f" {row['energy_end']:6.4f} {row['energy_end'] - row['spin_end']:6.4f} | "
              + f"{row['vortex_count_largest_own'][0]:4d}/{row['vortex_count_largest_own'][1]:<4d} "
              + f"{row['vortex_count_largest_smooth'][0]:3d}/{row['vortex_count_largest_smooth'][1]:<3d} "
              + f"{row['palinstrophy_over_enstrophy_largest'][1]:8.0f} | "
              + (f"{peak_account['exchange_interior']:+8.4f}/{peak_account['exchange_wall']:+8.4f} "
                 if peak_account else f"{'':>18} ")
              + (f"{end_account['exchange_interior']:+8.4f}/{end_account['exchange_wall']:+8.4f}"
                 if end_account else ""))
    print("\nthe stream function: cells = extrema of psi above "
          + " / ".join(f"{fraction:g}" for fraction in STREAM_THRESHOLDS) + " of its first largest value")
    for label, row in rows.items():
        stream = row["stream"]
        change = row.get("against_control", {}).get("stream_largest_end_change")
        print(f"{label:>24}: cells largest {stream['cells_largest'][0]}/{stream['cells_largest'][1]}, at the end "
              f"{stream['cells_end'][0]}/{stream['cells_end'][1]}; psi_max(1) {stream['largest_end']:.4f}"
              + (f" ({100 * change:+.1f} % of the control's)" if change is not None else "")
              + f"; K from psi within {100 * stream['energy_check']:.2f} %")
    print(f"[micropolar_dipole_sensitivity] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


# ------------------------------------------------------------------------------------------------ part B
def closeness(samples: dict, reference: dict, until: float) -> dict:
    """A run against the reference run on [0, until]: the root mean square (in time) of Z / Z_ref - 1, of
    K / K_ref - 1 and of E / E_ref - 1 (E with the spin energy; the reference has none)."""
    times = np.asarray(samples["time"], dtype=np.float64)
    chosen = times <= until + 1e-9
    time = times[chosen]
    result = {"until": float(time[-1])}
    for key, mine in (("enstrophy", "enstrophy"), ("kinetic_energy", "kinetic_energy"), ("energy", "energy")):
        other = np.interp(time, reference["time"], reference[mine])
        deviation = np.asarray(samples[mine], dtype=np.float64)[chosen] / other - 1.0
        result[f"{key}_rms"] = float(math.sqrt(np.trapezoid(deviation ** 2, time) / (time[-1] - time[0])))
        result[f"{key}_largest"] = float(deviation[int(np.argmax(np.abs(deviation)))])
    return result


def command_role2(arguments) -> int:
    reference_run = dipole.load_run(REFERENCE_RUN)
    reference = {key: np.asarray(reference_run["samples"][key], dtype=np.float64)
                 for key in ("time", "enstrophy", "kinetic_energy", "energy", "palinstrophy")}
    reference_row = describe(REFERENCE_RUN)
    reference_stream = stream_series(REFERENCE_RUN, keep_fields=True)
    control_fields = {resolution: stream_series(f"control_n{resolution}", keep_fields=True)["fields"]
                      for resolution in (250, 500)}
    benchmark = dipole.BENCHMARK
    # row key -> the run's label. --wall free: the repeats on the free wall of the micro-rotation, each under the
    # key of the run of 2026-12-12 it repeats (the two tables hold the same keys; "labels" names the runs)
    free = arguments.wall == "free"
    labels = {label: label for label in BASELINE_LABELS}
    if free:
        labels.update({name: label for label, name in dipole.ROLE_TWO_FREE_RUNS.items() if finished(label)})
    else:
        labels.update({name: name for name in dipole.ROLE_TWO_RUNS if finished(name)})
    rows = {}
    for key, label in labels.items():
        row = reference_row if label == REFERENCE_RUN else describe(label)
        samples = dipole.load_run(label)["samples"]
        times = np.asarray(samples["time"], dtype=np.float64)
        row["spin_end"] = float(samples["spin_energy"][-1])
        stream = stream_series(label, reference_stream["fields"],
                               control=control_fields[row["resolution"]] if key in dipole.ROLE_TWO_RUNS else None)
        row["stream"] = stream_summary(stream, reference_stream)
        row["stream_series"] = {key: stream[key] for key in ("time", "largest", "x", "y", "count", "difference",
                                                             "difference_control")}
        row["against_reference"] = closeness(samples, reference, float(times[-1]))
        entry = row["against_reference"]
        for index in (0, 1):
            mine, theirs = row["enstrophy_peaks"][index], reference_row["enstrophy_peaks"][index]
            spectral = benchmark["enstrophy_peaks"]["SM"][index]
            entry[f"enstrophy_peak_{index + 1}"] = (None if mine is None else {
                "time": mine[0], "value": mine[1], "time_difference": mine[0] - theirs[0],
                "value_deviation": mine[1] / theirs[1] - 1.0, "time_difference_benchmark": mine[0] - spectral[0],
                "value_deviation_benchmark": mine[1] / spectral[1] - 1.0})
        for moment, x, y, vorticity in benchmark["primary"]["SM"]:
            mine = row["primary_tracked"].get(str(moment))
            theirs = reference_row["primary_tracked"].get(str(moment))
            entry[f"primary_t{moment}"] = (None if mine is None else {
                "x": mine["x"], "y": mine["y"], "vorticity": mine["vorticity"],
                "distance": math.hypot(mine["x"] - theirs["x"], mine["y"] - theirs["y"]),
                "distance_benchmark": math.hypot(mine["x"] - x, mine["y"] - y),
                "vorticity_deviation": mine["vorticity"] / theirs["vorticity"] - 1.0})
        for moment in (0.25, 0.5, 0.75, 1.0):
            mine = row["global"].get(str(moment))
            theirs = reference_row["global"].get(str(moment))
            if mine and theirs:
                kinetic = dipole.at_time(samples, "kinetic_energy", moment)
                kinetic_reference = dipole.at_time(reference_run["samples"], "kinetic_energy", moment)
                entry[f"t{moment}"] = {"energy_deviation": mine["energy"] / theirs["energy"] - 1.0,
                                       "kinetic_deviation": float(kinetic) / float(kinetic_reference) - 1.0,
                                       "enstrophy_deviation": mine["enstrophy"] / theirs["enstrophy"] - 1.0}
        p = row["parameters"]
        if p["group"] == "role_two":
            spacing = dipole.HALF_WIDTH / row["resolution"]
            row["against_control"] = against(row, rows[f"control_n{row['resolution']}"])
            terms = filled_terms(samples, dipole.load_run(label)["summary"]["parameters"])
            filling = 1.0 + 2.0 * terms["exchange"] / (p["coupling"] * terms["vorticity_square"])
            row["filling"] = {}
            for moment in (0.1, 0.25, 0.37, 0.5, 0.65, 0.75, 1.0):
                index = int(np.argmin(np.abs(times - moment)))
                if abs(times[index] - moment) < 6e-3:
                    row["filling"][str(moment)] = {
                        "time": float(times[index]), "filling": float(filling[index]),
                        "relaxation_model": 1.0 - math.exp(-float(times[index]) / p["relaxation_time"]),
                        "felt_viscosity_over_viscosity_of_control": float(
                            (p["viscosity"] - 0.5 * p["coupling"] * filling[index]) / dipole.FAR_VISCOSITY)}
            row["growth_rates"] = {
                "grid": growth_rate(math.pi / spacing, p["viscosity"], p["coupling"], p["micro_inertia"]),
                "support": growth_rate(2.0 * math.pi / (dipole.SUPPORT_SPACINGS * spacing), p["viscosity"],
                                       p["coupling"], p["micro_inertia"]),
                "monopole": growth_rate(1.0 / dipole.MONOPOLE_RADIUS, p["viscosity"], p["coupling"],
                                        p["micro_inertia"]),
                "limit": (p["coupling"] * (p["coupling"] - 2.0 * p["viscosity"]) / (p["micro_inertia"] * p["viscosity"])
                          if p["viscosity"] > 0.0 else None)}
        rows[key] = row
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / ("dipole_role2_free.json" if free else "dipole_role2.json")
    document = {"reference": REFERENCE_RUN, "vortex_thresholds": list(VORTEX_THRESHOLDS),
                "smoothing_width": SMOOTHING_WIDTH, "stream_thresholds": list(STREAM_THRESHOLDS),
                "stream_scale": reference_stream["scale"], "common_resolution": COMMON_RESOLUTION,
                "benchmark": benchmark, "runs": rows}
    if free:
        document.update(wall_micro_rotation="free", labels=labels)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8", newline="\n")
    print(f"{'run':>24} {'end':>6} | {'rms Z %':>7} {'rms K %':>7} | {'peak 1 (t, Z, %)':>22} {'peak 2 (t, Z, %)':>22} | "
          f"{'d(0.6)':>6} {'d(1)':>6} | {'Nv own':>9} {'Nv smo':>7} {'P/Z max':>8} | {'E drop':>7} {'int PhiN':>8} "
          f"{'int Phir':>8} {'input':>7} {'numer.':>7}")
    for label, row in rows.items():
        entry = row["against_reference"]
        account = row.get("account", {}).get("to_end")
        parts = []
        for index in (1, 2):
            peak = entry[f"enstrophy_peak_{index}"]
            parts.append(f"{'none':>22}" if peak is None else
                         f"({peak['time']:.4f}, {peak['value']:6.1f}, {100 * peak['value_deviation']:+6.1f})")
        distances = [entry.get(f"primary_t{moment}") for moment in (0.6, 1.0)]
        print(f"{label:>24} {row['end_time']:6.3f} | {100 * entry['enstrophy_rms']:7.2f} "
              f"{100 * entry['kinetic_energy_rms']:7.2f} | {parts[0]} {parts[1]} | "
              + " ".join(f"{'':>6}" if item is None else f"{item['distance']:6.3f}" for item in distances)
              + f" | {row['vortex_count_largest_own'][0]:4d}/{row['vortex_count_largest_own'][1]:<4d} "
              + f"{row['vortex_count_largest_smooth'][0]:3d}/{row['vortex_count_largest_smooth'][1]:<3d} "
              + f"{row['palinstrophy_over_enstrophy_largest'][1]:8.0f} | "
              + (f"{account['energy_drop']:7.4f} {account['dissipation_newtonian']:8.4f} "
                 f"{account['dissipation_rotation']:8.4f} {account['micropolar_input']:7.4f} "
                 f"{account['numerical_dissipation']:7.4f}" if account else "")
              + (f"  DIVERGED t = {row['diverged']['time']:.4f}" if row.get("diverged") else ""))
    print(f"\nthe stream function (psi = 0 on the walls; reference {REFERENCE_RUN}, largest |psi| of its first snapshot "
          f"{reference_stream['scale']:.4f}):")
    print(f"{'run':>24} {'end':>6} | {'rms d %':>7} {'max d %':>7} | {'d(0.35) %':>9} {'d(0.65) %':>9} {'d(1) %':>7} | "
          f"{'psi(0.65) %':>11} {'psi(1) %':>8} | {'place 0.6':>9} {'place 1':>7} | {'cells max':>9} {'cells 1':>8} | "
          f"{'K check':>7}")
    for label, row in rows.items():
        stream = row["stream"]

        def at(moment: str, key: str, factor: float = 100.0, width: int = 9, digits: int = 2) -> str:
            entry = stream["at"].get(moment)
            if entry is None or entry[key] is None:
                return f"{'':>{width}}"
            return f"{factor * entry[key]:{width}.{digits}f}"

        print(f"{label:>24} {stream['until']:6.3f} | {100 * stream['difference_rms']:7.2f} "
              f"{100 * stream['difference_largest']:7.2f} | {at('0.35', 'difference')} {at('0.65', 'difference')} "
              f"{at('1.0', 'difference', width=7)} | {at('0.65', 'largest_deviation', width=11)} "
              f"{at('1.0', 'largest_deviation', width=8)} | {at('0.6', 'distance', 1.0, 9, 4)} "
              f"{at('1.0', 'distance', 1.0, 7, 4)} | {stream['count_largest'][0]:4d}/{stream['count_largest'][1]:<4d} "
              f"{stream['count_end'][0]:3d}/{stream['count_end'][1]:<4d} | {100 * stream['energy_check']:6.2f}%"
              + (f" | against its control: rms {100 * stream['difference_control_rms']:.2f} %, "
                 + ", ".join(f"t {moment} {100 * entry['difference_control']:.2f} %"
                             for moment, entry in stream["at"].items() if "difference_control" in entry
                             and moment in ("0.35", "0.65", "1.0"))
                 if "difference_control_rms" in stream else ""))
    print(f"[micropolar_dipole_sensitivity] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


# ------------------------------------------------------------------------------------------------ the share round
SHARE_UPPER = {500: "control_n500", 1000: "control_n1000"}       # the Newtonian runs of viscosity nu
SHARE_REFERENCE_RESOLUTION = 1000
SHARE_REGION_TERMS = ("exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian")


def share_lower(tag: str, resolution: int) -> str:
    return f"share_low_s{tag}_n{resolution}"


def share_identity(label: str) -> dict:
    """series (upper | lower | a | b), share tag and value, tau, resolution of a label of the round."""
    if label in SHARE_UPPER.values():
        return {"series": "upper", "share": 0.0, "share_tag": None, "relaxation_time": None,
                "resolution": int(label.split("_n")[-1])}
    resolution, series, share, relaxation_time = dipole.SHARE_RUNS[label]
    tag = next(key for key, value in dipole.SHARE_VALUES.items() if value == share)
    return {"series": series, "share": share, "share_tag": tag, "relaxation_time": relaxation_time,
            "resolution": resolution}


def region_integrals(samples: dict, p: dict, until: float) -> dict:
    """int_0^until of the exchange and of the three dissipations, of the wall layer and of the interior."""
    times = np.asarray(samples["time"], dtype=np.float64)
    chosen = times <= until + 1e-9
    terms = filled_terms(samples, p)
    return {f"{name}{region}": float(np.trapezoid(terms[f"{name}{region}"][chosen], times[chosen]))
            for name in SHARE_REGION_TERMS for region in ("", "_wall", "_interior")}


def share_row(label: str) -> dict:
    """Everything the table keeps of one run of the round (without the comparisons between runs)."""
    run = dipole.load_run(label)
    summary, samples = run["summary"], run["samples"]
    p = dict(summary["parameters"])
    p.setdefault("initial_micro_rotation", "zero" if p["kind"] == "newtonian" else "half_vorticity")
    times = np.asarray(samples["time"], dtype=np.float64)
    row = describe(label)
    row.update(share_identity(label))
    row["viscosity"], row["coupling"] = p["viscosity"], p["coupling"]
    row["viscosity_rotation"], row["micro_inertia"] = p["viscosity_rotation"], p["micro_inertia"]
    # a Newtonian run's w is the passive zero field: its Theta and xi do nothing
    row["passive_micro_rotation"] = p["kind"] == "newtonian"
    row["initial_micro_rotation"] = p["initial_micro_rotation"]
    row["wall_rule"] = p.get("wall_rule", "body")
    row["lower_viscosity"] = p["viscosity"] - 0.5 * p["coupling"]
    row["reynolds_lower"] = dipole.RMS_VELOCITY * dipole.HALF_WIDTH / row["lower_viscosity"]
    row["wall_layer"] = p.get("wall_layer") or dipole.WALL_LAYER_LENGTHS * (p["length"] or dipole.CONTROL_LENGTH)
    row["steps"], row["timestep"] = summary["steps"], summary["timestep"]
    row["last_check"] = summary.get("last_check")
    row["end"] = {"time": float(times[-1]), "kinetic": float(samples["kinetic_energy"][-1]),
                  "spin": float(samples["spin_energy"][-1]), "energy": float(samples["energy"][-1]),
                  "enstrophy": float(samples["enstrophy"][-1])}
    # the second maximum: of the window around the second collision (enstrophy_peaks[1]) and, without a window,
    # the first maximum after the first one that stands out by 1 % of its value (all_enstrophy_peaks)
    first = row["enstrophy_peaks"][0]
    later = [peak for peak in row["all_enstrophy_peaks"] if first is not None and peak[0] > first[0] + 0.05]
    row["second_peak_any"] = list(later[0]) if later else None
    stream = stream_series(label)
    later_snapshots = [index for index, moment in enumerate(stream["time"]) if moment >= 0.2 - 1e-9]
    row["stream"] = {"thresholds": list(STREAM_THRESHOLDS), "scale": stream["scale"],
                     "cells_largest": [int(max(column)) for column in zip(*[stream["count"][index]
                                                                           for index in later_snapshots])],
                     "cells_mean": [float(np.mean(column)) for column in zip(*[stream["count"][index]
                                                                              for index in later_snapshots])],
                     "cells_end": stream["count"][-1],
                     "largest_end": stream["largest"][-1],
                     "energy_check": float(np.max(np.abs(np.asarray(stream["energy"])
                                                         / np.asarray(stream["kinetic_energy"]) - 1.0)))}
    row["stream_at"] = {}
    for moment in (0.6, 1.0):
        index = int(np.argmin(np.abs(np.asarray(stream["time"]) - moment)))
        if abs(stream["time"][index] - moment) < 1e-6:
            row["stream_at"][str(moment)] = {"x": stream["x"][index], "y": stream["y"][index],
                                             "largest": stream["largest"][index], "cells": stream["count"][index]}
    if "exchange" in samples:
        row["regions"] = {"to_end": region_integrals(samples, p, float(times[-1]))}
        if first is not None:
            row["regions"]["to_first_peak"] = region_integrals(samples, p, first[0])
    series = series_of(label)
    series["stream_time"], series["stream_cells"] = stream["time"], stream["count"]
    series["stream_largest"] = stream["largest"]
    series["wall_vorticity"] = np.nanmax(np.abs(np.asarray(samples["wall_fit_vorticity"], dtype=np.float64)),
                                         axis=1).tolist()
    if "exchange" in samples:
        terms = filled_terms(samples, p)
        for name in SHARE_REGION_TERMS:
            for region in ("", "_wall", "_interior"):
                series[name + region] = terms[name + region].tolist()
        if p["coupling"] > 0.0:
            # the filling f = sum V w . omega / (1/2 sum V |omega|^2): the flow feels nu - f c / 2
            series["filling"] = (1.0 + 2.0 * terms["exchange"] / (p["coupling"] * terms["vorticity_square"])).tolist()
    row["series_data"] = series
    return row


def share_measures(row: dict) -> dict:
    """The numbers of a run that are compared with the two baselines."""
    second = row["enstrophy_peaks"][1] or row["second_peak_any"]
    return {"first_peak": None if row["enstrophy_peaks"][0] is None else row["enstrophy_peaks"][0][1],
            "second_peak": None if second is None else second[1],
            "enstrophy_end": row["end"]["enstrophy"],
            "wall_vorticity": row["wall_vorticity_largest_whole"],
            "palinstrophy_over_enstrophy": row["palinstrophy_over_enstrophy_largest"][1],
            "cells_largest": row["stream"]["cells_largest"][0], "cells_largest_strong": row["stream"]["cells_largest"][1],
            "cells_end": row["stream"]["cells_end"][0], "cells_mean": row["stream"]["cells_mean"][0],
            "count_smooth_largest": row["vortex_count_largest_smooth"][0],
            "count_smooth_largest_strong": row["vortex_count_largest_smooth"][1],
            "count_smooth_mean": row["vortex_count_mean_smooth"][0],
            "count_own_largest": row["vortex_count_largest_own"][0],
            "count_own_largest_strong": row["vortex_count_largest_own"][1]}


def share_between(row: dict, upper: dict, lower: dict) -> dict:
    """Per measure of share_measures: the run's value, the two baselines' and the place between them,
    (value - upper) / (lower - upper): 0 on the upper baseline, 1 on the lower one, above 1 beyond the lower one
    (None when the two baselines hold the same value or one is missing)."""
    mine, high, low = share_measures(row), share_measures(upper), share_measures(lower)
    result = {}
    for key, value in mine.items():
        place = None
        if value is not None and high[key] is not None and low[key] is not None and low[key] != high[key]:
            place = (value - high[key]) / (low[key] - high[key])
        result[key] = {"value": value, "upper": high[key], "lower": low[key], "place": place}
    return result


def share_closeness(samples: dict, other_label: str, until: float):
    if other_label is None or not finished(other_label):
        return None
    other = dipole.load_run(other_label)["samples"]
    reference = {key: np.asarray(other[key], dtype=np.float64) for key in ("time", "enstrophy", "kinetic_energy",
                                                                           "energy")}
    until = min(until, float(reference["time"][-1]))
    entry = closeness(samples, reference, until)
    entry["against"] = other_label
    return entry


def command_share(arguments) -> int:
    labels = [label for label in list(SHARE_UPPER.values()) + list(dipole.SHARE_RUNS) if finished(label)]
    rows = {}
    for label in labels:
        row = share_row(label)
        samples = dipole.load_run(label)["samples"]
        until = float(np.asarray(samples["time"])[-1])
        resolution, tag = row["resolution"], row["share_tag"]
        upper = SHARE_UPPER[resolution]
        lower = None if tag is None else share_lower(tag, resolution)
        # the root mean square over [0, the run's end] of Z / Z_other - 1 (and of K, E) against: the upper and the
        # lower baseline of the same resolution, and the two at W / dx = 1000 (the references)
        row["deviation"] = {
            "upper": None if label == upper else share_closeness(samples, upper, until),
            "lower": None if label == lower else share_closeness(samples, lower, until),
            "upper_reference": (None if label == SHARE_UPPER[SHARE_REFERENCE_RESOLUTION] else
                                share_closeness(samples, SHARE_UPPER[SHARE_REFERENCE_RESOLUTION], until)),
            "lower_reference": (None if tag is None or label == share_lower(tag, SHARE_REFERENCE_RESOLUTION) else
                                share_closeness(samples, share_lower(tag, SHARE_REFERENCE_RESOLUTION), until))}
        rows[label] = row
    for label, row in rows.items():
        for name, other in (("against_upper", SHARE_UPPER[row["resolution"]]),
                            ("against_lower", None if row["share_tag"] is None
                             else share_lower(row["share_tag"], row["resolution"]))):
            if other is not None and other != label and other in rows:
                entry = against(row, rows[other])
                entry["wall_vorticity_whole_change"] = (row["wall_vorticity_largest_whole"]
                                                        / rows[other]["wall_vorticity_largest_whole"] - 1.0)
                entry["enstrophy_end_change"] = row["end"]["enstrophy"] / rows[other]["end"]["enstrophy"] - 1.0
                row[name] = entry
    for label, row in rows.items():
        if row["series"] in ("a", "b"):
            upper, lower = SHARE_UPPER[row["resolution"]], share_lower(row["share_tag"], row["resolution"])
            if upper in rows and lower in rows:
                row["between"] = share_between(row, rows[upper], rows[lower])
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "dipole_share.json"
    path.write_text(json.dumps({
        "viscosity": dipole.FAR_VISCOSITY, "shares": dipole.SHARE_VALUES,
        "relaxation_times": dipole.SHARE_RELAXATION_TIMES, "micro_inertia_series_b": dipole.SHARE_MICRO_INERTIA,
        "wall_layer": dipole.SHARE_WALL_LAYER, "upper_baselines": {str(key): value for key, value in SHARE_UPPER.items()},
        "vortex_thresholds": list(VORTEX_THRESHOLDS), "smoothing_width": SMOOTHING_WIDTH,
        "stream_thresholds": list(STREAM_THRESHOLDS), "benchmark": dipole.BENCHMARK, "runs": rows},
        indent=1), encoding="utf-8", newline="\n")

    def cell(value, form: str, width: int) -> str:
        return f"{'':>{width}}" if value is None else f"{value:{width}{form}}"

    print(f"{'run':>30} {'s':>4} {'tau':>5} | {'peak 1 (t, Z)':>16} {'peak 2 (t, Z)':>16} {'Z(1)':>6} {'wall':>6} | "
          f"{'cells max/end':>13} {'Nv smooth':>9} {'Nv own':>10} {'P/Z':>6} | {'rms Z %: up':>11} {'low':>6} "
          f"{'up ref':>6} {'low ref':>7} | {'K(1)':>6} {'S(1)':>6} | {'x, y (0.6)':>13} {'x, y (1)':>13}")
    for label, row in rows.items():
        first, second = row["enstrophy_peaks"][0], row["enstrophy_peaks"][1] or row["second_peak_any"]
        deviation = row["deviation"]
        places = [row["stream_at"].get(moment) for moment in ("0.6", "1.0")]
        print(f"{label:>30} {row['share']:4.2f} {cell(row['relaxation_time'], 'g', 5)} | "
              + (f"({first[0]:.4f}, {first[1]:6.1f})" if first else f"{'none':>16}") + " "
              + (f"({second[0]:.4f}, {second[1]:6.1f})" if second else f"{'none':>16}")
              + f" {row['end']['enstrophy']:6.1f} {row['wall_vorticity_largest_whole']:6.0f} | "
              + f"{row['stream']['cells_largest'][0]:3d}/{row['stream']['cells_end'][0]:<2d} "
              + f"{row['stream']['cells_largest'][1]:3d}/{row['stream']['cells_end'][1]:<2d} "
              + f"{row['vortex_count_largest_smooth'][0]:4d}/{row['vortex_count_largest_smooth'][1]:<4d} "
              + f"{row['vortex_count_largest_own'][0]:5d}/{row['vortex_count_largest_own'][1]:<4d} "
              + f"{row['palinstrophy_over_enstrophy_largest'][1]:6.0f} | "
              + " ".join(cell(None if deviation[key] is None else 100.0 * deviation[key]["enstrophy_rms"], ".2f", width)
                         for key, width in (("upper", 11), ("lower", 6), ("upper_reference", 6),
                                            ("lower_reference", 7)))
              + f" | {row['end']['kinetic']:6.4f} {row['end']['spin']:6.4f} | "
              + " ".join(f"{'':>13}" if place is None else f"{place['x']:6.3f},{place['y']:6.3f}" for place in places)
              + (f"  DIVERGED t = {row['diverged']['time']:.4f}" if row.get("diverged") else ""))
    print("\nbetween the baselines, (value - upper) / (lower - upper): 0 = the upper baseline (viscosity nu), 1 = the "
          "lower one (nu (1 - s / 2))")
    keys = ("first_peak", "second_peak", "enstrophy_end", "wall_vorticity", "cells_largest", "cells_end",
            "count_smooth_largest", "count_smooth_largest_strong")
    print(f"{'run':>30} | " + " ".join(f"{key[:14]:>20}" for key in keys))
    for label, row in rows.items():
        if "between" not in row:
            continue
        cells = []
        for key in keys:
            entry = row["between"][key]
            value = "none" if entry["value"] is None else f"{entry['value']:.6g}"
            place = "" if entry["place"] is None else f" ({entry['place']:+.2f})"
            cells.append(f"{value + place:>20}")
        print(f"{label:>30} | " + " ".join(cells))
    print(f"[micropolar_dipole_sensitivity] {path.relative_to(REPOSITORY_ROOT)}")
    return 0


def command_counts(arguments) -> int:
    counts = snapshot_measures(arguments.name, refresh=arguments.refresh)
    for index, moment in enumerate(counts["time"]):
        print(f"t = {moment:.3f}: N_v own {counts['count_own'][index]}, smoothed (sigma {SMOOTHING_WIDTH:g}) "
              f"{counts['count_smooth'][index]}; Z {counts['enstrophy'][index]:.1f}, "
              f"P / Z {counts['palinstrophy'][index] / counts['enstrophy'][index]:.0f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sensitivity")
    add = commands.add_parser("sensitivity-add", help="add rows to dipole_sensitivity.json, the others unchanged")
    add.add_argument("labels", nargs="+")
    role_two = commands.add_parser("role2")
    role_two.add_argument("--wall", choices=("body", "free"), default="body",
                          help="body: the runs of 2026-12-12 (w_b = 0 in c curl w) -> dipole_role2.json; free: their "
                               "repeats on the free wall of the micro-rotation -> dipole_role2_free.json, same keys")
    commands.add_parser("share")
    counts = commands.add_parser("counts")
    counts.add_argument("--name", required=True)
    counts.add_argument("--refresh", action="store_true")
    commands.add_parser("linear-check")
    arguments = parser.parse_args()
    return {"sensitivity": command_sensitivity, "sensitivity-add": command_sensitivity_add,
            "role2": command_role2, "share": command_share,
            "counts": command_counts, "linear-check": command_linear_check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
