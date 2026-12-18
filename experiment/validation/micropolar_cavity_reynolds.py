"""
micropolar_cavity_reynolds.py - the lid-driven cavity of micropolar_cavity_reference.py at several Reynolds numbers,
on a graphics card (torch, float64).

The discretization is that of micropolar_cavity_reference.py, unchanged: stream function psi, vorticity omega and
microrotation w on a uniform grid of nodes, second-order central differences (also for the advection: no upwinding),
the wall vorticity by Jensen's formula, the Poisson equation by a sine transform, w = 0 on the four walls. Only the
time stepping differs: the three-stage strong-stability-preserving Runge-Kutta scheme (Shu and Osher) instead of
forward Euler, so that the step is bounded by the advection (STEP_ADVECTION h / U) and the diffusion
(STEP_DIFFUSION h^2 / nu), not by 2 nu / U^2. A steady state of the steps is a steady state of the same discrete
equations, so at the Reynolds number 400 the extrema must agree with cavity_reference.json to the tolerance of the
steady state.

The sine transform of the interior nodes is taken as the real Fourier transform of the field continued oddly in both
directions (2 n x 2 n nodes); a batch of SAMPLE steps is recorded once as a CUDA graph and replayed.

The Reynolds number is U L / nu_inf with nu_inf = (mu + kappa / 2) / rho (micropolar_cavity_reference.case_parameters):
the cases newtonian_far (viscosity mu + kappa / 2), newtonian_wall (mu + kappa) and micropolar (kappa / mu = 3,
l = L / 20, Theta = l^2, w = 0 on the walls).

  run     One Reynolds number, some cases, a sequence of grids (each finer grid starts from the coarser solution).
          Every grid runs until its three centre-line extrema change by less than --tolerance between two samples
          one --window apart, twice in a row (the criterion of micropolar_cavity_reference.solve), or to --end-time.
          The three extrema, the kinetic energy and the smallest psi are sampled every --sample. Per case:
          <parts>/re<R>_<case>.json (the numbers), <parts>/series_re<R>_<case>.npz (the series of every grid) and
          the finest grid's fields <fields>/cavity_reference_re<R>_<case>.npz (psi, omega, w as float32, the format of
          cavity_reference_<case>.npz; split into <stem>_stream / _vorticity / _spin.npz when one file would pass
          FILE_LIMIT, see save_fields / load_fields).
  table   The parts -> claude/micropolar_crossing/cavity_reference/cavity_reference_reynolds.json: per Reynolds
          number and case the extrapolated measures, the steadiness, the change of the micropolar extrema against
          the two Newtonian fluids, the finest grid's centre lines and (micropolar) the three terms of the spin
          equation beyond 2 l from the walls; the runs at 400 against cavity_reference.json. The series files are
          copied beside it as cavity_series_re<R>_<case>.npz (keys n<N>_time, n<N>_u_min, ..., one set per grid).

--tag T (run and table) keeps a set of solves apart: its parts in <parts>/T/, the fields
cavity_reference_re<R>_T_<case>.npz, the table cavity_reference_re<R>_T.json (one Reynolds number) and the series
cavity_series_re<R>_T_<case>.npz; cavity_reference_reynolds.json reads only the untagged parts. The refined reference
at Re 400 (2026-12-18) is --tag fine with the grids 512, 768, 1024.

Run with an interpreter that has torch with CUDA (the main virtual environment has none); pick the card with
CUDA_VISIBLE_DEVICES=GPU-<uuid>. The table needs no torch.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiment.validation import micropolar_cavity_reference as reference      # noqa: E402

PARTS = _REPO_ROOT / "logs" / "micropolar_cavity_reynolds"
FIELDS = _REPO_ROOT / "claude" / "micropolar_crossing" / "cavity_reference"
CASES = ("newtonian_far", "newtonian_wall", "micropolar")
STEP_ADVECTION = 0.6            # step <= this x h / U (the three-stage scheme is stable to sqrt(3) on the imaginary axis)
STEP_DIFFUSION = 0.25           # step <= this x h^2 / nu (stable to about 2.5 / 8 on the real axis)
STEP_RELAXATION = 0.5           # step <= this x Theta / (2 c)
LINE_INTERVAL = 1.0             # time between two stored centre lines (for the time means of an unsteady solution)
ANALYSIS_WINDOW = 500.0         # the last part of an unsteady run that the oscillation is measured on
MEASURED = ("u_min", "v_max", "v_min", "kinetic_energy", "stream_min")


# ------------------------------------------------------------------------------------------------ the solver
class CavitySolver:
    """Fields on the card and the steps of micropolar_cavity_reference.solve with the three-stage scheme."""

    def __init__(self, resolution: int, parameters: dict, device: str, start: dict | None = None):
        import torch

        self.torch = torch
        self.resolution = resolution
        self.spacing = 1.0 / resolution
        self.parameters = parameters
        self.viscosity, self.coupling = parameters["viscosity"], parameters["coupling"]
        self.rotation, self.inertia = parameters["rotation"], parameters["inertia"]
        self.micropolar = self.coupling > 0.0
        if self.micropolar and (parameters["spin_equation"] != "full" or parameters["spin_walls"] != "held"):
            raise ValueError("this solver is written for the full spin equation with w = 0 on the walls")
        options = {"dtype": torch.float64, "device": device}
        shape = (resolution + 1, resolution + 1)
        self.vorticity = torch.zeros(shape, **options)
        self.spin = torch.zeros(shape, **options)
        self.stream = torch.zeros(shape, **options)
        if start is not None:
            self.vorticity.copy_(torch.from_numpy(reference.refine(start["vorticity"], resolution)))
            if self.micropolar:
                self.spin.copy_(torch.from_numpy(reference.refine(start["spin"], resolution)))
                self.spin[0, :] = 0.0
                self.spin[-1, :] = 0.0
                self.spin[:, 0] = 0.0
                self.spin[:, -1] = 0.0
        interior = (resolution - 1, resolution - 1)
        self.vorticity_start = torch.zeros(interior, **options)
        self.spin_start = torch.zeros(interior, **options)
        index = torch.arange(1, resolution, **options)
        line = (2.0 * torch.cos(math.pi * index / resolution) - 2.0) / self.spacing ** 2
        self.eigenvalue = line[:, None] + line[None, :]
        self.extension = torch.zeros((2 * resolution, 2 * resolution), **options)
        self.inverse_scale = (2.0 / resolution) ** 2
        # the step: advection, diffusion of omega and of w, relaxation of w
        step = min(STEP_ADVECTION * self.spacing / reference.LID_SPEED,
                   STEP_DIFFUSION * self.spacing ** 2 / self.viscosity)
        if self.micropolar:
            step = min(step, STEP_DIFFUSION * self.spacing ** 2 * self.inertia / self.rotation,
                       STEP_RELAXATION * self.inertia / (2.0 * self.coupling))
        self.largest_step = step

    # -- the sine transform of the interior nodes, by the real Fourier transform of the odd continuation
    def _sine_transform(self, interior):
        torch = self.torch
        n = self.resolution
        extension = self.extension
        extension[1:n, 1:n] = interior
        extension[n + 1:, 1:n] = -torch.flip(interior, dims=(0,))
        extension[1:n, n + 1:] = -torch.flip(interior, dims=(1,))
        extension[n + 1:, n + 1:] = torch.flip(interior, dims=(0, 1))
        return -0.25 * torch.fft.rfft2(extension).real[1:n, 1:n]

    def update_stream_and_walls(self) -> None:
        """psi from the interior omega, then the wall vorticity (Jensen); w stays 0 on the walls."""
        transformed = self._sine_transform(-self.vorticity[1:-1, 1:-1]) / self.eigenvalue
        self.stream[1:-1, 1:-1] = self.inverse_scale * self._sine_transform(transformed)
        stream, vorticity = self.stream, self.vorticity
        scale = 1.0 / (2.0 * self.spacing ** 2)
        vorticity[1:-1, 0] = (stream[1:-1, 2] - 8.0 * stream[1:-1, 1]) * scale
        vorticity[1:-1, -1] = (stream[1:-1, -3] - 8.0 * stream[1:-1, -2]) * scale - 3.0 * reference.LID_SPEED / self.spacing
        vorticity[0, 1:-1] = (stream[2, 1:-1] - 8.0 * stream[1, 1:-1]) * scale
        vorticity[-1, 1:-1] = (stream[-3, 1:-1] - 8.0 * stream[-2, 1:-1]) * scale

    def _laplacian(self, field):
        return (field[2:, 1:-1] + field[:-2, 1:-1] + field[1:-1, 2:] + field[1:-1, :-2]
                - 4.0 * field[1:-1, 1:-1]) / self.spacing ** 2

    def rates(self) -> tuple:
        """d omega / dt and d w / dt of the interior nodes (psi and the walls must be current)."""
        stream, spacing = self.stream, self.spacing
        velocity_x = (stream[1:-1, 2:] - stream[1:-1, :-2]) / (2.0 * spacing)
        velocity_y = -(stream[2:, 1:-1] - stream[:-2, 1:-1]) / (2.0 * spacing)

        def advection(field):
            return (velocity_x * (field[2:, 1:-1] - field[:-2, 1:-1])
                    + velocity_y * (field[1:-1, 2:] - field[1:-1, :-2])) / (2.0 * spacing)

        vorticity_rate = -advection(self.vorticity) + self.viscosity * self._laplacian(self.vorticity)
        spin_rate = None
        if self.micropolar:
            vorticity_rate = vorticity_rate - self.coupling * self._laplacian(self.spin)
            spin_rate = -advection(self.spin) + (self.rotation * self._laplacian(self.spin) + self.coupling * (
                self.vorticity[1:-1, 1:-1] - 2.0 * self.spin[1:-1, 1:-1])) / self.inertia
        return vorticity_rate, spin_rate

    def step(self, step: float) -> None:
        """One step of the three-stage scheme: q1 = q + dt L(q), q2 = 3/4 q + 1/4 (q1 + dt L(q1)),
        q = 1/3 q + 2/3 (q2 + dt L(q2))."""
        vorticity, spin = self.vorticity[1:-1, 1:-1], self.spin[1:-1, 1:-1]
        self.vorticity_start.copy_(vorticity)
        if self.micropolar:
            self.spin_start.copy_(spin)
        for weight_start, weight_stage in ((0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0)):
            self.update_stream_and_walls()
            vorticity_rate, spin_rate = self.rates()
            new_vorticity = weight_stage * (vorticity + step * vorticity_rate)
            if weight_start > 0.0:
                new_vorticity = new_vorticity + weight_start * self.vorticity_start
            if self.micropolar:
                new_spin = weight_stage * (spin + step * spin_rate)
                if weight_start > 0.0:
                    new_spin = new_spin + weight_start * self.spin_start
                spin.copy_(new_spin)
            vorticity.copy_(new_vorticity)

    def sample(self) -> np.ndarray:
        """[u on the vertical centre line, v on the horizontal one, kinetic energy, smallest psi] (the definitions of
        micropolar_cavity_reference.measures), brought to the host."""
        torch = self.torch
        self.update_stream_and_walls()
        stream, spacing, n = self.stream, self.spacing, self.resolution
        middle = n // 2
        horizontal = torch.zeros(n + 1, dtype=stream.dtype, device=stream.device)
        horizontal[1:-1] = (stream[middle, 2:] - stream[middle, :-2]) / (2.0 * spacing)
        horizontal[-1] = reference.LID_SPEED
        vertical = torch.zeros(n + 1, dtype=stream.dtype, device=stream.device)
        vertical[1:-1] = -(stream[2:, middle] - stream[:-2, middle]) / (2.0 * spacing)
        velocity_x = (stream[1:-1, 2:] - stream[1:-1, :-2]) / (2.0 * spacing)
        velocity_y = -(stream[2:, 1:-1] - stream[:-2, 1:-1]) / (2.0 * spacing)
        energy = 0.5 * (velocity_x ** 2 + velocity_y ** 2).sum() * spacing ** 2 + 0.25 * reference.LID_SPEED ** 2 * spacing
        return torch.cat([horizontal, vertical, energy.reshape(1), stream.min().reshape(1)]).cpu().numpy()

    def host_fields(self) -> dict:
        self.update_stream_and_walls()
        return {"stream": self.stream.cpu().numpy(), "vorticity": self.vorticity.cpu().numpy(),
                "spin": self.spin.cpu().numpy()}


def line_extrema(coordinate: np.ndarray, sample: np.ndarray) -> np.ndarray:
    count = coordinate.size
    horizontal, vertical = sample[:count], sample[count:2 * count]
    return np.array([reference.extremum(coordinate, horizontal, "min")[0],
                     reference.extremum(coordinate, vertical, "max")[0],
                     reference.extremum(coordinate, vertical, "min")[0], sample[-2], sample[-1]])


def solve(resolution: int, parameters: dict, device: str, start: dict | None, end_time: float, tolerance: float,
          window: float, sample_interval: float, report=print) -> dict:
    import torch

    solver = CavitySolver(resolution, parameters, device, start)
    steps_per_sample = max(1, math.ceil(sample_interval / solver.largest_step - 1e-9))
    step = sample_interval / steps_per_sample
    samples_per_window = max(1, int(round(window / sample_interval)))
    samples_per_line = max(1, int(round(LINE_INTERVAL / sample_interval)))
    coordinate = np.linspace(0.0, 1.0, resolution + 1)
    # warm-up on a side stream (the plans of the transforms), then one sample's steps recorded as a graph
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(steps_per_sample):
            solver.step(step)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(steps_per_sample):
            solver.step(step)
    samples_done = 1                                   # the warm-up was one sample's steps
    started = time.time()
    first = solver.sample()
    series = {name: [value] for name, value in zip(("time",) + MEASURED,
                                                   (steps_per_sample * step,) + tuple(line_extrema(coordinate, first)))}
    lines_time, lines_horizontal, lines_vertical = [], [], []
    last, passes, change, steady = None, 0, None, False
    total_samples = int(math.ceil(end_time / sample_interval - 1e-9))
    while samples_done < total_samples:
        graph.replay()
        samples_done += 1
        values = solver.sample()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"the solution left the finite numbers at t = {samples_done * sample_interval:.3f}")
        extrema = line_extrema(coordinate, values)
        moment = samples_done * steps_per_sample * step
        series["time"].append(moment)
        for name, value in zip(MEASURED, extrema):
            series[name].append(float(value))
        if samples_done % samples_per_line == 0:
            lines_time.append(moment)
            lines_horizontal.append(values[:resolution + 1])
            lines_vertical.append(values[resolution + 1:2 * resolution + 2])
        if samples_done % samples_per_window == 0:
            current = extrema[:3]
            if last is not None:
                change = float(np.abs(current - last).max())
                passes = passes + 1 if change < tolerance else 0
                if report and samples_done % (samples_per_window * 20) == 0:
                    report(f"  n = {resolution}: t = {moment:7.1f}  u_min {current[0]:+.7f}  v_max {current[1]:+.7f}  "
                           f"v_min {current[2]:+.7f}  K {extrema[3]:.7f}  change {change:.1e}  "
                           f"({time.time() - started:.0f} s)")
                if passes >= 2:
                    steady = True
                    break
            last = current
    torch.cuda.synchronize()
    seconds = time.time() - started
    fields = solver.host_fields()
    result = reference.measures(fields["stream"])
    result.update({"resolution": resolution, "time": samples_done * steps_per_sample * step,
                   "steps": samples_done * steps_per_sample, "step": step, "steady": steady, "last_change": change,
                   "seconds": seconds, "sample_interval": sample_interval,
                   "series": {name: np.asarray(values) for name, values in series.items()},
                   "lines": {"time": np.asarray(lines_time), "u": np.asarray(lines_horizontal),
                             "v": np.asarray(lines_vertical)}})
    result.update(fields)
    if solver.micropolar:
        interior = (slice(1, -1), slice(1, -1))
        result["spin_minus_half_vorticity_rms"] = float(np.sqrt(
            ((fields["spin"][interior] - 0.5 * fields["vorticity"][interior]) ** 2).mean()))
        result["half_vorticity_rms"] = float(np.sqrt(((0.5 * fields["vorticity"][interior]) ** 2).mean()))
        result["spin_terms"] = spin_terms(fields, parameters)
    if not steady:
        result["oscillation"] = oscillation(result["series"], result["lines"])
    return result


# ------------------------------------------------------------------------------------------------ measures
def spin_terms(fields: dict, parameters: dict) -> dict:
    """The terms of the spin equation per unit density, Theta v . grad w (transport), xi lap w (diffusion) and
    c (omega - 2 w) (coupling), as root mean squares over the nodes farther than 2 l from every wall (and Theta dw/dt,
    their balance, with the sign of the equation: Theta dw/dt = - transport + diffusion + coupling)."""
    stream, vorticity, spin = fields["stream"], fields["vorticity"], fields["spin"]
    resolution = stream.shape[0] - 1
    spacing = 1.0 / resolution
    velocity_x = (stream[1:-1, 2:] - stream[1:-1, :-2]) / (2.0 * spacing)
    velocity_y = -(stream[2:, 1:-1] - stream[:-2, 1:-1]) / (2.0 * spacing)
    transport = parameters["inertia"] * (velocity_x * (spin[2:, 1:-1] - spin[:-2, 1:-1])
                                         + velocity_y * (spin[1:-1, 2:] - spin[1:-1, :-2])) / (2.0 * spacing)
    diffusion = parameters["rotation"] * (spin[2:, 1:-1] + spin[:-2, 1:-1] + spin[1:-1, 2:] + spin[1:-1, :-2]
                                          - 4.0 * spin[1:-1, 1:-1]) / spacing ** 2
    coupling = parameters["coupling"] * (vorticity[1:-1, 1:-1] - 2.0 * spin[1:-1, 1:-1])
    coordinate = np.linspace(0.0, 1.0, resolution + 1)[1:-1]
    distance = np.minimum.outer(np.minimum(coordinate, 1.0 - coordinate), np.minimum(coordinate, 1.0 - coordinate))
    reach = 2.0 * parameters["length"]
    chosen = distance > reach + 1e-12

    def root_mean_square(term):
        return float(np.sqrt((term[chosen] ** 2).mean()))
    return {"distance_from_walls": reach, "nodes": int(chosen.sum()),
            "transport": root_mean_square(transport), "diffusion": root_mean_square(diffusion),
            "coupling": root_mean_square(coupling),
            "balance": root_mean_square(-transport + diffusion + coupling),
            "spin_rms": root_mean_square(spin[1:-1, 1:-1]),
            "half_vorticity_rms": root_mean_square(0.5 * vorticity[1:-1, 1:-1])}


def peaks(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Local maxima (time, value), each refined by the parabola through three samples."""
    found = []
    for index in range(1, values.size - 1):
        if values[index] >= values[index - 1] and values[index] > values[index + 1]:
            left, centre, right = values[index - 1], values[index], values[index + 1]
            curvature = left - 2.0 * centre + right
            offset = 0.5 * (left - right) / curvature if curvature < 0.0 else 0.0
            found.append((times[index] + offset * (times[1] - times[0]), centre - 0.25 * (left - right) * offset))
    return np.asarray(found).reshape(-1, 2)


def oscillation(series: dict, lines: dict) -> dict:
    """What an unsteady run shows over its last ANALYSIS_WINDOW: per measure the mean, the smallest and largest value
    and half their difference; the maxima of the kinetic energy (their times give the periods), the growth rate of
    the height of those maxima above the mean (a fit of its logarithm), the dominant frequency of the kinetic energy;
    and the time means of the centre lines."""
    times = series["time"]
    chosen = times >= times[-1] - ANALYSIS_WINDOW - 1e-9
    result = {"window": [float(times[chosen][0]), float(times[chosen][-1])], "measures": {}}
    for name in MEASURED:
        values = series[name][chosen]
        result["measures"][name] = {"mean": float(values.mean()), "smallest": float(values.min()),
                                    "largest": float(values.max()),
                                    "half_range": float(0.5 * (values.max() - values.min()))}
    energy = series["kinetic_energy"][chosen]
    found = peaks(times[chosen], energy)
    result["energy_maxima"] = len(found)
    if len(found) >= 3:
        periods = np.diff(found[:, 0])
        heights = found[:, 1] - energy.mean()
        result["period_mean"] = float(periods.mean())
        result["period_spread"] = float(periods.std())
        result["maximum_height_first_last"] = [float(heights[0]), float(heights[-1])]
        positive = heights > 0.0
        if positive.sum() >= 3:
            slope = np.polyfit(found[positive, 0], np.log(heights[positive]), 1)[0]
            result["height_growth_rate"] = float(slope)
    detrended = energy - energy.mean()
    spacing = float(times[1] - times[0])
    spectrum = np.abs(np.fft.rfft(detrended * np.hanning(detrended.size)))
    frequency = np.fft.rfftfreq(detrended.size, spacing)
    if spectrum.size > 2:
        largest = 1 + int(np.argmax(spectrum[1:]))
        result["dominant_frequency"] = float(frequency[largest])
        result["dominant_share"] = float(spectrum[largest] ** 2 / (spectrum[1:] ** 2).sum())
    line_times = lines["time"]
    if line_times.size:
        chosen_lines = line_times >= times[-1] - ANALYSIS_WINDOW - 1e-9
        if chosen_lines.any():
            result["mean_lines"] = {"u": lines["u"][chosen_lines].mean(axis=0), "v": lines["v"][chosen_lines].mean(axis=0),
                                    "count": int(chosen_lines.sum())}
    return result


FILE_LIMIT = 5_000_000                       # bytes: larger field files are split into one file per field


def save_fields(folder: pathlib.Path, stem: str, fields: dict) -> list:
    """The fields (float32) as <stem>.npz, or, when that file would be larger than FILE_LIMIT, as one file per field
    <stem>_<name>.npz holding the one array <name> (load_fields reads either). The paths written."""
    import io
    arrays = {name: np.asarray(value, dtype=np.float32) for name, value in fields.items()}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    if len(buffer.getvalue()) <= FILE_LIMIT:
        (folder / f"{stem}.npz").write_bytes(buffer.getvalue())
        return [folder / f"{stem}.npz"]
    written = []
    for name, value in arrays.items():
        np.savez_compressed(folder / f"{stem}_{name}.npz", **{name: value})
        written.append(folder / f"{stem}_{name}.npz")
    return written


def load_fields(folder: pathlib.Path, stem: str) -> dict:
    """The fields of save_fields: <stem>.npz, else the files <stem>_<name>.npz."""
    whole = folder / f"{stem}.npz"
    if whole.exists():
        with np.load(whole) as archive:
            return {name: archive[name] for name in archive.files}
    fields = {}
    for name in ("stream", "vorticity", "spin"):
        with np.load(folder / f"{stem}_{name}.npz") as archive:
            fields[name] = archive[name]
    return fields


def to_json(value):
    if isinstance(value, dict):
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


# ------------------------------------------------------------------------------------------------ commands
def command_run(arguments) -> int:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda"
    PARTS.mkdir(parents=True, exist_ok=True)
    out = _REPO_ROOT / arguments.out
    out.mkdir(parents=True, exist_ok=True)
    reynolds = arguments.reynolds
    tag = f"re{reynolds:g}" + (f"_{arguments.tag}" if arguments.tag else "")
    parts = PARTS / arguments.tag if arguments.tag else PARTS
    parts.mkdir(parents=True, exist_ok=True)
    resolutions = [int(value) for value in arguments.resolutions]
    for case in arguments.cases:
        parameters = reference.case_parameters(case, reynolds)
        print(f"[cavity] Re {reynolds:g} {case}: nu {parameters['viscosity']:.6g}, c {parameters['coupling']:.6g}, "
              f"xi {parameters['rotation']:.6g}, Theta {parameters['inertia']}; card {torch.cuda.get_device_name(0)}",
              flush=True)
        grids, start, series = [], None, {}
        for resolution in resolutions:
            result = solve(resolution, parameters, device, start, arguments.end_time, arguments.tolerance,
                           arguments.window, arguments.sample, report=lambda text: print(text, flush=True))
            print(f"  n = {resolution}: steady {result['steady']} at t = {result['time']:.2f} (last change "
                  f"{result['last_change']:.1e}), {result['steps']:,} steps of {result['step']:.3e}, "
                  f"{result['seconds']:.0f} s: u_min {result['u_min']:+.7f} at y {result['y_at_u_min']:.4f}, v_max "
                  f"{result['v_max']:+.7f} at x {result['x_at_v_max']:.4f}, v_min {result['v_min']:+.7f} at x "
                  f"{result['x_at_v_min']:.4f}, psi_min {result['stream_min']:+.7f}, K {result['kinetic_energy']:.7f}",
                  flush=True)
            if "oscillation" in result:
                swing = result["oscillation"]
                print(f"    unsteady: maxima of K {swing['energy_maxima']}, period {swing.get('period_mean')}, growth "
                      f"{swing.get('height_growth_rate')}, half ranges "
                      + ", ".join(f"{name} {swing['measures'][name]['half_range']:.2e}" for name in MEASURED), flush=True)
            for name, values in result["series"].items():
                series[f"n{resolution}_{name}"] = values
            start = result
            grids.append(result)
        finest = grids[-1]
        save_fields(out, f"cavity_reference_{tag}_{case}", {name: finest[name] for name in ("stream", "vorticity", "spin")})
        np.savez_compressed(parts / f"series_{tag}_{case}.npz", **series)
        entry = {"reynolds": reynolds, "case": case, "tag": arguments.tag, "parameters": parameters,
                 "resolutions": resolutions,
                 "method": {"time_stepping": "three-stage SSP Runge-Kutta", "step_advection": STEP_ADVECTION,
                            "step_diffusion": STEP_DIFFUSION, "step_relaxation": STEP_RELAXATION,
                            "tolerance": arguments.tolerance, "window": arguments.window,
                            "sample": arguments.sample, "end_time": arguments.end_time,
                            "analysis_window": ANALYSIS_WINDOW, "card": torch.cuda.get_device_name(0)},
                 "grids": [{key: value for key, value in grid.items()
                            if key not in ("stream", "vorticity", "spin", "series", "lines", "coordinate", "u", "v")}
                           for grid in grids],
                 "centre_lines": {"coordinate": finest["coordinate"], "u": finest["u"], "v": finest["v"]}}
        (parts / f"{tag}_{case}.json").write_text(json.dumps(to_json(entry), indent=1), encoding="utf-8", newline="\n")
    return 0


def extrapolated(entry: dict) -> dict:
    """Per measure the two finest grids' second-order extrapolation and the order of the three finest
    (micropolar_cavity_reference.extrapolate); for a grid that did not reach a steady state the time mean of the
    analysis window is used instead of the last value."""
    resolutions = entry["resolutions"]
    result = {}
    for key in reference.EXTREMA:
        values = []
        for grid in entry["grids"]:
            swing = grid.get("oscillation")
            if swing is not None and key in swing["measures"]:
                values.append(swing["measures"][key]["mean"])
            else:
                values.append(grid[key])
        result[key] = reference.extrapolate(values, resolutions)
        result[key]["values"] = values
    return result


def command_table(arguments) -> int:
    out = _REPO_ROOT / arguments.out
    parts = PARTS / arguments.tag if arguments.tag else PARTS
    table = {"definition": "Re = rho U L / (mu + kappa / 2); newtonian_far: viscosity mu + kappa / 2, newtonian_wall: "
                           "mu + kappa, micropolar: kappa / mu = 3, l = L / 20, j = l^2, w = 0 on the four walls",
             "reynolds": {}}
    if arguments.tag:
        table["tag"] = arguments.tag
    for path in sorted(parts.glob("re*_*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["extrapolated"] = extrapolated(entry)
        entry["steady"] = all(grid["steady"] for grid in entry["grids"])
        key = f"{entry['reynolds']:g}"
        table["reynolds"].setdefault(key, {"cases": {}})["cases"][entry["case"]] = entry
    for key, block in table["reynolds"].items():
        cases = block["cases"]
        if "micropolar" not in cases:
            continue
        mine = cases["micropolar"]["extrapolated"]
        block["micropolar_change"] = {}
        for other in ("newtonian_far", "newtonian_wall"):
            if other in cases:
                theirs = cases[other]["extrapolated"]
                block["micropolar_change"][f"against_{other}"] = {
                    name: abs(mine[name]["extrapolated"]) / abs(theirs[name]["extrapolated"]) - 1.0
                    for name in ("u_min", "v_max", "v_min", "kinetic_energy", "stream_min")}
    # the runs at 400 against the stored solution of micropolar_cavity_reference.py
    stored_path = FIELDS / "cavity_reference.json"
    if "400" in table["reynolds"] and stored_path.exists():
        stored = json.loads(stored_path.read_text(encoding="utf-8"))["cases"]
        check = {}
        for case, entry in table["reynolds"]["400"]["cases"].items():
            if case not in stored:
                continue
            old = stored[case]
            rows = {}
            for grid in entry["grids"]:
                match = [item for item in old["grids"] if item["resolution"] == grid["resolution"]]
                if match:
                    rows[str(grid["resolution"])] = {name: grid[name] - match[0][name] for name in reference.EXTREMA}
            rows["extrapolated"] = {name: entry["extrapolated"][name]["extrapolated"] - old["extrapolated"][name]["extrapolated"]
                                    for name in reference.EXTREMA}
            check[case] = rows
        table["check_400"] = {"against": "claude/micropolar_crossing/cavity_reference/cavity_reference.json "
                                         "(micropolar_cavity_reference.py, forward Euler)", "differences": check}
    if arguments.tag:
        keys = sorted(table["reynolds"])
        path = out / f"cavity_reference_re{'_'.join(keys)}_{arguments.tag}.json"
    else:
        path = out / "cavity_reference_reynolds.json"
    path.write_text(json.dumps(to_json(table), indent=1), encoding="utf-8", newline="\n")
    # the series of every grid beside the table: cavity_series_re<R>[_<tag>]_<case>.npz, keys n<N>_<measure>
    for series_path in sorted(parts.glob("series_re*_*.npz")):
        (out / series_path.name.replace("series_", "cavity_series_", 1)).write_bytes(series_path.read_bytes())
    print(f"[cavity] {path.relative_to(_REPO_ROOT)}")
    for key, block in table["reynolds"].items():
        for case, entry in block["cases"].items():
            zero = entry["extrapolated"]
            print(f"Re {key:>5} {case:>15}: steady {entry['steady']}, u_min {zero['u_min']['extrapolated']:+.6f} "
                  f"(order {zero['u_min']['order']}), v_max {zero['v_max']['extrapolated']:+.6f} "
                  f"({zero['v_max']['order']}), v_min {zero['v_min']['extrapolated']:+.6f} ({zero['v_min']['order']}), "
                  f"psi_min {zero['stream_min']['extrapolated']:+.6f}, K {zero['kinetic_energy']['extrapolated']:.6f}")
        for other, change in block.get("micropolar_change", {}).items():
            print(f"   micropolar {other}: " + ", ".join(f"{name} {100 * value:+.2f} %" for name, value in change.items()))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--reynolds", type=float, required=True)
    run.add_argument("--cases", nargs="+", default=list(CASES))
    run.add_argument("--resolutions", nargs="+", default=["256", "384", "512"])
    run.add_argument("--end-time", type=float, default=2000.0)
    run.add_argument("--tolerance", type=float, default=1e-7)
    run.add_argument("--window", type=float, default=5.0)
    run.add_argument("--sample", type=float, default=0.05)
    run.add_argument("--out", default="claude/micropolar_crossing/cavity_reference")
    run.add_argument("--tag", default="", help="a set of solves kept apart (parts in <parts>/<tag>, file names _<tag>)")
    table = commands.add_parser("table")
    table.add_argument("--out", default="claude/micropolar_crossing/cavity_reference")
    table.add_argument("--tag", default="")
    arguments = parser.parse_args()
    return {"run": command_run, "table": command_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
