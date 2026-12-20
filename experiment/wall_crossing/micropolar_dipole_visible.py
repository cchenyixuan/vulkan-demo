"""
micropolar_dipole_visible.py - the round of visible differences (2026-12-20 evening, claude/micropolar_mechanism_report.md
section 15): the dipole runs of micropolar_dipole.VISIBLE_RUNS (l towards the primary vortex's radius W / 10, Theta
growing as l^2; newt_mk: the Newtonian fluid of viscosity mu + kappa) against the Newtonian control of the same
resolution (control_n500 / control_n1000, viscosity mu + kappa / 2, Re = 625).

    table      the runs of the round that have finished and the reference runs
               -> claude/micropolar_crossing/dipole_visible.json
    quicklook  <run> [<run> ...]: twelve times in the layout of the thesis's figure 6.15 (figures/ch6/scripts/
               fig_dipole_evolution.py of the thesis): each panel the box x / W from -1 to 1 for |y| / W up to 0.7, the
               upper half the control of the run's resolution, the lower half the run's own upper half reflected about
               y = 0 with the sign of the vorticity changed; linear colour, saturated at +-150 U / W; the nodes averaged
               to 0.004 W as in the thesis's figure -> claude/thesis_data/ch6_micropolar/quicklook_visible_<run>.png;
               --pair: the upper half the micropolar run of PAIRS instead -> quicklook_pair_<run>.png

The intermediate-viscosity Newtonian runs (2026-12-20 evening, report section 16; PAIRS: newt_re500_n1000 against
mp_l50_n1000, newt_re450_n1000 against mp_l10_j01_n1000) have, besides the measures below, "against_micropolar": at
FIELD_TIMES on the upper half rms(omega - omega_mp) / rms(omega_N) and the distance of the primary vortex centres,
and the same two for the control against the micropolar run (the reference).

What a row holds:

    the measures of micropolar_dipole_sensitivity.describe (as the runs of the sensitivity round): E(t), Z(t) and its
        maxima in the two collision windows, the largest wall vorticity (x = W, particle fit), the tracked primary
        vortex, S(t), the energy account with the exchange X integrated to the first maximum t_1 (interior and wall
        layer of 3 l; for the runs of this round also the fixed layer of 0.06 W), E(1); and the changes against the
        control (micropolar_dipole_sensitivity.against);
    at FIELD_TIMES, from the stored vorticity (the grid of one particle spacing), on the upper half y > 0:
        rms(omega - omega_N) / rms(omega_N), omega_N the control's field at the same time;
        the primary vortex's centre: the tracked positive extremum of the samples (primary_trajectory: followed from
            (0, 0.1 W), off the walls by 0.03 W), and its distance to the control's;
        the secondary vortex (x > 0.5 W, omega < 0, the sign opposite to the primary): the largest |omega| there and
            its node ("largest", which can be the wall's boundary layer), and the strongest local extremum (5 x 5
            nodes) farther than 0.03 W from every wall ("off_wall");
        the area where omega > 50 U / W and where omega < -50 U / W.

    energy     <run> [<run> ...]: the energy data of runs (added on the user's request, 2026-12-20 evening: "also record
               some energy data so we might get some clue there"), per unit density and depth, the box holding K(0) = 2:
               series   claude/thesis_data/ch6_micropolar/data/dipole_visible_energy_series_<run>.npz: every sample of
                        the run (time) of E = K + S, K (kinetic, the solver's sum), S (spin), Z, P and the solver's
                        terms X (exchange), Phi_N, Phi_r, Phi_gamma, sum V |omega|^2 for the whole box (<term>), the
                        wall layer of 3 l and its interior (<term>_wall, <term>_interior) and, for the runs of
                        VISIBLE_RUNS, the fixed layer of 0.06 W (<term>_wall_fixed, <term>_interior_fixed); the t = 0
                        values set from the initial fields (micropolar_dipole_sensitivity.filled_terms); and their
                        integrals from 0 (cumulative_<term>, trapezoid);
               maps     claude/thesis_data/ch6_micropolar/data/dipole_visible_energy_maps_<run>[_part<k>].npz: at
                        FIGURE_TIMES the densities on the upper half (x / W from -1 to 1, y / W from 0 to 1), from the
                        stored vorticity omega and w - omega / 2 on the grid of one particle spacing, then averaged over
                        blocks to MAP_SPACING (float16, [time, x, y]; parts below 5 MB):
                            kinetic                 1/2 |u|^2, u from the stream function of omega (psi = 0 on the walls)
                            spin                    1/2 Theta w^2, w = (w - omega / 2) + omega / 2
                            exchange                c (w - omega / 2) omega
                            dissipation_rotation    2 c (w - omega / 2)^2
                            dissipation_gradient    xi |grad w|^2 (the solver's term is -xi w lap w: the same integral
                                                    when w = 0 on the walls, not the same density)
                            dissipation_newtonian   (nu - c / 2) omega^2
                        (a Newtonian run: kinetic and dissipation_newtonian only; t = 0 from analytic_fields);
               checks   claude/thesis_data/ch6_micropolar/data/dipole_visible_energy_checks.json: the integrals of the
                        maps over the box (both halves, before the averaging) over the solver's sums at the same time.
    energy-figure  <resolution> <run> ...: K(t), S(t), the dissipation rate and X(t) of the runs ->
               quicklook_visible_energy_series_n<resolution>.png; energy-maps <run>: the densities against the control
               at six times -> quicklook_visible_energy_maps_<run>.png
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
from experiment.wall_crossing import micropolar_dipole_sensitivity as sensitivity             # noqa: E402

TABLE = REPOSITORY_ROOT / "claude" / "micropolar_crossing" / "dipole_visible.json"
FIGURES = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch6_micropolar"
CONTROLS = {500: "control_n500", 1000: "control_n1000"}
REFERENCE_RUNS = ("control_n500", "mp_l50_n500", "mp_l25_n500", "control_n1000", "mp_l50_n1000",
                  "mp_l50_k10_n1000")
# the intermediate-viscosity Newtonian runs (report section 16) -> the micropolar run each is compared with
PAIRS = {"newt_re500_n1000": "mp_l50_n1000", "newt_re450_n1000": "mp_l10_j01_n1000"}
FIELD_TIMES = (0.35, 0.45, 0.5, 0.65, 0.8, 1.0)
FIGURE_TIMES = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.65, 0.8, 1.0)
AREA_LEVEL = 50.0                      # U / W
SECONDARY_X = 0.5                      # W: the secondary vortex is looked for at x > this
WALL_MARGIN = 0.03                     # W
COLOUR_LIMIT = 150.0                   # U / W
HALF_HEIGHT = 0.7                      # |y| / W drawn
FIGURE_SPACING = 0.004                 # W: the nodes of the quick-look figure (as the thesis's figure 6.15)
ENERGY_DATA = FIGURES / "data"
MAP_SPACING = 0.004                    # W: the nodes of the energy maps
MAP_FIELDS = ("kinetic", "spin", "exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian")
FILE_LIMIT = 5_000_000                 # bytes: a map file above this is split by time
SERIES_TERMS = ("kinetic", "spin", "exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian",
                "vorticity_square")
# map field -> the solver's sum it is checked against
SOLVER_SUM = {"kinetic": "kinetic", "spin": "spin", "exchange": "exchange",
              "dissipation_rotation": "dissipation_rotation", "dissipation_gradient": "dissipation_gradient",
              "dissipation_newtonian": "dissipation_newtonian"}


def label_of(name: str) -> str | None:
    """The log directory of a run: its name, or the name with _k2 (two cards); None when it has not finished."""
    for label in (name, f"{name}_k2"):
        if (dipole.run_directory(label) / "summary.json").exists():
            return label
    return None


def field_at(name: str, label: str, moment: float) -> np.ndarray:
    """The vorticity on the cell-centred nodes (index 0 = x) at `moment`; t = 0 from the analytic fields."""
    p = dipole.parameters(name)
    if moment == 0.0:
        grid = dipole.Grid(p["resolution"])
        x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
        return dipole.analytic_fields(x, y)["vorticity"]
    step = int(round(moment / p["timestep"]))
    with np.load(dipole.run_directory(label) / "fields" / f"field_{step:08d}.npz") as stored:
        if abs(float(stored["time"]) - moment) > 1e-6:
            raise ValueError(f"{label}: field at t = {float(stored['time'])}, wanted {moment}")
        return stored["vorticity"].astype(np.float64)


def secondary_of(upper: np.ndarray, axis: np.ndarray, upper_axis: np.ndarray) -> dict:
    """The secondary vortex of the upper half (x > SECONDARY_X, omega < 0): the largest |omega| and its node, and the
    strongest local extremum off the walls."""
    from scipy.ndimage import minimum_filter
    region = axis[:, None] > SECONDARY_X
    negative = np.where(region & (upper < 0.0), upper, 0.0)
    index = np.unravel_index(int(np.argmin(negative)), negative.shape)
    result = {"largest": {"vorticity": float(negative[index]), "x": float(axis[index[0]]),
                          "y": float(upper_axis[index[1]])}
              if negative[index] < 0.0 else None}
    local = (negative == minimum_filter(negative, size=5, mode="nearest")) & (negative < 0.0)
    off_wall = ((axis[:, None] < dipole.HALF_WIDTH - WALL_MARGIN) & (upper_axis[None, :] > WALL_MARGIN)
                & (upper_axis[None, :] < dipole.HALF_WIDTH - WALL_MARGIN))
    candidates = np.nonzero(local & off_wall)
    if candidates[0].size:
        strongest = int(np.argmin(negative[candidates]))
        column, row = candidates[0][strongest], candidates[1][strongest]
        result["off_wall"] = {"vorticity": float(negative[column, row]), "x": float(axis[column]),
                              "y": float(upper_axis[row])}
    else:
        result["off_wall"] = None
    return result


def field_measures(name: str, label: str, control_label: str, trajectory: dict, control_trajectory: dict) -> dict:
    """The measures at FIELD_TIMES (module docstring) of a run against its control."""
    p = dipole.parameters(name)
    resolution = p["resolution"]
    grid = dipole.Grid(resolution)
    cell = grid.spacing ** 2
    upper_axis = grid.axis[resolution:]
    control_name = CONTROLS[resolution]
    result = {}
    for moment in FIELD_TIMES:
        field = field_at(name, label, moment)[:, resolution:]
        control = field_at(control_name, control_label, moment)[:, resolution:]
        entry = {"rms_difference_over_control": float(np.sqrt(((field - control) ** 2).sum() / (control ** 2).sum())),
                 "area_positive": float(cell * (field > AREA_LEVEL).sum()),
                 "area_negative": float(cell * (field < -AREA_LEVEL).sum()),
                 "largest_vorticity": float(np.abs(field).max())}
        entry["secondary"] = secondary_of(field, grid.axis, upper_axis)
        mine, theirs = trajectory.get(moment), control_trajectory.get(moment)
        entry["primary"] = mine
        entry["primary_distance_to_control"] = (None if mine is None or theirs is None else
                                                math.hypot(mine["x"] - theirs["x"], mine["y"] - theirs["y"]))
        result[str(moment)] = entry
    return result


def pair_measures(name: str, label: str, labels: dict, trajectories: dict) -> dict:
    """A run of PAIRS against its micropolar run at FIELD_TIMES, on the upper half: rms(omega - omega_mp) /
    rms(omega_N) (omega_N: the control of the resolution) and the distance between the primary vortex centres; the same
    two for the control against the micropolar run (control_...), the reference."""
    micropolar = PAIRS[name]
    resolution = dipole.parameters(name)["resolution"]
    control = CONTROLS[resolution]
    result = {"micropolar": micropolar, "control": control, "times": {}}
    for moment in FIELD_TIMES:
        field = field_at(name, label, moment)[:, resolution:]
        theirs = field_at(micropolar, labels[micropolar], moment)[:, resolution:]
        reference = field_at(control, labels[control], moment)[:, resolution:]
        norm = float(np.sqrt((reference ** 2).sum()))
        entry = {"rms_difference_over_control": float(np.sqrt(((field - theirs) ** 2).sum())) / norm,
                 "control_rms_difference_over_control": float(np.sqrt(((reference - theirs) ** 2).sum())) / norm}
        centre, centre_mp, centre_control = (trajectories[run].get(moment) for run in (name, micropolar, control))
        entry["primary_distance_to_micropolar"] = (None if centre is None or centre_mp is None else
                                                   math.hypot(centre["x"] - centre_mp["x"], centre["y"] - centre_mp["y"]))
        entry["control_primary_distance_to_micropolar"] = (
            None if centre_control is None or centre_mp is None else
            math.hypot(centre_control["x"] - centre_mp["x"], centre_control["y"] - centre_mp["y"]))
        result["times"][str(moment)] = entry
    return result


def tracked(label: str) -> dict:
    """moment -> the tracked primary vortex {x, y, vorticity} at FIELD_TIMES (None where it is lost)."""
    samples = dipole.load_run(label)["samples"]
    times = np.asarray(samples["time"], dtype=np.float64)
    rows = sensitivity.primary_trajectory(samples)
    result = {}
    for moment in FIELD_TIMES:
        index = int(np.argmin(np.abs(times - moment)))
        if abs(times[index] - moment) < 1e-6 and np.isfinite(rows[index, 0]):
            result[moment] = {"x": float(rows[index, 0]), "y": float(rows[index, 1]),
                              "vorticity": float(rows[index, 2])}
        else:
            result[moment] = None
    return result


def fixed_layer_exchange(samples: dict, until: float) -> dict | None:
    """X of the fixed wall layer (0.06 W) and its interior integrated from 0 to `until`; X(0) = 0 (w(0) = omega / 2,
    or c = 0)."""
    if "exchange_wall_fixed" not in samples:
        return None
    times = np.asarray(samples["time"], dtype=np.float64)
    chosen = times <= until + 1e-9
    result = {}
    for region in ("wall_fixed", "interior_fixed"):
        values = np.array(samples[f"exchange_{region}"], dtype=np.float64)
        values[0] = 0.0
        result[f"exchange_{region}"] = float(np.trapezoid(values[chosen], times[chosen]))
    return result


def series_entry(samples: dict, trajectory_rows: np.ndarray) -> dict:
    """The series a reader may want to plot (JSON-ready)."""
    keys = ("time", "energy", "kinetic_energy", "spin_energy", "enstrophy", "palinstrophy")
    entry = {key: np.asarray(samples[key], dtype=np.float64).round(8).tolist() for key in keys}
    entry["wall_vorticity_largest"] = np.nanmax(np.abs(np.asarray(samples["wall_fit_vorticity"], dtype=np.float64)),
                                                axis=1).round(4).tolist()
    entry["primary_x"] = trajectory_rows[:, 0].round(5).tolist()
    entry["primary_y"] = trajectory_rows[:, 1].round(5).tolist()
    entry["primary_vorticity"] = trajectory_rows[:, 2].round(3).tolist()
    return entry


def row_of(name: str, label: str, control_row: dict | None) -> dict:
    row = sensitivity.describe(label)
    run = dipole.load_run(label)
    samples, p = run["samples"], run["summary"]["parameters"]
    row["run"] = name
    row["spin_end"] = float(samples["spin_energy"][-1])
    row["initial_spin_over_kinetic"] = row["initial"]["spin_energy"] / row["initial"]["kinetic_energy"]
    row["spin_largest"] = [float(samples["time"][int(np.argmax(samples["spin_energy"]))]),
                           float(np.max(samples["spin_energy"]))]
    row["wall_layer"] = (p.get("wall_layer") or dipole.WALL_LAYER_LENGTHS
                         * (p["length"] or dipole.CONTROL_LENGTH * dipole.HALF_WIDTH))
    first = row["enstrophy_peaks"][0]
    if first is not None:
        row["exchange_fixed_layer_to_first_peak"] = fixed_layer_exchange(samples, first[0])
    if row["kind"] == "micropolar":
        row["micro_inertia_over_length_square"] = p["micro_inertia"] / p["length"] ** 2
    row["series"] = series_entry(samples, sensitivity.primary_trajectory(samples))
    if control_row is not None and label != control_row["name"]:
        row["against_control"] = sensitivity.against(row, control_row)
    return row


def command_table(arguments) -> int:
    names = [name for name in REFERENCE_RUNS] + [name for name in dipole.VISIBLE_RUNS]
    labels = {name: label_of(name) for name in names}
    rows = {}
    control_rows = {}
    for resolution, control in CONTROLS.items():
        if labels.get(control):
            control_rows[resolution] = row_of(control, labels[control], None)
    trajectories = {resolution: tracked(labels[control]) for resolution, control in CONTROLS.items()
                    if labels.get(control)}
    for name in names:
        label = labels[name]
        if label is None:
            print(f"[micropolar_dipole_visible] {name}: not finished, left out")
            continue
        resolution = dipole.parameters(name)["resolution"]
        control = CONTROLS[resolution]
        row = control_rows[resolution] if name == control else row_of(name, label, control_rows[resolution])
        row["fields"] = field_measures(name, label, labels[control], tracked(label), trajectories[resolution])
        if name in PAIRS and labels.get(PAIRS[name]):
            row["against_micropolar"] = pair_measures(
                name, label, labels, {run: tracked(labels[run]) for run in (name, PAIRS[name], control)})
        rows[name] = row
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps({"controls": CONTROLS, "field_times": list(FIELD_TIMES), "area_level": AREA_LEVEL,
                                 "secondary_x": SECONDARY_X, "wall_margin": WALL_MARGIN, "runs": rows}, indent=1),
                     encoding="utf-8", newline="\n")
    print_table(rows)
    print(f"[micropolar_dipole_visible] {TABLE.relative_to(REPOSITORY_ROOT)}")
    return 0


def print_table(rows: dict) -> None:
    print(f"{'run':>18} {'S0/K0':>6} | {'t1':>6} {'Z1':>6} {'dZ1%':>6} {'dt1':>7} | {'t2':>6} {'Z2':>6} {'dt2':>7} | "
          f"{'wall':>6} {'dw%':>6} | {'E(1)':>6} {'K(1)':>6} {'S(1)':>7} | {'X int/wall (3l)':>17} | "
          f"{'X int/wall (0.06)':>17}")
    for name, row in rows.items():
        first, second = row["enstrophy_peaks"]
        entry = row.get("against_control", {})
        change1, change2 = entry.get("enstrophy_peak_1"), entry.get("enstrophy_peak_2")
        account = row.get("account", {}).get("to_first_peak")
        fixed = row.get("exchange_fixed_layer_to_first_peak")
        print(f"{name:>18} {row['initial_spin_over_kinetic'] if 'initial_spin_over_kinetic' in row else 0.0:6.2f} | "
              + (f"{first[0]:6.4f} {first[1]:6.1f} " if first else f"{'none':>13} ")
              + (f"{100 * change1['value_change']:+6.1f} {change1['time_difference']:+7.4f} | " if change1
                 else f"{'':>6} {'':>7} | ")
              + (f"{second[0]:6.4f} {second[1]:6.1f} " if second else f"{'none':>13} ")
              + (f"{change2['time_difference']:+7.4f} | " if change2 else f"{'':>7} | ")
              + f"{row['wall_vorticity_largest']:6.0f} "
              + (f"{100 * entry['wall_vorticity_change']:+6.1f} | " if entry else f"{'':>6} | ")
              + f"{row['energy_end']:6.4f} {row['energy_end'] - row.get('spin_end', 0.0):6.4f} "
                f"{row.get('spin_end', 0.0):7.4f} | "
              + (f"{account['exchange_interior']:+8.4f}/{account['exchange_wall']:+8.4f} | " if account
                 else f"{'':>17} | ")
              + (f"{fixed['exchange_interior_fixed']:+8.4f}/{fixed['exchange_wall_fixed']:+8.4f}" if fixed else ""))
    print(f"\n{'run':>18} {'t':>5} | {'rms dw':>7} | {'x_c':>6} {'y_c':>6} {'dist':>6} | "
          f"{'sec max':>8} {'x':>6} {'y':>6} | {'sec off':>8} {'x':>6} {'y':>6} | {'A+':>7} {'A-':>7}")
    for name, row in rows.items():
        for moment, entry in row["fields"].items():
            primary, secondary = entry["primary"], entry["secondary"]
            largest, off_wall = secondary["largest"], secondary["off_wall"]
            distance = entry["primary_distance_to_control"]
            print(f"{name:>18} {float(moment):5.2f} | {entry['rms_difference_over_control']:7.3f} | "
                  + (f"{primary['x']:6.3f} {primary['y']:6.3f} " if primary else f"{'lost':>13} ")
                  + (f"{distance:6.3f} | " if distance is not None else f"{'':>6} | ")
                  + (f"{largest['vorticity']:8.1f} {largest['x']:6.3f} {largest['y']:6.3f} | " if largest
                     else f"{'none':>22} | ")
                  + (f"{off_wall['vorticity']:8.1f} {off_wall['x']:6.3f} {off_wall['y']:6.3f} | " if off_wall
                     else f"{'none':>22} | ")
                  + f"{entry['area_positive']:7.4f} {entry['area_negative']:7.4f}")


# ------------------------------------------------------------------------------------------------ energy
def run_parameters(label: str) -> dict:
    p = dict(dipole.load_run(label)["summary"]["parameters"])
    p.setdefault("initial_micro_rotation", "zero" if p["kind"] == "newtonian" else "half_vorticity")
    return p


def energy_series(label: str) -> dict:
    """The series of the module docstring (float64 arrays)."""
    samples = dipole.load_run(label)["samples"]
    p = run_parameters(label)
    times = np.asarray(samples["time"], dtype=np.float64)
    arrays = {"time": times}
    for key in ("energy", "kinetic_energy", "spin_energy", "enstrophy", "palinstrophy"):
        arrays[key] = np.asarray(samples[key], dtype=np.float64)
    terms = sensitivity.filled_terms(samples, p)
    for name in SERIES_TERMS:
        # the value of the whole box at t = 0; all of it lies off the walls then (the wall layers get 0)
        start = (arrays["kinetic_energy" if name == "kinetic" else "spin_energy"][0] if name in ("kinetic", "spin")
                 else terms[name][0])
        for region in ("", "_wall", "_interior", "_wall_fixed", "_interior_fixed"):
            key = name + region
            if name not in ("kinetic", "spin") and not region.endswith("_fixed"):
                arrays[key] = terms[key]
                continue
            if key not in samples:
                continue
            values = np.array(samples[key], dtype=np.float64)
            values[0] = 0.0 if region.startswith("_wall") else start
            arrays[key] = values
    for name in ("exchange", "dissipation_rotation", "dissipation_gradient", "dissipation_newtonian"):
        for region in ("", "_wall", "_interior", "_wall_fixed", "_interior_fixed"):
            if name + region in arrays:
                values = arrays[name + region]
                arrays[f"cumulative_{name}{region}"] = np.concatenate(
                    [[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(times))])
    return arrays


def energy_densities(p: dict, vorticity: np.ndarray, departure, spacing: float, velocity=None) -> dict:
    """The densities of the module docstring on the grid (index 0 = x); departure = w - omega / 2 or None (Newtonian);
    velocity = (u, v) or None (from the stream function)."""
    if velocity is None:
        psi = sensitivity.stream_function(vorticity, spacing)
        psi_x, psi_y = np.gradient(psi, spacing)
        velocity = (psi_y, -psi_x)
    coupling = float(p["coupling"])
    result = {"kinetic": 0.5 * (velocity[0] ** 2 + velocity[1] ** 2),
              "dissipation_newtonian": (float(p["viscosity"]) - 0.5 * coupling) * vorticity ** 2}
    if departure is not None:
        spin = departure + 0.5 * vorticity
        gradient_x, gradient_y = np.gradient(spin, spacing)
        result.update(spin=0.5 * float(p["micro_inertia"]) * spin ** 2, exchange=coupling * departure * vorticity,
                      dissipation_rotation=2.0 * coupling * departure ** 2,
                      dissipation_gradient=float(p["viscosity_rotation"]) * (gradient_x ** 2 + gradient_y ** 2))
    return result


def energy_maps(name: str, label: str) -> tuple:
    """(arrays of the maps, the checks) of a run at FIGURE_TIMES."""
    p = run_parameters(label)
    resolution = int(p["resolution"])
    grid = dipole.Grid(resolution)
    cell = grid.spacing ** 2
    factor = int(round(MAP_SPACING / grid.spacing))
    micropolar = p["kind"] == "micropolar"
    samples = dipole.load_run(label)["samples"]
    sample_times = np.asarray(samples["time"], dtype=np.float64)
    stacks = {field: [] for field in MAP_FIELDS}
    checks = []
    for moment in FIGURE_TIMES:
        if moment == 0.0:
            x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
            fields = dipole.analytic_fields(x, y)
            vorticity = fields["vorticity"]
            departure = np.zeros_like(vorticity) if micropolar else None
            velocity = (fields["u"], fields["v"])
        else:
            vorticity = field_at(name, label, moment)
            departure = None
            if micropolar:
                step = int(round(moment / p["timestep"]))
                with np.load(dipole.run_directory(label) / "fields" / f"field_{step:08d}.npz") as stored:
                    departure = stored["spin_departure"].astype(np.float64)
            velocity = None
        densities = energy_densities(p, vorticity, departure, grid.spacing, velocity)
        row = {"time": moment}
        index = int(np.argmin(np.abs(sample_times - moment)))
        for field, values in densities.items():
            integral = cell * float(values.sum())
            row[f"{field}_grid"] = integral
            if moment > 0.0 and abs(sample_times[index] - moment) < 1e-6:
                solver = float(samples[SOLVER_SUM[field]][index])
                row[f"{field}_solver"] = solver
                row[f"{field}_grid_over_solver"] = integral / solver if solver != 0.0 else None
        checks.append(row)
        for field in MAP_FIELDS:
            if field in densities:
                upper = densities[field][:, resolution:]
                count_x, count_y = upper.shape[0] // factor, upper.shape[1] // factor
                stacks[field].append(upper.reshape(count_x, factor, count_y, factor).mean(axis=(1, 3))
                                     .astype(np.float16))
    count_x, count_y = stacks["kinetic"][0].shape
    arrays = {"time": np.asarray(FIGURE_TIMES, dtype=np.float64),
              "x": -dipole.HALF_WIDTH + MAP_SPACING * (np.arange(count_x) + 0.5),
              "y": MAP_SPACING * (np.arange(count_y) + 0.5)}
    for field in MAP_FIELDS:
        if stacks[field]:
            arrays[field] = np.asarray(stacks[field])
    return arrays, checks


def write_parts(stem: str, arrays: dict) -> list:
    """data/<stem>.npz, or data/<stem>_part<k>.npz split by time when one file would pass FILE_LIMIT."""
    timed = [key for key in arrays if key not in ("time", "x", "y")]
    for old in list(ENERGY_DATA.glob(f"{stem}.npz")) + list(ENERGY_DATA.glob(f"{stem}_part*.npz")):
        old.unlink()
    whole = ENERGY_DATA / f"{stem}.npz"
    np.savez_compressed(whole, **arrays)
    if whole.stat().st_size <= FILE_LIMIT:
        return [whole.name]
    whole.unlink()
    size = sum(arrays[key].nbytes for key in timed)
    parts = max(2, int(math.ceil(size / (0.8 * FILE_LIMIT) / 2.0)))
    while True:
        chunks = np.array_split(np.arange(arrays["time"].size), parts)
        written = []
        for number, chunk in enumerate(chunks, start=1):
            path = ENERGY_DATA / f"{stem}_part{number}.npz"
            np.savez_compressed(path, time=arrays["time"][chunk], x=arrays["x"], y=arrays["y"],
                                **{key: arrays[key][chunk] for key in timed})
            written.append(path)
        if all(path.stat().st_size <= FILE_LIMIT for path in written):
            return [path.name for path in written]
        for path in written:
            path.unlink()
        parts += 1


def load_energy_maps(name: str) -> dict:
    """The maps of a run joined along time."""
    paths = sorted(ENERGY_DATA.glob(f"dipole_visible_energy_maps_{name}_part*.npz"),
                   key=lambda path: int(path.stem.rsplit("_part", 1)[1])) or \
        [ENERGY_DATA / f"dipole_visible_energy_maps_{name}.npz"]
    loaded = []
    for path in paths:
        with np.load(path) as archive:
            loaded.append({key: archive[key] for key in archive.files})
    joined = {"x": loaded[0]["x"], "y": loaded[0]["y"]}
    for key in loaded[0]:
        if key not in ("x", "y"):
            joined[key] = np.concatenate([part[key] for part in loaded])
    return joined


def command_energy(arguments) -> int:
    ENERGY_DATA.mkdir(parents=True, exist_ok=True)
    checks_path = ENERGY_DATA / "dipole_visible_energy_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
    for name in arguments.names:
        label = label_of(name)
        if label is None:
            raise SystemExit(f"{name}: not finished")
        series = energy_series(label)
        series_path = ENERGY_DATA / f"dipole_visible_energy_series_{name}.npz"
        np.savez_compressed(series_path, **series)
        if arguments.series_only:
            checks.setdefault(name, {}).update(label=label, series=series_path.name)
            print(f"[micropolar_dipole_visible] {name}: {series_path.name} ({len(series['time'])} samples)")
            continue
        arrays, rows = energy_maps(name, label)
        files = write_parts(f"dipole_visible_energy_maps_{name}", arrays)
        checks[name] = {"label": label, "series": series_path.name, "maps": files, "map_spacing": MAP_SPACING,
                        "times": rows}
        print(f"[micropolar_dipole_visible] {name}: {series_path.name} ({len(series['time'])} samples), maps "
              f"{files} ({', '.join(f'{(ENERGY_DATA / f).stat().st_size / 1e6:.2f}' for f in files)} MB)")
        for row in rows[1:]:
            ratios = ", ".join(f"{field} {row[f'{field}_grid_over_solver']:.3f}" for field in MAP_FIELDS
                               if row.get(f"{field}_grid_over_solver") is not None)
            print(f"    t {row['time']:.2f}: grid / solver {ratios}")
    checks_path.write_text(json.dumps(dict(sorted(checks.items())), indent=1), encoding="utf-8", newline="\n")
    return 0


ENERGY_COLOURS = ("#000000", "#1b3a6b", "#3f8f5f", "#b5482a", "#c79a2a", "#8a6fb3", "#2a9fb5", "#7a7a7a")
ENERGY_STYLES = ("-", "-", "--", "-", "-.", ":", "--", (0, (1, 1)))
MAP_TIMES = (0.35, 0.45, 0.5, 0.65, 0.8, 1.0)
MAP_WINDOW = (0.0, 1.0, 0.0, 0.7)       # x from, to, y from, to (W)


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(FIGURES))
    import style
    style.setup()
    import matplotlib.pyplot as plt
    plt.rcParams["font.serif"] = ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"]
    return style, plt


def command_energy_figure(arguments) -> int:
    """K(t), S(t), the dissipation rate Phi_N + Phi_r + Phi_gamma, X(t) and its integrals over the fixed wall layer
    and its interior, from the series files."""
    style, plt = setup_style()
    figure, axes = plt.subplots(2, 3, figsize=(style.WIDE, 0.62 * style.WIDE))
    for index, name in enumerate(arguments.names):
        path = ENERGY_DATA / f"dipole_visible_energy_series_{name}.npz"
        with np.load(path) as archive:
            data = {key: archive[key] for key in archive.files}
        looks = {"color": ENERGY_COLOURS[index % len(ENERGY_COLOURS)],
                 "linestyle": ENERGY_STYLES[index % len(ENERGY_STYLES)], "linewidth": 1.0, "label": name}
        time = data["time"]
        axes[0, 0].plot(time, data["kinetic"], **looks)
        if np.any(data["spin"] > 0.0):                              # the Newtonian runs have S = 0
            axes[0, 1].plot(time, data["spin"], **looks)
        axes[0, 2].plot(time, data["dissipation_newtonian"] + data["dissipation_rotation"]
                        + data["dissipation_gradient"], **looks)
        axes[1, 0].plot(time, data["exchange"], **looks)
        interior = data.get("cumulative_exchange_interior_fixed", data["cumulative_exchange_interior"])
        wall = data.get("cumulative_exchange_wall_fixed", data["cumulative_exchange_wall"])
        axes[1, 1].plot(time, interior, **looks)
        axes[1, 2].plot(time, wall, **looks)
    labels = ("$K$", "$S$ (Newtonian runs: 0)", r"$\Phi_N+\Phi_r+\Phi_\gamma$", "$X$",
              r"$\int X\,\mathrm{d}t$, interior", r"$\int X\,\mathrm{d}t$, wall layer")
    for axis, label, letter in zip(axes.flat, labels, "abcdef"):
        axis.set_xlabel("$tU/W$")
        axis.set_ylabel(label)
        axis.set_xlim(0.0, 1.0)
        axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
        style.panel_letter(axis, letter)
    axes[0, 1].set_yscale("log")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
                  fontsize=style.FONT_SIZE - 2.0, bbox_to_anchor=(0.5, 1.0), handlelength=2.6)
    figure.text(0.5, 0.005, "X integrals: the fixed wall layer of 0.06 W and its interior (the chapter's runs: the "
                "layer of 3 l = 0.06 W); per unit density and depth, K(0) = 2", ha="center", va="bottom",
                fontsize=style.FONT_SIZE - 2.5)
    figure.subplots_adjust(left=0.08, right=0.97, bottom=0.12, top=0.86, wspace=0.45, hspace=0.45)
    out = FIGURES / f"quicklook_visible_energy_series_n{arguments.resolution}.png"
    figure.savefig(out, dpi=300)
    plt.close(figure)
    print(f"[micropolar_dipole_visible] {out}")
    return 0


def command_energy_maps(arguments) -> int:
    """The densities of a run against the control of its resolution at MAP_TIMES in MAP_WINDOW: kinetic and
    Newtonian dissipation as run - control, the exchange and Phi_r + Phi_gamma of the run (micropolar runs)."""
    from matplotlib.colors import TwoSlopeNorm, Normalize
    style, plt = setup_style()
    for name in arguments.names:
        resolution = dipole.parameters(name)["resolution"]
        control = CONTROLS[resolution]
        mine, theirs = load_energy_maps(name), load_energy_maps(control)
        x, y = mine["x"], mine["y"]
        keep_x = (x >= MAP_WINDOW[0]) & (x <= MAP_WINDOW[1])
        keep_y = (y >= MAP_WINDOW[2]) & (y <= MAP_WINDOW[3])
        picked = [int(np.argmin(np.abs(mine["time"] - moment))) for moment in MAP_TIMES]

        def window(values):
            return values.astype(np.float32)[:, keep_x][:, :, keep_y]

        columns = [("kinetic difference", window(mine["kinetic"][picked]) - window(theirs["kinetic"][picked]),
                    "diverging", r"$\Delta\,\frac{1}{2}|\mathbf{u}|^2$"),
                   ("Phi_N difference", window(mine["dissipation_newtonian"][picked])
                    - window(theirs["dissipation_newtonian"][picked]), "diverging", r"$\Delta\,\Phi_N$ density")]
        if "exchange" in mine:
            columns.append(("exchange", window(mine["exchange"][picked]), "diverging",
                            r"$c\,(w-\omega/2)\,\omega$"))
            columns.append(("Phi_r + Phi_gamma", window(mine["dissipation_rotation"][picked])
                            + window(mine["dissipation_gradient"][picked]), "sequential",
                            r"$\Phi_r+\Phi_\gamma$ density"))
        rows = len(MAP_TIMES)
        width = style.WIDE
        figure, axes = plt.subplots(rows, len(columns), figsize=(width, width * rows * 0.7 / len(columns) * 1.05 + 0.6),
                                    squeeze=False)
        extent = [x[keep_x][0] - MAP_SPACING / 2, x[keep_x][-1] + MAP_SPACING / 2,
                  y[keep_y][0] - MAP_SPACING / 2, y[keep_y][-1] + MAP_SPACING / 2]
        for column, (key, values, kind, label) in enumerate(columns):
            limit = float(np.percentile(np.abs(values), 99.5)) or 1.0
            norm = (TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit) if kind == "diverging"
                    else Normalize(vmin=0.0, vmax=limit))
            for row in range(rows):
                axis = axes[row, column]
                image = axis.imshow(values[row].T, origin="lower", extent=extent, interpolation="nearest",
                                    cmap="RdBu_r" if kind == "diverging" else "viridis", norm=norm, rasterized=True)
                axis.set_aspect("equal")
                axis.set_xticks([0.0, 0.5, 1.0])
                axis.set_xticklabels(["0", "0.5", ""])
                axis.set_yticks([0.0, 0.3, 0.6])
                axis.tick_params(labelbottom=row == rows - 1, labelleft=column == 0, length=2.0,
                                 labelsize=style.FONT_SIZE - 2.5)
                if column == 0:
                    axis.set_ylabel(f"t = {MAP_TIMES[row]:g}", fontsize=style.FONT_SIZE - 2.0)
                if row == 0:
                    axis.set_title(f"{label}\n(colour to $\\pm${limit:.3g})" if kind == "diverging"
                                   else f"{label}\n(colour to {limit:.3g})", fontsize=style.FONT_SIZE - 2.0)
        figure.suptitle(f"{name} against {control}: energy densities, upper half, x/W 0..1, y/W 0..0.7\n"
                        f"per unit density; each column's colour limit = 99.5th percentile of |value| over its rows",
                        fontsize=style.FONT_SIZE - 2.5, y=0.998)
        figure.subplots_adjust(left=0.08, right=0.99, bottom=0.03, top=0.93, wspace=0.08, hspace=0.12)
        out = FIGURES / f"quicklook_visible_energy_maps_{name}.png"
        figure.savefig(out, dpi=250)
        plt.close(figure)
        print(f"[micropolar_dipole_visible] {out}")
    return 0


# ------------------------------------------------------------------------------------------------ quick look
def describe_run(name: str) -> str:
    """The label of the lower half of a quick-look figure."""
    p = dipole.parameters(name)
    if p["kind"] == "newtonian":
        if "reynolds" in p:
            return "Newtonian\n" + rf"($Re={p['reynolds']:g}$)"
        if name.startswith("newt_mk"):
            return "Newtonian, " + rf"$\mu+\kappa$" + "\n" + rf"($\kappa/\mu={p['coupling_ratio']:g}$)"
        return "Newtonian"
    length = p["length"] / dipole.HALF_WIDTH
    factor = p["micro_inertia"] / p["length"] ** 2
    parts = [rf"$\ell=W/{1.0 / length:.0f}$", (r"$j=\ell^2$" if abs(factor - 1.0) < 1e-9
                                                  else rf"$j={factor:g}\,\ell^2$")]
    if abs(p["coupling_ratio"] - dipole.COUPLING_RATIO) > 1e-9:
        parts.append(rf"$\kappa/\mu={p['coupling_ratio']:g}$")
    return "micropolar\n" + ", ".join(parts)


def averaged(field: np.ndarray, resolution: int) -> np.ndarray:
    factor = int(round(FIGURE_SPACING * resolution / dipole.HALF_WIDTH))
    count = field.shape[0] // factor
    return field.reshape(count, factor, count, factor).mean(axis=(1, 3))


def quicklook(name: str, directory: pathlib.Path = FIGURES, upper_run: str | None = None) -> pathlib.Path:
    """The quick look of `name` (lower halves) under the control of its resolution, or under `upper_run`
    (-> quicklook_pair_<name>.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    sys.path.insert(0, str(FIGURES))
    import style
    style.setup()
    plt.rcParams["font.serif"] = ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"]
    label = label_of(name)
    p = dipole.parameters(name)
    resolution = p["resolution"]
    control = upper_run or CONTROLS[resolution]
    control_label = label_of(control)
    count = int(round(2.0 * dipole.HALF_WIDTH / FIGURE_SPACING))
    axis_nodes = -dipole.HALF_WIDTH + FIGURE_SPACING * (np.arange(count) + 0.5)
    keep = (axis_nodes > 0.0) & (axis_nodes <= HALF_HEIGHT)
    y = axis_nodes[keep]
    step = FIGURE_SPACING
    extent = [axis_nodes[0] - step / 2, axis_nodes[-1] + step / 2, -(y[-1] + step / 2), y[-1] + step / 2]
    norm = TwoSlopeNorm(vmin=-COLOUR_LIMIT, vcenter=0.0, vmax=COLOUR_LIMIT)
    columns = 3
    rows = len(FIGURE_TIMES) // columns
    width_mm = 150.0
    left_mm, right_mm, bar_mm = 15.0, 14.0, 3.0
    gap_x_mm, title_mm, gap_y_mm, bottom_mm, top_mm = 5.0, 4.5, 1.0, 10.0, 7.0
    panel_w = (width_mm - left_mm - right_mm - bar_mm - 3.0 - (columns - 1) * gap_x_mm) / columns
    panel_h = panel_w * (2.0 * HALF_HEIGHT) / 2.0
    height_mm = bottom_mm + rows * (panel_h + title_mm) + (rows - 1) * gap_y_mm + top_mm
    figure = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    image = None
    for index, moment in enumerate(FIGURE_TIMES):
        row, column = divmod(index, columns)
        x0 = left_mm + column * (panel_w + gap_x_mm)
        y0 = height_mm - top_mm - (row + 1) * (panel_h + title_mm) - row * gap_y_mm
        axis = figure.add_axes([x0 / width_mm, y0 / height_mm, panel_w / width_mm, panel_h / height_mm])
        upper = averaged(field_at(control, control_label, moment), resolution)[:, keep]
        lower = -averaged(field_at(name, label, moment), resolution)[:, keep][:, ::-1]
        image = axis.imshow(np.concatenate([lower, upper], axis=1).T, origin="lower", extent=extent, cmap="RdBu_r",
                            norm=norm, interpolation="nearest", rasterized=True)
        axis.axhline(0.0, color="0.55", linewidth=0.4)
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_aspect("equal")
        axis.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axis.set_yticks([-0.5, 0.0, 0.5])
        axis.tick_params(labelbottom=row == rows - 1, labelleft=column == 0, length=2.0)
        if row == rows - 1:
            axis.set_xticklabels(["$-1$", "", "$0$", "", "$1$"])
            axis.set_xlabel(r"$x/W$")
        if column == 0:
            axis.set_ylabel(r"$y/W$")
        axis.set_title(rf"({'abcdefghijkl'[index]}) $tU/W={moment:g}$", fontsize=style.FONT_SIZE - 1.0, pad=2.5,
                       loc="left")
        if index == 0:
            axis.text(0.97, 0.94, "Newtonian" if upper_run is None else describe_run(upper_run),
                      transform=axis.transAxes, ha="right", va="top", fontsize=style.FONT_SIZE - 2.0)
            axis.text(0.97, 0.06, describe_run(name), transform=axis.transAxes, ha="right", va="bottom",
                      fontsize=style.FONT_SIZE - 2.0)
    upper_note = "Newtonian, Re = 625" if upper_run is None else describe_run(upper_run).replace("\n", ", ")
    figure.text(left_mm / width_mm, 1.0 - 2.0 / height_mm,
                f"upper halves: {control} ({upper_note}); lower halves: {name}; W/dx = {resolution}",
                ha="left", va="top", fontsize=style.FONT_SIZE - 2.0)
    span = rows * (panel_h + title_mm) + (rows - 1) * gap_y_mm
    bar = figure.add_axes([(width_mm - right_mm - bar_mm) / width_mm, (bottom_mm + 0.125 * span) / height_mm,
                           bar_mm / width_mm, 0.75 * span / height_mm])
    colour_bar = figure.colorbar(image, cax=bar, extend="both")
    colour_bar.set_label(r"$\omega W/U$")
    colour_bar.set_ticks([-150, -100, -50, 0, 50, 100, 150])
    out = pathlib.Path(directory) / (f"quicklook_visible_{name}.png" if upper_run is None
                                     else f"quicklook_pair_{name}.png")
    figure.savefig(out, dpi=300)
    plt.close(figure)
    return out


def command_quicklook(arguments) -> int:
    for name in arguments.names:
        upper_run = PAIRS[name] if arguments.pair else None
        print(f"[micropolar_dipole_visible] {quicklook(name, arguments.directory, upper_run)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("table")
    energy = commands.add_parser("energy")
    energy.add_argument("names", nargs="+")
    energy.add_argument("--series-only", action="store_true", help="the series, not the maps")
    series_figure = commands.add_parser("energy-figure")
    series_figure.add_argument("resolution", type=int)
    series_figure.add_argument("names", nargs="+")
    maps_figure = commands.add_parser("energy-maps")
    maps_figure.add_argument("names", nargs="+")
    look = commands.add_parser("quicklook")
    look.add_argument("names", nargs="+")
    look.add_argument("--directory", type=pathlib.Path, default=FIGURES)
    look.add_argument("--pair", action="store_true",
                      help="upper halves: the micropolar run of PAIRS (-> quicklook_pair_<run>.png)")
    arguments = parser.parse_args()
    return {"table": command_table, "energy": command_energy, "energy-figure": command_energy_figure,
            "energy-maps": command_energy_maps,
            "quicklook": command_quicklook}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
