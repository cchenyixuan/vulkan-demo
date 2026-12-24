"""
quicklook.py - quick-look figures and the data of thesis chapter 7, case B (Taylor-Couette flow with end plates;
experiment/app_cases/taylor_couette_cells.py, claude/app_cases_report.md). The thesis figures are drawn elsewhere
from data/.

    fig_b1_onset          (a) A^2 against Re (A = the largest |u_r| of the azimuthal mean at mid-gap within |z| < 3 d,
                          after its mean over the height is taken off), with the straight line through the runs above
                          the onset and its zero Re_c; (b) the torque on the inner cylinder over the laminar Couette
                          torque T_C = 64 pi mu, whole height and the middle section |z| < 3 d; the dashed lines
                          are the micropolar groups' laminar torques (infinite cylinders, closed form)
    fig_b2_stream_function   the Stokes stream function in the meridional plane at Re = 100 (z horizontal)

    data/taylor_couette.json   the table claude/app_cases/taylor_couette.json (copy)
    data/<run>_block.npz       radial_edges, axial_edges, stream_function, radial_velocity, azimuthal_velocity,
                               axial_velocity (the last block's means)
    data/<run>_series.json     time (d^2 / nu), amplitude, mid_gap_mean, torque_inner, torque_inner_middle, energy

  of the runs in HISTORY_RUNS also the flow on the way (float32, np.savez_compressed):
    data/<run>_history.npz     from series.jsonl, one sample every 0.1 d^2 / nu:
                               time (d^2 / nu), axial_centres (240), mid_gap_radial_velocity [time, 240] = u_r(z) at
                               mid-gap, the same definition (mid_gap: count-weighted mean over the cells within 2 dx of
                               r = 1.5) as the final state's mid_gap_radial_velocity in taylor_couette.json, but of the
                               one sample (azimuthal mean of the instantaneous state), not a time mean
    data/<run>_fields.npz      from fields/, the window means (10 samples over 1 d^2 / nu): time (the end of each
                               window, d^2 / nu), radial_edges (21), axial_edges (241), radial_velocity,
                               azimuthal_velocity, axial_velocity [time, 20, 240], stream_function [time, 21, 240]
                               (on the radial edges), the same quantities as in <run>_block.npz

  the scan of kappa at one rotation rate (Re' = Omega_i R_i d / nu = 65 with nu = (mu + kappa) / rho kept, the share
  s = kappa / (mu + kappa) = 0.25, 0.5, 0.75; experiment/app_cases/taylor_couette_cells.py, the names share_*):
    data/taylor_couette_share.json   the table claude/app_cases/taylor_couette_share.json (copy)
    data/<run>_block.npz, _series.json, _history.npz, _fields.npz of the upper baseline re065_n20 and of every
                               share run (share_low_* the Newtonian fluid of viscosity nu (1 - s / 2), share_a_*
                               xi = 0 on the free wall, share_b_* xi = (nu - c / 2) Theta with no-spin walls), the
                               same arrays as above; time in d^2 / nu_far of the run itself, nu_far = nu (1 - s / 2)
                               (the run's time_unit; the upper baseline: d^2 / nu)

  the inner cylinder turning with the micro-structure (micro_rotation: follow, w_b = Omega_i e_z on it; the outer
  cylinder and the plates w = 0; the names *_follow, 14 runs: d / l = 4 at Re 76, 84, 88, 93, 97, 105, 118 and d / l = 2
  at Re 85, 95, 100, 104, 109, 119, 133; 2026-12-24, claude/app_cases_report.md section 9):
    data/<run>_block.npz, _series.json   as of every other run
    data/<run>_block_spin.npz  of the runs in SPIN_RUNS: the last block's means again, with the micro-rotation:
                               radial_edges (21), axial_edges (241), stream_function [21, 240] (on the radial edges),
                               radial_velocity, azimuthal_velocity, axial_velocity, radial_spin, azimuthal_spin,
                               axial_spin [20, 240]; velocities in Omega_i R_i, spins in Omega_i, lengths in d; the
                               first six arrays are those of <run>_block.npz
  The figures above were drawn before these runs (they hold the follow runs at Re 85 and 109 only).

  the decay of the cells after the inner cylinder stops (2026-12-20; experiment/app_cases/taylor_couette_cells.py
  decay and decay-table, claude/app_cases_report.md section 8; written by decay-table, not by this script): from the
  converged states of re075_n20, re101_n20_m4, re112_n20_m2 every wall is at rest from t = 0. A run's name is
  <source>_<method>[_f<1000 f>][_j<j / l^2>]: method b1 / b2 = u_theta taken off every fluid particle (u_r, u_z kept),
  only w_theta kept, b1 the densities kept, b2 every density set to the mean; a = nothing changed; f = the Newtonian
  viscosity (fluid and wall) times f; j = the micro-inertia in units of l^2 (else l^2 as the source). Time in
  d^2 / nu of the source (nu = (mu + kappa / 2) / rho; f does not change it). Everything per unit density, velocities
  in Omega_i R_i of the source, lengths in d; "middle" = |z| < 3 d.
    data/decay/<run>_series.npz   one entry per sample (every 0.002 d^2 / nu: 50, 67, 75 steps for Re 75, 101, 112):
        time, step, alive; amplitude = A = max |u_r(z) - its middle mean| over the middle at mid-gap (u_r(z) as in
        taylor_couette.json: count-weighted mean of the cells within 2 dx of r = 1.5, one sample); amplitude_fit =
        sqrt(a^2 + b^2) and fit_cosine = a, fit_sine = b of a cos kz + b sin kz fitted to the same curve over the
        middle, k = wavenumber (fitted at t = 0, kept); mid_gap_mean_middle (the middle mean of u_r(z)), mid_gap_mean
        (the mean over the height); energy_meridional = sum 1/2 (u_r^2 + u_z^2) V_p, energy_azimuthal = sum 1/2 u_theta^2
        V_p over the particles of the middle (V_p = the fluid volume / the particle count), the same of the cells'
        means (energy_meridional_mean_field, energy_azimuthal_mean_field), micropolar energy_spin = sum 1/2 j |w|^2 V_p
        and energy_spin_azimuthal (w_theta only), j of the run; torque_inner, torque_outer, torque_plates,
        torque_inner_middle, torque_outer_middle (the torque about z on the fluid from each wall, from the cells'
        means of the one sample, every wall at rest); density_error_maximum, density_error_mean, speed_maximum,
        elapsed_seconds; axial_centres (240) and mid_gap_radial_velocity [sample, 240] = u_r(z) at mid-gap
    data/decay/<run>_fields.npz   the cells' means of single samples at t = 0, 0.01, 0.02, 0.05, 0.1, 0.2 (and 0.4,
        0.6, 1.0 when the run is long enough): time, step, radial_edges (21), axial_edges (241), radial_velocity,
        azimuthal_velocity, axial_velocity, count [time, 20, 240], stream_function [time, 21, 240] (on the radial
        edges), micropolar azimuthal_spin [time, 20, 240]
    claude/app_cases/taylor_decay.json   the table (decay-table): per run the setting, A(0), the times of 1 / e, e^-3,
        1 %, the slopes of ln A against t between them and their ratio to the Newtonian control of the same method
        (re075_n20_<method>), for A and for A_fit

Run from the repository root:  python claude/thesis_data/ch7_taylor_couette/quicklook.py
                               python claude/thesis_data/ch7_taylor_couette/quicklook.py share   (only the scan's data)
                               python claude/thesis_data/ch7_taylor_couette/quicklook.py follow  (only the table and
                                   the data of the follow runs that are not there yet)
"""
import importlib.util
import json
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
specification = importlib.util.spec_from_file_location("style", HERE.parent / "ch6_micropolar" / "style.py")
style = importlib.util.module_from_spec(specification)
specification.loader.exec_module(style)

from experiment.app_cases import common, taylor_couette_cells as tool                        # noqa: E402

DATA = HERE / "data"
TABLE = common.TABLES / "taylor_couette.json"
STREAM_RUN = "re100_n20"
# the runs whose history (u_r(z) at mid-gap at every sample) and window means (every 1 d^2 / nu) are exported too
HISTORY_RUNS = ("re072_n20", "re073_n20", "re075_n20", "re100_n20", "re107_n20_m2", "re112_n20_m2")
FIELD_KEYS = ("radial_velocity", "azimuthal_velocity", "axial_velocity", "stream_function")


def export_history(name: str, directory: pathlib.Path) -> None:
    """<name>_history.npz from series.jsonl and <name>_fields.npz from fields/ (see the module's docstring)."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    time_unit = summary["time_unit"]
    rows = common.read_series(directory)
    sample_times = np.array([row["time_units"] for row in rows])
    assert np.all(np.diff(sample_times) > 0.0), f"{name}: series.jsonl not in time order"
    windows = []
    for path in sorted((directory / "fields").glob("w*.npz")):
        with np.load(path) as archive:
            windows.append({key: archive[key] for key in ("time", "radial_edges", "axial_edges") + FIELD_KEYS})
    radial_edges, axial_edges = windows[0]["radial_edges"], windows[0]["axial_edges"]
    for window in windows:
        assert np.array_equal(window["radial_edges"], radial_edges), f"{name}: radial edges differ between windows"
        assert np.array_equal(window["axial_edges"], axial_edges), f"{name}: axial edges differ between windows"
    axial_centres = 0.5 * (axial_edges[1:] + axial_edges[:-1])
    profiles = np.array([row["mid_gap_radial_velocity"] for row in rows])
    assert profiles.shape == (len(rows), axial_centres.size), f"{name}: profile length {profiles.shape}"
    window_times = np.array([float(window["time"]) / time_unit for window in windows])
    assert np.all(np.diff(window_times) > 0.0), f"{name}: fields/ not in time order"
    np.savez_compressed(DATA / f"{name}_history.npz", time=sample_times.astype(np.float32),
                        axial_centres=axial_centres.astype(np.float32),
                        mid_gap_radial_velocity=profiles.astype(np.float32))
    np.savez_compressed(DATA / f"{name}_fields.npz", time=window_times.astype(np.float32),
                        radial_edges=radial_edges.astype(np.float32), axial_edges=axial_edges.astype(np.float32),
                        **{key: np.stack([window[key] for window in windows]).astype(np.float32)
                           for key in FIELD_KEYS})


SHARE_TABLE = common.TABLES / "taylor_couette_share.json"
BLOCK_KEYS = ("radial_edges", "axial_edges", "stream_function", "radial_velocity", "azimuthal_velocity",
              "axial_velocity")
SERIES_KEYS = ("time_units", "amplitude", "mid_gap_mean", "torque_inner", "torque_inner_middle", "energy",
               "density_error_mean")


def export_share(refresh: bool = False) -> list:
    """The scan of kappa at one rotation rate (taylor_couette_cells.py share-table; the thesis' chapter 6): the
    table's copy data/taylor_couette_share.json and, of every run of it (the upper baseline re065_n20 and the share
    runs), <run>_block.npz, <run>_series.json, <run>_history.npz and <run>_fields.npz as export and export_history
    write them. A file that is already there is kept (refresh: written again)."""
    DATA.mkdir(parents=True, exist_ok=True)
    tool.command_share_table(None)
    shutil.copyfile(SHARE_TABLE, DATA / "taylor_couette_share.json")
    written = []
    for name in json.loads(SHARE_TABLE.read_text(encoding="utf-8"))["runs"]:
        directory = common.LOGS / tool.TOOL / name
        if refresh or not (DATA / f"{name}_block.npz").exists():
            block = common.last_block(directory)
            np.savez_compressed(DATA / f"{name}_block.npz", **{key: block[key].astype(np.float32) for key in BLOCK_KEYS})
            written.append(f"{name}_block.npz")
        if refresh or not (DATA / f"{name}_series.json").exists():
            rows = common.read_series(directory)
            (DATA / f"{name}_series.json").write_text(
                json.dumps({key: [row[key] for row in rows] for key in SERIES_KEYS}), encoding="utf-8", newline="\n")
            written.append(f"{name}_series.json")
        if refresh or not (DATA / f"{name}_history.npz").exists() or not (DATA / f"{name}_fields.npz").exists():
            export_history(name, directory)
            written += [f"{name}_history.npz", f"{name}_fields.npz"]
    return written


# the runs whose last block is also written with the three components of the micro-rotation
SPIN_RUNS = ("re097_n20_m4_follow", "re109_n20_m2_follow")
SPIN_KEYS = ("radial_spin", "azimuthal_spin", "axial_spin")


def export_follow() -> list:
    """The runs whose inner cylinder turns with the micro-structure (*_follow): the table and its copy
    data/taylor_couette.json, <run>_block.npz and <run>_series.json as export writes them, and <run>_block_spin.npz of
    SPIN_RUNS. A data file that is already there is kept."""
    tool.command_table(None)
    shutil.copyfile(TABLE, DATA / "taylor_couette.json")
    written = []
    for name in json.loads(TABLE.read_text(encoding="utf-8"))["runs"]:
        if not name.endswith("_follow"):
            continue
        directory = common.LOGS / tool.TOOL / name
        files = {f"{name}_block.npz": BLOCK_KEYS}
        if name in SPIN_RUNS:
            files[f"{name}_block_spin.npz"] = BLOCK_KEYS + SPIN_KEYS
        for file_name, keys in files.items():
            if not (DATA / file_name).exists():
                block = common.last_block(directory)
                np.savez_compressed(DATA / file_name, **{key: block[key].astype(np.float32) for key in keys})
                written.append(file_name)
        if not (DATA / f"{name}_series.json").exists():
            rows = common.read_series(directory)
            (DATA / f"{name}_series.json").write_text(
                json.dumps({key: [row[key] for row in rows] for key in SERIES_KEYS}), encoding="utf-8", newline="\n")
            written.append(f"{name}_series.json")
    return written


def save(figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        figure.savefig(HERE / f"{stem}.{suffix}", dpi=style.RASTER_DPI)
    plt.close(figure)
    print(f"[ch7_taylor_couette] {stem}.pdf, .png")


def export() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if (common.LOGS / tool.TOOL).exists():
        tool.command_table(None)
        shutil.copyfile(TABLE, DATA / "taylor_couette.json")
        table = json.loads(TABLE.read_text(encoding="utf-8"))
        for name in table["runs"]:
            directory = common.LOGS / tool.TOOL / name
            block = common.last_block(directory)
            np.savez_compressed(DATA / f"{name}_block.npz",
                                **{key: block[key].astype(np.float32) for key in
                                   ("radial_edges", "axial_edges", "stream_function", "radial_velocity",
                                    "azimuthal_velocity", "axial_velocity")})
            rows = common.read_series(directory)
            keys = ("time_units", "amplitude", "mid_gap_mean", "torque_inner", "torque_inner_middle", "energy",
                    "density_error_mean")
            (DATA / f"{name}_series.json").write_text(
                json.dumps({key: [row[key] for row in rows] for key in keys}), encoding="utf-8", newline="\n")
            if name in HISTORY_RUNS:
                export_history(name, directory)
    return json.loads((DATA / "taylor_couette.json").read_text(encoding="utf-8"))


def group_of(row: dict) -> str:
    p = row["parameters"]
    return (f"n{p['resolution']}" + ("" if p["gap_over_length"] is None else f"_m{p['gap_over_length']}")
            + ("_follow" if p["inner_rotation"] == "follow" else ""))


LABELS = {"n20": r"Newtonian, $d/\Delta x = 20$", "n40": r"Newtonian, $d/\Delta x = 40$",
          "n20_m2": r"micropolar, $d/\ell = 2$", "n20_m4": r"micropolar, $d/\ell = 4$",
          "n20_m2_follow": r"micropolar, $d/\ell = 2$, follow",
          "n20_m4_follow": r"micropolar, $d/\ell = 4$, follow"}


def main() -> None:
    style.setup()
    table = export()
    runs = table["runs"]
    groups = {}
    for row in runs.values():
        groups.setdefault(group_of(row), []).append(row)
    figure, (onset_axis, torque_axis) = plt.subplots(1, 2, figsize=(style.WIDE, 0.42 * style.WIDE))
    for index, (key, rows) in enumerate(sorted(groups.items())):
        rows = sorted(rows, key=lambda row: row["parameters"]["reynolds"])
        reynolds = np.array([row["parameters"]["reynolds"] for row in rows], dtype=float)
        colour, marker = style.SERIES[index % len(style.SERIES)]
        filled = [row["end_reason"] == "converged" for row in rows]
        for axis, values, fill in ((onset_axis, [row["amplitude"] ** 2 for row in rows], "full"),
                                   (torque_axis, [row["torque_inner_over_couette"] for row in rows], "full"),
                                   (torque_axis, [row["torque_middle_over_couette"] for row in rows], "none")):
            axis.plot(reynolds, values, linestyle="none", marker=marker, markersize=style.MARKER_SIZE, color=colour,
                      fillstyle=fill, label=LABELS.get(key, key) if (axis is onset_axis) else None)
        # the laminar torque of the group between infinite cylinders (1 for the Newtonian fluid, drawn once below)
        laminar = rows[0].get("laminar_torque_over_couette", 1.0)
        if laminar != 1.0:
            torque_axis.plot(reynolds[[0, -1]] + np.array([-2.0, 2.0]), [laminar, laminar], color=colour,
                             linewidth=0.6, linestyle=(0, (2, 2)))
        onset = table["onsets"].get(key, {})
        if onset.get("critical_reynolds"):
            line = np.array([onset["critical_reynolds"], max(onset["fitted_reynolds"])])
            onset_axis.plot(line, onset["slope"] * (line - onset["critical_reynolds"]), color=colour, linewidth=0.8)
    onset_axis.axvline(table["critical_reynolds_linear_theory"], color=style.INK, linewidth=0.7,
                       linestyle=(0, (4, 2)))
    onset_axis.set_xlabel("Re")
    onset_axis.set_ylabel(style.math(r"A^2\,/\,(\Omega_i R_i)^2"))
    onset_axis.legend(frameon=False, fontsize=style.FONT_SIZE - 2.0)
    torque_axis.axhline(1.0, color=style.GRID, linewidth=0.6, zorder=0)
    torque_axis.set_xlabel("Re")
    torque_axis.set_ylabel(style.math(r"T\,/\,T_C") + " (filled: whole height; open: middle)")
    for axis, letter in ((onset_axis, "a"), (torque_axis, "b")):
        style.panel_letter(axis, letter)
    figure.tight_layout()
    save(figure, "fig_b1_onset")

    if (DATA / f"{STREAM_RUN}_block.npz").exists():
        with np.load(DATA / f"{STREAM_RUN}_block.npz") as archive:
            block = {key: archive[key] for key in archive.files}
        stream = block["stream_function"].astype(np.float64)
        centres = 0.5 * (block["axial_edges"][1:] + block["axial_edges"][:-1])
        largest = np.abs(stream).max()
        levels = largest * np.array([-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9])
        figure, axis = plt.subplots(figsize=(style.WIDE, 0.2 * style.WIDE))
        axis.contour(centres, block["radial_edges"], stream, levels=levels, colors=style.INK, linewidths=0.6,
                     linestyles=["dashed" if level < 0.0 else "solid" for level in levels])
        axis.set_aspect("equal")
        axis.set_xlabel(style.math(r"z\,/\,d"))
        axis.set_ylabel(style.math(r"r\,/\,d"))
        axis.set_yticks((1.0, 1.5, 2.0))
        figure.tight_layout()
        save(figure, "fig_b2_stream_function")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "share":
        # only the data of the scan of kappa (no figure, no other file written again)
        names = export_share(refresh="--refresh" in sys.argv[2:])
        print(f"[ch7_taylor_couette] share: {len(names)} files written" + (": " + ", ".join(names) if names else ""))
    elif len(sys.argv) > 1 and sys.argv[1] == "follow":
        # only the table and the data of the follow runs (no figure, no other file written again)
        names = export_follow()
        print(f"[ch7_taylor_couette] follow: {len(names)} files written" + (": " + ", ".join(names) if names else ""))
    else:
        main()
