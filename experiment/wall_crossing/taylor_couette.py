"""
taylor_couette.py - 2-D Taylor-Couette flow with the general geometry (claude/general_geometry_report.md 4.5): the
cases cases/general_geometry/taylor_couette_2d_r{2,5,10,20} (R1 = 0.5, R2 = 1, the inner cylinder at Omega1 R1 = 1,
the outer at rest, Re = 20, R1 / h = 2 .. 20), against the analytic solution
    v_theta(r) = A r + B / r,  A = -Omega1 R1^2 / (R2^2 - R1^2),  B = Omega1 R1^2 R2^2 / (R2^2 - R1^2),
    p(r) = rho (A^2 r^2 / 2 + 2 A B ln r - B^2 / (2 r^2)) + const   (dp/dr = rho v_theta^2 / r).

    .venv/Scripts/python.exe -m experiment.wall_crossing.taylor_couette run --ratio 20 --device 1 --uuid ... \
        [--time 40] [--average 5] [--device-map 0,1 --uuid ... --uuid ...]
    .venv/Scripts/python.exe -m experiment.wall_crossing.taylor_couette table

run: the production chain (chain_runner.run_chain; K = the device count), from rest; every sample (0.1 time units) the
fluid is read back: kinetic energy, the largest speed, the counters; from t >= time - average on, v_theta and p in
radial bins of width dx (R1 .. R2) are summed, with the analytic v_theta and p at every particle's own radius and the
moments <r>, <1/r>. The result (logs/general_geometry/taylor_couette/<name>/): the binned time averages; the relative
L2 of v_theta and of the pressure profile (minus its value at r = 0.75) against the analytic solution averaged over the
bin's particles (*_particles, the primary measures) and against its value at the bin centre (the first version: a bin
is dx wide and its mean radius is off the centre by up to dx / 2, which adds |dv/dr| x that offset); the torque on the
inner cylinder implied by the profile (least squares <v> = a <r> + b <1/r>, and v = a r + b / r at the centres:
T = 4 pi mu b per unit length; NOT a sum of wall forces); the kinetic energy history.
table: claude/general_geometry/tables/taylor_couette.md, the order of convergence over R1 / h = 5, 10, 20, and the
figures (the v_theta and pressure errors against r, L2 against R1 / h) with their CSV data in claude/general_geometry/.
The c0 = 40 run (the Mach test): run --ratio 20 --case cases/general_geometry/taylor_couette_2d_r20_c40/case.yaml
--name r20_c40.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import math
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun                                      # noqa: E402

# TAYLOR_COUETTE_OUT_ROOT (relative to the repository): another result directory (round 2 writes its own, so that
# round 1's results are not overwritten by a run of the same name)
OUT_ROOT = REPOSITORY_ROOT / os.environ.get("TAYLOR_COUETTE_OUT_ROOT", "logs/general_geometry/taylor_couette")
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "")   # round2: round 2
TABLES = FIGURES / "tables"
INNER, OUTER, INNER_SPEED = 0.5, 1.0, 1.0
REFERENCE_RADIUS = 0.75
RATIOS = (2, 5, 10, 20, 40)        # 40: phase 2 round 5 (claude/thesis_check_report.md 3.6, 3.7)


def analytic(radius: np.ndarray, rest_density: float) -> tuple:
    omega = INNER_SPEED / INNER
    a = -omega * INNER ** 2 / (OUTER ** 2 - INNER ** 2)
    b = omega * INNER ** 2 * OUTER ** 2 / (OUTER ** 2 - INNER ** 2)
    velocity = a * radius + b / radius

    def pressure(r):
        return rest_density * (0.5 * a * a * r * r + 2.0 * a * b * np.log(r) - 0.5 * b * b / (r * r))
    return velocity, pressure(radius) - pressure(np.asarray(REFERENCE_RADIUS)), a, b


def run(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.hydrostatic import read_fluid_state_of_chain

    case_path = (REPOSITORY_ROOT / arguments.case).resolve() if arguments.case else (
        REPOSITORY_ROOT / "cases" / "general_geometry" / f"taylor_couette_2d_r{arguments.ratio}" / "case.yaml")
    devices = [int(item) for item in (arguments.device_map or str(arguments.device)).split(",")]
    name = arguments.name or f"r{arguments.ratio}" + (f"_k{len(devices)}" if len(devices) > 1 else "")
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_path)
    if case.numerics.volume_constraint.enabled:
        import os
        (out / "volume_constraint.jsonl").unlink(missing_ok=True)
        os.environ["SPH_VOLUME_CONSTRAINT_LOG"] = str(out / "volume_constraint.jsonl")
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(math.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    spacing = 2.0 * float(case.materials[0].radius)
    rest_density = float(next(m for m in case.materials if m.kind == 0).rest_density)
    viscosity = float(next(m for m in case.materials if m.kind == 0).viscosity)
    edges = np.arange(INNER, OUTER + 0.5 * spacing, spacing)
    edges[-1] = OUTER
    bins = edges.size - 1
    # per bin, besides the SPH values: the analytic solution at each particle's own radius and the radius moments of the
    # fit (a bin is dx wide, and its particles do not sit evenly about the centre: the rings next to the walls and the
    # lattice imprint move the mean radius by up to dx / 2, which against the analytic value at the bin centre is an
    # error of |dv/dr| dx / 2 ~ 1e-2 at R1 / h = 20, larger than the solver's)
    sums = {key: np.zeros(bins) for key in ("velocity", "pressure", "count", "radial", "exact_velocity",
                                            "exact_pressure", "radius", "inverse_radius")}
    expected = int(case.initial.positions.shape[0])
    history = []
    averaged = {"samples": 0, "first": None}
    # phase 2 round 7 (claude/thesis_check_report.md 3.11): with --windows L the same bin sums over every window
    # ((k - 1) L, k L] of the whole run, written to windows.npz at the end of each window (a long run that dies keeps
    # its finished windows)
    window_keys = ("velocity", "pressure", "count", "exact_velocity", "exact_pressure", "radius", "inverse_radius")
    windows = []
    latest = {}

    def write_windows(finished: int) -> None:
        if finished <= 0:
            return
        np.savez(out / "windows.npz", length=arguments.windows, edges=edges,
                 samples=np.array([window["samples"] for window in windows[:finished]]),
                 **{key: np.stack([window[key] for window in windows[:finished]]) for key in window_keys})
    start_average = arguments.time - arguments.average

    with LoggedRun(kind="taylor_couette", case=str(case_path).replace("\\", "/")) as log:
        log.extra["name"] = name

        def on_sample(step: int, simulators: list, slab_cases: list) -> None:
            state = read_fluid_state_of_chain(simulators, slab_cases)
            positions, velocities = state["positions"], state["velocities"]
            radius = np.sqrt(positions[:, 0] ** 2 + positions[:, 1] ** 2)
            azimuthal = (-positions[:, 1] * velocities[:, 0] + positions[:, 0] * velocities[:, 1]) / radius
            radial = (positions[:, 0] * velocities[:, 0] + positions[:, 1] * velocities[:, 1]) / radius
            speed = np.sqrt((velocities ** 2).sum(axis=1))
            statuses = [simulator.readback_global_status() for simulator in simulators]
            # round 6 (claude/general_geometry_report.md 第六轮): the fluid particles on the solid side of a cylinder,
            # and with V7_WALL_CROSSING_PAIR_COUNTERS=1 the pair counters since the last sample (each pair counts
            # twice per step since 7f00442: the fused pass and the force)
            counters = ([getattr(simulator, "readback_wall_crossing_pair_counters", lambda: {})()
                         for simulator in simulators] if os.environ.get("V7_WALL_CROSSING_PAIR_COUNTERS") == "1"
                        else [])
            row = {"step": step, "time": step * timestep,
                   "inside_solid": int(((radius < INNER) | (radius > OUTER)).sum()),
                   "solid_side_pairs": int(sum(entry.get("solid_side_pairs", 0) for entry in counters)),
                   "floor_pairs": int(sum(entry.get("floor_pairs", 0) for entry in counters)),
                   "counted_pairs": int(sum(entry.get("pairs", 0) for entry in counters)),
                   "kinetic_energy": float(0.5 * (state["masses"] * speed ** 2).sum()),
                   "speed_maximum": float(speed.max()), "alive": int(state["alive"]),
                   "radius_minimum": float(radius.min()), "radius_maximum": float(radius.max()),
                   "density_minimum": float(state["densities"].min()), "density_maximum": float(state["densities"].max()),
                   "gradient_fallbacks": int(sum(s.get("wall_crossing_gradient_fallback_count", 0) for s in statuses)),
                   "overflow": int(sum(v for s in statuses for k, v in s.items() if k.startswith("overflow_"))),
                   "far_migration": int(sum(s.get("far_migration_count", 0) for s in statuses))}
            # phase 2 round 5 (claude/thesis_check_report.md 3.1): the v_theta error of this sample alone (the binned
            # mean against the analytic value at the particles' own radii, as velocity_l2_relative_particles of the
            # averaged profile, but over one sample: it carries the sample's noise too)
            index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
            sample_count = np.maximum(np.bincount(index, minlength=bins), 1)
            sample_velocity = np.bincount(index, weights=azimuthal, minlength=bins) / sample_count
            sample_exact = np.bincount(index, weights=analytic(radius, rest_density)[0], minlength=bins) / sample_count
            row["velocity_l2_particles_sample"] = float(np.sqrt(np.mean((sample_velocity - sample_exact) ** 2))
                                                        / np.sqrt(np.mean(sample_exact ** 2)))
            if arguments.windows > 0.0:
                number = int(max(step * timestep - 1e-9, 0.0) // arguments.windows)
                while len(windows) <= number:
                    write_windows(len(windows))
                    windows.append({**{key: np.zeros(bins) for key in window_keys}, "samples": 0})
                window = windows[number]
                exact_now = analytic(radius, rest_density)
                for key, weights in (("velocity", azimuthal), ("pressure", state["pressures"]), ("count", None),
                                     ("exact_velocity", exact_now[0]), ("exact_pressure", exact_now[1]),
                                     ("radius", radius), ("inverse_radius", 1.0 / radius)):
                    window[key] += np.bincount(index, weights=weights, minlength=bins)
                window["samples"] += 1
            history.append(row)
            latest["state"] = state
            if state["alive"] != expected or not np.isfinite(speed).all():
                raise RuntimeError(f"step {step}: alive {state['alive']} of {expected}, finite "
                                   f"{bool(np.isfinite(speed).all())}")
            if step * timestep >= start_average - 1e-9:
                index = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, bins - 1)
                sums["velocity"] += np.bincount(index, weights=azimuthal, minlength=bins)
                sums["pressure"] += np.bincount(index, weights=state["pressures"], minlength=bins)
                sums["radial"] += np.bincount(index, weights=radial, minlength=bins)
                sums["count"] += np.bincount(index, minlength=bins)
                exact_at_particles = analytic(radius, rest_density)
                sums["exact_velocity"] += np.bincount(index, weights=exact_at_particles[0], minlength=bins)
                sums["exact_pressure"] += np.bincount(index, weights=exact_at_particles[1], minlength=bins)
                sums["radius"] += np.bincount(index, weights=radius, minlength=bins)
                sums["inverse_radius"] += np.bincount(index, weights=1.0 / radius, minlength=bins)
                averaged["samples"] += 1
                averaged["first"] = averaged["first"] if averaged["first"] is not None else step * timestep

        started = time.perf_counter()
        outcome = run_chain(case, devices, total_steps, sample_steps, on_sample,
                            expected_uuids=arguments.uuid or None, application_name="taylor_couette")
        elapsed = time.perf_counter() - started
        log.record["gpu_uuids"] = outcome["device_uuids"]
    write_windows(len(windows))

    count = np.maximum(sums["count"], 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    velocity = sums["velocity"] / count
    pressure = sums["pressure"] / count
    exact_velocity, exact_pressure, a, b = analytic(centres, rest_density)
    pressure_shifted = pressure - np.interp(REFERENCE_RADIUS, centres, pressure)
    velocity_l2 = float(np.sqrt(np.mean((velocity - exact_velocity) ** 2)) / np.sqrt(np.mean(exact_velocity ** 2)))
    pressure_l2 = float(np.sqrt(np.mean((pressure_shifted - exact_pressure) ** 2)) / np.sqrt(np.mean(exact_pressure ** 2)))
    design = np.column_stack([centres, 1.0 / centres])
    fit, *_ = np.linalg.lstsq(design, velocity, rcond=None)
    dynamic_viscosity = rest_density * viscosity
    torque_fit = 4.0 * math.pi * dynamic_viscosity * float(fit[1])
    torque_exact = 4.0 * math.pi * dynamic_viscosity * b
    # the same three measures against the analytic solution averaged over the bin's particles (primary since round 11's
    # rerun): <v> - <v_exact(r_p)>, the pressure error less its value at r = 0.75, and the fit <v> = a <r> + b <1/r>
    # (exact for the bin averages of a r + b / r)
    exact_velocity_particles = sums["exact_velocity"] / count
    exact_pressure_particles = sums["exact_pressure"] / count
    mean_radius = sums["radius"] / count
    velocity_l2_particles = float(np.sqrt(np.mean((velocity - exact_velocity_particles) ** 2))
                                  / np.sqrt(np.mean(exact_velocity_particles ** 2)))
    pressure_error = pressure - exact_pressure_particles
    pressure_error = pressure_error - np.interp(REFERENCE_RADIUS, centres, pressure_error)
    pressure_l2_particles = float(np.sqrt(np.mean(pressure_error ** 2)) / np.sqrt(np.mean(exact_pressure ** 2)))
    fit_particles, *_ = np.linalg.lstsq(np.column_stack([mean_radius, sums["inverse_radius"] / count]), velocity,
                                        rcond=None)
    torque_fit_particles = 4.0 * math.pi * dynamic_viscosity * float(fit_particles[1])
    summary = {"name": name, "ratio": arguments.ratio, "devices": devices, "device_uuids": outcome["device_uuids"],
               "spacing": spacing, "support": float(case.physics.smoothing_length), "timestep": timestep,
               "fluid_particles": expected, "walls": int(case.wall_source.count), "steps": total_steps,
               "time": total_steps * timestep, "average_window": [averaged["first"], total_steps * timestep],
               "samples_averaged": averaged["samples"], "velocity_l2_relative": velocity_l2,
               "pressure_l2_relative": pressure_l2, "fit": {"a": float(fit[0]), "b": float(fit[1]), "a_exact": a,
                                                            "b_exact": b},
               "torque_from_profile_fit": torque_fit, "torque_exact": torque_exact,
               "torque_relative_error": torque_fit / torque_exact - 1.0,
               "velocity_l2_relative_particles": velocity_l2_particles,
               "pressure_l2_relative_particles": pressure_l2_particles,
               "fit_particles": {"a": float(fit_particles[0]), "b": float(fit_particles[1])},
               "torque_relative_error_particles": torque_fit_particles / torque_exact - 1.0,
               "bin_mean_radius_offset_maximum_over_spacing": float(np.abs(mean_radius - centres).max() / spacing),
               "elapsed_seconds": elapsed, "steps_per_second": outcome.get("steps_per_second"),
               "wall_seconds_per_unit_time": elapsed / (total_steps * timestep),
               "final": history[-1],
               "gradient_fallbacks": history[-1]["gradient_fallbacks"],
               "overflow_max": max(row["overflow"] for row in history),
               "far_migration_max": max(row["far_migration"] for row in history),
               "alive_constant": all(row["alive"] == expected for row in history)}
    if arguments.save_final and "state" in latest:
        # hs2 (claude/hs2_report.md): the last sample's fluid state for the arrangement measures (float64 of the float32
        # values; the density with the storage offset added in float64)
        final_state = latest["state"]
        np.savez(out / "final.npz", positions=final_state["positions"], velocities=final_state["velocities"],
                 densities=final_state["densities"], pressures=final_state["pressures"], masses=final_state["masses"],
                 time=total_steps * timestep)
    np.savez(out / "profile.npz", centres=centres, velocity=velocity, pressure=pressure, pressure_shifted=pressure_shifted,
             radial=sums["radial"] / count, count=sums["count"], exact_velocity=exact_velocity,
             exact_pressure=exact_pressure, exact_velocity_particles=exact_velocity_particles,
             exact_pressure_particles=exact_pressure_particles, mean_radius=mean_radius)
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[taylor_couette] {name}: {total_steps:,} steps to t = {summary['time']:.2f} in {elapsed:.0f} s; v_theta L2 "
          f"{velocity_l2:.3e}, pressure L2 {pressure_l2:.3e}, torque (profile fit) {100 * summary['torque_relative_error']:+.2f} %; "
          f"against the particles' own radii: v_theta L2 {velocity_l2_particles:.3e}, pressure L2 "
          f"{pressure_l2_particles:.3e}, torque {100 * summary['torque_relative_error_particles']:+.2f} %; "
          f"fallbacks {summary['gradient_fallbacks']}, alive constant {summary['alive_constant']}", flush=True)
    return 0


def table(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {}
    for ratio in RATIOS:
        path = OUT_ROOT / f"r{ratio}" / "summary.json"
        if path.exists():
            rows[ratio] = (json.loads(path.read_text(encoding="utf-8")), dict(np.load(OUT_ROOT / f"r{ratio}" / "profile.npz")))
    variant_path = OUT_ROOT / "r20_c40" / "summary.json"
    variant = json.loads(variant_path.read_text(encoding="utf-8")) if variant_path.exists() else None
    lines = ["对每个粒子自己半径上的解析解（主要指标）；括号里是对箱中心解析值的旧比较（箱宽 dx，箱内粒子的平均半径偏离中心"
             "最多到表中那一列，旧比较因此多出 |dv/dr| 乘这个偏离的误差）。", "",
             "| R1 / h | dx | 流体粒子 | 壁面粒子 | v_θ 相对 L2 | 压力剖面相对 L2 | 力矩（剖面拟合）相对误差 | "
             "箱内平均半径偏离中心（最大，/ dx） | 梯度回退（累计） | 粒子数守恒 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    entries = list(rows.items()) + ([("20, c0 = 40", (variant, None))] if variant else [])
    for ratio, (summary, _) in entries:
        lines.append(f"| {ratio} | {summary['spacing']:g} | {summary['fluid_particles']:,} | {summary['walls']:,} | "
                     f"{summary['velocity_l2_relative_particles']:.3e}（{summary['velocity_l2_relative']:.3e}） | "
                     f"{summary['pressure_l2_relative_particles']:.3e}（{summary['pressure_l2_relative']:.3e}） | "
                     f"{100 * summary['torque_relative_error_particles']:+.2f} %（{100 * summary['torque_relative_error']:+.2f} %） | "
                     f"{summary['bin_mean_radius_offset_maximum_over_spacing']:.2f} | {summary['gradient_fallbacks']} | "
                     f"{'是' if summary['alive_constant'] else '否'} |")
    orders = {}
    usable = [ratio for ratio in (5, 10, 20) if ratio in rows]
    if len(usable) >= 2:
        for key in ("velocity_l2_relative_particles", "pressure_l2_relative_particles", "velocity_l2_relative",
                    "pressure_l2_relative"):
            values = np.array([rows[ratio][0][key] for ratio in usable])
            slope = np.polyfit(np.log(np.array(usable, float)), np.log(values), 1)[0]
            pairwise = [math.log(values[k] / values[k + 1]) / math.log(usable[k + 1] / usable[k])
                        for k in range(len(usable) - 1)]
            orders[key] = {"fit": float(-slope), "pairwise": pairwise}
        lines.append("")
        for title, velocity_key, pressure_key in (("对粒子半径", "velocity_l2_relative_particles",
                                                   "pressure_l2_relative_particles"),
                                                  ("对箱中心（旧）", "velocity_l2_relative", "pressure_l2_relative")):
            lines.append(f"收敛阶，{title}（R1/h = {', '.join(str(r) for r in usable)}，对数最小二乘；相邻两级）："
                         f"v_θ {orders[velocity_key]['fit']:.2f}（"
                         + "、".join(f"{value:.2f}" for value in orders[velocity_key]["pairwise"])
                         + f"），压力 {orders[pressure_key]['fit']:.2f}（"
                         + "、".join(f"{value:.2f}" for value in orders[pressure_key]["pairwise"]) + "）")
            lines.append("")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "taylor_couette.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (OUT_ROOT / "orders.json").write_text(json.dumps(orders, indent=1), encoding="utf-8")
    print("\n".join(lines))
    # figures + CSV: (a) the v_theta error <v> - <v_exact(r_p)> against r, (b) the same for the pressure (less its value
    # at r = 0.75), (c) the relative L2 against R1 / h (the particle comparison solid, the bin-centre one dashed)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    figure, axes = plt.subplots(1, 3, figsize=(8.6, 2.4), constrained_layout=True)
    colours = {2: "#c6dbef", 5: "#6baed6", 10: "#2171b5", 20: "#08306b"}
    profiles = [(ratio, profile, "-", colours[ratio], f"R1/h = {ratio}") for ratio, (_, profile) in rows.items()
                if ratio != 2]
    if variant:
        profiles.append(("20_c40", dict(np.load(OUT_ROOT / "r20_c40" / "profile.npz")), "--", colours[20],
                         "R1/h = 20, c0 = 40"))
    with open(FIGURES / "taylor_couette_profiles.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "r_bin_centre", "r_bin_mean", "v_theta_sph", "v_theta_exact_at_particles",
                         "v_theta_exact_at_centre", "p_minus_p075_sph", "p_exact_at_particles", "p_exact_at_centre"])
        for ratio, (_, profile) in rows.items():
            for values in zip(profile["centres"], profile["mean_radius"], profile["velocity"],
                              profile["exact_velocity_particles"], profile["exact_velocity"], profile["pressure_shifted"],
                              profile["exact_pressure_particles"], profile["exact_pressure"]):
                writer.writerow([f"r{ratio}", *[f"{float(value):.8g}" for value in values]])
        if variant:
            profile = profiles[-1][1]
            for values in zip(profile["centres"], profile["mean_radius"], profile["velocity"],
                              profile["exact_velocity_particles"], profile["exact_velocity"], profile["pressure_shifted"],
                              profile["exact_pressure_particles"], profile["exact_pressure"]):
                writer.writerow(["r20_c40", *[f"{float(value):.8g}" for value in values]])
    for name, profile, style, colour, label in profiles:
        velocity_error = profile["velocity"] - profile["exact_velocity_particles"]
        pressure_error = profile["pressure"] - profile["exact_pressure_particles"]
        pressure_error = pressure_error - np.interp(REFERENCE_RADIUS, profile["centres"], pressure_error)
        axes[0].plot(profile["centres"], 1e3 * velocity_error, style, color=colour, linewidth=0.8, label=label)
        axes[1].plot(profile["centres"], pressure_error, style, color=colour, linewidth=0.8, label=label)
    for axis in axes[:2]:
        axis.axhline(0.0, color="0.6", linewidth=0.4)
        axis.set_xlabel("r")
    axes[0].set_ylabel(r"$\langle v_\theta \rangle - \langle v_\theta^{exact}(r_p) \rangle$  ($10^{-3}$)")
    axes[1].set_ylabel("pressure error (Pa)")
    axes[0].legend(frameon=False, fontsize=6)
    ratios = np.array(list(rows), dtype=float)
    for key, old_key, label, marker, colour in (
            ("velocity_l2_relative_particles", "velocity_l2_relative", r"$v_\theta$", "o", "#08306b"),
            ("pressure_l2_relative_particles", "pressure_l2_relative", "pressure", "s", "#6baed6")):
        values = np.array([rows[int(ratio)][0][key] for ratio in ratios])
        old_values = np.array([rows[int(ratio)][0][old_key] for ratio in ratios])
        axes[2].loglog(ratios, values, marker=marker, markersize=3, linewidth=0.8, color=colour, label=label)
        axes[2].loglog(ratios, old_values, marker=marker, markersize=2, linewidth=0.5, linestyle="--", color=colour,
                       alpha=0.6, label=label + ", against the bin centre")
        if variant:
            axes[2].loglog([20.0], [variant[key]], marker=marker, markersize=4, linestyle="none", markerfacecolor="none",
                           color=colour, label=label + r", $c_0 = 40$")
    reference_x = np.array([5.0, 20.0])
    anchor = rows[5][0]["velocity_l2_relative_particles"] if 5 in rows else 1.0
    axes[2].loglog(reference_x, 2.0 * anchor * (reference_x / 5.0) ** -1, color="grey", linestyle="--", linewidth=0.5,
                   label="slope -1")
    axes[2].loglog(reference_x, 2.0 * anchor * (reference_x / 5.0) ** -2, color="grey", linestyle=":", linewidth=0.5,
                   label="slope -2")
    axes[2].set_xticks([2, 5, 10, 20])
    axes[2].set_xticklabels(["2", "5", "10", "20"])
    axes[2].minorticks_off()
    axes[2].set_xlabel(r"$R_1 / h$")
    axes[2].set_ylabel("relative L2")
    axes[2].legend(frameon=False, fontsize=5.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for axis in axes:
        axis.tick_params(direction="in", labelsize=6)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "taylor_couette.png", dpi=200)
    with open(FIGURES / "taylor_couette_l2.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "R1_over_h", "dx", "v_theta_l2_relative_particles", "pressure_l2_relative_particles",
                         "torque_fit_relative_error_particles", "v_theta_l2_relative_bin_centre",
                         "pressure_l2_relative_bin_centre", "torque_fit_relative_error_bin_centre"])
        for ratio, (summary, _) in entries:
            writer.writerow([f"r{ratio}".replace(", c0 = 40", "_c40"), summary["ratio"], summary["spacing"],
                             summary["velocity_l2_relative_particles"], summary["pressure_l2_relative_particles"],
                             summary["torque_relative_error_particles"], summary["velocity_l2_relative"],
                             summary["pressure_l2_relative"], summary["torque_relative_error"]])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--ratio", type=int, required=True, choices=RATIOS)
    run_parser.add_argument("--device", type=int, default=1)
    run_parser.add_argument("--device-map", default=None, help="one v7 device per slab, e.g. 0,1 (overrides --device)")
    run_parser.add_argument("--uuid", action="append", default=[])
    run_parser.add_argument("--time", type=float, default=40.0)
    run_parser.add_argument("--average", type=float, default=5.0)
    run_parser.add_argument("--sample-time", type=float, default=0.1)
    run_parser.add_argument("--windows", type=float, default=0.0,
                            help="also the bin sums of every window of this length over the whole run (windows.npz)")
    run_parser.add_argument("--name", default=None)
    run_parser.add_argument("--save-final", action="store_true",
                            help="hs2: also write the last sample's fluid state to <out>/final.npz")
    run_parser.add_argument("--case", default=None, help="another case file (a variant of the ratio's case)")
    commands.add_parser("table")
    arguments = parser.parse_args()
    return {"run": run, "table": table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
