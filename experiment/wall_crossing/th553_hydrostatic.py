"""
th553_hydrostatic.py - the hydrostatic box, third round (claude/hydrostatic_th553_report_20261206.md): three short
diagnostics. Tools only: the solver is not changed by this file. The fixed-duration runs themselves go through
th552_hydrostatic.py run / queue (without --steady); this file adds

    # (c0) the stored density of every fluid particle at two adjacent steps (read back raw, so the stored
    # representation: rho, or rho - rho_ref under V7_DELTA_DENSITY=1) at each --times entry (or --steps): the
    # fraction left bitwise unchanged and |delta| in units in the last place of the earlier value
    .venv/Scripts/python.exe -m experiment.wall_crossing.th553_hydrostatic pairs --case CASE --name th553_c0_... \
        --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --times 1 2.5 5
    # the density rates of two such records (e.g. default against V7_DELTA_DENSITY=1 at the first steps) by wall
    # distance: mean / rms of the difference against the quantisation of the coarser one
    .venv/Scripts/python.exe -m experiment.wall_crossing.th553_hydrostatic rates-compare --first NAME --second NAME
    # the windows of the report: per run the means over each window of the series quantities, the burst, failure,
    # outside / lost; per group the median over its runs (markdown + csv)
    .venv/Scripts/python.exe -m experiment.wall_crossing.th553_hydrostatic windows --group LABEL=GLOB ... \
        --window 5-10 --window 50-60 --out DIR

Burst (the report's definition): the first sample at t >= 1 s whose rms speed (all fluid) exceeds 0.02 m/s (a calm
adami_eos run stays at 1-3e-3, crossing's steady rms is at most 5.5e-3 in 3-D; every adami_eos failure of th552
crossed 0.02 within one or two samples before it lost particles).

Output: LOG_ROOT/th553_pairs/<name>/ pairs.npz, summary.json (pairs); --out DIR/windows.csv, windows.md (windows).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun                                      # noqa: E402
from experiment.wall_crossing.th551_hydrostatic import GLOBAL_ID_LOW_BASE, install_global_ids         # noqa: E402
from experiment.wall_crossing.th552_hydrostatic import (PersistentReader, StopRun, box_setup,         # noqa: E402
                                                        run_slab, switch_environment)

BURST_SPEED = 0.02            # m/s, rms speed of all fluid
BURST_FROM = 1.0              # s
ULP_BINS = (0, 1, 2, 3, 5, 9, 17, 65)     # |delta| in ULP: 0, 1, 2, 3-4, 5-8, 9-16, 17-64, >= 65


# ------------------------------------------------------------------------------------------------ (c0) pairs
def ulp_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """|second - first| in units in the last place of first (float32 values; exact integers when both lie in one
    binade of the same sign, as rho ~ 1000 does)."""
    first = first.astype(np.float32)
    second = second.astype(np.float32)
    same = (np.sign(first) == np.sign(second)) & (first != 0)
    out = np.abs(second.astype(np.float64) - first.astype(np.float64)) / np.spacing(np.abs(first)).astype(np.float64)
    bits = np.abs(second.view(np.int32).astype(np.int64) - first.view(np.int32).astype(np.int64))
    out[same] = bits[same]
    return out


def pair_statistics(distance: np.ndarray, spacing: float, first: np.ndarray, second: np.ndarray, timestep: float,
                    offset: float) -> dict:
    """The c0 quantities of one pair of adjacent steps (fluid particles alive at both, aligned)."""
    ulps = ulp_distance(first, second)
    unchanged = first.view(np.int32) == second.view(np.int32)
    change = second.astype(np.float64) - first.astype(np.float64)
    # the dead zone of the default storage: an increment below half a ULP of rho ~ rho0 is rounded away
    half_ulp_rate = 0.5 * float(np.spacing(np.float32(1000.0))) / timestep
    result = {}
    for label, mask in (("all", np.ones(first.size, dtype=bool)), ("interior", distance >= 5.0 * spacing),
                        ("near_wall", distance < 5.0 * spacing)):
        part = ulps[mask]
        counts = [int(((part >= low) & (part < high)).sum()) for low, high in zip(ULP_BINS[:-1], ULP_BINS[1:])]
        counts.append(int((part >= ULP_BINS[-1]).sum()))
        result[label] = {
            "particles": int(mask.sum()),
            "unchanged_fraction": float(unchanged[mask].mean()) if mask.any() else float("nan"),
            "ulp_histogram": dict(zip(["0", "1", "2", "3-4", "5-8", "9-16", "17-64", ">=65"], counts)),
            "ulp_quantiles": {q: float(np.quantile(part, q / 100.0)) for q in (50, 90, 99)} if mask.any() else {},
            "ulp_mean": float(part.mean()) if mask.any() else float("nan"),
            "change_rms": float(np.sqrt((change[mask] ** 2).mean())) if mask.any() else float("nan"),
            "rate_rms": float(np.sqrt((change[mask] ** 2).mean())) / timestep if mask.any() else float("nan"),
        }
    result["half_ulp_rate_of_rho0"] = float(half_ulp_rate)
    return result


def pairs(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.wall_crossing_v7 import box_distance_to_wall

    started = time.perf_counter()
    case_path = (REPOSITORY_ROOT / arguments.case).resolve()
    out = LOG_ROOT / "th553_pairs" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    case = load_case_v7(case_path)
    box = box_setup(case)
    timestep, cadence = box["timestep"], box["cadence"]
    lower, upper, dimension, spacing = box["lower"], box["upper"], box["dimension"], box["spacing"]
    # the first steps of the pairs: --steps as given and every --times entry rounded to a step (both may be given)
    first_steps = sorted({int(step) for step in (arguments.steps or [])}
                         | {max(1, int(round(value / timestep))) for value in (arguments.times or [])})
    if arguments.at_defrag:
        # one pair (N - 1, N) at the defrag step N nearest the one --times entry, without draining every step: the
        # orchestrator's check every N - 1 steps drains once at N - 1, its defrag hook drains at N (before the defrag)
        if len(first_steps) != 1 or arguments.steps:
            sys.exit("--at-defrag takes exactly one --times entry")
        defrag_step = max(2, int(round(first_steps[0] / cadence))) * cadence
        first_steps = [defrag_step - 1]
    wanted = set(first_steps) | {step + 1 for step in first_steps}
    last = max(wanted)
    total_steps = (first_steps[0] + 1 if arguments.at_defrag
                   else int(np.ceil((last + 1) / cadence)) * cadence)
    kinds = np.asarray([material.kind for material in case.materials])
    install_global_ids(np.asarray(case.initial.positions))
    records = {}
    readers = {}

    def on_check(step: int, simulators: list, slab_cases: list) -> None:
        if step not in wanted:
            return
        simulator, slab = simulators[0], slab_cases[0]
        if "state" not in readers:
            readers["state"] = PersistentReader(simulator, ["position_voxel_id", "velocity_mass", "density_pressure",
                                                            "material", "extension_fields"])
        raw = readers["state"].read()
        capacity = slab.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + slab.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        density = np.frombuffer(raw["density_pressure"], np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
        material = np.frombuffer(raw["material"], np.uint32)[:capacity][rows]
        extension = np.frombuffer(raw["extension_fields"], np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
        ids = extension[fluid, 2].astype(np.int64) * GLOBAL_ID_LOW_BASE + extension[fluid, 3].astype(np.int64)
        order = np.argsort(ids)
        records[step] = {"ids": ids[order], "stored": density[fluid, 0][order].copy(),
                         "pressure": density[fluid, 1][order].copy(),
                         "positions": position[fluid, :3][order].astype(np.float64),
                         "offset": float(simulator.stored_density_offset())}
        print(f"[th553] {arguments.name}: step {step} (t = {step * timestep:.5f}) read, {fluid.sum():,} fluid",
              flush=True)
        if step == last and not arguments.at_defrag:
            raise StopRun(f"last pair read at step {step}")

    def close(_simulators) -> None:
        for reader in readers.values():
            reader.close()
        readers.clear()

    with LoggedRun(kind="th553_pairs", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        run.extra["switches"] = switch_environment()
        try:
            if arguments.at_defrag:
                # on_check at N - 1 (the only multiple of N - 1 below N); run_slab's sample hook at N = total_steps
                run_slab(case, arguments.device, arguments.uuid, total_steps, total_steps,
                         lambda step, simulators, slabs: on_check(step, simulators, slabs),
                         check_steps=first_steps[0], on_check=on_check, before_destroy=close,
                         application_name="wall_crossing_th553")
            else:
                run_slab(case, arguments.device, arguments.uuid, total_steps, total_steps, lambda *_: None,
                         check_steps=1, on_check=on_check, depth=1, before_destroy=close,
                         application_name="wall_crossing_th553")
        except StopRun:
            pass
        offset = next(iter(records.values()))["offset"]
        summary_pairs = []
        arrays = {}
        for step in first_steps:
            a, b = records[step], records[step + 1]
            common, index_a, index_b = np.intersect1d(a["ids"], b["ids"], return_indices=True)
            first, second = a["stored"][index_a], b["stored"][index_b]
            distance = box_distance_to_wall(a["positions"][index_a], lower, upper, dimension)
            statistics = pair_statistics(distance, spacing, first, second, timestep, offset)
            summary_pairs.append({"step": step, "time": step * timestep, "fluid_in_both": int(common.size),
                                  **statistics})
            arrays[f"ids_{step}"] = common.astype(np.int32)
            arrays[f"stored_{step}"] = first
            arrays[f"stored_{step + 1}"] = second
            arrays[f"pressure_{step}"] = a["pressure"][index_a]
            arrays[f"wall_distance_{step}"] = distance.astype(np.float32)
            whole = statistics["all"]
            print(f"[th553] {arguments.name} pair {step}/{step + 1} (t = {step * timestep:.4f}): unchanged "
                  f"{whole['unchanged_fraction']:.4f} (interior {statistics['interior']['unchanged_fraction']:.4f}); "
                  f"ULP quantiles {whole['ulp_quantiles']}; histogram {whole['ulp_histogram']}", flush=True)
        np.savez_compressed(out / "pairs.npz", **arrays)
        summary = {"name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
                   "machine": run.record["machine"], "case": str(arguments.case).replace("\\", "/"),
                   "switches": switch_environment(), "stored_density_offset": offset, "timestep": timestep,
                   "spacing": spacing, "dimension": dimension, "pairs": summary_pairs,
                   "wall_clock_seconds": time.perf_counter() - started}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    return 0


def pairs_table(arguments) -> int:
    """The c0 table of the report from pairs records: per pair, the fraction of fluid particles whose stored density
    is bitwise unchanged (all / >= 5 dx from a wall / nearer), the |delta| histogram in ULP and its quantiles, the rms
    of the per-step change as a rate, and the rate of half a ULP of rho0 (the dead zone of the default storage)."""
    lines = ["| 记录 | run id | 开关 | 步对 | t (s) | 流体粒子 | 逐位不变：全体 / 内部 (≥5Δx) / 近壁 | "
             "\\|Δ\\| (ULP) 0 / 1 / 2 / 3–4 / 5–8 / 9–16 / 17–64 / ≥65 | 中位数 / 90 % / 99 % (ULP) | "
             "变化率均方根 (kg/m³/s) | 半个 ULP / Δt (kg/m³/s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in arguments.name:
        summary = json.loads((LOG_ROOT / "th553_pairs" / name / "summary.json").read_text(encoding="utf-8"))
        switches = ", ".join(f"{key}={value}" for key, value in summary["switches"].items()) or "默认"
        for pair in summary["pairs"]:
            whole, interior, near = pair["all"], pair["interior"], pair["near_wall"]
            histogram = " / ".join(str(value) for value in whole["ulp_histogram"].values())
            quantiles = " / ".join(f"{value:g}" for value in whole["ulp_quantiles"].values())
            lines.append(f"| {name} | {summary['run_id']} | {switches} | {pair['step']}/{pair['step'] + 1} | "
                         f"{pair['time']:.4f} | {pair['fluid_in_both']} | {whole['unchanged_fraction']:.4f} / "
                         f"{interior['unchanged_fraction']:.4f} / {near['unchanged_fraction']:.4f} | {histogram} | "
                         f"{quantiles} | {whole['rate_rms']:.3g} | {pair['half_ulp_rate_of_rho0']:.3g} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if arguments.out:
        pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def rates_compare(arguments) -> int:
    """The density rate (rho_{n+1} - rho_n) / dt of the first common pair of two pairs records, by wall distance."""
    first_dir, second_dir = LOG_ROOT / "th553_pairs" / arguments.first, LOG_ROOT / "th553_pairs" / arguments.second
    summaries = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in (first_dir, second_dir)]
    data = [np.load(d / "pairs.npz") for d in (first_dir, second_dir)]
    steps = sorted(set(p["step"] for p in summaries[0]["pairs"]) & set(p["step"] for p in summaries[1]["pairs"]))
    lines = [f"rates-compare {arguments.first} (offset {summaries[0]['stored_density_offset']}) against "
             f"{arguments.second} (offset {summaries[1]['stored_density_offset']})"]
    for step in steps:
        rates, distances, ids = [], [], []
        for summary, archive in zip(summaries, data):
            offset, dt = summary["stored_density_offset"], summary["timestep"]
            a = archive[f"stored_{step}"].astype(np.float64) + offset
            b = archive[f"stored_{step + 1}"].astype(np.float64) + offset
            rates.append((b - a) / dt)
            ids.append(archive[f"ids_{step}"])
            distances.append(archive[f"wall_distance_{step}"])
        common, index_a, index_b = np.intersect1d(ids[0], ids[1], return_indices=True)
        difference = rates[1][index_b] - rates[0][index_a]
        distance = distances[0][index_a] / summaries[0]["spacing"]
        quantum = [float(np.spacing(np.float32(1000.0)) / s["timestep"]) if s["stored_density_offset"] == 0.0 else 0.0
                   for s in summaries]
        lines.append(f"pair {step}/{step + 1}: {common.size} particles; rate quantum (1 ULP of rho0 / dt) "
                     f"{quantum[0]:.3f} / {quantum[1]:.3f} kg/m^3/s")
        lines.append("| wall distance / dx | particles | rate rms first | rate rms second | mean difference | "
                     "rms difference | standard error of the mean |")
        lines.append("|---|---|---|---|---|---|---|")
        for low, high in ((0, 1), (1, 2), (2, 3), (3, 5), (5, np.inf)):
            mask = (distance >= low) & (distance < high)
            if not mask.any():
                continue
            d = difference[mask]
            lines.append(f"| [{low}, {high}) | {mask.sum()} | {np.sqrt((rates[0][index_a][mask] ** 2).mean()):.4f} | "
                         f"{np.sqrt((rates[1][index_b][mask] ** 2).mean()):.4f} | {d.mean():+.4f} | "
                         f"{np.sqrt((d ** 2).mean()):.4f} | {d.std() / np.sqrt(d.size):.4f} |")
    if arguments.initial_density is not None:
        # the first step from the common initial state (every fluid particle at --initial-density): is the default
        # record's stored value float32(rho_init + the delta record's increment) for every particle?
        rho_init = float(arguments.initial_density)
        default, delta = (0, 1) if summaries[0]["stored_density_offset"] == 0.0 else (1, 0)
        ids_default, ids_delta = data[default]["ids_1"], data[delta]["ids_1"]
        common, index_default, index_delta = np.intersect1d(ids_default, ids_delta, return_indices=True)
        stored_default = data[default]["stored_1"][index_default]
        increment = (data[delta]["stored_1"][index_delta].astype(np.float64)
                     + summaries[delta]["stored_density_offset"] - rho_init)
        predicted = (np.float32(rho_init) + increment.astype(np.float32)).astype(np.float32)
        dt = summaries[default]["timestep"]
        difference = ((stored_default.astype(np.float64) - rho_init) - increment) / dt
        distance = data[default]["wall_distance_1"][index_default] / summaries[default]["spacing"]
        lines.append("")
        lines.append(f"step 0 -> 1 from rho = {rho_init:g} for every fluid particle: default stored against "
                     f"float32({rho_init:g} + the delta record's increment); rate difference (default - delta) in "
                     f"kg/m^3/s, rounding quantum {float(np.spacing(np.float32(rho_init))) / dt:.3f}")
        lines.append("| wall distance / dx | particles | equal bit for bit | mean difference | rms difference |")
        lines.append("|---|---|---|---|---|")
        for low, high in ((0, 1), (1, 2), (2, 3), (3, 5), (5, np.inf)):
            mask = (distance >= low) & (distance < high)
            if mask.any():
                lines.append(f"| [{low}, {high}) | {mask.sum()} | "
                             f"{np.mean(predicted[mask].view(np.int32) == stored_default[mask].view(np.int32)):.4f} | "
                             f"{difference[mask].mean():+.4f} | {np.sqrt((difference[mask] ** 2).mean()):.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if arguments.out:
        pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


def reference_check(arguments) -> int:
    """The level-free pressure error of a run's final state (final.npz) against two references: the series' (the
    exact Tait state of volume sum m / rho0) and the exact Tait state of the final state's own volume sum m / rho.
    With the volume constraint off the fluid's volume drifts, and two Tait states whose volumes differ by theta differ
    by more than a level: theta = 6.4e-4 (3-D) leaves 1.85 Pa rms after the level is taken off."""
    from experiment.wall_crossing.th551_hydrostatic import LAYER_EDGES, LAYER_NAMES, tait_reference
    lines = ["| 运行 | run id | 末态 t (s) | θ = Σm/ρ ÷ Σm/ρ0 − 1 | 电平 (Pa) | 去电平压力误差均方根：对 Σm/ρ0 的参考（序列的定义） / "
             "对自身体积的参考 (Pa) | 离壁 [0,1)Δx：两种参考 (Pa) | ≥5Δx：两种参考 (Pa) | 两个参考之差本身的去电平均方根 (Pa) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in arguments.name:
        directory = LOG_ROOT / "hydrostatic" / name
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        final = np.load(directory / "final.npz")
        unit = np.asarray(summary["gravity_unit"], dtype=np.float64)
        gravity = float(np.linalg.norm(summary["gravity"]))
        coordinate = final["positions"].astype(np.float64) @ unit
        density = final["densities"].astype(np.float64)
        pressure = final["pressures"].astype(np.float64)
        masses = np.ones(coordinate.size)        # equal masses: the reference depends on mass ratios only
        rest = summary["rest_density"]
        volume_rest = masses.sum() / rest
        theta = float((masses / density).sum() / volume_rest - 1.0)
        layer = final["wall_distance"].astype(np.float64) / summary["spacing"]
        values = []
        for volume in (volume_rest, volume_rest * (1.0 + theta)):
            reference, _, _ = tait_reference(coordinate, masses, rest, gravity, summary["speed_of_sound"],
                                             summary["power"], volume)
            error = pressure - reference
            level = float(error.mean())
            free = error - level
            values.append((level, float(np.sqrt((free ** 2).mean())),
                           float(np.sqrt((free[layer < 1.0] ** 2).mean())),
                           float(np.sqrt((free[layer >= 5.0] ** 2).mean())), reference))
        difference = values[1][4] - values[0][4]
        difference -= difference.mean()
        lines.append(f"| {name} | {summary['run_id']} | {summary['time']:.2f} | {theta:+.2e} | {values[0][0]:+.0f} | "
                     f"{values[0][1]:.3g} / {values[1][1]:.3g} | {values[0][2]:.3g} / {values[1][2]:.3g} | "
                     f"{values[0][3]:.3g} / {values[1][3]:.3g} | {np.sqrt((difference ** 2).mean()):.3g} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if arguments.out:
        pathlib.Path(arguments.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


# ------------------------------------------------------------------------------------------------ windows
WINDOW_QUANTITIES = (
    ("level", "diagnostic_pressure_level", "电平 (Pa)"),
    ("volume", "diagnostic_volume_deviation", "总体积偏差"),
    ("rms", "speed_root_mean_square", "均方根速度 (m/s)"),
    ("vmax_inside", "speed_maximum_inside", "盒内最大速度 (m/s)"),
    ("p_all", "pressure_error_root_mean_square", "去电平压力误差均方根，全体 (Pa)"),
    ("p_wall", "pressure_error_root_mean_square_layer_0_1", "离壁 [0,1)Δx (Pa)"),
    ("p_interior", "pressure_error_root_mean_square_layer_5_inf", "离壁 ≥ 5Δx (Pa)"),
)


def read_series(directory: pathlib.Path) -> dict:
    with open(directory / "series.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = {"time": np.array([float(row["time"]) for row in rows])}
    for _, column, _ in WINDOW_QUANTITIES:
        out[column] = np.array([float(row[column]) for row in rows])
    for column in ("outside", "ever_outside", "fluid_alive"):
        out[column] = np.array([int(float(row[column])) for row in rows])
    out["fastest_region"] = np.array([row["fastest_region"] for row in rows])
    return out


def run_windows(directory: pathlib.Path, windows: list) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    series = read_series(directory)
    time_axis = series["time"]
    speed = series["speed_root_mean_square"]
    burst = np.flatnonzero((time_axis >= BURST_FROM) & (speed > BURST_SPEED))
    record = {"name": summary["name"], "run_id": summary["run_id"], "commit": summary["commit"],
              "time_reached": summary["time"], "failed_time": summary["failed_time"],
              "first_loss_time": summary["first_loss_time"], "fluid_lost": summary["fluid_lost"],
              "ever_outside": int(series["ever_outside"].max()),
              "burst_time": float(time_axis[burst[0]]) if burst.size else None,
              "rms_maximum_after_1s": float(speed[time_axis >= BURST_FROM].max()) if (time_axis >= BURST_FROM).any()
              else float("nan"),
              "level_final": float(series["diagnostic_pressure_level"][-1]),
              "volume_final": float(series["diagnostic_volume_deviation"][-1])}
    for low, high in windows:
        mask = (time_axis > low + 1e-9) & (time_axis <= high + 1e-9)
        complete = bool(mask.any() and time_axis[-1] >= high - 1e-6 and not summary["failed_time"]) or bool(
            mask.any() and summary["failed_time"] and summary["failed_time"] >= high - 1e-6)
        key = f"{low:g}-{high:g}"
        for short, column, _ in WINDOW_QUANTITIES:
            record[f"{key}:{short}"] = float(series[column][mask].mean()) if complete else float("nan")
        record[f"{key}:interior_fastest"] = (float((series["fastest_region"][mask] == "interior").mean())
                                            if complete else float("nan"))
    return record


def windows(arguments) -> int:
    spans = []
    for item in arguments.window:
        low, high = item.split("-")
        spans.append((float(low), float(high)))
    groups = []
    for item in arguments.group:
        label, pattern = item.split("=", 1)
        directories = sorted(pathlib.Path(path) for path in glob.glob(str(LOG_ROOT / "hydrostatic" / pattern))
                             if (pathlib.Path(path) / "summary.json").exists())
        if not directories:
            sys.exit(f"group {label}: no run matches {pattern}")
        groups.append((label, [run_windows(directory, spans) for directory in directories]))
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    columns = list(groups[0][1][0].keys())
    with open(out / "windows.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group"] + columns)
        writer.writeheader()
        for label, records in groups:
            for record in records:
                writer.writerow({"group": label, **record})
    lines = []
    lines.append("| 组 | 运行 | 到达 t | 失败 t | 突发 t | 曾在盒外 | 丢失 | 末态电平 (Pa) | 末态体积偏差 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for label, records in groups:
        for record in records:
            failed = "" if record["failed_time"] is None else "%.2f" % record["failed_time"]
            burst = "" if record["burst_time"] is None else "%.2f" % record["burst_time"]
            lines.append(f"| {label} | {record['name']} | {record['time_reached']:.2f} | {failed} | {burst} | "
                         f"{record['ever_outside']} | {record['fluid_lost']} | {record['level_final']:+.0f} | "
                         f"{record['volume_final']:+.2e} |")
    lines.append("")
    for low, high in spans:
        key = f"{low:g}-{high:g}"
        lines.append(f"**窗口 {key} s**（各组中位数；运行数 = 该窗口完整的运行；失败在窗口结束前的运行不计）")
        lines.append("")
        lines.append("| 量 | " + " | ".join(label for label, _ in groups) + " |")
        lines.append("|---|" + "---|" * len(groups))
        lines.append("| 运行数 | " + " | ".join(str(int(sum(np.isfinite(r[f'{key}:rms']) for r in records)))
                                                 for _, records in groups) + " |")
        for short, _, title in WINDOW_QUANTITIES + (("interior_fastest", None, "最快粒子在内部的比例"),):
            cells = []
            for _, records in groups:
                values = np.array([r[f"{key}:{short}"] for r in records], dtype=np.float64)
                values = values[np.isfinite(values)]
                if not values.size:
                    cells.append("—")
                elif short in ("level",):
                    cells.append(f"{np.median(values):+.0f}")
                elif short == "volume":
                    cells.append(f"{np.median(values):+.2e}")
                elif short in ("rms", "vmax_inside"):
                    cells.append(f"{np.median(values):.3e}")
                elif short == "interior_fastest":
                    cells.append(f"{np.median(values):.2f}")
                else:
                    cells.append(f"{np.median(values):.3g}")
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "windows.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("pairs")
    command.add_argument("--case", required=True)
    command.add_argument("--name", required=True)
    command.add_argument("--device", type=int, default=1)
    command.add_argument("--uuid", default=None)
    command.add_argument("--times", type=float, nargs="*", default=None)
    command.add_argument("--steps", type=int, nargs="*", default=None)
    command.add_argument("--at-defrag", action="store_true",
                         help="one pair (N - 1, N) at the defrag step N nearest the one --times entry, no per-step drain")
    command = commands.add_parser("pairs-table")
    command.add_argument("--name", nargs="+", required=True)
    command.add_argument("--out", default=None)
    command = commands.add_parser("rates-compare")
    command.add_argument("--first", required=True)
    command.add_argument("--second", required=True)
    command.add_argument("--initial-density", type=float, default=None,
                         help="also the first step 0 -> 1 from this uniform initial density (records with step 1)")
    command.add_argument("--out", default=None)
    command = commands.add_parser("reference-check")
    command.add_argument("--name", nargs="+", required=True)
    command.add_argument("--out", default=None)
    command = commands.add_parser("windows")
    command.add_argument("--group", action="append", required=True)
    command.add_argument("--window", action="append", required=True)
    command.add_argument("--out", required=True)
    arguments = parser.parse_args()
    return {"pairs": pairs, "pairs-table": pairs_table, "rates-compare": rates_compare,
            "reference-check": reference_check, "windows": windows}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
