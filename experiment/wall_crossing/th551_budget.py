"""
th551_budget.py - the density budget of the 2-D hydrostatic box (thesis 5.5.1, report
claude/hydrostatic_th551_report_20261205.md, item B2): where does adami's residual flow come from?

The budget build (V7_DENSITY_BUDGET=1: the fused pass adds, every step and for every fluid particle,
dt x (drift fluid, drift wall, diffusion fluid, diffusion wall) of its density rate and the change the stored density
actually took, binned by the particle's region; shaders/density_budget.glsl) was removed with the wall store, so it
runs from a checkout of the tag crossing-pool (9afd2481): its simple / adami SPIR-V are byte-identical to the
current build's (all 24 modules the two modes run), and its crossing is the particle-pool version of the scheme.
Run BY PATH with --repo (nothing of experiment/ is imported before that checkout is first on sys.path):

    .venv/Scripts/python.exe experiment/wall_crossing/th551_budget.py --repo ../vulkan-demo-wall-crossing-pooltag \
        --case cases/wall_crossing/hydrostatic_2d_n250_g30_adami/case.yaml --name th551_b2_budget_adami \
        --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --time 8

The run: the checkout's chain_runner.run_chain (K = 1, depth 2), from rest; a sample every --sample-time (rounded
to the defrag cadence): the budget sums per region and column, the fluid particles per region, and the mean
density and mean |v| per region. A lost particle does not stop the run (the hydrostatic adami box loses a few at
t ~ 1.7, report A). Output: WALL_CROSSING_LOG_ROOT (default: this file's checkout's logs/wall_crossing)
/th551_budget/<name>/series.csv, summary.json; one runs.jsonl record (kind th551_budget, the checkout's commit).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time

import numpy as np

THIS_CHECKOUT = pathlib.Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="the checkout whose solver runs (the tag crossing-pool)")
    parser.add_argument("--case", required=True, help="relative to --repo")
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--uuid", default=None)
    parser.add_argument("--time", type=float, default=8.0)
    parser.add_argument("--sample-time", type=float, default=0.3)
    arguments = parser.parse_args()

    repo = pathlib.Path(arguments.repo).resolve()
    if "experiment" in sys.modules:
        sys.exit("experiment/ was imported before --repo was put first on sys.path")
    sys.path.insert(0, str(repo))
    os.environ["V7_DENSITY_BUDGET"] = "1"
    os.environ.setdefault("WALL_CROSSING_LOG_ROOT", str(THIS_CHECKOUT / "logs" / "wall_crossing"))
    from experiment.v7.utils import simulator_v7
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.run_log import LOG_ROOT, LoggedRun
    module_path = pathlib.Path(simulator_v7.__file__).resolve()
    if repo not in module_path.parents:
        sys.exit(f"the solver was imported from {module_path}, not from {repo}")
    region_names = simulator_v7.density_budget_region_names(2)
    term_names = simulator_v7.DENSITY_BUDGET_TERM_NAMES

    case = load_case_v7((repo / arguments.case).resolve())
    dimension = int(case.physics.dimension)
    if dimension != 2:
        sys.exit("2-D only")
    timestep = float(case.physics.timestep)
    cadence = int(case.numerics.defrag_cadence)
    total_steps = int(np.ceil(arguments.time / timestep / cadence)) * cadence
    sample_steps = cadence * max(1, int(round(arguments.sample_time / timestep / cadence)))
    support = float(case.physics.smoothing_length)
    kinds = np.asarray([material.kind for material in case.materials])
    expected_fluid = int((kinds[case.initial.material_group] == KIND_FLUID).sum())
    out = LOG_ROOT / "th551_budget" / arguments.name
    if (out / "summary.json").exists():
        sys.exit(f"{out} has a summary.json: a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)

    with LoggedRun(kind="th551_budget", case=str(arguments.case).replace("\\", "/")) as run:
        run.extra["name"] = arguments.name
        run.extra["solver_checkout"] = str(repo)
        series = []

        def on_sample(step: int, simulators: list, slab_cases: list) -> None:
            simulator, slab = simulators[0], slab_cases[0]
            raw = simulator.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure",
                                                    "material"], density="stored")
            offset = float(simulator.stored_density_offset())
            capacity = slab.capacities.total_pool_capacity()
            first = simulator.own_first_pid()
            rows = slice(first, first + slab.capacities.own_pool_size)
            position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
            material = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
            alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
            fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
            positions = position[fluid, 0:3].astype(np.float64)
            speed = np.linalg.norm(velocity[fluid, 0:3].astype(np.float64), axis=1)
            densities = density[fluid, 0].astype(np.float64) + offset
            lower, upper = simulator.density_budget_box()
            region = simulator_v7.density_budget_region_index(positions, lower, upper, support, dimension)
            budget = simulator.readback_density_budget_and_extension()[0]
            row = {"step": step, "time": step * timestep, "fluid_alive": int(fluid.sum())}
            for index, name in enumerate(region_names):
                mask = region == index
                row[f"count_{name}"] = int(mask.sum())
                row[f"density_mean_{name}"] = float(densities[mask].mean()) if mask.any() else float("nan")
                row[f"speed_mean_{name}"] = float(speed[mask].mean()) if mask.any() else float("nan")
                row[f"speed_root_mean_square_{name}"] = (float(np.sqrt((speed[mask] ** 2).mean())) if mask.any()
                                                         else float("nan"))
                for term_index, term in enumerate(term_names):
                    row[f"budget_{name}_{term}"] = float(budget[index, term_index])
            series.append(row)

        started = time.perf_counter()
        outcome = run_chain(case, [arguments.device], total_steps, sample_steps, on_sample,
                            expected_uuids=[arguments.uuid] if arguments.uuid else None,
                            application_name="wall_crossing_th551_budget")
        run.record["gpu_uuids"] = outcome["device_uuids"]
        with open(out / "series.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(series[0].keys()))
            writer.writeheader()
            writer.writerows(series)
        summary = {"name": arguments.name, "run_id": run.run_id, "commit": run.record["commit"],
                   "machine": run.record["machine"], "device_uuid": outcome["device_uuids"][0],
                   "solver_checkout": str(repo), "case": arguments.case, "wall_boundary": case.numerics.wall_boundary,
                   "timestep": timestep, "steps": total_steps, "time": total_steps * timestep,
                   "sample_steps": sample_steps, "smoothing_length": support, "fluid_particles": expected_fluid,
                   "fluid_alive_at_end": series[-1]["fluid_alive"], "region_names": list(region_names),
                   "term_names": list(term_names), "wall_clock_seconds": time.perf_counter() - started}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
        print(f"[th551_budget] {arguments.name} ({run.run_id}, solver {run.record['commit']}): t = {summary['time']:.2f}, "
              f"fluid {series[-1]['fluid_alive']} of {expected_fluid}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
