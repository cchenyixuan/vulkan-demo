"""
closed_vessel.py - does a closed vessel hold its pressure? (claude/open_boundary_report.md, section 11.2)

A straight pipe of diameter 1 on a mesh wall, closed by caps (duct.py's pipe shape without open surfaces), the
fluid at rest with a uniform density excess; the mean density against time. In a closed rigid vessel it must stay.

    python -m experiment.open_boundary.closed_vessel --name d20 --resolution 20 --length 4 --excess 0.0033
        [--steps 6000] [--delta-coefficient 0.1] [--pressure-term switch | difference] [--device 1]

With the solver's default pressure term (numerics.pressure_term switch: the sum p_i + p_j where p_i > 0) the excess
decays: the fluid creeps into the gap between its first layer and the wall. With pressure_term difference it stays.
Prints every sample and the decay rate in c0 / h; the samples go to logs/open_boundary/closed_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.open_boundary import common, duct                                           # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--resolution", type=int, default=20, help="D / dx")
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--excess", type=float, default=0.0033, help="the initial density over the rest density - 1")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--delta-coefficient", type=float, default=0.1)
    parser.add_argument("--pressure-term", choices=("switch", "difference"), default="switch")
    parser.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    os.environ["V7_DELTA_DENSITY"] = "1"
    os.environ.setdefault("V7_WALL_CROSSING_SPLIT_DISPATCH", "0")
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.wall_crossing.chain_runner import run_chain

    shape_arguments = argparse.Namespace(reynolds=100.0, resolution=arguments.resolution, inlet_length=0.0,
                                         outlet_length=arguments.length,
                                         delta_coefficient=arguments.delta_coefficient,
                                         pressure_term=arguments.pressure_term)
    shape = duct.pipe_shape(shape_arguments)
    p = duct.parameters(shape_arguments, shape)
    case = load_case_v7(duct.write_case(p, shape, f"closed_{arguments.name}") / "case.yaml")
    positions = np.asarray(case.initial.positions, dtype=np.float64)
    groups = np.asarray(case.initial.material_group).astype(np.int64)
    count = positions.shape[0]
    materials = case.materials
    masses = np.array([materials[group].rest_density * materials[group].volume * materials[group].mass_factor
                       for group in groups])
    densities = np.array([materials[group].rest_density for group in groups]) * (1.0 + arguments.excess)
    sound = float(case.physics.speed_of_sound)
    pressure = common.DENSITY * sound ** 2 / 7.0 * ((1.0 + arguments.excess) ** 7 - 1.0)     # Tait, power 7
    state = {
        "position_voxel_id": np.column_stack([positions, np.zeros(count)]).astype(np.float32),
        "velocity_mass": np.column_stack([np.zeros((count, 3)), masses]).astype(np.float32),
        "density_pressure": np.column_stack([densities, np.full(count, pressure)]).astype(np.float32),
        "acceleration": np.zeros((count, 4), dtype=np.float32),
        "shift": np.zeros((count, 4), dtype=np.float32),
        "material": groups.astype(np.uint32),
        "correction_inverse": np.zeros((count, 8), dtype=np.float32),
        "density_gradient_kernel_sum": np.zeros((count, 4), dtype=np.float32),
        "extension_fields": np.zeros((count, 4), dtype=np.float32),
    }
    restart = {"state": state, "stored_offset": 0.0, "step": 0, "volume_constraint": None}
    timestep = float(case.physics.timestep)
    support = float(case.physics.smoothing_length)
    rows = []
    tag = f"[closed_vessel] {arguments.name}"

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        fluid = common.read_particles(simulators)["fluid"]
        speed = np.sqrt((fluid["velocities"] ** 2).sum(axis=1))
        radius = np.hypot(fluid["positions"][:, 1], fluid["positions"][:, 2])
        near = radius > 0.5 - 2.0 * p["spacing"]
        row = {"step": step, "acoustic_time": step * timestep * sound / support, "alive": int(speed.size),
               "density_excess": float(fluid["densities"].mean() / common.DENSITY - 1.0),
               "density_excess_core": float(fluid["densities"][~near].mean() / common.DENSITY - 1.0),
               "density_excess_near_wall": float(fluid["densities"][near].mean() / common.DENSITY - 1.0),
               "pressure": float(fluid["pressures"].mean()), "speed_maximum_over_sound": float(speed.max() / sound)}
        rows.append(row)
        print(f"{tag}: step {step}, t c0 / h = {row['acoustic_time']:.0f}: density excess "
              f"{row['density_excess']:+.4e} (core {row['density_excess_core']:+.4e}, within 2 dx of the wall "
              f"{row['density_excess_near_wall']:+.4e}), max |v| / c0 {row['speed_maximum_over_sound']:.1e}, alive "
              f"{row['alive']}", flush=True)

    cadence = int(case.numerics.defrag_cadence)
    total = cadence * (arguments.steps // cadence)
    sample_steps = max(cadence, total // 12 // cadence * cadence)
    run_chain(case, [arguments.device], total, sample_steps, on_sample,
              expected_uuids=[common.UUIDS[arguments.device]], application_name=f"closed_{arguments.name}",
              restart=restart)
    first, last = rows[0], rows[-1]
    if last["density_excess"] > 0.0 and first["density_excess"] > 0.0:
        rate = -float(np.log(last["density_excess"] / first["density_excess"])) \
            / (last["acoustic_time"] - first["acoustic_time"])
    else:
        rate = float("nan")
    print(f"{tag}: D/dx {arguments.resolution}, length {arguments.length:g}, delta {arguments.delta_coefficient:g}, "
          f"pressure term {arguments.pressure_term}, c0 {sound:g}, {count} fluid particles; density excess "
          f"{first['density_excess']:+.4e} -> {last['density_excess']:+.4e} over "
          f"{last['acoustic_time'] - first['acoustic_time']:.0f} h / c0; decay rate {rate:.3e} c0 / h", flush=True)
    common.write_json(common.LOGS / f"closed_{arguments.name}.json",
                      {"arguments": vars(arguments), "fluid": count, "decay_rate": rate, "samples": rows})
    return 0


if __name__ == "__main__":
    sys.exit(main())
