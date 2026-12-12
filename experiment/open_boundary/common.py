"""
common.py - what the tests of the open surfaces share (claude/open_boundary_design.md, section 7): reading the fluid
and the nodes of a state, the counters, the run with samples.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

LOGS = REPOSITORY_ROOT / "logs" / "open_boundary"
CASES = REPOSITORY_ROOT / "cases" / "open_boundary"
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}
DENSITY = 1000.0


def read_particles(simulators: list, micropolar: bool = False) -> dict:
    """The alive own particles of every slab, split into the fluid and the nodes (material group of the open
    boundary): positions, velocities, densities (true density), pressures, and spin for a micropolar case."""
    open_boundary = simulators[0].case.open_boundary
    names = ["position_voxel_id", "velocity_mass", "density_pressure", "material"] \
        + (["angular_velocity"] if micropolar else [])
    parts = {key: [] for key in ("positions", "velocities", "densities", "pressures", "groups", "spin")}
    for simulator in simulators:
        raw = simulator.readback_buffers_batch(names, density="stored")
        offset = float(simulator.stored_density_offset())
        capacity = simulator.case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + simulator.case.capacities.own_pool_size)
        position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
        density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
        group = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        parts["positions"].append(position[alive, :3].astype(np.float64))
        parts["velocities"].append(velocity[alive, :3].astype(np.float64))
        parts["densities"].append(density[alive, 0].astype(np.float64) + offset)
        parts["pressures"].append(density[alive, 1].astype(np.float64))
        parts["groups"].append(group[alive].copy())
        if micropolar:
            spin = np.frombuffer(raw["angular_velocity"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
            parts["spin"].append(spin[alive, :3].astype(np.float64))
    merged = {key: np.concatenate(values) for key, values in parts.items() if values}
    node = merged["groups"] == (open_boundary.node_group if open_boundary is not None else -1)
    out = {"fluid": {key: values[~node] for key, values in merged.items()},
           "nodes": {key: values[node] for key, values in merged.items()}}
    return out


def solver_status(simulators: list) -> dict:
    statuses = [simulator.readback_global_status() for simulator in simulators]
    return {"overflow": int(sum(value for status in statuses for key, value in status.items()
                                if key.startswith("overflow_"))),
            "correction_fallbacks": int(sum(status["correction_fallback_count"] for status in statuses)),
            "gradient_fallbacks": int(sum(status.get("wall_crossing_gradient_fallback_count", 0)
                                          for status in statuses))}


def run_open_case(case, devices: list, total_steps: int, sample_steps: int, on_sample, tag: str,
                  pool_safety: float = 1.6, any_device: bool = False, restart=None) -> dict:
    """run_chain on a case with open surfaces: the pool takes the nodes and the births between two defrags. restart:
    run_chain's restart dict (the case then carries the saved site state, open_boundary_v7.with_open_boundary)."""
    os.environ["V7_DELTA_DENSITY"] = "1"
    from experiment.wall_crossing.chain_runner import run_chain
    return run_chain(case, devices, total_steps, sample_steps, on_sample,
                     expected_uuids=None if any_device else [UUIDS[device] for device in devices],
                     pool_safety=pool_safety, application_name=tag, restart=restart)


def write_json(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8", newline="\n")


class Clock:
    def __init__(self) -> None:
        self.began = time.perf_counter()

    def rate(self, steps: int) -> float:
        return steps / max(time.perf_counter() - self.began, 1e-9)
