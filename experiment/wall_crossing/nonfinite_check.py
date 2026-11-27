"""
nonfinite_check.py - round 2 of claude/general_geometry_report.md, section 2: every N steps (default 100) a check of
the fluid state for non-finite values and lost particles, and the general geometry's pair counters (wall_boundary.glsl,
spec const 145) into the log. Installed by cavity_runner_entry.py and box_run.py when SPH_NONFINITE_CHECK_STEPS is set
(> 0); nothing else of the run changes (the check drains the frames in flight first, as a defrag boundary does).

What it does at every check (frame n of the segment; step = the segment's start step + n):
  - reads every slab's own rows (position + voxel id, velocity + mass, density + pressure, material); alive = voxel id
    not dead and mass > 0;
  - a row is bad when an alive row has a non-finite position, velocity, density or pressure; the alive count must
    stay the count of the first check (a drop = lost particles);
  - with the general geometry: the pair counters since the last check (simulator_v7.readback_wall_crossing_pair_counters,
    zeroed by the read) -> <run>/pair_counters.jsonl: {"step", "steps", "solid_side_pairs", "floor_pairs",
    "largest_factor", "pairs"} (sums over the steps since the last check; largest_factor = the largest
    1 + d / max(phi, floor) of those steps);
  - keeps the state as the last good one.
On a bad check: <run>/nonfinite/step<step>.npz (the last good state and the bad one: positions, velocities, densities,
pressures, materials of every own row; the bad rows) and step<step>.json (the bad rows; the first of them - the bad
particle that was deepest in the wall at the last good check, sigma = the smallest signed distance to the
primitives - with its state at both checks, its fluid neighbours within h at the last good check and every wall pair
within h with phi_k, d_k, s_k of each primitive of the wall, k*, the coefficient 1 + d / max(phi, floor) and x_c by the
shader's formula in float64), then raises NonfiniteState (the cavity runner records it and stops with exit code 3).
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

VARIABLE = "SPH_NONFINITE_CHECK_STEPS"
DUMP_PARTICLES = 200          # bad rows described in the json at most


try:                                   # the cavity runner stops on its InvariantViolation with exit code 3 (no retry)
    from experiment.validation.cavity_runner import InvariantViolation as _Base
except Exception:                      # pragma: no cover
    _Base = RuntimeError


class NonfiniteState(_Base):
    pass


def cadence_from_environment() -> int:
    try:
        return max(0, int(os.environ.get(VARIABLE, "0") or 0))
    except ValueError:
        return 0


def _own_state(sim) -> dict:
    case = sim.case
    raw = sim.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure", "material"])
    capacity = case.capacities.total_pool_capacity()
    first = sim.own_first_pid()
    rows = slice(first, first + case.capacities.own_pool_size)
    position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
    velocity = np.frombuffer(raw["velocity_mass"], dtype=np.float32)[:capacity * 4].reshape(capacity, 4)[rows]
    density = np.frombuffer(raw["density_pressure"], dtype=np.float32)[:capacity * 2].reshape(capacity, 2)[rows]
    material = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
    voxel = position[:, 3]
    alive = (velocity[:, 3] > 0.0) & (voxel > 0.5) & (voxel < 4.0e9)
    return {"positions": position[:, 0:3].copy(), "voxel": voxel.copy(), "velocities": velocity[:, 0:3].copy(),
            "masses": velocity[:, 3].copy(), "densities": density[:, 0].copy(), "pressures": density[:, 1].copy(),
            "materials": material.copy(), "alive": alive}


def _primitive_of_row(row: np.ndarray):
    """A wall_geometry_v7.Primitive from a row of the GPU primitive table (the junction copies included)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    word = int(np.array([row[3]], dtype=np.float32).view(np.uint32)[0])
    return geometry_module.Primitive(kind=word & 3, point=tuple(float(value) for value in row[4:7]),
                                     direction=tuple(float(value) for value in row[0:3]), radius=float(row[7]),
                                     fluid_outside=bool(word & 4), body=(word >> 8) & 127)


def pair_table(planes: np.ndarray, fluid_position: np.ndarray, wall_positions: np.ndarray, packed_ids: np.ndarray,
               distance_floor: float) -> list:
    """Every wall pair of one fluid particle by the shader's general formula (round 2), float64."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    from experiment.v7.utils.wall_store_v7 import WALL_STORE_PLANE_ID_NONE, unpack_plane_ids
    ids = unpack_plane_ids(np.asarray(packed_ids))
    out = []
    for wall_index in range(wall_positions.shape[0]):
        start = np.asarray(fluid_position, dtype=np.float64)[None, :]
        segment = np.asarray(wall_positions[wall_index], dtype=np.float64)[None, :] - start
        primitives = []
        best = None
        for primitive_id in ids[wall_index]:
            if int(primitive_id) == WALL_STORE_PLANE_ID_NONE:
                break
            primitive = _primitive_of_row(planes[int(primitive_id)])
            phi, depth = geometry_module.primitive_distances(primitive, start, segment)
            phi, depth = float(phi[0]), float(depth[0])
            clamped = max(phi, distance_floor)
            selection = clamped / (clamped + max(depth, 0.0))
            primitives.append({"primitive": int(primitive_id), "phi": phi, "d": depth, "s": selection})
            if best is None or selection < best["s"]:
                best = primitives[-1]
        factor = 1.0 + max(best["d"], 0.0) / max(best["phi"], distance_floor)
        crossing = start[0] + min(best["s"], 1.0) * segment[0]
        out.append({"wall_position": [float(value) for value in wall_positions[wall_index]],
                    "distance": float(np.linalg.norm(segment)), "primitives": primitives,
                    "k_star": best["primitive"], "coefficient": factor,
                    "x_c": [float(value) for value in crossing]})
    return out


class Checker:
    """on_check(frame) for ChainOrchestratorV7.run_pipelined (see the module docstring)."""

    def __init__(self, orchestrator, run_directory: pathlib.Path, start_step: int):
        self.orchestrator = orchestrator
        self.run_directory = run_directory
        self.start_step = int(start_step)
        self.last_good = None
        self.last_step = None
        self.expected_alive = None
        self.counter_path = run_directory / "pair_counters.jsonl"

    def __call__(self, frame: int) -> None:
        step = self.start_step + int(frame)
        states = [_own_state(sim) for sim in self.orchestrator.sims]
        alive = sum(int(state["alive"].sum()) for state in states)
        bad_rows = []
        for slab, state in enumerate(states):
            values = np.concatenate([state["positions"], state["velocities"], state["densities"][:, None],
                                     state["pressures"][:, None]], axis=1)
            bad = state["alive"] & ~np.isfinite(values).all(axis=1)
            bad_rows.append(np.flatnonzero(bad))
        counters = []
        for sim in self.orchestrator.sims:
            reader = getattr(sim, "readback_wall_crossing_pair_counters", None)
            values = reader() if reader is not None and getattr(sim, "_wall_crossing", False) else {}
            if values:
                counters.append(values)
        if counters:
            record = {"unix": time.time(), "step": step,
                      "steps": step - (self.last_step if self.last_step is not None else self.start_step),
                      "solid_side_pairs": sum(item["solid_side_pairs"] for item in counters),
                      "floor_pairs": sum(item["floor_pairs"] for item in counters),
                      "largest_factor": max(item["largest_factor"] for item in counters),
                      "pairs": sum(item["pairs"] for item in counters)}
            with open(self.counter_path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
        if self.expected_alive is None:
            self.expected_alive = alive
        lost = alive < self.expected_alive
        if any(rows.size for rows in bad_rows) or lost:
            self.dump(step, states, bad_rows, alive)
            raise NonfiniteState(f"non-finite state or lost particles at step {step}: "
                                 f"{sum(rows.size for rows in bad_rows)} non-finite rows, alive {alive} "
                                 f"(expected {self.expected_alive}); see {self.run_directory / 'nonfinite'}")
        self.last_good = (step, states)
        self.last_step = step

    def dump(self, step: int, states: list, bad_rows: list, alive: int) -> None:
        directory = self.run_directory / "nonfinite"
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for slab, state in enumerate(states):
            for name, values in state.items():
                arrays[f"bad_{slab}_{name}"] = values
            arrays[f"bad_rows_{slab}"] = bad_rows[slab]
        description = {"step": step, "alive": alive, "expected_alive": self.expected_alive,
                       "bad_rows": [rows[:DUMP_PARTICLES].tolist() for rows in bad_rows],
                       "last_good_step": None if self.last_good is None else self.last_good[0]}
        if self.last_good is not None:
            good_step, good_states = self.last_good
            for slab, state in enumerate(good_states):
                for name, values in state.items():
                    arrays[f"good_{slab}_{name}"] = values
            try:
                description.update(self.describe(good_states, states, bad_rows))
            except Exception as error:           # the dump must not hide the stop
                description["describe_error"] = repr(error)
        np.savez_compressed(directory / f"step{step:010d}.npz", **arrays)
        (directory / f"step{step:010d}.json").write_text(json.dumps(description, indent=1), encoding="utf-8")

    def describe(self, good_states: list, bad_states: list, bad_rows: list) -> dict:
        """The first bad particle (deepest in the wall at the last good check) and its neighbourhood then."""
        from experiment.v7.utils import wall_geometry_v7 as geometry_module
        sim = self.orchestrator.sims[0]
        case = sim.case
        settings = case.numerics.wall_crossing
        geometry = getattr(settings, "geometry", None) if settings is not None else None
        support = float(case.physics.smoothing_length)
        candidates = []
        for slab, rows in enumerate(bad_rows):
            for row in rows:
                position = good_states[slab]["positions"][row].astype(np.float64)
                sigma = (float(geometry_module.minimum_primitive_distance(geometry, position[None, :])[0])
                         if hasattr(geometry, "primitives") and np.isfinite(position).all() else float("nan"))
                candidates.append((sigma, slab, int(row)))
        if not candidates:
            return {"first": None, "note": "no non-finite row (particles lost)"}
        candidates.sort(key=lambda item: (np.inf if np.isnan(item[0]) else item[0]))
        sigma, slab, row = candidates[0]
        good = good_states[slab]
        bad = bad_states[slab]
        position = good["positions"][row].astype(np.float64)
        first = {"slab": slab, "row": row, "sigma_at_last_good": sigma,
                 "last_good": {name: np.asarray(good[name][row]).tolist() for name in
                               ("positions", "velocities", "densities", "pressures", "materials")},
                 "bad": {name: np.asarray(bad[name][row]).tolist() for name in
                         ("positions", "velocities", "densities", "pressures", "materials")}}
        alive = good["alive"]
        distance = np.linalg.norm(good["positions"].astype(np.float64) - position, axis=1)
        near = np.flatnonzero(alive & (distance < support))
        neighbours = []
        for other in near[:400]:
            other_position = good["positions"][other].astype(np.float64)
            neighbours.append({"row": int(other), "distance": float(distance[other]),
                               "position": other_position.tolist(),
                               "velocity": good["velocities"][other].astype(np.float64).tolist(),
                               "density": float(good["densities"][other]), "pressure": float(good["pressures"][other]),
                               "sigma": (float(geometry_module.minimum_primitive_distance(
                                   geometry, other_position[None, :])[0]) if hasattr(geometry, "primitives")
                                   else None),
                               "bad_now": bool(other in set(bad_rows[slab].tolist()))})
        first["fluid_neighbours"] = neighbours
        source = getattr(case, "wall_source", None)
        if source is not None and hasattr(geometry, "primitives"):
            walls = source.positions.astype(np.float64)
            wall_distance = np.linalg.norm(walls - position, axis=1)
            within = np.flatnonzero(wall_distance < support)
            floor = float(settings.distance_floor(sim.wall_crossing_particle_radius()))
            first["wall_pairs"] = pair_table(source.planes, position, walls[within], source.plane_ids[within], floor)
            first["distance_floor"] = floor
            first["coefficient_bound"] = 1.0 + support / floor
        return {"first": first, "bad_count": int(sum(rows.size for rows in bad_rows)),
                "bad_sigma_at_last_good": [[item[0], item[1], item[2]] for item in candidates[:DUMP_PARTICLES]]}


def install(run_directory: pathlib.Path, cadence: int, start_step_of=None) -> None:
    """Wrap ChainOrchestratorV7.run_pipelined: every `cadence` frames a Checker call (frames drained first).
    start_step_of(orchestrator) gives the segment's first step (default 0)."""
    from experiment.v7.utils import orchestrator_v7

    original = orchestrator_v7.ChainOrchestratorV7.run_pipelined
    if getattr(original, "_nonfinite_wrapped", False):
        return

    def run_pipelined_checked(self, max_steps, **keywords):
        start = int(start_step_of(self)) if start_step_of is not None else 0
        keywords.setdefault("check_cadence", cadence)
        keywords.setdefault("on_check", Checker(self, run_directory, start))
        print(f"[nonfinite_check] every {cadence} steps: non-finite state, lost particles, pair counters "
              f"(-> {run_directory})", flush=True)
        return original(self, max_steps, **keywords)

    run_pipelined_checked._nonfinite_wrapped = True
    orchestrator_v7.ChainOrchestratorV7.run_pipelined = run_pipelined_checked
