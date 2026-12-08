"""
spherical_couette_trace.py - the step-by-step read-back of one fluid particle and its neighbourhood in a spherical
Couette run (fast-particle brief 2026-12-08, part 3). Used by spherical_couette.py run --trace-steps (default off).

The run loop calls on_check after EVERY step (chain_runner.run_chain check_cadence = 1: the orchestrator drains the
frames in flight first, as at a defrag boundary; the kernels and their order do not change). While no trace is armed
on_check returns at once. A trace is armed at a sample (a defrag boundary) by consider(): when the largest meridional
speed of the fluid exceeds the trigger, the particle that has it becomes the target. From the next step on, for
`steps` steps, on_check reads the pool's buffers and keeps every alive fluid row within `radius` of the target:

    position_voxel_id, velocity_mass      x_{n+1}, v_{n+1/2} (predict: v += a_n dt, x += v dt + shift_n), mass
    density_pressure                      rho_{n+1}, P_{n+1} (the stored density + the storage offset, float64)
    acceleration, shift                   a_{n+1}, shift_{n+1}: force's result on the state above (the next kick)
    correction_inverse                    the six stored entries of L_i (+ 2)
    density_gradient_kernel_sum           (grad rho, kernel sum)
    wall_crossing_fluid_inverse           A_f^-1 (when the build has it)
    density_pressure_scratch              the pass's scratch

The target is found by position at the first traced step (the defrag of the arming sample permutes the rows) and by
its row afterwards (K = 1: a row keeps its particle between two defrags; checked by position every step). A trace
never spans a defrag: `steps` must be below the cadence. Output: <run>/trace_event<k>.npz.
"""

from __future__ import annotations

import pathlib

import numpy as np

TRACE_BUFFERS = ("position_voxel_id", "velocity_mass", "density_pressure", "material", "acceleration", "shift",
                 "correction_inverse", "density_gradient_kernel_sum", "density_pressure_scratch",
                 "wall_crossing_fluid_inverse")
WIDTHS = {"position_voxel_id": 4, "velocity_mass": 4, "density_pressure": 2, "acceleration": 4, "shift": 4,
          "correction_inverse": 8, "density_gradient_kernel_sum": 4, "density_pressure_scratch": 2,
          "wall_crossing_fluid_inverse": 8}


class Tracer:
    def __init__(self, out: pathlib.Path, timestep: float, spacing: float, support: float, steps: int, trigger: float,
                 events: int, cadence: int, gap_samples: int = 3, radius_supports: float = 2.0):
        if steps >= cadence:
            raise ValueError(f"--trace-steps {steps} must be below the defrag cadence {cadence}")
        self.out, self.timestep, self.spacing, self.support = out, timestep, spacing, support
        self.steps, self.trigger, self.events, self.gap = int(steps), float(trigger), int(events), int(gap_samples)
        self.radius = radius_supports * support
        self.done = 0
        self.armed = None             # {"step", "position", "velocity", ...} while a trace runs
        self.records: list = []
        self.last_sample = None
        self.sample_index = 0
        self.summaries: list = []

    # -- at a sample
    def consider(self, step: int, positions: np.ndarray, velocities: np.ndarray, meridional: np.ndarray) -> None:
        self.sample_index += 1
        if self.armed is not None or self.done >= self.events:
            return
        if self.last_sample is not None and self.sample_index - self.last_sample < self.gap:
            return
        fastest = int(np.argmax(meridional))
        if float(meridional[fastest]) <= self.trigger:
            return
        self.armed = {"step": int(step), "position": positions[fastest].copy(), "velocity": velocities[fastest].copy(),
                      "meridional": float(meridional[fastest]), "row": None}
        self.records = []
        self.last_sample = self.sample_index
        print(f"[trace] armed at step {step}: meridional speed {meridional[fastest]:.4f} m/s at "
              f"{np.round(positions[fastest], 5).tolist()}", flush=True)

    # -- after every step
    def on_check(self, step: int, simulators: list, slab_cases: list) -> None:
        armed = self.armed
        if armed is None or step <= armed["step"]:
            return
        if len(simulators) != 1:
            raise RuntimeError("the trace reads one slab (K = 1)")
        simulator, case = simulators[0], slab_cases[0]
        names = [name for name in TRACE_BUFFERS if name in simulator.buffers]
        raw = simulator.readback_buffers_batch(names, density="stored")
        capacity = case.capacities.total_pool_capacity()
        first = simulator.own_first_pid()
        rows = slice(first, first + case.capacities.own_pool_size)
        arrays = {}
        for name in names:
            if name == "material":
                arrays[name] = np.frombuffer(raw[name], dtype=np.uint32)[:capacity][rows]
            else:
                width = WIDTHS[name]
                arrays[name] = np.frombuffer(raw[name], dtype=np.float32)[:capacity * width].reshape(capacity, width)[rows]
        position, velocity = arrays["position_voxel_id"], arrays["velocity_mass"]
        alive = (velocity[:, 3] > 0.0) & (position[:, 3] > 0.5)
        if armed["row"] is None:
            predicted = armed["position"] + armed["velocity"] * self.timestep * (step - armed["step"])
            distance = np.where(alive, np.linalg.norm(position[:, :3].astype(np.float64) - predicted, axis=1), np.inf)
            armed["row"] = int(np.argmin(distance))
            armed["match_distance_over_dx"] = float(distance[armed["row"]] / self.spacing)
            armed["last"] = position[armed["row"], :3].astype(np.float64)
        row = armed["row"]
        here = position[row, :3].astype(np.float64)
        moved = float(np.linalg.norm(here - armed["last"]) / self.spacing)
        if moved > 0.25 or not alive[row]:
            raise RuntimeError(f"trace: the row {row} moved {moved:.3f} dx in one step (step {step})")
        armed["last"] = here
        near = alive & (np.linalg.norm(position[:, :3].astype(np.float64) - here, axis=1) < self.radius)
        chosen = np.flatnonzero(near)
        record = {"step": step, "rows": chosen.astype(np.int64), "target": int(np.flatnonzero(chosen == row)[0])}
        for name in names:
            record[name] = arrays[name][chosen].copy()
        record["density"] = arrays["density_pressure"][chosen, 0].astype(np.float64) + float(simulator.stored_density_offset())
        self.records.append(record)
        if len(self.records) >= self.steps:
            self._save()

    def _save(self) -> None:
        armed = self.armed
        path = self.out / f"trace_event{self.done:02d}.npz"
        payload = {"steps": np.array([record["step"] for record in self.records]),
                   "targets": np.array([record["target"] for record in self.records]),
                   "armed_step": np.array(armed["step"]), "armed_position": armed["position"],
                   "armed_velocity": armed["velocity"], "armed_meridional": np.array(armed["meridional"]),
                   "match_distance_over_dx": np.array(armed["match_distance_over_dx"]),
                   "timestep": np.array(self.timestep), "spacing": np.array(self.spacing),
                   "support": np.array(self.support), "radius": np.array(self.radius)}
        for index, record in enumerate(self.records):
            for name, value in record.items():
                if name not in ("step", "target"):
                    payload[f"{name}_{index:03d}"] = value
        np.savez_compressed(path, **payload)
        self.summaries.append({"event": self.done, "armed_step": armed["step"], "steps": len(self.records),
                               "meridional_at_arming": armed["meridional"],
                               "match_distance_over_dx": armed["match_distance_over_dx"], "file": path.name})
        print(f"[trace] event {self.done}: {len(self.records)} steps from {self.records[0]['step']} -> {path}", flush=True)
        self.done += 1
        self.armed = None
        self.records = []
