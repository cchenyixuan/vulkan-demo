"""
cavity_runner_entry.py - experiment/validation/cavity_runner.py with four additions that need no change of the
runner: it starts on a machine without git, a wall_boundary crossing run records the mode's diagnostics,
every run records the history of the fluid's mean density and pressure, and a run can start from a uniformly
shifted fluid density.

    python -m experiment.wall_crossing.cavity_runner_entry <cavity_runner arguments>

1. git. The runner records the repository state (git rev-parse / git status) in meta.json and segments.jsonl; on
   a deployed copy without git that call raises before the run starts. Here the runner's git_state falls back to
   the COMMIT file of the deployment (run_log.git_commit). With git present the runner's own function answers.

2. Diagnostics of wall_boundary crossing. The runner reads the solver's global status at every defrag boundary
   (frames drained) and at the end of a segment; for a crossing simulator that read also appends one line to
   <run-dir>/wall_crossing_status.jsonl:
       {"unix", "frame_stamp" (steps of this segment), "gradient_fallbacks" (cumulative count of fluid
        particles whose A_f fell back), "correction_fallbacks"}
   and, every POSITION_CHECK_INTERVAL-th read, the fluid's smallest wall distance from a position readback:
       "wall_distance_minimum", "below_floor_count", "outside_box_count", "fluid_count",
   and with a quadratic extension "extension_valid" / "extension_fallback": the fluid particles that hold a
   solved velocity gradient / fell back to the first-order rule in the last step before the read.
   The runner's own results are untouched (the hook returns the status it was asked for).

3. Field history (any wall mode). The runner reads every alive particle at each sample (every 0.2 time units)
   and at each snapshot (CachedStateReader.read: position, velocity, density, pressure, material in one staging
   copy) but keeps only the kinetic energy, the largest speed and the density range. Here that read also appends
   one line to <run-dir>/field_history.jsonl, over the alive fluid particles (no wall), float64 means:
       {"unix", "step", "time", "segment" (the heartbeat the runner wrote just before the read), "alive" (all
        particles), "fluid_particles", "density_mean", "density_minimum", "density_maximum" (the stored value
        plus the storage offset), "pressure_mean", "pressure_minimum", "pressure_maximum",
        "pressure_negative_fraction", "speed_maximum"}
   A step that is both a sample and a snapshot has two lines. The state the runner gets is the one it asked for.

5. Snapshots in extra windows (off unless asked for). The runner saves particle snapshots only in its last
   average_span time units. With SPH_EXTRA_SNAPSHOT_WINDOWS="t0:t1[,t0:t1...]" (cavity_run.py
   --extra-snapshot-windows) the state read of every sample whose step is a multiple of SPH_EXTRA_SNAPSHOT_STEPS
   (default 35000 = 5 samples of 7000 steps) and whose time lies in a window is also written to
   <run-dir>/snapshots_extra/t<step>.npz, in the runner's own snapshot format (positions, velocities,
   volumes = m / rho, material; float32 / uint8, alive particles). The runner's snapshots/ is not touched (a resume
   deletes snapshots after its checkpoint there, not here).

4. Shifted initial density (a control experiment, off unless asked for). With the environment variable
   WALL_CROSSING_INITIAL_DENSITY_OFFSET=<kg/m3> (cavity_run.py --initial-density-offset) the state a run starts
   from (SphSimulatorV7._build_initial_data, the bootstrap only: a resumed run starts from its checkpoint) has
   every FLUID particle's density at rho0 + offset and its pressure at the Tait value of that density; masses,
   walls and rho0 itself are untouched. A negative offset puts the whole fluid on the minus branch of the
   pressure term (p < 0). The offset is written to <run-dir>/initial_density_offset.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.validation import cavity_runner                 # noqa: E402
from experiment.wall_crossing.run_log import git_commit         # noqa: E402

POSITION_CHECK_INTERVAL = 20        # status reads between two position readbacks (20 x 1000 steps)

_runner_git_state = cavity_runner.git_state


def git_state_or_commit_file(solver: str = "v6") -> dict:
    try:
        state = _runner_git_state(solver)
        if state.get("head"):
            return state
    except OSError:
        pass
    commit = git_commit(REPOSITORY_ROOT)
    return {"head": commit.replace("+dirty", ""), "dirty": commit.endswith("+dirty"), "source": "COMMIT file"}


cavity_runner.git_state = git_state_or_commit_file


def _argument(name: str):
    arguments = sys.argv[1:]
    for index, value in enumerate(arguments):
        if value == name and index + 1 < len(arguments):
            return arguments[index + 1]
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
    return None


def install_wall_crossing_diagnostics(run_directory: pathlib.Path) -> None:
    """Wrap SphSimulatorV7.readback_global_status (see the module docstring, item 2)."""
    import numpy as np

    from experiment.v7.utils import simulator_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID
    from experiment.v7.utils.wall_crossing_v7 import fluid_distance_statistics

    original = simulator_v7.SphSimulatorV7.readback_global_status
    counters = {"reads": 0}
    path = run_directory / "wall_crossing_status.jsonl"

    def readback_global_status_recording(self):
        status = original(self)
        try:
            if not self._wall_crossing:
                return status
            record = {"unix": time.time(), "frame_stamp": int(status.get("frame_stamp", 0)),
                      "gradient_fallbacks": int(status.get("wall_crossing_gradient_fallback_count", 0)),
                      "correction_fallbacks": int(status.get("correction_fallback_count", 0))}
            if counters["reads"] % POSITION_CHECK_INTERVAL == 0:
                case = self.case
                raw = self.readback_buffers_batch(["position_voxel_id", "material"])
                capacity = case.capacities.total_pool_capacity()
                first = self.own_first_pid()
                rows = slice(first, first + case.capacities.own_pool_size)
                position = np.frombuffer(raw["position_voxel_id"], dtype=np.float32)[:capacity * 4] \
                    .reshape(capacity, 4)[rows]
                material = np.frombuffer(raw["material"], dtype=np.uint32)[:capacity][rows]
                kinds = np.asarray([entry.kind for entry in case.materials])
                fluid = (position[:, 3] > 0.5) & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
                radius = self.wall_crossing_particle_radius()
                statistics = fluid_distance_statistics(position[:, 0:3], fluid, case.numerics.wall_crossing, radius,
                                                       int(case.physics.dimension))
                record.update({"wall_distance_minimum": statistics["distance_minimum"],
                               "below_floor_count": statistics["below_floor_count"],
                               "outside_box_count": statistics["outside_box_count"],
                               "fluid_count": statistics["fluid_count"]})
            counters["reads"] += 1
            with open(path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
        except Exception as error:          # a diagnostic must never end a run
            print(f"[cavity_runner_entry] wall_crossing diagnostics skipped: {error!r}", flush=True)
        return status

    simulator_v7.SphSimulatorV7.readback_global_status = readback_global_status_recording


def install_field_history(run_directory: pathlib.Path) -> None:
    """Wrap cavity_runner.CachedStateReader.read (see the module docstring, item 3)."""
    import numpy as np

    from experiment.v7.utils.case_v7 import KIND_FLUID

    original = cavity_runner.CachedStateReader.read
    path = run_directory / "field_history.jsonl"
    heartbeat_path = run_directory / "heartbeat.json"

    def read_recording(self):
        state = original(self)
        try:
            # the staging copy the runner's read just filled
            count = self.count
            position = np.frombuffer(self.view, np.float32, 4 * count, self.offsets["position_voxel_id"]).reshape(count, 4)
            velocity = np.frombuffer(self.view, np.float32, 4 * count, self.offsets["velocity_mass"]).reshape(count, 4)
            density = np.frombuffer(self.view, np.float32, 2 * count, self.offsets["density_pressure"]).reshape(count, 2)
            material = np.frombuffer(self.view, np.uint32, count, self.offsets["material"])
            alive = (velocity[:, 3] > 0) & (position[:, 3] > 0.5)
            kinds = np.asarray([entry.kind for entry in self.sim.case.materials])
            fluid = alive & (kinds[np.minimum(material, kinds.size - 1)] == KIND_FLUID)
            true_density = density[fluid, 0].astype(np.float64) + float(self.sim.stored_density_offset())
            pressure = density[fluid, 1].astype(np.float64)
            speed_squared = (velocity[fluid, 0:3].astype(np.float64) ** 2).sum(axis=1)
            heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8")) if heartbeat_path.exists() else {}
            record = {"unix": time.time(), "step": heartbeat.get("step"), "time": heartbeat.get("time"),
                      "segment": heartbeat.get("segment"), "alive": int(alive.sum()),
                      "fluid_particles": int(fluid.sum()),
                      "density_mean": float(true_density.mean()), "density_minimum": float(true_density.min()),
                      "density_maximum": float(true_density.max()),
                      "pressure_mean": float(pressure.mean()), "pressure_minimum": float(pressure.min()),
                      "pressure_maximum": float(pressure.max()),
                      "pressure_negative_fraction": float((pressure < 0.0).mean()),
                      "speed_maximum": float(np.sqrt(speed_squared.max()))}
            with open(path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
        except Exception as error:          # a diagnostic must never end a run
            print(f"[cavity_runner_entry] field history skipped: {error!r}", flush=True)
        return state

    cavity_runner.CachedStateReader.read = read_recording


def install_extra_snapshots(run_directory: pathlib.Path, windows: list, steps: int) -> None:
    """Wrap cavity_runner.CachedStateReader.read once more (see the module docstring, item 5)."""
    import os

    import numpy as np

    original = cavity_runner.CachedStateReader.read
    heartbeat_path = run_directory / "heartbeat.json"
    directory = run_directory / "snapshots_extra"
    directory.mkdir(parents=True, exist_ok=True)

    def read_saving(self):
        state = original(self)
        try:
            heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8")) if heartbeat_path.exists() else {}
            step, instant = heartbeat.get("step"), heartbeat.get("time")
            if step is None or instant is None or int(step) % steps != 0 \
                    or not any(first <= float(instant) <= last for first, last in windows):
                return state
            path = directory / f"t{int(step):010d}.npz"
            if path.exists():
                return state
            temporary = directory / f"t{int(step):010d}.partial.npz"
            np.savez(temporary, positions=state["positions"].astype(np.float32),
                     velocities=state["velocities"].astype(np.float32),
                     volumes=(state["mass"] / state["density"]).astype(np.float32),
                     material=state["material"].astype(np.uint8))
            os.replace(temporary, path)
        except Exception as error:          # a diagnostic must never end a run
            print(f"[cavity_runner_entry] extra snapshot skipped: {error!r}", flush=True)
        return state

    cavity_runner.CachedStateReader.read = read_saving


INITIAL_DENSITY_OFFSET_VARIABLE = "WALL_CROSSING_INITIAL_DENSITY_OFFSET"


def install_initial_density_offset(run_directory: pathlib.Path, offset: float) -> None:
    """Wrap SphSimulatorV7._build_initial_data (see the module docstring, item 4)."""
    import numpy as np

    from experiment.v7.utils import simulator_v7
    from experiment.v7.utils.case_v7 import KIND_FLUID

    original = simulator_v7.SphSimulatorV7._build_initial_data

    def build_initial_data_with_offset(self):
        data = original(self)
        case = self.case
        capacity = case.capacities.total_pool_capacity()
        first = self.own_first_pid()
        count = case.initial.positions.shape[0]
        density_pressure = np.frombuffer(data["density_pressure"], dtype=np.float32).reshape(capacity, 2).copy()
        group = np.asarray(case.initial.material_group[:count], dtype=np.int64)
        power = float(case.physics.power_parameter)
        stored_offset = float(self.stored_density_offset())
        shifted = 0
        for group_index, material in enumerate(case.materials):
            if material.kind != KIND_FLUID:
                continue
            rows = first + np.flatnonzero(group == group_index)
            density = float(material.rest_density) + offset
            density_pressure[rows, 0] = np.float32(density - stored_offset)
            # the pressure of the density the buffer holds (float32), by the Tait EOS
            held = float(np.float32(density - stored_offset)) + stored_offset
            density_pressure[rows, 1] = np.float32(
                float(material.eos_constant) * ((held / float(material.rest_density)) ** power - 1.0))
            shifted += int(rows.size)
        data["density_pressure"] = density_pressure.tobytes()
        record = {"unix": time.time(), "initial_density_offset": offset, "fluid_particles_shifted": shifted}
        (run_directory / "initial_density_offset.json").write_text(json.dumps(record), encoding="utf-8")
        print(f"[cavity_runner_entry] initial fluid density shifted by {offset:+g} kg/m3 "
              f"({shifted:,} particles; pressure by the Tait EOS)", flush=True)
        return data

    simulator_v7.SphSimulatorV7._build_initial_data = build_initial_data_with_offset


if __name__ == "__main__":
    import os
    if _argument("--solver") == "v7" and _argument("--run-dir"):
        if float(os.environ.get(INITIAL_DENSITY_OFFSET_VARIABLE, "0") or 0.0) != 0.0:
            pathlib.Path(_argument("--run-dir")).resolve().mkdir(parents=True, exist_ok=True)
            install_initial_density_offset(pathlib.Path(_argument("--run-dir")).resolve(),
                                           float(os.environ[INITIAL_DENSITY_OFFSET_VARIABLE]))
        # numerics.volume_constraint: every update's time, theta and rate go to the run directory (the solver
        # appends; a case without the constraint writes nothing)
        pathlib.Path(_argument("--run-dir")).resolve().mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("SPH_VOLUME_CONSTRAINT_LOG",
                              str(pathlib.Path(_argument("--run-dir")).resolve() / "volume_constraint.jsonl"))
        install_wall_crossing_diagnostics(pathlib.Path(_argument("--run-dir")).resolve())
        install_field_history(pathlib.Path(_argument("--run-dir")).resolve())
        # 6. round 2 of claude/general_geometry_report.md, section 2 (SPH_NONFINITE_CHECK_STEPS = N > 0): every N steps
        # a check for non-finite values and lost particles, the general geometry's pair counters
        # (experiment/wall_crossing/nonfinite_check.py)
        from experiment.wall_crossing import nonfinite_check
        if nonfinite_check.cadence_from_environment() > 0:
            run_directory = pathlib.Path(_argument("--run-dir")).resolve()

            def segment_start_step(orchestrator) -> int:
                """The step the runner resumes from: the newest checkpoint of the manifest (the runner's choice
                when every listed file is readable), or 0."""
                manifest = run_directory / "checkpoints" / "manifest.jsonl"
                if "--resume" not in sys.argv or not manifest.exists():
                    return 0
                entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
                present = [entry for entry in entries if (manifest.parent / entry["file"]).exists()]
                return int(present[-1]["step"]) if present else 0

            nonfinite_check.install(run_directory, nonfinite_check.cadence_from_environment(), segment_start_step)
        if os.environ.get("SPH_EXTRA_SNAPSHOT_WINDOWS"):
            extra_windows = [tuple(float(value) for value in item.split(":"))
                             for item in os.environ["SPH_EXTRA_SNAPSHOT_WINDOWS"].split(",") if item.strip()]
            install_extra_snapshots(pathlib.Path(_argument("--run-dir")).resolve(), extra_windows,
                                    int(os.environ.get("SPH_EXTRA_SNAPSHOT_STEPS", "35000")))
    sys.exit(cavity_runner.main())
