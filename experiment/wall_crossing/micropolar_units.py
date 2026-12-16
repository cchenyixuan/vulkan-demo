"""
micropolar_units.py - the checks of the micropolar terms on wall_boundary crossing (claude/micropolar_crossing_report.md,
round 1; shaders/micropolar.glsl).

    newtonian-limit   T1: the MICROPOLAR builds with nu_t = -nu (c = 0) against the Newtonian builds, the same case, the
                      same steps, one card and two: positions, velocities, densities bit for bit.
    operators         T2: the operators beside a wall on the production kernels (the bootstrap's force pass):
                      (a) a rigid rotation of the fluid with every body turning at the same rate: curl v = 2 Omega at
                          every fluid particle; (b) a linear field of w with the walls taking its value at the
                          crossing point (the test path, V7_MICROPOLAR_TEST_WALL_FIELD): curl w = its analytic value,
                          lap w = 0.

Writes claude/micropolar_crossing/<name>.json. The micropolar case of a test is the loaded Newtonian case with
physics.micropolar switched on in memory (the case files stay as they are).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_chapter as chapter                            # noqa: E402

OUT = REPOSITORY_ROOT / "claude" / "micropolar_crossing"
# numerics.epsilon_squared_factor of every case a check loads (main sets it from --epsilon-squared-factor; None: the
# case files' own, as in round 1)
EPSILON_SQUARED_FACTOR = None


def load_case(path):
    """load_case_v7 with the checks' epsilon."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    case = load_case_v7(path)
    if EPSILON_SQUARED_FACTOR is not None:
        case = chapter.with_epsilon_squared_factor(case, EPSILON_SQUARED_FACTOR)
    return case
CASES = {
    "n250": "cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml",
    "n250_half_spaces": "cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml",
    "couette_r10": "cases/general_geometry/taylor_couette_2d_r10/case.yaml",
    "n50_3d": "cases/cavity3d_re1000_n50_hdx4_crossing/case.yaml",
    "n50_3d_half_spaces": "cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml",
}
UUIDS = {0: "fb83f0dafd9e1d38dc05e7ae643e22a8", 1: "ae137c668a40f5acaab90a83f7cda175"}


def with_micropolar(case, coupling_ratio: float, length_over_spacing: float, readout_bodies: int = 0,
                    wall_rule: str = "body"):
    """The case with the micropolar terms on: c = coupling_ratio nu, the length l = length_over_spacing dx,
    xi = l^2 c (2 nu - c) / nu (0 when c = 0: then xi = nu l^2, so that the angular diffusion still runs),
    Theta = l^2. wall_rule free: physics.micropolar.wall_micro_rotation free with xi = 0 (Theta stays l^2)."""
    from experiment.v7.utils.case_v7 import KIND_FLUID
    spacing = 2.0 * next(material.radius for material in case.materials if material.kind == KIND_FLUID)
    length = length_over_spacing * spacing
    materials = []
    for material in case.materials:
        if material.kind == KIND_FLUID:
            coupling = coupling_ratio * material.viscosity
            rotation = (length ** 2 * coupling * (2.0 * material.viscosity - coupling) / material.viscosity
                        if coupling > 0.0 else material.viscosity * length ** 2)
            material = dataclasses.replace(material, viscosity_transfer=coupling - material.viscosity,
                                           viscosity_rotation=0.0 if wall_rule == "free" else rotation)
        materials.append(material)
    physics = dataclasses.replace(case.physics, micropolar_enabled=True, micro_inertia=length ** 2,
                                  micropolar_readout_bodies=readout_bodies,
                                  micropolar_wall_micro_rotation=wall_rule)
    return dataclasses.replace(case, physics=physics, materials=materials)


def final_state(case, devices: list, steps: int) -> dict:
    """Run steps steps from rest and return the alive own rows of every slab, sorted by position."""
    from experiment.validation.cavity_runner import read_restart_state
    from experiment.wall_crossing.chain_runner import run_chain
    captured = {}

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        if step != steps:
            return
        parts = [read_restart_state(simulator) for simulator in simulators]
        captured.update({name: np.concatenate([part[name] for part in parts]) for name in parts[0]})

    run_chain(case, devices, steps, steps, on_sample, expected_uuids=[UUIDS[device] for device in devices],
              application_name="micropolar_units")
    position = captured["position_voxel_id"][:, :3]
    order = np.lexsort((position[:, 2], position[:, 1], position[:, 0]))
    return {name: values[order] for name, values in captured.items()}


def command_newtonian_limit(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    results = []
    for label in arguments.labels.split(","):
        base = load_case(REPOSITORY_ROOT / CASES[label])
        cadence = int(base.numerics.defrag_cadence)
        steps = int(math.ceil(arguments.steps / cadence)) * cadence if cadence <= arguments.steps else cadence
        if cadence > arguments.steps:
            # a defrag inside the run (it permutes w with the pool) and the sample at the end
            base = dataclasses.replace(base, numerics=dataclasses.replace(base.numerics,
                                                                           defrag_cadence=arguments.steps // 2))
            steps = arguments.steps
        micropolar = with_micropolar(base, 0.0, arguments.length)
        for devices in ([1], [0, 1]):
            newtonian_state = final_state(base, devices, steps)
            micropolar_state = final_state(micropolar, devices, steps)
            row = {"case": label, "devices": len(devices), "steps": steps,
                   "particles": int(newtonian_state["position_voxel_id"].shape[0])}
            # the rows are paired by position order; when the two runs differ at all that order can differ, so the
            # size of the difference is also measured with every particle paired to the nearest one of the other run
            from scipy.spatial import cKDTree
            reference = newtonian_state["position_voxel_id"][:, :3].astype(np.float64)
            other = micropolar_state["position_voxel_id"][:, :3].astype(np.float64)
            distance, nearest = cKDTree(other).query(reference)
            row["nearest_position_distance_largest"] = float(distance.max())
            row["nearest_velocity_difference_largest"] = float(np.abs(
                newtonian_state["velocity_mass"][:, :3].astype(np.float64)
                - micropolar_state["velocity_mass"][nearest, :3].astype(np.float64)).max())
            row["nearest_density_difference_largest"] = float(np.abs(
                newtonian_state["density_pressure"][:, 0].astype(np.float64)
                - micropolar_state["density_pressure"][nearest, 0].astype(np.float64)).max())
            row["velocity_largest"] = float(np.abs(newtonian_state["velocity_mass"][:, :3]).max())
            for field, columns in (("position_voxel_id", slice(0, 3)), ("velocity_mass", slice(0, 3)),
                                   ("density_pressure", slice(0, 1)), ("acceleration", slice(0, 3)),
                                   ("shift", slice(0, 3))):
                first = np.ascontiguousarray(newtonian_state[field][:, columns])
                second = np.ascontiguousarray(micropolar_state[field][:, columns])
                same_shape = first.shape == second.shape
                different = int((first.view(np.uint32) != second.view(np.uint32)).any(axis=1).sum()) if same_shape \
                    else -1
                largest = float(np.abs(first.astype(np.float64) - second.astype(np.float64)).max()) if same_shape \
                    else float("nan")
                row[f"{field}_rows_different"] = different
                row[f"{field}_largest_difference"] = largest
            if arguments.repeat:
                # the same Newtonian run again: how far two runs of one build are apart (the voxel lists' fill
                # order, and with it the order of the sums, varies from run to run)
                repeat_state = final_state(base, devices, steps)
                for field, columns in (("position_voxel_id", slice(0, 3)), ("velocity_mass", slice(0, 3)),
                                       ("density_pressure", slice(0, 1)), ("acceleration", slice(0, 3)),
                                       ("shift", slice(0, 3))):
                    first = np.ascontiguousarray(newtonian_state[field][:, columns])
                    second = np.ascontiguousarray(repeat_state[field][:, columns])
                    row[f"repeat_{field}_rows_different"] = int(
                        (first.view(np.uint32) != second.view(np.uint32)).any(axis=1).sum())
                repeat_distance, repeat_nearest = cKDTree(
                    repeat_state["position_voxel_id"][:, :3].astype(np.float64)).query(reference)
                row["repeat_nearest_position_distance_largest"] = float(repeat_distance.max())
                row["repeat_nearest_velocity_difference_largest"] = float(np.abs(
                    newtonian_state["velocity_mass"][:, :3].astype(np.float64)
                    - repeat_state["velocity_mass"][repeat_nearest, :3].astype(np.float64)).max())
            spin = micropolar_state["angular_velocity"][:, :3].astype(np.float64)
            row["angular_velocity_largest"] = float(np.abs(spin).max())
            row["bit_identical"] = all(row[f"{field}_rows_different"] == 0
                                       for field in ("position_voxel_id", "velocity_mass", "density_pressure"))
            results.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"newtonian_limit_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                               newline="\n")
    return 0 if all(row["bit_identical"] for row in results) else 1


def command_chain_check(arguments) -> int:
    """The seam: a micropolar run (c = 0.75 nu) on one card and on two, from rest, the same steps; every particle of
    the one-card run paired with the nearest of the two-card run. A link that lost w (replicas, migrants) shows as a
    difference of w far above the run-to-run level of v, concentrated at the cut."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    results = []
    for label in arguments.labels.split(","):
        base = load_case(REPOSITORY_ROOT / CASES[label])
        cadence = int(base.numerics.defrag_cadence)
        steps = arguments.steps
        if cadence > steps:
            base = dataclasses.replace(base, numerics=dataclasses.replace(base.numerics, defrag_cadence=steps // 2))
        else:
            steps = int(math.ceil(steps / cadence)) * cadence
        micropolar = with_micropolar(base, arguments.coupling, arguments.length)
        states = {name: final_state(micropolar, devices, steps)
                  for name, devices in (("one", [1]), ("one_again", [1]), ("two", [0, 1]))}
        reference = states["one"]["position_voxel_id"][:, :3].astype(np.float64)
        row = {"case": label, "steps": steps, "particles": int(reference.shape[0]),
               "velocity_largest": float(np.abs(states["one"]["velocity_mass"][:, :3]).max()),
               "angular_velocity_largest": float(np.abs(states["one"]["angular_velocity"][:, :3]).max())}
        for name in ("one_again", "two"):
            other = states[name]
            distance, nearest = cKDTree(other["position_voxel_id"][:, :3].astype(np.float64)).query(reference)
            row[f"{name}_position_difference_largest"] = float(distance.max())
            for field in ("velocity_mass", "angular_velocity"):
                difference = np.abs(states["one"][field][:, :3].astype(np.float64)
                                    - other[field][nearest, :3].astype(np.float64)).max(axis=1)
                row[f"{name}_{field}_difference_largest"] = float(difference.max())
                row[f"{name}_{field}_difference_largest_x"] = float(reference[int(np.argmax(difference)), 0])
        results.append(row)
        print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"chain_check_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                           newline="\n")
    return 0


def command_restart_check(arguments) -> int:
    """The restart state: a micropolar run (c = 0.75 nu) of 2 n steps in one go, and the same run stopped at n steps,
    its restart state read (cavity_runner.read_restart_state: every field of RESTART_FIELD_LAYOUT, angular_velocity
    and angular_acceleration among them), a new chain started from that state and run the other n steps. (1) The
    state read straight back after the restart's upload against the uploaded one, bit for bit; (2) the resumed run's
    end against the straight run's, paired by the nearest position: differences at the run-to-run level of
    chain-check, a lost w or dw/dt would show at the size of w itself."""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.validation.cavity_runner import read_restart_state
    from experiment.wall_crossing.chain_runner import run_chain

    def merged(simulators: list) -> dict:
        parts = [read_restart_state(simulator) for simulator in simulators]
        return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}

    def by_position(state: dict) -> dict:
        position = state["position_voxel_id"][:, :3]
        order = np.lexsort((position[:, 2], position[:, 1], position[:, 0]))
        return {name: values[order] for name, values in state.items()}

    results = []
    half = arguments.steps
    for label in arguments.labels.split(","):
        base = load_case(REPOSITORY_ROOT / CASES[label])
        base = dataclasses.replace(base, numerics=dataclasses.replace(base.numerics, defrag_cadence=half))
        micropolar = with_micropolar(base, arguments.coupling, arguments.length)
        for devices in ([1], [0, 1]):
            uuids = [UUIDS[device] for device in devices]
            straight, offsets = {}, []

            def on_sample(step: int, simulators: list, slab_cases: list) -> None:
                straight[step] = merged(simulators)
                offsets.append(float(simulators[0].stored_density_offset()))

            run_chain(micropolar, devices, 2 * half, half, on_sample, expected_uuids=uuids,
                      application_name="micropolar_units")
            uploaded, resumed = {}, {}
            run_chain(micropolar, devices, 2 * half, half,
                      lambda step, simulators, slab_cases: resumed.update(merged(simulators)),
                      expected_uuids=uuids, application_name="micropolar_units",
                      on_ready=lambda simulators, slab_cases: uploaded.update(merged(simulators)),
                      restart={"state": straight[half], "stored_offset": offsets[0], "step": half})
            saved, read_back = by_position(straight[half]), by_position(uploaded)
            reference = straight[2 * half]["position_voxel_id"][:, :3].astype(np.float64)
            distance, nearest = cKDTree(resumed["position_voxel_id"][:, :3].astype(np.float64)).query(reference)
            row = {"case": label, "devices": len(devices), "steps": 2 * half, "restart_step": half,
                   "particles": int(reference.shape[0]), "restart_fields": sorted(saved),
                   "angular_velocity_largest": float(np.abs(straight[2 * half]["angular_velocity"][:, :3]).max()),
                   "angular_acceleration_largest":
                       float(np.abs(straight[2 * half]["angular_acceleration"][:, :3]).max()),
                   "resumed_position_difference_largest": float(distance.max())}
            for field in ("velocity_mass", "angular_velocity", "angular_acceleration"):
                row[f"upload_{field}_rows_different"] = rows_different(saved[field][:, :3], read_back[field][:, :3])
                row[f"resumed_{field}_difference_largest"] = float(np.abs(
                    straight[2 * half][field][:, :3].astype(np.float64)
                    - resumed[field][nearest, :3].astype(np.float64)).max())
            results.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"restart_check_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                             newline="\n")
    return 0


FROZEN_FIELDS = ("density_rate", "acceleration", "shift", "correction_inverse", "density_gradient_kernel_sum")
# label -> (case, state under the regression's state root): the box path (two box cavities) and the general path
# (the same boxes as half-spaces, the 2-D Couette flow with its turning cylinder)
FROZEN_STATES = {
    "n250_box": ("cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml",
                 "box_run/state_n250/checkpoints/c0000050000.npz"),
    "n50_3d_box": ("cases/cavity3d_re1000_n50_hdx4_crossing/case.yaml",
                   "box_run/state_n50/checkpoints/c0000008000.npz"),
    "n250": ("cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml",
             "box_run/state_n250/checkpoints/c0000050000.npz"),
    "n50_3d": ("cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml",
               "box_run/state_n50/checkpoints/c0000008000.npz"),
    "couette_r10": ("cases/general_geometry/taylor_couette_2d_r10/case.yaml",
                    "box_run/state_couette_r10/checkpoints/c0000002500.npz"),
}
# the builds a frozen comparison runs: the defaults, the near-wall force without item (d), the near-wall lanes
FROZEN_BUILDS = {
    "default": {},
    "not_factored": {"V7_WALL_CROSSING_FORCE_FACTORED": "0"},
    "lanes_4": {"V7_WALL_CROSSING_NEAR_WALL_LANES": "4"},
    "one_pipeline": {"V7_WALL_CROSSING_SPLIT_DISPATCH": "0"},
}


def frozen_evaluation(case: str, state: pathlib.Path, device: int, out: pathlib.Path, extra_arguments=(),
                      extra_environment=None, repository=None) -> dict:
    """One frozen_evaluate.py call of this checkout, or of the checkout `repository` (sorted voxel lists, the step's
    split recording); the script is this checkout's in both cases."""
    import subprocess
    command = [sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"), "--repo",
               str(repository or REPOSITORY_ROOT), "--case", str((REPOSITORY_ROOT / case).resolve()), "--state",
               str(state), "--device", str(device), "--out", str(out), "--sort-voxel-lists", "--split",
               *extra_arguments]
    if EPSILON_SQUARED_FACTOR is not None:
        command += ["--epsilon-squared-factor", repr(EPSILON_SQUARED_FACTOR)]
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", **(extra_environment or {})}
    result = subprocess.run(command, env=environment, capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"frozen_evaluate {case}: exit {result.returncode}\n{result.stdout[-2000:]}\n"
                           f"{result.stderr[-3000:]}")
    with np.load(out) as archive:
        return {name: archive[name] for name in archive.files}


def rows_different(first: np.ndarray, second: np.ndarray) -> int:
    first, second = np.ascontiguousarray(first), np.ascontiguousarray(second)
    words = np.uint64 if first.dtype == np.float64 else np.uint32
    return int((first.view(words).reshape(first.shape[0], -1)
                != second.view(words).reshape(second.shape[0], -1)).any(axis=1).sum())


def command_frozen_limit(arguments) -> int:
    """T1 on saved states: one evaluation of the fused pass and of force (sorted voxel lists: bit-reproducible) by
    the Newtonian builds and by the MICROPOLAR builds with c = 0; every output field bit for bit."""
    state_root = REPOSITORY_ROOT / "logs" / "general_geometry" / "regression"
    scratch = REPOSITORY_ROOT / "logs" / "micropolar" / "frozen_limit"
    scratch.mkdir(parents=True, exist_ok=True)
    results = []
    for label in arguments.labels.split(","):
        case, state = FROZEN_STATES[label]
        for build in arguments.builds.split(","):
            environment = FROZEN_BUILDS[build]
            newtonian = frozen_evaluation(case, state_root / state, arguments.device,
                                          scratch / f"{label}_{build}_newtonian.npz",
                                          extra_environment=environment)
            again = frozen_evaluation(case, state_root / state, arguments.device,
                                      scratch / f"{label}_{build}_newtonian_again.npz",
                                      extra_environment=environment)
            micropolar = frozen_evaluation(case, state_root / state, arguments.device,
                                           scratch / f"{label}_{build}_micropolar.npz",
                                           extra_arguments=("--micropolar-coupling", "0", "--micropolar-length",
                                                            str(arguments.length)),
                                           extra_environment=environment)
            row = {"state": label, "build": build, "rows": int(newtonian["acceleration"].shape[0])}
            for field in FROZEN_FIELDS:
                row[f"{field}_rows_different"] = rows_different(newtonian[field], micropolar[field])
                row[f"{field}_rows_different_newtonian_again"] = rows_different(newtonian[field], again[field])
            row["angular_acceleration_largest"] = float(np.abs(micropolar["angular_acceleration"]).max())
            row["bit_identical"] = all(row[f"{field}_rows_different"] == 0 for field in FROZEN_FIELDS)
            results.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"frozen_limit_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                            newline="\n")
    return 0 if all(row["bit_identical"] for row in results) else 1


# ------------------------------------------------------------------ the mechanism round: what must not have moved
MECHANISM_RUNS = ("n100_l10", "n100_l10_follow")      # micropolar_couette.py's runs: w_b = 0 and micro_rotation: follow
MECHANISM_FIELDS = FROZEN_FIELDS + ("angular_velocity", "angular_acceleration", "readout")


def command_mechanism_check(arguments) -> int:
    """claude/micropolar_mechanism_report.md: the numbers of micro_rotation (spec const 187) and the diagnostics
    (spec const 188, set 0 binding 21) leave the micropolar builds' results where they were.

    States: micropolar_couette.py's n100_l10 (w_b = 0) and n100_l10_follow, --steps steps from rest, saved.
    (a) one frozen evaluation (sorted voxel lists) of each state by the checkout --base (the tag ch6-eps005) and by
        this one: every output field bit for bit, w, dw/dt and the read-out among them;
    (b) this checkout with physics.micropolar.diagnostics on against off: every field bit for bit again, and the two
        sums the diagnostics hold are there."""
    from experiment.validation.cavity_runner import atomic_savez, read_restart_state
    from experiment.wall_crossing.chain_runner import run_chain
    from experiment.wall_crossing.micropolar_couette import case_directory
    scratch = chapter.LOGS / "mechanism_check"
    scratch.mkdir(parents=True, exist_ok=True)
    results = []
    for run in MECHANISM_RUNS:
        case_file = case_directory(run) / "case.yaml"
        state_file = scratch / f"{run}_state.npz"
        if not state_file.exists() or arguments.fresh:
            case = load_case(case_file)

            def on_sample(step: int, simulators: list, slab_cases: list) -> None:
                if step == arguments.steps:
                    atomic_savez(state_file, _stored_density_offset=np.float64(simulators[0].stored_density_offset()),
                                 **read_restart_state(simulators[0]))

            run_chain(case, [arguments.device], arguments.steps, arguments.steps, on_sample,
                      expected_uuids=[UUIDS[arguments.device]], application_name="micropolar_units")
        relative = str(case_file.relative_to(REPOSITORY_ROOT))
        for build in arguments.builds.split(","):
            environment = FROZEN_BUILDS[build]
            base = frozen_evaluation(relative, state_file, arguments.device, scratch / f"{run}_{build}_base.npz",
                                     extra_environment=environment, repository=arguments.base)
            mine = frozen_evaluation(relative, state_file, arguments.device, scratch / f"{run}_{build}_this.npz",
                                     extra_environment=environment)
            again = frozen_evaluation(relative, state_file, arguments.device, scratch / f"{run}_{build}_again.npz",
                                      extra_environment=environment)
            observed = frozen_evaluation(relative, state_file, arguments.device,
                                         scratch / f"{run}_{build}_diagnostics.npz",
                                         extra_arguments=("--micropolar-diagnostics",), extra_environment=environment)
            row = {"run": run, "build": build, "steps": arguments.steps, "rows": int(mine["acceleration"].shape[0]),
                   "angular_velocity_largest": float(np.abs(mine["angular_velocity"]).max()),
                   "angular_acceleration_largest": float(np.abs(mine["angular_acceleration"]).max())}
            for field in MECHANISM_FIELDS:
                def different(first, second) -> int:
                    if first.ndim == 0 or first.shape != second.shape:
                        return int(first.shape != second.shape)
                    return rows_different(first.reshape(first.shape[0], -1), second.reshape(second.shape[0], -1))
                row[f"{field}_rows_different_from_base"] = different(base[field], mine[field])
                row[f"{field}_rows_different_again"] = different(mine[field], again[field])
                row[f"{field}_rows_different_with_diagnostics"] = different(mine[field], observed[field])
            row["curl_velocity_largest"] = float(np.abs(observed["curl_velocity"]).max())
            row["laplacian_angular_velocity_largest"] = float(np.abs(observed["laplacian_angular_velocity"]).max())
            row["bit_identical_to_base"] = all(row[f"{field}_rows_different_from_base"] == 0
                                               for field in MECHANISM_FIELDS)
            row["bit_identical_with_diagnostics"] = all(row[f"{field}_rows_different_with_diagnostics"] == 0
                                                        for field in MECHANISM_FIELDS)
            results.append(row)
            print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"mechanism_check_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                               newline="\n")
    return 0 if all(row["bit_identical_to_base"] and row["bit_identical_with_diagnostics"] for row in results) else 1


# ---------------------------------------------------------------------------------------------- T2: the operators

UNIT_CASES = REPOSITORY_ROOT / "cases" / "micropolar_crossing"
INNER_RADIUS, OUTER_RADIUS = 0.5, 1.0
# label -> (dimension, dx, h / dx, c0, nu, Omega of both bodies)
UNIT_SETTINGS = {"units_2d": (2, 0.01, 5, 20.0, 0.025, 2.0), "units_3d": (3, 0.025, 4, 10.0, 0.05, 0.2)}
UNIT_CASE_TEXT = """schema_version: 2

# GENERATED by experiment/wall_crossing/micropolar_units.py cases (claude/micropolar_crossing_report.md, T2): the gap
# between two concentric {shape} (R1 = 0.5, R2 = 1), BOTH turning about z at Omega = {omega:g}, dx = {spacing:g},
# h = {support:g}. The test evaluates the operators on a state the tool writes (a rigid rotation of the fluid, a linear
# field of w); the micropolar terms are switched on in memory.

time:
  total: null
  max_steps: null
  output_cadence: null

physics:
  dimension: {dimension}
  h: {support!r}
  particle_radius: {radius!r}
  lattice: grid
  calibrate_volume: true
  speed_of_sound: {sound!r}
  power: 7
  cfl: 0.15
  gravity: [0.0, 0.0, 0.0]

numerics:
  use_density_diffusion: true
  delta_coefficient: 0.1
  use_kcg_correction: true
  regularization:
    xi: 0.001
    det_threshold: 1.0e-4
    frobenius_max: 10.0
  epsilon_squared_factor: 0.0025
  use_pst: true
  pst_main: 0.1
  pst_anti: 0.0005
  defrag_enabled: true
  defrag_cadence: 1000
  defrag_order: prefix
  wall_boundary: crossing
  wall_crossing:
    geometry:
      primitives:
        - {{type: {primitive}, name: inner, centre: {centre}, radius: 0.5, fluid: outside, body: 1}}
        - {{type: {primitive}, name: outer, centre: {centre}, radius: 1.0, fluid: inside, body: 0}}
      bodies:
        - {{name: outer, velocity: {centre}, angular_velocity: [0.0, 0.0, {omega!r}], centre: {centre}}}
        - {{name: inner, velocity: {centre}, angular_velocity: [0.0, 0.0, {omega!r}], centre: {centre}}}
      lattice_fill:
        fluid_material: unit_fluid
        wall_material: unit_wall
        extent: {{lower: {low}, upper: {high}}}

capacities:
  pool_size: auto
  max_per_voxel: 128
  max_incoming: 32
  workgroup: 128

material_library: materials.yaml

geometry:
  particles: []
"""
UNIT_MATERIALS_TEXT = """# micropolar unit tests: nu = {nu:g} m^2/s
unit_fluid:
  kind: fluid
  rest_density: 1000.0
  viscosity: {nu!r}

unit_wall:
  kind: boundary
  rest_density: 1000.0
  viscosity: {nu!r}
"""


def command_cases(arguments) -> int:
    for label, (dimension, spacing, ratio, sound, nu, omega) in UNIT_SETTINGS.items():
        directory = UNIT_CASES / label
        directory.mkdir(parents=True, exist_ok=True)
        support = ratio * spacing
        reach = OUTER_RADIUS + 2.0 * support
        text = UNIT_CASE_TEXT.format(
            shape="circles" if dimension == 2 else "spheres", omega=omega, spacing=spacing, support=support,
            dimension=dimension, radius=spacing / 2.0, sound=sound,
            primitive="circle" if dimension == 2 else "sphere", centre=[0.0] * dimension,
            low=[-reach] * dimension, high=[reach] * dimension)
        (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
        (directory / "materials.yaml").write_text(UNIT_MATERIALS_TEXT.format(nu=nu), encoding="utf-8", newline="\n")
        print(f"[micropolar_units] {directory.relative_to(REPOSITORY_ROOT)}/case.yaml", flush=True)
    return 0


def state_from_case(case, velocities: np.ndarray, angular_velocities: np.ndarray) -> dict:
    """A restart state of the case's initial particles at the rest density, with the given v and w."""
    count = case.initial.positions.shape[0]
    groups = np.asarray(case.initial.material_group, dtype=np.int64)
    masses = np.asarray([material.rest_density * material.volume * getattr(material, "mass_factor", 1.0)
                         for material in case.materials], dtype=np.float32)[groups]
    densities = np.asarray([material.rest_density for material in case.materials], dtype=np.float32)[groups]

    def four(values, last):
        return np.column_stack([np.asarray(values, dtype=np.float32), np.asarray(last, dtype=np.float32)])
    zero = np.zeros(count, dtype=np.float32)
    return {"position_voxel_id": four(case.initial.positions, np.ones(count)),
            "velocity_mass": four(velocities, masses),
            "density_pressure": np.column_stack([densities, zero]).astype(np.float32),
            "acceleration": np.zeros((count, 4), dtype=np.float32), "shift": np.zeros((count, 4), dtype=np.float32),
            "material": groups.astype(np.uint32), "correction_inverse": np.zeros((count, 8), dtype=np.float32),
            "density_gradient_kernel_sum": np.zeros((count, 4), dtype=np.float32),
            "extension_fields": np.zeros((count, 4), dtype=np.float32),
            "angular_velocity": four(angular_velocities, zero),
            "angular_acceleration": np.zeros((count, 4), dtype=np.float32)}


def error_statistics(error: np.ndarray, scale: float, near_wall: np.ndarray) -> dict:
    magnitude = np.linalg.norm(error, axis=1) / scale
    return {"largest": float(magnitude.max()), "rms": float(np.sqrt((magnitude ** 2).mean())),
            "largest_near_wall": float(magnitude[near_wall].max()),
            "rms_near_wall": float(np.sqrt((magnitude[near_wall] ** 2).mean())),
            "largest_away_from_walls": float(magnitude[~near_wall].max()),
            "rms_away_from_walls": float(np.sqrt((magnitude[~near_wall] ** 2).mean()))}


def command_operators(arguments) -> int:
    """T2: the operators beside a wall, on the production kernels (one frozen evaluation each)."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    scratch = REPOSITORY_ROOT / "logs" / "micropolar" / "operators"
    scratch.mkdir(parents=True, exist_ok=True)
    cache = {"FROZEN_EVALUATE_CASE_CACHE": str(scratch / "case_cache")}
    results = []
    for label in arguments.labels.split(","):
        dimension, spacing, ratio, sound, nu, omega = UNIT_SETTINGS[label]
        support = ratio * spacing
        case_file = f"cases/micropolar_crossing/{label}/case.yaml"
        case = load_case_v7(REPOSITORY_ROOT / case_file)
        positions = case.initial.positions.astype(np.float64)
        radius = np.linalg.norm(positions[:, :dimension], axis=1)
        wall_distance = np.minimum(radius - INNER_RADIUS, OUTER_RADIUS - radius)
        near_wall = wall_distance < support
        # the coefficients the evaluation uses (with_micropolar): c = 0.75 nu, l = arguments.length dx, Theta = l^2
        length = arguments.length * spacing
        coupling = arguments.coupling * nu
        rotation = length ** 2 * coupling * (2.0 * nu - coupling) / nu
        theta = length ** 2
        rigid = np.column_stack([-omega * positions[:, 1], omega * positions[:, 0], np.zeros(positions.shape[0])])
        # the linear field of w: 2-D w_z = a + b x + c y; 3-D every component
        generator = np.random.default_rng(20261211)
        offset = np.zeros(3)
        gradient = np.zeros((3, 3))
        if dimension == 2:
            offset[2] = 0.7 * omega
            gradient[2, :2] = omega * np.array([0.9, -0.6]) / OUTER_RADIUS
        else:
            offset[:] = omega * generator.uniform(-1.0, 1.0, 3)
            gradient[:, :] = omega * generator.uniform(-1.0, 1.0, (3, 3)) / OUTER_RADIUS
        linear = offset[None, :] + positions @ gradient.T
        exact_curl = np.array([gradient[2, 1] - gradient[1, 2], gradient[0, 2] - gradient[2, 0],
                               gradient[1, 0] - gradient[0, 1]])
        states = {"rigid": state_from_case(case, rigid, np.zeros_like(positions)),
                  "linear": state_from_case(case, rigid, linear)}
        outputs = {}
        micropolar_arguments = ("--micropolar-coupling", str(arguments.coupling), "--micropolar-length",
                                str(arguments.length))
        # --wall-rule: test_field (round 1: the wall pairs take w_b from the linear field itself), body (w_b = 0, what
        # a run's wall pairs do), free (the fluid's own w continued linearly; xi = 0)
        if arguments.wall_rule == "free":
            micropolar_arguments += ("--micropolar-wall-rule", "free")
        for name, state in states.items():
            state_file = scratch / f"{label}_{name}_state.npz"
            np.savez(state_file, _stored_density_offset=np.float64(0.0), **state)
            environment = dict(cache)
            if name == "linear" and arguments.wall_rule == "test_field":
                environment["V7_MICROPOLAR_TEST_WALL_FIELD"] = ",".join(
                    repr(float(value)) for value in list(offset) + list(gradient.ravel()))
            outputs[name] = frozen_evaluation(case_file, state_file, arguments.device,
                                              scratch / f"{label}_{name}.npz", micropolar_arguments, environment)
        order = outputs["rigid"]["state_rows"]
        if not np.array_equal(order, np.arange(positions.shape[0])):
            raise RuntimeError("the evaluation's rows are not the state's")
        alpha_rigid = outputs["rigid"]["angular_acceleration"].astype(np.float64)
        alpha_linear = outputs["linear"]["angular_acceleration"].astype(np.float64)
        curl_velocity = theta * alpha_rigid / coupling
        curl_spin = (outputs["linear"]["acceleration"].astype(np.float64)
                     - outputs["rigid"]["acceleration"].astype(np.float64)) / coupling
        if arguments.wall_rule == "free":
            # xi = 0: lap w does not enter; alpha_linear - alpha_rigid = -2 c w / Theta exactly
            laplacian_spin = np.zeros_like(linear)
        else:
            laplacian_spin = (theta * (alpha_linear - alpha_rigid) + 2.0 * coupling * linear) / rotation
        exact_vorticity = np.array([0.0, 0.0, 2.0 * omega])
        row = {"case": label, "dimension": dimension, "particles": int(positions.shape[0]),
               "particles_within_h_of_a_wall": int(near_wall.sum()), "omega": omega,
               "coupling_over_nu": arguments.coupling, "length_over_dx": arguments.length,
               "wall_rule": arguments.wall_rule,
               "curl_v_error_over_2_omega": error_statistics(curl_velocity - exact_vorticity[None, :], 2.0 * omega,
                                                             near_wall),
               "curl_w_exact": [float(value) for value in exact_curl],
               "curl_w_error_over_exact": error_statistics(curl_spin - exact_curl[None, :],
                                                           float(np.linalg.norm(exact_curl)), near_wall),
               # lap w = 0: the error over |grad w| / h
               "laplacian_w_times_h_over_gradient": error_statistics(
                   laplacian_spin, float(np.linalg.norm(gradient)) / support, near_wall)}
        results.append(row)
        print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"operators_{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8",
                                                         newline="\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilon-squared-factor", type=float, default=chapter.EPSILON_SQUARED_FACTOR,
                        help="numerics.epsilon_squared_factor of every case a check loads (default: the mechanism "
                             "round's; -1: the case files' own, as in round 1)")
    parser.add_argument("--density-storage", choices=("delta", "absolute"), default="delta",
                        help="delta (default): V7_DELTA_DENSITY=1, the mechanism round's runs")
    commands = parser.add_subparsers(dest="command", required=True)
    mechanism = commands.add_parser("mechanism-check")
    mechanism.add_argument("--base", required=True, help="a checkout at the tag ch6-eps005")
    mechanism.add_argument("--steps", type=int, default=3000)
    mechanism.add_argument("--builds", default=",".join(FROZEN_BUILDS))
    mechanism.add_argument("--device", type=int, default=1)
    mechanism.add_argument("--fresh", action="store_true", help="run the states again")
    mechanism.add_argument("--tag", default="mechanism")
    limit = commands.add_parser("newtonian-limit")
    limit.add_argument("--labels", default="n250,couette_r10,n50_3d")
    limit.add_argument("--steps", type=int, default=200)
    limit.add_argument("--length", type=float, default=5.0, help="l / dx of the micropolar build's coefficients")
    limit.add_argument("--tag", default="round1")
    limit.add_argument("--repeat", action="store_true", help="also run the Newtonian case a second time")
    frozen = commands.add_parser("frozen-limit")
    frozen.add_argument("--labels", default=",".join(FROZEN_STATES))
    frozen.add_argument("--builds", default=",".join(FROZEN_BUILDS))
    frozen.add_argument("--device", type=int, default=1)
    frozen.add_argument("--length", type=float, default=5.0)
    frozen.add_argument("--tag", default="round1")
    commands.add_parser("cases")
    chain = commands.add_parser("chain-check")
    chain.add_argument("--labels", default="couette_r10,n50_3d_half_spaces")
    chain.add_argument("--steps", type=int, default=200)
    chain.add_argument("--coupling", type=float, default=0.75)
    chain.add_argument("--length", type=float, default=5.0)
    chain.add_argument("--tag", default="round1")
    restart = commands.add_parser("restart-check")
    restart.add_argument("--labels", default="couette_r10,n50_3d_half_spaces")
    restart.add_argument("--steps", type=int, default=200, help="the restart step n; the runs end at 2 n")
    restart.add_argument("--coupling", type=float, default=0.75)
    restart.add_argument("--length", type=float, default=5.0)
    restart.add_argument("--tag", default="round1")
    operators = commands.add_parser("operators")
    operators.add_argument("--labels", default=",".join(UNIT_SETTINGS))
    operators.add_argument("--device", type=int, default=1)
    operators.add_argument("--coupling", type=float, default=0.75, help="c / nu")
    operators.add_argument("--length", type=float, default=5.0, help="l / dx")
    operators.add_argument("--tag", default="round1")
    operators.add_argument("--wall-rule", choices=("test_field", "body", "free"), default="test_field",
                           help="the wall pairs' w of the linear field (see command_operators)")
    arguments = parser.parse_args()
    global EPSILON_SQUARED_FACTOR
    EPSILON_SQUARED_FACTOR = None if arguments.epsilon_squared_factor < 0.0 else arguments.epsilon_squared_factor
    os.environ["V7_DELTA_DENSITY"] = "1" if arguments.density_storage == "delta" else "0"
    return {"newtonian-limit": command_newtonian_limit, "frozen-limit": command_frozen_limit,
            "mechanism-check": command_mechanism_check,
            "cases": command_cases, "operators": command_operators,
            "chain-check": command_chain_check,
            "restart-check": command_restart_check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
