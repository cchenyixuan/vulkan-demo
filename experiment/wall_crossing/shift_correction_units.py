"""
shift_correction_units.py - general geometry round 3 (claude/general_geometry_report.md, 第三轮): the GPU single-step
checks of numerics.shift_correction (shaders/shift_correction.glsl).

    .venv/Scripts/python.exe -m experiment.wall_crossing.shift_correction_units units --device 1
    .venv/Scripts/python.exe -m experiment.wall_crossing.shift_correction_units a-vs-b --device 1
    .venv/Scripts/python.exe -m experiment.wall_crossing.shift_correction_units sentinel --device 1 [--outputs]

units     4.1.1, linear fields: the fluid lattice of a case perturbed by 0.1-0.3 dx (random direction; a draw that comes
          closer than 0.25 dx to a wall is redrawn, else the particle stays on its lattice point), a prescribed
          displacement of 0.1 dx in a random direction (V7_SHIFT_CORRECTION_PRESCRIBED=1), one fused pass + force as
          the step records them (split dispatch, the near-wall lanes); the correction against the exact (grad f) . dr.
          Groups by the distance to the walls (all >= 0.25 dx): interior (> h from every wall), plane wall (one wall
          within h), concave corner (two), cylinder (Taylor-Couette, inner / outer). Fields: the walls near-wall groups
          take a rigid motion v = V + omega x (r - c) with every wall body moving with it; the interior a general
          linear field (and a linear density); the density in the interior and at plane walls, the gradient parallel to
          the wall (v = 0, walls at rest, g = 0). Error = |g - exact| / (|grad f| |dr|) per particle. xi = 0 (the
          float32 rounding alone) and the case's xi (1e-3: the regularisation's own bias). A wall pair whose phi is
          below the distance floor is not exact by construction: such particles are counted and reported apart.
a-vs-b    4.1.2: a saved state, A with the shift it computes, then B with A's displacement prescribed: the corrections
          particle by particle (and B's tensor along A's displacement).
sentinel  3.5: the shift (A), the gradient store (B) and shift_correction filled with NaN before one fused pass +
          force, then every fluid particle must hold finite values; --outputs also acceleration and the density
          scratch (the density rate's output).
Writes logs/general_geometry/round3/units/*.json and claude/general_geometry/round3/tables/*.md.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("V7_SHIFT_CORRECTION_PRESCRIBED", "1")
os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
import numpy as np                                                                               # noqa: E402

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "round3" / "units"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round3" / "tables"
MODES = {"A": "directional", "B": "gradient"}
CAVITY_2D = "cases/general_geometry/cavity_2d_n250_rot30_walls/case.yaml"
COUETTE = "cases/general_geometry/taylor_couette_2d_r20/case.yaml"
CAVITY_3D = "cases/general_geometry/cavity3d_n50_rot30/case.yaml"
RIGID_VELOCITY = np.array([0.3, -0.2, 0.0])
RIGID_CENTRE = np.array([0.05, -0.03, 0.0])


# ------------------------------------------------------------------------------------------------ the simulator
class Evaluation:
    """One slab (K = 1) of a case with the overrides of a test: the correction mode, xi, gravity 0, the bodies."""

    def __init__(self, case_path: str, mode: str, device: int, xi=None, bodies=None, prescribed: bool = True):
        from experiment.v7.utils import simulator_v7
        from experiment.v7.utils.case_loader_v7 import load_case_v7
        from experiment.v7.utils.partition_v7 import compute_chain_partition
        from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
        simulator_v7._SHIFT_CORRECTION_PRESCRIBED = prescribed
        case = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
        case.numerics.shift_correction = mode
        if xi is not None:
            case.numerics.regularization_xi = float(xi)
        case.physics.gravity = (0.0, 0.0, 0.0)
        if bodies is not None:
            case.wall_source.bodies[:] = bodies
        self.case = case
        self.dimension = int(case.physics.dimension)
        self.slab = compute_chain_partition(case, [1.0], 1.2).slabs[0]
        self.context = VulkanContextV7.create(device_index=device, enable_validation=False,
                                              application_name="shift_correction_units")
        self.simulator = simulator_v7.SphSimulatorV7(self.context, self.slab, sync_scheme="per-direction")
        self.pool = self.slab.capacities.total_pool_capacity()
        self.first = self.simulator.own_first_pid()

    def initial_rows(self) -> dict:
        """The case's fluid particles: positions, mass, material (own rows, as the bootstrap uploads them)."""
        data = self.simulator._build_initial_data()
        count = self.case.initial.positions.shape[0]
        rows = slice(self.first, self.first + count)
        position = np.frombuffer(data["position_voxel_id"], dtype=np.float32).reshape(self.pool, 4)[rows]
        velocity = np.frombuffer(data["velocity_mass"], dtype=np.float32).reshape(self.pool, 4)[rows]
        material = np.frombuffer(data["material"], dtype=np.uint32)[:self.pool][rows]
        return {"positions": position[:, :3].astype(np.float64), "mass": velocity[:, 3].copy(),
                "material": material.copy()}

    def load(self, positions, velocities, densities, mass, material, shift=None, stored_offset: float = 0.0,
             extra=None) -> None:
        """restart_init with these rows (densities absolute, or stored + stored_offset), then the prescribed shift."""
        count = positions.shape[0]
        state = {
            "position_voxel_id": np.concatenate([positions, np.zeros((count, 1))], axis=1).astype(np.float32),
            "velocity_mass": np.concatenate([velocities, mass[:, None]], axis=1).astype(np.float32),
            "density_pressure": np.stack([densities, np.zeros(count)], axis=1).astype(np.float32),
            "acceleration": np.zeros((count, 4), np.float32), "shift": np.zeros((count, 4), np.float32),
            "material": material.astype(np.uint32), "correction_inverse": np.zeros((count, 8), np.float32),
            "density_gradient_kernel_sum": np.zeros((count, 4), np.float32),
            "extension_fields": np.zeros((count, 4), np.float32),
        }
        if extra:
            state.update(extra)
        self.simulator.restart_init(state, stored_offset)
        self.count = count
        if shift is not None:
            self.upload_rows("shift", np.concatenate([shift, np.zeros((count, 1))], axis=1), 4)

    def upload_rows(self, name: str, rows: np.ndarray, width: int, fill=0.0) -> None:
        full = np.full((self.pool, width), fill, dtype=np.float32)
        full[self.first:self.first + rows.shape[0]] = rows
        self.simulator._staging_upload(self.simulator.buffers[name], full.tobytes())

    def fill(self, name: str, value: float) -> None:
        buffer = self.simulator.buffers[name]
        self.simulator._staging_upload(buffer, np.full(buffer.size // 4, value, dtype=np.float32).tobytes())

    def step_passes(self) -> None:
        """The fused pass and force as the step records them (split dispatch, near-wall lanes)."""
        from vulkan import (VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VkCommandBufferBeginInfo, vkBeginCommandBuffer,
                            vkEndCommandBuffer, vkFreeCommandBuffers)
        simulator = self.simulator
        command = simulator._allocate_oneshot_cmd()
        vkBeginCommandBuffer(command, VkCommandBufferBeginInfo(flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        groups = simulator._per_own_particle_dispatch_count()
        simulator._record_compute_barrier(command)
        simulator._record_pass_dispatch(command, "correction_density_all", groups)
        simulator._record_compute_barrier(command)
        simulator._record_pass_dispatch(command, "force_all", groups)
        simulator._record_compute_barrier(command)
        vkEndCommandBuffer(command)
        self.context.submit_and_wait(command)
        vkFreeCommandBuffers(self.context.device, self.context.command_pool, 1, [command])

    def read(self, names: list) -> dict:
        widths = {"position_voxel_id": 4, "shift": 4, "shift_correction": 4, "acceleration": 4,
                  "density_pressure": 2, "density_pressure_scratch": 2, "velocity_mass": 4}
        raw = self.simulator.readback_buffers_batch(names, density="absolute")
        out = {}
        for name in names:
            if name == "field_gradient":
                width = 4 * self.dimension
            else:
                width = widths[name]
            values = np.frombuffer(raw[name], dtype=np.float32)
            if name == "field_gradient" and values.size < self.pool * width:
                continue
            out[name] = np.array(values[:self.pool * width].reshape(self.pool, width)[self.first:self.first + self.count])
        return out

    def destroy(self) -> None:
        self.simulator.destroy()
        self.context.destroy()


# ------------------------------------------------------------------------------------------------ geometry
def primitive_signed_distances(case, positions: np.ndarray) -> np.ndarray:
    from experiment.v7.utils.wall_geometry_v7 import primitive_signed_distance
    geometry = case.numerics.wall_crossing.geometry
    return np.stack([primitive_signed_distance(primitive, positions) for primitive in geometry.primitives], axis=1)


def perturb(case, positions: np.ndarray, spacing: float, rng: np.random.Generator, dimension: int) -> np.ndarray:
    """0.1-0.3 dx in a random direction; redrawn up to 20 times while closer than 0.25 dx to a wall, else unmoved."""
    out = positions.copy()
    pending = np.arange(positions.shape[0])
    for _ in range(20):
        if pending.size == 0:
            break
        direction = rng.normal(size=(pending.size, 3))
        if dimension == 2:
            direction[:, 2] = 0.0
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        trial = positions[pending] + (spacing * rng.uniform(0.1, 0.3, size=pending.size))[:, None] * direction
        ok = primitive_signed_distances(case, trial).min(axis=1) >= 0.25 * spacing
        out[pending[ok]] = trial[ok]
        pending = pending[~ok]
    return out


def random_directions(count: int, length: float, rng: np.random.Generator, dimension: int) -> np.ndarray:
    direction = rng.normal(size=(count, 3))
    if dimension == 2:
        direction[:, 2] = 0.0
    return length * direction / np.linalg.norm(direction, axis=1, keepdims=True)


def floored_pairs(case, positions: np.ndarray, rows: np.ndarray, support: float, floor: float) -> np.ndarray:
    """Per row: does any of its wall pairs (walls within h) have phi_k* < the distance floor (the round-2 pair
    geometry on the host, wall_geometry_v7.crossing_parameters)?"""
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_geometry_v7 import crossing_parameters
    source = case.wall_source
    geometry = case.numerics.wall_crossing.geometry
    table = np.asarray(source.planes, dtype=np.float64)                 # (P, 8): direction, word, point, radius
    originals = len(geometry.primitives)
    mapping = {}
    for row in range(table.shape[0]):
        if row < originals:
            mapping[row] = row
            continue
        same = [index for index in range(originals)
                if np.allclose(table[index, [0, 1, 2, 4, 5, 6, 7]], table[row, [0, 1, 2, 4, 5, 6, 7]])]
        mapping[row] = same[0]
    packed = np.asarray(source.plane_ids, dtype=np.int64)
    lists = [[mapping[int((word >> (6 * slot)) & 63)] for slot in range(3) if ((word >> (6 * slot)) & 63) != 63]
             for word in packed]
    walls = np.asarray(source.positions, dtype=np.float64)
    tree = cKDTree(walls)
    flagged = np.zeros(rows.size, dtype=bool)
    pairs_i, pairs_j = [], []
    for local, row in enumerate(rows):
        for wall in tree.query_ball_point(positions[row], support):
            pairs_i.append(local)
            pairs_j.append(wall)
    if not pairs_i:
        return flagged
    pairs_i, pairs_j = np.asarray(pairs_i), np.asarray(pairs_j)
    parameters = crossing_parameters(geometry, positions[rows][pairs_i], walls[pairs_j], [lists[j] for j in pairs_j],
                                     floor)
    np.logical_or.at(flagged, pairs_i, parameters["phi"] < floor)
    return flagged


# ------------------------------------------------------------------------------------------------ 4.1.1
def rigid_bodies(case, omega: float) -> np.ndarray:
    rows = np.zeros_like(case.wall_source.bodies)
    rows[:, 0:3] = RIGID_VELOCITY
    rows[:, 4:7] = (0.0, 0.0, omega) if int(case.physics.dimension) == 2 else (0.3 * omega, -0.5 * omega, omega)
    rows[:, 8:11] = RIGID_CENTRE
    return rows


def error_entry(measured: np.ndarray, exact: np.ndarray, scale: np.ndarray) -> dict:
    error = np.linalg.norm(np.atleast_2d((measured - exact).T).T.reshape(measured.shape[0], -1), axis=1) / scale
    return {"count": int(error.size), "max": float(error.max()) if error.size else 0.0,
            "rms": float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0}


def run_configuration(label: str, case_path: str, mode: str, device: int, xi, field: str, rng_seed: int) -> dict:
    """One evaluation: field = rigid (velocity, walls with it), linear (interior: general velocity + density),
    density_<k> (density gradient parallel to primitive k's plane, v = 0, walls at rest)."""
    from experiment.v7.utils.wall_geometry_v7 import surface_normal
    rng = np.random.default_rng(rng_seed)
    probe = None
    evaluation = None
    try:
        from experiment.v7.utils.case_loader_v7 import load_case_v7
        probe = load_case_v7((REPOSITORY_ROOT / case_path).resolve())
        dimension = int(probe.physics.dimension)
        omega = 0.7
        bodies = rigid_bodies(probe, omega) if field == "rigid" else np.zeros_like(probe.wall_source.bodies)
        evaluation = Evaluation(case_path, mode, device, xi=xi, bodies=bodies)
        case = evaluation.case
        radius = evaluation.simulator.wall_crossing_particle_radius()
        spacing = 2.0 * radius
        support = float(case.physics.smoothing_length)
        floor = case.numerics.wall_crossing.distance_floor(radius)
        rows = evaluation.initial_rows()
        positions = perturb(case, rows["positions"], spacing, rng, dimension)
        count = positions.shape[0]
        rest = float(case.materials[int(rows["material"][0])].rest_density)
        shift = random_directions(count, 0.1 * spacing, rng, dimension)
        omega_vector = bodies[0, 4:7].astype(np.float64) if field == "rigid" else np.zeros(3)
        if dimension == 2:
            omega_vector[:2] = 0.0
        if field == "rigid":
            gradient = np.array([[0.0, -omega_vector[2], omega_vector[1]], [omega_vector[2], 0.0, -omega_vector[0]],
                                 [-omega_vector[1], omega_vector[0], 0.0]])          # d v_a / d x_b of omega x r
            velocity_base = RIGID_VELOCITY
            centre = RIGID_CENTRE
            density_gradient = np.zeros(3)
        elif field == "linear":
            gradient = rng.normal(scale=0.5, size=(3, 3))
            if dimension == 2:
                gradient[2, :] = 0.0
                gradient[:, 2] = 0.0
            velocity_base = np.array([0.1, 0.2, 0.0])
            centre = np.zeros(3)
            density_gradient = rest * 0.01 * np.array([0.6, -0.8, 0.0 if dimension == 2 else 0.3])
        else:
            primitive = case.numerics.wall_crossing.geometry.primitives[int(field.split("_")[1])]
            normal = surface_normal(primitive, np.zeros((1, 3)))[0]
            tangent = np.array([-normal[1], normal[0], 0.0]) if dimension == 2 else np.cross(normal, (0.0, 0.0, 1.0))
            tangent /= np.linalg.norm(tangent)
            gradient = np.zeros((3, 3))
            velocity_base = np.zeros(3)
            centre = np.zeros(3)
            density_gradient = rest * 0.01 * tangent
        velocities = velocity_base + (positions - centre) @ gradient.T
        densities = rest + (positions - centre) @ density_gradient
        evaluation.load(positions, velocities, densities, rows["mass"], rows["material"], shift=shift)
        evaluation.step_passes()
        names = ["shift", "shift_correction"] + (["field_gradient"] if mode == "gradient" else [])
        out = evaluation.read(names)
        distances = primitive_signed_distances(case, positions)
        near = distances < support
        groups = {"interior": near.sum(axis=1) == 0}
        if "couette" in case_path:
            groups["cylinder_inner"] = near[:, 0] & ~near[:, 1]
            groups["cylinder_outer"] = near[:, 1] & ~near[:, 0]
        else:
            groups["plane"] = near.sum(axis=1) == 1
            groups["corner"] = near.sum(axis=1) >= 2
        if field.startswith("density_"):
            k = int(field.split("_")[1])
            groups = {"interior": groups["interior"], "plane": groups["plane"] & near[:, k]}
        if field == "linear":
            groups = {"interior": groups["interior"]}
        exact_velocity = shift @ gradient.T
        exact_density = shift @ density_gradient
        velocity_scale = np.linalg.norm(gradient) * np.linalg.norm(shift, axis=1)
        density_scale = np.linalg.norm(density_gradient) * np.linalg.norm(shift, axis=1)
        result = {"label": label, "case": case_path, "mode": mode, "xi": float(case.numerics.regularization_xi),
                  "field": field, "particles": count, "groups": {}}
        for name, rows_mask in groups.items():
            members = np.flatnonzero(rows_mask & (distances.min(axis=1) >= 0.25 * spacing))
            flagged = (floored_pairs(case, positions, members, support, floor) if name != "interior"
                       else np.zeros(members.size, dtype=bool))
            entry = {"members": int(members.size), "floored": int(flagged.sum())}
            for subset_name, subset in (("exact_pairs", members[~flagged]), ("floored_pairs", members[flagged])):
                if subset.size == 0:
                    continue
                sub = {}
                if field in ("rigid", "linear"):
                    sub["velocity"] = error_entry(out["shift_correction"][subset, :3].astype(np.float64),
                                                  exact_velocity[subset], velocity_scale[subset])
                if field != "rigid":
                    sub["density"] = error_entry(out["shift_correction"][subset, 3:4].astype(np.float64),
                                                 exact_density[subset, None], density_scale[subset])
                if mode == "gradient" and "field_gradient" in out and field in ("rigid", "linear"):
                    tensor = out["field_gradient"][subset].reshape(-1, dimension, 4)[:, :, :3]   # [p, column, row]
                    exact_tensor = np.broadcast_to(gradient.T[:dimension, :], tensor.shape)
                    error = (np.linalg.norm((tensor - exact_tensor).reshape(subset.size, -1), axis=1)
                             / np.linalg.norm(gradient))
                    sub["tensor"] = {"max": float(error.max()), "rms": float(np.sqrt(np.mean(error ** 2)))}
                entry[subset_name] = sub
            result["groups"][name] = entry
        if mode == "directional":
            displacement = out["shift"][:, :3].astype(np.float64)
            result["prescribed_kept"] = float(np.abs(displacement - shift.astype(np.float32)).max())
        return result
    finally:
        if evaluation is not None:
            evaluation.destroy()


def units(arguments) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    configurations = [
        ("cavity_rigid", CAVITY_2D, "rigid"), ("cavity_linear", CAVITY_2D, "linear"),
        ("cavity_density_left", CAVITY_2D, "density_0"), ("cavity_density_bottom", CAVITY_2D, "density_2"),
        ("couette_rigid", COUETTE, "rigid"),
        ("cavity3d_rigid", CAVITY_3D, "rigid"), ("cavity3d_linear", CAVITY_3D, "linear"),
    ]
    results = []
    for label, case_path, field in configurations:
        for algorithm, mode in MODES.items():
            for xi in (0.0, None):
                result = run_configuration(label, case_path, mode, arguments.device, xi, field, arguments.seed)
                result["algorithm"] = algorithm
                results.append(result)
                print(json.dumps({key: value for key, value in result.items() if key != "groups"}), flush=True)
                for name, entry in result["groups"].items():
                    print(f"    {name}: {json.dumps(entry)}", flush=True)
    (OUT / f"units{arguments.tag}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_units_table(results, arguments.tag)
    return 0


def write_units_table(results: list, tag: str) -> None:
    lines = ["| 算例 | 场 | 组 | 粒子数（有下限对） | ξ | A：速度 最大 / 均方根 | A：密度 最大 / 均方根 | B：速度 | B：密度 | B：张量 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    keyed = {}
    for result in results:
        for name, entry in result["groups"].items():
            keyed.setdefault((result["label"], result["field"], name, result["xi"]), {})[result["algorithm"]] = entry

    def cell(entry, quantity):
        values = (entry or {}).get("exact_pairs", {}).get(quantity)
        return f"{values['max']:.1e} / {values['rms']:.1e}" if values else "—"
    for (label, field, name, xi), by_algorithm in keyed.items():
        a, b = by_algorithm.get("A"), by_algorithm.get("B")
        members = (a or b)["members"]
        floored = (a or b)["floored"]
        lines.append(f"| {label} | {field} | {name} | {members:,}（{floored:,}） | {xi:g} | {cell(a, 'velocity')} | "
                     f"{cell(a, 'density')} | {cell(b, 'velocity')} | {cell(b, 'density')} | {cell(b, 'tensor')} |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"units{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ 4.1.2
STATE_2D = ("cases/general_geometry/cavity_2d_n250_rot30_walls/case.yaml",
            "logs/general_geometry/cavity/cavity/rot30_walls_fix_r2/checkpoints/c0003024000.npz")
STATE_COUETTE = ("cases/general_geometry/taylor_couette_2d_r10/case.yaml",
                 "logs/general_geometry/regression/box_run/state_couette_r10/checkpoints/c0000002500.npz")
STATE_3D = ("cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml",
            "logs/general_geometry/regression/box_run/state_n50/checkpoints/c0000008000.npz")


def load_state(path: str) -> tuple:
    with np.load(REPOSITORY_ROOT / path) as archive:
        state = {name: archive[name] for name in archive.files if not name.startswith("_")}
        offset = float(archive["_stored_density_offset"])
    return state, offset


def a_vs_b(arguments) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["| 状态 | 粒子 | A 修正量均方根（速度 / 密度） | 最大 \\|A − B\\| / 均方根（速度 / 密度） | 近壁的最大（速度 / 密度） |",
             "|---|---|---|---|---|"]
    summary = {}
    for label, (case_path, state_path) in (("cavity_rot30_walls_250", STATE_2D), ("couette_r10", STATE_COUETTE),
                                          ("cavity3d_n50_half_spaces", STATE_3D)):
        state, offset = load_state(state_path)
        outputs = {}
        for algorithm in ("A", "B"):
            evaluation = Evaluation(case_path, MODES[algorithm], arguments.device, prescribed=(algorithm == "B"))
            try:
                rows = {name: values for name, values in state.items()}
                if algorithm == "B":
                    rows["shift"] = np.concatenate([outputs["A"]["shift"][:, :3], np.zeros((rows["shift"].shape[0], 1),
                                                                                         np.float32)], axis=1)
                rows.pop("shift_correction", None)
                evaluation.simulator.restart_init(rows, offset)
                evaluation.count = rows["position_voxel_id"].shape[0]
                evaluation.step_passes()
                outputs[algorithm] = evaluation.read(["shift", "shift_correction", "position_voxel_id"])
                case = evaluation.case
            finally:
                evaluation.destroy()
        a, b = outputs["A"]["shift_correction"].astype(np.float64), outputs["B"]["shift_correction"].astype(np.float64)
        positions = outputs["A"]["position_voxel_id"][:, :3].astype(np.float64)
        near = primitive_signed_distances(case, positions).min(axis=1) < float(case.physics.smoothing_length)
        rms_v = float(np.sqrt(np.mean(np.sum(a[:, :3] ** 2, axis=1))))
        rms_rho = float(np.sqrt(np.mean(a[:, 3] ** 2)))
        diff_v = np.linalg.norm(a[:, :3] - b[:, :3], axis=1) / rms_v
        diff_rho = np.abs(a[:, 3] - b[:, 3]) / rms_rho
        summary[label] = {"particles": int(a.shape[0]), "rms_velocity": rms_v, "rms_density": rms_rho,
                          "max_velocity": float(diff_v.max()), "max_density": float(diff_rho.max()),
                          "max_velocity_near_wall": float(diff_v[near].max()),
                          "max_density_near_wall": float(diff_rho[near].max()),
                          "rms_velocity_difference": float(np.sqrt(np.mean(diff_v ** 2)))}
        lines.append(f"| {label} | {a.shape[0]:,} | {rms_v:.2e} / {rms_rho:.2e} | {diff_v.max():.1e} / "
                     f"{diff_rho.max():.1e} | {diff_v[near].max():.1e} / {diff_rho[near].max():.1e} |")
        print(lines[-1], flush=True)
    (OUT / "a_vs_b.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "a_vs_b.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


# ------------------------------------------------------------------------------------------------ 3.5
def sentinel(arguments) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    nan = float("nan")
    lines = ["| 状态 | 算法 | 机器 | 粒子 | 未写到的行（" + ", ".join(
        ["shift", "shift_correction", "field_gradient"] + (["acceleration", "density_pressure_scratch"]
                                                           if arguments.outputs else [])) + "） |", "|---|---|---|---|---|"]
    summary = {}
    for label, (case_path, state_path) in (("cavity_rot30_walls_250", STATE_2D), ("couette_r10", STATE_COUETTE),
                                          ("cavity3d_n50_half_spaces", STATE_3D)):
        state, offset = load_state(state_path)
        for algorithm in ("A", "B"):
            evaluation = Evaluation(case_path, MODES[algorithm], arguments.device, prescribed=False)
            try:
                rows = {name: values for name, values in state.items()}
                rows.pop("shift_correction", None)
                evaluation.simulator.restart_init(rows, offset)
                evaluation.count = rows["position_voxel_id"].shape[0]
                names = ["shift", "shift_correction"] + (["field_gradient"] if algorithm == "B" else [])
                if arguments.outputs:
                    names += ["acceleration", "density_pressure_scratch"]
                for name in names:
                    evaluation.fill(name, nan)
                evaluation.step_passes()
                out = evaluation.read(names)
                missing = {}
                for name in names:
                    values = out[name]
                    if name == "shift" and algorithm == "B":
                        values = values[:, :3]                 # B: force writes (delta_r, 0)
                    missing[name] = int((~np.isfinite(values)).any(axis=1).sum())
                summary[f"{label}_{algorithm}"] = {"particles": evaluation.count, "missing": missing,
                                                   "machine": arguments.machine}
                lines.append(f"| {label} | {algorithm} | {arguments.machine} | {evaluation.count:,} | "
                             + ", ".join(f"{name} {value}" for name, value in missing.items()) + " |")
                print(lines[-1], flush=True)
            finally:
                evaluation.destroy()
    (OUT / f"sentinel_{arguments.machine}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"sentinel_{arguments.machine}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if all(value == 0 for entry in summary.values() for value in entry["missing"].values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    units_parser = commands.add_parser("units")
    units_parser.add_argument("--device", type=int, default=1)
    units_parser.add_argument("--seed", type=int, default=20261127)
    units_parser.add_argument("--tag", default="")
    ab_parser = commands.add_parser("a-vs-b")
    ab_parser.add_argument("--device", type=int, default=1)
    sentinel_parser = commands.add_parser("sentinel")
    sentinel_parser.add_argument("--device", type=int, default=1)
    sentinel_parser.add_argument("--outputs", action="store_true")
    sentinel_parser.add_argument("--machine", default="local")
    arguments = parser.parse_args()
    return {"units": units, "a-vs-b": a_vs_b, "sentinel": sentinel}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
