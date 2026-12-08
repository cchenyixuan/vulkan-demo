"""
spherical_couette_terms.py - the terms of ONE fluid particle's acceleration and density rate in a spherical Couette run
(numerics.wall_boundary crossing, a mesh region, crossing unified), recomputed on the host in float64 from a read-back
state (fast-particle brief 2026-12-08, part 3). No Vulkan import; nothing of the solver is changed.

The formulas are the shaders' (experiment/v7/shaders force.comp, correction_density.comp, wall_boundary.glsl; the
default rule set: prescribed value for the velocities, prescribed normal derivative for pressure and density):

  kernel            Wendland C4, support radius h; grad W_ij = grad_i W(|r_i - r_j|)
  volumes           fluid neighbour: m / rho_j (force takes m_i, the density pass m_j); wall record: its volume
  L_i               the six stored entries (lower triangle mirrored) of (sum_all V_j (r_j - r_i) (x) grad W_ij + xi I)^-1
  A_f^-1            the same over the fluid neighbours only
  wall pair         wall_planes_v7.pair_crossing with sigma_i = the texture's linear sample less its second-order term;
                    c_ij = 1 + d / max(phi, floor) = 1 / t_ij; x_c = r_i + s (r_j - r_i); v_w = Omega x x_c of the
                    record's body; r_j - r_j' = 2 c_1 n_1; a_w = Omega x (Omega x x_j), x_j = r_j - (r_j - r_j') / 2
  acceleration      a_p = -(1 / rho_i) sum_j V_j F_ij L grad W_ij,  F_ij = p_j + p_i where p_i > 0 or the kernel sum
                    < 0.75, else p_j - p_i; a wall's p_j - p_i = G_p . (r_j' - r_i) - rho_i a_w . (r_j - r_j'),
                    G_p = A_f^-1 sum_fluid V_j (p_j - p_i) grad W_ij
                    a_v = sum_j 10 nu V_j (v_i - v_j) . (r_i - r_j) / (r^2 + eps^2) L grad W_ij; a wall's
                    v_i - v_j = c_ij (v_i - v_w)
  density rate      (the pass of a step: x, v of that step, rho of the step before)
                    drift = -rho_i sum_j V_j (v_j - v_i) . L grad W_ij; a wall's v_j - v_i = c_ij (v_w - v_i)
                    diffusion = 2 delta h c0 sum_j psi_ij V_j / (r^2 + eps^2) (r_j - r_i) . L grad W_ij,
                    psi_ij = rho_j - rho_i; a wall's psi_ij = G . (r_j' - r_i) - (rho_i / c^2) a_w . (r_j - r_j'),
                    G = A_f^-1 sum_fluid V_j (rho_j - rho_i) grad W_ij
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Scheme:
    support: float
    spacing: float
    timestep: float
    sound: float
    viscosity: float
    omega: float                      # the inner sphere's angular velocity about z (body 1)
    rest_density: float = 1000.0
    power: float = 7.0
    delta: float = 0.1
    xi: float = 0.001
    determinant_threshold: float = 1.0e-4
    frobenius_maximum: float = 10.0
    epsilon_squared_factor: float = 0.0025
    floor_factor: float = 0.25
    sum_form_when_compressed: bool = True      # numerics.pressure_term switch (the default)

    @property
    def eos_constant(self) -> float:
        return self.rest_density * self.sound ** 2 / self.power

    @property
    def epsilon_squared(self) -> float:
        return self.epsilon_squared_factor * self.support ** 2

    @property
    def floor(self) -> float:
        return self.floor_factor * self.spacing

    def pressure(self, density):
        return self.eos_constant * ((np.asarray(density) / self.rest_density) ** self.power - 1.0)

    def sound_speed_squared(self, density: float) -> float:
        return self.power * self.eos_constant / self.rest_density * (density / self.rest_density) ** (self.power - 1.0)


def kernel(distance: np.ndarray, support: float) -> np.ndarray:
    q = distance / support
    coefficient = 495.0 / (32.0 * math.pi * support ** 3)
    return np.where(q < 1.0, coefficient * (1.0 - q) ** 6 * (q * ((35.0 / 3.0) * q + 6.0) + 1.0), 0.0)


def kernel_gradient(difference: np.ndarray, support: float) -> np.ndarray:
    """grad_i W for difference = r_i - r_j ((N, 3))."""
    distance = np.linalg.norm(difference, axis=1)
    q = distance / support
    coefficient = 495.0 / (32.0 * math.pi * support ** 4)
    slope = np.where(q < 1.0, coefficient * (1.0 - q) ** 5 * q * (-(280.0 / 3.0) * q - 56.0 / 3.0), 0.0)
    return slope[:, None] * difference / np.maximum(distance, 1e-300)[:, None]


class SignedDistanceTexture:
    """The loader's grid as the pair pass samples it: linear filter (clamped at the edge) less the second-order term."""

    def __init__(self, values: np.ndarray, origin: np.ndarray, texel: float):
        self.values = np.asarray(values, dtype=np.float64)          # [iz, iy, ix]
        self.origin = np.asarray(origin, dtype=np.float64)
        self.texel = float(texel)

    def linear(self, position: np.ndarray) -> float:
        from scipy.ndimage import map_coordinates
        index = (np.asarray(position, dtype=np.float64) - self.origin) / self.texel         # (x, y, z)
        return float(map_coordinates(self.values, [[index[2]], [index[1]], [index[0]]], order=1, mode="nearest")[0])

    def corrected(self, position: np.ndarray) -> float:
        position = np.asarray(position, dtype=np.float64)
        centre = self.linear(position)
        place = np.mod((position - self.origin) / self.texel, 1.0)
        weight = place * (1.0 - place)
        second = 0.0
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = self.texel
            second += weight[axis] * (self.linear(position + step) - 2.0 * centre + self.linear(position - step))
        return centre - 0.5 * second


class Walls:
    """The walls of a run as dumped by spherical_couette.py (pole_walls.npz): the records' fields, decoded."""

    def __init__(self, path):
        from scipy.spatial import cKDTree
        with np.load(path) as archive:
            self.positions = archive["positions"].astype(np.float64)
            self.volumes = archive["volumes"].astype(np.float64)
            self.bodies = archive["body_ids"].astype(np.int64)
            self.planes = {key: archive[f"decoded_{key}"] for key in ("normal_1", "normal_2", "offset_1", "offset_2",
                                                                      "curvature", "on_edge", "fallback", "reflex")}
            self.layers = (archive["plane_ids"] & np.uint32(0xF)).astype(np.int64)
        self.tree = cKDTree(self.positions)

    def near(self, position: np.ndarray, radius: float) -> np.ndarray:
        return np.asarray(self.tree.query_ball_point(np.asarray(position, dtype=np.float64), radius), dtype=np.int64)


def symmetric_inverse(matrix: np.ndarray, scheme: Scheme) -> tuple:
    """The shader's epilogue on M (math convention M[a, b] = sum (r_j - r_i)_a grad W_b): xi on the diagonal, the
    determinant threshold, the Frobenius cap, the six stored entries mirrored from the LOWER triangle of the inverse.
    Returns (L, determinant, condition number of the regularized matrix, valid)."""
    regular = matrix + scheme.xi * np.eye(3)
    determinant = float(np.linalg.det(regular))
    condition = float(np.linalg.cond(regular))
    if abs(determinant) <= scheme.determinant_threshold:
        return np.eye(3), determinant, condition, False
    inverse = np.linalg.inv(regular)
    frobenius = float(np.sqrt((inverse ** 2).sum()))
    if frobenius > scheme.frobenius_maximum:
        inverse = inverse * (scheme.frobenius_maximum / frobenius)
    lower = np.tril(inverse)
    return lower + lower.T - np.diag(np.diag(inverse)), determinant, condition, True


def unpack_stored_inverse(stored: np.ndarray) -> np.ndarray:
    """(m00, m11, m22, m01, m02, m12, ., .) -> the symmetric 3 x 3."""
    return np.array([[stored[0], stored[3], stored[4]], [stored[3], stored[1], stored[5]], [stored[4], stored[5], stored[2]]],
                    dtype=np.float64)


def geometry(scheme: Scheme, walls: Walls, texture: SignedDistanceTexture, position: np.ndarray,
             fluid_positions: np.ndarray, fluid_volumes: np.ndarray) -> dict:
    """Everything of the particle's neighbourhood that depends on the positions (and the neighbours' volumes) only."""
    from experiment.v7.utils import wall_planes_v7
    position = np.asarray(position, dtype=np.float64)
    difference = position - fluid_positions                                  # r_i - r_j
    distance = np.linalg.norm(difference, axis=1)
    inside = (distance < scheme.support) & (distance > 1e-12)
    fluid_gradient = kernel_gradient(difference, scheme.support) * inside[:, None]
    fluid_kernel = kernel(distance, scheme.support) * inside
    rows = walls.near(position, scheme.support)
    wall_positions = walls.positions[rows]
    wall_difference = position - wall_positions
    wall_distance = np.linalg.norm(wall_difference, axis=1)
    keep = (wall_distance < scheme.support) & (wall_distance > 1e-12)
    rows, wall_positions, wall_difference, wall_distance = rows[keep], wall_positions[keep], wall_difference[keep], \
        wall_distance[keep]
    wall_volumes = walls.volumes[rows]
    wall_gradient = kernel_gradient(wall_difference, scheme.support)
    wall_kernel = kernel(wall_distance, scheme.support)
    sigma = texture.corrected(position)
    planes = {key: value[rows] for key, value in walls.planes.items()}
    crossing = wall_planes_v7.pair_crossing(planes, wall_positions - position, np.full(rows.size, sigma))
    factor = 1.0 + crossing["depth"] / np.maximum(crossing["phi"], scheme.floor)            # 1 / t_ij
    crossing_point = position + crossing["crossing"][:, None] * (wall_positions - position)
    mirror = 2.0 * planes["offset_1"][:, None] * planes["normal_1"]                          # r_j - r_j' (a face)
    bodies = walls.bodies[rows]
    angular = np.array([0.0, 0.0, scheme.omega])
    turning = (bodies == 1)[:, None]
    wall_velocity = np.where(turning, np.cross(angular, crossing_point), 0.0)
    nearest = wall_positions - 0.5 * mirror
    wall_acceleration = np.where(turning, np.cross(angular, np.cross(angular, nearest)), 0.0)
    # the matrices: fluid only (A_f), then with the walls
    fluid_matrix = (fluid_volumes[:, None, None] * (-difference)[:, :, None] * fluid_gradient[:, None, :]).sum(axis=0)
    full_matrix = fluid_matrix + (wall_volumes[:, None, None] * (-wall_difference)[:, :, None]
                                  * wall_gradient[:, None, :]).sum(axis=0)
    correction, determinant, condition, valid = symmetric_inverse(full_matrix, scheme)
    fluid_inverse, fluid_determinant, fluid_condition, fluid_valid = symmetric_inverse(fluid_matrix, scheme)
    kernel_sum = float((fluid_volumes * fluid_kernel).sum() + (wall_volumes * wall_kernel).sum())
    return {"difference": difference, "distance": distance, "inside": inside, "fluid_gradient": fluid_gradient,
            "wall_rows": rows, "wall_difference": wall_difference, "wall_distance": wall_distance,
            "wall_volumes": wall_volumes, "wall_gradient": wall_gradient, "sigma": sigma, "phi": crossing["phi"],
            "depth": crossing["depth"], "factor": factor, "wall_velocity": wall_velocity, "mirror": mirror,
            "wall_acceleration": wall_acceleration, "correction": correction, "determinant": determinant,
            "condition": condition, "valid": valid, "fluid_inverse": fluid_inverse if fluid_valid else np.zeros((3, 3)),
            "fluid_valid": fluid_valid, "fluid_determinant": fluid_determinant, "fluid_condition": fluid_condition,
            "kernel_sum": kernel_sum, "layers": walls.layers[rows], "epsilon": crossing["epsilon"],
            "clamped": crossing["clamped"]}


def force_terms(scheme: Scheme, g: dict, velocity: np.ndarray, density: float, pressure: float, mass: float,
                fluid_velocities: np.ndarray, fluid_densities: np.ndarray, fluid_pressures: np.ndarray,
                correction: np.ndarray | None = None, fluid_inverse: np.ndarray | None = None,
                kernel_sum: float | None = None) -> dict:
    """The four parts of force's acceleration (m/s^2). correction / fluid_inverse / kernel_sum: the read-back values
    when given, else the geometry's own."""
    correction = g["correction"] if correction is None else correction
    fluid_inverse = g["fluid_inverse"] if fluid_inverse is None else fluid_inverse
    kernel_sum = g["kernel_sum"] if kernel_sum is None else kernel_sum
    sum_form = (pressure > 0.0 and scheme.sum_form_when_compressed) or kernel_sum < 0.75
    volumes = mass / fluid_densities
    corrected = g["fluid_gradient"] @ correction.T                         # L grad W (L symmetric)
    combined = fluid_pressures + pressure if sum_form else fluid_pressures - pressure
    pressure_fluid = -((volumes * combined / density)[:, None] * corrected).sum(axis=0)
    coefficient = 10.0 * scheme.viscosity
    along = ((velocity - fluid_velocities) * g["difference"]).sum(axis=1) / (g["distance"] ** 2 + scheme.epsilon_squared)
    viscous_fluid = ((coefficient * volumes * along)[:, None] * corrected).sum(axis=0)
    # the wall segment
    gradient_sum = ((volumes * (fluid_pressures - pressure))[:, None] * g["fluid_gradient"]).sum(axis=0)
    one_sided = fluid_inverse @ gradient_sum                               # G_p
    wall_corrected = g["wall_gradient"] @ correction.T
    mirror_from_self = -g["wall_difference"] - g["mirror"]                 # r_j' - r_i
    wall_pressure_difference = mirror_from_self @ one_sided + (density * (-g["wall_acceleration"]) * g["mirror"]).sum(axis=1)
    wall_combined = wall_pressure_difference + (2.0 * pressure if sum_form else 0.0)
    pressure_wall = -((g["wall_volumes"] * wall_combined / density)[:, None] * wall_corrected).sum(axis=0)
    pressure_wall_self = -((g["wall_volumes"] * (2.0 * pressure if sum_form else 0.0) / density)[:, None]
                           * wall_corrected).sum(axis=0)
    wall_along = (g["factor"] * ((velocity - g["wall_velocity"]) * g["wall_difference"]).sum(axis=1)
                  / (g["wall_distance"] ** 2 + scheme.epsilon_squared))
    viscous_wall = ((coefficient * g["wall_volumes"] * wall_along)[:, None] * wall_corrected).sum(axis=0)
    return {"pressure_fluid": pressure_fluid, "pressure_wall": pressure_wall, "pressure_wall_self": pressure_wall_self,
            "viscous_fluid": viscous_fluid, "viscous_wall": viscous_wall, "sum_form": bool(sum_form),
            "total": pressure_fluid + pressure_wall + viscous_fluid + viscous_wall, "one_sided_pressure_gradient": one_sided}


def density_terms(scheme: Scheme, g: dict, velocity: np.ndarray, density: float, fluid_velocities: np.ndarray,
                  fluid_densities: np.ndarray, fluid_masses: np.ndarray, correction: np.ndarray | None = None,
                  fluid_inverse: np.ndarray | None = None) -> dict:
    """The four parts of the density rate (kg/m^3/s): density, fluid_densities = the values BEFORE the pass (rho_n)."""
    correction = g["correction"] if correction is None else correction
    fluid_inverse = g["fluid_inverse"] if fluid_inverse is None else fluid_inverse
    volumes = fluid_masses / fluid_densities
    corrected = g["fluid_gradient"] @ correction.T
    drift_fluid = float((-density * volumes * ((fluid_velocities - velocity) * corrected).sum(axis=1)).sum())
    diffusion = 2.0 * scheme.delta * scheme.support * scheme.sound
    weight = 1.0 / (g["distance"] ** 2 + scheme.epsilon_squared)
    diffusion_fluid = float((diffusion * (fluid_densities - density) * volumes * weight
                             * ((-g["difference"]) * corrected).sum(axis=1)).sum())
    wall_corrected = g["wall_gradient"] @ correction.T
    wall_velocity_difference = g["factor"][:, None] * (g["wall_velocity"] - velocity)
    drift_wall = float((-density * g["wall_volumes"] * (wall_velocity_difference * wall_corrected).sum(axis=1)).sum())
    gradient_sum = ((volumes * (fluid_densities - density))[:, None] * g["fluid_gradient"]).sum(axis=0)
    one_sided = fluid_inverse @ gradient_sum                               # G
    mirror_from_self = -g["wall_difference"] - g["mirror"]
    psi = mirror_from_self @ one_sided + ((density / scheme.sound_speed_squared(density)) * (-g["wall_acceleration"])
                                          * g["mirror"]).sum(axis=1)
    wall_weight = 1.0 / (g["wall_distance"] ** 2 + scheme.epsilon_squared)
    diffusion_wall = float((diffusion * psi * g["wall_volumes"] * wall_weight
                            * ((-g["wall_difference"]) * wall_corrected).sum(axis=1)).sum())
    return {"drift_fluid": drift_fluid, "drift_wall": drift_wall, "diffusion_fluid": diffusion_fluid,
            "diffusion_wall": diffusion_wall, "total": drift_fluid + drift_wall + diffusion_fluid + diffusion_wall}


def viscous_stiffness(scheme: Scheme, g: dict, mass: float, fluid_densities: np.ndarray,
                      correction: np.ndarray | None = None) -> dict:
    """K with a_v = -K (v_i - v_reference): K = sum_j 10 nu V_j c_ij |W'| / (r (r^2 + eps^2)) (L e_ij) (x) (r_i - r_j)
    ... written from the pair term: a_v = sum_j k_j ((v_i - v_j) . x_ij) L grad W_ij, so K = -sum_j k_j (L grad W_ij)
    (x) x_ij. The fluid part and the wall part (3 x 3 each)."""
    correction = g["correction"] if correction is None else correction
    coefficient = 10.0 * scheme.viscosity
    volumes = mass / fluid_densities
    corrected = g["fluid_gradient"] @ correction.T
    scale = coefficient * volumes / (g["distance"] ** 2 + scheme.epsilon_squared)
    fluid = -(scale[:, None, None] * corrected[:, :, None] * g["difference"][:, None, :]).sum(axis=0)
    wall_corrected = g["wall_gradient"] @ correction.T
    wall_scale = coefficient * g["wall_volumes"] * g["factor"] / (g["wall_distance"] ** 2 + scheme.epsilon_squared)
    wall = -(wall_scale[:, None, None] * wall_corrected[:, :, None] * g["wall_difference"][:, None, :]).sum(axis=0)
    return {"fluid": fluid, "wall": wall}


def one_step_jacobian(scheme: Scheme, walls: Walls, texture: SignedDistanceTexture, position: np.ndarray,
                      velocity: np.ndarray, density: float, mass: float, fluid_positions: np.ndarray,
                      fluid_velocities: np.ndarray, fluid_densities: np.ndarray, fluid_pressures: np.ndarray,
                      fluid_masses: np.ndarray, timestep: float | None = None) -> np.ndarray:
    """The 7 x 7 Jacobian of one step of the particle with its neighbours frozen, (x, v, rho) -> (x', v', rho'):
        v' = v + dt a(x, v, rho),  x' = x + dt v',  rho' = rho + dt r(x', v', rho)
    by central differences of the host's terms (its own L, A_f^-1 and kernel sum at each perturbed place; the
    particle's pressure from the Tait equation; no shift). Units: x in dx, v in dx / dt, rho in rho0 c0... scaled so
    that the eigenvalues are those of the step map (they do not depend on the scaling)."""
    dt = scheme.timestep if timestep is None else float(timestep)

    def step(state: np.ndarray) -> np.ndarray:
        x, v, rho = state[0:3], state[3:6], float(state[6])
        volumes = fluid_masses / fluid_densities
        g = geometry(scheme, walls, texture, x, fluid_positions, volumes)
        a = force_terms(scheme, g, v, rho, float(scheme.pressure(rho)), mass, fluid_velocities, fluid_densities,
                        fluid_pressures)["total"]
        v_new = v + dt * a
        x_new = x + dt * v_new
        g_new = geometry(scheme, walls, texture, x_new, fluid_positions, volumes)
        rate = density_terms(scheme, g_new, v_new, rho, fluid_velocities, fluid_densities, fluid_masses)["total"]
        return np.concatenate([x_new, v_new, [rho + dt * rate]])

    base = np.concatenate([position, velocity, [density]])
    scales = np.array([scheme.spacing] * 3 + [scheme.spacing / dt] * 3 + [scheme.rest_density])
    steps = np.array([1e-4 * scheme.spacing] * 3 + [1e-5 * scheme.spacing / dt] * 3 + [1e-6 * scheme.rest_density])
    jacobian = np.zeros((7, 7))
    for column in range(7):
        offset = np.zeros(7)
        offset[column] = steps[column]
        jacobian[:, column] = (step(base + offset) - step(base - offset)) / (2.0 * steps[column])
    return jacobian * scales[None, :] / scales[:, None]
