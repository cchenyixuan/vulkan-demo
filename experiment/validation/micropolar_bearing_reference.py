"""
micropolar_bearing_reference.py - creeping flow of a micropolar fluid between two eccentric cylinders, the inner one
turning: a spectral solution in bipolar coordinates (thesis chapter 6, the reference of the journal-bearing runs).

Model (the solver's): 0 = -grad p + (mu + kappa) lap v + kappa curl w,  0 = gamma lap w + kappa (curl v - 2 w),
div v = 0, in the plane; w = w_b on the walls. With the stream function (v = (psi_y, -psi_x)) and the vorticity
omega = -lap psi the curl of the momentum equation is lap q = 0, q = (mu + kappa) omega - kappa w, and
grad p = -curl (q z^): q + i p is an analytic function.

Coordinates: z = x + i y = a coth(zeta / 2), zeta = xi + i eta (an analytic map, scale factor h = a / (cosh xi -
cos eta), lap = (d_xi^2 + d_eta^2) / h^2); the circles xi = xi_1 (inner, radius a / sinh xi_1) and xi = xi_2 (outer)
are the two cylinders, eta is periodic. On the rectangle

    L psi + h^2 omega = 0,   L ((mu + kappa) omega - kappa w) = 0,   gamma L w + kappa h^2 (omega - 2 w) = 0,
    L = d_xi^2 + d_eta^2,

with psi = 0 and psi_xi = 0 on the outer wall, psi = Q (an unknown, the flux between the cylinders) and
psi_xi = -h v_t on the inner one (v_t the wall's velocity along e_eta), w = w_b, and the pressure single-valued:
the integral of q_xi over eta vanishes on the inner wall. Chebyshev collocation in xi, Fourier collocation in eta,
one sparse linear system.

The fluid acts on the inner cylinder (normal n into the fluid, t = z^ x n, the wall turning at Omega) with the
traction -p n + [mu (omega - 2 Omega) + kappa (omega - Omega - w_b)] t and the couple gamma dw/dn; p follows from
p_eta = q_xi.

The results are given in the frame of the runs: the outer cylinder about the origin, the inner one about (e, 0)
(the narrowest gap on the +x side), angles counter-clockwise from +x about the inner axis.

    python -m experiment.validation.micropolar_bearing_reference check
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from experiment.validation import micropolar_eccentric_reference as stokes


def chebyshev(count: int) -> tuple:
    """Nodes cos(pi j / count), j = 0 .. count, and the differentiation matrix on them (Trefethen)."""
    nodes = np.cos(math.pi * np.arange(count + 1) / count)
    scale = np.ones(count + 1)
    scale[0] = scale[-1] = 2.0
    scale *= (-1.0) ** np.arange(count + 1)
    difference = nodes[:, None] - nodes[None, :]
    matrix = (scale[:, None] / scale[None, :]) / (difference + np.eye(count + 1))
    matrix -= np.diag(matrix.sum(axis=1))
    return nodes, matrix


def fourier(count: int) -> tuple:
    """Equispaced angles and the first and second differentiation matrices of the trigonometric interpolant."""
    angles = 2.0 * math.pi * np.arange(count) / count
    difference = angles[:, None] - angles[None, :]
    sign = (-1.0) ** (np.arange(count)[:, None] - np.arange(count)[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        first = 0.5 * sign / np.tan(0.5 * difference)
        second = -0.5 * sign / np.sin(0.5 * difference) ** 2
    np.fill_diagonal(first, 0.0)
    np.fill_diagonal(second, -(count ** 2) / 12.0 - 1.0 / 6.0)
    return angles, first, second


def solve(inner_radius: float, outer_radius: float, offset: float, shear_viscosity: float, coupling_viscosity: float,
          spin_viscosity: float, rate: float, wall_spin: float = 0.0, radial_points: int = 36,
          angular_points: int = 128) -> dict:
    """The flow for the inner cylinder turning at `rate` with the wall micro-rotation `wall_spin` (the outer one at
    rest with w = 0). Returns the force and the torque of the fluid on the inner cylinder in the frame of the
    runs, and the fields on the grid (for `evaluate`)."""
    from scipy.sparse import bmat, csr_matrix, diags, identity, kron, lil_matrix
    from scipy.sparse.linalg import spsolve
    geometry = stokes.bipolar_parameters(inner_radius, outer_radius, offset)
    half_distance = geometry["half_distance"]
    inner_coordinate, outer_coordinate = geometry["inner_coordinate"], geometry["outer_coordinate"]
    nodes, node_derivative = chebyshev(radial_points)
    xi = outer_coordinate + (inner_coordinate - outer_coordinate) * (nodes + 1.0) / 2.0      # index 0: the inner wall
    xi_derivative = node_derivative * 2.0 / (inner_coordinate - outer_coordinate)
    eta, eta_first, eta_second = fourier(angular_points)
    rows, columns = radial_points + 1, angular_points
    size = rows * columns
    zeta = xi[:, None] + 1j * eta[None, :]
    position = half_distance / np.tanh(0.5 * zeta)
    map_derivative = -0.5 * half_distance / np.sinh(0.5 * zeta) ** 2                         # dz / dzeta
    scale = np.abs(map_derivative)
    unit_xi = map_derivative / scale
    unit_eta = 1j * unit_xi
    inner_centre = half_distance / math.tanh(inner_coordinate)
    outer_centre = half_distance / math.tanh(outer_coordinate)
    wall_velocity = 1j * rate * (position[0] - inner_centre)
    tangential = (np.conj(unit_eta[0]) * wall_velocity).real

    eye_rows, eye_columns = identity(rows, format="csr"), identity(columns, format="csr")
    d_xi = kron(csr_matrix(xi_derivative), eye_columns, format="csr")
    laplace = (kron(csr_matrix(xi_derivative @ xi_derivative), eye_columns, format="csr")
               + kron(eye_rows, csr_matrix(eta_second), format="csr"))
    scale_square = diags((scale ** 2).ravel())
    interior = np.ones((rows, columns), dtype=bool)
    interior[0, :] = interior[-1, :] = False
    keep = diags(interior.ravel().astype(float))
    wall = diags((~interior).ravel().astype(float))
    inner_rows = np.zeros((rows, columns), dtype=bool)
    inner_rows[0, :] = True
    inner_select = diags(inner_rows.ravel().astype(float))
    total = shear_viscosity + coupling_viscosity

    # blocks over (psi, omega, w); the walls' rows replace the equations there
    stream_block = [keep @ laplace + wall, keep @ scale_square, None]
    vorticity_block = [wall @ d_xi, total * (keep @ laplace), -coupling_viscosity * (keep @ laplace)]
    spin_block = [None, coupling_viscosity * (keep @ scale_square),
                  spin_viscosity * (keep @ laplace) - 2.0 * coupling_viscosity * (keep @ scale_square) + wall]
    flux_column = lil_matrix((3 * size, 1))
    flux_column[np.arange(columns), 0] = -1.0                                  # psi = Q on the inner wall
    flux_row = lil_matrix((1, 3 * size + 1))
    inner_derivative = d_xi[:columns, :]                                       # d_xi at the inner wall's nodes
    summed = np.asarray(inner_derivative.sum(axis=0)).ravel()
    flux_row[0, size:2 * size] = total * summed
    flux_row[0, 2 * size:3 * size] = -coupling_viscosity * summed
    matrix = bmat([[bmat([stream_block, vorticity_block, spin_block]), flux_column], [flux_row[:, :3 * size],
                                                                                    flux_row[:, 3 * size:]]],
                  format="csc")
    right = np.zeros(3 * size + 1)
    right[size:size + columns] = -scale[0] * tangential                        # psi_xi = -h v_t on the inner wall
    right[2 * size:2 * size + columns] = wall_spin                             # w = w_b on the inner wall
    solution = spsolve(matrix, right)
    stream = solution[:size].reshape(rows, columns)
    vorticity = solution[size:2 * size].reshape(rows, columns)
    spin = solution[2 * size:3 * size].reshape(rows, columns)
    flux = float(solution[-1])

    harmonic = total * vorticity - coupling_viscosity * spin
    harmonic_xi = xi_derivative @ harmonic
    # p_eta = q_xi: the antiderivative in eta of the Fourier series (its mean over eta vanishes at every xi)
    wave = np.fft.fftfreq(columns, d=1.0 / columns)
    transformed = np.fft.fft(harmonic_xi, axis=1)
    divisor = np.where(wave != 0.0, 1j * wave, 1.0)
    transformed = np.where(wave != 0.0, transformed / divisor, 0.0)
    pressure = np.fft.ifft(transformed, axis=1).real
    mean_drift = float(np.abs(harmonic_xi.mean(axis=1)).max() / np.abs(harmonic_xi).max())

    # the inner wall: the normal into the fluid is -e_xi, t = z^ x n, the arc h d eta
    normal = -unit_xi[0]
    tangent = 1j * normal
    arc = scale[0] * 2.0 * math.pi / columns
    shear = (shear_viscosity * (vorticity[0] - 2.0 * rate)
             + coupling_viscosity * (vorticity[0] - rate - wall_spin))
    traction = -pressure[0] * normal + shear * tangent
    force = (traction * arc).sum()
    spin_normal = -(xi_derivative @ spin)[0] / scale[0]
    torque = float((inner_radius * shear * arc).sum() + spin_viscosity * (spin_normal * arc).sum())
    return {"force": [float(-force.real), float(-force.imag)], "torque": torque, "flux": flux,
            "pressure_force": [float((pressure[0] * normal * arc).sum().real),
                               float((pressure[0] * normal * arc).sum().imag)],
            "couple_torque": float(spin_viscosity * (spin_normal * arc).sum()),
            "mean_drift": mean_drift, "xi": xi, "eta": eta, "half_distance": half_distance,
            "outer_centre": outer_centre, "inner_centre": inner_centre, "offset": offset,
            "inner_radius": inner_radius, "fields": {"stream": stream, "vorticity": vorticity, "spin": spin,
                                                     "pressure": pressure}}


def evaluate(solved: dict, points: np.ndarray, names=("pressure", "spin", "vorticity")) -> dict:
    """The fields at points (n, 2) of the runs' frame (inside the fluid): Fourier interpolation in eta, barycentric
    Chebyshev interpolation in xi."""
    half_distance = solved["half_distance"]
    position = solved["outer_centre"] - (points[:, 0] + 1j * points[:, 1])              # the turn by pi
    zeta = np.log((position + half_distance) / (position - half_distance))
    xi, eta = zeta.real, np.mod(zeta.imag, 2.0 * math.pi)
    nodes = solved["xi"]
    count = nodes.size - 1
    weights = np.ones(count + 1)
    weights[0] = weights[-1] = 0.5
    weights *= (-1.0) ** np.arange(count + 1)
    difference = xi[:, None] - nodes[None, :]
    exact = np.abs(difference) < 1e-14
    difference = np.where(exact, 1.0, difference)
    barycentric = weights[None, :] / difference
    barycentric = np.where(exact.any(axis=1)[:, None], exact.astype(float), barycentric)
    barycentric /= barycentric.sum(axis=1)[:, None]
    columns = solved["eta"].size
    wave = np.fft.fftfreq(columns, d=1.0 / columns)
    phase = np.exp(1j * eta[:, None] * wave[None, :])
    result = {}
    for name in names:
        coefficients = np.fft.fft(solved["fields"][name], axis=1) / columns          # (xi nodes, modes)
        at_nodes = (phase @ coefficients.T).real                                       # (points, xi nodes)
        result[name] = (barycentric * at_nodes).sum(axis=1)
    return result


def command_check(arguments) -> int:
    inner_radius, outer_radius, rate = 0.8, 1.0, 1.25
    far_viscosity = 200.0                                    # mu + kappa / 2
    failures = 0
    # kappa -> 0 against the closed form of the Stokes flow
    for eccentricity in (0.3, 0.6):
        offset = eccentricity * (outer_radius - inner_radius)
        exact = stokes.stokes_force_and_torque(inner_radius, outer_radius, offset, far_viscosity, rate)
        solved = solve(inner_radius, outer_radius, offset, far_viscosity, 1e-9, 1.0, rate)
        force_error = math.hypot(solved["force"][0] - exact["force"][0], solved["force"][1] - exact["force"][1]) \
            / abs(exact["force"][1])
        torque_error = abs(solved["torque"] / exact["inner_torque"] - 1.0)
        passed = force_error < 1e-8 and torque_error < 1e-8
        failures += int(not passed)
        print(f"kappa -> 0, eps {eccentricity}: force ({solved['force'][0]:+.3e}, {solved['force'][1]:+.8e}) against "
              f"(0, {exact['force'][1]:+.8e}): {force_error:.1e}; torque {solved['torque']:+.8e} against "
              f"{exact['inner_torque']:+.8e}: {torque_error:.1e}  {'ok' if passed else 'FAILED'}")
    # nearly concentric against the closed form of the micropolar Couette flow
    from experiment.validation import micropolar_couette_reference as couette
    shear, coupling = far_viscosity / 2.5, 3.0 * far_viscosity / 2.5
    for length, wall_spin in ((0.02, 0.0), (0.05, 0.0), (0.02, rate)):
        spin_viscosity = length ** 2 * (4.0 * shear + 2.0 * coupling)
        closed = couette.solve_micropolar_couette(inner_radius, outer_radius, shear, coupling, spin_viscosity,
                                                  rate * inner_radius, 0.0, wall_spin, 0.0)
        closed_torque = couette.torque_per_unit_length_from_constant(closed)
        solved = solve(inner_radius, outer_radius, 1e-4, shear, coupling, spin_viscosity, rate, wall_spin=wall_spin)
        error = abs(solved["torque"] / closed_torque - 1.0)
        passed = error < 1e-6
        failures += int(not passed)
        print(f"eps 5e-4, l {length}, w_b {wall_spin:g}: torque {solved['torque']:+.8e} against the closed form "
              f"{closed_torque:+.8e}: {error:.1e}  {'ok' if passed else 'FAILED'}")
    # the resolution: the bearing of the runs at two grids
    spin_viscosity = 0.02 ** 2 * (4.0 * shear + 2.0 * coupling)
    coarse = solve(inner_radius, outer_radius, 0.12, shear, coupling, spin_viscosity, rate, radial_points=28,
                   angular_points=96)
    fine = solve(inner_radius, outer_radius, 0.12, shear, coupling, spin_viscosity, rate, radial_points=44,
                 angular_points=160)
    change = max(abs(coarse["force"][1] / fine["force"][1] - 1.0), abs(coarse["torque"] / fine["torque"] - 1.0))
    passed = change < 1e-7 and abs(fine["force"][0]) < 1e-7 * abs(fine["force"][1])
    failures += int(not passed)
    print(f"eps 0.6, m 5: force ({fine['force'][0]:+.2e}, {fine['force'][1]:+.8e}), torque {fine['torque']:+.8e}; "
          f"28 x 96 against 44 x 160: {change:.1e}; mean of q_xi over eta {fine['mean_drift']:.1e}  "
          f"{'ok' if passed else 'FAILED'}")
    newtonian = stokes.stokes_force_and_torque(inner_radius, outer_radius, 0.12, far_viscosity, rate)
    print(f"  against the Newtonian fluid of mu + kappa / 2: load {fine['force'][1] / newtonian['force'][1] - 1.0:+.5f}, "
          f"torque {fine['torque'] / newtonian['inner_torque'] - 1.0:+.5f}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    arguments = parser.parse_args()
    return command_check(arguments)


if __name__ == "__main__":
    sys.exit(main())
