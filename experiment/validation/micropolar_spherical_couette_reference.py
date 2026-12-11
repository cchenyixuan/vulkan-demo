"""
micropolar_spherical_couette_reference.py - creeping flow of a micropolar fluid between two concentric spheres that
turn about z: the radial boundary-value problem and its solution (thesis chapter 6, the 3-D example).

Model (the solver's): 0 = -grad p + (mu + kappa) lap v + kappa curl w,  0 = gamma lap w + kappa (curl v - 2 w),
div v = 0, lap w the vector Laplacian. Spheres r = R1 (angular velocity Omega_1 about z, wall micro-rotation
w_1 z^) and r = R2 (Omega_2, w_2 z^).

With spherical coordinates (r, theta from +z, phi) the fields

    v = f(r) sin(theta) e_phi,    w = A(r) cos(theta) e_r + B(r) sin(theta) e_theta,    p = const

satisfy the equations exactly (curl v = (2 f / r) cos e_r - ((r f)' / r) sin e_theta has the same angular form), and

    (mu + kappa) (f'' + 2 f' / r - 2 f / r^2) + kappa ((r B)' + A) / r = 0
    gamma (A'' + 2 A' / r - 4 (A + B) / r^2) + kappa (2 f / r - 2 A) = 0
    gamma (B'' + 2 B' / r - 2 (A + B) / r^2) - kappa ((r f)' / r + 2 B) = 0
    f(R_i) = Omega_i R_i,   A(R_i) = w_i,   B(R_i) = -w_i.

A rigid rotation (f = Omega r, A = -B = Omega) solves them; kappa = 0 gives f = a r + b / r^2. The fluid acts on
the inner sphere with the torque about z

    T = (8 pi / 3) R1^3 [mu (f' - f / r) + kappa (f' + B)] + 2 pi gamma R1^2 [(2 / 3) A' - (4 / 3) B']   at r = R1

(the stress t_kl = -p delta_kl + mu (v_l,k + v_k,l) + kappa (v_l,k - e_klm w_m) on the normal e_r, and the couple
stress gamma dw/dr); the same expression at any radius r gives the same number, the check `torque_at`.

    python -m experiment.validation.micropolar_spherical_couette_reference check
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np


def newtonian_torque(inner_radius: float, outer_radius: float, viscosity: float, inner_rate: float,
                     outer_rate: float = 0.0) -> float:
    """The torque of a Newtonian fluid (dynamic viscosity) on the inner sphere: -8 pi mu (Omega_1 - Omega_2)
    R1^3 R2^3 / (R2^3 - R1^3)."""
    return (-8.0 * math.pi * viscosity * (inner_rate - outer_rate) * inner_radius ** 3 * outer_radius ** 3
            / (outer_radius ** 3 - inner_radius ** 3))


def newtonian_profile(radius, inner_radius: float, outer_radius: float, inner_rate: float,
                      outer_rate: float = 0.0):
    """f(r) = a r + b / r^2 of the Newtonian fluid."""
    radius = np.asarray(radius, dtype=np.float64)
    difference = outer_radius ** 3 - inner_radius ** 3
    slope = (outer_rate * outer_radius ** 3 - inner_rate * inner_radius ** 3) / difference
    inverse = (inner_rate - outer_rate) * inner_radius ** 3 * outer_radius ** 3 / difference
    return slope * radius + inverse / radius ** 2


def solve(inner_radius: float, outer_radius: float, shear_viscosity: float, coupling_viscosity: float,
          spin_viscosity: float, inner_rate: float, outer_rate: float = 0.0, inner_wall_spin: float = 0.0,
          outer_wall_spin: float = 0.0, tolerance: float = 1.0e-10) -> dict:
    """The solution of the radial problem: {"solution": scipy's (its sol(r) gives f, f', A, A', B, B'), "torque":
    on the inner sphere, and the coefficients}."""
    from scipy.integrate import solve_bvp
    total = shear_viscosity + coupling_viscosity
    momentum_ratio = coupling_viscosity / total
    spin_ratio = coupling_viscosity / spin_viscosity

    def right_side(radius, state):
        velocity, velocity_slope, radial, radial_slope, polar, polar_slope = state
        return np.vstack([
            velocity_slope,
            -2.0 * velocity_slope / radius + 2.0 * velocity / radius ** 2
            - momentum_ratio * (polar + radius * polar_slope + radial) / radius,
            radial_slope,
            -2.0 * radial_slope / radius + 4.0 * (radial + polar) / radius ** 2
            - spin_ratio * (2.0 * velocity / radius - 2.0 * radial),
            polar_slope,
            -2.0 * polar_slope / radius + 2.0 * (radial + polar) / radius ** 2
            + spin_ratio * ((velocity + radius * velocity_slope) / radius + 2.0 * polar)])

    def boundary(inner, outer):
        return np.array([inner[0] - inner_rate * inner_radius, outer[0] - outer_rate * outer_radius,
                         inner[2] - inner_wall_spin, outer[2] - outer_wall_spin,
                         inner[4] + inner_wall_spin, outer[4] + outer_wall_spin])

    mesh = np.linspace(inner_radius, outer_radius, 801)
    guess = np.zeros((6, mesh.size))
    guess[0] = newtonian_profile(mesh, inner_radius, outer_radius, inner_rate, outer_rate)
    guess[1] = np.gradient(guess[0], mesh)
    result = solve_bvp(right_side, boundary, mesh, guess, tol=tolerance, max_nodes=400000)
    if not result.success:
        raise RuntimeError(f"micropolar spherical Couette: the boundary-value solver failed ({result.message})")
    coefficients = {"shear_viscosity": shear_viscosity, "coupling_viscosity": coupling_viscosity,
                    "spin_viscosity": spin_viscosity, "inner_radius": inner_radius, "outer_radius": outer_radius,
                    "inner_rate": inner_rate, "outer_rate": outer_rate, "inner_wall_spin": inner_wall_spin,
                    "outer_wall_spin": outer_wall_spin}
    solved = {"solution": result, **coefficients}
    solved["torque"] = float(torque_at(solved, inner_radius))
    return solved


def profiles(solved: dict, radius) -> dict:
    """f, A, B and their radial derivatives at the radii."""
    state = solved["solution"].sol(np.asarray(radius, dtype=np.float64))
    return {"velocity": state[0], "velocity_slope": state[1], "radial_spin": state[2], "radial_spin_slope": state[3],
            "polar_spin": state[4], "polar_spin_slope": state[5]}


def torque_from_profiles(radius, velocity, velocity_slope, radial_spin_slope, polar_spin, polar_spin_slope,
                         shear_viscosity: float, coupling_viscosity: float, spin_viscosity: float):
    """The torque about z passed across the sphere of the given radius, from f, f', A', B, B' there (module
    docstring); the fluid outside the sphere acts on what is inside it with this torque."""
    return ((8.0 * math.pi / 3.0) * radius ** 3 * (shear_viscosity * (velocity_slope - velocity / radius)
                                                   + coupling_viscosity * (velocity_slope + polar_spin))
            + 2.0 * math.pi * spin_viscosity * radius ** 2 * ((2.0 / 3.0) * radial_spin_slope
                                                              - (4.0 / 3.0) * polar_spin_slope))


def torque_at(solved: dict, radius):
    values = profiles(solved, radius)
    return torque_from_profiles(np.asarray(radius, dtype=np.float64), values["velocity"], values["velocity_slope"],
                                values["radial_spin_slope"], values["polar_spin"], values["polar_spin_slope"],
                                solved["shear_viscosity"], solved["coupling_viscosity"], solved["spin_viscosity"])


def fields(solved: dict, radius, polar_angle) -> dict:
    """v_phi, w_r, w_theta at points (r, theta)."""
    values = profiles(solved, radius)
    return {"azimuthal_velocity": values["velocity"] * np.sin(polar_angle),
            "radial_spin": values["radial_spin"] * np.cos(polar_angle),
            "polar_spin": values["polar_spin"] * np.sin(polar_angle)}


def command_check(arguments) -> int:
    inner_radius, outer_radius, rate = 0.5, 1.0, 0.2
    shear, coupling = 12.5, 37.5                         # mu, kappa with kappa / mu = 3 and mu + kappa / 2 = 31.25
    failures = 0
    for length in (0.125, 0.05, 0.02):
        spin_viscosity = length ** 2 * (4.0 * shear + 2.0 * coupling)        # l^2 = gamma / (4 mu + 2 kappa)
        solved = solve(inner_radius, outer_radius, shear, coupling, spin_viscosity, rate)
        radii = np.linspace(inner_radius, outer_radius, 9)
        torques = torque_at(solved, radii)
        spread = float(np.ptp(torques) / abs(torques.mean()))
        newtonian = newtonian_torque(inner_radius, outer_radius, shear + 0.5 * coupling, rate)
        # the residuals of the three equations by central differences of the dense solution
        dense = np.linspace(inner_radius, outer_radius, 20001)
        values = profiles(solved, dense)
        step = dense[1] - dense[0]
        second = lambda array: (array[2:] - 2.0 * array[1:-1] + array[:-2]) / step ** 2          # noqa: E731
        inner = slice(1, -1)
        r = dense[inner]
        f, fs = values["velocity"][inner], values["velocity_slope"][inner]
        a, as_ = values["radial_spin"][inner], values["radial_spin_slope"][inner]
        b, bs = values["polar_spin"][inner], values["polar_spin_slope"][inner]
        residuals = [
            (shear + coupling) * (second(values["velocity"]) + 2.0 * fs / r - 2.0 * f / r ** 2)
            + coupling * (b + r * bs + a) / r,
            spin_viscosity * (second(values["radial_spin"]) + 2.0 * as_ / r - 4.0 * (a + b) / r ** 2)
            + coupling * (2.0 * f / r - 2.0 * a),
            spin_viscosity * (second(values["polar_spin"]) + 2.0 * bs / r - 2.0 * (a + b) / r ** 2)
            - coupling * ((f + r * fs) / r + 2.0 * b)]
        scale = coupling * rate
        largest = max(float(np.abs(residual).max()) / scale for residual in residuals)
        passed = spread < 1e-7 and largest < 1e-4
        failures += int(not passed)
        print(f"l = {length:g}: torque {solved['torque']:+.8e} (Newtonian mu + kappa / 2: {newtonian:+.8e}, change "
              f"{solved['torque'] / newtonian - 1.0:+.5f}); torque across 9 radii: spread {spread:.1e}; largest "
              f"residual {largest:.1e} of kappa Omega  {'ok' if passed else 'FAILED'}")
    # the rigid rotation: both spheres at Omega with w_b = Omega
    solved = solve(inner_radius, outer_radius, shear, coupling, 0.125 ** 2 * (4.0 * shear + 2.0 * coupling), rate,
                   outer_rate=rate, inner_wall_spin=rate, outer_wall_spin=rate)
    dense = np.linspace(inner_radius, outer_radius, 201)
    values = profiles(solved, dense)
    error = max(float(np.abs(values["velocity"] - rate * dense).max()), float(np.abs(values["radial_spin"] - rate).max()),
                float(np.abs(values["polar_spin"] + rate).max()))
    passed = error < 1e-8 and abs(solved["torque"]) < 1e-6
    failures += int(not passed)
    print(f"rigid rotation: largest error {error:.1e}, torque {solved['torque']:+.1e}  {'ok' if passed else 'FAILED'}")
    # kappa -> 0: the Newtonian profile and torque
    solved = solve(inner_radius, outer_radius, 31.25, 1e-9, 1.0, rate)
    error = float(np.abs(profiles(solved, dense)["velocity"]
                         - newtonian_profile(dense, inner_radius, outer_radius, rate)).max())
    newtonian = newtonian_torque(inner_radius, outer_radius, 31.25, rate)
    passed = error < 1e-8 and abs(solved["torque"] / newtonian - 1.0) < 1e-8
    failures += int(not passed)
    print(f"kappa -> 0: largest profile error {error:.1e}, torque {solved['torque'] / newtonian - 1.0:+.1e} of the "
          f"Newtonian  {'ok' if passed else 'FAILED'}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    arguments = parser.parse_args()
    return command_check(arguments)


if __name__ == "__main__":
    sys.exit(main())
