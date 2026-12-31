"""free_surface_offline_checks.py - three checks of the free-surface configuration on states that exist already (no
card needed; claude/free_surface_dam_break.md, section 8.8.5).

    eigenvalues   --state STATE.npz [STATE.npz ...] --case CASE.yaml
    pair-energy   --state STATE.npz [STATE.npz ...] --case CASE.yaml --out FILE.npz
    probe-shift   --regions DIR --case CASE.yaml [--label NAME]

eigenvalues: lambda_i of every fluid particle of a full state, recomputed as the first sweep does (M_i = sum_j V_j
(r_j - r_i) (x) grad W_ij over fluid and wall neighbours, V_j = m / rho_j, xi on the diagonal, inverse capped at
Frobenius norm 10, singular below the determinant threshold; lambda_i = f / largest eigenvalue of the inverse, 0 when
singular). Printed: of the fluid particles with lambda < 0.95, the shares in [0.70, 0.80) and [0.80, 0.88) - how many
sit next to the threshold 0.75 that switches the kernel gradient correction, and how many next to 0.88.

pair-energy: the power that the tracked pressure pair (P_i + P_j) L_i adds to the flow beyond its symmetric
counterpart P_i L_i + P_j L_j,

    dE/dt = - sum_i sum_j V_i V_j P_j v_i . (L_i - L_j) grad W_ij     (fluid pairs only; positive = energy added),

with L_i = f I for lambda_i <= 0.75 (or singular) and the capped inverse otherwise, per unit mass of the fluid.
Stored per state with the time; the integral over the states' times is printed.

probe-shift: the largest water height 0.8 to 3 s at the probe H2 when the probe is moved by -2, -1, 0, 1, 2 cm in x
(from the cropped regions of a run, which reach 5 cm to each side of the probe; the probe's radius is 3 cm).

Kernel: Wendland C4 with radius h, the particle volume calibrated as in the solver (kernel sum without the particle
itself = 1 on the rest lattice)."""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import spheric2_probes  # noqa: E402

REGULARIZATION_XI = 0.001
DETERMINANT_THRESHOLD = 1.0e-4
FROBENIUS_MAXIMUM = 10.0
THRESHOLD = 0.75
REST_DENSITY = 1000.0


def kernel(distance: np.ndarray, radius: float) -> np.ndarray:
    ratio = distance / radius
    return 495.0 / (32.0 * np.pi * radius ** 3) * (1.0 - ratio) ** 6 * (1.0 + 6.0 * ratio + 35.0 / 3.0 * ratio ** 2)


def kernel_slope_over_distance(distance: np.ndarray, radius: float) -> np.ndarray:
    """(dW/dr) / r: grad W_ij = this x (r_i - r_j)."""
    ratio = distance / radius
    return 495.0 / (32.0 * np.pi * radius ** 5) * (1.0 - ratio) ** 5 * (-56.0 / 3.0 - 280.0 / 3.0 * ratio)


def calibrated_volume(spacing: float, radius: float) -> float:
    reach = int(np.ceil(radius / spacing))
    axis = np.arange(-reach, reach + 1) * spacing
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = np.linalg.norm(grid, axis=1)
    inside = (distance > 0.0) & (distance < radius)
    return 1.0 / float(kernel(distance[inside], radius).sum())


def slab_pairs(position: np.ndarray, radius: float, slab_width: float):
    """Yields (i, j) index arrays of all ordered pairs closer than radius with i in a slab of x, slab by slab."""
    from scipy.spatial import cKDTree
    order = np.argsort(position[:, 0], kind="stable")
    x = position[order, 0]
    low = x[0]
    while low <= x[-1]:
        high = low + slab_width
        first, last = np.searchsorted(x, [low - radius, high + radius])
        local = order[first:last].astype(np.int32)
        tree = cKDTree(position[local])
        pairs = tree.query_pairs(radius, output_type="ndarray")
        left, right = local[pairs[:, 0]], local[pairs[:, 1]]
        del pairs
        in_slab = (position[local, 0] >= low) & (position[local, 0] < high)
        inside = np.zeros(position.shape[0], dtype=bool)
        inside[local[in_slab]] = True
        own_left, own_right = inside[left], inside[right]
        yield (np.concatenate([left[own_left], right[own_right]]),
               np.concatenate([right[own_left], left[own_right]]))
        low = high


def correction_matrices(position, volume, fluid, radius, slab_width):
    """lambda_i (0 for a singular matrix), the tracked build's L_i and the singular flag, for the fluid particles
    (arrays over all particles; wall rows are not used)."""
    count = position.shape[0]
    matrix = np.zeros((count, 3, 3))
    for index_i, index_j in slab_pairs(position, radius, slab_width):
        keep = fluid[index_i]
        index_i, index_j = index_i[keep], index_j[keep]
        difference = position[index_j] - position[index_i]                       # r_j - r_i
        distance = np.linalg.norm(difference, axis=1)
        weight = -volume[index_j] * kernel_slope_over_distance(distance, radius)  # grad W_ij = slope (r_i - r_j)
        for row in range(3):
            for column in range(row, 3):
                matrix[:, row, column] += np.bincount(index_i, weights=weight * difference[:, row] * difference[:, column],
                                                      minlength=count)
    matrix[:, 1, 0], matrix[:, 2, 0], matrix[:, 2, 1] = matrix[:, 0, 1], matrix[:, 0, 2], matrix[:, 1, 2]
    matrix[fluid] += REGULARIZATION_XI * np.eye(3)
    matrix[~fluid] = np.eye(3)
    singular = np.abs(np.linalg.det(matrix)) <= DETERMINANT_THRESHOLD
    matrix[singular] = np.eye(3)
    inverse = np.linalg.inv(matrix)
    frobenius = np.sqrt(np.sum(inverse * inverse, axis=(1, 2)))
    inverse *= np.where(frobenius > FROBENIUS_MAXIMUM, FROBENIUS_MAXIMUM / frobenius, 1.0)[:, None, None]
    largest = np.linalg.eigvalsh(inverse)[:, -1]
    return np.where(singular | (largest <= 0.0), 0.0, 1.0 / largest), inverse, singular


def load_state(path: str, case: str):
    import yaml
    physics = yaml.safe_load(pathlib.Path(case).read_text(encoding="utf-8"))["physics"]
    radius = float(physics["h"])
    spacing = 2.0 * float(physics["particle_radius"])
    time_step = float(physics["cfl"]) * radius / float(physics["speed_of_sound"])
    with np.load(path) as stored:
        material = stored["material"]
        state = {"position": stored["position"].astype(np.float64), "velocity": stored["velocity"].astype(np.float64),
                 "density": stored["density"].astype(np.float64), "pressure": stored["pressure"].astype(np.float64),
                 "fluid": material == material.min()}
    rest_volume = calibrated_volume(spacing, radius)
    state["volume"] = rest_volume * REST_DENSITY / state["density"]
    state["fraction"] = 1.0 / (1.0 + rest_volume * float(kernel(np.zeros(1), radius)[0]))
    state["mass"] = rest_volume * REST_DENSITY
    state["time"] = int(pathlib.Path(path).stem.split("_")[1]) * time_step
    return state, radius, spacing


def eigenvalues(arguments) -> int:
    print("state, time (s) | fluid particles | lambda < 0.95 | of those in [0.70, 0.80) / [0.80, 0.88) | singular |"
          " lambda <= 0.75 | <= 0.88")
    for path in arguments.state:
        state, radius, spacing = load_state(path, arguments.case)
        smallest, _, singular = correction_matrices(state["position"], state["volume"], state["fluid"], radius,
                                                    arguments.slab_cells * radius)
        value = state["fraction"] * smallest[state["fluid"]]
        below = value < 0.95
        near_low = (value >= 0.70) & (value < 0.80)
        near_high = (value >= 0.80) & (value < 0.88)
        print(f"{pathlib.Path(path).parent.parent.name}/{pathlib.Path(path).stem}  {state['time']:.2f} | "
              f"{value.size:,} | {int(below.sum()):,} ({100.0 * below.mean():.1f} %) | "
              f"{100.0 * near_low.sum() / below.sum():.1f} % / {100.0 * near_high.sum() / below.sum():.1f} % | "
              f"{int(singular[state['fluid']].sum()):,} | {int((value <= 0.75).sum()):,} | "
              f"{int((value <= 0.88).sum()):,}", flush=True)
        if arguments.histogram:
            edges = np.arange(0.0, 1.0001, 0.05)
            counts, _ = np.histogram(value, bins=edges)
            print("    lambda histogram, bins of 0.05 from 0: " + " ".join(str(int(count)) for count in counts))
    return 0


def pair_energy(arguments) -> int:
    rows = {name: [] for name in ("time", "power", "kinetic", "fluid_particles", "free_surface_particles")}
    first_count = None
    for path in arguments.state:
        state, radius, spacing = load_state(path, arguments.case)
        fluid, position, volume = state["fluid"], state["position"], state["volume"]
        smallest, inverse, singular = correction_matrices(position, volume, fluid, radius, arguments.slab_cells * radius)
        fraction = state["fraction"]
        plain = singular | (fraction * smallest <= THRESHOLD)
        correction = np.where(plain[:, None, None], fraction * np.eye(3), inverse)
        power = 0.0
        for index_i, index_j in slab_pairs(position, radius, arguments.slab_cells * radius):
            keep = fluid[index_i] & fluid[index_j]
            index_i, index_j = index_i[keep], index_j[keep]
            difference = position[index_i] - position[index_j]                       # r_i - r_j
            distance = np.linalg.norm(difference, axis=1)
            gradient = kernel_slope_over_distance(distance, radius)[:, None] * difference
            corrected = np.einsum("nab,nb->na", correction[index_i] - correction[index_j], gradient)
            power -= float(np.sum(volume[index_i] * volume[index_j] * state["pressure"][index_j]
                                  * np.einsum("na,na->n", state["velocity"][index_i], corrected)))
        count = int(fluid.sum())
        first_count = first_count or count
        rows["time"].append(state["time"])
        rows["power"].append(power / (first_count * state["mass"]))
        rows["kinetic"].append(0.5 * float(np.sum(state["velocity"][fluid] ** 2)) / first_count)
        rows["fluid_particles"].append(count)
        rows["free_surface_particles"].append(int(plain[fluid].sum()))
        print(f"  t = {state['time']:.3f} s: power {rows['power'][-1]:+.5f} W/kg, kinetic energy "
              f"{rows['kinetic'][-1]:.4f} J/kg, {rows['free_surface_particles'][-1]:,} of {count:,} with plain sums",
              flush=True)
    arrays = {name: np.asarray(values) for name, values in rows.items()}
    np.savez(arguments.out, **arrays)
    if len(arrays["time"]) > 1:
        work = float(np.sum(0.5 * (arrays["power"][1:] + arrays["power"][:-1]) * np.diff(arrays["time"])))
        print(f"{arguments.out}: integral of the power from {arrays['time'][0]:.2f} to {arrays['time'][-1]:.2f} s "
              f"{work:+.5f} J/kg")
    return 0


def probe_shift(arguments) -> int:
    spacing, _, _, _, _ = spheric2_probes.our_case(arguments.case)
    shifts = (-0.02, -0.01, 0.0, 0.01, 0.02)
    times, heights = [], {shift: [] for shift in shifts}
    radius = spheric2_probes.HEIGHT_RADIUS
    for path in sorted(pathlib.Path(arguments.regions).glob("step_*.npz")):
        with np.load(path) as stored:
            time_value = float(stored["time"])
            if not 0.7 <= time_value <= 3.1:
                continue
            position = stored["position"].astype(np.float64)
        times.append(time_value)
        for shift in shifts:
            ratio = np.hypot(position[:, 0] - (spheric2_probes.HEIGHT_PROBES["H2"] + shift),
                             position[:, 1] - spheric2_probes.CENTRE_LINE) / radius
            column = ratio < 1.0
            weight = 7.0 / (np.pi * radius ** 2) * (1.0 - ratio[column]) ** 4 * (1.0 + 4.0 * ratio[column])
            heights[shift].append(float(weight.sum()) * spacing ** 3)
    times = np.asarray(times)
    span = (times >= 0.8) & (times <= 3.0)
    line = f"{arguments.label or pathlib.Path(arguments.regions).parent.name}: H2 peak 0.8-3 s (m at s), probe moved by"
    for shift in shifts:
        values = np.asarray(heights[shift])
        index = int(np.argmax(np.where(span, values, -1.0)))
        line += f"  {100 * shift:+.0f} cm: {values[index]:.3f} at {times[index]:.2f}"
    print(line)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("eigenvalues", "pair-energy"):
        sub = commands.add_parser(name)
        sub.add_argument("--state", nargs="+", required=True)
        sub.add_argument("--case", required=True)
        sub.add_argument("--slab-cells", type=float, default=1.0,
                         help="width of a slab of x in kernel radii (memory: a slab of the 5 mm reservoir one "
                              "radius wide holds about 46 million pairs; with 8 the process took 27 GB)")
        if name == "eigenvalues":
            sub.add_argument("--histogram", action="store_true")
        else:
            sub.add_argument("--out", required=True)
    shift = commands.add_parser("probe-shift")
    shift.add_argument("--regions", required=True)
    shift.add_argument("--case", required=True)
    shift.add_argument("--label", default=None)
    arguments = parser.parse_args()
    return {"eigenvalues": eigenvalues, "pair-energy": pair_energy, "probe-shift": probe_shift}[arguments.command](
        arguments)


if __name__ == "__main__":
    raise SystemExit(main())
