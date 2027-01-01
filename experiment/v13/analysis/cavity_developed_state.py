"""cavity_developed_state.py - a lid-driven cavity case that starts in a developed flow, for timing runs.

The paper's timings start from the rest lattice and run a few thousand steps: the particles have hardly moved, so
neither the loss of memory order between two defrags nor the cost of a disordered arrangement shows. These commands
build the same case in a developed state (claude/reorder_interval.md, section 3):

    warm        --case-dir cases/aligned/cavity2d_n2840 --snapshot STEADY.npz
        writes, beside case.yaml: case_adami.yaml (the case with numerics.wall_boundary: adami, from rest),
        warm_velocity.npy (the steady velocity field of the snapshot interpolated onto the fluid particles) and
        case_adami_warm.yaml (the adami case starting with that velocity on the rest lattice, density rho0).
        STEADY.npz: a snapshot of the validation runner (positions, velocities, material; the 2-D cavity
        [-0.5, 0.5]^2 with the lid on top moving in +x). Its fluid velocities are averaged on a grid of
        --grid cells a side and interpolated bilinearly. A 3-D case takes the field in the plane of the lid's
        motion (x) and the lid's normal, the same along the third axis, with no velocity along it.

    from-state  --case-dir cases/aligned/cavity2d_n2840 --state STATE.npz [--name developed]
        STATE.npz: the --dump-state of a run of the case. Writes <name>_fluid.npy, <name>_velocity.npy,
        <name>_density.npy and case_adami_<name>.yaml: the adami case whose fluid starts at the dumped positions
        with the dumped velocities and densities (walls and lid from the case's own files). Not an exact restart
        (the half-step velocity, the shift and the wall pressure are rebuilt), but the same arrangement.
"""
import argparse
import pathlib
import sys

import numpy as np

REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY))
from experiment.v13.utils.case_loader_v13 import _load_particle_positions  # noqa: E402

FLUID_ENTRY = "    - {file: domain.obj,   material: stick_water}\n"
CADENCE_LINE = "  defrag_cadence: 1000\n"


def case_text_adami(case_directory: pathlib.Path) -> str:
    text = (case_directory / "case.yaml").read_text(encoding="utf-8")
    if "wall_boundary:" in text:
        raise SystemExit(f"{case_directory}/case.yaml sets wall_boundary already")
    if text.count(CADENCE_LINE) != 1 or text.count(FLUID_ENTRY) != 1:
        raise SystemExit(f"{case_directory}/case.yaml: expected one '{CADENCE_LINE.strip()}' line and one fluid "
                         f"entry '{FLUID_ENTRY.strip()}'")
    return text.replace(CADENCE_LINE, CADENCE_LINE + "  wall_boundary: adami   # the walls of the paper's revision\n")


def axes_of_case(fluid: np.ndarray, lid: np.ndarray) -> tuple:
    """(lid normal axis, spanwise axis or None, spacing): the lid sits beyond the fluid along its normal."""
    extent = np.ptp(fluid, axis=0)
    used = [axis for axis in range(3) if extent[axis] > 0.0]
    normal = next(axis for axis in used if axis != 0 and lid[:, axis].min() > fluid[:, axis].max())
    spanwise = next((axis for axis in used if axis not in (0, normal)), None)
    coordinates = np.unique(np.round(fluid[:200000, 0], 9))
    spacing = float(np.median(np.diff(coordinates)))
    return normal, spanwise, spacing


def steady_field(snapshot_path: str, grid: int) -> tuple:
    """Cell means of the snapshot's fluid velocity on grid x grid cells over [-0.5, 0.5]^2: (u, v), indexed
    [column along x, row along the lid normal]; empty cells take the mean of their filled neighbours."""
    with np.load(snapshot_path) as stored:
        fluid = stored["material"] == 0
        position = stored["positions"][fluid].astype(np.float64)
        velocity = stored["velocities"][fluid].astype(np.float64)
    column = np.clip(np.floor((position[:, 0] + 0.5) * grid).astype(np.int64), 0, grid - 1)
    row = np.clip(np.floor((position[:, 1] + 0.5) * grid).astype(np.int64), 0, grid - 1)
    flat = column * grid + row
    count = np.bincount(flat, minlength=grid * grid).astype(np.float64)
    fields = []
    for component in range(2):
        total = np.bincount(flat, weights=velocity[:, component], minlength=grid * grid)
        mean = np.where(count > 0, total / np.maximum(count, 1.0), np.nan).reshape(grid, grid)
        while np.isnan(mean).any():
            padded = np.pad(mean, 1, mode="edge")
            neighbours = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
            mean = np.where(np.isnan(mean), np.nanmean(neighbours, axis=0), mean)
        fields.append(mean)
    return fields[0], fields[1], int((count == 0).sum())


def bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """field at the cell centres of a grid over [-0.5, 0.5]^2, sampled at (x, y); clamped at the border."""
    grid = field.shape[0]
    column = np.clip((x + 0.5) * grid - 0.5, 0.0, grid - 1.0)
    row = np.clip((y + 0.5) * grid - 0.5, 0.0, grid - 1.0)
    column_low = np.minimum(np.floor(column).astype(np.int64), grid - 2)
    row_low = np.minimum(np.floor(row).astype(np.int64), grid - 2)
    column_share, row_share = column - column_low, row - row_low
    return ((1.0 - column_share) * (1.0 - row_share) * field[column_low, row_low]
            + column_share * (1.0 - row_share) * field[column_low + 1, row_low]
            + (1.0 - column_share) * row_share * field[column_low, row_low + 1]
            + column_share * row_share * field[column_low + 1, row_low + 1])


def warm(arguments) -> int:
    case_directory = pathlib.Path(arguments.case_dir)
    fluid = _load_particle_positions((case_directory / "domain.obj").resolve()).astype(np.float64)
    lid = _load_particle_positions((case_directory / "wall_top.obj").resolve()).astype(np.float64)
    normal, spanwise, spacing = axes_of_case(fluid, lid)
    field_u, field_v, empty = steady_field(arguments.snapshot, arguments.grid)
    # the cavity is 1 m along x and along the lid normal; fluid particles sit at the cell centres
    x = fluid[:, 0] - (fluid[:, 0].min() - 0.5 * spacing) - 0.5
    y = fluid[:, normal] - (fluid[:, normal].min() - 0.5 * spacing) - 0.5
    velocity = np.zeros((fluid.shape[0], 3), dtype=np.float32)
    velocity[:, 0] = bilinear(field_u, x, y)
    velocity[:, normal] = bilinear(field_v, x, y)
    np.save(case_directory / "warm_velocity.npy", velocity)
    adami = case_text_adami(case_directory)
    (case_directory / "case_adami.yaml").write_text(adami, encoding="utf-8", newline="\n")
    (case_directory / "case_adami_warm.yaml").write_text(
        adami.replace(FLUID_ENTRY, "    - {file: domain.obj,   material: stick_water, "
                                   "initial_velocity_file: warm_velocity.npy}\n"), encoding="utf-8", newline="\n")
    speed = np.linalg.norm(velocity, axis=1)
    print(f"{case_directory.name}: {fluid.shape[0]:,} fluid particles, spacing {spacing:.6g} m, lid normal axis "
          f"{normal}, spanwise axis {spanwise}; steady field on {arguments.grid}^2 cells ({empty} empty cells "
          f"filled); speed mean {speed.mean():.4f}, median {np.median(speed):.4f}, largest {speed.max():.4f} m/s; "
          f"kinetic energy per mass {0.5 * float((speed ** 2).mean()):.5f} J/kg")
    return 0


def from_state(arguments) -> int:
    case_directory = pathlib.Path(arguments.case_dir)
    name = arguments.name
    with np.load(arguments.state) as stored:
        fluid = stored["material"] == 0
        position = stored["position"][fluid].astype(np.float32)
        velocity = stored["velocity"][fluid].astype(np.float32)
        density = stored["density"][fluid].astype(np.float32)
        total = int(stored["material"].shape[0])
    expected = _load_particle_positions((case_directory / "domain.obj").resolve()).shape[0]
    if position.shape[0] != expected:
        raise SystemExit(f"{arguments.state}: {position.shape[0]:,} fluid particles, the case has {expected:,}")
    if not (500.0 < float(np.median(density)) < 2000.0):
        raise SystemExit(f"{arguments.state}: median density {float(np.median(density)):.4g}: not in kg/m^3")
    np.save(case_directory / f"{name}_fluid.npy", position)
    np.save(case_directory / f"{name}_velocity.npy", velocity)
    np.save(case_directory / f"{name}_density.npy", density)
    (case_directory / f"case_adami_{name}.yaml").write_text(
        case_text_adami(case_directory).replace(
            FLUID_ENTRY, f"    - {{file: {name}_fluid.npy, material: stick_water, initial_velocity_file: "
                         f"{name}_velocity.npy, initial_density_file: {name}_density.npy}}\n"),
        encoding="utf-8", newline="\n")
    speed = np.linalg.norm(velocity, axis=1)
    print(f"{case_directory.name}: {position.shape[0]:,} fluid particles of {total:,} in the state; speed mean "
          f"{speed.mean():.4f}, largest {speed.max():.4f} m/s; density {density.min():.3f} .. {density.max():.3f} "
          f"kg/m^3 -> case_adami_{name}.yaml")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    warm_parser = commands.add_parser("warm")
    warm_parser.add_argument("--case-dir", required=True)
    warm_parser.add_argument("--snapshot", required=True)
    warm_parser.add_argument("--grid", type=int, default=500)
    state_parser = commands.add_parser("from-state")
    state_parser.add_argument("--case-dir", required=True)
    state_parser.add_argument("--state", required=True)
    state_parser.add_argument("--name", default="developed")
    arguments = parser.parse_args()
    return warm(arguments) if arguments.command == "warm" else from_state(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
