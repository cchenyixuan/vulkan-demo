"""
The data of figure 02 for the 1000^2 cavity runs (2026-12-18; no figure is drawn): the lines and the fields in the
format of data/fig_02_cavity.json and data/fig_02_cavity_fields.npz.

  data/fig_02_cavity_n1000.json        coordinate (x / L or y / L of the centre lines), runs (mp_n1000,
                                       newtonian_n1000: u, v, spin_vertical, spin_horizontal, the time mean of the
                                       last window of the run), reference (newtonian_far, micropolar: coordinate, u, v
                                       of the refined finite-difference reference's finest grid), state_time (of the
                                       kept state of mp_n1000), cut (x / L between the two cards, when it ran on two)
  data/fig_02_cavity_fields_n1000_<name>.npz, one file per array <name> (the four in one file would be 15 MB,
                                       over the 5 MB a file may have): spin (w L / U of the run), u, v (in U) on
                                       GRID^2 cell centres of the cavity, by the fit of fig_02_cavity.fitted_fields
                                       (quadratic moving least squares of the particles within 4 dx, here
                                       dx = L / 1001); reference_spin (the refined reference's finest grid, its nodes)

Runs: experiment/wall_crossing/micropolar_cavity.py steady (claude/micropolar_crossing/cavity_n1000.json);
reference: experiment/validation/micropolar_cavity_reynolds.py --tag fine
(claude/micropolar_crossing/cavity_reference/cavity_reference_re400_fine.json).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_02_cavity_n1000_data.py
"""
import json

import numpy as np

import style
from experiment.validation import micropolar_cavity_reference as reference
from experiment.validation.micropolar_cavity_reynolds import load_fields
from experiment.wall_crossing import micropolar_cavity as cavity

LINES = style.HERE / "data" / "fig_02_cavity_n1000.json"
FIELDS = style.HERE / "data" / "fig_02_cavity_fields_n1000"          # + _<name>.npz
TABLE = cavity.TABLES / "cavity_n1000.json"
RUNS = ("mp_n1000", "newtonian_n1000")
REFERENCE_CASES = ("newtonian_far", "micropolar")
GRID = 1000
NEIGHBOURS = 64


def run_directory(name: str):
    """The run's folder (the label of its row in cavity_n1000.json)."""
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    label = next(row["run"] for row in table["runs"] if row["run"].startswith(name))
    return cavity.OUT_ROOT / label


def fitted_fields(state: dict, geometry: dict) -> dict:
    """w, u, v on GRID^2 cell centres: at every centre the quadratic moving-least-squares fit of the particles within
    4 dx (the weights of micropolar_cavity.fitted_values, as fig_02_cavity.fitted_fields)."""
    from scipy.spatial import cKDTree
    positions = state["positions"].astype(np.float64)
    fields = np.column_stack([state["velocities"].astype(np.float64), state["spin"].astype(np.float64)])
    tree = cKDTree(positions)
    centres = (np.arange(GRID) + 0.5) / GRID
    physical = -geometry["wall"] + centres * geometry["side"]
    grid_x, grid_y = np.meshgrid(physical, physical, indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    values = np.empty((points.shape[0], 3))
    radius = geometry["fit_radius"]
    for start in range(0, points.shape[0], 20000):
        chunk = points[start:start + 20000]
        distance, index = tree.query(chunk, k=NEIGHBOURS, distance_upper_bound=radius)
        inside = np.isfinite(distance)
        index = np.where(inside, index, 0)
        offset = (positions[index] - chunk[:, None, :]) / radius
        scaled = np.where(inside, distance / radius, 1.0)
        weight = np.where(inside, (1.0 - scaled) ** 4 * (4.0 * scaled + 1.0), 0.0)
        basis = np.stack([np.ones_like(scaled), offset[..., 0], offset[..., 1], offset[..., 0] ** 2,
                          offset[..., 0] * offset[..., 1], offset[..., 1] ** 2], axis=-1)
        normal = np.einsum("pka,pk,pkb->pab", basis, weight, basis)
        right = np.einsum("pka,pk,pkf->paf", basis, weight, fields[index])
        values[start:start + 20000] = np.linalg.solve(normal, right)[:, 0, :]
    return {"spin": (values[:, 2] * geometry["side"] / cavity.LID_SPEED).reshape(GRID, GRID).astype(np.float32),
            "u": (values[:, 0] / cavity.LID_SPEED).reshape(GRID, GRID).astype(np.float32),
            "v": (values[:, 1] / cavity.LID_SPEED).reshape(GRID, GRID).astype(np.float32)}


def main() -> None:
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    lines = {"coordinate": table["coordinate"], "runs": {}, "reference": {}}
    for name in RUNS:
        label = next((row["run"] for row in table["runs"] if row["run"].startswith(name)), None)
        if label is not None:
            lines["runs"][name] = table["series"][label]["lines"]
    for case in REFERENCE_CASES:
        stored = load_fields(cavity.REFERENCE, f"{cavity.FINE_REFERENCE}_{case}")
        u, v = reference.centre_line_velocities(stored["stream"].astype(np.float64))
        lines["reference"][case] = {"coordinate": np.linspace(0.0, 1.0, u.size).tolist(), "u": u.tolist(),
                                    "v": v.tolist()}
    directory = run_directory("mp_n1000")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    geometry = summary["geometry"]
    lines["state_time"] = summary["time"]
    if len(summary["slab_x_ranges"]) == 2:
        first, second = summary["slab_x_ranges"]
        lines["cut"] = (0.5 * (first[1] + second[0]) + geometry["wall"]) / geometry["side"]
    LINES.write_text(json.dumps(lines), encoding="utf-8", newline="\n")
    with np.load(directory / "state.npz") as state:
        fields = fitted_fields({name: state[name] for name in ("positions", "velocities", "spin")}, geometry)
    fields["reference_spin"] = load_fields(cavity.REFERENCE, f"{cavity.FINE_REFERENCE}_micropolar")["spin"].astype(np.float32)
    for name, value in fields.items():
        np.savez_compressed(f"{FIELDS}_{name}.npz", **{name: value})
    print(f"[fig_02_cavity_n1000_data] {LINES.name}: runs {sorted(lines['runs'])}, state t = {lines['state_time']:.3f}; "
          f"{FIELDS.name}_<name>.npz: " + ", ".join(f"{name} {value.shape}" for name, value in fields.items()), flush=True)


if __name__ == "__main__":
    main()
