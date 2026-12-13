"""
junction.py - the open-surface case C4 (claude/open_boundary_design.md, section 11): an idealised total
cavopulmonary connection. Two caval pipes along y (the lower one from below, the upper one from above; their axes
x = -offset / 2 and x = +offset / 2) join a pulmonary pipe along x; all of diameter D = 1. Velocity inlets at the two
caval ends (parabolas; the lower pipe's mean speed U = 1, the upper one's --upper-flow of it), pressure outlets at
the two pulmonary ends (the left one at --pressure-difference, the right one at 0). Re = U D / nu, c0 = 25 U
(10 --largest-speed), h =
4 dx, Newtonian. The wall is a closed triangle mesh of the union of the three pipes (implicit_mesh.py; walls.obj is
written beside case.yaml at every run), on a grid of two spacings.

    run   one run -> logs/open_boundary/junction/<label>/: series.jsonl (every sample: the counters, the mass
          balance, the flow rate and the flux of p + rho |v|^2 / 2 through a section of every branch, the share
          of the outflow that leaves to the left, the power loss), fields/w<step>.npz (every window: the means of
          u, v, w, p in the cells of one spacing of the slab |z| < 2 dx), convergence.jsonl, checkpoint.npz (every
          window; a run started again goes on from it), summary.json

The power loss is the net flux of p + rho |v|^2 / 2 into the junction through the four sections (three diameters
from the centre), over rho U^3 D^2. The run starts from rest; the inflow rises over --ramp-time. It ends when the
left share and the power loss changed by less than 1 % (of 1 and of the loss) between two windows, twice in a row,
or at --time.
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

from experiment.open_boundary import common, duct, implicit_mesh, revolution               # noqa: E402

TOOL = "junction"
DIAMETER, SPEED = 1.0, 1.0
RADIUS = 0.5 * DIAMETER
LARGEST_SPEED = 2.5
SECTION_DISTANCE = 3.0
BRANCHES = ("lower", "upper", "left", "right")


def parameters(arguments) -> dict:
    spacing = DIAMETER / arguments.resolution
    support = duct.SUPPORT_SPACINGS * spacing
    viscosity = SPEED * DIAMETER / arguments.reynolds
    sound = 10.0 * getattr(arguments, "largest_speed", LARGEST_SPEED)
    cfl = min(duct.COURANT_NUMBER, 0.25 * spacing ** 2 / (11.5 * viscosity) * sound / support)
    return {"reynolds": arguments.reynolds, "resolution": arguments.resolution, "offset": arguments.offset,
            "length": arguments.length, "upper_flow": arguments.upper_flow, "spacing": spacing, "support": support,
            "viscosity": viscosity, "sound": sound, "cfl": cfl, "timestep": cfl * support / sound,
            "cadence": duct.CADENCE, "end": (2 * duct.SUPPORT_SPACINGS + 3) * spacing,
            "delta_coefficient": 0.1, "density_diffusion": "true",
            "pressure_term": getattr(arguments, "pressure_term", "switch"),
            "pressure_term_line": "" if getattr(arguments, "pressure_term", "switch") == "switch"
            else f"  pressure_term: {arguments.pressure_term}" + chr(10),
            "viscous_number": 11.5 * viscosity * cfl * support / sound / spacing ** 2}


def pipes(p: dict, reach: float) -> list:
    """The three pipes out to `reach` from the centre."""
    half = 0.5 * p["offset"]
    return [((-half, -reach, 0.0), (-half, 0.0, 0.0), RADIUS), ((half, 0.0, 0.0), (half, reach, 0.0), RADIUS),
            ((-reach, 0.0, 0.0), (reach, 0.0, 0.0), RADIUS)]


def branch_frames(p: dict) -> dict:
    """Every branch: the point of its axis at the centre's height, and the unit vector along it away from the
    centre."""
    half = 0.5 * p["offset"]
    return {"lower": (np.array([-half, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
            "upper": (np.array([half, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
            "left": (np.zeros(3), np.array([-1.0, 0.0, 0.0])),
            "right": (np.zeros(3), np.array([1.0, 0.0, 0.0]))}


def write_case(p: dict, name: str) -> pathlib.Path:
    from experiment.wall_crossing.mesh_shapes import write_obj
    directory = common.CASES / f"{TOOL}_{name}"
    directory.mkdir(parents=True, exist_ok=True)
    reach = p["length"] + p["end"]
    margin = 2.0 * p["support"]
    vertices, triangles = implicit_mesh.marching_tetrahedra(
        implicit_mesh.union_of_pipes(pipes(p, reach)), [-reach - margin, -reach - margin, -RADIUS - margin],
        [reach + margin, reach + margin, RADIUS + margin], 2.0 * p["spacing"])
    check = revolution.check_closed(vertices, triangles)
    if not check["closed"]:
        raise RuntimeError("the junction's mesh is not closed")
    write_obj(directory / "walls.obj", vertices, triangles, ["wall"] * len(triangles), 3)
    title = (f"an idealised cavopulmonary junction, caval offset {p['offset']:g} D, Reynolds number "
             f"{p['reynolds']:g}, the upper inflow {p['upper_flow']:g} of the lower one")
    text = duct.CASE_TEXT.format(
        title=title, low=-reach, high=reach, inlet=-p["length"], outlet=p["length"], radius=0.5 * p["spacing"],
        origin=0.5 * p["spacing"], extent_low=-reach - margin, extent_high=reach + margin,
        extent_side=reach + margin, extent_side_low=-reach - margin, **p)
    # the box of the fill is not the duct's: x and y to the pipes' ends, z to the pipes' radius
    old = (f"upper: [{reach + margin!r}, {reach + margin!r}, {reach + margin!r}]", f"lower: [{-reach - margin!r}, "
           f"{-reach - margin!r}, {-reach - margin!r}]")
    new = (f"upper: [{reach + margin!r}, {reach + margin!r}, {RADIUS + margin!r}]", f"lower: [{-reach - margin!r}, "
           f"{-reach - margin!r}, {-RADIUS - margin!r}]")
    for before, after in zip(old, new):
        if text.count(before) != 1:
            raise RuntimeError("the case text's extent was not found")
        text = text.replace(before, after)
    # the head of the file: the junction's own words in place of the duct's
    text = (f"schema_version: 2\n\n# GENERATED by experiment/open_boundary/junction.py (open surfaces, case C4): "
            f"{title}.\n# The closed region is the mesh walls.obj (written by the tool at every run): the union of "
            f"three pipes of\n# diameter 1 out to {reach!r} from the centre. The open planes, {p['length']!r} from "
            f"the centre on every branch\n# (velocity inlets on the two caval pipes, pressure outlets on the two "
            f"pulmonary ends), are given by the tool.\n# dx = {p['spacing']!r}, h = 4 dx, nu = {p['viscosity']!r}, "
            f"c0 = {p['sound']!r}, cfl {p['cfl']!r}.\n" + text[text.index("\ntime:"):])
    materials = (f"# {title}\nduct_fluid:\n  kind: fluid\n  rest_density: {common.DENSITY!r}\n"
                 f"  viscosity: {p['viscosity']!r}\n\nduct_wall:\n  kind: boundary\n"
                 f"  rest_density: {common.DENSITY!r}\n  viscosity: {p['viscosity']!r}\n")
    for file_name, content in (("case.yaml", text), ("materials.yaml", materials)):
        (directory / file_name).write_text(content, encoding="utf-8", newline="\n")
    print(f"[{TOOL}] {name}: mesh {check['vertices']} vertices, {check['triangles']} triangles, volume "
          f"{check['volume']:.4f}", flush=True)
    return directory


def command_run(arguments) -> int:
    os.environ["V7_DELTA_DENSITY"] = "1"
    os.environ.setdefault("V7_WALL_CROSSING_SPLIT_DISPATCH", "0")
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.open_boundary_v7 import read_open_boundary, with_open_boundary
    from experiment.wall_crossing import micropolar_chapter as chapter

    p = parameters(arguments)
    label = arguments.name
    out = common.LOGS / TOOL / label
    out.mkdir(parents=True, exist_ok=True)
    fields_directory = out / "fields"
    fields_directory.mkdir(exist_ok=True)
    checkpoint_path = out / "checkpoint.npz"
    series_path, convergence_path = out / "series.jsonl", out / "convergence.jsonl"
    if arguments.fresh or not checkpoint_path.exists():
        for path in [checkpoint_path, series_path, convergence_path, out / "summary.json",
                     *fields_directory.glob("w*.npz")]:
            path.unlink(missing_ok=True)
    checkpoint = chapter.read_checkpoint(checkpoint_path)
    case = load_case_v7(write_case(p, label) / "case.yaml")
    frames = branch_frames(p)
    length = p["length"]
    speeds = {"lower": SPEED, "upper": p["upper_flow"] * SPEED}
    surfaces = []
    for name in ("lower", "upper"):
        point, direction = frames[name]
        surfaces.append({"name": name, "kind": "velocity", "point": (point + length * direction).tolist(),
                         "normal": direction.tolist(), "extent": 1.5 * RADIUS, "ramp_time": arguments.ramp_time,
                         "profile": {"shape": "parabolic", "mean_speed": speeds[name], "radius": RADIUS}})
    for name, pressure in (("left", arguments.pressure_difference * common.DENSITY * SPEED ** 2), ("right", 0.0)):
        point, direction = frames[name]
        surfaces.append({"name": name, "kind": "pressure", "point": (point + length * direction).tolist(),
                         "normal": direction.tolist(), "extent": 1.5 * RADIUS, "pressure": pressure,
                         "relaxation_rate": arguments.relaxation_rate})
    restart = None
    cumulative = {key: np.zeros(len(surfaces), dtype=np.int64) for key in ("born", "deleted", "failed")}
    if checkpoint is None:
        case = with_open_boundary(case, surfaces)
    else:
        restart = checkpoint["restart"]
        case = with_open_boundary(case, surfaces, step_offset=restart["step"],
                                  site_state=checkpoint["extra"]["site_state"])
        for key in cumulative:
            cumulative[key] = checkpoint["extra"][key].astype(np.int64)
        fluid_rows = restart["state"]["material"] != case.open_boundary.node_group
        restart = {**restart, "state": {name: values[fluid_rows] for name, values in restart["state"].items()}}
    positions = np.asarray(case.initial.positions, dtype=np.float64)
    initial_fluid = int(positions.shape[0])
    timestep = float(case.physics.timestep)
    spacing, support = p["spacing"], p["support"]
    sample_steps = duct.CADENCE * max(1, int(round(arguments.sample_time / timestep / duct.CADENCE)))
    window_steps = sample_steps * arguments.window_samples
    total_steps = window_steps * max(1, int(round(arguments.time / timestep / window_steps)))
    minimum_steps = arguments.minimum_time / timestep
    region = implicit_mesh.union_of_pipes(pipes(p, length + p["end"]))
    wall_settings = case.numerics.wall_crossing

    def outside_walls(position: np.ndarray) -> int:
        """The fluid particles more than half a spacing outside the mesh (the mesh cuts the sharp edges where two
        pipes meet, so the union's own function only picks the candidates)."""
        from experiment.v7.utils.wall_crossing_v7 import fluid_wall_distance
        candidates = position[region(position) < -0.25 * spacing]
        if candidates.shape[0] == 0:
            return 0
        return int((fluid_wall_distance(wall_settings, candidates, 3) < -0.5 * spacing).sum())

    # the fluid's volume between the open planes, from the points of a fine lattice
    fine = spacing
    axis_long = np.arange(-length, length, fine) + 0.5 * fine
    axis_short = np.arange(-RADIUS, RADIUS, fine) + 0.5 * fine
    lattice = np.stack(np.meshgrid(axis_long, axis_long, axis_short, indexing="ij"), axis=-1).reshape(-1, 3)
    volume = float((implicit_mesh.union_of_pipes(pipes(p, length))(lattice) > 0.0).sum() * fine ** 3) / initial_fluid
    del lattice
    inflow = math.pi * RADIUS ** 2 * (speeds["lower"] + speeds["upper"])
    print(f"[{TOOL}] {label}: offset {p['offset']:g} D, Re {p['reynolds']:g}, D/dx {p['resolution']}, dt "
          f"{timestep:.3e} (cfl {p['cfl']:.3f}), N_v = {p['viscous_number']:.4f}, {initial_fluid} fluid particles, "
          f"{total_steps} steps at most, a sample every {sample_steps}, a window every {window_steps}"
          + ("" if restart is None else f"; resuming from step {restart['step']}"), flush=True)
    if p["viscous_number"] > 0.5:
        raise SystemExit("N_v > 0.5")
    if restart is not None and restart["step"] >= total_steps:
        print(f"[{TOOL}] {label}: the checkpoint is at the last step already", flush=True)
        return 0
    devices = [int(item) for item in str(arguments.device).split(",")]
    edges = spacing * np.arange(-int(round(length / spacing)), int(round(length / spacing)) + 1)
    cells = edges.size - 1
    field_keys = ("count", "velocity_x", "velocity_y", "velocity_z", "pressure")
    sums = {key: np.zeros((cells, cells)) for key in field_keys}
    state = {"filled": 0, "passes": 0, "before": None, "end_reason": "reached the given time", "last_step": 0,
             "rows": []}
    if restart is not None:
        rows = [json.loads(line) for line in series_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        series_path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] <= restart["step"]),
                               encoding="utf-8", newline="\n")
        history = [json.loads(line) for line in convergence_path.read_text(encoding="utf-8").splitlines()
                   if line.strip()] if convergence_path.exists() else []
        history = [row for row in history if row["step"] <= restart["step"]]
        convergence_path.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8",
                                    newline="\n")
        if history:
            state["before"] = (history[-1]["left_share"], history[-1]["power_loss"])
            state["passes"] = int(history[-1]["passes"])
        for path in fields_directory.glob("w*.npz"):
            if int(path.stem[1:]) > restart["step"]:
                path.unlink()
    clock = common.Clock()
    start_step = 0 if restart is None else int(restart["step"])

    def on_sample(step: int, simulators: list, slab_cases: list) -> None:
        particles = common.read_particles(simulators)
        fluid, nodes = particles["fluid"], particles["nodes"]
        counters = read_open_boundary(simulators)
        position, velocity, pressure = fluid["positions"], fluid["velocities"], fluid["pressures"]
        born = cumulative["born"] + counters["born"]
        deleted = cumulative["deleted"] + counters["deleted"]
        failed = cumulative["failed"] + counters["failed"]
        speed_square = (velocity ** 2).sum(axis=1)
        row = {"step": step, "time": step * timestep, "fluid": int(position.shape[0]),
               "nodes": int(nodes["positions"].shape[0]), "born": born.tolist(), "deleted": deleted.tolist(),
               "failed": failed.tolist(),
               "balance": int(position.shape[0]) - initial_fluid - int(born.sum()) + int(deleted.sum()),
               "density_error": [float(fluid["densities"].min() / common.DENSITY - 1.0),
                                 float(fluid["densities"].max() / common.DENSITY - 1.0)],
               "speed_maximum": float(np.sqrt(speed_square.max())),
               "outside_walls": outside_walls(position),
               **common.solver_status(simulators), "steps_per_second": clock.rate(step - start_step)}
        head = pressure + 0.5 * common.DENSITY * speed_square
        loss = 0.0
        for name in BRANCHES:
            point, direction = frames[name]
            offset = position - point
            along = offset @ direction
            radial = np.linalg.norm(offset - along[:, None] * direction, axis=1)
            chosen = (np.abs(along - SECTION_DISTANCE) < 0.5 * support) & (radial < RADIUS + spacing)
            outward = velocity[chosen] @ direction
            row[f"flow_{name}"] = float(outward.sum() * volume / support)                    # out of the junction
            row[f"pressure_{name}"] = float(pressure[chosen].mean()) / (common.DENSITY * SPEED ** 2)
            flux = float((head[chosen] * outward).sum() * volume / support)
            row[f"head_flux_{name}"] = flux / (common.DENSITY * SPEED ** 3 * DIAMETER ** 2)
            loss -= flux
        row["power_loss"] = loss / (common.DENSITY * SPEED ** 3 * DIAMETER ** 2)
        outflow = row["flow_left"] + row["flow_right"]
        row["left_share"] = row["flow_left"] / outflow if outflow > 0.0 else float("nan")
        row["inflow_over_given"] = -(row["flow_lower"] + row["flow_upper"]) / inflow
        row["outflow_over_given"] = outflow / inflow
        with open(series_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        state["rows"].append(row)
        print(f"[{TOOL}] {label} t = {row['time']:.2f}: fluid {row['fluid']}, balance {row['balance']}, in "
              f"{row['inflow_over_given']:.4f}, out {row['outflow_over_given']:.4f}, left share "
              f"{row['left_share']:.4f}, power loss {row['power_loss']:.4f}, max |v| {row['speed_maximum']:.3f}, "
              f"drho {row['density_error'][0]:+.1e} .. {row['density_error'][1]:+.1e}, outside "
              f"{row['outside_walls']}, failed {int(failed.sum())}, fallbacks {row['gradient_fallbacks']}, overflow "
              f"{row['overflow']}; {row['steps_per_second']:.1f} steps/s", flush=True)
        if (out / "stop").exists():
            # a file named stop in the run's directory ends the run here (it goes on from its last checkpoint when
            # it is started again without the file)
            state["end_reason"] = "stopped by the file stop"
            raise duct.EndOfRun()
        if not np.isfinite(speed_square).all() or row["speed_maximum"] > 0.5 * p["sound"] or row["overflow"]:
            state["end_reason"] = "failed: " + ("overflow" if row["overflow"] else "the speed left the range")
            raise duct.EndOfRun()
        slab = np.abs(position[:, 2]) < 2.0 * spacing
        first = np.searchsorted(edges, position[slab, 0], side="right") - 1
        second = np.searchsorted(edges, position[slab, 1], side="right") - 1
        inside = (first >= 0) & (first < cells) & (second >= 0) & (second < cells)
        flat = first[inside] * cells + second[inside]
        for key, values in (("count", None), ("velocity_x", velocity[slab, 0]), ("velocity_y", velocity[slab, 1]),
                            ("velocity_z", velocity[slab, 2]), ("pressure", pressure[slab])):
            sums[key] += np.bincount(flat, weights=None if values is None else values[inside],
                                     minlength=cells * cells).reshape(cells, cells)
        state["filled"] += 1
        state["last_step"] = step
        if state["filled"] < arguments.window_samples:
            return
        count = np.maximum(sums["count"], 1.0)
        np.savez_compressed(
            fields_directory / f"w{step:010d}.npz", step=np.int64(step), time=np.float64(row["time"]),
            samples=np.int64(state["filled"]), edges=edges, count=(sums["count"] / state["filled"]).astype(np.float32),
            **{key: (sums[key] / count).astype(np.float32) for key in field_keys if key != "count"})
        window = state["rows"][-arguments.window_samples:]
        share = float(np.mean([item["left_share"] for item in window]))
        power = float(np.mean([item["power_loss"] for item in window]))
        changes = None
        if state["before"] is not None:
            changes = (abs(share - state["before"][0]), abs(power / state["before"][1] - 1.0))
        state["passes"] = state["passes"] + 1 if changes is not None and max(changes) < 0.01 else 0
        state["before"] = (share, power)
        with open(convergence_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"step": step, "time": row["time"], "left_share": share, "power_loss": power,
                                     "changes": changes, "passes": state["passes"]}) + "\n")
        print(f"[{TOOL}] {label}: window to t = {row['time']:.2f}: left share {share:.4f}, power loss {power:.4f}"
              + ("" if changes is None else f"; changes {changes[0]:.2e}, {changes[1]:.2e}, passes "
                 f"{state['passes']}"), flush=True)
        for key in sums:
            sums[key][...] = 0.0
        state["filled"] = 0
        chapter.write_checkpoint(checkpoint_path, simulators, step, site_state=counters["site_state"], born=born,
                                 deleted=deleted, failed=failed)
        if state["passes"] >= 2 and step >= minimum_steps and step < total_steps:
            state["end_reason"] = "converged"
            raise duct.EndOfRun()

    outcome = {}
    try:
        outcome = common.run_open_case(case, devices, total_steps, sample_steps, on_sample, f"{TOOL}_{label}",
                                       any_device=arguments.any_device, restart=restart)
    except duct.EndOfRun:
        pass
    rows = [json.loads(line) for line in series_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    last = rows[-1]
    window = rows[-arguments.window_samples:]
    means = {key: float(np.mean([row[key] for row in window])) for key in last
             if key.startswith(("flow_", "pressure_", "head_flux_")) or key in ("power_loss", "left_share",
                                                                                 "inflow_over_given",
                                                                                 "outflow_over_given")}
    # the loss of developed pipe flow over the four lengths between the sections and the centre, for scale
    pipe_loss = sum(8.0 * math.pi * p["viscosity"] * (abs(means[f"flow_{name}"]) / (math.pi * RADIUS ** 2)) ** 2
                    * SECTION_DISTANCE for name in BRANCHES) / (SPEED ** 3 * DIAMETER ** 2)
    summary = {"name": label, "parameters": p, "initial_fluid": initial_fluid, "particle_volume": volume,
               "end_reason": state["end_reason"], "steps": state["last_step"], "time": last["time"],
               "window_means": means, "developed_pipe_loss": pipe_loss, "fluid": last["fluid"],
               "balance": last["balance"], "born": last["born"], "deleted": last["deleted"], "failed": last["failed"],
               "outside_walls": max(row["outside_walls"] for row in rows),
               "gradient_fallbacks": last["gradient_fallbacks"], "correction_fallbacks": last["correction_fallbacks"],
               "overflow": last["overflow"], "speed_maximum": max(row["speed_maximum"] for row in rows),
               "steps_per_second": outcome.get("steps_per_second", last["steps_per_second"]), "devices": devices}
    common.write_json(out / "summary.json", summary)
    print(f"[{TOOL}] {label}: ended ({state['end_reason']}) at t = {last['time']:.2f}; left share "
          f"{means['left_share']:.4f}, power loss {means['power_loss']:.4f} rho U^3 D^2 (developed pipe flow over "
          f"the same lengths {pipe_loss:.4f}); in {means['inflow_over_given']:.4f}, out "
          f"{means['outflow_over_given']:.4f} of the given inflow; balance {last['balance']}, outside the walls "
          f"{summary['outside_walls']}, failed {last['failed']}", flush=True)
    return 3 if state["end_reason"].startswith("failed") else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--name", required=True)
    run.add_argument("--offset", type=float, default=1.0, help="the distance between the caval axes, in D")
    run.add_argument("--reynolds", type=float, default=500.0)
    run.add_argument("--resolution", type=int, default=32)
    run.add_argument("--length", type=float, default=4.0, help="the open planes' distance from the centre, in D")
    run.add_argument("--upper-flow", type=float, default=2.0 / 3.0)
    run.add_argument("--pressure-difference", type=float, default=0.0, help="left outlet - right outlet, rho U^2")
    run.add_argument("--ramp-time", type=float, default=2.0)
    run.add_argument("--pressure-term", choices=("switch", "difference"), default="switch")
    run.add_argument("--largest-speed", type=float, default=LARGEST_SPEED,
                     help="the largest speed assumed, in U: c0 = 10 times it (default 2.5, c0 = 25 U)")
    run.add_argument("--time", type=float, default=120.0)
    run.add_argument("--minimum-time", type=float, default=30.0)
    run.add_argument("--sample-time", type=float, default=0.5)
    run.add_argument("--window-samples", type=int, default=20)
    run.add_argument("--relaxation-rate", type=float, default=5.0)
    run.add_argument("--device", default="1")
    run.add_argument("--any-device", action="store_true")
    run.add_argument("--fresh", action="store_true")
    arguments = parser.parse_args()
    return {"run": command_run}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
