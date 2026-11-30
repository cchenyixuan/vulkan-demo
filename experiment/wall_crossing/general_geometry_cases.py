"""
general_geometry_cases.py - the cases of the general geometry, phase 1 (claude/general_geometry_report.md): the
crossing walls as the intersection of analytic primitives (numerics.wall_crossing.geometry, utils/wall_geometry_v7.py).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_cases [--force]

Writes cases/general_geometry/<name>/case.yaml (and materials.yaml where a case needs its own fluid):
  cavity_2d_n250_box_half_spaces    the main-series 2-D 250^2 cavity (its OBJ particles) with the box written as four
                                    half-spaces: the general path on the box (regression 4.1.3)
  cavity_2d_n250_box_lattice        the same box filled from the lattice (the fill must give the OBJ particles)
  cavity_2d_n250_rot30_all          the cavity turned 30 degrees about its centre: lattice, walls, lid velocity (4.3.1)
  cavity_2d_n250_rot30_walls        only the walls (and the lid velocity) turned; the lattice stays axis-aligned (4.3.2)
  hydrostatic_2d_{circle,square30,hexagon,triangle}
                                    containers full of fluid at rest, gravity -y, dx of the 250^2 hydrostatic box (4.4)
  hydrostatic_2d_box_half_spaces    the 250^2 hydrostatic box (lid at rest) as four half-spaces (the guard's statistics)
  taylor_couette_2d_r{2,5,10,20}    R1 = 0.5, R2 = 1, inner cylinder at Omega1 R1 = 1, Re = 20, R1 / h = 2 .. 20 (4.5)
  taylor_couette_2d_r20_c40         R1 / h = 20 with c0 = 40 (the Mach test of 4.5)
  taylor_couette_2d_r20_simple      timing only: the R1 / h = 20 particles with wall_boundary simple (4.5)
  cavity3d_n50_box_half_spaces      the axis-aligned 3-D N = 50 cavity as six half-spaces (the control of 4.6)
  cavity3d_n50_rot30                the 3-D N = 50 cavity (h / dx = 4, Re 1000) turned 30 degrees about (1, 1, 1) (4.6)
Every cavity / container uses the numerics of the case it is compared with; the volume constraint is on.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

CASE_ROOT = REPOSITORY_ROOT / "cases" / "general_geometry"
HALF_WIDTH_2D = 0.502             # the 250^2 cavity's box: the fluid lattice -0.5 .. 0.5 (dx 0.004) + one radius
HALF_WIDTH_3D = 0.51              # the 3-D N = 50 cavity's box: -0.5 .. 0.5 (dx 0.02) + one radius
TAYLOR_COUETTE = {"inner_radius": 0.5, "outer_radius": 1.0, "inner_speed": 1.0, "reynolds": 20.0,
                  "support_ratio": 5.0, "speed_of_sound": 20.0}
TAYLOR_COUETTE_RATIOS = (2, 5, 10, 20)

NUMERICS_2D = """  use_density_diffusion: true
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
  wall_boundary: crossing
  volume_constraint:
    enabled: true
"""


def _number(value: float) -> str:
    text = f"{float(value):.17g}"
    return "0.0" if text in ("0", "-0") else text


def _vector(values, dimension: int) -> str:
    return "[" + ", ".join(_number(value) for value in list(values)[:dimension]) + "]"


def rotation(degrees: float, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    from experiment.v7.utils.wall_geometry_v7 import rotation_matrix
    return rotation_matrix(degrees, axis)


def box_primitives(half_width: float, dimension: int, turn: np.ndarray, lid_body: int = 1,
                   lid_material: str | None = "stick_lid") -> list:
    """The box [-a, a]^d as half-spaces in the box path's plane order (x lower, x upper, y lower, y upper (lid),
    z lower, z upper), each turned by the rotation turn about the origin."""
    entries = []
    names = (("left", "right"), ("bottom", "lid"), ("back", "front"))
    for axis in range(dimension):
        for side, name in zip((-1.0, 1.0), names[axis]):
            point = np.zeros(3)
            point[axis] = side * half_width
            normal = np.zeros(3)
            normal[axis] = -side
            entry = {"type": "half_space", "name": name, "point": turn @ point, "normal": turn @ normal}
            if name == "lid" and lid_body:
                entry["body"] = lid_body
                if lid_material:
                    entry["material"] = lid_material
            entries.append(entry)
    return entries


def geometry_text(primitives: list, bodies: list, dimension: int, lattice: dict | None = None,
                  analysis_rotation: dict | None = None, extra: str = "") -> str:
    lines = ["  wall_crossing:", "    geometry:", "      primitives:"]
    for entry in primitives:
        parts = [f"type: {entry['type']}"]
        if entry.get("name"):
            parts.append(f"name: {entry['name']}")
        if entry["type"] == "half_space":
            parts += [f"point: {_vector(entry['point'], dimension)}", f"normal: {_vector(entry['normal'], dimension)}"]
        else:
            parts += [f"centre: {_vector(entry['centre'], dimension)}", f"radius: {_number(entry['radius'])}",
                      f"fluid: {entry['fluid']}"]
            if entry["type"] == "cylinder" and dimension == 3:
                parts.append(f"axis: {_vector(entry['axis'], 3)}")
        if entry.get("body"):
            parts.append(f"body: {entry['body']}")
        if entry.get("material"):
            parts.append(f"material: {entry['material']}")
        lines.append("        - {" + ", ".join(parts) + "}")
    lines.append("      bodies:")
    for body in bodies:
        parts = []
        if body.get("name"):
            parts.append(f"name: {body['name']}")
        parts.append(f"velocity: {_vector(body.get('velocity', (0, 0, 0)), dimension)}")
        if body.get("angular_velocity"):
            parts.append(f"angular_velocity: {_vector(body['angular_velocity'], 3)}")
            parts.append(f"centre: {_vector(body.get('centre', (0, 0, 0)), dimension)}")
        if body.get("velocity_profile"):
            profile = body["velocity_profile"]
            parts.append(f"velocity_profile: {{kind: {profile.get('kind', 'quartic')}, start: "
                         f"{_vector(profile['start'], dimension)}, length: {_number(profile['length'])}}}")
        lines.append("        - {" + ", ".join(parts) + "}")
    if analysis_rotation:
        lines.append(f"      analysis_rotation: {{degrees: {_number(analysis_rotation['degrees'])}, centre: "
                     f"{_vector(analysis_rotation.get('centre', (0, 0, 0)), dimension)}"
                     + (f", axis: {_vector(analysis_rotation['axis'], 3)}" if 'axis' in analysis_rotation else "")
                     + "}")
    if lattice:
        lines.append("      lattice_fill:")
        lines.append(f"        fluid_material: {lattice['fluid_material']}")
        lines.append(f"        wall_material: {lattice['wall_material']}")
        lines.append(f"        origin: {_vector(lattice.get('origin', (0, 0, 0)), dimension)}")
        lines.append(f"        rotation_degrees: {_number(lattice.get('rotation_degrees', 0.0))}")
        if "rotation_axis" in lattice:
            lines.append(f"        rotation_axis: {_vector(lattice['rotation_axis'], 3)}")
        lines.append(f"        extent: {{lower: {_vector(lattice['lower'], dimension)}, upper: "
                     f"{_vector(lattice['upper'], dimension)}}}")
        if "wall_layout" in lattice:
            lines.append(f"        wall_layout: {lattice['wall_layout']}")
        if "wall_lattice" in lattice:
            wall_lattice = lattice["wall_lattice"]
            parts = []
            if "origin" in wall_lattice:
                parts.append(f"origin: {_vector(wall_lattice['origin'], dimension)}")
            if "rotation_degrees" in wall_lattice:
                parts.append(f"rotation_degrees: {_number(wall_lattice['rotation_degrees'])}")
            lines.append("        wall_lattice: {" + ", ".join(parts) + "}")
    return "\n".join(lines) + "\n" + extra


def case_text(comment: str, dimension: int, h: float, radius: float, speed_of_sound: float, gravity, geometry: str,
              library: str, particles: str = "  particles: []\n", frame: str | None = None, max_per_voxel: int = 96,
              max_incoming: int = 16, pool_size: str = "auto", numerics: str = NUMERICS_2D) -> str:
    return (f"schema_version: 2\n\n" + "".join(f"# {line}\n" for line in comment.strip().splitlines()) + "\n"
            "time:\n  total: null\n  max_steps: null\n  output_cadence: null\n\n"
            f"physics:\n  dimension: {dimension}\n  h: {h:.6f}\n  particle_radius: {radius:.6f}\n  lattice: grid\n"
            f"  calibrate_volume: true\n  speed_of_sound: {_number(speed_of_sound)}\n  power: 7\n  cfl: 0.15\n"
            f"  gravity: {_vector(gravity, 3)}\n\n"
            f"numerics:\n{numerics}{geometry}\n"
            f"capacities:\n  pool_size: {pool_size}\n  max_per_voxel: {max_per_voxel}\n  max_incoming: {max_incoming}\n"
            f"  workgroup: 128\n\nmaterial_library: {library}\n\n"
            f"geometry:\n" + (f"  frame: {frame}\n" if frame else "") + particles)


def write(name: str, text: str, force: bool, extra_files: dict | None = None) -> pathlib.Path:
    directory = CASE_ROOT / name
    target = directory / "case.yaml"
    if target.exists() and not force:
        return target
    directory.mkdir(parents=True, exist_ok=True)
    for file_name, content in (extra_files or {}).items():
        (directory / file_name).write_text(content, encoding="utf-8", newline="\n")
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {target.relative_to(REPOSITORY_ROOT)}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    force = arguments.force
    library_2d = "../../../materials/standard.yaml"
    identity = np.eye(3)
    lid_bodies = [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}]
    extent_2d = {"lower": (-0.75, -0.75), "upper": (0.75, 0.75)}
    obj_particles = ("  particles:\n"
                     "    - {file: ../../lid_driven_cavity_2d_n250/domain.obj,   material: stick_water}\n"
                     "    - {file: ../../lid_driven_cavity_2d_n250/wall.obj,     material: stick_wall}\n"
                     "    - {file: ../../lid_driven_cavity_2d_n250/wall_top.obj, material: stick_lid}\n")

    # ---- 4.1.3: the 250^2 cavity, the box as four half-spaces (the OBJ particles of the main series)
    write("cavity_2d_n250_box_half_spaces", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md 4.1.3): the main-series 2-D 250^2 cavity\n"
        "(cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing: its particles, numerics, materials) with the box\n"
        "[-0.502, 0.502]^2 written as four half-spaces: the general path (spec const 143 = 1) on the box. The lid\n"
        "half-space is body 1 (U = 1 in +x).",
        2, 0.02, 0.002, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_2D, 2, identity, lid_material=None), lid_bodies, 2), library_2d,
        particles=obj_particles, frame="../../lid_driven_cavity_2d_n250/frame.obj", pool_size="85760"), force)
    # the same box from the lattice fill
    write("cavity_2d_n250_box_lattice", case_text(
        "GENERAL GEOMETRY: the 250^2 cavity box as four half-spaces, particles from the lattice fill (origin 0,\n"
        "spacing 0.004): must give the OBJ particles of the main series (check of the fill).",
        2, 0.02, 0.002, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_2D, 2, identity), lid_bodies, 2,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall", **extent_2d}),
        library_2d), force)
    # ---- 4.3: the cavity turned 30 degrees
    turn = rotation(30.0)
    turned_bodies = [{"name": "fixed"}, {"name": "lid", "velocity": turn @ np.array([1.0, 0.0, 0.0])}]
    for name, lattice_degrees, what in (("cavity_2d_n250_rot30_all", 30.0, "lattice, walls and lid velocity turned"),
                                        ("cavity_2d_n250_rot30_walls", 0.0,
                                         "only the walls and the lid velocity turned; the lattice stays axis-aligned "
                                         "and is cut by the walls")):
        write(name, case_text(
            f"GENERAL GEOMETRY (claude/general_geometry_report.md 4.3): the 250^2 cavity (Re 1000, the main series'\n"
            f"numerics) turned 30 degrees about its centre (the origin): {what}.\n"
            "analysis_rotation: the tools turn positions and velocities back by -30 degrees before the analysis.",
            2, 0.02, 0.002, 100.0, (0, 0, 0),
            geometry_text(box_primitives(HALF_WIDTH_2D, 2, turn), turned_bodies, 2,
                          lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                                   "rotation_degrees": lattice_degrees, **extent_2d},
                          analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0)}),
            library_2d), force)

    # ---- 4.4: hydrostatic containers (gravity -y, |g| = 10, dx 0.004, h = 0.02, c0 = 100, the lid at rest)
    gravity = (0.0, -10.0, 0.0)
    fixed = [{"name": "fixed"}]
    containers = {}
    containers["circle"] = ([{"type": "circle", "name": "circle", "centre": (0.0, 0.0), "radius": 0.5,
                              "fluid": "inside"}], "a circle of radius 0.5 (concave curved wall)")
    containers["square30"] = (box_primitives(0.5, 2, turn, lid_body=0, lid_material=None),
                              "a square of side 1 turned 30 degrees, the lattice not turned (oblique planes cutting "
                              "the lattice)")
    hexagon = []
    for index in range(6):
        angle = math.radians(90.0 + 60.0 * index)                 # face normals: the faces at the top and bottom
        outward = np.array([math.cos(angle), math.sin(angle), 0.0])
        apothem = 0.25 * math.sqrt(3.0)                           # side 0.5
        hexagon.append({"type": "half_space", "name": f"face{index}", "point": apothem * outward,
                        "normal": -outward})
    containers["hexagon"] = (hexagon, "a regular hexagon of side 0.5 (120 degree concave corners), flat top and bottom")
    triangle = []
    vertices = [np.array([-0.5, -math.sqrt(3.0) / 6.0, 0.0]), np.array([0.5, -math.sqrt(3.0) / 6.0, 0.0]),
                np.array([0.0, math.sqrt(3.0) / 3.0, 0.0])]          # side 1, centroid at the origin
    for index in range(3):
        start, end = vertices[index], vertices[(index + 1) % 3]
        tangent = end - start
        inward = np.array([-tangent[1], tangent[0], 0.0]) / np.linalg.norm(tangent)
        triangle.append({"type": "half_space", "name": f"side{index}", "point": start, "normal": inward})
    containers["triangle"] = (triangle, "an equilateral triangle of side 1 (60 degree corners: the nearest-point "
                                        "fallback), flat bottom")
    for label, (primitives, what) in containers.items():
        write(f"hydrostatic_2d_{label}", case_text(
            f"GENERAL GEOMETRY (claude/general_geometry_report.md 4.4): hydrostatic container, {what};\n"
            "full of fluid at rest, gravity -y (|g| = 10: |g| H / c0^2 = 1e-3 for H = 1), the dx, h and c0 of the 250^2\n"
            "hydrostatic box (cases/wall_crossing/hydrostatic_2d_n250_gy_crossing), volume constraint on.",
            2, 0.02, 0.002, 100.0, gravity,
            geometry_text(primitives, fixed, 2, lattice={"fluid_material": "stick_water",
                                                         "wall_material": "stick_wall", **extent_2d}),
            library_2d), force)
    write("hydrostatic_2d_box_half_spaces", case_text(
        "GENERAL GEOMETRY: the 250^2 hydrostatic box (the lid at rest, gravity -y) as four half-spaces, the lattice\n"
        "fill: the box's condition numbers of the gradient guard (claude/general_geometry_report.md 3.2).",
        2, 0.02, 0.002, 100.0, gravity,
        geometry_text(box_primitives(HALF_WIDTH_2D, 2, identity, lid_body=0, lid_material=None), fixed, 2,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall", **extent_2d}),
        library_2d), force)

    # ---- 4.5: Taylor-Couette
    settings = TAYLOR_COUETTE
    inner, outer = settings["inner_radius"], settings["outer_radius"]
    omega = settings["inner_speed"] / inner
    viscosity = settings["inner_speed"] * (outer - inner) / settings["reynolds"]
    materials = (f"# Taylor-Couette fluid: nu = Omega1 R1 (R2 - R1) / Re = {viscosity:g}\n"
                 f"couette_fluid:\n  kind: fluid\n  rest_density: 1000.0\n  viscosity: {viscosity!r}\n\n"
                 f"couette_wall:\n  kind: boundary\n  rest_density: 1000.0\n  viscosity: {viscosity!r}\n")
    for ratio in TAYLOR_COUETTE_RATIOS:
        h = inner / ratio
        spacing = h / settings["support_ratio"]
        reach = outer + h + 2.0 * spacing
        # the volume constraint updates at defrags, every 0.2 time units (relaxation time 1): the defrag cadence keeps
        # cadence x dt = 0.1875 <= 0.2 at every resolution (dt = 0.15 h / c0)
        cadence = {2: 100, 5: 250, 10: 500, 20: 1000}[ratio]
        numerics = NUMERICS_2D.replace("  defrag_cadence: 1000\n", f"  defrag_cadence: {cadence}\n")
        primitives = [{"type": "circle", "name": "inner", "centre": (0.0, 0.0), "radius": inner, "fluid": "outside",
                       "body": 1},
                      {"type": "circle", "name": "outer", "centre": (0.0, 0.0), "radius": outer, "fluid": "inside"}]
        bodies = [{"name": "fixed"}, {"name": "inner cylinder", "angular_velocity": (0.0, 0.0, omega),
                                      "centre": (0.0, 0.0)}]
        write(f"taylor_couette_2d_r{ratio}", case_text(
            f"GENERAL GEOMETRY (claude/general_geometry_report.md 4.5): 2-D Taylor-Couette flow, R1 = {inner:g},\n"
            f"R2 = {outer:g}, the inner cylinder at Omega1 = {omega:g} (Omega1 R1 = 1), the outer at rest,\n"
            f"Re = Omega1 R1 (R2 - R1) / nu = {settings['reynolds']:g}, R1 / h = {ratio} (h = {h:g} = 5 dx, dx = "
            f"{spacing:g}), c0 = {settings['speed_of_sound']:g}\n(Mach 0.05), volume constraint on. Analytic: "
            "v_theta = Omega1 R1^2 / (R2^2 - R1^2) (R2^2 / r - r), dp/dr = rho v_theta^2 / r.",
            2, h, 0.5 * spacing, settings["speed_of_sound"], (0, 0, 0),
            geometry_text(primitives, bodies, 2, lattice={"fluid_material": "couette_fluid",
                                                          "wall_material": "couette_wall",
                                                          "origin": (0.5 * spacing, 0.5 * spacing),
                                                          "lower": (-reach, -reach), "upper": (reach, reach)}),
            "materials.yaml", numerics=numerics), force, extra_files={"materials.yaml": materials})

    # ---- 4.6: the 3-D N = 50 cavity turned 30 degrees about (1, 1, 1)
    axis = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    turn_3d = rotation(30.0, axis)
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    write("cavity3d_n50_rot30", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md 4.6): the 3-D N = 50 cavity at Re 1000, h / dx = 4\n"
        "(cases/cavity3d_re1000_n50_hdx4_crossing: box [-0.51, 0.51]^3, dx 0.02, its materials) turned 30 degrees\n"
        "about (1, 1, 1) / sqrt(3): lattice, walls and lid velocity. Smoke test to t = 5.",
        3, 0.08, 0.01, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_3D, 3, turn_3d),
                      [{"name": "fixed"}, {"name": "lid", "velocity": turn_3d @ np.array([1.0, 0.0, 0.0])}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "rotation_degrees": 30.0, "rotation_axis": axis,
                               "lower": (-0.95, -0.95, -0.95), "upper": (0.95, 0.95, 0.95)},
                      analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0, 0.0), "axis": axis}),
        "../../cavity3d_re1000_n50/materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)

    # ---- 4.6, control: the axis-aligned 3-D N = 50 cavity (its OBJ particles) with the box as six half-spaces
    write("cavity3d_n50_box_half_spaces", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md 4.6, control): the axis-aligned 3-D N = 50 cavity of\n"
        "cases/cavity3d_re1000_n50_hdx4_crossing (its particles, numerics, materials) with the box [-0.51, 0.51]^3\n"
        "written as six half-spaces: the general path on the box, to separate the path from the rotation.",
        3, 0.08, 0.01, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_3D, 3, np.eye(3), lid_material=None),
                      [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}], 3),
        "../../cavity3d_re1000_n50/materials.yaml",
        particles=("  particles:\n"
                   "    - {file: ../../cavity3d_re1000_n50/domain.obj,   material: stick_water}\n"
                   "    - {file: ../../cavity3d_re1000_n50/wall.obj,     material: stick_wall}\n"
                   "    - {file: ../../cavity3d_re1000_n50/wall_top.obj, material: stick_lid}\n"),
        frame="../../cavity3d_re1000_n50/frame.obj", max_per_voxel=128, max_incoming=32, pool_size="377856",
        numerics=numerics_3d), force)

    # ---- 4.5, timing only: the Taylor-Couette R1/h = 20 particles with wall_boundary simple (the walls in the pool)
    write_simple_couette(20, force)
    # ---- 4.5, the Mach test: R1/h = 20 with c0 = 40 (dt halves)
    write_couette_sound_speed(20, 40.0, force)
    write_round2(force)
    write_round3(force)
    write_round4(force)
    write_round5(force)
    write_round6(force)
    write_round7(force)
    write_round8(force)
    write_round9(force)
    write_phase2_round1(force)
    write_phase2_round2(force)
    write_phase2_round3(force)
    write_phase2_round4(force)
    write_phase2_round4_old_values(force)
    write_phase2_round5(force)
    write_phase2_round5_old_values(force)
    write_phase2_round6(force)
    # Phase 2 round 9: the old-value passes of rounds 7 and 8 (write_phase2_round7_old_values: crossing samples and
    # wall_shift_volume fluid; write_phase2_round8_old_values: wall_volume uniform) are no longer run. The values they
    # wrote stay in the cases they wrote them into; a case without a key now follows the current default (phase 2 is
    # in development: its earlier cases need not be kept bit for bit).
    write_phase2_round7(force)
    write_phase2_round7_wall_volume(force)
    write_phase2_round8(force)
    write_phase2_round9(force)
    write_phase2_round10(force)
    write_phase2_round11(force)
    return 0


def write_round2(force: bool) -> None:
    """Round 2 of claude/general_geometry_report.md:
      cavity_2d_n250_box_half_spaces_crossed   section 4: the 250^2 half-space box with junction_rule crossed (v_w of the
                                               crossed primitive's body: the lid corner walls move with the lid)
      cavity_2d_n500_box_half_spaces(_crossed) the same at 500^2 (the particles of cases/lid_driven_cavity_2d_n500, the
                                               numerics of ..._n500_xi0p001_eps0p0025_crossing; box [-0.501, 0.501]^2)
      cavity_2d_n500_rot30_walls               section 5: only the walls turned 30 degrees, 500^2 lattice
      taylor_couette_2d_r10_cfl0p075           section 7: R1/h = 10 with the CFL number halved (dt halves, c0 kept)"""
    library_2d = "../../../materials/standard.yaml"
    identity = np.eye(3)
    lid_bodies = [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}]
    crossed = "      junction_rule: crossed\n"
    for resolution, half_width, h, radius, pool in ((250, HALF_WIDTH_2D, 0.02, 0.002, "85760"),
                                                   (500, 0.501, 0.01, 0.001, "314624")):
        particles = ("  particles:\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/domain.obj,   material: stick_water}}\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall.obj,     material: stick_wall}}\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall_top.obj, material: stick_lid}}\n")
        for suffix, extra, what in (("", "", "junction_rule stationary (the default: the lid corner walls are the fixed "
                                              "walls', as in the box)"),
                                    ("_crossed", crossed, "junction_rule crossed (round 1's brief: v_w of the crossed "
                                                          "primitive's body; the lid corner walls move with the lid)")):
            name = f"cavity_2d_n{resolution}_box_half_spaces{suffix}"
            if resolution == 250 and not suffix:
                continue                                    # round 1's case
            write(name, case_text(
                f"GENERAL GEOMETRY (claude/general_geometry_report.md, round 2 section 4): the {resolution}^2 cavity\n"
                f"(cases/lid_driven_cavity_2d_n{resolution}_xi0p001_eps0p0025_crossing: its particles, numerics,\n"
                f"materials) with the box [-{half_width:g}, {half_width:g}]^2 as four half-spaces, {what}.",
                2, h, radius, 100.0, (0, 0, 0),
                geometry_text(box_primitives(half_width, 2, identity, lid_material=None), lid_bodies, 2, extra=extra),
                library_2d, particles=particles, frame=f"../../lid_driven_cavity_2d_n{resolution}/frame.obj",
                pool_size=pool), force)
    turn = rotation(30.0)
    turned_bodies = [{"name": "fixed"}, {"name": "lid", "velocity": turn @ np.array([1.0, 0.0, 0.0])}]
    write("cavity_2d_n500_rot30_walls", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md, round 2 section 5): the 500^2 cavity (Re 1000, the main\n"
        "series' numerics) with only the walls and the lid velocity turned 30 degrees about the centre; the lattice\n"
        "(dx 0.002) stays axis-aligned and is cut by the walls.\n"
        "analysis_rotation: the tools turn positions and velocities back by -30 degrees before the analysis.",
        2, 0.01, 0.001, 100.0, (0, 0, 0),
        geometry_text(box_primitives(0.501, 2, turn), turned_bodies, 2,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "rotation_degrees": 0.0, "lower": (-0.75, -0.75), "upper": (0.75, 0.75)},
                      analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0)}),
        library_2d), force)
    # ---- section 6, timing: the 1000^2 cavity and the 3-D N = 100 cavity with the box as half-spaces (their OBJ
    # particles), Taylor-Couette R1/h = 40 (crossing and the same particles with simple)
    write("cavity_2d_n1000_box_half_spaces", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md, round 2 section 6, timing): the 1000^2 cavity\n"
        "(cases/lid_driven_cavity_2d_n1000_xi0p001_eps0p0025_crossing: its particles, numerics, materials) with the box\n"
        "[-0.5005, 0.5005]^2 as four half-spaces (the general path).",
        2, 0.005, 0.0005, 100.0, (0, 0, 0),
        geometry_text(box_primitives(0.5005, 2, identity, lid_material=None), lid_bodies, 2),
        library_2d, particles=("  particles:\n"
                               "    - {file: ../../lid_driven_cavity_2d_n1000/domain.obj,   material: stick_water}\n"
                               "    - {file: ../../lid_driven_cavity_2d_n1000/wall.obj,     material: stick_wall}\n"
                               "    - {file: ../../lid_driven_cavity_2d_n1000/wall_top.obj, material: stick_lid}\n"),
        frame="../../lid_driven_cavity_2d_n1000/frame.obj", pool_size="1203584"), force)
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    write("cavity3d_n100_box_half_spaces", case_text(
        "GENERAL GEOMETRY (claude/general_geometry_report.md, round 2 section 6, timing): the 3-D N = 100 cavity of\n"
        "cases/cavity3d_re1000_n100_hdx4_crossing (its particles, numerics, materials) with the box [-0.505, 0.505]^3\n"
        "as six half-spaces (the general path).",
        3, 0.04, 0.005, 100.0, (0, 0, 0),
        geometry_text(box_primitives(0.505, 3, identity, lid_material=None),
                      [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}], 3),
        "../../cavity3d_re1000_n100/materials.yaml",
        particles=("  particles:\n"
                   "    - {file: ../../cavity3d_re1000_n100/domain.obj,   material: stick_water}\n"
                   "    - {file: ../../cavity3d_re1000_n100/wall.obj,     material: stick_wall}\n"
                   "    - {file: ../../cavity3d_re1000_n100/wall_top.obj, material: stick_lid}\n"),
        frame="../../cavity3d_re1000_n100/frame.obj", max_per_voxel=128, max_incoming=32, pool_size="1938048",
        numerics=numerics_3d), force)
    settings = TAYLOR_COUETTE
    inner, outer = settings["inner_radius"], settings["outer_radius"]
    omega = settings["inner_speed"] / inner
    ratio = 40
    h = inner / ratio
    spacing = h / settings["support_ratio"]
    reach = outer + h + 2.0 * spacing
    numerics = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 2000\n")
    primitives = [{"type": "circle", "name": "inner", "centre": (0.0, 0.0), "radius": inner, "fluid": "outside",
                   "body": 1},
                  {"type": "circle", "name": "outer", "centre": (0.0, 0.0), "radius": outer, "fluid": "inside"}]
    bodies = [{"name": "fixed"}, {"name": "inner cylinder", "angular_velocity": (0.0, 0.0, omega), "centre": (0.0, 0.0)}]
    # the CFL number 0.075 (dt = 0.075 h / c0 = 4.6875e-5): at 0.15 the start blows up at the inner cylinder (with round
    # 1's code as well; round 2 section 6): nu dt / h^2 doubles with every refinement at a fixed c0, and the explicit
    # viscous term (amplified at the walls by 1 + d / phi) sets the limit at Re = 20
    text = case_text(
        f"GENERAL GEOMETRY (claude/general_geometry_report.md, round 2 section 6, timing): taylor_couette_2d_r20 at\n"
        f"R1 / h = {ratio} (h = {h:g} = 5 dx, dx = {spacing:g}) with the CFL number 0.075 (0.15 blows up at the start:\n"
        f"a viscous time-step limit); the defrag cadence 2000 keeps cadence x dt <= 0.2.",
        2, h, 0.5 * spacing, settings["speed_of_sound"], (0, 0, 0),
        geometry_text(primitives, bodies, 2, lattice={"fluid_material": "couette_fluid", "wall_material": "couette_wall",
                                                      "origin": (0.5 * spacing, 0.5 * spacing),
                                                      "lower": (-reach, -reach), "upper": (reach, reach)}),
        "../taylor_couette_2d_r20/materials.yaml", numerics=numerics)
    if text.count("  cfl: 0.15\n") != 1:
        raise ValueError("taylor_couette_2d_r40: expected one 'cfl: 0.15'")
    write(f"taylor_couette_2d_r{ratio}", text.replace("  cfl: 0.15\n", "  cfl: 0.075\n"), force)
    write_simple_couette(ratio, force)
    source = CASE_ROOT / "taylor_couette_2d_r10" / "case.yaml"
    directory = CASE_ROOT / "taylor_couette_2d_r10_cfl0p075"
    if force or not (directory / "case.yaml").exists():
        text = without_round9(source.read_text(encoding="utf-8"))
        if text.count("  cfl: 0.15\n") != 1:
            raise ValueError(f"{source}: expected one 'cfl: 0.15'")
        text = (text.replace("  cfl: 0.15\n", "  cfl: 0.075\n")
                .replace("schema_version: 2\n\n", "schema_version: 2\n\n# ROUND 2, section 7: taylor_couette_2d_r10 with "
                                                  "the CFL number halved (dt halves, c0 kept).\n", 1)
                .replace("material_library: materials.yaml", "material_library: ../taylor_couette_2d_r10/materials.yaml"))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


def derive(source: str, name: str, comment: str, numerics_lines: dict, force: bool) -> None:
    """cases/general_geometry/<name>: cases/general_geometry/<source> with numerics keys set (an existing key's line
    replaced, a new one added at the top of numerics:), a comment line, and a case-local material library pointed at the
    source's directory (the same depth, so every other relative path stays valid)."""
    source_path = CASE_ROOT / source / "case.yaml"
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return
    text = without_round9(source_path.read_text(encoding="utf-8"))
    for key, value in numerics_lines.items():
        lines = [line for line in text.split("\n") if line.startswith(f"  {key}:")]
        if len(lines) > 1:
            raise ValueError(f"{source_path}: {len(lines)} lines '  {key}:'")
        if lines:
            text = text.replace(lines[0] + "\n", f"  {key}: {value}\n", 1)
        else:
            if text.count("\nnumerics:\n") != 1:
                raise ValueError(f"{source_path}: expected one 'numerics:' block")
            text = text.replace("\nnumerics:\n", f"\nnumerics:\n  {key}: {value}\n", 1)
    text = text.replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    if text.count("schema_version: 2\n\n") != 1:
        raise ValueError(f"{source_path}: expected 'schema_version: 2' and a blank line")
    text = text.replace("schema_version: 2\n\n", f"schema_version: 2\n\n# ROUND 3 (claude/general_geometry_report.md, "
                                                 f"第三轮): {source} with {comment}.\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


def write_round3(force: bool) -> None:
    """Round 3 of claude/general_geometry_report.md (numerics.shift_correction): <source>_shift_directional (A),
    <source>_shift_gradient (B), <source>_pst_half (the diagnostic: no correction, pst_main 0.05), and the R1/h = 10 case
    at c0 = 40 (taylor_couette_2d_r10_c40, the source of its A run)."""
    write_couette_sound_speed(10, 40.0, force)
    directional = {"shift_correction": "directional"}
    gradient = {"shift_correction": "gradient"}
    for source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_box_half_spaces", "cavity_2d_n500_rot30_walls",
                   "cavity_2d_n500_box_half_spaces", "cavity_2d_n1000_box_half_spaces", "cavity3d_n50_rot30",
                   "cavity3d_n100_box_half_spaces", "taylor_couette_2d_r10", "taylor_couette_2d_r10_c40",
                   "taylor_couette_2d_r20", "taylor_couette_2d_r20_c40", "hydrostatic_2d_hexagon",
                   "hydrostatic_2d_triangle"):
        derive(source, f"{source}_shift_directional", "numerics.shift_correction directional (A)", directional, force)
    for source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_box_half_spaces", "cavity_2d_n1000_box_half_spaces",
                   "cavity3d_n50_rot30", "cavity3d_n100_box_half_spaces", "taylor_couette_2d_r20"):
        derive(source, f"{source}_shift_gradient", "numerics.shift_correction gradient (B)", gradient, force)
    for source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_box_half_spaces"):
        derive(source, f"{source}_pst_half", "the diagnostic: no correction, the PST main coefficient halved "
                                             "(pst_main 0.05)", {"pst_main": "0.05"}, force)


ROUND4_TRANSLATIONS = {"x1of3": (1.0 / 3.0, 0.0), "x2of3": (2.0 / 3.0, 0.0), "y1of2": (0.0, 0.5)}


def write_round4(force: bool) -> None:
    """Round 4 of claude/general_geometry_report.md (第四轮): the oblique-wall deficit's two diagnostics.
      (a) the cavity translated against the lattice by (tx, ty) dx: the lattice origin moved by -(tx, ty) dx (the same
          relative position, so the cavity and the analysis frame stay where they were):
            cavity_2d_n250_rot30_walls_translated_{x1of3, x2of3, y1of2}   walls-only, (dx/3, 0), (2dx/3, 0), (0, dx/2)
            cavity_2d_n250_box_lattice_translated_x1of3                    axis-aligned (the lattice fill of the
                                                                           box), (dx/3, 0): walls still parallel to
                                                                           the lattice, the first layer no longer at
                                                                           dx/2
      (b) the smooth lid: the lid body's velocity_profile (quartic: v_w = U 16 s^2 (1 - s)^2 t, s from the corner the
          lid moves away from, over the side length):
            cavity_2d_n{250,500}_box_half_spaces_smooth_lid, cavity_2d_n{250,500}_rot30_walls_smooth_lid,
            cavity_2d_n250_rot30_walls_translated_x1of3_smooth_lid"""
    library_2d = "../../../materials/standard.yaml"
    spacing_250 = 0.004
    extent_2d = {"lower": (-0.75, -0.75), "upper": (0.75, 0.75)}
    turn = rotation(30.0)
    identity = np.eye(3)

    def lid_bodies(turn_matrix: np.ndarray, half_width: float, smooth: bool) -> list:
        lid = {"name": "lid", "velocity": turn_matrix @ np.array([1.0, 0.0, 0.0])}
        if smooth:
            lid["velocity_profile"] = {"kind": "quartic", "start": turn_matrix @ np.array([-half_width, half_width, 0.0]),
                                       "length": 2.0 * half_width}
        return [{"name": "fixed"}, lid]

    smooth_note = ("The lid's velocity_profile (round 4, (b)): v_w(x_c) = U f(s) t, f(s) = 16 s^2 (1 - s)^2 (0 outside\n"
                   "[0, 1]), s = (x_c - p0) . t / L, p0 = the upper-left corner (in the lid's frame), L = the side; Re 1000\n"
                   "with U = the largest lid speed.")

    # ---- (a) the translated cavity, and (b) on the walls-only one translated by (dx/3, 0)
    for label, (along_x, along_y) in ROUND4_TRANSLATIONS.items():
        origin = (-along_x * spacing_250, -along_y * spacing_250)
        for smooth in ((False, True) if label == "x1of3" else (False,)):
            write(f"cavity_2d_n250_rot30_walls_translated_{label}" + ("_smooth_lid" if smooth else ""), case_text(
                "GENERAL GEOMETRY round 4 (claude/general_geometry_report.md 第四轮, diagnostic (a)): "
                "cavity_2d_n250_rot30_walls\n"
                f"(only the walls and the lid velocity turned 30 degrees) with the cavity translated by ({along_x:g} dx, "
                f"{along_y:g} dx)\nagainst the lattice: the lattice origin at {_vector(origin, 2)} (the cavity and the "
                "analysis frame unchanged).\n" + (smooth_note if smooth else ""),
                2, 0.02, 0.002, 100.0, (0, 0, 0),
                geometry_text(box_primitives(HALF_WIDTH_2D, 2, turn), lid_bodies(turn, HALF_WIDTH_2D, smooth), 2,
                              lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                                       "origin": origin, "rotation_degrees": 0.0, **extent_2d},
                              analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0)}),
                library_2d), force)
    along_x = ROUND4_TRANSLATIONS["x1of3"][0]
    write("cavity_2d_n250_box_lattice_translated_x1of3", case_text(
        "GENERAL GEOMETRY round 4 (claude/general_geometry_report.md 第四轮, diagnostic (a)): the axis-aligned 250^2\n"
        "cavity (the box [-0.502, 0.502]^2 as four half-spaces, the lattice fill) translated by (dx/3, 0) against the\n"
        f"lattice: the lattice origin at ({-along_x * spacing_250:.17g}, 0). The walls stay parallel to the lattice; the "
        "first layer\nis no longer dx/2 from the side walls.",
        2, 0.02, 0.002, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_2D, 2, identity), lid_bodies(identity, HALF_WIDTH_2D, False), 2,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "origin": (-along_x * spacing_250, 0.0), **extent_2d}),
        library_2d), force)

    # ---- (b) the smooth lid on the axis-aligned box (the OBJ particles) and the walls-only cavity, 250^2 and 500^2
    for resolution, half_width, h, radius, pool in ((250, HALF_WIDTH_2D, 0.02, 0.002, "85760"),
                                                   (500, 0.501, 0.01, 0.001, "314624")):
        particles = ("  particles:\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/domain.obj,   material: stick_water}}\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall.obj,     material: stick_wall}}\n"
                     f"    - {{file: ../../lid_driven_cavity_2d_n{resolution}/wall_top.obj, material: stick_lid}}\n")
        write(f"cavity_2d_n{resolution}_box_half_spaces_smooth_lid", case_text(
            f"GENERAL GEOMETRY round 4 (claude/general_geometry_report.md 第四轮, diagnostic (b)): the {resolution}^2 "
            f"cavity\n(the particles of cases/lid_driven_cavity_2d_n{resolution}) with the box [-{half_width:g}, "
            f"{half_width:g}]^2 as four half-spaces\n(cavity_2d_n{resolution}_box_half_spaces) and a smooth lid.\n"
            + smooth_note,
            2, h, radius, 100.0, (0, 0, 0),
            geometry_text(box_primitives(half_width, 2, identity, lid_material=None),
                          lid_bodies(identity, half_width, True), 2),
            library_2d, particles=particles, frame=f"../../lid_driven_cavity_2d_n{resolution}/frame.obj",
            pool_size=pool), force)
        write(f"cavity_2d_n{resolution}_rot30_walls_smooth_lid", case_text(
            f"GENERAL GEOMETRY round 4 (claude/general_geometry_report.md 第四轮, diagnostic (b)): "
            f"cavity_2d_n{resolution}_rot30_walls\n(only the walls and the lid velocity turned 30 degrees, the lattice "
            f"dx {2 * radius:g} axis-aligned) with a smooth lid.\n" + smooth_note + "\n"
            "analysis_rotation: the tools turn positions and velocities back by -30 degrees before the analysis.",
            2, h, radius, 100.0, (0, 0, 0),
            geometry_text(box_primitives(half_width, 2, turn), lid_bodies(turn, half_width, True), 2,
                          lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                                   "rotation_degrees": 0.0, **extent_2d},
                          analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0)}),
            library_2d), force)


ROUND5_COMBINATIONS = {
    # name suffix -> (the fluid lattice's rotation, the walls' lattice: None = the fluid's, else its rotation, what)
    "rot30_all_smooth_lid": (30.0, None, "walls parallel + fluid parallel (the whole cavity turned: walls, lattice, lid)"),
    "rot30_wall_parallel_fluid_cut_smooth_lid": (0.0, 30.0, "walls parallel (their lattice turned with the cavity) + "
                                                            "fluid cut (the axis-aligned lattice, sigma >= dx / 2)"),
    "rot30_wall_cut_fluid_parallel_smooth_lid": (30.0, 0.0, "walls cut (the axis-aligned lattice outside the walls) + "
                                                            "fluid parallel (the lattice turned with the cavity)"),
}


def write_round5(force: bool) -> None:
    """Round 5 of claude/general_geometry_report.md (第五轮（诊断）): the 30-degree cavity with the smooth lid, the wall
    particles and the fluid particles each from the lattice turned with the cavity ("parallel": rows dx / 2, 3 dx / 2, ..
    from every wall) or the axis-aligned one ("cut": the points the walls cut out), 250^2 and 500^2:
        cavity_2d_n{250,500}_rot30_all_smooth_lid                    parallel + parallel
        cavity_2d_n{250,500}_rot30_wall_parallel_fluid_cut_smooth_lid
        cavity_2d_n{250,500}_rot30_wall_cut_fluid_parallel_smooth_lid
    (cut + cut is round 4's cavity_2d_n{250,500}_rot30_walls_smooth_lid.) Both lattices have the spacing dx and the
    origin at the cavity's centre; the walls' records (nearest point, mirror, body) come from the primitives as always.
    And the uniform-lid axis-aligned 500^2 cavity translated by (dx/3, 0) against the lattice:
        cavity_2d_n500_box_lattice_translated_x1of3"""
    library_2d = "../../../materials/standard.yaml"
    extent_2d = {"lower": (-0.75, -0.75), "upper": (0.75, 0.75)}
    turn = rotation(30.0)
    smooth_note = ("The lid's velocity_profile (round 4, (b)): v_w(x_c) = U f(s) t, f(s) = 16 s^2 (1 - s)^2, s from the\n"
                   "upper-left corner over the side; Re 1000 with U = the largest lid speed.")
    for resolution, half_width, h, radius in ((250, HALF_WIDTH_2D, 0.02, 0.002), (500, 0.501, 0.01, 0.001)):
        lid = {"name": "lid", "velocity": turn @ np.array([1.0, 0.0, 0.0]),
               "velocity_profile": {"kind": "quartic", "start": turn @ np.array([-half_width, half_width, 0.0]),
                                    "length": 2.0 * half_width}}
        for suffix, (fluid_degrees, wall_degrees, what) in ROUND5_COMBINATIONS.items():
            lattice = {"fluid_material": "stick_water", "wall_material": "stick_wall",
                       "rotation_degrees": fluid_degrees, **extent_2d}
            if wall_degrees is not None:
                lattice["wall_lattice"] = {"rotation_degrees": wall_degrees}
            write(f"cavity_2d_n{resolution}_{suffix}", case_text(
                f"GENERAL GEOMETRY round 5 (claude/general_geometry_report.md 第五轮（诊断）): the {resolution}^2 cavity "
                f"(Re 1000)\nturned 30 degrees about its centre, the smooth lid; {what}.\n"
                "lattice_fill.wall_lattice (DIAGNOSTIC): the walls' own lattice (same spacing dx, origin the centre).\n"
                + smooth_note + "\n"
                "analysis_rotation: the tools turn positions and velocities back by -30 degrees before the analysis.",
                2, h, radius, 100.0, (0, 0, 0),
                geometry_text(box_primitives(half_width, 2, turn), [{"name": "fixed"}, lid], 2, lattice=lattice,
                              analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0)}),
                library_2d), force)
    spacing_500 = 0.002
    along_x = ROUND4_TRANSLATIONS["x1of3"][0]
    identity = np.eye(3)
    write("cavity_2d_n500_box_lattice_translated_x1of3", case_text(
        "GENERAL GEOMETRY round 5 (claude/general_geometry_report.md 第五轮（诊断）): the axis-aligned 500^2 cavity (the\n"
        "box [-0.501, 0.501]^2 as four half-spaces, the lattice fill, the uniform lid) translated by (dx/3, 0) against\n"
        f"the lattice: the lattice origin at ({-along_x * spacing_500:.17g}, 0) (round 4's 250^2 case at 500^2).",
        2, 0.01, 0.001, 100.0, (0, 0, 0),
        geometry_text(box_primitives(0.501, 2, identity), [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}],
                      2, lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                                  "origin": (-along_x * spacing_500, 0.0), **extent_2d}),
        library_2d), force)
    # its (0, 0) partner from the lattice fill (the host check that the fill gives the OBJ particles of the 500^2
    # main series, so that round 2's OBJ run is the (0, 0) result)
    write("cavity_2d_n500_box_lattice", case_text(
        "GENERAL GEOMETRY round 5: the axis-aligned 500^2 cavity (the box [-0.501, 0.501]^2 as four half-spaces, the\n"
        "uniform lid), particles from the lattice fill (origin 0, spacing 0.002): the host check that the fill gives\n"
        "the OBJ particles of cases/lid_driven_cavity_2d_n500.",
        2, 0.01, 0.001, 100.0, (0, 0, 0),
        geometry_text(box_primitives(0.501, 2, identity), [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}],
                      2, lattice={"fluid_material": "stick_water", "wall_material": "stick_wall", **extent_2d}),
        library_2d), force)


def write_couette_sound_speed(ratio: int, speed_of_sound: float, force: bool) -> None:
    """cases/general_geometry/taylor_couette_2d_r<ratio>_c<c0>: taylor_couette_2d_r<ratio> with another speed of sound
    (the Mach number of claude/general_geometry_report.md 4.5; the time step follows c0, the defrag cadence stays)."""
    source = CASE_ROOT / f"taylor_couette_2d_r{ratio}" / "case.yaml"
    directory = CASE_ROOT / f"taylor_couette_2d_r{ratio}_c{speed_of_sound:g}"
    if (directory / "case.yaml").exists() and not force:
        return
    text = without_round9(source.read_text(encoding="utf-8"))
    old_speed = f"  speed_of_sound: {TAYLOR_COUETTE['speed_of_sound']:g}\n"
    old_comment = f"c0 = {TAYLOR_COUETTE['speed_of_sound']:g}\n# (Mach {1.0 / TAYLOR_COUETTE['speed_of_sound']:g})"
    if old_speed not in text or old_comment not in text:
        raise ValueError(f"{source}: no '{old_speed.strip()}' or comment to replace")
    text = (text.replace(old_speed, f"  speed_of_sound: {speed_of_sound:g}\n")
            .replace(old_comment, f"c0 = {speed_of_sound:g}\n# (Mach {1.0 / speed_of_sound:g}; the Mach test)")
            .replace("material_library: materials.yaml", f"material_library: ../taylor_couette_2d_r{ratio}/materials.yaml"))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


def write_simple_couette(ratio: int, force: bool) -> None:
    """cases/general_geometry/taylor_couette_2d_r<ratio>_simple: the lattice fill of taylor_couette_2d_r<ratio> (fluid and
    the walls -h < sigma < 0) as OBJ files, wall_boundary simple, the walls static (simple has no rotating wall): the
    same particle set for the timing comparison of claude/general_geometry_report.md 4.5 (not a physical case)."""
    import yaml
    from experiment.v7.utils.wall_geometry_v7 import lattice_fill, parse_wall_geometry
    source = CASE_ROOT / f"taylor_couette_2d_r{ratio}" / "case.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    geometry = parse_wall_geometry(data["numerics"]["wall_crossing"]["geometry"], 2)
    fill = geometry.lattice_fill
    spacing = 2.0 * float(data["physics"]["particle_radius"])
    filled = lattice_fill(geometry, spacing, float(data["physics"]["h"]), fill.extent_lower, fill.extent_upper)
    directory = CASE_ROOT / f"taylor_couette_2d_r{ratio}_simple"
    if (directory / "case.yaml").exists() and (directory / "domain.obj").exists() and not force:
        return
    directory.mkdir(parents=True, exist_ok=True)
    for name, positions in (("domain.obj", filled.fluid_positions), ("wall.obj", filled.wall_positions)):
        with open(directory / name, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"# {positions.shape[0]} particles\n")
            for x, y, z in positions:
                handle.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
    everything = np.concatenate([filled.fluid_positions, filled.wall_positions])
    with open(directory / "frame.obj", "w", encoding="utf-8", newline="\n") as handle:
        for corner in (everything.min(axis=0), everything.max(axis=0)):
            handle.write(f"v {corner[0]:.9f} {corner[1]:.9f} {corner[2]:.9f}\n")
    numerics = data["numerics"]
    pool = int(1.2 * everything.shape[0] / 128 + 1) * 128
    text = (without_round9(source.read_text(encoding="utf-8"))
            .split("numerics:", 1)[0].replace("schema_version: 2\n\n", "schema_version: 2\n\n# TIMING ONLY (claude/"
                                              "general_geometry_report.md 4.5): the particles of "
                                              f"taylor_couette_2d_r{ratio} with wall_boundary simple, static walls.\n"))
    text += ("numerics:\n" + NUMERICS_2D.replace("  wall_boundary: crossing\n  volume_constraint:\n    enabled: true\n",
                                                 "  wall_boundary: simple\n")
             .replace("  defrag_cadence: 1000\n", f"  defrag_cadence: {numerics['defrag_cadence']}\n")
             + f"\ncapacities:\n  pool_size: {pool}\n  max_per_voxel: 96\n  max_incoming: 16\n  workgroup: 128\n\n"
             "material_library: ../taylor_couette_2d_r20/materials.yaml\n\ngeometry:\n  frame: frame.obj\n"
             "  particles:\n    - {file: domain.obj, material: couette_fluid}\n"
             "    - {file: wall.obj,   material: couette_wall}\n")
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)} "
          f"({filled.fluid_positions.shape[0]:,} fluid, {filled.wall_positions.shape[0]:,} walls)")


def fitted_variant(source: str, force: bool) -> None:
    """cases/general_geometry/<source>_fitted: <source> with lattice_fill.wall_layout fitted (round 6), a comment line,
    and a case-local material library pointed at the source's directory (the same depth, so every other relative path
    stays valid)."""
    source_path = CASE_ROOT / source / "case.yaml"
    directory = CASE_ROOT / f"{source}_fitted"
    if (directory / "case.yaml").exists() and not force:
        return
    text = without_round9(source_path.read_text(encoding="utf-8"))
    if "wall_layout" in text or "wall_lattice" in text:
        raise ValueError(f"{source_path}: already lays out its walls (wall_layout / wall_lattice)")
    lines = text.split("\n")
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    if text.count("      lattice_fill:\n") != 1 or len(extent) != 1:
        raise ValueError(f"{source_path}: expected one lattice_fill with one extent line")
    lines.insert(extent[0] + 1, "        wall_layout: fitted")
    text = "\n".join(lines)
    text = text.replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    if text.count("schema_version: 2\n\n") != 1:
        raise ValueError(f"{source_path}: expected 'schema_version: 2' and a blank line")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n# ROUND 6 (claude/general_geometry_report.md, "
                        f"第六轮): {source} with lattice_fill.wall_layout fitted\n# (the walls in layers (k + 1/2) dx "
                        "behind every surface; the fluid from the lattice as before).\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


ROUND6_FITTED_SOURCES = (
    "cavity_2d_n250_rot30_walls_smooth_lid", "cavity_2d_n500_rot30_walls_smooth_lid",          # 3.2, smooth lid
    "cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot30_walls_translated_x1of3",               # 3.2, uniform lid
    "taylor_couette_2d_r10", "taylor_couette_2d_r20",                                          # 3.3
    "hydrostatic_2d_hexagon", "hydrostatic_2d_triangle", "hydrostatic_2d_circle",              # 3.4
    "hydrostatic_2d_box_cylinder", "hydrostatic_3d_sphere",                                     # 3.1 only
    "cavity3d_n50_rot30_walls", "taylor_couette_3d")                                           # 3.4, 3-D smoke


def write_round6(force: bool) -> None:
    """Round 6 of claude/general_geometry_report.md (第六轮): lattice_fill.wall_layout fitted. New lattice-layout
    geometries (their fitted twins below):
        hydrostatic_2d_box_cylinder   the 250^2 hydrostatic box with a solid circle (R 0.2, fluid outside) in it
        hydrostatic_3d_sphere         a sphere of radius 0.5 full of fluid at rest (dx 0.02, h = 4 dx, gravity -y)
        cavity3d_n50_rot30_walls      cavity3d_n50_rot30 with the lattice NOT turned (the walls cut the lattice)
        taylor_couette_3d             3-D Taylor-Couette: cylinders R1 0.5 (Omega1 R1 = 1) and R2 1 about z, end plates
                                      z = +-0.15 at rest; dx 0.02, h = 4 dx, Re 20, c0 20
    and <source>_fitted for every source of ROUND6_FITTED_SOURCES."""
    library_2d = "../../../materials/standard.yaml"
    extent_2d = {"lower": (-0.75, -0.75), "upper": (0.75, 0.75)}
    identity = np.eye(3)
    gravity = (0.0, -10.0, 0.0)
    fixed = [{"name": "fixed"}]
    write("hydrostatic_2d_box_cylinder", case_text(
        "GENERAL GEOMETRY round 6 (claude/general_geometry_report.md 第六轮, 3.1): the 250^2 hydrostatic box (the box\n"
        "[-0.502, 0.502]^2 as four half-spaces, all at rest) with a solid circle of radius 0.2 at the centre (fluid\n"
        "outside: a convex curved wall); gravity -y, dx 0.004, h = 0.02, c0 = 100, volume constraint on.",
        2, 0.02, 0.002, 100.0, gravity,
        geometry_text(box_primitives(HALF_WIDTH_2D, 2, identity, lid_body=0, lid_material=None)
                      + [{"type": "circle", "name": "cylinder", "centre": (0.0, 0.0), "radius": 0.2,
                          "fluid": "outside"}], fixed, 2,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall", **extent_2d}),
        library_2d), force)
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    write("hydrostatic_3d_sphere", case_text(
        "GENERAL GEOMETRY round 6 (claude/general_geometry_report.md 第六轮, 3.1): a sphere of radius 0.5 at the origin\n"
        "full of fluid at rest (a concave curved wall in 3-D), gravity -y (|g| = 10), dx 0.02, h = 0.08 = 4 dx, c0 = "
        "100,\nvolume constraint on.",
        3, 0.08, 0.01, 100.0, gravity,
        geometry_text([{"type": "sphere", "name": "sphere", "centre": (0.0, 0.0, 0.0), "radius": 0.5,
                        "fluid": "inside"}], fixed, 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.65, -0.65, -0.65), "upper": (0.65, 0.65, 0.65)}),
        "../../../materials/standard.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)
    axis = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    turn_3d = rotation(30.0, axis)
    write("cavity3d_n50_rot30_walls", case_text(
        "GENERAL GEOMETRY round 6 (claude/general_geometry_report.md 第六轮): cavity3d_n50_rot30 (the 3-D N = 50 cavity\n"
        "at Re 1000, h / dx = 4, turned 30 degrees about (1, 1, 1) / sqrt(3)) with the lattice NOT turned: the walls\n"
        "cut the axis-aligned lattice (the 3-D 'walls only').",
        3, 0.08, 0.01, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_3D, 3, turn_3d),
                      [{"name": "fixed"}, {"name": "lid", "velocity": turn_3d @ np.array([1.0, 0.0, 0.0])}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.95, -0.95, -0.95), "upper": (0.95, 0.95, 0.95)},
                      analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0, 0.0), "axis": axis}),
        "../../cavity3d_re1000_n50/materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)
    settings = TAYLOR_COUETTE
    inner, outer = settings["inner_radius"], settings["outer_radius"]
    omega = settings["inner_speed"] / inner
    viscosity = settings["inner_speed"] * (outer - inner) / settings["reynolds"]
    materials = (f"# Taylor-Couette fluid: nu = Omega1 R1 (R2 - R1) / Re = {viscosity:g}\n"
                 f"couette_fluid:\n  kind: fluid\n  rest_density: 1000.0\n  viscosity: {viscosity!r}\n\n"
                 f"couette_wall:\n  kind: boundary\n  rest_density: 1000.0\n  viscosity: {viscosity!r}\n")
    spacing, h, half_height = 0.02, 0.08, 0.15
    reach = outer + h + 2.0 * spacing
    # the volume constraint updates at defrags: cadence x dt = 300 x 6e-4 = 0.18 <= 0.2 (dt = 0.15 h / c0)
    numerics_couette = numerics_3d.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 300\n")
    write("taylor_couette_3d", case_text(
        "GENERAL GEOMETRY round 6 (claude/general_geometry_report.md 第六轮, 3.4): 3-D Taylor-Couette between the\n"
        f"cylinders R1 = {inner:g} (Omega1 = {omega:g} about z, Omega1 R1 = 1) and R2 = {outer:g} (at rest), closed by "
        f"plates at z = +-{half_height:g}\n(at rest; height {2 * half_height:g} = 3.75 h); Re = Omega1 R1 (R2 - R1) / "
        f"nu = {settings['reynolds']:g}, dx {spacing:g}, h = {h:g} = 4 dx (R1 / h = 6.25),\nc0 = "
        f"{settings['speed_of_sound']:g}, volume constraint on. A smoke test (the end plates make it 3-D; no analytic "
        "solution).",
        3, h, 0.5 * spacing, settings["speed_of_sound"], (0, 0, 0),
        geometry_text([{"type": "cylinder", "name": "inner", "centre": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0),
                        "radius": inner, "fluid": "outside", "body": 1},
                       {"type": "cylinder", "name": "outer", "centre": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0),
                        "radius": outer, "fluid": "inside"},
                       {"type": "half_space", "name": "bottom", "point": (0.0, 0.0, -half_height),
                        "normal": (0.0, 0.0, 1.0)},
                       {"type": "half_space", "name": "top", "point": (0.0, 0.0, half_height),
                        "normal": (0.0, 0.0, -1.0)}],
                      [{"name": "fixed"}, {"name": "inner cylinder", "angular_velocity": (0.0, 0.0, omega),
                                           "centre": (0.0, 0.0, 0.0)}], 3,
                      lattice={"fluid_material": "couette_fluid", "wall_material": "couette_wall",
                               "origin": (0.5 * spacing, 0.5 * spacing, 0.0),
                               "lower": (-reach, -reach, -half_height - h - 2.0 * spacing),
                               "upper": (reach, reach, half_height + h + 2.0 * spacing)}),
        "materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_couette), force,
        extra_files={"materials.yaml": materials})
    for source in ROUND6_FITTED_SOURCES:
        fitted_variant(source, force)


def fluid_fill_variant(source: str, mode: str, force: bool) -> str:
    """cases/general_geometry/<source>_<suffix>: <source> (a round-6 *_fitted case) with lattice_fill.fluid_fill <mode>
    (round 7) and a comment line; suffix scaled (standoff_scaled) or flush. The same depth, so every relative path
    stays valid. Returns the new case's name."""
    suffix = {"standoff_scaled": "scaled", "flush": "flush"}[mode]
    name = f"{source}_{suffix}"
    source_path = CASE_ROOT / source / "case.yaml"
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return name
    text = without_round9(source_path.read_text(encoding="utf-8"))
    if "fluid_fill" in text or text.count("        wall_layout: fitted\n") != 1:
        raise ValueError(f"{source_path}: expected one 'wall_layout: fitted' line and no fluid_fill")
    text = text.replace("        wall_layout: fitted\n", f"        wall_layout: fitted\n        fluid_fill: {mode}\n")
    what = {"standoff_scaled": "the fluid's lattice points as before (sigma >= dx / 2), its mass x |Omega| / (N_f dx^d)",
            "flush": "the fluid on every lattice point with sigma >= 0, its mass x |Omega| / (N_f dx^d)"}[mode]
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n# ROUND 7 (claude/general_geometry_report.md, "
                        f"第七轮): {source} with lattice_fill.fluid_fill {mode}\n# ({what}; it starts at rho0 x that "
                        "factor; the volume constraint's target sum m / rho0 = |Omega|).\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    return name


ROUND7_SCALED_SOURCES = (
    "hydrostatic_2d_hexagon_fitted", "hydrostatic_2d_triangle_fitted", "hydrostatic_2d_box_cylinder_fitted",   # 3.2
    "hydrostatic_2d_circle_fitted",
    "cavity3d_n50_rot30_walls_fitted", "cavity3d_n70_rot30_walls_fitted",                                      # 3.3
    "cavity_2d_n250_rot30_walls_smooth_lid_fitted", "cavity_2d_n500_rot30_walls_smooth_lid_fitted",            # 3.4
    "taylor_couette_2d_r10_fitted", "taylor_couette_2d_r20_fitted",                                            # 3.5
    "taylor_couette_3d_fitted")                                                                                # 3.6
ROUND7_FLUSH_SOURCES = ("cavity3d_n50_rot30_walls_fitted", "cavity3d_n70_rot30_walls_fitted",                  # 3.3
                        "cavity_2d_n250_rot30_walls_smooth_lid_fitted",                                         # 3.4
                        # extra (not in the brief): flush on the hydrostatic and Taylor-Couette checks as well
                        "hydrostatic_2d_hexagon_fitted", "hydrostatic_2d_triangle_fitted",
                        "hydrostatic_2d_box_cylinder_fitted", "hydrostatic_2d_circle_fitted",
                        "taylor_couette_2d_r10_fitted", "taylor_couette_2d_r20_fitted",
                        "cavity_2d_n500_rot30_walls_smooth_lid_fitted", "taylor_couette_3d_fitted")


def write_round7(force: bool) -> None:
    """Round 7 of claude/general_geometry_report.md (第七轮): the hole fill of the fitted walls (on by default, nothing to
    write) and lattice_fill.fluid_fill. New geometries:
        cavity3d_n70_rot30_walls        the 3-D N = 70 cavity (cases/cavity3d_re1000_n70_hdx4_crossing: box
                                        [-a, a]^3, a = 0.5 + dx / 2, dx = 1 / 70, h = 4 dx, Re 1000 on 1 + dx) with the
                                        walls turned 30 degrees about (1, 1, 1) / sqrt(3), the lattice not (and its
                                        _fitted twin)
        cavity3d_n70_box_half_spaces    the axis-aligned N = 70 cavity's OBJ particles with the box as six half-spaces
                                        (the control, as cavity3d_n50_box_half_spaces)
    and <source>_scaled / <source>_flush for ROUND7_SCALED_SOURCES / ROUND7_FLUSH_SOURCES."""
    spacing = 1.0 / 70.0
    half_width = 0.5 + 0.5 * spacing
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    axis = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    turn_3d = rotation(30.0, axis)
    write("cavity3d_n70_rot30_walls", case_text(
        "GENERAL GEOMETRY round 7 (claude/general_geometry_report.md 第七轮, 3.3): the 3-D N = 70 cavity at Re 1000\n"
        "(cases/cavity3d_re1000_n70_hdx4_crossing: box [-a, a]^3, a = 0.5 + dx / 2, dx = 1 / 70, h = 4 dx, its\n"
        "materials) with the walls and the lid velocity turned 30 degrees about (1, 1, 1) / sqrt(3), the lattice NOT\n"
        "turned (the walls cut the axis-aligned lattice), as cavity3d_n50_rot30_walls.",
        3, 4.0 * spacing, 0.5 * spacing, 100.0, (0, 0, 0),
        geometry_text(box_primitives(half_width, 3, turn_3d),
                      [{"name": "fixed"}, {"name": "lid", "velocity": turn_3d @ np.array([1.0, 0.0, 0.0])}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.95, -0.95, -0.95), "upper": (0.95, 0.95, 0.95)},
                      analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0, 0.0), "axis": axis}),
        "../../cavity3d_re1000_n70/materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)
    fitted_variant("cavity3d_n70_rot30_walls", force)
    write("cavity3d_n70_box_half_spaces", case_text(
        "GENERAL GEOMETRY round 7 (claude/general_geometry_report.md 第七轮, 3.3, control): the axis-aligned 3-D N = 70\n"
        "cavity of cases/cavity3d_re1000_n70_hdx4_crossing (its particles, numerics, materials) with the box\n"
        "[-a, a]^3 (a = 0.5 + dx / 2, dx = 1 / 70) written as six half-spaces: the general path on the box.",
        3, 4.0 * spacing, 0.5 * spacing, 100.0, (0, 0, 0),
        geometry_text(box_primitives(half_width, 3, np.eye(3), lid_material=None),
                      [{"name": "fixed"}, {"name": "lid", "velocity": (1.0, 0.0, 0.0)}], 3),
        "../../cavity3d_re1000_n70/materials.yaml",
        particles=("  particles:\n"
                   "    - {file: ../../cavity3d_re1000_n70/domain.obj,   material: stick_water}\n"
                   "    - {file: ../../cavity3d_re1000_n70/wall.obj,     material: stick_wall}\n"
                   "    - {file: ../../cavity3d_re1000_n70/wall_top.obj, material: stick_lid}\n"),
        frame="../../cavity3d_re1000_n70/frame.obj", max_per_voxel=128, max_incoming=32, pool_size="810752",
        numerics=numerics_3d), force)
    for source in ROUND7_SCALED_SOURCES:
        fluid_fill_variant(source, "standoff_scaled", force)
    for source in ROUND7_FLUSH_SOURCES:
        fluid_fill_variant(source, "flush", force)


def relax_variant(source: str, force: bool) -> str:
    """cases/general_geometry/<source>_relax: <source> (a round-7 *_flush case) with lattice_fill.fluid_relax on (round
    8) and a comment line. The same depth, so every relative path stays valid."""
    name = f"{source}_relax"
    source_path = CASE_ROOT / source / "case.yaml"
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return name
    text = without_round9(source_path.read_text(encoding="utf-8"))
    if "        fluid_relax:" in text or text.count("        fluid_fill: flush\n") != 1:
        raise ValueError(f"{source_path}: expected one 'fluid_fill: flush' line and no fluid_relax")
    text = text.replace("        fluid_fill: flush\n", "        fluid_fill: flush\n        fluid_relax: on\n")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n# ROUND 8 (claude/general_geometry_report.md, "
                        f"第八轮): {source} with lattice_fill.fluid_relax on\n# (the flush fluid relaxed by the solver's "
                        "particle shifting before the run, walls fixed; then rho0 and the case's velocities).\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    return name


ROUND8_RELAX_SOURCES = (
    "hydrostatic_2d_hexagon_fitted_flush", "hydrostatic_2d_triangle_fitted_flush",                    # 3.2
    "hydrostatic_2d_box_cylinder_fitted_flush", "hydrostatic_2d_circle_fitted_flush",
    "cavity3d_n50_rot30_walls_fitted_flush", "cavity3d_n70_rot30_walls_fitted_flush",                 # 3.3
    "cavity_2d_n250_rot30_walls_smooth_lid_fitted_flush", "cavity_2d_n500_rot30_walls_smooth_lid_fitted_flush",  # 3.4
    "taylor_couette_2d_r10_fitted_flush", "taylor_couette_2d_r20_fitted_flush",                       # 3.5
    "taylor_couette_3d_fitted_flush",                                                                 # 3.6
    "cavity3d_n100_rot30_walls_fitted_flush")                                                         # timing only


def write_round8(force: bool) -> None:
    """Round 8 of claude/general_geometry_report.md (第八轮): lattice_fill.fluid_relax. New geometry (for the timing of
    the relaxation at N = 100 only): cavity3d_n100_rot30_walls (the 3-D N = 100 cavity of
    cases/cavity3d_re1000_n100_hdx4_crossing, h = 4 dx, dx = 0.01, box [-0.505, 0.505]^3, walls turned 30 degrees, the
    lattice not), its _fitted and _fitted_flush twins; and <source>_relax for ROUND8_RELAX_SOURCES."""
    spacing = 0.01
    half_width = 0.5 + 0.5 * spacing
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    axis = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    turn_3d = rotation(30.0, axis)
    write("cavity3d_n100_rot30_walls", case_text(
        "GENERAL GEOMETRY round 8 (claude/general_geometry_report.md 第八轮): the 3-D N = 100 cavity at Re 1000\n"
        "(cases/cavity3d_re1000_n100_hdx4_crossing: box [-a, a]^3, a = 0.5 + dx / 2, dx = 0.01, h = 4 dx, its materials)\n"
        "with the walls and the lid velocity turned 30 degrees about (1, 1, 1) / sqrt(3), the lattice not turned; for\n"
        "the timing of lattice_fill.fluid_relax.",
        3, 4.0 * spacing, 0.5 * spacing, 100.0, (0, 0, 0),
        geometry_text(box_primitives(half_width, 3, turn_3d),
                      [{"name": "fixed"}, {"name": "lid", "velocity": turn_3d @ np.array([1.0, 0.0, 0.0])}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.95, -0.95, -0.95), "upper": (0.95, 0.95, 0.95)},
                      analysis_rotation={"degrees": 30.0, "centre": (0.0, 0.0, 0.0), "axis": axis}),
        "../../cavity3d_re1000_n100/materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)
    fitted_variant("cavity3d_n100_rot30_walls", force)
    fluid_fill_variant("cavity3d_n100_rot30_walls_fitted", "flush", force)
    for source in ROUND8_RELAX_SOURCES:
        relax_variant(source, force)


# ------------------------------------------------------------------------------------------------ round 9
# Round 9 of claude/general_geometry_report.md (第九轮, 收尾): the loader's default rule (wall_geometry_v7.DEFAULT_RULES)
# gives wall_layout / fluid_fill / fluid_relax to a case that does not write them. Every case of rounds 1-8 gets the
# values the old defaults gave it written out (lattice, standoff, off; hole_fill and tie_tolerance keep their defaults,
# which the rule does not change), so it loads as before, bit for bit. The other writers keep producing the cases as
# they did (a --force run writes them without the keys, and write_round9, last, adds them back); the variants read
# their source without the round-9 lines (without_round9).
ROUND9_OLD_DEFAULTS = (("wall_layout", "lattice"), ("fluid_fill", "standoff"), ("fluid_relax", "off"))
ROUND9_COMMENT_START = "# ROUND 9 (claude/general_geometry_report.md, 第九轮): written out from the old defaults: "
ROUND9_COMMENT_END = "# (the round-9 default rule leaves this case as it was).\n"
# the cases that rely on the default rule (its four rows and the 3-D curved-only case of row 2): source, name, what
ROUND9_DEFAULT_CASES = (
    ("hydrostatic_2d_hexagon", "hydrostatic_2d_hexagon_default", "rule 1 (2-D, closed and full)"),
    ("cavity3d_n50_rot30_walls", "cavity3d_n50_rot30_walls_default", "rule 2 (3-D, closed and full, half-spaces only)"),
    ("hydrostatic_3d_sphere", "hydrostatic_3d_sphere_default", "rule 2 (3-D, closed and full, curved only)"),
    ("taylor_couette_3d", "taylor_couette_3d_default", "rule 3 (3-D, closed and full, curved and half-spaces)"),
    ("hydrostatic_2d_hexagon", "hydrostatic_2d_hexagon_free_surface", "rule 4 (a free surface)"))
ROUND9_FREE_SURFACE_TOP = 0.202   # the extent's top: the fluid's top row y = 0.2 (dx 0.004, origin 0), half a dx below


def without_round9(text: str) -> str:
    """text without what explicit_defaults added (the comment and the keys it names)."""
    if ROUND9_COMMENT_START not in text:
        return text
    start = text.index(ROUND9_COMMENT_START)
    end = text.index(ROUND9_COMMENT_END, start) + len(ROUND9_COMMENT_END)
    named = text[start + len(ROUND9_COMMENT_START):text.index("\n", start)].rstrip(";").split(", ")
    text = text[:start] + text[end:]
    for entry in named:
        key, value = entry.split(" ")
        line = f"        {key}: {value}\n"
        if text.count(line) != 1:
            raise ValueError(f"round 9 lines: expected one {line.strip()!r}")
        text = text.replace(line, "", 1)
    return text


def explicit_defaults(name: str) -> list:
    """cases/general_geometry/<name>: write the lattice_fill keys of ROUND9_OLD_DEFAULTS it does not write (each after
    the key before it: extent, wall_layout, fluid_fill) and a comment naming them. Returns what it added."""
    path = CASE_ROOT / name / "case.yaml"
    text = path.read_text(encoding="utf-8")
    if "      lattice_fill:\n" not in text or ROUND9_COMMENT_START in text:
        return []
    lines = text.split("\n")
    added = []
    previous = "extent"
    for key, value in ROUND9_OLD_DEFAULTS:
        present = [index for index, line in enumerate(lines) if line.startswith(f"        {key}: ")]
        if not present:
            anchor = [index for index, line in enumerate(lines) if line.startswith(f"        {previous}: ")]
            if len(anchor) != 1:
                raise ValueError(f"{path}: expected one '{previous}:' line in lattice_fill")
            lines.insert(anchor[0] + 1, f"        {key}: {value}")
            added.append(f"{key} {value}")
        previous = key
    if not added:
        return []
    text = "\n".join(lines)
    if text.count("schema_version: 2\n\n") != 1:
        raise ValueError(f"{path}: expected 'schema_version: 2' and a blank line")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND9_COMMENT_START + ", ".join(added)
                        + ";\n" + ROUND9_COMMENT_END, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] {path.relative_to(REPOSITORY_ROOT)}: wrote out {', '.join(added)}")
    return added


def default_variant(source: str, name: str, what: str, force: bool) -> None:
    """cases/general_geometry/<name>: <source> without wall_layout / fluid_fill / fluid_relax (the default rule gives
    them; round 9), a comment line, a case-local material library pointed at the source's; the free-surface variant
    also cuts the extent at y = ROUND9_FREE_SURFACE_TOP."""
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return
    text = without_round9((CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8"))
    if any(f"        {key}:" in text for key, _ in ROUND9_OLD_DEFAULTS) or "wall_lattice" in text:
        raise ValueError(f"{source}: writes wall_layout / fluid_fill / fluid_relax / wall_lattice")
    text = text.replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    comment = (f"# ROUND 9 (claude/general_geometry_report.md, 第九轮): {source} without wall_layout, fluid_fill and\n"
               f"# fluid_relax: the loader's default rule gives them, {what}.\n")
    if name.endswith("_free_surface"):
        extent = "        extent: {lower: [-0.75, -0.75], upper: [0.75, 0.75]}\n"
        if text.count(extent) != 1:
            raise ValueError(f"{source}: expected the extent {extent.strip()!r}")
        text = text.replace(extent, "        extent: {lower: [-0.75, -0.75], upper: [0.75, "
                            f"{_number(ROUND9_FREE_SURFACE_TOP)}]}}\n")
        comment += (f"# The extent ends at y = {ROUND9_FREE_SURFACE_TOP:g}: the hexagon is filled up to y = 0.2 and "
                    "the fluid has a free surface there (no wall\n# particles above it either: the lattice walls end at "
                    "the extent too). Not a hydrostatic check: the default rule's free-surface row.\n"
                    "# geometry.frame (frame.obj, written by general_geometry_cases.py; *.obj is git-ignored): the grid "
                    "covers the whole hexagon;\n# without it the grid is the particles' bounding box, which ends one dx "
                    "above the free surface, and rising fluid leaves it.\n")
        comment += ("# The volume constraint is off (it is for closed regions full of fluid, claude/wall_crossing_report.md). "
                    "Even so the free surface\n# throws particles out before t = 0.1 (with the constraint on the run "
                    "blows up; PST off is worse): free surfaces\n# do not run on the crossing walls' general path "
                    "(claude/general_geometry_report.md R9.5). No coverage state: particles are lost before\n"
                    "# box_run's first checkpoint (step 1000).\n")
        particles = "geometry:\n  particles: []\n"
        constraint = "  volume_constraint:\n    enabled: true\n"
        if text.count(particles) != 1 or text.count(constraint) != 1:
            raise ValueError(f"{source}: expected {particles!r} and {constraint!r}")
        text = text.replace(particles, "geometry:\n  frame: frame.obj\n  particles: []\n")
        text = text.replace(constraint, "  volume_constraint:\n    enabled: false\n")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "frame.obj").write_text("# the hexagon of side 0.5 and its walls (the grid's bounding box)\n"
                                             "v -0.6 -0.55 0.0\nv 0.6 0.55 0.0\n", encoding="utf-8", newline="\n")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n" + comment, 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


def write_round9(force: bool) -> None:
    """Round 9 of claude/general_geometry_report.md (第九轮, 收尾): the old defaults written out in every case with a
    lattice fill (explicit_defaults) and the cases of ROUND9_DEFAULT_CASES (default_variant)."""
    # the cases that rely on the default rule on purpose (round 9's and the later rounds'): never written out
    new = {name for _, name, _ in ROUND9_DEFAULT_CASES} | set(LATER_DEFAULT_CASES)
    for directory in sorted(CASE_ROOT.iterdir()):
        if directory.name not in new and (directory / "case.yaml").exists():
            explicit_defaults(directory.name)
    for source, name, what in ROUND9_DEFAULT_CASES:
        default_variant(source, name, what, force)


# ------------------------------------------------------------------------------------------------ phase 2, round 1
# claude/general_geometry_phase2_report.md 第一轮: lattice_fill.wall_layout layered (experiment/v7/utils/wall_layers_v7.py),
# both layer_corner values, with fluid_fill flush and fluid_relax on: <source>_layered_<corner>.
PHASE2_ROUND1_SOURCES = (
    "cavity_2d_n250_box_lattice",                                                  # 4.1 axis-aligned
    "cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot30_walls_translated_x1of3",    # 4.1, 4.2 uniform lid
    "cavity_2d_n250_rot30_walls_smooth_lid", "cavity_2d_n500_rot30_walls_smooth_lid",  # 4.3, timing
    "hydrostatic_2d_hexagon", "hydrostatic_2d_triangle", "hydrostatic_2d_circle", "hydrostatic_2d_box_cylinder",
    "taylor_couette_2d_r10", "taylor_couette_2d_r20",
    "cavity3d_n50_rot30_walls", "cavity3d_n70_rot30_walls", "cavity3d_n100_rot30_walls",
    "taylor_couette_3d")


def layered_variant(source: str, corner: str, force: bool) -> str:
    """cases/general_geometry/<source>_layered_<corner>: <source> (a lattice-wall case of phase 1) with wall_layout
    layered, layer_corner <corner>, fluid_fill flush, fluid_relax on, a comment line, a case-local material library
    pointed at the source's."""
    name = f"{source}_layered_{corner}"
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return name
    text = without_round9((CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8"))
    if any(f"        {key}:" in text for key, _ in ROUND9_OLD_DEFAULTS) or "wall_lattice" in text:
        raise ValueError(f"{source}: writes wall_layout / fluid_fill / fluid_relax / wall_lattice")
    lines = text.split("\n")
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    if len(extent) != 1:
        raise ValueError(f"{source}: expected one extent line")
    lines[extent[0] + 1:extent[0] + 1] = ["        wall_layout: layered", f"        layer_corner: {corner}",
                                          "        fluid_fill: flush", "        fluid_relax: on"]
    text = "\n".join(lines).replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n# PHASE 2 ROUND 1 (claude/general_geometry_phase2_"
                        f"report.md, 第一轮): {source} with the layered walls ({corner} corners), flush, the\n# fluid "
                        "relaxation (experiment/v7/utils/wall_layers_v7.py).\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    return name


FREE_SURFACE_WALLS = {
    "simple": ("wall_boundary simple", "  wall_boundary: simple\n"),
    "crossing": ("wall_boundary crossing, the box written the old way (numerics.wall_crossing.box)",
                 "  wall_boundary: crossing\n  volume_constraint:\n    enabled: false\n  wall_crossing:\n"
                 "    continuity: extrapolate\n    box: {lower: [-0.502, -0.502], upper: [0.502, 0.502]}\n"),
    "half_spaces": ("wall_boundary crossing, the box as four half-spaces (the general path; these particles are the "
                    "lattice fill's\n# with lattice walls and standoff, cavity_2d_n250_box_lattice)", None),
}


def write_free_surface_cases(force: bool) -> None:
    """Phase 2 round 1, 4.4: cases/general_geometry/free_surface_box_<walls>: the closed 250^2 box filled to y = 0."""
    source = REPOSITORY_ROOT / "cases" / "lid_driven_cavity_2d_n250" / "domain.obj"
    half = [line for line in source.read_text(encoding="utf-8").splitlines()
            if line.startswith("v ") and float(line.split()[2]) < 0.0]
    for walls, (what, numerics_tail) in FREE_SURFACE_WALLS.items():
        name = f"free_surface_box_{walls}"
        directory = CASE_ROOT / name
        obj = directory / "domain_half.obj"
        if (directory / "case.yaml").exists() and obj.exists() and not force:
            continue
        directory.mkdir(parents=True, exist_ok=True)
        obj.write_text(f"# {len(half)} particles: the fluid of cases/lid_driven_cavity_2d_n250 with y < 0\n"
                       + "\n".join(half) + "\n", encoding="utf-8", newline="\n")
        numerics = NUMERICS_2D.replace("  wall_boundary: crossing\n  volume_constraint:\n    enabled: true\n", "")
        if numerics_tail is None:
            numerics += "  wall_boundary: crossing\n  volume_constraint:\n    enabled: false\n"
            geometry = geometry_text(box_primitives(HALF_WIDTH_2D, 2, np.eye(3), lid_body=0, lid_material=None),
                                     [{"name": "fixed"}], 2)
        else:
            numerics += numerics_tail
            geometry = ""
        write(name, case_text(
            "PHASE 2 ROUND 1 (claude/general_geometry_phase2_report.md 第一轮, 4.4): the free-surface classification. "
            "The closed\n250^2 box [-0.502, 0.502]^2 (the cavity's OBJ walls, the lid at rest) filled to y = 0 (the "
            "cavity's fluid rows\nwith y < 0: domain_half.obj, written by general_geometry_cases.py), gravity -y (|g| = "
            f"10), dx 0.004, h = 0.02, c0 = 100,\nthe volume constraint off; walls: {what}.",
            2, 0.02, 0.002, 100.0, (0.0, -10.0, 0.0), geometry, "../../../materials/standard.yaml",
            particles=("  particles:\n    - {file: domain_half.obj, material: stick_water}\n"
                       "    - {file: ../../lid_driven_cavity_2d_n250/wall.obj,     material: stick_wall}\n"
                       "    - {file: ../../lid_driven_cavity_2d_n250/wall_top.obj, material: stick_wall}\n"),
            frame="../../lid_driven_cavity_2d_n250/frame.obj", pool_size="85760", numerics=numerics), True)


def write_phase2_round1(force: bool) -> None:
    for source in PHASE2_ROUND1_SOURCES:
        for corner in ("sharp", "round"):
            layered_variant(source, corner, force)
    write_free_surface_cases(force)


# ------------------------------------------------------------------------------------------------ phase 2, round 2
# claude/general_geometry_phase2_report.md 第二轮: the 2 x 2 control of the uniform-lid translation (walls x the fluid's
# start) and the 500^2 uniform-lid pair with layered round walls.
FILL_KEYS = ("wall_layout", "layer_corner", "layer_count_correction", "layer_seeding", "layer_relaxation", "hole_fill",
             "fluid_fill", "fluid_relax")


def fill_variant(source: str, name: str, keys: dict, what: str, force: bool, origin: tuple | None = None,
                 round_label: str = "PHASE 2 ROUND 2 (claude/general_geometry_phase2_report.md, 第二轮)") -> str:
    """cases/general_geometry/<name>: <source> with its lattice_fill keys of FILL_KEYS replaced by `keys` (written after
    the extent line, in FILL_KEYS order), optionally another lattice origin, a comment line, and a case-local material
    library pointed at the source's."""
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return name
    text = without_round9((CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8"))
    lines = [line for line in text.split("\n")
             if not any(line.startswith(f"        {key}: ") for key in FILL_KEYS)]
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    origins = [index for index, line in enumerate(lines) if line.startswith("        origin: ")]
    if len(extent) != 1 or len(origins) != 1:
        raise ValueError(f"{source}: expected one extent and one origin line in lattice_fill")
    if origin is not None:
        lines[origins[0]] = f"        origin: {_vector(origin, 2)}"
    lines[extent[0] + 1:extent[0] + 1] = [f"        {key}: {keys[key]}" for key in FILL_KEYS if key in keys]
    text = "\n".join(lines).replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    text = text.replace("schema_version: 2\n\n", f"schema_version: 2\n\n# {round_label}: {source} with {what}.\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    return name


def write_phase2_round2(force: bool) -> None:
    fitted_flush_relax = {"wall_layout": "fitted", "fluid_fill": "flush", "fluid_relax": "on"}
    layered_standoff = {"wall_layout": "layered", "layer_corner": "round", "fluid_fill": "standoff", "fluid_relax": "off"}
    layered_round = {"wall_layout": "layered", "layer_corner": "round", "fluid_fill": "flush", "fluid_relax": "on"}
    for source in ("cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot30_walls_translated_x1of3"):
        fill_variant(f"{source}_fitted", f"{source}_fitted_flush_relax", fitted_flush_relax,
                     "the fitted walls (hole fill), flush and the fluid relaxation", force)
        fill_variant(source, f"{source}_layered_round_standoff", layered_standoff,
                     "the layered walls (round corners) and the fluid standoff, no relaxation", force)
    fill_variant("cavity_2d_n500_rot30_walls", "cavity_2d_n500_rot30_walls_layered_round", layered_round,
                 "the layered walls (round corners), flush and the fluid relaxation", force)
    fill_variant("cavity_2d_n500_rot30_walls", "cavity_2d_n500_rot30_walls_translated_x1of3_layered_round",
                 layered_round, "the layered walls (round corners), flush and the fluid relaxation, the cavity "
                 "translated by (dx/3, 0) against the\n# lattice (the lattice origin at (-dx/3, 0), dx = 0.002; as "
                 "round 4's 250^2 translation)", force, origin=(-0.002 / 3.0, 0.0))
    # 2.3: the count correction where it changes a layer (the cylinder's deepest ring, 264 -> 286 points)
    fill_variant("hydrostatic_2d_box_cylinder", "hydrostatic_2d_box_cylinder_layered_round_counted",
                 dict(layered_round, layer_count_correction="on"),
                 "the layered walls (round corners), layer_count_correction on, flush and the fluid relaxation", force)
    # 2.2: the default rule on an acute corner (rule 5: lattice, standoff, no relaxation; the reason printed)
    fill_variant("hydrostatic_2d_triangle", "hydrostatic_2d_triangle_default", {},
                 "no wall_layout / fluid_fill / fluid_relax: the default rule's acute-corner row (rule 5, the 60 degree "
                 "corners)", force)


# ------------------------------------------------------------------------------------------------ phase 2, round 3
# claude/general_geometry_phase2_report.md 第三轮: lattice_fill.layer_seeding poisson. New geometries: the 250^2 cavity
# with its walls turned 45 degrees (uniform and smooth lid) and the 3-D N = 50 cube turned 45 degrees about z (a pair
# of faces with the normal (1, 1, 0) / sqrt 2): the worst orientations of a wall to the lattice.
ROUND3_LABEL = "PHASE 2 ROUND 3 (claude/general_geometry_phase2_report.md, 第三轮)"
# cases after round 9 that rely on the default rule on purpose: write_round9 must not write the old values out in them
# (it did once for the first, on a second run of this script: phase 2 round 3 found it); phase 2 round 4 found the
# same for round 3's new 45-degree geometries (committed without the keys: the default rule's walls), added here
LATER_DEFAULT_CASES = ("hydrostatic_2d_triangle_default", "cavity_2d_n250_rot45_walls",
                       "cavity_2d_n250_rot45_walls_smooth_lid", "cavity3d_n50_rot45_walls",
                       "taylor_couette_3d_default_rule6",      # phase 2 round 4's rule 6
                       "hydrostatic_2d_hexagon_default_rule7",  # phase 2 round 5's rule 7
                       "hydrostatic_3d_hexagonal_prism_default",   # phase 2 round 5, 2.3: rule 6 on a prism
                       # phase 2 round 10: a mesh's region with no key of the walls or the fluid written
                       "hydrostatic_3d_box_block_mesh", "hydrostatic_3d_box_block_mesh_normals",
                       "cavity_3d_box_block_mesh", "cavity3d_re1000_n100_hdx4_mesh",
                       # phase 2 round 11: the block's two controls
                       "hydrostatic_3d_box_block_mesh_lattice_walls", "hydrostatic_3d_box_block_mesh_h5",
                       "cavity3d_re1000_n100_hdx4_mesh_frame")
PHASE2_ROUND3_GENERATION = (   # 4.1: every geometry of round 2's re-judging and the two 45-degree ones
    "cavity_2d_n250_box_lattice", "cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot45_walls", "hydrostatic_2d_hexagon",
    "hydrostatic_2d_triangle", "hydrostatic_2d_circle", "taylor_couette_2d_r10", "taylor_couette_2d_r20",
    "hydrostatic_2d_box_cylinder", "cavity3d_n50_rot30_walls", "cavity3d_n50_rot45_walls", "taylor_couette_3d")
PHASE2_ROUND3_RUNS = (         # 4.2, besides those above: the smooth lids, the translated uniform lid, the N = 100 timing
    "cavity_2d_n250_rot30_walls_smooth_lid", "cavity_2d_n250_rot45_walls_smooth_lid",
    "cavity_2d_n250_rot30_walls_translated_x1of3", "cavity3d_n100_rot30_walls")
POISSON_KEYS = {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "poisson", "fluid_fill": "flush",
                "fluid_relax": "on"}


def write_phase2_round3(force: bool) -> None:
    library_2d = "../../../materials/standard.yaml"
    extent_2d = {"lower": (-0.75, -0.75), "upper": (0.75, 0.75)}
    turn = rotation(45.0)
    for smooth in (False, True):
        lid = {"name": "lid", "velocity": turn @ np.array([1.0, 0.0, 0.0])}
        if smooth:
            lid["velocity_profile"] = {"kind": "quartic", "start": turn @ np.array([-HALF_WIDTH_2D, HALF_WIDTH_2D, 0.0]),
                                       "length": 2.0 * HALF_WIDTH_2D}
        write("cavity_2d_n250_rot45_walls" + ("_smooth_lid" if smooth else ""), case_text(
            f"{ROUND3_LABEL}: the 250^2 cavity (Re 1000, the main series' numerics) with only\n"
            "the walls and the lid velocity turned 45 degrees about its centre; the lattice stays axis-aligned and is cut "
            "by the walls\n(as cavity_2d_n250_rot30_walls" + ("_smooth_lid, the same smooth lid" if smooth else "")
            + "). analysis_rotation: the tools turn positions and velocities back by -45 degrees.",
            2, 0.02, 0.002, 100.0, (0, 0, 0),
            geometry_text(box_primitives(HALF_WIDTH_2D, 2, turn), [{"name": "fixed"}, lid], 2,
                          lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                                   "rotation_degrees": 0.0, **extent_2d},
                          analysis_rotation={"degrees": 45.0, "centre": (0.0, 0.0)}),
            library_2d), force)
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    axis = np.array([0.0, 0.0, 1.0])
    turn_3d = rotation(45.0, axis)
    write("cavity3d_n50_rot45_walls", case_text(
        f"{ROUND3_LABEL}: the 3-D N = 50 cavity (Re 1000, h / dx = 4)\nturned 45 degrees about z with the lattice NOT "
        "turned: two pairs of faces have the normals (1, 1, 0) / sqrt 2 and (1, -1, 0) / sqrt 2\n(as "
        "cavity3d_n50_rot30_walls, which is turned 30 degrees about (1, 1, 1) / sqrt 3).",
        3, 0.08, 0.01, 100.0, (0, 0, 0),
        geometry_text(box_primitives(HALF_WIDTH_3D, 3, turn_3d),
                      [{"name": "fixed"}, {"name": "lid", "velocity": turn_3d @ np.array([1.0, 0.0, 0.0])}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.95, -0.95, -0.95), "upper": (0.95, 0.95, 0.95)},
                      analysis_rotation={"degrees": 45.0, "centre": (0.0, 0.0, 0.0), "axis": axis}),
        "../../cavity3d_re1000_n50/materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d), force)
    for source in PHASE2_ROUND3_GENERATION + PHASE2_ROUND3_RUNS:
        fill_variant(source, f"{source}_layered_poisson", POISSON_KEYS,
                     "the layered walls (round corners) seeded by layer_seeding poisson, flush and the fluid relaxation",
                     force, round_label=ROUND3_LABEL)
    # 4.1's comparison: the 45-degree cavity with the old seeding (Taylor-Couette R1/h = 10 has round 1's twin)
    fill_variant("cavity_2d_n250_rot45_walls", "cavity_2d_n250_rot45_walls_layered_round",
                 {"wall_layout": "layered", "layer_corner": "round", "fluid_fill": "flush", "fluid_relax": "on"},
                 "the layered walls (round corners) seeded from the lattice (as round 1), flush and the fluid relaxation",
                 force, round_label=ROUND3_LABEL)


# ------------------------------------------------------------------------------------------------ phase 2, round 4
# claude/general_geometry_phase2_report.md 第四轮: 2-D lattice_fill.layer_seeding structured (equal spacing piece by
# piece, no seeding, no relaxation); 3-D poisson with lattice_fill.layer_relaxation per_layer. No new geometry.
ROUND4_LABEL = "PHASE 2 ROUND 4 (claude/general_geometry_phase2_report.md, 第四轮)"
PHASE2_ROUND4_2D = (           # 4.1 and 4.2, 2-D
    "cavity_2d_n250_rot30_walls", "cavity_2d_n250_rot30_walls_translated_x1of3", "cavity_2d_n250_rot30_walls_smooth_lid",
    "cavity_2d_n250_rot45_walls", "cavity_2d_n250_rot45_walls_smooth_lid", "hydrostatic_2d_hexagon",
    "hydrostatic_2d_circle", "taylor_couette_2d_r10", "hydrostatic_2d_box_cylinder")
PHASE2_ROUND4_3D = ("cavity3d_n50_rot30_walls", "cavity3d_n50_rot45_walls", "taylor_couette_3d")   # 4.1 and 4.2, 3-D
STRUCTURED_KEYS = {"wall_layout": "layered", "layer_corner": "round", "layer_seeding": "structured",
                   "fluid_fill": "flush", "fluid_relax": "on"}
PER_LAYER_KEYS = dict(POISSON_KEYS, layer_relaxation="per_layer")


# Section 5 (defaults): 3-D passed 4.2, so in 3-D an unwritten layer_seeding is poisson and an unwritten
# layer_relaxation per_layer (with poisson), and the default rule's new rule 6 gives the 3-D class "other" the layered
# walls (wall_geometry_v7). The cases of rounds 1-3 that these change get the old values written out (as round 9 did,
# write_phase2_round4_old_values, last): the 3-D layered cases without layer_seeding (lattice) or, with poisson,
# without layer_relaxation (joint), and taylor_couette_3d_default (rule 3's lattice, standoff, off). A new case relies
# on rule 6 on purpose.
ROUND4_COMMENT_START = "# PHASE 2 ROUND 4 (claude/general_geometry_phase2_report.md, 第四轮): written out from the old defaults: "
ROUND4_COMMENT_END = "# (the round-4 defaults leave this case as it was).\n"
ROUND4_RULE6_CASE = ("taylor_couette_3d", "taylor_couette_3d_default_rule6",
                     "rule 6 since phase 2 round 4 (3-D, closed and full, of the class other: the cylinders meet the end "
                     "plates)")
ROUND4_OLD_RULE_CASES = ("taylor_couette_3d_default",)     # rule 3 before round 4, rule 6 now


def round4_old_values(name: str) -> list:
    """cases/general_geometry/<name>: the round-4 defaults' old values written out where they would change it."""
    path = CASE_ROOT / name / "case.yaml"
    text = path.read_text(encoding="utf-8")
    if "      lattice_fill:\n" not in text or ROUND4_COMMENT_START in text or "  dimension: 3\n" not in text:
        return []
    lines = text.split("\n")

    def index_of(key: str):
        found = [index for index, line in enumerate(lines) if line.startswith(f"        {key}: ")]
        return found[0] if len(found) == 1 else None

    added = []
    if name in ROUND4_OLD_RULE_CASES:
        anchor = index_of("extent")
        for offset, (key, value) in enumerate((("wall_layout", "lattice"), ("fluid_fill", "standoff"),
                                               ("fluid_relax", "off"))):
            if index_of(key) is not None:
                raise ValueError(f"{path}: writes {key}")
            lines.insert(anchor + 1 + offset, f"        {key}: {value}")
            added.append(f"{key} {value}")
    elif index_of("wall_layout") is not None and lines[index_of("wall_layout")].endswith(": layered"):
        if index_of("layer_seeding") is None:
            anchor = index_of("layer_corner") if index_of("layer_corner") is not None else index_of("wall_layout")
            lines.insert(anchor + 1, "        layer_seeding: lattice")
            added.append("layer_seeding lattice")
        elif lines[index_of("layer_seeding")].endswith(": poisson") and index_of("layer_relaxation") is None:
            lines.insert(index_of("layer_seeding") + 1, "        layer_relaxation: joint")
            added.append("layer_relaxation joint")
    if not added:
        return []
    text = "\n".join(lines)
    if text.count("schema_version: 2\n\n") != 1:
        raise ValueError(f"{path}: expected 'schema_version: 2' and a blank line")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND4_COMMENT_START + ", ".join(added)
                        + ";\n" + ROUND4_COMMENT_END, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] {path.relative_to(REPOSITORY_ROOT)}: wrote out {', '.join(added)}")
    return added


def write_phase2_round4_old_values(force: bool) -> None:
    source, name, what = ROUND4_RULE6_CASE
    default_variant(source, name, what, force)
    for directory in sorted(CASE_ROOT.iterdir()):
        if directory.name != name and (directory / "case.yaml").exists():
            round4_old_values(directory.name)


# ------------------------------------------------------------------------------------------------ phase 2, round 5
# claude/general_geometry_phase2_report.md 第五轮 (the first half's close) and claude/thesis_check_report.md:
#   2.1  2-D defaults: layered seeding structured, rule 7 (2-D class other -> layered round structured flush relax); the
#        cases these change get the old values written out (write_phase2_round5_old_values, last), a new case relies
#        on rule 7;
#   2.3  a regular hexagonal prism (3-D rule 6 on non-right edges): its lattice control and its default case;
#   thesis check 3.3: phase 1's default walls on the tilted square and the axis-aligned box;
#   thesis check 3.6: Taylor-Couette R1/h = 10, 20, 40 with phase 1's default walls at CFL 0.075;
#   thesis check 3.9: the 250^2 cavity (the old-style box) with pst_main 0.05, 0.02, 0.01.
ROUND5_LABEL = "PHASE 2 ROUND 5 (claude/general_geometry_phase2_report.md, 第五轮)"
ROUND5_COMMENT_START = ("# PHASE 2 ROUND 5 (claude/general_geometry_phase2_report.md, 第五轮): written out from the old "
                        "defaults: ")
ROUND5_COMMENT_END = "# (the round-5 defaults leave this case as it was).\n"
ROUND5_RULE7_CASE = ("hydrostatic_2d_hexagon", "hydrostatic_2d_hexagon_default_rule7",
                     "rule 7 since phase 2 round 5 (2-D, closed and full, of the class other: the 120-degree corners)")
FITTED_DEFAULT_KEYS = {"wall_layout": "fitted", "fluid_fill": "flush", "fluid_relax": "on"}
PRISM_SIDE = 0.5                 # the hexagon's side (= its circumradius); the prism's height is the side
PST_VALUES = ("0.05", "0.02", "0.01")


def text_variant(source: pathlib.Path, target: pathlib.Path, replacements: list, comment: str, force: bool) -> None:
    """target/case.yaml: source/case.yaml with each (old, new) replaced once and a comment line."""
    if (target / "case.yaml").exists() and not force:
        return
    text = (source / "case.yaml").read_text(encoding="utf-8")
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"{source}: expected one {old!r}")
        text = text.replace(old, new)
    text = text.replace("schema_version: 2\n\n", f"schema_version: 2\n\n# {comment}\n", 1)
    target.mkdir(parents=True, exist_ok=True)
    (target / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(target / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


def hexagonal_prism_text(with_lattice_walls: bool) -> str:
    """A regular hexagonal prism (side PRISM_SIDE in x-y, vertices at (+-side, 0) and (+-side/2, +-side sqrt3/2) as the
    2-D hexagon, height PRISM_SIDE along z, two end plates) full of fluid at rest, gravity -y: the bottom face y =
    -side sqrt3/2 meets its neighbours at 120 degrees along z."""
    apothem = PRISM_SIDE * math.sqrt(3.0) / 2.0
    primitives = []
    for index in range(6):
        angle = math.radians(30.0 + 60.0 * index)
        outward = np.array([math.cos(angle), math.sin(angle), 0.0])
        primitives.append({"type": "half_space", "name": f"side{index}", "point": apothem * outward,
                           "normal": -outward})
    primitives.append({"type": "half_space", "name": "bottom_plate", "point": (0.0, 0.0, -PRISM_SIDE / 2.0),
                       "normal": (0.0, 0.0, 1.0)})
    primitives.append({"type": "half_space", "name": "top_plate", "point": (0.0, 0.0, PRISM_SIDE / 2.0),
                       "normal": (0.0, 0.0, -1.0)})
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 1000\n  defrag_order: prefix\n")
    text = case_text(
        f"{ROUND5_LABEL}, 2.3: a regular hexagonal prism (side {PRISM_SIDE:g}, the 2-D hexagon's cross-section in "
        f"x-y, height {PRISM_SIDE:g} along z,\ntwo end plates) full of fluid at rest, gravity -y (|g| = 10): the bottom "
        "face meets its neighbours at 120 degrees along z. dx 0.02, h = 0.08 = 4 dx,\nc0 = 100, volume constraint on "
        "(as hydrostatic_3d_sphere). "
        + ("Lattice walls, standoff, no relaxation (the control)." if with_lattice_walls else
           "No wall_layout / fluid_fill / fluid_relax: the default rule's\nrule 6 (3-D, closed and full, of the class "
           "other) gives the layered walls."),
        3, 0.08, 0.01, 100.0, (0.0, -10.0, 0.0),
        geometry_text(primitives, [{"name": "fixed"}], 3,
                      lattice={"fluid_material": "stick_water", "wall_material": "stick_wall",
                               "lower": (-0.65, -0.6, -0.4), "upper": (0.65, 0.6, 0.4),
                               **({"wall_layout": "lattice"} if with_lattice_walls else {})}),
        "../../../materials/standard.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d)
    if with_lattice_walls:
        text = text.replace("        wall_layout: lattice\n",
                            "        wall_layout: lattice\n        fluid_fill: standoff\n        fluid_relax: off\n", 1)
    return text


def write_phase2_round5(force: bool) -> None:
    # 2.1: the case relying on rule 7
    source, name, what = ROUND5_RULE7_CASE
    default_variant(source, name, what, force)
    # 2.3
    write("hydrostatic_3d_hexagonal_prism", hexagonal_prism_text(True), force)
    write("hydrostatic_3d_hexagonal_prism_default", hexagonal_prism_text(False), force)
    # 2.3, added after the lattice control blew up (t = 0.72): rule 2's walls, where the non-right polyhedra went
    # before rule 6
    fill_variant("hydrostatic_3d_hexagonal_prism", "hydrostatic_3d_hexagonal_prism_fitted_flush_relax",
                 FITTED_DEFAULT_KEYS, "rule 2's walls (fitted, the hole fill, flush, the fluid relaxation): the walls the "
                 "non-right polyhedra had before rule 6", force, round_label=ROUND5_LABEL)
    # thesis check 3.3
    for source in ("hydrostatic_2d_square30", "hydrostatic_2d_box_half_spaces"):
        fill_variant(source, f"{source}_fitted_flush_relax", FITTED_DEFAULT_KEYS,
                     "phase 1's default walls (fitted, the hole fill, flush, the fluid relaxation)", force,
                     round_label=ROUND5_LABEL)
    # thesis check 3.6: CFL 0.075 at every resolution (R1/h = 40's own case is at 0.075 already)
    for ratio in (10, 20):
        text_variant(CASE_ROOT / f"taylor_couette_2d_r{ratio}_fitted_flush_relax",
                     CASE_ROOT / f"taylor_couette_2d_r{ratio}_fitted_flush_relax_cfl0p075", [("  cfl: 0.15\n", "  cfl: 0.075\n")],
                     f"{ROUND5_LABEL}, thesis check 3.6: taylor_couette_2d_r{ratio}_fitted_flush_relax at CFL 0.075.",
                     force)
    fill_variant("taylor_couette_2d_r40", "taylor_couette_2d_r40_fitted_flush_relax_cfl0p075", FITTED_DEFAULT_KEYS,
                 "phase 1's default walls (fitted, the hole fill, flush, the fluid relaxation); CFL 0.075 as its source "
                 "(thesis check 3.6)", force, round_label=ROUND5_LABEL)
    # thesis check 3.4: phase 2 round 1's half-full box (simple walls) with the numerics of the V0 dam break
    # (cases/dam_break_2d, removed in a8eb3d3: xi 0.1, eps^2 0.01 h^2, pst_anti 0.005; c0 300 there), with and without
    # its speed of sound
    box = CASE_ROOT / "free_surface_box_simple"
    numerics = [("    xi: 0.001\n", "    xi: 0.1\n"), ("  epsilon_squared_factor: 0.0025\n", "  epsilon_squared_factor: 0.01\n"),
                ("  pst_anti: 0.0005\n", "  pst_anti: 0.005\n"),
                ("    - {file: domain_half.obj, material: stick_water}\n",
                 "    - {file: ../free_surface_box_simple/domain_half.obj, material: stick_water}\n")]
    text_variant(box, CASE_ROOT / "free_surface_box_simple_dambreak_numerics", numerics,
                 f"{ROUND5_LABEL}, thesis check 3.4: free_surface_box_simple with the V0 dam break's numerics (cases/"
                 "dam_break_2d of 54d41f7: KCG xi 0.1, eps^2 0.01 h^2, pst_anti 0.005); c0 stays 100.", force)
    text_variant(box, CASE_ROOT / "free_surface_box_simple_dambreak_settings",
                 numerics + [("  speed_of_sound: 100\n", "  speed_of_sound: 300\n")],
                 f"{ROUND5_LABEL}, thesis check 3.4: free_surface_box_simple with the V0 dam break's numerics and its "
                 "c0 = 300 (cases/dam_break_2d of 54d41f7).", force)
    # thesis check 3.9: the PST strength on the old-style box
    cavity = REPOSITORY_ROOT / "cases" / "lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing"
    for value in PST_VALUES:
        text_variant(cavity, cavity.parent / f"{cavity.name}_pst{value.replace('.', 'p')}",
                     [("  pst_main: 0.1\n", f"  pst_main: {value}\n")],
                     f"{ROUND5_LABEL}, thesis check 3.9: {cavity.name} with pst_main {value} (0.1 there).", force)


def round5_old_values(name: str) -> list:
    """cases/general_geometry/<name>: the round-5 defaults' old values written out where they would change it: a 2-D
    layered case without layer_seeding whose default is now structured (-> lattice), a 2-D case without wall_layout that
    rule 7 now takes (-> rule 1's fitted, flush, relax on)."""
    import yaml
    from experiment.v7.utils.wall_geometry_v7 import parse_wall_geometry, resolve_lattice_fill_defaults
    path = CASE_ROOT / name / "case.yaml"
    text = path.read_text(encoding="utf-8")
    if "      lattice_fill:\n" not in text or ROUND5_COMMENT_START in text or "  dimension: 2\n" not in text:
        return []
    mapping = yaml.safe_load(text)
    geometry_mapping = mapping["numerics"]["wall_crossing"]["geometry"]
    fill = geometry_mapping["lattice_fill"]
    lines = text.split("\n")

    def index_of(key: str):
        found = [index for index, line in enumerate(lines) if line.startswith(f"        {key}: ")]
        return found[0] if len(found) == 1 else None

    added = []
    if fill.get("wall_layout") == "layered":
        if "layer_seeding" not in fill:
            geometry = parse_wall_geometry(geometry_mapping, 2)
            if geometry.lattice_fill.layer_seeding == "structured":
                anchor = index_of("layer_corner") if index_of("layer_corner") is not None else index_of("wall_layout")
                lines.insert(anchor + 1, "        layer_seeding: lattice")
                added.append("layer_seeding lattice")
    elif "wall_layout" not in fill:
        physics = mapping["physics"]
        geometry = parse_wall_geometry(geometry_mapping, 2)
        _, decided = resolve_lattice_fill_defaults(geometry, 2.0 * float(physics["particle_radius"]),
                                                   float(physics["h"]))
        if decided.rule == 7:
            anchor = index_of("extent")
            for offset, (key, value) in enumerate((("wall_layout", "fitted"), ("fluid_fill", "flush"),
                                                   ("fluid_relax", "on"))):
                if index_of(key) is not None:
                    raise ValueError(f"{path}: writes {key}")
                lines.insert(anchor + 1 + offset, f"        {key}: {value}")
                added.append(f"{key} {value}")
    if not added:
        return []
    text = "\n".join(lines)
    if text.count("schema_version: 2\n\n") != 1:
        raise ValueError(f"{path}: expected 'schema_version: 2' and a blank line")
    text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND5_COMMENT_START + ", ".join(added)
                        + ";\n" + ROUND5_COMMENT_END, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] {path.relative_to(REPOSITORY_ROOT)}: wrote out {', '.join(added)}")
    return added


def write_phase2_round5_old_values(force: bool) -> None:
    exempt = set(LATER_DEFAULT_CASES)
    for directory in sorted(CASE_ROOT.iterdir()):
        if directory.name not in exempt and (directory / "case.yaml").exists():
            round5_old_values(directory.name)


def write_phase2_round4(force: bool) -> None:
    for source in PHASE2_ROUND4_2D:
        fill_variant(source, f"{source}_layered_structured", STRUCTURED_KEYS,
                     "the layered walls (round corners) laid out by layer_seeding structured (equal spacing piece by "
                     "piece, no\n# seeding, no relaxation), flush and the fluid relaxation", force, round_label=ROUND4_LABEL)
    for source in PHASE2_ROUND4_3D:
        fill_variant(source, f"{source}_layered_poisson_per_layer", PER_LAYER_KEYS,
                     "the layered walls (round corners) seeded by layer_seeding poisson and relaxed layer by layer\n# "
                     "(layer_relaxation per_layer), flush and the fluid relaxation", force, round_label=ROUND4_LABEL)


# ------------------------------------------------------------------------------------------------ phase 2, round 6
# claude/general_geometry_phase2_report.md 第六轮 (triangle meshes, round 1) and claude/thesis_check_report.md 3.10:
#   2.2  Taylor-Couette R1/h = 10 and 20 with phase 1's default walls at CFL 0.0375 (the same defrag interval in time
#        as the CFL 0.075 cases: twice their cadence in steps, so the same end time and averaging window).
#   3    triangle meshes (numerics.wall_crossing.geometry.mesh, utils/wall_mesh_v7.py). The mesh files (OBJ) are written
#        into the case directories by experiment/wall_crossing/mesh_shapes.py.
#        A layer (mesh.use texture: the analytic case's particles, the pair geometry from the mesh's texture):
#          <analytic case>_sdf_level2 / _sdf_level3 (refine none / flagged), _sdf_all (every pair refined, the cost
#          table), _sdf_level3_texel_half (texture_spacing 0.5);
#        B layer (mesh.use region: everything from the mesh): <name>_mesh.
# Every case of this round writes its lattice_fill keys out (no default rule), so the old-value writers of the earlier
# rounds leave them alone.
ROUND6_LABEL = "PHASE 2 ROUND 6 (claude/general_geometry_phase2_report.md, 第六轮)"


def write_phase2_round6(force: bool) -> None:
    # thesis check 3.10 (2.2): CFL 0.0375
    for ratio, cadence in ((10, 500), (20, 1000)):
        text_variant(CASE_ROOT / f"taylor_couette_2d_r{ratio}_fitted_flush_relax_cfl0p075",
                     CASE_ROOT / f"taylor_couette_2d_r{ratio}_fitted_flush_relax_cfl0p0375",
                     [("  cfl: 0.075\n", "  cfl: 0.0375\n"),
                      (f"  defrag_cadence: {cadence}\n", f"  defrag_cadence: {2 * cadence}\n")],
                     f"{ROUND6_LABEL}, thesis check 3.10: taylor_couette_2d_r{ratio}_fitted_flush_relax at CFL 0.0375 "
                     "(the defrag cadence doubled: the same interval in time).", force)
    write_phase2_round6_meshes(force)
    write_phase2_round6_wall_volume(force)


def write_phase2_round6_wall_volume(force: bool) -> None:
    """Phase 2 round 6, the wall-volume experiment (the user's addition 3; both switches off by default):
    A = lattice_fill.wall_volume local (structured walls: the spacing along the layer x dx),
    B = numerics.wall_crossing.wall_shift_volume wall (the particle shifting's wall segment takes the record's volume,
        in force and in the fluid relaxation).
    The hexagon at rest (rule 7's walls: layered + round + structured) with A, B, and both; Taylor-Couette R1/h = 10 at
    CFL 0.15 on the structured walls with both."""
    switch_a = ("        layer_seeding: structured\n", "        layer_seeding: structured\n        wall_volume: local\n")
    switch_b = ("  wall_crossing:\n    geometry:\n", "  wall_crossing:\n    wall_shift_volume: wall\n    geometry:\n")
    for source in ("hydrostatic_2d_hexagon_layered_structured", "taylor_couette_2d_r10_layered_structured"):
        for suffix, replacements, what in (("a", [switch_a], "A (lattice_fill.wall_volume local)"),
                                           ("b", [switch_b], "B (wall_shift_volume wall)"),
                                           ("ab", [switch_a, switch_b], "A and B")):
            if source.startswith("taylor") and suffix != "ab":
                continue
            text_variant(CASE_ROOT / source, CASE_ROOT / f"{source}_wall_volume_{suffix}", replacements,
                         f"{ROUND6_LABEL}, the wall-volume experiment: {source} with switch {what}.", force)


ROUND6_CAVITY_2D = "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"
ROUND6_CUBE_N50 = "cavity3d_n50_rot30_walls_layered_poisson_per_layer"
ROUND6_CUBE_N100 = "cavity3d_n100_rot30_walls_layered_poisson"
ROUND6_COUETTE_3D = "taylor_couette_3d_layered_poisson_per_layer"
ROUND6_SPHERE = "hydrostatic_3d_sphere_layered_poisson_per_layer"
ROUND6_COUETTE_RATIOS = (5, 10, 20)
TORUS_MAJOR, TORUS_MINOR = 1.6, 0.4          # hydrostatic_3d_torus_mesh: R = 4 r, r = 5 h (h = 0.08, dx = 0.02)


def couette_2d_case(ratio: int) -> str:
    return f"taylor_couette_2d_r{ratio}_layered_structured_cfl0p075"


def _mesh_block(files: list, use: str, refine: str | None = None, texture_spacing: float | None = None,
                crossing: str | None = "samples") -> str:
    """crossing (phase 2 round 7): round 6's cases carry `crossing: samples` (the value they ran with, written out
    when round 7 made normals the default); None leaves the key out (the default)."""
    lines = ["      mesh:", "        files:"] + [f"          - {entry}" for entry in files]
    if crossing is not None:
        lines.append(f"        crossing: {crossing}")
    if use != "region":
        lines.append(f"        use: {use}")
    if refine is not None:
        lines.append(f"        refine: {refine}")
    if texture_spacing is not None:
        lines.append(f"        texture_spacing: {texture_spacing:g}")
    return "\n".join(lines) + "\n"


def mesh_case(source: str, name: str, files: list, writers: dict, comment: str, force: bool, use: str,
              refine: str | None = None, texture_spacing: float | None = None, replacements: tuple = (),
              crossing: str | None = "samples", label: str | None = None) -> None:
    """cases/general_geometry/<name>: <source> with a geometry.mesh block. use texture: the block goes before the
    primitives (which stay); use region: it replaces them. writers: file name -> a function returning (vertices,
    elements, groups) for mesh_shapes.write_obj. The material library is pointed at the source's."""
    from experiment.wall_crossing import mesh_shapes
    directory = CASE_ROOT / name
    dimension = 2 if "  dimension: 2\n" in (CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8") else 3
    if not (directory / "case.yaml").exists() or force:
        text = without_round9((CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8"))
        start = text.index("      primitives:\n")
        end = text.index("      bodies:\n")
        block = _mesh_block(files, use, refine, texture_spacing, crossing)
        text = text[:start] + block + (text[start:end] if use == "texture" else "") + text[end:]
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"{source}: expected one {old!r}")
            text = text.replace(old, new)
        text = text.replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
        text = text.replace("schema_version: 2\n\n", f"schema_version: 2\n\n# {label or ROUND6_LABEL}: {comment}\n", 1)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    for file_name, make in writers.items():
        if not (directory / file_name).exists() or force:
            vertices, elements, groups = make()
            mesh_shapes.write_obj(directory / file_name, vertices, elements, groups, dimension)
            print(f"[general_geometry_cases] wrote {(directory / file_name).relative_to(REPOSITORY_ROOT)} "
                  f"({len(elements):,} elements)")


def _cube_rotation() -> np.ndarray:
    from experiment.v7.utils.wall_geometry_v7 import rotation_matrix
    return rotation_matrix(30.0, (1.0 / math.sqrt(3.0),) * 3)


def _cube_half_width(source: str) -> float:
    """Half the side of a turned cube case: the distance of its first plane from the centre."""
    import yaml
    mapping = yaml.safe_load((CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8"))
    point = mapping["numerics"]["wall_crossing"]["geometry"]["primitives"][0]["point"]
    return float(np.linalg.norm(point))


def torus_text() -> str:
    """hydrostatic_3d_torus_mesh: a torus (axis z, major radius 1.6, minor radius 0.4 = 5 h) full of fluid at rest,
    gravity -y; the sphere case's numerics; the walls and the fluid from the mesh alone."""
    text = without_round9((CASE_ROOT / "hydrostatic_3d_sphere" / "case.yaml").read_text(encoding="utf-8"))
    start = text.index("      primitives:\n")
    end = text.index("      bodies:\n")
    text = text[:start] + _mesh_block(["{file: torus.obj}"], "region") + text[end:]      # crossing: samples (round 6)
    lines = [line for line in text.split("\n") if not any(line.startswith(f"        {key}: ") for key in FILL_KEYS)]
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    if len(extent) != 1:
        raise ValueError("hydrostatic_3d_sphere: expected one extent line")
    reach = TORUS_MAJOR + TORUS_MINOR + 0.16
    lines[extent[0]] = (f"        extent: {{lower: [{-reach:g}, {-reach:g}, {-(TORUS_MINOR + 0.16):g}], "
                        f"upper: [{reach:g}, {reach:g}, {TORUS_MINOR + 0.16:g}]}}")
    lines[extent[0] + 1:extent[0] + 1] = [f"        {key}: {PER_LAYER_KEYS[key]}" for key in FILL_KEYS
                                         if key in PER_LAYER_KEYS]
    text = "\n".join(lines)
    comment_start = text.index("# ")
    comment_end = text.index("\n\n", comment_start)
    return (text[:comment_start]
            + f"# {ROUND6_LABEL}, B2: a torus (axis z, major radius {TORUS_MAJOR:g}, minor radius {TORUS_MINOR:g} = 5 h)\n"
              "# full of fluid at rest, gravity -y (|g| = 10), dx 0.02, h = 0.08 = 4 dx, c0 = 100, volume constraint on\n"
              "# (hydrostatic_3d_sphere's numerics). The region is a triangle mesh (torus.obj, edges of about dx): the\n"
              "# layered walls (poisson, per layer), the flush fluid and the signed-distance texture come from it."
            + text[comment_end:])


def write_phase2_round6_meshes(force: bool) -> None:
    from experiment.wall_crossing import mesh_shapes
    structured_cfl = ("PHASE 2 ROUND 6 (claude/general_geometry_phase2_report.md, 第六轮)")
    # --- the analytic references the round adds
    for ratio in (5, 20):
        fill_variant(f"taylor_couette_2d_r{ratio}", f"taylor_couette_2d_r{ratio}_layered_structured", STRUCTURED_KEYS,
                     "the layered walls (round corners) laid out by layer_seeding structured, flush and the fluid "
                     "relaxation (the A layer's analytic reference)", force, round_label=structured_cfl)
    for ratio in ROUND6_COUETTE_RATIOS:
        text_variant(CASE_ROOT / f"taylor_couette_2d_r{ratio}_layered_structured", CASE_ROOT / couette_2d_case(ratio),
                     [("  cfl: 0.15\n", "  cfl: 0.075\n")],
                     f"{ROUND6_LABEL}, A2: taylor_couette_2d_r{ratio}_layered_structured at CFL 0.075 (the analytic "
                     "pair geometry).", force)
    fill_variant("hydrostatic_3d_sphere", ROUND6_SPHERE, PER_LAYER_KEYS,
                 "the layered walls (round corners, poisson, per layer), flush and the fluid relaxation (G2's pairs)",
                 force, round_label=structured_cfl)

    # --- the mesh files' makers
    def cavity_polyline():
        return mesh_shapes.rotated_square_2d(1.004, 30.0)

    def annulus(ratio: int):
        return lambda: mesh_shapes.annulus_2d(0.5, 1.0, 0.5 / ratio / 5.0)

    def cube(source: str):
        half = _cube_half_width(source)
        return lambda: mesh_shapes.box_3d((-half,) * 3, (half,) * 3, rotation=_cube_rotation(), groups={"y+": "lid"})

    def annular_cylinder():
        return mesh_shapes.annular_cylinder_3d(0.5, 1.0, -0.15, 0.15, 0.02)

    lid = "{file: walls.obj, groups: {lid: 1}}"
    inner = "{file: walls.obj, groups: {inner: 1}}"
    levels = (("sdf_level2", "none", "level 2 for every pair (refine none)"),
              ("sdf_level3", "flagged", "level 3 on the flagged walls' pairs (refine flagged, the default)"))
    every = ("sdf_all", "all", "level 3 for every pair (refine all, DIAGNOSTIC: the cost's upper bound)")

    # --- A layer: the analytic case's particles, the pair geometry from the mesh's texture
    for suffix, refine, what in levels:
        mesh_case(ROUND6_CAVITY_2D, f"{ROUND6_CAVITY_2D}_{suffix}", [lid], {"walls.obj": cavity_polyline},
                  f"A1: {ROUND6_CAVITY_2D} with the pair geometry from the texture of the same square as a polyline "
                  f"(mesh.use texture), {what}.", force, "texture", refine)
        for ratio in ROUND6_COUETTE_RATIOS:
            mesh_case(couette_2d_case(ratio), f"{couette_2d_case(ratio)}_{suffix}", [inner], {"walls.obj": annulus(ratio)},
                      f"A2: {couette_2d_case(ratio)} with the pair geometry from the texture of the two circles as "
                      f"polylines of segments about dx long (mesh.use texture), {what}.", force, "texture", refine)
        mesh_case(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_{suffix}", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
                  f"A3: {ROUND6_CUBE_N50} with the pair geometry from the texture of the same cube as 12 triangles "
                  f"(mesh.use texture), {what}.", force, "texture", refine)
        mesh_case(ROUND6_SPHERE, f"{ROUND6_SPHERE}_{suffix}", ["{file: walls.obj}"],
                  {"walls.obj": lambda: mesh_shapes.sphere_3d(0.5, 0.02)},
                  f"G2: {ROUND6_SPHERE} with the pair geometry from the texture of the sphere as a mesh (edges <= dx; "
                  f"mesh.use texture), {what}.", force, "texture", refine)
    mesh_case(ROUND6_CAVITY_2D, f"{ROUND6_CAVITY_2D}_sdf_level3_texel_half", [lid], {"walls.obj": cavity_polyline},
              f"A1: {ROUND6_CAVITY_2D}_sdf_level3 with a texel of dx / 2 (texture_spacing 0.5).", force, "texture",
              "flagged", texture_spacing=0.5)
    # --- A layer, outside the task's three (added runs): level 3 for every pair. With R_flag = 5 h no wall of the
    # R1/h = 10 and 20 annuli is flagged (level 3 = level 2 there), and a wall farther than h from an edge is not
    # flagged although its fluid partner may sit next to the edge: these copies show what the extra sample would do
    suffix, refine, what = every
    mesh_case(ROUND6_CAVITY_2D, f"{ROUND6_CAVITY_2D}_{suffix}", [lid], {"walls.obj": cavity_polyline},
              f"A1 (added): {ROUND6_CAVITY_2D} with the texture's pair geometry, {what}.", force, "texture", refine)
    for ratio in ROUND6_COUETTE_RATIOS:
        mesh_case(couette_2d_case(ratio), f"{couette_2d_case(ratio)}_{suffix}", [inner], {"walls.obj": annulus(ratio)},
                  f"A2 (added): {couette_2d_case(ratio)} with the texture's pair geometry, {what}.", force, "texture",
                  refine)
    mesh_case(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_{suffix}", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
              f"A3 (added): {ROUND6_CUBE_N50} with the texture's pair geometry, {what}.", force, "texture", refine)
    # --- the cost table: 3-D, the same particles, the four pair geometries
    for suffix, refine, what in levels + (every,):
        mesh_case(ROUND6_CUBE_N100, f"{ROUND6_CUBE_N100}_{suffix}", [lid], {"walls.obj": cube(ROUND6_CUBE_N100)},
                  f"cost: {ROUND6_CUBE_N100} with the pair geometry from the texture (mesh.use texture), {what}.", force,
                  "texture", refine)
        mesh_case(ROUND6_COUETTE_3D, f"{ROUND6_COUETTE_3D}_{suffix}", [inner], {"walls.obj": annular_cylinder},
                  f"cost: {ROUND6_COUETTE_3D} with the pair geometry from the texture of the cylinders and plates as "
                  f"a mesh (mesh.use texture), {what}.", force, "texture", refine)

    # --- B layer: the region from the mesh alone
    mesh_case(ROUND6_CAVITY_2D, "cavity_2d_n250_rot30_walls_smooth_lid_mesh", [lid], {"walls.obj": cavity_polyline},
              "B1: the turned 250^2 cavity (smooth lid) from a polyline alone (mesh.use region).", force, "region")
    mesh_case(couette_2d_case(10), "taylor_couette_2d_r10_mesh", [inner], {"walls.obj": annulus(10)},
              "B1: Taylor-Couette R1/h = 10 (CFL 0.075) from two polylines of segments about dx long alone.", force,
              "region")
    mesh_case("hydrostatic_2d_hexagon_layered_structured", "hydrostatic_2d_hexagon_mesh", ["{file: walls.obj}"],
              {"walls.obj": lambda: mesh_shapes.regular_polygon_2d(6, 0.5)},
              "B2: the regular hexagon at rest from a polyline alone.", force, "region")
    mesh_case(ROUND6_CUBE_N50, "cavity3d_n50_rot30_walls_mesh", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
              "B1 and the two-card run: the turned N = 50 cube cavity from 12 triangles alone.", force, "region")
    mesh_case(ROUND6_COUETTE_3D, "taylor_couette_3d_mesh", [inner], {"walls.obj": annular_cylinder},
              "B1, B2: the 3-D Taylor-Couette with end plates from a mesh alone (edges about dx).", force, "region")
    directory = CASE_ROOT / "hydrostatic_3d_torus_mesh"
    if not (directory / "case.yaml").exists() or force:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "case.yaml").write_text(torus_text(), encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")
    if not (directory / "torus.obj").exists() or force:
        vertices, elements, groups = mesh_shapes.torus_3d(TORUS_MAJOR, TORUS_MINOR, 0.02)
        mesh_shapes.write_obj(directory / "torus.obj", vertices, elements, groups, 3)
        print(f"[general_geometry_cases] wrote {(directory / 'torus.obj').relative_to(REPOSITORY_ROOT)} "
              f"({len(elements):,} elements)")


# ------------------------------------------------------------------------------------------------ phase 2, round 7
ROUND7_LABEL = "PHASE 2 ROUND 7 (claude/general_geometry_phase2_report.md, 第七轮)"
ROUND7_CROSSING_COMMENT = (f"# {ROUND7_LABEL}: written out from the old default: geometry.mesh.crossing samples (round "
                           "7's default, normals, leaves this case as it was).\n")
ROUND7_SHIFT_COMMENT = (f"# {ROUND7_LABEL}: written out from the old default: numerics.wall_crossing.wall_shift_volume "
                        "fluid (round 7: unwritten, it follows lattice_fill.wall_volume local).\n")
ROTOR_2D = "rotating_cylinder_2d_box_layered_structured"
ROTOR_3D = "rotating_sphere_3d_box_layered_poisson_per_layer"
ROTOR_2D_RADIUS, ROTOR_2D_REYNOLDS = 0.2, 50.0
ROTOR_3D_RADIUS, ROTOR_3D_HALF_WIDTH, ROTOR_3D_VISCOSITY = 0.48, 0.81, 0.01


def write_phase2_round7_old_values(force: bool) -> None:
    """Round 7 makes geometry.mesh.crossing normals the default: every case with a mesh that does not write the key
    (round 6's) gets `crossing: samples`, the value it ran with (its walls' flags and its modules stay)."""
    for path in sorted(CASE_ROOT.glob("*/case.yaml")):
        text = path.read_text(encoding="utf-8")
        if "      mesh:\n" not in text or "        crossing: " in text:
            continue
        lines = text.split("\n")
        start = lines.index("      mesh:")
        if lines[start + 1] != "        files:":
            raise ValueError(f"{path}: expected the mesh's files list first")
        last = start + 1
        while lines[last + 1].startswith("          - "):
            last += 1
        lines.insert(last + 1, "        crossing: samples")
        text = "\n".join(lines).replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND7_CROSSING_COMMENT, 1)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] crossing samples written into {path.relative_to(REPOSITORY_ROOT)}")
    # round 7 couples the two wall-volume switches: with lattice_fill.wall_volume local an unwritten numerics.
    # wall_crossing.wall_shift_volume is wall. Round 6's switch-A-only case ran with fluid: written out.
    for path in sorted(CASE_ROOT.glob("*/case.yaml")):
        text = path.read_text(encoding="utf-8")
        if "        wall_volume: local\n" not in text or "    wall_shift_volume: " in text:
            continue
        if text.count("  wall_crossing:\n") != 1:
            raise ValueError(f"{path}: expected one wall_crossing block")
        text = text.replace("  wall_crossing:\n", "  wall_crossing:\n    wall_shift_volume: fluid\n")
        text = text.replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND7_SHIFT_COMMENT, 1)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] wall_shift_volume fluid written into {path.relative_to(REPOSITORY_ROOT)}")


def _with_fill_keys(text: str, keys: dict) -> str:
    """The lattice_fill keys of FILL_KEYS written after the extent line."""
    lines = text.split("\n")
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    if len(extent) != 1:
        raise ValueError("expected one extent line in lattice_fill")
    lines[extent[0] + 1:extent[0] + 1] = [f"        {key}: {keys[key]}" for key in FILL_KEYS if key in keys]
    return "\n".join(lines)


def rotor_materials(viscosity: float, what: str) -> str:
    return (f"# {what}\nrotor_fluid:\n  kind: fluid\n  rest_density: 1000.0\n  viscosity: {viscosity:g}\n\n"
            f"rotor_wall:\n  kind: boundary\n  rest_density: 1000.0\n  viscosity: {viscosity:g}\n")


def write_phase2_round7(force: bool) -> None:
    from experiment.wall_crossing import mesh_shapes
    # --- A4: a turning circle in a 2-D box at rest (no edge carries a velocity jump); the box and the circle of
    # hydrostatic_2d_box_cylinder (250^2, R = 0.2 = 10 h), no gravity, the surface speed 1, Re = U R / nu = 50
    viscosity_2d = 1.0 * ROTOR_2D_RADIUS / ROTOR_2D_REYNOLDS
    primitives_2d = box_primitives(HALF_WIDTH_2D, 2, np.eye(3), lid_body=0) + [
        {"type": "circle", "name": "cylinder", "centre": (0.0, 0.0), "radius": ROTOR_2D_RADIUS, "fluid": "outside",
         "body": 1}]
    bodies_2d = [{"name": "fixed"}, {"name": "cylinder", "angular_velocity": (0.0, 0.0, 1.0 / ROTOR_2D_RADIUS),
                                     "centre": (0.0, 0.0)}]
    text = case_text(
        f"{ROUND7_LABEL}, A4: a circle of radius {ROTOR_2D_RADIUS:g} (= 10 h) turning at the centre of the 250^2 box\n"
        f"[-{HALF_WIDTH_2D:g}, {HALF_WIDTH_2D:g}]^2 at rest (four half-spaces): surface speed 1, nu = {viscosity_2d:g} "
        f"(Re = U R / nu = {ROTOR_2D_REYNOLDS:g}),\nno gravity, dx 0.004, h = 0.02, c0 = 20, volume constraint on. No "
        "edge of the box carries a velocity jump.\nRule 7's walls written out (layered, round, structured; the uniform "
        "wall volume), flush, relaxed.",
        2, 0.02, 0.002, 20.0, (0, 0, 0),
        geometry_text(primitives_2d, bodies_2d, 2,
                      lattice={"fluid_material": "rotor_fluid", "wall_material": "rotor_wall",
                               "lower": (-0.75, -0.75), "upper": (0.75, 0.75)}),
        "materials.yaml")
    write(ROTOR_2D, _with_fill_keys(text, STRUCTURED_KEYS), force, extra_files={"materials.yaml": rotor_materials(
        viscosity_2d, f"the turning circle in a box: nu = U R / Re = {viscosity_2d:g} (U = 1, R = {ROTOR_2D_RADIUS:g}, "
                      f"Re = {ROTOR_2D_REYNOLDS:g})")})

    def rotor_polylines():
        a = HALF_WIDTH_2D
        box_vertices, box_elements, box_groups = mesh_shapes.polygon_2d([[-a, -a], [a, -a], [a, a], [-a, a]])
        vertices, elements, groups = mesh_shapes.circle_2d(ROTOR_2D_RADIUS, 0.004, "outside", group="cylinder")
        return (np.concatenate([box_vertices, vertices]),
                np.concatenate([box_elements, elements + len(box_vertices)]), box_groups + groups)

    # --- A5: a turning sphere in a 3-D cube at rest. dx = 1 / 50 and h = 4 dx as the N = 50 cube; R / h = 6 needs a
    # cube larger than 50 dx (the sphere's diameter is 48 dx): the side is 80 dx (the gap to the faces 16 dx = 4 h)
    axis = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    turn_3d = rotation(30.0, axis)
    # c0 = 20: dt = 6e-4, five times the N = 50 cube's; the defrag cadence 200 keeps its interval in time (0.12), which
    # the volume constraint's update interval (0.2) needs
    numerics_3d = NUMERICS_2D.replace("  defrag_cadence: 1000\n", "  defrag_cadence: 200\n  defrag_order: prefix\n")
    primitives_3d = box_primitives(ROTOR_3D_HALF_WIDTH, 3, turn_3d, lid_body=0) + [
        {"type": "sphere", "name": "sphere", "centre": (0.0, 0.0, 0.0), "radius": ROTOR_3D_RADIUS, "fluid": "outside",
         "body": 1}]
    bodies_3d = [{"name": "fixed"}, {"name": "sphere", "angular_velocity": (0.0, 0.0, 1.0 / ROTOR_3D_RADIUS),
                                     "centre": (0.0, 0.0, 0.0)}]
    text = case_text(
        f"{ROUND7_LABEL}, A5: a sphere of radius {ROTOR_3D_RADIUS:g} (= 6 h) turning about z at the centre of the cube\n"
        f"[-{ROTOR_3D_HALF_WIDTH:g}, {ROTOR_3D_HALF_WIDTH:g}]^3 at rest, the cube turned 30 degrees about (1, 1, 1) / "
        f"sqrt(3) (six half-spaces):\nequator speed 1, nu = {ROTOR_3D_VISCOSITY:g} (Re = U R / nu = "
        f"{1.0 * ROTOR_3D_RADIUS / ROTOR_3D_VISCOSITY:g}), no gravity, dx 0.02, h = 0.08 = 4 dx, c0 = 20, volume\n"
        "constraint on. The brief's N = 50 and R / h = 6 do not go together (50 dx = 12.5 h, the sphere's diameter is "
        "12 h): the spacing\nis the N = 50 cube's, the side 80 dx. Rule 6's walls written out (layered, round, poisson, "
        "per layer), flush, relaxed.",
        3, 0.08, 0.01, 20.0, (0, 0, 0),
        geometry_text(primitives_3d, bodies_3d, 3,
                      lattice={"fluid_material": "rotor_fluid", "wall_material": "rotor_wall",
                               "lower": (-1.4, -1.4, -1.4), "upper": (1.4, 1.4, 1.4)}),
        "materials.yaml", max_per_voxel=128, max_incoming=32, numerics=numerics_3d)
    write(ROTOR_3D, _with_fill_keys(text, PER_LAYER_KEYS), force, extra_files={"materials.yaml": rotor_materials(
        ROTOR_3D_VISCOSITY, f"the turning sphere in a cube: nu = {ROTOR_3D_VISCOSITY:g} (U = 1 at the equator, R = "
                            f"{ROTOR_3D_RADIUS:g}: Re = {1.0 * ROTOR_3D_RADIUS / ROTOR_3D_VISCOSITY:g})")})

    def rotor_mesh():
        a = ROTOR_3D_HALF_WIDTH
        box_vertices, box_elements, box_groups = mesh_shapes.box_3d((-a,) * 3, (a,) * 3, rotation=turn_3d)
        vertices, elements, _ = mesh_shapes.sphere_3d(ROTOR_3D_RADIUS, 0.02)
        # the solid sphere's own outward normals point into the fluid: reverse every triangle
        return (np.concatenate([box_vertices, vertices]),
                np.concatenate([box_elements, elements[:, ::-1] + len(box_vertices)]),
                box_groups + ["sphere"] * len(elements))

    # --- the A layer and the cost table: the analytic cases' particles, the texture's pair geometry, crossing normals
    def cavity_polyline():
        return mesh_shapes.rotated_square_2d(1.004, 30.0)

    def annulus(ratio: int):
        return lambda: mesh_shapes.annulus_2d(0.5, 1.0, 0.5 / ratio / 5.0)

    def cube(source: str):
        half = _cube_half_width(source)
        return lambda: mesh_shapes.box_3d((-half,) * 3, (half,) * 3, rotation=_cube_rotation(), groups={"y+": "lid"})

    lid = "{file: walls.obj, groups: {lid: 1}}"
    inner = "{file: walls.obj, groups: {inner: 1}}"
    what = ("the pair geometry from the texture of the same geometry as a mesh (mesh.use texture), crossing normals: "
            "from the two ends' distances and normals, no sample per pair")
    sources = [(ROUND6_CAVITY_2D, "A1", lid, cavity_polyline)]
    sources += [(couette_2d_case(ratio), "A2", inner, annulus(ratio)) for ratio in ROUND6_COUETTE_RATIOS]
    sources += [(ROUND6_CUBE_N50, "A3", lid, cube(ROUND6_CUBE_N50)),
                (ROTOR_2D, "A4", "{file: walls.obj, groups: {cylinder: 1}}", rotor_polylines),
                (ROTOR_3D, "A5", "{file: walls.obj, groups: {sphere: 1}}", rotor_mesh),
                (ROUND6_SPHERE, "the device check", "{file: walls.obj}", lambda: mesh_shapes.sphere_3d(0.5, 0.02)),
                (ROUND6_CUBE_N100, "cost", lid, cube(ROUND6_CUBE_N100)),
                (ROUND6_COUETTE_3D, "cost", inner, lambda: mesh_shapes.annular_cylinder_3d(0.5, 1.0, -0.15, 0.15, 0.02))]
    for source, layer, files, writer in sources:
        mesh_case(source, f"{source}_sdf_normals", [files], {"walls.obj": writer},
                  f"{layer}: {source} with {what}.", force, "texture", crossing="normals", label=ROUND7_LABEL)
    # the cost table's C0 of the rotor cases is not needed; the cube's one-formula copies (added, DIAGNOSTIC): what
    # the cubic alone and the planes alone do on the N = 50 cube
    for crossing in ("hermite", "planes"):
        mesh_case(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_sdf_{crossing}", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
                  f"A3 (added, DIAGNOSTIC): {ROUND6_CUBE_N50} with the texture's pair geometry, crossing {crossing} "
                  "(one formula for every pair).", force, "texture", crossing=crossing, label=ROUND7_LABEL)
    # added: a texel of dx / 2 (the texture's part of the error: the linear filter's bias on a curved surface, the
    # kink of sigma at an edge) on the two 3-D cases
    mesh_case(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_sdf_normals_texel_half", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
              f"A3 (added): {ROUND6_CUBE_N50}_sdf_normals with a texel of dx / 2 (texture_spacing 0.5).", force,
              "texture", texture_spacing=0.5, crossing="normals", label=ROUND7_LABEL)
    mesh_case(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_sdf_normals_texel_quarter", [lid], {"walls.obj": cube(ROUND6_CUBE_N50)},
              f"A3 (added): {ROUND6_CUBE_N50}_sdf_normals with a texel of dx / 4 (texture_spacing 0.25; 337^3 texels, 146 MiB).", force,
              "texture", texture_spacing=0.25, crossing="normals", label=ROUND7_LABEL)
    mesh_case(ROTOR_3D, f"{ROTOR_3D}_sdf_normals_texel_half", ["{file: walls.obj, groups: {sphere: 1}}"],
              {"walls.obj": rotor_mesh}, f"A5 (added): {ROTOR_3D}_sdf_normals with a texel of dx / 2 "
              "(texture_spacing 0.5).", force, "texture", texture_spacing=0.5, crossing="normals", label=ROUND7_LABEL)


ROUND7_VOLUME_2D = ("hydrostatic_2d_box_cylinder_layered_structured", ROUND6_CAVITY_2D)          # section 3.1
ROUND7_VOLUME_3D = (ROUND6_CUBE_N50, "hydrostatic_3d_hexagonal_prism_default", ROUND6_COUETTE_3D)   # section 3.2
ROUND7_HEXAGON_MESH = "hydrostatic_2d_hexagon_mesh_normals"                                      # B2 again


def local_volume_variant(source: str, name: str, comment: str, force: bool, replacements: tuple = (),
                         samples: int | None = None, label: str | None = None) -> None:
    """cases/general_geometry/<name>: <source> with the local wall volume, both switches written: lattice_fill.
    wall_volume local (after the extent line) and numerics.wall_crossing.wall_shift_volume wall. samples: lattice_fill.
    wall_volume_samples (poisson layers: the area samples per dx and axis; unwritten 2, the seeding's candidates)."""
    directory = CASE_ROOT / name
    if (directory / "case.yaml").exists() and not force:
        return
    text = (CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8")
    for old, new in replacements + (("  wall_crossing:\n    geometry:\n",
                                     "  wall_crossing:\n    wall_shift_volume: wall\n    geometry:\n"),):
        if text.count(old) != 1:
            raise ValueError(f"{source}: expected one {old!r}")
        text = text.replace(old, new)
    lines = text.split("\n")
    extent = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
    if len(extent) != 1:
        raise ValueError(f"{source}: expected one extent line in lattice_fill")
    added = ["        wall_volume: local"] + ([f"        wall_volume_samples: {samples}"] if samples is not None else [])
    if not any(line.startswith("        wall_layout: ") for line in lines):
        # a source that leaves its walls to the default rule (the prism: rule 6): the rule's keys written out, so that
        # neither a later default nor the old-values passes (which give a case without the keys the old defaults) touch it
        if "  dimension: 3\n" not in text:
            raise ValueError(f"{source}: no wall_layout written and not 3-D")
        added += [f"        {key}: {PER_LAYER_KEYS[key]}" for key in FILL_KEYS if key in PER_LAYER_KEYS]
    lines[extent[0] + 1:extent[0] + 1] = added
    text = "\n".join(lines).replace("material_library: materials.yaml", f"material_library: ../{source}/materials.yaml")
    text = text.replace("schema_version: 2\n\n",
                        f"schema_version: 2\n\n# {label or ROUND7_LABEL + ', section 3'}: {comment}\n", 1)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"[general_geometry_cases] wrote {(directory / 'case.yaml').relative_to(REPOSITORY_ROOT)}")


ROUND8_LABEL = "PHASE 2 ROUND 8 (claude/general_geometry_phase2_report.md, 第八轮)"
ROUND8_COUETTE = {10: "taylor_couette_2d_r10_layered_structured", 20: couette_2d_case(20)}     # CFL 0.15, CFL 0.075
ROUND8_ROTOR_FINE = f"{ROTOR_3D}_sdf_unified_fine"
ROUND8_ROTOR_EXACT = f"{ROTOR_3D}_sdf_unified_exact"


ROUND8_VOLUME_COMMENT = (
    "# PHASE 2 ROUND 8 (claude/general_geometry_phase2_report.md, 第八轮, section 5): 2-D layered walls with structured\n"
    "# seeding (rule 7's walls, a 2-D mesh's) now take lattice_fill.wall_volume local when the key is not written. This\n"
    "# case ran with the uniform volume: written out.\n")


def write_phase2_round8_old_values(force: bool) -> None:
    """Round 8 makes lattice_fill.wall_volume local the default of the 2-D layered walls with structured seeding
    (wall_geometry_v7.LOCAL_WALL_VOLUME_DEFAULT): every case whose unwritten wall_volume would change under the new
    defaults gets `wall_volume: uniform`, the value it ran with (after its extent line)."""
    import yaml
    from experiment.v7.utils import wall_geometry_v7
    current = dict(wall_geometry_v7.LOCAL_WALL_VOLUME_DEFAULT)
    try:
        for path in sorted(CASE_ROOT.glob("*/case.yaml")):
            text = path.read_text(encoding="utf-8")
            if "      lattice_fill:\n" not in text or "        wall_volume: " in text:
                continue
            mapping = yaml.safe_load(text)
            physics = mapping["physics"]
            dimension = int(physics["dimension"])
            if not current[dimension]:
                continue
            geometry = wall_geometry_v7.parse_wall_geometry(mapping["numerics"]["wall_crossing"]["geometry"], dimension,
                                                            path.parent)
            volumes = []
            try:
                for setting in ({2: False, 3: False}, current):
                    wall_geometry_v7.LOCAL_WALL_VOLUME_DEFAULT.update(setting)
                    resolved, _ = wall_geometry_v7.resolve_lattice_fill_defaults(
                        geometry, 2.0 * float(physics["particle_radius"]), float(physics["h"]))
                    volumes.append(resolved.lattice_fill.wall_volume)
            except ValueError as error:
                # a case that does not load (a leftover): nothing to keep
                print(f"[general_geometry_cases] {path.relative_to(REPOSITORY_ROOT)} left alone (it does not load: "
                      f"{str(error)[:80]})")
                continue
            if volumes[0] == volumes[1]:
                continue
            lines = text.split("\n")
            anchor = [index for index, line in enumerate(lines) if line.startswith("        extent: ")]
            if len(anchor) != 1:
                anchor = [index for index, line in enumerate(lines) if line == "      lattice_fill:"]
            if len(anchor) != 1:
                raise ValueError(f"{path}: no place for wall_volume")
            lines.insert(anchor[0] + 1, f"        wall_volume: {volumes[0]}")
            text = "\n".join(lines).replace("schema_version: 2\n\n", "schema_version: 2\n\n" + ROUND8_VOLUME_COMMENT, 1)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"[general_geometry_cases] wall_volume {volumes[0]} written into {path.relative_to(REPOSITORY_ROOT)}")
    finally:
        wall_geometry_v7.LOCAL_WALL_VOLUME_DEFAULT.update(current)


ROUND9_LABEL = "PHASE 2 ROUND 9 (claude/general_geometry_phase2_report.md, 第九轮)"
# the square block of 3.2: side 0.204 = 51 dx (10.2 h) in the box of side 1.004 = 251 dx at rest: the walls lie half
# a spacing from the fill lattice's points, as the 250^2 boxes' (a first version with the sides 0.2 and 1.0 put lattice
# points ON the walls: 1 % fewer fluid particles than the region holds, and the fluid did not come to rest)
ROUND9_BLOCK_HALF = 0.102
ROUND9_BLOCK_BOX_HALF = 0.502
ROUND9_COUETTE_EQUAL = "taylor_couette_2d_r10_layered_structured_sdf_unified_equal_area"
ROUND9_ROTOR_EQUAL = f"{ROTOR_3D}_sdf_unified_equal_volume"
ROUND9_BLOCK_STATIC = "hydrostatic_2d_box_block_mesh"
ROUND9_BLOCK_CAVITY = "cavity_2d_n250_rot30_block_smooth_lid_mesh"
ROUND9_UNIFIED_MESHES = (("hydrostatic_2d_hexagon_mesh_normals", "hydrostatic_2d_hexagon_mesh_unified", "walls.obj"),
                         ("hydrostatic_3d_torus_mesh", "hydrostatic_3d_torus_mesh_unified", "torus.obj"),
                         ("taylor_couette_3d_mesh", "taylor_couette_3d_mesh_unified", "walls.obj"),
                         ("cavity3d_n50_rot30_walls_mesh", "cavity3d_n50_rot30_walls_mesh_unified", "walls.obj"))


def write_phase2_round9(force: bool) -> None:
    """Round 9 (triangle meshes, round 4): crossing unified is the default of a mesh.
    2.5  the two rest cases of rule 7's walls with the local wall volume and wall_shift_volume relative;
    3.2  a square solid block (side 10 h, a polyline with the fluid outside) in a box: the fluid angle at its four
         corners is 270 degrees. At rest in a square box, and in the turned 250^2 cavity with the smooth lid. The walls
         are poisson-seeded and relaxed per layer (the structured layers refuse a corner that pokes into the fluid);
    3.3  end to end, the particles made from the mesh too: the hexagon, the torus, the cylinders with end plates and
         the turned cube with the keys of the crossing and of the wall volume not written (the defaults)."""
    import shutil
    from experiment.wall_crossing import mesh_shapes
    for source in ("hydrostatic_2d_box_cylinder_layered_structured", "hydrostatic_2d_hexagon_layered_structured"):
        text_variant(CASE_ROOT / f"{source}_wall_volume_ab", CASE_ROOT / f"{source}_wall_volume_relative",
                     [("    wall_shift_volume: wall\n", "    wall_shift_volume: relative\n")],
                     f"{ROUND9_LABEL}, 2.5: {source} with the local wall volume and wall_shift_volume relative (the "
                     "shift's wall terms weigh the fluid's own volume x the wall's volume / the uniform one).", force)

    def copy(source: str, target: str, name: str) -> None:
        if not (CASE_ROOT / target / name).exists() or force:
            shutil.copyfile(CASE_ROOT / source / name, CASE_ROOT / target / name)
            print(f"[general_geometry_cases] copied {name} of {source} to {target}")

    def write_mesh(target: str, name: str, shape) -> None:
        if not (CASE_ROOT / target / name).exists() or force:
            vertices, elements, groups = shape
            mesh_shapes.write_obj(CASE_ROOT / target / name, vertices, elements, groups, 2)
            print(f"[general_geometry_cases] wrote cases/general_geometry/{target}/{name} ({len(elements)} elements)")

    poisson = ("        layer_seeding: structured\n", "        layer_seeding: poisson\n        layer_relaxation: per_layer\n")
    block = "          - {file: block.obj, fluid: outside}\n"
    text_variant(CASE_ROOT / "hydrostatic_2d_hexagon_mesh_normals", CASE_ROOT / ROUND9_BLOCK_STATIC,
                 [("          - {file: walls.obj}\n        crossing: normals\n", "          - {file: box.obj}\n" + block),
                  ("        wall_volume: uniform\n", ""), poisson],
                 f"{ROUND9_LABEL}, 3.2: a square solid block (side {2 * ROUND9_BLOCK_HALF:g} = 51 dx) at the centre of "
                 f"the box of side {2 * ROUND9_BLOCK_BOX_HALF:g} = 251 dx, the fluid at rest around it; two polylines, "
                 "the block's with the fluid outside. Crossing unified (the default).", force)
    half = ROUND9_BLOCK_BOX_HALF
    write_mesh(ROUND9_BLOCK_STATIC, "box.obj", mesh_shapes.polygon_2d(
        [(-half, -half), (half, -half), (half, half), (-half, half)]))
    write_mesh(ROUND9_BLOCK_STATIC, "block.obj", mesh_shapes.rotated_square_2d(2 * ROUND9_BLOCK_HALF, 0.0, lid_group=False))
    text_variant(CASE_ROOT / "cavity_2d_n250_rot30_walls_smooth_lid_mesh", CASE_ROOT / ROUND9_BLOCK_CAVITY,
                 [("          - {file: walls.obj, groups: {lid: 1}}\n        crossing: samples\n",
                   "          - {file: walls.obj, groups: {lid: 1}}\n" + block), poisson],
                 f"{ROUND9_LABEL}, 3.2: the turned 250^2 cavity (smooth lid) with a square solid block (side "
                 f"{2 * ROUND9_BLOCK_HALF:g} = 51 dx, turned with the cavity) at its centre. Crossing unified (the "
                 "default).", force)
    copy("cavity_2d_n250_rot30_walls_smooth_lid_mesh", ROUND9_BLOCK_CAVITY, "walls.obj")
    write_mesh(ROUND9_BLOCK_CAVITY, "block.obj", mesh_shapes.rotated_square_2d(2 * ROUND9_BLOCK_HALF, 30.0, lid_group=False))
    # added (beyond the brief), to read 3.1: the same two A-layer cases with a test mesh that encloses the circle's area
    # / the sphere's volume (the brief's meshes have their vertices ON the circle / the sphere and are smaller)
    inner = "{file: walls.obj, groups: {inner: 1}}"
    mesh_case(ROUND8_COUETTE[10], ROUND9_COUETTE_EQUAL, [inner],
              {"walls.obj": lambda: mesh_shapes.annulus_2d(0.5, 1.0, 0.01, equal_area=True)},
              f"3.1 (added): {ROUND8_COUETTE[10]} with the unified crossing and two polylines of segments about dx long "
              "that enclose the circles' areas (vertices at R sqrt(2 pi / (N sin(2 pi / N)))).", force, "texture",
              crossing="unified", label=ROUND9_LABEL)
    mesh_case(ROTOR_3D, ROUND9_ROTOR_EQUAL, ["{file: walls.obj, groups: {sphere: 1}}"],
              {"walls.obj": lambda: rotor_mesh_3d(0.02, equal_volume=True)},
              f"3.1 (added): {ROTOR_3D} with the unified crossing and a sphere mesh (triangle edge about dx) that "
              "encloses the sphere's volume.", force, "texture", crossing="unified", label=ROUND9_LABEL)
    for source, target, mesh in ROUND9_UNIFIED_MESHES:
        old_crossing = "normals" if source.endswith("_normals") else "samples"
        replacements = [(f"        crossing: {old_crossing}\n", "")]
        if source.endswith("_normals"):
            replacements.append(("        wall_volume: uniform\n", ""))
        text_variant(CASE_ROOT / source, CASE_ROOT / target, replacements,
                     f"{ROUND9_LABEL}, 3.3 / 3.4: {source} without the crossing key (the default, unified) and "
                     "without a wall-volume key (the defaults).", force)
        copy(source, target, mesh)


ROUND10_LABEL = "PHASE 2 ROUND 10 (claude/general_geometry_phase2_report.md, 第十轮)"
ROUND10_BLOCK_INTEGER = "hydrostatic_2d_box_block_mesh_integer_size"
ROUND10_BLOCK_3D_STATIC = "hydrostatic_3d_box_block_mesh"
ROUND10_BLOCK_3D_CAVITY = "cavity_3d_box_block_mesh"
ROUND10_BLOCK_3D_BOX_HALF = 0.64        # 64 dx (dx 0.02, h 0.08 = 4 dx)
ROUND10_BLOCK_3D_HALF = 0.24            # 24 dx = 6 h; 20 dx = 5 h to the box's walls
ROUND10_BENCHMARK = "cavity3d_re1000_n100_hdx4_mesh"
ROUND10_BENCHMARK_HALF = 0.505


def own_header_case(source: str, target: str, replacements: list, comment: str, force: bool) -> None:
    """cases/general_geometry/target/case.yaml: source's with each (old, new) replaced once and ONLY its own comment at
    the head (round 10, 2.3: a new case does not carry the history of the case its text is taken from)."""
    import textwrap
    if (CASE_ROOT / target / "case.yaml").exists() and not force:
        return
    lines = (CASE_ROOT / source / "case.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(index for index, line in enumerate(lines) if line.startswith("schema_version:"))
    body = "".join(line for line in lines[start + 1:] if not line.startswith("#")).lstrip("\n")
    for old, new in replacements:
        if body.count(old) != 1:
            raise ValueError(f"{source}: expected one {old!r}")
        body = body.replace(old, new)
    header = "".join(f"# {line}\n" for line in textwrap.wrap(comment, 116))
    (CASE_ROOT / target).mkdir(parents=True, exist_ok=True)
    (CASE_ROOT / target / "case.yaml").write_text("schema_version: 2\n\n" + header + "\n" + body, encoding="utf-8",
                                                  newline="\n")
    print(f"[general_geometry_cases] wrote cases/general_geometry/{target}/case.yaml")


def write_phase2_round10(force: bool) -> None:
    """Round 10 (the close of phase 2). Every case here writes neither lattice_fill.origin nor a key of the walls, the
    fluid or the crossing unless its comment says so: the defaults.
    2.2  round 9's first block at rest (box 1.0 = 250 dx, block 0.2 = 50 dx: the walls on the fill lattice's points)
         without lattice_fill.origin: the loader moves the lattice by half a spacing;
    3.1  a cube solid block in a cube box, both triangle meshes, sizes whole numbers of dx: at rest, and with the box's
         top face moving;
    3.4  the 3-D cavity benchmark Re 1000, N = 100, h / dx = 4 (cases/cavity3d_re1000_n100_hdx4_crossing) with the
         box given by a mesh of 12 triangles."""
    from experiment.wall_crossing import mesh_shapes

    def write_mesh(target: str, name: str, shape, dimension: int) -> None:
        if not (CASE_ROOT / target / name).exists() or force:
            vertices, elements, groups = shape
            mesh_shapes.write_obj(CASE_ROOT / target / name, vertices, elements, groups, dimension)
            print(f"[general_geometry_cases] wrote cases/general_geometry/{target}/{name} ({len(elements)} elements)")

    # ---- 2.2
    own_header_case(ROUND9_BLOCK_STATIC, ROUND10_BLOCK_INTEGER, [("        origin: [0.0, 0.0]\n", "")],
                    f"{ROUND10_LABEL}, 2.2: a square solid block (side 0.2 = 50 dx) at the centre of a box of side 1.0 "
                    "= 250 dx, the fluid at rest around it (gravity -y); two polylines, the block's with the fluid "
                    "outside. Every wall lies on a row of the fill lattice's points when the lattice starts at 0; "
                    "lattice_fill.origin is NOT written, so the loader moves the lattice by half a spacing (the gap g). "
                    "The walls are poisson-seeded and relaxed per layer (written: the structured layers refuse a corner "
                    "that pokes into the fluid).", force)
    write_mesh(ROUND10_BLOCK_INTEGER, "box.obj", mesh_shapes.polygon_2d(
        [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]), 2)
    write_mesh(ROUND10_BLOCK_INTEGER, "block.obj", mesh_shapes.rotated_square_2d(0.2, 0.0, lid_group=False), 2)

    # ---- 3.1
    box, block = ROUND10_BLOCK_3D_BOX_HALF, ROUND10_BLOCK_3D_HALF
    extent = box + 0.32
    written_keys = ("        origin: [0.0, 0.0, 0.0]\n        rotation_degrees: 0.0\n", "")
    wall_keys = ("        wall_layout: layered\n        layer_corner: round\n        layer_seeding: poisson\n"
                 "        layer_relaxation: per_layer\n        fluid_fill: flush\n        fluid_relax: on\n", "")
    what = (f"a cube solid block (side {2 * block:g} = 24 dx = 6 h) at the centre of a cube box (side {2 * box:g} = 64 "
            "dx; 20 dx = 5 h between them), both triangle meshes (12 triangles each, the block's with the fluid "
            "outside): the block's 12 edges and 8 vertices poke into the fluid (fluid angle 270 degrees at an edge). "
            "The sizes are whole numbers of dx and lattice_fill.origin is not written; no key of the walls, the fluid "
            "or the crossing is written (the defaults).")
    own_header_case("hydrostatic_3d_torus_mesh_unified", ROUND10_BLOCK_3D_STATIC,
                    [("          - {file: torus.obj}\n",
                      "          - {file: box.obj}\n          - {file: block.obj, fluid: outside}\n"),
                     written_keys, wall_keys,
                     ("        extent: {lower: [-2.16, -2.16, -0.56], upper: [2.16, 2.16, 0.56]}\n",
                      f"        extent: {{lower: [{-extent:g}, {-extent:g}, {-extent:g}], "
                      f"upper: [{extent:g}, {extent:g}, {extent:g}]}}\n")],
                    f"{ROUND10_LABEL}, 3.1: {what} The fluid at rest, gravity -y.", force)
    own_header_case("cavity3d_n50_rot30_walls_mesh_unified", ROUND10_BLOCK_3D_CAVITY,
                    [("          - {file: walls.obj, groups: {lid: 1}}\n",
                      "          - {file: box.obj, groups: {lid: 1}}\n          - {file: block.obj, fluid: outside}\n"),
                     ("        - {name: lid, velocity: [0.9106836025229591, 0.33333333333333331, -0.24401693585629242]}\n"
                      "      analysis_rotation: {degrees: 30, centre: [0.0, 0.0, 0.0], axis: [0.57735026918962584, "
                      "0.57735026918962584, 0.57735026918962584]}\n",
                      "        - {name: lid, velocity: [1.0, 0.0, 0.0]}\n"),
                     written_keys, wall_keys,
                     ("        extent: {lower: [-0.94999999999999996, -0.94999999999999996, -0.94999999999999996], "
                      "upper: [0.94999999999999996, 0.94999999999999996, 0.94999999999999996]}\n",
                      f"        extent: {{lower: [{-extent:g}, {-extent:g}, {-extent:g}], "
                      f"upper: [{extent:g}, {extent:g}, {extent:g}]}}\n")],
                    f"{ROUND10_LABEL}, 3.1: {what} The box's top face (y = +{box:g}, the group lid) moves at (1, 0, 0); "
                    "no gravity; the material library of the N = 50 cavity.", force)
    # added (beyond the brief), a control of 3.1: the block at rest with round 7's crossing (normals), to see whether the
    # fluid particles that reach the block's edges do so with the unified crossing only
    own_header_case(ROUND10_BLOCK_3D_STATIC, ROUND10_BLOCK_3D_STATIC + "_normals",
                    [("          - {file: block.obj, fluid: outside}\n",
                      "          - {file: block.obj, fluid: outside}\n        crossing: normals\n")],
                    f"{ROUND10_LABEL}, 3.1 (added control): {ROUND10_BLOCK_3D_STATIC} with round 7's crossing "
                    "(mesh.crossing normals) in place of the default (unified).", force)
    for target, groups in ((ROUND10_BLOCK_3D_STATIC, None), (ROUND10_BLOCK_3D_STATIC + "_normals", None),
                           (ROUND10_BLOCK_3D_CAVITY, {"y+": "lid"})):
        write_mesh(target, "box.obj", mesh_shapes.box_3d((-box,) * 3, (box,) * 3, groups=groups), 3)
        write_mesh(target, "block.obj", mesh_shapes.box_3d((-block,) * 3, (block,) * 3), 3)

    # ---- 3.4
    half = ROUND10_BENCHMARK_HALF
    own_header_case("cavity3d_n50_rot30_walls_mesh_unified", ROUND10_BENCHMARK,
                    [("  h: 0.080000\n  particle_radius: 0.010000\n", "  h: 0.040000\n  particle_radius: 0.005000\n"),
                     ("          - {file: walls.obj, groups: {lid: 1}}\n",
                      "          - {file: walls.obj, groups: {lid: 1}}\n        use: region\n"),
                     ("        - {name: lid, velocity: [0.9106836025229591, 0.33333333333333331, -0.24401693585629242]}\n"
                      "      analysis_rotation: {degrees: 30, centre: [0.0, 0.0, 0.0], axis: [0.57735026918962584, "
                      "0.57735026918962584, 0.57735026918962584]}\n",
                      "        - {name: lid, velocity: [1.0, 0.0, 0.0]}\n"),
                     written_keys, wall_keys,
                     ("        extent: {lower: [-0.94999999999999996, -0.94999999999999996, -0.94999999999999996], "
                      "upper: [0.94999999999999996, 0.94999999999999996, 0.94999999999999996]}\n",
                      "        extent: {lower: [-0.625, -0.625, -0.625], upper: [0.625, 0.625, 0.625]}\n"),
                     ("material_library: ../../cavity3d_re1000_n50/materials.yaml\n",
                      "material_library: ../../cavity3d_re1000_n100/materials.yaml\n")],
                    f"{ROUND10_LABEL}, 3.4: the 3-D lid-driven cavity benchmark at Re = 1000 (N = 100, dx = 0.01, h / dx = "
                    "4; the physics, the numerics and the materials of cases/cavity3d_re1000_n100_hdx4_crossing) with "
                    f"the box [-{half:g}, {half:g}]^3 given by a mesh of 12 triangles (walls.obj; the top face y = "
                    f"+{half:g} is the group lid, moving at (1, 0, 0)). Not turned. Every particle comes from the mesh "
                    "(mesh.use region); no key of the walls, the fluid or the crossing is written (the defaults), nor "
                    "lattice_fill.origin.", force)
    write_mesh(ROUND10_BENCHMARK, "walls.obj", mesh_shapes.box_3d((-half,) * 3, (half,) * 3, groups={"y+": "lid"}), 3)


ROUND11_LABEL = "PHASE 2 ROUND 11 (claude/general_geometry_phase2_report.md, 第十一轮)"
ROUND11_BLOCK_LATTICE = "hydrostatic_3d_box_block_mesh_lattice_walls"
ROUND11_BLOCK_SUPPORT = "hydrostatic_3d_box_block_mesh_h5"


def write_phase2_round11(force: bool) -> None:
    """Round 11 (the supplement to the close of phase 2), section 4: two controls of round 10's cube block at rest
    (hydrostatic_3d_box_block_mesh), where fluid particles come to sit on the block's edge lines.
      *_lattice_walls  the same case file; to be RUN THROUGH experiment/wall_crossing/mesh_lattice_walls.py, which
                       takes the walls from the fill lattice (no case setting does that for a mesh);
      *_h5             the default (poisson) walls with h = 5 dx instead of 4 dx (dx unchanged)."""
    from experiment.wall_crossing import mesh_shapes
    box, block = ROUND10_BLOCK_3D_BOX_HALF, ROUND10_BLOCK_3D_HALF
    own_header_case(ROUND10_BLOCK_3D_STATIC, ROUND11_BLOCK_LATTICE,
                    [("        wall_material: stick_wall\n",
                      "        wall_material: stick_wall\n        origin: [0.01, 0.01, 0.01]\n")],
                    f"{ROUND11_LABEL}, section 4 (a control): {ROUND10_BLOCK_3D_STATIC} (a cube solid block in a cube "
                    "box, both triangle meshes, the fluid at rest) with the walls of the box and of the block on the "
                    "FILL LATTICE instead of the poisson-seeded layers. No setting of a case gives that for a mesh: "
                    "the run goes through experiment/wall_crossing/mesh_lattice_walls.py (python -m "
                    "experiment.wall_crossing.mesh_lattice_walls experiment.wall_crossing.hydrostatic run --case "
                    "...). lattice_fill.origin is written here, half a spacing off the walls: the place the loader "
                    "moves round 10's lattice to by itself (with the walls seeded on a lattice at 0 there is no wall "
                    "in layer 0, the gap g is undefined and the loader would not move it). Loaded without the wrapper "
                    "this is round 10's case with that origin written.", force)
    own_header_case(ROUND10_BLOCK_3D_STATIC, ROUND11_BLOCK_SUPPORT,
                    [("  h: 0.080000\n", "  h: 0.100000\n"), ("  max_per_voxel: 128\n", "  max_per_voxel: 256\n"),
                     ("  max_incoming: 32\n", "  max_incoming: 64\n")],
                    f"{ROUND11_LABEL}, section 4 (a control): {ROUND10_BLOCK_3D_STATIC} with h = 5 dx (0.1) instead of "
                    "4 dx, dx unchanged; the default walls (poisson-seeded layers, now 5 of them).", force)
    # ---- section 5: the mesh cavity of round 10 with a frame for the voxel grid. Without geometry.frame the grid's
    # origin comes from the bounding box of every particle and the voxel boundaries fall 2.1-2.9 dx inside the fluid
    # from each wall: every axis flags 13 dx of fluid as near-wall. With the frame [-0.564, 0.556]^3 the origin is
    # -0.584 (= lower corner - h / 2): the boundaries lie 0.1 dx and 0.9 dx inside the walls (as the box path's, mirrored),
    # 9 dx per axis.
    target = ROUND10_BENCHMARK + "_frame"
    own_header_case(ROUND10_BENCHMARK, target, [("geometry:\n  particles: []\n", "geometry:\n  frame: frame.obj\n  particles: []\n")],
                    f"{ROUND11_LABEL}, section 5: {ROUND10_BENCHMARK} with geometry.frame (the bounding box "
                    "[-0.564, 0.556]^3 that the voxel grid is anchored on: origin -0.584, 29 voxels a side), so that the "
                    "voxel boundaries lie 0.1 dx and 0.9 dx inside the walls instead of 2.1-2.9 dx: the wall store "
                    "flags 9 dx of fluid per axis as near-wall instead of 13 dx. A timing case; nothing else differs.",
                    force)
    for name, shape in (("walls.obj", mesh_shapes.box_3d((-ROUND10_BENCHMARK_HALF,) * 3, (ROUND10_BENCHMARK_HALF,) * 3,
                                                         groups={"y+": "lid"})),):
        if not (CASE_ROOT / target / name).exists() or force:
            vertices, elements, groups = shape
            mesh_shapes.write_obj(CASE_ROOT / target / name, vertices, elements, groups, 3)
    if not (CASE_ROOT / target / "frame.obj").exists() or force:
        low, high = -0.564, 0.556
        (CASE_ROOT / target / "frame.obj").write_text(
            "# the voxel grid's bounding box (8 corners)\n" + "".join(
                f"v {x} {y} {z}\n" for x in (low, high) for y in (low, high) for z in (low, high)),
            encoding="utf-8", newline="\n")
        print(f"[general_geometry_cases] wrote cases/general_geometry/{target}/frame.obj")
    for target in (ROUND11_BLOCK_LATTICE, ROUND11_BLOCK_SUPPORT):
        for name, half in (("box.obj", box), ("block.obj", block)):
            if not (CASE_ROOT / target / name).exists() or force:
                vertices, elements, groups = mesh_shapes.box_3d((-half,) * 3, (half,) * 3)
                mesh_shapes.write_obj(CASE_ROOT / target / name, vertices, elements, groups, 3)
                print(f"[general_geometry_cases] wrote cases/general_geometry/{target}/{name} ({len(elements)} elements)")


def rotor_mesh_3d(edge: float, equal_volume: bool = False):
    """The turning sphere in the turned cube as one mesh (write_phase2_round7's rotor_mesh with the sphere's triangle
    edge as an argument; equal_volume: mesh_shapes.sphere_3d's)."""
    from experiment.wall_crossing import mesh_shapes
    a = ROTOR_3D_HALF_WIDTH
    box_vertices, box_elements, box_groups = mesh_shapes.box_3d((-a,) * 3, (a,) * 3, rotation=_cube_rotation())
    vertices, elements, _ = mesh_shapes.sphere_3d(ROTOR_3D_RADIUS, edge, equal_volume=equal_volume)
    # the solid sphere's own outward normals point into the fluid: reverse every triangle
    return (np.concatenate([box_vertices, vertices]),
            np.concatenate([box_elements, elements[:, ::-1] + len(box_vertices)]),
            box_groups + ["sphere"] * len(elements))


def write_phase2_round8(force: bool) -> None:
    """Round 8: the unified crossing (geometry.mesh.crossing unified: every wall record carries one or two planes and
    a curvature bound, one path for every pair; experiment/v7/utils/wall_planes_v7.py). The A layer's cases (mesh.use
    texture: the analytic case's particles; the texture and the records' planes from the mesh), the cost table's and
    the device check's. The meshes are round 7's (copied from the *_sdf_normals cases; .obj files are not tracked)."""
    import shutil
    lid = "{file: walls.obj, groups: {lid: 1}}"
    inner = "{file: walls.obj, groups: {inner: 1}}"
    what = ("the pair geometry from the same geometry as a mesh (mesh.use texture), crossing unified: the wall records "
            "carry their planes, sigma_i from the texture with its second-order term taken off, one path for every pair")

    def unified(source: str, mesh_from: str, files: str, layer: str, name: str | None = None, writers=None,
                replacements: tuple = ()) -> None:
        target = name or f"{source}_sdf_unified"
        mesh_case(source, target, [files], writers or {}, f"{layer}: {source} with {what}.", force, "texture",
                  crossing="unified", label=ROUND8_LABEL, replacements=replacements)
        if writers is None and (not (CASE_ROOT / target / "walls.obj").exists() or force):
            origin = CASE_ROOT / mesh_from / "walls.obj"
            if not origin.exists():
                raise FileNotFoundError(f"{origin}: run the generator of round 7's cases first")
            shutil.copyfile(origin, CASE_ROOT / target / "walls.obj")
            print(f"[general_geometry_cases] copied walls.obj of {mesh_from} to {target}")

    unified(ROUND6_CAVITY_2D, f"{ROUND6_CAVITY_2D}_sdf_normals", lid, "A1")
    for ratio, source in ROUND8_COUETTE.items():
        unified(source, f"{couette_2d_case(ratio)}_sdf_normals", inner, "A2")
    unified(ROUND6_CUBE_N50, f"{ROUND6_CUBE_N50}_sdf_normals", lid, "A3")
    unified(ROTOR_2D, f"{ROTOR_2D}_sdf_normals", "{file: walls.obj, groups: {cylinder: 1}}", "A4")
    sphere = "{file: walls.obj, groups: {sphere: 1}}"
    unified(ROTOR_3D, f"{ROTOR_3D}_sdf_normals", sphere, "A5 (the mesh's triangle edge = dx)")
    unified(ROTOR_3D, "", sphere, "A5 (the mesh's triangle edge = dx / 2)", name=ROUND8_ROTOR_FINE,
            writers={"walls.obj": lambda: rotor_mesh_3d(0.01)})
    unified(ROTOR_3D, f"{ROTOR_3D}_sdf_normals", sphere,
            "A5 (TEST: the texture and the planes straight from the sphere's and the cube's formulas, "
            "planes_source primitives)", name=ROUND8_ROTOR_EXACT,
            replacements=(("        crossing: unified\n", "        crossing: unified\n        planes_source: primitives\n"),))
    unified(ROUND6_COUETTE_3D, f"{ROUND6_COUETTE_3D}_sdf_normals", inner, "the cylinders with end plates; cost")
    unified(ROUND6_CUBE_N100, f"{ROUND6_CUBE_N100}_sdf_normals", lid, "cost")
    unified(ROUND6_SPHERE, f"{ROUND6_SPHERE}_sdf_normals", "{file: walls.obj}", "the device check")
    for ratio in (5, 10):
        unified(couette_2d_case(ratio), f"{couette_2d_case(ratio)}_sdf_normals", inner, "the device check")
    # added (beyond the brief), to read A2's result: the same run with the texture and the planes from the two circles'
    # formulas, and with round 7's crossing (normals)
    unified(ROUND8_COUETTE[10], f"{couette_2d_case(10)}_sdf_normals", inner,
            "A2 (added, TEST: the texture and the planes straight from the two circles' formulas, planes_source "
            "primitives)", name=f"{ROUND8_COUETTE[10]}_sdf_unified_exact",
            replacements=(("        crossing: unified\n", "        crossing: unified\n        planes_source: primitives\n"),))
    mesh_case(ROUND8_COUETTE[10], f"{ROUND8_COUETTE[10]}_sdf_normals", [inner], {},
              f"A2 (added): {ROUND8_COUETTE[10]} with round 7's crossing (normals), for the same measure as the unified "
              "one.", force, "texture", crossing="normals", label=ROUND8_LABEL)
    if not (CASE_ROOT / f"{ROUND8_COUETTE[10]}_sdf_normals" / "walls.obj").exists() or force:
        shutil.copyfile(CASE_ROOT / f"{couette_2d_case(10)}_sdf_normals" / "walls.obj",
                        CASE_ROOT / f"{ROUND8_COUETTE[10]}_sdf_normals" / "walls.obj")
    # --- section 5 (3-D, rule 6's poisson walls): the local wall volume from denser area samples, dx / 16 and dx / 32
    # (dx / 8 is round 7's *_wall_volume_ab_s8); from 16 on sigma at the samples is interpolated from exact nodes
    for source, levels in ((ROUND6_CUBE_N50, (16, 32)), ("hydrostatic_3d_hexagonal_prism_default", (32,))):
        for level in levels:
            local_volume_variant(source, f"{source}_wall_volume_ab_s{level}",
                                 f"{source} with the local wall volume, the wall's area from a jittered lattice of "
                                 f"dx / {level} in its layer's slab (wall_volume_samples {level}).", force, samples=level,
                                 label=ROUND8_LABEL + ", section 5")


def write_phase2_round7_wall_volume(force: bool) -> None:
    """Section 3 of round 7: the local wall volume (lattice_fill.wall_volume local with numerics.wall_crossing.
    wall_shift_volume wall) against the uniform one. 2-D (rule 7's structured walls): the circle in a box at rest, the
    turned cavity with the smooth lid; 3-D (rule 6's poisson walls, the area from the seeding's candidates): the turned
    N = 50 cube, the hexagonal prism at rest, the cylinders with end plates; a mesh's layers: the hexagon from a
    polyline (crossing normals), with the uniform and with the local volume."""
    from experiment.wall_crossing import mesh_shapes
    for source in ROUND7_VOLUME_2D + ROUND7_VOLUME_3D:
        local_volume_variant(source, f"{source}_wall_volume_ab",
                             f"{source} with the local wall volume (wall_volume local, wall_shift_volume wall).", force)
    for source in ROUND7_VOLUME_3D:
        # added: the area from a jittered lattice of dx / 8 in the layers' slabs (the seeding's candidates, about 8 per
        # wall, scatter the area by 23 % on a flat wall; dx / 8 by 4 %, the walls' own spread)
        local_volume_variant(source, f"{source}_wall_volume_ab_s8",
                             f"{source} with the local wall volume from denser area samples (wall_volume_samples 8; "
                             "added).", force, samples=8)
    # added: the prism with dx / 4 samples (scatter 7 %), between the candidates' 23 % (the run blows up) and 4 %
    local_volume_variant("hydrostatic_3d_hexagonal_prism_default", "hydrostatic_3d_hexagonal_prism_default_wall_volume_ab_s4",
                         "hydrostatic_3d_hexagonal_prism_default with the local wall volume from dx / 4 area samples "
                         "(wall_volume_samples 4; added).", force, samples=4)
    # the hexagon from a polyline with round 7's crossing (round 6's hydrostatic_2d_hexagon_mesh keeps crossing samples)
    mesh_case("hydrostatic_2d_hexagon_layered_structured", ROUND7_HEXAGON_MESH, ["{file: walls.obj}"],
              {"walls.obj": lambda: mesh_shapes.regular_polygon_2d(6, 0.5)},
              "B2 again: the regular hexagon at rest from a polyline alone, crossing normals (the uniform wall volume).",
              force, "region", crossing="normals", label=ROUND7_LABEL)
    local_volume_variant(ROUND7_HEXAGON_MESH, f"{ROUND7_HEXAGON_MESH}_wall_volume_ab",
                         f"{ROUND7_HEXAGON_MESH} with the local wall volume (a mesh's structured layers).", force)
    target = CASE_ROOT / f"{ROUND7_HEXAGON_MESH}_wall_volume_ab" / "walls.obj"
    if not target.exists() or force:
        vertices, elements, groups = mesh_shapes.regular_polygon_2d(6, 0.5)
        mesh_shapes.write_obj(target, vertices, elements, groups, 2)


if __name__ == "__main__":
    sys.exit(main())
