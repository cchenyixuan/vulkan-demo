"""
mesh_lattice_walls.py - TEST (general geometry phase 2, round 11, section 4): run a tool with the walls of a mesh's
region taken from the FILL LATTICE, not seeded at random and not relaxed: the layered generator's own lattice seeding
(wall_layers_v7.layered_walls, seeding lattice: every lattice point behind the wall goes to the layer of its depth and
is projected onto it; points closer than 0.25 dx to an earlier one are dropped) with the relaxation skipped. No setting
of a case gives this for a mesh (a mesh's region is refused layer_seeding lattice, and every seeding but the 2-D
structured one is relaxed), so this wrapper swaps wall_mesh_v7.mesh_lattice_fill for the call; everything else is the
case's and the solver's (the flush fluid, its alignment to the lattice and its relaxation, the texture, the unified
crossing's planes of the walls).

For an axis-aligned geometry whose walls lie half a spacing from the lattice points, a lattice point behind a flat face
is already at a depth (k + 1/2) dx: the walls are straight rows of the lattice there, and so are the walls inside a
convex solid (a block: its layers are smaller blocks). Only behind an edge or a corner of the fluid's region where the
fluid angle is below 180 degrees (the outer edges of a box) the layers are round, and the lattice points there are
moved onto them (the pair geometry needs every wall on its layer).

The solver's defaults are untouched; nothing imports this module.

    python -m experiment.wall_crossing.mesh_lattice_walls experiment.wall_crossing.hydrostatic run --case ... --name ...
    python -m experiment.wall_crossing.mesh_lattice_walls experiment.wall_crossing.geometry_p2_round11 lattice-check
"""
import pathlib
import runpy
import sys

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def lattice_walls_fill(geometry, spacing: float, support: float, lower, upper):
    """wall_mesh_v7.mesh_lattice_fill with the walls from the fill lattice, unrelaxed (see the module comment)."""
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    from experiment.v7.utils import wall_layers_v7
    from experiment.v7.utils.wall_mesh_v7 import MeshRegion
    fill = geometry.lattice_fill
    rotation = geometry_module.rotation_matrix(fill.rotation_degrees, fill.rotation_axis)
    points = geometry_module.lattice_points(spacing, fill.origin, rotation, lower, upper, geometry.dimension)
    region = MeshRegion(geometry, lower, upper, support, spacing)
    sigma = region.sigma(points)
    fluid = sigma > region.tolerance
    original = wall_layers_v7._relax_layers

    def no_relaxation(region_, record, depths, max_iterations, log) -> None:
        record.converged = True

    wall_layers_v7._relax_layers = no_relaxation
    try:
        walls = wall_layers_v7.layered_walls(region, points, sigma, "round", log=geometry_module.LAYERED_LOG,
                                             seeding="lattice", rotation=rotation, relaxation="joint")
    finally:
        wall_layers_v7._relax_layers = original
    # as mesh_lattice_fill: one more projection puts every wall on its layer
    walls.positions = region.project_to_layer(walls.positions,
                                              wall_layers_v7.layer_depths(spacing, support)[walls.layers], "round")
    empty = ~fluid & (sigma >= -region.tolerance)
    return geometry_module.FilledLattice(fluid_positions=points[fluid], wall_positions=walls.positions,
                                         empty_count=int(empty.sum()), empty_positions=points[empty],
                                         spacing=float(spacing), layered=walls)


def install() -> None:
    from experiment.v7.utils import wall_mesh_v7
    wall_mesh_v7.mesh_lattice_fill = lattice_walls_fill
    print("[mesh_lattice_walls] TEST: a mesh's region takes its walls from the fill lattice, unrelaxed (not the "
          "poisson-seeded, relaxed layers)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    module = sys.argv[1]
    install()
    sys.argv = [module.rsplit(".", 1)[-1]] + sys.argv[2:]
    runpy.run_module(module, run_name="__main__")
