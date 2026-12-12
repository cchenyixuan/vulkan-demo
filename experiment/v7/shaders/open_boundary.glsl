// ============================================================================
// open_boundary.glsl - open surfaces (inlets and outlets) of a crossing case
// (claude/open_boundary_design.md). Included by open_sites.comp and
// open_particles.comp only; no other kernel knows about open surfaces.
//
// An open surface is a plane (point p, unit normal n out of the fluid). On it
// lies a lattice of SITES of one particle spacing; beyond it, every site holds
// a column of OPEN_NODE_LAYERS NODES at the depths (m + 1 - f) l, m = 0, 1, ..,
// with the site's phase f in [0, 1) and the columns' spacing l (OPEN_NORMAL_SPACING). The nodes are pool particles of the
// material group OPEN_NODE_GROUP, whose kind is MATERIAL_INLET: predict and
// force skip them, the fused pass does not write their density, and every
// fluid particle reads them as neighbours (position, velocity, density,
// pressure). The phase follows the site's normal speed, d f / d t = v_n / l:
//   inflow   f reaches 1: the first node has reached the plane; a fluid
//            particle is born there and the column steps back by one node;
//   outflow  a fluid particle that crosses the plane is deleted; the column
//            puts its first node where the particle was (a "locked" surface)
//            or steps forward by one node when f reaches 0.
// The far end of a column gains or loses a node at a depth >= h, outside every
// fluid particle's support.
//
// Node values, from a one-sided fit of the fluid at the site (open_sites.comp):
//   velocity surface   velocity = the given profile at the site; pressure =
//                      the fluid's pressure extended linearly along the normal
//   pressure surface   pressure = the line through the given value at the
//                      plane with the fluid's slope; velocity = the fluid's
//                      Shepard mean at the site (no change along the normal)
// ============================================================================

#ifndef SPH_OPEN_BOUNDARY_GLSL_INCLUDED
#define SPH_OPEN_BOUNDARY_GLSL_INCLUDED

layout(constant_id = 190) const uint  OPEN_SURFACE_COUNT = 0u;
layout(constant_id = 191) const uint  OPEN_SITE_COUNT    = 0u;
layout(constant_id = 192) const uint  OPEN_NODE_LAYERS   = 5u;     // h / dx + 1
layout(constant_id = 193) const uint  OPEN_NODE_GROUP    = 0u;     // material group of the nodes (kind INLET)
layout(constant_id = 194) const uint  OPEN_FLUID_GROUP   = 0u;     // material group of a born fluid particle
layout(constant_id = 195) const float OPEN_PARTICLE_MASS = 0.0;    // mass of a born particle and of a node
layout(constant_id = 196) const float OPEN_SPACING       = 0.0;    // dx: the spacing of the sites on the plane
// open_particles.comp: 0 = delete the fluid particles beyond a plane, 1 = move the nodes and set their values
layout(constant_id = 197) const uint  OPEN_PARTICLE_PASS = 0u;
// the spacing of a column's nodes along the normal: 1 / (the fluid's number density x dx^(d - 1)), so that a column
// carries the fluid's number of particles per volume (dx on a lattice fill; the flush fills differ by a fraction)
layout(constant_id = 198) const float OPEN_NORMAL_SPACING = 0.0;

// open_sites.comp: 0 = the fit's sums of one neighbour voxel of a site, 1 = the site
layout(constant_id = 199) const uint  OPEN_SITE_PASS = 1u;
const uint OPEN_SITE_VOXELS = 27u;       // the neighbour voxels of a site's voxel (3 x 3 x 3; 2-D: 9 of them empty)

const float OPEN_KIND_VELOCITY = 0.0;
const float OPEN_KIND_PRESSURE = 1.0;
const uint  OPEN_FLAG_LOCKED   = 1u;     // a pressure surface's column follows the deleted particles
const uint  OPEN_FLAG_RAMP_OSCILLATION = 2u;   // a velocity surface: the ramp raises the harmonic only, not the mean

struct OpenSurface {
    vec4  point_kind;        // xyz = p, w = OPEN_KIND_*
    vec4  normal_pressure;   // xyz = n (out of the fluid), w = the given pressure p_out
    vec4  first_tangent;     // xyz = e1, w = the coordinate along e1 of the first site
    vec4  second_tangent;    // xyz = e2, w = the coordinate along e2 of the first site (2-D: e2 = z, one row)
    uvec4 grid;              // sites along e1, sites along e2, index of the first site, OPEN_FLAG_*
    vec4  time;              // ramp length in steps, period in steps (0 = steady), step offset (a resumed run),
                             // rate K of the outlet's relaxation to p_out in 1 / time (0 = the given value itself)
};

struct OpenSite {
    vec4 flow;               // normal speed into the fluid: mean, cosine part, sine part; w = 1 (a site) or 0 (none)
    vec4 spin;               // xyz = the given micro-rotation at the full mean flow (micropolar), w unused
};

struct OpenSiteState {
    vec4 phase;              // x = f, y = f before this step's update, z = 1 once the column's nodes exist,
                             // w = 1 + the depth of a fluid particle deleted this step (0 = none)
    vec4 pressure;           // x = the pressure at the plane P_0, y = its slope d p / d s into the fluid,
                             // z = the boundary pressure p_b of the site, w = the normal speed of the last step
    vec4 velocity;           // xyz = the node velocity u_c
    vec4 spin;               // xyz = the node micro-rotation w_c (micropolar)
};

layout(std430, set = 0, binding = 22) buffer OpenSurfaceBuffer {
    OpenSurface open_surfaces[];
};

layout(std430, set = 0, binding = 23) buffer OpenSiteBuffer {
    OpenSite open_sites[];
};

layout(std430, set = 0, binding = 24) buffer OpenSiteStateBuffer {
    OpenSiteState open_site_state[];
};

layout(std430, set = 0, binding = 26) buffer OpenSiteSumBuffer {
    // per site and neighbour voxel three vec4, written by pass 0 of open_sites.comp and added by its pass 1:
    // (sum w, sum w s, sum w s^2, sum w p), (sum w s p, sum w v), (sum w w_micro, 0); w = W(|x - x_site|), s = the
    // distance from the plane into the fluid
    vec4 open_site_sums[];
};

layout(std430, set = 0, binding = 25) buffer OpenCounterBuffer {
    // per surface four counters: [4 k] fluid particles born, [4 k + 1] fluid particles deleted, [4 k + 2] nodes
    // created, [4 k + 3] births or nodes that found no pool slot or no room in their voxel's list
    uint open_counters[];
};

// The site of a position on surface `surface`: its index (false when the foot point lies outside the site
// lattice) and the depth of the position beyond the plane (negative inside the fluid).
bool open_site_index(uint surface, vec3 position, out uint site, out float depth) {
    OpenSurface open_surface = open_surfaces[surface];
    vec3 offset = position - open_surface.point_kind.xyz;
    depth = dot(offset, open_surface.normal_pressure.xyz);
    int first_index = int(floor((dot(offset, open_surface.first_tangent.xyz) - open_surface.first_tangent.w)
                                / OPEN_SPACING + 0.5));
    int second_index = int(floor((dot(offset, open_surface.second_tangent.xyz) - open_surface.second_tangent.w)
                                 / OPEN_SPACING + 0.5));
    site = 0u;
    if (first_index < 0 || first_index >= int(open_surface.grid.x)
            || second_index < 0 || second_index >= int(open_surface.grid.y)) {
        return false;
    }
    site = open_surface.grid.z + uint(first_index) * open_surface.grid.y + uint(second_index);
    return true;
}

const uint OPEN_SITE_NONE = 0xFFFFFFFFu;

// The site whose flow decides what happens to a fluid particle that crosses the plane in the cell of site `site` of
// surface `surface`: the site itself if it has a column, else the first of its four neighbours in the lattice that
// has one, else none (a cell outside the lumen whose neighbours are outside too).
uint open_return_site(uint surface, uint site) {
    if (open_sites[site].flow.w != 0.0) return site;
    OpenSurface open_surface = open_surfaces[surface];
    uint local = site - open_surface.grid.z;
    int first_index = int(local / open_surface.grid.y);
    int second_index = int(local % open_surface.grid.y);
    const ivec2 steps[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    for (int step_index = 0; step_index < 4; step_index++) {
        int first_neighbor = first_index + steps[step_index].x;
        int second_neighbor = second_index + steps[step_index].y;
        if (first_neighbor < 0 || first_neighbor >= int(open_surface.grid.x)
                || second_neighbor < 0 || second_neighbor >= int(open_surface.grid.y)) continue;
        uint neighbor_site = open_surface.grid.z + uint(first_neighbor) * open_surface.grid.y + uint(second_neighbor);
        if (open_sites[neighbor_site].flow.w != 0.0) return neighbor_site;
    }
    return OPEN_SITE_NONE;
}

// The position on the plane of site `site` of surface `surface`.
vec3 open_site_position(uint surface, uint site) {
    OpenSurface open_surface = open_surfaces[surface];
    uint local = site - open_surface.grid.z;
    float first_coordinate = open_surface.first_tangent.w + float(local / open_surface.grid.y) * OPEN_SPACING;
    float second_coordinate = open_surface.second_tangent.w + float(local % open_surface.grid.y) * OPEN_SPACING;
    return open_surface.point_kind.xyz + first_coordinate * open_surface.first_tangent.xyz
         + second_coordinate * open_surface.second_tangent.xyz;
}

// The stored density (density_pressure.x) of the fluid group at the pressure `pressure`: the inverse of the Tait law,
// rho = rho0 (1 + p / B)^(1 / gamma), with the difference from rho0 by its series (three terms; |p / B| < 0.2), so the
// delta storage loses no digits.
float open_stored_density(float pressure) {
    MaterialParameters fluid = material_parameters[OPEN_FLUID_GROUP];
    float exponent = 1.0 / POWER_PARAMETER;
    float ratio = clamp(pressure / fluid.eos_constant, -0.2, 0.2);
    float excess = exponent * ratio * (1.0 + 0.5 * (exponent - 1.0) * ratio
                                       * (1.0 + (exponent - 2.0) * ratio / 3.0));
    return stored_rest_density(fluid.rest_density) + fluid.rest_density * excess;
}

uint open_voxel_of(vec3 position, out bool inside_grid) {
    ivec3 coord = ivec3(floor((position - vec3(OWN_ORIGIN_X, OWN_ORIGIN_Y, OWN_ORIGIN_Z)) / SMOOTHING_LENGTH));
    inside_grid = in_own_grid(coord);
    return inside_grid ? own_voxel_id_of(coord) : 0u;
}

#endif  // SPH_OPEN_BOUNDARY_GLSL_INCLUDED
