// ============================================================================
// wall_boundary.glsl - the wall boundary option (E37). Included by density.comp,
// force.comp and wall_extrapolate.comp only, after common.glsl / helpers.glsl,
// so the other modules' SPIR-V does not change.
//
// WALL_BOUNDARY (spec const 100) = case.yaml numerics.wall_boundary:
//   0 = simple (default): the v6 walls. A wall particle integrates its density
//       from its fluid neighbours (density.comp skips wall-wall pairs), stores
//       rho0 and the pressure EOS(rho0 + dt * drho/dt); force uses its stored
//       velocity (0, or the lid speed) in the viscous term.
//   1 = adami: the wall pressure and no-slip condition of Adami, Hu & Adams
//       (2012), walls storing rho0 (E36's adami_rho0 = WALL_BC 3 of the
//       v7-wall-bc branch). wall_extrapolate.comp, after density and before
//       every force, sets each wall particle's pressure to the Shepard average
//       of its fluid neighbours' pressure (+ the body-force term), keeps its
//       stored density at rho0 and writes a dummy velocity 2 u_w - (Shepard
//       average of the fluid velocity), which force uses for wall neighbours in
//       the viscous term. Walls do not integrate density. Continuity, delta
//       term, KCG and the wall volume see rho0 and the wall's stored,
//       prescribed velocity, as with simple.
//       E40: on a slab with a peer the wall pass is split like density (an
//       interior pass in phase B, a band pass in phase C that also computes
//       the inner ghost column's walls as self from a three-layer ghost); the
//       transport still carries no wall_dummy_velocity. See
//       wall_extrapolate.comp and partition_v7 (GHOST_LAYERS = 3).
//   2 = crossing: the crossing-fraction walls, in the WALL_CROSSING compile
//       variants only: see the section at the end of this file. The wall
//       particles are not in the particle pool (plan C): a static wall store
//       holds them, and the fused pass and force meet them in a second segment
//       of their neighbour loop.
// ============================================================================

layout(constant_id = 100) const uint WALL_BOUNDARY = 0u;
const uint WALL_BOUNDARY_SIMPLE = 0u;
const uint WALL_BOUNDARY_ADAMI  = 1u;
// adami: walls skip the density pass and take (rho0, p_w) from the wall pass; a wall neighbour's viscous
// velocity is its dummy velocity
const bool WALL_ADAMI = (WALL_BOUNDARY == WALL_BOUNDARY_ADAMI);

layout(std430, set = 0, binding = 10) buffer WallDummyVelocityBuffer {
    // adami: per wall particle, written by wall_extrapolate.comp every step before force reads it:
    // (u_dummy = 2 u_w - u~_w, Sigma_f W_wf). Fluid slots are never written. Transient: defrag does not permute
    // it (it is recomputed before every read); not part of the restart state. simple: a 16-byte stub, never read.
    vec4 wall_dummy_velocity[];
};

#ifdef WALL_CROSSING
// ============================================================================
// WALL_BOUNDARY = 2 = crossing (case.yaml numerics.wall_boundary: crossing;
// plan C, the static wall store, branch v7-crossing-wall-store). Compiled only
// into the WALL_CROSSING variants (compile_shaders_v7.py:
// correction_density_wall_crossing.comp.spv, force_wall_crossing.comp.spv), so
// every other module, and the plain builds of correction_density.comp /
// force.comp that simple and adami run, keep their bytes.
//
// The particle pool holds the fluid only. The wall particles live in a static
// wall store (utils/wall_store_v7.py): one 32-byte record per wall particle
// (position, volume, the planes it lies behind, body, wall material), sorted by
// voxel, with the voxel offsets, a plane table, a body table and a wall
// material table (the boundary rules). Both passes run two segments for a
// particle i near a wall:
//   - the fluid segment: the 3^d voxels' pool neighbours, the plain code (the
//     correction matrix after it is A_f, over the fluid only; force also sums
//     g_f = sum_fluid V_j (p_j - p_i) grad W_ij);
//   - between the segments: the one-sided gradients, G = A_f^-1 g_f(rho) in the
//     fused pass (A_f^-1 stored for force), G_p = A_f^-1 g_f(p) in force;
//   - the wall segment: the 3^d voxels' wall records; every wall neighbour j
//     gets its values from the ONE rule (wall_crossing_rule_scalar_difference /
//     _velocity_difference) and enters the same pair terms as a fluid
//     neighbour (correction matrix, kernel sum, continuity + density diffusion;
//     pressure (TIC), viscosity, shifting).
//
// The rule, for a field f (the wall material table gives lambda, gamma, w):
//     f_j - f_i = lambda (1 + d/phi) (f_w - f_i)
//               + (1 - lambda) (gamma G_f . (r_j' - r_i) + w q . (r_j - r_j'))
// i.e. f_j = alpha f_i + beta f_w + gamma G_f . (r_j' - r_i) + q . (r_j - r_j')
// with lambda = 1 (prescribed value): alpha = -d/phi, beta = 1 + d/phi,
// gamma = q = 0; lambda = 0 (prescribed normal derivative): alpha = 1, beta = 0.
// d/phi = the pair's depth ratio, r_j' = r_j reflected in every plane j lies
// behind (wall_crossing_pair_geometry). The velocity splits into its normal
// and tangential components (normal = the crossed plane's), each with its own
// lambda (prescribed value, f_w = v_w; lambda = 0 gives v_j = v_i). The fields:
//   velocity, continuity equation (row 0) and viscous term (row 1): v_w of the
//     wall's body, v_w = V_b + omega_b x (r_j - c_b);
//   pressure (row 2): G_f = G_p, q = rho_i (g - a_w);
//   density (row 3): G_f = G, q = rho_i (g - a_w) / c^2(rho_i), c^2 = dp/drho of
//     the Tait EOS at rho_i.
// Table rows (wall_store_v7.rule_table): "default" = prescribed value for both
// velocities, prescribed normal derivative for pressure and density (the
// particle-pool version's default scheme); "continuity_normal" = the
// continuity equation's tangential velocity v_j = v_i.
// ============================================================================
const uint WALL_BOUNDARY_CROSSING = 2u;
const bool WALL_CROSSING_ACTIVE = (WALL_BOUNDARY == WALL_BOUNDARY_CROSSING);

// lower bound of phi = numerics.wall_crossing.distance_floor_factor (default 0.25) x the particle spacing
layout(constant_id = 121) const float WALL_CROSSING_DISTANCE_FLOOR = 0.001;
// numerics.volume_constraint.enabled (off by default; utils/volume_constraint_v7.py): the constraint on the
// fluid's total volume in a closed container. The host takes theta = (V_now - V_target) / V_target, V = the sum of
// m_i / rho_i over the fluid particles, every update interval and writes rate = theta / relaxation_time to
// volume_constraint_state.x; the fused pass adds rho_i * rate to every fluid particle's density rate. One relative
// rate for all of them: it moves the level of the pressure and makes no gradient.
layout(constant_id = 130) const uint  WALL_CROSSING_VOLUME_CONSTRAINT_ENABLED = 0u;
const bool WALL_CROSSING_VOLUME_CONSTRAINT = WALL_CROSSING_ACTIVE && (WALL_CROSSING_VOLUME_CONSTRAINT_ENABLED != 0u);
// the dispatch class of a pipeline (numerics.wall_crossing.split_dispatch):
//   0 = every particle of the dispatch, the near-wall flag decides whether the wall segment runs (organisation (A);
//       also (B)'s phase C band pipeline in band mode 1, and the bootstrap's pipelines);
//   1 = (B)'s interior pipeline: the particles of the voxels that are not near a wall; no wall segment compiled in;
//   2 = (B)'s near-wall pipeline: the particles of the near-wall voxels.
layout(constant_id = 131) const uint WALL_CROSSING_DISPATCH_CLASS = 0u;
const uint WALL_CROSSING_DISPATCH_EVERY_PARTICLE = 0u;
const uint WALL_CROSSING_DISPATCH_INTERIOR       = 1u;
const uint WALL_CROSSING_DISPATCH_NEAR_WALL      = 2u;
const bool WALL_CROSSING_WALL_SEGMENT_COMPILED =
    WALL_CROSSING_ACTIVE && (WALL_CROSSING_DISPATCH_CLASS != WALL_CROSSING_DISPATCH_INTERIOR);

layout(std430, set = 0, binding = 12) buffer WallCrossingFluidInverseBuffer {
    // per fluid particle near a wall, A_f^-1 (symmetric, the packing of correction_inverse) and a validity flag:
    //   [pid * 2]     = (m00, m11, m22, m01)
    //   [pid * 2 + 1] = (m02, m12, 0, valid)     valid = 1, or 0 when the inversion fell back (then G = G_p = 0)
    // Written by the fused pass between its segments, read by force of the same step for the particle itself
    // only. Transient: defrag does not permute it, the transport does not carry it, it is not part of the restart
    // state.
    vec4 wall_crossing_fluid_inverse[];
};

layout(std430, set = 0, binding = 15) buffer VolumeConstraintStateBuffer {
    // (rate in 1 / time, theta, 0, 0): written by the host at an update of the volume constraint, zero until the
    // first one. Read by the fused pass only with WALL_CROSSING_VOLUME_CONSTRAINT; not permuted by defrag, not
    // carried by the transport (every slab's host writes the same value).
    vec4 volume_constraint_state;
};

// ---- the static wall store (set 1 bindings 9-14; uploaded once per slab, never written by a kernel) ----
layout(std430, set = 1, binding = 9) buffer WallStoreNearWallVoxelBuffer {
    // per voxel id of the slab's extended grid: 1 iff a wall particle lies closer than h (+ h / 256) to its cube
    uint wall_store_near_wall_voxel_flag[];
};
layout(std430, set = 1, binding = 10) buffer WallStoreVoxelOffsetBuffer {
    // the wall records of voxel id v are [wall_voxel_offset[v], wall_voxel_offset[v + 1])
    uint wall_voxel_offset[];
};
struct WallParticle {
    vec4 position_volume;    // position, volume (m / rho of the particle-pool version)
    // xyz: the mirror displacement r_j - r_j' (fixed per wall particle: computed by the host in float32 exactly as the
    // shader did); w: the identity word's bits (floatBitsToUint): plane ids 3 x 6 bits (63 = none), body id 7 bits
    // (bits 18-24), wall material id 7 bits (bits 25-31)
#ifdef WALL_CROSSING_MESH_PLANES
    // phase 2 round 8 (the unified crossing): xyz = the wall's two planes as integers (the WALL_CROSSING_MESH_PLANES
    // section below), w = the identity word; the same 16 bytes
    uvec4 planes_identity;
#else
    vec4 mirror_identity;
#endif
};
layout(std430, set = 1, binding = 11) buffer WallStoreParticleBuffer {
    WallParticle wall_particles[];
};
layout(std430, set = 1, binding = 12) buffer WallStorePlaneBuffer {
    // plane p: [2 p] = (inward unit normal, 0), [2 p + 1] = (a point of the plane, 0)
    vec4 wall_planes[];
};
layout(std430, set = 1, binding = 13) buffer WallStoreBodyBuffer {
    // body b: [5 b] linear velocity, [5 b + 1] angular velocity, [5 b + 2] rotation centre, [5 b + 3] linear
    // acceleration, [5 b + 4] angular acceleration (xyz, 0)
    vec4 wall_bodies[];
};
layout(std430, set = 1, binding = 14) buffer WallStoreRuleBuffer {
    // wall material m: [4 m + WALL_CROSSING_RULE_*] (the rule of that field, see the section comment)
    vec4 wall_rules[];
};
const uint WALL_CROSSING_RULE_FIELDS              = 4u;
const uint WALL_CROSSING_RULE_CONTINUITY_VELOCITY = 0u;   // (lambda_normal, lambda_tangential, 0, 0)
const uint WALL_CROSSING_RULE_VISCOUS_VELOCITY    = 1u;   // (lambda_normal, lambda_tangential, 0, 0)
const uint WALL_CROSSING_RULE_PRESSURE            = 2u;   // (lambda, gamma, w, prescribed value)
const uint WALL_CROSSING_RULE_DENSITY             = 3u;   // (lambda, gamma, w, prescribed value)
const uint WALL_CROSSING_PLANE_ID_BITS = 6u;
const uint WALL_CROSSING_PLANE_ID_NONE = 63u;
const uint WALL_CROSSING_PLANE_ID_FIELD = 0x3FFFFu;     // the three plane ids
const uint WALL_CROSSING_BODY_ID_SHIFT = 18u;
const uint WALL_CROSSING_MATERIAL_ID_SHIFT = 25u;

uint wall_crossing_plane_ids(uint identity) { return identity & WALL_CROSSING_PLANE_ID_FIELD; }
uint wall_crossing_body_id(uint identity) { return (identity >> WALL_CROSSING_BODY_ID_SHIFT) & 127u; }
uint wall_crossing_material_id(uint identity) { return identity >> WALL_CROSSING_MATERIAL_ID_SHIFT; }

// The kind of rule of every field and operator, fixed at pipeline creation (wall_store report, section on the
// registers): 0 = prescribed value, 1 = prescribed normal derivative (gamma = w = 1: G_f and the body-force term q). The
// host takes them from the rule set's row of the wall material table (every wall of a case has the same rule set), so
// the compiler folds every lambda, gamma and w; only a prescribed value is still read from the table (wall_rules
// [..].w), and only by a value rule. A new kind of rule is one more value of these constants.
//   134 / 135 velocity in the continuity equation, normal / tangential component; 136 / 137 the viscous term's;
//   138 pressure; 139 density.
// WALL_CROSSING_REVERT_RULE_TYPES (debug build, V7_WALL_CROSSING_RULE_TYPES=table) reads lambda, gamma, w from the table.
layout(constant_id = 134) const uint WALL_CROSSING_RULE_TYPE_CONTINUITY_NORMAL     = 0u;
layout(constant_id = 135) const uint WALL_CROSSING_RULE_TYPE_CONTINUITY_TANGENTIAL = 0u;
layout(constant_id = 136) const uint WALL_CROSSING_RULE_TYPE_VISCOUS_NORMAL        = 0u;
layout(constant_id = 137) const uint WALL_CROSSING_RULE_TYPE_VISCOUS_TANGENTIAL    = 0u;
layout(constant_id = 138) const uint WALL_CROSSING_RULE_TYPE_PRESSURE              = 1u;
layout(constant_id = 139) const uint WALL_CROSSING_RULE_TYPE_DENSITY               = 1u;
const uint WALL_CROSSING_RULE_TYPE_VALUE      = 0u;
const uint WALL_CROSSING_RULE_TYPE_DERIVATIVE = 1u;
// The motion of the wall bodies, fixed at pipeline creation: 0 = every body at rest or translating at a constant
// velocity (v_w = V_b, a_w = 0: one read of the body table), 1 = general (the host passes 1 when a body rotates or
// accelerates). WALL_CROSSING_REVERT_BODY_MOTION (debug build, V7_WALL_CROSSING_BODY_MOTION=general) ignores it.
layout(constant_id = 140) const uint WALL_CROSSING_BODY_MOTION = 1u;
const uint WALL_CROSSING_BODY_MOTION_TRANSLATION = 0u;

// spec const 142 (claude/wall_store_report.md section 10.5): where the fused pass takes the wall pairs of S of a
// particle near a wall. 0 (the default since wall store round 4, 2-D and 3-D, simulator_v7
// WALL_CROSSING_WALL_RATE_LOOP_BY_DIMENSION): in the wall segment's loop, beside the wall pairs of the correction
// matrix; 1 (round 2's item S, the default until round 4; V7_WALL_CROSSING_WALL_RATE_LOOP=after_store): a loop of
// their own after the epilogue's store (wall_crossing_wall_rate_segment), so that the correction matrix and L_i are not
// held through the pair work. Either way S takes the same pairs in the same order. The DIAGNOSTIC summed density
// diffusion sums after the store.
#ifdef WALL_CROSSING_DIFFUSION_SUMMED
const bool WALL_CROSSING_WALL_RATE_AFTER_STORE = true;
#else
layout(constant_id = 142) const uint WALL_CROSSING_WALL_RATE_LOOP = 0u;
const bool WALL_CROSSING_WALL_RATE_AFTER_STORE = WALL_CROSSING_WALL_RATE_LOOP == 1u;
#endif

// ---- the general geometry (branch v7-crossing-general-geometry, claude/general_geometry_report.md) ----
// spec const 143: the wall geometry. 0 (default) = the axis-aligned box: the plane table, the code path every box case
// had before (wall_crossing_pair_geometry below, unchanged); 1 = the general geometry: the fluid region is the
// intersection of the fluid sides of analytic primitives (half-space, cylinder, sphere; fluid inside or outside), the
// plane table holds the primitive table (utils/wall_geometry_v7.py):
//     [2 k]     = (direction xyz, word)   direction: the half-space's normal into the fluid, the cylinder's unit axis
//     [2 k + 1] = (point xyz, radius)     a point of the plane / of the axis, the centre
//     word (floatBitsToUint): bits 0-1 kind (0 half-space, 1 cylinder, 2 sphere), bit 2 fluid outside, bits 8-14 body
// (a box's plane table, w = 0, reads as half-spaces of body 0). A wall record's plane ids are the primitives it lies
// outside of; its mirror displacement r_j - r_j' comes from its nearest boundary point x_j (r_j' = 2 x_j - r_j, or the
// nearest-point fallback r_j' = x_j), computed by the host; its body id is the body of the surface x_j lies on.
// Per pair (wall_crossing_general_pair_geometry; round 2 of the report, section 2): phi_k, d_k of every primitive k
// of j (wall_crossing_primitive_distances), k* = argmin of phi^_k / (phi^_k + d_k) with phi^_k = max(phi_k, floor),
// depth ratio d_k* / max(phi_k*, floor) with k*'s unclamped phi and d (on a half-space the box's d / max(phi, floor)),
// x_c = r_i + s* (r_j - r_i) with the clamped s*, n_c = k*'s normal at x_c; v_w of the body of k* at x_c (the host
// points a junction wall's primitive ids at copies that carry the record's body); a_w of the record's body at
// x_j = r_j - (r_j - r_j') / 2.
layout(constant_id = 143) const uint WALL_CROSSING_GEOMETRY = 0u;
#ifdef WALL_CROSSING_MESH
// phase 2, round 6 (triangle meshes; the WALL_CROSSING_MESH builds, <module>_mesh): 143 = 2 = the general geometry with
// the pair geometry taken from the signed-distance texture (wall_crossing_mesh_pair_geometry below); everything else
// of the general geometry (a_w at x_j, the gradient guard, the profiled bodies) stays as with 143 = 1
const bool WALL_CROSSING_GENERAL_GEOMETRY = (WALL_CROSSING_GEOMETRY >= 1u);
const bool WALL_CROSSING_MESH_GEOMETRY    = (WALL_CROSSING_GEOMETRY == 2u);
#else
const bool WALL_CROSSING_GENERAL_GEOMETRY = (WALL_CROSSING_GEOMETRY == 1u);
#endif
// spec const 144 (general geometry only): the gradient guard. Between the segments the fused pass estimates the
// condition of the fluid-only matrix, ||A_f||_F ||A_f^-1||_F over the active block (after the regularisation); above
// this limit it takes G = G_p = 0 as on a fallback of the inversion. 0 = off. The estimate is stored in the z of A_f^-1's
// second vec4 (wall_crossing_fluid_inverse), 0 on a determinant fallback.
layout(constant_id = 144) const float WALL_CROSSING_CONDITION_LIMIT = 0.0;
const uint WALL_CROSSING_PRIMITIVE_KIND_MASK   = 3u;
const uint WALL_CROSSING_PRIMITIVE_HALF_SPACE  = 0u;
const uint WALL_CROSSING_PRIMITIVE_CYLINDER    = 1u;
const uint WALL_CROSSING_PRIMITIVE_SPHERE      = 2u;
const uint WALL_CROSSING_PRIMITIVE_OUTSIDE_BIT = 4u;
const uint WALL_CROSSING_PRIMITIVE_BODY_SHIFT  = 8u;
// Round 2, section 6: what the case uses, fixed at pipeline creation (simulator_v7 sets both from the slab's wall
// store; the defaults keep everything): spec const 146 = the primitive kinds present (bit 0 half-space, bit 1 cylinder,
// bit 2 sphere), spec const 147 = the most primitives a wall record holds (1 to 3). A kind that is absent leaves its
// code out (with one kind the kind test is a constant), and the loop over a wall's primitives stops at 147.
layout(constant_id = 146) const uint WALL_CROSSING_PRIMITIVE_KINDS = 7u;
layout(constant_id = 147) const uint WALL_CROSSING_PRIMITIVES_PER_WALL = 3u;
// spec const 148 (round 2, section 4): 1 = v_w of the crossed primitive k*'s body (junction_rule crossed, round 1's
// brief), 0 (the default) = of the record's body (junction_rule stationary; the same body, see wall_crossing_pair_geometry)
layout(constant_id = 148) const uint WALL_CROSSING_VELOCITY_BODY = 0u;
const bool WALL_CROSSING_VELOCITY_OF_CROSSED_BODY = (WALL_CROSSING_VELOCITY_BODY == 1u);
const bool WALL_CROSSING_HAS_HALF_SPACES = (WALL_CROSSING_PRIMITIVE_KINDS & 1u) != 0u;
const bool WALL_CROSSING_HAS_CYLINDERS   = (WALL_CROSSING_PRIMITIVE_KINDS & 2u) != 0u;
const bool WALL_CROSSING_HAS_SPHERES     = (WALL_CROSSING_PRIMITIVE_KINDS & 4u) != 0u;

// Round 2, section 6: the primitive table in shared memory. Spec const 149 = 2 x the rows of the primitive table (the
// primitives and the junction copies); 0 (the default) = every pair reads the storage buffer (wall_planes). With 149 > 0
// a pipeline that compiles the wall segment copies the table into shared memory at the start of its invocation group
// (wall_crossing_load_primitive_cache, before any return), and every pair reads it there.
layout(constant_id = 149) const uint WALL_CROSSING_PRIMITIVE_ROWS = 0u;
shared vec4 wall_crossing_primitive_cache[WALL_CROSSING_PRIMITIVE_ROWS + 1u];

vec4 wall_crossing_primitive_row(uint row) {
    if (WALL_CROSSING_PRIMITIVE_ROWS > 0u) return wall_crossing_primitive_cache[row];
    return wall_planes[row];
}

// the copy into shared memory: called at the top of main by every invocation of the group (uniform control flow)
void wall_crossing_load_primitive_cache() {
    if (!WALL_CROSSING_GENERAL_GEOMETRY || !WALL_CROSSING_WALL_SEGMENT_COMPILED || WALL_CROSSING_PRIMITIVE_ROWS == 0u) {
        return;
    }
    for (uint row = gl_LocalInvocationIndex; row < WALL_CROSSING_PRIMITIVE_ROWS; row += WORKGROUP_SIZE) {
        wall_crossing_primitive_cache[row] = wall_planes[row];
    }
    barrier();
}

// the kind of a primitive from its word; a constant when the case has one kind only
uint wall_crossing_primitive_kind(uint word) {
    if (!WALL_CROSSING_HAS_CYLINDERS && !WALL_CROSSING_HAS_SPHERES) return WALL_CROSSING_PRIMITIVE_HALF_SPACE;
    if (!WALL_CROSSING_HAS_HALF_SPACES && !WALL_CROSSING_HAS_SPHERES) return WALL_CROSSING_PRIMITIVE_CYLINDER;
    if (!WALL_CROSSING_HAS_HALF_SPACES && !WALL_CROSSING_HAS_CYLINDERS) return WALL_CROSSING_PRIMITIVE_SPHERE;
    return word & WALL_CROSSING_PRIMITIVE_KIND_MASK;
}
// a curved primitive (cylinder or sphere): is it a cylinder (its axis component removed)?
bool wall_crossing_curved_is_cylinder(uint kind) {
    if (!WALL_CROSSING_HAS_SPHERES) return true;
    if (!WALL_CROSSING_HAS_CYLINDERS) return false;
    return kind == WALL_CROSSING_PRIMITIVE_CYLINDER;
}

// the last condition estimate of wall_crossing_invert_fluid_matrix (general geometry)
float wall_crossing_condition_estimate = 0.0;

// s_k in [0, 1]: where the segment r_i -> r_j (segment = r_j - r_i) leaves the fluid side of one primitive.
//   half-space: phi = n . (r_i - p) clamped at 0, d = n . (p - r_j), s = phi / (phi + d);
//   cylinder / sphere: |w0 + s we|^2 = R^2 (w = the part perpendicular to the axis; the whole vector for a sphere),
//     a s^2 + 2 b s + c = 0 with a = we.we, b = w0.we, c = w0.w0 - R^2: the fluid inside (c < 0) leaves at the larger
//     root, the fluid outside (c > 0) at the entry, the smaller root; each in the form without cancellation. A fluid
//     particle already on the other side (c of the wrong sign) gets s = 0, as phi is clamped on a half-space.
float wall_crossing_primitive_exit(vec4 direction_word, vec4 point_radius, vec3 fluid_position, vec3 segment,
                                   vec3 wall_position) {
    uint word = floatBitsToUint(direction_word.w);
    if ((word & WALL_CROSSING_PRIMITIVE_KIND_MASK) == WALL_CROSSING_PRIMITIVE_HALF_SPACE) {
        float depth = dot(direction_word.xyz, point_radius.xyz - wall_position);
        float inward_distance = max(dot(direction_word.xyz, fluid_position - point_radius.xyz), 0.0);
        return inward_distance / (inward_distance + depth);
    }
    vec3 relative = fluid_position - point_radius.xyz;
    vec3 along = segment;
    if ((word & WALL_CROSSING_PRIMITIVE_KIND_MASK) == WALL_CROSSING_PRIMITIVE_CYLINDER) {
        relative -= dot(relative, direction_word.xyz) * direction_word.xyz;
        along    -= dot(along, direction_word.xyz) * direction_word.xyz;
    }
    float quadratic = dot(along, along);
    float linear    = dot(relative, along);
    float constant  = dot(relative, relative) - point_radius.w * point_radius.w;
    float root      = sqrt(max(linear * linear - quadratic * constant, 0.0));
    float crossing;
    if ((word & WALL_CROSSING_PRIMITIVE_OUTSIDE_BIT) == 0u) {
        crossing = (constant >= 0.0) ? 0.0
                 : ((linear >= 0.0) ? (-constant / (linear + root)) : ((root - linear) / quadratic));
    } else {
        crossing = (constant <= 0.0) ? 0.0 : ((linear < 0.0) ? (constant / (root - linear)) : 1.0);
    }
    return clamp(crossing, 0.0, 1.0);
}

// the unit normal into the fluid of a primitive at a point of its surface
vec3 wall_crossing_primitive_normal(vec4 direction_word, vec4 point_radius, vec3 surface_point) {
    uint word = floatBitsToUint(direction_word.w);
    uint kind = wall_crossing_primitive_kind(word);
    if (kind == WALL_CROSSING_PRIMITIVE_HALF_SPACE) {
        return direction_word.xyz;
    }
    vec3 radial = surface_point - point_radius.xyz;
    if (wall_crossing_curved_is_cylinder(kind)) {
        radial -= dot(radial, direction_word.xyz) * direction_word.xyz;
    }
    radial *= inversesqrt(max(dot(radial, radial), 1e-30));       // (a point on the axis gives 0, not NaN)
    return ((word & WALL_CROSSING_PRIMITIVE_OUTSIDE_BIT) != 0u) ? radial : -radial;
}

// Round 2 (claude/general_geometry_report.md, round 2 section 2): phi_k and d_k of one primitive k of the wall j for
// the segment r_i -> r_j (segment = r_j - r_i):
//   half-space: phi = n . (r_i - p), d = n . (p - r_j)  (the box's phi and d);
//   cylinder / sphere, r_i on the fluid side and the segment leaving the fluid side within [0, 1] (a real root): s_k
//     as in wall_crossing_primitive_exit, L_n = |(r_j - r_i) . n(x_k)| at x_k = r_i + s_k (r_j - r_i),
//     phi = s_k L_n, d = (1 - s_k) L_n;
//   cylinder / sphere otherwise (r_i already on the solid side, or no root in [0, 1]): phi = sigma_k(r_i) (negative
//     on the solid side), d = -sigma_k(r_j) (> 0 for a wall outside k).
// sigma_k(x) = R - |w| with the fluid inside, |w| - R with the fluid outside (w: x - centre, the part perpendicular to
// the axis for a cylinder).
void wall_crossing_primitive_distances(vec4 direction_word, vec4 point_radius, vec3 fluid_position, vec3 segment,
                                       out float phi, out float depth) {
    uint word = floatBitsToUint(direction_word.w);
    uint kind = wall_crossing_primitive_kind(word);
    if (kind == WALL_CROSSING_PRIMITIVE_HALF_SPACE) {
        phi   = dot(direction_word.xyz, fluid_position - point_radius.xyz);
        depth = dot(direction_word.xyz, point_radius.xyz - (fluid_position + segment));
        return;
    }
    vec3 relative = fluid_position - point_radius.xyz;
    vec3 along = segment;
    if (wall_crossing_curved_is_cylinder(kind)) {
        relative -= dot(relative, direction_word.xyz) * direction_word.xyz;
        along    -= dot(along, direction_word.xyz) * direction_word.xyz;
    }
    float radius    = point_radius.w;
    float quadratic = dot(along, along);
    float linear    = dot(relative, along);
    float constant  = dot(relative, relative) - radius * radius;
    float discriminant = linear * linear - quadratic * constant;
    float root      = sqrt(max(discriminant, 0.0));
    bool  fluid_outside = (word & WALL_CROSSING_PRIMITIVE_OUTSIDE_BIT) != 0u;
    float side      = fluid_outside ? 1.0 : -1.0;               // sigma = side (|w| - R)
    float crossing  = 2.0;                                      // > 1: no crossing in [0, 1]
    if (!fluid_outside) {
        if (constant < 0.0) {                                   // r_i inside: the exit root, always real
            crossing = (linear >= 0.0) ? (-constant / (linear + root)) : ((root - linear) / quadratic);
        }
    } else if (constant > 0.0 && linear < 0.0 && discriminant >= 0.0) {
        crossing = constant / (root - linear);                  // r_i outside: the entry (smaller) root
    }
    if (crossing <= 1.0) {
        vec3 radial = relative + crossing * along;              // x_k - centre, perpendicular to the axis
        float normal_length = abs(dot(along, radial)) * inversesqrt(max(dot(radial, radial), 1e-30));   // L_n
        phi   = crossing * normal_length;
        depth = (1.0 - crossing) * normal_length;
        return;
    }
    vec3 wall_relative = relative + along;                      // r_j - centre, perpendicular to the axis
    phi   = side * (length(relative) - radius);                 // sigma_k(r_i)
    depth = -side * (length(wall_relative) - radius);           // -sigma_k(r_j)
}

// Round 2, section 2: the pair counters of the general geometry (spec const 145 = 1; diagnostic). Every call of
// wall_crossing_general_pair_geometry adds, and both the fused pass and force call it, so a step counts each wall pair
// twice (since 7f00442; be8ab10 flushed the fused pass's counts only; round 4): [0] the wall pairs whose crossed
// primitive k* has phi < 0 (r_i on its solid side), [1] those with
// phi < the distance floor (the coefficient 1 + d / floor: the floor binds), [2] the largest coefficient 1 + d / max(phi,
// floor) (floatBitsToUint, atomicMax: positive floats order as their bits), [3] the pairs counted. The host reads and
// zeroes them (simulator_v7.readback_wall_crossing_pair_counters). Atomics per pair (a diagnostic): module-scope counters
// in private variables raised the box path's near-wall registers from 56 to 64 although the box never runs them.
layout(constant_id = 145) const uint WALL_CROSSING_PAIR_COUNTERS = 0u;
const bool WALL_CROSSING_COUNT_PAIRS = WALL_CROSSING_GENERAL_GEOMETRY && (WALL_CROSSING_PAIR_COUNTERS != 0u);
layout(std430, set = 3, binding = 13) buffer WallCrossingPairCounterBuffer {
    uint wall_crossing_pair_counter_words[4];
};

// the general geometry's pair geometry (see the section comment; round 2, section 2): for every primitive k of j,
// phi_k and d_k (wall_crossing_primitive_distances) and the selection parameter s_k = phi^_k / (phi^_k + d_k),
// phi^_k = max(phi_k, floor), d_k taken >= 0; k* = the smallest s_k (the first on a tie), s* = its s_k. The coefficient
// takes k*'s unclamped phi and d: depth ratio = d / max(phi, floor) (on a half-space the box's formula, word for word;
// at most h / floor). x_c = r_i + s* (r_j - r_i) with the clamped s*; n_c = k*'s normal at x_c; v_w of k*'s body at x_c.
void wall_crossing_general_pair_geometry(vec3 fluid_position, vec3 wall_position, uint plane_ids,
                                         out vec3 crossed_wall_normal, out float depth_ratio,
                                         out vec3 wall_velocity_point, out uint wall_velocity_body) {
    if (DIMENSION == 2u) {
        // round 2 section 6: in 2-D every z is 0 (a cylinder's axis is z), so the z terms are left out (exactly: they
        // add +-0)
        fluid_position.z = 0.0;
        wall_position.z = 0.0;
    }
    vec3 segment = wall_position - fluid_position;                  // r_j - r_i
    float smallest_selection = 2.0;
    float crossed_phi = 0.0;
    float crossed_depth = 0.0;
    uint crossed_primitive = plane_ids & WALL_CROSSING_PLANE_ID_NONE;
    for (uint slot_index = 0u; slot_index < WALL_CROSSING_PRIMITIVES_PER_WALL; slot_index++) {
        uint primitive_id = (plane_ids >> (WALL_CROSSING_PLANE_ID_BITS * slot_index)) & WALL_CROSSING_PLANE_ID_NONE;
        if (primitive_id == WALL_CROSSING_PLANE_ID_NONE) break;
        float phi;
        float depth;
        vec4 primitive_direction_word = wall_crossing_primitive_row(2u * primitive_id);
        vec4 primitive_point_radius   = wall_crossing_primitive_row(2u * primitive_id + 1u);
        if (DIMENSION == 2u) {
            primitive_direction_word.z = 0.0;
            primitive_point_radius.z = 0.0;
        }
        wall_crossing_primitive_distances(primitive_direction_word, primitive_point_radius, fluid_position, segment, phi,
                                          depth);
        depth = max(depth, 0.0);
        float clamped_phi = max(phi, WALL_CROSSING_DISTANCE_FLOOR);
        float selection = clamped_phi / (clamped_phi + depth);
        if (selection < smallest_selection) {
            smallest_selection = selection;
            crossed_phi = phi;
            crossed_depth = depth;
            crossed_primitive = primitive_id;
        }
    }
    vec4 direction_word = wall_crossing_primitive_row(2u * crossed_primitive);
    vec4 point_radius   = wall_crossing_primitive_row(2u * crossed_primitive + 1u);
    if (DIMENSION == 2u) {
        direction_word.z = 0.0;
        point_radius.z = 0.0;
    }
    wall_velocity_point = fluid_position + min(smallest_selection, 1.0) * segment;         // x_c
    crossed_wall_normal = wall_crossing_primitive_normal(direction_word, point_radius, wall_velocity_point);
    depth_ratio = crossed_depth / max(crossed_phi, WALL_CROSSING_DISTANCE_FLOOR);
    wall_velocity_body = (floatBitsToUint(direction_word.w) >> WALL_CROSSING_PRIMITIVE_BODY_SHIFT) & 127u;
    if (WALL_CROSSING_COUNT_PAIRS) {
        atomicAdd(wall_crossing_pair_counter_words[3], 1u);
        if (crossed_phi < 0.0) atomicAdd(wall_crossing_pair_counter_words[0], 1u);
        if (crossed_phi < WALL_CROSSING_DISTANCE_FLOOR) atomicAdd(wall_crossing_pair_counter_words[1], 1u);
        atomicMax(wall_crossing_pair_counter_words[2], floatBitsToUint(1.0 + depth_ratio));
    }
}

#ifdef WALL_CROSSING_MESH
// ---- phase 2, round 6: the pair geometry from a signed-distance texture (triangle meshes) ----
// claude/general_geometry_phase2_report.md 第六轮; the host side is utils/wall_mesh_v7.py. Only in the WALL_CROSSING_MESH
// builds (<module>_mesh): a slab without a mesh runs the modules without the macro, whose bytes are the ones they were.
//   set 1 binding 15: sigma on a regular grid (R32_SFLOAT, a 3-D image; one slice in 2-D), linear filter, clamped at
//       the edge. sigma = the signed distance to the wall, > 0 in the fluid.
//   155-157: the position that maps to the texture coordinate 0 (the first grid point less half a texel);
//   158-160: 1 / (grid points x texel spacing) per axis; 161: dx, the wall layers' spacing.
//   A wall record's 18 plane-id bits hold: bits 0-3 its layer k (it lies at the depth (k + 1/2) dx behind the wall, so
//   sigma_j = -(k + 1/2) dx without a sample), bit 4 its flag (within h of a feature edge, or where the wall's radius
//   of curvature is below R_flag).
// Three levels (i the fluid particle, j the wall particle, s the crossing's place on i -> j, 0 at i):
//   1. sigma_i: one sample per near-wall fluid particle and pass (wall_crossing_fluid_sigma, set by the pass before its
//      wall segment);
//   2. every pair: s0 = sigma_i / (sigma_i - sigma_j), so phi = sigma_i and d = -sigma_j (exact on one plane);
//   3. a pair whose wall is flagged (154 = 1, the default; 2 = every pair, DIAGNOSTIC; 0 = none): one more sample
//      sigma_0 at x_0 = r_i + s0 (r_j - r_i) and one step of regula falsi,
//          sigma_0 > 0:  s1 = s0 + (1 - s0) sigma_0 / (sigma_0 - sigma_j)
//          else:         s1 = s0 sigma_i / (sigma_i - sigma_0),
//      then phi = s1 (sigma_i - sigma_j), d = (1 - s1) (sigma_i - sigma_j).
//   A fluid particle already in the solid (sigma_i <= 0): phi = sigma_i, d = -sigma_j, no third level (the analytic
//   path's guard: the coefficient 1 + d / floor).
// The coefficient is 1 + d / max(phi, floor) as everywhere; v_w of the record's body at x_c = r_i + s (r_j - r_i); the
// normal n_c (read only by a rule set whose normal and tangential kinds differ) is the wall's normal at the wall
// particle's nearest point, -(r_j - r_j') / |r_j - r_j'|, not the normal at x_c.
layout(set = 1, binding = 15) uniform sampler3D wall_crossing_signed_distance;
layout(constant_id = 154) const uint  WALL_CROSSING_SDF_REFINE = 1u;
layout(constant_id = 155) const float WALL_CROSSING_SDF_ORIGIN_X = 0.0;
layout(constant_id = 156) const float WALL_CROSSING_SDF_ORIGIN_Y = 0.0;
layout(constant_id = 157) const float WALL_CROSSING_SDF_ORIGIN_Z = 0.0;
layout(constant_id = 158) const float WALL_CROSSING_SDF_SCALE_X = 1.0;
layout(constant_id = 159) const float WALL_CROSSING_SDF_SCALE_Y = 1.0;
layout(constant_id = 160) const float WALL_CROSSING_SDF_SCALE_Z = 1.0;
layout(constant_id = 161) const float WALL_CROSSING_SDF_LAYER_SPACING = 0.0;
const uint WALL_CROSSING_SDF_REFINE_NONE    = 0u;
const uint WALL_CROSSING_SDF_REFINE_FLAGGED = 1u;
const uint WALL_CROSSING_SDF_REFINE_ALL     = 2u;
const uint WALL_CROSSING_SDF_LAYER_MASK = 15u;
const uint WALL_CROSSING_SDF_FLAG_BIT   = 16u;

// sigma_i of the particle this invocation works on (level 1)
float wall_crossing_fluid_sigma = 0.0;

float wall_crossing_signed_distance_sample(vec3 position) {
    vec3 coordinate = (position - vec3(WALL_CROSSING_SDF_ORIGIN_X, WALL_CROSSING_SDF_ORIGIN_Y,
                                       WALL_CROSSING_SDF_ORIGIN_Z))
                    * vec3(WALL_CROSSING_SDF_SCALE_X, WALL_CROSSING_SDF_SCALE_Y, WALL_CROSSING_SDF_SCALE_Z);
    if (DIMENSION == 2u) coordinate.z = 0.5;
    return textureLod(wall_crossing_signed_distance, coordinate, 0.0).r;
}

void wall_crossing_mesh_pair_geometry(vec3 fluid_position, vec3 wall_position, uint wall_identity,
                                      vec3 mirror_displacement,
                                      out vec3 crossed_wall_normal, out float depth_ratio,
                                      out vec3 wall_velocity_point, out uint wall_velocity_body) {
    float fluid_sigma = wall_crossing_fluid_sigma;
    float wall_sigma  = -(float(wall_identity & WALL_CROSSING_SDF_LAYER_MASK) + 0.5) * WALL_CROSSING_SDF_LAYER_SPACING;
    vec3  segment     = wall_position - fluid_position;                 // r_j - r_i
    float span        = fluid_sigma - wall_sigma;
    float phi         = fluid_sigma;                                    // level 2
    float depth       = -wall_sigma;
    float crossing    = clamp(fluid_sigma / max(span, 1e-30), 0.0, 1.0);        // s0 (0 for a particle in the solid)
    bool  refine = (WALL_CROSSING_SDF_REFINE == WALL_CROSSING_SDF_REFINE_ALL)
                || (WALL_CROSSING_SDF_REFINE == WALL_CROSSING_SDF_REFINE_FLAGGED
                    && (wall_identity & WALL_CROSSING_SDF_FLAG_BIT) != 0u);
    if (refine && fluid_sigma > 0.0) {                                  // level 3
        float middle_sigma = wall_crossing_signed_distance_sample(fluid_position + crossing * segment);
        if (middle_sigma > 0.0) {
            crossing += (1.0 - crossing) * middle_sigma / (middle_sigma - wall_sigma);
        } else {
            crossing *= fluid_sigma / (fluid_sigma - middle_sigma);
        }
        phi   = crossing * span;
        depth = (1.0 - crossing) * span;
    }
    wall_velocity_point = fluid_position + crossing * segment;         // x_c
    depth_ratio         = depth / max(phi, WALL_CROSSING_DISTANCE_FLOOR);
    wall_velocity_body  = wall_crossing_body_id(wall_identity);
    crossed_wall_normal = -mirror_displacement * inversesqrt(max(dot(mirror_displacement, mirror_displacement), 1e-30));
    if (WALL_CROSSING_COUNT_PAIRS) {
        atomicAdd(wall_crossing_pair_counter_words[3], 1u);
        if (phi < 0.0) atomicAdd(wall_crossing_pair_counter_words[0], 1u);
        if (phi < WALL_CROSSING_DISTANCE_FLOOR) atomicAdd(wall_crossing_pair_counter_words[1], 1u);
        atomicMax(wall_crossing_pair_counter_words[2], floatBitsToUint(1.0 + depth_ratio));
    }
}

#ifdef WALL_CROSSING_MESH_NORMAL
// ---- phase 2, round 7: the crossing from the two ends' distances AND normals (no sample per pair) ----
// claude/general_geometry_phase2_report.md 第七轮. Only in the WALL_CROSSING_MESH_NORMAL builds (<module>_mesh_normal,
// with WALL_CROSSING_MESH): the <module>_mesh builds keep the three levels above and their bytes.
//   Per near-wall fluid particle and pass (wall_crossing_sample_fluid_sigma_and_normal): sigma_i, one sample, and
//   n_i = grad sigma / |grad sigma| from central differences one texel either way (2 samples per axis; 163 = the texel).
//   Per pair, nothing is sampled: d_j = (k + 1/2) dx from the record's layer, n_j = -(r_j - r_j') / |r_j - r_j'| from
//   its mirror displacement (also with the nearest-point fallback); the slopes of sigma along the segment
//   g_i = n_i . (r_j - r_i) at s = 0 and g_j = n_j . (r_j - r_i) at s = 1 (both negative in the ordinary case).
//   162 = 0  "hermite": the zero in (0, 1) of the cubic H with H(0) = sigma_i, H(1) = -d_j, H'(0) = g_i, H'(1) = g_j,
//            two Newton steps from s0 = sigma_i / (sigma_i + d_j); a step with H' >= 0 or a result outside (0, 1)
//            keeps s0. (A circle or a sphere of radius R: the error is of the order |r_j - r_i|^4 / R^3.)
//   162 = 1  "planes": the tangent plane at i, s_A = sigma_i / -g_i, and at j, s_B = 1 + d_j / g_j, the one crossed
//            first; a plane whose slope is not negative is not used; neither: s0. (Exact where the fluid region is the
//            intersection of two half-spaces and each end's nearest face is one of them.)
//   162 = 2  "combined" (the default): planes for a pair whose wall is flagged (the record's bit 4: within h of a
//            feature edge of the mesh; the host sets no curvature flag for these builds), hermite for the others.
//   phi = s (sigma_i + d_j), d = (1 - s)(sigma_i + d_j); the coefficient, the floor, v_w at x_c and the normal as
//   above; a fluid particle in the solid (sigma_i <= 0): phi = sigma_i, d = d_j.
//   164 = 1: the particle shifting's wall segment takes the wall record's volume (numerics.wall_crossing.
//            wall_shift_volume wall; the *_wall_volume builds' switch, here a spec constant). 0: the fluid's own.
layout(constant_id = 162) const uint  WALL_CROSSING_SDF_FORMULA = 2u;
layout(constant_id = 163) const float WALL_CROSSING_SDF_TEXEL = 0.0;
layout(constant_id = 164) const uint  WALL_CROSSING_SDF_WALL_SHIFT_VOLUME = 0u;
const uint WALL_CROSSING_SDF_FORMULA_HERMITE  = 0u;
const uint WALL_CROSSING_SDF_FORMULA_PLANES   = 1u;
const uint WALL_CROSSING_SDF_FORMULA_COMBINED = 2u;
const bool WALL_CROSSING_MESH_WALL_SHIFT_VOLUME = (WALL_CROSSING_SDF_WALL_SHIFT_VOLUME != 0u);

// n_i of the particle this invocation works on
vec3 wall_crossing_fluid_normal = vec3(0.0);

void wall_crossing_sample_fluid_sigma_and_normal(vec3 position) {
    wall_crossing_fluid_sigma = wall_crossing_signed_distance_sample(position);
    vec3 step_x = vec3(WALL_CROSSING_SDF_TEXEL, 0.0, 0.0);
    vec3 step_y = vec3(0.0, WALL_CROSSING_SDF_TEXEL, 0.0);
    vec3 gradient = vec3(wall_crossing_signed_distance_sample(position + step_x)
                         - wall_crossing_signed_distance_sample(position - step_x),
                         wall_crossing_signed_distance_sample(position + step_y)
                         - wall_crossing_signed_distance_sample(position - step_y), 0.0);
    if (DIMENSION != 2u) {
        vec3 step_z = vec3(0.0, 0.0, WALL_CROSSING_SDF_TEXEL);
        gradient.z = wall_crossing_signed_distance_sample(position + step_z)
                   - wall_crossing_signed_distance_sample(position - step_z);
    }
    wall_crossing_fluid_normal = gradient * inversesqrt(max(dot(gradient, gradient), 1e-30));
}

void wall_crossing_mesh_normal_pair_geometry(vec3 fluid_position, vec3 wall_position, uint wall_identity,
                                             vec3 mirror_displacement,
                                             out vec3 crossed_wall_normal, out float depth_ratio,
                                             out vec3 wall_velocity_point, out uint wall_velocity_body) {
    float fluid_sigma = wall_crossing_fluid_sigma;
    float wall_depth  = (float(wall_identity & WALL_CROSSING_SDF_LAYER_MASK) + 0.5) * WALL_CROSSING_SDF_LAYER_SPACING;
    vec3  segment     = wall_position - fluid_position;                 // r_j - r_i
    float span        = fluid_sigma + wall_depth;
    float phi         = fluid_sigma;
    float depth       = wall_depth;
    float crossing    = clamp(fluid_sigma / max(span, 1e-30), 0.0, 1.0);        // s0 (0 for a particle in the solid)
    vec3  wall_normal = -mirror_displacement * inversesqrt(max(dot(mirror_displacement, mirror_displacement), 1e-30));
    if (fluid_sigma > 0.0) {
        float fluid_slope = dot(wall_crossing_fluid_normal, segment);   // g_i
        float wall_slope  = dot(wall_normal, segment);                  // g_j
        bool planes = (WALL_CROSSING_SDF_FORMULA == WALL_CROSSING_SDF_FORMULA_PLANES)
                   || (WALL_CROSSING_SDF_FORMULA == WALL_CROSSING_SDF_FORMULA_COMBINED
                       && (wall_identity & WALL_CROSSING_SDF_FLAG_BIT) != 0u);
        if (planes) {
            float fluid_plane = (fluid_slope < 0.0) ? fluid_sigma / (-fluid_slope) : 2.0;      // s_A
            float wall_plane  = (wall_slope < 0.0) ? 1.0 + wall_depth / wall_slope : 2.0;      // s_B
            float first_plane = min(fluid_plane, wall_plane);
            if (first_plane < 2.0) crossing = clamp(first_plane, 0.0, 1.0);
        } else {
            float newton = crossing;
            bool  kept   = true;
            for (uint step_index = 0u; step_index < 2u; step_index++) {
                float square = newton * newton;
                float cube   = square * newton;
                float value = fluid_sigma - (3.0 * square - 2.0 * cube) * span
                            + (cube - 2.0 * square + newton) * fluid_slope + (cube - square) * wall_slope;
                float derivative = 6.0 * (square - newton) * span
                                 + (3.0 * square - 4.0 * newton + 1.0) * fluid_slope
                                 + (3.0 * square - 2.0 * newton) * wall_slope;
                if (derivative >= 0.0) { kept = false; break; }
                newton -= value / derivative;
                if (newton <= 0.0 || newton >= 1.0) { kept = false; break; }
            }
            if (kept) crossing = newton;
        }
        phi   = crossing * span;
        depth = (1.0 - crossing) * span;
    }
    wall_velocity_point = fluid_position + crossing * segment;         // x_c
    depth_ratio         = depth / max(phi, WALL_CROSSING_DISTANCE_FLOOR);
    wall_velocity_body  = wall_crossing_body_id(wall_identity);
    crossed_wall_normal = wall_normal;
    if (WALL_CROSSING_COUNT_PAIRS) {
        atomicAdd(wall_crossing_pair_counter_words[3], 1u);
        if (phi < 0.0) atomicAdd(wall_crossing_pair_counter_words[0], 1u);
        if (phi < WALL_CROSSING_DISTANCE_FLOOR) atomicAdd(wall_crossing_pair_counter_words[1], 1u);
        atomicMax(wall_crossing_pair_counter_words[2], floatBitsToUint(1.0 + depth_ratio));
    }
}
#endif  // WALL_CROSSING_MESH_NORMAL

#ifdef WALL_CROSSING_MESH_PLANES
#ifdef WALL_CROSSING_MESH_NORMAL
#error WALL_CROSSING_MESH_PLANES and WALL_CROSSING_MESH_NORMAL are two builds
#endif
// ---- phase 2, round 8: the unified crossing (every wall carries its planes; one path for every pair) ----
// claude/general_geometry_phase2_report.md 第八轮; the host side is utils/wall_planes_v7.py. Only in the
// WALL_CROSSING_MESH_PLANES builds (<module>_mesh_planes, with WALL_CROSSING_MESH): the <module>_mesh and
// <module>_mesh_normal builds keep their bytes.
//   The wall record (still 32 B): the 12 bytes of the mirror displacement hold two planes, read as integers
//   (WallParticle.planes_identity): x = n_1, y = n_2 (octahedral, 16 + 16 bits), z = c_1 | c_2 << 16 (16 bits each over
//   [-h, h]). A plane k: the unit normal n_k (into the fluid) and c_k, the signed distance of r_j to it; the distance
//   of x is c_k + n_k . (x - r_j). Plane 1: the plane through the wall's nearest point with the face's normal there
//   (round 9: the interpolated corner normals; on a feature edge: the more curved of the two faces; at a vertex of
//   three faces: the plane perpendicular to x_j - r_j); plane 2: the other face of the nearest feature edge when it is
//   nearer than h, else c_2 = +h (a plane with c_k >= 0 never acts). Identity bit 4 (round 9): plane 2's edge pokes
//   into the fluid; bits 5-15: kappa_j h, the largest |curvature| of plane 1's face (11 bits over [0, 2]); bit 16: the
//   nearest point is on a feature edge; bit 17: the mirror fell back to the nearest point.
//   Per near-wall fluid particle and pass (wall_crossing_sample_fluid_sigma_corrected): sigma_i only, the linear
//   filter with its second-order term taken off: sigma_lin(x) - 1/2 sum_k u_k (1 - u_k) D_k, D_k the second
//   difference one texel either way along the axis k, u_k the place of x in its cell (1 + 2 samples per axis; 163 =
//   the texel). No normal.
//   Per pair (dr = r_j - r_i), nothing is sampled and nothing branches on the data:
//     a_k = c_k - n_k . dr                       the distance of r_i to the plane k
//     plane 1, with the curvature:  t^2 = |dr|^2 - (n_1 . dr)^2,
//         eps = clamp(sigma_i - a_1, -beta kappa_j t^2, +beta kappa_j t^2), beta = 0.75
//         it acts iff a_1 + eps > 0 and c_1 < 0 (round 9: the corrected distance decides; round 8: a_1 > 0)
//         s_1 = 2 (a_1 + eps) / (B + sqrt(B^2 - 4 eps (a_1 + eps))),  B = (a_1 - c_1) + 2 eps
//         (the zero of a_1 - s (a_1 - c_1) + eps (1 - s)^2: sigma_i at the fluid end, c_1 at the wall end; the root's
//         argument is (a_1 - c_1)^2 - 4 eps c_1 >= 0 whenever the plane acts)
//     plane 2: it acts iff a_2 > 0 and c_2 < 0;  s_2 = a_2 / (a_2 - c_2)
//     s = min over the acting planes (the fluid is the intersection of the half-spaces: the FIRST crossing);
//     identity bit 4 (round 9: the edge pokes into the fluid, the solid is the intersection): s = max, a plane that
//     does not act counting 0 (the fluid particle is behind it already: the LAST crossing)
//     k* the plane of s; S its span (plane 1: a_1 + eps - c_1, plane 2: a_2 - c_2); phi = s S, d = (1 - s) S;
//     x_c = r_i + s dr; n_c = n_k*
//     no plane acts (the fluid particle is behind them): phi = a_1 + eps, d = -c_1, x_c = r_i
//   The mirror displacement r_j - r_j' is rebuilt: on a face 2 c_1 n_1; on an edge 2 (alpha n_1 + beta n_2), the offset
//   of r_j from the nearest point of the two planes' line (n_k . (r_j - x) = c_k); half of it with the fallback.
//   164 = 1: the particle shifting's wall segment takes the wall record's volume (as the *_mesh_normal builds).
layout(constant_id = 163) const float WALL_CROSSING_SDF_TEXEL = 0.0;
layout(constant_id = 164) const uint  WALL_CROSSING_SDF_WALL_SHIFT_VOLUME = 0u;
const bool  WALL_CROSSING_MESH_WALL_SHIFT_VOLUME = (WALL_CROSSING_SDF_WALL_SHIFT_VOLUME != 0u);
const float WALL_CROSSING_PLANES_CORRECTION_LIMIT = 0.75;            // beta
const uint  WALL_CROSSING_PLANES_CURVATURE_SHIFT  = 5u;
const uint  WALL_CROSSING_PLANES_CURVATURE_MASK   = 2047u;
const float WALL_CROSSING_PLANES_CURVATURE_RANGE  = 2.0;            // kappa h is stored over [0, 2]
const uint  WALL_CROSSING_PLANES_REFLEX_BIT       = 16u;            // 1 << 4
const uint  WALL_CROSSING_PLANES_EDGE_BIT         = 65536u;         // 1 << 16
const uint  WALL_CROSSING_PLANES_FALLBACK_BIT     = 131072u;        // 1 << 17
const float WALL_CROSSING_PLANES_NOT_CROSSED      = 2.0;

// the planes of the wall record the invocation works on (set by the pass when it reads the record)
uvec3 wall_crossing_plane_words = uvec3(0u);

void wall_crossing_sample_fluid_sigma_corrected(vec3 position) {
    float linear_sigma = wall_crossing_signed_distance_sample(position);
    vec3 place = fract((position - vec3(WALL_CROSSING_SDF_ORIGIN_X, WALL_CROSSING_SDF_ORIGIN_Y,
                                        WALL_CROSSING_SDF_ORIGIN_Z)) / WALL_CROSSING_SDF_TEXEL - 0.5);
    vec3 weight = place * (1.0 - place);
    vec3 step_x = vec3(WALL_CROSSING_SDF_TEXEL, 0.0, 0.0);
    vec3 step_y = vec3(0.0, WALL_CROSSING_SDF_TEXEL, 0.0);
    float second_order = weight.x * (wall_crossing_signed_distance_sample(position + step_x) - 2.0 * linear_sigma
                                     + wall_crossing_signed_distance_sample(position - step_x))
                       + weight.y * (wall_crossing_signed_distance_sample(position + step_y) - 2.0 * linear_sigma
                                     + wall_crossing_signed_distance_sample(position - step_y));
    if (DIMENSION != 2u) {
        vec3 step_z = vec3(0.0, 0.0, WALL_CROSSING_SDF_TEXEL);
        second_order += weight.z * (wall_crossing_signed_distance_sample(position + step_z) - 2.0 * linear_sigma
                                    + wall_crossing_signed_distance_sample(position - step_z));
    }
    wall_crossing_fluid_sigma = linear_sigma - 0.5 * second_order;
}

// a unit normal from its octahedral code (x in the low 16 bits, y in the high 16)
vec3 wall_crossing_plane_normal(uint word) {
    vec2  point = vec2(float(word & 65535u), float(word >> 16u)) * (2.0 / 65535.0) - 1.0;
    float axis  = 1.0 - abs(point.x) - abs(point.y);
    float fold  = max(-axis, 0.0);
    point += mix(vec2(fold), vec2(-fold), greaterThanEqual(point, vec2(0.0)));
    vec3 direction = vec3(point, mix(axis, 0.0, DIMENSION == 2u));
    return direction * inversesqrt(dot(direction, direction));
}

void wall_crossing_mesh_planes_pair_geometry(vec3 fluid_position, vec3 wall_position, uint wall_identity,
                                             out vec3 crossed_wall_normal, out float depth_ratio,
                                             out vec3 mirror_displacement,
                                             out vec3 wall_velocity_point, out uint wall_velocity_body) {
    uvec3 plane_words = wall_crossing_plane_words;
    vec3  normal_1  = wall_crossing_plane_normal(plane_words.x);
    vec3  normal_2  = wall_crossing_plane_normal(plane_words.y);
    float offset_1  = (float(plane_words.z & 65535u) * (2.0 / 65535.0) - 1.0) * SMOOTHING_LENGTH;      // c_1
    float offset_2  = (float(plane_words.z >> 16u) * (2.0 / 65535.0) - 1.0) * SMOOTHING_LENGTH;        // c_2
    float curvature = float((wall_identity >> WALL_CROSSING_PLANES_CURVATURE_SHIFT) & WALL_CROSSING_PLANES_CURVATURE_MASK)
                    * (WALL_CROSSING_PLANES_CURVATURE_RANGE / float(WALL_CROSSING_PLANES_CURVATURE_MASK))
                    / SMOOTHING_LENGTH;                                                                 // kappa_j
    vec3  segment   = wall_position - fluid_position;                   // r_j - r_i
    float along_1   = dot(normal_1, segment);
    float along_2   = dot(normal_2, segment);
    float fluid_1   = offset_1 - along_1;                               // a_1
    float fluid_2   = offset_2 - along_2;                               // a_2
    // plane 1 with the curvature: the correction from sigma_i, no more than the curvature explains
    float tangential_squared = max(dot(segment, segment) - along_1 * along_1, 0.0);                    // t^2
    float limit      = WALL_CROSSING_PLANES_CORRECTION_LIMIT * curvature * tangential_squared;
    float correction = clamp(wall_crossing_fluid_sigma - fluid_1, -limit, limit);                      // eps
    float corrected  = fluid_1 + correction;                            // a_1 + eps
    float span_1     = corrected - offset_1;
    float span_2     = fluid_2 - offset_2;
    bool  fluid_before_1 = corrected > 0.0;                             // round 9: the corrected distance decides
    bool  wall_behind_1  = offset_1 < 0.0;
    bool  fluid_before_2 = fluid_2 > 0.0;
    bool  wall_behind_2  = offset_2 < 0.0;
    bool  acts_1 = fluid_before_1 && wall_behind_1;
    bool  acts_2 = fluid_before_2 && wall_behind_2;
    float linear     = span_1 + correction;                             // B = (a_1 - c_1) + 2 eps
    float root       = sqrt(max(linear * linear - 4.0 * correction * corrected, 0.0));
    float value_1    = 2.0 * corrected / max(linear + root, 1e-30);     // s_1
    float value_2    = fluid_2 / max(span_2, 1e-30);                    // s_2
    // the first crossing, or (round 9) the last one where plane 2's edge pokes into the fluid; a plane that does
    // not act is never the first (2) / never the last (0)
    bool  reflex     = (wall_identity & WALL_CROSSING_PLANES_REFLEX_BIT) != 0u;
    float idle       = mix(WALL_CROSSING_PLANES_NOT_CROSSED, 0.0, reflex);
    float crossing_1 = mix(idle, value_1, acts_1);
    float crossing_2 = mix(idle, value_2, acts_2);
    bool  first_of_two = crossing_1 <= crossing_2;
    bool  last_of_two  = crossing_1 >= crossing_2;
    bool  first      = mix(first_of_two, last_of_two, reflex);          // k* = 1 (also when no plane acts)
    float lowest     = min(crossing_1, crossing_2);
    float highest    = max(crossing_1, crossing_2);
    float crossing   = mix(lowest, highest, reflex);
    bool  crossed    = acts_1 || acts_2;
    float span       = mix(span_2, span_1, first);
    float clamped_crossing = clamp(crossing, 0.0, 1.0);
    crossing         = mix(0.0, clamped_crossing, crossed);
    float crossed_phi   = crossing * span;
    float crossed_depth = (1.0 - crossing) * span;
    float behind_depth  = -offset_1;
    float phi   = mix(corrected, crossed_phi, crossed);
    float depth = mix(behind_depth, crossed_depth, crossed);
    wall_velocity_point = fluid_position + crossing * segment;         // x_c
    depth_ratio         = depth / max(phi, WALL_CROSSING_DISTANCE_FLOOR);
    wall_velocity_body  = wall_crossing_body_id(wall_identity);
    crossed_wall_normal = mix(normal_2, normal_1, bvec3(first));
    // the mirror displacement r_j - r_j' from the planes
    float cosine      = dot(normal_1, normal_2);
    float determinant = max(1.0 - cosine * cosine, 1e-6);
    float edge_1      = (offset_1 - cosine * offset_2) / determinant;
    float edge_2      = (offset_2 - cosine * offset_1) / determinant;
    vec3  to_edge     = edge_1 * normal_1 + edge_2 * normal_2;          // r_j - x_e
    vec3  to_face     = offset_1 * normal_1;                            // r_j - x_j
    bool  on_edge     = (wall_identity & WALL_CROSSING_PLANES_EDGE_BIT) != 0u;
    bool  fallback    = (wall_identity & WALL_CROSSING_PLANES_FALLBACK_BIT) != 0u;
    mirror_displacement = mix(2.0, 1.0, fallback) * mix(to_face, to_edge, bvec3(on_edge));
    if (WALL_CROSSING_COUNT_PAIRS) {
        atomicAdd(wall_crossing_pair_counter_words[3], 1u);
        if (phi < 0.0) atomicAdd(wall_crossing_pair_counter_words[0], 1u);
        if (phi < WALL_CROSSING_DISTANCE_FLOOR) atomicAdd(wall_crossing_pair_counter_words[1], 1u);
        atomicMax(wall_crossing_pair_counter_words[2], floatBitsToUint(1.0 + depth_ratio));
    }
}
#endif  // WALL_CROSSING_MESH_PLANES
#endif  // WALL_CROSSING_MESH

// where a wall's acceleration a_w is taken: the box, the wall particle; the general geometry, its nearest boundary
// point x_j = r_j - (r_j - r_j') / 2 (for a fallback wall, r_j' = x_j: the midpoint of r_j and x_j)
vec3 wall_crossing_acceleration_point(vec3 wall_position, vec3 mirror_displacement) {
    return WALL_CROSSING_GENERAL_GEOMETRY ? (wall_position - 0.5 * mirror_displacement) : wall_position;
}

float wall_crossing_rule_lambda(uint rule_type) {
    return (rule_type == WALL_CROSSING_RULE_TYPE_VALUE) ? 1.0 : 0.0;
}

// The rule of one field (WALL_CROSSING_RULE_*) of a wall material, in the table's form (lambda, gamma, w, value)
vec4 wall_crossing_rule(uint rule_base, uint field) {
#ifdef WALL_CROSSING_REVERT_RULE_TYPES
    return wall_rules[rule_base + field];
#else
    if (field == WALL_CROSSING_RULE_CONTINUITY_VELOCITY) {
        return vec4(wall_crossing_rule_lambda(WALL_CROSSING_RULE_TYPE_CONTINUITY_NORMAL),
                    wall_crossing_rule_lambda(WALL_CROSSING_RULE_TYPE_CONTINUITY_TANGENTIAL), 0.0, 0.0);
    }
    if (field == WALL_CROSSING_RULE_VISCOUS_VELOCITY) {
        return vec4(wall_crossing_rule_lambda(WALL_CROSSING_RULE_TYPE_VISCOUS_NORMAL),
                    wall_crossing_rule_lambda(WALL_CROSSING_RULE_TYPE_VISCOUS_TANGENTIAL), 0.0, 0.0);
    }
    uint rule_type = (field == WALL_CROSSING_RULE_PRESSURE) ? WALL_CROSSING_RULE_TYPE_PRESSURE
                                                            : WALL_CROSSING_RULE_TYPE_DENSITY;
    if (rule_type == WALL_CROSSING_RULE_TYPE_DERIVATIVE) {
        return vec4(0.0, 1.0, 1.0, 0.0);
    }
    return vec4(1.0, 0.0, 0.0, wall_rules[rule_base + field].w);
#endif
}

bool wall_crossing_voxel_near_wall(uint voxel_id) {
    return wall_store_near_wall_voxel_flag[voxel_id] != 0u;
}

// The geometry of the pair (fluid particle i, wall particle j) from the planes j lies behind (the plane table; on a
// box the particle-pool version's analytic box geometry gives the same values):
//   for every plane a of j: phi_a = n_a . (r_i - p_a) (0 for a particle that has left the box there),
//   d_a = n_a . (p_a - r_j) > 0, s_a = phi_a / (phi_a + d_a); the segment i -> j leaves through the plane with the
//   smallest s_a (equal s_a: the first in the record, i.e. the lowest plane id = the first axis in x, y, z).
//   crossed_wall_normal  n of that plane
//   depth_ratio          d / max(phi, WALL_CROSSING_DISTANCE_FLOOR)       (1 / t_ij = 1 + depth_ratio)
//   mirror_displacement  r_j - r_j', r_j' = r_j reflected in every plane it lies behind (r_j + 2 d_a n_a each)
//   wall_velocity_point, wall_velocity_body   where and of which body v_w is taken: the box, the wall particle and
//                        its own body; the general geometry (spec const 143 = 1), x_c and the body of the crossed
//                        primitive (wall_crossing_general_pair_geometry; the stored mirror displacement is kept)
void wall_crossing_pair_geometry(vec3 fluid_position, vec3 wall_position, uint wall_identity,
                                 out vec3 crossed_wall_normal, out float depth_ratio, inout vec3 mirror_displacement,
                                 out vec3 wall_velocity_point, out uint wall_velocity_body) {
    uint plane_ids = wall_crossing_plane_ids(wall_identity);
#ifdef WALL_CROSSING_MESH
    if (WALL_CROSSING_MESH_GEOMETRY) {
        // phase 2, round 6: the pair geometry from the signed-distance texture (the plane-id bits hold k and the flag)
        vec3 mesh_fluid_position = fluid_position;
        vec3 mesh_wall_position  = wall_position;
        if (DIMENSION == 2u) {
            mesh_fluid_position.z = 0.0;
            mesh_wall_position.z  = 0.0;
        }
#ifdef WALL_CROSSING_MESH_NORMAL
        // phase 2, round 7: the crossing from the two ends' distances and normals
        wall_crossing_mesh_normal_pair_geometry(mesh_fluid_position, mesh_wall_position, wall_identity,
                                                mirror_displacement, crossed_wall_normal, depth_ratio,
                                                wall_velocity_point, wall_velocity_body);
#elif defined(WALL_CROSSING_MESH_PLANES)
        // phase 2, round 8: the unified crossing from the wall's planes (it also rebuilds the mirror displacement)
        wall_crossing_mesh_planes_pair_geometry(mesh_fluid_position, mesh_wall_position, wall_identity,
                                                crossed_wall_normal, depth_ratio, mirror_displacement,
                                                wall_velocity_point, wall_velocity_body);
#else
        wall_crossing_mesh_pair_geometry(mesh_fluid_position, mesh_wall_position, wall_identity, mirror_displacement,
                                         crossed_wall_normal, depth_ratio, wall_velocity_point, wall_velocity_body);
#endif
        return;
    }
#endif
    if (WALL_CROSSING_GENERAL_GEOMETRY) {
        wall_crossing_general_pair_geometry(fluid_position, wall_position, plane_ids, crossed_wall_normal, depth_ratio,
                                            wall_velocity_point, wall_velocity_body);
        if (!WALL_CROSSING_VELOCITY_OF_CROSSED_BODY) {
            // round 2 sections 4 and 6 (junction_rule stationary): every primitive id of a record carries the record's
            // body (the host's copies), so the record's body is k*'s and the table's word need not be read for it
            wall_velocity_body = wall_crossing_body_id(wall_identity);
        }
        return;
    }
    wall_velocity_point = wall_position;
    wall_velocity_body  = wall_crossing_body_id(wall_identity);
    crossed_wall_normal = vec3(0.0);
    depth_ratio = 0.0;
#ifdef WALL_CROSSING_REVERT_MIRROR
    // DEBUG (V7_WALL_CROSSING_MIRROR=geometry): the mirror displacement summed here, plane by plane, as before it was
    // stored in the record
    mirror_displacement = vec3(0.0);
#endif
    float smallest_crossing = 2.0;                                  // every s_a is in [0, 1)
    for (uint slot_index = 0u; slot_index < 3u; slot_index++) {
        uint plane_id = (plane_ids >> (WALL_CROSSING_PLANE_ID_BITS * slot_index)) & WALL_CROSSING_PLANE_ID_NONE;
        if (plane_id == WALL_CROSSING_PLANE_ID_NONE) break;
        vec3 plane_normal = wall_planes[2u * plane_id].xyz;
        vec3 plane_point  = wall_planes[2u * plane_id + 1u].xyz;
        float depth = dot(plane_normal, plane_point - wall_position);
        if (depth > 0.0) {
#ifdef WALL_CROSSING_REVERT_MIRROR
            mirror_displacement -= (2.0 * depth) * plane_normal;
#endif
            float inward_distance  = dot(plane_normal, fluid_position - plane_point);
            float clamped_distance = max(inward_distance, 0.0);
            float crossing = clamped_distance / (clamped_distance + depth);
            if (crossing < smallest_crossing) {
                smallest_crossing   = crossing;
                depth_ratio         = depth / max(inward_distance, WALL_CROSSING_DISTANCE_FLOOR);
                crossed_wall_normal = plane_normal;
            }
        }
    }
}

// Round 4 of claude/general_geometry_report.md (the smooth lid): spec const 153 = 1 shapes a body's velocity along its
// own motion, v_b(x) = V_b f(s) (+ omega_b x (x - c_b), 0 for a profiled body: the host refuses a turning one),
// f(s) = 16 s^2 (1 - s)^2 on [0, 1] and 0 outside, s = (x - p0) . t / L, t = V_b / |V_b|. The host keeps the profile in
// two w of the body's rows that are 0 otherwise: [5 b].w = 1 / (L |V_b|) (> 0: the body is profiled), [5 b + 2].w =
// -(p0 . t) / L, so s = (x . V_b) [5 b].w + [5 b + 2].w (wall_geometry_v7.body_table). The general geometry takes v_w at
// x_c; f and f' vanish at both ends, so a lid's corners have no velocity jump. 0 (the default) leaves the code out:
// the function below runs as before.
layout(constant_id = 153) const uint WALL_CROSSING_VELOCITY_PROFILE = 0u;
const bool WALL_CROSSING_PROFILED_BODIES = WALL_CROSSING_GENERAL_GEOMETRY && (WALL_CROSSING_VELOCITY_PROFILE != 0u);

vec3 wall_crossing_profiled_body_velocity(uint body_id, vec3 position) {
    vec4 linear_velocity_scale = wall_bodies[5u * body_id];            // V_b, 1 / (L |V_b|)
    vec3 velocity = linear_velocity_scale.xyz;
    if (linear_velocity_scale.w > 0.0) {
        float along = clamp(dot(position, linear_velocity_scale.xyz) * linear_velocity_scale.w
                            + wall_bodies[5u * body_id + 2u].w, 0.0, 1.0);    // s, clamped: f = 0 outside [0, 1]
        float bump = along * (1.0 - along);
        velocity *= 16.0 * bump * bump;
    }
    if (WALL_CROSSING_BODY_MOTION != WALL_CROSSING_BODY_MOTION_TRANSLATION) {
        vec3 arm = position - wall_bodies[5u * body_id + 2u].xyz;
        vec3 angular_velocity = wall_bodies[5u * body_id + 1u].xyz;
        if (DIMENSION == 2u) {
            angular_velocity.xy = vec2(0.0);
            arm.z = 0.0;
        }
        velocity += cross(angular_velocity, arm);
    }
    return velocity;
}

// v_w and a_w of a wall body at a point
vec3 wall_crossing_body_velocity(uint body_id, vec3 position) {
    if (WALL_CROSSING_PROFILED_BODIES) {
        return wall_crossing_profiled_body_velocity(body_id, position);
    }
#ifndef WALL_CROSSING_REVERT_BODY_MOTION
    if (WALL_CROSSING_BODY_MOTION == WALL_CROSSING_BODY_MOTION_TRANSLATION) {
        return wall_bodies[5u * body_id].xyz;
    }
#endif
    vec3 arm = position - wall_bodies[5u * body_id + 2u].xyz;
    vec3 angular_velocity = wall_bodies[5u * body_id + 1u].xyz;
    if (WALL_CROSSING_GENERAL_GEOMETRY && DIMENSION == 2u) {
        // round 2 section 6: a 2-D body turns about z (the host refuses anything else), the arm lies in the plane;
        // the zero terms are left out (exactly)
        angular_velocity.xy = vec2(0.0);
        arm.z = 0.0;
    }
    return wall_bodies[5u * body_id].xyz + cross(angular_velocity, arm);
}

vec3 wall_crossing_body_acceleration(uint body_id, vec3 position) {
#ifndef WALL_CROSSING_REVERT_BODY_MOTION
    if (WALL_CROSSING_BODY_MOTION == WALL_CROSSING_BODY_MOTION_TRANSLATION) {
        return vec3(0.0);
    }
#endif
    vec3 arm = position - wall_bodies[5u * body_id + 2u].xyz;
    vec3 angular_velocity = wall_bodies[5u * body_id + 1u].xyz;
    vec3 angular_acceleration = wall_bodies[5u * body_id + 4u].xyz;
    if (WALL_CROSSING_GENERAL_GEOMETRY && DIMENSION == 2u) {
        angular_velocity.xy = vec2(0.0);           // round 2 section 6, as in wall_crossing_body_velocity
        angular_acceleration.xy = vec2(0.0);
        arm.z = 0.0;
    }
    return wall_bodies[5u * body_id + 3u].xyz + cross(angular_acceleration, arm)
         + cross(angular_velocity, cross(angular_velocity, arm));
}

// The rule for a scalar field (pressure, density): f_j - f_i.
//   rule                        (lambda, gamma, w, prescribed value f_w) of the wall material table
//   extrapolation_factor        1 + d/phi
//   one_sided_gradient          G_f (A_f^-1 g_f of the field)
//   mirror_point_from_self      r_j' - r_i
//   body_force_gradient         q without its weight (rho_i (g - a_w), or that over c^2 for the density)
//   mirror_displacement         r_j - r_j'
float wall_crossing_rule_scalar_difference(vec4 rule, float extrapolation_factor, float self_value,
                                           vec3 one_sided_gradient, vec3 mirror_point_from_self,
                                           vec3 body_force_gradient, vec3 mirror_displacement) {
    float derivative_part = rule.y * dot(one_sided_gradient, mirror_point_from_self)
                          + rule.z * dot(body_force_gradient, mirror_displacement);
    if (rule.x == 0.0) {
        return derivative_part;
    }
    return rule.x * extrapolation_factor * (rule.w - self_value) + (1.0 - rule.x) * derivative_part;
}

// The rule for the velocity: v_j - v_i, the normal and tangential components (normal = the crossed plane's) each with
// its own lambda of a prescribed value f_w = v_w; lambda = 0 gives that component v_j = v_i.
vec3 wall_crossing_rule_velocity_difference(vec4 rule, float extrapolation_factor, vec3 wall_velocity,
                                            vec3 self_velocity, vec3 crossed_wall_normal) {
    vec3 velocity_difference = wall_velocity - self_velocity;
    if (rule.x == rule.y) {
        return (rule.x * extrapolation_factor) * velocity_difference;
    }
    vec3 normal_part = dot(velocity_difference, crossed_wall_normal) * crossed_wall_normal;
    return extrapolation_factor * (rule.x * normal_part + rule.y * (velocity_difference - normal_part));
}

// A_f^-1: the correction matrix's epilogue (correction.comp: xi on the diagonal, the 2-D block, the determinant
// threshold, the Frobenius cap) on the fluid-only matrix. false = fallback (too few fluid neighbours): the
// identity is returned and the caller takes G = G_p = 0.
bool wall_crossing_invert_fluid_matrix(mat3 fluid_correction_matrix, out mat3 fluid_correction_inverse) {
    fluid_correction_matrix[0][0] += REGULARIZATION_XI;
    fluid_correction_matrix[1][1] += REGULARIZATION_XI;
    if (DIMENSION == 2u) {
        fluid_correction_matrix[0][2] = 0.0;
        fluid_correction_matrix[1][2] = 0.0;
        fluid_correction_matrix[2][0] = 0.0;
        fluid_correction_matrix[2][1] = 0.0;
        fluid_correction_matrix[2][2] = 1.0;
    } else {
        fluid_correction_matrix[2][2] += REGULARIZATION_XI;
    }
    if (WALL_CROSSING_GENERAL_GEOMETRY) {
        wall_crossing_condition_estimate = 0.0;
    }
    if (abs(determinant(fluid_correction_matrix)) <= REGULARIZATION_DETERMINANT_THRESHOLD) {
        fluid_correction_inverse = mat3(1.0);
        return false;
    }
    fluid_correction_inverse = inverse(fluid_correction_matrix);
    if (WALL_CROSSING_GENERAL_GEOMETRY) {
        // the gradient guard (spec const 144): ||A_f||_F ||A_f^-1||_F over the active block
        float matrix_square = 0.0;
        float inverse_square = 0.0;
        for (int column_index = 0; column_index < int(DIMENSION); column_index++) {
            for (int row_index = 0; row_index < int(DIMENSION); row_index++) {
                float element = fluid_correction_matrix[column_index][row_index];
                float inverse_element = fluid_correction_inverse[column_index][row_index];
                matrix_square  += element * element;
                inverse_square += inverse_element * inverse_element;
            }
        }
        wall_crossing_condition_estimate = sqrt(matrix_square * inverse_square);
        if (WALL_CROSSING_CONDITION_LIMIT > 0.0 && wall_crossing_condition_estimate > WALL_CROSSING_CONDITION_LIMIT) {
            fluid_correction_inverse = mat3(1.0);
            return false;
        }
    }
    float frobenius_squared = 0.0;
    for (int row_index = 0; row_index < 3; row_index++) {
        for (int column_index = 0; column_index < 3; column_index++) {
            float element = fluid_correction_inverse[row_index][column_index];
            frobenius_squared += element * element;
        }
    }
    float frobenius = sqrt(frobenius_squared);
    if (frobenius > REGULARIZATION_MAX_FROBENIUS_NORM) {
        fluid_correction_inverse *= (REGULARIZATION_MAX_FROBENIUS_NORM / frobenius);
    }
    return true;
}

// the symmetric matrix of the six stored entries (helpers.glsl unpack_correction_inverse's convention)
mat3 wall_crossing_symmetric_matrix(vec4 diagonal_and_xy, vec4 xz_and_yz) {
    return mat3(
        vec3(diagonal_and_xy.x, diagonal_and_xy.w, xz_and_yz.x),
        vec3(diagonal_and_xy.w, diagonal_and_xy.y, xz_and_yz.y),
        vec3(xz_and_yz.x,       xz_and_yz.y,       diagonal_and_xy.z));
}

// dp/drho of the Tait EOS at a density
float wall_crossing_sound_speed_squared(float density, MaterialParameters parameters) {
    return (POWER_PARAMETER * parameters.eos_constant / parameters.rest_density)
         * pow(density / parameters.rest_density, POWER_PARAMETER - 1.0);
}
#endif  // WALL_CROSSING
