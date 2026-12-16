// ============================================================================
// micropolar.glsl - the micropolar terms on wall_boundary crossing (claude/micropolar_crossing_report.md, round 1).
// Included only under #ifdef MICROPOLAR, after common.glsl / helpers.glsl (and wall_boundary.glsl where the kernel
// has it), by the MICROPOLAR builds of compile_shaders_v7.MICROPOLAR_VARIANTS (<module>_micropolar.comp.spv). No
// other build sees this file: the Newtonian SPIR-V keeps its bytes.
//
// Model (Eringen's equations in the coefficients of Bender et al. 2019):
//
//   Dv/Dt       = -(1/rho) grad p + nu lap v + c curl w + g
//   Theta Dw/Dt =  xi lap w + c (curl v - 2 w),          c = nu + nu_t
//
//   nu    = MaterialParameters.viscosity            (= (mu + kappa) / rho0)
//   nu_t  = MaterialParameters.viscosity_transfer   (may be negative; c = kappa / rho0 >= 0; c = 0: Newtonian)
//   xi    = MaterialParameters.viscosity_rotation   (= gamma / rho0)
//   Theta = MICROPOLAR_THETA, spec constant 21 of common.glsl (= j)
//
// Discrete operators, per pair inside force_lean.comp's two segments, with G_ij = M_i grad W_ij (the corrected kernel
// gradient), r_ij = r_i - r_j, V_j = m / rho_j (a wall record: its volume):
//
//   (curl w)_i = sum_j V_j (w_i - w_j) x G_ij
//   (curl v)_i = sum_j V_j (v_i - v_j) x G_ij
//   (lap  w)_i = 2 sum_j V_j (w_i - w_j) (r_ij . G_ij) / (r_ij^2 + EPS_H_SQUARED)
//
// The curls have the physical sign: v = Omega x r gives curl v = +2 Omega.
//
// Walls (wall_boundary crossing; the wall records store no field): a wall pair's differences come from the wall
// rule f_j = alpha_w f_i + beta_w f_w with a prescribed value, alpha_w = 1 - 1 / t_ij, beta_w = 1 / t_ij, t_ij = the
// fraction of the segment i -> j at the wall's crossing (1 / t_ij = 1 + depth_ratio):
//
//   w_i - w_j = (w_i - w_b) / t_ij       in xi lap w and in c curl w; w_b = the body's micro-rotation
//   v_i - v_j = the viscous term's       in c curl v (the same velocity difference, not computed again)
//
// w_b (wall_crossing_body_micro_rotation below): 0 (no spin, the default of every body, turning ones too) or, with the
// body's key micro_rotation: follow, the body's angular velocity Omega_b; the host marks such a body with 1 in the w
// of the body table's row of Omega_b ([5 b + 1].w, 0 otherwise). micro_rotation: <numbers> gives w_b itself (a
// constant vector per body; 2-D: about z): the host then appends one row per body after the table's 5 B rows,
// [5 B + b] = (w_b, 1) for such a body and 0 for the others, and passes B as MICROPOLAR_GIVEN_ROTATION_BODIES
// (0 without such a body: the table is read as before). The pressure and density rows are unchanged.
//
// The free wall (physics.micropolar.wall_micro_rotation: free; the MICROPOLAR_FREE_WALL builds of force,
// <module>_micropolar_free_wall; claude/micropolar_mechanism_report.md, the scan of kappa): for a fluid without the
// diffusion of w (xi = 0) the equation of w has no wall condition, and a wall value in c curl w is a traction the
// fluid does not have. A wall pair then takes the fluid's own w continued linearly to the record's place,
//
//   w_i - w_j = G_w (r_i - r_j),   G_w = A_f^-1 sum_fluid V_j (w_j - w_i) grad W_ij   (component by component)
//
// with A_f^-1 the fluid-only matrix the pressure rule's one-sided gradient uses (wall_boundary.glsl; G_w = 0 where
// its inversion falls back: w_j = w_i). The sum over all pairs is then exact for a linear w beside a wall, and no
// body's micro-rotation is read. c curl v keeps the viscous rule's v_i - v_j. The loader refuses xi > 0 with it.
//
// Time integration: w is stored at half steps like v. predict kicks w^(n+1/2) = w^(n-1/2) + dt alpha^n; force
// evaluates alpha from v^(n+1/2), w^(n+1/2), rho^(n+1); bootstrap_half_kick sets w^(-1/2) = w^0 - dt/2 alpha^0.
//
// Spec constant ids: 21 MICROPOLAR_THETA (common.glsl), 171-188 here. Set 0 bindings 18, 19, 20, 21.
// ============================================================================

#ifndef SPH_MICROPOLAR_GLSL_INCLUDED
#define SPH_MICROPOLAR_GLSL_INCLUDED

// The replica layers, counted from the inner one, whose angular_velocity travels over a link: the layers whose fluid
// state feeds the receiver's force (the inner layer of the two-layer ghost). The host passes GHOST_LAYERS - 1 on a
// slab with a peer, 0 otherwise.
layout(constant_id = 171) const uint MICROPOLAR_REPLICA_LAYERS = 0u;
// The read-out of the force and torque on the wall bodies (off by default): > 0 = the number of bodies 0 .. n - 1
// whose wall pairs' sums force writes per particle into micropolar_readout (at most MICROPOLAR_READOUT_MAXIMUM_BODIES).
layout(constant_id = 172) const uint MICROPOLAR_READOUT_BODIES = 0u;
const uint MICROPOLAR_READOUT_MAXIMUM_BODIES = 4u;
// The bootstrap's pass of physics.micropolar.initial: half_vorticity (one dispatch of force before the bootstrap's
// own): force writes w = curl v / 2 into angular_velocity and nothing else.
layout(constant_id = 173) const uint MICROPOLAR_SPIN_FROM_VORTICITY = 0u;
// TEST ONLY (experiment/wall_crossing/micropolar_units.py; 0 in every run): a wall pair takes w_b from the linear
// field w(x) = offset + gradient x at the pair's crossing point instead of the body's micro-rotation, so a linear
// field of w is represented without a wall error (curl w = its analytic value, lap w = 0).
layout(constant_id = 174) const uint  MICROPOLAR_TEST_WALL_FIELD = 0u;
layout(constant_id = 175) const float MICROPOLAR_TEST_OFFSET_X = 0.0;
layout(constant_id = 176) const float MICROPOLAR_TEST_OFFSET_Y = 0.0;
layout(constant_id = 177) const float MICROPOLAR_TEST_OFFSET_Z = 0.0;
layout(constant_id = 178) const float MICROPOLAR_TEST_GRADIENT_XX = 0.0;      // d w_x / d x
layout(constant_id = 179) const float MICROPOLAR_TEST_GRADIENT_XY = 0.0;      // d w_x / d y
layout(constant_id = 180) const float MICROPOLAR_TEST_GRADIENT_XZ = 0.0;
layout(constant_id = 181) const float MICROPOLAR_TEST_GRADIENT_YX = 0.0;
layout(constant_id = 182) const float MICROPOLAR_TEST_GRADIENT_YY = 0.0;
layout(constant_id = 183) const float MICROPOLAR_TEST_GRADIENT_YZ = 0.0;
layout(constant_id = 184) const float MICROPOLAR_TEST_GRADIENT_ZX = 0.0;
layout(constant_id = 185) const float MICROPOLAR_TEST_GRADIENT_ZY = 0.0;
layout(constant_id = 186) const float MICROPOLAR_TEST_GRADIENT_ZZ = 0.0;
// A wall micro-rotation given as numbers (a body's key micro_rotation: <numbers>): the number of bodies B of the body
// table, whose buffer then holds B more rows after its 5 B rows (see "w_b" above). 0 = no body has one.
layout(constant_id = 187) const uint MICROPOLAR_GIVEN_ROTATION_BODIES = 0u;
// The diagnostics of physics.micropolar.diagnostics (off by default): force writes the two sums the energy terms
// need, curl v and lap w of every particle it writes acceleration for, into micropolar_diagnostics. Nothing the
// step reads changes.
layout(constant_id = 188) const uint MICROPOLAR_DIAGNOSTICS = 0u;

layout(std430, set = 0, binding = 18) buffer AngularVelocityBuffer {
    // (w_x, w_y, w_z, reserved); 2-D: only w_z. w^(n+1/2) between steps (predict's kick). Permuted by defrag,
    // transported with replicas / migrants / departed copies, part of the restart state.
    vec4 angular_velocity[];
};

layout(std430, set = 0, binding = 19) buffer AngularAccelerationBuffer {
    // (alpha_x, alpha_y, alpha_z, reserved), written by force for every particle it writes acceleration for, read by
    // the next predict. Permuted by defrag, part of the restart state, never transported (a migrant lands inside the
    // force band, which rewrites it before predict reads it).
    vec4 angular_acceleration[];
};

layout(std430, set = 0, binding = 20) buffer MicropolarReadoutBuffer {
    // Read-out (MICROPOLAR_READOUT_BODIES > 0; a 16-byte stub otherwise): per own particle slot p and body b two
    // vec4, [(p n + b) 2] = (the force on body b from p's wall pairs, T_z of the pressure + viscous pairs with the
    // raw kernel gradient) and [(p n + b) 2 + 1] = (the torque about the body's reference point, T_z of the viscous
    // pairs alone with the corrected gradient); the two w are diagnostics of the torque's parts.
    // Written by force for every particle it writes acceleration for (zeros away from the walls), summed on the
    // host. Transient: not permuted, not transported, not in the restart state.
    vec4 micropolar_readout[];
};

layout(std430, set = 0, binding = 21) buffer MicropolarDiagnosticsBuffer {
    // Diagnostics (MICROPOLAR_DIAGNOSTICS != 0; a 16-byte stub otherwise): per own particle slot p two vec4,
    // [2 p] = (curl v, 0) and [2 p + 1] = (lap w, 0), the sums of the last force pass. Summed on the host with the
    // particles' v and w into the energy terms. Transient: not permuted, not transported, not in the restart state.
    vec4 micropolar_diagnostics[];
};

#ifdef WALL_CROSSING
// w_b of a wall pair: the body's micro-rotation (0, Omega_b with micro_rotation: follow, or the given numbers), or the
// test field at the pair's crossing point.
vec3 wall_crossing_body_micro_rotation(uint body_id, vec3 crossing_point) {
    if (MICROPOLAR_TEST_WALL_FIELD != 0u) {
        return vec3(MICROPOLAR_TEST_OFFSET_X, MICROPOLAR_TEST_OFFSET_Y, MICROPOLAR_TEST_OFFSET_Z)
             + vec3(dot(vec3(MICROPOLAR_TEST_GRADIENT_XX, MICROPOLAR_TEST_GRADIENT_XY, MICROPOLAR_TEST_GRADIENT_XZ),
                        crossing_point),
                    dot(vec3(MICROPOLAR_TEST_GRADIENT_YX, MICROPOLAR_TEST_GRADIENT_YY, MICROPOLAR_TEST_GRADIENT_YZ),
                        crossing_point),
                    dot(vec3(MICROPOLAR_TEST_GRADIENT_ZX, MICROPOLAR_TEST_GRADIENT_ZY, MICROPOLAR_TEST_GRADIENT_ZZ),
                        crossing_point));
    }
    if (MICROPOLAR_GIVEN_ROTATION_BODIES != 0u) {
        vec4 given_rotation = wall_bodies[5u * MICROPOLAR_GIVEN_ROTATION_BODIES + body_id];   // (w_b, 1 = given)
        if (given_rotation.w != 0.0) return given_rotation.xyz;
    }
    vec4 angular_velocity_follow = wall_bodies[5u * body_id + 1u];           // (Omega_b, 1 = follow)
    vec3 micro_rotation = angular_velocity_follow.w * angular_velocity_follow.xyz;
    if (DIMENSION == 2u) micro_rotation.xy = vec2(0.0);
    return micro_rotation;
}
#endif

// ----------------------------------------------------------------------------
// Transport of angular_velocity (a slab with a peer; the release layout only: GHOST_LAYERS >= 2, LEAN_TRANSPORT,
// COMPACT_GHOST_LISTS, PACKED_REPLICAS).
//
//   replicas  layers 0 .. MICROPOLAR_REPLICA_LAYERS - 1: three words (w_x, w_y, w_z) per replica in
//             ghost_packed_words, in a block of its own AFTER the 2 * 8 * GHOST_LAYERS * R words of the replica
//             records (helpers.glsl packed_layer_base, unchanged): per direction d and layer l, 3 R words at
//             packed_angular_velocity_base(d, l), record of region slot s at + 3 s. Outbox in phase A, inbox in
//             phase C, like the records. The layers beyond carry no w: nothing reads it.
//   migrants  the angular_velocity slot of the migrant region travels as its SoA segment, like the other lean fields.
//   departed  ghost_send copies it with the departed copy (local, no transport).
//
// angular_acceleration never travels (see its buffer comment).
// ----------------------------------------------------------------------------
uint packed_angular_velocity_base(uint direction, uint layer) {
    return (2u * 8u * GHOST_LAYERS + (direction * MICROPOLAR_REPLICA_LAYERS + layer) * 3u) * REPLICA_REGION_SIZE;
}

void store_packed_angular_velocity(uint direction, uint layer, uint region_slot, vec3 value) {
    uint word = packed_angular_velocity_base(direction, layer) + 3u * region_slot;
    ghost_packed_words[word + 0u] = floatBitsToUint(value.x);
    ghost_packed_words[word + 1u] = floatBitsToUint(value.y);
    ghost_packed_words[word + 2u] = floatBitsToUint(value.z);
}

vec3 load_packed_angular_velocity(uint direction, uint layer, uint region_slot) {
    uint word = packed_angular_velocity_base(direction, layer) + 3u * region_slot;
    return vec3(uintBitsToFloat(ghost_packed_words[word + 0u]),
                uintBitsToFloat(ghost_packed_words[word + 1u]),
                uintBitsToFloat(ghost_packed_words[word + 2u]));
}

#endif  // SPH_MICROPOLAR_GLSL_INCLUDED
