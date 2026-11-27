// ============================================================================
// shift_correction.glsl - numerics.shift_correction (general geometry, round 3; claude/general_geometry_report.md
// section "第三轮"): when the particle shifting technique moves a particle by delta_r, its velocity and density are
// corrected to the new place by the Taylor expansion
//     v_i <- v_i + (grad v)_i . delta_r_i,      rho_i <- rho_i + (grad rho)_i . delta_r_i,
// with the corrected gradient of the code, (grad f)_i = sum_j (f_j - f_i) (x) (L_i grad W_ij) V_j (L_i the inverse of
// the correction matrix of the fluid and the walls, V_j = m_j / rho_j; a wall neighbour enters with the value the wall
// segment gives it: the velocity rule's extrapolation, the density rule's reflection).
//
// Included only by the SHIFT_CORRECTION builds (compile_shaders_v7.SHIFT_CORRECTION_VARIANTS): the crossing builds of
// correction_density_lean.comp and force_lean.comp, and predict.comp. Without the macro every module keeps its bytes,
// so numerics.shift_correction: off runs the modules it always ran.
//
// Spec const 150 = the algorithm (the host refuses 0 for these builds):
//   1 directional (A): the fused pass sums the shift (moved from force; it needs the positions, the densities and the
//     kernel sum the fused pass has), assembles delta_r after its loop (L_i and the kernel sum known) and stores it in
//     shift.xyz, with g_rho = (grad rho)_i . delta_r_i in shift.w (the density gradient the fused pass sums anyway,
//     completed with the wall pairs); force takes a_i = L_i delta_r_i before its loop and sums
//     g_v = sum_j (v_j - v_i) (grad W_ij . a_i) V_j;
//   2 gradient (B): the fused pass sums G_i = sum_j (v_j - v_i) (x) grad W_ij V_j, stores (grad v)_i = G_i L_i and
//     (grad rho)_i = L_i g_i in field_gradient (the generic per-particle gradient store below); force keeps the shift
//     and takes g_v = (grad v)_i . delta_r_i, g_rho = (grad rho)_i . delta_r_i after its loop.
// Either way force writes (g_v, g_rho) to shift_correction, and the next step's predict (its SHIFT_CORRECTION build)
// adds them to the velocity and the stored density of the particle before its kick, i.e. at the moment the shift is
// applied (the drift then carries the corrected velocity). The defrag command applies a pending correction first
// (predict's build with spec const 152 = 1) and zeroes the buffer, so a permutation of the pool never meets it.
// ============================================================================
#ifndef SHIFT_CORRECTION_GLSL
#define SHIFT_CORRECTION_GLSL

layout(constant_id = 150) const uint SHIFT_CORRECTION_MODE = 1u;
const bool SHIFT_CORRECTION_DIRECTIONAL = (SHIFT_CORRECTION_MODE == 1u);
const bool SHIFT_CORRECTION_GRADIENT    = (SHIFT_CORRECTION_MODE == 2u);
// spec const 151 (unit tests, V7_SHIFT_CORRECTION_PRESCRIBED=1): 1 = the correction takes the displacement the host
// wrote to shift.xyz instead of the shift the step computes (A: the fused pass keeps it; B: force uses it and does not
// overwrite it)
layout(constant_id = 151) const uint SHIFT_CORRECTION_PRESCRIBED_SHIFT = 0u;
const bool SHIFT_CORRECTION_PRESCRIBED = (SHIFT_CORRECTION_PRESCRIBED_SHIFT != 0u);

layout(std430, set = 0, binding = 16) buffer ShiftCorrectionBuffer {
    // per fluid particle (g_v.xyz, g_rho): written by force, added by the next predict (and zeroed by the defrag's
    // apply). Not permuted by defrag, not carried by the transport (force recomputes it for every own particle, an
    // installed migrant included, before the next predict reads it); part of the restart state of such a slab.
    vec4 shift_correction[];
};

// ---- the generic per-particle gradient store (B; the micropolar spin gradient will take a second field) ----
// field f of particle p: DIMENSION vec4, column c = (d u / d x_c (xyz: the vector field u), d s / d x_c (w: the scalar
// field s)) at field_gradient[(p * FIELD_GRADIENT_FIELDS + f) * DIMENSION + c]: 16-byte rows, 2-D 32 bytes and 3-D 48
// bytes per field. Field 0 = (velocity, density). Transient: written by the fused pass, read by force of the same step.
layout(std430, set = 0, binding = 17) buffer FieldGradientBuffer {
    vec4 field_gradient[];
};
const uint FIELD_GRADIENT_FIELDS = 1u;
const uint FIELD_GRADIENT_VELOCITY_DENSITY = 0u;

uint field_gradient_row(uint particle_id, uint field, uint column) {
    return (particle_id * FIELD_GRADIENT_FIELDS + field) * DIMENSION + column;
}

// vector_gradient[c] = d u / d x_c (column c of grad u), scalar_gradient[c] = d s / d x_c
void field_gradient_store(uint particle_id, uint field, mat3 vector_gradient, vec3 scalar_gradient) {
    for (uint column = 0u; column < DIMENSION; column++) {
        field_gradient[field_gradient_row(particle_id, field, column)] =
            vec4(vector_gradient[column], scalar_gradient[column]);
    }
}

// (grad u) . d and (grad s) . d of the stored field, (xyz, w)
vec4 field_gradient_directional(uint particle_id, uint field, vec3 direction) {
    vec4 result = vec4(0.0);
    for (uint column = 0u; column < DIMENSION; column++) {
        result += direction[column] * field_gradient[field_gradient_row(particle_id, field, column)];
    }
    return result;
}

// ---- accumulation helpers: in 2-D only x and y are summed (every z term is exactly 0 there) ----
void shift_correction_accumulate(inout vec3 sum, vec3 term) {
    if (DIMENSION == 2u) {
        sum.xy += term.xy;
    } else {
        sum += term;
    }
}

// sum += V (difference (x) kernel_gradient): column c += V kernel_gradient_c difference
void shift_correction_accumulate_outer(inout mat3 sum, vec3 difference, vec3 kernel_gradient, float volume) {
    if (DIMENSION == 2u) {
        sum[0].xy += (volume * kernel_gradient.x) * difference.xy;
        sum[1].xy += (volume * kernel_gradient.y) * difference.xy;
    } else {
        sum[0] += (volume * kernel_gradient.x) * difference;
        sum[1] += (volume * kernel_gradient.y) * difference;
        sum[2] += (volume * kernel_gradient.z) * difference;
    }
}

// A, one pair of the shift in the fused pass (force's pair expressions): the three raw-gradient sums
//   gradient_sum  += grad W,   structure_sum += (0.2 crowding - disorder) grad W,   anti_sum += (r / dx) grad W
// (the kernel sum and the blend weight are known only after the loop: main = (1 + 0.1 kernel_sum) gradient_sum +
// structure_sum, see shift_correction_assemble_shift). A wall neighbour passes the rest density as its density.
void shift_correction_shift_pair(float distance, float kernel_value, vec3 kernel_gradient, float neighbor_density,
                                 float self_density, float delta_x, float kernel_value_at_delta_x,
                                 inout vec3 gradient_sum, inout vec3 structure_sum, inout vec3 anti_sum) {
    float distance_ratio = (distance - delta_x) / delta_x;
    float disorder = (distance_ratio > 0.0) ? 0.0 : distance_ratio * min(neighbor_density / self_density, 1.0);
    float crowding_ratio = (kernel_value_at_delta_x > 1e-12) ? kernel_value / kernel_value_at_delta_x : 0.0;
    float crowding_term = crowding_ratio * crowding_ratio;
    crowding_term *= crowding_term;
    shift_correction_accumulate(gradient_sum, kernel_gradient);
    shift_correction_accumulate(structure_sum, (0.2 * crowding_term - disorder) * kernel_gradient);
    shift_correction_accumulate(anti_sum, (distance / delta_x) * kernel_gradient);
}

// A: delta_r = L_i (pst V_0 [-w ((1 + 0.1 k) gradient_sum + structure_sum) + (1 - w) anti_coefficient anti_sum]),
// k = the kernel sum, w = clamp(k, 0, 1)^4, pst = CFL C_main 2 h^2: force's shift (main and anti blended by w)
vec3 shift_correction_assemble_shift(mat3 correction_inverse, float kernel_sum, vec3 gradient_sum,
                                     vec3 structure_sum, vec3 anti_sum, float volume) {
    if (!USE_PST) return vec3(0.0);
    float blend_weight = clamp(kernel_sum, 0.0, 1.0);
    blend_weight *= blend_weight;
    blend_weight *= blend_weight;
    float base = CFL_NUMBER * PST_MAIN_SHIFT_COEFFICIENT * 2.0 * (SMOOTHING_LENGTH * SMOOTHING_LENGTH) * volume;
    vec3 main_sum = (1.0 + 0.1 * kernel_sum) * gradient_sum + structure_sum;
    vec3 raw = base * ((1.0 - blend_weight) * PST_ANTI_SHIFT_COEFFICIENT * anti_sum - blend_weight * main_sum);
    return correction_inverse * raw;
}

// the symmetric matrix of the six stored entries of L_i
mat3 shift_correction_symmetric(float xx, float yy, float zz, float xy, float xz, float yz) {
    return mat3(vec3(xx, xy, xz), vec3(xy, yy, yz), vec3(xz, yz, zz));
}

#endif  // SHIFT_CORRECTION_GLSL
