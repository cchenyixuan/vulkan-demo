#ifndef FREE_SURFACE_GLSL_INCLUDED
#define FREE_SURFACE_GLSL_INCLUDED

// ============================================================================
// free_surface.glsl - numerics.free_surface: true.
//
// Included by the FREE_SURFACE builds only (compile_shaders_v13.py: force_free_surface,
// force_segment_free_surface, correction_density*_free_surface); the plain builds do
// not see this file and stay byte-identical.
//
// What goes wrong at a free surface without it (dam break in the SPHERIC test 2
// tank, dx 4.44 mm, 0.43 s, against DualSPHysics v6.0 on the same case):
//   * The plain shift follows the concentration gradient, which at a free surface
//     points out of the fluid. A shift does not change the density, so nothing
//     resists: the water level stands 3 cm (10 to 17 %) too high, the particle
//     number density falls to 0.73 of the rest lattice.
//   * That outward shift is also what keeps the surface calm. Without it the
//     corrected pressure gradient (P_i + P_j) L_i grad W throws surface particles
//     out (17 to 40 m/s): L_i is about 2 along the normal there, and the term
//     2 P_i L_i sum grad W V does not vanish.
//   * With the negative-pressure switch (P_j - P_i) a particle in tension feels
//     pressure differences only, so the level of the pressure under the surface
//     floats (0.3 to 0.6 rho g H too low).
//
// The free-surface build, every piece from the literature and from data the
// particle already holds (no new buffer, nothing more in the halo):
//
//  1. Free-surface particles. lambda_i = the smallest eigenvalue of the
//     renormalisation matrix M_i = sum_j V_j (r_j - r_i) (x) grad W_ij (Marrone
//     et al. 2010): 1 inside the fluid, about 0.5 on a flat free surface.
//     lambda_i <= 0.75 marks a free-surface particle. It is 1 / (largest
//     eigenvalue of the stored inverse L_i).
//
//  2. No kernel gradient correction for a free-surface particle: L_i = I in the
//     continuity equation (first sweep) and in pressure, viscosity and shift
//     (force). The uncorrected pair (P_i + P_j) grad W with the uncorrected
//     divergence is the standard weakly compressible scheme, whose pressure
//     gradient satisfies the free-surface condition by itself (Colagrossi,
//     Antuono, Le Touze 2009). Inside the fluid the correction stays.
//
//  3. The symmetric pressure form P_i + P_j for every particle (force.comp).
//
//  4. The shift (Sun, Colagrossi, Marrone, Zhang 2017, the delta-plus-SPH rule):
//         lambda_i <  0.4           no shift (spray, the tip of a jet)
//         0.4 <= lambda_i <= 0.75   the shift without its component along the
//                                   surface normal, (I - n (x) n) dr,
//                                   n = sum_j grad W_ij V_j / |.|
//         lambda_i >  0.75          the full shift, except
//     (Krimi, Jandaghian, Shakibaeinia 2020, eq. 14) no shift inside the fluid
//     where the concentration C_i = sum_j W_ij V_j (the particle itself
//     included) is below 0.98: a region that has thinned by 2 % is not thinned
//     further.
//
// The thresholds are the papers' values, not fitted to this solver (0.4 is
// quoted from memory of Sun et al. 2017 and still to be checked against the
// paper; 0.75 and 0.98 are checked).
// The stored inverse is capped at Frobenius norm 10 (then lambda_i <= 0.17 before
// and after the cap) and is the identity when M_i was singular (then lambda_i = 1,
// and the concentration of such a nearly isolated particle is far below 0.98: no
// shift, and no correction to switch off).
//
// Not in the shaders but needed with it (case.yaml): adami walls out of the
// density diffusion (numerics.wall_density_diffusion: none - a wall at rho0 is a
// sink of density under hydrostatic pressure: the water body is compacted by 10 %
// in 0.43 s), and a start from the pressure the fluid actually has
// (physics.initial_state: dam_break or hydrostatic), because nothing in the
// scheme damps the pressure wave of a wrong start any more.
// ============================================================================

const float FREE_SURFACE_EIGENVALUE_NO_SHIFT   = 0.4;
const float FREE_SURFACE_EIGENVALUE_TANGENTIAL = 0.75;
const float INTERIOR_CONCENTRATION_MINIMUM     = 0.98;

// Smallest eigenvalue of M_i from its stored symmetric inverse (2-D: of the xy
// block; the zz entry is padding). 0 when the inverse is not positive definite.
float smallest_eigenvalue_of_correction_matrix(mat3 correction_matrix_inverse) {
    float largest_of_inverse;
    float smallest_of_inverse;
    if (DIMENSION == 2u) {
        float mean = 0.5 * (correction_matrix_inverse[0][0] + correction_matrix_inverse[1][1]);
        float half_difference = 0.5 * (correction_matrix_inverse[0][0] - correction_matrix_inverse[1][1]);
        float radius = sqrt(half_difference * half_difference
                            + correction_matrix_inverse[0][1] * correction_matrix_inverse[0][1]);
        largest_of_inverse  = mean + radius;
        smallest_of_inverse = mean - radius;
    } else {
        // closed form for a symmetric 3x3 matrix (Smith 1961)
        float off_diagonal_squared = correction_matrix_inverse[0][1] * correction_matrix_inverse[0][1]
                                   + correction_matrix_inverse[0][2] * correction_matrix_inverse[0][2]
                                   + correction_matrix_inverse[1][2] * correction_matrix_inverse[1][2];
        float mean = (correction_matrix_inverse[0][0] + correction_matrix_inverse[1][1]
                      + correction_matrix_inverse[2][2]) / 3.0;
        vec3 diagonal_deviation = vec3(correction_matrix_inverse[0][0], correction_matrix_inverse[1][1],
                                       correction_matrix_inverse[2][2]) - vec3(mean);
        float deviation_squared = dot(diagonal_deviation, diagonal_deviation) + 2.0 * off_diagonal_squared;
        if (deviation_squared < 1e-12) {
            largest_of_inverse  = mean;
            smallest_of_inverse = mean;
        } else {
            float scale = sqrt(deviation_squared / 6.0);
            mat3 scaled_deviation = (correction_matrix_inverse - mat3(mean)) / scale;
            float half_determinant = clamp(0.5 * determinant(scaled_deviation), -1.0, 1.0);
            float angle = acos(half_determinant) / 3.0;
            largest_of_inverse  = mean + 2.0 * scale * cos(angle);
            smallest_of_inverse = mean + 2.0 * scale * cos(angle + 2.0943951023931953);   // + 2 pi / 3
        }
    }
    if (smallest_of_inverse <= 0.0 || largest_of_inverse <= 0.0) return 0.0;
    return 1.0 / largest_of_inverse;
}

// particle_shift: the plain shift of this step. kernel_gradient_sum: sum_j grad W_ij V_j (any positive factor).
// smallest_eigenvalue: lambda_i. concentration: sum_j W_ij V_j with the particle itself.
vec3 limit_shift_at_free_surface(vec3 particle_shift, vec3 kernel_gradient_sum, float smallest_eigenvalue,
                                 float concentration) {
    if (smallest_eigenvalue < FREE_SURFACE_EIGENVALUE_NO_SHIFT) return vec3(0.0);
    if (smallest_eigenvalue <= FREE_SURFACE_EIGENVALUE_TANGENTIAL) {
        float magnitude_squared = dot(kernel_gradient_sum, kernel_gradient_sum);
        // no normal (a symmetric thin sheet): no shift
        if (magnitude_squared * SMOOTHING_LENGTH * SMOOTHING_LENGTH < 1e-12) return vec3(0.0);
        vec3 surface_normal = kernel_gradient_sum * inversesqrt(magnitude_squared);
        return particle_shift - dot(particle_shift, surface_normal) * surface_normal;
    }
    if (concentration < INTERIOR_CONCENTRATION_MINIMUM) return vec3(0.0);
    return particle_shift;
}

#endif  // FREE_SURFACE_GLSL_INCLUDED
