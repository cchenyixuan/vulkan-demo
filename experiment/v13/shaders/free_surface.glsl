#ifndef FREE_SURFACE_GLSL_INCLUDED
#define FREE_SURFACE_GLSL_INCLUDED

// ============================================================================
// free_surface.glsl - numerics.free_surface: true.
//
// Included by the FREE_SURFACE builds only (compile_shaders_v13.py: force_free_surface,
// force_segment_free_surface, correction_density*_free_surface); the plain builds do
// not see this file and stay byte-identical.
//
// What goes wrong at a free surface without it (dam break in the tank of
// DualSPHysics' CaseDambreak, dx 4.44 mm, 0.43 s, against DualSPHysics v6.0 on
// the same case):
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
//     A particle whose M_i is singular (|det| at or below the regularisation
//     threshold: one to three particles on their own, a string, a single layer
//     of spray) has lambda_i = 0 and is a free-surface particle like any other:
//     plain sums, the density reinitialisation of item 5, no shift. The first
//     sweep stores the identity as its inverse, as in the plain builds, and
//     marks it in the spare third entry of the second correction_inverse word;
//     force.comp reads the mark.
//     (Until 2026-12-29 such a particle counted as interior, lambda_i = f_i,
//     because the identity stood in for its inverse. Nothing reinitialised its
//     density, and the continuity equation with the neighbour volume m / rho_j
//     ran away in small groups that drift apart: SPHERIC test 2, every fluid
//     particle below 950 kg/m^3 was such a particle - 860 to 950 kg/m^3 at
//     10 mm, pairs and triplets at 41 to 500 kg/m^3 at 5 mm, i.e. at the
//     tension floor of the equation of state, -308 kPa, with 2 to 24 times the
//     volume, thrown out at up to 350 m/s when they met water again.
//     claude/free_surface_dam_break.md, section 8.5.)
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
//  5. No density deficit at a free-surface particle. The uncorrected continuity
//     equation of item 2 obeys d ln(rho_i) / dt = d C_i / dt, C_i = sum_j V_j W_ij:
//     a particle whose neighbourhood empties (a film that is stretched, a particle
//     that leaves a wall or the water body) loses density with it, down to
//     exp(-0.95) rho0 = 386 kg/m^3 when alone, and the equation of state turns that
//     into a tension of the order of 100 kPa. That tension pulls a thin film into
//     the wall it lies on (dam break, 2.22 mm: up to 6,300 fluid particles inside
//     the obstacle's wall layers, some thrown out at 9 to 18 m/s and lost) and
//     makes detached particles collide violently when they meet water again.
//     Every step, after the continuity equation, a free-surface particle's density
//     is reinitialised (Rezavand, Zhang & Hu 2022, Comput. Phys. Commun. 281,
//     108507, eq. 2.17, their rule for free-surface flows):
//         rho_i = s_i + max(0, rho*_i - s_i) rho0 / rho*_i,   s_i = rho0 min(C_i, 1)
//     rho* = the continuity equation's density, C_i with the particle itself. The
//     emptier the neighbourhood, the faster a deficit (or an excess) is removed;
//     a particle on its own returns to rho0. The paper applies it to every
//     particle; here a particle inside the fluid keeps the continuity equation's
//     density untouched.
//     (Tried and not used: the pressure of free-surface particles clamped at zero
//     with the density left alone - a particle with a deficit then meets no
//     resistance until the deficit is filled, and runs deep into walls and water;
//     the density clamped at rho0 from below - adds energy, 1.1 % after the
//     impact on the obstacle.)
//
//  6. A wall does not pull on the fluid: a fluid-wall pair enters the pressure
//     force with max(P_i + P_w, 0) (force.comp). With adami walls P_w is the
//     neighbouring fluid's own pressure, so a film in slight tension would be
//     drawn towards the wall particles by twice its tension. Ramachandran & Puri
//     (2019, Comput. Fluids, arXiv:1612.05901, section 4.8) clamp the wall
//     pressure at zero in their dam break so that the fluid does not stick to
//     the walls, and DualSPHysics keeps the density of its boundary particles at
//     or above rho0 for the same reason; with the wall pressure alone clamped the
//     particle's own tension still acts (measured: the intrusion drops by a
//     quarter to a third instead of vanishing), hence the pair.
//     Where this is physical and where not: the pressure here is the gauge
//     pressure, zero at the free surface. Where air reaches the wall (a film, a
//     contact line, a jet climbing a wall) it cannot fall below zero, and a wall
//     that does not pull is the physical statement. Water that air cannot reach
//     does hold tension against a wall; there the clamp lets the fluid leave the
//     wall at zero gauge pressure. In a closed domain, where negative pressure at
//     a wall is ordinary, that would open gaps - this configuration is not for
//     closed domains.
//     (Tried 2026-12-29 and not used: the clamp for free-surface particles only,
//     a submerged particle keeping P_i + P_w. The dam break to 0.45 s does not
//     tell the two apart, but in the run to 1.5 s the submerged particles of the
//     jet on the end wall, in tension, are drawn into the wall again - 3 to 10
//     times as many fluid particles inside the wall, six times the loss over the
//     wall top: claude/free_surface_dam_break.md, section 7.6. A pressure-
//     extrapolated wall that pulls has nothing that stops the particle it pulls.)
//
// A separate configuration. Items 1 to 4 are the published free-surface rules of
// the delta-plus-SPH family. Items 5 and 6 are extra treatments (a relaxation of
// the density of free-surface particles and a one-sided wall pair) that belong to
// this configuration alone: the default builds have none of this file.
//
// Volume convention. The particle volume of this solver is calibrated so that the
// kernel sum WITHOUT the particle itself is 1 on the rest lattice
// (case_loader_v13._calibrate_particle_volume: V = 1 / sum_{j != i} W; 1.083 dx^3
// in 3-D at h = 4 dx, 1.13 dx^2 in 2-D at h = 5 dx). The kernel gradient
// correction absorbs that factor inside the fluid. The papers' quantities belong
// to volumes whose kernel sum WITH the particle is 1 (dx^d on the lattice); the
// ratio of the two volumes is f_i = 1 / (1 + V_i W(0))
// (physical_volume_fraction below), and it enters three times:
//     lambda_i      = f_i x (smallest eigenvalue of the stored matrix)
//     C_i           = f_i x (kernel sum of the first sweep + V_i W(0))
//     L_i           = f_i I for a free-surface particle (items 2 and 4: "no
//                     correction" is the plain sum with the papers' volume)
// so that lambda_i and C_i are 1 on the rest lattice and the plain sums of a
// free-surface particle join the corrected ones of its interior neighbours without
// a jump. (Until 2026-12-29 the factor was missing: lambda and C were 1.083 inside
// the fluid, the 0.98 rule of item 4 practically never applied, and the plain sums
// were 8.3 % too large.)
//
// The thresholds are the papers' values, not fitted to this solver (0.4 is
// quoted from memory of Sun et al. 2017 and still to be checked against the
// paper; 0.75 and 0.98 are checked).
// The stored inverse is capped at Frobenius norm 10 (then lambda_i <= 0.17 before
// and after the cap) and is the identity when M_i was singular; the mark of item 1
// then sets lambda_i = 0 (the identity alone would read as lambda_i = f_i, an
// interior particle).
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

// f_i of the volume convention above: the volume whose kernel sum with the particle itself is 1 on the rest
// lattice, as a fraction of this solver's calibrated particle volume.
float physical_volume_fraction(float particle_volume) {
    return 1.0 / (1.0 + particle_volume * evaluate_kernel(0.0));
}

// Smallest eigenvalue of M_i from its stored symmetric inverse (2-D: of the xy
// block; the zz entry is padding). 0 when the inverse is not positive definite.
// In this solver's volume convention: multiply by physical_volume_fraction for lambda_i.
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
// smallest_eigenvalue: lambda_i. concentration: C_i (both in the papers' volume convention, 1 on the rest lattice).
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

// Item 5: the density of a free-surface particle after the continuity step. continuity_density: rho*.
// concentration: C_i (the papers' volume convention, 1 on the rest lattice).
float reinitialised_free_surface_density(float continuity_density, float concentration, float rest_density) {
    float summation_density = rest_density * min(concentration, 1.0);
    return summation_density
         + max(0.0, continuity_density - summation_density) * rest_density / continuity_density;
}

#endif  // FREE_SURFACE_GLSL_INCLUDED
