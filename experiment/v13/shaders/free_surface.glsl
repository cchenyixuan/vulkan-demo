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
//     A particle of the first layer of fluid at a wall (wall concentration
//     C_w,i > 0.2, see item 7 for C_w) is not shifted below C_i = 1 (an extra
//     rule of this configuration, 2026-12-30). The wall particles count in C_i
//     and stand on their lattice, so C_i < 1 in the first layer is the gap
//     between the wall and the fluid. A shift into that gap works against the
//     wall's pressure, which sends the particle back with a velocity that the
//     continuity equation sees while it never saw the shift: the density at the
//     wall rises a little with every such cycle and the water body is lifted.
//     Still water 0.3 m deep in a tank, 2 s at dx 8.88 mm: with 0.98 for every
//     particle the centre of mass rises 2.1 mm in 1.6 s and goes on to 3.3 mm
//     (2.2 % more volume: until the whole body is below 0.98), the stray
//     velocities grow; with this rule it stays within 0.1 mm. The rise put
//     energy into the flow: g times 1 to 2 mm/s; the kinetic energy of the dam
//     break of SPHERIC test 2 at 0.5 s is 0.8 % lower with the rule.
//     (Tried: the threshold 1 for every particle - no rise either, but stray
//     velocities of 1.2 to 1.4 cm/s at 1.6 s, still growing, against 0.5 cm/s,
//     and no shift left wherever the fluid is thin; 1 for every particle with
//     wall neighbours, four layers - the centre still creeps up by 0.2 mm,
//     0.8 cm/s; 1 only away from the walls - the rise comes back, with noise.)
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
//     rho* = the continuity equation's density, C_i with the particle itself.
//     Above s_i the rule multiplies the deviation from rho0, an excess or a
//     deficit, by about C_i every step: the emptier the neighbourhood, the faster
//     it goes; a particle on its own returns to rho0. The paper applies it to
//     every particle; here a particle inside the fluid keeps the continuity
//     equation's density untouched.
//     A free-surface particle of the first layer of fluid at a wall (C_w,i > 0.2)
//     keeps no deficit at all:
//         rho*_i <= rho0:   rho_i = rho0
//     (an extra rule of this configuration, 2026-12-30). At a wall or at its
//     edge C_i is 0.85 to 0.97, the paper's rule then needs tens of steps for a
//     deficit that the flow renews every step, and the water hangs on the wall's
//     edge by its own tension, where air would get in. SPHERIC test 2, dx 10 mm,
//     the viscosity of water: the jet that leaves the box's upper front edge was
//     held on the edge with -3 to -16 kPa; the sensor on the box top behind the
//     edge read -3.2 kPa for 0.4 s where the measurement is zero. With the rule
//     -1.8 kPa; rms difference to the measurement at the three sensors next to
//     the box's edges 1.2 / 1.0 to 1.2 / 0.5 to 0.7 kPa instead of 1.6 / 1.5 /
//     1.3; lowest pressure in the tank -45 to -52 kPa instead of -87. The gauges
//     are unchanged within the run-to-run spread.
//     The rule is kept this narrow on the evidence of the gauges, and it takes
//     only half of the suction away:
//       - for every free-surface particle with wall neighbours (four layers) the
//         sensor behind the edge reads -0.3 kPa and the three sensors 0.96 /
//         0.50 / 0.47 kPa, but the wave that returns to the reservoir arrives
//         0.15 s late (3.99 s; measured 3.83 s; with this rule 3.88 to 3.91 s)
//         and the water climbs higher on the walls;
//       - for every free-surface particle, which is what "the gauge pressure at
//         a free surface is zero" asks for, nothing holds the sheet thrown up by
//         the box together: it reaches 2.0 m instead of 1.4, and the wave it
//         sends back is weaker and later (0.268 m at 2.63 s at the gauge 0.5 m
//         from the dam, six runs; 0.299 m at 2.37 s with the paper's rule, five
//         runs; measured 0.300 m at 2.27 s).
//     The same holds for a particle of the first layer that is not a
//     free-surface particle while its kernel is cut by the free surface
//     (C_i < 0.98, the threshold of item 4): rho*_i < rho0 gives rho_i = rho0; an
//     excess is left alone, the particle is an interior one (correction_density
//     .comp). A film two or three particles thick on a wall is all surface, but
//     lambda_i sees the wall particles and counts the film's lower layer as
//     interior. Under the tension that layer then kept, a film of two layers at
//     rest on a floor threw particles up at 2 to 3 m/s (dx 10 mm, 2 s: 67 of
//     63,120 above 5 cm). With the rule none, the fastest 0.4 to 1.1 m/s:
//     calmer, not at rest. SPHERIC test 2 at dx 10 mm, two runs with each
//     viscosity: no gauge and no sensor outside the spread of the runs
//     without it.
//     A side effect of the rule for the free-surface particles alone: the impact
//     on the box is sharper (a reading, not checked: the front's particles used
//     to arrive with a deficit that had to be filled before any pressure rose;
//     those at the wall now have none). Highest 10 ms frame at the lowest sensor
//     of the box's front during the impact, all runs at dx 10 mm with free-slip
//     walls: 12 to 17 kPa without the rule (17 runs), 13 to 48 kPa with it in
//     any width (28 runs; first layer: 13 and 14 kPa with the viscosity of
//     water, 43 and 18 kPa with 1e-3). With the rule as it stands, the interior
//     particles under a cut kernel included: 12 to 14 kPa (four runs, two
//     with each viscosity). Measured peak 10.2 kPa. Why the wider rule takes
//     the sharp frame away again was not looked into.
//     (Also tried and not used: the pressure of free-surface particles clamped at
//     zero with the density left alone - a particle with a deficit then meets no
//     resistance until the deficit is filled, and runs deep into walls and water.
//     claude/free_surface_dam_break.md, section 8.6.)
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
//  7. A wall is not entered. The pressure of an adami wall is extrapolated from
//     the fluid, so all the stiffness of the contact is the fluid particle's own
//     compressibility - and items 5 and 6 take that away from three kinds of
//     particle: a free-surface particle (its excess is relaxed every step, so it
//     has pressure only while it moves towards the wall), a particle in tension
//     (the wall pair is clamped at zero) and a particle at a contact line, where
//     the extrapolated wall pressure is negative. Measured on a single layer of
//     water at rest on the floor (dx 10 mm): the wall's hydrostatic term carries
//     half of its weight - exactly half on a flat wall, at any distance - and the
//     other half, a pressure of 0.65 rho g dx, exists only while the layer creeps
//     into the wall at 0.17 spacings per second; after one second it is through.
//     SPHERIC test 2: up to 260 fluid particles inside the box's wall layers
//     while a thin film runs over it, some falling through to its hollow core.
//     So the no-penetration condition is imposed directly, for every fluid
//     particle (force.comp). C_w,i = f_i sum_w V W_iw is the wall part of the
//     concentration, n_w = - sum_w grad W_iw V / |.| the wall normal. When
//         C_w,i >= 1/2
//     the velocity after this step's kick, relative to the wall's (the kernel
//     mean of the wall neighbours' velocities), and the shift lose their
//     component along -n_w. The first sweep sums C_w,i in place of the density
//     gradient, which no kernel reads, and stores it in that entry (so no new
//     buffer and nothing more in the halo); the wall normal and the wall's
//     velocity come from a second pass over the neighbours that only a particle
//     on a wall's surface makes. Written into the pair loops instead, the three
//     rules of this file that need the wall made a step 18 % slower; this way
//     0.55 % (2.22 mm dam break, one card). C_w = 1/2 is the wall's surface: half of the kernel
//     lies inside a flat wall when the particle's centre is on its surface, for
//     any kernel and any h / dx. A particle that pressure keeps at its rest
//     distance (half a spacing from the surface, C_w = 0.285 at h = 4 dx) never
//     meets the condition; a pressureless film settles onto the surface.
//     It is an inelastic contact: the momentum towards the wall is taken out and
//     appears in no pressure. With the threshold at the rest distance instead,
//     the first layer of fluid rests on the condition all the time, and the
//     kinetic energy of SPHERIC test 2 is 0.5 to 0.9 % lower at 0.5 s and 2 %
//     at 1 s; with C_w = 0.335 (3/8 of a spacing) 0.5 to 0.8 % at 1 s; at the
//     surface no difference was seen. At a convex edge of a wall C_w = 1/2 lies
//     inside the wall: a particle can cut such a corner by up to half a spacing.
//     (Tried and not used: only for free-surface particles and particles in
//     tension - at the contact line of still water, particles with a small
//     positive pressure are still squeezed into the wall and thrown out at 1 to
//     2.6 m/s; a free-surface particle in contact keeps its excess - the film
//     sinks as it thins, because the plain continuity equation conserves C_i;
//     a pressure floor of 0.65 rho g dx for a particle in contact - holds a layer
//     on open floor, fails where the film meets a vertical wall; a contact
//     pressure for a fluid-wall pair closer than 0.8 spacings - nothing enters
//     the wall, but the film is thrown about at 2 to 4 m/s.
//     claude/free_surface_dam_break.md, section 8.6.)
//
// A separate configuration. Items 1 to 4 are the published free-surface rules of
// the delta-plus-SPH family, except the wall rule at the end of item 4. Items 5
// to 7 are extra treatments (the density of free-surface particles, a one-sided
// wall pair, the no-penetration condition) that belong to this configuration
// alone: the default builds have none of this file.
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
// The thresholds 0.4, 0.75 and 0.98 are the papers' values, not fitted to this
// solver (0.4 is quoted from memory of Sun et al. 2017 and still to be checked
// against the paper; 0.75 and 0.98 are checked). Of this file's own three, 1
// for the shift at a wall is the rest lattice and 1/2 for the wall contact is
// the wall's surface; 0.2 for "the first layer at a wall" lies between the
// wall concentration of the first layer (0.27 to 0.34 for the kernels in use)
// and of the second (0.03 to 0.10) and was not varied on a flow (0.04, 0.127
// and 0.2 gave the same still water).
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
// Item 4: the same threshold for a particle of the first layer of fluid at a wall.
const float AT_WALL_CONCENTRATION_MINIMUM      = 1.0;
// Items 4 and 5: a particle of the first layer of fluid at a wall has a wall concentration C_w,i above this. Half a
// spacing from a flat wall C_w is 0.29 (3-D, h = 4 dx), 0.27 (3-D, h = 3.46 dx), 0.34 (2-D, h = 5 dx); one and a
// half spacings from it 0.05, 0.03 and 0.10.
const float WALL_FIRST_LAYER_CONCENTRATION     = 0.2;
// Item 7: the wall part of the concentration of a particle whose centre lies on the surface of a flat wall.
const float WALL_CONTACT_CONCENTRATION         = 0.5;

// ============================================================================
// Scheme variants and one-rule switches (2026-12-31, claude/free_surface_dam_break.md section 8.8). None of these
// macros is set in a tracked build: without them the preprocessed text, and with it the SPIR-V, is what it was.
// compile_free_surface_variants.py compiles a whole set of modules with some of them into a folder of its own
// (V13_SPV_DIR). They act in the FREE_SURFACE builds of both sweeps only.
//
// Scheme (at most one):
//   FREE_SURFACE_CORRECTION_THRESHOLD_BETWEEN_LAYERS   the threshold of lambda_i below which a particle takes the
//       plain sums (item 2) is 0.88 in 3-D; the shift and the reinitialisation keep 0.75. On a flat surface at rest
//       lambda_i is 0.778 in the second layer and 0.987 in the third (3-D, h = 4 dx): 0.75 lies on the second layer,
//       0.88 between the two. In 2-D (0.668 and 0.908, h = 5 dx) 0.75 lies between them already and stays.
//   FREE_SURFACE_THRESHOLD_BETWEEN_LAYERS              0.88 in 3-D for all three uses of the threshold.
//   FREE_SURFACE_BLENDED_PAIR_OWN                      the correction is blended instead of switched,
//       L~_i = w_i M_i^-1 + (1 - w_i) f_i I,  w_i = x^2 (3 - 2 x),  x = clamp((lambda_i - 0.75) / 0.25, 0, 1)
//       (w_i = 0 for a singular matrix), and the pressure pair of two fluid particles is P_i L~_i + P_j L~_j:
//       symmetric in the pair, so momentum is conserved, and the exact counterpart of the continuity equation with
//       L~_i, so the pair exchanges kinetic and compression energy without a remainder. The first sweep stores L~_i
//       in correction_inverse in place of M_i^-1 and lambda_i in the last entry of its second word; the second
//       sweep reads both, and L~_j of a fluid neighbour. A wall neighbour keeps L~_i and max(P_i + P_w, 0).
//   FREE_SURFACE_BLENDED_PAIR_CROSSED                  the same with the pair P_i L~_j + P_j L~_i (momentum only).
//   FREE_SURFACE_PLAIN_SUMS_REPAIR                     numerics.use_kcg_correction: false with the free-surface
//       build: lambda_i from the real M_i^-1 in both sweeps and L_i = f_i I for every particle. (Without the macro
//       the first sweep takes the identity before it looks for the free surface and finds none, and the second
//       takes I, not f_i I, inside the fluid.)
// (The pair (P_i + P_j) L_i of the tracked build is not symmetric where L_i differs from L_j, i.e. at the border
// between free-surface and interior particles and wherever M varies: neither momentum nor energy is conserved
// there.)
//
// One rule taken away (any number; R<n> as in section 8.8):
//   FREE_SURFACE_ABLATION_CORRECTED_SUMS            R1   a free-surface particle keeps its own M_i^-1 (blended
//                                                        schemes: w_i = 1); a singular one still takes f_i I
//   FREE_SURFACE_ABLATION_SINGULAR_AS_INTERIOR      R2   a singular M_i is an interior particle behind the identity
//   FREE_SURFACE_ABLATION_TENSION_SWITCH            R3   an interior particle at negative pressure takes its own
//                                                        pressure with the opposite sign in a fluid pair
//   FREE_SURFACE_ABLATION_SHIFT_SPRAY               R4   lambda_i < 0.4 is shifted like any free-surface particle
//   FREE_SURFACE_ABLATION_NO_SURFACE_SHIFT          R5   no shift for a free-surface particle (takes R4 with it)
//   FREE_SURFACE_ABLATION_SHIFT_THINNED_INTERIOR    R6   an interior particle is shifted at any concentration
//                                                        (the first layer at a wall keeps its own rule)
//   FREE_SURFACE_ABLATION_WALL_SHIFT_THRESHOLD      R7   the first layer at a wall is shifted from C = 0.98 up
//   FREE_SURFACE_ABLATION_NO_REINITIALISATION       R8   a free-surface particle keeps the continuity equation's
//                                                        density (the first layer at a wall keeps its own rule)
//   FREE_SURFACE_ABLATION_WALL_SURFACE_DEFICIT      R9   a free-surface particle of the first layer at a wall is
//                                                        reinitialised like any other
//   FREE_SURFACE_ABLATION_WALL_INTERIOR_DEFICIT     R10  an interior particle of the first layer under a cut kernel
//                                                        keeps its deficit
//   FREE_SURFACE_ABLATION_WALL_PAIR_PULLS           R11  a fluid-wall pair enters with P_i + P_w
//   FREE_SURFACE_ABLATION_WALL_PRESSURE_CLAMP       R11b a fluid-wall pair enters with P_i + max(P_w, 0)
//   FREE_SURFACE_ABLATION_WALL_ENTERED              R12  no no-penetration condition
//   FREE_SURFACE_ABLATION_REDUCED_SHIFT_LAW         P    the shift weight is 1 + 0.2 (W / W(dx))^4 alone: no
//                                                        disorder term, no 0.1 x kernel sum, no blend with the
//                                                        kernel sum's fourth power and no opposite shift
// ============================================================================
#if defined(FREE_SURFACE_THRESHOLD_BETWEEN_LAYERS) || defined(FREE_SURFACE_CORRECTION_THRESHOLD_BETWEEN_LAYERS)
const float FREE_SURFACE_EIGENVALUE_BETWEEN_LAYERS = 0.88;
#endif
// The threshold of lambda_i for the shift and the density reinitialisation ...
#ifdef FREE_SURFACE_THRESHOLD_BETWEEN_LAYERS
#define FREE_SURFACE_EIGENVALUE_SURFACE \
    ((DIMENSION == 2u) ? FREE_SURFACE_EIGENVALUE_TANGENTIAL : FREE_SURFACE_EIGENVALUE_BETWEEN_LAYERS)
#else
#define FREE_SURFACE_EIGENVALUE_SURFACE FREE_SURFACE_EIGENVALUE_TANGENTIAL
#endif
// ... and for the plain sums.
#if defined(FREE_SURFACE_THRESHOLD_BETWEEN_LAYERS) || defined(FREE_SURFACE_CORRECTION_THRESHOLD_BETWEEN_LAYERS)
#define FREE_SURFACE_EIGENVALUE_PLAIN_SUMS \
    ((DIMENSION == 2u) ? FREE_SURFACE_EIGENVALUE_TANGENTIAL : FREE_SURFACE_EIGENVALUE_BETWEEN_LAYERS)
#else
#define FREE_SURFACE_EIGENVALUE_PLAIN_SUMS FREE_SURFACE_EIGENVALUE_TANGENTIAL
#endif
#if defined(FREE_SURFACE_BLENDED_PAIR_OWN) || defined(FREE_SURFACE_BLENDED_PAIR_CROSSED)
#define FREE_SURFACE_BLENDED_CORRECTION
// The weight w_i of M_i^-1 in the blended correction: 0 at lambda_i <= 0.75, 1 at lambda_i >= 1.
float blended_correction_weight(float smallest_eigenvalue) {
#ifdef FREE_SURFACE_ABLATION_CORRECTED_SUMS
    return 1.0;
#else
    float ramp = clamp((smallest_eigenvalue - FREE_SURFACE_EIGENVALUE_TANGENTIAL)
                       / (1.0 - FREE_SURFACE_EIGENVALUE_TANGENTIAL), 0.0, 1.0);
    return ramp * ramp * (3.0 - 2.0 * ramp);
#endif
}
#endif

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
// at_wall: the particle belongs to the first layer of fluid at a wall.
vec3 limit_shift_at_free_surface(vec3 particle_shift, vec3 kernel_gradient_sum, float smallest_eigenvalue,
                                 float concentration, bool at_wall) {
#ifdef FREE_SURFACE_ABLATION_NO_SURFACE_SHIFT
    if (smallest_eigenvalue <= FREE_SURFACE_EIGENVALUE_SURFACE) return vec3(0.0);
#endif
#ifndef FREE_SURFACE_ABLATION_SHIFT_SPRAY
    if (smallest_eigenvalue < FREE_SURFACE_EIGENVALUE_NO_SHIFT) return vec3(0.0);
#endif
    if (smallest_eigenvalue <= FREE_SURFACE_EIGENVALUE_SURFACE) {
        float magnitude_squared = dot(kernel_gradient_sum, kernel_gradient_sum);
        // no normal (a symmetric thin sheet): no shift
        if (magnitude_squared * SMOOTHING_LENGTH * SMOOTHING_LENGTH < 1e-12) return vec3(0.0);
        vec3 surface_normal = kernel_gradient_sum * inversesqrt(magnitude_squared);
        return particle_shift - dot(particle_shift, surface_normal) * surface_normal;
    }
#if defined(FREE_SURFACE_ABLATION_SHIFT_THINNED_INTERIOR) || defined(FREE_SURFACE_ABLATION_WALL_SHIFT_THRESHOLD)
    // R6: an interior particle away from the walls is shifted at any concentration. R7: the first layer at a wall
    // takes the interior threshold. Both: every particle is shifted from the interior threshold up at a wall only.
    bool below_minimum = false;
#ifdef FREE_SURFACE_ABLATION_WALL_SHIFT_THRESHOLD
    if (at_wall) below_minimum = concentration < INTERIOR_CONCENTRATION_MINIMUM;
#else
    if (at_wall) below_minimum = concentration < AT_WALL_CONCENTRATION_MINIMUM;
#endif
#ifndef FREE_SURFACE_ABLATION_SHIFT_THINNED_INTERIOR
    if (!at_wall) below_minimum = concentration < INTERIOR_CONCENTRATION_MINIMUM;
#endif
    if (below_minimum) return vec3(0.0);
#else
    if (concentration < (at_wall ? AT_WALL_CONCENTRATION_MINIMUM : INTERIOR_CONCENTRATION_MINIMUM)) {
        return vec3(0.0);
    }
#endif
    return particle_shift;
}

// Item 5: the density of a free-surface particle after the continuity step. continuity_density: rho*.
// concentration: C_i (the papers' volume convention, 1 on the rest lattice). at_wall: the particle belongs to the
// first layer of fluid at a wall.
float reinitialised_free_surface_density(float continuity_density, float concentration, float rest_density,
                                         bool at_wall) {
    // at a wall a deficit is removed at once: the particle does not hang on the wall or on its edge
#ifndef FREE_SURFACE_ABLATION_WALL_SURFACE_DEFICIT
    if (at_wall && continuity_density <= rest_density) return rest_density;
#endif
#ifdef FREE_SURFACE_ABLATION_NO_REINITIALISATION
    return continuity_density;
#else
    // else the deviation from rho0 is relaxed, by about the factor C_i per step (above s_i)
    float summation_density = rest_density * min(concentration, 1.0);
    return summation_density
         + max(0.0, continuity_density - summation_density) * rest_density / continuity_density;
#endif
}

// Item 7, the wall's no-penetration condition for a particle whose wall concentration has reached
// WALL_CONTACT_CONCENTRATION. wall_kernel_gradient_sum: sum_w grad W_iw (any positive factor): it points into the
// wall. relative_velocity: the particle's velocity after this step's kick minus the wall's. Returns the velocity to
// take off (zero, or the component towards the wall); out_of_wall is the wall normal (zero without one).
vec3 wall_approach_velocity(vec3 wall_kernel_gradient_sum, vec3 relative_velocity, out vec3 out_of_wall) {
    out_of_wall = vec3(0.0);
    float gradient_squared = dot(wall_kernel_gradient_sum, wall_kernel_gradient_sum);
    if (gradient_squared <= 0.0) return vec3(0.0);
    out_of_wall = -wall_kernel_gradient_sum * inversesqrt(gradient_squared);
    return min(dot(relative_velocity, out_of_wall), 0.0) * out_of_wall;
}

#endif  // FREE_SURFACE_GLSL_INCLUDED
