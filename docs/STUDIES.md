# Axisymmetric volume studies

Axisymmetric field maps are useful for inspection, but an arithmetic average
of their r-z pixels is not a physical volume average. Pixels at larger radius
represent more material. The full surface-of-revolution volume element is

\[
dV = 2\pi r\,dr\,dz.
\]

With

\[
u=r^2, \qquad du=2r\,dr,
\]

the measure is

\[
dV=\pi\,du\,dz.
\]

## Segmentation-independent normalized sampling

`axisymmetric_volume_quadrature` uses four explicit integration controls:

```python
axisymmetric_volume_quadrature(
    profile,
    z_panels=8,
    z_order=2,
    radial_panels=8,
    radial_order=2,
)
```

These defaults are a useful demonstration configuration, not a declaration
of scientific convergence. The requested statistics must be checked under
refinement.

Define normalized axial position

\[
\zeta=\frac{z-z_{\min}}{z_{\max}-z_{\min}}, \qquad 0\leq\zeta\leq1.
\]

The interval in zeta is divided into `z_panels` equal panels, with a local
`z_order` Gauss-Legendre rule in each. Profile knots are not inserted as
additional integration boundaries. The radius at each physical z node is
obtained from the exact piecewise-linear target-profile interpolation.
Consequently, the number and normalized locations of axial samples do not
depend on how many rows represent the profile. A kink may lie inside a panel;
its numerical integration error is reduced by axial refinement.

At each z node define normalized enclosed-volume radius

\[
q=\frac{u}{R(z)^2}=\frac{r^2}{R(z)^2}, \qquad 0\leq q\leq1.
\]

The q interval is divided into `radial_panels` equal panels with a local
`radial_order` rule in each. Thus

\[
r=R(z)\sqrt q,
\qquad
du=R(z)^2\,dq,
\]

and every physical weight is

\[
w=\pi\,w_z^{(\mathrm{physical})}R(z)^2w_q.
\]

There is no additional factor of r, \(2\pi\), or one half. For ordinary
profiles with nonzero interior, the field-sample count is exactly

```text
z_panels * z_order * radial_panels * radial_order.
```

It is independent of the number of target-profile segments. The quadrature
stores all four controls, total axial and radial node counts, physical points
and weights, and the per-point `zeta` and `q` coordinates as immutable
provenance.

## Exact target volume and numerical volume

Quadrature weights represent the smooth circular revolution of the
piecewise-linear `target_profile`. `target_profile_volume` independently sums
the exact frustum formula

\[
V_i=\frac{\pi\Delta z}{3}(r_0^2+r_0r_1+r_1^2).
\]

Because normalized axial panels do not automatically stop at profile knots,
low-resolution numerical quadrature need not reproduce this exact target
volume. `AxisymmetricVolumeQuadrature.volume`, `target_profile_volume`, and
`relative_volume_error` make that distinction explicit. Numerical volume
must converge toward the exact target-profile value under axial refinement.

Neither volume is the volume enclosed by the finite-`n_azimuth` polygonal
`TriangleMesh`. Target-profile approximation, finite-azimuth mesh geometry,
volume sampling, and triangle surface integration remain distinct.

For spherical-cap reactor bottoms, the target-geometry control `n_bottom` is
independent of the study-quadrature controls `z_panels`, `z_order`,
`radial_panels`, and `radial_order`. Changing `n_bottom` changes the
piecewise-linear target approximation but does not change the sample count for
fixed study controls.

## Target-boundary clearance

Each quadrature stores `target_boundary_clearance`, the same meridional
piecewise-linear target-profile distance used by field maps. It includes
positive-radius endpoint caps and excludes the symmetry axis. The convenience
properties `minimum_target_boundary_clearance` and
`normalized_minimum_target_boundary_clearance` summarize the closest sample;
the normalized value uses the maximum target-profile radius.

This is target-profile clearance, not distance to the finite triangular mesh.
It does not prove fixed triangle-quadrature accuracy. Increasing axial or
radial sampling generally moves some Gauss nodes closer to caps, walls,
corners, profile kinks, or tips. A higher volume rule can therefore expose
more surface-field integration error, even while improving volume sampling.

## Axisymmetric field representation

For axial uniform magnetization, the desired smooth-target field is
axisymmetric. S6-A evaluates representative points in the phi=0 plane and
assigns their weights to the full target volume. A finite-azimuth mesh has
only discrete rotational symmetry, so `n_azimuth` convergence remains
independent and mandatory.

For transverse or oblique magnetization, a single phi=0 slice does not
represent a full-volume distribution. The evaluator therefore requires the
transverse-to-total magnetization ratio to be no larger than `1e-12`. This is
an axisymmetric-study representation assumption, not a restriction of the
magnetostatic solvers.

## Volume-weighted statistics and distributions

`axisymmetric_volume_statistics` uses physical volume weights directly. Its
default quantity is

\[
x_\parallel=\frac13-N_\parallel,
\]

which satisfies

\[
B_{\mathrm{DDF},z}=\mu_0M_zx_\parallel
\]

for axial uniform magnetization. Scalar H, local-DDF components, and
`N_parallel` are also supported. Never substitute unweighted sample counts or
image pixels for volume weights.

`WeightedScalarStatistics` returns exact deterministic statistics of the
supplied discrete weighted sample. Standard deviation is the population
value. Sign fractions use exact comparisons with zero. Weighted quantiles use
the deterministic empirical CDF: sort values in stable ascending order,
define

\[
C_i=\frac{\sum_{j\leq i}w_j}{\sum_jw_j},
\]

and return the first observed value for which \(C_i\geq p\). The convention is
not an interpolation of the continuous liquid distribution.

Interpreting p05, p50, p95, or sign fractions as continuous-volume properties
requires explicit sampling-convergence tests. Smooth moments can be exactly
or accurately integrated while empirical distribution statistics remain
sparse and visibly unconverged. Distribution convergence need not be
monotonic.

When `x_parallel` is near zero it is a cancellation residual, so convergence
must be assessed on x itself rather than inferred only from H. See the
cancellation discussion in [NUMERICS.md](NUMERICS.md#ddf-cancellation-sensitivity).

## Field-integration policy for scientific studies

`TriangleQuadratureSolver` output is not automatically field-converged for a
volume study. A scientifically reported volume statistic must use one of:

1. `AnalyticTriangleSolver`, for uniform magnetization on the supplied planar
   triangle mesh, after separately converging that mesh geometry;
2. `AdaptiveTriangleQuadratureSolver` or an independently exact reference at
   the study observation points; or
3. `TriangleQuadratureSolver` after demonstrating agreement with a reference
   method on the exact same point set, to tolerances relevant to every
   reported statistic.

For uniform-M geometry sweeps, the analytical solver is preferred because it
removes numerical integration error for every constant-charge planar face. It
does not make a finite polygonal mesh exact for its intended smooth target.
The generic evaluator continues to accept all solvers. Fixed quadrature is
useful for diagnostics and validated regimes, but finite output and positive
target clearance are not accuracy certificates. Fixed-versus-reference
comparisons must not silently use different observation points.

## Three independent convergence studies

A reactor comparison must distinguish:

1. **Volume-sampling convergence:** refine z and q panels/orders while keeping
   the target geometry and field method fixed. Check moments and empirical
   distributions separately.
2. **Field-integration convergence:** compare fixed, adaptive, analytical, or
   independently exact surface integration on the same observation points.
   Refining the volume rule alone does not improve the field at any point.
3. **Target-geometry convergence:** refine `n_azimuth` and curved meridional
   geometry such as `n_bottom`, while controlling volume sampling
   independently.

None of these establishes either of the others.

## Reactor mesh-convergence calibration

`examples/reactor_mesh_convergence.py` calibrates the physical mesh geometry
used by later uniform-magnetization reactor studies.  It uses
`AnalyticTriangleSolver`, which removes per-triangle surface-quadrature
convergence for the supplied planar mesh.  This does not remove either of the
two remaining geometry approximations:

1. `n_azimuth` controls the polygonal approximation made when every target
   profile is revolved;
2. `n_bottom` controls the piecewise-linear meridional approximation of a
   smooth spherical-cap target profile.

For caps the study reports target-profile minus smooth-volume error separately
from mesh minus target-profile volume error.  Equal-volume reactor heights
remain normalized by analytical smooth volume and are never adjusted to
compensate either finite mesh.

Production mesh settings are selected from stability of the complete
volume-weighted `x_parallel` distribution.  Moment, quantile, spread, and sign
fraction differences are judged in absolute dimensionless x units.  In
particular, `x_parallel = 1/3 - N_parallel` may be small through cancellation,
so a large relative change in x can represent only a small absolute change in
the demagnetizing factor.  Same-point `n_azimuth` comparisons additionally use
a volume-weighted RMS field difference; isolated `n_bottom` comparisons do
not use pointwise differences because changing the target profile changes the
observation points.

The calibration deliberately holds the volume study rule fixed while the
mesh is refined.  Volume/distribution sampling is an independent convergence
dimension and is calibrated separately in S6-E-B; mesh refinement results
must not be interpreted as that later sampling study.

The frozen calibration applies to the currently intended depth domain:

- cones: $0 \leq h/R \leq 1.5$;
- spherical caps: $0 < h/R \leq 1.0$.

It covers the existing fixed-envelope and equal-smooth-volume comparison
families. Materially deeper cones require additional mesh calibration; these
settings are not claimed to be universal for arbitrary cone depth.

The completed S6-E-A calibration tested flat, conical, shallow-cap,
medium-cap, and hemispherical cases under both comparison conventions. Direct
production-versus-finite-reference comparisons met every declared absolute x
tolerance with the selected controls:

- production: `n_azimuth=96` and spherical-cap `n_bottom=16`;
- reference: `n_azimuth=256` and spherical-cap `n_bottom=96`.

The reference controls are intended for occasional convergence spot checks,
not every production sweep point. The `n_bottom` control applies only to
spherical caps. Combined production/reference comparisons for all five
representative caps were repeated with both the 256-point primary volume rule
and the 576-point dense rule. Both rules supported the same mesh selection;
this agreement does not establish volume-sampling convergence.

Finite-reference agreement and estimated convergence to infinite geometry
resolution are distinct evidence. An independent review challenged selected
`n_azimuth=256` results with `n_azimuth=384` and selected `n_bottom=96`
results with `n_bottom=128`. The residual reference corrections were small
enough to support the finite reference settings for the declared production
tolerances. For azimuthal moment-like quantities, the tightest estimated
production error to the infinite-resolution limit was approximately
`1.72e-4` for the fixed-envelope cone at `h/R=1.5`, against the `2e-4`
moment tolerance. This margin is adequate but is the tightest calibrated
margin.

## Reactor volume-sampling calibration

`examples/reactor_volume_sampling_convergence.py` performs the separate
S6-E-B calibration of the axisymmetric volume/distribution sampling rule. The
mesh settings are frozen at the S6-E-A production values throughout its main
study: `n_azimuth=96` and, for spherical caps, `n_bottom=16`. It uses
`AnalyticTriangleSolver`. Consequently, only `z_panels`, `z_order`,
`radial_panels`, and `radial_order` change in the main comparisons.

The representative set deliberately covers both reactor normalizations and
the complete calibrated depth range. At fixed `R=1`, `T=2` it contains the
flat reactor; cones at `h/R=0.5`, `0.7`, and `1.5`; and spherical caps at
`h/R=0.1`, `0.5`, and `1.0`. At fixed smooth volume `V=2*pi` it contains cones
at `h/R=1.1` and `1.5` and caps at `h/R=0.1` and `1.0`. The `0.7` and `1.1`
cone depths are intentionally awkward with respect to the tested normalized
axial panel sequences. They prevent favorable profile-knot alignment from
deciding the common rule.

Sampling rules with different controls have different observation points.
S6-E-B therefore never forms pointwise field differences between rules.
Convergence is judged from direct absolute differences in the existing
volume-weighted `x_parallel` moments, empirical weighted-CDF quantiles,
`p95-p05`, and sign fractions. Quantiles and sign fractions can converge
stepwise or non-monotonically, so no asymptotic power law is assigned to
them. Richardson-like residual estimates are reported only for moment
sequences that exhibit a credible smooth power law.

The primary isotropic sequence uses second-order Gauss-Legendre rules and
`z_panels=radial_panels` equal to `4`, `6`, `8`, `12`, `16`, `24`, `32`, `48`,
and `64`. The previous 48-panel, 9,216-point finite reference was challenged
by the 64-panel, 16,384-point rule on four difficult cases. Separate axial and
radial studies, and equal-node-count order-2/order-3/order-4 comparisons,
check whether a common anisotropic rule or higher polynomial order is
justified. The existing two-case high-mesh check used the earlier 48/2/24/2
production rule and 48/2/48/2 finite reference. It established that the
observed sampling behavior was not peculiar to the production mesh, but it
did not directly test the final 64-panel rules and was not rerun solely for
the final settings correction.

Total quadrature-volume error is retained as a secondary diagnostic. It is
the difference between `AxisymmetricVolumeQuadrature.volume` and the exact
`target_profile_volume`. For caps, the separate difference between
`target_profile_volume` and `smooth_volume` remains frozen finite-`n_bottom`
profile-geometry error and is not attributed to sampling. Accurate total
volume alone does not certify distribution convergence.

The frozen S6-E-B settings are:

- production: `z_panels=64`, `z_order=2`, `radial_panels=24`, and
  `radial_order=2` (6,144 points);
- practical finite reference: `z_panels=64`, `z_order=2`,
  `radial_panels=64`, and `radial_order=2` (16,384 points).

The calibration found axial convergence to be controlling and radial
convergence to be faster. The independent review found that the earlier
48/2/24/2 production rule remained within every required tolerance against
64/2/64/2, but its moment differences were approximately `1.307e-4` for the
fixed cone at `h/R=0.7` and `1.416e-4` for the fixed cap at `h/R=0.1`. Those
two results exceeded the preferred `1e-4` moment target. For the same five
targeted cases, changing only the production axial panel count to 64 reduced
the largest 64/2/24/2-to-64/2/64/2 moment difference to approximately
`3.248e-6`; radial 24 remained within every preferred distribution target.

The final direct calculation repeated 64/2/24/2 versus the practical finite
64/2/64/2 reference on all 11 representative geometries. Every case met both
the required and preferred finite-reference targets. The largest moment,
quantile, spread, and sign-fraction differences were respectively
`6.056e-6`, `3.382e-4`, `4.227e-4`, and `1.085e-3`. These are production-to-
finite-reference differences. They are not measured errors relative to the
unknown infinite-sampling limit.

The preceding 48/2/48/2-to-64/2/64/2 challenge produced moment increments of
approximately `1.422e-4` for the fixed cone at `h/R=0.7` and `1.405e-4` for
the fixed cap at `h/R=0.1`. This explains why 48 axial panels had limited
preferred-level margin. It does not measure the residual 64-panel error to
the infinite-sampling limit. The selected 64/2/64/2 rule is therefore called
a practical finite reference, not a converged or infinite-sampling reference.

Using the preceding `1.422e-4` increment as a conservative residual sampling
scale, the five-case review estimated a final-rule diagnostic of approximately
`1.455e-4`. Incorporating the all-11 final moment maximum updates that
finite-resolution diagnostic to approximately `1.483e-4`. Adding it to the
separate prior mesh contribution of `1.720e-4` gives a simple conservative
mesh-plus-sampling diagnostic of approximately `3.203e-4`. Neither diagnostic
is a rigorous error bound or a measured infinite-resolution error. Mesh and
sampling errors remain separate, their signs are not assumed, and the sum is
only context for interpreting later physical differences.

Same-node-count comparisons showed no uniform advantage for higher Gaussian
order across moments, empirical quantiles, spread, and sign fractions. Order
2 remains selected. The final rule is anisotropic because axial refinement
controlled the difficult cases while 24 radial panels remained within the
preferred targets at axial resolution 64. Production has 33.3% more points
than the earlier 4,608-point rule; realized runtime remains hardware- and
geometry-dependent.

These settings calibrate numerical sampling only and imply no physical
ordering of reactor shapes. They apply only over the calibrated domain:
cones with `0 <= h/R <= 1.5` and spherical caps with `0 < h/R <= 1.0`.

## Comparable axisymmetric reactor families

Reactor-bottom comparisons support two distinct physical normalizations. Both
hold the reactor radius \(R\) and bottom reference coordinate `z0` common, but
they answer different questions.

### Fixed envelope

`fixed_envelope_reactor_geometry` holds the total bottom-tip-to-top height
\(T\) fixed. For a flat reactor the cylinder height is \(T\). For a cone or
spherical cap of bottom depth \(h\), the cylinder height is \(T-h\). The
intended smooth liquid volume is allowed to vary with bottom kind and depth.
A cone may have \(h>R\) when it still fits within the requested total height;
the spherical-cap family remains restricted to \(0<h\leq R\). Requested
depths are never clipped.

### Equal volume

`equal_volume_reactor_geometry` holds the intended smooth liquid volume \(V\)
fixed and allows total height to vary. Cylinder height is calculated from the
analytical smooth bottom volume:

\[
H_\mathrm{flat}=\frac{V}{\pi R^2},
\qquad
H_\mathrm{cone}=\frac{V}{\pi R^2}-\frac{h}{3},
\]

and

\[
H_\mathrm{spherical\ cap}
=\frac{V}{\pi R^2}-\frac{h(3R^2+h^2)}{6R^2}.
\]

A zero cylinder height is a valid boundary case and leaves the bottom body
closed by its physical flat top. A depth requiring negative cylinder height
is infeasible and is rejected rather than reduced.

Feasibility comparisons permit only a strict few-ulp band around the smooth
bottom volume. Numerical remainders just below zero inside that band are
canonicalized to zero. Likewise, if a positive remainder inside the band
would produce a cylinder height for which the floating-point top coordinate
is indistinguishable from the bottom join, the returned representable geometry
uses zero cylinder height. In these boundary cases `comparison_target` and
`fixed_target_volume` retain the user's requested normalization volume, while
`smooth_volume` describes the canonical representable geometry; they can
differ by only that documented ulp-scale amount. Materially infeasible volumes
remain errors, and ordinary positive heights always produce a distinct
cylinder segment.

**Equal-volume normalization always uses the analytical smooth geometry.** It
is intentionally independent of `n_bottom`, `n_azimuth`, volume-study
sampling, and surface-field integration. Consequently, changing a numerical
resolution cannot change the cylinder height, total height, smooth volume, or
smooth area of the physical comparison case.

The three relevant volume quantities remain separate:

1. `smooth_volume` is the analytical intended liquid volume used for physical
   normalization;
2. `target_profile_volume` is the exact volume of the finite-`n_bottom`
   piecewise-linear target profile;
3. `AxisymmetricVolumeQuadrature.volume` is the numerical study-rule volume
   and converges independently to the target-profile volume.

Finite-`n_azimuth` mesh volume is a fourth geometrical approximation and is
not used to compensate the reactor height. This separation prevents mesh,
target-profile, sampling, or surface-integration settings from redefining the
physical study family.

## Suggested workflow

For smooth moments, begin with a common moderate rule having roughly sixteen
axial and sixteen q nodes, then at least double both effective node counts and
compare the requested outputs. This is a starting workflow, not a universal
threshold.

For p05, p50, p95, sign fractions, or other distribution features, use
substantially denser sampling and refine until those quantities themselves
meet declared absolute tolerances. Separately repeat the field-integration and
target-geometry checks above.

`examples/compare_axisymmetric_geometries.py` is a sampling and validation
demonstration. It uses the known synthetic quantity q to show common sampling
and distribution convergence without presenting unconverged reactor-field
rankings. Its compact cylinder field calculation is explicitly a
field-validation diagnostic, not a geometry comparison.
