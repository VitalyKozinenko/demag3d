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

## Coarse physical reactor-geometry sweep

S6-E-C1 freezes the preceding numerical calibrations and performs the first
physical bottom-geometry sweep with `AnalyticTriangleSolver`. Every geometry
uses `n_azimuth=96`, spherical caps use `n_bottom=16`, and the volume rule is
`z_panels=64`, `z_order=2`, `radial_panels=24`, and `radial_order=2` (6,144
points). No resolution or solver controls are tuned during this sweep.

At `R=1`, cones are sampled at `h/R=0.1, 0.2, ..., 1.5` and spherical caps at
`h/R=0.1, 0.2, ..., 1.0`, with a separately constructed flat baseline. The
same grids are evaluated both at fixed tip-to-top envelope `T=2` and at fixed
intended smooth volume `V=2*pi`. Those normalizations generally produce
different total heights and volumes, so cross-normalization results are not
treated as comparisons of otherwise identical geometries. Intended smooth
volume remains distinct from the finite target-profile volume.

The primary dimensionless quantity is `x_parallel=1/3-N_parallel`. Its signed
volume mean measures bulk DDF, while `rms` and `mean_abs` measure local DDF
magnitude. The `std` and `p95-p05` statistics separately describe distribution
width or inhomogeneity. They are not combined into a single score. Reported
extrema are discrete **coarse-grid extrema**, and sign changes or cone/cap
crossings are only coarse brackets. None is a continuous optimum; targeted
refinement and scientific review belong to S6-E-C2.

## Targeted physical reactor refinement

S6-E-C2 retains the S6-E-C1 production protocol without retuning:
`AnalyticTriangleSolver`, `n_azimuth=96`, spherical-cap `n_bottom=16`, and
`64x2` axial by `24x2` radial volume sampling (6,144 points). It evaluates
only the signed-mean and median crossing neighborhoods, metric-specific
turning neighborhoods, the equal-volume cap/cone mean-ordering change, and
the two deep-cone `h/R=1.5` diagnostics selected from the coarse study. The
targeted run used 48 unique production cone cases and 21 unique production
cap cases. Two reference-mesh and two optional radial-sampling deep-cone
calculations brought the cone calculation count to 52. On the study machine,
the final targeted run took approximately 442 seconds, much less than the
broad numerical convergence studies.

For the fixed-envelope cone, the signed mean changes sign on the robust
`0.32-0.33` bracket. Its scientifically defensible location is approximately
`h/R ~ 0.33`; a production linear interpolation and the corresponding
mesh-refined interpolation differ at the few-thousandths level, so neither is
a precise physical root. The median crosses near `h/R ~ 0.5`, but the endpoint
median values are below the calibrated quantile scale. Its refined location is
therefore **numerically marginal** and is not frozen as a physical root.

The refined metric minima are broad regions rather than precise optima:

| Normalization and bottom | Metric | Scientifically supported region in `h/R` |
| --- | --- | ---: |
| fixed envelope, cone | `rms` | about `0.62-0.66` |
| fixed envelope, cone | `mean_abs` | about `0.68-0.72` |
| fixed envelope, cone | `std` | about `0.68-0.72` |
| fixed envelope, cone | `p95-p05` | about `0.74-0.78` |
| fixed envelope, spherical cap | mean | roughly `0.5-0.6` |
| fixed envelope, spherical cap | `mean_abs` | about `0.68-0.72` |
| fixed envelope, spherical cap | `rms` | about `0.78-0.82` |
| fixed envelope, spherical cap | `std` | broadly `0.8-0.85` |
| equal volume, cone | `rms` | about `0.58-0.64` |
| equal volume, cone | `mean_abs` | about `0.56-0.60` |
| equal volume, cone | `std` | about `0.80-0.84` |
| equal volume, cone | `p95-p05` | broad trough about `0.87-0.88` |
| equal volume, spherical cap | `rms` | about `0.62-0.66` |
| equal volume, spherical cap | `mean_abs` | about `0.58-0.62` |
| equal volume, spherical cap | `std` | broad high-depth region about `0.9-1.0` |

Discrete sampled minima and three-point quadratic vertices remain useful
calculation diagnostics in the detailed example output, where the vertices
are explicitly labelled interpolation guides. Their extra decimal places do
not carry physical significance.

The equal-volume difference `mean_cap-mean_cone` reverses sign securely
somewhere in `0.9 < h/R < 1.0`. Production refinement suggests a crossing near
`h/R ~ 0.97`, but that value is only an interpolation guide. The narrower
`0.96-0.98` production bracket is stable to the tested volume-sampling change,
but has not been established as fully mesh-error-robust because it differences
two separately discretized geometries. The fixed-envelope `mean_abs` shape
comparison remains only a **numerically marginal ordering reversal somewhere
in the coarse 0.2-0.3 interval; precise location not established.**

No scalar winner score is used. Signed bulk DDF, local magnitude, standard
deviation, and percentile width attain broad minima at different `h/R` values
and remain separate physical criteria. Fixed- and equal-volume cap `p95-p05`
continue decreasing through the allowed endpoint `h/R=1`. Their minima there
are **boundary-limited**, not interior optima: major spherical caps with
`h/R>1` are outside the validated geometry family.

At every sampled matched `h/R` in the common domain, spherical caps have lower
`std` and lower `p95-p05` than cones under both normalization conventions.
This supports the specific statement that caps have a narrower `x_parallel`
distribution. It does not establish an overall reactor preference without an
experimental objective.

Deep-cone pointwise extrema were investigated separately from representative
bulk-field metrics. At fixed envelope `h/R=1.5`, the production maximum is
`x_parallel=0.904675` at `(r,z)=(0.000413,0.006604)`, with normalized
coordinates `r/R=0.000413`, `zeta=0.003302`, and `sqrt(q)=0.093836`. It lies
near the cone side at the tip, has target-boundary clearance
`3.319e-3 R`, and carries only `6.310e-9` of the normalized quadrature weight.
The production weighted fractions above `0.2`, `0.3`, and `0.5` are
respectively `4.403e-2`, `1.157e-2`, and `3.269e-4`; the fraction below `-0.2`
is `1.230e-1`.

The equal-volume deep-cone maximum is similarly localized near the cone-side
tip: `x_parallel=0.879741` at `(r,z)=(0.000620,0.009906)`, with clearance
`4.979e-3 R` and normalized point weight `1.065e-8`. Its production weighted
fractions above `0.2`, `0.3`, and `0.5` are `4.644e-2`, `1.176e-2`, and
`3.240e-4`; the fraction below `-0.2` is `9.277e-3`.

Repeating both deep cones with the frozen reference mesh `n_azimuth=256` keeps
every requested bulk statistic within its existing calibrated tolerance. On
the production mesh, changing only radial panels from 24 to 64 likewise keeps
moments, percentiles, and spread within the established sampling tolerances.
These checks establish stable bulk observables and finite-threshold weighted
tail fractions, but radial sampling does not test approach to the axial apex.

The independent axial diagnostic retained `n_azimuth=96`, 24-by-2 radial
sampling, and two-point axial Gauss rules while increasing `z_panels`. For the
fixed deep cone, the maximum increased from approximately `0.9047` to `0.9569`
and `0.9938` at respectively 64, 96, and 128 axial panels. For the equal-volume
deep cone it increased from approximately `0.8797` to `0.9320` and `0.9690`.
As the closest observation approached the mathematical sharp apex, its
quadrature weight collapsed while the bulk moments, percentile widths, and
finite-threshold weighted tail fractions remained stable.

The pointwise maximum near an ideal sharp cone apex is therefore
**boundary/corner sensitive**, not a converged bulk observable. A real reactor
has finite tip rounding, so its extreme near-tip field depends on the tip
radius and local shape. The ideal sharp-cone maximum must not be treated as
directly measurable without specifying that engineering scale. This local
sensitivity does not invalidate `mean`, `std`, `rms`, `mean_abs`, percentiles,
or finite-threshold weighted tail fractions.

### Long-cylinder sign-convention check

For a pure cylinder with axial magnetization, `x_parallel=1/3-N_parallel`
must approach `1/3` as `L/R` tends to infinity. Independent center-field
checks gave:

| `L/R` | Numerical center `x_parallel` | Analytical center `x_parallel` | Volume-weighted mean |
| ---: | ---: | ---: | ---: |
| 2 | 0.04056634 | 0.04044011 | 0.02191 |
| 5 | 0.26185573 | 0.26181002 | 0.18327 |
| 10 | 0.31392747 | 0.31391401 | 0.25348 |
| 20 | 0.32837404 | 0.32837052 | 0.29219 |

Center agreement improves with aspect ratio, and the volume-weighted mean
approaches `1/3` from below. This is a physics and sign-convention validation,
not a new reactor-optimization study.

### Frozen physical interpretation

The S6-E-C conclusions are:

1. Fixed-envelope cone mean `x_parallel` changes sign with increasing depth;
   the crossing lies in `0.32-0.33`, approximately `0.33`.
2. Fixed cones have broad interior minima in bulk magnitude and inhomogeneity
   before becoming substantially broader at large depth.
3. Spherical caps have narrower `x_parallel` distributions than cones at every
   sampled matched depth under both normalization conventions.
4. Equal-volume cone mean remains positive and increases with depth throughout
   the tested domain.
5. Equal-volume cap/cone signed-mean ordering reverses securely somewhere in
   `0.9-1.0`; a location near `0.97` is only an interpolation guide.
6. Different physical metrics attain broad minima at different depths, so no
   unique geometry optimum exists without an experimental objective.
7. Deep ideal sharp cones contain stable finite-volume tails together with an
   apex-sensitive pointwise extreme.
8. Cap width minima at `h/R=1` are boundary-limited.

### Guidance for S6-F figures

Future trend figures should emphasize broad regions and robust brackets rather
than fitted point optima. Field-map color scales should not be set by ideal-cone
minima or maxima because apex-sensitive extrema can dominate the scale. Use
robust percentile-based or other explicitly shared bulk-oriented limits where
appropriate, and show deep-cone tail behavior separately from bulk
distributions when that distinction is informative.

## S6-F figure and provenance freeze

The figure study defines the flat-reference aspect ratio as

\[
A_\mathrm{ref}=\frac{H_\mathrm{flat}}{R}.
\]

For the fixed-envelope family, \(T/R=A_\mathrm{ref}\). For the equal-volume
family, \(V/(\pi R^3)=A_\mathrm{ref}\). The detailed S6-E/S6-F study uses
\(A_\mathrm{ref}=2\) as a controlled reference slice in geometry space. It is
not a universal reactor aspect ratio.

### Aspect-ratio sensitivity and illustrative tall reactor

The sensitivity study tested \(A_\mathrm{ref}=1.5, 2.0, 2.5\) without changing
the frozen S6 production mesh, solver, or volume rule. Increasing
\(A_\mathrm{ref}\) shifts signed \(x_\parallel\) means more positive. The
fixed-cone zero-crossing behavior and the locations of cone magnitude and
width minima depend strongly on \(A_\mathrm{ref}\); in particular, the
\(A_\mathrm{ref}=2\) fixed-cone reversal near \(h/R\sim0.33\) is not universal.
Spherical caps nevertheless retain lower `std` and `p95-p05` than cones at
every tested matched aspect ratio, depth, and normalization.

The additional \(A_\mathrm{ref}=4\) cases are an **illustrative tall reactor**
chosen to better resemble expected experimental proportions. They are not the
measured reactor geometry. Final engineering predictions require either the
measured axisymmetric meridional profile \(r(z)\), or the actual STL/triangle
geometry when meaningful non-axisymmetric features exist.

Retaining 64 axial panels was not sufficiently comfortable at
\(A_\mathrm{ref}=4\): the fixed-cap \(h/R=0.70\) 64-versus-128 comparison
changed `p05` by approximately `1.074e-3`, slightly exceeding the existing
`1e-3` tolerance. Illustrative \(A_\mathrm{ref}=4\) results therefore use
`z_panels=128`, `z_order=2`, `radial_panels=24`, and `radial_order=2`. This
approximately preserves the physical axial sampling density. It does not
redefine the frozen \(A_\mathrm{ref}=2\) production rule of `64/2` axial by
`24/2` radial sampling.

### Figure interpretation and color policy

Primary maps use the common symmetric bulk scale
\(x_\parallel\in[-0.30,+0.30]\). The limit is based on robust volume
percentiles with margin rather than pointwise extrema. Values near an ideal
sharp cone apex may therefore saturate intentionally.

Regular \(r\)-\(z\) visualization pixels are not volume quadrature points.
All physical means, standard deviations, quantiles, CDFs, and tail fractions
come from the validated volume-weighted sampling. Weighted CDFs describe
physical volume fractions. A near-zero mean can arise from cancellation across
a broad positive-and-negative local-field distribution; it does not imply a
nearly zero field throughout the liquid. For the deep \(h/R=1.5\) cone, the
weighted fraction above \(x_\parallel=0.5\) is only of order \(10^{-4}\), even
though near-apex point values are much larger. Ideal-apex extrema remain
corner sensitive and finite tip rounding remains a separate engineering
issue.

Axial centerline profiles are local spatial diagnostics, not volume
distributions. Their endpoints exclude source boundaries and cone apices.

### Reviewed report figure selection

The frozen MAIN REPORT recommendation is:

1. `trends/01_mean_x_parallel`
2. `trends/04_cap_minus_cone`
3. `aspect_ratio/06_aspect_ratio_cone_mean`
4. `aspect_ratio/07_aspect_ratio_cap_minus_cone_width`
5. `maps/01_fixed_envelope_maps`
6. `maps/08_aspect_ratio_2_vs_4_maps`
7. `distributions/10_weighted_cdf_fixed_envelope`
8. `distributions/11_deep_cone_tail_survival`

The frozen supporting set is:

- `trends/02_bulk_magnitude`
- `trends/03_inhomogeneity`
- `trends/05_geometry_context`
- `maps/02_equal_volume_maps`
- `maps/03_aspect_ratio_fixed_cone_maps`
- `maps/04_cone_cap_matched_maps`
- `maps/06_tall_fixed_envelope_maps`
- `maps/07_tall_equal_volume_maps`
- `distributions/12_axial_centerline_profiles`
- `distributions/13_equal_volume_cdf`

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
