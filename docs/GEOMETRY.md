# Geometry

`demag3d` represents numerical surfaces as closed triangle meshes with
consistently outward-wound faces. Coordinates and dimensions use SI units.

## Axisymmetric profiles

`triangulated_surface_of_revolution(profile, n_azimuth=64)` constructs a
closed volume by revolving a meridional profile around the z axis. `profile`
is an array with shape `(N, 2)`. Each row is

```text
[z, radius]
```

and the rows progress from the bottom of the volume to the top. The profile
must contain at least two finite points, all radii must be non-negative, and
the z coordinates must be strictly increasing. Points are never reordered.
At least one radius must be positive.

The radius is the **outer radial boundary of the liquid volume**. The profile
therefore describes the liquid or sample boundary, not wall thickness or an
external vessel dimension unless those values are chosen intentionally.

A zero-radius first or last point is represented by one vertex on the axis.
The adjacent ring connects to that vertex with a triangle fan, so there is no
coincident ring of tip vertices. A positive-radius bottom endpoint receives a
flat cap with normal in the -z direction; a positive-radius top endpoint
receives a flat cap with normal in the +z direction. An intermediate
zero-radius point is rejected because it would introduce a topology change or
multiple lobes.

Every positive-radius profile point produces a ring at `n_azimuth` equally
spaced angles in `[0, 2*pi)`. Neighboring rings are connected using one
consistent triangle diagonal. Faces are constructed with outward winding:
wall normals point generally away from the axis, while their z component
follows the local profile slope. The generator does not repair or individually
flip faces after construction.

The resulting surface is a polygonal approximation. Increasing `n_azimuth`
improves circumferential resolution. Curved meridional geometry also requires
a sufficiently fine profile; increasing only `n_azimuth` cannot remove error
caused by coarsely sampling a curve.

Vertices lie at the requested radius and adjacent vertices are connected by
straight chords. A circular cross-section is therefore represented by an
inscribed regular polygon. For convex circular sections, polygonal area and
volume generally approach the smooth target from below. For sufficiently
regular shapes, the azimuthal geometric error is expected to decrease as
approximately `O(n_azimuth^-2)`.

Each positive-radius endpoint is closed by one triangle fan from a cap center
to its azimuthal boundary ring. Increasing `n_azimuth` adds angular sectors but
does not add radial rings inside the cap. It improves the geometric polygonal
approximation of the circular boundary, but does not necessarily eliminate
fixed-quadrature integration error at a field point strongly influenced by a
cap. In the S5-B review of an `R=1`, `L=2`, `n_azimuth=128` cylinder, the smooth
polygon geometry was accurate at roughly the `1e-4 A/m` scale while fixed
seven-point integration over the cap fan contributed additional off-axis
error. Use `AdaptiveTriangleQuadratureSolver` for cap-sensitive or
near-surface calculations, or separately demonstrate fixed-quadrature
convergence at the required point locations. Geometry refinement and
quadrature refinement are distinct.

## Hemispherical-bottom profile

`hemispherical_bottom_profile(radius, cylinder_height, n_bottom=16, z0=0.0)`
samples a hemispherical lower half from its pole at `(z0, 0)` to its equator at
`(z0 + radius, radius)`, then optionally appends a vertical cylinder of the
same radius. `n_bottom` counts equal-angle meridional sections of the spherical
arc. The pole and hemisphere-cylinder join appear exactly once.

The helper requires a finite positive radius, a finite non-negative cylinder
height, an integer `n_bottom >= 2`, and finite `z0`. Pass its result directly
to `triangulated_surface_of_revolution`; the positive-radius top is then closed
by a flat disk. There is no flat bottom disk because the hemisphere closes at
its pole.

A spherical bottom is therefore represented by sampling its meridional arc
and triangulating the sampled surface of revolution. A literal pyramid-like
or other non-axisymmetric bottom cannot be represented by this generator and
will require separate geometry support.

Equal polar-angle spacing is also uniform spacing in spherical meridional arc
length. If `n_azimuth` is made very large relative to `n_bottom`, triangles
near the pole can become increasingly anisotropic or sliver-like. This is not
a correctness defect, but reasonably balanced meridional and azimuthal
refinement is recommended, especially for adaptive calculations near the
wall. No single ratio is appropriate for every geometry and field location.

## Spherical-cap-bottom profile

`spherical_cap_bottom_profile(radius, cap_depth, cylinder_height,
n_bottom=16, z0=0.0)` generalizes the rounded reactor bottom from a shallow
spherical cap through a hemisphere. The profile begins at the bottom tip
`(z0, 0)`. The cap joins the cylindrical wall at
`(z0 + cap_depth, radius)`, and the optional cylindrical section ends at
`(z0 + cap_depth + cylinder_height, radius)`.

The parameters are:

- `radius`: positive cylindrical join radius \(R\);
- `cap_depth`: positive tip-to-join axial depth \(h\), with
  \(0 < h \leq R\);
- `cylinder_height`: non-negative height \(H\) above the cap-cylinder join;
- `n_bottom`: integer number of meridional cap intervals, at least two, so
  the curved cap contains `n_bottom + 1` points including both landmarks;
- `z0`: finite axial coordinate of the bottom tip.

Depths greater than the cylindrical radius are intentionally excluded from
this reactor family. Such a major spherical cap reaches beyond the specified
cylindrical join radius before returning to the join and is not the rounded
bottom shape studied here. A zero-depth flat bottom remains represented by an
ordinary cylinder rather than as a special spherical-cap limit.

The generating sphere radius is

\[
a=\frac{R^2+h^2}{2h},
\]

and the sampled angular extent is

\[
\theta_\mathrm{end}=2\operatorname{atan2}(h,R).
\]

Angles are uniformly spaced from zero through
\(\theta_\mathrm{end}\), which is uniform sampling in spherical meridional
arc length. For numerical stability on shallow caps, the axial coordinate is
calculated with the half-angle expression

\[
z-z_0=2a\sin^2(\theta/2)
\]

rather than as a subtraction of nearly equal large terms. The radial
coordinate is \(r=a\sin\theta\). Requested tip, join, and cylindrical-top
coordinates are assigned analytically so the cylinder does not acquire a
spurious slope from floating-point endpoint mismatch.

## Axisymmetric reactor geometry metadata

`AxisymmetricReactorGeometry` represents one intended flat, cone-bottom, or
spherical-cap-bottom reactor together with the piecewise-linear target profile
used by downstream mesh and study tools. The public factories are
`axisymmetric_reactor_geometry`, `fixed_envelope_reactor_geometry`, and
`equal_volume_reactor_geometry`.

For every bottom kind, `z0` is the lowest physical axial coordinate and the
top is `z0 + total_height`. For a cone or spherical cap, `z0` is the bottom
tip; for a flat cylinder, it is the bottom plane. The immutable metadata keeps
the bottom kind, radius, bottom depth, cylinder height, total height,
analytical smooth volume and surface area, target-profile volume, and relative
profile-volume error. It also provides the corresponding dimensionless length
and volume ratios. The target profile is exposed as a NumPy array backed by
immutable storage. Neither ordinary item assignment nor re-enabling its
writeable flag can alter the retained profile, and input arrays are copied so
later caller mutation cannot change the reactor. This protection is preserved
through standard shallow copying, deep copying, and pickle round trips.

Canonical profile landmarks are evaluated in physical sequence: a non-flat
bottom join is `z0 + bottom_depth`, and an optional cylinder top is
`join + cylinder_height`. `z_max` returns that retained canonical top.
`z0 + total_height` is mathematically identical but can differ from it by a
few floating-point ulps because addition is not associative; constructor
validation accepts only this coordinate-scaled ulp noise and rejects larger
profile inconsistencies.

`comparison_mode` records how the object was constructed:

- `"direct"` has no normalization constraint and `comparison_target` is
  `None`;
- `"fixed_envelope"` stores the requested total height in
  `comparison_target`, with units of length, and exposes it through
  `fixed_total_height`;
- `"equal_volume"` stores the requested intended smooth volume in
  `comparison_target`, with units of volume, and exposes it through
  `fixed_target_volume`.

The mode must therefore always be interpreted together with the target; the
target is not a universal dimensionless quantity.

Smooth physical volume and area are analytical properties of the intended
geometry. `target_profile_volume` instead describes the exact revolution of
the retained piecewise-linear meridional profile. These are identical, up to
roundoff, for flat and conical geometry. For spherical caps their difference
is the finite-`n_bottom` target-geometry approximation error. Comparison
normalizations and their study meaning are defined in
[STUDIES.md](STUDIES.md#comparable-axisymmetric-reactor-families).

## Mesh diagnostics

`TriangleMesh.surface_area` is the sum of all triangle areas and is
geometrically meaningful for any collection of nondegenerate triangular
faces.
`TriangleMesh.signed_volume` uses

```text
sum(dot(v0, cross(v1, v2))) / 6
```

and is positive for a closed mesh with the project's outward winding. A
negative value diagnoses reversed global orientation. Its physical
interpretation as enclosed volume requires a closed, consistently oriented
surface. The property does not take an absolute value, and a nonzero value by
itself does not prove closure, manifoldness, or consistent winding.
