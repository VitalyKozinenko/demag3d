# Axisymmetric field maps

`demag3d` represents an axisymmetric field map on a two-dimensional
meridional r-z grid. `AxisymmetricGrid.r` has shape `(n_r,)`,
`AxisymmetricGrid.z` has shape `(n_z,)`, and every scalar grid array has shape
`(n_z, n_r)`. Thus `[i_z, i_r]` corresponds to

```text
[x, y, z] = [grid.r[i_r], 0, grid.z[i_z]].
```

The observation plane is phi=0. Cartesian x is radial and Cartesian y is
azimuthal there. `AxisymmetricGrid` describes an axisymmetric target geometry
and samples this one meridional plane; it is not a full three-dimensional
Cartesian volume map. Full 3D sampling is a later capability.

## Grid construction and target geometry

`axisymmetric_grid_from_profile(profile, n_r=51, n_z=101,
target_boundary_margin=0.0)` accepts the same validated upward `[z, radius]`
profile as `triangulated_surface_of_revolution`. The grid retains an owned,
read-only copy as `target_profile`; later mutation of the caller's array cannot
change this provenance. Its regular coordinate vectors span zero through the
largest profile radius and the complete profile z range, including their
boundary endpoints.

The target side radius is interpolated linearly between each pair of supplied
profile points. The geometry is piecewise linear: it is not splined and is not
extrapolated outside the profile range. `profile_radius_at_z` exposes this
calculation when the boundary radius itself is needed.

`inside_mask` identifies points strictly inside the target liquid volume. A
point is inside when

```text
z_min < z < z_max  and  0 <= r < r_boundary(z).
```

The cap planes, the side profile, and zero-radius tips are excluded. The axis
is interior wherever an interior profile section has positive radius.

`target_boundary_clearance` is the shortest Euclidean distance in the
meridional `(z, r)` half-plane from each strictly interior sample point to the
target axisymmetric boundary represented by `target_profile`, including any
flat endpoint caps. It uses exact point-to-line-segment distance for every
piecewise-linear profile segment and cap segment. The z axis is not treated as
a physical boundary. Target clearance is NaN outside `inside_mask`.

This target-boundary quantity is not necessarily the shortest three-
dimensional distance to the finite triangular solver mesh. For example, at a
phi=0 point away from the caps of a radius-`R` polygonal cylinder,

```text
d_target = R - r
d_mesh = (R - r) * cos(pi / n_azimuth)
```

for the nearest polygon side facet. Thus `d_mesh <= d_target`; their
difference vanishes approximately as `O(n_azimuth^-2)`.

`valid_mask` is `inside_mask` further filtered to cells whose
`target_boundary_clearance >= target_boundary_margin`. Setting
`target_boundary_margin=d` therefore means every valid cell has target-
profile clearance at least `d`. It does not guarantee distance at least `d`
from every finite mesh triangle, fixed-quadrature convergence, or any
particular field-integration accuracy. The target margin changes only which
sampling points are selected; it does not move or modify either the target
geometry or the solver mesh. Exact surface evaluation is unsupported.

Field-map points lie on the phi=0 ring ray of the surface-of-revolution mesh,
so the meridional target profile coincides with the triangulated side boundary
along this plane. This does not give a finite-`n_azimuth` mesh mathematically
continuous rotational symmetry. The mesh has exact discrete symmetry by
azimuthal sectors and approaches continuous axisymmetry under azimuthal
refinement.

## Field-map quantities

`evaluate_axisymmetric_field_map(solver, grid, magnetization)` extracts valid
cells in row-major `(i_z, i_r)` order, evaluates the supplied solver at
`[r, 0, z]`, and scatters the resulting vectors back into an
`AxisymmetricFieldMap`. `TriangleQuadratureSolver` and
`AdaptiveTriangleQuadratureSolver` both satisfy the required solver interface.
An empty valid set returns a correctly shaped all-NaN map without calling the
solver. Solver errors, including `AdaptiveConvergenceError`, propagate for the
whole request; partial maps are not produced.

Evaluation does not prove that `grid.target_profile` and `solver.mesh`
describe the same intended geometry. The caller must ensure that consistency.
The generic field solvers retain a `TriangleMesh`, but that mesh does not
retain its axisymmetric generating profile or equivalent provenance, so no
reliable automatic identity check is currently possible. The evaluator does
not use a heuristic mesh comparison or a generic point-in-mesh test.

The map stores uniform `magnetization` with shape `(3,)` and `H_demag` with
shape `(n_z, n_r, 3)`. Its `B_DDF` property uses the package field convention

```text
B_DDF = mu0 * (H_demag + magnetization / 3).
```

`H_r`, `H_phi`, `H_z`, `B_DDF_r`, `B_DDF_phi`, and `B_DDF_z` provide scalar
component views. Cells outside `valid_mask` contain NaN in all field-valued
arrays rather than a misleading zero.

For nonzero magnetization, the scalar projection maps are

```text
N_parallel = -dot(H_demag, M) / dot(M, M)
x_parallel = 1/3 - N_parallel.
```

They describe only the component parallel to `M`; `x_parallel` is not the
complete vector field. For axial `M=[0, 0, Mz]`, they reduce to
`N_parallel=-H_z/Mz` and `B_DDF,z=mu0*Mz*x_parallel`. For zero magnetization,
`H_demag` and `B_DDF` are zero on valid cells, but the normalized projection
quantities are undefined and accessing either property raises `ValueError`.

Because `x_parallel` is formed by cancellation between `1/3` and
`N_parallel`, it can be a small residual. A small relative error in `H_demag`
or `N_parallel` can therefore become a much larger relative error in
`x_parallel`. See the DDF cancellation discussion in
[`NUMERICS.md`](NUMERICS.md).

Arbitrary uniform magnetization vectors are accepted. If `M` is axial, the
physical solution shares the rotational symmetry of the axisymmetric target
geometry, apart from finite-mesh discretization effects. Continuum symmetry
then requires `H_phi=0`; a symmetric finite mesh should produce a numerically
small value. On the axis, both `H_r` and `H_phi` should be numerically small.

If `M` has transverse or oblique components, the physical field is generally
not axisymmetric. The phi=0 map is only one slice and must not be rotated
around z while keeping `M` fixed to synthesize a full three-dimensional
field.

## Visualization

Install the optional Matplotlib dependency with `python -m pip install
-e ".[plot]"`. Importing `demag3d` itself does not require Matplotlib; the
dependency is loaded only when a plotting function is called.

`plot_axisymmetric_scalar_map` supports `H_r`, `H_phi`, `H_z`, `B_DDF_r`,
`B_DDF_phi`, `B_DDF_z`, `N_parallel`, and `x_parallel`. H fields remain in
A/m, B fields remain in tesla, and the two parallel factors are dimensionless.
The function returns `(figure, axes, scalar_artist, colorbar)` and never calls
`plt.show()`. It displays the stored regular-grid values without interpolating
calculated fields. NaN cells lie outside the valid sampling domain and are
masked, not filled with zero. The finite-area Matplotlib `QuadMesh` is also
clipped in data coordinates to the exact target liquid cross-section described
by `grid.target_profile`, so rendered cells around valid sample points cannot
extend beyond that target boundary. Clipping changes only rendering: it does
not modify field-map values, `valid_mask`, `target_boundary_clearance`, or
quadrature accuracy. Optional symmetric color limits use the largest absolute
finite value without mutating the field map. An exactly zero finite map uses
the deterministic display-only interval `[-1, 1]` to avoid degenerate color
normalization; its data remain zero.

The default half-plane view plots the stored phi=0 slice directly, with r on
the horizontal axis and z vertically. This native representation is valid for
arbitrary uniform magnetization. Its transverse component labels retain their
native cylindrical meaning: `H_r`, `H_phi`, `B_DDF,r`, and `B_DDF,phi`.

`full_cross_section=True` mirrors the slice onto a signed x axis. This symmetry
view accepts magnetization as numerically axial when the transverse magnitude
divided by the total magnitude is at most `1e-12`; zero magnetization is also
axial for quantities that are defined at zero M. This small relative threshold
is a visualization symmetry tolerance, not a statement that a nonzero
transverse magnetization is mathematically zero. Genuinely transverse or
oblique magnetization remains rejected.

In the axial-M full-plane representation, `H_z`, `B_DDF_z`, `N_parallel`, and
`x_parallel` are even and retain their native labels. The positive-r `H_r` and
`H_phi` samples are Cartesian `H_x` and `H_y` at phi=0. Their odd mirrored
values on the negative-x side therefore represent global Cartesian plane
components and are labeled `H_x` and `H_y`, not local cylindrical `H_r` and
`H_phi`. Likewise, mirrored `B_DDF_r` and `B_DDF_phi` are labeled `B_DDF,x`
and `B_DDF,y`. The azimuthal/y components should already be numerically small
for an ideal axisymmetric axial-M calculation.

The overlaid target outline is constructed from `grid.target_profile`. Flat
endpoint caps are drawn only when the corresponding endpoint radius is
positive, and the z axis is never drawn as a physical wall. This is the
intended piecewise-linear target outline, not the outline of the finite
triangulated solver mesh.

`plot_axis_centerline` plots a selected scalar quantity against z using only
valid cells in the exact `r=0` grid column. It does not interpolate missing
values and raises `ValueError` if the grid has no exact zero-radius column or
if that column has no valid finite samples for the selected quantity.

Visualization and target clipping do not improve numerical accuracy. A
smooth-looking, neatly clipped color map does not demonstrate target-geometry
convergence, quadrature convergence, or adequate near-wall resolution. The
plotted map must be validated independently, and all target-geometry versus
integration-error caveats in this document still apply.

## Accuracy responsibilities

Target-geometry error and triangle-integration error remain separate. Profile
and azimuthal refinement improve the triangulated approximation to a smooth
target, while quadrature refinement improves integration on that fixed mesh.
Fixed quadrature is suitable for bulk maps only after integration convergence
has been demonstrated at the chosen cell locations. Adaptive quadrature
should be used for near-wall or cap-sensitive calculations. A positive target
boundary margin avoids exact target-surface points but does not by itself
prove that fixed quadrature is accurate or impose a finite-mesh clearance.

All profile, coordinate, mask, target-clearance, magnetization, and stored
field arrays on the immutable grid and map objects are owned and read-only
under normal public use.
