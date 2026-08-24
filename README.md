# demag3d

`demag3d` is a scientific Python package for calculating demagnetizing fields
and distant dipolar fields in magnetized samples of arbitrary geometry.

The project is currently at an early validation stage. Version 0.1 assumes
uniform magnetization and provides analytical sphere and finite-cylinder
references, the validated prototype `SurfaceChargeSolver`, and a separate
seven-point `TriangleQuadratureSolver`. The experimental S4-B
`AdaptiveTriangleQuadratureSolver` adds validated near-surface integration
with estimator diagnostics and explicit max-depth failure. Fixed and adaptive
triangle quadrature reduce planar-face integration error but do not remove
mesh geometry error. A nonzero absolute tolerance is recommended when fields
may approach zero, and exact on-surface evaluation is not supported.
`AnalyticTriangleSolver` analytically integrates the constant surface charge
on every planar triangle for uniform magnetization. It removes per-triangle
quadrature error for the supplied mesh, while retaining finite-mesh geometry
and floating-point error; exact source-surface observations remain
unsupported.

Closed reactor meshes can be generated from generic axisymmetric `[z, radius]`
profiles, including flat, conical, and rounded bottoms. Rounded bottoms can be
parameterized continuously from shallow spherical caps to a hemisphere.
Comparable flat, conical, and spherical-cap reactor families can be normalized
at fixed outer envelope or at equal intended smooth liquid volume.
Curved profile and azimuthal resolution are controlled separately, and
adaptive quadrature is recommended for demanding near-surface or cap-sensitive
field evaluation. See
[`docs/GEOMETRY.md`](docs/GEOMETRY.md) for the profile and closure conventions.

Regular axisymmetric r-z grids can store meridional `H_demag` and `B_DDF`
maps, together with the local scalar projections `N_parallel` and
`x_parallel`. Each grid retains its generating target profile, while strict-
interior masks and target-boundary clearance keep unsupported surface cells
separate from evaluated cells. See
[`docs/FIELDMAPS.md`](docs/FIELDMAPS.md) for indexing, mask, and accuracy
details. An optional Matplotlib layer plots native half-plane maps, axial-M
mirrored cross-sections, and exact-grid centerlines without changing the
underlying field-map data.

Axisymmetric target volumes can also be sampled with segmentation-independent
Gauss-Legendre panels in normalized axial position and normalized
enclosed-volume radius `q=r^2/R(z)^2`. The resulting physical volume weights
support distributions and volume-weighted statistics of `x_parallel`,
`N_parallel`, and scalar field components without treating r-z pixels as
equal volumes. Exact target volume, numerical-volume error, normalized sample
coordinates, and target-boundary clearance remain available as study
provenance. See [`docs/STUDIES.md`](docs/STUDIES.md) for the three independent
volume-sampling, field-integration, and target-geometry convergence
requirements. The accompanying geometry example demonstrates sampling and
field validation; it does not rank reactor geometries.

## Installation

Python 3.12 or newer is required. From the repository root, create and activate
the environment of your choice, then run:

```console
python -m pip install -e ".[dev]"
```

Install the optional visualization support with:

```console
python -m pip install -e ".[plot]"
```

To run the complete test suite, including Matplotlib visualization tests, use:

```console
python -m pip install -e ".[dev,plot]"
```

## Tests

```console
pytest -q
```

The field conventions and definitions used by the package are specified in
[`docs/PHYSICS.md`](docs/PHYSICS.md).
