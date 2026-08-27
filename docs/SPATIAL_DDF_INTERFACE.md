# Spatial DDF handover interface

`demag3d` exports geometry-only data for spatial spin dynamics. The current
representative geometry is the axisymmetric reconstruction of
`Reactor_SV_inner.stl`, filled from the physical bottom at `z=0` to a flat
free surface containing 2.0 mL. Only this liquid volume is magnetized, and the
quantization/reference-magnetization axis is +z.

## Exported cells

The liquid is partitioned in the coordinates

\[
q = r^2/R(z)^2, \qquad dV = \pi R(z)^2\,dz\,dq.
\]

Axial boundaries enclose equal volume according to the exact integral of the
piecewise-linear profile. Uniform q boundaries then make all cells equal in
physical volume up to numerical roundoff. Cell `i` has the finite boundaries

\[
z_{i,\mathrm{lo}} \le z \le z_{i,\mathrm{hi}},\qquad
\sqrt{q_{i,\mathrm{lo}}}R(z) \le r \le
\sqrt{q_{i,\mathrm{hi}}}R(z).
\]

Cell IDs are zero based and deterministic:

```text
cell_id = axial_index * n_q + q_index
```

Ordering is axial-major, then q-major. This ordering must remain unchanged for
the future kernel. Representative z is the exact volume centroid of the axial
slab; representative q is the interval midpoint; and the collocation point is
`[sqrt(q_rep) R(z_rep), 0, z_rep]` at azimuth zero.

The NPZ contains both SI and handover-friendly units: positions in metres and
millimetres, volumes in cubic metres and cubic millimetres, and dimensionless
`x_parallel`. The companion JSON is the authoritative source for schema,
geometry, solver, mesh, refinement, provenance, and units metadata.

## Static geometry factor and Model A

For uniform unit magnetization along +z,

\[
x_i = x_{\parallel}(\mathbf r_i)
= \frac{1}{3}-N_{\parallel}(\mathbf r_i),
\qquad
B_{\mathrm{DDF},z}^{(M)}=\mu_0 M_z x_i.
\]

Each exported value is evaluated at the cell representative point using the
validated actual-reactor liquid surface mesh and `AnalyticTriangleSolver`. It
is not a cylindrical analytical approximation.

The intermediate static-spatial model computes local magnetizations in the
spin package,

\[
m_{i,a}(t)=\operatorname{Tr}(C_a\rho_i(t)), \qquad
\bar m_a(t)=\frac{\sum_i V_i m_{i,a}(t)}{\sum_i V_i},
\]

then uses

\[
q_{i,a}(t)=x_i\bar m_a(t).
\]

This Model A preserves static spatial variation of the reactor response but
lets every cell respond only to the global mean magnetization. Consequently,
`x_i` is insufficient when the magnetization itself becomes spatially
nonuniform.

## Model B: full finite-source-cell kernel

The full spatial model replaces the global-mean approximation with

\[
q_{i,a}(t)=\sum_j K_{ij}m_{j,a}(t).
\]

Rows of `K` are target cells and columns are source cells. `K_ij` is the
dimensionless local DDF geometry response at representative point `i` from
unit axial magnetization in finite source cell `j`, with all other cells
unmagnetized. The target is a representative-point collocation target; it is
not averaged over target cell `i`.

For `i != j`, the entry is the axial demagnetizing field
`H_demag,z / M_z` produced by finite source cell `j`. For `i == j`, the entry
is that finite-cell field at its own representative point plus exactly the
local Lorentz term `1/3`. Thus

\[
K_{ij}=\left.\frac{H_{z,j}(\mathbf r_i)}{M_{z,j}}\right|_{M_{z,j}=1}
       +\frac{1}{3}\delta_{ij}.
\]

Each generally annular source cell is evaluated as an outer
simply-connected solid minus an inner simply-connected solid. Both profiles
retain the cell endpoints and every production-profile knot strictly between
them, with radii scaled by `sqrt(q_hi)` or `sqrt(q_lo)`. A `q_lo=0` core cell
has no inner solid.

The finite source-cell geometry and physical source volume are already folded
into every column of `K`. The spin package must use

```text
q = K @ m
```

and **must not multiply `m` by `cell_volume` before this operation**. Cell
volumes remain separate because they are required for volume-weighted means,
observables, and other integrations. `K` is not forced to be symmetric: this
is a representative-point target collocation and finite-volume source
discretization.

For uniform unit longitudinal magnetization, the principal independent
demag3d validation is

```text
K @ ones ~= x_parallel
```

at the exact same ordered representative target cells. This identity checks
that all artificial internal source-cell boundaries cancel and that the
decomposed finite sources reproduce the validated complete-liquid solve.

## Spin-dynamics handover

### High-field reduced secular scope

The exported scalar `K_ij` is the geometry kernel for the **HIGH-FIELD
REDUCED SECULAR DDF MODEL** used by the target PySeq implementation. It is
**not** a complete arbitrary-vector Maxwell demagnetization tensor. One
scalar `K` is applied independently to `m_x`, `m_y`, and `m_z`, and PySeq
subsequently applies its `(-1, -1, +2)` secular component weights. The
current model therefore does not represent arbitrary cross-Cartesian
couplings such as `M_x -> B_y` or `M_z -> B_x`.

For local Cartesian magnetization amplitudes stored as `M` with shape
`(N, 3)`, and `K` with shape `(N, N)`, the geometry operation is

```text
Q[:, a] = K @ M[:, a]    # a = x, y, z
```

Equivalently, NumPy may apply the same operation to all components as
`Q = K @ M`. PySeq then applies its existing secular spin-component weights
`(-1, -1, +2)` and its own physical DDF scale. demag3d does not supply or
duplicate that prefactor.

> **Geometry-free `D0` requirement:** For Model A or Model B, the physical
> PySeq DDF scale `D0` must be **GEOMETRY-FREE**. Any legacy or nonspatial
> PySeq coefficient that already contains a sample geometry factor `x` must
> **not** be reused unchanged together with demag3d `x_i` or `K_ij`.
> Otherwise geometry would be double counted.

## Responsibility boundary

`demag3d` supplies geometry, cell volumes and positions, static geometry
factors, and the dimensionless finite-source kernel. The spin-dynamics package
owns the geometry-free DDF physical prefactor, concentration, polarization and
expectation-value normalization, gyromagnetic-ratio conventions, conversions
to Hz or rad/s, spin operators, density matrices, the `(-1, -1, +2)` secular
component weights, and Hamiltonian dynamics. None of those quantities is
embedded in the spatial-grid or kernel export.
