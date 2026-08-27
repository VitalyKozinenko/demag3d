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

## Future Model B kernel contract

The full model will replace Model A with

\[
q_{i,a}(t)=\sum_j K_{ij}m_{j,a}(t).
\]

`K_ij` is not implemented in this stage. It must use exactly the exported cell
ordering and interpret every source cell as the finite axisymmetric volume
defined above. Whether source-cell volume is folded into `K_ij` remains an
explicit future-contract decision. For uniform unit longitudinal
magnetization, the required validation is

```text
K @ ones ~= x_parallel
```

at the same representative target cells, within the selected finite-cell and
collocation conventions.

## Responsibility boundary

`demag3d` supplies geometry, cell volumes and positions, and dimensionless DDF
geometry factors. The spin-dynamics package owns concentration, polarization
normalization, gyromagnetic ratios, conversions to Hz or rad/s, spin
operators, density matrices, secular operator structure, and Hamiltonian
prefactors. None of those quantities is embedded in the spatial-grid export.
