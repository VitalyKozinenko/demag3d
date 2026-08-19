# Physics conventions

This document is the authoritative source for the physics conventions in
`demag3d`. Physics-related code and documentation must remain consistent with
it.

## Coordinates, units, and magnetization

- All internal quantities use SI units.
- Coordinates form a right-handed Cartesian system.
- The default applied-field direction is (+z).
- Surface normals always point outward from the magnetized sample volume.
- Version 0.1 assumes uniform magnetization, \(\mathbf M(\mathbf r)=\mathbf M_0\).

Uniform magnetization has zero bulk divergence. The magnetostatic problem can
therefore be represented by the magnetic surface-charge density

\[
\sigma_m(\mathbf r') = \mathbf M\mathbin{\cdot}\mathbf n(\mathbf r').
\]

With outward normals, the demagnetizing field at field point \(\mathbf r\) is

\[
\mathbf H_\mathrm{demag}(\mathbf r)=\frac{1}{4\pi}
\int_S \sigma_m(\mathbf r')
\frac{\mathbf r-\mathbf r'}{|\mathbf r-\mathbf r'|^3}\,dS'.
\]

This sign convention is mandatory throughout the package.

## Distinct field quantities

The following quantities describe different physics and must never be
conflated:

1. The demagnetizing field, \(\mathbf H_\mathrm{demag}\), in A/m.
2. The magnetization-induced macroscopic flux density inside the material,
   \(\mathbf B_\mathrm{macro}^{(M)}=\mu_0(\mathbf H_\mathrm{demag}+\mathbf M)\),
   in tesla.
3. The nuclear local distant dipolar field for an isotropic liquid, including
   the Lorentz spherical-cavity correction,
   \(\mathbf B_\mathrm{DDF}=\mu_0(\mathbf H_\mathrm{demag}+\mathbf M/3)\),
   in tesla.

\(\mathbf B_\mathrm{DDF}\) is only the magnetization-induced DDF. It does not
include the externally applied \(B_0\).

The package currently uses the conventional vacuum-permeability value
\(\mu_0=4\pi\times10^{-7}\ \mathrm{N\,A^{-2}}\). This value is explicitly
defined in `demag3d.fields` without requiring SciPy.

## Demagnetization tensor

The position-dependent demagnetization tensor \(\mathbf N(\mathbf r)\) is
defined by

\[
\mathbf H_\mathrm{demag}(\mathbf r)=-\mathbf N(\mathbf r)\mathbf M.
\]

Consequently,

\[
\mathbf B_\mathrm{DDF}(\mathbf r)=\mu_0
\left[\frac{\mathbf I}{3}-\mathbf N(\mathbf r)\right]\mathbf M.
\]

For general non-ellipsoidal geometries, \(\mathbf N(\mathbf r)\) varies with
position.

