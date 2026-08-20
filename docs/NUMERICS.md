# Numerical methods

The numerical representation is a closed triangular surface mesh
whose face normals are consistently oriented outward from the magnetized
sample volume.

For uniform magnetization, the solver will use a magnetic-charge
boundary-element formulation:

\[
\sigma_m(\mathbf r')=\mathbf M\mathbin{\cdot}\mathbf n(\mathbf r'),
\]

\[
\mathbf H_\mathrm{demag}(\mathbf r)=\frac{1}{4\pi}
\int_S \sigma_m(\mathbf r')
\frac{\mathbf r-\mathbf r'}{|\mathbf r-\mathbf r'|^3}\,dS'.
\]

STEP S3-A implements a deliberately simple triangle-centroid prototype. Every
triangle is approximated as a point magnetic charge located at its centroid:

\[
\mathbf H_\mathrm{demag}(\mathbf r)\mathrel{\approx}\frac{1}{4\pi}
\sum_j \sigma_j A_j
\frac{\mathbf r-\mathbf c_j}{|\mathbf r-\mathbf c_j|^3},
\qquad \sigma_j=\mathbf M\mathbin{\cdot}\mathbf n_j.
\]

The prototype has been checked against two exact reference cases: the uniform
interior field of a uniformly magnetized sphere and the axial field of a
finite cylinder. Mesh refinement reduces the error in both cases.

For a z-aligned cylinder magnetized parallel to its axis, the ideal surface
charge has a particularly simple structure:

\[
\sigma_m=0 \quad \text{on the vertical side wall},
\]

\[
\sigma_m=+M_z \quad \text{on the top cap}, \qquad
\sigma_m=-M_z \quad \text{on the bottom cap}.
\]

These sphere and finite-cylinder checks validate signs, outward normals,
geometry handling, APIs, and convergence. The centroid approximation is not
the final numerical method. In particular, treating a whole face as a point
charge becomes inaccurate near a surface. Accurate near-surface calculations
require improved triangle integration. An observation point exactly at a
triangle centroid is rejected as singular. Calculations that overflow or
otherwise produce non-finite kernel values are also rejected; this guard does
not make finite near-surface results accurate.

## DDF cancellation sensitivity

At the center of an axial cylinder, define the DDF geometry factor

\[
\frac{B_{\mathrm{DDF},z}}{\mu_0 M_z}=x=\frac{1}{3}-N_z.
\]

When \(N_z\) is close to \(1/3\), \(x\) is a small cancellation residual.
A small absolute error in \(N_z\), and therefore in \(H_\mathrm{demag}\), can
become a much larger relative error in \(x\). For the current fine centroid
mesh of a cylinder with \(R=1\) and \(L=2\), the relative error in
\(H_z\) (or \(N_z\)) is approximately 0.08 percent, while the relative error
in \(x\) is approximately 0.58 percent. Applications involving
\(B_\mathrm{DDF}\) should therefore assess convergence directly on the DDF
field or on \(x\), rather than infer it only from the relative error in
\(H_\mathrm{demag}\).

A later step will replace or supplement this approximation with proper
triangle quadrature and explicit near-surface treatment.
