# Planned numerical method

The first numerical representation will be a closed triangular surface mesh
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

STEP S3 will first implement a deliberately simple triangle-centroid
approximation. Its purpose is to validate signs, outward normals, geometry
handling, and APIs against analytical reference cases.

A later step will replace or supplement that approximation with proper
triangle quadrature and explicit near-surface treatment. No numerical surface
integration is implemented in STEP S2.

