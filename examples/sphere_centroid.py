"""Compare the centroid surface solver with the analytical sphere result."""

import numpy as np

from demag3d.geometry import triangulated_sphere
from demag3d.solvers import SurfaceChargeSolver, sphere_demagnetizing_field


mesh = triangulated_sphere(radius=1.0, subdivisions=4)
solver = SurfaceChargeSolver(mesh)
magnetization = np.array([0.0, 0.0, 1.0])

numerical = solver.demagnetizing_field([0.0, 0.0, 0.0], magnetization)
analytical = sphere_demagnetizing_field(magnetization)
relative_error = np.linalg.norm(numerical - analytical) / np.linalg.norm(analytical)

print(f"Number of triangles: {len(mesh.faces)}")
print(f"Numerical H_demag [A/m]: {numerical}")
print(f"Analytical H_demag [A/m]: {analytical}")
print(f"Relative error: {relative_error:.6%}")
