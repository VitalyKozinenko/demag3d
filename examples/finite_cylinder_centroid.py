"""Compare the centroid surface solver with the exact cylinder-axis field."""

import numpy as np

from demag3d.geometry import triangulated_cylinder
from demag3d.solvers import (
    SurfaceChargeSolver,
    cylinder_axis_demagnetizing_field,
    cylinder_center_demagnetizing_factor,
)


radius = 1.0
length = 2.0
magnetization = np.array([0.0, 0.0, 1.0])
z_positions = np.array([0.0, 0.25, 0.5])

mesh = triangulated_cylinder(
    radius=radius,
    length=length,
    n_azimuth=64,
    n_axial=1,
    n_radial=16,
)
solver = SurfaceChargeSolver(mesh)
points = np.column_stack((np.zeros((len(z_positions), 2)), z_positions))
numerical = solver.demagnetizing_field(points, magnetization)[:, 2]
analytical = cylinder_axis_demagnetizing_field(
    z_positions, radius, length, magnetization[2]
)
absolute_error = np.abs(numerical - analytical)
relative_error = absolute_error / np.abs(analytical)

print("z       numerical H_z   analytical H_z   absolute error   relative error")
for z, numerical_h, analytical_h, absolute, relative in zip(
    z_positions, numerical, analytical, absolute_error, relative_error
):
    print(
        f"{z:0.2f}   {numerical_h: .10f}   {analytical_h: .10f}"
        f"   {absolute:.3e}       {relative:.6%}"
    )

numerical_n_z = -numerical[0] / magnetization[2]
analytical_n_z = cylinder_center_demagnetizing_factor(radius, length)
numerical_x = 1.0 / 3.0 - numerical_n_z
analytical_x = 1.0 / 3.0 - analytical_n_z

print(f"\nNumber of triangles: {len(mesh.faces)}")
print(f"Numerical center N_z: {numerical_n_z:.10f}")
print(f"Analytical center N_z: {analytical_n_z:.10f}")
print(f"Numerical center DDF geometry factor x: {numerical_x:.10f}")
print(f"Analytical center DDF geometry factor x: {analytical_x:.10f}")
