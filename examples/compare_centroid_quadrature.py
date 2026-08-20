"""Compare centroid and fixed-quadrature surface solvers."""

import numpy as np

from demag3d.geometry import triangulated_cylinder, triangulated_sphere
from demag3d.solvers import (
    SurfaceChargeSolver,
    TriangleQuadratureSolver,
    cylinder_axis_demagnetizing_field,
)


magnetization = np.array([0.0, 0.0, 1.0])

print("SPHERE")
print(
    "faces   centroid H_z      quadrature H_z    exact H_z         "
    "centroid rel err   quadrature rel err   same-mesh difference"
)
sphere_exact_h_z = -1.0 / 3.0
for level in (1, 2, 3, 4):
    mesh = triangulated_sphere(radius=1.0, subdivisions=level)
    point = np.array([0.0, 0.0, 0.0])
    centroid_h_z = SurfaceChargeSolver(mesh).demagnetizing_field(
        point, magnetization
    )[2]
    quadrature_h_z = TriangleQuadratureSolver(mesh).demagnetizing_field(
        point, magnetization
    )[2]
    centroid_relative_error = abs(centroid_h_z - sphere_exact_h_z) / abs(
        sphere_exact_h_z
    )
    quadrature_relative_error = abs(quadrature_h_z - sphere_exact_h_z) / abs(
        sphere_exact_h_z
    )
    difference = abs(quadrature_h_z - centroid_h_z)
    print(
        f"{len(mesh.faces):5d}   {centroid_h_z: .12f}   "
        f"{quadrature_h_z: .12f}   {sphere_exact_h_z: .12f}   "
        f"{centroid_relative_error: .6e}      "
        f"{quadrature_relative_error: .6e}       {difference: .6e}"
    )


print("\nCYLINDER")
print(
    "mesh     faces   z      centroid H_z      quadrature H_z    "
    "smooth H_z        centroid rel err   quadrature rel err   "
    "same-mesh difference"
)
radius = 1.0
length = 2.0
z_positions = np.array([0.0, 0.5])
points = np.column_stack((np.zeros((len(z_positions), 2)), z_positions))
analytical = cylinder_axis_demagnetizing_field(
    z_positions, radius, length, magnetization[2]
)
cylinder_resolutions = {
    "coarse": (16, 4),
    "medium": (32, 8),
    "fine": (64, 16),
}
fine_centroid_h_z = 0.0
fine_quadrature_h_z = 0.0
for name, (n_azimuth, n_radial) in cylinder_resolutions.items():
    mesh = triangulated_cylinder(
        radius=radius,
        length=length,
        n_azimuth=n_azimuth,
        n_axial=1,
        n_radial=n_radial,
    )
    centroid = SurfaceChargeSolver(mesh).demagnetizing_field(
        points, magnetization
    )[:, 2]
    quadrature = TriangleQuadratureSolver(mesh).demagnetizing_field(
        points, magnetization
    )[:, 2]
    centroid_relative_error = np.abs(centroid - analytical) / np.abs(analytical)
    quadrature_relative_error = np.abs(quadrature - analytical) / np.abs(analytical)
    if name == "fine":
        fine_centroid_h_z = float(centroid[0])
        fine_quadrature_h_z = float(quadrature[0])
    for index, z in enumerate(z_positions):
        print(
            f"{name:6s}   {len(mesh.faces):5d}   {z:0.1f}   "
            f"{centroid[index]: .12f}   {quadrature[index]: .12f}   "
            f"{analytical[index]: .12f}   "
            f"{centroid_relative_error[index]: .6e}      "
            f"{quadrature_relative_error[index]: .6e}       "
            f"{abs(quadrature[index] - centroid[index]): .6e}"
        )

x_exact = 0.0404401145198809
centroid_x = 1.0 / 3.0 + fine_centroid_h_z
quadrature_x = 1.0 / 3.0 + fine_quadrature_h_z
centroid_x_relative_error = abs(centroid_x - x_exact) / abs(x_exact)
quadrature_x_relative_error = abs(quadrature_x - x_exact) / abs(x_exact)

print("\nFINE CYLINDER CENTER DDF GEOMETRY FACTOR")
print(f"centroid center x:          {centroid_x:.15f}")
print(f"quadrature center x:        {quadrature_x:.15f}")
print(f"analytical center x:        {x_exact:.15f}")
print(f"centroid relative x error:  {centroid_x_relative_error:.6e}")
print(f"quadrature relative x error:{quadrature_x_relative_error: .6e}")

print(
    "\nAt the sphere center, octahedral symmetry makes -M/3 exact for the "
    "fixed polyhedral mesh; the quadrature residual therefore measures "
    "integration error."
)
print(
    "For the cylinder, comparison with the smooth analytical result includes "
    "polygonal-boundary error; centroid and geometry errors may partially "
    "cancel."
)
