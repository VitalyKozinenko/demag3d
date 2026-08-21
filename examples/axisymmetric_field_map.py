"""Evaluate a bulk r-z field map for a hemispherical-bottom reactor."""

import numpy as np

from demag3d import axisymmetric_grid_from_profile, evaluate_axisymmetric_field_map
from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import TriangleQuadratureSolver


def print_range(name: str, values: np.ndarray, valid_mask: np.ndarray) -> None:
    """Print the finite range of one scalar map over valid cells."""

    valid_values = values[valid_mask]
    print(f"  {name:<10s} [{np.min(valid_values): .8e}, {np.max(valid_values): .8e}]")


radius = 1.0
cylinder_height = 1.0
profile = hemispherical_bottom_profile(
    radius, cylinder_height, n_bottom=16
)
mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
grid = axisymmetric_grid_from_profile(
    profile,
    n_r=21,
    n_z=33,
    target_boundary_margin=0.1,
)
magnetization = np.array([0.0, 0.0, 1.0])
field_map = evaluate_axisymmetric_field_map(
    TriangleQuadratureSolver(mesh), grid, magnetization
)

valid_clearance = grid.target_boundary_clearance[grid.valid_mask]
print("Hemispherical-bottom reactor bulk field map")
print(f"  geometry faces: {len(mesh.faces)}")
print(f"  target profile points: {len(grid.target_profile)}")
print(f"  grid shape (n_z, n_r): {grid.shape}")
print(f"  strictly inside points: {np.count_nonzero(grid.inside_mask)}")
print(f"  valid points after margin: {np.count_nonzero(grid.valid_mask)}")
print(
    "  minimum valid target-boundary clearance: "
    f"{np.min(valid_clearance):.8e}"
)
print(
    "  maximum valid target-boundary clearance: "
    f"{np.max(valid_clearance):.8e}"
)

print("\nRanges over valid cells")
print_range("H_r", field_map.H_r, grid.valid_mask)
print_range("H_z", field_map.H_z, grid.valid_mask)
print_range("B_DDF,r", field_map.B_DDF_r, grid.valid_mask)
print_range("B_DDF,z", field_map.B_DDF_z, grid.valid_mask)
print_range("N_parallel", field_map.N_parallel, grid.valid_mask)
print_range("x_parallel", field_map.x_parallel, grid.valid_mask)

axis_indices = np.flatnonzero(grid.valid_mask[:, 0])
representative = axis_indices[
    np.unique(np.linspace(0, len(axis_indices) - 1, 7, dtype=int))
]
print("\nRepresentative valid r=0 centerline cells")
print("           z             H_z         B_DDF,z      x_parallel")
for i_z in representative:
    print(
        f"  {grid.z[i_z]: .8e}  {field_map.H_z[i_z, 0]: .8e}"
        f"  {field_map.B_DDF_z[i_z, 0]: .8e}"
        f"  {field_map.x_parallel[i_z, 0]: .8e}"
    )
