"""Summarize spherical-cap reactor bottoms and independent study sampling."""

import numpy as np

from demag3d.geometry import (
    spherical_cap_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.studies import axisymmetric_volume_quadrature, target_profile_volume


radius = 1.0
cylinder_height = 1.0
n_bottom = 32
n_azimuth = 128
study_controls = {
    "z_panels": 8,
    "z_order": 2,
    "radial_panels": 8,
    "radial_order": 2,
}

print("Spherical-cap-bottom reactor family")
print(f"R={radius:g}, cylinder_height={cylinder_height:g}")
print(f"n_bottom={n_bottom}, n_azimuth={n_azimuth}")
print(
    "study controls: "
    f"z_panels={study_controls['z_panels']}, "
    f"z_order={study_controls['z_order']}, "
    f"radial_panels={study_controls['radial_panels']}, "
    f"radial_order={study_controls['radial_order']}"
)

for depth_ratio in (0.1, 0.25, 0.5, 0.75, 1.0):
    cap_depth = depth_ratio * radius
    sphere_radius = (radius**2 + cap_depth**2) / (2.0 * cap_depth)
    smooth_cap_volume = (
        np.pi * cap_depth * (3.0 * radius**2 + cap_depth**2) / 6.0
    )
    smooth_volume = smooth_cap_volume + np.pi * radius**2 * cylinder_height
    smooth_area = (
        np.pi * (radius**2 + cap_depth**2)
        + 2.0 * np.pi * radius * cylinder_height
        + np.pi * radius**2
    )
    profile = spherical_cap_bottom_profile(
        radius,
        cap_depth,
        cylinder_height,
        n_bottom=n_bottom,
    )
    profile_volume = target_profile_volume(profile)
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=n_azimuth)
    quadrature = axisymmetric_volume_quadrature(profile, **study_controls)

    print()
    print(f"cap_depth/R: {depth_ratio:.2f}")
    print(f"  generating sphere radius/R: {sphere_radius / radius:.12g}")
    print(f"  target profile points: {len(profile)}")
    print("  smooth analytical:")
    print(f"    volume: {smooth_volume:.12g}")
    print(f"    surface area: {smooth_area:.12g}")
    print("  piecewise target profile:")
    print(f"    volume: {profile_volume:.12g}")
    print(
        "    relative smooth-volume error: "
        f"{profile_volume / smooth_volume - 1.0:.6e}"
    )
    print("  triangular mesh:")
    print(f"    volume: {mesh.signed_volume:.12g}")
    print(f"    surface area: {mesh.surface_area:.12g}")
    print(
        "    relative smooth-volume error: "
        f"{mesh.signed_volume / smooth_volume - 1.0:.6e}"
    )
    print(
        "    relative smooth-area error: "
        f"{mesh.surface_area / smooth_area - 1.0:.6e}"
    )
    print("  study quadrature:")
    print(f"    n_points: {quadrature.n_points}")
    print(
        "    relative quadrature-to-target-profile volume error: "
        f"{quadrature.volume / profile_volume - 1.0:.6e}"
    )
