"""Construct and summarize three closed axisymmetric reactor meshes."""

import numpy as np

from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)


def summarize(
    name: str,
    profile: np.ndarray,
    analytical_volume: float,
    analytical_area: float,
    n_azimuth: int = 64,
) -> None:
    """Print geometry and closure diagnostics for one reactor profile."""

    mesh = triangulated_surface_of_revolution(profile, n_azimuth=n_azimuth)
    area_normal_sum = np.sum(
        mesh.face_areas[:, None] * mesh.face_normals, axis=0
    )
    magnetization = np.array([0.0, 0.0, 1.0])
    total_charge = np.sum(
        (mesh.face_normals @ magnetization) * mesh.face_areas
    )

    print(name)
    print(f"  vertices: {len(mesh.vertices)}")
    print(f"  faces: {len(mesh.faces)}")
    print(f"  surface area: {mesh.surface_area:.12g}")
    print(f"  enclosed volume: {mesh.signed_volume:.12g}")
    print(
        "  area-weighted normal: "
        f"[{area_normal_sum[0]:.6e}, {area_normal_sum[1]:.6e}, "
        f"{area_normal_sum[2]:.6e}]"
    )
    print(f"  total magnetic surface charge: {total_charge:.6e}")
    print(f"  analytical volume: {analytical_volume:.12g}")
    print(
        "  relative volume error: "
        f"{abs(mesh.signed_volume / analytical_volume - 1.0):.6e}"
    )
    print(f"  analytical surface area: {analytical_area:.12g}")
    print(
        "  relative surface-area error: "
        f"{abs(mesh.surface_area / analytical_area - 1.0):.6e}"
    )


radius = 1.0
total_height = 2.0

flat_profile = np.array([[0.0, radius], [total_height, radius]])
flat_volume = np.pi * radius**2 * total_height
flat_area = 2.0 * np.pi * radius * total_height + 2.0 * np.pi * radius**2
summarize("Flat-bottom cylinder", flat_profile, flat_volume, flat_area)

cone_height = 0.5
conical_profile = np.array(
    [[0.0, 0.0], [cone_height, radius], [total_height, radius]]
)
conical_volume = (
    np.pi * radius**2 * cone_height / 3.0
    + np.pi * radius**2 * (total_height - cone_height)
)
conical_area = (
    np.pi * radius * np.hypot(radius, cone_height)
    + 2.0 * np.pi * radius * (total_height - cone_height)
    + np.pi * radius**2
)
print()
summarize(
    "Conical-bottom cylinder", conical_profile, conical_volume, conical_area
)

cylinder_height = 1.0
rounded_profile = hemispherical_bottom_profile(
    radius, cylinder_height, n_bottom=32
)
rounded_volume = (
    2.0 * np.pi * radius**3 / 3.0 + np.pi * radius**2 * cylinder_height
)
rounded_area = (
    2.0 * np.pi * radius**2
    + 2.0 * np.pi * radius * cylinder_height
    + np.pi * radius**2
)
print()
summarize(
    "Hemispherical-bottom cylinder",
    rounded_profile,
    rounded_volume,
    rounded_area,
)
