"""Closed triangular meshes generated from axisymmetric profiles."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .mesh import TriangleMesh


def _validated_real_scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        value_array = np.asarray(value)
        if value_array.shape != ():
            raise ValueError
        converted = float(value_array)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not np.isfinite(converted):
        raise ValueError(f"{name} must be a finite real scalar")
    return converted


def _validated_subdivision(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validated_profile(profile: ArrayLike) -> NDArray[np.float64]:
    try:
        profile_array = np.asarray(profile, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("profile must be a real array with shape (N, 2)") from error
    if profile_array.ndim != 2 or profile_array.shape[1] != 2:
        raise ValueError("profile must have shape (N, 2)")
    if len(profile_array) < 2:
        raise ValueError("profile must contain at least two points")
    if not np.all(np.isfinite(profile_array)):
        raise ValueError("profile must contain only finite values")

    z_coordinates = profile_array[:, 0]
    radii = profile_array[:, 1]
    if np.any(radii < 0.0):
        raise ValueError("profile radii must be non-negative")
    if np.any(np.diff(z_coordinates) <= 0.0):
        raise ValueError("profile z coordinates must be strictly increasing")
    if not np.any(radii > 0.0):
        raise ValueError("profile must contain at least one positive radius")
    if len(radii) > 2 and np.any(radii[1:-1] == 0.0):
        raise ValueError("intermediate profile radii must be positive")
    return profile_array


def _point_to_profile_clearance(
    points: NDArray[np.float64], profile: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return minimum meridional distance from ``(z, r)`` points to a profile.

    The profile must already satisfy :func:`_validated_profile`. Endpoint cap
    segments are included when their radii are positive; the symmetry axis is
    not a physical boundary.
    """

    segments = [
        (profile[index], profile[index + 1])
        for index in range(len(profile) - 1)
    ]
    if profile[0, 1] > 0.0:
        segments.append((np.array([profile[0, 0], 0.0]), profile[0]))
    if profile[-1, 1] > 0.0:
        segments.append((np.array([profile[-1, 0], 0.0]), profile[-1]))

    minimum = np.full(len(points), np.inf)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start, end in segments:
            direction = end - start
            length_squared = float(direction @ direction)
            projection = ((points - start) @ direction) / length_squared
            projection = np.clip(projection, 0.0, 1.0)
            closest = start + projection[:, None] * direction
            difference = points - closest
            distance = np.hypot(difference[:, 0], difference[:, 1])
            minimum = np.minimum(minimum, distance)
    if not np.all(np.isfinite(minimum)):
        raise FloatingPointError(
            "profile coordinates are outside the safe floating-point range "
            "for boundary-clearance calculation"
        )
    return minimum


def triangulated_surface_of_revolution(
    profile: ArrayLike, n_azimuth: int = 64
) -> TriangleMesh:
    """Revolve an upward ``[z, radius]`` profile into a closed triangle mesh.

    Positive-radius endpoints receive flat caps. A zero-radius endpoint is
    represented by one axis vertex and closes naturally through a triangle
    fan. Intermediate axis points are not supported. All faces are constructed
    with outward winding; no orientation correction is applied afterward.
    """

    profile_array = _validated_profile(profile)
    n_phi = _validated_subdivision("n_azimuth", n_azimuth, 3)

    angles = 2.0 * np.pi * np.arange(n_phi) / n_phi
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    vertices: list[tuple[float, float, float]] = []
    levels: list[list[int]] = []

    for z_coordinate, radius in profile_array:
        if radius == 0.0:
            levels.append([len(vertices)])
            vertices.append((0.0, 0.0, float(z_coordinate)))
        else:
            ring = []
            for x_unit, y_unit in unit_circle:
                ring.append(len(vertices))
                vertices.append(
                    (
                        float(radius * x_unit),
                        float(radius * y_unit),
                        float(z_coordinate),
                    )
                )
            levels.append(ring)

    faces: list[tuple[int, int, int]] = []
    for profile_index in range(len(profile_array) - 1):
        lower = levels[profile_index]
        upper = levels[profile_index + 1]
        lower_is_tip = len(lower) == 1
        upper_is_tip = len(upper) == 1

        for azimuth_index in range(n_phi):
            next_index = (azimuth_index + 1) % n_phi
            if lower_is_tip:
                faces.append(
                    (lower[0], upper[next_index], upper[azimuth_index])
                )
            elif upper_is_tip:
                faces.append(
                    (lower[azimuth_index], lower[next_index], upper[0])
                )
            else:
                faces.append(
                    (
                        lower[azimuth_index],
                        lower[next_index],
                        upper[next_index],
                    )
                )
                faces.append(
                    (
                        lower[azimuth_index],
                        upper[next_index],
                        upper[azimuth_index],
                    )
                )

    if profile_array[0, 1] > 0.0:
        center_index = len(vertices)
        vertices.append((0.0, 0.0, float(profile_array[0, 0])))
        bottom_ring = levels[0]
        for azimuth_index in range(n_phi):
            next_index = (azimuth_index + 1) % n_phi
            faces.append(
                (center_index, bottom_ring[next_index], bottom_ring[azimuth_index])
            )

    if profile_array[-1, 1] > 0.0:
        center_index = len(vertices)
        vertices.append((0.0, 0.0, float(profile_array[-1, 0])))
        top_ring = levels[-1]
        for azimuth_index in range(n_phi):
            next_index = (azimuth_index + 1) % n_phi
            faces.append(
                (center_index, top_ring[azimuth_index], top_ring[next_index])
            )

    return TriangleMesh(
        np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    )


def hemispherical_bottom_profile(
    radius: float,
    cylinder_height: float,
    n_bottom: int = 16,
    z0: float = 0.0,
) -> NDArray[np.float64]:
    """Return an upward profile for a hemispherical bottom and cylinder.

    ``n_bottom`` is the number of equal-angle meridional sections between the
    bottom pole and the hemisphere-cylinder join. The returned profile owns
    its data and contains the pole and join exactly once each.
    """

    radius_value = _validated_real_scalar("radius", radius)
    height_value = _validated_real_scalar("cylinder_height", cylinder_height)
    z0_value = _validated_real_scalar("z0", z0)
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if height_value < 0.0:
        raise ValueError("cylinder_height must be non-negative")
    n_sections = _validated_subdivision("n_bottom", n_bottom, 2)

    polar_angles = np.linspace(0.0, np.pi / 2.0, n_sections + 1)
    with np.errstate(over="ignore", invalid="ignore"):
        profile = np.column_stack(
            (
                z0_value + radius_value * (1.0 - np.cos(polar_angles)),
                radius_value * np.sin(polar_angles),
            )
        )
    profile[0] = (z0_value, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        join_z = z0_value + radius_value
        top_z = join_z + height_value
    profile[-1] = (join_z, radius_value)
    if height_value > 0.0:
        profile = np.vstack((profile, (top_z, radius_value)))
    if not np.all(np.isfinite(profile)) or np.any(np.diff(profile[:, 0]) <= 0.0):
        raise ValueError(
            "parameters must produce finite, strictly increasing profile coordinates"
        )
    return profile


def spherical_cap_bottom_profile(
    radius: float,
    cap_depth: float,
    cylinder_height: float,
    n_bottom: int = 16,
    z0: float = 0.0,
) -> NDArray[np.float64]:
    """Return an upward profile for a spherical-cap bottom and cylinder.

    ``n_bottom`` is the number of equal-angle meridional sections between the
    bottom tip and the cap-cylinder join. The supported reactor family has
    ``0 < cap_depth <= radius``. The returned profile owns its data and
    contains the tip and join exactly once each.

    The cap is sampled using the stable half-angle form
    ``z - z0 = 2*a*sin(theta/2)**2`` rather than subtracting nearly equal
    terms for shallow caps. Here ``a`` is the generating-sphere radius and
    ``theta`` is sampled uniformly in spherical meridional arc length.
    """

    radius_value = _validated_real_scalar("radius", radius)
    depth_value = _validated_real_scalar("cap_depth", cap_depth)
    height_value = _validated_real_scalar("cylinder_height", cylinder_height)
    z0_value = _validated_real_scalar("z0", z0)
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if depth_value <= 0.0:
        raise ValueError("cap_depth must be positive")
    if depth_value > radius_value:
        raise ValueError("cap_depth must be <= radius")
    if height_value < 0.0:
        raise ValueError("cylinder_height must be non-negative")
    n_sections = _validated_subdivision("n_bottom", n_bottom, 2)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        depth_ratio = depth_value / radius_value
        sphere_radius = 0.5 * radius_value * (
            1.0 / depth_ratio + depth_ratio
        )
        theta_end = 2.0 * np.arctan2(depth_value, radius_value)
        theta = np.linspace(0.0, theta_end, n_sections + 1)
        profile = np.column_stack(
            (
                z0_value + sphere_radius * (2.0 * np.sin(theta / 2.0) ** 2),
                sphere_radius * np.sin(theta),
            )
        )
        join_z = z0_value + depth_value
        top_z = join_z + height_value

    profile[0] = (z0_value, 0.0)
    profile[-1] = (join_z, radius_value)
    if height_value > 0.0:
        profile = np.vstack((profile, (top_z, radius_value)))
    if (
        not np.isfinite(sphere_radius)
        or not np.all(np.isfinite(profile))
        or np.any(np.diff(profile[:, 0]) <= 0.0)
    ):
        raise ValueError(
            "parameters must produce finite, strictly increasing profile coordinates"
        )
    return profile
