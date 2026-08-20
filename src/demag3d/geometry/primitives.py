"""Simple analytical geometry descriptors and mesh generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .mesh import TriangleMesh


@dataclass(frozen=True)
class Sphere:
    """A sphere described by its radius in metres."""

    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")


@dataclass(frozen=True)
class Cylinder:
    """A z-aligned cylinder described by radius and total length in metres."""

    radius: float
    length: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if self.length <= 0:
            raise ValueError("length must be positive")


def triangulated_sphere(
    radius: float, subdivisions: int = 0, center: ArrayLike = (0.0, 0.0, 0.0)
) -> TriangleMesh:
    """Return an outward-wound sphere mesh made by subdividing an octahedron.

    Every subdivision splits each face into four triangles and projects new
    edge midpoints onto the sphere. Thus subdivision level ``s`` has
    ``8 * 4**s`` faces.
    """

    radius_value = float(radius)
    if not np.isfinite(radius_value):
        raise ValueError("radius must be finite")
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if isinstance(subdivisions, (bool, np.bool_)) or not isinstance(
        subdivisions, (int, np.integer)
    ):
        raise ValueError("subdivisions must be a non-negative integer")
    if subdivisions < 0:
        raise ValueError("subdivisions must be a non-negative integer")

    center_array = np.asarray(center, dtype=float)
    if center_array.shape != (3,):
        raise ValueError("center must have shape (3,)")
    if not np.all(np.isfinite(center_array)):
        raise ValueError("center must contain only finite values")

    vertices = [
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
    ]
    faces = [
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ]

    for _ in range(int(subdivisions)):
        midpoint_indices: dict[tuple[int, int], int] = {}
        refined_faces: list[tuple[int, int, int]] = []

        def midpoint_index(first: int, second: int) -> int:
            edge = tuple(sorted((first, second)))
            if edge not in midpoint_indices:
                midpoint = vertices[first] + vertices[second]
                midpoint /= np.linalg.norm(midpoint)
                midpoint_indices[edge] = len(vertices)
                vertices.append(midpoint)
            return midpoint_indices[edge]

        for first, second, third in faces:
            first_second = midpoint_index(first, second)
            second_third = midpoint_index(second, third)
            third_first = midpoint_index(third, first)
            refined_faces.extend(
                [
                    (first, first_second, third_first),
                    (first_second, second, second_third),
                    (third_first, second_third, third),
                    (first_second, second_third, third_first),
                ]
            )
        faces = refined_faces

    vertex_array = radius_value * np.asarray(vertices) + center_array
    return TriangleMesh(vertex_array, np.asarray(faces, dtype=np.int64))


def triangulated_cylinder(
    radius: float,
    length: float,
    n_azimuth: int = 32,
    n_axial: int = 1,
    n_radial: int = 8,
    center: ArrayLike = (0.0, 0.0, 0.0),
) -> TriangleMesh:
    """Return an outward-wound, closed mesh of a finite z-aligned cylinder.

    The side wall uses ``n_axial`` sections, and each flat end cap uses
    ``n_radial`` concentric sections. The outer cap rings share vertices with
    the corresponding side-wall boundary rings.
    """

    try:
        radius_value = float(radius)
        length_value = float(length)
    except (TypeError, ValueError) as error:
        raise ValueError("radius and length must be real scalars") from error
    if not np.isfinite(radius_value) or radius_value <= 0.0:
        raise ValueError("radius must be finite and positive")
    if not np.isfinite(length_value) or length_value <= 0.0:
        raise ValueError("length must be finite and positive")

    subdivisions = {
        "n_azimuth": (n_azimuth, 3),
        "n_axial": (n_axial, 1),
        "n_radial": (n_radial, 1),
    }
    for name, (value, minimum) in subdivisions.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
        if value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    center_array = np.asarray(center, dtype=float)
    if center_array.shape != (3,):
        raise ValueError("center must have shape (3,)")
    if not np.all(np.isfinite(center_array)):
        raise ValueError("center must contain only finite values")

    n_phi = int(n_azimuth)
    n_z = int(n_axial)
    n_r = int(n_radial)
    angles = 2.0 * np.pi * np.arange(n_phi) / n_phi
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    z_offsets = np.linspace(-length_value / 2.0, length_value / 2.0, n_z + 1)

    vertices: list[tuple[float, float, float]] = []
    side_rings: list[list[int]] = []
    for z_offset in z_offsets:
        ring: list[int] = []
        for x_unit, y_unit in circle:
            ring.append(len(vertices))
            vertices.append(
                (
                    center_array[0] + radius_value * x_unit,
                    center_array[1] + radius_value * y_unit,
                    center_array[2] + z_offset,
                )
            )
        side_rings.append(ring)

    faces: list[tuple[int, int, int]] = []
    for axial_index in range(n_z):
        lower = side_rings[axial_index]
        upper = side_rings[axial_index + 1]
        for azimuth_index in range(n_phi):
            next_index = (azimuth_index + 1) % n_phi
            faces.append(
                (lower[azimuth_index], lower[next_index], upper[next_index])
            )
            faces.append(
                (lower[azimuth_index], upper[next_index], upper[azimuth_index])
            )

    def cap_rings(z_offset: float, outer_ring: list[int]) -> list[list[int]]:
        center_index = len(vertices)
        vertices.append(
            (center_array[0], center_array[1], center_array[2] + z_offset)
        )
        rings = [[center_index]]
        for radial_index in range(1, n_r):
            radial_fraction = radial_index / n_r
            ring = []
            for x_unit, y_unit in circle:
                ring.append(len(vertices))
                vertices.append(
                    (
                        center_array[0] + radius_value * radial_fraction * x_unit,
                        center_array[1] + radius_value * radial_fraction * y_unit,
                        center_array[2] + z_offset,
                    )
                )
            rings.append(ring)
        rings.append(outer_ring)
        return rings

    bottom_rings = cap_rings(-length_value / 2.0, side_rings[0])
    top_rings = cap_rings(length_value / 2.0, side_rings[-1])

    for rings, upward in ((bottom_rings, False), (top_rings, True)):
        center_index = rings[0][0]
        first_ring = rings[1]
        for azimuth_index in range(n_phi):
            next_index = (azimuth_index + 1) % n_phi
            if upward:
                faces.append(
                    (center_index, first_ring[azimuth_index], first_ring[next_index])
                )
            else:
                faces.append(
                    (center_index, first_ring[next_index], first_ring[azimuth_index])
                )

        for inner, outer in zip(rings[1:-1], rings[2:]):
            for azimuth_index in range(n_phi):
                next_index = (azimuth_index + 1) % n_phi
                if upward:
                    faces.append(
                        (inner[azimuth_index], outer[azimuth_index], outer[next_index])
                    )
                    faces.append(
                        (inner[azimuth_index], outer[next_index], inner[next_index])
                    )
                else:
                    faces.append(
                        (inner[azimuth_index], outer[next_index], outer[azimuth_index])
                    )
                    faces.append(
                        (inner[azimuth_index], inner[next_index], outer[next_index])
                    )

    return TriangleMesh(
        np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    )
