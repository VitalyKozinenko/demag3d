"""Geometry descriptions and meshes for numerical solvers."""

from .axisymmetric import (
    hemispherical_bottom_profile,
    spherical_cap_bottom_profile,
    triangulated_surface_of_revolution,
)
from .mesh import TriangleMesh
from .primitives import Cylinder, Sphere, triangulated_cylinder, triangulated_sphere

__all__ = [
    "Cylinder",
    "Sphere",
    "TriangleMesh",
    "hemispherical_bottom_profile",
    "spherical_cap_bottom_profile",
    "triangulated_cylinder",
    "triangulated_sphere",
    "triangulated_surface_of_revolution",
]
