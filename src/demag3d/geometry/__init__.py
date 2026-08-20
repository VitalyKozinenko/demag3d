"""Geometry descriptions and meshes for numerical solvers."""

from .mesh import TriangleMesh
from .primitives import Cylinder, Sphere, triangulated_cylinder, triangulated_sphere

__all__ = [
    "Cylinder",
    "Sphere",
    "TriangleMesh",
    "triangulated_cylinder",
    "triangulated_sphere",
]
