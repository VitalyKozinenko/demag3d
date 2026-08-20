"""Analytical references and numerical solver interfaces."""

from .analytic import (
    cylinder_axis_demagnetizing_field,
    cylinder_center_demagnetizing_factor,
    cylinder_center_demagnetizing_field,
    sphere_demagnetizing_field,
)
from .surface import SurfaceChargeSolver, TriangleQuadratureSolver

__all__ = [
    "SurfaceChargeSolver",
    "TriangleQuadratureSolver",
    "cylinder_axis_demagnetizing_field",
    "cylinder_center_demagnetizing_factor",
    "cylinder_center_demagnetizing_field",
    "sphere_demagnetizing_field",
]
