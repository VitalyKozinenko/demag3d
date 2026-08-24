"""Analytical references and numerical solver interfaces."""

from .analytic import (
    cylinder_axis_demagnetizing_field,
    cylinder_center_demagnetizing_factor,
    cylinder_center_demagnetizing_field,
    sphere_demagnetizing_field,
)
from .surface import (
    AdaptiveConvergenceError,
    AdaptivePointDiagnostics,
    AdaptiveTriangleQuadratureSolver,
    AnalyticTriangleSolver,
    SurfaceChargeSolver,
    TriangleQuadratureSolver,
    analytic_triangle_field_integral,
)

__all__ = [
    "AdaptiveConvergenceError",
    "AdaptivePointDiagnostics",
    "AdaptiveTriangleQuadratureSolver",
    "AnalyticTriangleSolver",
    "SurfaceChargeSolver",
    "TriangleQuadratureSolver",
    "analytic_triangle_field_integral",
    "cylinder_axis_demagnetizing_field",
    "cylinder_center_demagnetizing_factor",
    "cylinder_center_demagnetizing_field",
    "sphere_demagnetizing_field",
]
