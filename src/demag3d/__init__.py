"""Demagnetizing and distant dipolar field utilities."""

from .fields import MU_0, local_ddf_field, magnetization_induced_B_macro
from .fieldmaps import (
    AxisymmetricFieldMap,
    AxisymmetricGrid,
    axisymmetric_grid_from_profile,
    evaluate_axisymmetric_field_map,
    profile_radius_at_z,
)
from .visualization import (
    AxisymmetricScalarPlotData,
    ScalarQuantity,
    axisymmetric_target_clip_polygon,
    axisymmetric_target_outline,
    plot_axis_centerline,
    plot_axisymmetric_scalar_map,
    prepare_axisymmetric_scalar_map,
    resolve_axisymmetric_quantity,
)

__all__ = [
    "MU_0",
    "AxisymmetricFieldMap",
    "AxisymmetricGrid",
    "AxisymmetricScalarPlotData",
    "ScalarQuantity",
    "axisymmetric_target_clip_polygon",
    "axisymmetric_target_outline",
    "axisymmetric_grid_from_profile",
    "evaluate_axisymmetric_field_map",
    "local_ddf_field",
    "magnetization_induced_B_macro",
    "plot_axis_centerline",
    "plot_axisymmetric_scalar_map",
    "prepare_axisymmetric_scalar_map",
    "profile_radius_at_z",
    "resolve_axisymmetric_quantity",
]
__version__ = "0.1.0"
