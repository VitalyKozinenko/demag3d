"""Demagnetizing and distant dipolar field utilities."""

from .fields import MU_0, local_ddf_field, magnetization_induced_B_macro
from .fieldmaps import (
    AxisymmetricFieldMap,
    AxisymmetricGrid,
    axisymmetric_grid_from_profile,
    evaluate_axisymmetric_field_map,
    profile_radius_at_z,
)

__all__ = [
    "MU_0",
    "AxisymmetricFieldMap",
    "AxisymmetricGrid",
    "axisymmetric_grid_from_profile",
    "evaluate_axisymmetric_field_map",
    "local_ddf_field",
    "magnetization_induced_B_macro",
    "profile_radius_at_z",
]
__version__ = "0.1.0"
