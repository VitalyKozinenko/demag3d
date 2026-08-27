"""Demagnetizing and distant dipolar field utilities."""

from .fields import MU_0, local_ddf_field, magnetization_induced_B_macro
from .fieldmaps import (
    AxisymmetricFieldMap,
    AxisymmetricGrid,
    axisymmetric_grid_from_profile,
    evaluate_axisymmetric_field_map,
    profile_radius_at_z,
)
from .reactors import (
    AxisymmetricReactorGeometry,
    axisymmetric_reactor_geometry,
    equal_volume_reactor_geometry,
    fixed_envelope_reactor_geometry,
)
from .studies import (
    AXIAL_MAGNETIZATION_RELATIVE_TOLERANCE,
    AxisymmetricVolumeFieldSample,
    AxisymmetricVolumeQuadrature,
    WeightedEmpiricalCDF,
    WeightedScalarStatistics,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    evaluate_axisymmetric_volume_field,
    target_profile_volume,
    weighted_cdf,
)
from .spatial import (
    AxisymmetricDDFKernel,
    AxisymmetricDDFKernelDiagnostics,
    AxisymmetricSpatialGrid,
    axisymmetric_cell_source_profiles,
    axisymmetric_spatial_grid,
    build_axisymmetric_ddf_kernel,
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
    "AXIAL_MAGNETIZATION_RELATIVE_TOLERANCE",
    "AxisymmetricFieldMap",
    "AxisymmetricGrid",
    "AxisymmetricDDFKernel",
    "AxisymmetricDDFKernelDiagnostics",
    "AxisymmetricReactorGeometry",
    "AxisymmetricScalarPlotData",
    "AxisymmetricSpatialGrid",
    "AxisymmetricVolumeFieldSample",
    "AxisymmetricVolumeQuadrature",
    "ScalarQuantity",
    "WeightedEmpiricalCDF",
    "WeightedScalarStatistics",
    "axisymmetric_target_clip_polygon",
    "axisymmetric_target_outline",
    "axisymmetric_grid_from_profile",
    "axisymmetric_reactor_geometry",
    "axisymmetric_cell_source_profiles",
    "axisymmetric_spatial_grid",
    "build_axisymmetric_ddf_kernel",
    "axisymmetric_volume_quadrature",
    "axisymmetric_volume_statistics",
    "evaluate_axisymmetric_field_map",
    "evaluate_axisymmetric_volume_field",
    "equal_volume_reactor_geometry",
    "fixed_envelope_reactor_geometry",
    "local_ddf_field",
    "magnetization_induced_B_macro",
    "plot_axis_centerline",
    "plot_axisymmetric_scalar_map",
    "prepare_axisymmetric_scalar_map",
    "profile_radius_at_z",
    "resolve_axisymmetric_quantity",
    "target_profile_volume",
    "weighted_cdf",
]
__version__ = "0.1.0"
