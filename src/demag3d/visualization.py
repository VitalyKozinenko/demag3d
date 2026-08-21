"""Visualization helpers for axisymmetric field maps.

Matplotlib is imported only by the two plotting functions so that the core
``demag3d`` package remains importable without the optional plotting extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from demag3d.fieldmaps import AxisymmetricFieldMap, AxisymmetricGrid

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar
    from matplotlib.collections import QuadMesh
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D


@dataclass(frozen=True)
class ScalarQuantity:
    """Resolved scalar field and display metadata."""

    values: NDArray[np.float64]
    label: str
    units: str | None

    @property
    def display_label(self) -> str:
        """Return the quantity label with physical units when applicable."""

        if self.units is None:
            return self.label
        return f"{self.label} [{self.units}]"


@dataclass(frozen=True)
class AxisymmetricScalarPlotData:
    """Numerical scalar-map data ready for plotting.

    ``values[i_z, i_x]`` corresponds to ``(horizontal[i_x], z[i_z])``.
    Invalid field-map cells remain NaN. For a half-plane map, ``horizontal``
    is non-negative ``r``. For a full cross-section it is signed ``x``.
    """

    horizontal: NDArray[np.float64]
    z: NDArray[np.float64]
    values: NDArray[np.float64]
    quantity: ScalarQuantity
    full_cross_section: bool


_QUANTITY_METADATA: dict[str, tuple[str, str | None, Literal[-1, 1]]] = {
    "H_r": ("H_r", "A/m", -1),
    "H_phi": ("H_phi", "A/m", -1),
    "H_z": ("H_z", "A/m", 1),
    "B_DDF_r": ("B_DDF,r", "T", -1),
    "B_DDF_phi": ("B_DDF,phi", "T", -1),
    "B_DDF_z": ("B_DDF,z", "T", 1),
    "N_parallel": ("N_parallel", None, 1),
    "x_parallel": ("x_parallel", None, 1),
}

_FULL_CROSS_SECTION_LABELS = {
    "H_r": "H_x",
    "H_phi": "H_y",
    "B_DDF_r": "B_DDF,x",
    "B_DDF_phi": "B_DDF,y",
}

_AXIAL_MAGNETIZATION_RTOL = 1.0e-12
_MATPLOTLIB_IMPORT_ERROR = (
    "Matplotlib is required for demag3d visualization; install demag3d[plot]."
)


def _import_matplotlib() -> tuple[object, object]:
    """Return pyplot and Path, with guidance for a missing plotting extra."""

    try:
        import matplotlib.pyplot as plt
        from matplotlib.path import Path
    except ImportError as error:
        raise ImportError(_MATPLOTLIB_IMPORT_ERROR) from error
    return plt, Path


def _is_numerically_axial(
    magnetization: NDArray[np.float64],
) -> bool:
    """Return whether transverse M is at most 1e-12 of total M.

    Scaling before taking norms avoids overflow and underflow for finite
    magnetization values. Zero magnetization is axial for visualization
    symmetry; normalized quantities reject it through their field-map
    properties.
    """

    scale = float(np.max(np.abs(magnetization)))
    if scale == 0.0:
        return True
    scaled = magnetization / scale
    transverse_norm = float(np.hypot(scaled[0], scaled[1]))
    total_norm = float(np.linalg.norm(scaled))
    return transverse_norm <= _AXIAL_MAGNETIZATION_RTOL * total_norm


def resolve_axisymmetric_quantity(
    field_map: AxisymmetricFieldMap, quantity: str
) -> ScalarQuantity:
    """Resolve a supported scalar quantity and its display metadata.

    Field values remain in the package's native SI units. In particular,
    ``B_DDF`` quantities are returned in tesla without rescaling.
    """

    if not isinstance(field_map, AxisymmetricFieldMap):
        raise TypeError("field_map must be an AxisymmetricFieldMap")
    if quantity not in _QUANTITY_METADATA:
        valid = ", ".join(_QUANTITY_METADATA)
        raise ValueError(
            f"unknown scalar quantity {quantity!r}; valid choices are: {valid}"
        )
    label, units, _ = _QUANTITY_METADATA[quantity]
    values = np.asarray(getattr(field_map, quantity))
    return ScalarQuantity(values=values, label=label, units=units)


def axisymmetric_target_outline(
    grid: AxisymmetricGrid, *, full_cross_section: bool = False
) -> tuple[NDArray[np.float64], ...]:
    """Return target-outline segments as ``[horizontal, z]`` coordinates.

    The half-plane outline contains the positive-r profile plus only the flat
    endpoint caps that physically exist. It never includes the z axis as a
    wall. The full outline additionally contains the mirrored profile and
    caps spanning the complete diameter. Coordinates describe the retained
    target profile, not the finite triangulated solver mesh.
    """

    if not isinstance(grid, AxisymmetricGrid):
        raise TypeError("grid must be an AxisymmetricGrid")
    profile = grid.target_profile
    right_profile = np.column_stack((profile[:, 1], profile[:, 0]))
    segments = [right_profile]

    if full_cross_section:
        segments.append(np.column_stack((-profile[:, 1], profile[:, 0])))
        if profile[0, 1] > 0.0:
            segments.append(
                np.array(
                    [
                        [-profile[0, 1], profile[0, 0]],
                        [profile[0, 1], profile[0, 0]],
                    ]
                )
            )
        if profile[-1, 1] > 0.0:
            segments.append(
                np.array(
                    [
                        [-profile[-1, 1], profile[-1, 0]],
                        [profile[-1, 1], profile[-1, 0]],
                    ]
                )
            )
    else:
        if profile[0, 1] > 0.0:
            segments.append(
                np.array(
                    [
                        [0.0, profile[0, 0]],
                        [profile[0, 1], profile[0, 0]],
                    ]
                )
            )
        if profile[-1, 1] > 0.0:
            segments.append(
                np.array(
                    [
                        [0.0, profile[-1, 0]],
                        [profile[-1, 1], profile[-1, 0]],
                    ]
                )
            )

    for segment in segments:
        segment.setflags(write=False)
    return tuple(segments)


def axisymmetric_target_clip_polygon(
    grid: AxisymmetricGrid, *, full_cross_section: bool = False
) -> NDArray[np.float64]:
    """Return a closed ``[horizontal, z]`` target-domain polygon.

    The half-plane polygon follows the positive-r profile and closes along
    the z axis, which is only a mathematical boundary of the displayed
    half-domain. The full polygon follows the positive profile upward and
    the mirrored negative profile downward. This polygon represents the
    target liquid cross-section and is independent of field-map masking.
    """

    if not isinstance(grid, AxisymmetricGrid):
        raise TypeError("grid must be an AxisymmetricGrid")
    profile = grid.target_profile
    positive_profile = np.column_stack((profile[:, 1], profile[:, 0]))

    if full_cross_section:
        negative_profile = np.column_stack(
            (-profile[::-1, 1], profile[::-1, 0])
        )
        if np.array_equal(positive_profile[-1], negative_profile[0]):
            negative_profile = negative_profile[1:]
        polygon = np.concatenate((positive_profile, negative_profile), axis=0)
    else:
        vertices = [*positive_profile]
        top_axis = np.array([0.0, profile[-1, 0]])
        bottom_axis = np.array([0.0, profile[0, 0]])
        if not np.array_equal(vertices[-1], top_axis):
            vertices.append(top_axis)
        if not np.array_equal(vertices[-1], bottom_axis):
            vertices.append(bottom_axis)
        polygon = np.asarray(vertices)

    if not np.array_equal(polygon[-1], polygon[0]):
        polygon = np.concatenate((polygon, polygon[:1]), axis=0)
    polygon.setflags(write=False)
    return polygon


def prepare_axisymmetric_scalar_map(
    field_map: AxisymmetricFieldMap,
    quantity: str = "x_parallel",
    *,
    full_cross_section: bool = False,
) -> AxisymmetricScalarPlotData:
    """Prepare half-plane or mirrored full-cross-section scalar data.

    Full-cross-section preparation is restricted to axial magnetization. On
    the signed-x meridional plane, axial and projection quantities have even
    parity. Radial and azimuthal vector components represent their Cartesian
    x and y components and have odd parity under the pi rotation mapping the
    positive-r slice to negative x.
    """

    resolved = resolve_axisymmetric_quantity(field_map, quantity)
    grid = field_map.grid
    if full_cross_section:
        if not _is_numerically_axial(field_map.magnetization):
            raise ValueError(
                "full-cross-section mirroring requires axial magnetization "
                "(transverse magnitude / total magnitude <= 1e-12); a "
                "phi=0 slice cannot be mirrored or revolved while keeping "
                "arbitrary magnetization fixed"
            )
        parity = _QUANTITY_METADATA[quantity][2]
        horizontal = np.concatenate((-grid.r[:0:-1], grid.r))
        values = np.concatenate(
            (parity * resolved.values[:, :0:-1], resolved.values), axis=1
        )
        display_label = _FULL_CROSS_SECTION_LABELS.get(
            quantity, resolved.label
        )
    else:
        horizontal = np.array(grid.r, copy=True)
        values = np.array(resolved.values, copy=True)
        display_label = resolved.label

    axial_coordinates = np.array(grid.z, copy=True)
    horizontal.setflags(write=False)
    axial_coordinates.setflags(write=False)
    values.setflags(write=False)
    prepared_quantity = ScalarQuantity(values, display_label, resolved.units)
    return AxisymmetricScalarPlotData(
        horizontal,
        axial_coordinates,
        values,
        prepared_quantity,
        full_cross_section,
    )


def _symmetric_color_limits(
    values: NDArray[np.float64],
) -> tuple[float, float] | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    limit = float(np.max(np.abs(finite)))
    if limit == 0.0:
        # Display-only normalization: keep an exactly zero map centered in a
        # deterministic, nondegenerate interval without changing its data.
        limit = 1.0
    return (-limit, limit)


def plot_axisymmetric_scalar_map(
    field_map: AxisymmetricFieldMap,
    quantity: str = "x_parallel",
    *,
    ax: Axes | None = None,
    full_cross_section: bool = False,
    add_colorbar: bool = True,
    symmetric_limits: bool = False,
    title: str | None = None,
) -> tuple[Figure, Axes, QuadMesh, Colorbar | None]:
    """Plot one scalar field map without calling :func:`matplotlib.pyplot.show`.

    Returns ``(figure, axes, scalar_artist, colorbar)``. ``colorbar`` is
    ``None`` when ``add_colorbar=False``. NaN cells are masked and remain
    visually absent.
    """

    plt, path_type = _import_matplotlib()

    prepared = prepare_axisymmetric_scalar_map(
        field_map, quantity, full_cross_section=full_cross_section
    )
    if ax is None:
        figure, axes = plt.subplots()
    else:
        axes = ax
        figure = axes.figure

    limits: dict[str, float] = {}
    if symmetric_limits:
        symmetric = _symmetric_color_limits(prepared.values)
        if symmetric is not None:
            limits = {"vmin": symmetric[0], "vmax": symmetric[1]}
    masked_values = np.ma.masked_invalid(prepared.values)
    artist = axes.pcolormesh(
        prepared.horizontal,
        prepared.z,
        masked_values,
        shading="auto",
        **limits,
    )
    clip_polygon = axisymmetric_target_clip_polygon(
        field_map.grid, full_cross_section=full_cross_section
    )
    artist.set_clip_path(
        path_type(clip_polygon, closed=True), axes.transData
    )
    for segment in axisymmetric_target_outline(
        field_map.grid, full_cross_section=full_cross_section
    ):
        axes.plot(segment[:, 0], segment[:, 1], color="black")
    axes.set_xlabel("x [m]" if full_cross_section else "r [m]")
    axes.set_ylabel("z [m]")
    axes.set_aspect("equal")
    if title is not None:
        axes.set_title(title)

    colorbar = None
    if add_colorbar:
        colorbar = figure.colorbar(artist, ax=axes)
        colorbar.set_label(prepared.quantity.display_label)
    return figure, axes, artist, colorbar


def plot_axis_centerline(
    field_map: AxisymmetricFieldMap,
    quantity: str = "x_parallel",
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes, Line2D]:
    """Plot valid values from the exact ``r=0`` grid column against z."""

    plt, _ = _import_matplotlib()

    resolved = resolve_axisymmetric_quantity(field_map, quantity)
    axis_columns = np.flatnonzero(field_map.grid.r == 0.0)
    if axis_columns.size == 0:
        raise ValueError("the field-map grid does not contain an exact r=0 column")
    axis_column = int(axis_columns[0])
    valid = field_map.grid.valid_mask[:, axis_column] & np.isfinite(
        resolved.values[:, axis_column]
    )
    if not np.any(valid):
        raise ValueError(
            f"no valid r=0 centerline samples are available for {quantity!r}"
        )

    if ax is None:
        figure, axes = plt.subplots()
    else:
        axes = ax
        figure = axes.figure
    (artist,) = axes.plot(
        field_map.grid.z[valid], resolved.values[valid, axis_column]
    )
    axes.set_xlabel("z [m]")
    axes.set_ylabel(resolved.display_label)
    if title is not None:
        axes.set_title(title)
    return figure, axes, artist


__all__ = [
    "AxisymmetricScalarPlotData",
    "ScalarQuantity",
    "axisymmetric_target_clip_polygon",
    "axisymmetric_target_outline",
    "plot_axis_centerline",
    "plot_axisymmetric_scalar_map",
    "prepare_axisymmetric_scalar_map",
    "resolve_axisymmetric_quantity",
]
