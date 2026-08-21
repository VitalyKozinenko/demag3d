"""Axisymmetric meridional grids and demagnetizing-field maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.fields import local_ddf_field
from demag3d.geometry.axisymmetric import _validated_profile


class _DemagnetizingFieldSolver(Protocol):
    """Structural interface required by field-map evaluation."""

    def demagnetizing_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]: ...


def _validated_count(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer >= 2")
    if value < 2:
        raise ValueError(f"{name} must be an integer >= 2")
    return int(value)


def _validated_nonnegative_scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite non-negative scalar")
    try:
        value_array = np.asarray(value)
        if value_array.shape != ():
            raise ValueError
        converted = float(value_array)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{name} must be a finite non-negative scalar"
        ) from error
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return converted


def _validated_magnetization(value: ArrayLike) -> NDArray[np.float64]:
    try:
        magnetization = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError("magnetization must be a real array with shape (3,)") from error
    if magnetization.shape != (3,):
        raise ValueError("magnetization must have shape (3,)")
    if not np.all(np.isfinite(magnetization)):
        raise ValueError("magnetization must contain only finite values")
    return magnetization


def profile_radius_at_z(
    profile: ArrayLike, z: ArrayLike
) -> float | NDArray[np.float64]:
    """Linearly interpolate an axisymmetric ``[z, radius]`` profile.

    The physical profile is piecewise linear. Values at its two endpoints are
    supported, but extrapolation outside its z range is rejected.
    """

    profile_array = _validated_profile(profile)
    try:
        z_array = np.asarray(z, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("z must contain only finite real values") from error
    if not np.all(np.isfinite(z_array)):
        raise ValueError("z must contain only finite real values")
    z_min = profile_array[0, 0]
    z_max = profile_array[-1, 0]
    if np.any((z_array < z_min) | (z_array > z_max)):
        raise ValueError("z must lie within the profile z range")

    radii = np.interp(z_array, profile_array[:, 0], profile_array[:, 1])
    return float(radii) if z_array.ndim == 0 else radii


def _point_to_profile_clearance(
    points: NDArray[np.float64], profile: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return minimum distance from ``(z, r)`` points to the target boundary."""

    segments = [
        (profile[index], profile[index + 1])
        for index in range(len(profile) - 1)
    ]
    if profile[0, 1] > 0.0:
        segments.append(
            (np.array([profile[0, 0], 0.0]), profile[0])
        )
    if profile[-1, 1] > 0.0:
        segments.append(
            (np.array([profile[-1, 0], 0.0]), profile[-1])
        )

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


@dataclass(frozen=True)
class AxisymmetricGrid:
    """Immutable meridional grid and sampling-validity information.

    ``target_profile`` is an owned, read-only copy of the generating
    ``[z, radius]`` profile. Coordinate arrays have shapes ``r: (n_r,)`` and
    ``z: (n_z,)``. Grid data use shape ``(n_z, n_r)``, so cell
    ``[i_z, i_r]`` represents the Cartesian observation point
    ``[r[i_r], 0, z[i_z]]``. The sampling plane is phi=0, where Cartesian x
    is radial and Cartesian y is azimuthal.
    """

    target_profile: NDArray[np.float64]
    r: NDArray[np.float64]
    z: NDArray[np.float64]
    inside_mask: NDArray[np.bool_]
    valid_mask: NDArray[np.bool_]
    target_boundary_clearance: NDArray[np.float64]
    target_boundary_margin: float

    def __init__(
        self,
        target_profile: ArrayLike,
        r: ArrayLike,
        z: ArrayLike,
        inside_mask: ArrayLike,
        valid_mask: ArrayLike,
        target_boundary_clearance: ArrayLike,
        target_boundary_margin: float = 0.0,
    ) -> None:
        profile = np.array(_validated_profile(target_profile), copy=True)
        try:
            r_array = np.array(r, dtype=float, copy=True)
            z_array = np.array(z, dtype=float, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError("r and z must be finite one-dimensional arrays") from error
        for name, coordinate in (("r", r_array), ("z", z_array)):
            if coordinate.ndim != 1 or len(coordinate) == 0:
                raise ValueError(f"{name} must be a non-empty one-dimensional array")
            if not np.all(np.isfinite(coordinate)):
                raise ValueError(f"{name} must contain only finite values")
            if np.any(np.diff(coordinate) <= 0.0):
                raise ValueError(f"{name} must be strictly increasing")
        if np.any(r_array < 0.0):
            raise ValueError("r must be non-negative")

        expected_shape = (len(z_array), len(r_array))
        supplied_inside = np.asarray(inside_mask)
        supplied_valid = np.asarray(valid_mask)
        if supplied_inside.dtype != np.bool_ or supplied_inside.shape != expected_shape:
            raise ValueError("inside_mask must be a boolean array with shape (n_z, n_r)")
        if supplied_valid.dtype != np.bool_ or supplied_valid.shape != expected_shape:
            raise ValueError("valid_mask must be a boolean array with shape (n_z, n_r)")
        inside = np.array(supplied_inside, dtype=bool, copy=True)
        valid = np.array(supplied_valid, dtype=bool, copy=True)
        try:
            clearance = np.array(
                target_boundary_clearance, dtype=float, copy=True
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "target_boundary_clearance must have shape (n_z, n_r)"
            ) from error
        if clearance.shape != expected_shape:
            raise ValueError(
                "target_boundary_clearance must have shape (n_z, n_r)"
            )
        if np.any(~np.isfinite(clearance[inside])) or np.any(clearance[inside] < 0.0):
            raise ValueError(
                "target_boundary_clearance must be finite and non-negative inside"
            )
        if np.any(~np.isnan(clearance[~inside])):
            raise ValueError(
                "target_boundary_clearance must be NaN outside inside_mask"
            )

        r_grid, z_grid = np.meshgrid(r_array, z_array)
        boundary_radius = np.interp(z_array, profile[:, 0], profile[:, 1])
        expected_inside = (
            (z_grid > profile[0, 0])
            & (z_grid < profile[-1, 0])
            & (r_grid < boundary_radius[:, None])
        )
        if not np.array_equal(inside, expected_inside):
            raise ValueError(
                "inside_mask must describe the strict interior of "
                "target_profile"
            )
        expected_clearance = np.full(expected_shape, np.nan)
        if np.any(expected_inside):
            points = np.column_stack(
                (z_grid[expected_inside], r_grid[expected_inside])
            )
            expected_clearance[expected_inside] = (
                _point_to_profile_clearance(points, profile)
            )
        if not np.allclose(
            clearance,
            expected_clearance,
            rtol=1.0e-13,
            atol=0.0,
            equal_nan=True,
        ):
            raise ValueError(
                "target_boundary_clearance must correspond to "
                "target_profile"
            )

        margin = _validated_nonnegative_scalar(
            "target_boundary_margin", target_boundary_margin
        )
        expected_valid = inside & (clearance >= margin)
        if not np.array_equal(valid, expected_valid):
            raise ValueError(
                "valid_mask must equal inside_mask filtered by "
                "target_boundary_margin"
            )

        for array in (profile, r_array, z_array, inside, valid, clearance):
            array.setflags(write=False)
        object.__setattr__(self, "target_profile", profile)
        object.__setattr__(self, "r", r_array)
        object.__setattr__(self, "z", z_array)
        object.__setattr__(self, "inside_mask", inside)
        object.__setattr__(self, "valid_mask", valid)
        object.__setattr__(self, "target_boundary_clearance", clearance)
        object.__setattr__(self, "target_boundary_margin", margin)

    @property
    def shape(self) -> tuple[int, int]:
        """Return the grid-data shape ``(n_z, n_r)``."""

        return (len(self.z), len(self.r))


def axisymmetric_grid_from_profile(
    profile: ArrayLike,
    n_r: int = 51,
    n_z: int = 101,
    target_boundary_margin: float = 0.0,
) -> AxisymmetricGrid:
    """Construct a regular r-z sampling grid for a target profile.

    Strict interior points exclude the two endpoint planes and the
    piecewise-linear side profile. ``target_boundary_margin`` only filters
    sampling; it does not move or otherwise change the target geometry.

    Field points lie on phi=0. The surface-of-revolution mesh also has a ring
    ray on phi=0, so its triangulated side boundary follows the meridional
    target profile in this plane. A finite-azimuth mesh has exact discrete
    sector symmetry, not exact continuous rotational symmetry.
    """

    profile_array = np.array(_validated_profile(profile), copy=True)
    radial_count = _validated_count("n_r", n_r)
    axial_count = _validated_count("n_z", n_z)
    margin = _validated_nonnegative_scalar(
        "target_boundary_margin", target_boundary_margin
    )

    r = np.linspace(0.0, np.max(profile_array[:, 1]), radial_count)
    z = np.linspace(profile_array[0, 0], profile_array[-1, 0], axial_count)
    boundary_radius = np.asarray(profile_radius_at_z(profile_array, z))
    r_grid, z_grid = np.meshgrid(r, z)
    inside = (
        (z_grid > profile_array[0, 0])
        & (z_grid < profile_array[-1, 0])
        & (r_grid < boundary_radius[:, None])
    )

    clearance = np.full(inside.shape, np.nan)
    if np.any(inside):
        points = np.column_stack((z_grid[inside], r_grid[inside]))
        clearance[inside] = _point_to_profile_clearance(points, profile_array)
    valid = inside & (clearance >= margin)
    return AxisymmetricGrid(
        profile_array, r, z, inside, valid, clearance, margin
    )


@dataclass(frozen=True)
class AxisymmetricFieldMap:
    """Immutable demagnetizing-field map on an :class:`AxisymmetricGrid`."""

    grid: AxisymmetricGrid
    magnetization: NDArray[np.float64]
    H_demag: NDArray[np.float64]

    def __init__(
        self,
        grid: AxisymmetricGrid,
        magnetization: ArrayLike,
        H_demag: ArrayLike,
    ) -> None:
        if not isinstance(grid, AxisymmetricGrid):
            raise TypeError("grid must be an AxisymmetricGrid")
        magnetization_array = _validated_magnetization(magnetization)
        try:
            field = np.array(H_demag, dtype=float, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "H_demag must be a real array with shape (n_z, n_r, 3)"
            ) from error
        expected_shape = grid.shape + (3,)
        if field.shape != expected_shape:
            raise ValueError("H_demag must have shape (n_z, n_r, 3)")
        if not np.all(np.isfinite(field[grid.valid_mask])):
            raise ValueError("H_demag must be finite at valid grid cells")
        field[~grid.valid_mask] = np.nan

        magnetization_array.setflags(write=False)
        field.setflags(write=False)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "magnetization", magnetization_array)
        object.__setattr__(self, "H_demag", field)

    @property
    def B_DDF(self) -> NDArray[np.float64]:
        """Return ``mu_0 * (H_demag + M/3)`` in tesla."""

        field = local_ddf_field(self.H_demag, self.magnetization)
        field.setflags(write=False)
        return field

    @property
    def H_r(self) -> NDArray[np.float64]:
        """Return radial ``H_demag``; Cartesian x is radial at phi=0."""

        return self.H_demag[..., 0]

    @property
    def H_phi(self) -> NDArray[np.float64]:
        """Return azimuthal ``H_demag``; Cartesian y is azimuthal at phi=0."""

        return self.H_demag[..., 1]

    @property
    def H_z(self) -> NDArray[np.float64]:
        """Return axial ``H_demag``."""

        return self.H_demag[..., 2]

    @property
    def B_DDF_r(self) -> NDArray[np.float64]:
        """Return the radial local-DDF component."""

        return self.B_DDF[..., 0]

    @property
    def B_DDF_phi(self) -> NDArray[np.float64]:
        """Return the azimuthal local-DDF component."""

        return self.B_DDF[..., 1]

    @property
    def B_DDF_z(self) -> NDArray[np.float64]:
        """Return the axial local-DDF component."""

        return self.B_DDF[..., 2]

    def _parallel_projection(self) -> NDArray[np.float64]:
        magnetization_scale = float(np.max(np.abs(self.magnetization)))
        if magnetization_scale == 0.0:
            raise ValueError(
                "N_parallel and x_parallel are undefined for zero magnetization"
            )
        scaled_magnetization = self.magnetization / magnetization_scale
        scaled_denominator = float(
            scaled_magnetization @ scaled_magnetization
        )
        result = np.full(self.grid.shape, np.nan)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            result[self.grid.valid_mask] = (
                np.einsum(
                    "ij,j->i",
                    self.H_demag[self.grid.valid_mask],
                    scaled_magnetization,
                )
                / scaled_denominator
                / magnetization_scale
            )
        if not np.all(np.isfinite(result[self.grid.valid_mask])):
            raise FloatingPointError(
                "parallel projection is outside the safe floating-point range"
            )
        return result

    @property
    def N_parallel(self) -> NDArray[np.float64]:
        """Return ``-dot(H_demag, M) / dot(M, M)`` on valid cells."""

        result = -self._parallel_projection()
        result.setflags(write=False)
        return result

    @property
    def x_parallel(self) -> NDArray[np.float64]:
        """Return ``1/3 - N_parallel`` on valid cells."""

        result = 1.0 / 3.0 + self._parallel_projection()
        result.setflags(write=False)
        return result


def evaluate_axisymmetric_field_map(
    solver: _DemagnetizingFieldSolver,
    grid: AxisymmetricGrid,
    magnetization: ArrayLike,
) -> AxisymmetricFieldMap:
    """Evaluate and scatter ``H_demag`` at valid meridional grid cells.

    Valid cells are passed to the solver in row-major ``(i_z, i_r)`` order as
    Cartesian points ``[r, 0, z]``. If there are no valid cells, the solver is
    not called and a correctly shaped all-NaN field map is returned. Solver
    failures propagate; partial maps are not produced. The caller is
    responsible for ensuring that ``grid.target_profile`` and the solver's
    finite mesh represent the same intended geometry; this function does not
    attempt a heuristic identity check.
    """

    if not isinstance(grid, AxisymmetricGrid):
        raise TypeError("grid must be an AxisymmetricGrid")
    field_method = getattr(solver, "demagnetizing_field", None)
    if not callable(field_method):
        raise TypeError("solver must provide a callable demagnetizing_field method")
    magnetization_array = _validated_magnetization(magnetization)
    field = np.full(grid.shape + (3,), np.nan)
    axial_indices, radial_indices = np.nonzero(grid.valid_mask)
    if len(axial_indices) != 0:
        points = np.column_stack(
            (
                grid.r[radial_indices],
                np.zeros(len(axial_indices)),
                grid.z[axial_indices],
            )
        )
        calculated = np.asarray(
            field_method(points, magnetization_array), dtype=float
        )
        expected_shape = (len(points), 3)
        if calculated.shape != expected_shape:
            raise ValueError(
                "solver demagnetizing_field must return shape (n_points, 3)"
            )
        if not np.all(np.isfinite(calculated)):
            raise FloatingPointError(
                "solver returned non-finite H_demag at valid grid cells"
            )
        field[axial_indices, radial_indices] = calculated
    return AxisymmetricFieldMap(grid, magnetization_array, field)
