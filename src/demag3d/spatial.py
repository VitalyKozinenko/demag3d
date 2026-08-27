"""Finite axisymmetric cells for spatial distant-dipolar-field models."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.geometry.axisymmetric import _validated_profile
from demag3d.solvers import AnalyticTriangleSolver
from demag3d.studies import target_profile_volume


AXIAL_UNIT_MAGNETIZATION = np.array([0.0, 0.0, 1.0])


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer >= 1")
    if value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _profile_moments_between(
    profile: NDArray[np.float64], z_lo: float, z_hi: float
) -> tuple[float, float]:
    """Return exact ``(integral pi R^2 dz, integral z pi R^2 dz)``."""

    volume = 0.0
    first_moment = 0.0
    for index in range(len(profile) - 1):
        segment_z0, radius0 = profile[index]
        segment_z1, radius1 = profile[index + 1]
        lower = max(z_lo, float(segment_z0))
        upper = min(z_hi, float(segment_z1))
        if upper <= lower:
            continue
        slope = (radius1 - radius0) / (segment_z1 - segment_z0)
        t0 = lower - segment_z0
        t1 = upper - segment_z0

        def radial_integral(t: float) -> float:
            return (
                radius0**2 * t
                + radius0 * slope * t**2
                + slope**2 * t**3 / 3.0
            )

        def local_first_moment(t: float) -> float:
            return (
                radius0**2 * t**2 / 2.0
                + 2.0 * radius0 * slope * t**3 / 3.0
                + slope**2 * t**4 / 4.0
            )

        radial = radial_integral(t1) - radial_integral(t0)
        local_first = local_first_moment(t1) - local_first_moment(t0)
        volume += np.pi * radial
        first_moment += np.pi * (segment_z0 * radial + local_first)
    return float(volume), float(first_moment)


def _equal_volume_axial_boundaries(
    profile: NDArray[np.float64], n_z: int
) -> NDArray[np.float64]:
    total = target_profile_volume(profile)
    z_min = float(profile[0, 0])
    z_max = float(profile[-1, 0])
    boundaries = np.empty(n_z + 1)
    boundaries[0] = z_min
    boundaries[-1] = z_max
    for index in range(1, n_z):
        target = total * index / n_z
        low, high = z_min, z_max
        for _ in range(80):
            middle = 0.5 * (low + high)
            volume, _ = _profile_moments_between(profile, z_min, middle)
            if volume < target:
                low = middle
            else:
                high = middle
        boundaries[index] = 0.5 * (low + high)
    return boundaries


@dataclass(frozen=True)
class AxisymmetricSpatialGrid:
    """Finite ``(z, q)`` cells ordered axial-major then q-major.

    Here ``q = r**2 / R(z)**2``. Axial slabs have equal physical volume and
    q is split uniformly, so every cell has equal volume up to roundoff.
    Representative z coordinates are exact volume centroids of their axial
    slabs. Representative q coordinates are interval midpoints, with points
    placed at ``r = sqrt(q_rep) * R(z_rep)`` in the phi=0 half-plane.
    """

    target_profile: NDArray[np.float64]
    n_z: int
    n_q: int
    cell_id: NDArray[np.int64]
    axial_index: NDArray[np.int64]
    q_index: NDArray[np.int64]
    z_lo: NDArray[np.float64]
    z_hi: NDArray[np.float64]
    q_lo: NDArray[np.float64]
    q_hi: NDArray[np.float64]
    volume: NDArray[np.float64]
    q_rep: NDArray[np.float64]
    r_rep: NDArray[np.float64]
    z_rep: NDArray[np.float64]
    positions: NDArray[np.float64]

    @property
    def n_cells(self) -> int:
        return len(self.cell_id)

    @property
    def total_volume(self) -> float:
        return float(np.sum(self.volume))

    @property
    def maximum_relative_volume_mismatch(self) -> float:
        mean = float(np.mean(self.volume))
        return float(np.max(np.abs(self.volume - mean)) / mean)


def axisymmetric_spatial_grid(
    profile: ArrayLike, *, n_z: int = 24, n_q: int = 12
) -> AxisymmetricSpatialGrid:
    """Partition a revolved piecewise-linear profile into finite cells.

    A cell spans ``z_lo <= z <= z_hi`` and ``q_lo <= q <= q_hi``. Its
    physical radial boundaries are ``sqrt(q_lo) R(z)`` and
    ``sqrt(q_hi) R(z)``. Coordinates and cell volumes use the input profile's
    length units and their cube, respectively.
    """

    profile_array = np.array(_validated_profile(profile), dtype=float, copy=True)
    axial_count = _positive_integer("n_z", n_z)
    q_count = _positive_integer("n_q", n_q)
    z_boundaries = _equal_volume_axial_boundaries(profile_array, axial_count)
    q_boundaries = np.linspace(0.0, 1.0, q_count + 1)

    slab_volumes = np.empty(axial_count)
    slab_centroids = np.empty(axial_count)
    for index, (lower, upper) in enumerate(
        zip(z_boundaries[:-1], z_boundaries[1:])
    ):
        slab_volumes[index], first_moment = _profile_moments_between(
            profile_array, float(lower), float(upper)
        )
        slab_centroids[index] = first_moment / slab_volumes[index]

    axial_index = np.repeat(np.arange(axial_count, dtype=np.int64), q_count)
    q_index = np.tile(np.arange(q_count, dtype=np.int64), axial_count)
    z_lo = z_boundaries[axial_index]
    z_hi = z_boundaries[axial_index + 1]
    q_lo = q_boundaries[q_index]
    q_hi = q_boundaries[q_index + 1]
    q_rep = 0.5 * (q_lo + q_hi)
    z_rep = slab_centroids[axial_index]
    boundary_radius = np.interp(z_rep, profile_array[:, 0], profile_array[:, 1])
    r_rep = np.sqrt(q_rep) * boundary_radius
    volume = slab_volumes[axial_index] * (q_hi - q_lo)
    positions = np.column_stack((r_rep, np.zeros_like(r_rep), z_rep))
    cell_id = np.arange(axial_count * q_count, dtype=np.int64)

    arrays = (
        profile_array,
        cell_id,
        axial_index,
        q_index,
        z_lo,
        z_hi,
        q_lo,
        q_hi,
        volume,
        q_rep,
        r_rep,
        z_rep,
        positions,
    )
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise FloatingPointError("spatial grid is outside the safe floating-point range")
    if np.any(volume <= 0.0):
        raise FloatingPointError("spatial grid contains a non-positive cell volume")
    for array in arrays:
        array.setflags(write=False)
    return AxisymmetricSpatialGrid(
        profile_array,
        axial_count,
        q_count,
        cell_id,
        axial_index,
        q_index,
        z_lo,
        z_hi,
        q_lo,
        q_hi,
        volume,
        q_rep,
        r_rep,
        z_rep,
        positions,
    )


@dataclass(frozen=True)
class AxisymmetricDDFKernelDiagnostics:
    """Numerical diagnostics for a finite-cell DDF kernel build."""

    runtime_seconds: float
    source_column_count: int
    solid_source_solve_count: int
    total_surface_triangles_evaluated: int
    kernel_nbytes: int
    minimum_entry: float
    maximum_entry: float
    mean_absolute_entry: float
    minimum_diagonal: float
    maximum_diagonal: float
    mean_diagonal: float
    maximum_source_volume_relative_error: float
    representative_points_strictly_inside: bool


@dataclass(frozen=True)
class AxisymmetricDDFKernel:
    """Geometry-only target-row/source-column local DDF coupling matrix.

    ``kernel[i, j]`` is the axial demagnetizing-field response at target
    representative point ``i`` from unit axial magnetization in finite source
    cell ``j``.  The diagonal additionally contains the local Lorentz term
    ``1/3``.  Source-cell volume is therefore already folded into the matrix,
    and the intended operation is ``q = kernel @ m``.
    """

    kernel: NDArray[np.float64]
    grid: AxisymmetricSpatialGrid
    diagnostics: AxisymmetricDDFKernelDiagnostics

    @property
    def uniform_response(self) -> NDArray[np.float64]:
        """Return ``kernel @ ones``, the uniform-magnetization response."""

        return self.kernel @ np.ones(self.grid.n_cells)


def _cell_profile_at_q_boundary(
    grid: AxisymmetricSpatialGrid, axial_index: int, q_boundary: float
) -> NDArray[np.float64] | None:
    """Return a closed-solid meridional profile for one slab/q boundary."""

    if q_boundary == 0.0:
        return None
    first = axial_index * grid.n_q
    z_lo = float(grid.z_lo[first])
    z_hi = float(grid.z_hi[first])
    base = grid.target_profile
    internal = base[(base[:, 0] > z_lo) & (base[:, 0] < z_hi)]
    z = np.concatenate(([z_lo], internal[:, 0], [z_hi]))
    radius = np.interp(z, base[:, 0], base[:, 1]) * np.sqrt(q_boundary)
    profile = np.column_stack((z, radius))
    return np.asarray(profile, dtype=float)


def axisymmetric_cell_source_profiles(
    grid: AxisymmetricSpatialGrid, cell_id: int
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return outer and optional inner solid profiles for one annular cell.

    The returned profiles include both cell endpoints and every target-profile
    knot strictly inside the cell's axial interval.  Their difference is the
    finite source cell; a core cell has no inner profile.
    """

    if not isinstance(grid, AxisymmetricSpatialGrid):
        raise TypeError("grid must be an AxisymmetricSpatialGrid")
    if isinstance(cell_id, (bool, np.bool_)) or not isinstance(
        cell_id, (int, np.integer)
    ):
        raise ValueError("cell_id must be an integer in the grid")
    index = int(cell_id)
    if index < 0 or index >= grid.n_cells:
        raise ValueError("cell_id must be an integer in the grid")
    axial = int(grid.axial_index[index])
    outer = _cell_profile_at_q_boundary(grid, axial, float(grid.q_hi[index]))
    inner = _cell_profile_at_q_boundary(grid, axial, float(grid.q_lo[index]))
    assert outer is not None
    return outer, inner


def _representatives_are_strictly_inside(grid: AxisymmetricSpatialGrid) -> bool:
    radius = np.interp(
        grid.z_rep, grid.target_profile[:, 0], grid.target_profile[:, 1]
    )
    represented_q = np.square(grid.r_rep / radius)
    # q=0 is the cylindrical-coordinate symmetry axis, not a physical source
    # boundary.  It is strictly inside a core cell whose lower q bound is zero.
    inside_lower_q = (represented_q > grid.q_lo) | (
        (represented_q == 0.0) & (grid.q_lo == 0.0)
    )
    return bool(
        np.all(grid.z_rep > grid.z_lo)
        and np.all(grid.z_rep < grid.z_hi)
        and np.all(inside_lower_q)
        and np.all(represented_q < grid.q_hi)
    )


def build_axisymmetric_ddf_kernel(
    grid: AxisymmetricSpatialGrid,
    *,
    n_azimuth: int = 96,
    solver_chunk_size: int = 32,
    progress: Callable[[int, int], None] | None = None,
) -> AxisymmetricDDFKernel:
    """Build the full finite-source-cell axial local-DDF geometry kernel.

    Rows are target representative points and columns are finite source cells.
    For off-diagonal entries the value is ``H_demag,z / M_z`` from the source
    cell.  A diagonal entry is that same finite-cell response plus exactly
    ``1/3``.  No concentration, gyromagnetic ratio, frequency unit, spin
    operator, density matrix, or physical DDF prefactor enters this function.

    Annular cells are evaluated as an outer simply-connected solid minus an
    inner solid.  Within each axial slab, fields of consecutive q-boundary
    solids are cached and differenced, avoiding duplicate mesh construction.
    """

    if not isinstance(grid, AxisymmetricSpatialGrid):
        raise TypeError("grid must be an AxisymmetricSpatialGrid")
    if not _representatives_are_strictly_inside(grid):
        raise ValueError("every representative point must lie strictly inside its cell")
    # Let the established geometry and solver constructors validate controls.
    kernel = np.empty((grid.n_cells, grid.n_cells), dtype=np.float64)
    started = perf_counter()
    source_solves = 0
    triangles_evaluated = 0
    maximum_volume_error = 0.0

    for axial in range(grid.n_z):
        first = axial * grid.n_q
        previous_field = np.zeros(grid.n_cells, dtype=float)
        for q_index in range(grid.n_q):
            source = first + q_index
            outer_profile, inner_profile = axisymmetric_cell_source_profiles(
                grid, source
            )
            # The preceding outer solid is exactly this cell's inner solid.
            # Reusing its field makes radial artificial-boundary cancellation
            # algebraic rather than merely approximate.
            if q_index == 0:
                assert inner_profile is None
            mesh = triangulated_surface_of_revolution(
                outer_profile, n_azimuth=n_azimuth
            )
            solver = AnalyticTriangleSolver(mesh, chunk_size=solver_chunk_size)
            outer_field = solver.demagnetizing_field(
                grid.positions, AXIAL_UNIT_MAGNETIZATION
            )[:, 2]
            kernel[:, source] = outer_field - previous_field
            previous_field = outer_field
            source_solves += 1
            triangles_evaluated += len(mesh.faces) * grid.n_cells

            outer_volume = target_profile_volume(outer_profile)
            inner_volume = (
                0.0 if inner_profile is None else target_profile_volume(inner_profile)
            )
            relative_error = abs(
                (outer_volume - inner_volume) - float(grid.volume[source])
            ) / float(grid.volume[source])
            maximum_volume_error = max(maximum_volume_error, relative_error)
            if progress is not None:
                progress(source_solves, grid.n_cells)

    diagonal = np.diag_indices(grid.n_cells)
    kernel[diagonal] += 1.0 / 3.0
    if not np.all(np.isfinite(kernel)):
        raise FloatingPointError("DDF kernel contains non-finite entries")
    diagonal_values = np.diag(kernel)
    diagnostics = AxisymmetricDDFKernelDiagnostics(
        runtime_seconds=perf_counter() - started,
        source_column_count=grid.n_cells,
        solid_source_solve_count=source_solves,
        total_surface_triangles_evaluated=triangles_evaluated,
        kernel_nbytes=kernel.nbytes,
        minimum_entry=float(np.min(kernel)),
        maximum_entry=float(np.max(kernel)),
        mean_absolute_entry=float(np.mean(np.abs(kernel))),
        minimum_diagonal=float(np.min(diagonal_values)),
        maximum_diagonal=float(np.max(diagonal_values)),
        mean_diagonal=float(np.mean(diagonal_values)),
        maximum_source_volume_relative_error=maximum_volume_error,
        representative_points_strictly_inside=True,
    )
    kernel.setflags(write=False)
    return AxisymmetricDDFKernel(kernel, grid, diagnostics)


__all__ = [
    "AxisymmetricDDFKernel",
    "AxisymmetricDDFKernelDiagnostics",
    "AxisymmetricSpatialGrid",
    "axisymmetric_cell_source_profiles",
    "axisymmetric_spatial_grid",
    "build_axisymmetric_ddf_kernel",
]
