"""Finite axisymmetric cells for spatial distant-dipolar-field models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.geometry.axisymmetric import _validated_profile
from demag3d.studies import target_profile_volume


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


__all__ = ["AxisymmetricSpatialGrid", "axisymmetric_spatial_grid"]
