"""Prototype triangular-surface magnetic-charge solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.geometry import TriangleMesh


_NONFINITE_KERNEL_MESSAGE = (
    "non-finite surface-charge kernel or field; an observation point may be "
    "too close to a triangle centroid or the geometry may be outside the "
    "safe floating-point range"
)


@dataclass(frozen=True)
class SurfaceChargeSolver:
    """Triangle-centroid approximation to the demagnetizing field.

    Each face is represented by a point magnetic charge at its centroid. The
    approximation returns ``H_demag`` in A/m and does not include ``mu_0``.
    It is unsuitable for accurate surface or near-surface evaluation.
    """

    mesh: TriangleMesh

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, TriangleMesh):
            raise TypeError("mesh must be a TriangleMesh")
        if len(self.mesh.faces) == 0:
            raise ValueError("mesh must contain at least one triangular face")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            centroids = self.mesh.face_centroids
            areas = self.mesh.face_areas
            normals = self.mesh.face_normals
        if not (
            np.all(np.isfinite(centroids))
            and np.all(np.isfinite(areas))
            and np.all(np.isfinite(normals))
        ):
            raise FloatingPointError(_NONFINITE_KERNEL_MESSAGE)
        centroids.setflags(write=False)
        areas.setflags(write=False)
        normals.setflags(write=False)
        object.__setattr__(self, "_centroids", centroids)
        object.__setattr__(self, "_areas", areas)
        object.__setattr__(self, "_normals", normals)

    def demagnetizing_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Return the centroid-approximated ``H_demag`` at one or more points.

        ``points`` may have shape ``(3,)`` or ``(n_points, 3)``. Magnetization
        is one uniform vector with shape ``(3,)``. An observation point equal
        to a face centroid is singular in this prototype and raises
        ``ValueError``.
        """

        point_array = np.asarray(points, dtype=float)
        single_point = point_array.ndim == 1
        if single_point:
            if point_array.shape != (3,):
                raise ValueError("points must have shape (3,) or (n_points, 3)")
            calculation_points = point_array[None, :]
        elif point_array.ndim == 2 and point_array.shape[1] == 3:
            calculation_points = point_array
        else:
            raise ValueError("points must have shape (3,) or (n_points, 3)")
        if not np.all(np.isfinite(calculation_points)):
            raise ValueError("points must contain only finite values")

        magnetization_array = np.asarray(magnetization, dtype=float)
        if magnetization_array.shape != (3,):
            raise ValueError("magnetization must have shape (3,)")
        if not np.all(np.isfinite(magnetization_array)):
            raise ValueError("magnetization must contain only finite values")

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            weighted_charges = (
                self._normals @ magnetization_array
            ) * self._areas
        if not np.all(np.isfinite(weighted_charges)):
            raise FloatingPointError(_NONFINITE_KERNEL_MESSAGE)

        fields = np.empty_like(calculation_points)
        for index, point in enumerate(calculation_points):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                displacement = point - self._centroids
            if np.any(np.all(displacement == 0.0, axis=1)):
                raise ValueError(
                    "an observation point coincides with a face centroid"
                )
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                distance_squared = np.einsum(
                    "ij,ij->i", displacement, displacement
                )
                inverse_distance_cubed = distance_squared**-1.5
                kernel = displacement * inverse_distance_cubed[:, None]
                contributions = weighted_charges[:, None] * kernel
                field = np.sum(contributions, axis=0) / (4.0 * np.pi)
            if not (
                np.all(np.isfinite(displacement))
                and np.all(np.isfinite(distance_squared))
                and np.all(np.isfinite(inverse_distance_cubed))
                and np.all(np.isfinite(kernel))
                and np.all(np.isfinite(contributions))
                and np.all(np.isfinite(field))
            ):
                raise FloatingPointError(_NONFINITE_KERNEL_MESSAGE)
            fields[index] = field

        return fields[0] if single_point else fields

    def demag_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Alias for :meth:`demagnetizing_field`."""

        return self.demagnetizing_field(points, magnetization)
