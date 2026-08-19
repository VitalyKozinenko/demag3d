"""Analytical reference solutions for uniformly magnetized samples."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def sphere_demagnetizing_field(M: ArrayLike) -> NDArray[np.float64]:
    """Return the uniform interior demagnetizing field of a sphere.

    ``M`` may be a single vector or an array with final dimension three.
    Every supplied point is understood to lie inside the sphere.
    """

    magnetization = np.asarray(M, dtype=float)
    if magnetization.ndim == 0 or magnetization.shape[-1] != 3:
        raise ValueError("M must have final dimension 3")
    return -magnetization / 3.0


def cylinder_axis_demagnetizing_field(
    z: ArrayLike, radius: float, length: float, Mz: float
) -> NDArray[np.float64]:
    """Return ``H_demag,z`` at interior points on a finite cylinder's axis.

    The cylinder is centred at zero and aligned with z. All lengths are in
    metres, ``Mz`` and the result are in A/m, and points must satisfy
    ``-length/2 < z < length/2``.
    """

    if not np.isfinite(radius):
        raise ValueError("radius must be finite")
    if not np.isfinite(length):
        raise ValueError("length must be finite")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if length <= 0:
        raise ValueError("length must be positive")
    positions = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(positions)):
        raise ValueError("z must be finite")
    if np.any(np.abs(positions) >= length / 2.0):
        raise ValueError("z must lie strictly inside the cylinder")

    d_plus = length / 2.0 - positions
    d_minus = length / 2.0 + positions
    end_terms = (
        d_plus / np.sqrt(d_plus**2 + radius**2)
        + d_minus / np.sqrt(d_minus**2 + radius**2)
    )
    return -Mz + 0.5 * Mz * end_terms


def cylinder_center_demagnetizing_factor(radius: float, length: float) -> float:
    """Return the axial demagnetizing factor at a finite cylinder's centre."""

    if not np.isfinite(radius):
        raise ValueError("radius must be finite")
    if not np.isfinite(length):
        raise ValueError("length must be finite")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if length <= 0:
        raise ValueError("length must be positive")
    u = 2.0 * radius / length
    s = np.hypot(1.0, u)
    return u**2 / (s * (s + 1.0))


def cylinder_center_demagnetizing_field(
    radius: float, length: float, Mz: float
) -> float:
    """Return ``H_demag,z = -N_z Mz`` at a finite cylinder's centre."""

    return -cylinder_center_demagnetizing_factor(radius, length) * Mz
