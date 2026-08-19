"""Conversions between demagnetizing, macroscopic, and local DDF fields."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Conventional SI value in N A^-2 (equivalently T m A^-1). Defining it here
# avoids adding SciPy solely for a physical constant.
MU_0 = 4.0e-7 * np.pi


def _vector_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have final dimension 3")
    return array


def magnetization_induced_B_macro(
    H_demag: ArrayLike, M: ArrayLike
) -> NDArray[np.float64]:
    """Return ``mu_0 * (H_demag + M)`` in tesla.

    Inputs are SI vectors in A/m. NumPy broadcasting is supported, and each
    input must have final dimension three.
    """

    h = _vector_array(H_demag, "H_demag")
    magnetization = _vector_array(M, "M")
    return MU_0 * (h + magnetization)


def local_ddf_field(H_demag: ArrayLike, M: ArrayLike) -> NDArray[np.float64]:
    """Return the magnetization-induced isotropic-liquid local DDF in tesla.

    The externally applied field is not included. NumPy broadcasting is
    supported, and each input must have final dimension three.
    """

    h = _vector_array(H_demag, "H_demag")
    magnetization = _vector_array(M, "M")
    return MU_0 * (h + magnetization / 3.0)

