"""Algebraic utilities for demagnetization tensors."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def apply_demagnetization_tensor(
    N: ArrayLike, M: ArrayLike
) -> NDArray[np.float64]:
    """Apply the convention ``H_demag = -N M``.

    Arrays of tensors and vectors are supported through NumPy's matrix
    multiplication broadcasting rules.
    """

    tensor = np.asarray(N, dtype=float)
    magnetization = np.asarray(M, dtype=float)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError("N must have final dimensions (3, 3)")
    if magnetization.ndim == 0 or magnetization.shape[-1] != 3:
        raise ValueError("M must have final dimension 3")
    return -np.einsum("...ij,...j->...i", tensor, magnetization)


def ddf_tensor(N: ArrayLike) -> NDArray[np.float64]:
    """Return ``K_DDF = I/3 - N`` for one or more tensors."""

    tensor = np.asarray(N, dtype=float)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError("N must have final dimensions (3, 3)")
    return np.eye(3) / 3.0 - tensor

