"""Fixed quadrature rules for planar triangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TriangleQuadratureRule:
    """A triangle rule with barycentric points and normalized weights.

    The weights sum to one, so an integral over a physical triangle is its
    area times the weighted sum of the integrand values.
    """

    barycentric_coordinates: NDArray[np.float64]
    weights: NDArray[np.float64]
    degree: int

    def __init__(
        self,
        barycentric_coordinates: ArrayLike,
        weights: ArrayLike,
        degree: int,
    ) -> None:
        barycentric = np.array(barycentric_coordinates, dtype=float, copy=True)
        weight_array = np.array(weights, dtype=float, copy=True)
        if barycentric.ndim != 2 or barycentric.shape[1] != 3:
            raise ValueError("barycentric_coordinates must have shape (n_points, 3)")
        if weight_array.shape != (len(barycentric),):
            raise ValueError("weights must have shape (n_points,)")
        if not (
            np.all(np.isfinite(barycentric))
            and np.all(np.isfinite(weight_array))
        ):
            raise ValueError("quadrature coordinates and weights must be finite")
        if np.any(barycentric < 0.0) or np.any(barycentric > 1.0):
            raise ValueError("barycentric coordinates must lie between zero and one")
        if not np.allclose(np.sum(barycentric, axis=1), 1.0):
            raise ValueError("each barycentric coordinate row must sum to one")
        if np.any(weight_array <= 0.0) or not np.isclose(
            np.sum(weight_array), 1.0
        ):
            raise ValueError(
                "normalized quadrature weights must be positive and sum to one"
            )
        if isinstance(degree, (bool, np.bool_)) or not isinstance(
            degree, (int, np.integer)
        ):
            raise ValueError("degree must be a non-negative integer")
        if degree < 0:
            raise ValueError("degree must be a non-negative integer")

        barycentric.setflags(write=False)
        weight_array.setflags(write=False)
        object.__setattr__(self, "barycentric_coordinates", barycentric)
        object.__setattr__(self, "weights", weight_array)
        object.__setattr__(self, "degree", int(degree))

    def map_to_triangles(self, triangle_vertices: ArrayLike) -> NDArray[np.float64]:
        """Map the rule points to physical triangles.

        ``triangle_vertices`` must have shape ``(..., 3, n_dimensions)``. The
        returned shape is ``(..., n_points, n_dimensions)``.
        """

        vertices = np.asarray(triangle_vertices, dtype=float)
        if vertices.ndim < 2 or vertices.shape[-2] != 3:
            raise ValueError(
                "triangle_vertices must have shape (..., 3, n_dimensions)"
            )
        if not np.all(np.isfinite(vertices)):
            raise ValueError("triangle_vertices must contain only finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            points = np.einsum(
                "qv,...vd->...qd", self.barycentric_coordinates, vertices
            )
        if not np.all(np.isfinite(points)):
            raise FloatingPointError("non-finite physical triangle quadrature point")
        points.setflags(write=False)
        return points


DUNAVANT_DEGREE_5 = TriangleQuadratureRule(
    barycentric_coordinates=[
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ],
    weights=[
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ],
    degree=5,
)
"""The normalized seven-point, degree-five Dunavant triangle rule."""


__all__ = ["DUNAVANT_DEGREE_5", "TriangleQuadratureRule"]
