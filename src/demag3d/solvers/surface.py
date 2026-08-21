"""Triangular-surface magnetic-charge solvers."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.geometry import TriangleMesh
from demag3d.quadrature import DUNAVANT_DEGREE_5


_NONFINITE_KERNEL_MESSAGE = (
    "non-finite surface-charge kernel or field; an observation point may be "
    "too close to a triangle centroid or the geometry may be outside the "
    "safe floating-point range"
)

_NONFINITE_QUADRATURE_KERNEL_MESSAGE = (
    "non-finite triangle-quadrature surface-charge kernel or field; an "
    "observation point may be too close to a quadrature node or the geometry "
    "may be outside the safe floating-point range"
)


class AdaptiveConvergenceError(RuntimeError):
    """Raised when adaptive quadrature exhausts ``max_depth`` unconverged."""


@dataclass(frozen=True)
class AdaptivePointDiagnostics:
    """Compact diagnostics for one adaptive field evaluation.

    ``estimated_error`` is the sum of local parent-child differences. It is a
    heuristic error indicator, not a rigorous bound on the true error.
    ``max_depth_reached`` is the deepest triangle level at which the
    seven-point rule was evaluated.
    """

    estimated_error: float
    target_error: float
    refinement_steps: int
    final_leaf_count: int
    max_depth_reached: int


@dataclass(frozen=True)
class _AdaptiveLeaf:
    """One current adaptive region and its four-child field estimate."""

    triangle: NDArray[np.float64]
    depth: int
    surface_charge: float
    contribution: NDArray[np.float64]
    estimated_error: float


def _subdivide_triangle(triangle: ArrayLike) -> NDArray[np.float64]:
    """Split a triangle into four same-winding midpoint children."""

    vertices = np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 3):
        raise ValueError("triangle must have shape (3, 3)")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain only finite values")
    a, b, c = vertices
    with np.errstate(over="ignore", invalid="ignore"):
        ab = (a + b) / 2.0
        bc = (b + c) / 2.0
        ca = (c + a) / 2.0
        children = np.array(
            [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]],
            dtype=float,
        )
    if not np.all(np.isfinite(children)):
        raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
    return children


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


@dataclass(frozen=True)
class TriangleQuadratureSolver:
    """Seven-point fixed-quadrature demagnetizing-field solver.

    Each planar mesh triangle is integrated with the degree-five Dunavant
    rule. The solver returns ``H_demag`` in A/m and does not include ``mu_0``.
    Fixed quadrature can still be inaccurate close to a triangle.
    """

    mesh: TriangleMesh

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, TriangleMesh):
            raise TypeError("mesh must be a TriangleMesh")
        if len(self.mesh.faces) == 0:
            raise ValueError("mesh must contain at least one triangular face")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            quadrature_points = DUNAVANT_DEGREE_5.map_to_triangles(
                self.mesh.vertices[self.mesh.faces]
            )
            areas = self.mesh.face_areas
            normals = self.mesh.face_normals
            weights = np.array(DUNAVANT_DEGREE_5.weights, copy=True)
        if not (
            np.all(np.isfinite(quadrature_points))
            and np.all(np.isfinite(areas))
            and np.all(np.isfinite(normals))
            and np.all(np.isfinite(weights))
        ):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
        quadrature_points.setflags(write=False)
        areas.setflags(write=False)
        normals.setflags(write=False)
        weights.setflags(write=False)
        object.__setattr__(self, "_quadrature_points", quadrature_points)
        object.__setattr__(self, "_areas", areas)
        object.__setattr__(self, "_normals", normals)
        object.__setattr__(self, "_weights", weights)

    def demagnetizing_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Return fixed-quadrature ``H_demag`` at one or more points.

        ``points`` may have shape ``(3,)`` or ``(n_points, 3)``. Magnetization
        is one uniform vector with shape ``(3,)``. An observation point equal
        to any quadrature node is singular and raises ``ValueError``.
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
                (self._normals @ magnetization_array) * self._areas
            )[:, None] * self._weights[None, :]
        if not np.all(np.isfinite(weighted_charges)):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)

        fields = np.empty_like(calculation_points)
        for index, point in enumerate(calculation_points):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                displacement = point - self._quadrature_points
            if np.any(np.all(displacement == 0.0, axis=2)):
                raise ValueError(
                    "an observation point coincides with a triangle quadrature node"
                )
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                distance_squared = np.einsum(
                    "fqi,fqi->fq", displacement, displacement
                )
                inverse_distance_cubed = distance_squared**-1.5
                kernel = displacement * inverse_distance_cubed[:, :, None]
                contributions = weighted_charges[:, :, None] * kernel
                field = np.sum(contributions, axis=(0, 1)) / (4.0 * np.pi)
            if not (
                np.all(np.isfinite(displacement))
                and np.all(np.isfinite(distance_squared))
                and np.all(np.isfinite(inverse_distance_cubed))
                and np.all(np.isfinite(kernel))
                and np.all(np.isfinite(contributions))
                and np.all(np.isfinite(field))
            ):
                raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
            fields[index] = field

        return fields[0] if single_point else fields

    def demag_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Alias for :meth:`demagnetizing_field`."""

        return self.demagnetizing_field(points, magnetization)


@dataclass(frozen=True)
class AdaptiveTriangleQuadratureSolver:
    """Globally adaptive seven-point triangle-quadrature solver.

    For each adaptive region, the sum of its four child estimates is used as
    the field contribution and its difference from the parent estimate is a
    local error indicator. The largest local indicator is refined until their
    global sum is no greater than ``atol + rtol * norm(H_demag)``. This
    estimator-based criterion is heuristic and is not a rigorous error bound.

    Root triangles have subdivision depth zero. Forming the initial error
    indicator evaluates their children at depth one, so ``max_depth`` must be
    at least one. The solver returns ``H_demag`` in A/m without ``mu_0``.
    Points exactly on the physical surface are not supported.
    """

    mesh: TriangleMesh
    rtol: float = 1.0e-6
    atol: float = 1.0e-12
    max_depth: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, TriangleMesh):
            raise TypeError("mesh must be a TriangleMesh")
        if len(self.mesh.faces) == 0:
            raise ValueError("mesh must contain at least one triangular face")

        rtol = self._validated_tolerance("rtol", self.rtol)
        atol = self._validated_tolerance("atol", self.atol)
        if rtol == 0.0 and atol == 0.0:
            raise ValueError("rtol and atol must not both be zero")
        if isinstance(self.max_depth, (bool, np.bool_)) or not isinstance(
            self.max_depth, (int, np.integer)
        ):
            raise ValueError("max_depth must be an integer greater than or equal to 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be an integer greater than or equal to 1")

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            triangles = np.array(
                self.mesh.vertices[self.mesh.faces], dtype=float, copy=True
            )
            normals = np.array(self.mesh.face_normals, dtype=float, copy=True)
        if not (
            np.all(np.isfinite(triangles)) and np.all(np.isfinite(normals))
        ):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
        triangles.setflags(write=False)
        normals.setflags(write=False)
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "max_depth", int(self.max_depth))
        object.__setattr__(self, "_triangles", triangles)
        object.__setattr__(self, "_normals", normals)

    @staticmethod
    def _validated_tolerance(name: str, value: object) -> float:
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

    @staticmethod
    def _validated_inputs(
        points: ArrayLike, magnetization: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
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
        return calculation_points, magnetization_array, single_point

    @staticmethod
    def _quadrature_contributions(
        triangles: NDArray[np.float64], point: NDArray[np.float64], sigma: float
    ) -> NDArray[np.float64]:
        """Evaluate the normalized seven-point rule on several triangles."""

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            area_vectors = np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            )
            areas = 0.5 * np.linalg.norm(area_vectors, axis=1)
            nodes = np.einsum(
                "qv,tvd->tqd",
                DUNAVANT_DEGREE_5.barycentric_coordinates,
                triangles,
            )
            displacement = point - nodes
        if np.any(np.all(displacement == 0.0, axis=2)):
            raise ValueError(
                "an observation point coincides with a triangle quadrature node"
            )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            distance_squared = np.einsum(
                "tqi,tqi->tq", displacement, displacement
            )
            inverse_distance_cubed = distance_squared**-1.5
            kernel = displacement * inverse_distance_cubed[:, :, None]
            weighted_kernel = np.einsum(
                "q,tqd->td", DUNAVANT_DEGREE_5.weights, kernel
            )
            contributions = (
                sigma * areas[:, None] * weighted_kernel / (4.0 * np.pi)
            )
        if not (
            np.all(np.isfinite(area_vectors))
            and np.all(np.isfinite(areas))
            and np.all(np.isfinite(nodes))
            and np.all(np.isfinite(displacement))
            and np.all(np.isfinite(distance_squared))
            and np.all(np.isfinite(inverse_distance_cubed))
            and np.all(np.isfinite(kernel))
            and np.all(np.isfinite(weighted_kernel))
            and np.all(np.isfinite(contributions))
        ):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
        return contributions

    def _make_leaf(
        self,
        triangle: NDArray[np.float64],
        depth: int,
        point: NDArray[np.float64],
        sigma: float,
    ) -> _AdaptiveLeaf:
        parent = self._quadrature_contributions(
            triangle[None, :, :], point, sigma
        )[0]
        children = _subdivide_triangle(triangle)
        child_contributions = self._quadrature_contributions(children, point, sigma)
        contribution = np.sum(child_contributions, axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            estimated_error = float(np.linalg.norm(contribution - parent))
        if not (
            np.all(np.isfinite(contribution)) and np.isfinite(estimated_error)
        ):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
        triangle_copy = np.array(triangle, dtype=float, copy=True)
        contribution.setflags(write=False)
        triangle_copy.setflags(write=False)
        return _AdaptiveLeaf(
            triangle_copy, depth, sigma, contribution, estimated_error
        )

    def _field_at_point(
        self,
        point: NDArray[np.float64],
        surface_charges: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], AdaptivePointDiagnostics]:
        leaves: list[tuple[float, int, _AdaptiveLeaf]] = []
        sequence = itertools.count()
        field = np.zeros(3, dtype=float)
        estimated_error = 0.0
        final_leaf_count = 0
        max_depth_reached = 0

        for triangle, sigma in zip(self._triangles, surface_charges):
            if sigma == 0.0:
                continue
            leaf = self._make_leaf(triangle, 0, point, float(sigma))
            field += leaf.contribution
            estimated_error += leaf.estimated_error
            final_leaf_count += 1
            max_depth_reached = 1
            if self.max_depth > 1:
                heapq.heappush(
                    leaves, (-leaf.estimated_error, next(sequence), leaf)
                )

        if not (
            np.all(np.isfinite(field)) and np.isfinite(estimated_error)
        ):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)

        refinement_steps = 0
        while True:
            with np.errstate(over="ignore", invalid="ignore"):
                target = self.atol + self.rtol * float(np.linalg.norm(field))
            if not np.isfinite(target):
                raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)
            if estimated_error <= target:
                diagnostics = AdaptivePointDiagnostics(
                    estimated_error=float(estimated_error),
                    target_error=float(target),
                    refinement_steps=refinement_steps,
                    final_leaf_count=final_leaf_count,
                    max_depth_reached=max_depth_reached,
                )
                field.setflags(write=False)
                return field, diagnostics
            if not leaves:
                raise AdaptiveConvergenceError(
                    "adaptive triangle quadrature did not converge: "
                    f"estimated error {estimated_error:.17g} exceeds requested "
                    f"target {target:.17g} at max_depth={self.max_depth}; "
                    f"observation point={point.tolist()}"
                )

            _, _, leaf = heapq.heappop(leaves)
            children = _subdivide_triangle(leaf.triangle)
            child_leaves = [
                self._make_leaf(
                    child, leaf.depth + 1, point, leaf.surface_charge
                )
                for child in children
            ]
            new_contribution = np.sum(
                [child.contribution for child in child_leaves], axis=0
            )
            new_error = sum(child.estimated_error for child in child_leaves)
            with np.errstate(over="ignore", invalid="ignore"):
                field += new_contribution - leaf.contribution
                estimated_error += new_error - leaf.estimated_error
            estimated_error = max(0.0, estimated_error)
            if not (
                np.all(np.isfinite(field)) and np.isfinite(estimated_error)
            ):
                raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)

            refinement_steps += 1
            final_leaf_count += 3
            evaluated_depth = leaf.depth + 2
            max_depth_reached = max(max_depth_reached, evaluated_depth)
            if evaluated_depth < self.max_depth:
                for child_leaf in child_leaves:
                    heapq.heappush(
                        leaves,
                        (
                            -child_leaf.estimated_error,
                            next(sequence),
                            child_leaf,
                        ),
                    )

    def demagnetizing_field_with_diagnostics(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> tuple[NDArray[np.float64], tuple[AdaptivePointDiagnostics, ...]]:
        """Return adaptive ``H_demag`` and one diagnostic object per point.

        A single input point returns a field with shape ``(3,)`` and a
        one-element diagnostics tuple. Batched input returns an ``(n, 3)``
        field and an ``n``-element diagnostics tuple.
        """

        calculation_points, magnetization_array, single_point = (
            self._validated_inputs(points, magnetization)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            surface_charges = self._normals @ magnetization_array
        if not np.all(np.isfinite(surface_charges)):
            raise FloatingPointError(_NONFINITE_QUADRATURE_KERNEL_MESSAGE)

        fields = np.empty_like(calculation_points)
        diagnostics = []
        for index, point in enumerate(calculation_points):
            field, point_diagnostics = self._field_at_point(
                point, surface_charges
            )
            fields[index] = field
            diagnostics.append(point_diagnostics)
        return (fields[0] if single_point else fields), tuple(diagnostics)

    def demagnetizing_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Return adaptive ``H_demag`` at one or more observation points."""

        field, _ = self.demagnetizing_field_with_diagnostics(
            points, magnetization
        )
        return field

    def demag_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]:
        """Alias for :meth:`demagnetizing_field`."""

        return self.demagnetizing_field(points, magnetization)
