"""Axisymmetric volume quadrature and volume-weighted field statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from demag3d.fields import local_ddf_field
from demag3d.geometry.axisymmetric import (
    _point_to_profile_clearance,
    _validated_profile,
)


AXIAL_MAGNETIZATION_RELATIVE_TOLERANCE = 1.0e-12
"""Maximum transverse/total ratio accepted by axisymmetric studies."""


class _DemagnetizingFieldSolver(Protocol):
    """Structural interface required by volume-field evaluation."""

    def demagnetizing_field(
        self, points: ArrayLike, magnetization: ArrayLike
    ) -> NDArray[np.float64]: ...


def _validated_positive_order(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer >= 1")
    if value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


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


def _require_numerically_axial(
    magnetization: NDArray[np.float64],
) -> None:
    """Enforce the target-axisymmetric study assumption, not solver physics."""

    scale = float(np.max(np.abs(magnetization)))
    if scale == 0.0:
        return
    scaled = magnetization / scale
    transverse_norm = float(np.hypot(scaled[0], scaled[1]))
    total_norm = float(np.linalg.norm(scaled))
    if (
        transverse_norm / total_norm
        > AXIAL_MAGNETIZATION_RELATIVE_TOLERANCE
    ):
        raise ValueError(
            "magnetization must be numerically axial for axisymmetric "
            "full-volume statistics"
        )


def target_profile_volume(profile: ArrayLike) -> float:
    """Return the exact volume of a revolved piecewise-linear target profile.

    This is the smooth surface-of-revolution volume implied by the meridional
    profile, not the volume of an inscribed finite-azimuth ``TriangleMesh``.
    Each profile interval is an exact frustum or conical segment.
    """

    profile_array = _validated_profile(profile)
    z = profile_array[:, 0]
    radius = profile_array[:, 1]
    with np.errstate(over="ignore", invalid="ignore"):
        segment_volumes = (
            np.pi
            * np.diff(z)
            * (
                radius[:-1] ** 2
                + radius[:-1] * radius[1:]
                + radius[1:] ** 2
            )
            / 3.0
        )
        volume = float(np.sum(segment_volumes))
    if not np.all(np.isfinite(segment_volumes)) or not np.isfinite(volume):
        raise FloatingPointError(
            "target profile volume is outside the safe floating-point range"
        )
    return volume


@dataclass(frozen=True)
class AxisymmetricVolumeQuadrature:
    """Immutable quadrature over a revolved piecewise-linear target profile.

    Points lie in the phi=0 plane as ``[r, 0, z]``. Their positive weights
    have units of volume and numerically integrate the smooth target volume
    through the axisymmetric measure, not the finite-azimuth solver mesh
    volume. At finite axial resolution their sum need not equal the exact
    piecewise-linear target-profile volume.
    """

    target_profile: NDArray[np.float64]
    points: NDArray[np.float64]
    weights: NDArray[np.float64]
    zeta: NDArray[np.float64]
    q: NDArray[np.float64]
    target_boundary_clearance: NDArray[np.float64]
    z_panels: int
    z_order: int
    radial_panels: int
    radial_order: int

    def __init__(
        self,
        target_profile: ArrayLike,
        points: ArrayLike,
        weights: ArrayLike,
        z_panels: int,
        z_order: int,
        radial_panels: int,
        radial_order: int,
    ) -> None:
        profile = np.array(_validated_profile(target_profile), copy=True)
        axial_panels = _validated_positive_order("z_panels", z_panels)
        axial_order = _validated_positive_order("z_order", z_order)
        radial_panel_count = _validated_positive_order(
            "radial_panels", radial_panels
        )
        radial_rule_order = _validated_positive_order(
            "radial_order", radial_order
        )
        try:
            point_array = np.array(points, dtype=float, copy=True)
            weight_array = np.array(weights, dtype=float, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "points and weights must be finite real arrays"
            ) from error
        expected_count = (
            axial_panels * axial_order * radial_panel_count * radial_rule_order
        )
        if point_array.shape != (expected_count, 3):
            raise ValueError("points must have shape (n_points, 3)")
        if weight_array.shape != (expected_count,):
            raise ValueError("weights must have shape (n_points,)")
        if not np.all(np.isfinite(point_array)):
            raise ValueError("points must contain only finite values")
        if not np.all(np.isfinite(weight_array)) or np.any(weight_array <= 0.0):
            raise ValueError("weights must contain only finite positive values")
        if not np.all(point_array[:, 1] == 0.0):
            raise ValueError("quadrature points must lie in the phi=0 plane")
        point_radii = point_array[:, 0]
        point_z = point_array[:, 2]
        boundary_radii = np.interp(
            point_z, profile[:, 0], profile[:, 1]
        )
        if np.any(point_radii < 0.0) or np.any(
            (point_z <= profile[0, 0])
            | (point_z >= profile[-1, 0])
            | (point_radii >= boundary_radii)
        ):
            raise ValueError(
                "quadrature points must lie strictly inside target_profile"
            )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            zeta = (point_z - profile[0, 0]) / (
                profile[-1, 0] - profile[0, 0]
            )
            q = (point_radii / boundary_radii) ** 2
        clearance = _point_to_profile_clearance(
            np.column_stack((point_z, point_radii)), profile
        )
        if not (
            np.all(np.isfinite(zeta))
            and np.all(np.isfinite(q))
            and np.all((zeta > 0.0) & (zeta < 1.0))
            and np.all((q > 0.0) & (q < 1.0))
        ):
            raise FloatingPointError(
                "normalized quadrature coordinates are outside the safe "
                "floating-point range"
            )

        profile.setflags(write=False)
        point_array.setflags(write=False)
        weight_array.setflags(write=False)
        zeta.setflags(write=False)
        q.setflags(write=False)
        clearance.setflags(write=False)
        object.__setattr__(self, "target_profile", profile)
        object.__setattr__(self, "points", point_array)
        object.__setattr__(self, "weights", weight_array)
        object.__setattr__(self, "zeta", zeta)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "target_boundary_clearance", clearance)
        object.__setattr__(self, "z_panels", axial_panels)
        object.__setattr__(self, "z_order", axial_order)
        object.__setattr__(self, "radial_panels", radial_panel_count)
        object.__setattr__(self, "radial_order", radial_rule_order)

    @property
    def n_z_nodes(self) -> int:
        """Return the total number of normalized axial nodes."""

        return self.z_panels * self.z_order

    @property
    def n_radial_nodes(self) -> int:
        """Return the total number of normalized volume-radial nodes."""

        return self.radial_panels * self.radial_order

    @property
    def n_points(self) -> int:
        """Return the number of representative phi=0 field samples."""

        return len(self.points)

    @property
    def volume(self) -> float:
        """Return the quadrature volume in cubic coordinate units."""

        return float(np.sum(self.weights))

    @property
    def target_profile_volume(self) -> float:
        """Return the independently calculated exact target-profile volume."""

        return target_profile_volume(self.target_profile)

    @property
    def relative_volume_error(self) -> float:
        """Return numerical-minus-exact target volume, normalized by exact volume."""

        exact = self.target_profile_volume
        return (self.volume - exact) / exact

    @property
    def minimum_target_boundary_clearance(self) -> float:
        """Return the smallest meridional target-profile clearance."""

        return float(np.min(self.target_boundary_clearance))

    @property
    def normalized_minimum_target_boundary_clearance(self) -> float:
        """Return minimum target clearance divided by maximum profile radius."""

        characteristic_radius = float(np.max(self.target_profile[:, 1]))
        return self.minimum_target_boundary_clearance / characteristic_radius


def axisymmetric_volume_quadrature(
    profile: ArrayLike,
    *,
    z_panels: int = 8,
    z_order: int = 2,
    radial_panels: int = 8,
    radial_order: int = 2,
) -> AxisymmetricVolumeQuadrature:
    """Construct normalized-panel Gauss-Legendre volume quadrature.

    Equal panels in ``zeta=(z-z_min)/(z_max-z_min)`` control axial sampling
    independently of target-profile segmentation. At each axial node, equal
    panels in ``q=r**2/R(z)**2`` control relative enclosed-volume sampling.
    Since ``dV=pi*R(z)**2*dq*dz``, each physical weight is exactly
    ``pi * dz_weight * R(z)**2 * q_weight``.
    """

    profile_array = np.array(_validated_profile(profile), copy=True)
    axial_panels = _validated_positive_order("z_panels", z_panels)
    axial_order = _validated_positive_order("z_order", z_order)
    radial_panel_count = _validated_positive_order(
        "radial_panels", radial_panels
    )
    radial_rule_order = _validated_positive_order(
        "radial_order", radial_order
    )
    z_nodes, z_weights = np.polynomial.legendre.leggauss(axial_order)
    q_nodes, q_weights = np.polynomial.legendre.leggauss(radial_rule_order)

    points = []
    weights = []
    with np.errstate(over="ignore", invalid="ignore"):
        z_min = profile_array[0, 0]
        z_max = profile_array[-1, 0]
        z_span = z_max - z_min
        half_dz = z_span / (2.0 * axial_panels)
        for z_panel in range(axial_panels):
            zeta0 = z_panel / axial_panels
            for reference_z, reference_z_weight in zip(z_nodes, z_weights):
                zeta = zeta0 + (reference_z + 1.0) / (2.0 * axial_panels)
                z = z_min + z_span * zeta
                radius = float(
                    np.interp(z, profile_array[:, 0], profile_array[:, 1])
                )
                dz_weight = half_dz * reference_z_weight
                for radial_panel in range(radial_panel_count):
                    q0 = radial_panel / radial_panel_count
                    for reference_q, reference_q_weight in zip(
                        q_nodes, q_weights
                    ):
                        q = q0 + (reference_q + 1.0) / (
                            2.0 * radial_panel_count
                        )
                        q_weight = reference_q_weight / (
                            2.0 * radial_panel_count
                        )
                        points.append((radius * np.sqrt(q), 0.0, z))
                        weights.append(
                            np.pi * dz_weight * radius**2 * q_weight
                        )

    return AxisymmetricVolumeQuadrature(
        profile_array,
        points,
        weights,
        axial_panels,
        axial_order,
        radial_panel_count,
        radial_rule_order,
    )


@dataclass(frozen=True)
class AxisymmetricVolumeFieldSample:
    """Immutable field values at an axisymmetric volume quadrature."""

    quadrature: AxisymmetricVolumeQuadrature
    magnetization: NDArray[np.float64]
    H_demag: NDArray[np.float64]

    def __init__(
        self,
        quadrature: AxisymmetricVolumeQuadrature,
        magnetization: ArrayLike,
        H_demag: ArrayLike,
    ) -> None:
        if not isinstance(quadrature, AxisymmetricVolumeQuadrature):
            raise TypeError("quadrature must be an AxisymmetricVolumeQuadrature")
        magnetization_array = _validated_magnetization(magnetization)
        _require_numerically_axial(magnetization_array)
        try:
            field = np.array(H_demag, dtype=float, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "H_demag must be a real array with shape (n_points, 3)"
            ) from error
        if field.shape != (quadrature.n_points, 3):
            raise ValueError("H_demag must have shape (n_points, 3)")
        if not np.all(np.isfinite(field)):
            raise ValueError("H_demag must contain only finite values")

        magnetization_array.setflags(write=False)
        field.setflags(write=False)
        object.__setattr__(self, "quadrature", quadrature)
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
        """Return radial H; Cartesian x is radial at phi=0."""

        return self.H_demag[:, 0]

    @property
    def H_phi(self) -> NDArray[np.float64]:
        """Return azimuthal H; Cartesian y is azimuthal at phi=0."""

        return self.H_demag[:, 1]

    @property
    def H_z(self) -> NDArray[np.float64]:
        """Return axial H."""

        return self.H_demag[:, 2]

    @property
    def B_DDF_r(self) -> NDArray[np.float64]:
        """Return the radial local-DDF component."""

        return self.B_DDF[:, 0]

    @property
    def B_DDF_phi(self) -> NDArray[np.float64]:
        """Return the azimuthal local-DDF component."""

        return self.B_DDF[:, 1]

    @property
    def B_DDF_z(self) -> NDArray[np.float64]:
        """Return the axial local-DDF component."""

        return self.B_DDF[:, 2]

    def _parallel_projection(self) -> NDArray[np.float64]:
        magnetization_scale = float(np.max(np.abs(self.magnetization)))
        if magnetization_scale == 0.0:
            raise ValueError(
                "N_parallel and x_parallel are undefined for zero magnetization"
            )
        scaled_magnetization = self.magnetization / magnetization_scale
        scaled_denominator = float(scaled_magnetization @ scaled_magnetization)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            result = (
                np.einsum("ij,j->i", self.H_demag, scaled_magnetization)
                / scaled_denominator
                / magnetization_scale
            )
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(
                "parallel projection is outside the safe floating-point range"
            )
        return result

    @property
    def N_parallel(self) -> NDArray[np.float64]:
        """Return ``-dot(H_demag, M) / dot(M, M)``."""

        result = -self._parallel_projection()
        result.setflags(write=False)
        return result

    @property
    def x_parallel(self) -> NDArray[np.float64]:
        """Return the geometry factor ``1/3 - N_parallel``."""

        result = 1.0 / 3.0 + self._parallel_projection()
        result.setflags(write=False)
        return result


def evaluate_axisymmetric_volume_field(
    solver: _DemagnetizingFieldSolver,
    quadrature: AxisymmetricVolumeQuadrature,
    magnetization: ArrayLike,
) -> AxisymmetricVolumeFieldSample:
    """Evaluate axial-M field samples representing a full target volume.

    The target geometry is axisymmetric, but the solver may integrate a
    finite-azimuth mesh. For numerically axial magnetization, phi=0 samples
    represent the desired smooth-target axisymmetric solution. Mesh
    azimuthal convergence remains a separate numerical requirement. This
    generic evaluator does not certify solver accuracy: fixed triangle
    quadrature must be checked against an adaptive or exact reference on the
    same observation points before its statistics are reported scientifically.
    """

    if not isinstance(quadrature, AxisymmetricVolumeQuadrature):
        raise TypeError("quadrature must be an AxisymmetricVolumeQuadrature")
    field_method = getattr(solver, "demagnetizing_field", None)
    if not callable(field_method):
        raise TypeError("solver must provide a callable demagnetizing_field method")
    magnetization_array = _validated_magnetization(magnetization)
    _require_numerically_axial(magnetization_array)
    calculated = np.asarray(
        field_method(quadrature.points, magnetization_array), dtype=float
    )
    if calculated.shape != (quadrature.n_points, 3):
        raise ValueError(
            "solver demagnetizing_field must return shape (n_points, 3)"
        )
    if not np.all(np.isfinite(calculated)):
        raise FloatingPointError("solver returned non-finite H_demag")
    return AxisymmetricVolumeFieldSample(
        quadrature, magnetization_array, calculated
    )


def _validated_values_and_weights(
    values: ArrayLike, weights: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        value_array = np.array(values, dtype=float, copy=True)
        weight_array = np.array(weights, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError("values and weights must be finite real arrays") from error
    if value_array.ndim != 1 or len(value_array) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if weight_array.shape != value_array.shape:
        raise ValueError("weights must have the same one-dimensional shape as values")
    if not np.all(np.isfinite(value_array)):
        raise ValueError("values must contain only finite values")
    if not np.all(np.isfinite(weight_array)) or np.any(weight_array <= 0.0):
        raise ValueError("weights must contain only finite positive values")
    total_weight = float(np.sum(weight_array))
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("weights must have a finite positive total")
    return value_array, weight_array


@dataclass(frozen=True)
class WeightedEmpiricalCDF:
    """Immutable weighted empirical CDF, including duplicate observations."""

    sorted_values: NDArray[np.float64]
    cumulative_volume_fraction: NDArray[np.float64]

    def __init__(
        self,
        sorted_values: ArrayLike,
        cumulative_volume_fraction: ArrayLike,
    ) -> None:
        values = np.array(sorted_values, dtype=float, copy=True)
        fractions = np.array(cumulative_volume_fraction, dtype=float, copy=True)
        if values.ndim != 1 or len(values) == 0 or fractions.shape != values.shape:
            raise ValueError("CDF arrays must be non-empty and have matching shape")
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(fractions)):
            raise ValueError("CDF arrays must contain only finite values")
        if np.any(np.diff(values) < 0.0):
            raise ValueError("sorted_values must be nondecreasing")
        if np.any(fractions <= 0.0) or np.any(np.diff(fractions) <= 0.0):
            raise ValueError("cumulative fractions must be strictly increasing")
        if fractions[-1] != 1.0:
            raise ValueError("the final cumulative fraction must equal one")
        values.setflags(write=False)
        fractions.setflags(write=False)
        object.__setattr__(self, "sorted_values", values)
        object.__setattr__(self, "cumulative_volume_fraction", fractions)

    def quantile(self, probability: float) -> float:
        """Return the first value whose cumulative fraction is at least p."""

        if isinstance(probability, (bool, np.bool_)):
            raise ValueError("probability must be a finite scalar in [0, 1]")
        try:
            probability_array = np.asarray(probability)
            if probability_array.shape != ():
                raise ValueError
            converted = float(probability_array)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "probability must be a finite scalar in [0, 1]"
            ) from error
        if not np.isfinite(converted) or not 0.0 <= converted <= 1.0:
            raise ValueError("probability must be a finite scalar in [0, 1]")
        index = int(
            np.searchsorted(
                self.cumulative_volume_fraction, converted, side="left"
            )
        )
        return float(self.sorted_values[min(index, len(self.sorted_values) - 1)])


def weighted_cdf(values: ArrayLike, weights: ArrayLike) -> WeightedEmpiricalCDF:
    """Return the weighted empirical CDF using stable ascending value order.

    Duplicate observations remain as separate, adjacent CDF jumps. The final
    cumulative fraction is set to exactly one after finite positive weights
    are normalized.
    """

    value_array, weight_array = _validated_values_and_weights(values, weights)
    order = np.argsort(value_array, kind="stable")
    sorted_values = value_array[order]
    sorted_weights = weight_array[order]
    cumulative = np.cumsum(sorted_weights) / np.sum(sorted_weights)
    cumulative[-1] = 1.0
    return WeightedEmpiricalCDF(sorted_values, cumulative)


@dataclass(frozen=True)
class WeightedScalarStatistics:
    """Population statistics for finite scalar values with positive weights.

    Quantiles use the weighted empirical CDF: after ascending sort,
    ``C_i = cumulative_weight_i / total_weight`` and quantile p is the first
    observed value for which ``C_i >= p``.
    """

    total_weight: float
    mean: float
    std: float
    rms: float
    mean_abs: float
    minimum: float
    maximum: float
    p05: float
    p50: float
    p95: float
    p95_minus_p05: float
    positive_fraction: float
    negative_fraction: float
    zero_fraction: float

    def __init__(self, values: ArrayLike, weights: ArrayLike) -> None:
        value_array, weight_array = _validated_values_and_weights(values, weights)
        total = float(np.sum(weight_array))
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(np.sum(weight_array * value_array) / total)
            variance = float(
                np.sum(weight_array * (value_array - mean) ** 2) / total
            )
            rms = float(np.sqrt(np.sum(weight_array * value_array**2) / total))
            mean_abs = float(np.sum(weight_array * np.abs(value_array)) / total)
            positive = float(np.sum(weight_array[value_array > 0.0]) / total)
            negative = float(np.sum(weight_array[value_array < 0.0]) / total)
            zero = float(np.sum(weight_array[value_array == 0.0]) / total)
        variance = max(0.0, variance)
        std = float(np.sqrt(variance))
        cdf = weighted_cdf(value_array, weight_array)
        p05 = cdf.quantile(0.05)
        p50 = cdf.quantile(0.50)
        p95 = cdf.quantile(0.95)
        results = (
            mean,
            std,
            rms,
            mean_abs,
            positive,
            negative,
            zero,
        )
        if not np.all(np.isfinite(results)):
            raise FloatingPointError(
                "weighted statistics are outside the safe floating-point range"
            )

        object.__setattr__(self, "total_weight", total)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "rms", rms)
        object.__setattr__(self, "mean_abs", mean_abs)
        object.__setattr__(self, "minimum", float(np.min(value_array)))
        object.__setattr__(self, "maximum", float(np.max(value_array)))
        object.__setattr__(self, "p05", p05)
        object.__setattr__(self, "p50", p50)
        object.__setattr__(self, "p95", p95)
        object.__setattr__(self, "p95_minus_p05", p95 - p05)
        object.__setattr__(self, "positive_fraction", positive)
        object.__setattr__(self, "negative_fraction", negative)
        object.__setattr__(self, "zero_fraction", zero)


_VOLUME_SCALAR_QUANTITIES = (
    "x_parallel",
    "N_parallel",
    "H_r",
    "H_phi",
    "H_z",
    "B_DDF_r",
    "B_DDF_phi",
    "B_DDF_z",
)


def axisymmetric_volume_statistics(
    sample: AxisymmetricVolumeFieldSample,
    quantity: str = "x_parallel",
) -> WeightedScalarStatistics:
    """Return volume-weighted statistics for one scalar field quantity."""

    if not isinstance(sample, AxisymmetricVolumeFieldSample):
        raise TypeError("sample must be an AxisymmetricVolumeFieldSample")
    if quantity not in _VOLUME_SCALAR_QUANTITIES:
        choices = ", ".join(_VOLUME_SCALAR_QUANTITIES)
        raise ValueError(f"quantity must be one of: {choices}")
    values = getattr(sample, quantity)
    return WeightedScalarStatistics(values, sample.quadrature.weights)


__all__ = [
    "AXIAL_MAGNETIZATION_RELATIVE_TOLERANCE",
    "AxisymmetricVolumeFieldSample",
    "AxisymmetricVolumeQuadrature",
    "WeightedEmpiricalCDF",
    "WeightedScalarStatistics",
    "axisymmetric_volume_quadrature",
    "axisymmetric_volume_statistics",
    "evaluate_axisymmetric_volume_field",
    "target_profile_volume",
    "weighted_cdf",
]
