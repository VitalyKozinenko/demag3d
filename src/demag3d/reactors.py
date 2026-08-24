"""Comparable axisymmetric reactor geometry definitions.

The physical reactor is defined analytically.  Its piecewise-linear target
profile is retained as a separate numerical approximation for meshing and
volume studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry.axisymmetric import (
    _validated_profile,
    _validated_real_scalar,
    _validated_subdivision,
    spherical_cap_bottom_profile,
)
from .studies import target_profile_volume


BottomKind = Literal["flat", "cone", "spherical_cap"]
ComparisonMode = Literal["direct", "fixed_envelope", "equal_volume"]

_BOTTOM_KINDS = ("flat", "cone", "spherical_cap")
_COMPARISON_MODES = ("direct", "fixed_envelope", "equal_volume")
_DERIVED_VALUE_ULPS = 8.0


def _validated_bottom_kind(value: object) -> BottomKind:
    if not isinstance(value, str) or value not in _BOTTOM_KINDS:
        choices = ", ".join(repr(choice) for choice in _BOTTOM_KINDS)
        raise ValueError(f"bottom_kind must be one of {choices}")
    return value  # type: ignore[return-value]


def _validated_comparison_mode(value: object) -> ComparisonMode:
    if not isinstance(value, str) or value not in _COMPARISON_MODES:
        choices = ", ".join(repr(choice) for choice in _COMPARISON_MODES)
        raise ValueError(f"comparison_mode must be one of {choices}")
    return value  # type: ignore[return-value]


def _smooth_bottom_volume(
    bottom_kind: BottomKind, radius: float, bottom_depth: float
) -> float:
    radius_squared = radius**2
    if bottom_kind == "flat":
        return 0.0
    if bottom_kind == "cone":
        return float(np.pi * radius_squared * bottom_depth / 3.0)
    return float(
        np.pi
        * bottom_depth
        * (3.0 * radius_squared + bottom_depth**2)
        / 6.0
    )


def _smooth_volume(
    bottom_kind: BottomKind,
    radius: float,
    bottom_depth: float,
    cylinder_height: float,
) -> float:
    return _smooth_bottom_volume(bottom_kind, radius, bottom_depth) + float(
        np.pi * radius**2 * cylinder_height
    )


def _smooth_surface_area(
    bottom_kind: BottomKind,
    radius: float,
    bottom_depth: float,
    cylinder_height: float,
) -> float:
    top_area = np.pi * radius**2
    wall_area = 2.0 * np.pi * radius * cylinder_height
    if bottom_kind == "flat":
        bottom_area = top_area
    elif bottom_kind == "cone":
        bottom_area = np.pi * radius * np.hypot(radius, bottom_depth)
    else:
        bottom_area = np.pi * (radius**2 + bottom_depth**2)
    return float(bottom_area + wall_area + top_area)


def _require_finite_derived(name: str, value: float) -> float:
    if not np.isfinite(value):
        raise ValueError(
            f"parameters must produce a finite {name} within the "
            "floating-point range"
        )
    return value


def _ulp_tolerance(first: float, second: float) -> float:
    """Return a few ulps at the scale shared by two finite values."""

    scale = max(abs(first), abs(second))
    return _DERIVED_VALUE_ULPS * float(np.spacing(scale))


def _profiles_match_within_ulps(
    actual: NDArray[np.float64], expected: NDArray[np.float64]
) -> bool:
    """Compare canonical profiles at a strict floating-point noise scale.

    Public construction may receive landmarks evaluated in a different
    algebraic order from the canonical factory order.  Such results can differ
    by a few ulps even though they describe the same requested coordinates.
    A coordinate-scaled ulp bound accepts only that rounding noise; it is not a
    geometry-scale tolerance such as a conventional relative ``isclose``.
    """

    if actual.shape != expected.shape:
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.maximum(np.abs(actual), np.abs(expected))
        tolerance = _DERIVED_VALUE_ULPS * np.spacing(scale)
        difference = np.abs(actual - expected)
    return bool(np.all(difference <= tolerance))


def _immutable_profile(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an array backed by immutable bytes rather than writable storage."""

    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    immutable = np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(
        contiguous.shape
    )
    if immutable.flags.writeable:  # pragma: no cover - guaranteed by bytes
        raise RuntimeError("immutable profile backing unexpectedly became writable")
    return immutable


def _nonnegative_volume_remainder(total: float, part: float) -> float:
    """Return ``total - part``, accepting only a few ulps below zero."""

    remainder = total - part
    if remainder >= 0.0:
        return remainder
    tolerance = _ulp_tolerance(total, part)
    if remainder >= -tolerance:
        return 0.0
    raise ValueError("target_volume is smaller than the smooth bottom volume")


def _canonicalize_unrepresentable_cylinder_height(
    *,
    bottom_kind: BottomKind,
    bottom_depth: float,
    z0: float,
    cylinder_height: float,
    cylinder_volume: float,
    target_volume: float,
    bottom_volume: float,
) -> float:
    """Canonicalize only ulp-scale positive heights that collapse at the join.

    A positive equal-volume remainder can be too small for ``join + H`` to be
    distinct from ``join``.  If the remainder is within the same strict ulp
    band used for feasibility noise, the representable geometry is the pure
    bottom and ``H`` is canonicalized to zero.  A larger unrepresentable height
    is rejected explicitly rather than being silently discarded.
    """

    if bottom_kind == "flat" or cylinder_height == 0.0:
        return cylinder_height
    join = z0 + bottom_depth
    if join + cylinder_height > join:
        return cylinder_height
    if cylinder_volume <= _ulp_tolerance(target_volume, bottom_volume):
        return 0.0
    raise ValueError(
        "positive cylinder height is below coordinate representability at "
        "the requested z0"
    )


def _direct_profile(
    bottom_kind: BottomKind,
    *,
    radius: float,
    bottom_depth: float,
    cylinder_height: float,
    n_bottom: object,
    z0: float,
) -> NDArray[np.float64]:
    if bottom_kind == "flat":
        if bottom_depth != 0.0:
            raise ValueError("bottom_depth must be exactly zero for a flat bottom")
        if cylinder_height <= 0.0:
            raise ValueError("cylinder_height must be positive for a flat bottom")
        top = z0 + cylinder_height
        if top <= z0:
            raise ValueError(
                "cylinder height is below coordinate representability at z0"
            )
        profile = np.array([[z0, radius], [top, radius]], dtype=float)
    elif bottom_kind == "cone":
        if bottom_depth <= 0.0:
            raise ValueError("bottom_depth must be positive for a cone bottom")
        join = z0 + bottom_depth
        if join <= z0:
            raise ValueError(
                "bottom depth is below coordinate representability at z0"
            )
        profile = np.array([[z0, 0.0], [join, radius]], dtype=float)
        if cylinder_height > 0.0:
            top = join + cylinder_height
            if top <= join:
                raise ValueError(
                    "cylinder height is below coordinate representability at "
                    "the bottom join"
                )
            profile = np.vstack((profile, (top, radius)))
    else:
        profile = spherical_cap_bottom_profile(
            radius,
            bottom_depth,
            cylinder_height,
            n_bottom=n_bottom,  # type: ignore[arg-type]
            z0=z0,
        )

    # This catches overflowing, collapsed, or otherwise invalid coordinates
    # for the piecewise-linear target used by downstream geometry tools.
    return np.array(_validated_profile(profile), copy=True)


@dataclass(frozen=True)
class AxisymmetricReactorGeometry:
    """Immutable intended reactor geometry and target-profile approximation."""

    bottom_kind: BottomKind
    radius: float
    bottom_depth: float
    cylinder_height: float
    z0: float
    target_profile: NDArray[np.float64]
    comparison_mode: ComparisonMode
    comparison_target: float | None

    def __init__(
        self,
        bottom_kind: BottomKind,
        radius: float,
        bottom_depth: float,
        cylinder_height: float,
        z0: float,
        target_profile: ArrayLike,
        comparison_mode: ComparisonMode = "direct",
        comparison_target: float | None = None,
    ) -> None:
        kind = _validated_bottom_kind(bottom_kind)
        mode = _validated_comparison_mode(comparison_mode)
        radius_value = _validated_real_scalar("radius", radius)
        depth_value = _validated_real_scalar("bottom_depth", bottom_depth)
        height_value = _validated_real_scalar("cylinder_height", cylinder_height)
        z0_value = _validated_real_scalar("z0", z0)
        if radius_value <= 0.0:
            raise ValueError("radius must be positive")
        if height_value < 0.0:
            raise ValueError("cylinder_height must be non-negative")
        if kind == "flat":
            if depth_value != 0.0:
                raise ValueError("bottom_depth must be exactly zero for a flat bottom")
            if height_value <= 0.0:
                raise ValueError("cylinder_height must be positive for a flat bottom")
        elif depth_value <= 0.0:
            raise ValueError("bottom_depth must be positive for a non-flat bottom")
        elif kind == "spherical_cap" and depth_value > radius_value:
            raise ValueError("bottom_depth must be <= radius for a spherical cap")

        supplied_profile = np.array(_validated_profile(target_profile), copy=True)
        expected_total_height = depth_value + height_value
        if kind == "flat":
            expected_total_height = height_value

        if kind == "spherical_cap":
            n_bottom = len(supplied_profile) - 1 - int(height_value > 0.0)
            if n_bottom < 2:
                raise ValueError(
                    "spherical-cap target_profile must contain at least two "
                    "bottom intervals"
                )
            expected_profile = spherical_cap_bottom_profile(
                radius_value,
                depth_value,
                height_value,
                n_bottom=n_bottom,
                z0=z0_value,
            )
        else:
            expected_profile = _direct_profile(
                kind,
                radius=radius_value,
                bottom_depth=depth_value,
                cylinder_height=height_value,
                n_bottom=2,
                z0=z0_value,
            )
        if not _profiles_match_within_ulps(supplied_profile, expected_profile):
            raise ValueError(
                "target_profile must be the canonical approximation of the "
                "intended reactor geometry"
            )
        # Retain the canonical factory result, not a caller's algebraically
        # equivalent variant, so all public landmarks have one representation.
        profile = np.array(expected_profile, copy=True)

        target: float | None
        if mode == "direct":
            if comparison_target is not None:
                raise ValueError("comparison_target must be None in direct mode")
            target = None
        else:
            target = _validated_real_scalar("comparison_target", comparison_target)
            if target <= 0.0:
                raise ValueError("comparison_target must be positive")
            intended = (
                expected_total_height
                if mode == "fixed_envelope"
                else _smooth_volume(kind, radius_value, depth_value, height_value)
            )
            if not np.isclose(
                target,
                intended,
                rtol=8.0 * np.finfo(float).eps,
                atol=0.0,
            ):
                raise ValueError(
                    "comparison_target does not match the intended reactor geometry"
                )

        smooth_volume = _smooth_volume(
            kind, radius_value, depth_value, height_value
        )
        smooth_area = _smooth_surface_area(
            kind, radius_value, depth_value, height_value
        )
        profile_volume = target_profile_volume(profile)
        _require_finite_derived("smooth volume", smooth_volume)
        _require_finite_derived("smooth surface area", smooth_area)
        _require_finite_derived("target-profile volume", profile_volume)

        immutable_profile = _immutable_profile(profile)
        object.__setattr__(self, "bottom_kind", kind)
        object.__setattr__(self, "radius", radius_value)
        object.__setattr__(self, "bottom_depth", depth_value)
        object.__setattr__(self, "cylinder_height", height_value)
        object.__setattr__(self, "z0", z0_value)
        object.__setattr__(self, "target_profile", immutable_profile)
        object.__setattr__(self, "comparison_mode", mode)
        object.__setattr__(self, "comparison_target", target)

    def __reduce_ex__(
        self, protocol: int
    ) -> tuple[object, tuple[object, ...]]:
        """Reconstruct through validation and immutable profile storage."""

        return (
            _reconstruct_axisymmetric_reactor_geometry,
            (
                self.bottom_kind,
                self.radius,
                self.bottom_depth,
                self.cylinder_height,
                self.z0,
                self.target_profile,
                self.comparison_mode,
                self.comparison_target,
            ),
        )

    @property
    def total_height(self) -> float:
        """Return physical tip/plane-to-top height."""

        if self.bottom_kind == "flat":
            return self.cylinder_height
        return self.bottom_depth + self.cylinder_height

    @property
    def z_min(self) -> float:
        """Return the lowest physical axial coordinate."""

        return self.z0

    @property
    def z_max(self) -> float:
        """Return the physical top axial coordinate."""

        return float(self.target_profile[-1, 0])

    @property
    def smooth_volume(self) -> float:
        """Return analytical volume of the intended smooth geometry."""

        return _smooth_volume(
            self.bottom_kind,
            self.radius,
            self.bottom_depth,
            self.cylinder_height,
        )

    @property
    def target_profile_volume(self) -> float:
        """Return exact revolution volume of the piecewise-linear profile."""

        return target_profile_volume(self.target_profile)

    @property
    def relative_profile_volume_error(self) -> float:
        """Return target-profile minus smooth volume, relative to smooth volume."""

        return (self.target_profile_volume - self.smooth_volume) / self.smooth_volume

    @property
    def smooth_surface_area(self) -> float:
        """Return analytical area of the complete physical liquid boundary."""

        return _smooth_surface_area(
            self.bottom_kind,
            self.radius,
            self.bottom_depth,
            self.cylinder_height,
        )

    @property
    def bottom_depth_over_radius(self) -> float:
        return self.bottom_depth / self.radius

    @property
    def cylinder_height_over_radius(self) -> float:
        return self.cylinder_height / self.radius

    @property
    def total_height_over_radius(self) -> float:
        return self.total_height / self.radius

    @property
    def smooth_volume_over_radius_cubed(self) -> float:
        return self.smooth_volume / self.radius**3

    @property
    def fixed_total_height(self) -> float | None:
        """Return the fixed-envelope target, or ``None`` in other modes."""

        if self.comparison_mode == "fixed_envelope":
            return self.comparison_target
        return None

    @property
    def fixed_target_volume(self) -> float | None:
        """Return the equal-volume target, or ``None`` in other modes."""

        if self.comparison_mode == "equal_volume":
            return self.comparison_target
        return None


def _reconstruct_axisymmetric_reactor_geometry(
    bottom_kind: BottomKind,
    radius: float,
    bottom_depth: float,
    cylinder_height: float,
    z0: float,
    target_profile: ArrayLike,
    comparison_mode: ComparisonMode,
    comparison_target: float | None,
) -> AxisymmetricReactorGeometry:
    """Rebuild copied or serialized geometry through canonical validation."""

    return AxisymmetricReactorGeometry(
        bottom_kind,
        radius,
        bottom_depth,
        cylinder_height,
        z0,
        target_profile,
        comparison_mode,
        comparison_target,
    )


def axisymmetric_reactor_geometry(
    bottom_kind: BottomKind,
    *,
    radius: float,
    bottom_depth: float = 0.0,
    cylinder_height: float,
    n_bottom: int = 32,
    z0: float = 0.0,
) -> AxisymmetricReactorGeometry:
    """Construct a reactor directly from bottom depth and cylinder height."""

    kind = _validated_bottom_kind(bottom_kind)
    n_bottom_value = _validated_subdivision("n_bottom", n_bottom, 2)
    radius_value = _validated_real_scalar("radius", radius)
    depth_value = _validated_real_scalar("bottom_depth", bottom_depth)
    height_value = _validated_real_scalar("cylinder_height", cylinder_height)
    z0_value = _validated_real_scalar("z0", z0)
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if height_value < 0.0:
        raise ValueError("cylinder_height must be non-negative")
    if kind == "spherical_cap" and depth_value > radius_value:
        raise ValueError("bottom_depth must be <= radius for a spherical cap")

    profile = _direct_profile(
        kind,
        radius=radius_value,
        bottom_depth=depth_value,
        cylinder_height=height_value,
        n_bottom=n_bottom_value,
        z0=z0_value,
    )
    return AxisymmetricReactorGeometry(
        kind,
        radius_value,
        depth_value,
        height_value,
        z0_value,
        profile,
    )


def fixed_envelope_reactor_geometry(
    bottom_kind: BottomKind,
    *,
    radius: float,
    total_height: float,
    bottom_depth: float = 0.0,
    n_bottom: int = 32,
    z0: float = 0.0,
) -> AxisymmetricReactorGeometry:
    """Construct a reactor at fixed radius and tip-to-top height."""

    kind = _validated_bottom_kind(bottom_kind)
    n_bottom_value = _validated_subdivision("n_bottom", n_bottom, 2)
    radius_value = _validated_real_scalar("radius", radius)
    total_height_value = _validated_real_scalar("total_height", total_height)
    depth_value = _validated_real_scalar("bottom_depth", bottom_depth)
    z0_value = _validated_real_scalar("z0", z0)
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if total_height_value <= 0.0:
        raise ValueError("total_height must be positive")
    if kind == "flat":
        if depth_value != 0.0:
            raise ValueError("bottom_depth must be exactly zero for a flat bottom")
        cylinder_height = total_height_value
    else:
        if depth_value <= 0.0:
            raise ValueError("bottom_depth must be positive for a non-flat bottom")
        if depth_value > total_height_value:
            raise ValueError("bottom_depth must be <= total_height")
        if kind == "spherical_cap" and depth_value > radius_value:
            raise ValueError("bottom_depth must be <= radius for a spherical cap")
        cylinder_height = total_height_value - depth_value

    direct = axisymmetric_reactor_geometry(
        kind,
        radius=radius_value,
        bottom_depth=depth_value,
        cylinder_height=cylinder_height,
        n_bottom=n_bottom_value,
        z0=z0_value,
    )
    return AxisymmetricReactorGeometry(
        direct.bottom_kind,
        direct.radius,
        direct.bottom_depth,
        direct.cylinder_height,
        direct.z0,
        direct.target_profile,
        "fixed_envelope",
        total_height_value,
    )


def equal_volume_reactor_geometry(
    bottom_kind: BottomKind,
    *,
    radius: float,
    target_volume: float,
    bottom_depth: float = 0.0,
    n_bottom: int = 32,
    z0: float = 0.0,
) -> AxisymmetricReactorGeometry:
    """Construct a reactor at fixed radius and intended smooth volume."""

    kind = _validated_bottom_kind(bottom_kind)
    n_bottom_value = _validated_subdivision("n_bottom", n_bottom, 2)
    radius_value = _validated_real_scalar("radius", radius)
    volume_value = _validated_real_scalar("target_volume", target_volume)
    depth_value = _validated_real_scalar("bottom_depth", bottom_depth)
    z0_value = _validated_real_scalar("z0", z0)
    if radius_value <= 0.0:
        raise ValueError("radius must be positive")
    if volume_value <= 0.0:
        raise ValueError("target_volume must be positive")
    if kind == "flat":
        if depth_value != 0.0:
            raise ValueError("bottom_depth must be exactly zero for a flat bottom")
        bottom_volume = 0.0
    else:
        if depth_value <= 0.0:
            raise ValueError("bottom_depth must be positive for a non-flat bottom")
        if kind == "spherical_cap" and depth_value > radius_value:
            raise ValueError("bottom_depth must be <= radius for a spherical cap")
        bottom_volume = _smooth_bottom_volume(kind, radius_value, depth_value)
        _require_finite_derived("smooth bottom volume", bottom_volume)

    cylinder_volume = _nonnegative_volume_remainder(volume_value, bottom_volume)
    cross_section = float(np.pi * radius_value**2)
    _require_finite_derived("cross-sectional area", cross_section)
    cylinder_height = cylinder_volume / cross_section
    _require_finite_derived("cylinder height", cylinder_height)
    cylinder_height = _canonicalize_unrepresentable_cylinder_height(
        bottom_kind=kind,
        bottom_depth=depth_value,
        z0=z0_value,
        cylinder_height=cylinder_height,
        cylinder_volume=cylinder_volume,
        target_volume=volume_value,
        bottom_volume=bottom_volume,
    )

    direct = axisymmetric_reactor_geometry(
        kind,
        radius=radius_value,
        bottom_depth=depth_value,
        cylinder_height=cylinder_height,
        n_bottom=n_bottom_value,
        z0=z0_value,
    )
    return AxisymmetricReactorGeometry(
        direct.bottom_kind,
        direct.radius,
        direct.bottom_depth,
        direct.cylinder_height,
        direct.z0,
        direct.target_profile,
        "equal_volume",
        volume_value,
    )


__all__ = [
    "AxisymmetricReactorGeometry",
    "axisymmetric_reactor_geometry",
    "equal_volume_reactor_geometry",
    "fixed_envelope_reactor_geometry",
]
