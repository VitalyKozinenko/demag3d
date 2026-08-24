import copy
from dataclasses import FrozenInstanceError
import pickle

import numpy as np
import pytest

from demag3d import (
    AxisymmetricReactorGeometry,
    axisymmetric_reactor_geometry,
    axisymmetric_volume_quadrature,
    equal_volume_reactor_geometry,
    fixed_envelope_reactor_geometry,
)
from demag3d.geometry import triangulated_surface_of_revolution


def _assert_within_ulps(actual: float, expected: float, ulps: float = 8.0) -> None:
    scale = max(abs(actual), abs(expected))
    assert abs(actual - expected) <= ulps * np.spacing(scale)


def _assert_closed_outward_mesh(profile: np.ndarray, n_azimuth: int = 24) -> None:
    mesh = triangulated_surface_of_revolution(profile, n_azimuth)
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        for first, second in zip(face, np.roll(face, -1)):
            edge = (int(first), int(second))
            unordered = tuple(sorted(edge))
            directed[edge] = directed.get(edge, 0) + 1
            undirected[unordered] = undirected.get(unordered, 0) + 1

    assert set(undirected.values()) == {2}
    assert all(
        count == 1 and directed.get((second, first)) == 1
        for (first, second), count in directed.items()
    )
    assert np.all(np.isfinite(mesh.face_normals))
    assert np.all(np.isfinite(mesh.face_areas))
    assert mesh.surface_area > 0.0
    assert mesh.signed_volume > 0.0
    area_vectors = mesh.face_areas[:, None] * mesh.face_normals
    np.testing.assert_allclose(
        np.sum(area_vectors, axis=0),
        0.0,
        atol=3.0e-15 * mesh.surface_area,
    )


@pytest.mark.parametrize(
    ("kind", "depth", "height", "expected_profile"),
    [
        ("flat", 0.0, 1.7, [[-0.2, 1.3], [1.5, 1.3]]),
        ("cone", 0.4, 1.1, [[-0.2, 0.0], [0.2, 1.3], [1.3, 1.3]]),
        ("cone", 0.4, 0.0, [[-0.2, 0.0], [0.2, 1.3]]),
    ],
)
def test_direct_linear_reactor_profiles(
    kind: str,
    depth: float,
    height: float,
    expected_profile: list[list[float]],
) -> None:
    geometry = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.3,
        bottom_depth=depth,
        cylinder_height=height,
        z0=-0.2,
    )

    assert isinstance(geometry, AxisymmetricReactorGeometry)
    np.testing.assert_allclose(geometry.target_profile, expected_profile)
    assert geometry.total_height == pytest.approx(depth + height)
    assert geometry.comparison_mode == "direct"
    assert geometry.comparison_target is None
    assert geometry.fixed_total_height is None
    assert geometry.fixed_target_volume is None


def test_direct_spherical_cap_uses_requested_target_resolution() -> None:
    geometry = axisymmetric_reactor_geometry(
        "spherical_cap",
        radius=1.3,
        bottom_depth=0.4,
        cylinder_height=1.1,
        n_bottom=12,
        z0=-0.2,
    )

    assert geometry.target_profile.shape == (14, 2)
    np.testing.assert_array_equal(geometry.target_profile[0], [-0.2, 0.0])
    np.testing.assert_array_equal(geometry.target_profile[-2], [0.2, 1.3])
    np.testing.assert_array_equal(geometry.target_profile[-1], [1.3, 1.3])
    assert geometry.total_height == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("kind", "depth", "height", "z0"),
    [
        ("cone", 0.7, 1.3, -3.7),
        ("spherical_cap", 0.7, 1.3, -3.7),
        ("cone", 0.13, 0.27, 0.1),
        ("spherical_cap", 0.37, 1.54, -0.4),
    ],
)
def test_direct_reactor_accepts_adversarial_decimal_landmarks(
    kind: str, depth: float, height: float, z0: float
) -> None:
    geometry = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.0,
        bottom_depth=depth,
        cylinder_height=height,
        n_bottom=12,
        z0=z0,
    )
    canonical_join = z0 + depth
    canonical_top = canonical_join + height

    assert np.all(np.diff(geometry.target_profile[:, 0]) > 0.0)
    assert geometry.z_min == z0
    assert geometry.z_max == canonical_top
    _assert_within_ulps(geometry.z_max, z0 + geometry.total_height)
    expected_volume = np.pi * geometry.radius**2 * (
        height + depth / 3.0
    )
    if kind == "spherical_cap":
        expected_volume = (
            np.pi * depth * (3.0 * geometry.radius**2 + depth**2) / 6.0
            + np.pi * geometry.radius**2 * height
        )
    assert geometry.smooth_volume == pytest.approx(expected_volume, rel=2.0e-15)


def test_fixed_envelope_accepts_reviewed_one_ulp_spherical_landmark() -> None:
    geometry = fixed_envelope_reactor_geometry(
        "spherical_cap",
        radius=1.0,
        total_height=2.0,
        bottom_depth=0.1,
        z0=-0.4,
    )
    canonical_top = (-0.4 + 0.1) + 1.9

    assert geometry.cylinder_height == 1.9
    assert geometry.total_height == 2.0
    assert geometry.z_max == canonical_top
    _assert_within_ulps(geometry.z_max, -0.4 + 2.0)
    assert np.all(np.diff(geometry.target_profile[:, 0]) > 0.0)
    assert geometry.smooth_volume == pytest.approx(
        2.0 * np.pi - 0.05 * np.pi + np.pi * 0.1**3 / 6.0,
        rel=2.0e-15,
    )


def test_manual_reactor_canonicalizes_ulp_noise_but_rejects_inconsistency() -> None:
    z0, depth, height = -3.7, 0.7, 1.3
    alternative_top = z0 + (depth + height)
    supplied = np.array(
        [[z0, 0.0], [z0 + depth, 1.0], [alternative_top, 1.0]]
    )
    geometry = AxisymmetricReactorGeometry(
        "cone", 1.0, depth, height, z0, supplied
    )

    assert geometry.z_max == (z0 + depth) + height
    with pytest.raises(ValueError, match="canonical approximation"):
        inconsistent = supplied.copy()
        inconsistent[-1, 0] += 1.0e-10
        AxisymmetricReactorGeometry(
            "cone", 1.0, depth, height, z0, inconsistent
        )


@pytest.mark.parametrize(
    ("kind", "depth", "height"),
    [
        ("flat", 0.0, 1.7),
        ("cone", 0.4, 1.1),
        ("cone", 0.4, 0.0),
        ("spherical_cap", 0.4, 1.1),
        ("spherical_cap", 1.3, 0.0),
    ],
)
def test_direct_analytical_smooth_volume_and_area(
    kind: str, depth: float, height: float
) -> None:
    radius = 1.3
    geometry = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=radius,
        bottom_depth=depth,
        cylinder_height=height,
    )
    cylinder_volume = np.pi * radius**2 * height
    wall_area = 2.0 * np.pi * radius * height
    top_area = np.pi * radius**2
    if kind == "flat":
        expected_volume = cylinder_volume
        expected_area = wall_area + 2.0 * top_area
    elif kind == "cone":
        expected_volume = cylinder_volume + np.pi * radius**2 * depth / 3.0
        expected_area = (
            np.pi * radius * np.hypot(radius, depth) + wall_area + top_area
        )
    else:
        expected_volume = cylinder_volume + (
            np.pi * depth * (3.0 * radius**2 + depth**2) / 6.0
        )
        expected_area = (
            np.pi * (radius**2 + depth**2) + wall_area + top_area
        )

    assert geometry.smooth_volume == pytest.approx(expected_volume, rel=2.0e-15)
    assert geometry.smooth_surface_area == pytest.approx(
        expected_area, rel=2.0e-15
    )
    assert geometry.bottom_depth_over_radius == pytest.approx(depth / radius)
    assert geometry.cylinder_height_over_radius == pytest.approx(height / radius)
    assert geometry.total_height_over_radius == pytest.approx(
        geometry.total_height / radius
    )
    assert geometry.smooth_volume_over_radius_cubed == pytest.approx(
        expected_volume / radius**3
    )


def test_fixed_envelope_family_invariants_and_metadata() -> None:
    radius, total_height, z0 = 1.0, 2.0, -0.3
    geometries = [
        fixed_envelope_reactor_geometry(
            "flat", radius=radius, total_height=total_height, z0=z0
        ),
        *[
            fixed_envelope_reactor_geometry(
                "cone",
                radius=radius,
                total_height=total_height,
                bottom_depth=depth,
                z0=z0,
            )
            for depth in (0.25, 0.5, 0.75, 1.0, 1.5)
        ],
        *[
            fixed_envelope_reactor_geometry(
                "spherical_cap",
                radius=radius,
                total_height=total_height,
                bottom_depth=depth,
                z0=z0,
            )
            for depth in (0.25, 0.5, 0.75, 1.0)
        ],
    ]

    for geometry in geometries:
        assert geometry.radius == radius
        assert geometry.z0 == z0
        assert geometry.z_min == z0
        assert geometry.z_max == z0 + total_height
        assert geometry.total_height == total_height
        assert geometry.target_profile[0, 0] == z0
        assert geometry.target_profile[-1, 0] == z0 + total_height
        assert geometry.comparison_mode == "fixed_envelope"
        assert geometry.comparison_target == total_height
        assert geometry.fixed_total_height == total_height
        assert geometry.fixed_target_volume is None
    assert len({round(item.smooth_volume, 14) for item in geometries}) > 1


def test_fixed_envelope_analytical_volume_trends() -> None:
    radius, total_height = 1.0, 2.0
    depths = np.array([0.25, 0.5, 0.75, 1.0, 1.5])
    cone_volumes = np.array(
        [
            fixed_envelope_reactor_geometry(
                "cone",
                radius=radius,
                total_height=total_height,
                bottom_depth=float(depth),
            ).smooth_volume
            for depth in depths
        ]
    )
    expected_cones = np.pi * radius**2 * (total_height - 2.0 * depths / 3.0)
    np.testing.assert_allclose(cone_volumes, expected_cones, rtol=2.0e-15)
    np.testing.assert_allclose(np.diff(cone_volumes), np.diff(expected_cones))
    assert np.all(np.diff(cone_volumes) < 0.0)

    spherical_depths = depths[:4]
    spherical_volumes = np.array(
        [
            fixed_envelope_reactor_geometry(
                "spherical_cap",
                radius=radius,
                total_height=total_height,
                bottom_depth=float(depth),
            ).smooth_volume
            for depth in spherical_depths
        ]
    )
    expected_spherical = (
        np.pi * radius**2 * total_height
        - np.pi * radius**2 * spherical_depths / 2.0
        + np.pi * spherical_depths**3 / 6.0
    )
    np.testing.assert_allclose(
        spherical_volumes, expected_spherical, rtol=2.0e-15
    )
    assert np.all(np.diff(spherical_volumes) < 0.0)


def test_fixed_envelope_allows_bottom_only_boundary_geometries() -> None:
    cone = fixed_envelope_reactor_geometry(
        "cone", radius=1.0, total_height=1.5, bottom_depth=1.5
    )
    cap = fixed_envelope_reactor_geometry(
        "spherical_cap", radius=1.0, total_height=1.0, bottom_depth=1.0
    )

    assert cone.cylinder_height == 0.0
    assert cap.cylinder_height == 0.0
    assert cone.target_profile.shape == (2, 2)
    assert cap.target_profile[-1, 1] == 1.0


def test_equal_volume_family_invariants_and_height_formulas() -> None:
    radius = 1.0
    target_volume = 2.0 * np.pi
    reference_height = target_volume / (np.pi * radius**2)
    flat = equal_volume_reactor_geometry(
        "flat", radius=radius, target_volume=target_volume
    )
    cones = [
        equal_volume_reactor_geometry(
            "cone",
            radius=radius,
            target_volume=target_volume,
            bottom_depth=depth,
        )
        for depth in (0.25, 0.5, 0.75, 1.0, 1.5)
    ]
    caps = [
        equal_volume_reactor_geometry(
            "spherical_cap",
            radius=radius,
            target_volume=target_volume,
            bottom_depth=depth,
        )
        for depth in (0.25, 0.5, 0.75, 1.0)
    ]

    assert flat.cylinder_height == pytest.approx(reference_height)
    assert flat.total_height == pytest.approx(reference_height)
    for geometry in (flat, *cones, *caps):
        assert geometry.radius == radius
        assert geometry.smooth_volume == pytest.approx(target_volume, rel=2.0e-15)
        assert geometry.comparison_mode == "equal_volume"
        assert geometry.comparison_target == target_volume
        assert geometry.fixed_target_volume == target_volume
        assert geometry.fixed_total_height is None
    for cone in cones:
        depth = cone.bottom_depth
        assert cone.cylinder_height == pytest.approx(reference_height - depth / 3.0)
        assert cone.total_height == pytest.approx(reference_height + 2.0 * depth / 3.0)
    for cap in caps:
        depth = cap.bottom_depth
        expected_cylinder = reference_height - depth * (
            3.0 * radius**2 + depth**2
        ) / (6.0 * radius**2)
        expected_total = reference_height + depth / 2.0 - depth**3 / (
            6.0 * radius**2
        )
        assert cap.cylinder_height == pytest.approx(expected_cylinder)
        assert cap.total_height == pytest.approx(expected_total)
    assert all(
        first.total_height < second.total_height
        for first, second in zip(cones, cones[1:])
    )
    assert all(
        first.total_height < second.total_height
        for first, second in zip(caps, caps[1:])
    )


def test_equal_volume_bottom_only_boundaries_and_ulp_safe_equality() -> None:
    radius, cone_depth, cap_depth = 1.2, 0.7, 0.8
    cone_volume = np.pi * radius**2 * cone_depth / 3.0
    cap_volume = np.pi * cap_depth * (3.0 * radius**2 + cap_depth**2) / 6.0
    cone = equal_volume_reactor_geometry(
        "cone",
        radius=radius,
        bottom_depth=cone_depth,
        target_volume=cone_volume,
    )
    cap = equal_volume_reactor_geometry(
        "spherical_cap",
        radius=radius,
        bottom_depth=cap_depth,
        target_volume=cap_volume,
    )
    one_ulp_below = equal_volume_reactor_geometry(
        "cone",
        radius=radius,
        bottom_depth=cone_depth,
        target_volume=np.nextafter(cone_volume, 0.0),
    )

    assert cone.cylinder_height == 0.0
    assert cap.cylinder_height == 0.0
    assert one_ulp_below.cylinder_height == 0.0


@pytest.mark.parametrize("kind", ["cone", "spherical_cap"])
@pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e6])
def test_equal_volume_feasibility_boundary_is_ulp_safe_and_representable(
    kind: str, scale: float
) -> None:
    radius = 1.2 * scale
    depth = (0.7 if kind == "cone" else 0.8) * scale
    if kind == "cone":
        bottom_volume = np.pi * radius**2 * depth / 3.0
    else:
        bottom_volume = (
            np.pi * depth * (3.0 * radius**2 + depth**2) / 6.0
        )
    spacing = np.spacing(bottom_volume)

    exact = equal_volume_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=radius,
        bottom_depth=depth,
        target_volume=bottom_volume,
    )
    assert exact.cylinder_height == 0.0

    for requested in (
        np.nextafter(bottom_volume, -np.inf),
        bottom_volume - 8.0 * spacing,
        np.nextafter(bottom_volume, np.inf),
        bottom_volume + 4.0 * spacing,
    ):
        geometry = equal_volume_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=radius,
            bottom_depth=depth,
            target_volume=float(requested),
        )
        assert geometry.comparison_target == requested
        assert geometry.fixed_target_volume == requested
        if geometry.cylinder_height == 0.0:
            assert abs(geometry.smooth_volume - requested) <= 8.0 * spacing
        else:
            assert geometry.target_profile[-1, 0] > geometry.target_profile[-2, 0]
            assert geometry.smooth_volume == pytest.approx(
                requested, rel=2.0e-15
            )

    for requested in (
        bottom_volume - 16.0 * spacing,
        0.99 * bottom_volume,
    ):
        with pytest.raises(ValueError, match="smaller than the smooth bottom"):
            equal_volume_reactor_geometry(
                kind,  # type: ignore[arg-type]
                radius=radius,
                bottom_depth=depth,
                target_volume=float(requested),
            )

    ordinary_height = 0.1 * radius
    ordinary = equal_volume_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=radius,
        bottom_depth=depth,
        target_volume=bottom_volume + np.pi * radius**2 * ordinary_height,
    )
    assert ordinary.cylinder_height == pytest.approx(ordinary_height, rel=3.0e-15)
    assert ordinary.target_profile[-1, 0] > ordinary.target_profile[-2, 0]


@pytest.mark.parametrize(
    ("kind", "depth"),
    [("cone", 0.7), ("spherical_cap", 0.7)],
)
def test_equal_volume_rejects_infeasible_bottom(kind: str, depth: float) -> None:
    radius = 1.0
    if kind == "cone":
        bottom_volume = np.pi * radius**2 * depth / 3.0
    else:
        bottom_volume = np.pi * depth * (3.0 * radius**2 + depth**2) / 6.0
    with pytest.raises(ValueError, match="smaller than the smooth bottom"):
        equal_volume_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=radius,
            bottom_depth=depth,
            target_volume=0.99 * bottom_volume,
        )


def test_equal_volume_spherical_physics_is_independent_of_n_bottom() -> None:
    geometries = [
        equal_volume_reactor_geometry(
            "spherical_cap",
            radius=1.3,
            bottom_depth=0.6,
            target_volume=4.2,
            n_bottom=n_bottom,
            z0=-0.4,
        )
        for n_bottom in (8, 16, 32, 64, 128)
    ]
    physical_names = (
        "radius",
        "bottom_depth",
        "cylinder_height",
        "total_height",
        "smooth_volume",
        "smooth_surface_area",
    )

    for name in physical_names:
        assert len({getattr(item, name) for item in geometries}) == 1
    assert [len(item.target_profile) for item in geometries] == [
        10,
        18,
        34,
        66,
        130,
    ]
    profile_volumes = [item.target_profile_volume for item in geometries]
    profile_errors = [abs(item.relative_profile_volume_error) for item in geometries]
    assert len(set(profile_volumes)) == len(profile_volumes)
    assert all(
        fine < coarse
        for coarse, fine in zip(profile_errors, profile_errors[1:])
    )


@pytest.mark.parametrize("scale", [1.0e-6, 3.7, 1.0e6])
def test_fixed_envelope_scale_invariance(scale: float) -> None:
    base = fixed_envelope_reactor_geometry(
        "spherical_cap",
        radius=1.2,
        total_height=2.3,
        bottom_depth=0.6,
        z0=-0.2,
    )
    scaled = fixed_envelope_reactor_geometry(
        "spherical_cap",
        radius=scale * 1.2,
        total_height=scale * 2.3,
        bottom_depth=scale * 0.6,
        z0=scale * -0.2,
    )

    np.testing.assert_allclose(scaled.target_profile, scale * base.target_profile)
    assert scaled.radius == pytest.approx(scale * base.radius)
    assert scaled.bottom_depth == pytest.approx(scale * base.bottom_depth)
    assert scaled.cylinder_height == pytest.approx(scale * base.cylinder_height)
    assert scaled.total_height == pytest.approx(scale * base.total_height)
    assert scaled.smooth_volume == pytest.approx(scale**3 * base.smooth_volume)
    assert scaled.smooth_surface_area == pytest.approx(
        scale**2 * base.smooth_surface_area
    )
    assert scaled.bottom_depth_over_radius == pytest.approx(
        base.bottom_depth_over_radius
    )
    assert scaled.cylinder_height_over_radius == pytest.approx(
        base.cylinder_height_over_radius
    )
    assert scaled.total_height_over_radius == pytest.approx(
        base.total_height_over_radius
    )
    assert scaled.smooth_volume_over_radius_cubed == pytest.approx(
        base.smooth_volume_over_radius_cubed
    )


@pytest.mark.parametrize("scale", [1.0e-6, 3.7, 1.0e6])
def test_equal_volume_scale_invariance(scale: float) -> None:
    base = equal_volume_reactor_geometry(
        "cone", radius=1.2, bottom_depth=0.9, target_volume=5.0
    )
    scaled = equal_volume_reactor_geometry(
        "cone",
        radius=scale * 1.2,
        bottom_depth=scale * 0.9,
        target_volume=scale**3 * 5.0,
    )

    assert scaled.cylinder_height == pytest.approx(scale * base.cylinder_height)
    assert scaled.total_height == pytest.approx(scale * base.total_height)
    assert scaled.smooth_volume == pytest.approx(scale**3 * base.smooth_volume)
    assert scaled.smooth_surface_area == pytest.approx(
        scale**2 * base.smooth_surface_area
    )


@pytest.mark.parametrize("mode", ["direct", "fixed_envelope", "equal_volume"])
def test_translation_invariance(mode: str) -> None:
    def construct(z0: float) -> AxisymmetricReactorGeometry:
        if mode == "direct":
            return axisymmetric_reactor_geometry(
                "spherical_cap",
                radius=1.0,
                bottom_depth=0.5,
                cylinder_height=1.25,
                n_bottom=16,
                z0=z0,
            )
        if mode == "fixed_envelope":
            return fixed_envelope_reactor_geometry(
                "spherical_cap",
                radius=1.0,
                bottom_depth=0.5,
                total_height=1.75,
                n_bottom=16,
                z0=z0,
            )
        return equal_volume_reactor_geometry(
            "spherical_cap",
            radius=1.0,
            bottom_depth=0.5,
            target_volume=1.5 * np.pi,
            n_bottom=16,
            z0=z0,
        )

    reference = construct(0.0)
    invariant_names = (
        "radius",
        "bottom_depth",
        "cylinder_height",
        "total_height",
        "smooth_volume",
        "smooth_surface_area",
    )
    for z0 in (-3.7, 1000.0):
        translated = construct(z0)
        for name in invariant_names:
            assert getattr(translated, name) == getattr(reference, name)
        assert translated.target_profile_volume == pytest.approx(
            reference.target_profile_volume, rel=3.0e-13
        )
        np.testing.assert_allclose(
            translated.target_profile[:, 0] - z0,
            reference.target_profile[:, 0],
            rtol=0.0,
            atol=6.0e-14,
        )
        np.testing.assert_allclose(
            translated.target_profile[:, 1], reference.target_profile[:, 1]
        )


@pytest.mark.parametrize("z0", [0.0, -0.4, -3.7, 0.1, 1000.0])
@pytest.mark.parametrize(
    ("kind", "depth", "height"),
    [("cone", 0.7, 1.3), ("spherical_cap", 0.1, 1.9), ("spherical_cap", 0.7, 1.3)],
)
def test_adversarial_decimal_translation_never_rejects_valid_geometry(
    z0: float, kind: str, depth: float, height: float
) -> None:
    direct = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.0,
        bottom_depth=depth,
        cylinder_height=height,
        n_bottom=16,
        z0=z0,
    )
    fixed = fixed_envelope_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.0,
        bottom_depth=depth,
        total_height=depth + height,
        n_bottom=16,
        z0=z0,
    )

    assert np.all(np.diff(direct.target_profile[:, 0]) > 0.0)
    assert np.all(np.diff(fixed.target_profile[:, 0]) > 0.0)
    _assert_within_ulps(direct.z_max, z0 + direct.total_height)
    _assert_within_ulps(fixed.z_max, z0 + fixed.total_height)
    np.testing.assert_allclose(
        fixed.target_profile,
        direct.target_profile,
        rtol=0.0,
        atol=8.0 * np.spacing(max(abs(z0), 2.0)),
    )
    assert fixed.smooth_volume == pytest.approx(direct.smooth_volume, rel=2.0e-15)
    assert fixed.smooth_surface_area == pytest.approx(
        direct.smooth_surface_area, rel=2.0e-15
    )


@pytest.mark.parametrize("kind", ["cone", "spherical_cap"])
def test_awkward_direct_fixed_equal_reconstruction_consistency(kind: str) -> None:
    direct = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.1,
        bottom_depth=0.37,
        cylinder_height=1.54,
        n_bottom=24,
        z0=-0.4,
    )
    fixed = fixed_envelope_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.1,
        bottom_depth=0.37,
        total_height=direct.total_height,
        n_bottom=24,
        z0=-0.4,
    )
    equal = equal_volume_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.1,
        bottom_depth=0.37,
        target_volume=direct.smooth_volume,
        n_bottom=24,
        z0=-0.4,
    )

    for normalized in (fixed, equal):
        assert normalized.radius == direct.radius
        assert normalized.bottom_depth == direct.bottom_depth
        assert normalized.cylinder_height == pytest.approx(
            direct.cylinder_height, rel=2.0e-15
        )
        _assert_within_ulps(normalized.z_max, direct.z_max)
        np.testing.assert_allclose(
            normalized.target_profile,
            direct.target_profile,
            rtol=0.0,
            atol=8.0 * np.spacing(max(abs(direct.z_min), abs(direct.z_max))),
        )
        assert normalized.smooth_volume == pytest.approx(
            direct.smooth_volume, rel=2.0e-15
        )
        assert normalized.smooth_surface_area == pytest.approx(
            direct.smooth_surface_area, rel=2.0e-15
        )


def test_study_sampling_count_is_independent_of_reactor_family_controls() -> None:
    geometries = (
        fixed_envelope_reactor_geometry("flat", radius=1.0, total_height=2.0),
        fixed_envelope_reactor_geometry(
            "cone", radius=1.0, total_height=2.0, bottom_depth=0.7
        ),
        fixed_envelope_reactor_geometry(
            "spherical_cap",
            radius=1.0,
            total_height=2.0,
            bottom_depth=0.7,
            n_bottom=8,
        ),
        equal_volume_reactor_geometry(
            "cone", radius=1.0, target_volume=2.0 * np.pi, bottom_depth=1.5
        ),
        equal_volume_reactor_geometry(
            "spherical_cap",
            radius=1.0,
            target_volume=2.0 * np.pi,
            bottom_depth=0.7,
            n_bottom=64,
        ),
    )
    quadratures = [
        axisymmetric_volume_quadrature(
            geometry.target_profile,
            z_panels=5,
            z_order=3,
            radial_panels=4,
            radial_order=2,
        )
        for geometry in geometries
    ]

    assert {quadrature.n_points for quadrature in quadratures} == {120}


def test_smooth_profile_and_study_volumes_remain_separate() -> None:
    linear = (
        axisymmetric_reactor_geometry(
            "flat", radius=1.1, cylinder_height=1.7
        ),
        axisymmetric_reactor_geometry(
            "cone", radius=1.1, bottom_depth=0.37, cylinder_height=1.33
        ),
    )
    for geometry in linear:
        assert geometry.target_profile_volume == pytest.approx(
            geometry.smooth_volume, rel=2.0e-15
        )
        assert geometry.relative_profile_volume_error == 0.0

    spherical = [
        axisymmetric_reactor_geometry(
            "spherical_cap",
            radius=1.1,
            bottom_depth=0.37,
            cylinder_height=1.33,
            n_bottom=n_bottom,
        )
        for n_bottom in (8, 16, 32, 64)
    ]
    profile_errors = [abs(item.relative_profile_volume_error) for item in spherical]
    assert all(
        fine < coarse
        for coarse, fine in zip(profile_errors, profile_errors[1:])
    )

    target = spherical[1].target_profile_volume
    coarse = axisymmetric_volume_quadrature(
        spherical[1].target_profile,
        z_panels=4,
        z_order=2,
        radial_panels=2,
        radial_order=2,
    )
    fine = axisymmetric_volume_quadrature(
        spherical[1].target_profile,
        z_panels=256,
        z_order=2,
        radial_panels=2,
        radial_order=2,
    )
    assert abs(fine.volume - target) < abs(coarse.volume - target)
    assert fine.target_profile_volume == target
    assert fine.volume != fine.target_profile_volume


@pytest.mark.parametrize("mode", ["fixed_envelope", "equal_volume"])
def test_study_volume_converges_to_profile_volume_in_each_comparison_mode(
    mode: str,
) -> None:
    if mode == "fixed_envelope":
        geometry = fixed_envelope_reactor_geometry(
            "spherical_cap",
            radius=1.0,
            total_height=1.83,
            bottom_depth=0.47,
            n_bottom=16,
        )
    else:
        geometry = equal_volume_reactor_geometry(
            "spherical_cap",
            radius=1.0,
            target_volume=1.83 * np.pi,
            bottom_depth=0.47,
            n_bottom=16,
        )
    coarse = axisymmetric_volume_quadrature(
        geometry.target_profile,
        z_panels=4,
        z_order=2,
        radial_panels=2,
        radial_order=2,
    )
    fine = axisymmetric_volume_quadrature(
        geometry.target_profile,
        z_panels=256,
        z_order=2,
        radial_panels=2,
        radial_order=2,
    )

    assert geometry.smooth_volume != geometry.target_profile_volume
    assert coarse.target_profile_volume == geometry.target_profile_volume
    assert fine.target_profile_volume == geometry.target_profile_volume
    assert abs(fine.volume - geometry.target_profile_volume) < abs(
        coarse.volume - geometry.target_profile_volume
    )


@pytest.mark.parametrize("mode", ["fixed_envelope", "equal_volume"])
@pytest.mark.parametrize(
    ("kind", "depth"),
    [("flat", 0.0), ("cone", 0.7), ("spherical_cap", 0.7)],
)
def test_comparison_reactors_are_compatible_with_outward_closed_meshes(
    mode: str, kind: str, depth: float
) -> None:
    if mode == "fixed_envelope":
        geometry = fixed_envelope_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            total_height=2.0,
            bottom_depth=depth,
            n_bottom=12,
        )
    else:
        geometry = equal_volume_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            target_volume=2.0 * np.pi,
            bottom_depth=depth,
            n_bottom=12,
        )

    _assert_closed_outward_mesh(geometry.target_profile)


def test_spherical_mesh_resolution_depends_on_geometry_not_study_controls() -> None:
    coarse = equal_volume_reactor_geometry(
        "spherical_cap",
        radius=1.0,
        bottom_depth=0.5,
        target_volume=2.0 * np.pi,
        n_bottom=8,
    )
    fine = equal_volume_reactor_geometry(
        "spherical_cap",
        radius=1.0,
        bottom_depth=0.5,
        target_volume=2.0 * np.pi,
        n_bottom=16,
    )
    coarse_mesh = triangulated_surface_of_revolution(coarse.target_profile, 24)
    fine_mesh = triangulated_surface_of_revolution(fine.target_profile, 24)
    first_rule = axisymmetric_volume_quadrature(
        coarse.target_profile, z_panels=2, radial_panels=2
    )
    second_rule = axisymmetric_volume_quadrature(
        coarse.target_profile, z_panels=7, radial_panels=5
    )

    assert len(fine_mesh.vertices) > len(coarse_mesh.vertices)
    assert len(fine_mesh.faces) > len(coarse_mesh.faces)
    assert first_rule.n_points != second_rule.n_points
    np.testing.assert_array_equal(first_rule.target_profile, second_rule.target_profile)


@pytest.mark.parametrize(
    ("kind", "depth", "height"),
    [
        ("flat", 0.0, 2.0),
        ("cone", 0.7, 1.3),
        ("spherical_cap", 0.7, 1.3),
    ],
)
def test_reactor_geometry_is_frozen_and_profile_is_truly_immutable(
    kind: str, depth: float, height: float
) -> None:
    generated = axisymmetric_reactor_geometry(
        kind,  # type: ignore[arg-type]
        radius=1.0,
        bottom_depth=depth,
        cylinder_height=height,
        n_bottom=8,
    )
    source = generated.target_profile.copy()
    geometry = AxisymmetricReactorGeometry(
        kind,  # type: ignore[arg-type]
        1.0,
        depth,
        height,
        0.0,
        source,
    )
    expected = geometry.target_profile.copy()
    source[:] = 99.0

    np.testing.assert_array_equal(geometry.target_profile, expected)
    assert not geometry.target_profile.flags.writeable
    with pytest.raises(ValueError):
        geometry.target_profile[...] = 1.0
    for alias in (
        geometry.target_profile,
        geometry.target_profile.view(),
        geometry.target_profile[:, :],
        np.asarray(geometry.target_profile),
    ):
        with pytest.raises(ValueError):
            alias.setflags(write=True)
        with pytest.raises(ValueError):
            alias.flat[0] = 1.0

    disposable = geometry.target_profile.copy()
    disposable.setflags(write=True)
    disposable[:] = -1.0
    np.testing.assert_array_equal(geometry.target_profile, expected)
    with pytest.raises(FrozenInstanceError):
        geometry.radius = 2.0  # type: ignore[misc]


def _assert_same_reactor_metadata(
    actual: AxisymmetricReactorGeometry,
    expected: AxisymmetricReactorGeometry,
) -> None:
    scalar_names = (
        "bottom_kind",
        "radius",
        "bottom_depth",
        "cylinder_height",
        "z0",
        "total_height",
        "z_min",
        "z_max",
        "smooth_volume",
        "smooth_surface_area",
        "target_profile_volume",
        "relative_profile_volume_error",
        "bottom_depth_over_radius",
        "cylinder_height_over_radius",
        "total_height_over_radius",
        "smooth_volume_over_radius_cubed",
        "comparison_mode",
        "comparison_target",
        "fixed_total_height",
        "fixed_target_volume",
    )
    for name in scalar_names:
        assert getattr(actual, name) == getattr(expected, name)
    np.testing.assert_array_equal(actual.target_profile, expected.target_profile)


def _assert_profile_is_strongly_immutable(
    geometry: AxisymmetricReactorGeometry,
) -> None:
    expected = geometry.target_profile.copy()
    aliases = (
        geometry.target_profile,
        geometry.target_profile.view(),
        geometry.target_profile[:],
        np.asarray(geometry.target_profile),
        geometry.target_profile.reshape(-1, 2),
        geometry.target_profile.ravel(),
    )
    for alias in aliases:
        with pytest.raises(ValueError):
            alias.setflags(write=True)
        with pytest.raises(ValueError):
            alias.flat[0] = 1.0
    np.testing.assert_array_equal(geometry.target_profile, expected)


def _reconstruction_case(kind: str) -> AxisymmetricReactorGeometry:
    if kind == "flat":
        return fixed_envelope_reactor_geometry(
            "flat", radius=1.0, total_height=2.0, z0=0.1
        )
    if kind == "cone":
        return axisymmetric_reactor_geometry(
            "cone",
            radius=1.0,
            bottom_depth=0.7,
            cylinder_height=1.3,
            z0=-3.7,
        )
    return fixed_envelope_reactor_geometry(
        "spherical_cap",
        radius=1.0,
        total_height=2.0,
        bottom_depth=0.1,
        n_bottom=12,
        z0=-0.4,
    )


@pytest.mark.parametrize("kind", ["flat", "cone", "spherical_cap"])
def test_deepcopy_reconstructs_strongly_immutable_reactor(kind: str) -> None:
    original = _reconstruction_case(kind)
    clone = copy.deepcopy(original)

    assert clone is not original
    assert clone.target_profile is not original.target_profile
    _assert_same_reactor_metadata(clone, original)
    _assert_profile_is_strongly_immutable(clone)
    _assert_profile_is_strongly_immutable(original)
    _assert_same_reactor_metadata(clone, original)


@pytest.mark.parametrize("kind", ["flat", "cone", "spherical_cap"])
def test_pickle_reconstructs_strongly_immutable_reactor(kind: str) -> None:
    original = _reconstruction_case(kind)
    restored = pickle.loads(pickle.dumps(original))

    assert restored is not original
    assert restored.target_profile is not original.target_profile
    _assert_same_reactor_metadata(restored, original)
    _assert_profile_is_strongly_immutable(restored)
    _assert_profile_is_strongly_immutable(original)
    _assert_same_reactor_metadata(restored, original)


def test_shallow_copy_reconstructs_strongly_immutable_reactor() -> None:
    original = _reconstruction_case("spherical_cap")
    clone = copy.copy(original)

    assert clone is not original
    assert clone.target_profile is not original.target_profile
    _assert_same_reactor_metadata(clone, original)
    _assert_profile_is_strongly_immutable(clone)


def test_reconstruction_preserves_equal_volume_zero_height_canonicalization() -> None:
    radius = 1.0
    depth = 0.7
    bottom_volume = np.pi * radius**2 * depth / 3.0
    requested_volume = np.nextafter(bottom_volume, np.inf)
    original = equal_volume_reactor_geometry(
        "cone",
        radius=radius,
        bottom_depth=depth,
        target_volume=requested_volume,
        z0=1000.0,
    )
    reconstructed = (
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    )

    assert original.cylinder_height == 0.0
    assert original.comparison_target == requested_volume
    assert original.smooth_volume == bottom_volume
    assert original.smooth_volume != original.comparison_target
    for geometry in reconstructed:
        _assert_same_reactor_metadata(geometry, original)
        assert geometry.cylinder_height == 0.0
        assert geometry.comparison_target == requested_volume
        assert geometry.smooth_volume != geometry.comparison_target
        _assert_profile_is_strongly_immutable(geometry)


@pytest.mark.parametrize("kind", ["cone", "spherical_cap"])
def test_reconstruction_preserves_non_dyadic_canonical_landmarks(kind: str) -> None:
    original = _reconstruction_case(kind)

    for reconstructed in (
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        np.testing.assert_array_equal(
            reconstructed.target_profile, original.target_profile
        )
        assert reconstructed.z_min == original.z_min
        assert reconstructed.z_max == original.z_max


@pytest.mark.parametrize("kind", ["flat", "cone", "spherical_cap"])
@pytest.mark.parametrize("name", ["radius", "cylinder_height", "z0"])
@pytest.mark.parametrize("value", [np.nan, np.inf, True])
def test_direct_reactor_rejects_invalid_finite_physical_values(
    kind: str, name: str, value: object
) -> None:
    arguments: dict[str, object] = {
        "radius": 1.0,
        "bottom_depth": 0.0 if kind == "flat" else 0.5,
        "cylinder_height": 1.0,
        "z0": 0.0,
    }
    arguments[name] = value
    with pytest.raises(ValueError):
        axisymmetric_reactor_geometry(kind, **arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["unknown", "hemisphere", "CONe", 3])
def test_reactor_factories_reject_unknown_bottom_kinds(kind: object) -> None:
    with pytest.raises(ValueError, match="bottom_kind"):
        axisymmetric_reactor_geometry(
            kind, radius=1.0, cylinder_height=1.0  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("kind", "depth", "height"),
    [
        ("flat", 0.1, 1.0),
        ("flat", 0.0, 0.0),
        ("cone", 0.0, 1.0),
        ("cone", -0.1, 1.0),
        ("cone", 0.5, -0.1),
        ("spherical_cap", 0.0, 1.0),
        ("spherical_cap", 1.1, 1.0),
        ("spherical_cap", 0.5, -0.1),
    ],
)
def test_direct_reactor_rejects_invalid_depth_and_height_semantics(
    kind: str, depth: float, height: float
) -> None:
    with pytest.raises(ValueError):
        axisymmetric_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            bottom_depth=depth,
            cylinder_height=height,
        )


@pytest.mark.parametrize(
    "factory", ["direct", "fixed_envelope", "equal_volume"]
)
@pytest.mark.parametrize("kind", ["flat", "cone", "spherical_cap"])
@pytest.mark.parametrize(
    "n_bottom", [True, False, 1, 2.0, -1, np.nan, None]
)
def test_all_reactor_factories_reject_invalid_n_bottom(
    factory: str, kind: str, n_bottom: object
) -> None:
    depth = 0.0 if kind == "flat" else 0.5
    if factory == "direct":
        construct = lambda: axisymmetric_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            bottom_depth=depth,
            cylinder_height=1.0,
            n_bottom=n_bottom,  # type: ignore[arg-type]
        )
    elif factory == "fixed_envelope":
        construct = lambda: fixed_envelope_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            bottom_depth=depth,
            total_height=1.5,
            n_bottom=n_bottom,  # type: ignore[arg-type]
        )
    else:
        construct = lambda: equal_volume_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            bottom_depth=depth,
            target_volume=2.0 * np.pi,
            n_bottom=n_bottom,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="integer >= 2"):
        construct()


@pytest.mark.parametrize(
    ("kind", "total_height", "depth"),
    [
        ("flat", 1.0, 0.1),
        ("cone", 1.0, 1.01),
        ("spherical_cap", 2.0, 1.01),
        ("spherical_cap", 0.5, 0.51),
        ("cone", 0.0, 0.1),
    ],
)
def test_fixed_envelope_rejects_invalid_configurations(
    kind: str, total_height: float, depth: float
) -> None:
    with pytest.raises(ValueError):
        fixed_envelope_reactor_geometry(
            kind,  # type: ignore[arg-type]
            radius=1.0,
            total_height=total_height,
            bottom_depth=depth,
        )


@pytest.mark.parametrize(
    ("radius", "target_volume"),
    [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (True, 1.0)],
)
def test_equal_volume_rejects_invalid_targets(
    radius: object, target_volume: float
) -> None:
    with pytest.raises(ValueError):
        equal_volume_reactor_geometry(
            "flat", radius=radius, target_volume=target_volume  # type: ignore[arg-type]
        )
