"""Validation of axisymmetric volume quadrature and weighted statistics."""

from __future__ import annotations

import numpy as np
import pytest

from demag3d import (
    AxisymmetricVolumeFieldSample,
    AxisymmetricVolumeQuadrature,
    WeightedScalarStatistics,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    evaluate_axisymmetric_volume_field,
    target_profile_volume,
    weighted_cdf,
)
from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
)


class _LinearMockSolver:
    def __init__(self) -> None:
        self.call_count = 0

    def demagnetizing_field(
        self, points: np.ndarray, magnetization: np.ndarray
    ) -> np.ndarray:
        self.call_count += 1
        coefficients = np.column_stack(
            (
                0.1 + 0.05 * points[:, 0],
                -0.2 + 0.03 * points[:, 2],
                -0.25 + 0.02 * points[:, 0],
            )
        )
        return coefficients * magnetization


def _exact_polygon_cylinder_hz(mesh: object, points: np.ndarray) -> np.ndarray:
    """Return exact fixed-polygon axial cap field by signed solid angles."""

    field = np.zeros(len(points))
    for point_index, point in enumerate(points):
        for face, normal in zip(mesh.faces, mesh.face_normals):
            if abs(normal[2]) < 0.5:
                continue
            a, b, c = mesh.vertices[face] - point
            numerator = np.dot(a, np.cross(b, c))
            denominator = (
                np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
                + np.dot(a, b) * np.linalg.norm(c)
                + np.dot(b, c) * np.linalg.norm(a)
                + np.dot(c, a) * np.linalg.norm(b)
            )
            signed_solid_angle = 2.0 * np.arctan2(numerator, denominator)
            field[point_index] -= signed_solid_angle / (4.0 * np.pi)
    return field


@pytest.mark.parametrize(
    ("profile", "analytical_volume"),
    [
        ([[0.0, 1.3], [2.7, 1.3]], np.pi * 1.3**2 * 2.7),
        ([[0.0, 0.0], [2.7, 1.3]], np.pi * 1.3**2 * 2.7 / 3.0),
        (
            [[0.0, 0.7], [1.4, 1.3]],
            np.pi * 1.4 * (0.7**2 + 0.7 * 1.3 + 1.3**2) / 3.0,
        ),
    ],
    ids=["cylinder", "cone", "frustum"],
)
def test_quadrature_volume_is_exact_for_single_linear_profiles(
    profile: object, analytical_volume: float
) -> None:
    quadrature = axisymmetric_volume_quadrature(
        profile, z_panels=3, z_order=2, radial_panels=5, radial_order=2
    )

    assert target_profile_volume(profile) == pytest.approx(
        analytical_volume, rel=2.0e-15
    )
    assert quadrature.target_profile_volume == pytest.approx(
        analytical_volume, rel=2.0e-15
    )
    assert quadrature.volume == pytest.approx(analytical_volume, rel=2.0e-15)


def test_piecewise_profile_quadrature_volume_converges_to_exact_target() -> None:
    profile = np.array(
        [[0.0, 0.4], [0.3, 0.8], [0.9, 0.6], [1.4, 0.9]]
    )
    exact = target_profile_volume(profile)
    coarse = axisymmetric_volume_quadrature(
        profile, z_panels=2, z_order=2, radial_panels=1, radial_order=1
    )
    fine = axisymmetric_volume_quadrature(
        profile, z_panels=256, z_order=2, radial_panels=1, radial_order=1
    )

    assert abs(fine.relative_volume_error) < abs(coarse.relative_volume_error)
    assert fine.volume == pytest.approx(exact, rel=2.0e-6)


def test_hemisphere_quadrature_converges_to_piecewise_not_smooth_cap() -> None:
    radius, cylinder_height = 1.2, 0.8
    profile = hemispherical_bottom_profile(
        radius, cylinder_height, n_bottom=8
    )
    coarse = axisymmetric_volume_quadrature(
        profile, z_panels=4, z_order=2, radial_panels=1, radial_order=1
    )
    fine = axisymmetric_volume_quadrature(
        profile, z_panels=256, z_order=2, radial_panels=1, radial_order=1
    )
    piecewise_volume = target_profile_volume(profile)
    smooth_volume = (
        2.0 * np.pi * radius**3 / 3.0
        + np.pi * radius**2 * cylinder_height
    )

    assert abs(fine.volume - piecewise_volume) < abs(
        coarse.volume - piecewise_volume
    )
    assert fine.volume == pytest.approx(piecewise_volume, rel=2.0e-6)
    assert piecewise_volume < smooth_volume
    assert smooth_volume - piecewise_volume > 0.0


def test_quadrature_points_weights_and_arrays_obey_invariants() -> None:
    source = np.array([[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]])
    quadrature = axisymmetric_volume_quadrature(
        source, z_panels=4, z_order=3, radial_panels=2, radial_order=5
    )
    source[:] = -10.0

    assert quadrature.z_panels == 4
    assert quadrature.z_order == 3
    assert quadrature.radial_panels == 2
    assert quadrature.radial_order == 5
    assert quadrature.n_z_nodes == 12
    assert quadrature.n_radial_nodes == 10
    assert quadrature.n_points == 4 * 3 * 2 * 5
    assert quadrature.points.shape == (quadrature.n_points, 3)
    assert quadrature.weights.shape == (quadrature.n_points,)
    assert np.all(np.isfinite(quadrature.points))
    assert np.all(np.isfinite(quadrature.weights))
    assert np.all(quadrature.weights > 0.0)
    assert np.all(quadrature.points[:, 0] > 0.0)
    np.testing.assert_array_equal(quadrature.points[:, 1], 0.0)
    assert np.all(quadrature.target_profile >= 0.0)
    for array in (
        quadrature.target_profile,
        quadrature.points,
        quadrature.weights,
        quadrature.zeta,
        quadrature.q,
        quadrature.target_boundary_clearance,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0.0

    z = quadrature.points[:, 2]
    r = quadrature.points[:, 0]
    radius = np.interp(z, [0.0, 0.5, 2.0], [0.0, 1.0, 1.0])
    assert np.all((z > 0.0) & (z < 2.0))
    assert np.all(r < radius)
    np.testing.assert_allclose(quadrature.zeta, z / 2.0)
    np.testing.assert_allclose(quadrature.q, (r / radius) ** 2)
    assert np.all(quadrature.target_boundary_clearance > 0.0)
    assert quadrature.minimum_target_boundary_clearance == np.min(
        quadrature.target_boundary_clearance
    )
    assert quadrature.normalized_minimum_target_boundary_clearance > 0.0


@pytest.mark.parametrize(
    "name", ["z_panels", "z_order", "radial_panels", "radial_order"]
)
@pytest.mark.parametrize("bad_value", [0, -1, 1.0, True, np.int64(0)])
def test_quadrature_rejects_invalid_orders(name: str, bad_value: object) -> None:
    arguments = {
        "z_panels": 2,
        "z_order": 2,
        "radial_panels": 2,
        "radial_order": 2,
        name: bad_value,
    }
    with pytest.raises(ValueError, match="integer >= 1"):
        axisymmetric_volume_quadrature([[0.0, 1.0], [2.0, 1.0]], **arguments)


def test_quadrature_constructor_rejects_invalid_arrays() -> None:
    profile = [[0.0, 1.0], [2.0, 1.0]]
    with pytest.raises(ValueError, match="points must have shape"):
        AxisymmetricVolumeQuadrature(
            profile, np.zeros((1, 3)), [1.0], 1, 2, 1, 4
        )
    with pytest.raises(ValueError, match="positive"):
        AxisymmetricVolumeQuadrature(
            profile, np.zeros((8, 3)), np.zeros(8), 1, 2, 1, 4
        )
    points = np.zeros((8, 3))
    points[:, 1] = 1.0
    with pytest.raises(ValueError, match="phi=0"):
        AxisymmetricVolumeQuadrature(
            profile, points, np.ones(8), 1, 2, 1, 4
        )
    points = np.tile([-0.1, 0.0, 1.0], (8, 1))
    with pytest.raises(ValueError, match="strictly inside"):
        AxisymmetricVolumeQuadrature(
            profile, points, np.ones(8), 1, 2, 1, 4
        )


def test_quadrature_scale_law() -> None:
    profile = np.array([[0.0, 0.3], [0.4, 1.1], [1.7, 0.8]])
    scale = 3.7
    original = axisymmetric_volume_quadrature(
        profile, z_panels=5, z_order=3, radial_panels=4, radial_order=2
    )
    scaled = axisymmetric_volume_quadrature(
        scale * profile,
        z_panels=5,
        z_order=3,
        radial_panels=4,
        radial_order=2,
    )

    np.testing.assert_allclose(scaled.points, scale * original.points, rtol=2e-15)
    np.testing.assert_allclose(
        scaled.weights, scale**3 * original.weights, rtol=3e-15
    )
    assert scaled.volume == pytest.approx(scale**3 * original.volume, rel=3e-15)
    assert target_profile_volume(scale * profile) == pytest.approx(
        scale**3 * target_profile_volume(profile), rel=3e-15
    )
    np.testing.assert_allclose(scaled.zeta, original.zeta, rtol=2e-15)
    np.testing.assert_allclose(scaled.q, original.q, rtol=2e-15)
    np.testing.assert_allclose(
        scaled.target_boundary_clearance,
        scale * original.target_boundary_clearance,
        rtol=1e-14,
    )


@pytest.mark.parametrize(
    "profiles",
    [
        (
            np.array([[0.0, 1.0], [2.0, 1.0]]),
            np.column_stack((np.linspace(0.0, 2.0, 17), np.ones(17))),
        ),
        (
            np.array([[0.0, 0.0], [2.0, 1.0]]),
            np.column_stack(
                (np.linspace(0.0, 2.0, 17), np.linspace(0.0, 1.0, 17))
            ),
        ),
    ],
    ids=["cylinder", "cone"],
)
def test_redundant_collinear_profile_points_do_not_change_sampling_or_statistics(
    profiles: tuple[np.ndarray, np.ndarray],
) -> None:
    simple, redundant = profiles
    settings = {
        "z_panels": 3,
        "z_order": 2,
        "radial_panels": 3,
        "radial_order": 2,
    }
    simple_quadrature = axisymmetric_volume_quadrature(simple, **settings)
    redundant_quadrature = axisymmetric_volume_quadrature(redundant, **settings)

    assert simple_quadrature.n_points == redundant_quadrature.n_points == 36
    np.testing.assert_allclose(
        redundant_quadrature.points, simple_quadrature.points, rtol=2e-15
    )
    np.testing.assert_allclose(
        redundant_quadrature.weights, simple_quadrature.weights, rtol=3e-15
    )
    assert redundant_quadrature.volume == pytest.approx(
        simple_quadrature.volume, rel=3e-15
    )

    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(simple, n_azimuth=24)
    )
    simple_sample = evaluate_axisymmetric_volume_field(
        solver, simple_quadrature, [0.0, 0.0, 1.0]
    )
    redundant_sample = evaluate_axisymmetric_volume_field(
        solver, redundant_quadrature, [0.0, 0.0, 1.0]
    )
    np.testing.assert_allclose(
        redundant_sample.H_demag, simple_sample.H_demag, rtol=3e-14, atol=3e-14
    )
    simple_statistics = axisymmetric_volume_statistics(simple_sample)
    redundant_statistics = axisymmetric_volume_statistics(redundant_sample)
    for name in ("mean", "std", "rms", "mean_abs", "p05", "p50", "p95"):
        assert getattr(redundant_statistics, name) == pytest.approx(
            getattr(simple_statistics, name),
            rel=5e-14,
            abs=5e-14,
        )


def test_hemisphere_profile_resolution_does_not_change_sample_count() -> None:
    quadratures = [
        axisymmetric_volume_quadrature(
            hemispherical_bottom_profile(1.0, 1.0, n_bottom=n_bottom),
            z_panels=5,
            z_order=2,
            radial_panels=4,
            radial_order=3,
        )
        for n_bottom in (8, 16, 32)
    ]

    assert {quadrature.n_points for quadrature in quadratures} == {120}
    assert not np.array_equal(quadratures[0].points, quadratures[-1].points)
    assert (
        quadratures[0].target_profile_volume
        < quadratures[-1].target_profile_volume
    )


def test_transformed_polynomial_integrals_have_expected_gauss_exactness() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    quadrature = axisymmetric_volume_quadrature(
        profile, z_panels=3, z_order=2, radial_panels=4, radial_order=2
    )
    z = quadrature.points[:, 2]
    q = quadrature.q
    cases = (
        (np.ones_like(z), 2.0 * np.pi),
        (z, 2.0 * np.pi),
        (z**2, 8.0 * np.pi / 3.0),
        (q, np.pi),
        (q**2, 2.0 * np.pi / 3.0),
        (z * q, np.pi),
    )

    for values, exact_integral in cases:
        assert np.sum(quadrature.weights * values) == pytest.approx(
            exact_integral, rel=3e-15, abs=3e-15
        )


def test_uniform_q_distribution_moments_and_quantiles_refine() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    coarse = axisymmetric_volume_quadrature(
        profile, z_panels=1, z_order=1, radial_panels=1, radial_order=2
    )
    fine = axisymmetric_volume_quadrature(
        profile, z_panels=1, z_order=1, radial_panels=32, radial_order=2
    )
    coarse_stats = WeightedScalarStatistics(coarse.q, coarse.weights)
    fine_stats = WeightedScalarStatistics(fine.q, fine.weights)

    for statistics in (coarse_stats, fine_stats):
        assert statistics.mean == pytest.approx(0.5, abs=2e-15)
        assert statistics.std == pytest.approx(1.0 / np.sqrt(12.0), abs=2e-15)
    coarse_error = max(
        abs(coarse_stats.p05 - 0.05),
        abs(coarse_stats.p50 - 0.50),
        abs(coarse_stats.p95 - 0.95),
    )
    fine_error = max(
        abs(fine_stats.p05 - 0.05),
        abs(fine_stats.p50 - 0.50),
        abs(fine_stats.p95 - 0.95),
    )
    assert fine_error < 0.02
    assert fine_error < coarse_error


@pytest.mark.parametrize("threshold", [0.2, 0.37])
def test_uniform_q_sign_fractions_refine(threshold: float) -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    coarse = axisymmetric_volume_quadrature(
        profile, z_panels=1, z_order=1, radial_panels=1, radial_order=2
    )
    fine = axisymmetric_volume_quadrature(
        profile, z_panels=1, z_order=1, radial_panels=64, radial_order=2
    )
    coarse_stats = WeightedScalarStatistics(coarse.q - threshold, coarse.weights)
    fine_stats = WeightedScalarStatistics(fine.q - threshold, fine.weights)

    assert abs(fine_stats.positive_fraction - (1.0 - threshold)) < 0.01
    assert abs(fine_stats.negative_fraction - threshold) < 0.01
    assert abs(fine_stats.positive_fraction - (1.0 - threshold)) < abs(
        coarse_stats.positive_fraction - (1.0 - threshold)
    )


def test_target_clearance_matches_cylinder_boundary_and_is_not_mesh_clearance() -> None:
    quadrature = axisymmetric_volume_quadrature(
        [[0.0, 1.0], [2.0, 1.0]],
        z_panels=2,
        z_order=2,
        radial_panels=2,
        radial_order=2,
    )
    z = quadrature.points[:, 2]
    r = quadrature.points[:, 0]
    expected = np.minimum.reduce((z, 2.0 - z, 1.0 - r))

    np.testing.assert_allclose(quadrature.target_boundary_clearance, expected)
    assert quadrature.normalized_minimum_target_boundary_clearance == pytest.approx(
        np.min(expected)
    )


def test_fixed_and_adaptive_cylinder_fields_are_separated_from_volume_rule() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    quadrature = axisymmetric_volume_quadrature(
        profile,
        z_panels=1,
        z_order=4,
        radial_panels=1,
        radial_order=8,
    )
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    fixed = TriangleQuadratureSolver(mesh)
    fixed_hz = fixed.demagnetizing_field(
        quadrature.points, [0.0, 0.0, 1.0]
    )[:, 2]
    exact_hz = _exact_polygon_cylinder_hz(mesh, quadrature.points)
    fixed_error = np.abs(fixed_hz - exact_hz)
    selected = np.array([np.argmin(fixed_error), np.argmax(fixed_error)])
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-5, atol=1e-9, max_depth=12
    )
    adaptive_hz = adaptive.demagnetizing_field(
        quadrature.points[selected], [0.0, 0.0, 1.0]
    )[:, 2]

    assert np.min(fixed_error) < 2e-5
    assert np.max(fixed_error) > 1e-2
    np.testing.assert_allclose(
        adaptive_hz, exact_hz[selected], rtol=0.0, atol=2e-7
    )


def test_volume_field_sample_properties_and_defensive_copying() -> None:
    quadrature = axisymmetric_volume_quadrature([[0.0, 1.0], [2.0, 1.0]])
    magnetization = np.array([0.0, 0.0, 2.0])
    field = np.column_stack(
        (
            np.linspace(0.0, 0.1, quadrature.n_points),
            np.zeros(quadrature.n_points),
            np.full(quadrature.n_points, -0.5),
        )
    )
    sample = AxisymmetricVolumeFieldSample(quadrature, magnetization, field)
    magnetization[:] = 9.0
    field[:] = 9.0

    np.testing.assert_array_equal(sample.magnetization, [0.0, 0.0, 2.0])
    np.testing.assert_allclose(sample.H_z, -0.5)
    np.testing.assert_allclose(sample.N_parallel, 0.25)
    np.testing.assert_allclose(sample.x_parallel, 1.0 / 12.0)
    np.testing.assert_array_equal(sample.H_r, sample.H_demag[:, 0])
    np.testing.assert_array_equal(sample.H_phi, sample.H_demag[:, 1])
    np.testing.assert_array_equal(sample.B_DDF_r, sample.B_DDF[:, 0])
    np.testing.assert_array_equal(sample.B_DDF_phi, sample.B_DDF[:, 1])
    np.testing.assert_array_equal(sample.B_DDF_z, sample.B_DDF[:, 2])
    assert not sample.magnetization.flags.writeable
    assert not sample.H_demag.flags.writeable
    assert not sample.B_DDF.flags.writeable
    assert not sample.N_parallel.flags.writeable
    assert not sample.x_parallel.flags.writeable


def test_evaluator_requires_axial_m_and_preserves_solver_failures() -> None:
    quadrature = axisymmetric_volume_quadrature([[0.0, 1.0], [2.0, 1.0]])
    solver = _LinearMockSolver()

    evaluate_axisymmetric_volume_field(solver, quadrature, [1.0e-13, 0.0, 1.0])
    assert solver.call_count == 1
    with pytest.raises(ValueError, match="numerically axial"):
        evaluate_axisymmetric_volume_field(solver, quadrature, [1.0e-11, 0.0, 1.0])
    assert solver.call_count == 1

    class FailingSolver:
        def demagnetizing_field(self, points: object, magnetization: object) -> None:
            raise RuntimeError("deliberate solver failure")

    with pytest.raises(RuntimeError, match="deliberate solver failure"):
        evaluate_axisymmetric_volume_field(
            FailingSolver(), quadrature, [0.0, 0.0, 1.0]
        )


@pytest.mark.parametrize(
    "magnetization",
    [[0.0, 0.0], [0.0, 0.0, np.nan], [0.0, 0.0, np.inf]],
)
def test_evaluator_rejects_invalid_magnetization(magnetization: object) -> None:
    quadrature = axisymmetric_volume_quadrature([[0.0, 1.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        evaluate_axisymmetric_volume_field(
            _LinearMockSolver(), quadrature, magnetization
        )


def test_zero_magnetization_field_is_defined_but_geometry_factors_are_not() -> None:
    quadrature = axisymmetric_volume_quadrature([[0.0, 1.0], [2.0, 1.0]])
    sample = evaluate_axisymmetric_volume_field(
        _LinearMockSolver(), quadrature, [0.0, 0.0, 0.0]
    )

    np.testing.assert_array_equal(sample.H_demag, 0.0)
    np.testing.assert_array_equal(sample.B_DDF, 0.0)
    with pytest.raises(ValueError, match="undefined"):
        _ = sample.N_parallel
    with pytest.raises(ValueError, match="undefined"):
        _ = sample.x_parallel


def test_real_solver_magnetization_scaling() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    quadrature = axisymmetric_volume_quadrature(profile)
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=24)
    )
    sample = evaluate_axisymmetric_volume_field(
        solver, quadrature, [0.0, 0.0, 1.0]
    )
    doubled = evaluate_axisymmetric_volume_field(
        solver, quadrature, [0.0, 0.0, 2.0]
    )
    reversed_sample = evaluate_axisymmetric_volume_field(
        solver, quadrature, [0.0, 0.0, -1.0]
    )

    np.testing.assert_allclose(doubled.H_demag, 2.0 * sample.H_demag)
    np.testing.assert_allclose(reversed_sample.H_demag, -sample.H_demag)
    np.testing.assert_allclose(doubled.B_DDF, 2.0 * sample.B_DDF)
    np.testing.assert_allclose(reversed_sample.B_DDF, -sample.B_DDF)
    np.testing.assert_allclose(doubled.N_parallel, sample.N_parallel)
    np.testing.assert_allclose(reversed_sample.N_parallel, sample.N_parallel)
    np.testing.assert_allclose(doubled.x_parallel, sample.x_parallel)
    np.testing.assert_allclose(reversed_sample.x_parallel, sample.x_parallel)


def test_weighted_statistics_known_unequal_weight_case() -> None:
    values = np.array([-2.0, 0.0, 3.0])
    weights = np.array([1.0, 2.0, 7.0])
    statistics = WeightedScalarStatistics(values, weights)

    assert statistics.total_weight == 10.0
    assert statistics.mean == pytest.approx(1.9)
    assert statistics.std == pytest.approx(np.sqrt(3.09))
    assert statistics.rms == pytest.approx(np.sqrt(6.7))
    assert statistics.mean_abs == pytest.approx(2.3)
    assert statistics.minimum == -2.0
    assert statistics.maximum == 3.0
    assert statistics.p05 == -2.0
    assert statistics.p50 == 3.0
    assert statistics.p95 == 3.0
    assert statistics.p95_minus_p05 == 5.0
    assert statistics.positive_fraction == pytest.approx(0.7)
    assert statistics.negative_fraction == pytest.approx(0.1)
    assert statistics.zero_fraction == pytest.approx(0.2)


def test_large_single_weight_dominates_weighted_results() -> None:
    statistics = WeightedScalarStatistics([0.0, 10.0, 20.0], [1.0, 100.0, 1.0])

    assert statistics.mean == pytest.approx(10.0)
    assert statistics.p05 == 10.0
    assert statistics.p50 == 10.0
    assert statistics.p95 == 10.0
    assert statistics.std < np.std([0.0, 10.0, 20.0])


def test_weighted_cdf_sort_duplicates_quantiles_and_read_only_arrays() -> None:
    cdf = weighted_cdf([2.0, -1.0, 2.0, 0.0], [1.0, 2.0, 3.0, 4.0])

    np.testing.assert_array_equal(cdf.sorted_values, [-1.0, 0.0, 2.0, 2.0])
    np.testing.assert_allclose(
        cdf.cumulative_volume_fraction, [0.2, 0.6, 0.7, 1.0]
    )
    assert np.all(np.diff(cdf.sorted_values) >= 0.0)
    assert np.all(np.diff(cdf.cumulative_volume_fraction) > 0.0)
    assert cdf.cumulative_volume_fraction[-1] == 1.0
    assert cdf.quantile(0.0) == -1.0
    assert cdf.quantile(0.2) == -1.0
    assert cdf.quantile(0.2000001) == 0.0
    assert cdf.quantile(0.95) == 2.0
    assert not cdf.sorted_values.flags.writeable
    assert not cdf.cumulative_volume_fraction.flags.writeable


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ([1.0, 2.0], [1.0]),
        ([[1.0, 2.0]], [[1.0, 2.0]]),
        ([1.0, np.nan], [1.0, 1.0]),
        ([1.0, np.inf], [1.0, 1.0]),
        ([1.0, 2.0], [1.0, np.nan]),
        ([1.0, 2.0], [1.0, np.inf]),
        ([1.0, 2.0], [1.0, -1.0]),
        ([1.0, 2.0], [1.0, 0.0]),
        ([], []),
    ],
)
def test_weighted_statistics_reject_invalid_data(
    values: object, weights: object
) -> None:
    with pytest.raises(ValueError):
        WeightedScalarStatistics(values, weights)
    with pytest.raises(ValueError):
        weighted_cdf(values, weights)


def test_volume_statistics_uses_quadrature_weights_for_supported_quantities() -> None:
    profile = [[0.0, 0.5], [0.5, 1.0], [2.0, 1.0]]
    quadrature = axisymmetric_volume_quadrature(profile)
    sample = evaluate_axisymmetric_volume_field(
        _LinearMockSolver(), quadrature, [0.0, 0.0, 1.0]
    )

    for quantity in (
        "x_parallel",
        "N_parallel",
        "H_r",
        "H_phi",
        "H_z",
        "B_DDF_r",
        "B_DDF_phi",
        "B_DDF_z",
    ):
        statistics = axisymmetric_volume_statistics(sample, quantity)
        direct = WeightedScalarStatistics(
            getattr(sample, quantity), quadrature.weights
        )
        assert statistics == direct
        assert statistics.total_weight == quadrature.volume

    assert axisymmetric_volume_statistics(sample) == axisymmetric_volume_statistics(
        sample, "x_parallel"
    )
    with pytest.raises(ValueError, match="quantity must be one of"):
        axisymmetric_volume_statistics(sample, "not-a-quantity")


def test_cylinder_volume_weighted_x_statistics_are_consistent() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    quadrature = axisymmetric_volume_quadrature(profile, z_order=2, radial_order=4)
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=32)
    )
    sample = evaluate_axisymmetric_volume_field(
        solver, quadrature, [0.0, 0.0, 1.0]
    )
    statistics = axisymmetric_volume_statistics(sample)

    assert np.all(np.isfinite(sample.x_parallel))
    assert statistics.minimum <= statistics.mean <= statistics.maximum
    assert statistics.p05 <= statistics.p50 <= statistics.p95
    assert statistics.std >= 0.0
    assert statistics.rms >= abs(statistics.mean)
    assert (
        statistics.positive_fraction
        + statistics.negative_fraction
        + statistics.zero_fraction
        == pytest.approx(1.0)
    )


def test_geometry_factors_and_weighted_statistics_are_scale_invariant() -> None:
    scale = 3.7
    profile = np.array([[0.0, 0.3], [0.4, 1.1], [1.7, 0.8]])
    scaled_profile = scale * profile
    quadrature = axisymmetric_volume_quadrature(profile)
    scaled_quadrature = axisymmetric_volume_quadrature(scaled_profile)
    x = quadrature.q + quadrature.zeta**2
    scaled_x = scaled_quadrature.q + scaled_quadrature.zeta**2
    field = np.zeros((quadrature.n_points, 3))
    scaled_field = np.zeros((scaled_quadrature.n_points, 3))
    field[:, 2] = x - 1.0 / 3.0
    scaled_field[:, 2] = scaled_x - 1.0 / 3.0
    sample = AxisymmetricVolumeFieldSample(
        quadrature, [0.0, 0.0, 1.0], field
    )
    scaled_sample = AxisymmetricVolumeFieldSample(
        scaled_quadrature, [0.0, 0.0, 1.0], scaled_field
    )

    np.testing.assert_allclose(
        scaled_sample.x_parallel, sample.x_parallel, rtol=2.0e-13, atol=2.0e-14
    )
    np.testing.assert_allclose(
        scaled_sample.N_parallel, sample.N_parallel, rtol=2.0e-13, atol=2.0e-14
    )
    original = axisymmetric_volume_statistics(sample)
    scaled = axisymmetric_volume_statistics(scaled_sample)
    for name in (
        "mean",
        "std",
        "rms",
        "mean_abs",
        "p05",
        "p50",
        "p95",
        "positive_fraction",
        "negative_fraction",
        "zero_fraction",
    ):
        assert getattr(scaled, name) == pytest.approx(
            getattr(original, name), rel=2.0e-13, abs=2.0e-14
        )
    assert scaled_quadrature.volume == pytest.approx(
        scale**3 * quadrature.volume, rel=3.0e-15
    )
