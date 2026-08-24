"""Validation of analytical constant-triangle surface integration."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from demag3d import (
    AxisymmetricVolumeFieldSample,
    axisymmetric_grid_from_profile,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    evaluate_axisymmetric_field_map,
    evaluate_axisymmetric_volume_field,
)
from demag3d.geometry import (
    TriangleMesh,
    spherical_cap_bottom_profile,
    triangulated_sphere,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    AnalyticTriangleSolver,
    TriangleQuadratureSolver,
    analytic_triangle_field_integral,
)
from demag3d.solvers.surface import _edge_line_integral


TRIANGLE = np.array(
    [[-0.7, -0.2, 0.0], [0.8, -0.1, 0.0], [-0.15, 0.9, 0.0]]
)
NORMAL = np.array([0.0, 0.0, 1.0])


def _signed_solid_angle(vertices: np.ndarray, point: np.ndarray) -> float:
    """Independent S4 signed-solid-angle reference (vertex minus point)."""

    a, b, c = vertices - point
    numerator = np.dot(a, np.cross(b, c))
    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
        + np.dot(a, b) * np.linalg.norm(c)
        + np.dot(b, c) * np.linalg.norm(a)
        + np.dot(c, a) * np.linalg.norm(b)
    )
    return float(2.0 * np.arctan2(numerator, denominator))


def _adaptive_triangle_integral(
    triangle: np.ndarray, points: np.ndarray
) -> np.ndarray:
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    normal /= np.linalg.norm(normal)
    mesh = TriangleMesh(triangle, [[0, 1, 2]])
    field = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=2.0e-9, atol=1.0e-12, max_depth=16
    ).demagnetizing_field(points, normal)
    return 4.0 * np.pi * field


def _exact_polygon_cylinder_hz(
    mesh: TriangleMesh, points: np.ndarray
) -> np.ndarray:
    values = np.zeros(len(points))
    for point_index, point in enumerate(points):
        for face, normal in zip(mesh.faces, mesh.face_normals):
            if normal[2] == 0.0:
                continue
            values[point_index] -= _signed_solid_angle(
                mesh.vertices[face], point
            ) / (4.0 * np.pi)
    return values


def test_signed_solid_angle_normal_component_above_below_and_far() -> None:
    points = np.array(
        [[0.1, 0.05, 0.7], [0.1, 0.05, -0.7], [0.1, 0.05, 20.0], [0.1, 0.05, 1e-4]]
    )
    integrals = analytic_triangle_field_integral(TRIANGLE, points)
    angles = np.array([_signed_solid_angle(TRIANGLE, point) for point in points])

    assert angles[0] < 0.0
    assert angles[1] > 0.0
    np.testing.assert_allclose(integrals @ NORMAL, -angles, rtol=2e-13, atol=2e-15)


def test_far_field_has_correct_sign_direction_and_converges() -> None:
    area = np.linalg.norm(
        np.cross(TRIANGLE[1] - TRIANGLE[0], TRIANGLE[2] - TRIANGLE[0])
    ) / 2.0
    centroid = np.mean(TRIANGLE, axis=0)
    directions = np.array(
        [
            [0.4, -0.3, 0.8660254037844386],
            [-0.6, 0.2, -0.7745966692414834],
            [0.9759000729485331, 0.1951800145897066, 0.0975900072948533],
        ]
    )
    for direction in directions:
        errors = []
        for distance in (8.0, 16.0, 32.0):
            point = centroid + distance * direction
            exact = analytic_triangle_field_integral(TRIANGLE, point)
            displacement = point - centroid
            leading = area * displacement / np.linalg.norm(displacement) ** 3
            errors.append(
                np.linalg.norm(exact - leading) / np.linalg.norm(leading)
            )
            assert np.dot(exact, displacement) > 0.0
        assert errors[1] < 0.55 * errors[0]
        assert errors[2] < 0.55 * errors[1]


@pytest.mark.parametrize(
    "point",
    [
        [0.2, 0.1, 0.8],
        [-0.3, 0.25, -0.2],
        [0.2, 0.1, 0.01],
        [0.05, -0.145, 0.002],
        [-0.699, -0.199, 0.002],
    ],
    ids=["far", "below", "near-plane", "near-edge", "near-vertex"],
)
def test_full_integral_matches_strict_adaptive_reference(point: list[float]) -> None:
    point_array = np.asarray(point)
    analytical = analytic_triangle_field_integral(TRIANGLE, point_array)
    adaptive = _adaptive_triangle_integral(TRIANGLE, point_array)
    np.testing.assert_allclose(analytical, adaptive, rtol=3e-8, atol=3e-10)


def test_coplanar_exterior_and_collinear_edge_extension_are_finite() -> None:
    points = np.array([[1.4, 0.2, 0.0], [1.55, -0.05, 0.0]])
    analytical = analytic_triangle_field_integral(TRIANGLE, points)
    adaptive = _adaptive_triangle_integral(TRIANGLE, points)
    assert np.all(np.isfinite(analytical))
    np.testing.assert_allclose(analytical, adaptive, rtol=2e-8, atol=2e-10)


def test_edge_integral_is_symmetric_under_endpoint_exchange() -> None:
    length = np.array([1.5033296378372907])
    clearances = np.array([1e-3, 1e-6, 1e-9, 1e-12, 1e-14])
    starts = []
    ends = []
    distances = []
    for clearance in clearances:
        local = clearance * length[0]
        starts.extend(
            [
                0.5 * length[0],
                local,
                length[0] - local,
                -local,
                length[0] + local,
            ]
        )
        ends.extend(
            [
                0.5 * length[0],
                length[0] - local,
                local,
                length[0] + local,
                -local,
            ]
        )
        distances.extend([local] * 5)

    start_coordinates = np.asarray(starts)
    end_coordinates = np.asarray(ends)
    perpendicular_distances = np.asarray(distances)
    forward = _edge_line_integral(
        start_coordinates,
        end_coordinates,
        perpendicular_distances,
        length,
    )
    reverse = _edge_line_integral(
        end_coordinates,
        start_coordinates,
        perpendicular_distances,
        length,
    )
    np.testing.assert_array_equal(reverse, forward)


def test_collinear_exterior_edge_integral_is_finite_from_both_ends() -> None:
    length = np.array([1.5033296378372907])
    offsets = np.array([1e-14, 1e-9, 1e-3, 1.0, 10.0, 1e12])
    zeros = np.zeros_like(offsets)
    before_start = _edge_line_integral(
        -offsets, length + offsets, zeros, length
    )
    after_end = _edge_line_integral(
        length + offsets, -offsets, zeros, length
    )
    exact = np.log1p(length / offsets)
    np.testing.assert_array_equal(after_end, before_start)
    np.testing.assert_allclose(before_start, exact, rtol=2e-16, atol=0.0)


def test_triangle_integral_is_winding_invariant_near_vertex_across_scales() -> None:
    direction = np.array([1.0, -2.0, 1.0])
    for scale in (1e-6, 1.0, 1e6):
        triangle = scale * TRIANGLE
        reverse = triangle[[0, 2, 1]]
        points = np.array(
            [
                triangle[0] + scale * clearance * direction
                for clearance in (1e-6, 1e-9, 1e-12, 1e-14)
            ]
        )
        forward_integral = analytic_triangle_field_integral(triangle, points)
        reverse_integral = analytic_triangle_field_integral(reverse, points)
        np.testing.assert_allclose(
            reverse_integral, forward_integral, rtol=3e-15, atol=5e-15
        )


def test_triangle_integral_is_winding_invariant_at_ordinary_points() -> None:
    points = np.array(
        [
            [0.2, 0.1, 0.8],
            [-0.3, 0.25, -0.2],
            [0.2, 0.1, 0.01],
            [0.05, -0.145, 0.002],
            [1.4, 0.2, 0.0],
        ]
    )
    forward = analytic_triangle_field_integral(TRIANGLE, points)
    reverse = analytic_triangle_field_integral(TRIANGLE[[0, 2, 1]], points)
    np.testing.assert_allclose(reverse, forward, rtol=3e-15, atol=3e-15)


@pytest.mark.parametrize(
    "point",
    [
        np.mean(TRIANGLE, axis=0),
        (TRIANGLE[0] + TRIANGLE[1]) / 2.0,
        TRIANGLE[2],
    ],
    ids=["face-interior", "edge", "vertex"],
)
def test_exact_source_triangle_points_raise(point: np.ndarray) -> None:
    with pytest.raises(ValueError, match="exactly on a source triangle"):
        analytic_triangle_field_integral(TRIANGLE, point)


def test_random_rigid_transform_and_scale_stress_against_adaptive() -> None:
    rng = np.random.default_rng(84371)
    max_relative_error = 0.0
    for scale, clearance in ((0.2, 0.2), (1.0, 0.03), (4.0, 0.004)):
        matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(matrix) < 0.0:
            matrix[:, 0] *= -1.0
        translation = rng.uniform(-2.0, 2.0, size=3)
        triangle = scale * (TRIANGLE @ matrix.T) + translation
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        tangent = (triangle[1] - triangle[0]) / np.linalg.norm(
            triangle[1] - triangle[0]
        )
        base = 0.72 * triangle[0] + 0.27 * triangle[1] + 0.01 * triangle[2]
        points = np.array(
            [
                base + scale * clearance * normal,
                base - scale * clearance * normal,
                triangle[2] + scale * clearance * (normal + 0.4 * tangent),
            ]
        )
        analytical = analytic_triangle_field_integral(triangle, points)
        adaptive = _adaptive_triangle_integral(triangle, points)
        absolute = np.linalg.norm(analytical - adaptive, axis=1)
        relative = absolute / np.linalg.norm(analytical, axis=1)
        max_relative_error = max(max_relative_error, float(np.max(relative)))
    assert max_relative_error < 8e-8


def test_low_level_validation_and_shapes() -> None:
    assert analytic_triangle_field_integral(TRIANGLE, [0.0, 0.0, 1.0]).shape == (3,)
    assert analytic_triangle_field_integral(TRIANGLE, [[0.0, 0.0, 1.0]]).shape == (1, 3)
    with pytest.raises(ValueError, match="shape"):
        analytic_triangle_field_integral(np.zeros((2, 3)), [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="nondegenerate"):
        analytic_triangle_field_integral(np.zeros((3, 3)), [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        analytic_triangle_field_integral(TRIANGLE, [0.0, np.nan, 1.0])


def test_solver_linearity_zero_charge_shortcut_alias_and_immutability() -> None:
    mesh = TriangleMesh(TRIANGLE, [[0, 1, 2]])
    solver = AnalyticTriangleSolver(mesh, chunk_size=2)
    points = np.array([[0.2, 0.1, 0.03], [-0.1, 0.3, -0.2]])
    field = solver.demagnetizing_field(points, NORMAL)
    np.testing.assert_allclose(
        solver.demagnetizing_field(points, 2.0 * NORMAL), 2.0 * field
    )
    np.testing.assert_allclose(solver.demag_field(points, -NORMAL), -field)
    np.testing.assert_array_equal(solver.demagnetizing_field(points, np.zeros(3)), 0.0)
    np.testing.assert_array_equal(
        solver.demagnetizing_field(points, [1.0, 0.0, 0.0]), 0.0
    )
    assert not solver._triangles.flags.writeable
    assert not solver._normals.flags.writeable
    with pytest.raises(FrozenInstanceError):
        solver.chunk_size = 4


def test_closed_mesh_magnetization_scaling_and_zero_charge_wall_skip() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=16)
    solver = AnalyticTriangleSolver(mesh)
    point = np.array([0.35, 0.0, 0.2])
    field = solver.demagnetizing_field(point, NORMAL)
    np.testing.assert_allclose(
        solver.demagnetizing_field(point, 2.0 * NORMAL), 2.0 * field
    )
    np.testing.assert_allclose(solver.demagnetizing_field(point, -NORMAL), -field)
    np.testing.assert_array_equal(solver.demagnetizing_field(point, np.zeros(3)), 0.0)

    side_face_index = int(np.flatnonzero(mesh.face_normals[:, 2] == 0.0)[0])
    side_point = np.mean(mesh.vertices[mesh.faces[side_face_index]], axis=0)
    axial_field = solver.demagnetizing_field(side_point, NORMAL)
    assert np.all(np.isfinite(axial_field))
    with pytest.raises(ValueError, match="source triangle"):
        solver.demagnetizing_field(side_point, mesh.face_normals[side_face_index])


def test_polygon_cylinder_matches_independent_solid_angle_reference() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.75],
            [0.45, 0.0, -0.35],
            [0.94, 0.0, 0.2],
            [0.96, 0.0, 0.96],
        ]
    )
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(points, NORMAL)
    exact_hz = _exact_polygon_cylinder_hz(mesh, points)
    np.testing.assert_allclose(analytical[:, 2], exact_hz, rtol=2e-13, atol=3e-15)
    assert np.max(np.abs(analytical[:, 1])) < 2e-15


def test_cylinder_volume_statistics_and_study_api_match_polygon_reference() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    quadrature = axisymmetric_volume_quadrature(
        profile, z_panels=4, z_order=2, radial_panels=4, radial_order=2
    )
    sample = evaluate_axisymmetric_volume_field(
        AnalyticTriangleSolver(mesh), quadrature, NORMAL
    )
    exact_field = np.zeros_like(sample.H_demag)
    exact_field[:, 2] = _exact_polygon_cylinder_hz(mesh, quadrature.points)
    exact_sample = AxisymmetricVolumeFieldSample(quadrature, NORMAL, exact_field)
    analytical_statistics = axisymmetric_volume_statistics(sample)
    exact_statistics = axisymmetric_volume_statistics(exact_sample)
    for name in (
        "mean", "std", "rms", "mean_abs", "p05", "p50", "p95",
        "positive_fraction", "negative_fraction",
    ):
        assert getattr(analytical_statistics, name) == pytest.approx(
            getattr(exact_statistics, name), abs=3e-14
        )


def test_conical_reactor_selected_points_match_adaptive() -> None:
    profile = np.array([[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=16)
    points = np.array(
        [[0.0, 0.0, 0.25], [0.25, 0.0, 0.4], [0.5, 0.0, 1.4], [0.93, 0.0, 1.85]]
    )
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(points, NORMAL)
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=2e-7, atol=2e-10, max_depth=12
    ).demagnetizing_field(points, NORMAL)
    np.testing.assert_allclose(analytical, adaptive, rtol=3e-6, atol=3e-8)


@pytest.mark.parametrize("cap_depth", [0.1, 0.5, 1.0])
def test_spherical_cap_selected_points_match_adaptive(cap_depth: float) -> None:
    profile = spherical_cap_bottom_profile(
        1.0, cap_depth, cylinder_height=1.0, n_bottom=6
    )
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=16)
    points = np.array(
        [[0.0, 0.0, 0.55 * cap_depth], [0.45, 0.0, cap_depth + 0.45]]
    )
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(points, NORMAL)
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=3e-7, atol=2e-10, max_depth=12
    ).demagnetizing_field(points, NORMAL)
    np.testing.assert_allclose(analytical, adaptive, rtol=4e-6, atol=4e-8)


def test_closed_surface_symmetry_sphere_and_scale_invariance() -> None:
    sphere = triangulated_sphere(1.0, subdivisions=2)
    center = AnalyticTriangleSolver(sphere).demagnetizing_field(np.zeros(3), NORMAL)
    np.testing.assert_allclose(center, -NORMAL / 3.0, atol=3e-15)

    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    points = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.3]])
    base = AnalyticTriangleSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=24)
    ).demagnetizing_field(points, NORMAL)
    scale = 3.7
    scaled = AnalyticTriangleSolver(
        triangulated_surface_of_revolution(scale * profile, n_azimuth=24)
    ).demagnetizing_field(scale * points, NORMAL)
    np.testing.assert_allclose(scaled, base, rtol=2e-13, atol=2e-14)
    assert np.max(np.abs(base[:, 1])) < 2e-15
    assert np.max(np.abs(base[0, :2])) < 2e-15


def test_fieldmap_api_accepts_analytic_solver() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    grid = axisymmetric_grid_from_profile(profile, n_r=3, n_z=4)
    solver = AnalyticTriangleSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=16)
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, NORMAL)
    assert np.all(np.isfinite(field_map.H_demag[grid.valid_mask]))
    expected = solver.demagnetizing_field([0.0, 0.0, grid.z[1]], NORMAL)
    np.testing.assert_array_equal(field_map.H_demag[1, 0], expected)


def test_solver_rejects_invalid_configuration_and_inputs() -> None:
    mesh = TriangleMesh(TRIANGLE, [[0, 1, 2]])
    empty = TriangleMesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))
    with pytest.raises(TypeError, match="TriangleMesh"):
        AnalyticTriangleSolver(object())
    with pytest.raises(ValueError, match="at least one"):
        AnalyticTriangleSolver(empty)
    for chunk_size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="chunk_size"):
            AnalyticTriangleSolver(mesh, chunk_size=chunk_size)
    solver = AnalyticTriangleSolver(mesh)
    with pytest.raises(ValueError, match="magnetization"):
        solver.demagnetizing_field([0.0, 0.0, 1.0], [0.0, np.inf, 1.0])
    with pytest.raises(ValueError, match="points"):
        solver.demagnetizing_field(np.zeros((2, 2)), NORMAL)


def test_fixed_quadrature_is_not_a_near_surface_substitute() -> None:
    mesh = TriangleMesh(TRIANGLE, [[0, 1, 2]])
    point = np.mean(TRIANGLE, axis=0) + 0.002 * NORMAL
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(point, NORMAL)
    fixed = TriangleQuadratureSolver(mesh).demagnetizing_field(point, NORMAL)
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=2e-8, atol=1e-12, max_depth=16
    ).demagnetizing_field(point, NORMAL)
    assert np.linalg.norm(analytical - adaptive) < 1e-7 * np.linalg.norm(analytical)
    assert np.linalg.norm(fixed - analytical) > 1e-2
