import numpy as np
import pytest

from demag3d import (
    axisymmetric_grid_from_profile,
    axisymmetric_target_clip_polygon,
    axisymmetric_target_outline,
    axisymmetric_volume_quadrature,
    evaluate_axisymmetric_field_map,
    target_profile_volume,
)
from demag3d.geometry import (
    TriangleMesh,
    hemispherical_bottom_profile,
    spherical_cap_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
)


def _sphere_radius(radius: float, cap_depth: float) -> float:
    return (radius**2 + cap_depth**2) / (2.0 * cap_depth)


def _smooth_volume(radius: float, cap_depth: float, height: float) -> float:
    cap = np.pi * cap_depth * (3.0 * radius**2 + cap_depth**2) / 6.0
    return cap + np.pi * radius**2 * height


def _smooth_area(radius: float, cap_depth: float, height: float) -> float:
    cap = np.pi * (radius**2 + cap_depth**2)
    return cap + 2.0 * np.pi * radius * height + np.pi * radius**2


def _piecewise_profile_area(profile: np.ndarray) -> float:
    z = profile[:, 0]
    radius = profile[:, 1]
    area = np.sum(
        np.pi
        * (radius[:-1] + radius[1:])
        * np.hypot(np.diff(z), np.diff(radius))
    )
    if radius[0] > 0.0:
        area += np.pi * radius[0] ** 2
    if radius[-1] > 0.0:
        area += np.pi * radius[-1] ** 2
    return float(area)


def _assert_closed_nondegenerate(mesh: TriangleMesh) -> None:
    directed_edges: dict[tuple[int, int], int] = {}
    undirected_edges: dict[tuple[int, int], int] = {}
    for face in mesh.faces:
        for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            directed = (int(edge[0]), int(edge[1]))
            undirected = tuple(sorted(directed))
            directed_edges[directed] = directed_edges.get(directed, 0) + 1
            undirected_edges[undirected] = undirected_edges.get(undirected, 0) + 1

    assert set(undirected_edges.values()) == {2}
    assert all(
        count == 1 and directed_edges.get((second, first)) == 1
        for (first, second), count in directed_edges.items()
    )
    assert np.all(np.isfinite(mesh.face_areas))
    assert np.all(np.isfinite(mesh.face_normals))
    assert np.all(mesh.face_areas > 0.0)


def _assert_normal_and_charge_closure(mesh: TriangleMesh) -> None:
    area_vectors = mesh.face_areas[:, None] * mesh.face_normals
    scale = mesh.surface_area
    np.testing.assert_allclose(np.sum(area_vectors, axis=0), 0.0, atol=3e-15 * scale)
    magnetization = np.array([0.3, -0.7, 1.1])
    charge = np.sum((mesh.face_normals @ magnetization) * mesh.face_areas)
    assert abs(charge) <= 3e-15 * scale * np.linalg.norm(magnetization)


def test_spherical_cap_profile_has_exact_landmarks_and_interval_semantics() -> None:
    radius, depth, height, z0 = 1.2, 0.3, 0.8, -0.4
    profile = spherical_cap_bottom_profile(
        radius, depth, height, n_bottom=8, z0=z0
    )

    assert profile.shape == (10, 2)
    np.testing.assert_array_equal(profile[0], [z0, 0.0])
    np.testing.assert_array_equal(profile[-2], [z0 + depth, radius])
    np.testing.assert_array_equal(profile[-1], [z0 + depth + height, radius])
    assert np.all(np.diff(profile[:, 0]) > 0.0)
    assert np.count_nonzero(profile[:, 0] == z0 + depth) == 1

    cap_only = spherical_cap_bottom_profile(radius, depth, 0.0, 8, z0)
    assert cap_only.shape == (9, 2)
    np.testing.assert_array_equal(cap_only[-1], [z0 + depth, radius])


def test_spherical_cap_profile_retains_practical_large_scale_safety() -> None:
    profile = spherical_cap_bottom_profile(1.0e308, 1.0e308, 0.0, n_bottom=2)

    assert np.all(np.isfinite(profile))
    np.testing.assert_array_equal(profile[0], [0.0, 0.0])
    np.testing.assert_array_equal(profile[-1], [1.0e308, 1.0e308])


@pytest.mark.parametrize("radius", [0.0, -1.0, np.nan, np.inf, True])
def test_spherical_cap_profile_rejects_invalid_radius(radius: object) -> None:
    with pytest.raises(ValueError):
        spherical_cap_bottom_profile(radius, 0.5, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("depth", [0.0, -1.0, 1.0001, np.nan, np.inf, True])
def test_spherical_cap_profile_rejects_invalid_cap_depth(depth: object) -> None:
    with pytest.raises(ValueError):
        spherical_cap_bottom_profile(1.0, depth, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("height", [-1.0, np.nan, np.inf, True])
def test_spherical_cap_profile_rejects_invalid_cylinder_height(height: object) -> None:
    with pytest.raises(ValueError):
        spherical_cap_bottom_profile(1.0, 0.5, height)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_bottom", [1, 2.0, True, np.int64(-1)])
def test_spherical_cap_profile_rejects_invalid_n_bottom(n_bottom: object) -> None:
    with pytest.raises(ValueError, match="integer >= 2"):
        spherical_cap_bottom_profile(
            1.0, 0.5, 1.0, n_bottom=n_bottom  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("z0", [np.nan, np.inf, True, [0.0]])
def test_spherical_cap_profile_rejects_invalid_z0(z0: object) -> None:
    with pytest.raises(ValueError):
        spherical_cap_bottom_profile(1.0, 0.5, 1.0, z0=z0)  # type: ignore[arg-type]


@pytest.mark.parametrize("depth", [0.1, 0.25, 0.5, 0.75, 1.0])
def test_profile_points_lie_on_independently_calculated_generating_sphere(
    depth: float,
) -> None:
    radius, z0, n_bottom = 1.3, -0.2, 32
    actual_depth = depth * radius
    profile = spherical_cap_bottom_profile(
        radius, actual_depth, 0.7, n_bottom, z0
    )
    cap = profile[: n_bottom + 1]
    sphere_radius = _sphere_radius(radius, actual_depth)
    circle_residual = cap[:, 1] ** 2 + (
        cap[:, 0] - (z0 + sphere_radius)
    ) ** 2

    assert sphere_radius == pytest.approx(
        (radius**2 + actual_depth**2) / (2.0 * actual_depth)
    )
    np.testing.assert_allclose(
        circle_residual, sphere_radius**2, rtol=4e-15, atol=4e-15
    )


@pytest.mark.parametrize("depth", [0.1, 0.25, 0.5, 0.75, 1.0])
def test_spherical_cap_smooth_reference_formulas_are_equivalent(depth: float) -> None:
    radius = 1.3
    actual_depth = depth * radius
    sphere_radius = _sphere_radius(radius, actual_depth)
    volume_from_sphere = (
        np.pi * actual_depth**2 * (3.0 * sphere_radius - actual_depth) / 3.0
    )
    volume_from_join = (
        np.pi
        * actual_depth
        * (3.0 * radius**2 + actual_depth**2)
        / 6.0
    )
    area_from_sphere = 2.0 * np.pi * sphere_radius * actual_depth
    area_from_join = np.pi * (radius**2 + actual_depth**2)

    assert volume_from_sphere == pytest.approx(volume_from_join, rel=3e-15)
    assert area_from_sphere == pytest.approx(area_from_join, rel=3e-15)


def test_hemisphere_api_equivalence_is_preserved() -> None:
    radius, height, z0, n_bottom = 1.2, 0.8, -0.3, 16
    established = hemispherical_bottom_profile(radius, height, n_bottom, z0)
    general = spherical_cap_bottom_profile(
        radius, radius, height, n_bottom, z0
    )

    np.testing.assert_allclose(general, established, rtol=2e-15, atol=2e-15)
    assert target_profile_volume(general) == pytest.approx(
        target_profile_volume(established), rel=2e-15
    )
    established_mesh = triangulated_surface_of_revolution(established, 64)
    general_mesh = triangulated_surface_of_revolution(general, 64)
    assert general_mesh.signed_volume == pytest.approx(
        established_mesh.signed_volume, rel=2e-15
    )
    assert general_mesh.surface_area == pytest.approx(
        established_mesh.surface_area, rel=2e-15
    )


@pytest.mark.parametrize("depth", [0.1, 0.25, 0.5, 0.75, 1.0])
def test_piecewise_profile_volume_converges_second_order_to_smooth_cap(
    depth: float,
) -> None:
    radius, height = 1.0, 1.0
    exact = _smooth_volume(radius, depth, height)
    errors = [
        abs(
            target_profile_volume(
                spherical_cap_bottom_profile(radius, depth, height, n_bottom)
            )
            / exact
            - 1.0
        )
        for n_bottom in (4, 8, 16, 32, 64)
    ]

    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
    assert all(3.9 < coarse / fine < 4.1 for coarse, fine in zip(errors, errors[1:]))


@pytest.mark.parametrize("depth", [0.1, 0.25, 0.5, 0.75, 1.0])
def test_meridional_area_converges_separately_from_azimuthal_error(
    depth: float,
) -> None:
    radius, height = 1.0, 1.0
    exact = _smooth_area(radius, depth, height)
    profiles = [
        spherical_cap_bottom_profile(radius, depth, height, n_bottom)
        for n_bottom in (4, 8, 16, 32, 64)
    ]
    meridional_errors = [
        abs(_piecewise_profile_area(profile) / exact - 1.0)
        for profile in profiles
    ]
    meshes = [
        triangulated_surface_of_revolution(profile, 512)
        for profile in profiles
    ]
    mesh_errors = [abs(mesh.surface_area / exact - 1.0) for mesh in meshes]
    fine_mesh = meshes[-1]
    azimuthal_error = abs(
        fine_mesh.surface_area / _piecewise_profile_area(profiles[-1]) - 1.0
    )

    assert all(
        fine < coarse
        for coarse, fine in zip(meridional_errors, meridional_errors[1:])
    )
    assert all(
        3.8 < coarse / fine < 4.2
        for coarse, fine in zip(meridional_errors, meridional_errors[1:])
    )
    assert all(fine < coarse for coarse, fine in zip(mesh_errors, mesh_errors[1:]))
    assert azimuthal_error < 2.0e-5


def test_azimuthal_volume_and_area_converge_second_order() -> None:
    radius, depth, height = 1.0, 0.5, 1.0
    profile = spherical_cap_bottom_profile(radius, depth, height, 512)
    references = (
        ("signed_volume", _smooth_volume(radius, depth, height)),
        ("surface_area", _smooth_area(radius, depth, height)),
    )

    for property_name, exact in references:
        errors = [
            abs(
                getattr(triangulated_surface_of_revolution(profile, n), property_name)
                / exact
                - 1.0
            )
            for n in (8, 16, 32, 64, 128)
        ]
        assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
        assert all(
            3.8 < coarse / fine < 4.2
            for coarse, fine in zip(errors, errors[1:])
        )


@pytest.mark.parametrize("depth", [0.5, 0.1, 0.01, 0.001])
def test_shallow_caps_are_finite_strict_and_closed(depth: float) -> None:
    profile = spherical_cap_bottom_profile(1.0, depth, 1.0, 32)
    cap = profile[:-1]
    mesh = triangulated_surface_of_revolution(profile, 64)

    assert np.all(np.isfinite(profile))
    assert np.all(np.diff(profile[:, 0]) > 0.0)
    assert np.all(profile[:, 1] >= 0.0)
    assert np.count_nonzero(profile[:, 1] == 0.0) == 1
    np.testing.assert_array_equal(cap[-1], [depth, 1.0])
    _assert_closed_nondegenerate(mesh)
    assert np.isfinite(mesh.surface_area)
    assert mesh.signed_volume > 0.0


@pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e6])
def test_spherical_cap_geometry_scales_with_expected_powers(scale: float) -> None:
    base_profile = spherical_cap_bottom_profile(1.0, 0.25, 1.0, 24, -0.1)
    scaled_profile = spherical_cap_bottom_profile(
        scale, 0.25 * scale, scale, 24, -0.1 * scale
    )
    base_mesh = triangulated_surface_of_revolution(base_profile, 48)
    scaled_mesh = triangulated_surface_of_revolution(scaled_profile, 48)

    np.testing.assert_allclose(scaled_profile, scale * base_profile, rtol=2e-14)
    assert scaled_mesh.signed_volume == pytest.approx(
        scale**3 * base_mesh.signed_volume, rel=5e-15
    )
    assert scaled_mesh.surface_area == pytest.approx(
        scale**2 * base_mesh.surface_area, rel=5e-15
    )
    assert _smooth_volume(scale, 0.25 * scale, scale) == pytest.approx(
        scale**3 * _smooth_volume(1.0, 0.25, 1.0), rel=3e-15
    )
    assert _smooth_area(scale, 0.25 * scale, scale) == pytest.approx(
        scale**2 * _smooth_area(1.0, 0.25, 1.0), rel=3e-15
    )
    np.testing.assert_allclose(
        scaled_mesh.face_normals, base_mesh.face_normals, rtol=3e-14, atol=3e-14
    )
    _assert_closed_nondegenerate(scaled_mesh)


@pytest.mark.parametrize("depth", [0.1, 0.5, 1.0])
def test_spherical_cap_topology_orientation_and_side_normals(depth: float) -> None:
    height = 1.0
    profile = spherical_cap_bottom_profile(1.0, depth, height, 16)
    mesh = triangulated_surface_of_revolution(profile, 48)
    face_z = mesh.vertices[mesh.faces, 2]
    cap_faces = np.max(face_z, axis=1) <= depth
    top_faces = np.all(face_z == depth + height, axis=1)
    radial_centroids = mesh.face_centroids[cap_faces, :2]
    radial_normals = mesh.face_normals[cap_faces, :2]

    _assert_closed_nondegenerate(mesh)
    _assert_normal_and_charge_closure(mesh)
    assert mesh.signed_volume > 0.0
    assert np.all(np.einsum("ij,ij->i", radial_centroids, radial_normals) > 0.0)
    assert np.all(mesh.face_normals[cap_faces, 2] < 0.0)
    if depth == 1.0:
        join_band = cap_faces & (np.max(face_z, axis=1) == depth)
        assert np.max(np.abs(mesh.face_normals[join_band, 2])) < 0.06
    np.testing.assert_allclose(mesh.face_normals[top_faces, 2], 1.0)


@pytest.mark.parametrize("depth", [0.1, 0.5, 1.0])
def test_balanced_spherical_cap_triangles_avoid_severe_slivers(depth: float) -> None:
    n_bottom = 16
    profile = spherical_cap_bottom_profile(1.0, depth, 1.0, n_bottom)
    mesh = triangulated_surface_of_revolution(profile, 2 * n_bottom)
    face_vertices = mesh.vertices[mesh.faces]
    cap_vertices = face_vertices[np.max(face_vertices[:, :, 2], axis=1) <= depth]
    edge_lengths = np.column_stack(
        (
            np.linalg.norm(cap_vertices[:, 1] - cap_vertices[:, 0], axis=1),
            np.linalg.norm(cap_vertices[:, 2] - cap_vertices[:, 1], axis=1),
            np.linalg.norm(cap_vertices[:, 0] - cap_vertices[:, 2], axis=1),
        )
    )
    aspect_ratios = np.max(edge_lengths, axis=1) / np.min(edge_lengths, axis=1)

    assert np.percentile(aspect_ratios, 95) < 5.3
    assert np.max(aspect_ratios) < 5.4


@pytest.mark.parametrize("depth", [0.25, 0.5, 1.0])
def test_study_point_count_is_independent_of_cap_shape_and_resolution(
    depth: float,
) -> None:
    quadratures = [
        axisymmetric_volume_quadrature(
            spherical_cap_bottom_profile(1.0, depth, 1.0, n_bottom),
            z_panels=5,
            z_order=2,
            radial_panels=4,
            radial_order=3,
        )
        for n_bottom in (8, 16, 32)
    ]

    assert {quadrature.n_points for quadrature in quadratures} == {120}


def test_profile_resolution_and_study_sampling_errors_remain_separate() -> None:
    radius, depth, height = 1.0, 0.5, 1.0
    smooth = _smooth_volume(radius, depth, height)
    profile_volumes = []

    for n_bottom in (8, 16, 32):
        profile = spherical_cap_bottom_profile(radius, depth, height, n_bottom)
        target = target_profile_volume(profile)
        coarse = axisymmetric_volume_quadrature(
            profile, z_panels=4, z_order=2, radial_panels=2, radial_order=2
        )
        fine = axisymmetric_volume_quadrature(
            profile, z_panels=512, z_order=2, radial_panels=2, radial_order=2
        )
        profile_volumes.append(target)

        assert coarse.n_points == 32
        assert fine.n_points == 4096
        assert abs(fine.volume - target) < abs(coarse.volume - target)
        assert abs(fine.volume / target - 1.0) < 1e-7

    profile_errors = [abs(volume / smooth - 1.0) for volume in profile_volumes]
    assert all(fine < coarse for coarse, fine in zip(profile_errors, profile_errors[1:]))


def test_fixed_and_adaptive_solvers_accept_spherical_cap_mesh() -> None:
    profile = spherical_cap_bottom_profile(1.0, 0.5, 1.0, 4)
    mesh = triangulated_surface_of_revolution(profile, 12)
    points = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 0.9], [0.2, 0.0, 0.9]])
    magnetization = np.array([0.0, 0.0, 1.0])
    solvers = (
        TriangleQuadratureSolver(mesh),
        AdaptiveTriangleQuadratureSolver(
            mesh, rtol=5e-5, atol=1e-10, max_depth=8
        ),
    )

    for solver in solvers:
        field = solver.demagnetizing_field(points, magnetization)
        assert np.all(np.isfinite(field))
        np.testing.assert_allclose(
            solver.demagnetizing_field(points, -magnetization), -field
        )
        assert np.all(np.linalg.norm(field[:2, :2], axis=1) < 2e-7)
        assert abs(field[2, 1]) < 2e-7


def test_spherical_cap_field_map_and_visualization_provenance() -> None:
    profile = spherical_cap_bottom_profile(1.0, 0.5, 1.0, 8)
    grid = axisymmetric_grid_from_profile(
        profile, n_r=4, n_z=7, target_boundary_margin=0.05
    )
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, 24)
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, [0.0, 0.0, 1.0])
    outline = axisymmetric_target_outline(grid)
    clip_polygon = axisymmetric_target_clip_polygon(grid)

    np.testing.assert_array_equal(field_map.grid.target_profile, profile)
    assert np.all(np.isfinite(grid.target_boundary_clearance[grid.valid_mask]))
    assert np.all(np.isfinite(field_map.H_demag[grid.valid_mask]))
    assert np.all(np.isnan(field_map.H_demag[~grid.valid_mask]))
    np.testing.assert_array_equal(outline[0][:, 0], profile[:, 1])
    np.testing.assert_array_equal(outline[0][:, 1], profile[:, 0])
    assert np.all(np.isfinite(clip_polygon))
    assert clip_polygon.shape[1] == 2
