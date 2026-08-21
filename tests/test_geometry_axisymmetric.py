import numpy as np
import pytest

from demag3d.geometry import (
    TriangleMesh,
    hemispherical_bottom_profile,
    triangulated_cylinder,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
)


def _assert_closed_nondegenerate(mesh: TriangleMesh) -> None:
    edge_counts: dict[tuple[int, int], int] = {}
    directed_edge_counts: dict[tuple[int, int], int] = {}
    for first, second, third in mesh.faces:
        for edge in ((first, second), (second, third), (third, first)):
            undirected = tuple(sorted(edge))
            edge_counts[undirected] = edge_counts.get(undirected, 0) + 1
            directed_edge_counts[edge] = directed_edge_counts.get(edge, 0) + 1

    assert edge_counts
    assert set(edge_counts.values()) == {2}
    assert all(
        count == 1 and directed_edge_counts.get((second, first)) == 1
        for (first, second), count in directed_edge_counts.items()
    )
    assert np.all(np.isfinite(mesh.vertices))
    assert np.all(np.isfinite(mesh.face_centroids))
    assert np.all(np.isfinite(mesh.face_normals))
    assert np.all(np.isfinite(mesh.face_areas))
    assert np.all(mesh.face_areas > 0.0)


def _assert_outward_charge_closure(mesh: TriangleMesh) -> None:
    area_normal_sum = np.sum(
        mesh.face_areas[:, None] * mesh.face_normals, axis=0
    )
    scale = mesh.surface_area
    np.testing.assert_allclose(area_normal_sum, 0.0, atol=2.0e-15 * scale)

    magnetization = np.array([0.3, -0.7, 1.1])
    total_charge = np.sum(
        (mesh.face_normals @ magnetization) * mesh.face_areas
    )
    assert abs(total_charge) <= 2.0e-15 * scale * np.linalg.norm(magnetization)


@pytest.mark.parametrize(
    "profile",
    [
        [[0.0, 1.0], [2.0, 1.0]],
        [[0.0, 0.0], [1.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
    ],
)
def test_valid_endpoint_profiles_produce_closed_outward_meshes(
    profile: list[list[float]],
) -> None:
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=12)

    _assert_closed_nondegenerate(mesh)
    _assert_outward_charge_closure(mesh)
    assert mesh.signed_volume > 0.0


@pytest.mark.parametrize(
    "profile",
    [
        [0.0, 1.0],
        [[0.0, 1.0, 2.0], [1.0, 1.0, 2.0]],
        np.empty((2, 0)),
    ],
)
def test_surface_of_revolution_rejects_wrong_profile_shape(profile: object) -> None:
    with pytest.raises(ValueError, match="shape"):
        triangulated_surface_of_revolution(profile)


def test_surface_of_revolution_rejects_too_few_profile_points() -> None:
    with pytest.raises(ValueError, match="at least two"):
        triangulated_surface_of_revolution([[0.0, 1.0]])


@pytest.mark.parametrize(
    "profile",
    [
        [[0.0, 1.0], [np.nan, 1.0]],
        [[0.0, 1.0], [1.0, np.inf]],
    ],
)
def test_surface_of_revolution_rejects_nonfinite_profile(profile: object) -> None:
    with pytest.raises(ValueError, match="finite"):
        triangulated_surface_of_revolution(profile)


def test_surface_of_revolution_rejects_negative_radius() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        triangulated_surface_of_revolution([[0.0, 1.0], [1.0, -0.1]])


@pytest.mark.parametrize(
    "profile",
    [
        [[0.0, 1.0], [0.0, 2.0]],
        [[1.0, 1.0], [0.0, 2.0]],
        [[0.0, 1.0], [2.0, 2.0], [1.0, 1.0]],
    ],
)
def test_surface_of_revolution_rejects_nonincreasing_z(profile: object) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        triangulated_surface_of_revolution(profile)


def test_surface_of_revolution_rejects_all_zero_radius() -> None:
    with pytest.raises(ValueError, match="positive radius"):
        triangulated_surface_of_revolution([[0.0, 0.0], [1.0, 0.0]])


def test_surface_of_revolution_rejects_intermediate_axis_point() -> None:
    with pytest.raises(ValueError, match="intermediate"):
        triangulated_surface_of_revolution(
            [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]]
        )


@pytest.mark.parametrize("n_azimuth", [2, 3.0, True, np.int64(-1)])
def test_surface_of_revolution_rejects_invalid_n_azimuth(
    n_azimuth: object,
) -> None:
    with pytest.raises(ValueError, match="integer >= 3"):
        triangulated_surface_of_revolution(
            [[0.0, 1.0], [1.0, 1.0]], n_azimuth=n_azimuth  # type: ignore[arg-type]
        )


def test_cylinder_profile_matches_existing_cylinder_geometry_diagnostics() -> None:
    radius, length, n_azimuth = 1.3, 2.7, 24
    revolved = triangulated_surface_of_revolution(
        [[0.0, radius], [length, radius]], n_azimuth
    )
    established = triangulated_cylinder(
        radius,
        length,
        n_azimuth=n_azimuth,
        n_axial=1,
        n_radial=1,
        center=(0.0, 0.0, length / 2.0),
    )

    assert np.min(revolved.vertices[:, 2]) == 0.0
    assert np.max(revolved.vertices[:, 2]) == length
    np.testing.assert_allclose(
        np.max(np.linalg.norm(revolved.vertices[:, :2], axis=1)), radius
    )
    _assert_closed_nondegenerate(revolved)
    _assert_outward_charge_closure(revolved)
    assert revolved.surface_area == pytest.approx(established.surface_area)
    assert revolved.signed_volume == pytest.approx(established.signed_volume)


@pytest.mark.parametrize("n_azimuth", [8, 16, 32, 64])
def test_cylinder_matches_exact_regular_polygon_area_and_volume(
    n_azimuth: int,
) -> None:
    radius, length = 1.3, 2.7
    mesh = triangulated_surface_of_revolution(
        [[0.0, radius], [length, radius]], n_azimuth
    )
    polygon_area = (
        n_azimuth * radius**2 * np.sin(2.0 * np.pi / n_azimuth) / 2.0
    )
    polygon_perimeter = 2.0 * n_azimuth * radius * np.sin(np.pi / n_azimuth)
    expected_volume = polygon_area * length
    expected_area = polygon_perimeter * length + 2.0 * polygon_area

    assert mesh.signed_volume == pytest.approx(expected_volume, rel=2.0e-15)
    assert mesh.surface_area == pytest.approx(expected_area, rel=2.0e-15)


def test_cylinder_profile_wall_and_flat_cap_normals_point_outward() -> None:
    radius, length = 1.3, 2.7
    mesh = triangulated_surface_of_revolution(
        [[0.0, radius], [length, radius]], n_azimuth=24
    )
    face_z = mesh.vertices[mesh.faces, 2]
    bottom = np.all(face_z == 0.0, axis=1)
    top = np.all(face_z == length, axis=1)
    wall = ~(bottom | top)

    np.testing.assert_allclose(mesh.face_normals[bottom, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[bottom, 2], -1.0)
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)
    radial_centroids = mesh.face_centroids[wall, :2]
    radial_normals = mesh.face_normals[wall, :2]
    assert np.all(np.einsum("ij,ij->i", radial_centroids, radial_normals) > 0.0)
    np.testing.assert_allclose(mesh.face_normals[wall, 2], 0.0, atol=1.0e-15)


def test_cylinder_profile_area_and_volume_converge_to_smooth_values() -> None:
    radius, length = 1.3, 2.7
    exact_area = 2.0 * np.pi * radius * length + 2.0 * np.pi * radius**2
    exact_volume = np.pi * radius**2 * length
    area_errors = []
    volume_errors = []

    for n_azimuth in (8, 16, 32, 64):
        mesh = triangulated_surface_of_revolution(
            [[0.0, radius], [length, radius]], n_azimuth
        )
        area_errors.append(abs(mesh.surface_area - exact_area))
        volume_errors.append(abs(mesh.signed_volume - exact_volume))

    assert all(fine < coarse for coarse, fine in zip(area_errors, area_errors[1:]))
    assert all(
        fine < coarse for coarse, fine in zip(volume_errors, volume_errors[1:])
    )
    assert area_errors[-1] / exact_area < 2.0e-3
    assert volume_errors[-1] / exact_volume < 2.0e-3
    area_reduction_factors = [
        coarse / fine for coarse, fine in zip(area_errors, area_errors[1:])
    ]
    volume_reduction_factors = [
        coarse / fine for coarse, fine in zip(volume_errors, volume_errors[1:])
    ]
    assert all(3.5 < factor < 4.5 for factor in area_reduction_factors)
    assert all(3.5 < factor < 4.5 for factor in volume_reduction_factors)


@pytest.mark.parametrize("n_azimuth", [8, 16, 32, 64])
def test_cone_matches_exact_regular_polygon_area_and_volume(
    n_azimuth: int,
) -> None:
    radius, height = 1.2, 0.7
    mesh = triangulated_surface_of_revolution(
        [[0.0, 0.0], [height, radius]], n_azimuth
    )
    polygon_area = (
        n_azimuth * radius**2 * np.sin(2.0 * np.pi / n_azimuth) / 2.0
    )
    polygon_edge = 2.0 * radius * np.sin(np.pi / n_azimuth)
    tip_to_edge_midpoint = np.hypot(
        height, radius * np.cos(np.pi / n_azimuth)
    )
    lateral_area = n_azimuth * polygon_edge * tip_to_edge_midpoint / 2.0
    expected_volume = polygon_area * height / 3.0
    expected_area = lateral_area + polygon_area

    assert mesh.signed_volume == pytest.approx(expected_volume, rel=2.0e-15)
    assert mesh.surface_area == pytest.approx(expected_area, rel=2.0e-15)


def test_conical_bottom_geometry_normals_topology_and_analytical_convergence() -> None:
    radius, cone_height, total_height = 1.2, 0.7, 2.5
    profile = [[0.0, 0.0], [cone_height, radius], [total_height, radius]]
    slant_length = np.hypot(radius, cone_height)
    exact_area = (
        np.pi * radius * slant_length
        + 2.0 * np.pi * radius * (total_height - cone_height)
        + np.pi * radius**2
    )
    exact_volume = (
        np.pi * radius**2 * cone_height / 3.0
        + np.pi * radius**2 * (total_height - cone_height)
    )
    area_errors = []
    volume_errors = []

    for n_azimuth in (8, 16, 32, 64):
        mesh = triangulated_surface_of_revolution(profile, n_azimuth)
        area_errors.append(abs(mesh.surface_area - exact_area))
        volume_errors.append(abs(mesh.signed_volume - exact_volume))

    mesh = triangulated_surface_of_revolution(profile, 64)
    radii = np.linalg.norm(mesh.vertices[:, :2], axis=1)
    assert np.count_nonzero((mesh.vertices[:, 2] == 0.0) & (radii == 0.0)) == 1
    _assert_closed_nondegenerate(mesh)
    _assert_outward_charge_closure(mesh)

    face_z = mesh.vertices[mesh.faces, 2]
    top = np.all(face_z == total_height, axis=1)
    cone = np.all(face_z <= cone_height, axis=1)
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)
    assert np.all(mesh.face_normals[cone, 2] < 0.0)
    radial_centroids = mesh.face_centroids[cone, :2]
    radial_normals = mesh.face_normals[cone, :2]
    assert np.all(np.einsum("ij,ij->i", radial_centroids, radial_normals) > 0.0)

    assert all(fine < coarse for coarse, fine in zip(area_errors, area_errors[1:]))
    assert all(
        fine < coarse for coarse, fine in zip(volume_errors, volume_errors[1:])
    )
    assert area_errors[-1] / exact_area < 2.0e-3
    assert volume_errors[-1] / exact_volume < 2.0e-3


def test_top_tip_has_one_axis_vertex_and_outward_winding() -> None:
    top_z = 2.0
    mesh = triangulated_surface_of_revolution(
        [[0.0, 0.6], [0.8, 1.1], [top_z, 0.0]], n_azimuth=20
    )
    radii = np.linalg.norm(mesh.vertices[:, :2], axis=1)
    top_tip = (mesh.vertices[:, 2] == top_z) & (radii == 0.0)

    assert np.count_nonzero(top_tip) == 1
    _assert_closed_nondegenerate(mesh)
    _assert_outward_charge_closure(mesh)
    assert mesh.signed_volume > 0.0
    top_side = np.all(mesh.vertices[mesh.faces, 2] >= 0.8, axis=1)
    assert np.all(mesh.face_normals[top_side, 2] > 0.0)
    assert np.all(
        np.einsum(
            "ij,ij->i",
            mesh.face_centroids[top_side, :2],
            mesh.face_normals[top_side, :2],
        )
        > 0.0
    )


def test_unequal_endpoint_caps_and_sloped_sides_point_outward() -> None:
    profile = np.array([[0.0, 0.6], [0.8, 1.2], [2.0, 0.9]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=20)
    face_z = mesh.vertices[mesh.faces, 2]
    bottom = np.all(face_z == profile[0, 0], axis=1)
    top = np.all(face_z == profile[-1, 0], axis=1)
    lower_side = (np.min(face_z, axis=1) == profile[0, 0]) & ~bottom
    upper_side = (np.max(face_z, axis=1) == profile[-1, 0]) & ~top
    side = ~(bottom | top)

    _assert_closed_nondegenerate(mesh)
    np.testing.assert_allclose(mesh.face_normals[bottom, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[bottom, 2], -1.0)
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)
    assert np.all(mesh.face_normals[lower_side, 2] < 0.0)
    assert np.all(mesh.face_normals[upper_side, 2] > 0.0)
    assert np.all(
        np.einsum(
            "ij,ij->i", mesh.face_centroids[side, :2], mesh.face_normals[side, :2]
        )
        > 0.0
    )


@pytest.mark.parametrize(
    "profile",
    [
        [[0.0, 1.0], [2.0, 1.0]],
        [[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]],
        [[0.0, 1.0], [1.5, 0.0]],
        [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
        hemispherical_bottom_profile(1.0, 1.0, n_bottom=6),
        [[0.0, 0.4], [0.3, 0.8], [0.9, 0.6], [1.4, 0.9]],
    ],
    ids=[
        "flat-cylinder",
        "bottom-tip-reactor",
        "top-tip-reactor",
        "two-tip-spindle",
        "rounded-bottom-reactor",
        "generic-piecewise-profile",
    ],
)
def test_representative_closed_meshes_use_each_edge_once_in_each_direction(
    profile: object,
) -> None:
    _assert_closed_nondegenerate(
        triangulated_surface_of_revolution(profile, n_azimuth=16)
    )


def test_hemispherical_bottom_profile_has_exact_unique_landmarks() -> None:
    radius, height, z0 = 1.2, 0.8, -0.3
    profile = hemispherical_bottom_profile(radius, height, n_bottom=8, z0=z0)

    np.testing.assert_array_equal(profile[0], [z0, 0.0])
    np.testing.assert_array_equal(profile[-2], [z0 + radius, radius])
    np.testing.assert_array_equal(profile[-1], [z0 + radius + height, radius])
    assert np.all(np.diff(profile[:, 0]) > 0.0)
    assert np.count_nonzero(profile[:, 0] == z0 + radius) == 1

    no_cylinder = hemispherical_bottom_profile(
        radius, 0.0, n_bottom=8, z0=z0
    )
    np.testing.assert_array_equal(no_cylinder[-1], [z0 + radius, radius])
    assert np.count_nonzero(no_cylinder[:, 0] == z0 + radius) == 1


@pytest.mark.parametrize("radius", [0.0, -1.0, np.inf, np.nan, True])
def test_hemispherical_profile_rejects_invalid_radius(radius: object) -> None:
    with pytest.raises(ValueError):
        hemispherical_bottom_profile(radius, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("height", [-1.0, np.inf, np.nan, True])
def test_hemispherical_profile_rejects_invalid_cylinder_height(
    height: object,
) -> None:
    with pytest.raises(ValueError):
        hemispherical_bottom_profile(1.0, height)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_bottom", [1, 2.0, True])
def test_hemispherical_profile_rejects_invalid_n_bottom(n_bottom: object) -> None:
    with pytest.raises(ValueError, match="integer >= 2"):
        hemispherical_bottom_profile(
            1.0, 1.0, n_bottom=n_bottom  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("z0", [np.inf, np.nan, [0.0]])
def test_hemispherical_profile_rejects_invalid_z0(z0: object) -> None:
    with pytest.raises(ValueError):
        hemispherical_bottom_profile(1.0, 1.0, z0=z0)  # type: ignore[arg-type]


def test_rounded_bottom_geometry_converges_and_normals_follow_sphere() -> None:
    radius, height, z0 = 1.2, 0.8, -0.3
    exact_area = 3.0 * np.pi * radius**2 + 2.0 * np.pi * radius * height
    exact_volume = (
        2.0 * np.pi * radius**3 / 3.0 + np.pi * radius**2 * height
    )
    area_errors = []
    volume_errors = []

    for n_bottom, n_azimuth in ((4, 16), (8, 32), (16, 64)):
        profile = hemispherical_bottom_profile(
            radius, height, n_bottom=n_bottom, z0=z0
        )
        mesh = triangulated_surface_of_revolution(profile, n_azimuth)
        area_errors.append(abs(mesh.surface_area - exact_area))
        volume_errors.append(abs(mesh.signed_volume - exact_volume))

    _assert_closed_nondegenerate(mesh)
    _assert_outward_charge_closure(mesh)
    face_z = mesh.vertices[mesh.faces, 2]
    hemisphere = np.all(face_z <= z0 + radius, axis=1)
    sphere_center = np.array([0.0, 0.0, z0 + radius])
    sphere_radial = mesh.face_centroids[hemisphere] - sphere_center
    assert np.all(
        np.einsum("ij,ij->i", sphere_radial, mesh.face_normals[hemisphere]) > 0.0
    )
    top = np.all(face_z == z0 + radius + height, axis=1)
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)

    assert all(fine < coarse for coarse, fine in zip(area_errors, area_errors[1:]))
    assert all(
        fine < coarse for coarse, fine in zip(volume_errors, volume_errors[1:])
    )
    assert area_errors[-1] / exact_area < 2.0e-3
    assert volume_errors[-1] / exact_volume < 3.0e-3


def test_rounded_bottom_meridional_volume_converges_independently() -> None:
    radius, height = 1.2, 0.8
    exact_volume = 2.0 * np.pi * radius**3 / 3.0 + np.pi * radius**2 * height
    errors = []

    for n_bottom in (4, 8, 16):
        profile = hemispherical_bottom_profile(radius, height, n_bottom=n_bottom)
        mesh = triangulated_surface_of_revolution(profile, n_azimuth=96)
        errors.append(abs(mesh.signed_volume - exact_volume))

    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))


def test_rounded_bottom_azimuthal_volume_converges_independently() -> None:
    radius, height = 1.2, 0.8
    exact_volume = 2.0 * np.pi * radius**3 / 3.0 + np.pi * radius**2 * height
    profile = hemispherical_bottom_profile(radius, height, n_bottom=24)
    errors = []

    for n_azimuth in (12, 24, 48):
        mesh = triangulated_surface_of_revolution(profile, n_azimuth)
        errors.append(abs(mesh.signed_volume - exact_volume))

    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))


def test_generic_piecewise_profile_is_closed_outward_and_preserves_levels() -> None:
    profile = np.array(
        [
            [0.0, 0.0],
            [0.2, 0.4],
            [0.5, 0.7],
            [1.0, 0.7],
            [1.3, 0.5],
        ]
    )
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=32)

    _assert_closed_nondegenerate(mesh)
    _assert_outward_charge_closure(mesh)
    assert mesh.signed_volume > 0.0
    np.testing.assert_array_equal(np.unique(mesh.vertices[:, 2]), profile[:, 0])

    non_cap = np.ptp(mesh.vertices[mesh.faces, 2], axis=1) > 0.0
    radial_centroids = mesh.face_centroids[non_cap, :2]
    radial_normals = mesh.face_normals[non_cap, :2]
    assert np.all(np.einsum("ij,ij->i", radial_centroids, radial_normals) > 0.0)


@pytest.mark.parametrize("geometry", ["conical", "rounded"])
def test_new_reactor_meshes_work_with_triangle_quadrature_solver(
    geometry: str,
) -> None:
    if geometry == "conical":
        profile = [[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]]
        points = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 1.0], [0.2, 0.0, 1.2]])
    else:
        profile = hemispherical_bottom_profile(1.0, 1.0, n_bottom=8)
        points = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.25], [0.2, 0.0, 1.5]])

    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=24)
    )
    magnetization = np.array([0.0, 0.0, 1.0])
    field = solver.demagnetizing_field(points, magnetization)

    assert np.all(np.isfinite(field))
    np.testing.assert_allclose(field[:2, :2], 0.0, atol=2.0e-16)
    np.testing.assert_allclose(
        solver.demagnetizing_field(points, -magnetization), -field
    )


def test_rounded_reactor_mesh_works_with_adaptive_quadrature_solver() -> None:
    profile = hemispherical_bottom_profile(1.0, 1.0, n_bottom=4)
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=12)
    solver = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=5.0e-5, atol=1.0e-10, max_depth=8
    )
    points = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.4]])
    magnetization = np.array([0.0, 0.0, 1.0])
    field = solver.demagnetizing_field(points, magnetization)

    assert np.all(np.isfinite(field))
    assert np.all(
        np.linalg.norm(field[:, :2], axis=1) < 1.0e-7 * np.abs(field[:, 2])
    )
    np.testing.assert_allclose(
        solver.demagnetizing_field(points, -magnetization), -field
    )


def test_axisymmetric_field_obeys_discrete_rotational_symmetry() -> None:
    n_azimuth = 24
    angle = 2.0 * np.pi / n_azimuth
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    profile = [[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]]
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth)
    )
    point = np.array([0.2, 0.0, 1.2])
    magnetization = np.array([0.0, 0.0, 1.0])

    field = solver.demagnetizing_field(point, magnetization)
    rotated_field = solver.demagnetizing_field(rotation @ point, magnetization)

    np.testing.assert_allclose(rotated_field, rotation @ field, atol=2.0e-16)
