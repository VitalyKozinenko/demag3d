import numpy as np
import pytest

from demag3d.geometry import TriangleMesh, triangulated_cylinder


def _face_regions(
    mesh: TriangleMesh, center_z: float
) -> tuple[np.ndarray, ...]:
    face_z = mesh.vertices[mesh.faces, 2]
    horizontal = np.ptp(face_z, axis=1) == 0.0
    bottom = horizontal & (face_z[:, 0] < center_z)
    top = horizontal & (face_z[:, 0] > center_z)
    side = ~(bottom | top)
    return bottom, top, side


def test_cylinder_coordinates_extent_and_face_count() -> None:
    radius, length = 1.7, 2.4
    center = np.array([0.3, -0.8, 1.2])
    n_azimuth, n_axial, n_radial = 12, 3, 4
    mesh = triangulated_cylinder(
        radius, length, n_azimuth, n_axial, n_radial, center
    )
    assert np.all(np.isfinite(mesh.vertices))
    assert np.min(mesh.vertices[:, 2]) == center[2] - length / 2.0
    assert np.max(mesh.vertices[:, 2]) == center[2] + length / 2.0
    assert len(mesh.faces) == 2 * n_azimuth * (n_axial + 2 * n_radial - 1)


def test_cylinder_face_normals_point_outward() -> None:
    center = np.array([0.3, -0.8, 1.2])
    length = 2.4
    mesh = triangulated_cylinder(1.7, length, 12, 3, 4, center)
    bottom, top, side = _face_regions(mesh, center[2])
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)
    np.testing.assert_allclose(mesh.face_normals[bottom, :2], 0.0, atol=1e-15)
    np.testing.assert_allclose(mesh.face_normals[bottom, 2], -1.0)
    np.testing.assert_allclose(mesh.face_normals[side, 2], 0.0, atol=1e-15)
    radial_centroids = mesh.face_centroids[side, :2] - center[:2]
    radial_normals = mesh.face_normals[side, :2]
    assert np.all(np.einsum("ij,ij->i", radial_centroids, radial_normals) > 0.0)


def test_cylinder_axial_surface_charge_has_expected_regions() -> None:
    length = 2.0
    mesh = triangulated_cylinder(1.0, length, 16, 2, 4)
    bottom, top, side = _face_regions(mesh, 0.0)
    sigma = mesh.face_normals @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(sigma[side], 0.0, atol=1e-15)
    np.testing.assert_allclose(sigma[top], 1.0)
    np.testing.assert_allclose(sigma[bottom], -1.0)


def test_each_subdivision_parameter_refines_its_surface() -> None:
    base = triangulated_cylinder(1.0, 2.0, 8, 1, 2)
    more_azimuth = triangulated_cylinder(1.0, 2.0, 16, 1, 2)
    more_axial = triangulated_cylinder(1.0, 2.0, 8, 2, 2)
    more_radial = triangulated_cylinder(1.0, 2.0, 8, 1, 3)
    assert len(more_azimuth.faces) > len(base.faces)
    assert len(more_axial.faces) > len(base.faces)
    assert len(more_radial.faces) > len(base.faces)


def test_cylinder_surface_area_converges_to_smooth_area() -> None:
    radius, length = 1.3, 2.7
    exact_area = 2.0 * np.pi * radius * length + 2.0 * np.pi * radius**2
    errors = []
    for n_azimuth in (8, 16, 32, 64):
        mesh = triangulated_cylinder(radius, length, n_azimuth, 1, 4)
        errors.append(abs(np.sum(mesh.face_areas) - exact_area))
    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
    assert errors[-1] / exact_area < 0.002


def test_closed_cylinder_has_zero_area_weighted_normal_sum() -> None:
    mesh = triangulated_cylinder(1.3, 2.7, 32, 3, 5, center=(0.2, -0.3, 0.4))
    area_normal_sum = np.sum(mesh.face_areas[:, None] * mesh.face_normals, axis=0)
    np.testing.assert_allclose(area_normal_sum, 0.0, atol=1e-14)


def test_closed_cylinder_uses_every_edge_twice() -> None:
    mesh = triangulated_cylinder(1.0, 2.0, 12, 2, 3)
    edge_counts: dict[tuple[int, int], int] = {}
    for first, second, third in mesh.faces:
        for edge in ((first, second), (second, third), (third, first)):
            undirected_edge = tuple(sorted(edge))
            edge_counts[undirected_edge] = edge_counts.get(undirected_edge, 0) + 1
    assert set(edge_counts.values()) == {2}


def test_minimal_cylinder_is_finite_nondegenerate_and_closed() -> None:
    mesh = triangulated_cylinder(
        1.0, 2.0, n_azimuth=3, n_axial=1, n_radial=1
    )
    edge_counts: dict[tuple[int, int], int] = {}
    for first, second, third in mesh.faces:
        for edge in ((first, second), (second, third), (third, first)):
            undirected_edge = tuple(sorted(edge))
            edge_counts[undirected_edge] = edge_counts.get(undirected_edge, 0) + 1

    assert np.all(np.isfinite(mesh.vertices))
    assert np.all(np.isfinite(mesh.face_centroids))
    assert np.all(np.isfinite(mesh.face_areas))
    assert np.all(np.isfinite(mesh.face_normals))
    assert np.all(mesh.face_areas > 0.0)
    assert edge_counts
    assert set(edge_counts.values()) == {2}


@pytest.mark.parametrize("radius", [0.0, -1.0, np.inf, np.nan])
def test_cylinder_mesh_rejects_invalid_radius(radius: float) -> None:
    with pytest.raises(ValueError):
        triangulated_cylinder(radius, 2.0)


@pytest.mark.parametrize("length", [0.0, -1.0, np.inf, np.nan])
def test_cylinder_mesh_rejects_invalid_length(length: float) -> None:
    with pytest.raises(ValueError):
        triangulated_cylinder(1.0, length)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_azimuth", 2),
        ("n_azimuth", 3.5),
        ("n_axial", 0),
        ("n_axial", 1.0),
        ("n_radial", 0),
        ("n_radial", True),
    ],
)
def test_cylinder_mesh_rejects_invalid_subdivisions(name: str, value: object) -> None:
    arguments = {"n_azimuth": 8, "n_axial": 1, "n_radial": 2}
    arguments[name] = value
    with pytest.raises(ValueError):
        triangulated_cylinder(1.0, 2.0, **arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("center", [[0.0, 0.0], [0.0, np.nan, 0.0]])
def test_cylinder_mesh_rejects_invalid_center(center: list[float]) -> None:
    with pytest.raises(ValueError):
        triangulated_cylinder(1.0, 2.0, center=center)
