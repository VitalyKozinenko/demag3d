import numpy as np
import pytest

from demag3d.geometry import triangulated_sphere


def test_sphere_vertices_have_requested_radius_and_center() -> None:
    radius = 2.7
    center = np.array([1.0, -2.0, 0.5])
    mesh = triangulated_sphere(radius, subdivisions=3, center=center)
    np.testing.assert_allclose(
        np.linalg.norm(mesh.vertices - center, axis=1), radius, rtol=1e-15
    )


@pytest.mark.parametrize("subdivisions", range(4))
def test_sphere_faces_are_outward_and_have_expected_count(subdivisions: int) -> None:
    center = np.array([0.2, -0.4, 0.7])
    mesh = triangulated_sphere(1.3, subdivisions=subdivisions, center=center)
    radial_centroids = mesh.face_centroids - center
    assert np.all(np.einsum("ij,ij->i", mesh.face_normals, radial_centroids) > 0.0)
    assert len(mesh.faces) == 8 * 4**subdivisions


def test_sphere_discrete_area_converges_to_exact_area() -> None:
    radius = 1.7
    exact_area = 4.0 * np.pi * radius**2
    errors = [
        abs(np.sum(triangulated_sphere(radius, level).face_areas) - exact_area)
        for level in range(4)
    ]
    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))


def test_sphere_area_weighted_normal_sum_is_zero() -> None:
    mesh = triangulated_sphere(2.0, subdivisions=3)
    area_normal_sum = np.sum(mesh.face_areas[:, None] * mesh.face_normals, axis=0)
    np.testing.assert_allclose(area_normal_sum, 0.0, atol=1e-14)


def test_sphere_uses_every_undirected_edge_exactly_twice() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=2)
    edge_counts: dict[tuple[int, int], int] = {}
    for first, second, third in mesh.faces:
        for edge in ((first, second), (second, third), (third, first)):
            undirected_edge = tuple(sorted(edge))
            edge_counts[undirected_edge] = edge_counts.get(undirected_edge, 0) + 1

    assert edge_counts
    assert set(edge_counts.values()) == {2}


@pytest.mark.parametrize("radius", [0.0, -1.0, np.inf, np.nan])
def test_sphere_rejects_invalid_radius(radius: float) -> None:
    with pytest.raises(ValueError):
        triangulated_sphere(radius)


@pytest.mark.parametrize("subdivisions", [-1, 1.0, True])
def test_sphere_rejects_invalid_subdivisions(subdivisions: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        triangulated_sphere(1.0, subdivisions=subdivisions)  # type: ignore[arg-type]


@pytest.mark.parametrize("center", [[0.0, 0.0], [0.0, np.nan, 0.0]])
def test_sphere_rejects_invalid_center(center: list[float]) -> None:
    with pytest.raises(ValueError):
        triangulated_sphere(1.0, center=center)
