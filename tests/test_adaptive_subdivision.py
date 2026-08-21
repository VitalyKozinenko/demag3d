import numpy as np

from demag3d.solvers.surface import _subdivide_triangle


TRIANGLE = np.array(
    [[0.2, -0.7, 1.1], [2.4, 0.3, 1.8], [-0.6, 1.9, 0.4]]
)


def _area_vectors(triangles: np.ndarray) -> np.ndarray:
    return np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )


def test_subdivision_has_four_same_winding_quarter_area_children() -> None:
    children = _subdivide_triangle(TRIANGLE)
    parent_area_vector = _area_vectors(TRIANGLE[None, :, :])[0]
    child_area_vectors = _area_vectors(children)
    parent_area = np.linalg.norm(parent_area_vector) / 2.0
    child_areas = np.linalg.norm(child_area_vectors, axis=1) / 2.0

    assert children.shape == (4, 3, 3)
    assert np.all(child_area_vectors @ parent_area_vector > 0.0)
    np.testing.assert_allclose(child_areas, parent_area / 4.0, rtol=2e-15)
    np.testing.assert_allclose(np.sum(child_areas), parent_area, rtol=2e-15)


def test_subdivision_uses_exact_vertices_and_midpoints_in_parent_plane() -> None:
    children = _subdivide_triangle(TRIANGLE)
    a, b, c = TRIANGLE
    expected_points = np.array([a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2])
    unique_points = np.unique(children.reshape(-1, 3), axis=0)
    normal = np.cross(b - a, c - a)

    assert len(unique_points) == 6
    for expected in expected_points:
        assert np.any(np.all(unique_points == expected, axis=1))
    np.testing.assert_allclose((unique_points - a) @ normal, 0.0, atol=2e-15)


def test_subdivision_is_translation_invariant_and_scale_consistent() -> None:
    translation = np.array([3.0, -2.0, 0.5])
    scale = 2.75

    np.testing.assert_allclose(
        _subdivide_triangle(TRIANGLE + translation),
        _subdivide_triangle(TRIANGLE) + translation,
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        _subdivide_triangle(scale * TRIANGLE),
        scale * _subdivide_triangle(TRIANGLE),
        rtol=2e-16,
        atol=5e-16,
    )
