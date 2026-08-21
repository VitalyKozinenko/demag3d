import numpy as np
import pytest

from demag3d.geometry import TriangleMesh


VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
)


@pytest.mark.parametrize(
    "faces", [np.array([[0, 1, 2]]), np.array([[0.0, 1.0, 2.0]])]
)
def test_mesh_accepts_integer_and_integral_float_face_indices(faces: np.ndarray) -> None:
    mesh = TriangleMesh(VERTICES, faces)
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
    assert np.issubdtype(mesh.faces.dtype, np.integer)


def test_mesh_rejects_nonintegral_face_index() -> None:
    with pytest.raises(ValueError):
        TriangleMesh(VERTICES, [[0.0, 1.5, 2.0]])


def test_mesh_rejects_negative_face_index() -> None:
    with pytest.raises(ValueError):
        TriangleMesh(VERTICES, [[0, -1, 2]])


def test_mesh_rejects_out_of_range_face_index() -> None:
    with pytest.raises(ValueError):
        TriangleMesh(VERTICES, [[0, 1, 3]])


def test_mesh_face_geometry_for_known_triangle() -> None:
    mesh = TriangleMesh(VERTICES, [[0, 1, 2]])
    np.testing.assert_allclose(
        mesh.face_centroids, [[1.0 / 3.0, 1.0 / 3.0, 0.0]]
    )
    np.testing.assert_allclose(mesh.face_areas, [0.5])
    np.testing.assert_allclose(mesh.face_normals, [[0.0, 0.0, 1.0]])


def test_reversing_face_winding_only_reverses_normal() -> None:
    forward = TriangleMesh(VERTICES, [[0, 1, 2]])
    reverse = TriangleMesh(VERTICES, [[0, 2, 1]])
    np.testing.assert_allclose(reverse.face_centroids, forward.face_centroids)
    np.testing.assert_allclose(reverse.face_areas, forward.face_areas)
    np.testing.assert_allclose(reverse.face_normals, -forward.face_normals)


def test_mesh_surface_area_sums_individual_face_areas() -> None:
    mesh = TriangleMesh(VERTICES, [[0, 1, 2]])

    assert mesh.surface_area == 0.5


def test_mesh_signed_volume_is_positive_for_outward_winding() -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    outward_faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    )

    outward = TriangleMesh(vertices, outward_faces)
    inward = TriangleMesh(vertices, outward_faces[:, ::-1])

    assert outward.signed_volume == pytest.approx(1.0 / 6.0)
    assert inward.signed_volume == pytest.approx(-1.0 / 6.0)


def test_signed_volume_is_translation_scaling_and_orientation_consistent() -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    outward_faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    )
    mesh = TriangleMesh(vertices, outward_faces)
    translated = TriangleMesh(vertices + [2.5, -1.25, 3.75], outward_faces)
    scale = 2.75
    scaled = TriangleMesh(scale * vertices, outward_faces)
    reversed_mesh = TriangleMesh(vertices, outward_faces[:, ::-1])

    assert translated.signed_volume == pytest.approx(
        mesh.signed_volume, abs=1.0e-15
    )
    assert scaled.surface_area == pytest.approx(scale**2 * mesh.surface_area)
    assert scaled.signed_volume == pytest.approx(scale**3 * mesh.signed_volume)
    assert reversed_mesh.signed_volume == pytest.approx(-mesh.signed_volume)


def test_mesh_rejects_degenerate_triangle() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        TriangleMesh([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0, 1, 1]])


def test_mesh_rejects_nonfinite_derived_geometry_from_finite_vertices() -> None:
    vertices = [
        [1.0e308, 0.0, 0.0],
        [-1.0e308, 0.0, 0.0],
        [0.0, 1.0e308, 0.0],
    ]

    with pytest.raises(
        ValueError, match="finite input coordinates.*derived triangle"
    ):
        TriangleMesh(vertices, [[0, 1, 2]])


def test_mesh_owns_copies_of_caller_arrays() -> None:
    vertices = VERTICES.copy()
    faces = np.array([[0, 1, 2]])
    mesh = TriangleMesh(vertices, faces)
    expected_vertices = vertices.copy()
    expected_faces = faces.copy()

    vertices[:] = 17.0
    faces[:] = [2, 1, 0]

    np.testing.assert_array_equal(mesh.vertices, expected_vertices)
    np.testing.assert_array_equal(mesh.faces, expected_faces)


def test_mesh_vertex_and_face_arrays_are_read_only() -> None:
    mesh = TriangleMesh(VERTICES, [[0, 1, 2]])

    assert not mesh.vertices.flags.writeable
    assert not mesh.faces.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        mesh.vertices[0, 0] = 123.0
    with pytest.raises(ValueError, match="read-only"):
        mesh.faces[0, 0] = 2
