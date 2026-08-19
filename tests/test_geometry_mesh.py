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
