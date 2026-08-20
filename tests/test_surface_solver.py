import numpy as np
import pytest

from demag3d.geometry import TriangleMesh, triangulated_sphere
from demag3d.solvers import SurfaceChargeSolver


def test_single_and_multiple_point_shapes() -> None:
    solver = SurfaceChargeSolver(triangulated_sphere(1.0, subdivisions=1))
    magnetization = np.array([0.0, 0.0, 1.0])
    single = solver.demagnetizing_field([0.0, 0.0, 0.0], magnetization)
    multiple = solver.demagnetizing_field(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], magnetization
    )
    assert single.shape == (3,)
    assert multiple.shape == (2, 3)
    np.testing.assert_allclose(multiple[0], single)
    np.testing.assert_allclose(
        solver.demag_field([0.0, 0.0, 0.0], magnetization), single
    )


def test_sphere_center_field_has_symmetry_and_correct_sign() -> None:
    solver = SurfaceChargeSolver(triangulated_sphere(1.0, subdivisions=4))
    field = solver.demagnetizing_field([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(field[:2], 0.0, atol=1e-14)
    assert field[2] < 0.0
    assert field[2] == pytest.approx(-1.0 / 3.0, rel=0.05)


def test_sphere_center_field_error_decreases_with_refinement() -> None:
    exact = np.array([0.0, 0.0, -1.0 / 3.0])
    errors = []
    for subdivisions in range(5):
        mesh = triangulated_sphere(1.0, subdivisions=subdivisions)
        field = SurfaceChargeSolver(mesh).demagnetizing_field(
            [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
        )
        errors.append(np.linalg.norm(field - exact))
    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))


def test_solver_is_linear_in_uniform_magnetization() -> None:
    solver = SurfaceChargeSolver(triangulated_sphere(1.0, subdivisions=2))
    point = np.array([0.1, -0.2, 0.15])
    magnetization = np.array([2.0, -3.0, 5.0])
    field = solver.demagnetizing_field(point, magnetization)
    np.testing.assert_allclose(
        solver.demagnetizing_field(point, -magnetization), -field
    )
    np.testing.assert_allclose(
        solver.demagnetizing_field(point, 2.0 * magnetization), 2.0 * field
    )
    np.testing.assert_allclose(solver.demagnetizing_field(point, np.zeros(3)), 0.0)


def test_closed_sphere_has_zero_total_discrete_surface_charge() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=3)
    magnetization = np.array([1.2, -3.4, 5.6])
    sigma = mesh.face_normals @ magnetization
    assert np.sum(sigma * mesh.face_areas) == pytest.approx(0.0, abs=1e-14)


def test_solver_rejects_point_at_face_centroid() -> None:
    mesh = TriangleMesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    )
    solver = SurfaceChargeSolver(mesh)
    with pytest.raises(ValueError, match="face centroid"):
        solver.demagnetizing_field(mesh.face_centroids[0], [0.0, 0.0, 1.0])


def test_one_triangle_centroid_kernel_matches_independent_result() -> None:
    centroid = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    mesh = TriangleMesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    )
    solver = SurfaceChargeSolver(mesh)
    field = solver.demagnetizing_field(
        centroid + np.array([1.0, 2.0, 2.0]), [0.0, 0.0, 2.0]
    )
    expected = np.array([1.0, 2.0, 2.0]) / (108.0 * np.pi)

    np.testing.assert_allclose(field, expected, rtol=1e-15, atol=0.0)


def test_solver_mesh_cannot_be_reassigned_and_cached_field_stays_coherent() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=2)
    solver = SurfaceChargeSolver(mesh)
    point = np.array([0.1, -0.2, 0.15])
    magnetization = np.array([0.0, 0.0, 1.0])
    expected = solver.demagnetizing_field(point, magnetization)

    with pytest.raises(AttributeError):
        solver.mesh = triangulated_sphere(2.0, subdivisions=2)

    assert solver.mesh is mesh
    np.testing.assert_array_equal(
        solver.demagnetizing_field(point, magnetization), expected
    )


def test_solver_rejects_nonfinite_near_centroid_kernel() -> None:
    mesh = TriangleMesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    )
    point = mesh.face_centroids[0] + np.array([0.0, 0.0, 1.0e-300])

    with pytest.raises(FloatingPointError, match="too close.*safe floating-point"):
        SurfaceChargeSolver(mesh).demagnetizing_field(point, [0.0, 0.0, 1.0])


def test_solver_rejects_empty_mesh() -> None:
    mesh = TriangleMesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))

    with pytest.raises(ValueError, match="at least one triangular face"):
        SurfaceChargeSolver(mesh)


def test_surface_solver_is_translation_invariant() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=2)
    translation = np.array([0.25, -0.5, 0.75])
    point = np.array([0.1, -0.2, 0.15])
    magnetization = np.array([2.0, -3.0, 5.0])
    translated_mesh = TriangleMesh(mesh.vertices + translation, mesh.faces)

    original_field = SurfaceChargeSolver(mesh).demagnetizing_field(
        point, magnetization
    )
    translated_field = SurfaceChargeSolver(translated_mesh).demagnetizing_field(
        point + translation, magnetization
    )

    np.testing.assert_allclose(
        translated_field, original_field, rtol=1e-14, atol=1e-14
    )


@pytest.mark.parametrize(
    "points", [np.zeros((2, 2)), np.zeros(4), [0.0, np.nan, 0.0]]
)
def test_solver_rejects_invalid_points(points: object) -> None:
    solver = SurfaceChargeSolver(triangulated_sphere(1.0))
    with pytest.raises(ValueError):
        solver.demagnetizing_field(points, [0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "magnetization", [np.zeros((1, 3)), np.zeros(2), [0.0, np.inf, 0.0]]
)
def test_solver_rejects_invalid_magnetization(magnetization: object) -> None:
    solver = SurfaceChargeSolver(triangulated_sphere(1.0))
    with pytest.raises(ValueError):
        solver.demagnetizing_field([0.0, 0.0, 0.0], magnetization)
