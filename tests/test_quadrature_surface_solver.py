import numpy as np
import pytest

from demag3d.geometry import TriangleMesh, triangulated_sphere
from demag3d.solvers import SurfaceChargeSolver, TriangleQuadratureSolver


TRIANGLE_VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
)
MAGNETIZATION = np.array([0.0, 0.0, 2.0])


def _single_triangle_solver(
    vertices: np.ndarray = TRIANGLE_VERTICES,
    face: tuple[int, int, int] = (0, 1, 2),
) -> TriangleQuadratureSolver:
    return TriangleQuadratureSolver(TriangleMesh(vertices, [face]))


def test_single_and_multiple_point_shapes_and_alias() -> None:
    solver = TriangleQuadratureSolver(triangulated_sphere(1.0, subdivisions=1))
    single = solver.demagnetizing_field([0.0, 0.0, 0.0], MAGNETIZATION)
    multiple = solver.demagnetizing_field(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], MAGNETIZATION
    )

    assert single.shape == (3,)
    assert multiple.shape == (2, 3)
    np.testing.assert_allclose(multiple[0], single)
    np.testing.assert_allclose(
        solver.demag_field([0.0, 0.0, 0.0], MAGNETIZATION), single
    )


def test_single_triangle_field_is_finite_oriented_and_linear() -> None:
    solver = _single_triangle_solver()
    point = np.array([1.0 / 3.0, 1.0 / 3.0, 2.0])
    field = solver.demagnetizing_field(point, MAGNETIZATION)

    assert np.all(np.isfinite(field))
    assert field[2] > 0.0
    np.testing.assert_allclose(
        solver.demagnetizing_field(point, -MAGNETIZATION), -field
    )
    np.testing.assert_allclose(
        solver.demagnetizing_field(point, 3.0 * MAGNETIZATION), 3.0 * field
    )
    np.testing.assert_allclose(solver.demagnetizing_field(point, np.zeros(3)), 0.0)


def test_single_triangle_fixed_quadrature_field_normalization() -> None:
    solver = _single_triangle_solver()
    centroid = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    point = centroid + np.array([1.0, 2.0, 2.0])
    # Independently evaluated from the specified normalized seven-point rule.
    expected = np.array(
        [
            0.0029416567394983184,
            0.0057892935644011335,
            0.0058703408774000345,
        ]
    )

    obtained = solver.demagnetizing_field(point, MAGNETIZATION)

    np.testing.assert_allclose(obtained, expected, rtol=2.0e-15, atol=1.0e-17)


def test_reversing_single_triangle_winding_reverses_field() -> None:
    point = np.array([0.2, 0.4, 1.7])
    forward = _single_triangle_solver(face=(0, 1, 2)).demagnetizing_field(
        point, MAGNETIZATION
    )
    reverse = _single_triangle_solver(face=(0, 2, 1)).demagnetizing_field(
        point, MAGNETIZATION
    )

    np.testing.assert_allclose(reverse, -forward, rtol=2.0e-15, atol=1.0e-17)


def test_single_triangle_solution_is_scale_invariant() -> None:
    scale = 0.013
    point = np.array([0.2, 0.4, 1.7])
    unit_field = _single_triangle_solver().demagnetizing_field(
        point, MAGNETIZATION
    )
    scaled_field = _single_triangle_solver(
        TRIANGLE_VERTICES * scale
    ).demagnetizing_field(point * scale, MAGNETIZATION)

    np.testing.assert_allclose(scaled_field, unit_field, rtol=2.0e-14, atol=1.0e-15)


def test_single_triangle_solution_is_translation_invariant() -> None:
    translation = np.array([0.25, -0.5, 0.75])
    point = np.array([0.2, 0.4, 1.7])
    original = _single_triangle_solver().demagnetizing_field(point, MAGNETIZATION)
    translated = _single_triangle_solver(
        TRIANGLE_VERTICES + translation
    ).demagnetizing_field(point + translation, MAGNETIZATION)

    np.testing.assert_allclose(translated, original, rtol=2.0e-14, atol=1.0e-15)


def test_far_field_difference_from_centroid_solver_decreases_with_distance() -> None:
    mesh = TriangleMesh(TRIANGLE_VERTICES, [[0, 1, 2]])
    centroid_solver = SurfaceChargeSolver(mesh)
    quadrature_solver = TriangleQuadratureSolver(mesh)
    relative_differences = []

    for distance in (2.0, 4.0, 8.0, 16.0):
        point = np.array([1.0 / 3.0, 1.0 / 3.0, distance])
        centroid = centroid_solver.demagnetizing_field(point, MAGNETIZATION)
        quadrature = quadrature_solver.demagnetizing_field(point, MAGNETIZATION)
        relative_differences.append(
            np.linalg.norm(centroid - quadrature) / np.linalg.norm(quadrature)
        )

    assert all(
        farther < nearer
        for nearer, farther in zip(relative_differences, relative_differences[1:])
    )
    assert relative_differences[-1] < 1.0e-3


def test_solver_caches_owned_read_only_quadrature_geometry() -> None:
    vertices = TRIANGLE_VERTICES.copy()
    faces = np.array([[0, 1, 2]])
    mesh = TriangleMesh(vertices, faces)
    solver = TriangleQuadratureSolver(mesh)
    expected_nodes = solver._quadrature_points.copy()

    vertices[:] = 17.0
    faces[:] = [2, 1, 0]

    assert solver._quadrature_points.shape == (1, 7, 3)
    assert not solver._quadrature_points.flags.writeable
    assert not solver._areas.flags.writeable
    assert not solver._normals.flags.writeable
    assert not solver._weights.flags.writeable
    np.testing.assert_array_equal(solver._quadrature_points, expected_nodes)
    with pytest.raises(ValueError, match="read-only"):
        solver._quadrature_points[0, 0, 0] = 123.0


def test_solver_mesh_cannot_be_reassigned_and_cached_field_stays_coherent() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=2)
    solver = TriangleQuadratureSolver(mesh)
    point = np.array([0.1, -0.2, 0.15])
    expected = solver.demagnetizing_field(point, MAGNETIZATION)

    with pytest.raises(AttributeError):
        solver.mesh = triangulated_sphere(2.0, subdivisions=2)

    assert solver.mesh is mesh
    np.testing.assert_array_equal(
        solver.demagnetizing_field(point, MAGNETIZATION), expected
    )


def test_solver_rejects_point_at_quadrature_node() -> None:
    solver = _single_triangle_solver()
    node = solver._quadrature_points[0, 0]

    with pytest.raises(ValueError, match="quadrature node"):
        solver.demagnetizing_field(node, MAGNETIZATION)


def test_solver_rejects_nonfinite_near_quadrature_node_kernel() -> None:
    solver = _single_triangle_solver()
    point = solver._quadrature_points[0, 0] + np.array([0.0, 0.0, 1.0e-300])

    with pytest.raises(FloatingPointError, match="too close.*safe floating-point"):
        solver.demagnetizing_field(point, MAGNETIZATION)


def test_solver_rejects_empty_mesh() -> None:
    mesh = TriangleMesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))

    with pytest.raises(ValueError, match="at least one triangular face"):
        TriangleQuadratureSolver(mesh)


@pytest.mark.parametrize(
    "points", [np.zeros((2, 2)), np.zeros(4), [0.0, np.nan, 0.0]]
)
def test_solver_rejects_invalid_points(points: object) -> None:
    with pytest.raises(ValueError):
        _single_triangle_solver().demagnetizing_field(points, MAGNETIZATION)


@pytest.mark.parametrize(
    "magnetization", [np.zeros((1, 3)), np.zeros(2), [0.0, np.inf, 0.0]]
)
def test_solver_rejects_invalid_magnetization(magnetization: object) -> None:
    with pytest.raises(ValueError):
        _single_triangle_solver().demagnetizing_field(
            [0.2, 0.4, 1.7], magnetization
        )
