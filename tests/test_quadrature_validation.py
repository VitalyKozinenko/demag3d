import numpy as np

from demag3d.geometry import (
    TriangleMesh,
    triangulated_cylinder,
    triangulated_sphere,
)
from demag3d.solvers import (
    SurfaceChargeSolver,
    TriangleQuadratureSolver,
    cylinder_axis_demagnetizing_field,
)


CYLINDER_RESOLUTIONS = ((16, 4), (32, 8), (64, 16))
MAGNETIZATION = np.array([0.0, 0.0, 1.0])


def _both_fields(
    mesh: TriangleMesh, points: object
) -> tuple[np.ndarray, np.ndarray]:
    centroid = SurfaceChargeSolver(mesh).demagnetizing_field(points, MAGNETIZATION)
    quadrature = TriangleQuadratureSolver(mesh).demagnetizing_field(
        points, MAGNETIZATION
    )
    return centroid, quadrature


def test_quadrature_sphere_center_converges_with_symmetry_and_accuracy() -> None:
    exact = np.array([0.0, 0.0, -1.0 / 3.0])
    errors = []

    for level in (1, 2, 3, 4):
        mesh = triangulated_sphere(1.0, subdivisions=level)
        field = TriangleQuadratureSolver(mesh).demagnetizing_field(
            [0.0, 0.0, 0.0], MAGNETIZATION
        )
        np.testing.assert_allclose(field[:2], 0.0, atol=1.0e-14)
        assert field[2] < 0.0
        errors.append(np.linalg.norm(field - exact))

    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
    assert errors[-1] / np.linalg.norm(exact) < 1.0e-7


def test_both_cylinder_solvers_converge_without_assuming_one_is_always_better() -> None:
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    exact = cylinder_axis_demagnetizing_field(points[:, 2], 1.0, 2.0, 1.0)
    centroid_errors = []
    quadrature_errors = []

    for n_azimuth, n_radial in CYLINDER_RESOLUTIONS:
        mesh = triangulated_cylinder(
            1.0, 2.0, n_azimuth, n_axial=1, n_radial=n_radial
        )
        centroid, quadrature = _both_fields(mesh, points)
        np.testing.assert_allclose(centroid[:, :2], 0.0, atol=1.0e-14)
        np.testing.assert_allclose(quadrature[:, :2], 0.0, atol=1.0e-14)
        assert np.all(centroid[:, 2] < 0.0)
        assert np.all(quadrature[:, 2] < 0.0)
        centroid_errors.append(np.abs(centroid[:, 2] - exact))
        quadrature_errors.append(np.abs(quadrature[:, 2] - exact))

    assert np.all(np.asarray(centroid_errors)[1:] < centroid_errors[:-1])
    assert np.all(np.asarray(quadrature_errors)[1:] < quadrature_errors[:-1])
    assert np.all(np.asarray(centroid_errors)[-1] / np.abs(exact) < 0.002)
    assert np.all(np.asarray(quadrature_errors)[-1] / np.abs(exact) < 0.002)


def test_same_mesh_solver_differences_decrease_for_sphere_and_cylinder() -> None:
    sphere_differences = []
    for level in (1, 2, 3, 4):
        mesh = triangulated_sphere(1.0, subdivisions=level)
        centroid, quadrature = _both_fields(mesh, [0.0, 0.0, 0.0])
        sphere_differences.append(np.linalg.norm(centroid - quadrature))

    cylinder_differences = []
    for n_azimuth, n_radial in CYLINDER_RESOLUTIONS:
        mesh = triangulated_cylinder(
            1.0, 2.0, n_azimuth, n_axial=1, n_radial=n_radial
        )
        centroid, quadrature = _both_fields(mesh, [0.0, 0.0, 0.0])
        cylinder_differences.append(np.linalg.norm(centroid - quadrature))

    assert all(
        fine < coarse
        for coarse, fine in zip(sphere_differences, sphere_differences[1:])
    )
    assert all(
        fine < coarse
        for coarse, fine in zip(cylinder_differences, cylinder_differences[1:])
    )


def test_fine_cylinder_center_ddf_factor_is_sensible_for_both_solvers() -> None:
    x_exact = 0.0404401145198809
    mesh = triangulated_cylinder(
        1.0, 2.0, n_azimuth=64, n_axial=1, n_radial=16
    )
    centroid, quadrature = _both_fields(mesh, [0.0, 0.0, 0.0])
    centroid_x = 1.0 / 3.0 + centroid[2]
    quadrature_x = 1.0 / 3.0 + quadrature[2]

    assert abs(centroid_x - x_exact) / x_exact < 0.01
    assert abs(quadrature_x - x_exact) / x_exact < 0.01
