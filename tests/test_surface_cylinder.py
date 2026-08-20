import numpy as np
import pytest

from demag3d.geometry import triangulated_cylinder
from demag3d.solvers import (
    SurfaceChargeSolver,
    cylinder_axis_demagnetizing_field,
)


RESOLUTIONS = ((16, 4), (32, 8), (64, 16))


def _axis_fields(n_azimuth: int, n_radial: int) -> np.ndarray:
    mesh = triangulated_cylinder(
        radius=1.0,
        length=2.0,
        n_azimuth=n_azimuth,
        n_axial=1,
        n_radial=n_radial,
    )
    return SurfaceChargeSolver(mesh).demagnetizing_field(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], [0.0, 0.0, 1.0]
    )


def test_exact_center_reference_has_independently_specified_value() -> None:
    exact = cylinder_axis_demagnetizing_field(0.0, 1.0, 2.0, 1.0)
    assert exact == pytest.approx(-0.2928932188134524, abs=1e-15)


def test_refined_cylinder_axis_fields_have_symmetry_sign_and_accuracy() -> None:
    fields = _axis_fields(64, 16)
    exact = cylinder_axis_demagnetizing_field(
        np.array([0.0, 0.5]), 1.0, 2.0, 1.0
    )
    np.testing.assert_allclose(fields[:, :2], 0.0, atol=1e-14)
    assert np.all(fields[:, 2] < 0.0)
    assert fields[0, 2] == pytest.approx(exact[0], rel=0.002)
    assert fields[1, 2] == pytest.approx(exact[1], rel=0.002)


def test_cylinder_axis_field_error_decreases_with_refinement() -> None:
    exact = cylinder_axis_demagnetizing_field(
        np.array([0.0, 0.5]), 1.0, 2.0, 1.0
    )
    errors = np.array(
        [np.abs(_axis_fields(n_azimuth, n_radial)[:, 2] - exact)
         for n_azimuth, n_radial in RESOLUTIONS]
    )
    assert np.all(errors[1:] < errors[:-1])


def test_cylinder_ddf_geometry_factor_error_decreases_with_refinement() -> None:
    x_exact = 0.0404401145198809
    numerical_h_z = np.array(
        [_axis_fields(n_azimuth, n_radial)[0, 2]
         for n_azimuth, n_radial in RESOLUTIONS]
    )
    numerical_n_z = -numerical_h_z
    numerical_x = 1.0 / 3.0 - numerical_n_z
    relative_errors = np.abs(numerical_x - x_exact) / abs(x_exact)

    # x is the cancellation residual 1/3 - N_z, so its relative error is
    # larger than the relative error in H_demag even as both converge.
    assert np.all(relative_errors[1:] < relative_errors[:-1])
    assert relative_errors[-1] < 0.01


def test_axial_cylinder_field_is_independent_of_side_axial_subdivision() -> None:
    common = {
        "radius": 1.0,
        "length": 2.0,
        "n_azimuth": 32,
        "n_radial": 8,
    }
    point = [0.0, 0.0, 0.35]
    magnetization = [0.0, 0.0, 1.0]
    coarse_axial = SurfaceChargeSolver(
        triangulated_cylinder(n_axial=1, **common)
    ).demagnetizing_field(point, magnetization)
    refined_axial = SurfaceChargeSolver(
        triangulated_cylinder(n_axial=5, **common)
    ).demagnetizing_field(point, magnetization)

    np.testing.assert_allclose(refined_axial, coarse_axial, rtol=1e-14, atol=1e-14)


def test_cylinder_centroid_solution_is_scale_invariant() -> None:
    subdivisions = {"n_azimuth": 32, "n_axial": 1, "n_radial": 8}
    unit_mesh = triangulated_cylinder(1.0, 2.0, **subdivisions)
    scaled_mesh = triangulated_cylinder(0.01, 0.02, **subdivisions)
    magnetization = np.array([0.0, 0.0, 1.0])
    unit_field = SurfaceChargeSolver(unit_mesh).demagnetizing_field(
        [0.0, 0.0, 0.5], magnetization
    )
    scaled_field = SurfaceChargeSolver(scaled_mesh).demagnetizing_field(
        [0.0, 0.0, 0.005], magnetization
    )
    np.testing.assert_allclose(scaled_field, unit_field, rtol=1e-13, atol=1e-14)
