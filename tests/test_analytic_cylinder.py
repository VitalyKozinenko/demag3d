import numpy as np
import pytest

from demag3d.solvers.analytic import (
    cylinder_axis_demagnetizing_field,
    cylinder_center_demagnetizing_factor,
    cylinder_center_demagnetizing_field,
)


def test_center_formula_matches_full_axis_formula() -> None:
    radius, length, Mz = 0.7, 2.3, 4.2e5
    np.testing.assert_allclose(
        cylinder_center_demagnetizing_field(radius, length, Mz),
        cylinder_axis_demagnetizing_field(0.0, radius, length, Mz),
    )


def test_very_long_cylinder_center_field_approaches_zero() -> None:
    Mz = 3.0e5
    field = cylinder_center_demagnetizing_field(1.0, 1.0e6, Mz)
    np.testing.assert_allclose(field, 0.0, atol=1e-6 * abs(Mz))


def test_very_long_cylinder_center_factor_remains_positive() -> None:
    factor = cylinder_center_demagnetizing_factor(1.0, 1.0e9)
    assert factor > 0.0
    assert factor == pytest.approx(2.0e-18, rel=1.0e-15)


def test_very_thin_cylinder_center_field_approaches_minus_magnetization() -> None:
    Mz = 3.0e5
    field = cylinder_center_demagnetizing_field(1.0, 1.0e-6, Mz)
    np.testing.assert_allclose(field, -Mz, rtol=1e-6)


def test_reversing_cylinder_magnetization_reverses_field() -> None:
    positive = cylinder_axis_demagnetizing_field(0.2, 0.8, 2.0, 9.0)
    negative = cylinder_axis_demagnetizing_field(0.2, 0.8, 2.0, -9.0)
    np.testing.assert_allclose(negative, -positive)


def test_axis_field_matches_independent_nonzero_position_reference() -> None:
    # From the two end-cap terms with d_plus=0.5 and d_minus=1.5.
    field = cylinder_axis_demagnetizing_field(0.5, 1.0, 2.0, 1.0)
    assert field == pytest.approx(-0.3603680551, abs=5.0e-11)


@pytest.mark.parametrize("radius", [0.0, -1.0])
def test_cylinder_rejects_nonpositive_radius(radius: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(0.0, radius, 2.0, 1.0)
    with pytest.raises(ValueError):
        cylinder_center_demagnetizing_factor(radius, 2.0)


@pytest.mark.parametrize("length", [0.0, -1.0])
def test_cylinder_rejects_nonpositive_length(length: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(0.0, 1.0, length, 1.0)
    with pytest.raises(ValueError):
        cylinder_center_demagnetizing_factor(1.0, length)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_cylinder_rejects_nonfinite_radius(invalid: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(0.0, invalid, 2.0, 1.0)
    with pytest.raises(ValueError):
        cylinder_center_demagnetizing_factor(invalid, 2.0)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_cylinder_rejects_nonfinite_length(invalid: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(0.0, 1.0, invalid, 1.0)
    with pytest.raises(ValueError):
        cylinder_center_demagnetizing_factor(1.0, invalid)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_cylinder_rejects_nonfinite_axial_position(invalid: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(invalid, 1.0, 2.0, 1.0)


@pytest.mark.parametrize("z", [-1.0, 1.0, -1.1, 1.1])
def test_cylinder_rejects_end_surface_and_exterior_positions(z: float) -> None:
    with pytest.raises(ValueError):
        cylinder_axis_demagnetizing_field(z, 1.0, 2.0, 1.0)
