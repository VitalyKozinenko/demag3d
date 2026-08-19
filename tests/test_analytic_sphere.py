import numpy as np

from demag3d.fields import local_ddf_field
from demag3d.solvers.analytic import sphere_demagnetizing_field


def test_sphere_demagnetizing_field_for_arbitrary_vectors() -> None:
    magnetization = np.array([[1.2, -3.4, 5.6], [-9.0, 2.0, 0.5]])
    np.testing.assert_allclose(
        sphere_demagnetizing_field(magnetization), -magnetization / 3.0
    )


def test_sphere_local_ddf_is_zero() -> None:
    magnetization = np.array([2.1e4, -8.3e3, 4.7e5])
    H_demag = sphere_demagnetizing_field(magnetization)
    np.testing.assert_allclose(local_ddf_field(H_demag, magnetization), 0.0, atol=1e-15)


def test_reversing_sphere_magnetization_reverses_field() -> None:
    magnetization = np.array([2.0, -3.0, 7.0])
    np.testing.assert_allclose(
        sphere_demagnetizing_field(-magnetization),
        -sphere_demagnetizing_field(magnetization),
    )

