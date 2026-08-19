import numpy as np

from demag3d.fields import MU_0, local_ddf_field, magnetization_induced_B_macro
from demag3d.tensor import apply_demagnetization_tensor, ddf_tensor


def test_doubling_magnetization_doubles_demag_and_macro_fields() -> None:
    magnetization = np.array([3.0, -6.0, 9.0])
    N = np.diag([0.1, 0.2, 0.7])
    H_demag = apply_demagnetization_tensor(N, magnetization)
    doubled_H = apply_demagnetization_tensor(N, 2.0 * magnetization)
    np.testing.assert_allclose(doubled_H, 2.0 * H_demag)
    np.testing.assert_allclose(
        magnetization_induced_B_macro(doubled_H, 2.0 * magnetization),
        2.0 * magnetization_induced_B_macro(H_demag, magnetization),
    )


def test_demagnetization_tensor_obeys_sign_convention() -> None:
    N = np.array([[0.2, 0.1, 0.0], [0.0, 0.3, -0.2], [0.1, 0.0, 0.5]])
    magnetization = np.array([2.0, -1.0, 4.0])
    np.testing.assert_allclose(
        apply_demagnetization_tensor(N, magnetization), -(N @ magnetization)
    )


def test_spherical_demagnetization_tensor_has_zero_ddf_tensor() -> None:
    np.testing.assert_allclose(ddf_tensor(np.eye(3) / 3.0), np.zeros((3, 3)), atol=1e-15)


def test_macro_field_uses_mu_0() -> None:
    H_demag = np.array([1.0, 2.0, 3.0])
    magnetization = np.array([4.0, 5.0, 6.0])
    np.testing.assert_allclose(
        magnetization_induced_B_macro(H_demag, magnetization),
        MU_0 * (H_demag + magnetization),
    )


def test_field_helpers_accept_single_vectors() -> None:
    H_demag = np.array([1.0, 2.0, 3.0])
    magnetization = np.array([4.0, 5.0, 6.0])
    np.testing.assert_allclose(
        magnetization_induced_B_macro(H_demag, magnetization),
        MU_0 * np.array([5.0, 7.0, 9.0]),
    )
    np.testing.assert_allclose(
        local_ddf_field(H_demag, magnetization),
        MU_0 * (H_demag + magnetization / 3.0),
    )


def test_field_helpers_broadcast_arrays_with_vector_final_dimension() -> None:
    H_demag = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    magnetization = np.array([3.0, 6.0, 9.0])
    np.testing.assert_allclose(
        magnetization_induced_B_macro(H_demag, magnetization),
        MU_0 * (H_demag + magnetization),
    )
    np.testing.assert_allclose(
        local_ddf_field(H_demag, magnetization),
        MU_0 * (H_demag + magnetization / 3.0),
    )


def test_tensor_helper_broadcasts_batched_tensors_and_vectors() -> None:
    tensors = np.array([np.diag([0.1, 0.2, 0.7]), np.diag([0.3, 0.3, 0.4])])
    magnetizations = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expected = np.array([-(tensors[i] @ magnetizations[i]) for i in range(2)])
    np.testing.assert_allclose(
        apply_demagnetization_tensor(tensors, magnetizations), expected
    )


def test_nonzero_ddf_tensor_and_field_have_expected_sign() -> None:
    N = np.diag([0.0, 1.0 / 3.0, 1.0])
    magnetization = np.array([1.0, 2.0, 3.0])
    K_ddf = ddf_tensor(N)
    np.testing.assert_allclose(K_ddf, np.diag([1.0 / 3.0, 0.0, -2.0 / 3.0]))
    np.testing.assert_allclose(
        local_ddf_field(
            apply_demagnetization_tensor(N, magnetization), magnetization
        ),
        MU_0 * np.array([1.0 / 3.0, 0.0, -2.0]),
    )
