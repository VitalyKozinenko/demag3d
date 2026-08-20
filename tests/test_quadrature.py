from math import factorial
from itertools import permutations

import numpy as np
import pytest

from demag3d.quadrature import DUNAVANT_DEGREE_5


def test_dunavant_degree_5_rule_structure_and_normalization() -> None:
    barycentric = DUNAVANT_DEGREE_5.barycentric_coordinates
    weights = DUNAVANT_DEGREE_5.weights

    assert barycentric.shape == (7, 3)
    assert weights.shape == (7,)
    assert np.all(np.isfinite(barycentric))
    assert np.all(barycentric >= -1.0e-15)
    assert np.all(barycentric <= 1.0 + 1.0e-15)
    np.testing.assert_allclose(np.sum(barycentric, axis=1), 1.0, atol=2.0e-15)
    assert np.all(weights > 0.0)
    np.testing.assert_allclose(np.sum(weights), 1.0, atol=2.0e-15)
    assert not barycentric.flags.writeable
    assert not weights.flags.writeable


def test_dunavant_degree_5_rule_is_symmetric_under_barycentric_permutations() -> None:
    barycentric = DUNAVANT_DEGREE_5.barycentric_coordinates
    weights = DUNAVANT_DEGREE_5.weights
    weighted_points = {
        (*np.round(point, 14), round(float(weight), 14))
        for point, weight in zip(barycentric, weights)
    }

    for permutation in permutations(range(3)):
        permuted = {
            (*np.round(point[list(permutation)], 14), round(float(weight), 14))
            for point, weight in zip(barycentric, weights)
        }
        assert permuted == weighted_points


MONOMIAL_EXPONENTS_THROUGH_DEGREE_5 = [
    (a, total_degree - a)
    for total_degree in range(6)
    for a in range(total_degree + 1)
]


@pytest.mark.parametrize(("a", "b"), MONOMIAL_EXPONENTS_THROUGH_DEGREE_5)
def test_dunavant_degree_5_integrates_every_monomial_through_degree_5(
    a: int, b: int
) -> None:
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    area = 0.5
    points = DUNAVANT_DEGREE_5.map_to_triangles(vertices)
    x = points[:, 0]
    y = points[:, 1]
    weights = DUNAVANT_DEGREE_5.weights

    numerical = area * np.sum(weights * x**a * y**b)
    exact = factorial(a) * factorial(b) / factorial(a + b + 2)

    np.testing.assert_allclose(numerical, exact, rtol=0.0, atol=1.0e-15)


def test_dunavant_degree_5_rule_arrays_reject_ordinary_element_assignment() -> None:
    with pytest.raises(ValueError, match="read-only"):
        DUNAVANT_DEGREE_5.weights[0] = 1.0

    with pytest.raises(ValueError, match="read-only"):
        DUNAVANT_DEGREE_5.barycentric_coordinates[0, 0] = 1.0


def test_rule_maps_barycentric_coordinates_to_physical_points() -> None:
    vertices = np.array([[1.0, 2.0, -1.0], [4.0, 2.0, 3.0], [-2.0, 5.0, 0.5]])
    expected = (
        DUNAVANT_DEGREE_5.barycentric_coordinates[:, 0, None] * vertices[0]
        + DUNAVANT_DEGREE_5.barycentric_coordinates[:, 1, None] * vertices[1]
        + DUNAVANT_DEGREE_5.barycentric_coordinates[:, 2, None] * vertices[2]
    )

    mapped = DUNAVANT_DEGREE_5.map_to_triangles(vertices)

    np.testing.assert_allclose(mapped, expected, rtol=0.0, atol=1.0e-15)
    assert not mapped.flags.writeable
