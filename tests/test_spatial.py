import numpy as np
import pytest

from demag3d import axisymmetric_spatial_grid, target_profile_volume
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver


def _profile():
    return np.array([[0.0, 0.5], [1.0, 1.0], [3.0, 1.0]])


def test_spatial_grid_has_requested_shape_and_deterministic_ordering():
    grid = axisymmetric_spatial_grid(_profile(), n_z=3, n_q=4)

    assert grid.n_cells == 12
    np.testing.assert_array_equal(grid.cell_id, np.arange(12))
    np.testing.assert_array_equal(grid.axial_index, np.repeat(np.arange(3), 4))
    np.testing.assert_array_equal(grid.q_index, np.tile(np.arange(4), 3))
    assert grid.positions.shape == (12, 3)
    assert grid.volume.shape == (12,)


def test_axial_boundaries_are_monotonic_and_equal_volume():
    grid = axisymmetric_spatial_grid(_profile(), n_z=7, n_q=5)
    boundaries = np.r_[grid.z_lo[::5], grid.z_hi[-1]]

    assert np.all(np.diff(boundaries) > 0.0)
    assert boundaries[0] == _profile()[0, 0]
    assert boundaries[-1] == _profile()[-1, 0]
    assert grid.maximum_relative_volume_mismatch < 2.0e-14
    np.testing.assert_allclose(grid.volume, np.mean(grid.volume), rtol=2.0e-14)


def test_q_intervals_cover_unit_interval_without_gaps_or_overlap():
    grid = axisymmetric_spatial_grid(_profile(), n_z=2, n_q=6)

    np.testing.assert_allclose(grid.q_lo[:6], np.arange(6) / 6.0)
    np.testing.assert_allclose(grid.q_hi[:6], np.arange(1, 7) / 6.0)
    np.testing.assert_allclose(grid.q_lo[1:6], grid.q_hi[:5])
    assert grid.q_lo[0] == 0.0
    assert grid.q_hi[5] == 1.0


def test_cell_volumes_are_positive_and_sum_to_exact_target_volume():
    profile = _profile()
    grid = axisymmetric_spatial_grid(profile, n_z=8, n_q=7)

    assert np.all(grid.volume > 0.0)
    assert np.isclose(
        grid.total_volume, target_profile_volume(profile), rtol=2.0e-15
    )


def test_representative_points_lie_strictly_inside_cells_and_liquid():
    profile = _profile()
    grid = axisymmetric_spatial_grid(profile, n_z=9, n_q=5)
    radius = np.interp(grid.z_rep, profile[:, 0], profile[:, 1])
    represented_q = (grid.r_rep / radius) ** 2

    assert np.all((grid.z_rep > grid.z_lo) & (grid.z_rep < grid.z_hi))
    assert np.all((represented_q > grid.q_lo) & (represented_q < grid.q_hi))
    assert np.all(grid.r_rep >= 0.0)
    assert np.all(grid.r_rep < radius)
    np.testing.assert_allclose(grid.positions[:, 0], grid.r_rep)
    np.testing.assert_allclose(grid.positions[:, 1], 0.0)
    np.testing.assert_allclose(grid.positions[:, 2], grid.z_rep)


def test_cylinder_axial_centroids_are_geometric_midpoints():
    profile = np.array([[2.0, 3.0], [7.0, 3.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=5, n_q=2)

    np.testing.assert_allclose(grid.z_rep[::2], np.arange(2.5, 7.0, 1.0))


def test_cone_boundaries_and_centroids_match_analytical_volume_integrals():
    profile = np.array([[0.0, 0.0], [2.0, 3.0]])
    n_z = 4
    grid = axisymmetric_spatial_grid(profile, n_z=n_z, n_q=1)
    boundaries = 2.0 * (np.arange(n_z + 1) / n_z) ** (1.0 / 3.0)
    expected_centroids = 0.75 * (
        (boundaries[1:] ** 4 - boundaries[:-1] ** 4)
        / (boundaries[1:] ** 3 - boundaries[:-1] ** 3)
    )

    np.testing.assert_allclose(np.r_[grid.z_lo, grid.z_hi[-1]], boundaries)
    np.testing.assert_allclose(grid.z_rep, expected_centroids)


def test_static_x_parallel_is_finite_at_all_representative_points():
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=3, n_q=3)
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=24)
    field = AnalyticTriangleSolver(mesh).demagnetizing_field(
        grid.positions, [0.0, 0.0, 1.0]
    )
    x_parallel = 1.0 / 3.0 + field[:, 2]

    assert x_parallel.shape == (grid.n_cells,)
    assert np.all(np.isfinite(x_parallel))


@pytest.mark.parametrize("name,value", [("n_z", 0), ("n_q", 1.5), ("n_q", True)])
def test_spatial_grid_rejects_invalid_cell_counts(name, value):
    arguments = {"n_z": 2, "n_q": 2, name: value}
    with pytest.raises(ValueError, match=name):
        axisymmetric_spatial_grid(_profile(), **arguments)
