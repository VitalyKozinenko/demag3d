from dataclasses import replace

import numpy as np
import pytest

from demag3d import (
    axisymmetric_cell_source_profiles,
    axisymmetric_spatial_grid,
    build_axisymmetric_ddf_kernel,
    target_profile_volume,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver
from demag3d.solvers.analytic import cylinder_center_demagnetizing_factor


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


def _whole_volume_x_parallel(profile, grid, n_azimuth=24):
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=n_azimuth)
    field = AnalyticTriangleSolver(mesh).demagnetizing_field(
        grid.positions, [0.0, 0.0, 1.0]
    )
    return 1.0 / 3.0 + field[:, 2]


def test_one_cell_kernel_equals_existing_local_ddf_calculation():
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=1, n_q=1)

    result = build_axisymmetric_ddf_kernel(grid, n_azimuth=24)

    assert result.kernel.shape == (1, 1)
    np.testing.assert_allclose(
        result.uniform_response,
        _whole_volume_x_parallel(profile, grid),
        rtol=0.0,
        atol=2.0e-15,
    )


def test_one_cell_cylinder_kernel_matches_smooth_analytical_center_value():
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=1, n_q=1)
    center_grid = replace(
        grid,
        q_rep=np.array([0.0]),
        r_rep=np.array([0.0]),
        positions=np.array([[0.0, 0.0, 0.0]]),
    )
    exact = 1.0 / 3.0 - cylinder_center_demagnetizing_factor(
        radius=1.0, length=2.0
    )

    result = build_axisymmetric_ddf_kernel(center_grid, n_azimuth=192)

    assert exact == pytest.approx(0.0404401145198809, abs=1.0e-16)
    # The analytical triangle solver is exact for its inscribed polygonal
    # source.  This tolerance bounds the remaining smooth-cylinder versus
    # 192-sector polygon geometry error, not triangle-integration error.
    assert result.kernel[0, 0] == pytest.approx(exact, abs=4.0e-5)


def test_source_cell_profiles_preserve_knots_and_annular_volume():
    profile = np.array(
        [[0.0, 0.7], [0.4, 0.9], [1.1, 1.0], [2.0, 1.0]]
    )
    grid = axisymmetric_spatial_grid(profile, n_z=2, n_q=3)
    cell = 2  # outer annulus of the lower axial slab

    outer, inner = axisymmetric_cell_source_profiles(grid, cell)

    assert inner is not None
    internal_knots = profile[
        (profile[:, 0] > grid.z_lo[cell])
        & (profile[:, 0] < grid.z_hi[cell]),
        0,
    ]
    np.testing.assert_array_equal(outer[1:-1, 0], internal_knots)
    np.testing.assert_array_equal(inner[1:-1, 0], internal_knots)
    volume = target_profile_volume(outer) - target_profile_volume(inner)
    np.testing.assert_allclose(volume, grid.volume[cell], rtol=3.0e-15)


def test_core_cell_has_no_inner_solid_and_correct_volume():
    grid = axisymmetric_spatial_grid(_profile(), n_z=2, n_q=4)

    outer, inner = axisymmetric_cell_source_profiles(grid, 0)

    assert inner is None
    np.testing.assert_allclose(
        target_profile_volume(outer), grid.volume[0], rtol=3.0e-15
    )


def test_small_kernel_uniform_response_reproduces_whole_geometry():
    profile = np.array(
        [[0.0, 0.6], [0.7, 1.0], [1.4, 1.0], [2.0, 0.85]]
    )
    grid = axisymmetric_spatial_grid(profile, n_z=3, n_q=3)

    result = build_axisymmetric_ddf_kernel(grid, n_azimuth=24)
    reference = _whole_volume_x_parallel(profile, grid)

    assert result.kernel.shape == (9, 9)
    assert np.all(np.isfinite(result.kernel))
    np.testing.assert_allclose(result.kernel @ np.ones(9), reference, atol=2.0e-14)
    assert result.diagnostics.solid_source_solve_count == 9
    assert result.diagnostics.source_column_count == 9


def test_equal_source_cells_cancel_internal_radial_and_axial_boundaries():
    profile = np.array([[0.0, 0.75], [1.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=2, n_q=2)
    result = build_axisymmetric_ddf_kernel(grid, n_azimuth=24)

    # All four finite source columns together are the combined liquid volume.
    np.testing.assert_allclose(
        np.sum(result.kernel, axis=1),
        _whole_volume_x_parallel(profile, grid),
        rtol=0.0,
        atol=2.0e-14,
    )


def test_local_one_third_is_added_only_to_self_entries():
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=1, n_q=2)
    result = build_axisymmetric_ddf_kernel(grid, n_azimuth=24)
    finite_cell_hz = np.empty((2, 2))
    for source in range(2):
        outer, inner = axisymmetric_cell_source_profiles(grid, source)
        outer_hz = AnalyticTriangleSolver(
            triangulated_surface_of_revolution(outer, 24)
        ).demagnetizing_field(grid.positions, [0.0, 0.0, 1.0])[:, 2]
        inner_hz = 0.0
        if inner is not None:
            inner_hz = AnalyticTriangleSolver(
                triangulated_surface_of_revolution(inner, 24)
            ).demagnetizing_field(grid.positions, [0.0, 0.0, 1.0])[:, 2]
        finite_cell_hz[:, source] = outer_hz - inner_hz

    expected = finite_cell_hz + np.eye(2) / 3.0
    np.testing.assert_allclose(result.kernel, expected, atol=2.0e-15)


def test_kernel_is_source_volume_folded_and_scale_invariant():
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=2, n_q=2)
    scaled_grid = axisymmetric_spatial_grid(3.7 * profile, n_z=2, n_q=2)

    kernel = build_axisymmetric_ddf_kernel(grid, n_azimuth=24).kernel
    scaled_kernel = build_axisymmetric_ddf_kernel(
        scaled_grid, n_azimuth=24
    ).kernel

    # A finite uniformly magnetized source has a dimensionless geometry
    # response independent of absolute scale; multiplying by volume again
    # would violate this identity.
    np.testing.assert_allclose(kernel, scaled_kernel, rtol=2.0e-14, atol=2.0e-14)
