from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from demag3d import (
    MU_0,
    AxisymmetricFieldMap,
    AxisymmetricGrid,
    axisymmetric_grid_from_profile,
    evaluate_axisymmetric_field_map,
    profile_radius_at_z,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import (
    AdaptiveConvergenceError,
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
    cylinder_axis_demagnetizing_field,
)


CYLINDER_PROFILE = np.array([[0.0, 1.0], [2.0, 1.0]])


def _exact_axial_cap_field(
    mesh: object, point: np.ndarray
) -> float:
    """Return exact axial cap field from signed solid angles in test code."""

    h_z = 0.0
    for face, normal in zip(mesh.faces, mesh.face_normals):
        if abs(normal[2]) < 0.5:
            continue
        a, b, c = mesh.vertices[face] - point
        numerator = np.dot(a, np.cross(b, c))
        denominator = (
            np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
            + np.dot(a, b) * np.linalg.norm(c)
            + np.dot(b, c) * np.linalg.norm(a)
            + np.dot(c, a) * np.linalg.norm(b)
        )
        signed_solid_angle = 2.0 * np.arctan2(numerator, denominator)
        # For axial unit M on either outward-wound cap, sigma*n_z = 1.
        h_z -= signed_solid_angle / (4.0 * np.pi)
    return h_z


@pytest.mark.parametrize(
    ("profile", "z", "expected"),
    [
        ([[0.0, 1.0], [2.0, 1.0]], [0.0, 0.4, 2.0], [1.0, 1.0, 1.0]),
        ([[0.0, 0.0], [2.0, 1.0]], [0.0, 0.5, 2.0], [0.0, 0.25, 1.0]),
        (
            [[0.0, 0.2], [1.0, 1.0], [3.0, 0.5]],
            [0.0, 0.5, 1.0, 2.0, 3.0],
            [0.2, 0.6, 1.0, 0.75, 0.5],
        ),
    ],
)
def test_profile_radius_uses_piecewise_linear_interpolation(
    profile: object, z: object, expected: object
) -> None:
    np.testing.assert_allclose(profile_radius_at_z(profile, z), expected)


def test_profile_radius_preserves_scalar_result_and_rejects_extrapolation() -> None:
    assert profile_radius_at_z(CYLINDER_PROFILE, 0.25) == 1.0
    with pytest.raises(ValueError, match="within"):
        profile_radius_at_z(CYLINDER_PROFILE, -np.finfo(float).eps)
    with pytest.raises(ValueError, match="within"):
        profile_radius_at_z(CYLINDER_PROFILE, 2.1)


@pytest.mark.parametrize("name", ["n_r", "n_z"])
@pytest.mark.parametrize("value", [1, 2.0, True, np.int64(-1)])
def test_grid_constructor_rejects_invalid_counts_without_truncation(
    name: str, value: object
) -> None:
    arguments = {"n_r": 3, "n_z": 3, name: value}
    with pytest.raises(ValueError, match=name):
        axisymmetric_grid_from_profile(CYLINDER_PROFILE, **arguments)


@pytest.mark.parametrize("margin", [-1.0, np.nan, np.inf, True, [0.0]])
def test_grid_constructor_rejects_invalid_target_boundary_margin(
    margin: object,
) -> None:
    with pytest.raises(ValueError, match="target_boundary_margin"):
        axisymmetric_grid_from_profile(
            CYLINDER_PROFILE,
            target_boundary_margin=margin,  # type: ignore[arg-type]
        )


def test_grid_retains_owned_immutable_target_profile_provenance() -> None:
    source_profile = np.array(
        [[0.0, 0.0], [1.0, 0.8], [2.0, 1.0]], dtype=float
    )
    expected_profile = source_profile.copy()
    grid = axisymmetric_grid_from_profile(source_profile, n_r=5, n_z=9)

    np.testing.assert_array_equal(grid.target_profile, expected_profile)
    source_profile[1] = (1.0, 0.2)
    np.testing.assert_array_equal(grid.target_profile, expected_profile)
    with pytest.raises(ValueError, match="read-only"):
        grid.target_profile[1, 1] = 0.3

    reproduced = axisymmetric_grid_from_profile(
        grid.target_profile, n_r=5, n_z=9
    )
    np.testing.assert_array_equal(reproduced.inside_mask, grid.inside_mask)
    np.testing.assert_array_equal(reproduced.valid_mask, grid.valid_mask)
    np.testing.assert_array_equal(
        reproduced.target_boundary_clearance,
        grid.target_boundary_clearance,
    )


def test_cylinder_grid_indexing_inside_mask_and_clearance_are_analytical() -> None:
    grid = axisymmetric_grid_from_profile(
        CYLINDER_PROFILE, n_r=6, n_z=21
    )

    assert grid.shape == (21, 6)
    np.testing.assert_array_equal(grid.r, np.linspace(0.0, 1.0, 6))
    np.testing.assert_array_equal(grid.z, np.linspace(0.0, 2.0, 21))
    assert not np.any(grid.inside_mask[[0, -1]])
    assert not np.any(grid.inside_mask[:, -1])
    assert np.all(grid.inside_mask[1:-1, 0])
    assert np.array_equal(grid.valid_mask, grid.inside_mask)
    assert np.all(
        np.isnan(grid.target_boundary_clearance[~grid.inside_mask])
    )

    examples = {
        (10, 0): 1.0,
        (10, 4): 0.2,
        (1, 1): 0.1,
    }
    for (i_z, i_r), expected in examples.items():
        assert grid.target_boundary_clearance[i_z, i_r] == pytest.approx(
            expected
        )


def test_sloped_profile_clearance_uses_distance_to_segment_not_radial_gap() -> None:
    grid = axisymmetric_grid_from_profile(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]], n_r=3, n_z=5
    )

    # At (z, r)=(0.5, 0), the perpendicular distance to r=z is sqrt(1/8).
    assert grid.inside_mask[1, 0]
    assert grid.target_boundary_clearance[1, 0] == pytest.approx(
        np.sqrt(1.0 / 8.0)
    )
    assert not grid.inside_mask[1, 1]  # Exactly on the sloped side profile.
    assert np.isnan(grid.target_boundary_clearance[1, 1])


def test_endpoint_tip_and_cap_boundaries_are_not_inside() -> None:
    bottom_tip = axisymmetric_grid_from_profile(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]], n_r=3, n_z=5
    )
    top_tip = axisymmetric_grid_from_profile(
        [[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]], n_r=3, n_z=5
    )

    assert not np.any(bottom_tip.inside_mask[0])
    assert not np.any(bottom_tip.inside_mask[-1])
    assert not np.any(top_tip.inside_mask[0])
    assert not np.any(top_tip.inside_mask[-1])
    assert bottom_tip.inside_mask[1, 0]
    assert top_tip.inside_mask[-2, 0]


def test_target_boundary_margin_filters_sampling_without_changing_coordinates() -> None:
    margins = (0.0, 0.05, 0.1)
    grids = [
        axisymmetric_grid_from_profile(
            CYLINDER_PROFILE,
            n_r=21,
            n_z=41,
            target_boundary_margin=margin,
        )
        for margin in margins
    ]

    for smaller, larger in zip(grids, grids[1:]):
        np.testing.assert_array_equal(larger.r, smaller.r)
        np.testing.assert_array_equal(larger.z, smaller.z)
        np.testing.assert_array_equal(larger.inside_mask, smaller.inside_mask)
        assert np.count_nonzero(larger.valid_mask) <= np.count_nonzero(
            smaller.valid_mask
        )
        assert np.all(~larger.valid_mask | smaller.valid_mask)
    for margin, grid in zip(margins, grids):
        assert (
            np.min(grid.target_boundary_clearance[grid.valid_mask]) >= margin
        )


def test_target_clearance_is_distinct_from_finite_polygon_mesh_clearance() -> None:
    radius = 1.0
    radial_coordinate = 0.5
    n_azimuth = 8
    grid = axisymmetric_grid_from_profile(
        [[0.0, radius], [2.0, radius]], n_r=3, n_z=3
    )

    target_clearance = grid.target_boundary_clearance[1, 1]
    polygon_side_clearance = (radius - radial_coordinate) * np.cos(
        np.pi / n_azimuth
    )
    assert target_clearance == pytest.approx(0.5)
    assert polygon_side_clearance == pytest.approx(0.5 * np.cos(np.pi / 8.0))
    assert polygon_side_clearance < target_clearance


def _synthetic_map() -> AxisymmetricFieldMap:
    grid = axisymmetric_grid_from_profile(
        CYLINDER_PROFILE, n_r=4, n_z=5, target_boundary_margin=0.2
    )
    field = np.zeros(grid.shape + (3,))
    i_z, i_r = np.indices(grid.shape)
    field[..., 0] = i_z + 0.1 * i_r
    field[..., 1] = -2.0 * i_z + i_r
    field[..., 2] = 0.5 + i_z - 3.0 * i_r
    return AxisymmetricFieldMap(grid, [0.3, -0.4, 1.2], field)


def test_field_map_ddf_parallel_factors_and_components_use_independent_formulas() -> None:
    field_map = _synthetic_map()
    valid = field_map.grid.valid_mask
    magnetization = np.array([0.3, -0.4, 1.2])
    h_valid = field_map.H_demag[valid]
    expected_b = MU_0 * (h_valid + magnetization / 3.0)
    expected_n = -(h_valid @ magnetization) / (magnetization @ magnetization)
    expected_x = 1.0 / 3.0 - expected_n

    np.testing.assert_allclose(field_map.B_DDF[valid], expected_b)
    np.testing.assert_allclose(field_map.N_parallel[valid], expected_n)
    np.testing.assert_allclose(field_map.x_parallel[valid], expected_x)
    np.testing.assert_array_equal(field_map.H_r[valid], h_valid[:, 0])
    np.testing.assert_array_equal(field_map.H_phi[valid], h_valid[:, 1])
    np.testing.assert_array_equal(field_map.H_z[valid], h_valid[:, 2])
    np.testing.assert_array_equal(field_map.B_DDF_r[valid], expected_b[:, 0])
    np.testing.assert_array_equal(field_map.B_DDF_phi[valid], expected_b[:, 1])
    np.testing.assert_array_equal(field_map.B_DDF_z[valid], expected_b[:, 2])


def test_field_map_forces_nan_at_every_invalid_spatial_cell() -> None:
    field_map = _synthetic_map()
    invalid = ~field_map.grid.valid_mask

    assert np.all(np.isnan(field_map.H_demag[invalid]))
    assert np.all(np.isnan(field_map.B_DDF[invalid]))
    assert np.all(np.isnan(field_map.N_parallel[invalid]))
    assert np.all(np.isnan(field_map.x_parallel[invalid]))


def test_zero_magnetization_has_zero_ddf_but_undefined_parallel_factors() -> None:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=3, n_z=3)
    field_map = AxisymmetricFieldMap(
        grid, np.zeros(3), np.zeros(grid.shape + (3,))
    )

    np.testing.assert_array_equal(field_map.H_demag[grid.valid_mask], 0.0)
    np.testing.assert_array_equal(field_map.B_DDF[grid.valid_mask], 0.0)
    with pytest.raises(ValueError, match="zero magnetization"):
        _ = field_map.N_parallel
    with pytest.raises(ValueError, match="zero magnetization"):
        _ = field_map.x_parallel


@pytest.mark.parametrize("scale", [1.0e-200, 1.0e200])
def test_parallel_factors_are_scale_safe_for_finite_nonzero_magnetization(
    scale: float,
) -> None:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=3, n_z=3)
    magnetization = scale * np.array([0.3, -0.4, 1.2])
    field = np.zeros(grid.shape + (3,))
    field[grid.valid_mask] = -0.25 * magnetization
    field_map = AxisymmetricFieldMap(grid, magnetization, field)

    np.testing.assert_allclose(field_map.N_parallel[grid.valid_mask], 0.25)
    np.testing.assert_allclose(
        field_map.x_parallel[grid.valid_mask], 1.0 / 3.0 - 0.25
    )


def test_grid_and_field_map_public_arrays_are_immutable_and_own_input_data() -> None:
    field_map = _synthetic_map()
    grid = field_map.grid
    arrays = [
        grid.r,
        grid.z,
        grid.inside_mask,
        grid.valid_mask,
        grid.target_profile,
        grid.target_boundary_clearance,
        field_map.magnetization,
        field_map.H_demag,
        field_map.B_DDF,
        field_map.N_parallel,
        field_map.x_parallel,
    ]
    assert all(not array.flags.writeable for array in arrays)
    for array in arrays:
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 0
    with pytest.raises(FrozenInstanceError):
        field_map.grid = grid


def test_direct_grid_and_field_map_construction_own_all_source_arrays() -> None:
    generated = axisymmetric_grid_from_profile(
        CYLINDER_PROFILE, n_r=3, n_z=3
    )
    sources = {
        "profile": np.array(generated.target_profile, copy=True),
        "r": np.array(generated.r, copy=True),
        "z": np.array(generated.z, copy=True),
        "inside": np.array(generated.inside_mask, copy=True),
        "valid": np.array(generated.valid_mask, copy=True),
        "clearance": np.array(
            generated.target_boundary_clearance, copy=True
        ),
    }
    grid = AxisymmetricGrid(
        sources["profile"],
        sources["r"],
        sources["z"],
        sources["inside"],
        sources["valid"],
        sources["clearance"],
    )
    expected_grid_arrays = tuple(
        np.array(array, copy=True)
        for array in (
            grid.target_profile,
            grid.r,
            grid.z,
            grid.inside_mask,
            grid.valid_mask,
            grid.target_boundary_clearance,
        )
    )

    magnetization = np.array([0.3, -0.4, 1.2])
    h_demag = np.zeros(grid.shape + (3,))
    field_map = AxisymmetricFieldMap(grid, magnetization, h_demag)
    expected_magnetization = magnetization.copy()
    expected_h_demag = np.array(field_map.H_demag, copy=True)

    sources["profile"][0, 1] = 0.5
    sources["r"][0] = 0.2
    sources["z"][0] = -1.0
    sources["inside"][:] = False
    sources["valid"][:] = False
    sources["clearance"][:] = 99.0
    magnetization[:] = 0.0
    h_demag[:] = 99.0

    for stored, expected in zip(
        (
            grid.target_profile,
            grid.r,
            grid.z,
            grid.inside_mask,
            grid.valid_mask,
            grid.target_boundary_clearance,
        ),
        expected_grid_arrays,
    ):
        np.testing.assert_array_equal(stored, expected)
    np.testing.assert_array_equal(field_map.magnetization, expected_magnetization)
    np.testing.assert_array_equal(field_map.H_demag, expected_h_demag)


def test_evaluation_scatter_order_matches_independent_single_point_calls() -> None:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=4, n_z=5)
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(CYLINDER_PROFILE, n_azimuth=16)
    )
    magnetization = np.array([0.2, -0.1, 0.7])
    field_map = evaluate_axisymmetric_field_map(solver, grid, magnetization)

    assert grid.shape == (5, 4)  # Deliberately n_z != n_r.
    for i_z, i_r in zip(*np.nonzero(grid.valid_mask)):
        point = [grid.r[i_r], 0.0, grid.z[i_z]]
        expected = solver.demagnetizing_field(point, magnetization)
        np.testing.assert_array_equal(field_map.H_demag[i_z, i_r], expected)


def test_evaluation_accepts_adaptive_solver_without_special_case() -> None:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=2, n_z=3)
    solver = AdaptiveTriangleQuadratureSolver(
        triangulated_surface_of_revolution(CYLINDER_PROFILE, n_azimuth=16),
        rtol=1.0e-5,
        atol=1.0e-10,
        max_depth=8,
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, [0.0, 0.0, 1.0])

    expected = solver.demagnetizing_field([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(field_map.H_demag[1, 0], expected)
    np.testing.assert_array_equal(
        field_map.grid.target_profile, CYLINDER_PROFILE
    )


def test_empty_valid_grid_returns_nan_map_without_calling_solver() -> None:
    grid = axisymmetric_grid_from_profile(
        CYLINDER_PROFILE, n_r=3, n_z=3, target_boundary_margin=2.0
    )

    class MustNotBeCalled:
        def demagnetizing_field(self, points: object, magnetization: object) -> None:
            raise AssertionError("solver should not be called")

    field_map = evaluate_axisymmetric_field_map(
        MustNotBeCalled(), grid, [0.0, 0.0, 1.0]
    )
    assert not np.any(grid.valid_mask)
    assert np.all(np.isnan(field_map.H_demag))
    assert np.all(np.isnan(field_map.B_DDF))


def test_solver_failure_propagates_without_partial_map_semantics() -> None:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=3, n_z=3)

    class FailingSolver:
        def demagnetizing_field(self, points: object, magnetization: object) -> None:
            raise AdaptiveConvergenceError("intentional test failure")

    with pytest.raises(AdaptiveConvergenceError, match="intentional"):
        evaluate_axisymmetric_field_map(
            FailingSolver(), grid, [0.0, 0.0, 1.0]
        )


def test_piecewise_spherical_field_map_converges_toward_smooth_sphere() -> None:
    magnetization = np.array([0.0, 0.0, 1.0])
    h_errors = []
    b_errors = []

    for n_meridional, n_azimuth in ((4, 16), (8, 32)):
        z = np.linspace(-1.0, 1.0, n_meridional + 1)
        profile = np.column_stack((z, np.sqrt(np.maximum(0.0, 1.0 - z**2))))
        grid = axisymmetric_grid_from_profile(
            profile, n_r=3, n_z=5, target_boundary_margin=0.15
        )
        solver = TriangleQuadratureSolver(
            triangulated_surface_of_revolution(profile, n_azimuth)
        )
        field_map = evaluate_axisymmetric_field_map(solver, grid, magnetization)
        valid = grid.valid_mask
        h_errors.append(
            np.max(
                np.linalg.norm(
                    field_map.H_demag[valid] + magnetization / 3.0, axis=1
                )
            )
        )
        b_errors.append(np.max(np.linalg.norm(field_map.B_DDF[valid], axis=1)))

    assert h_errors[1] < h_errors[0]
    assert b_errors[1] < b_errors[0]
    assert h_errors[1] < 0.03


def test_cylinder_center_map_matches_exact_fixed_polygon_field_and_factors() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    grid = axisymmetric_grid_from_profile(profile, n_r=2, n_z=3)
    solver = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=2.0e-8, atol=1.0e-12, max_depth=10
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, [0.0, 0.0, 1.0])
    exact_polygon_h_z = _exact_axial_cap_field(mesh, np.zeros(3))
    smooth_cylinder_h_z = float(
        cylinder_axis_demagnetizing_field(0.0, radius=1.0, length=2.0, Mz=1.0)
    )

    assert exact_polygon_h_z == pytest.approx(-0.292609179704953, abs=5.0e-15)
    assert field_map.H_z[1, 0] == pytest.approx(exact_polygon_h_z, abs=5.0e-10)
    assert field_map.N_parallel[1, 0] == pytest.approx(
        -exact_polygon_h_z, abs=5.0e-10
    )
    assert field_map.x_parallel[1, 0] == pytest.approx(
        1.0 / 3.0 + exact_polygon_h_z, abs=5.0e-10
    )
    assert exact_polygon_h_z != pytest.approx(smooth_cylinder_h_z, abs=1.0e-4)


def test_cylinder_axis_map_matches_smooth_analytical_field_and_center_factor() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    grid = axisymmetric_grid_from_profile(profile, n_r=2, n_z=5)
    solver = AdaptiveTriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=64),
        rtol=2.0e-6,
        atol=1.0e-10,
        max_depth=9,
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, [0.0, 0.0, 1.0])
    exact_h_z = cylinder_axis_demagnetizing_field(
        grid.z[1:-1], radius=1.0, length=2.0, Mz=1.0
    )

    np.testing.assert_allclose(field_map.H_z[1:-1, 0], exact_h_z, atol=3.5e-4)
    np.testing.assert_allclose(field_map.H_r[1:-1, 0], 0.0, atol=1.0e-9)
    np.testing.assert_allclose(field_map.H_phi[1:-1, 0], 0.0, atol=1.0e-9)
    assert field_map.N_parallel[2, 0] == pytest.approx(
        0.2928932188134524, abs=3.5e-4
    )
    assert field_map.x_parallel[2, 0] == pytest.approx(
        0.0404401145198809, abs=3.5e-4
    )


def test_octahedral_center_map_has_exact_symmetry_field_and_zero_ddf() -> None:
    profile = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    magnetization = np.array([0.3, -0.4, 1.2])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=4)
    grid = axisymmetric_grid_from_profile(profile, n_r=2, n_z=3)
    solver = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1.0e-9, atol=1.0e-12, max_depth=8
    )
    field_map = evaluate_axisymmetric_field_map(
        solver, grid, magnetization
    )

    assert grid.valid_mask[1, 0]
    np.testing.assert_allclose(
        field_map.H_demag[1, 0], -magnetization / 3.0, atol=2.0e-10
    )
    np.testing.assert_allclose(field_map.B_DDF[1, 0], 0.0, atol=3.0e-16)
    assert field_map.N_parallel[1, 0] == pytest.approx(1.0 / 3.0, abs=2.0e-10)
    assert field_map.x_parallel[1, 0] == pytest.approx(0.0, abs=2.0e-10)


def test_axial_magnetization_has_small_azimuthal_field_on_meridional_map() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    grid = axisymmetric_grid_from_profile(profile, n_r=4, n_z=5)
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=32)
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, [0.0, 0.0, 1.0])
    valid = grid.valid_mask
    field_scale = np.max(np.linalg.norm(field_map.H_demag[valid], axis=1))

    assert np.max(np.abs(field_map.H_phi[valid])) < 1.0e-14 * field_scale
    axis = valid & (grid.r[None, :] == 0.0)
    np.testing.assert_allclose(field_map.H_r[axis], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(field_map.H_phi[axis], 0.0, atol=1.0e-15)
    assert np.max(np.abs(field_map.H_r[valid])) > 1.0e-3
