from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from demag3d.geometry import TriangleMesh, triangulated_cylinder, triangulated_sphere
from demag3d.solvers import (
    AdaptiveConvergenceError,
    AdaptivePointDiagnostics,
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
    cylinder_axis_demagnetizing_field,
)


SQRT3 = np.sqrt(3.0)
TRIANGLE_VERTICES = np.array(
    [
        [-0.5, -SQRT3 / 6.0, 0.0],
        [0.5, -SQRT3 / 6.0, 0.0],
        [0.0, SQRT3 / 3.0, 0.0],
    ]
)
TRIANGLE_MESH = TriangleMesh(TRIANGLE_VERTICES, [[0, 1, 2]])
MAGNETIZATION = np.array([0.0, 0.0, 1.0])


def _exact_triangle_hz(
    point: float | np.ndarray, vertices: np.ndarray = TRIANGLE_VERTICES
) -> float:
    """Independent signed-solid-angle reference, used only in tests."""

    point_array = np.asarray(point, dtype=float)
    if point_array.shape == ():
        point_array = np.array([0.0, 0.0, float(point_array)])
    a, b, c = vertices - point_array
    numerator = np.dot(a, np.cross(b, c))
    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
        + np.dot(a, b) * np.linalg.norm(c)
        + np.dot(b, c) * np.linalg.norm(a)
        + np.dot(c, a) * np.linalg.norm(b)
    )
    omega = 2.0 * np.arctan2(numerator, denominator)
    assert omega < 0.0
    return float(-omega / (4.0 * np.pi))


def _adaptive_solver(**kwargs: object) -> AdaptiveTriangleQuadratureSolver:
    parameters = {"rtol": 1e-6, "atol": 1e-12, "max_depth": 12}
    parameters.update(kwargs)
    return AdaptiveTriangleQuadratureSolver(TRIANGLE_MESH, **parameters)


@pytest.mark.parametrize("height", [1.0, 0.1, 0.01])
def test_near_surface_field_matches_independent_solid_angle(height: float) -> None:
    field = _adaptive_solver().demagnetizing_field([0.0, 0.0, height], MAGNETIZATION)
    exact_hz = _exact_triangle_hz(height)

    # Largest-error-first refinement need not preserve exact threefold
    # symmetry at intermediate stopping points; transverse residuals remain
    # far below the requested field tolerance.
    np.testing.assert_allclose(field[:2], 0.0, atol=5e-10)
    assert abs(field[2] - exact_hz) / exact_hz < 5e-8


@pytest.mark.parametrize(
    "point",
    [
        [0.12, 0.03, 0.01],
        [0.0, -SQRT3 / 6.0 + 0.003, 0.01],
        [0.0, -SQRT3 / 6.0 - 0.003, 0.01],
        [0.0, SQRT3 / 3.0 - 0.006, 0.01],
        [0.0, SQRT3 / 3.0 + 0.006, 0.01],
    ],
    ids=[
        "interior",
        "edge-inside",
        "edge-outside",
        "vertex-inside",
        "vertex-outside",
    ],
)
def test_off_axis_near_surface_hz_matches_solid_angle(
    point: list[float],
) -> None:
    field, diagnostics = _adaptive_solver().demagnetizing_field_with_diagnostics(
        point, MAGNETIZATION
    )
    exact_hz = _exact_triangle_hz(np.asarray(point))

    assert np.all(np.isfinite(field))
    assert abs(field[2] - exact_hz) / abs(exact_hz) < 2e-7
    assert diagnostics[0].estimated_error <= diagnostics[0].target_error


def test_adaptive_is_orders_of_magnitude_better_than_fixed_near_surface() -> None:
    point = [0.0, 0.0, 0.01]
    exact_hz = _exact_triangle_hz(0.01)
    fixed_hz = TriangleQuadratureSolver(TRIANGLE_MESH).demagnetizing_field(
        point, MAGNETIZATION
    )[2]
    adaptive_hz = _adaptive_solver().demagnetizing_field(point, MAGNETIZATION)[2]

    fixed_error = abs(fixed_hz - exact_hz)
    adaptive_error = abs(adaptive_hz - exact_hz)
    assert adaptive_error < 1e-6 * fixed_error


def test_positive_surface_limit_trends_toward_one_half() -> None:
    exact_hz = _exact_triangle_hz(0.01)
    adaptive_hz = _adaptive_solver().demagnetizing_field(
        [0.0, 0.0, 0.01], MAGNETIZATION
    )[2]

    assert 0.48 < exact_hz < 0.5
    assert abs(adaptive_hz - 0.5) < 0.02


def test_near_point_requires_more_adaptive_work_than_far_point() -> None:
    _, diagnostics = _adaptive_solver().demagnetizing_field_with_diagnostics(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.01]], MAGNETIZATION
    )
    far, near = diagnostics

    assert near.refinement_steps > far.refinement_steps
    assert near.final_leaf_count > far.final_leaf_count
    assert near.max_depth_reached > far.max_depth_reached


def test_tolerance_tightening_improves_accuracy_and_increases_effort() -> None:
    exact_hz = _exact_triangle_hz(0.05)
    errors = []
    refinements = []
    estimators = []

    for rtol in (1e-3, 1e-5, 1e-7):
        field, diagnostics = _adaptive_solver(
            rtol=rtol, atol=1e-14
        ).demagnetizing_field_with_diagnostics([0.0, 0.0, 0.05], MAGNETIZATION)
        diagnostic = diagnostics[0]
        errors.append(abs(field[2] - exact_hz))
        refinements.append(diagnostic.refinement_steps)
        estimators.append(diagnostic.estimated_error)
        assert np.isfinite(diagnostic.estimated_error)
        assert diagnostic.estimated_error >= 0.0
        assert diagnostic.estimated_error <= diagnostic.target_error

    assert np.all(np.diff(errors) <= 0.0)
    assert np.all(np.diff(refinements) >= 0)
    assert np.all(np.diff(estimators) <= 0.0)


@pytest.mark.parametrize("max_depth", [1, 2, 3])
def test_shallow_max_depth_raises_useful_convergence_error(max_depth: int) -> None:
    solver = _adaptive_solver(
        rtol=1e-12, atol=1e-15, max_depth=max_depth
    )

    with pytest.raises(AdaptiveConvergenceError) as error:
        solver.demagnetizing_field([0.0, 0.0, 0.01], MAGNETIZATION)

    message = str(error.value)
    assert "estimated error" in message
    assert "target" in message
    assert f"max_depth={max_depth}" in message
    assert "observation point" in message


def test_cancelling_faces_require_a_nonzero_absolute_tolerance() -> None:
    cancelling_mesh = TriangleMesh(
        TRIANGLE_VERTICES, [[0, 1, 2], [0, 2, 1]]
    )
    point = [0.08, -0.04, 1.0]
    surface_charges = cancelling_mesh.face_normals @ MAGNETIZATION
    individual_field = TriangleQuadratureSolver(TRIANGLE_MESH).demagnetizing_field(
        point, MAGNETIZATION
    )
    np.testing.assert_array_equal(surface_charges, [1.0, -1.0])
    assert np.linalg.norm(individual_field) > 1e-2

    relative_only = AdaptiveTriangleQuadratureSolver(
        cancelling_mesh, rtol=1e-8, atol=0.0, max_depth=3
    )
    with pytest.raises(AdaptiveConvergenceError):
        relative_only.demagnetizing_field(point, MAGNETIZATION)

    mixed_tolerance = AdaptiveTriangleQuadratureSolver(
        cancelling_mesh, rtol=1e-8, atol=1e-8, max_depth=3
    )
    field, diagnostics = mixed_tolerance.demagnetizing_field_with_diagnostics(
        point, MAGNETIZATION
    )

    assert np.linalg.norm(field) < mixed_tolerance.atol
    assert diagnostics[0].estimated_error <= diagnostics[0].target_error


def test_linearity_and_zero_charge_shortcut() -> None:
    solver = _adaptive_solver(rtol=1e-6, atol=0.0)
    point = [0.08, -0.04, 0.07]
    field, diagnostics = solver.demagnetizing_field_with_diagnostics(
        point, MAGNETIZATION
    )

    np.testing.assert_allclose(
        solver.demagnetizing_field(point, 2.0 * MAGNETIZATION),
        2.0 * field,
        rtol=5e-14,
        atol=5e-15,
    )
    np.testing.assert_allclose(
        solver.demag_field(point, -MAGNETIZATION),
        -field,
        rtol=5e-14,
        atol=5e-15,
    )
    zero, zero_diagnostics = solver.demagnetizing_field_with_diagnostics(
        point, np.zeros(3)
    )
    np.testing.assert_array_equal(zero, 0.0)
    assert zero_diagnostics[0].refinement_steps == 0
    assert zero_diagnostics[0].final_leaf_count == 0
    assert zero_diagnostics[0].max_depth_reached == 0
    assert diagnostics[0].final_leaf_count > 0

    tangent, tangent_diagnostics = solver.demagnetizing_field_with_diagnostics(
        point, [1.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(tangent, 0.0)
    assert tangent_diagnostics[0].final_leaf_count == 0


def test_scale_and_translation_invariance() -> None:
    point = np.array([0.03, -0.02, 0.05])
    base = _adaptive_solver(rtol=1e-7, atol=0.0).demagnetizing_field(
        point, MAGNETIZATION
    )
    scale = 3.25
    scaled_mesh = TriangleMesh(scale * TRIANGLE_VERTICES, [[0, 1, 2]])
    scaled = AdaptiveTriangleQuadratureSolver(
        scaled_mesh, rtol=1e-7, atol=0.0, max_depth=12
    ).demagnetizing_field(scale * point, MAGNETIZATION)
    translation = np.array([0.4, -0.7, 1.2])
    translated_mesh = TriangleMesh(TRIANGLE_VERTICES + translation, [[0, 1, 2]])
    translated = AdaptiveTriangleQuadratureSolver(
        translated_mesh, rtol=1e-7, atol=0.0, max_depth=12
    ).demagnetizing_field(point + translation, MAGNETIZATION)

    np.testing.assert_allclose(scaled, base, rtol=3e-13, atol=3e-14)
    np.testing.assert_allclose(translated, base, rtol=2e-10, atol=2e-11)


def test_sphere_center_bulk_regression() -> None:
    mesh = triangulated_sphere(1.0, subdivisions=2)
    fixed = TriangleQuadratureSolver(mesh).demagnetizing_field(
        [0.0, 0.0, 0.0], MAGNETIZATION
    )
    adaptive, diagnostics = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-6, atol=1e-12, max_depth=8
    ).demagnetizing_field_with_diagnostics([0.0, 0.0, 0.0], MAGNETIZATION)

    np.testing.assert_allclose(adaptive[:2], 0.0, atol=2e-16)
    assert abs(adaptive[2] + 1.0 / 3.0) < 2e-9
    assert abs(adaptive[2] + 1.0 / 3.0) < abs(fixed[2] + 1.0 / 3.0)
    assert diagnostics[0].max_depth_reached <= 2


def test_cylinder_bulk_and_near_cap_regression() -> None:
    mesh = triangulated_cylinder(
        1.0, 2.0, n_azimuth=24, n_axial=1, n_radial=6
    )
    points = np.array([[0.0, 0.0, z] for z in (0.0, 0.5, 0.99)])
    fixed = TriangleQuadratureSolver(mesh).demagnetizing_field(points, MAGNETIZATION)
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-6, atol=1e-11, max_depth=10
    ).demagnetizing_field(points, MAGNETIZATION)
    smooth = cylinder_axis_demagnetizing_field(points[:, 2], 1.0, 2.0, 1.0)

    np.testing.assert_allclose(adaptive[:2, 2], fixed[:2, 2], atol=5e-8)
    fixed_near_error = abs(fixed[2, 2] - smooth[2])
    adaptive_near_error = abs(adaptive[2, 2] - smooth[2])
    assert adaptive_near_error < 0.01 * fixed_near_error


def test_zero_charge_cylinder_walls_do_not_add_adaptive_work() -> None:
    common = {
        "radius": 1.0,
        "length": 2.0,
        "n_azimuth": 8,
        "n_radial": 2,
    }
    meshes = [
        triangulated_cylinder(n_axial=n_axial, **common)
        for n_axial in (1, 5)
    ]
    results = [
        AdaptiveTriangleQuadratureSolver(
            mesh, rtol=1e-5, atol=1e-10, max_depth=8
        ).demagnetizing_field_with_diagnostics(
            [0.0, 0.0, 0.8], MAGNETIZATION
        )
        for mesh in meshes
    ]
    (coarse_field, coarse_diagnostics), (fine_field, fine_diagnostics) = results

    assert len(meshes[1].faces) > len(meshes[0].faces)
    np.testing.assert_allclose(fine_field, coarse_field, rtol=1e-14, atol=1e-14)
    assert fine_diagnostics == coarse_diagnostics


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan])
def test_invalid_tolerances_are_rejected(name: str, value: float) -> None:
    parameters = {"rtol": 1e-6, "atol": 1e-12, name: value}
    with pytest.raises(ValueError, match=name):
        AdaptiveTriangleQuadratureSolver(TRIANGLE_MESH, **parameters)


@pytest.mark.parametrize("max_depth", [0, -1, 1.5, True])
def test_invalid_max_depth_is_rejected_without_truncation(max_depth: object) -> None:
    with pytest.raises(ValueError, match="max_depth"):
        _adaptive_solver(max_depth=max_depth)


def test_both_zero_tolerances_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not both be zero"):
        _adaptive_solver(rtol=0.0, atol=0.0)


def test_max_depth_one_permits_only_the_initial_child_estimate() -> None:
    solver = _adaptive_solver(rtol=1.0, atol=0.0, max_depth=1)
    _, diagnostics = solver.demagnetizing_field_with_diagnostics(
        [0.0, 0.0, 1.0], MAGNETIZATION
    )

    assert diagnostics[0].refinement_steps == 0
    assert diagnostics[0].max_depth_reached == 1
    assert diagnostics[0].max_depth_reached <= solver.max_depth


def test_mesh_validation_matches_existing_numerical_solvers() -> None:
    empty_mesh = TriangleMesh(
        np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    )
    with pytest.raises(TypeError, match="TriangleMesh"):
        AdaptiveTriangleQuadratureSolver(object())
    with pytest.raises(ValueError, match="at least one triangular face"):
        AdaptiveTriangleQuadratureSolver(empty_mesh)


def test_shapes_alias_diagnostics_immutability_and_cache_coherence() -> None:
    solver = _adaptive_solver()
    point = [0.0, 0.0, 0.1]
    single, diagnostics = solver.demagnetizing_field_with_diagnostics(
        point, MAGNETIZATION
    )
    batch = solver.demagnetizing_field(
        [[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]], MAGNETIZATION
    )

    assert single.shape == (3,)
    assert batch.shape == (2, 3)
    assert isinstance(diagnostics, tuple) and len(diagnostics) == 1
    assert isinstance(diagnostics[0], AdaptivePointDiagnostics)
    np.testing.assert_allclose(batch[0], single)
    np.testing.assert_allclose(solver.demag_field(point, MAGNETIZATION), single)
    assert not solver._triangles.flags.writeable
    assert not solver._normals.flags.writeable
    with pytest.raises(FrozenInstanceError):
        diagnostics[0].refinement_steps = 0
    with pytest.raises(AttributeError):
        solver.mesh = TriangleMesh(2.0 * TRIANGLE_VERTICES, [[0, 1, 2]])


def test_batch_fields_and_diagnostics_preserve_point_order() -> None:
    solver = _adaptive_solver()
    points = np.array(
        [[0.0, 0.0, 1.0], [0.1, 0.02, 0.5], [-0.1, 0.05, 0.2]]
    )
    batch_field, batch_diagnostics = solver.demagnetizing_field_with_diagnostics(
        points, MAGNETIZATION
    )

    assert batch_field.shape == (3, 3)
    assert len(batch_diagnostics) == 3
    for index, point in enumerate(points):
        single_field, single_diagnostics = (
            solver.demagnetizing_field_with_diagnostics(point, MAGNETIZATION)
        )
        np.testing.assert_array_equal(batch_field[index], single_field)
        assert batch_diagnostics[index] == single_diagnostics[0]


def test_batch_raises_as_a_whole_when_a_later_point_cannot_converge() -> None:
    solver = _adaptive_solver(rtol=1e-4, atol=1e-12, max_depth=2)
    convergent_point = [0.0, 0.0, 2.0]
    difficult_point = [0.0, 0.0, 0.01]

    solver.demagnetizing_field(convergent_point, MAGNETIZATION)
    with pytest.raises(AdaptiveConvergenceError):
        solver.demagnetizing_field_with_diagnostics(
            [convergent_point, difficult_point], MAGNETIZATION
        )


def test_quadrature_node_and_nonfinite_kernel_guards_apply_adaptively() -> None:
    root_node = np.einsum(
        "v,vd->d",
        np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        TRIANGLE_VERTICES,
    )
    solver = _adaptive_solver()
    with pytest.raises(ValueError, match="quadrature node"):
        solver.demagnetizing_field(root_node, MAGNETIZATION)
    with pytest.raises(FloatingPointError, match="too close.*safe floating-point"):
        solver.demagnetizing_field(
            root_node + np.array([0.0, 0.0, 1e-300]), MAGNETIZATION
        )


@pytest.mark.parametrize(
    "points", [np.zeros((2, 2)), np.zeros(4), [0.0, np.nan, 0.0]]
)
def test_invalid_points_are_rejected(points: object) -> None:
    with pytest.raises(ValueError):
        _adaptive_solver().demagnetizing_field(points, MAGNETIZATION)


@pytest.mark.parametrize(
    "magnetization", [np.zeros((1, 3)), np.zeros(2), [0.0, np.inf, 0.0]]
)
def test_invalid_magnetization_is_rejected(magnetization: object) -> None:
    with pytest.raises(ValueError):
        _adaptive_solver().demagnetizing_field([0.0, 0.0, 0.1], magnetization)
