"""Validate and time analytical constant-triangle surface integration.

This is a solver-validation example, not a reactor-geometry comparison or
ranking.  Every numerical comparison uses the same fixed mesh.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from demag3d import (
    AxisymmetricVolumeFieldSample,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    evaluate_axisymmetric_volume_field,
)
from demag3d.geometry import (
    spherical_cap_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    AnalyticTriangleSolver,
    TriangleQuadratureSolver,
)


MAGNETIZATION = np.array([0.0, 0.0, 1.0])


def signed_solid_angle(vertices: np.ndarray, point: np.ndarray) -> float:
    """Return the independently validated vertex-minus-point solid angle."""

    a, b, c = vertices - point
    numerator = np.dot(a, np.cross(b, c))
    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
        + np.dot(a, b) * np.linalg.norm(c)
        + np.dot(b, c) * np.linalg.norm(a)
        + np.dot(c, a) * np.linalg.norm(b)
    )
    return float(2.0 * np.arctan2(numerator, denominator))


def exact_polygon_cylinder_hz(mesh: object, points: np.ndarray) -> np.ndarray:
    """Return the exact fixed-polygon axial cap field."""

    field = np.zeros(len(points))
    for point_index, point in enumerate(points):
        for face, normal in zip(mesh.faces, mesh.face_normals):
            if normal[2] == 0.0:
                continue
            field[point_index] -= signed_solid_angle(
                mesh.vertices[face], point
            ) / (4.0 * np.pi)
    return field


def timed_field(solver: object, points: np.ndarray) -> tuple[np.ndarray, float]:
    """Time one field call and return its result."""

    started = perf_counter()
    field = solver.demagnetizing_field(points, MAGNETIZATION)
    return field, perf_counter() - started


def print_selected_adaptive_comparison(
    label: str, profile: np.ndarray, points: np.ndarray, n_azimuth: int = 24
) -> None:
    """Compare analytical and strict adaptive fields on one fixed mesh."""

    mesh = triangulated_surface_of_revolution(profile, n_azimuth=n_azimuth)
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(
        points, MAGNETIZATION
    )
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=3.0e-7, atol=2.0e-10, max_depth=12
    ).demagnetizing_field(points, MAGNETIZATION)
    absolute = np.linalg.norm(analytical - adaptive, axis=1)
    relative = absolute / np.maximum(np.linalg.norm(analytical, axis=1), 1e-300)
    print(
        f"  {label:<28s} points={len(points):d}  "
        f"max |delta H|={np.max(absolute):.3e}  "
        f"max relative={np.max(relative):.3e}"
    )


def cylinder_validation() -> None:
    """Validate points and volume statistics against the exact polygon caps."""

    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.75],
            [0.45, 0.0, -0.35],
            [0.94, 0.0, 0.2],
            [0.96, 0.0, 0.96],
        ]
    )
    analytical = AnalyticTriangleSolver(mesh).demagnetizing_field(
        points, MAGNETIZATION
    )
    exact_hz = exact_polygon_cylinder_hz(mesh, points)
    error = np.abs(analytical[:, 2] - exact_hz)
    relative = error / np.maximum(np.abs(exact_hz), 1e-300)

    print("FIXED POLYGON CYLINDER REFERENCE")
    print(f"  mesh faces: {len(mesh.faces)}; validation points: {len(points)}")
    print(f"  maximum absolute H_z error: {np.max(error):.6e}")
    print(f"  maximum relative H_z error: {np.max(relative):.6e}")

    quadrature = axisymmetric_volume_quadrature(
        profile, z_panels=8, z_order=2, radial_panels=8, radial_order=2
    )
    analytical_sample = evaluate_axisymmetric_volume_field(
        AnalyticTriangleSolver(mesh), quadrature, MAGNETIZATION
    )
    fixed_sample = evaluate_axisymmetric_volume_field(
        TriangleQuadratureSolver(mesh), quadrature, MAGNETIZATION
    )
    exact_field = np.zeros_like(analytical_sample.H_demag)
    exact_field[:, 2] = exact_polygon_cylinder_hz(mesh, quadrature.points)
    exact_sample = AxisymmetricVolumeFieldSample(
        quadrature, MAGNETIZATION, exact_field
    )
    analytical_stats = axisymmetric_volume_statistics(analytical_sample)
    fixed_stats = axisymmetric_volume_statistics(fixed_sample)
    exact_stats = axisymmetric_volume_statistics(exact_sample)
    print(f"  volume rule: {quadrature.n_points} points")
    print("  x_parallel statistics (polygon reference / analytical / fixed)")
    for name in (
        "mean", "std", "rms", "mean_abs", "p05", "p50", "p95",
        "positive_fraction", "negative_fraction",
    ):
        reference = getattr(exact_stats, name)
        value = getattr(analytical_stats, name)
        fixed_value = getattr(fixed_stats, name)
        print(
            f"    {name:<18s} {reference:+.10e}  {value:+.10e}  "
            f"{fixed_value:+.10e}"
        )

    modest_quadrature = axisymmetric_volume_quadrature(
        profile, z_panels=2, z_order=2, radial_panels=4, radial_order=2
    )
    exact_modest_field = np.zeros((modest_quadrature.n_points, 3))
    exact_modest_field[:, 2] = exact_polygon_cylinder_hz(
        mesh, modest_quadrature.points
    )
    modest_samples = (
        AxisymmetricVolumeFieldSample(
            modest_quadrature, MAGNETIZATION, exact_modest_field
        ),
        evaluate_axisymmetric_volume_field(
            AnalyticTriangleSolver(mesh), modest_quadrature, MAGNETIZATION
        ),
        evaluate_axisymmetric_volume_field(
            TriangleQuadratureSolver(mesh), modest_quadrature, MAGNETIZATION
        ),
        evaluate_axisymmetric_volume_field(
            AdaptiveTriangleQuadratureSolver(
                mesh, rtol=1.0e-5, atol=1.0e-9, max_depth=12
            ),
            modest_quadrature,
            MAGNETIZATION,
        ),
    )
    modest_stats = tuple(
        axisymmetric_volume_statistics(sample) for sample in modest_samples
    )
    print(f"  modest adaptive comparison: {modest_quadrature.n_points} points")
    print(
        "    statistic          polygon       analytical      fixed           adaptive"
    )
    for name in (
        "mean", "std", "rms", "mean_abs", "p05", "p50", "p95",
        "positive_fraction", "negative_fraction",
    ):
        values = [getattr(statistics, name) for statistics in modest_stats]
        print(
            f"    {name:<18s} " + "  ".join(f"{value:+.8e}" for value in values)
        )


def reactor_reference_validation() -> None:
    """Validate cone and spherical-cap meshes against adaptive quadrature."""

    print("\nSELECTED-POINT ADAPTIVE REFERENCES")
    cone = np.array([[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]])
    cone_points = np.array(
        [[0.0, 0.0, 0.25], [0.25, 0.0, 0.4], [0.5, 0.0, 1.4], [0.93, 0.0, 1.85]]
    )
    print_selected_adaptive_comparison("conical bottom", cone, cone_points)

    for depth in (0.1, 0.5, 1.0):
        profile = spherical_cap_bottom_profile(
            1.0, depth, cylinder_height=1.0, n_bottom=8
        )
        points = np.array(
            [[0.0, 0.0, 0.55 * depth], [0.45, 0.0, depth + 0.45]]
        )
        print_selected_adaptive_comparison(
            f"spherical cap h/R={depth:.1f}", profile, points
        )


def performance_demonstration() -> None:
    """Give approximate throughput; this is not a microbenchmark."""

    cases = (
        ("cylinder", np.array([[-1.0, 1.0], [1.0, 1.0]])),
        ("conical bottom", np.array([[0.0, 0.0], [0.5, 1.0], [2.0, 1.0]])),
        (
            "spherical cap h/R=0.5",
            spherical_cap_bottom_profile(
                1.0, 0.5, cylinder_height=1.0, n_bottom=8
            ),
        ),
    )
    rules = (
        (32, dict(z_panels=2, z_order=2, radial_panels=4, radial_order=2)),
        (128, dict(z_panels=4, z_order=2, radial_panels=8, radial_order=2)),
        (512, dict(z_panels=8, z_order=2, radial_panels=16, radial_order=2)),
    )

    print("\nAPPROXIMATE PERFORMANCE")
    for label, profile in cases:
        mesh = triangulated_surface_of_revolution(profile, n_azimuth=24)
        fixed_solver = TriangleQuadratureSolver(mesh)
        analytic_solver = AnalyticTriangleSolver(mesh)
        print(f"  {label} ({len(mesh.faces)} faces)")
        for expected_count, settings in rules:
            points = axisymmetric_volume_quadrature(profile, **settings).points
            assert len(points) == expected_count
            _, fixed_time = timed_field(fixed_solver, points)
            _, analytic_time = timed_field(analytic_solver, points)
            print(
                f"    {len(points):3d} points: fixed {fixed_time:.4f} s "
                f"({len(points)/fixed_time:8.1f} point/s), analytical "
                f"{analytic_time:.4f} s ({len(points)/analytic_time:8.1f} point/s), "
                f"analytic/fixed speed {fixed_time/analytic_time:.2f}x"
            )

        common_points = axisymmetric_volume_quadrature(
            profile, z_panels=1, z_order=2, radial_panels=2, radial_order=2
        ).points
        adaptive_solver = AdaptiveTriangleQuadratureSolver(
            mesh, rtol=1.0e-4, atol=1.0e-8, max_depth=10
        )
        _, fixed_time = timed_field(fixed_solver, common_points)
        _, analytic_time = timed_field(analytic_solver, common_points)
        _, adaptive_time = timed_field(adaptive_solver, common_points)
        print(
            f"    common {len(common_points)}-point subset: fixed={fixed_time:.4f} s, "
            f"analytical={analytic_time:.4f} s, adaptive={adaptive_time:.4f} s; "
            f"analytical/adaptive speed={adaptive_time/analytic_time:.1f}x"
        )


def main() -> None:
    """Run the S6-D-A analytical-solver validation demonstration."""

    print("Analytical constant-triangle solver validation")
    print("Same-mesh comparisons only; no geometry ranking is performed.\n")
    cylinder_validation()
    reactor_reference_validation()
    performance_demonstration()


if __name__ == "__main__":
    main()
