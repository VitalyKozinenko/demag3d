"""Demonstrate segmentation-independent axisymmetric volume sampling."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from demag3d import WeightedScalarStatistics, axisymmetric_volume_quadrature
from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
)


def exact_polygon_cylinder_hz(mesh: object, points: np.ndarray) -> np.ndarray:
    """Return exact fixed-polygon axial cap field by signed solid angles."""

    field = np.zeros(len(points))
    for point_index, point in enumerate(points):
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
            solid_angle = 2.0 * np.arctan2(numerator, denominator)
            field[point_index] -= solid_angle / (4.0 * np.pi)
    return field


def main() -> None:
    """Run the S6-A sampling and field-validation demonstration."""

    radius = 1.0
    profiles = (
        ("flat cylinder", np.array([[0.0, radius], [2.0, radius]])),
        (
            "conical bottom",
            np.array([[0.0, 0.0], [0.5, radius], [2.0, radius]]),
        ),
        (
            "hemispherical bottom",
            hemispherical_bottom_profile(
                radius, cylinder_height=1.0, n_bottom=16
            ),
        ),
    )
    rules = (
        ("4 x 4", dict(z_panels=2, z_order=2, radial_panels=2, radial_order=2)),
        ("8 x 8", dict(z_panels=4, z_order=2, radial_panels=4, radial_order=2)),
        ("16 x 16", dict(z_panels=8, z_order=2, radial_panels=8, radial_order=2)),
        ("32 x 32", dict(z_panels=16, z_order=2, radial_panels=16, radial_order=2)),
        ("64 x 64", dict(z_panels=32, z_order=2, radial_panels=32, radial_order=2)),
    )

    print("Axisymmetric volume-sampling validation demonstration")
    print("No magnetostatic reactor-geometry ranking is calculated.\n")

    print("Common point count and target-volume convergence")
    header = (
        f"{'rule':<9s} {'geometry':<22s} {'nodes':>6s} "
        f"{'target V':>12s} {'quad V':>12s} {'rel error':>12s}"
    )
    print(header)
    print("-" * len(header))
    for rule_name, settings in rules:
        for geometry_name, profile in profiles:
            quadrature = axisymmetric_volume_quadrature(profile, **settings)
            print(
                f"{rule_name:<9s} {geometry_name:<22s} "
                f"{quadrature.n_points:6d} "
                f"{quadrature.target_profile_volume:12.8f} "
                f"{quadrature.volume:12.8f} "
                f"{quadrature.relative_volume_error:+12.3e}"
            )

    simple_cylinder = profiles[0][1]
    redundant_cylinder = np.column_stack(
        (np.linspace(0.0, 2.0, 101), np.ones(101))
    )
    settings = rules[2][1]
    simple = axisymmetric_volume_quadrature(simple_cylinder, **settings)
    redundant = axisymmetric_volume_quadrature(redundant_cylinder, **settings)
    print("\nSegmentation invariance for the same cylinder")
    print(f"  profile rows: 2 versus 101; points: {simple.n_points} versus {redundant.n_points}")
    print(
        "  maximum point difference: "
        f"{np.max(np.abs(simple.points - redundant.points)):.3e}"
    )
    print(
        "  maximum weight difference: "
        f"{np.max(np.abs(simple.weights - redundant.weights)):.3e}"
    )

    print("\nSynthetic continuous-distribution convergence: q=r^2/R(z)^2")
    print("exact mean=0.5, std=0.2886751346, p05=0.05, p50=0.5, p95=0.95")
    header = (
        f"{'rule':<9s} {'nodes':>6s} {'mean':>11s} {'std':>11s} "
        f"{'p05':>11s} {'p50':>11s} {'p95':>11s}"
    )
    print(header)
    print("-" * len(header))
    for rule_name, rule_settings in rules:
        quadrature = axisymmetric_volume_quadrature(
            simple_cylinder, **rule_settings
        )
        statistics = WeightedScalarStatistics(quadrature.q, quadrature.weights)
        print(
            f"{rule_name:<9s} {quadrature.n_points:6d} "
            f"{statistics.mean:11.7f} {statistics.std:11.7f} "
            f"{statistics.p05:11.7f} {statistics.p50:11.7f} "
            f"{statistics.p95:11.7f}"
        )

    print("\nFIELD-VALIDATION DEMONSTRATION — NOT A GEOMETRY COMPARISON")
    field_quadrature = axisymmetric_volume_quadrature(
        simple_cylinder,
        z_panels=1,
        z_order=4,
        radial_panels=1,
        radial_order=8,
    )
    mesh = triangulated_surface_of_revolution(simple_cylinder, n_azimuth=64)
    exact_hz = exact_polygon_cylinder_hz(mesh, field_quadrature.points)
    fixed_hz = TriangleQuadratureSolver(mesh).demagnetizing_field(
        field_quadrature.points, [0.0, 0.0, 1.0]
    )[:, 2]
    fixed_error = np.abs(fixed_hz - exact_hz)
    selected = np.array([np.argmin(fixed_error), np.argmax(fixed_error)])
    adaptive = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-5, atol=1e-9, max_depth=12
    )
    started = perf_counter()
    adaptive_hz = adaptive.demagnetizing_field(
        field_quadrature.points[selected], [0.0, 0.0, 1.0]
    )[:, 2]
    adaptive_runtime = perf_counter() - started
    adaptive_error = np.abs(adaptive_hz - exact_hz[selected])
    print(f"  fixed polygon: R=1, L=2, n_azimuth=64; {field_quadrature.n_points} study points")
    print(
        "  minimum target clearance: "
        f"{field_quadrature.minimum_target_boundary_clearance:.6e}"
    )
    print(f"  fixed-solver maximum |H_z error|: {np.max(fixed_error):.6e}")
    print(
        "  adaptive maximum |H_z error| on representative easiest/hardest points: "
        f"{np.max(adaptive_error):.6e}"
    )
    print(f"  adaptive two-point runtime: {adaptive_runtime:.6f} s")
    print("  Higher volume resolution does not certify fixed-solver field accuracy.")


if __name__ == "__main__":
    main()
