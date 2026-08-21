"""Compare fixed and adaptive quadrature near planar sample boundaries."""

import numpy as np

from demag3d.geometry import TriangleMesh, triangulated_cylinder
from demag3d.solvers import (
    AdaptiveTriangleQuadratureSolver,
    TriangleQuadratureSolver,
    cylinder_axis_demagnetizing_field,
)


def exact_triangle_hz(vertices: np.ndarray, height: float) -> float:
    """Return the axis field from an independent signed solid angle."""

    point = np.array([0.0, 0.0, height])
    a, b, c = vertices - point
    omega = 2.0 * np.arctan2(
        np.dot(a, np.cross(b, c)),
        np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
        + np.dot(a, b) * np.linalg.norm(c)
        + np.dot(b, c) * np.linalg.norm(a)
        + np.dot(c, a) * np.linalg.norm(b),
    )
    return float(-omega / (4.0 * np.pi))


def single_triangle_comparison() -> None:
    """Show the fixed-rule breakdown and adaptive recovery near one face."""

    sqrt3 = np.sqrt(3.0)
    vertices = np.array(
        [
            [-0.5, -sqrt3 / 6.0, 0.0],
            [0.5, -sqrt3 / 6.0, 0.0],
            [0.0, sqrt3 / 3.0, 0.0],
        ]
    )
    mesh = TriangleMesh(vertices, [[0, 1, 2]])
    magnetization = np.array([0.0, 0.0, 1.0])
    fixed_solver = TriangleQuadratureSolver(mesh)
    adaptive_solver = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-6, atol=1e-12, max_depth=12
    )

    print("SECTION A - SINGLE TRIANGLE")
    print(
        " h       fixed H_z       adaptive H_z    exact H_z       "
        "fixed rel.err  adapt rel.err  est.error    refinements  depth"
    )
    for height in (1.0, 0.1, 0.05, 0.01):
        point = [0.0, 0.0, height]
        fixed_hz = fixed_solver.demagnetizing_field(point, magnetization)[2]
        adaptive, diagnostics = (
            adaptive_solver.demagnetizing_field_with_diagnostics(
                point, magnetization
            )
        )
        exact_hz = exact_triangle_hz(vertices, height)
        diagnostic = diagnostics[0]
        print(
            f"{height:5.2f}  {fixed_hz: .10e}  {adaptive[2]: .10e}  "
            f"{exact_hz: .10e}  {abs(fixed_hz-exact_hz)/abs(exact_hz):.3e}    "
            f"{abs(adaptive[2]-exact_hz)/abs(exact_hz):.3e}    "
            f"{diagnostic.estimated_error:.3e}  "
            f"{diagnostic.refinement_steps:11d}  "
            f"{diagnostic.max_depth_reached:5d}"
        )


def cylinder_near_cap_comparison() -> None:
    """Compare integration methods on one fixed polygonal cylinder mesh."""

    mesh = triangulated_cylinder(
        radius=1.0,
        length=2.0,
        n_azimuth=24,
        n_axial=1,
        n_radial=6,
    )
    magnetization = np.array([0.0, 0.0, 1.0])
    positions = np.array([0.0, 0.5, 0.9, 0.99])
    points = np.column_stack((np.zeros((len(positions), 2)), positions))
    fixed = TriangleQuadratureSolver(mesh).demagnetizing_field(
        points, magnetization
    )
    adaptive, diagnostics = AdaptiveTriangleQuadratureSolver(
        mesh, rtol=1e-5, atol=1e-11, max_depth=10
    ).demagnetizing_field_with_diagnostics(points, magnetization)
    smooth = cylinder_axis_demagnetizing_field(positions, 1.0, 2.0, 1.0)

    print("\nSECTION B - FINITE CYLINDER NEAR CAP")
    print(
        " z       fixed H_z       adaptive H_z    smooth H_z      "
        "|fixed-adapt|  est.error"
    )
    for z, fixed_field, adaptive_field, exact_hz, diagnostic in zip(
        positions, fixed, adaptive, smooth, diagnostics
    ):
        print(
            f"{z:5.2f}  {fixed_field[2]: .10e}  {adaptive_field[2]: .10e}  "
            f"{exact_hz: .10e}  {abs(fixed_field[2]-adaptive_field[2]):.3e}    "
            f"{diagnostic.estimated_error:.3e}"
        )


if __name__ == "__main__":
    single_triangle_comparison()
    cylinder_near_cap_comparison()
