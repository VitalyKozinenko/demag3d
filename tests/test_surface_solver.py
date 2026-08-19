import pytest

from demag3d.geometry import TriangleMesh
from demag3d.solvers import SurfaceChargeSolver


def test_surface_charge_solver_calculation_is_not_implemented() -> None:
    mesh = TriangleMesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    )
    solver = SurfaceChargeSolver(mesh)
    with pytest.raises(NotImplementedError):
        solver.demagnetizing_field([[0.0, 0.0, 1.0]], [0.0, 0.0, 1.0])
