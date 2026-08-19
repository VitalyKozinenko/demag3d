"""Interface for the future triangular-surface magnetic-charge solver."""

from __future__ import annotations

from dataclasses import dataclass

from demag3d.geometry import TriangleMesh


@dataclass
class SurfaceChargeSolver:
    """Placeholder for numerical surface integration planned for STEP S3."""

    mesh: TriangleMesh

    def demagnetizing_field(self, points: object, magnetization: object) -> None:
        """Raise because numerical surface integration is not in STEP S2."""

        raise NotImplementedError(
            "Numerical surface integration is planned for STEP S3"
        )

