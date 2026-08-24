"""Demonstrate fixed-envelope and equal-smooth-volume reactor families."""

import numpy as np

from demag3d import (
    AxisymmetricReactorGeometry,
    equal_volume_reactor_geometry,
    fixed_envelope_reactor_geometry,
)


RADIUS = 1.0
CONE_DEPTH_RATIOS = (0.25, 0.5, 0.75, 1.0, 1.5)
CAP_DEPTH_RATIOS = (0.25, 0.5, 0.75, 1.0)


def _print_header() -> None:
    print(
        f"{'kind':<15s} {'h/R':>7s} {'H_cyl/R':>10s} {'T/R':>8s} "
        f"{'smooth V/R^3':>15s} {'profile V/R^3':>16s} {'profile error':>15s}"
    )
    print("-" * 92)


def _print_row(geometry: AxisymmetricReactorGeometry) -> None:
    radius_cubed = geometry.radius**3
    print(
        f"{geometry.bottom_kind:<15s} "
        f"{geometry.bottom_depth_over_radius:7.2f} "
        f"{geometry.cylinder_height_over_radius:10.6f} "
        f"{geometry.total_height_over_radius:8.6f} "
        f"{geometry.smooth_volume_over_radius_cubed:15.9f} "
        f"{geometry.target_profile_volume / radius_cubed:16.9f} "
        f"{geometry.relative_profile_volume_error:+15.6e}"
    )


def _fixed_envelope_family() -> list[AxisymmetricReactorGeometry]:
    total_height = 2.0
    return [
        fixed_envelope_reactor_geometry(
            "flat", radius=RADIUS, total_height=total_height
        ),
        *[
            fixed_envelope_reactor_geometry(
                "cone",
                radius=RADIUS,
                total_height=total_height,
                bottom_depth=ratio * RADIUS,
            )
            for ratio in CONE_DEPTH_RATIOS
        ],
        *[
            fixed_envelope_reactor_geometry(
                "spherical_cap",
                radius=RADIUS,
                total_height=total_height,
                bottom_depth=ratio * RADIUS,
            )
            for ratio in CAP_DEPTH_RATIOS
        ],
    ]


def _equal_volume_family() -> list[AxisymmetricReactorGeometry]:
    target_volume = 2.0 * np.pi
    return [
        equal_volume_reactor_geometry(
            "flat", radius=RADIUS, target_volume=target_volume
        ),
        *[
            equal_volume_reactor_geometry(
                "cone",
                radius=RADIUS,
                target_volume=target_volume,
                bottom_depth=ratio * RADIUS,
            )
            for ratio in CONE_DEPTH_RATIOS
        ],
        *[
            equal_volume_reactor_geometry(
                "spherical_cap",
                radius=RADIUS,
                target_volume=target_volume,
                bottom_depth=ratio * RADIUS,
            )
            for ratio in CAP_DEPTH_RATIOS
        ],
    ]


def main() -> None:
    """Print the two S6-C comparison normalizations without field results."""

    print("Comparable axisymmetric reactor families")
    print("No magnetostatic fields or geometry rankings are calculated.\n")

    print("FIXED ENVELOPE: R=1, total tip-to-top height T=2")
    print("The total height is common; intended smooth volume varies.")
    _print_header()
    for geometry in _fixed_envelope_family():
        _print_row(geometry)

    print("\nEQUAL VOLUME: R=1, intended smooth liquid volume V=2*pi")
    print("The smooth volume is common; total height varies.")
    _print_header()
    for geometry in _equal_volume_family():
        _print_row(geometry)

    print("\nDeeper bottoms reduce volume inside a fixed total envelope.")
    print("Equal-volume normalization compensates by increasing total height.")


if __name__ == "__main__":
    main()
