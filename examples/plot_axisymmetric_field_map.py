"""Plot a bulk field map for a hemispherical-bottom reactor."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from demag3d import (
    axisymmetric_grid_from_profile,
    evaluate_axisymmetric_field_map,
    plot_axis_centerline,
    plot_axisymmetric_scalar_map,
)
from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import TriangleQuadratureSolver


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show",
        action="store_true",
        help="show the constructed figures interactively",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="optional directory in which to save the three PNG figures",
    )
    return parser.parse_args()


def _finite_range(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    return float(np.min(finite)), float(np.max(finite))


def main() -> None:
    args = _arguments()
    if not args.show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    radius = 1.0
    profile = hemispherical_bottom_profile(
        radius, cylinder_height=1.0, n_bottom=16
    )
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=64)
    grid = axisymmetric_grid_from_profile(
        profile,
        n_r=21,
        n_z=33,
        target_boundary_margin=0.1,
    )
    field_map = evaluate_axisymmetric_field_map(
        TriangleQuadratureSolver(mesh), grid, [0.0, 0.0, 1.0]
    )

    x_figure, _, _, _ = plot_axisymmetric_scalar_map(
        field_map,
        "x_parallel",
        full_cross_section=True,
        symmetric_limits=True,
        title="DDF geometry factor",
    )
    b_figure, _, _, _ = plot_axisymmetric_scalar_map(
        field_map,
        "B_DDF_z",
        full_cross_section=True,
        symmetric_limits=True,
        title="Axial distant dipolar field",
    )
    centerline_figure, _, _ = plot_axis_centerline(
        field_map,
        "x_parallel",
        title="Axial centerline DDF geometry factor",
    )
    figures = {
        "x_parallel_full.png": x_figure,
        "B_DDF_z_full.png": b_figure,
        "x_parallel_centerline.png": centerline_figure,
    }

    x_range = _finite_range(field_map.x_parallel)
    b_range = _finite_range(field_map.B_DDF_z)
    print("Hemispherical-bottom reactor visualization")
    print(f"  geometry faces: {len(mesh.faces)}")
    print(f"  grid shape (n_z, n_r): {grid.shape}")
    print(f"  valid cells: {np.count_nonzero(grid.valid_mask)}")
    print(f"  x_parallel range: [{x_range[0]:.8e}, {x_range[1]:.8e}]")
    print(f"  B_DDF_z range [T]: [{b_range[0]:.8e}, {b_range[1]:.8e}]")
    print("  figure construction succeeded")

    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            path = output_dir / name
            figure.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  wrote: {path}")
    if args.show:
        plt.show()
    for figure in figures.values():
        plt.close(figure)


if __name__ == "__main__":
    main()
