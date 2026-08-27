"""Generate the full geometry-only 2 mL spatial DDF coupling kernel."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from demag3d import (
    WeightedScalarStatistics,
    axisymmetric_cell_source_profiles,
    axisymmetric_spatial_grid,
    build_axisymmetric_ddf_kernel,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver

try:
    from examples.reactor_actual_fill_study import (
        PROFILE_EXTRACTION_METHOD,
        PROFILE_SUBDIVISIONS,
        _generation_command,
        _sha256,
        diagnose_stl,
        extract_profile,
        fill_height_for_volume,
        load_stl,
        truncate_profile,
    )
    from examples.reactor_spatial_ddf_export import (
        BASELINE_COMMIT,
        BASELINE_TAG,
        _cell_polygon_mm,
        _repository_provenance_before_generation,
    )
except ModuleNotFoundError:  # Direct execution places examples/ on sys.path.
    from reactor_actual_fill_study import (  # type: ignore[no-redef]
        PROFILE_EXTRACTION_METHOD,
        PROFILE_SUBDIVISIONS,
        _generation_command,
        _sha256,
        diagnose_stl,
        extract_profile,
        fill_height_for_volume,
        load_stl,
        truncate_profile,
    )
    from reactor_spatial_ddf_export import (  # type: ignore[no-redef]
        BASELINE_COMMIT,
        BASELINE_TAG,
        _cell_polygon_mm,
        _repository_provenance_before_generation,
    )


SCHEMA_NAME = "demag3d.spatial_ddf_kernel"
SCHEMA_VERSION = "1.0"
DEFAULT_STL = Path("Reactor_SV_inner.stl")
DEFAULT_OUTPUT_DIR = Path("work/reports/s8_spatial_ddf_2ml")
DEFAULT_GRID_NPZ = DEFAULT_OUTPUT_DIR / "spatial_ddf_grid_2ml.npz"
FILL_VOLUME_ML = 2.0
N_Z = 24
N_Q = 12
N_AZIMUTH = 96
GUARD_N_AZIMUTH = 192
GUARD_REFERENCE_N_AZIMUTH = 384
MAGNETIZATION = np.array([0.0, 0.0, 1.0])
STATISTIC_NAMES = (
    "mean",
    "std",
    "rms",
    "mean_abs",
    "p05",
    "p50",
    "p95",
    "p95_minus_p05",
    "positive_fraction",
    "negative_fraction",
)
MESH_GUARD_LIMITS = {
    "maximum_absolute_entry_difference": 1.5e-3,
    "rms_entry_difference": 1.0e-4,
    "maximum_absolute_uniform_response_difference": 1.5e-3,
    "targeted_96_to_192_vs_192_to_384_rms_contraction": 2.5,
    "targeted_96_to_192_vs_192_to_384_max_contraction": 1.5,
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stl", type=Path, default=DEFAULT_STL)
    parser.add_argument("--grid-npz", type=Path, default=DEFAULT_GRID_NPZ)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--n-azimuth",
        type=int,
        default=N_AZIMUTH,
        help="production source-mesh azimuthal sectors (use 192 for the final freeze)",
    )
    parser.add_argument(
        "--skip-mesh-guard",
        action="store_true",
        help="skip the full 96-versus-192 comparison (not for final handover)",
    )
    return parser.parse_args()


def _kernel_handover_metadata(input_grid_sha256: str) -> dict[str, object]:
    """Return the stable external spin-dynamics contract metadata."""

    return {
        "input_grid_sha256": input_grid_sha256,
        "kernel_contract": {
            "rows": "target cells",
            "columns": "source cells",
            "equation": "q_i,a = sum_j K_ij m_j,a",
            "downstream_operation": "q = K @ m",
            "source_volume_folded_into_kernel": True,
            "usage_warning": "DO NOT multiply source magnetization by cell_volume again before K @ m.",
            "self_cell": "finite source-cell H_demag,z/M_z at its representative point + exactly 1/3 local Lorentz term",
            "off_diagonal": "finite source-cell H_demag,z/M_z at the target representative point",
            "target_convention": "representative-point collocation; no target-cell averaging",
            "units": "dimensionless",
            "B0_quantization_axis": "+z",
            "solver": "AnalyticTriangleSolver",
            "model_scope": "high-field reduced secular scalar DDF geometry kernel; not a complete arbitrary-vector Maxwell demagnetization tensor",
            "cartesian_application": "apply the same scalar K independently to m_x, m_y, and m_z; PySeq subsequently applies (-1, -1, +2)",
            "cross_cartesian_couplings": "not represented",
            "geometry_free_D0_required": True,
            "geometry_double_counting_warning": "For Model A or Model B, PySeq D0 must be geometry-free. Do not reuse a legacy/nonspatial coefficient that already contains sample geometry factor x together with demag3d x_i or K_ij.",
        },
    }


def _write_json(path: Path, metadata: dict[str, object]) -> None:
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _statistics(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    statistics = WeightedScalarStatistics(values, weights)
    return {name: float(getattr(statistics, name)) for name in STATISTIC_NAMES}


def _grid_matches_accepted_export(grid, accepted: np.lib.npyio.NpzFile) -> None:
    expected = {
        "cell_id": grid.cell_id,
        "axial_index": grid.axial_index,
        "q_index": grid.q_index,
        "positions_m": grid.positions,
        "positions_mm": grid.positions * 1.0e3,
        "cell_volume_m3": grid.volume,
        "cell_volume_mm3": grid.volume * 1.0e9,
    }
    mismatches = [
        name for name, values in expected.items() if not np.array_equal(accepted[name], values)
    ]
    if mismatches:
        raise RuntimeError(
            "reconstructed grid differs numerically from accepted S8-A/B export: "
            + ", ".join(mismatches)
        )
    if accepted["fill_volume_ml"].item() != FILL_VOLUME_ML:
        raise RuntimeError("accepted grid is not the fixed 2 mL export")


def _progress(label: str):
    def report(completed: int, total: int) -> None:
        if completed % 24 == 0 or completed == total:
            print(f"{label}: {completed}/{total} source solves", flush=True)

    return report


def _full_liquid_response(profile: np.ndarray, points: np.ndarray, n_azimuth: int):
    mesh = triangulated_surface_of_revolution(profile, n_azimuth=n_azimuth)
    field = AnalyticTriangleSolver(mesh).demagnetizing_field(points, MAGNETIZATION)
    return 1.0 / 3.0 + field[:, 2], len(mesh.faces)


def _error_metrics(error: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    return {
        "maximum_absolute_error": float(np.max(np.abs(error))),
        "rms_error": float(np.sqrt(np.mean(np.square(error)))),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "volume_weighted_mean_error": float(np.average(error, weights=weights)),
    }


def _finite_source_column(grid, source: int, n_azimuth: int) -> np.ndarray:
    outer, inner = axisymmetric_cell_source_profiles(grid, source)
    outer_field = AnalyticTriangleSolver(
        triangulated_surface_of_revolution(outer, n_azimuth=n_azimuth)
    ).demagnetizing_field(grid.positions, MAGNETIZATION)[:, 2]
    if inner is None:
        column = outer_field
    else:
        inner_field = AnalyticTriangleSolver(
            triangulated_surface_of_revolution(inner, n_azimuth=n_azimuth)
        ).demagnetizing_field(grid.positions, MAGNETIZATION)[:, 2]
        column = outer_field - inner_field
    column[source] += 1.0 / 3.0
    return column


def _targeted_mesh_convergence(lower, upper, grid) -> dict[str, object]:
    sources = {
        "central_core": (N_Z // 2) * N_Q,
        "outer_radial": (N_Z // 2) * N_Q + (N_Q - 1),
        "bottom_transition": N_Q // 2,
        "upper_cylindrical": (N_Z - 2) * N_Q + N_Q // 2,
    }
    lower_differences = []
    upper_differences = []
    by_source = {}
    for label, source in sources.items():
        reference = _finite_source_column(grid, source, GUARD_REFERENCE_N_AZIMUTH)
        lower_difference = upper.kernel[:, source] - lower.kernel[:, source]
        upper_difference = reference - upper.kernel[:, source]
        lower_differences.append(lower_difference)
        upper_differences.append(upper_difference)
        by_source[label] = {
            "cell_id": source,
            "axial_index": int(grid.axial_index[source]),
            "q_index": int(grid.q_index[source]),
            "difference_96_to_192": {
                "maximum_absolute": float(np.max(np.abs(lower_difference))),
                "rms": float(np.sqrt(np.mean(np.square(lower_difference)))),
                "self_absolute": float(abs(lower_difference[source])),
            },
            "difference_192_to_384": {
                "maximum_absolute": float(np.max(np.abs(upper_difference))),
                "rms": float(np.sqrt(np.mean(np.square(upper_difference)))),
                "self_absolute": float(abs(upper_difference[source])),
            },
        }
    lower = np.concatenate(lower_differences)
    upper = np.concatenate(upper_differences)
    lower_max = float(np.max(np.abs(lower)))
    upper_max = float(np.max(np.abs(upper)))
    lower_rms = float(np.sqrt(np.mean(np.square(lower))))
    upper_rms = float(np.sqrt(np.mean(np.square(upper))))
    max_contraction = lower_max / upper_max
    rms_contraction = lower_rms / upper_rms
    passed = (
        max_contraction
        >= MESH_GUARD_LIMITS["targeted_96_to_192_vs_192_to_384_max_contraction"]
        and rms_contraction
        >= MESH_GUARD_LIMITS["targeted_96_to_192_vs_192_to_384_rms_contraction"]
    )
    return {
        "reference_n_azimuth": GUARD_REFERENCE_N_AZIMUTH,
        "source_count": len(sources),
        "by_source": by_source,
        "aggregate": {
            "difference_96_to_192_maximum_absolute": lower_max,
            "difference_192_to_384_maximum_absolute": upper_max,
            "maximum_error_contraction": max_contraction,
            "difference_96_to_192_rms": lower_rms,
            "difference_192_to_384_rms": upper_rms,
            "rms_error_contraction": rms_contraction,
        },
        "passed": bool(passed),
    }


def _mesh_guard(lower, upper, grid) -> dict[str, object]:
    difference = upper.kernel - lower.kernel
    self_mask = np.eye(grid.n_cells, dtype=bool)
    axial_distance = np.abs(grid.axial_index[:, None] - grid.axial_index[None, :])
    q_distance = np.abs(grid.q_index[:, None] - grid.q_index[None, :])
    near_mask = (axial_distance <= 1) & (q_distance <= 1) & ~self_mask
    far_mask = ~(self_mask | near_mask)
    uniform_difference = upper.uniform_response - lower.uniform_response

    def region(mask: np.ndarray) -> dict[str, float]:
        values = difference[mask]
        return {
            "maximum_absolute_difference": float(np.max(np.abs(values))),
            "rms_difference": float(np.sqrt(np.mean(np.square(values)))),
        }

    summary = {
        "lower_n_azimuth": N_AZIMUTH,
        "upper_n_azimuth": GUARD_N_AZIMUTH,
        "scope": "complete kernel; includes every source and target cell",
        "source_regions_covered": [
            "central core",
            "outer radial region",
            "bottom transition",
            "upper cylindrical region",
        ],
        "acceptance_basis": "bounded absolute 96-versus-192 differences plus demonstrated contraction on a targeted 192-versus-384 refinement; thresholds are dimensionless",
        "all_entries": region(np.ones_like(self_mask)),
        "self_entries": region(self_mask),
        "near_entries": region(near_mask),
        "far_entries": region(far_mask),
        "uniform_response": {
            "maximum_absolute_difference": float(np.max(np.abs(uniform_difference))),
            "rms_difference": float(np.sqrt(np.mean(np.square(uniform_difference)))),
        },
        "limits": MESH_GUARD_LIMITS,
        "upper_kernel_runtime_seconds": upper.diagnostics.runtime_seconds,
    }
    targeted = _targeted_mesh_convergence(lower, upper, grid)
    passed = (
        summary["all_entries"]["maximum_absolute_difference"]
        <= MESH_GUARD_LIMITS["maximum_absolute_entry_difference"]
        and summary["all_entries"]["rms_difference"]
        <= MESH_GUARD_LIMITS["rms_entry_difference"]
        and summary["uniform_response"]["maximum_absolute_difference"]
        <= MESH_GUARD_LIMITS["maximum_absolute_uniform_response_difference"]
        and targeted["passed"]
    )
    summary["targeted_convergence"] = targeted
    summary["passed"] = bool(passed)
    return summary


def _write_npz(
    path: Path,
    grid,
    kernel: np.ndarray,
    x_static: np.ndarray,
    x_kernel: np.ndarray,
    fill_height_m: float,
) -> None:
    np.savez_compressed(
        path,
        kernel=kernel,
        cell_id=grid.cell_id,
        axial_index=grid.axial_index,
        q_index=grid.q_index,
        z_lo_mm=grid.z_lo * 1.0e3,
        z_hi_mm=grid.z_hi * 1.0e3,
        q_lo=grid.q_lo,
        q_hi=grid.q_hi,
        positions_mm=grid.positions * 1.0e3,
        positions_m=grid.positions,
        cell_volume_mm3=grid.volume * 1.0e9,
        cell_volume_m3=grid.volume,
        x_parallel_static=x_static,
        x_parallel_kernel_uniform=x_kernel,
        uniform_response_error=x_kernel - x_static,
        fill_volume_ml=np.array(FILL_VOLUME_ML),
        fill_height_mm=np.array(fill_height_m * 1.0e3),
    )


def _validation_figure(
    output_dir: Path,
    profile: np.ndarray,
    grid,
    x_static: np.ndarray,
    x_kernel: np.ndarray,
    errors: dict[str, float],
) -> list[str]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42}
    )
    polygons = [
        _cell_polygon_mm(profile, z0, z1, q0, q1)
        for z0, z1, q0, q1 in zip(grid.z_lo, grid.z_hi, grid.q_lo, grid.q_hi)
    ]
    values = (x_static, x_kernel, x_kernel - x_static)
    titles = (
        r"A  Static $x_\parallel$",
        r"B  $K\,\mathbf{1}$",
        r"C  $K\,\mathbf{1}-x_\parallel$",
    )
    field_limit = float(max(np.max(np.abs(x_static)), np.max(np.abs(x_kernel))))
    error_limit = max(float(np.max(np.abs(values[2]))), np.finfo(float).eps)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 5.0), constrained_layout=True, sharey=True)
    for index, (axis, field_values, title) in enumerate(zip(axes, values, titles)):
        patches = [Polygon(points, closed=True) for points in polygons]
        collection = PatchCollection(patches, cmap="coolwarm", edgecolor="none")
        collection.set_array(field_values)
        limit = field_limit if index < 2 else error_limit
        collection.set_clim(-limit, limit)
        axis.add_collection(collection)
        axis.plot(profile[:, 1] * 1.0e3, profile[:, 0] * 1.0e3, "k-", lw=0.8)
        axis.plot(np.zeros(len(profile)), profile[:, 0] * 1.0e3, color="0.3", lw=0.6)
        axis.set_title(title)
        axis.set_xlabel("r (mm)")
        axis.set_xlim(0.0, np.max(profile[:, 1]) * 1.03e3)
        axis.set_ylim(profile[0, 0] * 1.0e3, profile[-1, 0] * 1.0e3)
        axis.set_aspect("equal", adjustable="box")
        colorbar = fig.colorbar(collection, ax=axis, shrink=0.73)
        colorbar.set_label("dimensionless")
    axes[0].set_ylabel("z above physical bottom (mm)")
    fig.suptitle(
        "2 mL spatial DDF kernel uniform-response validation\n"
        f"max |error|={errors['maximum_absolute_error']:.3e}, "
        f"RMS={errors['rms_error']:.3e}"
    )
    paths = []
    for suffix in ("png", "pdf"):
        path = output_dir / f"02_spatial_ddf_kernel_uniform_validation.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None)
        paths.append(str(path))
    plt.close(fig)
    return paths


def main() -> None:
    args = _arguments()
    if isinstance(args.n_azimuth, bool) or args.n_azimuth < 3:
        raise ValueError("n-azimuth must be an integer greater than or equal to 3")
    if not args.skip_mesh_guard and args.n_azimuth not in (
        N_AZIMUTH,
        GUARD_N_AZIMUTH,
    ):
        raise ValueError(
            "the full mesh guard supports production n-azimuth 96 or 192; "
            "use --skip-mesh-guard only for non-handover exploratory runs"
        )
    started = perf_counter()
    repository = _repository_provenance_before_generation()
    generation_command = _generation_command()
    input_grid_sha256 = _sha256(args.grid_npz)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stl = load_stl(args.stl)
    stl_diagnostics, levels, center = diagnose_stl(stl)
    if not stl_diagnostics.watertight:
        raise RuntimeError("STL is not watertight")
    profile_mm, _ = extract_profile(
        stl, stl_diagnostics, levels, center, PROFILE_SUBDIVISIONS
    )
    profile_m = profile_mm * 1.0e-3
    fill_height_m = fill_height_for_volume(profile_m, FILL_VOLUME_ML * 1.0e-6)
    liquid_profile = truncate_profile(profile_m, fill_height_m)
    grid = axisymmetric_spatial_grid(liquid_profile, n_z=N_Z, n_q=N_Q)

    with np.load(args.grid_npz) as accepted:
        _grid_matches_accepted_export(grid, accepted)
        if accepted["fill_height_mm"].item() != fill_height_m * 1.0e3:
            raise RuntimeError("fill height differs from accepted S8-A/B export")
        x_static = np.array(accepted["x_parallel"], dtype=float, copy=True)

    production = build_axisymmetric_ddf_kernel(
        grid, n_azimuth=args.n_azimuth, progress=_progress("production")
    )
    x_kernel = production.uniform_response
    uniform_error = x_kernel - x_static
    validation = _error_metrics(uniform_error, grid.volume)
    static_statistics = _statistics(x_static, grid.volume)
    kernel_statistics = _statistics(x_kernel, grid.volume)
    statistics_difference = {
        name: kernel_statistics[name] - static_statistics[name]
        for name in STATISTIC_NAMES
    }

    full_response, full_triangles = _full_liquid_response(
        liquid_profile, grid.positions, args.n_azimuth
    )
    cancellation = _error_metrics(x_kernel - full_response, grid.volume)
    static_reproduction = _error_metrics(full_response - x_static, grid.volume)

    guard_summary: dict[str, object]
    if args.skip_mesh_guard:
        guard_summary = {"performed": False, "passed": False}
    else:
        if args.n_azimuth == N_AZIMUTH:
            lower = production
            upper = build_axisymmetric_ddf_kernel(
                grid,
                n_azimuth=GUARD_N_AZIMUTH,
                progress=_progress("192-sector mesh comparison"),
            )
        else:
            lower = build_axisymmetric_ddf_kernel(
                grid,
                n_azimuth=N_AZIMUTH,
                progress=_progress("96-sector mesh comparison"),
            )
            upper = production
        guard_summary = {
            "performed": True,
            "selected_production_n_azimuth": args.n_azimuth,
            **_mesh_guard(lower, upper, grid),
        }
        upper_full, _ = _full_liquid_response(
            liquid_profile, grid.positions, GUARD_N_AZIMUTH
        )
        guard_summary["internal_boundary_cancellation"] = _error_metrics(
            upper.uniform_response - upper_full, grid.volume
        )

    npz_path = output_dir / "spatial_ddf_kernel_2ml.npz"
    json_path = output_dir / "spatial_ddf_kernel_2ml.json"
    _write_npz(
        npz_path,
        grid,
        production.kernel,
        x_static,
        x_kernel,
        fill_height_m,
    )
    figure_paths = _validation_figure(
        output_dir, liquid_profile, grid, x_static, x_kernel, validation
    )
    total_runtime = perf_counter() - started
    diagonal = np.diag(production.kernel)
    metadata = {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "description": "full geometry-only 2 mL spatial DDF coupling kernel",
        **_kernel_handover_metadata(input_grid_sha256),
        "grid": {
            "provenance": str(args.grid_npz.resolve()),
            "sha256": input_grid_sha256,
            "exact_array_match_to_accepted_s8_ab_export": True,
            "n_z": N_Z,
            "n_q": N_Q,
            "n_cells": grid.n_cells,
            "ordering": "zero-based cell_id = axial_index * n_q + q_index; axial-major then q-major",
            "representative_points_strictly_inside_own_cells": production.diagnostics.representative_points_strictly_inside,
        },
        "source_geometry": {
            "construction": "annular cell = outer simply-connected solid minus inner simply-connected solid; q_lo=0 has no inner solid",
            "profile": "z_lo, z_hi, and all production-profile knots strictly between; radii scaled by sqrt(q boundary)",
            "maximum_relative_source_volume_error": production.diagnostics.maximum_source_volume_relative_error,
        },
        "geometry": {
            "fill_volume_ml": FILL_VOLUME_ML,
            "fill_height_mm": fill_height_m * 1.0e3,
            "physical_bottom_mm": 0.0,
            "free_surface": "flat horizontal",
            "profile_extraction_method": PROFILE_EXTRACTION_METHOD,
            "profile_section_subdivisions": PROFILE_SUBDIVISIONS,
        },
        "stl": {"filename": stl.path.name, "sha256": _sha256(stl.path)},
        "provenance": {
            "demag3d_input_baseline_commit": BASELINE_COMMIT,
            "demag3d_input_baseline_tag": BASELINE_TAG,
            "repository_at_generation": repository,
            "generation_command": generation_command,
        },
        "production_numerics": {
            "n_azimuth": args.n_azimuth,
            "solver": "AnalyticTriangleSolver",
            "source_column_count": production.diagnostics.source_column_count,
            "solid_source_solve_count": production.diagnostics.solid_source_solve_count,
            "source_surface_triangles": production.diagnostics.total_surface_triangles_evaluated
            // grid.n_cells,
            "source_surface_triangle_target_evaluations": production.diagnostics.total_surface_triangles_evaluated,
            "full_liquid_surface_triangles": full_triangles,
            "kernel_generation_runtime_seconds": production.diagnostics.runtime_seconds,
            "total_script_runtime_seconds": total_runtime,
        },
        "kernel_diagnostics": {
            **asdict(production.diagnostics),
            "shape": list(production.kernel.shape),
            "dtype": str(production.kernel.dtype),
            "matrix_asymmetry_maximum_absolute": float(
                np.max(np.abs(production.kernel - production.kernel.T))
            ),
            "diagonal_all_finite": bool(np.all(np.isfinite(diagonal))),
            "diagonal_numerically_pathological": bool(
                np.any(~np.isfinite(diagonal)) or np.any(np.abs(diagonal) > 1.0)
            ),
        },
        "uniform_response_validation": {
            "identity": "K @ ones approximately equals x_parallel_static at the same representative points",
            **validation,
            "x_parallel_static_statistics": static_statistics,
            "x_parallel_kernel_uniform_statistics": kernel_statistics,
            "kernel_minus_static_statistics": statistics_difference,
        },
        "internal_boundary_cancellation": {
            "comparison": "sum of all finite source-cell responses versus independently solved complete 2 mL liquid geometry",
            **cancellation,
            "full_liquid_recomputed_minus_accepted_static": static_reproduction,
        },
        "mesh_guard": guard_summary,
        "exclusions": [
            "concentration",
            "polarization",
            "gamma",
            "Hz",
            "rad/s",
            "spin operators",
            "density matrices",
            "physical DDF prefactor",
            "secular spin-component weights",
        ],
        "outputs": {
            "npz": str(npz_path),
            "npz_sha256": _sha256(npz_path),
            "json": str(json_path),
            "validation_figures": [
                {"path": path, "sha256": _sha256(Path(path))}
                for path in figure_paths
            ],
        },
    }
    _write_json(json_path, metadata)

    print("S8-C FULL SPATIAL DDF KERNEL")
    print(f"kernel: {production.kernel.shape}, {production.kernel.nbytes} bytes")
    print(f"production runtime: {production.diagnostics.runtime_seconds:.3f} s")
    print(
        "diagonal min/mean/max: "
        f"{np.min(diagonal):+.9f}/{np.mean(diagonal):+.9f}/{np.max(diagonal):+.9f}"
    )
    print(
        "uniform response error max/RMS/mean-abs: "
        f"{validation['maximum_absolute_error']:.3e}/"
        f"{validation['rms_error']:.3e}/"
        f"{validation['mean_absolute_error']:.3e}"
    )
    print(f"internal-boundary max error: {cancellation['maximum_absolute_error']:.3e}")
    print(f"mesh guard passed: {guard_summary['passed']}")
    print(f"NPZ: {npz_path}")
    print(f"JSON: {json_path}")
    print(f"figures: {figure_paths}")


if __name__ == "__main__":
    main()
