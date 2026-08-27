"""Export a finite spatial DDF grid for the actual partially filled reactor."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from demag3d import (
    WeightedScalarStatistics,
    axisymmetric_spatial_grid,
    axisymmetric_volume_quadrature,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver
try:
    from examples.reactor_actual_fill_study import (
        MAGNETIZATION,
        N_AZIMUTH,
        PROFILE_EXTRACTION_METHOD,
        PROFILE_SUBDIVISIONS,
        RADIAL_ORDER,
        RADIAL_PANELS,
        SOLVER_NAME,
        Z_ORDER,
        Z_PANELS,
        _generation_command,
        _repository_provenance,
        _sha256,
        _surface_mesh_counts,
        diagnose_stl,
        extract_profile,
        fill_height_for_volume,
        load_stl,
        truncate_profile,
    )
except ModuleNotFoundError:  # Direct execution places examples/ on sys.path.
    from reactor_actual_fill_study import (  # type: ignore[no-redef]
        MAGNETIZATION,
        N_AZIMUTH,
        PROFILE_EXTRACTION_METHOD,
        PROFILE_SUBDIVISIONS,
        RADIAL_ORDER,
        RADIAL_PANELS,
        SOLVER_NAME,
        Z_ORDER,
        Z_PANELS,
        _generation_command,
        _repository_provenance,
        _sha256,
        _surface_mesh_counts,
        diagnose_stl,
        extract_profile,
        fill_height_for_volume,
        load_stl,
        truncate_profile,
    )


SCHEMA_NAME = "demag3d.spatial_ddf_grid"
SCHEMA_VERSION = "1.0"
DEFAULT_STL = Path("Reactor_SV_inner.stl")
DEFAULT_OUTPUT_DIR = Path("work/reports/s8_spatial_ddf_2ml")
DEFAULT_FILL_VOLUME_ML = 2.0
DEFAULT_N_Z = 24
DEFAULT_N_Q = 12
REFINEMENT_N_Z = 32
REFINEMENT_N_Q = 16
BASELINE_COMMIT = "80acfe2bac74503e511e9c9f754b6bcfe4eeb0ff"
BASELINE_TAG = "s7-flat-fill-baseline-validated"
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


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stl", type=Path, default=DEFAULT_STL)
    parser.add_argument("--fill-volume-ml", type=float, default=DEFAULT_FILL_VOLUME_ML)
    parser.add_argument("--n-z", type=int, default=DEFAULT_N_Z)
    parser.add_argument("--n-q", type=int, default=DEFAULT_N_Q)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _repository_provenance_before_generation() -> dict[str, object]:
    """Return Git provenance captured before any output artifact is written."""

    repository = dict(_repository_provenance())
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        repository["source_tree_clean_before_generation"] = None
        repository["status_porcelain_before_generation"] = None
    else:
        status = completed.stdout.rstrip("\n")
        repository["source_tree_clean_before_generation"] = status == ""
        repository["status_porcelain_before_generation"] = status
    return repository


def _model_b_contract_metadata() -> dict[str, object]:
    """Return the finalized full-kernel source-volume convention."""

    return {
        "status": "implemented by S8-C in the separate spatial DDF kernel export",
        "model_a": "q_i,a(t) = x_parallel_i * sum_j(V_j*m_j,a(t))/sum_j(V_j)",
        "model_b": "q_i,a(t) = sum_j K_ij*m_j,a(t)",
        "downstream_operation": "q = K @ m",
        "uniform_validation": "K @ ones approximately equals x_parallel at the same ordered target cells",
        "source_cell_volume_folded_into_K_ij": True,
        "usage_warning": "DO NOT multiply source magnetization by cell_volume again before K @ m.",
    }


def _statistics(values: np.ndarray, volumes: np.ndarray) -> dict[str, float]:
    statistics = WeightedScalarStatistics(values, volumes)
    return {name: float(getattr(statistics, name)) for name in STATISTIC_NAMES}


def _differences(first: dict[str, float], second: dict[str, float]) -> dict[str, Any]:
    return {
        name: {
            "signed": first[name] - second[name],
            "absolute": abs(first[name] - second[name]),
        }
        for name in STATISTIC_NAMES
    }


def _evaluate_spatial_grid(solver: AnalyticTriangleSolver, grid):
    points = grid.positions if hasattr(grid, "positions") else grid.points
    field = solver.demagnetizing_field(points, MAGNETIZATION)
    x_parallel = 1.0 / 3.0 + field[:, 2]
    expected = grid.n_cells if hasattr(grid, "n_cells") else grid.n_points
    if x_parallel.shape != (expected,) or not np.all(np.isfinite(x_parallel)):
        raise FloatingPointError("static x_parallel is not finite at every cell")
    return x_parallel


def _npz_arrays(grid, x_parallel: np.ndarray, fill_volume_ml: float, fill_height_m: float):
    return {
        "cell_id": grid.cell_id,
        "axial_index": grid.axial_index,
        "q_index": grid.q_index,
        "z_lo_mm": grid.z_lo * 1.0e3,
        "z_hi_mm": grid.z_hi * 1.0e3,
        "q_lo": grid.q_lo,
        "q_hi": grid.q_hi,
        "cell_volume_mm3": grid.volume * 1.0e9,
        "cell_volume_m3": grid.volume,
        "r_rep_mm": grid.r_rep * 1.0e3,
        "z_rep_mm": grid.z_rep * 1.0e3,
        "positions_mm": grid.positions * 1.0e3,
        "positions_m": grid.positions,
        "x_parallel": x_parallel,
        "fill_volume_ml": np.array(fill_volume_ml),
        "fill_height_mm": np.array(fill_height_m * 1.0e3),
    }


def write_export(
    output_path: Path,
    grid,
    x_parallel: np.ndarray,
    fill_volume_ml: float,
    fill_height_m: float,
) -> None:
    """Write the numerical NPZ payload used by the handover contract."""

    arrays = _npz_arrays(grid, x_parallel, fill_volume_ml, fill_height_m)
    expected = grid.n_cells
    per_cell = (
        "cell_id",
        "axial_index",
        "q_index",
        "z_lo_mm",
        "z_hi_mm",
        "q_lo",
        "q_hi",
        "cell_volume_mm3",
        "cell_volume_m3",
        "r_rep_mm",
        "z_rep_mm",
        "positions_mm",
        "positions_m",
        "x_parallel",
    )
    if any(len(arrays[name]) != expected for name in per_cell):
        raise ValueError("NPZ per-cell arrays do not agree with the grid size")
    np.savez_compressed(output_path, **arrays)


def _cell_polygon_mm(profile_m: np.ndarray, z_lo: float, z_hi: float, q_lo: float, q_hi: float):
    internal = profile_m[(profile_m[:, 0] > z_lo) & (profile_m[:, 0] < z_hi), 0]
    z = np.r_[z_lo, internal, z_hi]
    radius = np.interp(z, profile_m[:, 0], profile_m[:, 1])
    outer = np.column_stack((np.sqrt(q_hi) * radius, z))
    inner = np.column_stack((np.sqrt(q_lo) * radius[::-1], z[::-1]))
    return np.vstack((outer, inner)) * 1.0e3


def _volume_stem(fill_volume_ml: float) -> str:
    return f"{fill_volume_ml:g}".replace(".", "p") + "ml"


def _figure(
    output_dir: Path,
    profile_m: np.ndarray,
    grid,
    x_parallel: np.ndarray,
    fill_volume_ml: float,
) -> list[str]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42}
    )
    profile_mm = profile_m * 1.0e3
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 5.3), constrained_layout=True, sharey=True)
    for axis in axes:
        axis.plot(profile_mm[:, 1], profile_mm[:, 0], color="black", linewidth=1.2)
        axis.plot(np.zeros(len(profile_mm)), profile_mm[:, 0], color="0.35", linewidth=0.8)
        for axial in range(grid.n_z + 1):
            z = grid.z_lo[axial * grid.n_q] if axial < grid.n_z else grid.z_hi[-1]
            radius = np.interp(z, profile_m[:, 0], profile_m[:, 1])
            axis.plot([0.0, radius * 1.0e3], [z * 1.0e3] * 2, color="0.55", linewidth=0.35)
        for q in np.linspace(0.0, 1.0, grid.n_q + 1)[1:-1]:
            axis.plot(
                np.sqrt(q) * profile_mm[:, 1],
                profile_mm[:, 0],
                color="0.7",
                linewidth=0.3,
            )
        axis.axhline(profile_mm[-1, 0], color="#1565c0", linestyle="--", linewidth=1.0)
        axis.set_xlabel("r (mm)")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(left=0.0)
    axes[0].set_ylabel("z above physical bottom (mm)")
    axes[0].set_title("Finite cell boundaries\n(equal physical volume, not equal plotted area)")
    patches = [
        Polygon(
            _cell_polygon_mm(profile_m, z0, z1, q0, q1),
            closed=True,
        )
        for z0, z1, q0, q1 in zip(grid.z_lo, grid.z_hi, grid.q_lo, grid.q_hi)
    ]
    collection = PatchCollection(patches, cmap="coolwarm", edgecolor="none")
    collection.set_array(x_parallel)
    limit = float(np.max(np.abs(x_parallel)))
    collection.set_clim(-limit, limit)
    axes[1].add_collection(collection)
    axes[1].set_title(r"Representative static $x_\parallel$")
    colorbar = fig.colorbar(collection, ax=axes[1], shrink=0.72)
    colorbar.set_label(r"$x_\parallel = 1/3-N_\parallel$")
    fig.suptitle(
        f"Actual reactor, {fill_volume_ml:g} mL flat fill — "
        f"{grid.n_z} × {grid.n_q} = {grid.n_cells} cells"
    )
    paths = []
    for suffix in ("png", "pdf"):
        path = output_dir / f"01_spatial_ddf_grid_{_volume_stem(fill_volume_ml)}.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None)
        paths.append(str(path))
    plt.close(fig)
    return paths


def _print_statistics(label: str, values: dict[str, float]) -> None:
    print(f"{label}:")
    print("  " + ", ".join(f"{name}={values[name]:+.9f}" for name in STATISTIC_NAMES))


def main() -> None:
    args = _arguments()
    if not np.isfinite(args.fill_volume_ml) or args.fill_volume_ml <= 0.0:
        raise ValueError("fill-volume-ml must be finite and positive")
    repository = _repository_provenance_before_generation()
    generation_command = _generation_command()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stl = load_stl(args.stl)
    diagnostics, levels, center = diagnose_stl(stl)
    if not diagnostics.watertight:
        raise RuntimeError("STL is not watertight")
    profile_mm, _ = extract_profile(
        stl, diagnostics, levels, center, PROFILE_SUBDIVISIONS
    )
    profile_m = profile_mm * 1.0e-3
    target_m3 = args.fill_volume_ml * 1.0e-6
    fill_height_m = fill_height_for_volume(profile_m, target_m3)
    liquid_profile = truncate_profile(profile_m, fill_height_m)
    mesh = triangulated_surface_of_revolution(liquid_profile, n_azimuth=N_AZIMUTH)
    solver = AnalyticTriangleSolver(mesh)
    mesh_counts = _surface_mesh_counts(
        mesh, z_bottom=float(liquid_profile[0, 0]), z_fill=fill_height_m
    )

    production_grid = axisymmetric_spatial_grid(
        liquid_profile, n_z=args.n_z, n_q=args.n_q
    )
    refinement_grid = axisymmetric_spatial_grid(
        liquid_profile, n_z=REFINEMENT_N_Z, n_q=REFINEMENT_N_Q
    )
    production_x = _evaluate_spatial_grid(solver, production_grid)
    refinement_x = _evaluate_spatial_grid(solver, refinement_grid)

    reference_rule = axisymmetric_volume_quadrature(
        liquid_profile,
        z_panels=Z_PANELS,
        z_order=Z_ORDER,
        radial_panels=RADIAL_PANELS,
        radial_order=RADIAL_ORDER,
    )
    reference_x = _evaluate_spatial_grid(solver, reference_rule)
    production_statistics = _statistics(production_x, production_grid.volume)
    refinement_statistics = _statistics(refinement_x, refinement_grid.volume)
    reference_statistics = _statistics(reference_x, reference_rule.weights)
    production_vs_reference = _differences(production_statistics, reference_statistics)
    refinement_vs_reference = _differences(refinement_statistics, reference_statistics)
    production_vs_refinement = _differences(production_statistics, refinement_statistics)
    production_moment_maximum = max(
        production_vs_reference[name]["absolute"]
        for name in ("mean", "std", "rms", "mean_abs")
    )
    production_width_maximum = max(
        production_vs_reference[name]["absolute"]
        for name in ("p05", "p50", "p95", "p95_minus_p05")
    )
    production_is_adequate = (
        production_moment_maximum <= 1.0e-3
        and production_width_maximum <= 3.5e-3
    )

    volume_stem = _volume_stem(args.fill_volume_ml)
    npz_path = output_dir / f"spatial_ddf_grid_{volume_stem}.npz"
    write_export(
        npz_path,
        production_grid,
        production_x,
        args.fill_volume_ml,
        fill_height_m,
    )
    figure_paths = _figure(
        output_dir, liquid_profile, production_grid, production_x, args.fill_volume_ml
    )
    metadata = {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "description": f"{args.fill_volume_ml:g} mL actual-reactor spatial DDF grid",
        "baseline": {"commit": BASELINE_COMMIT, "tag": BASELINE_TAG},
        "repository_at_export": repository,
        "generation_command": generation_command,
        "stl": {"filename": stl.path.name, "sha256": _sha256(stl.path)},
        "geometry": {
            "fill_volume_ml": args.fill_volume_ml,
            "fill_height_mm": fill_height_m * 1.0e3,
            "physical_bottom_mm": 0.0,
            "free_surface": "flat horizontal",
            "profile_extraction_method": PROFILE_EXTRACTION_METHOD,
            "profile_section_subdivisions": PROFILE_SUBDIVISIONS,
        },
        "production_grid": {
            "n_z": production_grid.n_z,
            "n_q": production_grid.n_q,
            "n_cells": production_grid.n_cells,
            "cell_ordering": "zero-based cell_id = axial_index * n_q + q_index; axial-major then q-major",
            "equal_volume_method": "invert exact cumulative volume of the piecewise-linear R(z) profile for axial boundaries, then split q uniformly",
            "cell_boundary": "z_lo <= z <= z_hi; sqrt(q_lo)*R(z) <= r <= sqrt(q_hi)*R(z)",
            "representative_point": "exact volume-weighted z centroid of axial slab; q midpoint; r=sqrt(q_mid)*R(z_centroid); azimuth phi=0",
            "cell_volume_m3": {
                "exact_target_per_cell": target_m3 / production_grid.n_cells,
                "mean": float(np.mean(production_grid.volume)),
                "minimum": float(np.min(production_grid.volume)),
                "maximum": float(np.max(production_grid.volume)),
                "total": production_grid.total_volume,
                "maximum_relative_mismatch": production_grid.maximum_relative_volume_mismatch,
            },
        },
        "x_parallel": {
            "definition": "x_parallel = 1/3 - N_parallel = 1/3 + H_demag,z/M_z for unit +z magnetization",
            "solver": SOLVER_NAME,
            "magnetization_axis": "+z",
            "surface_mesh": {"n_azimuth": N_AZIMUTH, **asdict(mesh_counts)},
        },
        "high_resolution_reference": {
            "controls": {
                "z_panels": Z_PANELS,
                "z_order": Z_ORDER,
                "radial_panels": RADIAL_PANELS,
                "radial_order": RADIAL_ORDER,
                "n_points": reference_rule.n_points,
            },
            "statistics": reference_statistics,
        },
        "grid_refinement": {
            "production_statistics": production_statistics,
            "refinement_grid": {
                "n_z": REFINEMENT_N_Z,
                "n_q": REFINEMENT_N_Q,
                "n_cells": refinement_grid.n_cells,
            },
            "refinement_statistics": refinement_statistics,
            "production_minus_reference": production_vs_reference,
            "refinement_minus_reference": refinement_vs_reference,
            "production_minus_refinement": production_vs_refinement,
            "recommendation": {
                "n_z": production_grid.n_z if production_is_adequate else REFINEMENT_N_Z,
                "n_q": production_grid.n_q if production_is_adequate else REFINEMENT_N_Q,
                "n_cells": production_grid.n_cells if production_is_adequate else refinement_grid.n_cells,
                "production_grid_adequate": production_is_adequate,
                "basis": "production-vs-reference moment maximum <= 1e-3 and quantile/width maximum <= 3.5e-3",
                "production_moment_maximum_absolute_difference": production_moment_maximum,
                "production_quantile_width_maximum_absolute_difference": production_width_maximum,
            },
        },
        "future_kernel_contract": _model_b_contract_metadata(),
        "units": {
            "positions": ["mm", "m"],
            "cell_volume": ["mm3", "m3"],
            "x_parallel": "dimensionless",
            "B0_quantization_axis": "+z",
        },
        "exclusions": "demag3d geometry data contain no concentration, polarization, gamma, Hz, or spin-Hamiltonian prefactor.",
        "outputs": {
            "npz": str(npz_path),
            "npz_sha256": _sha256(npz_path),
            "figures": [
                {"path": path, "sha256": _sha256(Path(path))}
                for path in figure_paths
            ],
        },
    }
    json_path = output_dir / f"spatial_ddf_grid_{volume_stem}.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("S8-A/B SPATIAL DDF EXPORT")
    print(f"fill height: {fill_height_m * 1.0e3:.12f} mm")
    print(
        f"production grid: {production_grid.n_z} x {production_grid.n_q} = {production_grid.n_cells}; "
        f"cell volume mean/min/max={np.mean(production_grid.volume)*1e9:.12f}/"
        f"{np.min(production_grid.volume)*1e9:.12f}/{np.max(production_grid.volume)*1e9:.12f} mm^3; "
        f"max relative mismatch={production_grid.maximum_relative_volume_mismatch:.3e}"
    )
    _print_statistics("production", production_statistics)
    _print_statistics("high-resolution reference", reference_statistics)
    _print_statistics("32 x 16 refinement", refinement_statistics)
    print(f"NPZ: {npz_path}")
    print(f"JSON: {json_path}")
    print(f"figures: {figure_paths}")


if __name__ == "__main__":
    main()
