"""Generate representative meridional DDF field maps for the S6 reactor study.

The surface mesh, analytical field solver, and volume quadrature are the frozen
S6 production choices.  The regular r-z grid is used only for visualization;
all panel statistics come from the independent volume-weighted quadrature.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np

from demag3d import (
    AxisymmetricFieldMap,
    AxisymmetricReactorGeometry,
    WeightedScalarStatistics,
    axisymmetric_grid_from_profile,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    equal_volume_reactor_geometry,
    evaluate_axisymmetric_field_map,
    evaluate_axisymmetric_volume_field,
    fixed_envelope_reactor_geometry,
    plot_axisymmetric_scalar_map,
    prepare_axisymmetric_scalar_map,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver
from reactor_geometry_sweep import (
    N_AZIMUTH,
    N_BOTTOM,
    RADIAL_ORDER,
    RADIAL_PANELS,
    Z_ORDER,
    Z_PANELS,
)


DEFAULT_OUTPUT_DIR = Path("work/reports/s6_figures/maps")
RADIUS = 1.0
MAGNETIZATION = np.array([0.0, 0.0, 1.0])
SOLVER_NAME = "AnalyticTriangleSolver"
MAP_SPACING_OVER_R = 0.02
MAP_BOUNDARY_MARGIN_OVER_R = 1.0e-9
CONTOUR_BOUNDARY_MARGIN_OVER_R = 0.5 * MAP_SPACING_OVER_R
DISPLAY_X_LIMIT_OVER_R = 1.05
COLOR_MARGIN = 1.10
COLOR_INCREMENT = 0.05
COLORMAP = "RdBu_r"
PNG_DPI = 280
CACHE_SCHEMA_VERSION = 1
TALL_ASPECT_RATIO = 4.0
TALL_REFERENCE_Z_PANELS = 128
TALL_COMMON_X_LIMIT = 0.30
GUARD_COMFORT_FRACTION = 0.5
GUARD_METRICS = ("mean", "std", "rms", "mean_abs", "p05", "p95", "p95_minus_p05")
GUARD_TOLERANCES = {
    "mean": 2.0e-4,
    "std": 2.0e-4,
    "rms": 2.0e-4,
    "mean_abs": 2.0e-4,
    "p05": 1.0e-3,
    "p95": 1.0e-3,
    "p95_minus_p05": 2.0e-3,
}


@dataclass(frozen=True)
class MapCase:
    """One unique physical geometry selected for the map study."""

    key: str
    A_ref: float
    comparison_mode: str
    bottom_kind: str
    h_over_R: float


@dataclass(frozen=True)
class MapResult:
    """One field map, its independent bulk statistics, and provenance."""

    case: MapCase
    geometry: AxisymmetricReactorGeometry
    field_map: AxisymmetricFieldMap
    statistics: BulkStatistics
    npz_path: Path
    map_runtime: float
    statistics_runtime: float
    n_r: int
    n_z: int
    dr_over_R: float
    dz_over_R: float
    volume_z_panels: int
    n_azimuth: int


@dataclass(frozen=True)
class BulkStatistics:
    """Subset of validated volume statistics retained by map caches."""

    mean: float
    std: float
    rms: float
    mean_abs: float
    p05: float
    p95: float
    p95_minus_p05: float

    @classmethod
    def from_weighted(cls, statistics: WeightedScalarStatistics) -> BulkStatistics:
        return cls(
            mean=float(statistics.mean),
            std=float(statistics.std),
            rms=float(statistics.rms),
            mean_abs=float(statistics.mean_abs),
            p05=float(statistics.p05),
            p95=float(statistics.p95),
            p95_minus_p05=float(statistics.p95_minus_p05),
        )


@dataclass(frozen=True)
class VolumeCalculation:
    """One independently weighted volume-statistics calculation."""

    case: MapCase
    statistics: BulkStatistics
    z_panels: int
    n_azimuth: int
    runtime: float


@dataclass(frozen=True)
class GuardComparison:
    """Candidate-minus-reference differences for one targeted guard."""

    label: str
    candidate: VolumeCalculation
    reference: VolumeCalculation
    differences: dict[str, float]
    passed: bool
    comfortable: bool


@dataclass(frozen=True)
class Panel:
    key: str
    title: str
    statistics: str = "full"
    note: str | None = None


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--tall-only",
        action="store_true",
        help="run only the targeted S6-F2b A_ref=4 guards and map figures",
    )
    mode.add_argument(
        "--figure-08-from-cache",
        action="store_true",
        help="regenerate only Figure 08 from existing map NPZ caches",
    )
    return parser.parse_args()


def selected_cases() -> tuple[MapCase, ...]:
    """Return the 16 unique maps used across all accepted figures."""

    cases = (
        MapCase("flat_A2p0", 2.0, "flat_reference", "flat", 0.0),
        MapCase("fixed_cone_h0p33_A2p0", 2.0, "fixed_envelope", "cone", 0.33),
        MapCase("fixed_cone_h0p70_A2p0", 2.0, "fixed_envelope", "cone", 0.70),
        MapCase("fixed_cone_h1p50_A2p0", 2.0, "fixed_envelope", "cone", 1.50),
        MapCase(
            "fixed_cap_h0p80_A2p0", 2.0, "fixed_envelope", "spherical_cap", 0.80
        ),
        MapCase(
            "fixed_cap_h1p00_A2p0", 2.0, "fixed_envelope", "spherical_cap", 1.00
        ),
        MapCase("equal_cone_h0p60_A2p0", 2.0, "equal_volume", "cone", 0.60),
        MapCase(
            "equal_cap_h0p60_A2p0", 2.0, "equal_volume", "spherical_cap", 0.60
        ),
        MapCase("equal_cone_h1p00_A2p0", 2.0, "equal_volume", "cone", 1.00),
        MapCase(
            "equal_cap_h1p00_A2p0", 2.0, "equal_volume", "spherical_cap", 1.00
        ),
        MapCase("fixed_cone_h0p30_A1p5", 1.5, "fixed_envelope", "cone", 0.30),
        MapCase("fixed_cone_h0p30_A2p0", 2.0, "fixed_envelope", "cone", 0.30),
        MapCase("fixed_cone_h0p30_A2p5", 2.5, "fixed_envelope", "cone", 0.30),
        MapCase(
            "fixed_cap_h0p70_A2p0", 2.0, "fixed_envelope", "spherical_cap", 0.70
        ),
        MapCase("equal_cone_h0p70_A2p0", 2.0, "equal_volume", "cone", 0.70),
        MapCase(
            "equal_cap_h0p70_A2p0", 2.0, "equal_volume", "spherical_cap", 0.70
        ),
    )
    keys = [case.key for case in cases]
    physical = [
        (case.A_ref, case.comparison_mode, case.bottom_kind, case.h_over_R)
        for case in cases
    ]
    if len(keys) != len(set(keys)) or len(physical) != len(set(physical)):
        raise RuntimeError("selected map cases are not unique")
    return cases


def tall_cases() -> tuple[MapCase, ...]:
    """Return the nine targeted illustrative A_ref=4 geometries."""

    cases = (
        MapCase("flat_A4p0", 4.0, "flat_reference", "flat", 0.0),
        MapCase("fixed_cone_h0p70_A4p0", 4.0, "fixed_envelope", "cone", 0.70),
        MapCase(
            "fixed_cap_h0p70_A4p0", 4.0, "fixed_envelope", "spherical_cap", 0.70
        ),
        MapCase(
            "fixed_cap_h1p00_A4p0", 4.0, "fixed_envelope", "spherical_cap", 1.00
        ),
        MapCase("fixed_cone_h1p50_A4p0", 4.0, "fixed_envelope", "cone", 1.50),
        MapCase("equal_cone_h0p70_A4p0", 4.0, "equal_volume", "cone", 0.70),
        MapCase(
            "equal_cap_h0p70_A4p0", 4.0, "equal_volume", "spherical_cap", 0.70
        ),
        MapCase("equal_cone_h1p00_A4p0", 4.0, "equal_volume", "cone", 1.00),
        MapCase(
            "equal_cap_h1p00_A4p0", 4.0, "equal_volume", "spherical_cap", 1.00
        ),
    )
    if len({case.key for case in cases}) != len(cases):
        raise RuntimeError("illustrative tall reactor map cases are not unique")
    return cases


def _make_geometry(case: MapCase) -> AxisymmetricReactorGeometry:
    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.h_over_R * RADIUS,
        n_bottom=N_BOTTOM,
    )
    if case.comparison_mode in ("flat_reference", "fixed_envelope"):
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=case.A_ref * RADIUS
        )
    if case.comparison_mode == "equal_volume":
        return equal_volume_reactor_geometry(
            **kwargs, target_volume=case.A_ref * np.pi * RADIUS**3
        )
    raise ValueError(f"unknown comparison mode: {case.comparison_mode}")


def _map_grid_counts(geometry: AxisymmetricReactorGeometry) -> tuple[int, int]:
    n_r = int(np.ceil(1.0 / MAP_SPACING_OVER_R - 1.0e-12)) + 1
    height_over_R = geometry.total_height / geometry.radius
    n_z = int(np.ceil(height_over_R / MAP_SPACING_OVER_R - 1.0e-12)) + 1
    return n_r, n_z


def _full_mask(half_mask: np.ndarray) -> np.ndarray:
    return np.concatenate((half_mask[:, :0:-1], half_mask), axis=1)


def _save_npz(result: MapResult) -> None:
    prepared = prepare_axisymmetric_scalar_map(
        result.field_map, "x_parallel", full_cross_section=True
    )
    grid = result.field_map.grid
    geometry = result.geometry
    case = result.case
    stats = result.statistics
    np.savez_compressed(
        result.npz_path,
        cache_schema_version=np.array(CACHE_SCHEMA_VERSION),
        solver=np.array(SOLVER_NAME),
        x=prepared.horizontal,
        z=prepared.z,
        x_over_R=prepared.horizontal / geometry.radius,
        z_minus_z0_over_R=(prepared.z - geometry.z0) / geometry.radius,
        x_parallel=prepared.values,
        inside_target_mask=_full_mask(grid.inside_mask),
        valid_mask=_full_mask(grid.valid_mask),
        target_profile=geometry.target_profile,
        comparison_mode=np.array(case.comparison_mode),
        A_ref=np.array(case.A_ref),
        bottom_kind=np.array(case.bottom_kind),
        h_over_R=np.array(case.h_over_R),
        R=np.array(geometry.radius),
        H_over_R=np.array(geometry.cylinder_height_over_radius),
        T_over_R=np.array(geometry.total_height_over_radius),
        V_over_pi_R3=np.array(
            geometry.smooth_volume / (np.pi * geometry.radius**3)
        ),
        n_azimuth=np.array(result.n_azimuth),
        n_bottom=np.array(
            N_BOTTOM if case.bottom_kind == "spherical_cap" else -1
        ),
        volume_z_panels=np.array(result.volume_z_panels),
        volume_z_order=np.array(Z_ORDER),
        volume_radial_panels=np.array(RADIAL_PANELS),
        volume_radial_order=np.array(RADIAL_ORDER),
        volume_mean=np.array(stats.mean),
        volume_std=np.array(stats.std),
        volume_rms=np.array(stats.rms),
        volume_mean_abs=np.array(stats.mean_abs),
        volume_p05=np.array(stats.p05),
        volume_p95=np.array(stats.p95),
        volume_p95_minus_p05=np.array(stats.p95_minus_p05),
        visualization_grid_kind=np.array(
            "regular_r_z_half_plane_evaluated_then_mirrored"
        ),
        visualization_target_spacing_over_R=np.array(MAP_SPACING_OVER_R),
        visualization_dr_over_R=np.array(result.dr_over_R),
        visualization_dz_over_R=np.array(result.dz_over_R),
        visualization_n_r=np.array(result.n_r),
        visualization_n_z=np.array(result.n_z),
        visualization_boundary_margin_over_R=np.array(
            MAP_BOUNDARY_MARGIN_OVER_R
        ),
        zero_contour_boundary_margin_over_R=np.array(
            CONTOUR_BOUNDARY_MARGIN_OVER_R
        ),
        visualization_display_x_limit_over_R=np.array(DISPLAY_X_LIMIT_OVER_R),
        map_min=np.array(np.nanmin(prepared.values)),
        map_max=np.array(np.nanmax(prepared.values)),
        map_runtime_seconds=np.array(result.map_runtime),
        statistics_runtime_seconds=np.array(result.statistics_runtime),
    )


def _evaluate_volume_statistics(
    case: MapCase,
    *,
    z_panels: int,
    n_azimuth: int = N_AZIMUTH,
) -> VolumeCalculation:
    """Evaluate one volume rule without constructing a visualization map."""

    started = perf_counter()
    geometry = _make_geometry(case)
    mesh = triangulated_surface_of_revolution(
        geometry.target_profile, n_azimuth=n_azimuth
    )
    solver = AnalyticTriangleSolver(mesh)
    quadrature = axisymmetric_volume_quadrature(
        geometry.target_profile,
        z_panels=z_panels,
        z_order=Z_ORDER,
        radial_panels=RADIAL_PANELS,
        radial_order=RADIAL_ORDER,
    )
    sample = evaluate_axisymmetric_volume_field(solver, quadrature, MAGNETIZATION)
    statistics = BulkStatistics.from_weighted(
        axisymmetric_volume_statistics(sample, "x_parallel")
    )
    if not np.all(
        np.isfinite(tuple(getattr(statistics, metric) for metric in GUARD_METRICS))
    ):
        raise RuntimeError(f"non-finite volume statistics for {case.key}")
    return VolumeCalculation(
        case=case,
        statistics=statistics,
        z_panels=z_panels,
        n_azimuth=n_azimuth,
        runtime=perf_counter() - started,
    )


def _evaluate_case(
    case: MapCase,
    output_dir: Path,
    *,
    volume_z_panels: int = Z_PANELS,
    precomputed_volume: VolumeCalculation | None = None,
) -> MapResult:
    geometry = _make_geometry(case)
    if geometry.radius != RADIUS or geometry.z0 != 0.0:
        raise RuntimeError("normalized plotting assumes the frozen R=1, z0=0 study")
    mesh = triangulated_surface_of_revolution(
        geometry.target_profile, n_azimuth=N_AZIMUTH
    )
    solver = AnalyticTriangleSolver(mesh)

    if precomputed_volume is None:
        volume = _evaluate_volume_statistics(
            case, z_panels=volume_z_panels, n_azimuth=N_AZIMUTH
        )
    else:
        volume = precomputed_volume
        if (
            volume.case != case
            or volume.z_panels != volume_z_panels
            or volume.n_azimuth != N_AZIMUTH
        ):
            raise ValueError("precomputed volume calculation does not match map case")
    statistics = volume.statistics
    statistics_runtime = volume.runtime

    n_r, n_z = _map_grid_counts(geometry)
    grid = axisymmetric_grid_from_profile(
        geometry.target_profile,
        n_r=n_r,
        n_z=n_z,
        target_boundary_margin=MAP_BOUNDARY_MARGIN_OVER_R * RADIUS,
    )
    map_started = perf_counter()
    field_map = evaluate_axisymmetric_field_map(solver, grid, MAGNETIZATION)
    map_runtime = perf_counter() - map_started
    valid_values = field_map.x_parallel[grid.valid_mask]
    if valid_values.size == 0 or not np.all(np.isfinite(valid_values)):
        raise RuntimeError(f"non-finite or empty visualization map for {case.key}")
    if not np.all(
        np.isfinite(
            (
                *(getattr(statistics, metric) for metric in GUARD_METRICS),
            )
        )
    ):
        raise RuntimeError(f"non-finite volume statistics for {case.key}")

    result = MapResult(
        case=case,
        geometry=geometry,
        field_map=field_map,
        statistics=statistics,
        npz_path=output_dir / f"map_{case.key}.npz",
        map_runtime=map_runtime,
        statistics_runtime=statistics_runtime,
        n_r=n_r,
        n_z=n_z,
        dr_over_R=float((grid.r[1] - grid.r[0]) / geometry.radius),
        dz_over_R=float((grid.z[1] - grid.z[0]) / geometry.radius),
        volume_z_panels=volume_z_panels,
        n_azimuth=N_AZIMUTH,
    )
    _save_npz(result)
    return result


def _load_cached_map(case: MapCase, output_dir: Path) -> MapResult:
    """Load an existing map cache without repeating its physical evaluation."""

    path = output_dir / f"map_{case.key}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"required S6-F2 cache is missing: {path}; run the main map study first"
        )
    geometry = _make_geometry(case)
    with np.load(path) as cache:
        expected_metadata = {
            "A_ref": case.A_ref,
            "h_over_R": case.h_over_R,
            "R": geometry.radius,
        }
        for name, expected in expected_metadata.items():
            if not np.isclose(float(cache[name]), expected, rtol=0.0, atol=1.0e-12):
                raise RuntimeError(f"cached {name} does not match {case.key}")
        if str(cache["comparison_mode"]) != case.comparison_mode:
            raise RuntimeError(f"cached comparison mode does not match {case.key}")
        if str(cache["bottom_kind"]) != case.bottom_kind:
            raise RuntimeError(f"cached bottom kind does not match {case.key}")
        if str(cache["solver"]) != SOLVER_NAME:
            raise RuntimeError(f"cached solver does not match {case.key}")

        n_r = int(cache["visualization_n_r"])
        n_z = int(cache["visualization_n_z"])
        boundary_margin = float(cache["visualization_boundary_margin_over_R"])
        grid = axisymmetric_grid_from_profile(
            geometry.target_profile,
            n_r=n_r,
            n_z=n_z,
            target_boundary_margin=boundary_margin * geometry.radius,
        )
        full_values = np.asarray(cache["x_parallel"], dtype=float)
        center = n_r - 1
        half_values = full_values[:, center:]
        cached_half_valid = np.asarray(cache["valid_mask"], dtype=bool)[:, center:]
        if half_values.shape != grid.shape or not np.array_equal(
            cached_half_valid, grid.valid_mask
        ):
            raise RuntimeError(f"cached visualization grid does not match {case.key}")
        field = np.full(grid.shape + (3,), np.nan)
        field[grid.valid_mask, 0] = 0.0
        field[grid.valid_mask, 1] = 0.0
        field[..., 2][grid.valid_mask] = half_values[grid.valid_mask] - 1.0 / 3.0
        field_map = AxisymmetricFieldMap(grid, MAGNETIZATION, field)

        mean = float(cache["volume_mean"])
        std = float(cache["volume_std"])
        statistics = BulkStatistics(
            mean=mean,
            std=std,
            rms=(
                float(cache["volume_rms"])
                if "volume_rms" in cache.files
                else float(np.hypot(mean, std))
            ),
            mean_abs=(
                float(cache["volume_mean_abs"])
                if "volume_mean_abs" in cache.files
                else np.nan
            ),
            p05=float(cache["volume_p05"]),
            p95=float(cache["volume_p95"]),
            p95_minus_p05=float(cache["volume_p95_minus_p05"]),
        )
        return MapResult(
            case=case,
            geometry=geometry,
            field_map=field_map,
            statistics=statistics,
            npz_path=path,
            map_runtime=float(cache["map_runtime_seconds"]),
            statistics_runtime=float(cache["statistics_runtime_seconds"]),
            n_r=n_r,
            n_z=n_z,
            dr_over_R=float(cache["visualization_dr_over_R"]),
            dz_over_R=float(cache["visualization_dz_over_R"]),
            volume_z_panels=int(cache["volume_z_panels"]),
            n_azimuth=int(cache["n_azimuth"]),
        )


def _bulk_color_limit(results: Sequence[MapResult]) -> tuple[float, float]:
    reference = [result for result in results if result.case.A_ref == 2.0]
    q_bulk = max(
        max(abs(float(result.statistics.p05)), abs(float(result.statistics.p95)))
        for result in reference
    )
    x_lim = (
        np.ceil((COLOR_MARGIN * q_bulk) / COLOR_INCREMENT - 1.0e-12)
        * COLOR_INCREMENT
    )
    return q_bulk, float(x_lim)


def _guard_comparison(
    label: str,
    candidate: VolumeCalculation,
    reference: VolumeCalculation,
) -> GuardComparison:
    differences = {
        metric: getattr(candidate.statistics, metric)
        - getattr(reference.statistics, metric)
        for metric in GUARD_METRICS
    }
    ratios = {
        metric: abs(differences[metric]) / GUARD_TOLERANCES[metric]
        for metric in GUARD_METRICS
    }
    return GuardComparison(
        label=label,
        candidate=candidate,
        reference=reference,
        differences=differences,
        passed=all(ratio <= 1.0 for ratio in ratios.values()),
        comfortable=all(ratio <= GUARD_COMFORT_FRACTION for ratio in ratios.values()),
    )


def _run_tall_guards(
    cases: Sequence[MapCase],
) -> tuple[tuple[GuardComparison, ...], int, dict[str, VolumeCalculation]]:
    """Run only the requested A_ref=4 axial and cone-mesh guards."""

    by_key = {case.key: case for case in cases}
    guard_keys = (
        "flat_A4p0",
        "fixed_cone_h0p70_A4p0",
        "fixed_cap_h0p70_A4p0",
    )
    calculations: dict[tuple[str, int, int], VolumeCalculation] = {}

    def evaluate(key: str, z_panels: int, n_azimuth: int) -> VolumeCalculation:
        cache_key = (key, z_panels, n_azimuth)
        if cache_key not in calculations:
            print(
                f"  guard calculation: {key}, z_panels={z_panels}, "
                f"n_azimuth={n_azimuth}",
                flush=True,
            )
            calculations[cache_key] = _evaluate_volume_statistics(
                by_key[key], z_panels=z_panels, n_azimuth=n_azimuth
            )
        return calculations[cache_key]

    comparisons = []
    for key in guard_keys:
        candidate = evaluate(key, Z_PANELS, N_AZIMUTH)
        reference = evaluate(key, TALL_REFERENCE_Z_PANELS, N_AZIMUTH)
        comparisons.append(
            _guard_comparison(
                f"{key}: axial {Z_PANELS} vs {TALL_REFERENCE_Z_PANELS}",
                candidate,
                reference,
            )
        )
    cone_key = "fixed_cone_h0p70_A4p0"
    cone_mesh_candidate = evaluate(cone_key, TALL_REFERENCE_Z_PANELS, N_AZIMUTH)
    cone_mesh_reference = evaluate(cone_key, TALL_REFERENCE_Z_PANELS, 256)
    comparisons.append(
        _guard_comparison(
            f"{cone_key}: n_azimuth {N_AZIMUTH} vs 256 at z_panels=128",
            cone_mesh_candidate,
            cone_mesh_reference,
        )
    )

    axial_comparisons = comparisons[:3]
    selected_z_panels = (
        Z_PANELS
        if all(comparison.comfortable for comparison in axial_comparisons)
        else TALL_REFERENCE_Z_PANELS
    )
    if not comparisons[-1].passed:
        raise RuntimeError("A_ref=4 fixed-cone n_azimuth guard failed")
    selected = {
        key: calculations[(key, selected_z_panels, N_AZIMUTH)]
        for key in guard_keys
    }
    return tuple(comparisons), selected_z_panels, selected


def _print_tall_guards(
    comparisons: Sequence[GuardComparison], selected_z_panels: int
) -> None:
    print("\nTARGETED A_ref=4 NUMERICAL GUARDS")
    print(
        "  tolerances: moments=2e-4, p05/p95=1e-3, "
        "p95-p05=2e-3; comfortable means <=50% of each tolerance"
    )
    for comparison in comparisons:
        print(
            f"  {comparison.label}: "
            f"{'PASS' if comparison.passed else 'FAIL'}, "
            f"{'comfortable' if comparison.comfortable else 'not comfortable'}"
        )
        print(
            "    "
            + ", ".join(
                f"d({metric})={comparison.differences[metric]:+.3e}"
                for metric in GUARD_METRICS
            )
        )
    print(
        "  selected illustrative tall reactor volume rule: "
        f"z={selected_z_panels}x{Z_ORDER}, "
        f"radial={RADIAL_PANELS}x{RADIAL_ORDER}"
    )
    if selected_z_panels == TALL_REFERENCE_Z_PANELS:
        print(
            "  A_ref=4 uses 128 axial panels only; this approximately preserves "
            "the A_ref=2 physical axial sampling density and does not redefine S6-E."
        )
    else:
        print("  the frozen 64-panel production rule remains adequate at A_ref=4")


def _statistics_text(result: MapResult, mode: str) -> str:
    stats = result.statistics
    if mode == "mean_std":
        return (
            rf"$\langle x_\parallel\rangle={stats.mean:+.3f}$" "\n"
            rf"$\sigma={stats.std:.3f}$"
        )
    if mode == "width":
        return (
            rf"$\sigma={stats.std:.3f}$" "\n"
            rf"$p_{{95}}-p_{{05}}={stats.p95_minus_p05:.3f}$"
        )
    return (
        rf"$\langle x_\parallel\rangle={stats.mean:+.3f}$" "\n"
        rf"$\sigma={stats.std:.3f}$" "\n"
        rf"$p_{{95}}-p_{{05}}={stats.p95_minus_p05:.3f}$"
    )


def _plot_panel(
    ax: object,
    result: MapResult,
    panel: Panel,
    x_lim: float,
) -> tuple[object, bool]:
    _, _, artist, _ = plot_axisymmetric_scalar_map(
        result.field_map,
        "x_parallel",
        ax=ax,
        full_cross_section=True,
        add_colorbar=False,
        title=panel.title,
    )
    artist.set_cmap(COLORMAP)
    artist.set_clim(-x_lim, x_lim)
    artist.set_rasterized(True)
    prepared = prepare_axisymmetric_scalar_map(
        result.field_map, "x_parallel", full_cross_section=True
    )
    contour_half = np.array(result.field_map.x_parallel, copy=True)
    contour_half[
        result.field_map.grid.target_boundary_clearance
        < CONTOUR_BOUNDARY_MARGIN_OVER_R * result.geometry.radius
    ] = np.nan
    contour_values = np.concatenate(
        (contour_half[:, :0:-1], contour_half), axis=1
    )
    finite = contour_values[np.isfinite(contour_values)]
    has_zero_contour = bool(np.min(finite) < 0.0 < np.max(finite))
    if has_zero_contour:
        ax.contour(
            prepared.horizontal,
            prepared.z,
            np.ma.masked_invalid(contour_values),
            levels=[0.0],
            colors="#383838",
            linewidths=0.65,
            zorder=3,
        )
    for line in ax.lines:
        line.set_linewidth(1.05)
        line.set_zorder(4)
    ax.set_xlabel(r"$x/R$")
    ax.set_ylabel(r"$(z-z_0)/R$")
    ax.set_xlim(-DISPLAY_X_LIMIT_OVER_R, DISPLAY_X_LIMIT_OVER_R)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(direction="out", length=3.0)
    ax.text(
        0.035,
        0.965,
        _statistics_text(result, panel.statistics),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2.0),
        zorder=6,
    )
    if panel.note is not None:
        ax.text(
            0.5,
            0.025,
            panel.note,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#6f1d1b",
            bbox=dict(facecolor="white", edgecolor="#6f1d1b", alpha=0.86, pad=2.0),
            zorder=6,
        )
    return artist, has_zero_contour


def _shared_colorbar(figure: object, axes: object, artist: object) -> None:
    colorbar = figure.colorbar(
        artist,
        ax=np.asarray(axes).ravel().tolist(),
        fraction=0.035,
        pad=0.025,
        shrink=0.93,
    )
    colorbar.set_label(r"$x_\parallel = 1/3 - N_\parallel$ (dimensionless)")


def _save_figure(
    figure: object, output_dir: Path, stem: str
) -> tuple[tuple[Path, Path], float]:
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    started = perf_counter()
    figure.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return (png_path, pdf_path), perf_counter() - started


def _figure_fixed_envelope(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel("flat_A2p0", "Flat baseline"),
        Panel("fixed_cone_h0p33_A2p0", "Cone $h/R=0.33$\nmean-crossing region"),
        Panel("fixed_cone_h0p70_A2p0", "Cone $h/R=0.70$\nbroad low-width region"),
        Panel("fixed_cap_h0p80_A2p0", "Spherical cap $h/R=0.80$"),
        Panel("fixed_cap_h1p00_A2p0", "Hemisphere $h/R=1.00$"),
        Panel(
            "fixed_cone_h1p50_A2p0",
            "Deep cone $h/R=1.50$",
            note="sharp-apex values exceed bulk color range",
        ),
    )
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 7.6), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes.ravel(), panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, 2.04)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Fixed envelope: $A_{\rm ref}=2$, $T/R=2$",
        fontsize=12,
    )
    figure.subplots_adjust(left=0.07, right=0.88, bottom=0.07, top=0.91, wspace=0.16, hspace=0.24)
    return figure, contours


def _figure_equal_volume(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel("equal_cone_h0p60_A2p0", "Cone $h/R=0.60$"),
        Panel("equal_cap_h0p60_A2p0", "Spherical cap $h/R=0.60$"),
        Panel("equal_cone_h1p00_A2p0", "Cone $h/R=1.00$"),
        Panel("equal_cap_h1p00_A2p0", "Spherical cap $h/R=1.00$"),
    )
    max_height = max(lookup[panel.key].geometry.total_height_over_radius for panel in panels)
    y_max = np.ceil(max_height / 0.05) * 0.05 + 0.02
    figure, axes = plt.subplots(2, 2, figsize=(7.8, 8.2), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes.ravel(), panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, y_max)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Equal volume: $A_{\rm ref}=2$, $V/(\pi R^3)=2$",
        fontsize=12,
    )
    figure.subplots_adjust(left=0.09, right=0.86, bottom=0.07, top=0.92, wspace=0.16, hspace=0.22)
    return figure, contours


def _figure_aspect_ratio(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = tuple(
        Panel(
            f"fixed_cone_h0p30_A{str(aspect).replace('.', 'p')}",
            rf"$A_{{\rm ref}}={aspect:.1f}$",
            statistics="mean_std",
        )
        for aspect in (1.5, 2.0, 2.5)
    )
    figure, axes = plt.subplots(1, 3, figsize=(8.5, 5.1), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes, panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(0.0, 2.5)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Fixed-envelope cones at common depth $h/R=0.30$ (not an optimum)",
        fontsize=12,
    )
    figure.subplots_adjust(left=0.08, right=0.87, bottom=0.09, top=0.88, wspace=0.17)
    return figure, contours


def _figure_matched_shapes(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel("fixed_cone_h0p70_A2p0", "Fixed envelope: cone", statistics="width"),
        Panel("fixed_cap_h0p70_A2p0", "Fixed envelope: spherical cap", statistics="width"),
        Panel("equal_cone_h0p70_A2p0", "Equal volume: cone", statistics="width"),
        Panel("equal_cap_h0p70_A2p0", "Equal volume: spherical cap", statistics="width"),
    )
    max_height = max(lookup[panel.key].geometry.total_height_over_radius for panel in panels)
    y_max = np.ceil(max_height / 0.05) * 0.05 + 0.02
    figure, axes = plt.subplots(2, 2, figsize=(7.8, 8.5), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes.ravel(), panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, y_max)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Matched cone/cap spatial comparison: $A_{\rm ref}=2$, $h/R=0.70$",
        fontsize=12,
    )
    figure.subplots_adjust(left=0.09, right=0.86, bottom=0.07, top=0.92, wspace=0.16, hspace=0.22)
    return figure, contours


def _figure_tall_fixed_envelope(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel("flat_A4p0", "Flat cylinder", statistics="mean_std"),
        Panel("fixed_cone_h0p70_A4p0", "Cone $h/R=0.70$", statistics="mean_std"),
        Panel(
            "fixed_cap_h0p70_A4p0",
            "Spherical cap $h/R=0.70$",
            statistics="mean_std",
        ),
        Panel(
            "fixed_cap_h1p00_A4p0", "Hemisphere $h/R=1.00$", statistics="mean_std"
        ),
        Panel(
            "fixed_cone_h1p50_A4p0",
            "Deep cone $h/R=1.50$",
            statistics="mean_std",
            note="sharp-apex values exceed bulk range",
        ),
    )
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 11.3), sharex=True, sharey=True)
    used_axes = axes.ravel()[: len(panels)]
    axes.ravel()[-1].set_visible(False)
    contours = {}
    artist = None
    for ax, panel in zip(used_axes, panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, 4.04)
    _shared_colorbar(figure, used_axes, artist)
    figure.suptitle(
        r"Illustrative tall reactor: fixed envelope, $A_{\rm ref}=4$, $T/R=4$",
        fontsize=12,
    )
    figure.subplots_adjust(
        left=0.07, right=0.88, bottom=0.06, top=0.93, wspace=0.18, hspace=0.20
    )
    return figure, contours


def _figure_tall_equal_volume(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel("equal_cone_h0p70_A4p0", "Cone $h/R=0.70$", statistics="mean_std"),
        Panel(
            "equal_cap_h0p70_A4p0",
            "Spherical cap $h/R=0.70$",
            statistics="mean_std",
        ),
        Panel("equal_cone_h1p00_A4p0", "Cone $h/R=1.00$", statistics="mean_std"),
        Panel(
            "equal_cap_h1p00_A4p0",
            "Spherical cap $h/R=1.00$",
            statistics="mean_std",
        ),
    )
    max_height = max(lookup[panel.key].geometry.total_height_over_radius for panel in panels)
    y_max = np.ceil(max_height / 0.05) * 0.05 + 0.02
    figure, axes = plt.subplots(2, 2, figsize=(8.0, 11.8), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes.ravel(), panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, y_max)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Illustrative tall reactor: equal volume, $A_{\rm ref}=4$, "
        r"$V/(\pi R^3)=4$",
        fontsize=12,
    )
    figure.subplots_adjust(
        left=0.09, right=0.86, bottom=0.06, top=0.93, wspace=0.17, hspace=0.18
    )
    return figure, contours


def _figure_aspect_ratio_2_vs_4(
    plt: object, lookup: dict[str, MapResult], x_lim: float
) -> tuple[object, dict[str, bool]]:
    panels = (
        Panel(
            "fixed_cone_h0p70_A2p0",
            r"Cone: $A_{\rm ref}=2$",
            statistics="mean_std",
        ),
        Panel(
            "fixed_cone_h0p70_A4p0",
            r"Cone: $A_{\rm ref}=4$",
            statistics="mean_std",
        ),
        Panel(
            "fixed_cap_h0p70_A2p0",
            r"Spherical cap: $A_{\rm ref}=2$",
            statistics="mean_std",
        ),
        Panel(
            "fixed_cap_h0p70_A4p0",
            r"Spherical cap: $A_{\rm ref}=4$",
            statistics="mean_std",
        ),
    )
    figure, axes = plt.subplots(2, 2, figsize=(8.0, 10.8), sharex=True, sharey=True)
    contours = {}
    artist = None
    for ax, panel in zip(axes.ravel(), panels):
        artist, contours[panel.key] = _plot_panel(ax, lookup[panel.key], panel, x_lim)
        ax.set_ylim(-0.04, 4.04)
    _shared_colorbar(figure, axes, artist)
    figure.suptitle(
        r"Fixed envelope at $h/R=0.70$: $A_{\rm ref}=2$ study slice vs "
        r"illustrative $A_{\rm ref}=4$ reactor",
        fontsize=12,
    )
    figure.subplots_adjust(
        left=0.09, right=0.86, bottom=0.06, top=0.93, wspace=0.17, hspace=0.18
    )
    return figure, contours


def _print_configuration(
    output_dir: Path,
    cases: Sequence[MapCase],
    *,
    volume_z_panels: int = Z_PANELS,
    study_label: str = "S6-F2",
) -> None:
    print(f"REACTOR GEOMETRY MAPS ({study_label})")
    print(f"  output directory: {output_dir}")
    print(f"  unique physical maps: {len(cases)}")
    print("  solver: AnalyticTriangleSolver")
    print(f"  production surface mesh: n_azimuth={N_AZIMUTH}, cap n_bottom={N_BOTTOM}")
    print(
        "  volume quadrature: "
        f"z={volume_z_panels}x{Z_ORDER}, radial={RADIAL_PANELS}x{RADIAL_ORDER}"
    )
    print("  visualization grid: regular half-plane r-z grid, mirrored after evaluation")
    print(f"  target map spacing: {MAP_SPACING_OVER_R:.5f} R")
    print(f"  target-boundary margin: {MAP_BOUNDARY_MARGIN_OVER_R:.3e} R")
    print(
        "  zero-contour boundary margin: "
        f"{CONTOUR_BOUNDARY_MARGIN_OVER_R:.5f} R"
    )
    print(
        "  displayed horizontal range: "
        f"{-DISPLAY_X_LIMIT_OVER_R:.2f} <= x/R <= {DISPLAY_X_LIMIT_OVER_R:.2f}"
    )
    print("  map pixels are not volume quadrature points")


def _print_map_diagnostic(result: MapResult) -> None:
    values = result.field_map.x_parallel[result.field_map.grid.valid_mask]
    stats = result.statistics
    geometry = result.geometry
    print(f"\nMAP {result.case.key}")
    print(
        f"  mode={result.case.comparison_mode}, A_ref={result.case.A_ref:.1f}, "
        f"bottom={result.case.bottom_kind}, h/R={result.case.h_over_R:.2f}"
    )
    print(
        f"  H/R={geometry.cylinder_height_over_radius:.8f}, "
        f"T/R={geometry.total_height_over_radius:.8f}, "
        "V/(pi R^3)="
        f"{geometry.smooth_volume / (np.pi * geometry.radius**3):.8f}"
    )
    print(
        f"  grid n_r={result.n_r}, n_z={result.n_z}, "
        f"dr/R={result.dr_over_R:.8f}, dz/R={result.dz_over_R:.8f}"
    )
    print(
        f"  numerical rule: n_azimuth={result.n_azimuth}, "
        f"volume z={result.volume_z_panels}x{Z_ORDER}, "
        f"radial={RADIAL_PANELS}x{RADIAL_ORDER}"
    )
    print(f"  finite? {'YES' if np.all(np.isfinite(values)) else 'NO'} (valid pixels)")
    print(f"  map min={np.min(values):+.8f}, map max={np.max(values):+.8f}")
    print("  map min/max are visualization-pixel diagnostics only")
    print(
        "  volume weighted: "
        f"mean={stats.mean:+.8f}, std={stats.std:.8f}, "
        f"p05={stats.p05:+.8f}, p95={stats.p95:+.8f}, "
        f"p95-p05={stats.p95_minus_p05:.8f}"
    )
    print(
        f"  runtimes: map={result.map_runtime:.3f} s, "
        f"volume statistics={result.statistics_runtime:.3f} s"
    )
    print(f"  NPZ: {result.npz_path}")


def _matplotlib_style() -> dict[str, object]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def _run_main_study(output_dir: Path) -> None:
    cases = selected_cases()
    _print_configuration(output_dir, cases)

    calculation_started = perf_counter()
    results = []
    for index, case in enumerate(cases, start=1):
        print(f"\n  calculating map {index}/{len(cases)}: {case.key}", flush=True)
        result = _evaluate_case(case, output_dir)
        results.append(result)
        _print_map_diagnostic(result)
    calculation_runtime = perf_counter() - calculation_started
    lookup = {result.case.key: result for result in results}

    q_bulk, x_lim = _bulk_color_limit(results)
    print("\nCOMMON BULK COLOR SCALE")
    print("  reference set: every selected A_ref=2 map")
    print("  q_bulk = max over maps of max(abs(p05), abs(p95))")
    print(f"  q_bulk={q_bulk:.8f}")
    print(f"  margin factor={COLOR_MARGIN:.2f}")
    print(f"  rounded upward in {COLOR_INCREMENT:.2f} increments")
    print(f"  x_lim={x_lim:.8f}; vmin={-x_lim:.8f}, vmax={x_lim:.8f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_paths: list[Path] = []
    zero_contours: dict[str, bool] = {}
    export_runtime = 0.0
    with plt.rc_context(_matplotlib_style()):
        figure_builders = (
            ("01_fixed_envelope_maps", _figure_fixed_envelope),
            ("02_equal_volume_maps", _figure_equal_volume),
            ("03_aspect_ratio_fixed_cone_maps", _figure_aspect_ratio),
            ("04_cone_cap_matched_maps", _figure_matched_shapes),
        )
        for stem, builder in figure_builders:
            figure, contours = builder(plt, lookup, x_lim)
            paths, elapsed = _save_figure(figure, output_dir, stem)
            figure_paths.extend(paths)
            zero_contours.update(contours)
            export_runtime += elapsed
            plt.close(figure)

    total_map_runtime = sum(result.map_runtime for result in results)
    total_statistics_runtime = sum(result.statistics_runtime for result in results)
    aspect_keys = (
        "fixed_cone_h0p30_A1p5",
        "fixed_cone_h0p30_A2p0",
        "fixed_cone_h0p30_A2p5",
    )
    aspect_means = [lookup[key].statistics.mean for key in aspect_keys]
    aspect_sign_explained = aspect_means[0] < 0.0 and aspect_means[2] > 0.0

    print("\nZERO CONTOURS")
    for key in sorted(zero_contours):
        print(f"  {key}: {'drawn' if zero_contours[key] else 'absent (one-signed map)'}")
    print("\nOUTPUT AND RUNTIME")
    print(f"  output directory: {output_dir}")
    print(f"  unique maps: {len(results)}")
    print(f"  summed physical-map evaluation time: {total_map_runtime:.3f} s")
    print(f"  summed volume-statistics time: {total_statistics_runtime:.3f} s")
    print(f"  complete calculation/cache time: {calculation_runtime:.3f} s")
    print(f"  figure export time: {export_runtime:.3f} s")
    print("  NPZ files:")
    for result in results:
        print(f"    {result.npz_path}")
    print("  figure files:")
    for path in figure_paths:
        print(f"    {path}")
    print("  optional apex detail: skipped; the common bulk grid is not a tip-refinement study")
    print("  deep-cone pixels outside the common bulk scale are intentionally saturated")
    print("  all displayed statistics are volume weighted; no pixel statistic is physical")
    print(
        "  aspect-ratio sign behavior at h/R=0.30: "
        f"{'negative-to-positive balance shown' if aspect_sign_explained else 'REVIEW REQUIRED'}"
    )
    if not aspect_sign_explained:
        raise RuntimeError("aspect-ratio maps do not reproduce the established sign behavior")


def _print_tall_comparisons(lookup: dict[str, MapResult]) -> None:
    pairs = (
        ("Flat cylinder", "flat_A2p0", "flat_A4p0"),
        (
            "Fixed cone h/R=0.70",
            "fixed_cone_h0p70_A2p0",
            "fixed_cone_h0p70_A4p0",
        ),
        (
            "Fixed spherical cap h/R=0.70",
            "fixed_cap_h0p70_A2p0",
            "fixed_cap_h0p70_A4p0",
        ),
    )
    print("\nA_ref=2 VERSUS 4 — VOLUME-WEIGHTED STATISTICS")
    print("  geometry                         A_ref       mean        std        rms    p95-p05")
    for label, reference_key, tall_key in pairs:
        for aspect, key in ((2.0, reference_key), (4.0, tall_key)):
            stats = lookup[key].statistics
            print(
                f"  {label:31s} {aspect:5.1f} {stats.mean:+10.7f} "
                f"{stats.std:10.7f} {stats.rms:10.7f} "
                f"{stats.p95_minus_p05:10.7f}"
            )
    mean_shifts = [
        lookup[tall_key].statistics.mean - lookup[reference_key].statistics.mean
        for _, reference_key, tall_key in pairs
    ]
    print("\nILLUSTRATIVE TALL REACTOR PHYSICAL INTERPRETATION")
    print(
        "  mean shift: "
        + (
            "positive for flat, cone, and cap"
            if all(shift > 0.0 for shift in mean_shifts)
            else "REVIEW REQUIRED"
        )
    )
    print(
        "  the tall maps show a longer central region with slowly varying, "
        "more positive x_parallel"
    )
    print(
        "  top and shaped-bottom perturbations occupy a smaller fraction of "
        "the total liquid height"
    )
    print("  no cone/cap quality ranking is assigned")
    print(
        "  these are illustrative tall reactor geometries; actual engineering "
        "predictions require the measured reactor profile or STL/mesh"
    )


def _run_tall_study(output_dir: Path) -> None:
    study_started = perf_counter()
    cases = tall_cases()
    print("REACTOR GEOMETRY MAPS (S6-F2b TARGETED GUARDS)")
    print(
        "  A_ref=4 is an illustrative tall axisymmetric geometry, not the "
        "measured reactor"
    )
    guards, selected_z_panels, guarded_volumes = _run_tall_guards(cases)
    _print_tall_guards(guards, selected_z_panels)
    _print_configuration(
        output_dir,
        cases,
        volume_z_panels=selected_z_panels,
        study_label="S6-F2b ILLUSTRATIVE TALL REACTOR",
    )

    map_calculation_started = perf_counter()
    results = []
    for index, case in enumerate(cases, start=1):
        print(f"\n  calculating tall map {index}/{len(cases)}: {case.key}", flush=True)
        result = _evaluate_case(
            case,
            output_dir,
            volume_z_panels=selected_z_panels,
            precomputed_volume=guarded_volumes.get(case.key),
        )
        results.append(result)
        _print_map_diagnostic(result)
    map_calculation_runtime = perf_counter() - map_calculation_started

    reference_cases = {
        case.key: case
        for case in selected_cases()
        if case.key in (
            "flat_A2p0",
            "fixed_cone_h0p70_A2p0",
            "fixed_cap_h0p70_A2p0",
        )
    }
    print("\nREUSING S6-F2 A_ref=2 MAP CACHES")
    references = []
    for key in (
        "flat_A2p0",
        "fixed_cone_h0p70_A2p0",
        "fixed_cap_h0p70_A2p0",
    ):
        reference = _load_cached_map(reference_cases[key], output_dir)
        references.append(reference)
        print(f"  loaded without physical reevaluation: {reference.npz_path}")
    lookup = {result.case.key: result for result in (*results, *references)}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_paths: list[Path] = []
    zero_contours: dict[str, bool] = {}
    export_runtime = 0.0
    with plt.rc_context(_matplotlib_style()):
        figure_builders = (
            ("06_tall_fixed_envelope_maps", _figure_tall_fixed_envelope),
            ("07_tall_equal_volume_maps", _figure_tall_equal_volume),
            ("08_aspect_ratio_2_vs_4_maps", _figure_aspect_ratio_2_vs_4),
        )
        for stem, builder in figure_builders:
            figure, contours = builder(plt, lookup, TALL_COMMON_X_LIMIT)
            paths, elapsed = _save_figure(figure, output_dir, stem)
            figure_paths.extend(paths)
            zero_contours.update(contours)
            export_runtime += elapsed
            plt.close(figure)

    _print_tall_comparisons(lookup)
    total_runtime = perf_counter() - study_started
    print("\nILLUSTRATIVE TALL REACTOR OUTPUT AND RUNTIME")
    print(f"  common color limits: [{-TALL_COMMON_X_LIMIT:+.2f}, {TALL_COMMON_X_LIMIT:+.2f}]")
    print(f"  unique A_ref=4 maps: {len(results)}")
    print(f"  targeted guard comparisons: {len(guards)}")
    print(f"  map/statistics/cache phase: {map_calculation_runtime:.3f} s")
    print(f"  figure export time: {export_runtime:.3f} s")
    print(f"  complete targeted S6-F2b runtime: {total_runtime:.3f} s")
    print("  new NPZ files:")
    for result in results:
        print(f"    {result.npz_path}")
    print("  new figure files:")
    for path in figure_paths:
        print(f"    {path}")
    print("  optional Figure 09: skipped; Figure 08 already shows the tall-vessel effect")
    print("  zero contours:")
    for key in sorted(zero_contours):
        print(f"    {key}: {'drawn' if zero_contours[key] else 'absent (one-signed map)'}")
    print("  sharp-apex values outside +/-0.30 remain intentionally saturated")


def _regenerate_figure_08_from_cache(output_dir: Path) -> None:
    """Regenerate Figure 08 without evaluating fields or volume statistics."""

    all_cases = {case.key: case for case in (*selected_cases(), *tall_cases())}
    keys = (
        "fixed_cone_h0p70_A2p0",
        "fixed_cone_h0p70_A4p0",
        "fixed_cap_h0p70_A2p0",
        "fixed_cap_h0p70_A4p0",
    )
    lookup = {
        key: _load_cached_map(all_cases[key], output_dir) for key in keys
    }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(_matplotlib_style()):
        figure, _ = _figure_aspect_ratio_2_vs_4(
            plt, lookup, TALL_COMMON_X_LIMIT
        )
        paths, elapsed = _save_figure(
            figure, output_dir, "08_aspect_ratio_2_vs_4_maps"
        )
        plt.close(figure)
    print("REGENERATED FIGURE 08 FROM EXISTING NPZ CACHES ONLY")
    for path in paths:
        print(f"  {path}")
    print(f"  export time: {elapsed:.3f} s")


def main() -> None:
    args = _arguments()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.figure_08_from_cache:
        _regenerate_figure_08_from_cache(output_dir)
    elif args.tall_only:
        _run_tall_study(output_dir)
    else:
        _run_main_study(output_dir)


if __name__ == "__main__":
    main()
