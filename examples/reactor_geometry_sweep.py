"""Run the coarse physical reactor-geometry sweep (S6-E-C1).

The numerical method and all resolution controls in this example are frozen by
the preceding mesh and volume-sampling calibrations.  This is a physical sweep,
not a convergence study.  Its records and analysis helpers are intentionally
kept separate from presentation so a later figure script can reuse them.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from statistics import median
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np

from demag3d import (
    AxisymmetricReactorGeometry,
    AxisymmetricVolumeFieldSample,
    AxisymmetricVolumeQuadrature,
    WeightedScalarStatistics,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    equal_volume_reactor_geometry,
    evaluate_axisymmetric_volume_field,
    fixed_envelope_reactor_geometry,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver


RADIUS = 1.0
FIXED_TOTAL_HEIGHT = 2.0
EQUAL_TARGET_VOLUME = 2.0 * np.pi
MAGNETIZATION = np.array([0.0, 0.0, 1.0])

N_AZIMUTH = 96
N_BOTTOM = 16
Z_PANELS = 64
Z_ORDER = 2
RADIAL_PANELS = 24
RADIAL_ORDER = 2
N_VOLUME_POINTS = Z_PANELS * Z_ORDER * RADIAL_PANELS * RADIAL_ORDER

CONE_DEPTH_RATIOS = tuple(round(index / 10.0, 1) for index in range(1, 16))
CAP_DEPTH_RATIOS = tuple(round(index / 10.0, 1) for index in range(1, 11))
COMPARISON_MODES = ("fixed_envelope", "equal_volume")
BOTTOM_FAMILIES = ("cone", "spherical_cap")
STATISTIC_NAMES = (
    "mean",
    "std",
    "rms",
    "mean_abs",
    "minimum",
    "maximum",
    "p05",
    "p50",
    "p95",
    "p95_minus_p05",
    "positive_fraction",
    "negative_fraction",
    "zero_fraction",
)
BASELINE_DIFFERENCE_NAMES = (
    "mean",
    "std",
    "rms",
    "mean_abs",
    "p95_minus_p05",
)
SHAPE_COMPARISON_NAMES = BASELINE_DIFFERENCE_NAMES
EXTREMUM_REQUESTS = (
    ("maximum mean", "mean", max),
    ("minimum mean", "mean", min),
    ("maximum abs(mean)", "mean", lambda records, key: max(records, key=lambda r: abs(key(r)))),
    ("maximum rms", "rms", max),
    ("maximum mean_abs", "mean_abs", max),
    ("minimum std", "std", min),
    ("minimum p95_minus_p05", "p95_minus_p05", min),
)


@dataclass(frozen=True)
class SweepCase:
    """One physical geometry in one comparison family."""

    comparison_mode: str
    bottom_kind: str
    h_over_R: float


@dataclass(frozen=True)
class SweepRecord:
    """Geometry metadata, diagnostics, and x_parallel statistics for one case."""

    comparison_mode: str
    bottom_kind: str
    h_over_R: float
    radius: float
    bottom_depth: float
    cylinder_height: float
    total_height: float
    cylinder_height_over_R: float
    total_height_over_R: float
    smooth_volume: float
    smooth_volume_over_pi_R3: float
    target_profile_volume: float
    relative_profile_volume_error: float
    quadrature_volume: float
    relative_quadrature_volume_error: float
    n_azimuth: int
    n_bottom: int | None
    n_volume_points: int
    minimum_target_clearance: float
    runtime: float
    mean: float
    std: float
    rms: float
    mean_abs: float
    minimum: float
    maximum: float
    p05: float
    p50: float
    p95: float
    p95_minus_p05: float
    positive_fraction: float
    negative_fraction: float
    zero_fraction: float
    delta_flat_mean: float
    delta_flat_std: float
    delta_flat_rms: float
    delta_flat_mean_abs: float
    delta_flat_p95_minus_p05: float


@dataclass(frozen=True)
class CaseCalculation:
    """Reusable record plus pointwise data from one solver calculation."""

    record: SweepRecord
    geometry: AxisymmetricReactorGeometry
    quadrature: AxisymmetricVolumeQuadrature
    sample: AxisymmetricVolumeFieldSample


@dataclass(frozen=True)
class ShapeComparison:
    """Spherical-cap minus cone statistics at a common h/R."""

    comparison_mode: str
    h_over_R: float
    delta_mean: float
    delta_std: float
    delta_rms: float
    delta_mean_abs: float
    delta_p95_minus_p05: float


@dataclass(frozen=True)
class CoarseGridExtremum:
    comparison_mode: str
    bottom_kind: str
    description: str
    h_over_R: float
    value: float


@dataclass(frozen=True)
class Bracket:
    context: str
    metric: str
    lower_h_over_R: float
    upper_h_over_R: float


@dataclass(frozen=True)
class SweepResults:
    records: tuple[SweepRecord, ...]
    shape_comparisons: tuple[ShapeComparison, ...]
    extrema: tuple[CoarseGridExtremum, ...]
    sign_change_brackets: tuple[Bracket, ...]
    crossover_brackets: tuple[Bracket, ...]
    sanity_checks: tuple[tuple[str, bool], ...]
    total_runtime: float


def sweep_cases() -> tuple[SweepCase, ...]:
    """Return the complete, deterministic S6-E-C1 grid."""

    cases: list[SweepCase] = []
    for mode in COMPARISON_MODES:
        cases.append(SweepCase(mode, "flat", 0.0))
        cases.extend(SweepCase(mode, "cone", ratio) for ratio in CONE_DEPTH_RATIOS)
        cases.extend(
            SweepCase(mode, "spherical_cap", ratio)
            for ratio in CAP_DEPTH_RATIOS
        )
    return tuple(cases)


def make_geometry(case: SweepCase) -> AxisymmetricReactorGeometry:
    """Construct one intended smooth geometry without numerical renormalization."""

    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.h_over_R * RADIUS,
        n_bottom=N_BOTTOM,
    )
    if case.comparison_mode == "fixed_envelope":
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=FIXED_TOTAL_HEIGHT
        )
    if case.comparison_mode == "equal_volume":
        return equal_volume_reactor_geometry(
            **kwargs, target_volume=EQUAL_TARGET_VOLUME
        )
    raise ValueError(f"unknown comparison mode: {case.comparison_mode}")


def _statistics_values(stats: WeightedScalarStatistics) -> dict[str, float]:
    return {name: float(getattr(stats, name)) for name in STATISTIC_NAMES}


def evaluate_case_details(
    case: SweepCase,
    *,
    n_azimuth: int = N_AZIMUTH,
    radial_panels: int = RADIAL_PANELS,
) -> CaseCalculation:
    """Evaluate one case and retain pointwise data for targeted diagnostics."""

    started = perf_counter()
    geometry = make_geometry(case)
    mesh = triangulated_surface_of_revolution(
        geometry.target_profile, n_azimuth=n_azimuth
    )
    solver = AnalyticTriangleSolver(mesh)
    quadrature = axisymmetric_volume_quadrature(
        geometry.target_profile,
        z_panels=Z_PANELS,
        z_order=Z_ORDER,
        radial_panels=radial_panels,
        radial_order=RADIAL_ORDER,
    )
    sample = evaluate_axisymmetric_volume_field(solver, quadrature, MAGNETIZATION)
    statistics = axisymmetric_volume_statistics(sample, "x_parallel")
    statistic_values = _statistics_values(statistics)
    if not (
        np.all(np.isfinite(sample.H_demag))
        and np.all(np.isfinite(sample.x_parallel))
        and np.all(np.isfinite(tuple(statistic_values.values())))
    ):
        raise RuntimeError(f"non-finite field/statistic in {case}")
    if quadrature.minimum_target_boundary_clearance <= 0.0:
        raise RuntimeError(f"non-positive target clearance in {case}")

    elapsed = perf_counter() - started
    record = SweepRecord(
        comparison_mode=case.comparison_mode,
        bottom_kind=case.bottom_kind,
        h_over_R=case.h_over_R,
        radius=geometry.radius,
        bottom_depth=geometry.bottom_depth,
        cylinder_height=geometry.cylinder_height,
        total_height=geometry.total_height,
        cylinder_height_over_R=geometry.cylinder_height_over_radius,
        total_height_over_R=geometry.total_height_over_radius,
        smooth_volume=geometry.smooth_volume,
        smooth_volume_over_pi_R3=(
            geometry.smooth_volume / (np.pi * geometry.radius**3)
        ),
        target_profile_volume=geometry.target_profile_volume,
        relative_profile_volume_error=geometry.relative_profile_volume_error,
        quadrature_volume=quadrature.volume,
        relative_quadrature_volume_error=quadrature.relative_volume_error,
        n_azimuth=n_azimuth,
        n_bottom=N_BOTTOM if case.bottom_kind == "spherical_cap" else None,
        n_volume_points=quadrature.n_points,
        minimum_target_clearance=quadrature.minimum_target_boundary_clearance,
        runtime=elapsed,
        **statistic_values,
        **{f"delta_flat_{name}": 0.0 for name in BASELINE_DIFFERENCE_NAMES},
    )
    return CaseCalculation(record, geometry, quadrature, sample)


def evaluate_case(case: SweepCase) -> SweepRecord:
    """Evaluate one geometry exactly once with the frozen production protocol."""

    return evaluate_case_details(case).record


def _with_baseline_differences(
    records: Sequence[SweepRecord],
) -> tuple[SweepRecord, ...]:
    baselines = {
        record.comparison_mode: record
        for record in records
        if record.bottom_kind == "flat"
    }
    output = []
    for record in records:
        baseline = baselines[record.comparison_mode]
        changes = {
            f"delta_flat_{name}": getattr(record, name) - getattr(baseline, name)
            for name in BASELINE_DIFFERENCE_NAMES
        }
        values = {field.name: getattr(record, field.name) for field in fields(record)}
        values.update(changes)
        output.append(SweepRecord(**values))
    return tuple(output)


def shape_comparisons(records: Sequence[SweepRecord]) -> tuple[ShapeComparison, ...]:
    """Return cap-minus-cone differences over their common coarse grid."""

    lookup = {
        (record.comparison_mode, record.bottom_kind, record.h_over_R): record
        for record in records
    }
    comparisons = []
    for mode in COMPARISON_MODES:
        for ratio in CAP_DEPTH_RATIOS:
            cone = lookup[(mode, "cone", ratio)]
            cap = lookup[(mode, "spherical_cap", ratio)]
            comparisons.append(
                ShapeComparison(
                    comparison_mode=mode,
                    h_over_R=ratio,
                    **{
                        f"delta_{name}": getattr(cap, name) - getattr(cone, name)
                        for name in SHAPE_COMPARISON_NAMES
                    },
                )
            )
    return tuple(comparisons)


def coarse_grid_extrema(
    records: Sequence[SweepRecord],
) -> tuple[CoarseGridExtremum, ...]:
    """Find sampled extrema; these are not continuous optima."""

    extrema = []
    for mode in COMPARISON_MODES:
        for kind in BOTTOM_FAMILIES:
            group = [
                record
                for record in records
                if record.comparison_mode == mode and record.bottom_kind == kind
            ]
            for description, metric, selector in EXTREMUM_REQUESTS:
                selected = selector(group, key=lambda record: getattr(record, metric))
                extrema.append(
                    CoarseGridExtremum(
                        mode,
                        kind,
                        description,
                        selected.h_over_R,
                        getattr(selected, metric),
                    )
                )
    return tuple(extrema)


def _successive_change_brackets(
    pairs: Sequence[tuple[float, float]], context: str, metric: str
) -> list[Bracket]:
    brackets = []
    for (left_h, left_value), (right_h, right_value) in zip(pairs, pairs[1:]):
        if left_value == 0.0 or right_value == 0.0 or left_value * right_value < 0.0:
            brackets.append(Bracket(context, metric, left_h, right_h))
    return brackets


def sign_change_brackets(records: Sequence[SweepRecord]) -> tuple[Bracket, ...]:
    brackets = []
    for mode in COMPARISON_MODES:
        for kind in BOTTOM_FAMILIES:
            group = sorted(
                (
                    record
                    for record in records
                    if record.comparison_mode == mode and record.bottom_kind == kind
                ),
                key=lambda record: record.h_over_R,
            )
            for metric in ("mean", "p50"):
                pairs = [(record.h_over_R, getattr(record, metric)) for record in group]
                brackets.extend(
                    _successive_change_brackets(pairs, f"{mode}/{kind}", metric)
                )
    return tuple(brackets)


def crossover_brackets(
    comparisons: Sequence[ShapeComparison],
) -> tuple[Bracket, ...]:
    """Find brackets where cap-minus-cone ordering changes sign."""

    brackets = []
    for mode in COMPARISON_MODES:
        group = sorted(
            (item for item in comparisons if item.comparison_mode == mode),
            key=lambda item: item.h_over_R,
        )
        for metric in ("std", "p95_minus_p05", "mean_abs"):
            pairs = [
                (item.h_over_R, getattr(item, f"delta_{metric}")) for item in group
            ]
            brackets.extend(
                _successive_change_brackets(pairs, f"{mode}/cap-minus-cone", metric)
            )
    return tuple(brackets)


def sanity_checks(records: Sequence[SweepRecord]) -> tuple[tuple[str, bool], ...]:
    """Evaluate all required pre-interpretation physical sanity checks."""

    baselines = [record for record in records if record.bottom_kind == "flat"]
    baseline_stats_identical = all(
        getattr(baselines[0], name) == getattr(baselines[1], name)
        for name in STATISTIC_NAMES
    )
    equal_records = [
        record for record in records if record.comparison_mode == "equal_volume"
    ]
    fixed_records = [
        record for record in records if record.comparison_mode == "fixed_envelope"
    ]
    caps = [record for record in records if record.bottom_kind == "spherical_cap"]
    cones = [record for record in records if record.bottom_kind == "cone"]
    numeric_names = tuple(
        field.name
        for field in fields(SweepRecord)
        if field.type in (float, int, "float", "int")
    )
    checks = (
        ("flat baselines have numerically identical statistics", baseline_stats_identical),
        (
            "equal-volume smooth volumes equal 2*pi to floating precision",
            all(
                np.isclose(
                    record.smooth_volume,
                    EQUAL_TARGET_VOLUME,
                    rtol=16.0 * np.finfo(float).eps,
                    atol=0.0,
                )
                for record in equal_records
            ),
        ),
        (
            "fixed-envelope total heights equal 2 exactly",
            all(record.total_height == FIXED_TOTAL_HEIGHT for record in fixed_records),
        ),
        (
            "spherical-cap depths satisfy 0 < h/R <= 1",
            all(0.0 < record.h_over_R <= 1.0 for record in caps),
        ),
        (
            "cone depths satisfy 0 < h/R <= 1.5",
            all(0.0 < record.h_over_R <= 1.5 for record in cones),
        ),
        (
            "all recorded numerical fields and statistics are finite",
            all(
                np.isfinite(getattr(record, name))
                for record in records
                for name in numeric_names
            ),
        ),
        (
            "all volume quadrature points have positive target clearance",
            all(record.minimum_target_clearance > 0.0 for record in records),
        ),
        (
            "every geometry uses exactly 6144 volume points",
            all(record.n_volume_points == N_VOLUME_POINTS for record in records),
        ),
    )
    return checks


def run_sweep() -> SweepResults:
    """Calculate records, validate them, and only then derive trend summaries."""

    started = perf_counter()
    records = _with_baseline_differences(tuple(evaluate_case(case) for case in sweep_cases()))
    checks = sanity_checks(records)
    failures = [description for description, passed in checks if not passed]
    if failures:
        raise RuntimeError("sweep sanity checks failed: " + "; ".join(failures))
    comparisons = shape_comparisons(records)
    return SweepResults(
        records=records,
        shape_comparisons=comparisons,
        extrema=coarse_grid_extrema(records),
        sign_change_brackets=sign_change_brackets(records),
        crossover_brackets=crossover_brackets(comparisons),
        sanity_checks=checks,
        total_runtime=perf_counter() - started,
    )


def _group(
    records: Iterable[SweepRecord], mode: str, kind: str
) -> list[SweepRecord]:
    return sorted(
        (
            record
            for record in records
            if record.comparison_mode == mode and record.bottom_kind == kind
        ),
        key=lambda record: record.h_over_R,
    )


def print_baselines(records: Sequence[SweepRecord]) -> None:
    print("\nFLAT BASELINES")
    print("  mode                 mean       std       rms  mean_abs       p05       p50       p95   p95-p05")
    for record in (item for item in records if item.bottom_kind == "flat"):
        print(
            f"  {record.comparison_mode:<18s} {record.mean:+9.6f} {record.std:9.6f} "
            f"{record.rms:9.6f} {record.mean_abs:9.6f} {record.p05:+9.6f} "
            f"{record.p50:+9.6f} {record.p95:+9.6f} {record.p95_minus_p05:9.6f}"
        )


def print_trend_table(records: Sequence[SweepRecord], mode: str, kind: str) -> None:
    print(f"\n{mode.upper().replace('_', ' ')} — {kind.upper().replace('_', ' ')}")
    print(
        " h/R    H/R    T/R      mean       std       rms  mean_abs       p05       p50       p95   p95-p05    pos    neg  time(s)"
    )
    for record in _group(records, mode, kind):
        print(
            f" {record.h_over_R:3.1f} {record.cylinder_height_over_R:6.3f} "
            f"{record.total_height_over_R:6.3f} {record.mean:+9.6f} "
            f"{record.std:9.6f} {record.rms:9.6f} {record.mean_abs:9.6f} "
            f"{record.p05:+9.6f} {record.p50:+9.6f} {record.p95:+9.6f} "
            f"{record.p95_minus_p05:9.6f} {record.positive_fraction:6.3f} "
            f"{record.negative_fraction:6.3f} {record.runtime:8.3f}"
        )


def print_shape_table(
    comparisons: Sequence[ShapeComparison], mode: str
) -> None:
    print(f"\n{mode.upper().replace('_', ' ')} — SPHERICAL CAP MINUS CONE")
    print(" h/R     dmean      dstd      drms  dmean_abs  d(p95-p05)")
    for item in comparisons:
        if item.comparison_mode == mode:
            print(
                f" {item.h_over_R:3.1f} {item.delta_mean:+10.6f} "
                f"{item.delta_std:+10.6f} {item.delta_rms:+10.6f} "
                f"{item.delta_mean_abs:+10.6f} {item.delta_p95_minus_p05:+11.6f}"
            )


def print_extrema(extrema: Sequence[CoarseGridExtremum]) -> None:
    print("\nCOARSE-GRID EXTREMA (sampled h/R values; not continuous optima)")
    for item in extrema:
        print(
            f"  {item.comparison_mode:<14s} {item.bottom_kind:<15s} "
            f"{item.description:<22s}: h/R={item.h_over_R:3.1f}, value={item.value:+.8f}"
        )


def print_brackets(title: str, brackets: Sequence[Bracket]) -> None:
    print(f"\n{title}")
    if not brackets:
        print("  none on the coarse grid")
    for bracket in brackets:
        print(
            f"  {bracket.context}: {bracket.metric} changes ordering/sign "
            f"between h/R={bracket.lower_h_over_R:.1f} and {bracket.upper_h_over_R:.1f}"
        )


def print_flat_limit(records: Sequence[SweepRecord]) -> None:
    print("\nFLAT-LIMIT SAMPLE AT h/R=0.1 (geometry minus corresponding flat baseline)")
    print("  mode/kind                         dmean      dstd      drms  dmean_abs  d(p95-p05)")
    for record in records:
        if record.h_over_R == 0.1:
            print(
                f"  {record.comparison_mode + '/' + record.bottom_kind:<32s} "
                f"{record.delta_flat_mean:+10.6f} {record.delta_flat_std:+10.6f} "
                f"{record.delta_flat_rms:+10.6f} {record.delta_flat_mean_abs:+10.6f} "
                f"{record.delta_flat_p95_minus_p05:+11.6f}"
            )


def print_geometry_context(records: Sequence[SweepRecord]) -> None:
    print("\nFIXED-ENVELOPE VERSUS EQUAL-VOLUME GEOMETRY CONTEXT")
    print("  kind             h/R mode                 H/R    T/R  V/(pi R^3)")
    requested = {("cone", 0.5), ("cone", 1.0), ("cone", 1.5), ("spherical_cap", 0.5), ("spherical_cap", 1.0)}
    for kind, ratio in sorted(requested):
        for mode in COMPARISON_MODES:
            record = next(
                item
                for item in records
                if item.bottom_kind == kind
                and item.h_over_R == ratio
                and item.comparison_mode == mode
            )
            print(
                f"  {kind:<16s} {ratio:3.1f} {mode:<18s} "
                f"{record.cylinder_height_over_R:6.3f} {record.total_height_over_R:6.3f} "
                f"{record.smooth_volume_over_pi_R3:11.6f}"
            )


def print_secondary_diagnostics(records: Sequence[SweepRecord]) -> None:
    print("\nSECONDARY RANGE / PROFILE DIAGNOSTICS")
    print("  mode/kind                       h/R       min       max  rel profile V err  min clearance")
    for record in records:
        if record.bottom_kind != "flat":
            print(
                f"  {record.comparison_mode + '/' + record.bottom_kind:<31s} "
                f"{record.h_over_R:3.1f} {record.minimum:+9.6f} {record.maximum:+9.6f} "
                f"{record.relative_profile_volume_error:+17.6e} "
                f"{record.minimum_target_clearance:13.6e}"
            )


def print_runtime_summary(results: SweepResults) -> None:
    flat_cone_times = [
        record.runtime
        for record in results.records
        if record.bottom_kind in ("flat", "cone")
    ]
    cap_times = [
        record.runtime
        for record in results.records
        if record.bottom_kind == "spherical_cap"
    ]
    print("\nRUNTIME")
    print(f"  total sweep runtime:            {results.total_runtime:.3f} s")
    print(f"  median flat/cone runtime:       {median(flat_cone_times):.3f} s")
    print(f"  median spherical-cap runtime:   {median(cap_times):.3f} s")


def main() -> None:
    print("COARSE PHYSICAL REACTOR GEOMETRY SWEEP (S6-E-C1)")
    print("R=1, M=[0,0,1], x_parallel=1/3-N_parallel; dimensionless fields only.")
    print(
        "Frozen numerics: AnalyticTriangleSolver; n_azimuth=96; cap n_bottom=16; "
        "z=64x2; radial=24x2; 6144 volume points per geometry."
    )
    print(f"Cone h/R grid: {CONE_DEPTH_RATIOS}")
    print(f"Spherical-cap h/R grid: {CAP_DEPTH_RATIOS}")
    results = run_sweep()

    print("\nSANITY CHECKS (all passed before trend analysis)")
    for description, passed in results.sanity_checks:
        print(f"  {'PASS' if passed else 'FAIL'}: {description}")
    print_baselines(results.records)
    for mode in COMPARISON_MODES:
        for kind in BOTTOM_FAMILIES:
            print_trend_table(results.records, mode, kind)
    for mode in COMPARISON_MODES:
        print_shape_table(results.shape_comparisons, mode)
    print_extrema(results.extrema)
    print_brackets("MEAN AND MEDIAN SIGN-CHANGE BRACKETS", results.sign_change_brackets)
    print_brackets("CONE/CAP ORDERING CROSSOVER BRACKETS", results.crossover_brackets)
    print_flat_limit(results.records)
    print_geometry_context(results.records)
    print_secondary_diagnostics(results.records)
    print_runtime_summary(results)
    print("\nInterpretation reminder: signed bulk DDF (mean), local magnitude (rms/mean_abs),")
    print("and inhomogeneity (std/p95-p05) are separate criteria. No winner score is used.")
    print("All extrema and brackets are coarse-grid observations for possible S6-E-C2 refinement.")


if __name__ == "__main__":
    main()
