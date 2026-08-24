"""Run the targeted physical reactor refinement study (S6-E-C2).

This is deliberately not a second general sweep.  It evaluates only the
features selected from S6-E-C1, keeps the frozen production numerics, and
separates deep-cone pointwise-tail diagnostics from bulk-field observables.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import numpy as np

from reactor_geometry_sweep import (
    N_AZIMUTH,
    CaseCalculation,
    SweepCase,
    SweepRecord,
    evaluate_case_details,
)


REFERENCE_N_AZIMUTH = 256
REFERENCE_RADIAL_PANELS = 64
TAIL_THRESHOLDS = (0.2, 0.3, 0.5)
BULK_METRICS = ("mean", "std", "rms", "mean_abs", "p95", "p95_minus_p05")
BULK_TOLERANCES = {
    "mean": 2.0e-4,
    "std": 2.0e-4,
    "rms": 2.0e-4,
    "mean_abs": 2.0e-4,
    "p95": 1.0e-3,
    "p95_minus_p05": 2.0e-3,
}
MIN_QUADRATIC_SIDE_RISE = 2.0e-5

FIXED_CONE_MEAN_GRID = (0.31, 0.32, 0.33, 0.34, 0.35)
FIXED_CONE_MEDIAN_GRID = (0.500, 0.505, 0.510, 0.515, 0.520, 0.530)
FIXED_CONE_TURNING_GRID = tuple(round(value, 2) for value in np.arange(0.56, 0.801, 0.02))
FIXED_CAP_MEAN_GRID = (0.54, 0.56, 0.58)
FIXED_CAP_MAGNITUDE_GRID = (0.68, 0.70, 0.72, 0.74)
FIXED_CAP_HOMOGENEITY_GRID = (0.80, 0.82, 0.84)
EQUAL_CONE_TURNING_GRID = tuple(round(value, 2) for value in np.arange(0.54, 0.861, 0.02))
EQUAL_CAP_MAGNITUDE_GRID = (0.58, 0.60, 0.62, 0.64, 0.66)
EQUAL_CAP_HIGH_DEPTH_GRID = (0.90, 0.92, 0.94, 0.96, 0.98, 1.00)
EQUAL_CROSSOVER_REFINED_GRID = (0.94, 0.96, 0.98)
EQUAL_CROSSOVER_CONTEXT_GRID = (0.90, 1.00)
DEEP_CONE_RATIO = 1.50


@dataclass(frozen=True)
class Crossing:
    lower_h: float
    lower_value: float
    upper_h: float
    upper_value: float
    interpolated_h: float


@dataclass(frozen=True)
class TurningPoint:
    metric: str
    h_over_R: float
    value: float
    neighbors: tuple[tuple[float, float], ...]
    quadratic_h: float | None
    quadratic_value: float | None


@dataclass(frozen=True)
class DeepConeDiagnostic:
    calculation: CaseCalculation
    maximum_index: int
    maximum: float
    r: float
    z: float
    r_over_R: float
    zeta: float
    sqrt_q: float
    clearance: float
    normalized_clearance: float
    weight: float
    normalized_weight: float
    nearest_region: str
    positive_tail_fractions: tuple[tuple[float, float], ...]
    negative_tail_fraction: float


@dataclass(frozen=True)
class SummaryRow:
    feature: str
    sampled: str
    value: str
    interpolation: str
    classification: str


def _unique(values: Sequence[float]) -> tuple[float, ...]:
    return tuple(sorted(set(values)))


def requested_cases() -> tuple[SweepCase, ...]:
    """Return the unique targeted production cases, never the coarse sweep."""

    fixed_cone = _unique(
        FIXED_CONE_MEAN_GRID
        + FIXED_CONE_MEDIAN_GRID
        + FIXED_CONE_TURNING_GRID
        + (DEEP_CONE_RATIO,)
    )
    fixed_cap = _unique(
        FIXED_CAP_MEAN_GRID + FIXED_CAP_MAGNITUDE_GRID + FIXED_CAP_HOMOGENEITY_GRID
    )
    equal_cone = _unique(
        EQUAL_CONE_TURNING_GRID
        + EQUAL_CROSSOVER_REFINED_GRID
        + EQUAL_CROSSOVER_CONTEXT_GRID
        + (DEEP_CONE_RATIO,)
    )
    equal_cap = _unique(
        EQUAL_CAP_MAGNITUDE_GRID
        + EQUAL_CAP_HIGH_DEPTH_GRID
        + EQUAL_CROSSOVER_REFINED_GRID
        + EQUAL_CROSSOVER_CONTEXT_GRID
    )
    return tuple(
        [SweepCase("fixed_envelope", "cone", value) for value in fixed_cone]
        + [SweepCase("fixed_envelope", "spherical_cap", value) for value in fixed_cap]
        + [SweepCase("equal_volume", "cone", value) for value in equal_cone]
        + [SweepCase("equal_volume", "spherical_cap", value) for value in equal_cap]
    )


def _key(case: SweepCase) -> tuple[str, str, float]:
    return (case.comparison_mode, case.bottom_kind, case.h_over_R)


def _records(
    calculations: dict[tuple[str, str, float], CaseCalculation],
    mode: str,
    kind: str,
    grid: Sequence[float],
) -> list[SweepRecord]:
    return [calculations[(mode, kind, value)].record for value in grid]


def _linear_crossing(records: Sequence[SweepRecord], metric: str) -> Crossing:
    pairs = [(record.h_over_R, float(getattr(record, metric))) for record in records]
    candidates = []
    for (left_h, left_value), (right_h, right_value) in zip(pairs, pairs[1:]):
        if left_value == 0.0:
            candidates.append(Crossing(left_h, left_value, left_h, left_value, left_h))
        elif right_value == 0.0 or left_value * right_value < 0.0:
            estimate = left_h - left_value * (right_h - left_h) / (
                right_value - left_value
            )
            candidates.append(
                Crossing(left_h, left_value, right_h, right_value, estimate)
            )
    if not candidates:
        raise RuntimeError(f"no sampled {metric} sign change")
    return min(candidates, key=lambda item: item.upper_h - item.lower_h)


def _quadratic_vertex(
    left: tuple[float, float], center: tuple[float, float], right: tuple[float, float]
) -> tuple[float, float] | None:
    """Return a local vertex only for a clear three-point convex minimum."""

    if not (center[1] < left[1] and center[1] < right[1]):
        return None
    if min(left[1] - center[1], right[1] - center[1]) < MIN_QUADRATIC_SIDE_RISE:
        return None
    coefficients = np.polyfit(
        np.array([left[0], center[0], right[0]]),
        np.array([left[1], center[1], right[1]]),
        2,
    )
    quadratic, linear, constant = (float(value) for value in coefficients)
    if quadratic <= 0.0:
        return None
    vertex_h = -linear / (2.0 * quadratic)
    if not left[0] < vertex_h < right[0]:
        return None
    vertex_value = quadratic * vertex_h**2 + linear * vertex_h + constant
    return vertex_h, vertex_value


def _turning_point(records: Sequence[SweepRecord], metric: str) -> TurningPoint:
    ordered = sorted(records, key=lambda record: record.h_over_R)
    index = min(range(len(ordered)), key=lambda item: getattr(ordered[item], metric))
    selected = ordered[index]
    start = max(0, index - 1)
    stop = min(len(ordered), index + 2)
    neighbors = tuple(
        (record.h_over_R, float(getattr(record, metric)))
        for record in ordered[start:stop]
    )
    vertex = None
    if 0 < index < len(ordered) - 1:
        points = tuple(
            (record.h_over_R, float(getattr(record, metric)))
            for record in ordered[index - 1 : index + 2]
        )
        vertex = _quadratic_vertex(points[0], points[1], points[2])
    return TurningPoint(
        metric=metric,
        h_over_R=selected.h_over_R,
        value=float(getattr(selected, metric)),
        neighbors=neighbors,
        quadratic_h=None if vertex is None else vertex[0],
        quadratic_value=None if vertex is None else vertex[1],
    )


def _nearest_cone_region(calculation: CaseCalculation, index: int) -> str:
    geometry = calculation.geometry
    point = calculation.quadrature.points[index]
    meridional_point = np.array([point[2], point[0]])
    z0 = geometry.z0
    join_z = z0 + geometry.bottom_depth
    top_z = geometry.target_profile[-1, 0]
    radius = geometry.radius

    cone_start = np.array([z0, 0.0])
    cone_end = np.array([join_z, radius])
    direction = cone_end - cone_start
    projection = float(
        np.clip(
            ((meridional_point - cone_start) @ direction) / (direction @ direction),
            0.0,
            1.0,
        )
    )
    cone_distance = float(
        np.linalg.norm(meridional_point - (cone_start + projection * direction))
    )
    candidates = [(cone_distance, "cone side", projection)]
    if geometry.cylinder_height > 0.0 and point[2] >= join_z:
        candidates.append((radius - point[0], "cylinder side", np.nan))
    candidates.append((top_z - point[2], "top boundary", np.nan))
    _, region, cone_projection = min(candidates, key=lambda item: item[0])
    if region == "cone side":
        if cone_projection <= 0.1:
            return "cone side near tip"
        if cone_projection >= 0.9:
            return "cone side near cone/cylinder join"
    return region


def _deep_diagnostic(calculation: CaseCalculation) -> DeepConeDiagnostic:
    values = calculation.sample.x_parallel
    quadrature = calculation.quadrature
    index = int(np.argmax(values))
    point = quadrature.points[index]
    total_weight = float(np.sum(quadrature.weights))
    positive_tails = tuple(
        (
            threshold,
            float(np.sum(quadrature.weights[values > threshold]) / total_weight),
        )
        for threshold in TAIL_THRESHOLDS
    )
    return DeepConeDiagnostic(
        calculation=calculation,
        maximum_index=index,
        maximum=float(values[index]),
        r=float(point[0]),
        z=float(point[2]),
        r_over_R=float(point[0] / calculation.geometry.radius),
        zeta=float(quadrature.zeta[index]),
        sqrt_q=float(np.sqrt(quadrature.q[index])),
        clearance=float(quadrature.target_boundary_clearance[index]),
        normalized_clearance=float(
            quadrature.target_boundary_clearance[index] / calculation.geometry.radius
        ),
        weight=float(quadrature.weights[index]),
        normalized_weight=float(quadrature.weights[index] / total_weight),
        nearest_region=_nearest_cone_region(calculation, index),
        positive_tail_fractions=positive_tails,
        negative_tail_fraction=float(
            np.sum(quadrature.weights[values < -0.2]) / total_weight
        ),
    )


def _metric_differences(
    candidate: CaseCalculation, reference: CaseCalculation
) -> dict[str, float]:
    return {
        metric: getattr(candidate.record, metric) - getattr(reference.record, metric)
        for metric in BULK_METRICS
    }


def _check_bulk_stability(
    label: str, candidate: CaseCalculation, reference: CaseCalculation
) -> None:
    differences = _metric_differences(candidate, reference)
    failures = [
        f"{metric}={abs(differences[metric]):.3e}>{BULK_TOLERANCES[metric]:.3e}"
        for metric in BULK_METRICS
        if abs(differences[metric]) > BULK_TOLERANCES[metric]
    ]
    if failures:
        raise RuntimeError(
            f"deep-cone bulk quantities exceed calibrated tolerances for {label}: "
            + ", ".join(failures)
        )


def _print_grid(name: str, values: Sequence[float]) -> None:
    print(f"  {name:<33s}: " + ", ".join(f"{value:.3f}" for value in values))


def _print_records(title: str, records: Sequence[SweepRecord]) -> None:
    print(f"\n{title}")
    print("  h/R       mean        p50        std        rms   mean_abs    p95-p05")
    for record in records:
        print(
            f"  {record.h_over_R:5.3f} {record.mean:+10.7f} {record.p50:+10.7f} "
            f"{record.std:10.7f} {record.rms:10.7f} {record.mean_abs:10.7f} "
            f"{record.p95_minus_p05:10.7f}"
        )


def _print_crossing(label: str, crossing: Crossing) -> None:
    print(f"\n{label}")
    print(
        f"  narrowest sampled sign-change bracket: [{crossing.lower_h:.3f}, "
        f"{crossing.upper_h:.3f}] ({crossing.lower_value:+.8f}, "
        f"{crossing.upper_value:+.8f})"
    )
    print(
        f"  linear interpolation guide (not a physical root): "
        f"h/R={crossing.interpolated_h:.6f}"
    )


def _print_turning(label: str, turning: TurningPoint) -> None:
    print(
        f"  {label:<15s} discrete h/R={turning.h_over_R:.3f}, "
        f"value={turning.value:.8f}"
    )
    print(
        "    neighboring samples: "
        + ", ".join(f"{h:.3f}:{value:.8f}" for h, value in turning.neighbors)
    )
    if turning.quadratic_h is not None:
        print(
            f"    three-point quadratic interpolation guide: "
            f"h/R={turning.quadratic_h:.6f}, "
            f"value={turning.quadratic_value:.8f}"
        )
    else:
        print("    no quadratic estimate (no clear interior three-point convex minimum)")


def _print_diagnostic(label: str, diagnostic: DeepConeDiagnostic) -> None:
    record = diagnostic.calculation.record
    print(f"\n{label}")
    print(
        f"  mesh/sampling: n_azimuth={record.n_azimuth}, "
        f"radial_panels={diagnostic.calculation.quadrature.radial_panels}, "
        f"n_points={record.n_volume_points}"
    )
    print(
        f"  max={diagnostic.maximum:+.9f} at (r,z)=({diagnostic.r:.9f}, "
        f"{diagnostic.z:.9f}); region={diagnostic.nearest_region}"
    )
    print(
        f"  normalized: r/R={diagnostic.r_over_R:.9f}, "
        f"zeta={diagnostic.zeta:.9f}, r/R(z)=sqrt(q)={diagnostic.sqrt_q:.9f}"
    )
    print(
        f"  target-boundary clearance={diagnostic.clearance:.9e}, "
        f"clearance/R={diagnostic.normalized_clearance:.9e}"
    )
    print(
        f"  quadrature weight={diagnostic.weight:.9e}, "
        f"weight/volume={diagnostic.normalized_weight:.9e}"
    )
    tails = ", ".join(
        f"x>{threshold:.1f}: {fraction:.9e}"
        for threshold, fraction in diagnostic.positive_tail_fractions
    )
    print(f"  weighted tail fractions: {tails}, x<-0.2: {diagnostic.negative_tail_fraction:.9e}")


def _print_comparison(
    title: str,
    production: DeepConeDiagnostic,
    reference: DeepConeDiagnostic,
) -> None:
    print(f"\n{title}")
    print("  metric              production       reference       ref-prod")
    for metric in BULK_METRICS:
        production_value = float(getattr(production.calculation.record, metric))
        reference_value = float(getattr(reference.calculation.record, metric))
        print(
            f"  {metric:<17s} {production_value:+14.9f} {reference_value:+14.9f} "
            f"{reference_value - production_value:+12.3e}"
        )
    for metric in ("minimum", "maximum"):
        production_value = float(getattr(production.calculation.record, metric))
        reference_value = float(getattr(reference.calculation.record, metric))
        print(
            f"  {metric:<17s} {production_value:+14.9f} {reference_value:+14.9f} "
            f"{reference_value - production_value:+12.3e}"
        )
    production_tails = dict(production.positive_tail_fractions)
    reference_tails = dict(reference.positive_tail_fractions)
    for threshold in TAIL_THRESHOLDS:
        print(
            f"  fraction x>{threshold:<4.1f} {production_tails[threshold]:14.9e} "
            f"{reference_tails[threshold]:14.9e} "
            f"{reference_tails[threshold] - production_tails[threshold]:+12.3e}"
        )
    print(
        f"  fraction x<-0.2   {production.negative_tail_fraction:14.9e} "
        f"{reference.negative_tail_fraction:14.9e} "
        f"{reference.negative_tail_fraction - production.negative_tail_fraction:+12.3e}"
    )


def _turning_summary(
    label: str, turning: TurningPoint, classification: str = "BROAD/SHALLOW"
) -> SummaryRow:
    interpolation = (
        "—"
        if turning.quadratic_h is None
        else f"quadratic guide h/R={turning.quadratic_h:.5f}"
    )
    return SummaryRow(
        label,
        f"h/R={turning.h_over_R:.3f}",
        f"{turning.value:.8f}",
        interpolation,
        classification,
    )


def _print_summary(rows: Sequence[SummaryRow]) -> None:
    print("\nREFINED FEATURE SUMMARY — metric-specific features, not reactor optima")
    print("  feature                              sampled/bracket       metric value     interpolation             classification")
    for row in rows:
        print(
            f"  {row.feature:<36s} {row.sampled:<21s} {row.value:<16s} "
            f"{row.interpolation:<25s} {row.classification}"
        )


def main() -> None:
    started = perf_counter()
    print("TARGETED PHYSICAL REACTOR REFINEMENT (S6-E-C2)")
    print("R=1, M=[0,0,1], x_parallel=1/3-N_parallel; dimensionless fields only.")
    print(
        "Frozen production numerics: AnalyticTriangleSolver; n_azimuth=96; "
        "cap n_bottom=16; z=64x2; radial=24x2; 6144 points."
    )
    print("\nEXACT TARGETED PRODUCTION GRIDS")
    _print_grid("fixed cone mean crossing", FIXED_CONE_MEAN_GRID)
    _print_grid("fixed cone median crossing", FIXED_CONE_MEDIAN_GRID)
    _print_grid("fixed cone turning region", FIXED_CONE_TURNING_GRID)
    _print_grid("fixed cap mean region", FIXED_CAP_MEAN_GRID)
    _print_grid("fixed cap magnitude region", FIXED_CAP_MAGNITUDE_GRID)
    _print_grid("fixed cap homogeneity region", FIXED_CAP_HOMOGENEITY_GRID)
    _print_grid("equal cone turning region", EQUAL_CONE_TURNING_GRID)
    _print_grid("equal cap magnitude region", EQUAL_CAP_MAGNITUDE_GRID)
    _print_grid("equal cap high-depth region", EQUAL_CAP_HIGH_DEPTH_GRID)
    _print_grid("equal mean crossover refinement", EQUAL_CROSSOVER_REFINED_GRID)
    _print_grid("equal mean crossover context", EQUAL_CROSSOVER_CONTEXT_GRID)
    _print_grid("deep cone diagnostic", (DEEP_CONE_RATIO,))

    calculations = {
        _key(case): evaluate_case_details(case) for case in requested_cases()
    }
    production_cone_count = sum(
        calculation.record.bottom_kind == "cone"
        for calculation in calculations.values()
    )
    production_cap_count = sum(
        calculation.record.bottom_kind == "spherical_cap"
        for calculation in calculations.values()
    )

    fixed_mean_records = _records(
        calculations, "fixed_envelope", "cone", FIXED_CONE_MEAN_GRID
    )
    fixed_median_records = _records(
        calculations, "fixed_envelope", "cone", FIXED_CONE_MEDIAN_GRID
    )
    fixed_cone_records = _records(
        calculations, "fixed_envelope", "cone", FIXED_CONE_TURNING_GRID
    )
    fixed_cap_records = _records(
        calculations,
        "fixed_envelope",
        "spherical_cap",
        _unique(FIXED_CAP_MEAN_GRID + FIXED_CAP_MAGNITUDE_GRID + FIXED_CAP_HOMOGENEITY_GRID),
    )
    equal_cone_records = _records(
        calculations, "equal_volume", "cone", EQUAL_CONE_TURNING_GRID
    )
    equal_cap_records = _records(
        calculations,
        "equal_volume",
        "spherical_cap",
        _unique(EQUAL_CAP_MAGNITUDE_GRID + EQUAL_CAP_HIGH_DEPTH_GRID),
    )

    _print_records("FIXED CONE — SIGNED-MEAN REFINEMENT", fixed_mean_records)
    fixed_mean_crossing = _linear_crossing(fixed_mean_records, "mean")
    _print_crossing("FIXED CONE MEAN CROSSING", fixed_mean_crossing)
    _print_records("FIXED CONE — MEDIAN REFINEMENT", fixed_median_records)
    fixed_median_crossing = _linear_crossing(fixed_median_records, "p50")
    _print_crossing("FIXED CONE MEDIAN CROSSING", fixed_median_crossing)

    _print_records("FIXED CONE — COMMON TURNING GRID", fixed_cone_records)
    fixed_cone_turning = {
        metric: _turning_point(fixed_cone_records, metric)
        for metric in ("std", "rms", "mean_abs", "p95_minus_p05")
    }
    print("\nFIXED CONE METRIC-SPECIFIC TURNING LOCATIONS")
    for metric in ("std", "rms", "mean_abs", "p95_minus_p05"):
        _print_turning(metric, fixed_cone_turning[metric])

    _print_records("FIXED SPHERICAL CAP — TARGETED TURNING GRIDS", fixed_cap_records)
    fixed_cap_turning = {
        "mean": _turning_point(
            _records(calculations, "fixed_envelope", "spherical_cap", FIXED_CAP_MEAN_GRID),
            "mean",
        ),
        "mean_abs": _turning_point(
            _records(
                calculations,
                "fixed_envelope",
                "spherical_cap",
                FIXED_CAP_MAGNITUDE_GRID,
            ),
            "mean_abs",
        ),
        "std": _turning_point(
            _records(
                calculations,
                "fixed_envelope",
                "spherical_cap",
                FIXED_CAP_HOMOGENEITY_GRID,
            ),
            "std",
        ),
        "rms": _turning_point(
            _records(
                calculations,
                "fixed_envelope",
                "spherical_cap",
                FIXED_CAP_HOMOGENEITY_GRID,
            ),
            "rms",
        ),
    }
    print("\nFIXED SPHERICAL-CAP METRIC-SPECIFIC TURNING LOCATIONS")
    for metric in ("mean", "mean_abs", "std", "rms"):
        _print_turning(metric, fixed_cap_turning[metric])
    print("  p95-p05 was not searched: its h/R=1 coarse minimum is domain-boundary limited.")

    _print_records("EQUAL-VOLUME CONE — COMMON TURNING GRID", equal_cone_records)
    equal_cone_turning = {
        metric: _turning_point(equal_cone_records, metric)
        for metric in ("std", "rms", "mean_abs", "p95_minus_p05")
    }
    print("\nEQUAL-VOLUME CONE METRIC-SPECIFIC TURNING LOCATIONS")
    for metric in ("std", "rms", "mean_abs", "p95_minus_p05"):
        _print_turning(metric, equal_cone_turning[metric])
    print(
        "  The C2 window ended at h/R=0.86. S6-E-C-R follow-up identifies a "
        "broad p95-p05 trough around h/R=0.87-0.88, not a precise optimum."
    )

    _print_records("EQUAL-VOLUME SPHERICAL CAP — TARGETED TURNING GRIDS", equal_cap_records)
    equal_cap_turning = {
        "mean_abs": _turning_point(
            _records(
                calculations,
                "equal_volume",
                "spherical_cap",
                EQUAL_CAP_MAGNITUDE_GRID,
            ),
            "mean_abs",
        ),
        "rms": _turning_point(
            _records(
                calculations,
                "equal_volume",
                "spherical_cap",
                EQUAL_CAP_MAGNITUDE_GRID,
            ),
            "rms",
        ),
        "std": _turning_point(
            _records(
                calculations,
                "equal_volume",
                "spherical_cap",
                EQUAL_CAP_HIGH_DEPTH_GRID,
            ),
            "std",
        ),
    }
    print("\nEQUAL-VOLUME SPHERICAL-CAP METRIC-SPECIFIC TURNING LOCATIONS")
    for metric in ("mean_abs", "rms", "std"):
        _print_turning(metric, equal_cap_turning[metric])
    print("  p95-p05 was not searched: its h/R=1 minimum is domain-boundary limited.")

    crossover_grid = _unique(EQUAL_CROSSOVER_CONTEXT_GRID + EQUAL_CROSSOVER_REFINED_GRID)
    crossover_cones = _records(calculations, "equal_volume", "cone", crossover_grid)
    crossover_caps = _records(
        calculations, "equal_volume", "spherical_cap", crossover_grid
    )
    crossover_records = []
    print("\nEQUAL-VOLUME CAP MINUS CONE MEAN CROSSOVER")
    print("  h/R       cone mean        cap mean        cap-cone")
    for cone, cap in zip(crossover_cones, crossover_caps):
        difference = cap.mean - cone.mean
        crossover_records.append(
            SweepRecord(
                **{
                    **cone.__dict__,
                    "mean": difference,
                }
            )
        )
        print(
            f"  {cone.h_over_R:5.3f} {cone.mean:+14.9f} {cap.mean:+14.9f} "
            f"{difference:+14.9f}"
        )
    equal_mean_crossover = _linear_crossing(crossover_records, "mean")
    _print_crossing("EQUAL-VOLUME CAP/CONE MEAN ORDERING CHANGE", equal_mean_crossover)
    print(
        "\nFIXED-ENVELOPE CAP/CONE mean_abs ordering: numerically marginal ordering "
        "reversal somewhere in the coarse 0.2-0.3 interval; precise location not established."
    )

    production_deep = {}
    reference_deep = {}
    radial_deep = {}
    for mode in ("fixed_envelope", "equal_volume"):
        case = SweepCase(mode, "cone", DEEP_CONE_RATIO)
        production = calculations[_key(case)]
        reference = evaluate_case_details(case, n_azimuth=REFERENCE_N_AZIMUTH)
        radial_reference = evaluate_case_details(
            case, n_azimuth=N_AZIMUTH, radial_panels=REFERENCE_RADIAL_PANELS
        )
        _check_bulk_stability(f"{mode} production/reference mesh", production, reference)
        _check_bulk_stability(
            f"{mode} production/practical radial sampling", production, radial_reference
        )
        production_deep[mode] = _deep_diagnostic(production)
        reference_deep[mode] = _deep_diagnostic(reference)
        radial_deep[mode] = _deep_diagnostic(radial_reference)

    for mode in ("fixed_envelope", "equal_volume"):
        label = mode.upper().replace("_", " ")
        _print_diagnostic(f"{label} DEEP CONE — PRODUCTION", production_deep[mode])
        _print_diagnostic(
            f"{label} DEEP CONE — REFERENCE MESH", reference_deep[mode]
        )
        _print_comparison(
            f"{label} DEEP CONE — n_azimuth 96 VERSUS 256",
            production_deep[mode],
            reference_deep[mode],
        )
        _print_diagnostic(
            f"{label} DEEP CONE — PRACTICAL RADIAL-SAMPLING REFERENCE",
            radial_deep[mode],
        )
        _print_comparison(
            f"{label} DEEP CONE — radial panels 24 VERSUS 64",
            production_deep[mode],
            radial_deep[mode],
        )

    summary_rows = [
        SummaryRow(
            "fixed cone mean crossing",
            f"[{fixed_mean_crossing.lower_h:.3f},{fixed_mean_crossing.upper_h:.3f}]",
            "0 bracketed",
            f"linear guide h/R={fixed_mean_crossing.interpolated_h:.5f}",
            "ROBUST BRACKET; GUIDE ONLY",
        ),
        SummaryRow(
            "fixed cone median crossing",
            f"[{fixed_median_crossing.lower_h:.3f},{fixed_median_crossing.upper_h:.3f}]",
            "0 bracketed",
            f"linear guide h/R={fixed_median_crossing.interpolated_h:.5f}",
            "NUMERICALLY MARGINAL",
        ),
        _turning_summary("fixed cone rms minimum", fixed_cone_turning["rms"]),
        _turning_summary(
            "fixed cone mean_abs minimum", fixed_cone_turning["mean_abs"]
        ),
        _turning_summary("fixed cone std minimum", fixed_cone_turning["std"]),
        _turning_summary(
            "fixed cone p95-p05 minimum", fixed_cone_turning["p95_minus_p05"]
        ),
        _turning_summary("fixed cap mean minimum", fixed_cap_turning["mean"]),
        _turning_summary(
            "fixed cap mean_abs minimum", fixed_cap_turning["mean_abs"]
        ),
        _turning_summary("fixed cap rms minimum", fixed_cap_turning["rms"]),
        _turning_summary("fixed cap std minimum", fixed_cap_turning["std"]),
        _turning_summary("equal cone rms minimum", equal_cone_turning["rms"]),
        _turning_summary(
            "equal cone mean_abs minimum", equal_cone_turning["mean_abs"]
        ),
        _turning_summary("equal cone std minimum", equal_cone_turning["std"]),
        SummaryRow(
            "equal cone p95-p05 broad trough",
            "review h/R~0.87-0.88",
            "not a point optimum",
            "—",
            "BROAD/SHALLOW",
        ),
        _turning_summary("equal cap rms minimum", equal_cap_turning["rms"]),
        _turning_summary(
            "equal cap mean_abs minimum", equal_cap_turning["mean_abs"]
        ),
        _turning_summary("equal cap std minimum", equal_cap_turning["std"]),
        SummaryRow(
            "equal cap/cone mean crossover",
            "secure [0.900,1.000]",
            "0 bracketed",
            "linear guide h/R~0.97",
            "ROBUST REVERSAL; GUIDE ONLY",
        ),
        SummaryRow(
            "fixed cap/cone mean_abs reversal",
            "coarse [0.2,0.3]",
            "not resolved",
            "—",
            "NUMERICALLY MARGINAL",
        ),
        SummaryRow(
            "fixed cap p95-p05 coarse minimum",
            "domain h/R=1.000",
            "not recomputed",
            "—",
            "BOUNDARY-LIMITED",
        ),
        SummaryRow(
            "equal cap p95-p05 minimum",
            "domain h/R=1.000",
            f"{calculations[('equal_volume', 'spherical_cap', 1.0)].record.p95_minus_p05:.8f}",
            "—",
            "BOUNDARY-LIMITED",
        ),
    ]
    _print_summary(summary_rows)

    total_runtime = perf_counter() - started
    diagnostic_cone_count = 4
    print("\nRUNTIME AND CALCULATION COUNTS")
    print(f"  total targeted-refinement runtime: {total_runtime:.3f} s")
    print(
        f"  cone calculations: {production_cone_count + diagnostic_cone_count} "
        f"({production_cone_count} unique production + 2 reference-mesh + "
        "2 radial-sampling diagnostics)"
    )
    print(f"  cap calculations:  {production_cap_count} unique production")
    print("  deep-cone bulk statistics: stable within the existing calibrated tolerances")
    print(
        "  S6-E-C-R interpretation: the ideal sharp-apex maximum is "
        "boundary/corner sensitive; bulk moments, percentile widths, and "
        "finite-threshold tails remain stable representative observables."
    )
    print("  scientific interpretation frozen after independent S6-E-C-R review.")


if __name__ == "__main__":
    main()
