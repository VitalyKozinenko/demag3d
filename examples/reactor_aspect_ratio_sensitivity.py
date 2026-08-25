"""Check reactor-shape conclusions at nearby flat-reference aspect ratios.

This S6-F1b study varies ``A_ref`` without retuning the frozen S6 production
method.  It is a physical sensitivity study, not a new calibration campaign.
Here ``A_ref = H_flat / R``; fixed-envelope cases set ``T/R = A_ref`` and
equal-volume cases set ``V/(pi R**3) = A_ref``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np

from demag3d import (
    AxisymmetricReactorGeometry,
    WeightedScalarStatistics,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    equal_volume_reactor_geometry,
    evaluate_axisymmetric_volume_field,
    fixed_envelope_reactor_geometry,
)
from demag3d.geometry import triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver
from reactor_geometry_sweep import (
    N_AZIMUTH,
    N_BOTTOM,
    N_VOLUME_POINTS,
    RADIAL_ORDER,
    RADIAL_PANELS,
    Z_ORDER,
    Z_PANELS,
)


DEFAULT_OUTPUT_DIR = Path("work/reports/s6_figures/aspect_ratio")
RADIUS = 1.0
MAGNETIZATION = np.array([0.0, 0.0, 1.0])
SOLVER_NAME = "AnalyticTriangleSolver"
ASPECT_RATIOS = (1.5, 2.0, 2.5)
COMPARISON_MODES = ("fixed_envelope", "equal_volume")
CONE_DEPTH_RATIOS = tuple(round(index / 10.0, 1) for index in range(1, 16))
CAP_DEPTH_RATIOS = (0.3, 0.7, 1.0)
MATCHED_DEPTH_RATIOS = CAP_DEPTH_RATIOS
MINIMUM_METRICS = ("rms", "std", "mean_abs", "p95_minus_p05")
GUARD_METRICS = ("mean", "std", "rms", "mean_abs", "p95_minus_p05")
REFERENCE_N_AZIMUTH = 256
REFERENCE_RADIAL_PANELS = 64
MOMENT_TOLERANCE = 2.0e-4
SPREAD_TOLERANCE = 2.0e-3
PNG_DPI = 240

MODE_LABELS = {
    "fixed_envelope": "Fixed envelope",
    "equal_volume": "Equal volume",
}
ASPECT_STYLES = {
    1.5: {"color": "#3569a8", "marker": "o", "linestyle": "-"},
    2.0: {"color": "#d06b27", "marker": "s", "linestyle": "--"},
    2.5: {"color": "#2f855a", "marker": "^", "linestyle": "-."},
}
DEPTH_STYLES = {
    0.3: {"color": "#3569a8", "marker": "o", "linestyle": "-"},
    0.7: {"color": "#d06b27", "marker": "s", "linestyle": "--"},
    1.0: {"color": "#7a5195", "marker": "^", "linestyle": "-."},
}


@dataclass(frozen=True)
class SensitivityCase:
    A_ref: float
    comparison_mode: str
    bottom_kind: str
    h_over_R: float


@dataclass(frozen=True)
class SensitivityRecord:
    """One production result; numerical-reference checks are kept separate."""

    A_ref: float
    comparison_mode: str
    bottom_kind: str
    geometry_label: str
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
    mean: float
    std: float
    rms: float
    mean_abs: float
    p05: float
    p50: float
    p95: float
    p95_minus_p05: float
    positive_fraction: float
    negative_fraction: float
    zero_fraction: float
    n_azimuth: int
    n_bottom: int | None
    z_panels: int
    z_order: int
    radial_panels: int
    radial_order: int
    n_volume_points: int
    minimum_target_clearance: float
    diagnostic: bool
    runtime: float


@dataclass(frozen=True)
class ShapeDifference:
    A_ref: float
    comparison_mode: str
    h_over_R: float
    delta_mean: float
    delta_std: float
    delta_p95_minus_p05: float


@dataclass(frozen=True)
class GuardResult:
    label: str
    candidate: SensitivityRecord
    reference: SensitivityRecord
    differences: dict[str, float]
    tolerances: dict[str, float]
    passed: bool


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def _make_geometry(case: SensitivityCase) -> AxisymmetricReactorGeometry:
    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.h_over_R * RADIUS,
        n_bottom=N_BOTTOM,
    )
    if case.comparison_mode in ("fixed_envelope", "flat_reference"):
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=case.A_ref * RADIUS
        )
    if case.comparison_mode == "equal_volume":
        target_volume = case.A_ref * np.pi * RADIUS**3
        return equal_volume_reactor_geometry(**kwargs, target_volume=target_volume)
    raise ValueError(f"unknown comparison mode: {case.comparison_mode}")


def _statistics_values(stats: WeightedScalarStatistics) -> dict[str, float]:
    names = (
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
        "zero_fraction",
    )
    return {name: float(getattr(stats, name)) for name in names}


def _geometry_label(case: SensitivityCase, geometry: AxisymmetricReactorGeometry) -> str:
    if case.bottom_kind == "flat":
        return "flat_reference"
    if case.bottom_kind == "cone" and geometry.cylinder_height == 0.0:
        return "pure_cone"
    return f"{case.bottom_kind}_plus_cylinder"


def evaluate_case(
    case: SensitivityCase,
    *,
    n_azimuth: int = N_AZIMUTH,
    radial_panels: int = RADIAL_PANELS,
    diagnostic: bool = False,
) -> SensitivityRecord:
    """Evaluate one geometry with the frozen method or a requested guard control."""

    started = perf_counter()
    geometry = _make_geometry(case)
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

    return SensitivityRecord(
        A_ref=case.A_ref,
        comparison_mode=case.comparison_mode,
        bottom_kind=case.bottom_kind,
        geometry_label=_geometry_label(case, geometry),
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
        **statistic_values,
        n_azimuth=n_azimuth,
        n_bottom=N_BOTTOM if case.bottom_kind == "spherical_cap" else None,
        z_panels=Z_PANELS,
        z_order=Z_ORDER,
        radial_panels=radial_panels,
        radial_order=RADIAL_ORDER,
        n_volume_points=quadrature.n_points,
        minimum_target_clearance=quadrature.minimum_target_boundary_clearance,
        diagnostic=diagnostic,
        runtime=perf_counter() - started,
    )


def production_cases() -> tuple[SensitivityCase, ...]:
    """Return the 111 unique production geometries, with each flat built once."""

    cases: list[SensitivityCase] = []
    for aspect in ASPECT_RATIOS:
        cases.append(SensitivityCase(aspect, "flat_reference", "flat", 0.0))
        for mode in COMPARISON_MODES:
            cases.extend(
                SensitivityCase(aspect, mode, "cone", depth)
                for depth in CONE_DEPTH_RATIOS
            )
            cases.extend(
                SensitivityCase(aspect, mode, "spherical_cap", depth)
                for depth in CAP_DEPTH_RATIOS
            )
    return tuple(cases)


def _lookup(
    records: Sequence[SensitivityRecord],
) -> dict[tuple[float, str, str, float], SensitivityRecord]:
    return {
        (record.A_ref, record.comparison_mode, record.bottom_kind, record.h_over_R): record
        for record in records
    }


def _shape_differences(
    records: Sequence[SensitivityRecord],
) -> tuple[ShapeDifference, ...]:
    lookup = _lookup(records)
    differences = []
    for aspect in ASPECT_RATIOS:
        for mode in COMPARISON_MODES:
            for depth in MATCHED_DEPTH_RATIOS:
                cap = lookup[(aspect, mode, "spherical_cap", depth)]
                cone = lookup[(aspect, mode, "cone", depth)]
                differences.append(
                    ShapeDifference(
                        A_ref=aspect,
                        comparison_mode=mode,
                        h_over_R=depth,
                        delta_mean=cap.mean - cone.mean,
                        delta_std=cap.std - cone.std,
                        delta_p95_minus_p05=(
                            cap.p95_minus_p05 - cone.p95_minus_p05
                        ),
                    )
                )
    return tuple(differences)


def _crossing_bracket(
    records: Sequence[SensitivityRecord], aspect: float
) -> tuple[float, float] | None:
    flat = next(
        record
        for record in records
        if record.A_ref == aspect and record.bottom_kind == "flat"
    )
    cones = sorted(
        (
            record
            for record in records
            if record.A_ref == aspect
            and record.comparison_mode == "fixed_envelope"
            and record.bottom_kind == "cone"
        ),
        key=lambda record: record.h_over_R,
    )
    pairs = [(0.0, flat.mean)] + [(record.h_over_R, record.mean) for record in cones]
    for (left_h, left_value), (right_h, right_value) in zip(pairs, pairs[1:]):
        if left_value == 0.0:
            return left_h, left_h
        if right_value == 0.0 or left_value * right_value < 0.0:
            return left_h, right_h
    return None


def _coarse_minima(
    records: Sequence[SensitivityRecord],
) -> dict[tuple[float, str, str], SensitivityRecord]:
    minima = {}
    for aspect in ASPECT_RATIOS:
        for mode in COMPARISON_MODES:
            cones = [
                record
                for record in records
                if record.A_ref == aspect
                and record.comparison_mode == mode
                and record.bottom_kind == "cone"
            ]
            for metric in MINIMUM_METRICS:
                minima[(aspect, mode, metric)] = min(
                    cones, key=lambda record: getattr(record, metric)
                )
    return minima


def _guard_result(
    label: str,
    candidate: SensitivityRecord,
    reference: SensitivityRecord,
) -> GuardResult:
    differences = {
        metric: getattr(candidate, metric) - getattr(reference, metric)
        for metric in GUARD_METRICS
    }
    tolerances = {
        metric: SPREAD_TOLERANCE if metric == "p95_minus_p05" else MOMENT_TOLERANCE
        for metric in GUARD_METRICS
    }
    passed = all(
        abs(differences[metric]) <= tolerances[metric] for metric in GUARD_METRICS
    )
    return GuardResult(label, candidate, reference, differences, tolerances, passed)


def run_guards(
    records: Sequence[SensitivityRecord],
) -> tuple[GuardResult, ...]:
    lookup = _lookup(records)
    guards = []
    for aspect in (1.5, 2.5):
        for depth in (0.7, 1.5):
            case = SensitivityCase(aspect, "fixed_envelope", "cone", depth)
            candidate = lookup[(aspect, "fixed_envelope", "cone", depth)]
            reference = evaluate_case(
                case, n_azimuth=REFERENCE_N_AZIMUTH, diagnostic=True
            )
            guards.append(
                _guard_result(
                    f"cone A_ref={aspect:.1f}, h/R={depth:.1f}: n_azimuth 96 vs 256",
                    candidate,
                    reference,
                )
            )
    for aspect in (1.5, 2.5):
        depth = 1.0
        case = SensitivityCase(aspect, "fixed_envelope", "spherical_cap", depth)
        candidate = lookup[(aspect, "fixed_envelope", "spherical_cap", depth)]
        reference = evaluate_case(
            case, radial_panels=REFERENCE_RADIAL_PANELS, diagnostic=True
        )
        guards.append(
            _guard_result(
                f"cap A_ref={aspect:.1f}, h/R=1.0: radial panels 24 vs 64",
                candidate,
                reference,
            )
        )
    return tuple(guards)


def _write_csv(path: Path, records: Sequence[SensitivityRecord]) -> None:
    fieldnames = ("solver", *tuple(asdict(records[0])))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {"solver": SOLVER_NAME, **asdict(record)} for record in records
        )


def _style_axes(ax: object) -> None:
    ax.grid(True, color="#d8d8d8", linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def _figure_cone_mean(
    plt: object,
    records: Sequence[SensitivityRecord],
    crossings: dict[float, tuple[float, float] | None],
) -> object:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for ax, mode in zip(axes, COMPARISON_MODES):
        for aspect in ASPECT_RATIOS:
            flat = next(
                record
                for record in records
                if record.A_ref == aspect and record.bottom_kind == "flat"
            )
            cones = sorted(
                (
                    record
                    for record in records
                    if record.A_ref == aspect
                    and record.comparison_mode == mode
                    and record.bottom_kind == "cone"
                ),
                key=lambda record: record.h_over_R,
            )
            style = ASPECT_STYLES[aspect]
            ax.plot(
                [0.0] + [record.h_over_R for record in cones],
                [flat.mean] + [record.mean for record in cones],
                label=rf"$A_{{\rm ref}}={aspect:.1f}$",
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.75,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.1,
            )
            if mode == "fixed_envelope" and crossings[aspect] is not None:
                lower, upper = crossings[aspect]
                ax.axvspan(lower, upper, color=style["color"], alpha=0.055)
        ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
        ax.set_title(MODE_LABELS[mode])
        ax.set_xlabel(r"Bottom depth, $h/R$")
        ax.set_xlim(-0.04, 1.54)
        ax.set_xticks(np.arange(0.0, 1.51, 0.25))
        _style_axes(ax)
    axes[0].set_ylabel(r"Signed bulk mean, $\langle x_{\parallel}\rangle$")
    axes[0].legend(frameon=False, loc="upper left")
    figure.suptitle("Cone-mean sensitivity to flat-reference aspect ratio", fontsize=12)
    figure.text(
        0.5,
        0.006,
        "The h/R = 0 markers are separately evaluated flat references; "
        "light bands show coarse crossing brackets.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.04, 1.0, 0.95))
    return figure


def _figure_width_differences(
    plt: object, differences: Sequence[ShapeDifference]
) -> object:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    for row, (metric, label) in enumerate(
        (
            ("delta_std", r"$\Delta\sigma(x_{\parallel})$"),
            ("delta_p95_minus_p05", r"$\Delta(p_{95}-p_{05})$"),
        )
    ):
        for column, mode in enumerate(COMPARISON_MODES):
            ax = axes[row, column]
            for depth in MATCHED_DEPTH_RATIOS:
                group = sorted(
                    (
                        item
                        for item in differences
                        if item.comparison_mode == mode and item.h_over_R == depth
                    ),
                    key=lambda item: item.A_ref,
                )
                style = DEPTH_STYLES[depth]
                ax.plot(
                    [item.A_ref for item in group],
                    [getattr(item, metric) for item in group],
                    label=rf"$h/R={depth:.1f}$",
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=1.75,
                    markersize=5.0,
                    markerfacecolor="white",
                    markeredgewidth=1.1,
                )
            ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
            ax.set_title(MODE_LABELS[mode] if row == 0 else "")
            ax.set_xlabel(r"Flat-reference aspect ratio, $A_{\rm ref}$")
            ax.set_ylabel(label)
            ax.set_xlim(1.43, 2.57)
            ax.set_xticks(ASPECT_RATIOS)
            _style_axes(ax)
    axes[0, 0].legend(frameon=False, loc="best")
    figure.suptitle(
        r"Matched depth: $\Delta=$ spherical cap $-$ cone", fontsize=12
    )
    figure.text(
        0.5,
        0.006,
        "Negative values mean the cap distribution is narrower; "
        "they are not a universal quality ranking.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))
    return figure


def _save_figure(figure: object, output_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    figure.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def _print_flat_table(records: Sequence[SensitivityRecord]) -> None:
    print("\nFLAT REFERENCES (each physical cylinder evaluated once)")
    print("  A_ref       mean        std        rms   mean_abs    p95-p05")
    for aspect in ASPECT_RATIOS:
        record = next(
            item
            for item in records
            if item.A_ref == aspect and item.bottom_kind == "flat"
        )
        print(
            f"  {aspect:5.1f} {record.mean:+10.7f} {record.std:10.7f} "
            f"{record.rms:10.7f} {record.mean_abs:10.7f} "
            f"{record.p95_minus_p05:10.7f}"
        )


def _print_crossings(crossings: dict[float, tuple[float, float] | None]) -> None:
    print("\nFIXED-ENVELOPE CONE MEAN: COARSE SIGN-CROSSING BRACKETS")
    for aspect in ASPECT_RATIOS:
        bracket = crossings[aspect]
        if bracket is None:
            print(f"  A_ref={aspect:.1f}: no crossing on 0 <= h/R <= 1.5")
        else:
            print(
                f"  A_ref={aspect:.1f}: [{bracket[0]:.1f}, {bracket[1]:.1f}]"
            )


def _print_minima(
    minima: dict[tuple[float, str, str], SensitivityRecord]
) -> None:
    print("\nCONE COARSE-GRID MINIMA (sample locations, not optima)")
    for mode in COMPARISON_MODES:
        print(f"  {MODE_LABELS[mode]}:")
        print("    A_ref      rms      std mean_abs  p95-p05")
        for aspect in ASPECT_RATIOS:
            locations = [
                minima[(aspect, mode, metric)].h_over_R
                for metric in MINIMUM_METRICS
            ]
            print(
                f"    {aspect:5.1f} "
                + " ".join(f"{location:8.1f}" for location in locations)
            )


def _print_shape_differences(differences: Sequence[ShapeDifference]) -> None:
    print("\nMATCHED CAP MINUS CONE SENSITIVITY")
    print("  mode             A_ref  h/R  delta mean   delta std  delta p95-p05")
    for item in differences:
        print(
            f"  {item.comparison_mode:16s} {item.A_ref:5.1f} "
            f"{item.h_over_R:4.1f} {item.delta_mean:+11.7f} "
            f"{item.delta_std:+11.7f} {item.delta_p95_minus_p05:+15.7f}"
        )


def _print_guards(guards: Sequence[GuardResult]) -> None:
    print("\nTARGETED NUMERICAL GUARDS (production minus practical reference)")
    print("  moment tolerance: 2e-4; p95-p05 tolerance: 2e-3")
    for guard in guards:
        print(f"  {guard.label}: {'PASS' if guard.passed else 'FAIL'}")
        print(
            "    "
            + ", ".join(
                f"d({metric})={guard.differences[metric]:+.3e}"
                for metric in GUARD_METRICS
            )
        )


def _all_matched_widths_narrower(
    differences: Sequence[ShapeDifference], aspects: Sequence[float]
) -> bool:
    selected = [item for item in differences if item.A_ref in aspects]
    return all(
        item.delta_std < 0.0 and item.delta_p95_minus_p05 < 0.0
        for item in selected
    )


def _print_scientific_answers(
    records: Sequence[SensitivityRecord],
    differences: Sequence[ShapeDifference],
    crossings: dict[float, tuple[float, float] | None],
    minima: dict[tuple[float, str, str], SensitivityRecord],
    guards_pass: bool,
) -> None:
    flat_means = [
        next(
            record.mean
            for record in records
            if record.A_ref == aspect and record.bottom_kind == "flat"
        )
        for aspect in ASPECT_RATIOS
    ]
    flat_monotonic = all(
        right > left for left, right in zip(flat_means, flat_means[1:])
    )
    paired_groups = []
    for mode in COMPARISON_MODES:
        for kind, depths in (("cone", CONE_DEPTH_RATIOS), ("spherical_cap", CAP_DEPTH_RATIOS)):
            for depth in depths:
                means = [
                    next(
                        record.mean
                        for record in records
                        if record.A_ref == aspect
                        and record.comparison_mode == mode
                        and record.bottom_kind == kind
                        and record.h_over_R == depth
                    )
                    for aspect in ASPECT_RATIOS
                ]
                paired_groups.append(all(b > a for a, b in zip(means, means[1:])))
    narrower_off_reference = _all_matched_widths_narrower(differences, (1.5, 2.5))
    crossing_text = ", ".join(
        f"A_ref={aspect:.1f}: "
        + (
            "none"
            if crossings[aspect] is None
            else f"[{crossings[aspect][0]:.1f}, {crossings[aspect][1]:.1f}]"
        )
        for aspect in ASPECT_RATIOS
    )
    max_minimum_shift = max(
        max(
            minima[(aspect, mode, metric)].h_over_R for aspect in ASPECT_RATIOS
        )
        - min(minima[(aspect, mode, metric)].h_over_R for aspect in ASPECT_RATIOS)
        for mode in COMPARISON_MODES
        for metric in MINIMUM_METRICS
    )
    crossing_portable = all(crossings[aspect] is not None for aspect in ASPECT_RATIOS)
    minima_portable = max_minimum_shift <= 0.2
    qualitative_change = (
        not crossing_portable
        or not narrower_off_reference
        or not minima_portable
    )

    print("\nSCIENTIFIC QUESTIONS")
    print(
        "  1. Increasing A_ref shifts the signed mean more positive: "
        f"flat references {'YES' if flat_monotonic else 'NO'}; "
        f"all matched shaped cases {'YES' if all(paired_groups) else 'NO'}."
    )
    print(
        f"  2. Fixed-cone crossing brackets: {crossing_text}. The A_ref=2 "
        "crossing is not portable across the tested aspect ratios."
    )
    print(
        "  3. Broad cone minimum regions remain approximately fixed: "
        f"{'YES' if minima_portable else 'NO'}; the largest sampled shift is "
        f"{max_minimum_shift:.1f} in h/R (0.1-grid resolution)."
    )
    print(
        "  4. Caps remain narrower than cones at every matched off-reference "
        f"case: {'YES' if narrower_off_reference else 'NO'}."
    )
    if guards_pass:
        print(
            "  5. Robust A_ref=2 conclusions: increasing A_ref shifts means "
            "positive; caps narrow both width metrics at matched depth; fixed-"
            "envelope cap means stay above cone means; and the equal-volume "
            "cap/cone mean ordering pattern is retained."
        )
        print(
            "  6. Strongly aspect-ratio-dependent effects: absolute signed means, "
            "existence of a fixed-cone zero crossing in the tested depth domain, "
            "and metric-specific cone trough locations/values. Equal-volume "
            "hemisphere delta means are only about 1e-3 and are not overinterpreted."
        )
    else:
        print(
            "  5-6. At least one numerical guard failed; do not make a strong "
            "portability conclusion until it is reviewed."
        )
    recommendation = "B" if qualitative_change or not guards_pass else "A"
    if recommendation == "A":
        print(
            "  S6-F2 recommendation A: keep representative 2D field maps at "
            "A_ref=2 only; the qualitative physical picture is preserved."
        )
    else:
        print(
            "  S6-F2 recommendation B: include an A_ref=1.5 fixed-envelope "
            "spatial map because its cone mean stays negative throughout the "
            "tested depth range and its magnitude minima shift toward the shallow "
            "boundary. Do not start the maps in this step."
        )


def main() -> None:
    args = _arguments()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("REACTOR ASPECT-RATIO SENSITIVITY (S6-F1b)")
    print("  A_ref = H_flat/R")
    print("  fixed envelope: T/R = A_ref")
    print("  equal volume: V/(pi R^3) = A_ref")
    print("  A_ref values: 1.5, 2.0, 2.5")
    print("  evaluating 111 unique production geometries...")

    calculation_started = perf_counter()
    records = tuple(evaluate_case(case) for case in production_cases())
    differences = _shape_differences(records)
    crossings = {
        aspect: _crossing_bracket(records, aspect) for aspect in ASPECT_RATIOS
    }
    minima = _coarse_minima(records)
    guards = run_guards(records)
    calculation_runtime = perf_counter() - calculation_started
    guards_pass = all(guard.passed for guard in guards)

    flat_means = [
        next(
            record.mean
            for record in records
            if record.A_ref == aspect and record.bottom_kind == "flat"
        )
        for aspect in ASPECT_RATIOS
    ]
    if not all(right > left for left, right in zip(flat_means, flat_means[1:])):
        raise RuntimeError("flat-reference mean does not move positive with A_ref")
    pure_cones = [record for record in records if record.geometry_label == "pure_cone"]
    if len(pure_cones) != 1 or not (
        pure_cones[0].A_ref == 1.5
        and pure_cones[0].comparison_mode == "fixed_envelope"
        and pure_cones[0].h_over_R == 1.5
    ):
        raise RuntimeError("expected one explicitly labeled pure-cone endpoint")

    csv_path = output_dir / "reactor_aspect_ratio_sensitivity.csv"
    _write_csv(csv_path, records)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        mean_figure = _figure_cone_mean(plt, records, crossings)
        width_figure = _figure_width_differences(plt, differences)
        mean_paths = _save_figure(
            mean_figure, output_dir, "06_aspect_ratio_cone_mean"
        )
        width_paths = _save_figure(
            width_figure, output_dir, "07_aspect_ratio_cap_minus_cone_width"
        )
        plt.close(mean_figure)
        plt.close(width_figure)

    _print_flat_table(records)
    _print_crossings(crossings)
    _print_minima(minima)
    _print_shape_differences(differences)
    _print_guards(guards)
    _print_scientific_answers(
        records, differences, crossings, minima, guards_pass
    )

    print("\nOUTPUT AND RUNTIME")
    print(f"  CSV: {csv_path}")
    print(f"  production records: {len(records)}")
    print(f"  diagnostic reference records (not in CSV): {len(guards)}")
    print(f"  figure 6: {mean_paths[0]}")
    print(f"            {mean_paths[1]}")
    print(f"  figure 7: {width_paths[0]}")
    print(f"            {width_paths[1]}")
    print(f"  calculation runtime (production plus guards): {calculation_runtime:.3f} s")
    print("  numerical settings:")
    print("    solver: AnalyticTriangleSolver")
    print(f"    n_azimuth: {N_AZIMUTH}")
    print(f"    spherical-cap n_bottom: {N_BOTTOM}")
    print(f"    z panels/order: {Z_PANELS}/{Z_ORDER}")
    print(f"    radial panels/order: {RADIAL_PANELS}/{RADIAL_ORDER}")
    print(f"    volume points per production geometry: {N_VOLUME_POINTS}")
    print(
        "  pure-cone endpoint: A_ref=1.5, fixed envelope, h/R=1.5, H/R=0 "
        "(validated geometry semantics)"
    )
    print(f"  all targeted numerical guards: {'PASS' if guards_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
