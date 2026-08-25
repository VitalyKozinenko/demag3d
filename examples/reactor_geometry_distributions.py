"""Plot volume-weighted distributions and centerline profiles for S6-F3.

Regular-grid map pixels are deliberately not used here.  Every distribution
comes from the validated axisymmetric volume quadrature and its physical
volume weights.  Centerline profiles are separate point evaluations used only
for spatial interpretation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from demag3d import (
    AxisymmetricReactorGeometry,
    AxisymmetricVolumeFieldSample,
    WeightedScalarStatistics,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    equal_volume_reactor_geometry,
    evaluate_axisymmetric_volume_field,
    fixed_envelope_reactor_geometry,
    weighted_cdf,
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


DEFAULT_OUTPUT_DIR = Path("work/reports/s6_figures/distributions")
RADIUS = 1.0
MAGNETIZATION = np.array([0.0, 0.0, 1.0])
SOLVER_NAME = "AnalyticTriangleSolver"
TALL_Z_PANELS = 128
PNG_DPI = 280
CACHE_SCHEMA_VERSION = 1
PROFILE_END_CLEARANCE_OVER_R = 0.02
PROFILE_POINTS = 500
PROFILE_BULK_X_LIMIT = 0.30
TAIL_THRESHOLDS = (0.1, 0.2, 0.3, 0.5)
NEGATIVE_TAIL_THRESHOLDS = (0.1, 0.2, 0.3)

COLORS = {
    "flat": "#3d3d3d",
    "cone_033": "#7b3294",
    "cone_070": "#008837",
    "cap_070": "#2166ac",
    "cone_150": "#d73027",
}
LINESTYLES = {
    "flat": "-",
    "cone_033": "-",
    "cone_070": "-",
    "cap_070": "--",
    "cone_150": "-.",
}


@dataclass(frozen=True)
class DistributionCase:
    """One unique physical geometry with one validated volume rule."""

    key: str
    A_ref: float
    comparison_mode: str
    bottom_kind: str
    h_over_R: float
    label: str
    style_key: str


@dataclass(frozen=True)
class DistributionCalculation:
    """Reusable mesh/solver plus the sole volume sample for one geometry."""

    case: DistributionCase
    geometry: AxisymmetricReactorGeometry
    solver: AnalyticTriangleSolver
    sample: AxisymmetricVolumeFieldSample
    statistics: WeightedScalarStatistics
    npz_path: Path
    z_panels: int
    runtime: float


@dataclass(frozen=True)
class CenterlineProfile:
    z_over_R: np.ndarray
    x_parallel: np.ndarray
    runtime: float


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--figure-10-from-cache",
        action="store_true",
        help="regenerate only Figure 10 from existing volume-sample NPZ caches",
    )
    return parser.parse_args()


def selected_cases() -> tuple[DistributionCase, ...]:
    """Return the 11 unique volume samples used by the accepted figures."""

    cases = (
        DistributionCase("fixed_flat_A2p0", 2.0, "fixed_envelope", "flat", 0.0, "Flat", "flat"),
        DistributionCase("fixed_cone_h0p33_A2p0", 2.0, "fixed_envelope", "cone", 0.33, "Cone 0.33", "cone_033"),
        DistributionCase("fixed_cone_h0p70_A2p0", 2.0, "fixed_envelope", "cone", 0.70, "Cone 0.70", "cone_070"),
        DistributionCase("fixed_cap_h0p70_A2p0", 2.0, "fixed_envelope", "spherical_cap", 0.70, "Cap 0.70", "cap_070"),
        DistributionCase("fixed_cone_h1p50_A2p0", 2.0, "fixed_envelope", "cone", 1.50, "Deep cone 1.50", "cone_150"),
        DistributionCase("fixed_flat_A4p0", 4.0, "fixed_envelope", "flat", 0.0, "Flat", "flat"),
        DistributionCase("fixed_cone_h0p70_A4p0", 4.0, "fixed_envelope", "cone", 0.70, "Cone 0.70", "cone_070"),
        DistributionCase("fixed_cap_h0p70_A4p0", 4.0, "fixed_envelope", "spherical_cap", 0.70, "Cap 0.70", "cap_070"),
        DistributionCase("fixed_cone_h1p50_A4p0", 4.0, "fixed_envelope", "cone", 1.50, "Deep cone 1.50", "cone_150"),
        DistributionCase("equal_cone_h0p70_A2p0", 2.0, "equal_volume", "cone", 0.70, "Cone 0.70", "cone_070"),
        DistributionCase("equal_cap_h0p70_A2p0", 2.0, "equal_volume", "spherical_cap", 0.70, "Cap 0.70", "cap_070"),
    )
    if len({case.key for case in cases}) != len(cases):
        raise RuntimeError("distribution case keys must be unique")
    return cases


def _make_geometry(case: DistributionCase) -> AxisymmetricReactorGeometry:
    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.h_over_R * RADIUS,
        n_bottom=N_BOTTOM,
    )
    if case.comparison_mode == "fixed_envelope":
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=case.A_ref * RADIUS
        )
    if case.comparison_mode == "equal_volume":
        return equal_volume_reactor_geometry(
            **kwargs, target_volume=case.A_ref * np.pi * RADIUS**3
        )
    raise ValueError(f"unknown comparison mode: {case.comparison_mode}")


def _z_panels(case: DistributionCase) -> int:
    return TALL_Z_PANELS if case.A_ref == 4.0 else Z_PANELS


def _statistics_dict(stats: WeightedScalarStatistics) -> dict[str, float]:
    names = (
        "total_weight",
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


def _cache_path(output_dir: Path, case: DistributionCase) -> Path:
    return output_dir / "samples" / f"volume_sample_{case.key}.npz"


def _save_sample_cache(calculation: DistributionCalculation) -> float:
    started = perf_counter()
    case = calculation.case
    geometry = calculation.geometry
    quadrature = calculation.sample.quadrature
    statistics = calculation.statistics
    calculation.npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_schema_version": np.array(CACHE_SCHEMA_VERSION),
        "solver": np.array(SOLVER_NAME),
        "points": quadrature.points,
        "weights": quadrature.weights,
        "x_parallel": calculation.sample.x_parallel,
        "target_profile": geometry.target_profile,
        "A_ref": np.array(case.A_ref),
        "comparison_mode": np.array(case.comparison_mode),
        "bottom_kind": np.array(case.bottom_kind),
        "h_over_R": np.array(case.h_over_R),
        "R": np.array(geometry.radius),
        "H_over_R": np.array(geometry.cylinder_height_over_radius),
        "T_over_R": np.array(geometry.total_height_over_radius),
        "V_over_pi_R3": np.array(geometry.smooth_volume / (np.pi * geometry.radius**3)),
        "n_azimuth": np.array(N_AZIMUTH),
        "n_bottom": np.array(N_BOTTOM if case.bottom_kind == "spherical_cap" else -1),
        "volume_z_panels": np.array(calculation.z_panels),
        "volume_z_order": np.array(Z_ORDER),
        "volume_radial_panels": np.array(RADIAL_PANELS),
        "volume_radial_order": np.array(RADIAL_ORDER),
        "volume_n_points": np.array(quadrature.n_points),
        "quadrature_volume": np.array(quadrature.volume),
        "target_profile_volume": np.array(geometry.target_profile_volume),
        "relative_quadrature_volume_error": np.array(quadrature.relative_volume_error),
        "minimum_target_boundary_clearance": np.array(quadrature.minimum_target_boundary_clearance),
        "calculation_runtime_seconds": np.array(calculation.runtime),
    }
    payload.update(
        {f"weighted_{name}": np.array(value) for name, value in _statistics_dict(statistics).items()}
    )
    np.savez_compressed(calculation.npz_path, **payload)
    return perf_counter() - started


def _evaluate_case(case: DistributionCase, output_dir: Path) -> DistributionCalculation:
    started = perf_counter()
    geometry = _make_geometry(case)
    mesh = triangulated_surface_of_revolution(
        geometry.target_profile, n_azimuth=N_AZIMUTH
    )
    solver = AnalyticTriangleSolver(mesh)
    z_panels = _z_panels(case)
    quadrature = axisymmetric_volume_quadrature(
        geometry.target_profile,
        z_panels=z_panels,
        z_order=Z_ORDER,
        radial_panels=RADIAL_PANELS,
        radial_order=RADIAL_ORDER,
    )
    sample = evaluate_axisymmetric_volume_field(solver, quadrature, MAGNETIZATION)
    statistics = axisymmetric_volume_statistics(sample, "x_parallel")
    if not np.all(np.isfinite(sample.x_parallel)):
        raise RuntimeError(f"non-finite x_parallel for {case.key}")
    if quadrature.minimum_target_boundary_clearance <= 0.0:
        raise RuntimeError(f"non-positive target clearance for {case.key}")
    return DistributionCalculation(
        case=case,
        geometry=geometry,
        solver=solver,
        sample=sample,
        statistics=statistics,
        npz_path=_cache_path(output_dir, case),
        z_panels=z_panels,
        runtime=perf_counter() - started,
    )


def _style_axes(ax: object) -> None:
    ax.grid(True, color="0.88", linewidth=0.6)
    ax.tick_params(direction="out")


def _plot_cdf(ax: object, calculation: DistributionCalculation, *, markers: bool = False) -> None:
    cdf = weighted_cdf(
        calculation.sample.x_parallel, calculation.sample.quadrature.weights
    )
    style = calculation.case.style_key
    ax.step(
        cdf.sorted_values,
        cdf.cumulative_volume_fraction,
        where="post",
        color=COLORS[style],
        linestyle=LINESTYLES[style],
        linewidth=1.45,
        label=calculation.case.label,
    )
    if markers:
        probabilities = np.array([0.05, 0.50, 0.95])
        quantiles = np.array([cdf.quantile(float(p)) for p in probabilities])
        ax.scatter(quantiles, probabilities, s=12, color=COLORS[style], zorder=3)


def _bulk_cdf_limits(calculations: Sequence[DistributionCalculation]) -> tuple[float, float]:
    lows = [item.statistics.p05 for item in calculations]
    highs = [item.statistics.p95 for item in calculations]
    low = np.floor((min(lows) - 0.08) / 0.05) * 0.05
    high = np.ceil((max(highs) + 0.08) / 0.05) * 0.05
    return float(low), float(high)


def _figure_weighted_cdf(plt: object, lookup: dict[str, DistributionCalculation]) -> object:
    keys_left = (
        "fixed_flat_A2p0",
        "fixed_cone_h0p33_A2p0",
        "fixed_cone_h0p70_A2p0",
        "fixed_cap_h0p70_A2p0",
        "fixed_cone_h1p50_A2p0",
    )
    keys_right = (
        "fixed_flat_A4p0",
        "fixed_cone_h0p70_A4p0",
        "fixed_cap_h0p70_A4p0",
        "fixed_cone_h1p50_A4p0",
    )
    all_calculations = [lookup[key] for key in keys_left + keys_right]
    x_limits = _bulk_cdf_limits(all_calculations)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharex=True, sharey=True)
    for ax, keys, title in zip(
        axes,
        (keys_left, keys_right),
        (r"$A_{\rm ref}=2$, fixed $T/R=2$", r"$A_{\rm ref}=4$, fixed $T/R=4$"),
    ):
        for key in keys:
            _plot_cdf(ax, lookup[key], markers=("h0p70" in key and "flat" not in key))
        ax.axvline(0.0, color="0.25", linewidth=0.8, linestyle=":")
        ax.set(xlim=x_limits, ylim=(0.0, 1.0), xlabel=r"$x_\parallel=1/3-N_\parallel$")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, fontsize=7.6)
        _style_axes(ax)
    axes[0].set_ylabel(r"Volume fraction $F(x)=P(x_\parallel\leq x)$")
    axes[0].text(
        0.035,
        0.965,
        r"Cone $h/R=0.33$: mean $\approx 0$;" "\n"
        "broad distribution from cancellation",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        color=COLORS["cone_033"],
        fontsize=7.4,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=2.0),
    )
    figure.suptitle("Volume-weighted field distributions (common bulk x range)", fontsize=12)
    figure.text(0.5, 0.015, "Dots mark p05, p50, and p95 for matched h/R=0.70 shapes; deep tails are shown separately.", ha="center", fontsize=7.5)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.86, wspace=0.08)
    return figure


def _weighted_fraction(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sum(weights[mask]) / np.sum(weights))


def _tail_curve(calculation: DistributionCalculation, thresholds: np.ndarray, *, positive: bool) -> np.ndarray:
    values = calculation.sample.x_parallel
    weights = calculation.sample.quadrature.weights
    if positive:
        return np.array([_weighted_fraction(values, weights, values > threshold) for threshold in thresholds])
    return np.array([_weighted_fraction(values, weights, values < -threshold) for threshold in thresholds])


def _figure_tail_survival(plt: object, lookup: dict[str, DistributionCalculation]) -> object:
    calculations = (lookup["fixed_cone_h1p50_A2p0"], lookup["fixed_cone_h1p50_A4p0"])
    thresholds = np.linspace(0.0, 0.60, 241)
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True, sharey=True)
    for calculation, color, label in zip(calculations, ("#762a83", "#1b7837"), (r"$A_{\rm ref}=2$", r"$A_{\rm ref}=4$")):
        positive = _tail_curve(calculation, thresholds, positive=True)
        negative = _tail_curve(calculation, thresholds, positive=False)
        axes[0].plot(thresholds, np.where(positive > 0.0, positive, np.nan), color=color, linewidth=1.6, label=label)
        axes[1].plot(thresholds, np.where(negative > 0.0, negative, np.nan), color=color, linewidth=1.6, label=label)
    for ax, title in zip(axes, (r"Positive tail: $P(x_\parallel>x)$", r"Negative tail: $P(x_\parallel<-x)$")):
        for threshold in (0.2, 0.3, 0.5):
            ax.axvline(threshold, color="0.70", linewidth=0.55, linestyle=":")
        ax.set(xlim=(0.0, 0.60), yscale="log", xlabel=r"Threshold $x$")
        ax.set_title(title)
        ax.legend()
        _style_axes(ax)
    axes[0].set_ylabel("Weighted volume fraction")
    figure.suptitle(r"Deep cone $h/R=1.50$: finite-volume tail survival", fontsize=12)
    figure.text(0.5, 0.015, "Strict inequalities; no pointwise maximum is used as a distribution statistic.", ha="center", fontsize=7.5)
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.18, top=0.84, wspace=0.12)
    return figure


def _centerline_profile(calculation: DistributionCalculation) -> CenterlineProfile:
    started = perf_counter()
    geometry = calculation.geometry
    clearance = PROFILE_END_CLEARANCE_OVER_R * geometry.radius
    z_min = float(geometry.target_profile[0, 0]) + clearance
    z_max = float(geometry.target_profile[-1, 0]) - clearance
    z = np.linspace(z_min, z_max, PROFILE_POINTS)
    points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    field = calculation.solver.demagnetizing_field(points, MAGNETIZATION)
    x_parallel = 1.0 / 3.0 + field[:, 2]
    if not np.all(np.isfinite(x_parallel)):
        raise RuntimeError(f"non-finite centerline profile for {calculation.case.key}")
    return CenterlineProfile(
        z_over_R=(z - geometry.z0) / geometry.radius,
        x_parallel=x_parallel,
        runtime=perf_counter() - started,
    )


def _figure_centerline_profiles(
    plt: object,
    lookup: dict[str, DistributionCalculation],
    profiles: dict[str, CenterlineProfile],
) -> object:
    keys_by_panel = (
        ("fixed_flat_A2p0", "fixed_cone_h0p70_A2p0", "fixed_cap_h0p70_A2p0", "fixed_cone_h1p50_A2p0"),
        ("fixed_flat_A4p0", "fixed_cone_h0p70_A4p0", "fixed_cap_h0p70_A4p0", "fixed_cone_h1p50_A4p0"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    for ax, keys, title in zip(
        axes,
        keys_by_panel,
        (r"$A_{\rm ref}=2$, fixed $T/R=2$", r"$A_{\rm ref}=4$, fixed $T/R=4$"),
    ):
        for key in keys:
            calculation = lookup[key]
            profile = profiles[key]
            style = calculation.case.style_key
            ax.plot(profile.z_over_R, profile.x_parallel, color=COLORS[style], linestyle=LINESTYLES[style], linewidth=1.45, label=calculation.case.label)
        ax.axhline(0.0, color="0.25", linewidth=0.8, linestyle=":")
        ax.set(
            xlabel=r"Physical axial position $z/R$",
            ylim=(-PROFILE_BULK_X_LIMIT, PROFILE_BULK_X_LIMIT),
        )
        ax.set_title(title)
        ax.legend(fontsize=7.6)
        _style_axes(ax)
    axes[0].set_ylabel(r"Centerline $x_\parallel(r=0,z)$")
    figure.suptitle("Axial centerline profiles", fontsize=12)
    figure.text(
        0.5,
        0.015,
        rf"Endpoints exclude {PROFILE_END_CLEARANCE_OVER_R:.2f} R; cone apices are never evaluated. Display clipped to the S6-F2 bulk map range $|x_\parallel|\leq {PROFILE_BULK_X_LIMIT:.2f}$.",
        ha="center",
        fontsize=7.5,
    )
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.86, wspace=0.10)
    return figure


def _figure_equal_volume_cdf(plt: object, lookup: dict[str, DistributionCalculation]) -> object:
    calculations = (lookup["equal_cone_h0p70_A2p0"], lookup["equal_cap_h0p70_A2p0"])
    figure, ax = plt.subplots(figsize=(5.6, 4.3))
    for calculation in calculations:
        _plot_cdf(ax, calculation, markers=True)
    ax.axvline(0.0, color="0.25", linewidth=0.8, linestyle=":")
    ax.set(
        xlabel=r"$x_\parallel=1/3-N_\parallel$",
        ylabel=r"Volume fraction $F(x)$",
        xlim=_bulk_cdf_limits(calculations),
        ylim=(0.0, 1.0),
    )
    ax.set_title(r"Equal volume: $A_{\rm ref}=2$, $h/R=0.70$")
    ax.legend(loc="lower right")
    _style_axes(ax)
    widths = [item.statistics.p95_minus_p05 for item in calculations]
    ax.text(0.03, 0.97, f"p95-p05\ncone: {widths[0]:.4f}\ncap:   {widths[1]:.4f}", transform=ax.transAxes, va="top", fontsize=7.8, bbox=dict(facecolor="white", edgecolor="0.75", alpha=0.9))
    figure.tight_layout()
    return figure


def _save_figure(figure: object, output_dir: Path, stem: str) -> tuple[tuple[Path, Path], float]:
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    started = perf_counter()
    figure.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return (png_path, pdf_path), perf_counter() - started


def _tail_fractions(calculation: DistributionCalculation) -> dict[str, float]:
    values = calculation.sample.x_parallel
    weights = calculation.sample.quadrature.weights
    fractions = {
        f"x>{threshold:.1f}": _weighted_fraction(values, weights, values > threshold)
        for threshold in TAIL_THRESHOLDS
    }
    fractions.update(
        {
            f"x<-{threshold:.1f}": _weighted_fraction(values, weights, values < -threshold)
            for threshold in NEGATIVE_TAIL_THRESHOLDS
        }
    )
    return fractions


def _print_tail_table(lookup: dict[str, DistributionCalculation]) -> None:
    headings = [f"x>{value:.1f}" for value in TAIL_THRESHOLDS] + [f"x<-{value:.1f}" for value in NEGATIVE_TAIL_THRESHOLDS]
    print("\nDEEP-CONE WEIGHTED VOLUME FRACTIONS (h/R=1.50; strict thresholds)")
    print("  A_ref " + " ".join(f"{heading:>11s}" for heading in headings))
    for aspect, key in ((2.0, "fixed_cone_h1p50_A2p0"), (4.0, "fixed_cone_h1p50_A4p0")):
        fractions = _tail_fractions(lookup[key])
        print(f"  {aspect:5.1f} " + " ".join(f"{fractions[heading]:11.5e}" for heading in headings))


def _width_reduction(cone: DistributionCalculation, cap: DistributionCalculation, metric: str) -> tuple[float, float]:
    cone_value = float(getattr(cone.statistics, metric))
    cap_value = float(getattr(cap.statistics, metric))
    reduction = 100.0 * (cone_value - cap_value) / cone_value
    return cone_value - cap_value, reduction


def _print_scientific_summary(lookup: dict[str, DistributionCalculation], profiles: dict[str, CenterlineProfile]) -> None:
    crossing = lookup["fixed_cone_h0p33_A2p0"]
    fixed_cone = lookup["fixed_cone_h0p70_A2p0"]
    fixed_cap = lookup["fixed_cap_h0p70_A2p0"]
    equal_cone = lookup["equal_cone_h0p70_A2p0"]
    equal_cap = lookup["equal_cap_h0p70_A2p0"]
    fixed_std_delta, fixed_std_percent = _width_reduction(fixed_cone, fixed_cap, "std")
    fixed_p_delta, fixed_p_percent = _width_reduction(fixed_cone, fixed_cap, "p95_minus_p05")
    equal_std_delta, equal_std_percent = _width_reduction(equal_cone, equal_cap, "std")
    equal_p_delta, equal_p_percent = _width_reduction(equal_cone, equal_cap, "p95_minus_p05")
    print("\nPHYSICAL INTERPRETATION")
    print(
        "  1. Cone h/R=0.33 has near-zero mean through cancellation, not uniformity: "
        f"mean={crossing.statistics.mean:+.6f}, std={crossing.statistics.std:.6f}, "
        f"p95-p05={crossing.statistics.p95_minus_p05:.6f}, "
        f"positive/negative volume={crossing.statistics.positive_fraction:.3f}/"
        f"{crossing.statistics.negative_fraction:.3f}."
    )
    print(
        "  2. At fixed envelope h/R=0.70 the cap is narrower than the cone: "
        f"std lower by {fixed_std_delta:.6f} ({fixed_std_percent:.1f}%), "
        f"p95-p05 lower by {fixed_p_delta:.6f} ({fixed_p_percent:.1f}%)."
    )
    print(
        "     The equal-volume check agrees: "
        f"std lower by {equal_std_delta:.6f} ({equal_std_percent:.1f}%), "
        f"p95-p05 lower by {equal_p_delta:.6f} ({equal_p_percent:.1f}%)."
    )
    for aspect, key in ((2.0, "fixed_cone_h1p50_A2p0"), (4.0, "fixed_cone_h1p50_A4p0")):
        fractions = _tail_fractions(lookup[key])
        print(
            f"  3. Deep cone A_ref={aspect:.0f}: P(x>0.2)={fractions['x>0.2']:.5e}, "
            f"P(x>0.3)={fractions['x>0.3']:.5e}, P(x>0.5)={fractions['x>0.5']:.5e}; "
            "the extreme positive tail occupies little volume."
        )
    print("  4. Moving from A_ref=2 to 4 shifts all matched fixed-envelope distributions positive:")
    matched_labels = {
        "flat": "flat",
        "cone_h0p70": "cone 0.70",
        "cap_h0p70": "cap 0.70",
        "cone_h1p50": "deep cone 1.50",
    }
    for stem, short in matched_labels.items():
        a2 = lookup[f"fixed_{stem}_A2p0"]
        a4 = lookup[f"fixed_{stem}_A4p0"]
        print(
            f"     {short:<13s} mean {a2.statistics.mean:+.5f} -> {a4.statistics.mean:+.5f}; "
            f"median {a2.statistics.p50:+.5f} -> {a4.statistics.p50:+.5f}."
        )
    centers = {}
    for key, profile in profiles.items():
        midpoint = 0.5 * lookup[key].geometry.total_height_over_radius
        centers[key] = float(profile.x_parallel[np.argmin(np.abs(profile.z_over_R - midpoint))])
    print(
        "  5. Yes: the A_ref=4 axial profiles show end-driven changes confined near the ends "
        "with a longer positive central region. Representative mid-height cone/cap h/R=0.70 "
        f"values shift from {centers['fixed_cone_h0p70_A2p0']:+.5f}/"
        f"{centers['fixed_cap_h0p70_A2p0']:+.5f} to "
        f"{centers['fixed_cone_h0p70_A4p0']:+.5f}/"
        f"{centers['fixed_cap_h0p70_A4p0']:+.5f}."
    )


def _matplotlib_style() -> dict[str, object]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def _load_cached_cdf_calculation(
    case: DistributionCase, output_dir: Path
) -> object:
    """Load only the arrays and weighted statistics needed by a CDF figure."""

    path = _cache_path(output_dir, case)
    if not path.exists():
        raise FileNotFoundError(f"required volume-sample cache is missing: {path}")
    with np.load(path) as cache:
        if str(cache["solver"]) != SOLVER_NAME:
            raise RuntimeError(f"cached solver does not match {case.key}")
        expected_z_panels = _z_panels(case)
        expected_controls = {
            "A_ref": case.A_ref,
            "h_over_R": case.h_over_R,
            "n_azimuth": N_AZIMUTH,
            "volume_z_panels": expected_z_panels,
            "volume_z_order": Z_ORDER,
            "volume_radial_panels": RADIAL_PANELS,
            "volume_radial_order": RADIAL_ORDER,
        }
        for name, expected in expected_controls.items():
            if not np.isclose(float(cache[name]), expected, rtol=0.0, atol=1.0e-12):
                raise RuntimeError(f"cached {name} does not match {case.key}")
        if str(cache["comparison_mode"]) != case.comparison_mode:
            raise RuntimeError(f"cached comparison mode does not match {case.key}")
        if str(cache["bottom_kind"]) != case.bottom_kind:
            raise RuntimeError(f"cached bottom kind does not match {case.key}")
        statistics = SimpleNamespace(
            p05=float(cache["weighted_p05"]),
            p95=float(cache["weighted_p95"]),
        )
        quadrature = SimpleNamespace(weights=np.array(cache["weights"], copy=True))
        sample = SimpleNamespace(
            x_parallel=np.array(cache["x_parallel"], copy=True),
            quadrature=quadrature,
        )
    return SimpleNamespace(case=case, sample=sample, statistics=statistics)


def _regenerate_figure_10_from_cache(output_dir: Path) -> None:
    """Regenerate Figure 10 without evaluating any physical field samples."""

    cases = {case.key: case for case in selected_cases()}
    keys = (
        "fixed_flat_A2p0",
        "fixed_cone_h0p33_A2p0",
        "fixed_cone_h0p70_A2p0",
        "fixed_cap_h0p70_A2p0",
        "fixed_cone_h1p50_A2p0",
        "fixed_flat_A4p0",
        "fixed_cone_h0p70_A4p0",
        "fixed_cap_h0p70_A4p0",
        "fixed_cone_h1p50_A4p0",
    )
    lookup = {
        key: _load_cached_cdf_calculation(cases[key], output_dir) for key in keys
    }

    import matplotlib.pyplot as plt

    with plt.rc_context(_matplotlib_style()):
        figure = _figure_weighted_cdf(plt, lookup)
        paths, elapsed = _save_figure(
            figure, output_dir, "10_weighted_cdf_fixed_envelope"
        )
        plt.close(figure)
    print("REGENERATED FIGURE 10 FROM EXISTING NPZ CACHES ONLY")
    for path in paths:
        print(f"  {path}")
    print(f"  export time: {elapsed:.3f} s")


def main() -> None:
    args = _arguments()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.figure_10_from_cache:
        _regenerate_figure_10_from_cache(output_dir)
        return
    cases = selected_cases()
    print("S6-F3 VOLUME-WEIGHTED DISTRIBUTIONS AND FIELD PROFILES")
    print(f"  output directory: {output_dir}")
    print(f"  unique physical volume samples calculated: {len(cases)}")
    print(f"  A_ref=2: n_azimuth={N_AZIMUTH}, cap n_bottom={N_BOTTOM}, volume z={Z_PANELS}x{Z_ORDER}, radial={RADIAL_PANELS}x{RADIAL_ORDER} ({Z_PANELS * Z_ORDER * RADIAL_PANELS * RADIAL_ORDER} points)")
    print(f"  A_ref=4: n_azimuth={N_AZIMUTH}, cap n_bottom={N_BOTTOM}, volume z={TALL_Z_PANELS}x{Z_ORDER}, radial={RADIAL_PANELS}x{RADIAL_ORDER} ({TALL_Z_PANELS * Z_ORDER * RADIAL_PANELS * RADIAL_ORDER} points)")
    print("  distributions: validated physical volume weights; no map pixels or unweighted histograms")

    lookup: dict[str, DistributionCalculation] = {}
    calculation_time = 0.0
    export_time = 0.0
    for index, case in enumerate(cases, start=1):
        calculation = _evaluate_case(case, output_dir)
        lookup[case.key] = calculation
        calculation_time += calculation.runtime
        export_time += _save_sample_cache(calculation)
        print(
            f"  [{index:02d}/{len(cases)}] {case.key}: n={calculation.sample.quadrature.n_points}, "
            f"mean={calculation.statistics.mean:+.6f}, std={calculation.statistics.std:.6f}, "
            f"time={calculation.runtime:.3f} s"
        )

    profile_keys = (
        "fixed_flat_A2p0",
        "fixed_cone_h0p70_A2p0",
        "fixed_cap_h0p70_A2p0",
        "fixed_cone_h1p50_A2p0",
        "fixed_flat_A4p0",
        "fixed_cone_h0p70_A4p0",
        "fixed_cap_h0p70_A4p0",
        "fixed_cone_h1p50_A4p0",
    )
    profiles = {key: _centerline_profile(lookup[key]) for key in profile_keys}
    calculation_time += sum(profile.runtime for profile in profiles.values())

    import matplotlib.pyplot as plt

    figure_specs = (
        ("10_weighted_cdf_fixed_envelope", _figure_weighted_cdf(plt, lookup)),
        ("11_deep_cone_tail_survival", _figure_tail_survival(plt, lookup)),
        ("12_axial_centerline_profiles", _figure_centerline_profiles(plt, lookup, profiles)),
        ("13_equal_volume_cdf", _figure_equal_volume_cdf(plt, lookup)),
    )
    figure_paths: list[Path] = []
    for stem, figure in figure_specs:
        paths, elapsed = _save_figure(figure, output_dir, stem)
        figure_paths.extend(paths)
        export_time += elapsed
        plt.close(figure)

    _print_tail_table(lookup)
    _print_scientific_summary(lookup, profiles)
    print("\nFIGURE DECISIONS")
    print("  Weighted histogram: skipped; weighted CDFs show ordering, quantiles, signs, and tails more cleanly.")
    print("  Radial profiles: skipped; CDFs plus axial profiles already explain the narrower cap distribution without redundant point cuts.")
    print(
        f"  Sharp-apex policy: omit {PROFILE_END_CLEARANCE_OVER_R:.2f} R at both "
        "physical axial ends; never evaluate a cone apex or source boundary; "
        f"display centerlines on the S6-F2 bulk map range +/-{PROFILE_BULK_X_LIMIT:.2f}."
    )
    print("\nNPZ SAMPLE PATHS")
    for calculation in lookup.values():
        print(f"  {calculation.npz_path}")
    print("\nFIGURE PATHS")
    for path in figure_paths:
        print(f"  {path}")
    print("\nPROVENANCE AND RUNTIME")
    print(f"  output directory: {output_dir}")
    print(f"  unique physical volume samples calculated: {len(lookup)}")
    print(f"  total calculation time: {calculation_time:.3f} s")
    print(f"  total export time: {export_time:.3f} s")


if __name__ == "__main__":
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(_matplotlib_style())
    main()
