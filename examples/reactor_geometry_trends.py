"""Generate publication-style global reactor-geometry trend figures (S6-F1).

This example visualizes the frozen S6-E-C interpretation.  It reuses the
validated coarse S6-E-C1 sweep without refining, fitting, or changing any
physics or numerical controls.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np

from reactor_geometry_sweep import (
    N_AZIMUTH,
    N_BOTTOM,
    N_VOLUME_POINTS,
    RADIAL_ORDER,
    RADIAL_PANELS,
    Z_ORDER,
    Z_PANELS,
    ShapeComparison,
    SweepRecord,
    SweepResults,
    run_sweep,
)


DEFAULT_OUTPUT_DIR = Path("work/reports/s6_figures/trends")
PNG_DPI = 240
SOLVER_NAME = "AnalyticTriangleSolver"
A_REF = 2.0

MODE_LABELS = {
    "fixed_envelope": "Fixed envelope",
    "equal_volume": "Equal volume",
}
SHAPE_STYLES = {
    "cone": {
        "label": "Cone",
        "color": "#3569a8",
        "linestyle": "-",
        "marker": "o",
    },
    "spherical_cap": {
        "label": "Spherical cap",
        "color": "#d06b27",
        "linestyle": "--",
        "marker": "s",
    },
}
MODE_STYLES = {
    "fixed_envelope": {
        "label": "Fixed envelope",
        "color": "#343a40",
        "linestyle": "-",
        "marker": "o",
    },
    "equal_volume": {
        "label": "Equal volume",
        "color": "#7a5195",
        "linestyle": "--",
        "marker": "s",
    },
}
BASELINE_STYLE = {
    "color": "#111111",
    "marker": "D",
    "s": 39,
    "zorder": 5,
}

CSV_FIELDS = (
    "solver",
    "A_ref",
    "comparison_mode",
    "bottom_kind",
    "h_over_R",
    "radius",
    "bottom_depth",
    "cylinder_height",
    "total_height",
    "cylinder_height_over_R",
    "total_height_over_R",
    "smooth_volume",
    "smooth_volume_over_pi_R3",
    "target_profile_volume",
    "relative_profile_volume_error",
    "quadrature_volume",
    "relative_quadrature_volume_error",
    "mean",
    "std",
    "rms",
    "mean_abs",
    "min",
    "max",
    "p05",
    "p50",
    "p95",
    "p95_minus_p05",
    "positive_fraction",
    "negative_fraction",
    "zero_fraction",
    "n_azimuth",
    "n_bottom",
    "z_panels",
    "z_order",
    "radial_panels",
    "radial_order",
    "n_volume_points",
    "runtime",
)


@dataclass(frozen=True)
class BroadRegion:
    lower: float
    upper: float
    bottom_kind: str
    label: str


MAGNITUDE_REGIONS = {
    ("fixed_envelope", "rms"): (
        BroadRegion(0.62, 0.66, "cone", "cone 0.62–0.66"),
        BroadRegion(0.78, 0.82, "spherical_cap", "cap 0.78–0.82"),
    ),
    ("equal_volume", "rms"): (
        BroadRegion(0.58, 0.64, "cone", "cone 0.58–0.64"),
        BroadRegion(0.62, 0.66, "spherical_cap", "cap 0.62–0.66"),
    ),
    ("fixed_envelope", "mean_abs"): (
        BroadRegion(0.68, 0.72, "cone", "cone 0.68–0.72"),
        BroadRegion(0.68, 0.72, "spherical_cap", "cap 0.68–0.72"),
    ),
    ("equal_volume", "mean_abs"): (
        BroadRegion(0.56, 0.60, "cone", "cone 0.56–0.60"),
        BroadRegion(0.58, 0.62, "spherical_cap", "cap 0.58–0.62"),
    ),
}

INHOMOGENEITY_REGIONS = {
    ("fixed_envelope", "std"): (
        BroadRegion(0.68, 0.72, "cone", "cone 0.68–0.72"),
        BroadRegion(0.80, 0.85, "spherical_cap", "cap ≈0.80–0.85"),
    ),
    ("equal_volume", "std"): (
        BroadRegion(0.80, 0.84, "cone", "cone 0.80–0.84"),
        BroadRegion(0.90, 1.00, "spherical_cap", "cap ≈0.90–1.00"),
    ),
    ("fixed_envelope", "p95_minus_p05"): (
        BroadRegion(0.74, 0.78, "cone", "cone 0.74–0.78"),
    ),
    ("equal_volume", "p95_minus_p05"): (
        BroadRegion(0.87, 0.88, "cone", "cone trough ≈0.87–0.88"),
    ),
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def _records(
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


def _baseline(records: Sequence[SweepRecord], mode: str) -> SweepRecord:
    return next(
        record
        for record in records
        if record.comparison_mode == mode and record.bottom_kind == "flat"
    )


def _style_axes(ax: object) -> None:
    ax.grid(True, color="#d8d8d8", linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def _plot_shapes(
    ax: object,
    records: Sequence[SweepRecord],
    mode: str,
    metric: str,
    *,
    baseline_label: bool,
) -> None:
    for kind in ("cone", "spherical_cap"):
        group = _records(records, mode, kind)
        style = SHAPE_STYLES[kind]
        ax.plot(
            [record.h_over_R for record in group],
            [getattr(record, metric) for record in group],
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=1.75,
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.1,
        )
    flat = _baseline(records, mode)
    ax.scatter(
        [0.0],
        [getattr(flat, metric)],
        label="Flat baseline" if baseline_label else None,
        **BASELINE_STYLE,
    )
    ax.set_xlim(-0.04, 1.54)
    ax.set_xticks(np.arange(0.0, 1.51, 0.25))
    _style_axes(ax)


def _match_y_limits(axes: Sequence[object], *, include_zero: bool = False) -> None:
    lower = min(ax.get_ylim()[0] for ax in axes)
    upper = max(ax.get_ylim()[1] for ax in axes)
    if include_zero:
        lower = min(lower, 0.0)
        upper = max(upper, 0.0)
    span = upper - lower
    padding = 0.025 * span if span > 0.0 else 0.025
    for ax in axes:
        ax.set_ylim(lower - padding, upper + padding)


def _annotate_regions(ax: object, regions: Sequence[BroadRegion]) -> None:
    for index, region in enumerate(regions):
        style = SHAPE_STYLES[region.bottom_kind]
        ax.axvspan(
            region.lower,
            region.upper,
            color=style["color"],
            alpha=0.10,
            linewidth=0.0,
            zorder=0,
        )
        ax.text(
            0.985,
            0.965 - 0.085 * index,
            region.label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=style["color"],
            fontsize=7.5,
        )


def _annotate_cap_boundary(
    ax: object, records: Sequence[SweepRecord], mode: str, metric: str
) -> None:
    endpoint = _records(records, mode, "spherical_cap")[-1]
    ax.annotate(
        "cap: boundary-limited",
        xy=(endpoint.h_over_R, getattr(endpoint, metric)),
        xytext=(8, 13),
        textcoords="offset points",
        color=SHAPE_STYLES["spherical_cap"]["color"],
        fontsize=7.5,
        arrowprops={
            "arrowstyle": "->",
            "color": SHAPE_STYLES["spherical_cap"]["color"],
            "linewidth": 0.8,
        },
    )


def _write_csv(path: Path, records: Sequence[SweepRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            values = {}
            for field in CSV_FIELDS:
                if field in ("min", "max"):
                    continue
                if field == "solver":
                    values[field] = SOLVER_NAME
                elif field == "A_ref":
                    values[field] = A_REF
                elif field == "z_panels":
                    values[field] = Z_PANELS
                elif field == "z_order":
                    values[field] = Z_ORDER
                elif field == "radial_panels":
                    values[field] = RADIAL_PANELS
                elif field == "radial_order":
                    values[field] = RADIAL_ORDER
                else:
                    values[field] = getattr(record, field)
            values["min"] = record.minimum
            values["max"] = record.maximum
            writer.writerow(values)


def _figure_mean(plt: object, records: Sequence[SweepRecord]) -> object:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    for index, (ax, mode) in enumerate(zip(axes, MODE_LABELS)):
        _plot_shapes(ax, records, mode, "mean", baseline_label=index == 0)
        ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
        ax.set_title(MODE_LABELS[mode])
        ax.set_xlabel(r"Bottom depth, $h/R$")
    axes[0].set_ylabel(r"Signed bulk mean, $\langle x_{\parallel}\rangle$")
    axes[0].axvspan(0.32, 0.33, color=SHAPE_STYLES["cone"]["color"], alpha=0.14)
    axes[0].text(
        0.34,
        0.06,
        "fixed-cone zero crossing\n$0.32 < h/R < 0.33$",
        transform=axes[0].get_xaxis_transform(),
        color=SHAPE_STYLES["cone"]["color"],
        fontsize=8,
        va="bottom",
    )
    axes[1].axvspan(0.90, 1.00, color="#777777", alpha=0.11)
    axes[1].text(
        0.88,
        0.06,
        "cap/cone ordering reversal\n$0.9 < h/R < 1.0$",
        transform=axes[1].get_xaxis_transform(),
        color="#555555",
        fontsize=8,
        va="bottom",
    )
    _match_y_limits(axes, include_zero=True)
    axes[0].legend(frameon=False, loc="upper left")
    figure.suptitle(r"Signed bulk DDF: $x_{\parallel}=1/3-N_{\parallel}$", fontsize=12)
    figure.text(
        0.5,
        0.005,
        "Diamond at h/R = 0 is the common physical flat baseline (R = 1, H/R = 2).",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.045, 1.0, 0.95))
    return figure


def _figure_metric_grid(
    plt: object,
    records: Sequence[SweepRecord],
    *,
    metrics: tuple[str, str],
    labels: tuple[str, str],
    title: str,
    regions: dict[tuple[str, str], tuple[BroadRegion, ...]],
    annotate_boundaries: bool = False,
) -> object:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), sharey="row")
    for row, (metric, label) in enumerate(zip(metrics, labels)):
        for column, mode in enumerate(MODE_LABELS):
            ax = axes[row, column]
            _plot_shapes(
                ax,
                records,
                mode,
                metric,
                baseline_label=row == 0 and column == 0,
            )
            _annotate_regions(ax, regions[(mode, metric)])
            if annotate_boundaries and metric == "p95_minus_p05":
                _annotate_cap_boundary(ax, records, mode, metric)
            ax.set_title(MODE_LABELS[mode] if row == 0 else "")
            ax.set_xlabel(r"Bottom depth, $h/R$")
            if column == 0:
                ax.set_ylabel(label)
        _match_y_limits(axes[row, :])
    axes[0, 0].legend(frameon=False, loc="lower right")
    figure.suptitle(title, fontsize=12)
    figure.text(
        0.5,
        0.006,
        "Shaded intervals are reviewed broad regions, not fitted point optima; "
        "diamond denotes the flat baseline.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    return figure


def _figure_cap_minus_cone(
    plt: object, comparisons: Sequence[ShapeComparison]
) -> object:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    panels = (
        ("delta_mean", r"$\Delta\langle x_{\parallel}\rangle$"),
        ("delta_std", r"$\Delta\sigma(x_{\parallel})$"),
        ("delta_rms", r"$\Delta\,\mathrm{RMS}(x_{\parallel})$"),
        ("delta_p95_minus_p05", r"$\Delta(p_{95}-p_{05})$"),
    )
    for ax, (metric, ylabel) in zip(axes.flat, panels):
        for mode in MODE_LABELS:
            group = sorted(
                (
                    item
                    for item in comparisons
                    if item.comparison_mode == mode
                ),
                key=lambda item: item.h_over_R,
            )
            style = MODE_STYLES[mode]
            ax.plot(
                [item.h_over_R for item in group],
                [getattr(item, metric) for item in group],
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=1.75,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.1,
            )
        ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=0)
        ax.set_xlim(0.08, 1.02)
        ax.set_xticks(np.arange(0.1, 1.01, 0.1))
        ax.set_xlabel(r"Bottom depth, $h/R$")
        ax.set_ylabel(ylabel)
        _style_axes(ax)
    axes[0, 0].axvspan(0.90, 1.00, color="#777777", alpha=0.11)
    axes[0, 0].text(
        0.98,
        0.95,
        "equal-volume ordering reversal\nwithin $0.9 < h/R < 1.0$",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#555555",
    )
    axes[0, 0].legend(frameon=False, loc="lower left")
    figure.suptitle(r"Common-depth comparison: $\Delta=$ spherical cap $-$ cone", fontsize=12)
    figure.text(
        0.5,
        0.006,
        r"For width metrics, negative values indicate a narrower cap distribution.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    return figure


def _plot_geometry_curves(
    ax: object,
    records: Sequence[SweepRecord],
    mode: str,
    metric: str,
    ylabel: str,
) -> None:
    _plot_shapes(ax, records, mode, metric, baseline_label=False)
    ax.set_xlabel(r"Bottom depth, $h/R$")
    ax.set_ylabel(ylabel)


def _figure_geometry_context(plt: object, records: Sequence[SweepRecord]) -> object:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    _plot_geometry_curves(
        axes[0, 0], records, "fixed_envelope", "total_height_over_R", r"$T/R$"
    )
    _plot_geometry_curves(
        axes[1, 0],
        records,
        "fixed_envelope",
        "smooth_volume_over_pi_R3",
        r"$V/(\pi R^3)$",
    )
    _plot_geometry_curves(
        axes[0, 1],
        records,
        "equal_volume",
        "smooth_volume_over_pi_R3",
        r"$V/(\pi R^3)$",
    )
    _plot_geometry_curves(
        axes[1, 1], records, "equal_volume", "total_height_over_R", r"$T/R$"
    )
    axes[0, 0].set_title("Fixed envelope: defining invariant")
    axes[1, 0].set_title("Fixed envelope: volume response")
    axes[0, 1].set_title("Equal volume: defining invariant")
    axes[1, 1].set_title("Equal volume: height response")
    axes[0, 0].legend(frameon=False, loc="best")
    figure.suptitle("Geometry normalization context", fontsize=12)
    figure.text(
        0.5,
        0.006,
        "The two comparison families hold different physical quantities fixed; "
        "diamond denotes the common flat baseline.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    return figure


def _validate_results(results: SweepResults) -> None:
    if len(results.records) != 52:
        raise RuntimeError(f"expected 52 coarse-sweep records, got {len(results.records)}")
    if not all(
        comparison.delta_std < 0.0 and comparison.delta_p95_minus_p05 < 0.0
        for comparison in results.shape_comparisons
    ):
        raise RuntimeError("reviewed cap-width ordering is absent from sweep results")


def _save_figures(
    output_dir: Path, figures: Sequence[tuple[str, object]]
) -> tuple[Path, ...]:
    paths = []
    for stem, figure in figures:
        for suffix in (".png", ".pdf"):
            path = output_dir / f"{stem}{suffix}"
            save_options = {"bbox_inches": "tight"}
            if suffix == ".png":
                save_options["dpi"] = PNG_DPI
            figure.savefig(path, **save_options)
            paths.append(path)
    return tuple(paths)


def main() -> None:
    args = _arguments()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("GLOBAL REACTOR-GEOMETRY TREND FIGURES (S6-F1)")
    print("  recalculating the validated coarse S6-E-C1 sweep only")
    results = run_sweep()
    _validate_results(results)

    export_started = perf_counter()
    csv_path = output_dir / "reactor_sweep_metrics.csv"
    _write_csv(csv_path, results.records)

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
        figures = (
            ("01_mean_x_parallel", _figure_mean(plt, results.records)),
            (
                "02_bulk_magnitude",
                _figure_metric_grid(
                    plt,
                    results.records,
                    metrics=("rms", "mean_abs"),
                    labels=(
                        r"$\mathrm{RMS}(x_{\parallel})$",
                        r"$\langle |x_{\parallel}|\rangle$",
                    ),
                    title="Bulk DDF magnitude",
                    regions=MAGNITUDE_REGIONS,
                ),
            ),
            (
                "03_inhomogeneity",
                _figure_metric_grid(
                    plt,
                    results.records,
                    metrics=("std", "p95_minus_p05"),
                    labels=(
                        r"$\sigma(x_{\parallel})$",
                        r"$p_{95}-p_{05}$",
                    ),
                    title="Bulk DDF inhomogeneity",
                    regions=INHOMOGENEITY_REGIONS,
                    annotate_boundaries=True,
                ),
            ),
            (
                "04_cap_minus_cone",
                _figure_cap_minus_cone(plt, results.shape_comparisons),
            ),
            (
                "05_geometry_context",
                _figure_geometry_context(plt, results.records),
            ),
        )
        figure_paths = _save_figures(output_dir, figures)
        for _, figure in figures:
            plt.close(figure)
    export_runtime = perf_counter() - export_started

    print(f"  output directory: {output_dir}")
    print("  generated figures:")
    for path in figure_paths:
        print(f"    {path}")
    print(f"  CSV: {csv_path}")
    print(f"  sweep records: {len(results.records)}")
    print("  numerical settings:")
    print("    solver: AnalyticTriangleSolver")
    print(f"    n_azimuth: {N_AZIMUTH}")
    print(f"    spherical-cap n_bottom: {N_BOTTOM}")
    print(f"    z panels/order: {Z_PANELS}/{Z_ORDER}")
    print(f"    radial panels/order: {RADIAL_PANELS}/{RADIAL_ORDER}")
    print(f"    volume points per geometry: {N_VOLUME_POINTS}")
    print(f"  total sweep calculation time: {results.total_runtime:.3f} s")
    print(f"  total plotting/export time: {export_runtime:.3f} s")
    print(
        "  flat-marker note: h/R=0 denotes the separately constructed common "
        "flat reference, not a cone or spherical-cap geometry"
    )


if __name__ == "__main__":
    main()
