"""Calibrate reactor mesh geometry for later uniform-M studies.

This is a numerical-resolution study, not a physical reactor ranking.  The
analytical triangle solver removes integration error on each planar face; the
remaining surface-discretization controls studied here are ``n_azimuth`` and,
for spherical caps, ``n_bottom``.

The primary convergence quantity is the dimensionless
``x_parallel = 1 / 3 - N_parallel``.  Because this can be a small cancellation
residual, all acceptance decisions use absolute differences in x statistics.
Relative differences are deliberately not used to select resolutions.

The complete study is intentionally too expensive for the unit-test suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np

from demag3d import (
    AxisymmetricReactorGeometry,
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

MAIN_RULE = dict(z_panels=8, z_order=2, radial_panels=8, radial_order=2)
DENSE_RULE = dict(z_panels=12, z_order=2, radial_panels=12, radial_order=2)
CALIBRATED_CONE_DOMAIN = "0 <= h/R <= 1.5"
CALIBRATED_CAP_DOMAIN = "0 < h/R <= 1.0"

AZIMUTH_LEVELS = (24, 32, 48, 64, 96, 128, 192, 256)
BOTTOM_LEVELS = (8, 12, 16, 24, 32, 48, 64, 96)
COMBINED_LEVELS = (
    (8, 24),
    (12, 32),
    (16, 48),
    (24, 64),
    (32, 96),
    (48, 128),
    (64, 192),
    (96, 256),
)

MOMENT_NAMES = ("mean", "std", "rms", "mean_abs")
QUANTILE_NAMES = ("p05", "p50", "p95")
SIGN_NAMES = ("positive_fraction", "negative_fraction")
COMPLETE_NAMES = (
    *MOMENT_NAMES,
    "minimum",
    "maximum",
    *QUANTILE_NAMES,
    "p95_minus_p05",
    *SIGN_NAMES,
)

MOMENT_TOLERANCE = 2.0e-4
QUANTILE_TOLERANCE = 1.0e-3
SPREAD_TOLERANCE = 2.0e-3
SIGN_TOLERANCE = 1.0e-2
POINT_WRMS_TOLERANCE = 5.0e-4


@dataclass(frozen=True)
class Case:
    """One intended smooth reactor in a comparison convention."""

    mode: str
    bottom_kind: str
    depth_ratio: float

    @property
    def label(self) -> str:
        return f"{self.mode}/{self.bottom_kind}/hR={self.depth_ratio:g}"


@dataclass(frozen=True)
class Run:
    """Result and provenance for one mesh and one fixed study rule."""

    case: Case
    n_bottom: int | None
    n_azimuth: int
    n_faces: int
    n_points: int
    surface_area: float
    smooth_volume: float
    profile_volume: float
    mesh_volume: float
    profile_smooth_error: float
    mesh_profile_error: float
    minimum_clearance: float
    elapsed: float
    stats: WeightedScalarStatistics
    x_parallel: np.ndarray
    weights: np.ndarray

    @property
    def points_per_second(self) -> float:
        return self.n_points / self.elapsed


FLAT_CONE_CASES = (
    Case("fixed/equal", "flat", 0.0),
    Case("fixed", "cone", 0.5),
    Case("fixed", "cone", 1.5),
    Case("equal", "cone", 1.5),
)

CAP_AZIMUTH_CASES = (
    Case("fixed", "spherical_cap", 0.1),
    Case("fixed", "spherical_cap", 0.5),
    Case("fixed", "spherical_cap", 1.0),
    Case("equal", "spherical_cap", 0.1),
    Case("equal", "spherical_cap", 1.0),
)

CAP_BOTTOM_CASES = (
    Case("fixed", "spherical_cap", 0.1),
    Case("fixed", "spherical_cap", 0.5),
    Case("fixed", "spherical_cap", 1.0),
    Case("equal", "spherical_cap", 1.0),
)


def make_geometry(case: Case, n_bottom: int = 64) -> AxisymmetricReactorGeometry:
    """Construct a case without allowing numerical settings to renormalize it."""

    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.depth_ratio * RADIUS,
        n_bottom=n_bottom,
    )
    if case.mode in ("fixed", "fixed/equal"):
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=FIXED_TOTAL_HEIGHT
        )
    return equal_volume_reactor_geometry(
        **kwargs, target_volume=EQUAL_TARGET_VOLUME
    )


def make_quadrature(
    geometry: AxisymmetricReactorGeometry, rule: dict[str, int]
) -> AxisymmetricVolumeQuadrature:
    return axisymmetric_volume_quadrature(geometry.target_profile, **rule)


def run_mesh(
    case: Case,
    geometry: AxisymmetricReactorGeometry,
    quadrature: AxisymmetricVolumeQuadrature,
    n_azimuth: int,
    n_bottom: int | None,
) -> Run:
    """Build, solve, and time one mesh level."""

    started = perf_counter()
    mesh = triangulated_surface_of_revolution(
        geometry.target_profile, n_azimuth=n_azimuth
    )
    sample = evaluate_axisymmetric_volume_field(
        AnalyticTriangleSolver(mesh), quadrature, MAGNETIZATION
    )
    stats = axisymmetric_volume_statistics(sample, "x_parallel")
    elapsed = perf_counter() - started
    profile_volume = geometry.target_profile_volume
    x_parallel = np.array(sample.x_parallel, copy=True)
    weights = np.array(quadrature.weights, copy=True)
    x_parallel.setflags(write=False)
    weights.setflags(write=False)
    return Run(
        case=case,
        n_bottom=n_bottom,
        n_azimuth=n_azimuth,
        n_faces=len(mesh.faces),
        n_points=quadrature.n_points,
        surface_area=mesh.surface_area,
        smooth_volume=geometry.smooth_volume,
        profile_volume=profile_volume,
        mesh_volume=mesh.signed_volume,
        profile_smooth_error=(profile_volume - geometry.smooth_volume)
        / geometry.smooth_volume,
        mesh_profile_error=(mesh.signed_volume - profile_volume) / profile_volume,
        minimum_clearance=quadrature.normalized_minimum_target_boundary_clearance,
        elapsed=elapsed,
        stats=stats,
        x_parallel=x_parallel,
        weights=weights,
    )


def run_azimuth_sequence(
    case: Case,
    n_bottom: int | None,
    levels: Sequence[int] = AZIMUTH_LEVELS,
    rule: dict[str, int] = MAIN_RULE,
) -> list[Run]:
    geometry = make_geometry(case, n_bottom or 64)
    quadrature = make_quadrature(geometry, rule)
    return [
        run_mesh(case, geometry, quadrature, level, n_bottom)
        for level in levels
    ]


def run_bottom_sequence(case: Case) -> list[Run]:
    results = []
    for n_bottom in BOTTOM_LEVELS:
        geometry = make_geometry(case, n_bottom)
        quadrature = make_quadrature(geometry, MAIN_RULE)
        results.append(run_mesh(case, geometry, quadrature, 192, n_bottom))
    return results


def run_combined_sequence(case: Case) -> list[Run]:
    results = []
    for n_bottom, n_azimuth in COMBINED_LEVELS:
        geometry = make_geometry(case, n_bottom)
        quadrature = make_quadrature(geometry, MAIN_RULE)
        results.append(
            run_mesh(case, geometry, quadrature, n_azimuth, n_bottom)
        )
    return results


def statistic_differences(run: Run, reference: Run) -> dict[str, float]:
    return {
        name: abs(getattr(run.stats, name) - getattr(reference.stats, name))
        for name in COMPLETE_NAMES
    }


def same_point_differences(run: Run, reference: Run) -> tuple[float, float]:
    if run.x_parallel.shape != reference.x_parallel.shape or not np.array_equal(
        run.weights, reference.weights
    ):
        raise ValueError("same-point comparison received different study rules")
    delta = run.x_parallel - reference.x_parallel
    weighted_rms = float(
        np.sqrt(np.sum(run.weights * delta**2) / np.sum(run.weights))
    )
    return weighted_rms, float(np.max(np.abs(delta)))


def passes_tolerances(run: Run, reference: Run, same_points: bool) -> bool:
    differences = statistic_differences(run, reference)
    accepted = (
        all(differences[name] <= MOMENT_TOLERANCE for name in MOMENT_NAMES)
        and all(
            differences[name] <= QUANTILE_TOLERANCE for name in QUANTILE_NAMES
        )
        and differences["p95_minus_p05"] <= SPREAD_TOLERANCE
        and all(differences[name] <= SIGN_TOLERANCE for name in SIGN_NAMES)
    )
    if same_points:
        accepted = accepted and same_point_differences(run, reference)[0] <= (
            POINT_WRMS_TOLERANCE
        )
    return accepted


def common_resolution(
    groups: Sequence[Sequence[Run]],
    candidates: Iterable[int],
    attribute: str,
    same_points: bool,
) -> int:
    """Return the smallest tested common level meeting every target."""

    for candidate in candidates:
        accepted = True
        for group in groups:
            matches = [run for run in group if getattr(run, attribute) == candidate]
            if not matches or not passes_tolerances(
                matches[0], group[-1], same_points=same_points
            ):
                accepted = False
                break
        if accepted:
            return candidate
    return max(candidates)


def _print_identity(run: Run) -> str:
    bottom = "-" if run.n_bottom is None else str(run.n_bottom)
    return (
        f"{run.case.mode:<11s} {run.case.bottom_kind:<13s} "
        f"{run.case.depth_ratio:4.1f} {bottom:>4s} {run.n_azimuth:4d}"
    )


def print_sequence(
    title: str,
    runs: Sequence[Run],
    same_points: bool,
    show_orders: bool = True,
) -> None:
    """Print focused geometry, statistic, and absolute-difference tables."""

    reference = runs[-1]
    print(f"\n{title}: {runs[0].case.label}")
    print("  performance")
    print(
        "  mode        kind            h/R   nb   naz   faces  pts "
        "time(s)    pts/s clear/R"
    )
    for run in runs:
        print(
            f"  {_print_identity(run)} {run.n_faces:7d} {run.n_points:4d} "
            f"{run.elapsed:7.3f} {run.points_per_second:8.1f} "
            f"{run.minimum_clearance:7.4f}"
        )

    print("  geometry and volume diagnostics")
    print(
        "  nb   naz       area      smooth V     profile V        mesh V  "
        "profile-smooth  mesh-profile"
    )
    for run in runs:
        bottom = "-" if run.n_bottom is None else str(run.n_bottom)
        print(
            f"  {bottom:>3s} {run.n_azimuth:5d} {run.surface_area:10.6f} "
            f"{run.smooth_volume:13.8f} {run.profile_volume:13.8f} "
            f"{run.mesh_volume:13.8f} {run.profile_smooth_error:+15.6e} "
            f"{run.mesh_profile_error:+13.6e}"
        )

    print("  x statistics: moments and extrema")
    print("  nb   naz          mean           std           rms      mean_abs           min           max")
    for run in runs:
        s = run.stats
        bottom = "-" if run.n_bottom is None else str(run.n_bottom)
        print(
            f"  {bottom:>3s} {run.n_azimuth:5d} {s.mean:+13.6e} {s.std:13.6e} "
            f"{s.rms:13.6e} {s.mean_abs:13.6e} {s.minimum:+13.6e} {s.maximum:+13.6e}"
        )

    print("  x statistics: empirical distribution")
    print("  nb   naz           p05           p50           p95       p95-p05     positive     negative")
    for run in runs:
        s = run.stats
        bottom = "-" if run.n_bottom is None else str(run.n_bottom)
        print(
            f"  {bottom:>3s} {run.n_azimuth:5d} {s.p05:+13.6e} {s.p50:+13.6e} "
            f"{s.p95:+13.6e} {s.p95_minus_p05:13.6e} "
            f"{s.positive_fraction:12.6f} {s.negative_fraction:12.6f}"
        )

    print("  absolute differences from finest: moments and extrema")
    print("  nb   naz         dmean          dstd          drms       dmeanabs          dmin          dmax")
    for run in runs:
        d = statistic_differences(run, reference)
        bottom = "-" if run.n_bottom is None else str(run.n_bottom)
        print(
            f"  {bottom:>3s} {run.n_azimuth:5d} {d['mean']:13.6e} {d['std']:13.6e} "
            f"{d['rms']:13.6e} {d['mean_abs']:13.6e} "
            f"{d['minimum']:13.6e} {d['maximum']:13.6e}"
        )

    print("  absolute differences from finest: empirical distribution")
    print("  nb   naz          dp05          dp50          dp95     d(p95-p05)    dpositive    dnegative  pass")
    for run in runs:
        d = statistic_differences(run, reference)
        bottom = "-" if run.n_bottom is None else str(run.n_bottom)
        print(
            f"  {bottom:>3s} {run.n_azimuth:5d} {d['p05']:13.6e} {d['p50']:13.6e} "
            f"{d['p95']:13.6e} {d['p95_minus_p05']:13.6e} "
            f"{d['positive_fraction']:12.6e} {d['negative_fraction']:12.6e} "
            f"{'yes' if passes_tolerances(run, reference, same_points) else 'no':>5s}"
        )

    if same_points:
        print("  same-point field differences from finest")
        print("    naz       weighted RMS delta x       maximum |delta x|")
        for run in runs:
            wrms, maximum = same_point_differences(run, reference)
            print(f"  {run.n_azimuth:5d} {wrms:26.6e} {maximum:23.6e}")

    if show_orders:
        print_observed_orders(runs, same_points)


def _ratio_order(
    coarse_error: float,
    fine_error: float,
    coarse_level: int,
    fine_level: int,
) -> tuple[float, float] | None:
    if coarse_error <= 0.0 or fine_error <= 0.0 or fine_error >= coarse_error:
        return None
    ratio = coarse_error / fine_error
    order = np.log(ratio) / np.log(fine_level / coarse_level)
    if not np.isfinite(order) or not 0.5 <= order <= 3.0:
        return None
    return ratio, float(order)


def print_observed_orders(runs: Sequence[Run], same_points: bool) -> None:
    """Report local ratios/orders only for decreasing continuous errors."""

    reference = runs[-1]
    use_bottom = runs[0].n_bottom != runs[-1].n_bottom
    label = "nb" if use_bottom else "naz"
    error_series: dict[str, list[float]] = {
        name: [statistic_differences(run, reference)[name] for run in runs]
        for name in MOMENT_NAMES
    }
    if use_bottom:
        error_series = {
            "profile/smooth": [abs(run.profile_smooth_error) for run in runs],
            **error_series,
        }
    else:
        error_series = {
            "mesh/profile": [abs(run.mesh_profile_error) for run in runs],
            **error_series,
        }
        if same_points:
            error_series["point-WRMS"] = [
                same_point_differences(run, reference)[0] for run in runs
            ]
    print(
        "  successive ratios and observed orders for continuous errors "
        "compatible with a meaningful power law"
    )
    print(f"  {label:>5s} metric              coarse/fine   order")
    previous = runs[0]
    for index, run in enumerate(runs[1:-1], start=1):
        coarse_level = previous.n_bottom if use_bottom else previous.n_azimuth
        fine_level = run.n_bottom if use_bottom else run.n_azimuth
        assert coarse_level is not None and fine_level is not None
        reported = False
        for metric, errors in error_series.items():
            result = _ratio_order(
                errors[index - 1], errors[index], coarse_level, fine_level
            )
            if result is not None:
                print(
                    f"  {fine_level:5d} {metric:<19s} "
                    f"{result[0]:11.3f} {result[1]:7.3f}"
                )
                reported = True
        if not reported:
            print(f"  {fine_level:5d} (no meaningful local orders)")
        previous = run


def find_run(runs: Sequence[Run], n_azimuth: int, n_bottom: int | None) -> Run:
    for run in runs:
        if run.n_azimuth == n_azimuth and run.n_bottom == n_bottom:
            return run
    raise ValueError("requested resolution was not tested")


def print_dense_cross_check(
    production_azimuth: int,
    reference_azimuth: int,
    production_bottom: int,
    reference_bottom: int,
) -> list[tuple[Run, Run]]:
    print("\nE. 576-POINT STUDY-RULE CROSS-CHECK")
    cases = (
        Case("fixed", "cone", 1.5),
        Case("fixed", "spherical_cap", 0.1),
        Case("fixed", "spherical_cap", 0.5),
        Case("fixed", "spherical_cap", 1.0),
        Case("equal", "spherical_cap", 0.1),
        Case("equal", "spherical_cap", 1.0),
    )
    comparisons = []
    print(
        "  case                         production(nb,naz) reference(nb,naz) "
        "prod(s) ref(s)   WRMS dx    max dx  max moment  max quantile  spread dx  max sign  pass"
    )
    for case in cases:
        if case.bottom_kind == "cone":
            production_nb = reference_nb = None
        else:
            production_nb = production_bottom
            reference_nb = reference_bottom
        production_geometry = make_geometry(case, production_nb or 64)
        reference_geometry = make_geometry(case, reference_nb or 64)
        production = run_mesh(
            case,
            production_geometry,
            make_quadrature(production_geometry, DENSE_RULE),
            production_azimuth,
            production_nb,
        )
        reference = run_mesh(
            case,
            reference_geometry,
            make_quadrature(reference_geometry, DENSE_RULE),
            reference_azimuth,
            reference_nb,
        )
        differences = statistic_differences(production, reference)
        same_profile = production_nb == reference_nb
        if same_profile:
            wrms, maximum = same_point_differences(production, reference)
        else:
            wrms = maximum = float("nan")
        passed = passes_tolerances(production, reference, same_profile)
        comparisons.append((production, reference))
        print(
            f"  {case.label:<28s} ({str(production_nb):>4s},{production_azimuth:3d}) "
            f"({str(reference_nb):>4s},{reference_azimuth:3d}) "
            f"{production.elapsed:7.3f} {reference.elapsed:6.3f} "
            f"{wrms:9.2e} {maximum:9.2e} "
            f"{max(differences[n] for n in MOMENT_NAMES):11.2e} "
            f"{max(differences[n] for n in QUANTILE_NAMES):12.2e} "
            f"{differences['p95_minus_p05']:10.2e} "
            f"{max(differences[n] for n in SIGN_NAMES):9.2e} "
            f"{'yes' if passed else 'no':>5s}"
        )
    print(
        "  NaN pointwise entries are intentional: changing n_bottom changes "
        "the target profile and observation points."
    )
    return comparisons


def main() -> None:
    print("REACTOR MESH-GEOMETRY CONVERGENCE (S6-E-A)")
    print("M=[0,0,1], R=1; values are dimensionless x_parallel.")
    print(
        "Primary rule: z_panels=8, z_order=2, radial_panels=8, "
        "radial_order=2 (256 points)."
    )
    print(
        "Absolute x differences govern acceptance because x=1/3-N_parallel "
        "can be small through cancellation."
    )
    print(
        "Targets: moments 2e-4; quantiles 1e-3; p95-p05 2e-3; "
        "sign fractions 0.01; same-point WRMS 5e-4."
    )

    print("\nA. FLAT/CONE n_azimuth CONVERGENCE")
    flat_cone_groups = []
    for case in FLAT_CONE_CASES:
        group = run_azimuth_sequence(case, n_bottom=None)
        flat_cone_groups.append(group)
        print_sequence("A", group, same_points=True)

    print("\nB. SPHERICAL-CAP n_azimuth CONVERGENCE (n_bottom=64)")
    cap_azimuth_groups = []
    for case in CAP_AZIMUTH_CASES:
        group = run_azimuth_sequence(case, n_bottom=64)
        cap_azimuth_groups.append(group)
        print_sequence("B", group, same_points=True)

    print("\nC. SPHERICAL-CAP n_bottom CONVERGENCE (n_azimuth=192)")
    cap_bottom_groups = []
    for case in CAP_BOTTOM_CASES:
        group = run_bottom_sequence(case)
        cap_bottom_groups.append(group)
        print_sequence("C", group, same_points=False)

    print("\nD. COMBINED SPHERICAL-CAP REFINEMENT")
    combined_groups = []
    for depth_ratio in (0.1, 0.5, 1.0):
        case = Case("fixed", "spherical_cap", depth_ratio)
        group = run_combined_sequence(case)
        combined_groups.append(group)
        print_sequence("D", group, same_points=False, show_orders=False)

    all_azimuth_groups = [*flat_cone_groups, *cap_azimuth_groups]
    production_azimuth = common_resolution(
        all_azimuth_groups,
        AZIMUTH_LEVELS,
        "n_azimuth",
        same_points=True,
    )
    reference_azimuth = AZIMUTH_LEVELS[-1]
    production_bottom = common_resolution(
        cap_bottom_groups,
        BOTTOM_LEVELS,
        "n_bottom",
        same_points=False,
    )
    reference_bottom = BOTTOM_LEVELS[-1]

    dense_comparisons = print_dense_cross_check(
        production_azimuth,
        reference_azimuth,
        production_bottom,
        reference_bottom,
    )

    azimuth_pass = all(
        passes_tolerances(
            next(run for run in group if run.n_azimuth == production_azimuth),
            group[-1],
            True,
        )
        for group in all_azimuth_groups
    )
    bottom_pass = all(
        passes_tolerances(
            next(run for run in group if run.n_bottom == production_bottom),
            group[-1],
            False,
        )
        for group in cap_bottom_groups
    )
    dense_cap_pass = all(
        passes_tolerances(production, reference, production.n_bottom == reference.n_bottom)
        for production, reference in dense_comparisons
        if production.case.bottom_kind == "spherical_cap"
    )
    flat_time = next(
        run.elapsed
        for run in flat_cone_groups[0]
        if run.n_azimuth == production_azimuth
    )
    cone_times = [
        next(run.elapsed for run in group if run.n_azimuth == production_azimuth)
        for group in flat_cone_groups[1:]
    ]
    cap_production_faces = len(
        triangulated_surface_of_revolution(
            make_geometry(
                Case("fixed", "spherical_cap", 1.0), production_bottom
            ).target_profile,
            n_azimuth=production_azimuth,
        ).faces
    )
    cap_seconds_per_face = []
    for group in cap_azimuth_groups:
        production_run = next(
            run for run in group if run.n_azimuth == production_azimuth
        )
        cap_seconds_per_face.append(
            production_run.elapsed / production_run.n_faces
        )
    estimated_cap_time = (
        float(np.median(cap_seconds_per_face)) * cap_production_faces
    )
    estimated_cone_time = float(np.median(cone_times))
    estimated_sweep_time = (
        flat_time + 10 * estimated_cone_time + 8 * estimated_cap_time
    )

    print("\nF. FINAL RECOMMENDATIONS")
    print(f"  n_azimuth_production = {production_azimuth}")
    print(f"  n_azimuth_reference  = {reference_azimuth}")
    print(f"  n_bottom_production  = {production_bottom}")
    print(f"  n_bottom_reference   = {reference_bottom}")
    print(f"  calibrated cone domain:          {CALIBRATED_CONE_DOMAIN}")
    print(f"  calibrated spherical-cap domain: {CALIBRATED_CAP_DOMAIN}")
    print(f"  all primary n_azimuth cases meet targets: {'yes' if azimuth_pass else 'no'}")
    print(f"  all primary n_bottom cases meet targets:  {'yes' if bottom_pass else 'no'}")
    print(
        "  all 576-point combined cap checks meet targets: "
        f"{'yes' if dense_cap_pass else 'no'}"
    )
    print(
        f"  measured flat time at the production mesh: {flat_time:.3f} s; "
        f"median cone time: {estimated_cone_time:.3f} s"
    )
    print(
        f"  estimated cap time at (n_bottom,n_azimuth)="
        f"({production_bottom},{production_azimuth}): {estimated_cap_time:.3f} s "
        f"({cap_production_faces} faces, scaled from measured cap face rates)"
    )
    print(
        f"  illustrative 19-geometry later sweep estimate: "
        f"{estimated_sweep_time:.1f} s "
        f"(1 flat + 10 cones + 8 caps at 256 points); actual cost depends "
        "on the eventual S6-E-B rule and sweep size."
    )
    print(
        "  These recommendations concern mesh geometry only. Volume/distribution "
        "sampling remains to be calibrated separately in S6-E-B."
    )
    print(
        "  Materially deeper cones require additional mesh calibration; the "
        "settings are not asserted outside the calibrated domains."
    )
    print("  No physical geometry ranking has been performed.")


if __name__ == "__main__":
    main()
