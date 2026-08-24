"""Calibrate volume/distribution sampling for later reactor studies (S6-E-B).

The production surface mesh and analytical triangle solver are fixed here.
Only the axisymmetric volume-quadrature controls change.  Different rules
have different observation points, so convergence is assessed exclusively
through volume-weighted ``x_parallel`` statistics, never pointwise fields.

This complete scientific study is intentionally too expensive for the unit
test suite.  It performs no physical comparison or reactor-shape ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, Sequence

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


RADIUS = 1.0
FIXED_TOTAL_HEIGHT = 2.0
EQUAL_TARGET_VOLUME = 2.0 * np.pi
MAGNETIZATION = np.array([0.0, 0.0, 1.0])

PRODUCTION_N_AZIMUTH = 96
PRODUCTION_N_BOTTOM = 16
REFERENCE_N_AZIMUTH = 256
REFERENCE_N_BOTTOM = 96

PANEL_LEVELS = (4, 6, 8, 12, 16, 24, 32, 48, 64)
ONE_DIRECTION_LEVELS = (8, 12, 16, 24, 32, 48, 64)
FINAL_PRODUCTION_RULE = (64, 2, 24, 2)
PRIMARY_REFERENCE_RULE = (64, 2, 64, 2)
PREVIOUS_PRODUCTION_RULE = (48, 2, 24, 2)
PREVIOUS_REFERENCE_RULE = (48, 2, 48, 2)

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
    "zero_fraction",
)

REQUIRED = dict(moment=2.0e-4, quantile=1.0e-3, spread=2.0e-3, sign=1.0e-2)
PREFERRED = dict(moment=1.0e-4, quantile=5.0e-4, spread=1.0e-3, sign=5.0e-3)
MESH_MOMENT_ERROR_CONTEXT = 1.72e-4

Rule = tuple[int, int, int, int]


@dataclass(frozen=True)
class Case:
    """One intended smooth geometry, identified without implying a ranking."""

    mode: str
    bottom_kind: str
    depth_ratio: float

    @property
    def label(self) -> str:
        return f"{self.mode}/{self.bottom_kind}/hR={self.depth_ratio:g}"

    @property
    def is_cap(self) -> bool:
        return self.bottom_kind == "spherical_cap"


@dataclass(frozen=True)
class Run:
    """Statistics and diagnostics for one mesh and sampling rule."""

    case: Case
    rule: Rule
    n_azimuth: int
    n_bottom: int | None
    n_points: int
    quadrature_volume: float
    target_profile_volume: float
    smooth_volume: float
    relative_volume_error: float
    minimum_clearance: float
    normalized_minimum_clearance: float
    elapsed: float
    stats: WeightedScalarStatistics


FIXED_CASES = (
    Case("fixed", "flat", 0.0),
    Case("fixed", "cone", 0.5),
    Case("fixed", "cone", 0.7),
    Case("fixed", "cone", 1.5),
    Case("fixed", "spherical_cap", 0.1),
    Case("fixed", "spherical_cap", 0.5),
    Case("fixed", "spherical_cap", 1.0),
)
EQUAL_CASES = (
    Case("equal", "cone", 1.1),
    Case("equal", "cone", 1.5),
    Case("equal", "spherical_cap", 0.1),
    Case("equal", "spherical_cap", 1.0),
)
REPRESENTATIVE_CASES = (*FIXED_CASES, *EQUAL_CASES)
DIFFICULT_CASES = (
    Case("fixed", "cone", 0.7),
    Case("fixed", "spherical_cap", 1.0),
    Case("equal", "spherical_cap", 1.0),
)
DIRECTIONAL_CASES = (
    Case("fixed", "cone", 0.7),
    Case("fixed", "spherical_cap", 0.1),
    Case("fixed", "spherical_cap", 1.0),
    Case("equal", "spherical_cap", 1.0),
)
CHALLENGE_CASES = (
    Case("fixed", "cone", 0.7),
    Case("fixed", "spherical_cap", 0.1),
    Case("fixed", "spherical_cap", 1.0),
    Case("equal", "spherical_cap", 1.0),
)


def make_geometry(case: Case, n_bottom: int) -> AxisymmetricReactorGeometry:
    """Build a comparison geometry without numerical renormalization."""

    kwargs = dict(
        bottom_kind=case.bottom_kind,
        radius=RADIUS,
        bottom_depth=case.depth_ratio * RADIUS,
        n_bottom=n_bottom,
    )
    if case.mode == "fixed":
        return fixed_envelope_reactor_geometry(
            **kwargs, total_height=FIXED_TOTAL_HEIGHT
        )
    return equal_volume_reactor_geometry(
        **kwargs, target_volume=EQUAL_TARGET_VOLUME
    )


def rule_text(rule: Rule) -> str:
    return "/".join(str(value) for value in rule)


def differences(run: Run, reference: Run) -> dict[str, float]:
    """Return statistic differences only; sample points need not coincide."""

    return {
        name: abs(getattr(run.stats, name) - getattr(reference.stats, name))
        for name in COMPLETE_NAMES
    }


def difference_summary(run: Run, reference: Run) -> tuple[float, float, float, float]:
    delta = differences(run, reference)
    return (
        max(delta[name] for name in MOMENT_NAMES),
        max(delta[name] for name in QUANTILE_NAMES),
        delta["p95_minus_p05"],
        max(delta[name] for name in SIGN_NAMES),
    )


def passes(run: Run, reference: Run, targets: dict[str, float]) -> bool:
    moment, quantile, spread, sign = difference_summary(run, reference)
    return (
        moment <= targets["moment"]
        and quantile <= targets["quantile"]
        and spread <= targets["spread"]
        and sign <= targets["sign"]
    )


class Study:
    """Evaluate and cache sampling rules on explicitly fixed meshes."""

    def __init__(self) -> None:
        self._geometry_cache: dict[tuple[Case, int], AxisymmetricReactorGeometry] = {}
        self._solver_cache: dict[tuple[Case, int, int], AnalyticTriangleSolver] = {}
        self.runs: dict[tuple[Case, Rule, int, int], Run] = {}

    def run(
        self,
        case: Case,
        rule: Rule,
        *,
        n_azimuth: int = PRODUCTION_N_AZIMUTH,
        n_bottom: int = PRODUCTION_N_BOTTOM,
    ) -> Run:
        key = (case, rule, n_azimuth, n_bottom)
        if key in self.runs:
            return self.runs[key]

        geometry_key = (case, n_bottom)
        geometry = self._geometry_cache.get(geometry_key)
        if geometry is None:
            geometry = make_geometry(case, n_bottom)
            self._geometry_cache[geometry_key] = geometry

        solver_key = (case, n_bottom, n_azimuth)
        solver = self._solver_cache.get(solver_key)
        if solver is None:
            mesh = triangulated_surface_of_revolution(
                geometry.target_profile, n_azimuth=n_azimuth
            )
            solver = AnalyticTriangleSolver(mesh)
            self._solver_cache[solver_key] = solver

        z_panels, z_order, radial_panels, radial_order = rule
        quadrature = axisymmetric_volume_quadrature(
            geometry.target_profile,
            z_panels=z_panels,
            z_order=z_order,
            radial_panels=radial_panels,
            radial_order=radial_order,
        )
        started = perf_counter()
        sample = evaluate_axisymmetric_volume_field(
            solver, quadrature, MAGNETIZATION
        )
        stats = axisymmetric_volume_statistics(sample, "x_parallel")
        elapsed = perf_counter() - started
        result = Run(
            case=case,
            rule=rule,
            n_azimuth=n_azimuth,
            n_bottom=n_bottom if case.is_cap else None,
            n_points=quadrature.n_points,
            quadrature_volume=quadrature.volume,
            target_profile_volume=geometry.target_profile_volume,
            smooth_volume=geometry.smooth_volume,
            relative_volume_error=quadrature.relative_volume_error,
            minimum_clearance=quadrature.minimum_target_boundary_clearance,
            normalized_minimum_clearance=(
                quadrature.normalized_minimum_target_boundary_clearance
            ),
            elapsed=elapsed,
            stats=stats,
        )
        self.runs[key] = result
        return result


def print_run_details(run: Run, reference: Run) -> None:
    delta = differences(run, reference)
    s = run.stats
    print(
        f"    {rule_text(run.rule):>11s} {run.n_points:6d} {run.elapsed:7.3f} "
        f"{run.quadrature_volume:10.6f} {run.relative_volume_error:+9.2e} "
        f"{run.minimum_clearance:9.2e} {run.normalized_minimum_clearance:9.2e} "
        f"{s.mean:+10.3e} {s.std:9.3e} {s.rms:9.3e} {s.mean_abs:9.3e}"
    )
    print(
        f"      range [{s.minimum:+.3e}, {s.maximum:+.3e}]  "
        f"p05/p50/p95 {s.p05:+.3e} {s.p50:+.3e} {s.p95:+.3e}  "
        f"spread {s.p95_minus_p05:.3e}"
    )
    print(
        f"      sign +/−/0 {s.positive_fraction:.6f} "
        f"{s.negative_fraction:.6f} {s.zero_fraction:.6f}; "
        f"max d(moment/quantile/spread/sign) "
        f"{max(delta[n] for n in MOMENT_NAMES):.2e}/"
        f"{max(delta[n] for n in QUANTILE_NAMES):.2e}/"
        f"{delta['p95_minus_p05']:.2e}/"
        f"{max(delta[n] for n in SIGN_NAMES):.2e}"
    )


def print_compact_comparison(run: Run, reference: Run) -> None:
    moment, quantile, spread, sign = difference_summary(run, reference)
    print(
        f"    {rule_text(run.rule):>11s} {run.n_points:6d} {run.elapsed:7.3f} "
        f"{run.quadrature_volume:10.6f} {run.relative_volume_error:+9.2e} "
        f"{run.minimum_clearance:9.2e} {run.normalized_minimum_clearance:9.2e} "
        f"{moment:11.2e} {quantile:12.2e} {spread:10.2e} {sign:9.2e} "
        f"{'yes' if passes(run, reference, REQUIRED) else 'no':>5s} "
        f"{'yes' if passes(run, reference, PREFERRED) else 'no':>5s}"
    )


def section_a(study: Study) -> dict[Case, list[Run]]:
    print("\nA. ISOTROPIC ORDER-2 PANEL CONVERGENCE")
    groups: dict[Case, list[Run]] = {}
    for case in REPRESENTATIVE_CASES:
        runs = [study.run(case, (level, 2, level, 2)) for level in PANEL_LEVELS]
        groups[case] = runs
        reference = runs[-1]
        print(f"\n  {case.label}")
        if case.is_cap:
            print(
                f"    smooth V={reference.smooth_volume:.9f}; "
                f"target-profile V={reference.target_profile_volume:.9f}"
            )
        else:
            print(f"    target-profile V={reference.target_profile_volume:.9f}")
        print(
            "           rule    pts time(s)     quad V     dV/V     clear   clear/R"
            "       mean       std       rms  mean_abs"
        )
        for run in runs:
            print_run_details(run, reference)
    return groups


def section_b(groups: dict[Case, list[Run]]) -> None:
    print("\nB. NON-COMMENSURATE CONE DIAGNOSTICS")
    print("  Direct differences are from 64/2/64/2; extrema remain diagnostic only.")
    for case in (Case("fixed", "cone", 0.7), Case("equal", "cone", 1.1)):
        print(f"\n  {case.label}")
        print(
            "           rule    pts      dV/V  max moment  max quantile  "
            "spread dx  max sign"
        )
        reference = groups[case][-1]
        for run in groups[case]:
            moment, quantile, spread, sign = difference_summary(run, reference)
            print(
                f"    {rule_text(run.rule):>11s} {run.n_points:6d} "
                f"{run.relative_volume_error:+10.2e} {moment:11.2e} "
                f"{quantile:12.2e} {spread:10.2e} {sign:9.2e}"
            )


def print_directional(study: Study, axial: bool) -> dict[Case, list[Run]]:
    title = "C. AXIAL-ONLY CONVERGENCE" if axial else "D. RADIAL-ONLY CONVERGENCE"
    print(f"\n{title}")
    groups = {}
    for case in DIRECTIONAL_CASES:
        if axial:
            rules = [(level, 2, 64, 2) for level in ONE_DIRECTION_LEVELS]
        else:
            rules = [(64, 2, level, 2) for level in ONE_DIRECTION_LEVELS]
        runs = [study.run(case, rule) for rule in rules]
        groups[case] = runs
        reference = study.run(case, PRIMARY_REFERENCE_RULE)
        print(f"\n  {case.label}")
        print(
            "           rule    pts time(s)     quad V     dV/V     clear   "
            "clear/R  max moment  max quantile  spread dx  max sign   req  pref"
        )
        for run in runs:
            print_compact_comparison(run, reference)
    return groups


def section_e(study: Study) -> dict[Case, list[Run]]:
    print("\nE. SAME-NODE-COUNT ORDER COMPARISON")
    rule_groups = (
        ((16, 2, 16, 2), (8, 4, 8, 4)),
        ((24, 2, 24, 2), (16, 3, 16, 3)),
        ((48, 2, 48, 2), (32, 3, 32, 3), (24, 4, 24, 4)),
    )
    results = {}
    for case in DIFFICULT_CASES:
        reference = study.run(case, PRIMARY_REFERENCE_RULE)
        runs = []
        print(f"\n  {case.label}; direct differences from 64/2/64/2")
        print(
            "           rule    pts time(s)     quad V     dV/V     clear   "
            "clear/R  max moment  max quantile  spread dx  max sign   req  pref"
        )
        for group in rule_groups:
            for rule in group:
                run = study.run(case, rule)
                runs.append(run)
                print_compact_comparison(run, reference)
            print("      -- equal total nodes per coordinate --")
        results[case] = runs
    print(
        "\n  Order decision: no higher order consistently improves moments, "
        "empirical quantiles, spread, and sign fractions at fixed node count."
    )
    print(
        "  Order 2 remains preferred because the more-panel structure is robust "
        "at profile knots and performs competitively on every distribution metric."
    )
    return results


def section_f(study: Study) -> list[tuple[Run, Run]]:
    print("\nF. PREVIOUS 48-PANEL REFERENCE CHALLENGE")
    print("  Statistics only: 48- and 64-panel rules use different points.")
    print(
        "  case                              p48   p64 t48(s) t64(s) "
        "     V48      V64  dV48/V  dV64/V clear48/R clear64/R  "
        "max moment  max quantile  spread dx  max sign   req  pref"
    )
    comparisons = []
    for case in CHALLENGE_CASES:
        finite_reference = study.run(case, PREVIOUS_REFERENCE_RULE)
        challenge = study.run(case, PRIMARY_REFERENCE_RULE)
        comparisons.append((finite_reference, challenge))
        moment, quantile, spread, sign = difference_summary(
            finite_reference, challenge
        )
        print(
            f"  {case.label:<34s} {finite_reference.n_points:5d} "
            f"{challenge.n_points:5d} {finite_reference.elapsed:6.2f} "
            f"{challenge.elapsed:6.2f} {finite_reference.quadrature_volume:8.5f} "
            f"{challenge.quadrature_volume:8.5f} "
            f"{finite_reference.relative_volume_error:+8.1e} "
            f"{challenge.relative_volume_error:+8.1e} "
            f"{finite_reference.normalized_minimum_clearance:9.1e} "
            f"{challenge.normalized_minimum_clearance:9.1e} "
            f"{moment:11.2e} {quantile:12.2e} "
            f"{spread:10.2e} {sign:9.2e} "
            f"{'yes' if passes(finite_reference, challenge, REQUIRED) else 'no':>5s} "
            f"{'yes' if passes(finite_reference, challenge, PREFERRED) else 'no':>5s}"
        )
    print(
        "  Independent 32/3 and 24/4 same-node structures are reported in E; "
        "their close high-level statistical agreement supports, but does not "
        "make identical, the finite-reference evidence."
    )
    return comparisons


def _moment_estimate(runs: Sequence[Run], name: str) -> tuple[float, float] | None:
    """Use the 12/24/48 sequence only when a credible power law is visible."""

    selected = {run.rule[0]: getattr(run.stats, name) for run in runs}
    coarse, middle, fine = selected[12], selected[24], selected[48]
    first = coarse - middle
    second = middle - fine
    if first == 0.0 or second == 0.0 or first * second <= 0.0:
        return None
    ratio = abs(first / second)
    order = float(np.log2(ratio))
    if not 0.5 <= order <= 6.0:
        return None
    correction = (fine - middle) / (2.0**order - 1.0)
    return order, correction


def print_moment_estimates(groups: dict[Case, list[Run]]) -> float:
    print(
        "\n  Moment extrapolation diagnostic "
        "(12/24/48 only; oscillatory series omitted)"
    )
    print(
        "  case                              metric        order   "
        "estimated |48-to-limit|"
    )
    corrections = []
    for case, runs in groups.items():
        for name in MOMENT_NAMES:
            estimate = _moment_estimate(runs, name)
            if estimate is not None:
                order, correction = estimate
                corrections.append(abs(correction))
                print(
                    f"  {case.label:<34s} {name:<10s} {order:8.3f} "
                    f"{abs(correction):23.3e}"
                )
    if not corrections:
        print("  No series supported a credible Richardson-like estimate.")
        return float("nan")
    return max(corrections)


def choose_production_rule(study: Study) -> tuple[Rule, bool, bool]:
    selected = FINAL_PRODUCTION_RULE
    required = all(
        passes(
            study.run(case, selected),
            study.run(case, PRIMARY_REFERENCE_RULE),
            REQUIRED,
        )
        for case in REPRESENTATIVE_CASES
    )
    preferred = all(
        passes(
            study.run(case, selected),
            study.run(case, PRIMARY_REFERENCE_RULE),
            PREFERRED,
        )
        for case in REPRESENTATIVE_CASES
    )
    return selected, required, preferred


def section_g(study: Study) -> tuple[Rule, bool, bool]:
    print("\nG. FINAL PRODUCTION / PRACTICAL-REFERENCE COMPARISON")
    for case in REPRESENTATIVE_CASES:
        reference = study.run(case, PRIMARY_REFERENCE_RULE)
        print(f"\n  {case.label}; reference={rule_text(PRIMARY_REFERENCE_RULE)}")
        print(
            "           rule    pts time(s)     quad V     dV/V     clear   "
            "clear/R  max moment  max quantile  spread dx  max sign   req  pref"
        )
        print_compact_comparison(study.run(case, FINAL_PRODUCTION_RULE), reference)
    selected, required_pass, preferred_pass = choose_production_rule(study)
    print(
        f"\n  Frozen common production rule: {rule_text(selected)} "
        f"(REQUIRED={'yes' if required_pass else 'no'}, "
        f"PREFERRED={'yes' if preferred_pass else 'no'})."
    )
    return selected, required_pass, preferred_pass


def section_h(study: Study) -> list[tuple[Run, Run]]:
    print("\nH. EXISTING HIGH-MESH SAMPLING CROSS-CHECK")
    print(
        "  Historical check only: this used the earlier 48/2/24/2 production "
        "rule and 48/2/48/2 finite reference, not the frozen 64-panel rules."
    )
    cases = (
        Case("fixed", "cone", 1.5),
        Case("fixed", "spherical_cap", 1.0),
    )
    print(
        "  case                              production vs reference   "
        "prod(s) ref(s)  max moment  max quantile  spread dx  max sign   req  pref"
    )
    comparisons = []
    for case in cases:
        n_bottom = REFERENCE_N_BOTTOM if case.is_cap else PRODUCTION_N_BOTTOM
        production = study.run(
            case,
            PREVIOUS_PRODUCTION_RULE,
            n_azimuth=REFERENCE_N_AZIMUTH,
            n_bottom=n_bottom,
        )
        reference = study.run(
            case,
            PREVIOUS_REFERENCE_RULE,
            n_azimuth=REFERENCE_N_AZIMUTH,
            n_bottom=n_bottom,
        )
        comparisons.append((production, reference))
        moment, quantile, spread, sign = difference_summary(production, reference)
        print(
            f"  {case.label:<34s} {rule_text(PREVIOUS_PRODUCTION_RULE):>11s} vs "
            f"{rule_text(PREVIOUS_REFERENCE_RULE):<11s} "
            f"{production.elapsed:7.2f} {reference.elapsed:6.2f} "
            f"{moment:11.2e} "
            f"{quantile:12.2e} {spread:10.2e} {sign:9.2e} "
            f"{'yes' if passes(production, reference, REQUIRED) else 'no':>5s} "
            f"{'yes' if passes(production, reference, PREFERRED) else 'no':>5s}"
        )
        print(
            "    diagnostics: prod/ref points="
            f"{production.n_points}/{reference.n_points}; "
            f"times={production.elapsed:.2f}/{reference.elapsed:.2f} s; "
            f"quadrature V={production.quadrature_volume:.9f}/"
            f"{reference.quadrature_volume:.9f}; target V="
            f"{production.target_profile_volume:.9f}; smooth V="
            f"{production.smooth_volume:.9f}; dV/V="
            f"{production.relative_volume_error:+.2e}/"
            f"{reference.relative_volume_error:+.2e}; clear/R="
            f"{production.normalized_minimum_clearance:.2e}/"
            f"{reference.normalized_minimum_clearance:.2e}"
        )
    return comparisons


def max_summary(
    comparisons: Iterable[tuple[Run, Run]],
) -> tuple[float, float, float, float]:
    summaries = [difference_summary(run, reference) for run, reference in comparisons]
    return tuple(max(values) for values in zip(*summaries, strict=True))


def section_i(
    study: Study,
    production_rule: Rule,
    production_required: bool,
    production_preferred: bool,
    reference_comparisons: Sequence[tuple[Run, Run]],
    high_mesh_comparisons: Sequence[tuple[Run, Run]],
    estimated_reference_moment_error: float,
) -> None:
    print("\nI. FINAL RECOMMENDATIONS")
    reference_required = all(
        passes(run, reference, REQUIRED) for run, reference in reference_comparisons
    )
    reference_preferred = all(
        passes(run, reference, PREFERRED) for run, reference in reference_comparisons
    )
    high_mesh_required = all(
        passes(run, reference, REQUIRED) for run, reference in high_mesh_comparisons
    )
    sampling_comparisons = [
        (
            study.run(case, production_rule),
            study.run(case, PRIMARY_REFERENCE_RULE),
        )
        for case in REPRESENTATIVE_CASES
    ]
    sampling_maxima = max_summary(sampling_comparisons)
    observed_sampling_moment = sampling_maxima[0]
    reference_maxima = max_summary(reference_comparisons)
    preceding_reference_increment = reference_maxima[0]
    if np.isfinite(estimated_reference_moment_error):
        preceding_reference_increment = max(
            preceding_reference_increment, estimated_reference_moment_error
        )
    sampling_diagnostic = observed_sampling_moment + preceding_reference_increment
    combined_diagnostic = MESH_MOMENT_ERROR_CONTEXT + sampling_diagnostic

    production_runs = [
        study.run(case, production_rule) for case in REPRESENTATIVE_CASES
    ]
    flat_cone_times = [run.elapsed for run in production_runs if not run.case.is_cap]
    cap_times = [run.elapsed for run in production_runs if run.case.is_cap]
    flat_cone_per_geometry = float(np.median(flat_cone_times))
    cap_per_geometry = float(np.median(cap_times))
    minimum_clearance = min(
        run.normalized_minimum_clearance for run in study.runs.values()
    )

    z_panels, z_order, radial_panels, radial_order = production_rule
    rz_panels, rz_order, rr_panels, rr_order = PRIMARY_REFERENCE_RULE
    print(f"  z_panels_production      = {z_panels}")
    print(f"  z_order_production       = {z_order}")
    print(f"  radial_panels_production = {radial_panels}")
    print(f"  radial_order_production  = {radial_order}")
    print(f"  z_panels_reference       = {rz_panels}")
    print(f"  z_order_reference        = {rz_order}")
    print(f"  radial_panels_reference  = {rr_panels}")
    print(f"  radial_order_reference   = {rr_order}")
    print(f"  production n_points      = {np.prod(production_rule)}")
    print(f"  reference n_points       = {np.prod(PRIMARY_REFERENCE_RULE)}")
    print(
        "  all final production/reference representative cases meet REQUIRED: "
        f"{'yes' if production_required else 'no'}"
    )
    print(
        "  all final production/reference representative cases meet PREFERRED: "
        f"{'yes' if production_preferred else 'no'}"
    )
    print(
        "  previous 48/2/48/2 reference passed its 64/2/64/2 REQUIRED "
        f"challenge: {'yes' if reference_required else 'no'}"
    )
    print(
        "  previous 48/2/48/2 reference challenge met PREFERRED targets: "
        f"{'yes' if reference_preferred else 'no'}"
    )
    print(
        "  earlier-rule high-mesh sampling cross-check passed REQUIRED: "
        f"{'yes' if high_mesh_required else 'no'}"
    )
    print("  calibrated cone domain:")
    print("    0 <= h/R <= 1.5")
    print("  calibrated spherical-cap domain:")
    print("    0 < h/R <= 1.0")
    print(
        "  worst representative production/reference differences "
        "(moment/quantile/spread/sign): "
        f"{sampling_maxima[0]:.3e}/{sampling_maxima[1]:.3e}/"
        f"{sampling_maxima[2]:.3e}/{sampling_maxima[3]:.3e}"
    )
    print(
        "  worst previous 48/2/48/2 versus final 64/2/64/2 finite-reference "
        "increments "
        "(moment/quantile/spread/sign): "
        f"{reference_maxima[0]:.3e}/{reference_maxima[1]:.3e}/"
        f"{reference_maxima[2]:.3e}/{reference_maxima[3]:.3e}"
    )
    if np.isfinite(estimated_reference_moment_error):
        print(
            "  largest credible Richardson-like 12/24/48 moment diagnostic: "
            f"{estimated_reference_moment_error:.3e}"
        )
    print(
        "  final production-to-finite-reference moment difference plus preceding "
        f"48-to-64 increment: {sampling_diagnostic:.3e}"
    )
    print(
        f"  separate mesh moment context: {MESH_MOMENT_ERROR_CONTEXT:.3e}; "
        f"conservative mesh-plus-sampling diagnostic: {combined_diagnostic:.3e}"
    )
    print(
        f"  minimum normalized target clearance observed: {minimum_clearance:.3e} "
        f"({minimum_clearance / np.finfo(float).eps:.3e} machine epsilons)"
    )
    print(
        f"  median production flat/cone time: {flat_cone_per_geometry:.3f} s; "
        f"illustrative 20-geometry all-flat/cone sweep: "
        f"{20.0 * flat_cone_per_geometry:.1f} s"
    )
    print(
        f"  median production cap time: {cap_per_geometry:.3f} s; "
        f"illustrative 20-geometry all-cap sweep: {20.0 * cap_per_geometry:.1f} s"
    )
    print(
        "  The finite-resolution and combined diagnostics are not rigorous error "
        "bounds or measured infinite-resolution errors."
    )
    print(
        "  Mesh and sampling errors are distinct and are not assumed to share a sign."
    )
    print(
        "  Quantiles and sign fractions were compared directly; "
        "no power law was fitted."
    )
    print("  No physical ranking performed.")


def main() -> None:
    print("REACTOR VOLUME / DISTRIBUTION SAMPLING CONVERGENCE (S6-E-B)")
    print("M=[0,0,1], R=1; quantity=x_parallel=1/3-N_parallel.")
    print(
        "Frozen production mesh: n_azimuth=96; spherical-cap n_bottom=16. "
        "Solver=AnalyticTriangleSolver."
    )
    print(
        "Required targets: moments 2e-4; quantiles 1e-3; spread 2e-3; "
        "sign fractions 0.01."
    )
    print(
        "Preferred targets: moments 1e-4; quantiles 5e-4; spread 1e-3; "
        "sign fractions 0.005."
    )
    print("Sampling rules change points: every comparison below is statistical only.")

    study = Study()
    isotropic_groups = section_a(study)
    section_b(isotropic_groups)
    print_directional(study, axial=True)
    print_directional(study, axial=False)
    section_e(study)
    reference_comparisons = section_f(study)
    estimated_reference_moment_error = print_moment_estimates(isotropic_groups)
    production_rule, production_required, production_preferred = section_g(study)
    high_mesh_comparisons = section_h(study)
    section_i(
        study,
        production_rule,
        production_required,
        production_preferred,
        reference_comparisons,
        high_mesh_comparisons,
        estimated_reference_moment_error,
    )


if __name__ == "__main__":
    main()
