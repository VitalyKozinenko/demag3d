"""S7-A/B/C1 study of partial fills in an axisymmetric reactor STL.

The STL is treated as the source geometry in millimetres.  Horizontal
triangle-plane sections are reduced to area-equivalent radii, then a smooth
surface of revolution in SI units is used for every magnetic calculation.
Only the liquid below each flat free surface is magnetized.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from demag3d import (
    axisymmetric_grid_from_profile,
    axisymmetric_volume_quadrature,
    axisymmetric_volume_statistics,
    evaluate_axisymmetric_field_map,
    evaluate_axisymmetric_volume_field,
    prepare_axisymmetric_scalar_map,
    target_profile_volume,
    weighted_cdf,
)
from demag3d.geometry import TriangleMesh, triangulated_surface_of_revolution
from demag3d.solvers import AnalyticTriangleSolver


DEFAULT_OUTPUT_DIR = Path("work/reports/s7_actual_reactor")
DEFAULT_TREND_VOLUMES_ML = tuple(np.arange(0.5, 5.0 + 0.25, 0.5))
DEFAULT_MAP_VOLUMES_ML = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
PROFILE_SUBDIVISIONS = 4
REFERENCE_PROFILE_SUBDIVISIONS = 16
N_AZIMUTH = 96
REFERENCE_N_AZIMUTH = 256
Z_PANELS = 64
REFERENCE_Z_PANELS = 128
Z_ORDER = 2
RADIAL_PANELS = 24
RADIAL_ORDER = 2
MAP_SPACING_MM = 0.25
MAP_BOUNDARY_MARGIN_MM = 0.05
MAGNETIZATION = np.array([0.0, 0.0, 1.0])
SOLVER_NAME = "AnalyticTriangleSolver"
PROFILE_EXTRACTION_METHOD = (
    "horizontal triangle-plane section area A(z), converted with r=sqrt(A/pi)"
)
CDF_VOLUMES_ML = (0.5, 2.0, 5.0)
PNG_DPI = 220

MOMENT_METRICS = ("mean", "std", "rms", "mean_abs")
QUANTILE_METRICS = ("p05", "p50", "p95")
GUARD_METRICS = MOMENT_METRICS + QUANTILE_METRICS + (
    "p95_minus_p05",
    "positive_fraction",
    "negative_fraction",
)
GUARD_TOLERANCES = {
    **{name: 2.0e-4 for name in MOMENT_METRICS},
    **{name: 1.0e-3 for name in QUANTILE_METRICS},
    "p95_minus_p05": 2.0e-3,
    "positive_fraction": 1.0e-2,
    "negative_fraction": 1.0e-2,
}


@dataclass(frozen=True)
class STLMesh:
    path: Path
    triangles_mm: NDArray[np.float64]
    vertices_mm: NDArray[np.float64]
    faces: NDArray[np.int64]
    file_format: str


@dataclass(frozen=True)
class STLDiagnostics:
    vertex_count: int
    face_count: int
    watertight: bool
    bounds_mm: list[list[float]]
    extents_mm: list[float]
    signed_volume_mm3: float
    volume_mm3: float
    volume_ml: float
    center_of_mass_mm: list[float]
    symmetry_axis_index: int
    symmetry_axis_name: str
    transverse_center_mm: list[float]
    transverse_extent_mismatch: float
    maximum_section_extent_mismatch: float


@dataclass(frozen=True)
class ProfileGuard:
    production_nodes: int
    reference_nodes: int
    production_volume_mm3: float
    reference_volume_mm3: float
    relative_volume_difference: float
    fill_height_differences_mm: dict[str, float]
    radius_differences_mm: dict[str, float]
    checkpoint_max_radius_difference_mm: float
    lower_region_reference_knot_max_radius_difference_mm: float
    lower_region_reference_knot_max_radius_difference_z_mm: float


@dataclass(frozen=True)
class SurfaceMeshCounts:
    wall_triangles: int
    bottom_triangles: int
    free_surface_triangles: int
    total_surface_triangles: int


@dataclass(frozen=True)
class Calculation:
    fill_volume_ml: float
    fill_height_m: float
    profile_m: NDArray[np.float64]
    sample: object
    statistics: object
    surface_mesh_counts: SurfaceMeshCounts
    n_azimuth: int
    z_panels: int
    runtime_seconds: float


@dataclass(frozen=True)
class MapCalculation:
    calculation: Calculation
    horizontal_m: NDArray[np.float64]
    z_m: NDArray[np.float64]
    x_parallel: NDArray[np.float64]
    inside_liquid_mask: NDArray[np.bool_]
    valid_mask: NDArray[np.bool_]
    runtime_seconds: float
    npz_path: Path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stl", type=Path, required=True, help="closed inner-volume STL in millimetres")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fill-volumes-ml",
        type=float,
        nargs="+",
        default=list(DEFAULT_TREND_VOLUMES_ML),
        help="bulk-trend volumes (default: 0.5, 1.0, ..., 5.0 mL)",
    )
    return parser.parse_args()


def load_stl(path: Path) -> STLMesh:
    """Load a binary or ASCII triangle STL without an external dependency."""

    resolved = path.expanduser().resolve()
    data = resolved.read_bytes()
    triangles: NDArray[np.float64]
    file_format: str
    if len(data) >= 84:
        face_count = struct.unpack_from("<I", data, 80)[0]
        binary_size = 84 + 50 * face_count
    else:
        binary_size = -1
    if binary_size == len(data):
        record_dtype = np.dtype(
            [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
        )
        records = np.frombuffer(data, dtype=record_dtype, offset=84, count=face_count)
        triangles = records["vertices"].astype(float)
        file_format = "binary"
    else:
        text = data.decode("ascii", errors="strict")
        values = re.findall(
            r"\bvertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", text
        )
        if not values or len(values) % 3:
            raise ValueError("STL is neither a valid binary STL nor a supported ASCII STL")
        triangles = np.asarray(values, dtype=float).reshape(-1, 3, 3)
        file_format = "ascii"
    if len(triangles) == 0 or not np.all(np.isfinite(triangles)):
        raise ValueError("STL must contain finite triangle coordinates")
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    return STLMesh(resolved, triangles, vertices, faces, file_format)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repository_provenance() -> dict[str, object]:
    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        tags = [tag for tag in git("tag", "--points-at", "HEAD").splitlines() if tag]
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
        tags = []
    return {"commit": commit, "tags_at_commit": tags}


def _generation_command() -> str:
    return subprocess.list2cmdline([sys.executable, *sys.argv])


def _cluster_levels(values: NDArray[np.float64], tolerance: float) -> NDArray[np.float64]:
    ordered = np.sort(values)
    clusters: list[list[float]] = [[float(ordered[0])]]
    for value in ordered[1:]:
        if float(value) - clusters[-1][-1] <= tolerance:
            clusters[-1].append(float(value))
        else:
            clusters.append([float(value)])
    return np.asarray([np.mean(group) for group in clusters])


def _polygon_area(points_xy: NDArray[np.float64], center_xy: NDArray[np.float64]) -> float:
    if len(points_xy) < 3:
        raise ValueError("a cross-section must contain at least three points")
    scale = max(1.0, float(np.ptp(points_xy, axis=0).max()))
    rounded = np.round(points_xy / (scale * 1.0e-10)).astype(np.int64)
    _, indices = np.unique(rounded, axis=0, return_index=True)
    points = points_xy[np.sort(indices)]
    angles = np.arctan2(points[:, 1] - center_xy[1], points[:, 0] - center_xy[0])
    points = points[np.argsort(angles)]
    return 0.5 * abs(
        float(np.dot(points[:, 0], np.roll(points[:, 1], -1)))
        - float(np.dot(points[:, 1], np.roll(points[:, 0], -1)))
    )


def _section_points(
    triangles: NDArray[np.float64], axis: int, coordinate: float, tolerance: float
) -> NDArray[np.float64]:
    transverse = [index for index in range(3) if index != axis]
    points: list[NDArray[np.float64]] = []
    for triangle in triangles:
        distances = triangle[:, axis] - coordinate
        for first, second in ((0, 1), (1, 2), (2, 0)):
            d0, d1 = float(distances[first]), float(distances[second])
            if abs(d0) <= tolerance and abs(d1) <= tolerance:
                points.extend((triangle[first, transverse], triangle[second, transverse]))
            elif (d0 <= tolerance and d1 >= -tolerance) or (d1 <= tolerance and d0 >= -tolerance):
                denominator = d0 - d1
                if abs(denominator) > tolerance:
                    fraction = d0 / denominator
                    if -1.0e-10 <= fraction <= 1.0 + 1.0e-10:
                        points.append(
                            triangle[first, transverse]
                            + fraction * (triangle[second, transverse] - triangle[first, transverse])
                        )
                elif abs(d0) <= tolerance:
                    points.append(triangle[first, transverse])
    if not points:
        raise ValueError(f"STL has no intersection with section coordinate {coordinate}")
    array = np.asarray(points)
    scale = max(1.0, float(np.ptp(array, axis=0).max()))
    rounded = np.round(array / (scale * 1.0e-10)).astype(np.int64)
    _, indices = np.unique(rounded, axis=0, return_index=True)
    return array[np.sort(indices)]


def diagnose_stl(mesh: STLMesh) -> tuple[STLDiagnostics, NDArray[np.float64], NDArray[np.float64]]:
    vertices = mesh.vertices_mm
    bounds = np.vstack((vertices.min(axis=0), vertices.max(axis=0)))
    extents = np.ptp(vertices, axis=0)
    axis = int(np.argmax(extents))
    axis_name = "XYZ"[axis]
    transverse = [index for index in range(3) if index != axis]
    tolerance = max(1.0e-7, float(extents[axis]) * 1.0e-8)
    levels = _cluster_levels(vertices[:, axis], tolerance)
    ring_centers = []
    for level in levels:
        mask = np.abs(vertices[:, axis] - level) <= tolerance
        if np.count_nonzero(mask) >= 3:
            ring_centers.append(np.mean(vertices[mask][:, transverse], axis=0))
    center = np.median(np.asarray(ring_centers), axis=0)

    edges = np.sort(
        np.concatenate((mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])),
        axis=1,
    )
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    watertight = bool(np.all(edge_counts == 2))
    v0, v1, v2 = (mesh.triangles_mm[:, index] for index in range(3))
    six_volumes = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    signed_volume = float(np.sum(six_volumes) / 6.0)
    if signed_volume == 0.0:
        raise ValueError("STL has zero signed volume")
    center_of_mass = np.sum((v0 + v1 + v2) * six_volumes[:, None], axis=0) / (
        24.0 * signed_volume
    )

    transverse_extents = extents[transverse]
    transverse_mismatch = float(abs(np.diff(transverse_extents))[0] / np.mean(transverse_extents))
    section_mismatches = []
    for fraction in (0.1, 0.25, 0.5, 0.75, 0.9):
        coordinate = bounds[0, axis] + fraction * extents[axis]
        section = _section_points(mesh.triangles_mm, axis, coordinate, tolerance)
        section_extent = np.ptp(section, axis=0)
        section_mismatches.append(abs(float(np.diff(section_extent)[0])) / float(np.mean(section_extent)))
    diagnostics = STLDiagnostics(
        vertex_count=len(vertices),
        face_count=len(mesh.faces),
        watertight=watertight,
        bounds_mm=bounds.tolist(),
        extents_mm=extents.tolist(),
        signed_volume_mm3=signed_volume,
        volume_mm3=abs(signed_volume),
        volume_ml=abs(signed_volume) / 1000.0,
        center_of_mass_mm=center_of_mass.tolist(),
        symmetry_axis_index=axis,
        symmetry_axis_name=axis_name,
        transverse_center_mm=center.tolist(),
        transverse_extent_mismatch=transverse_mismatch,
        maximum_section_extent_mismatch=max(section_mismatches),
    )
    return diagnostics, levels, center


def _end_section_radius(
    mesh: STLMesh, axis: int, coordinate: float, center: NDArray[np.float64], tolerance: float
) -> float:
    section = _section_points(mesh.triangles_mm, axis, coordinate, tolerance)
    return float(np.sqrt(_polygon_area(section, center) / np.pi))


def extract_profile(
    mesh: STLMesh,
    diagnostics: STLDiagnostics,
    axial_levels: NDArray[np.float64],
    center: NDArray[np.float64],
    subdivisions: int,
) -> tuple[NDArray[np.float64], bool]:
    """Return ``[height above physical bottom, area-equivalent radius]`` in mm."""

    axis = diagnostics.symmetry_axis_index
    span = diagnostics.extents_mm[axis]
    tolerance = max(1.0e-7, span * 1.0e-8)
    lower_radius = _end_section_radius(mesh, axis, float(axial_levels[0]), center, tolerance)
    upper_radius = _end_section_radius(mesh, axis, float(axial_levels[-1]), center, tolerance)
    reverse = upper_radius < lower_radius
    coordinates: list[float] = []
    for index in range(len(axial_levels) - 1):
        band = np.linspace(axial_levels[index], axial_levels[index + 1], subdivisions + 1)
        coordinates.extend(float(value) for value in band[:-1])
    coordinates.append(float(axial_levels[-1]))
    radii = []
    for coordinate in coordinates:
        section = _section_points(mesh.triangles_mm, axis, coordinate, tolerance)
        radii.append(np.sqrt(_polygon_area(section, center) / np.pi))
    coordinate_array = np.asarray(coordinates)
    # Cross-section intersections at a truly cylindrical band can differ by
    # a few binary roundoff ulps.  Snap well below STL float32 precision so
    # the revolved wall remains exactly vertical (and therefore uncharged for
    # axial magnetization) instead of acquiring meaningless 1e-15-mm slopes.
    radius_array = np.round(np.asarray(radii), decimals=12)
    if reverse:
        height = axial_levels[-1] - coordinate_array
        order = np.argsort(height)
        profile = np.column_stack((height[order], radius_array[order]))
    else:
        profile = np.column_stack((coordinate_array - axial_levels[0], radius_array))
    profile[0, 0] = 0.0
    profile[-1, 0] = span
    return profile, reverse


def truncate_profile(profile: NDArray[np.float64], z_fill: float) -> NDArray[np.float64]:
    if not profile[0, 0] < z_fill <= profile[-1, 0]:
        raise ValueError("fill height must lie above the bottom and at or below the profile top")
    below = profile[:, 0] < z_fill
    truncated = np.array(profile[below], copy=True)
    radius = float(np.interp(z_fill, profile[:, 0], profile[:, 1]))
    return np.vstack((truncated, (z_fill, radius)))


def profile_volume_below(profile: NDArray[np.float64], z_fill: float) -> float:
    return target_profile_volume(truncate_profile(profile, z_fill))


def fill_height_for_volume(profile: NDArray[np.float64], volume: float) -> float:
    """Invert the exact piecewise-linear surface-of-revolution volume."""

    full_volume = target_profile_volume(profile)
    if not 0.0 < volume <= full_volume:
        raise ValueError("fill volume must be positive and no greater than full profile volume")
    if np.isclose(volume, full_volume, rtol=0.0, atol=np.finfo(float).eps * full_volume):
        return float(profile[-1, 0])
    low, high = float(profile[0, 0]), float(profile[-1, 0])
    for _ in range(80):
        middle = 0.5 * (low + high)
        if profile_volume_below(profile, middle) < volume:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _profile_guard(
    production_mm: NDArray[np.float64], reference_mm: NDArray[np.float64]
) -> ProfileGuard:
    production = production_mm * 1.0e-3
    reference = reference_mm * 1.0e-3
    production_volume = target_profile_volume(production) * 1.0e9
    reference_volume = target_profile_volume(reference) * 1.0e9
    fill_differences = {}
    for volume_ml in DEFAULT_MAP_VOLUMES_ML:
        target_m3 = volume_ml * 1.0e-6
        fill_differences[f"{volume_ml:g}"] = 1.0e3 * abs(
            fill_height_for_volume(production, target_m3)
            - fill_height_for_volume(reference, target_m3)
        )
    lower_heights = np.linspace(0.0, min(12.0, production_mm[-1, 0]), 7)
    radius_differences = {
        f"{height:g}": abs(
            float(np.interp(height, production_mm[:, 0], production_mm[:, 1]))
            - float(np.interp(height, reference_mm[:, 0], reference_mm[:, 1]))
        )
        for height in lower_heights
    }
    lower_limit_mm = min(12.0, float(production_mm[-1, 0]), float(reference_mm[-1, 0]))
    lower_reference = reference_mm[reference_mm[:, 0] <= lower_limit_mm]
    lower_reference_differences = np.abs(
        np.interp(lower_reference[:, 0], production_mm[:, 0], production_mm[:, 1])
        - lower_reference[:, 1]
    )
    maximum_index = int(np.argmax(lower_reference_differences))
    return ProfileGuard(
        production_nodes=len(production_mm),
        reference_nodes=len(reference_mm),
        production_volume_mm3=production_volume,
        reference_volume_mm3=reference_volume,
        relative_volume_difference=abs(production_volume - reference_volume) / reference_volume,
        fill_height_differences_mm=fill_differences,
        radius_differences_mm=radius_differences,
        checkpoint_max_radius_difference_mm=max(radius_differences.values()),
        lower_region_reference_knot_max_radius_difference_mm=float(
            lower_reference_differences[maximum_index]
        ),
        lower_region_reference_knot_max_radius_difference_z_mm=float(
            lower_reference[maximum_index, 0]
        ),
    )


def _surface_mesh_counts(
    mesh: TriangleMesh, *, z_bottom: float, z_fill: float
) -> SurfaceMeshCounts:
    face_z = mesh.vertices[mesh.faces, 2]
    bottom = np.all(face_z == z_bottom, axis=1)
    free_surface = np.all(face_z == z_fill, axis=1)
    wall = ~(bottom | free_surface)
    return SurfaceMeshCounts(
        wall_triangles=int(np.count_nonzero(wall)),
        bottom_triangles=int(np.count_nonzero(bottom)),
        free_surface_triangles=int(np.count_nonzero(free_surface)),
        total_surface_triangles=len(mesh.faces),
    )


def _calculate(
    profile_m: NDArray[np.float64],
    fill_volume_ml: float,
    *,
    n_azimuth: int,
    z_panels: int,
) -> Calculation:
    started = perf_counter()
    target_m3 = fill_volume_ml * 1.0e-6
    z_fill = fill_height_for_volume(profile_m, target_m3)
    liquid_profile = truncate_profile(profile_m, z_fill)
    mesh = triangulated_surface_of_revolution(liquid_profile, n_azimuth=n_azimuth)
    mesh_counts = _surface_mesh_counts(
        mesh, z_bottom=float(liquid_profile[0, 0]), z_fill=z_fill
    )
    solver = AnalyticTriangleSolver(mesh)
    quadrature = axisymmetric_volume_quadrature(
        liquid_profile,
        z_panels=z_panels,
        z_order=Z_ORDER,
        radial_panels=RADIAL_PANELS,
        radial_order=RADIAL_ORDER,
    )
    sample = evaluate_axisymmetric_volume_field(solver, quadrature, MAGNETIZATION)
    statistics = axisymmetric_volume_statistics(sample, "x_parallel")
    return Calculation(
        fill_volume_ml=fill_volume_ml,
        fill_height_m=z_fill,
        profile_m=liquid_profile,
        sample=sample,
        statistics=statistics,
        surface_mesh_counts=mesh_counts,
        n_azimuth=n_azimuth,
        z_panels=z_panels,
        runtime_seconds=perf_counter() - started,
    )


def _guard_differences(candidate: Calculation, reference: Calculation) -> dict[str, float]:
    return {
        metric: abs(float(getattr(candidate.statistics, metric)) - float(getattr(reference.statistics, metric)))
        for metric in GUARD_METRICS
    }


def _guard_passes(differences: dict[str, float]) -> bool:
    return all(differences[name] <= GUARD_TOLERANCES[name] for name in GUARD_METRICS)


def _fill_rows(
    profile_m: NDArray[np.float64], volumes_ml: Iterable[float]
) -> list[dict[str, float]]:
    full_volume = target_profile_volume(profile_m)
    total_height = float(profile_m[-1, 0])
    rows = []
    for volume_ml in volumes_ml:
        target = volume_ml * 1.0e-6
        height = fill_height_for_volume(profile_m, target)
        rows.append(
            {
                "fill_volume_ml": volume_ml,
                "fill_volume_mm3": volume_ml * 1000.0,
                "fill_height_mm": height * 1000.0,
                "absolute_z_fill_mm": height * 1000.0,
                "fill_fraction_total_volume": target / full_volume,
                "fill_fraction_total_height": height / total_height,
            }
        )
    return rows


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_rows(
    calculations: Sequence[Calculation],
    full_profile_m: NDArray[np.float64],
    profile_guard: ProfileGuard,
) -> list[dict[str, object]]:
    full_volume = target_profile_volume(full_profile_m)
    full_height = float(full_profile_m[-1, 0])
    rows = []
    for calculation in calculations:
        stats = calculation.statistics
        exact_volume = target_profile_volume(calculation.profile_m)
        rows.append(
            {
                "fill_volume_ml": calculation.fill_volume_ml,
                "fill_volume_mm3": calculation.fill_volume_ml * 1000.0,
                "fill_height_mm": calculation.fill_height_m * 1000.0,
                "fill_fraction_total_volume": exact_volume / full_volume,
                "fill_fraction_total_height": calculation.fill_height_m / full_height,
                "solver": SOLVER_NAME,
                "n_azimuth": calculation.n_azimuth,
                "profile_nodes": profile_guard.production_nodes,
                "production_profile_nodes": profile_guard.production_nodes,
                "liquid_profile_nodes": len(calculation.profile_m),
                "profile_section_subdivisions": PROFILE_SUBDIVISIONS,
                "reference_profile_nodes": profile_guard.reference_nodes,
                "reference_profile_section_subdivisions": REFERENCE_PROFILE_SUBDIVISIONS,
                "wall_triangles": calculation.surface_mesh_counts.wall_triangles,
                "bottom_triangles": calculation.surface_mesh_counts.bottom_triangles,
                "free_surface_triangles": calculation.surface_mesh_counts.free_surface_triangles,
                "total_surface_triangles": calculation.surface_mesh_counts.total_surface_triangles,
                "z_panels": calculation.z_panels,
                "z_order": Z_ORDER,
                "radial_panels": RADIAL_PANELS,
                "radial_order": RADIAL_ORDER,
                "n_volume_points": calculation.sample.quadrature.n_points,
                "quadrature_total_weight_m3": stats.total_weight,
                "quadrature_total_weight_mm3": stats.total_weight * 1.0e9,
                "reconstructed_liquid_volume_m3": exact_volume,
                "reconstructed_liquid_volume_mm3": exact_volume * 1.0e9,
                "mean": stats.mean,
                "std": stats.std,
                "rms": stats.rms,
                "mean_abs": stats.mean_abs,
                "min": stats.minimum,
                "max": stats.maximum,
                "p05": stats.p05,
                "p50": stats.p50,
                "p95": stats.p95,
                "p95_minus_p05": stats.p95_minus_p05,
                "positive_fraction": stats.positive_fraction,
                "negative_fraction": stats.negative_fraction,
                "zero_fraction": stats.zero_fraction,
                "runtime_seconds": calculation.runtime_seconds,
            }
        )
    return rows


def _save_figure(figure: object, output_dir: Path, stem: str) -> list[str]:
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    figure.savefig(paths[0], dpi=PNG_DPI, bbox_inches="tight")
    figure.savefig(paths[1], bbox_inches="tight")
    return [str(path) for path in paths]


def _profile_validation_figure(
    plt: object,
    mesh: STLMesh,
    diagnostics: STLDiagnostics,
    production_mm: NDArray[np.float64],
    reference_mm: NDArray[np.float64],
    reverse: bool,
) -> object:
    axis = diagnostics.symmetry_axis_index
    transverse = [index for index in range(3) if index != axis]
    center = np.asarray(diagnostics.transverse_center_mm)
    vertex_radius = np.linalg.norm(mesh.vertices_mm[:, transverse] - center, axis=1)
    original_axis = mesh.vertices_mm[:, axis]
    if reverse:
        vertex_height = max(original_axis) - original_axis
    else:
        vertex_height = original_axis - min(original_axis)
    figure, ax = plt.subplots(figsize=(5.5, 9.0))
    ax.scatter(vertex_radius, vertex_height, s=7, color="0.72", alpha=0.65, label="STL vertices (meridional projection)")
    ax.plot(reference_mm[:, 1], reference_mm[:, 0], color="#d95f02", linewidth=1.1, label="finer section reference")
    ax.plot(production_mm[:, 1], production_mm[:, 0], color="#1b4f72", linewidth=1.8, label="production profile")
    ax.plot(-production_mm[:, 1], production_mm[:, 0], color="#1b4f72", linewidth=1.8)
    ax.scatter(-vertex_radius, vertex_height, s=7, color="0.72", alpha=0.65)
    ax.set(xlabel="Transverse coordinate / radius (mm)", ylabel="Height above physical bottom (mm)", title="STL-to-axisymmetric profile validation")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best")
    ax.grid(alpha=0.22)
    figure.tight_layout()
    return figure


def _fill_levels_figure(plt: object, profile_mm: NDArray[np.float64], rows: Sequence[dict[str, float]]) -> object:
    figure, ax = plt.subplots(figsize=(5.7, 9.0))
    ax.plot(profile_mm[:, 1], profile_mm[:, 0], color="0.12", linewidth=1.7)
    ax.plot(-profile_mm[:, 1], profile_mm[:, 0], color="0.12", linewidth=1.7)
    ax.plot([-profile_mm[0, 1], profile_mm[0, 1]], [0.0, 0.0], color="0.12", linewidth=1.7)
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(rows)))
    for row, color in zip(rows, colors):
        height = row["fill_height_mm"]
        radius = float(np.interp(height, profile_mm[:, 0], profile_mm[:, 1]))
        ax.plot([-radius, radius], [height, height], color=color, linewidth=1.5)
        ax.text(radius + 0.45, height, f"{row['fill_volume_ml']:g} mL ({height:.2f} mm)", va="center", fontsize=8, color=color)
    ax.set(xlabel="Transverse coordinate (mm)", ylabel="Height above physical bottom (mm)", title="Actual reactor fill levels")
    ax.set_xlim(-1.35 * np.max(profile_mm[:, 1]), 1.85 * np.max(profile_mm[:, 1]))
    ax.set_ylim(-0.5, profile_mm[-1, 0] + 0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18)
    figure.tight_layout()
    return figure


def _npz_provenance(
    provenance: dict[str, object], profile_guard: ProfileGuard
) -> dict[str, object]:
    arrays: dict[str, object] = {
        "stl_path": np.array(str(provenance["stl_path"])),
        "stl_filename": np.array(str(provenance["stl_filename"])),
        "stl_sha256": np.array(str(provenance["stl_sha256"])),
        "repository_commit": np.array(str(provenance["repository_commit"])),
        "repository_tags": np.asarray(provenance["repository_tags"], dtype=str),
        "generation_command": np.array(str(provenance["generation_command"])),
        "profile_extraction_method": np.array(PROFILE_EXTRACTION_METHOD),
        "production_profile_nodes": np.array(profile_guard.production_nodes),
        "reference_profile_nodes": np.array(profile_guard.reference_nodes),
        "profile_section_subdivisions": np.array(PROFILE_SUBDIVISIONS),
        "reference_profile_section_subdivisions": np.array(
            REFERENCE_PROFILE_SUBDIVISIONS
        ),
    }
    if "artifact_refresh_command" in provenance:
        arrays["artifact_refresh_command"] = np.array(
            str(provenance["artifact_refresh_command"])
        )
    return arrays


def _evaluate_map(
    calculation: Calculation,
    output_dir: Path,
    full_profile_m: NDArray[np.float64],
    provenance: dict[str, object],
    profile_guard: ProfileGuard,
) -> MapCalculation:
    started = perf_counter()
    mesh = triangulated_surface_of_revolution(calculation.profile_m, n_azimuth=calculation.n_azimuth)
    solver = AnalyticTriangleSolver(mesh)
    max_radius = float(np.max(calculation.profile_m[:, 1]))
    n_r = max(25, int(np.ceil(max_radius * 1.0e3 / MAP_SPACING_MM)) + 1)
    n_z = max(25, int(np.ceil(calculation.fill_height_m * 1.0e3 / MAP_SPACING_MM)) + 1)
    grid = axisymmetric_grid_from_profile(
        calculation.profile_m,
        n_r=n_r,
        n_z=n_z,
        target_boundary_margin=MAP_BOUNDARY_MARGIN_MM * 1.0e-3,
    )
    field_map = evaluate_axisymmetric_field_map(solver, grid, MAGNETIZATION)
    prepared = prepare_axisymmetric_scalar_map(field_map, "x_parallel", full_cross_section=True)
    inside = np.concatenate((grid.inside_mask[:, :0:-1], grid.inside_mask), axis=1)
    valid = np.concatenate((grid.valid_mask[:, :0:-1], grid.valid_mask), axis=1)
    slug = str(calculation.fill_volume_ml).replace(".", "p")
    path = output_dir / f"actual_reactor_map_{slug}ml.npz"
    np.savez_compressed(
        path,
        cache_schema_version=np.array(1),
        coordinates_m=prepared.horizontal,
        z_m=prepared.z,
        x_parallel=prepared.values,
        inside_liquid_mask=inside,
        valid_mask=valid,
        full_reactor_profile_m=full_profile_m,
        liquid_profile_m=calculation.profile_m,
        fill_volume_ml=np.array(calculation.fill_volume_ml),
        fill_height_m=np.array(calculation.fill_height_m),
        solver=np.array(SOLVER_NAME),
        n_azimuth=np.array(calculation.n_azimuth),
        volume_z_panels=np.array(calculation.z_panels),
        volume_z_order=np.array(Z_ORDER),
        volume_radial_panels=np.array(RADIAL_PANELS),
        volume_radial_order=np.array(RADIAL_ORDER),
        map_spacing_mm=np.array(MAP_SPACING_MM),
        map_boundary_margin_mm=np.array(MAP_BOUNDARY_MARGIN_MM),
        weighted_mean=np.array(calculation.statistics.mean),
        weighted_std=np.array(calculation.statistics.std),
        weighted_p05=np.array(calculation.statistics.p05),
        weighted_p95=np.array(calculation.statistics.p95),
        weighted_p95_minus_p05=np.array(calculation.statistics.p95_minus_p05),
        liquid_profile_nodes=np.array(len(calculation.profile_m)),
        wall_triangles=np.array(calculation.surface_mesh_counts.wall_triangles),
        bottom_triangles=np.array(calculation.surface_mesh_counts.bottom_triangles),
        free_surface_triangles=np.array(
            calculation.surface_mesh_counts.free_surface_triangles
        ),
        total_surface_triangles=np.array(
            calculation.surface_mesh_counts.total_surface_triangles
        ),
        **_npz_provenance(provenance, profile_guard),
    )
    return MapCalculation(
        calculation=calculation,
        horizontal_m=prepared.horizontal,
        z_m=prepared.z,
        x_parallel=prepared.values,
        inside_liquid_mask=inside,
        valid_mask=valid,
        runtime_seconds=perf_counter() - started,
        npz_path=path,
    )


def _common_bulk_limit(calculations: Sequence[Calculation]) -> float:
    values = np.concatenate([item.sample.x_parallel for item in calculations])
    weights = np.concatenate(
        [item.sample.quadrature.weights / np.sum(item.sample.quadrature.weights) for item in calculations]
    )
    cdf = weighted_cdf(np.abs(values), weights)
    robust = cdf.quantile(0.99)
    return max(0.01, float(np.ceil(robust / 0.01) * 0.01))


def _maps_figure(plt: object, maps: Sequence[MapCalculation], full_profile_mm: NDArray[np.float64], x_lim: float) -> object:
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 12.4), sharex=True, sharey=True)
    artist = None
    for ax, result in zip(axes.ravel(), maps):
        values = np.ma.masked_invalid(result.x_parallel)
        artist = ax.pcolormesh(result.horizontal_m * 1.0e3, result.z_m * 1.0e3, values, cmap="RdBu_r", vmin=-x_lim, vmax=x_lim, shading="auto", rasterized=True)
        ax.plot(full_profile_mm[:, 1], full_profile_mm[:, 0], color="0.16", linewidth=1.0)
        ax.plot(-full_profile_mm[:, 1], full_profile_mm[:, 0], color="0.16", linewidth=1.0)
        ax.plot([-full_profile_mm[0, 1], full_profile_mm[0, 1]], [0.0, 0.0], color="0.16", linewidth=1.0)
        height = result.calculation.fill_height_m * 1.0e3
        radius = result.calculation.profile_m[-1, 1] * 1.0e3
        ax.plot([-radius, radius], [height, height], color="0.08", linewidth=1.15)
        stats = result.calculation.statistics
        ax.text(
            0.04,
            0.98,
            f"V={result.calculation.fill_volume_ml:g} mL\nh={height:.2f} mm\nmean={stats.mean:+.4f}\nstd={stats.std:.4f}\np95-p05={stats.p95_minus_p05:.4f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=2.0),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.12)
    for ax in axes[-1, :]:
        ax.set_xlabel("Transverse coordinate (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Height above bottom (mm)")
    radius_limit = 1.06 * float(np.max(full_profile_mm[:, 1]))
    axes[0, 0].set_xlim(-radius_limit, radius_limit)
    axes[0, 0].set_ylim(-0.4, full_profile_mm[-1, 0] + 0.5)
    colorbar = figure.colorbar(artist, ax=axes.ravel().tolist(), fraction=0.035, pad=0.025, shrink=0.92)
    colorbar.set_label(r"$x_\parallel=1/3-N_\parallel$ (dimensionless)")
    figure.suptitle("Actual reactor: partial-fill DDF geometry maps", fontsize=12)
    figure.subplots_adjust(left=0.08, right=0.88, bottom=0.06, top=0.94, wspace=0.18, hspace=0.10)
    return figure


def _metrics_figure(plt: object, calculations: Sequence[Calculation]) -> object:
    volume = np.asarray([item.fill_volume_ml for item in calculations])
    stats = [item.statistics for item in calculations]
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 6.6), sharex=True)
    axes[0, 0].plot(volume, [item.mean for item in stats], marker="o", color="#1b4f72")
    axes[0, 0].axhline(0.0, color="0.35", linewidth=0.8, linestyle=":")
    axes[0, 0].set_ylabel("Weighted mean")
    axes[0, 1].plot(volume, [item.rms for item in stats], marker="o", label="rms", color="#d95f02")
    axes[0, 1].plot(volume, [item.mean_abs for item in stats], marker="s", label="mean_abs", color="#7570b3")
    axes[0, 1].set_ylabel("Bulk magnitude")
    axes[0, 1].legend()
    axes[1, 0].plot(volume, [item.std for item in stats], marker="o", color="#1b9e77")
    axes[1, 0].set_ylabel("Standard deviation")
    axes[1, 1].plot(volume, [item.p95_minus_p05 for item in stats], marker="o", color="#e7298a")
    axes[1, 1].set_ylabel("p95 - p05")
    for ax in axes.ravel():
        ax.set_xlabel("Sample volume (mL)")
        ax.grid(alpha=0.24)
    figure.suptitle(r"Volume-weighted $x_\parallel$ metrics vs sample volume")
    figure.tight_layout()
    return figure


def _cdf_axis_limits(calculations: Sequence[Calculation]) -> tuple[float, float]:
    minimum = min(float(np.min(item.sample.x_parallel)) for item in calculations)
    maximum = max(float(np.max(item.sample.x_parallel)) for item in calculations)
    span = maximum - minimum
    margin = 0.03 * span if span > 0.0 else 0.01
    return minimum - margin, maximum + margin


def _save_volume_sample_cache(
    calculation: Calculation,
    output_dir: Path,
    provenance: dict[str, object],
    profile_guard: ProfileGuard,
) -> Path:
    slug = str(calculation.fill_volume_ml).replace(".", "p")
    path = output_dir / f"actual_reactor_volume_samples_{slug}ml.npz"
    np.savez_compressed(
        path,
        cache_schema_version=np.array(1),
        x_parallel=calculation.sample.x_parallel,
        weights=calculation.sample.quadrature.weights,
        fill_volume_ml=np.array(calculation.fill_volume_ml),
        fill_height_m=np.array(calculation.fill_height_m),
        solver=np.array(SOLVER_NAME),
        n_azimuth=np.array(calculation.n_azimuth),
        liquid_profile_m=calculation.profile_m,
        liquid_profile_nodes=np.array(len(calculation.profile_m)),
        wall_triangles=np.array(calculation.surface_mesh_counts.wall_triangles),
        bottom_triangles=np.array(calculation.surface_mesh_counts.bottom_triangles),
        free_surface_triangles=np.array(
            calculation.surface_mesh_counts.free_surface_triangles
        ),
        total_surface_triangles=np.array(
            calculation.surface_mesh_counts.total_surface_triangles
        ),
        volume_z_panels=np.array(calculation.z_panels),
        volume_z_order=np.array(Z_ORDER),
        volume_radial_panels=np.array(RADIAL_PANELS),
        volume_radial_order=np.array(RADIAL_ORDER),
        n_volume_points=np.array(calculation.sample.quadrature.n_points),
        **_npz_provenance(provenance, profile_guard),
    )
    return path


def _cdf_figure(plt: object, calculations: Sequence[Calculation]) -> object:
    figure, ax = plt.subplots(figsize=(6.2, 4.7))
    for item, color in zip(calculations, ("#1b9e77", "#d95f02", "#7570b3")):
        cdf = weighted_cdf(item.sample.x_parallel, item.sample.quadrature.weights)
        ax.step(cdf.sorted_values, cdf.cumulative_volume_fraction, where="post", color=color, linewidth=1.5, label=f"{item.fill_volume_ml:g} mL")
    ax.axvline(0.0, color="0.25", linewidth=0.8, linestyle=":")
    ax.set(
        xlabel=r"$x_\parallel=1/3-N_\parallel$",
        ylabel=r"Volume fraction $F(x)$",
        xlim=_cdf_axis_limits(calculations),
        ylim=(0.0, 1.0),
        title="Physical volume-weighted empirical CDF",
    )
    ax.legend()
    ax.grid(alpha=0.22)
    figure.tight_layout()
    return figure


def _cylindrical_transition(profile_mm: NDArray[np.float64]) -> tuple[float, float]:
    dz = np.diff(profile_mm[:, 0])
    dr = np.diff(profile_mm[:, 1])
    longest = int(np.argmax(np.where(np.abs(dr) <= 5.0e-4 * np.max(profile_mm[:, 1]), dz, -1.0)))
    start = float(profile_mm[longest, 0])
    bottom_volume_ml = profile_volume_below(profile_mm * 1.0e-3, start * 1.0e-3) * 1.0e6
    return start, bottom_volume_ml


def _interpretation(calculations: Sequence[Calculation], profile_mm: NDArray[np.float64]) -> dict[str, object]:
    lookup = {item.fill_volume_ml: item for item in calculations}
    first, last = calculations[0], calculations[-1]
    cylinder_start_mm, bottom_transition_ml = _cylindrical_transition(profile_mm)
    slopes = {}
    for metric in ("mean", "std", "p95_minus_p05"):
        values = np.asarray([getattr(item.statistics, metric) for item in calculations])
        volumes = np.asarray([item.fill_volume_ml for item in calculations])
        index = int(np.argmax(np.abs(np.diff(values) / np.diff(volumes))))
        slopes[metric] = {
            "interval_ml": [float(volumes[index]), float(volumes[index + 1])],
            "slope_per_ml": float((values[index + 1] - values[index]) / (volumes[index + 1] - volumes[index])),
        }
    five = lookup.get(5.0, last)
    return {
        "cylindrical_section_start_height_mm": cylinder_start_mm,
        "volume_below_cylindrical_section_ml": bottom_transition_ml,
        "volume_where_more_than_half_lies_above_bottom_transition_ml": 2.0 * bottom_transition_ml,
        "mean_first": first.statistics.mean,
        "mean_last": last.statistics.mean,
        "std_first": first.statistics.std,
        "std_last": last.statistics.std,
        "p95_minus_p05_first": first.statistics.p95_minus_p05,
        "p95_minus_p05_last": last.statistics.p95_minus_p05,
        "five_ml_height_fraction": five.fill_height_m / (profile_mm[-1, 0] * 1.0e-3),
        "largest_discrete_slopes": slopes,
    }


def _print_guard(label: str, differences: dict[str, float]) -> None:
    print(f"  {label}: {'PASS' if _guard_passes(differences) else 'FAIL'}")
    print("    " + ", ".join(f"d({key})={value:.3e}" for key, value in differences.items()))


def main() -> None:
    args = _arguments()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    volumes_ml = sorted(set(float(value) for value in args.fill_volumes_ml))
    if not volumes_ml or volumes_ml[0] <= 0.0 or volumes_ml[-1] > 5.0:
        raise ValueError("fill volumes must lie in the interval (0, 5] mL")

    stl = load_stl(args.stl)
    diagnostics, levels, center = diagnose_stl(stl)
    repository = _repository_provenance()
    provenance = {
        "stl_path": str(stl.path),
        "stl_filename": stl.path.name,
        "stl_sha256": _sha256(stl.path),
        "repository_commit": repository["commit"],
        "repository_tags": repository["tags_at_commit"],
        "generation_command": _generation_command(),
    }
    print("S7-A/B/C1 ACTUAL REACTOR PARTIAL-FILL STUDY")
    print(f"  STL: {stl.path}")
    print(f"  format={stl.file_format}, vertices={diagnostics.vertex_count}, faces={diagnostics.face_count}, watertight={diagnostics.watertight}")
    print(f"  bounds mm={diagnostics.bounds_mm}")
    print(f"  extents mm={diagnostics.extents_mm}")
    print(f"  signed/absolute volume={diagnostics.signed_volume_mm3:.6f}/{diagnostics.volume_mm3:.6f} mm^3 ({diagnostics.volume_ml:.9f} mL)")
    print(f"  center of mass mm={diagnostics.center_of_mass_mm}")
    print(f"  symmetry axis: Cartesian {diagnostics.symmetry_axis_name} (longest extent); transverse extent mismatch={diagnostics.transverse_extent_mismatch:.3%}, max sampled-section mismatch={diagnostics.maximum_section_extent_mismatch:.3%}")
    if not diagnostics.watertight:
        raise RuntimeError("STL is not watertight; stopping before field calculation")
    if diagnostics.transverse_extent_mismatch > 0.02 or diagnostics.maximum_section_extent_mismatch > 0.02:
        raise RuntimeError("STL appears materially non-axisymmetric; stopping before field calculation")

    production_mm, reverse = extract_profile(stl, diagnostics, levels, center, PROFILE_SUBDIVISIONS)
    reference_mm, reference_reverse = extract_profile(stl, diagnostics, levels, center, REFERENCE_PROFILE_SUBDIVISIONS)
    if reverse != reference_reverse:
        raise RuntimeError("profile orientation changed with extraction resolution")
    production_m = production_mm * 1.0e-3
    full_volume_m3 = target_profile_volume(production_m)
    if 5.0e-6 > full_volume_m3:
        raise RuntimeError("reactor profile cannot contain the required 5 mL fill")
    profile_guard = _profile_guard(production_mm, reference_mm)
    mismatch_mm3 = profile_guard.production_volume_mm3 - diagnostics.volume_mm3
    print("\nPROFILE EXTRACTION")
    print(f"  method: {PROFILE_EXTRACTION_METHOD}; {PROFILE_SUBDIVISIONS} sections per STL axial band")
    print(f"  physical bottom selected at {'upper' if reverse else 'lower'} end (smaller end-section radius)")
    print(f"  nodes={len(production_mm)}, height={production_mm[-1,0]:.6f} mm, radius range={production_mm[:,1].min():.6f}..{production_mm[:,1].max():.6f} mm, maximum diameter={2*production_mm[:,1].max():.6f} mm")
    print(f"  reconstructed volume={profile_guard.production_volume_mm3:.6f} mm^3 ({profile_guard.production_volume_mm3/1000:.9f} mL)")
    print(f"  STL-profile mismatch={mismatch_mm3:+.6f} mm^3 ({mismatch_mm3/1000:+.9f} mL), relative={mismatch_mm3/diagnostics.volume_mm3:+.3e}")
    print(f"  reference profile={len(reference_mm)} nodes; production/reference volume difference={profile_guard.relative_volume_difference:.3e}")
    print(
        f"  fill-height guard max difference={max(profile_guard.fill_height_differences_mm.values()):.3e} mm; "
        f"seven-checkpoint lower-radius max={profile_guard.checkpoint_max_radius_difference_mm:.3e} mm; "
        f"lower-region reference-knot max={profile_guard.lower_region_reference_knot_max_radius_difference_mm:.3e} mm "
        f"at z={profile_guard.lower_region_reference_knot_max_radius_difference_z_mm:.4f} mm"
    )

    profile_csv = output_dir / "actual_reactor_profile.csv"
    _write_csv(profile_csv, [{"z_mm": z, "r_mm": r} for z, r in production_mm])
    np.savez_compressed(
        output_dir / "actual_reactor_profile.npz",
        z_mm=production_mm[:, 0],
        r_mm=production_mm[:, 1],
        reference_z_mm=reference_mm[:, 0],
        reference_r_mm=reference_mm[:, 1],
        stl_volume_mm3=np.array(diagnostics.volume_mm3),
        symmetry_axis=np.array(diagnostics.symmetry_axis_name),
        transverse_center_mm=np.asarray(diagnostics.transverse_center_mm),
        **_npz_provenance(provenance, profile_guard),
    )
    fill_rows = _fill_rows(production_m, DEFAULT_MAP_VOLUMES_ML)
    fill_csv = output_dir / "actual_reactor_fill_levels.csv"
    _write_csv(fill_csv, fill_rows)
    print("\nFILL LEVELS")
    for row in fill_rows:
        print(f"  {row['fill_volume_ml']:3.1f} mL: h={row['fill_height_mm']:9.5f} mm, total V={row['fill_fraction_total_volume']:.5f}, total H={row['fill_fraction_total_height']:.5f}")

    calculations: dict[tuple[float, int, int], Calculation] = {}
    def calculate(volume_ml: float, n_azimuth: int, z_panels: int) -> Calculation:
        key = (float(volume_ml), n_azimuth, z_panels)
        if key not in calculations:
            calculations[key] = _calculate(production_m, *key[:1], n_azimuth=n_azimuth, z_panels=z_panels)
            item = calculations[key]
            print(f"  calculated V={volume_ml:g} mL, n_phi={n_azimuth}, z={z_panels}: mean={item.statistics.mean:+.6f}, std={item.statistics.std:.6f}, time={item.runtime_seconds:.2f}s")
        return calculations[key]

    print("\nTARGETED NUMERICAL GUARDS (5 mL)")
    azimuth_candidate = calculate(5.0, N_AZIMUTH, REFERENCE_Z_PANELS)
    azimuth_reference = calculate(5.0, REFERENCE_N_AZIMUTH, REFERENCE_Z_PANELS)
    mesh_differences = _guard_differences(azimuth_candidate, azimuth_reference)
    _print_guard(f"n_azimuth {N_AZIMUTH} vs {REFERENCE_N_AZIMUTH} at z={REFERENCE_Z_PANELS}", mesh_differences)
    if not _guard_passes(mesh_differences):
        raise RuntimeError("production n_azimuth failed the targeted surface-mesh guard")
    sampling_candidate = calculate(5.0, N_AZIMUTH, Z_PANELS)
    sampling_differences = _guard_differences(sampling_candidate, azimuth_candidate)
    _print_guard(f"volume z panels {Z_PANELS} vs {REFERENCE_Z_PANELS} at n_azimuth={N_AZIMUTH}", sampling_differences)
    selected_z_panels = Z_PANELS if _guard_passes(sampling_differences) else REFERENCE_Z_PANELS
    print(f"  selected production volume rule: z={selected_z_panels}x{Z_ORDER}, radial={RADIAL_PANELS}x{RADIAL_ORDER}")

    trend_calculations = [calculate(volume, N_AZIMUTH, selected_z_panels) for volume in volumes_ml]
    metric_rows = _metric_rows(trend_calculations, production_m, profile_guard)
    metrics_csv = output_dir / "actual_reactor_fill_metrics.csv"
    _write_csv(metrics_csv, metric_rows)

    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    figure_paths = []
    figure_paths += _save_figure(_profile_validation_figure(plt, stl, diagnostics, production_mm, reference_mm, reverse), output_dir, "01_stl_profile_validation")
    plt.close("all")
    figure_paths += _save_figure(_fill_levels_figure(plt, production_mm, fill_rows), output_dir, "03_actual_reactor_fill_levels")
    plt.close("all")
    figure_paths += _save_figure(_metrics_figure(plt, trend_calculations), output_dir, "04_actual_reactor_metrics_vs_volume")
    plt.close("all")

    missing_map_volumes = [volume for volume in DEFAULT_MAP_VOLUMES_ML if volume not in volumes_ml]
    selected_calculations = [calculate(volume, N_AZIMUTH, selected_z_panels) for volume in DEFAULT_MAP_VOLUMES_ML]
    if missing_map_volumes:
        print(f"  selected maps add required volumes absent from custom trend list: {missing_map_volumes}")
    x_lim = _common_bulk_limit(selected_calculations)
    print(f"\nCOMMON MAP SCALE: equal-fill mixture, weighted |x_parallel| p99 rounded up to 0.01 -> x_lim={x_lim:.4f}")
    maps = []
    for item in selected_calculations:
        map_result = _evaluate_map(
            item, output_dir, production_m, provenance, profile_guard
        )
        maps.append(map_result)
        finite = map_result.x_parallel[np.isfinite(map_result.x_parallel)]
        saturated = float(np.mean(np.abs(finite) > x_lim)) if len(finite) else 0.0
        print(f"  map {item.fill_volume_ml:g} mL: pixels={len(finite)}, saturated={saturated:.3%}, time={map_result.runtime_seconds:.2f}s, cache={map_result.npz_path}")
    figure_paths += _save_figure(_maps_figure(plt, maps, production_mm, x_lim), output_dir, "02_actual_reactor_fill_maps")
    plt.close("all")
    cdf_items = [
        next(item for item in selected_calculations if item.fill_volume_ml == volume)
        for volume in CDF_VOLUMES_ML
    ]
    cdf_cache_paths = [
        _save_volume_sample_cache(item, output_dir, provenance, profile_guard)
        for item in cdf_items
    ]
    figure_paths += _save_figure(
        _cdf_figure(plt, cdf_items), output_dir, "05_actual_reactor_weighted_cdf"
    )
    plt.close("all")

    interpretation = _interpretation(trend_calculations, production_mm)
    summary = {
        "stage": "S7-A/B/C1",
        "stl_path": str(stl.path),
        "provenance": {
            **provenance,
            "profile_extraction_method": PROFILE_EXTRACTION_METHOD,
            "profile_production_nodes": profile_guard.production_nodes,
            "profile_reference_nodes": profile_guard.reference_nodes,
            "profile_section_subdivisions": PROFILE_SUBDIVISIONS,
            "reference_profile_section_subdivisions": REFERENCE_PROFILE_SUBDIVISIONS,
        },
        "stl": asdict(diagnostics),
        "profile_guard": asdict(profile_guard),
        "stl_profile_volume_difference_mm3": mismatch_mm3,
        "stl_profile_relative_volume_difference": mismatch_mm3 / diagnostics.volume_mm3,
        "fill_levels": fill_rows,
        "surface_mesh_guard_differences": mesh_differences,
        "surface_mesh_guard_passed": _guard_passes(mesh_differences),
        "volume_sampling_guard_differences": sampling_differences,
        "volume_sampling_guard_passed": _guard_passes(sampling_differences),
        "selected_controls": {"solver": SOLVER_NAME, "n_azimuth": N_AZIMUTH, "z_panels": selected_z_panels, "z_order": Z_ORDER, "radial_panels": RADIAL_PANELS, "radial_order": RADIAL_ORDER},
        "surface_mesh_by_fill": [
            {
                key: row[key]
                for key in (
                    "fill_volume_ml",
                    "fill_height_mm",
                    "liquid_profile_nodes",
                    "n_azimuth",
                    "wall_triangles",
                    "bottom_triangles",
                    "free_surface_triangles",
                    "total_surface_triangles",
                )
            }
            for row in metric_rows
        ],
        "common_map_scale_procedure": "equal-fill mixture weighted absolute-value p99, rounded upward to 0.01",
        "common_map_x_limit": x_lim,
        "cdf_volume_sample_fills_ml": list(CDF_VOLUMES_ML),
        "cdf_x_limits": list(_cdf_axis_limits(cdf_items)),
        "interpretation": interpretation,
        "outputs": {
            "metrics_csv": str(metrics_csv),
            "profile_csv": str(profile_csv),
            "fill_levels_csv": str(fill_csv),
            "profile_npz": str(output_dir / "actual_reactor_profile.npz"),
            "map_npz": [str(item.npz_path) for item in maps],
            "volume_sample_npz": [str(path) for path in cdf_cache_paths],
            "figures": figure_paths,
        },
        "caveats": [
            "uniform axial magnetization",
            "flat liquid free surface; meniscus ignored",
            "STL reduced to an axisymmetric area-equivalent r(z) profile",
            "STL approximates the fabricated reactor",
            "x_parallel is dimensionless",
            "B_DDF,z = mu0 M_z x_parallel",
            "only filled liquid is magnetized; the full outline is visual context",
        ],
    }
    summary_path = output_dir / "actual_reactor_study_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nBULK TRENDS")
    for item in trend_calculations:
        stats = item.statistics
        print(f"  {item.fill_volume_ml:3.1f} mL: mean={stats.mean:+.7f}, std={stats.std:.7f}, rms={stats.rms:.7f}, mean_abs={stats.mean_abs:.7f}, p95-p05={stats.p95_minus_p05:.7f}")
    print("\nPHYSICAL INTERPRETATION")
    print(f"  rounded-bottom transition extends to about {interpretation['cylindrical_section_start_height_mm']:.3f} mm and contains {interpretation['volume_below_cylindrical_section_ml']:.3f} mL; it therefore dominates 0.5 mL and remains a major fraction at 1 mL")
    print(f"  more than half the liquid lies in the approximately cylindrical section above about {interpretation['volume_where_more_than_half_lies_above_bottom_transition_ml']:.3f} mL")
    print(f"  mean: {interpretation['mean_first']:+.7f} -> {interpretation['mean_last']:+.7f}; std: {interpretation['std_first']:.7f} -> {interpretation['std_last']:.7f}; p95-p05: {interpretation['p95_minus_p05_first']:.7f} -> {interpretation['p95_minus_p05_last']:.7f}")
    print(f"  5 mL fills {interpretation['five_ml_height_fraction']:.3%} of total reactor height")
    print(f"  largest discrete trend slopes: {interpretation['largest_discrete_slopes']}")
    print("  increasing fill is more cylinder-like as the bottom-transition volume is diluted; homogeneity must be judged from the reported std and p95-p05 trends, not the mean alone")
    print("\nCAVEATS")
    for caveat in summary["caveats"]:
        print(f"  - {caveat}")
    print("\nOUTPUTS")
    print(f"  metrics CSV ({len(metric_rows)} records): {metrics_csv}")
    print(f"  profile CSV: {profile_csv}")
    print(f"  fill levels CSV: {fill_csv}")
    print(f"  map caches ({len(maps)}): {[str(item.npz_path) for item in maps]}")
    print(f"  volume-sample caches ({len(cdf_cache_paths)}): {[str(path) for path in cdf_cache_paths]}")
    print(f"  figures: {figure_paths}")
    print(f"  machine-readable summary: {summary_path}")


if __name__ == "__main__":
    main()
