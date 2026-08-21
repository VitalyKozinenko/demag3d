"""Tests for numerical and Matplotlib axisymmetric visualization helpers."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

from demag3d import (
    AxisymmetricFieldMap,
    AxisymmetricGrid,
    axisymmetric_grid_from_profile,
    axisymmetric_target_clip_polygon,
    axisymmetric_target_outline,
    evaluate_axisymmetric_field_map,
    plot_axis_centerline,
    plot_axisymmetric_scalar_map,
    prepare_axisymmetric_scalar_map,
    resolve_axisymmetric_quantity,
)
from demag3d.geometry import (
    hemispherical_bottom_profile,
    triangulated_surface_of_revolution,
)
from demag3d.solvers import TriangleQuadratureSolver

try:
    import matplotlib
except ImportError:
    matplotlib = None
else:
    matplotlib.use("Agg")


CYLINDER_PROFILE = np.array([[0.0, 1.0], [4.0, 1.0]])


def _synthetic_map(
    magnetization: tuple[float, float, float] = (0.0, 0.0, 2.0),
) -> AxisymmetricFieldMap:
    grid = axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=4, n_z=5)
    i_z, i_r = np.indices(grid.shape)
    field = np.empty(grid.shape + (3,))
    field[..., 0] = 10.0 * i_z + i_r
    field[..., 1] = -20.0 * i_z + 2.0 * i_r
    field[..., 2] = 100.0 * i_z + 3.0 * i_r
    return AxisymmetricFieldMap(grid, magnetization, field)


@pytest.mark.parametrize(
    ("quantity", "label", "units"),
    [
        ("H_r", "H_r", "A/m"),
        ("H_phi", "H_phi", "A/m"),
        ("H_z", "H_z", "A/m"),
        ("B_DDF_r", "B_DDF,r", "T"),
        ("B_DDF_phi", "B_DDF,phi", "T"),
        ("B_DDF_z", "B_DDF,z", "T"),
        ("N_parallel", "N_parallel", None),
        ("x_parallel", "x_parallel", None),
    ],
)
def test_quantity_resolution_uses_correct_values_labels_and_units(
    quantity: str, label: str, units: str | None
) -> None:
    field_map = _synthetic_map()
    resolved = resolve_axisymmetric_quantity(field_map, quantity)

    np.testing.assert_array_equal(
        resolved.values, getattr(field_map, quantity)
    )
    assert resolved.label == label
    assert resolved.units == units
    expected_display = label if units is None else f"{label} [{units}]"
    assert resolved.display_label == expected_display


def test_quantity_resolution_rejects_unknown_name_with_valid_choices() -> None:
    with pytest.raises(ValueError, match="valid choices.*H_r.*x_parallel"):
        resolve_axisymmetric_quantity(_synthetic_map(), "temperature")


@pytest.mark.parametrize(
    ("profile", "has_bottom_cap", "has_top_cap"),
    [
        (np.array([[0.0, 1.0], [2.0, 1.0]]), True, True),
        (np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]]), False, True),
        (np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]]), True, False),
        (hemispherical_bottom_profile(1.0, 1.0, n_bottom=4), False, True),
    ],
    ids=["flat-cylinder", "bottom-tip", "top-tip", "hemispherical-bottom"],
)
def test_half_plane_target_outline_has_profile_caps_and_no_axis_wall(
    profile: np.ndarray, has_bottom_cap: bool, has_top_cap: bool
) -> None:
    grid = axisymmetric_grid_from_profile(profile, n_r=3, n_z=5)
    segments = axisymmetric_target_outline(grid)

    np.testing.assert_array_equal(
        segments[0], np.column_stack((profile[:, 1], profile[:, 0]))
    )
    expected_count = 1 + has_bottom_cap + has_top_cap
    assert len(segments) == expected_count
    expected_caps = []
    if has_bottom_cap:
        expected_caps.append(
            np.array([[0.0, profile[0, 0]], [profile[0, 1], profile[0, 0]]])
        )
    if has_top_cap:
        expected_caps.append(
            np.array(
                [[0.0, profile[-1, 0]], [profile[-1, 1], profile[-1, 0]]]
            )
        )
    for actual, expected in zip(segments[1:], expected_caps):
        np.testing.assert_array_equal(actual, expected)
    assert not any(
        np.all(segment[:, 0] == 0.0)
        and np.ptp(segment[:, 1]) == profile[-1, 0] - profile[0, 0]
        for segment in segments
    )


@pytest.mark.parametrize(
    ("profile", "has_bottom_cap", "has_top_cap"),
    [
        (np.array([[0.0, 1.0], [2.0, 1.0]]), True, True),
        (np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]]), False, True),
        (np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]]), True, False),
        (hemispherical_bottom_profile(1.0, 1.0, n_bottom=4), False, True),
    ],
    ids=["flat-cylinder", "bottom-tip", "top-tip", "hemispherical-bottom"],
)
def test_full_target_outline_mirrors_profile_and_spans_caps(
    profile: np.ndarray, has_bottom_cap: bool, has_top_cap: bool
) -> None:
    grid = axisymmetric_grid_from_profile(profile, n_r=3, n_z=5)
    segments = axisymmetric_target_outline(grid, full_cross_section=True)

    np.testing.assert_array_equal(
        segments[0], np.column_stack((profile[:, 1], profile[:, 0]))
    )
    np.testing.assert_array_equal(
        segments[1], np.column_stack((-profile[:, 1], profile[:, 0]))
    )
    assert len(segments) == 2 + has_bottom_cap + has_top_cap
    expected_caps = []
    if has_bottom_cap:
        expected_caps.append(
            np.array(
                [
                    [-profile[0, 1], profile[0, 0]],
                    [profile[0, 1], profile[0, 0]],
                ]
            )
        )
    if has_top_cap:
        expected_caps.append(
            np.array(
                [
                    [-profile[-1, 1], profile[-1, 0]],
                    [profile[-1, 1], profile[-1, 0]],
                ]
            )
        )
    for actual, expected in zip(segments[2:], expected_caps):
        np.testing.assert_array_equal(actual, expected)


def test_target_clip_polygons_close_exact_half_and_full_liquid_domains() -> None:
    profile = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_grid_from_profile(profile, n_r=3, n_z=5)

    half = axisymmetric_target_clip_polygon(grid)
    full = axisymmetric_target_clip_polygon(
        grid, full_cross_section=True
    )

    np.testing.assert_array_equal(
        half,
        np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [1.0, 2.0],
                [0.0, 2.0],
                [0.0, 0.0],
            ]
        ),
    )
    np.testing.assert_array_equal(
        full,
        np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [1.0, 2.0],
                [-1.0, 2.0],
                [-1.0, 1.0],
                [0.0, 0.0],
            ]
        ),
    )
    assert not half.flags.writeable
    assert not full.flags.writeable

    outline = axisymmetric_target_outline(grid)
    assert not any(
        np.all(segment[:, 0] == 0.0)
        and np.ptp(segment[:, 1]) == profile[-1, 0] - profile[0, 0]
        for segment in outline
    )


def test_non_square_half_plane_preparation_preserves_iz_ir_indexing() -> None:
    field_map = _synthetic_map()
    prepared = prepare_axisymmetric_scalar_map(field_map, "H_z")

    assert field_map.grid.shape == (5, 4)
    assert prepared.values.shape == (5, 4)
    np.testing.assert_array_equal(prepared.horizontal, field_map.grid.r)
    np.testing.assert_array_equal(prepared.z, field_map.grid.z)
    for i_z, i_r in zip(*np.nonzero(field_map.grid.valid_mask)):
        assert prepared.values[i_z, i_r] == 100.0 * i_z + 3.0 * i_r


@pytest.mark.parametrize(
    "quantity", ["H_z", "B_DDF_z", "N_parallel", "x_parallel"]
)
def test_full_cross_section_even_quantities_are_mirrored(quantity: str) -> None:
    prepared = prepare_axisymmetric_scalar_map(
        _synthetic_map(), quantity, full_cross_section=True
    )
    n_negative = len(prepared.horizontal) // 2

    np.testing.assert_array_equal(
        prepared.values[:, :n_negative],
        prepared.values[:, -1:n_negative:-1],
    )


@pytest.mark.parametrize(
    "quantity", ["H_r", "H_phi", "B_DDF_r", "B_DDF_phi"]
)
def test_full_cross_section_vector_components_have_odd_parity(
    quantity: str,
) -> None:
    prepared = prepare_axisymmetric_scalar_map(
        _synthetic_map(), quantity, full_cross_section=True
    )
    n_negative = len(prepared.horizontal) // 2

    np.testing.assert_array_equal(
        prepared.values[:, :n_negative],
        -prepared.values[:, -1:n_negative:-1],
    )


def test_half_and_full_preparation_preserve_invalid_nan_cells() -> None:
    field_map = _synthetic_map()
    half = prepare_axisymmetric_scalar_map(field_map, "H_z")
    full = prepare_axisymmetric_scalar_map(
        field_map, "H_z", full_cross_section=True
    )
    n_negative = len(field_map.grid.r) - 1

    np.testing.assert_array_equal(
        np.isnan(half.values), ~field_map.grid.valid_mask
    )
    np.testing.assert_array_equal(
        np.isnan(full.values[:, n_negative:]), ~field_map.grid.valid_mask
    )
    np.testing.assert_array_equal(
        np.isnan(full.values[:, :n_negative]),
        (~field_map.grid.valid_mask)[:, :0:-1],
    )


def test_non_axial_m_allows_half_plane_but_rejects_full_cross_section() -> None:
    field_map = _synthetic_map((1.0, 0.0, 1.0))

    prepared = prepare_axisymmetric_scalar_map(field_map, "H_z")
    assert not prepared.full_cross_section
    with pytest.raises(ValueError, match="requires axial magnetization"):
        prepare_axisymmetric_scalar_map(
            field_map, "H_z", full_cross_section=True
        )


@pytest.mark.parametrize(
    ("magnetization", "accepted"),
    [
        ((0.0, 0.0, 1.0), True),
        ((1.0e-15, 0.0, 1.0), True),
        ((1.0e-215, 0.0, 1.0e-200), True),
        ((1.0e-6, 0.0, 1.0), False),
        ((1.0, 0.0, 0.0), False),
        ((0.0, 0.0, 0.0), True),
    ],
    ids=[
        "exact-axial",
        "tiny-relative-transverse",
        "tiny-scale-axial",
        "oblique",
        "pure-transverse",
        "zero",
    ],
)
def test_full_cross_section_uses_scale_safe_axial_tolerance(
    magnetization: tuple[float, float, float], accepted: bool
) -> None:
    field_map = _synthetic_map(magnetization)

    if accepted:
        prepared = prepare_axisymmetric_scalar_map(
            field_map, "H_z", full_cross_section=True
        )
        assert prepared.full_cross_section
    else:
        with pytest.raises(ValueError, match="requires axial magnetization"):
            prepare_axisymmetric_scalar_map(
                field_map, "H_z", full_cross_section=True
            )


def test_zero_m_normalized_quantity_remains_undefined_for_full_plot() -> None:
    field_map = _synthetic_map((0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="undefined for zero magnetization"):
        prepare_axisymmetric_scalar_map(
            field_map, "x_parallel", full_cross_section=True
        )


def test_mirrored_plot_data_match_direct_cartesian_cylinder_fields() -> None:
    profile = np.array([[-1.0, 1.0], [1.0, 1.0]])
    solver = TriangleQuadratureSolver(
        triangulated_surface_of_revolution(profile, n_azimuth=32)
    )
    grid = axisymmetric_grid_from_profile(profile, n_r=5, n_z=5)
    field_map = evaluate_axisymmetric_field_map(
        solver, grid, [0.0, 0.0, 1.0]
    )
    points = np.array([[0.5, 0.0, 0.5], [-0.5, 0.0, 0.5]])
    direct = solver.demagnetizing_field(points, [0.0, 0.0, 1.0])

    assert direct[1, 0] == pytest.approx(-direct[0, 0], abs=5.0e-16)
    assert direct[1, 1] == pytest.approx(-direct[0, 1], abs=5.0e-16)
    assert direct[1, 2] == pytest.approx(direct[0, 2], abs=5.0e-16)

    for quantity, component in (("H_r", 0), ("H_phi", 1), ("H_z", 2)):
        prepared = prepare_axisymmetric_scalar_map(
            field_map, quantity, full_cross_section=True
        )
        i_z = int(np.flatnonzero(prepared.z == 0.5)[0])
        i_plus = int(np.flatnonzero(prepared.horizontal == 0.5)[0])
        i_minus = int(np.flatnonzero(prepared.horizontal == -0.5)[0])
        assert prepared.values[i_z, i_plus] == pytest.approx(
            direct[0, component], abs=5.0e-16
        )
        assert prepared.values[i_z, i_minus] == pytest.approx(
            direct[1, component], abs=5.0e-16
        )


def test_centerline_rejects_grid_without_exact_zero_radius() -> None:
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    r = np.array([0.25, 0.5])
    z = np.array([0.0, 1.0, 2.0])
    inside = np.array([[False, False], [True, True], [False, False]])
    clearance = np.array([[np.nan, np.nan], [0.75, 0.5], [np.nan, np.nan]])
    grid = AxisymmetricGrid(profile, r, z, inside, inside, clearance)
    field_map = AxisymmetricFieldMap(grid, [0.0, 0.0, 1.0], np.zeros((3, 2, 3)))

    if matplotlib is None:
        pytest.skip("Matplotlib is not installed")
    with pytest.raises(ValueError, match="exact r=0"):
        plot_axis_centerline(field_map, "H_z")


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
@pytest.mark.parametrize("quantity", ["x_parallel", "B_DDF_z", "H_z"])
def test_scalar_plot_smoke_labels_colorbar_outline_and_artist_data(
    quantity: str,
) -> None:
    import matplotlib.pyplot as plt

    field_map = _synthetic_map()
    figure, axes, artist, colorbar = plot_axisymmetric_scalar_map(
        field_map, quantity, symmetric_limits=True
    )
    expected = resolve_axisymmetric_quantity(field_map, quantity)

    assert figure is axes.figure
    assert axes.get_xlabel() == "r [m]"
    assert axes.get_ylabel() == "z [m]"
    assert len(axes.lines) == 3
    assert colorbar is not None
    assert colorbar.ax.get_ylabel() == expected.display_label
    actual_artist_data = np.ma.asarray(artist.get_array())
    np.testing.assert_array_equal(
        np.ma.getmaskarray(actual_artist_data), np.isnan(expected.values)
    )
    np.testing.assert_array_equal(
        actual_artist_data.compressed(), expected.values[np.isfinite(expected.values)]
    )
    plt.close(figure)


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
@pytest.mark.parametrize("full_cross_section", [False, True])
def test_scalar_artist_uses_exact_target_clip_path(
    full_cross_section: bool,
) -> None:
    import matplotlib.pyplot as plt

    profile = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_grid_from_profile(profile, n_r=5, n_z=5)
    field_map = AxisymmetricFieldMap(
        grid, [0.0, 0.0, 1.0], np.zeros(grid.shape + (3,))
    )
    figure, axes, artist, _ = plot_axisymmetric_scalar_map(
        field_map,
        "H_z",
        full_cross_section=full_cross_section,
        add_colorbar=False,
    )
    figure.canvas.draw()

    clip = artist.get_clip_path()
    assert clip is not None
    display_vertices = clip.get_fully_transformed_path().vertices
    actual_vertices = axes.transData.inverted().transform(display_vertices)
    expected_vertices = axisymmetric_target_clip_polygon(
        grid, full_cross_section=full_cross_section
    )
    np.testing.assert_allclose(actual_vertices, expected_vertices, atol=1.0e-14)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(artist.get_array()),
        np.isnan(
            prepare_axisymmetric_scalar_map(
                field_map, "H_z", full_cross_section=full_cross_section
            ).values
        ),
    )
    plt.close(figure)


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
@pytest.mark.parametrize(
    ("quantity", "half_label", "full_label"),
    [
        ("H_r", "H_r [A/m]", "H_x [A/m]"),
        ("H_phi", "H_phi [A/m]", "H_y [A/m]"),
        ("B_DDF_r", "B_DDF,r [T]", "B_DDF,x [T]"),
        ("B_DDF_phi", "B_DDF,phi [T]", "B_DDF,y [T]"),
    ],
)
def test_colorbar_uses_native_half_and_cartesian_full_component_labels(
    quantity: str, half_label: str, full_label: str
) -> None:
    import matplotlib.pyplot as plt

    half_figure, _, _, half_colorbar = plot_axisymmetric_scalar_map(
        _synthetic_map(), quantity
    )
    full_figure, _, _, full_colorbar = plot_axisymmetric_scalar_map(
        _synthetic_map(), quantity, full_cross_section=True
    )

    assert half_colorbar is not None
    assert full_colorbar is not None
    assert half_colorbar.ax.get_ylabel() == half_label
    assert full_colorbar.ax.get_ylabel() == full_label
    plt.close(half_figure)
    plt.close(full_figure)


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
def test_full_plot_uses_signed_x_and_rejects_non_axial_map() -> None:
    import matplotlib.pyplot as plt

    figure, axes, _, colorbar = plot_axisymmetric_scalar_map(
        _synthetic_map(),
        "x_parallel",
        full_cross_section=True,
        add_colorbar=False,
    )
    assert axes.get_xlabel() == "x [m]"
    assert len(axes.lines) == 4
    assert colorbar is None
    plt.close(figure)

    non_axial = _synthetic_map((1.0, 0.0, 1.0))
    half_figure, _, _, _ = plot_axisymmetric_scalar_map(
        non_axial, "H_z", add_colorbar=False
    )
    plt.close(half_figure)
    with pytest.raises(ValueError, match="requires axial magnetization"):
        plot_axisymmetric_scalar_map(
            non_axial, "H_z", full_cross_section=True
        )


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
def test_symmetric_limits_handle_all_zero_and_all_nan_maps() -> None:
    import matplotlib.pyplot as plt

    zero_map = AxisymmetricFieldMap(
        axisymmetric_grid_from_profile(CYLINDER_PROFILE, n_r=3, n_z=3),
        [0.0, 0.0, 1.0],
        np.zeros((3, 3, 3)),
    )
    for add_colorbar in (False, True):
        zero_figure, _, zero_artist, _ = plot_axisymmetric_scalar_map(
            zero_map,
            "H_z",
            symmetric_limits=True,
            add_colorbar=add_colorbar,
        )
        assert zero_artist.get_clim() == (-1.0, 1.0)
        np.testing.assert_array_equal(
            zero_artist.get_array().compressed(), 0.0
        )
        plt.close(zero_figure)

    empty_map = AxisymmetricFieldMap(
        axisymmetric_grid_from_profile(
            CYLINDER_PROFILE,
            n_r=3,
            n_z=3,
            target_boundary_margin=10.0,
        ),
        [0.0, 0.0, 1.0],
        np.zeros((3, 3, 3)),
    )
    empty_figure, _, empty_artist, _ = plot_axisymmetric_scalar_map(
        empty_map, "H_z", symmetric_limits=True
    )
    assert np.all(np.ma.getmaskarray(empty_artist.get_array()))
    plt.close(empty_figure)


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
def test_centerline_uses_only_valid_exact_axis_cells() -> None:
    import matplotlib.pyplot as plt

    field_map = _synthetic_map()
    figure, axes, artist = plot_axis_centerline(field_map, "x_parallel")
    valid = field_map.grid.valid_mask[:, 0]

    np.testing.assert_array_equal(artist.get_xdata(), field_map.grid.z[valid])
    np.testing.assert_array_equal(
        artist.get_ydata(), field_map.x_parallel[valid, 0]
    )
    assert axes.get_xlabel() == "z [m]"
    assert axes.get_ylabel() == "x_parallel"
    plt.close(figure)


@pytest.mark.skipif(matplotlib is None, reason="Matplotlib is not installed")
def test_centerline_rejects_exact_axis_with_no_valid_samples() -> None:
    field_map = AxisymmetricFieldMap(
        axisymmetric_grid_from_profile(
            CYLINDER_PROFILE,
            n_r=3,
            n_z=3,
            target_boundary_margin=10.0,
        ),
        [0.0, 0.0, 1.0],
        np.zeros((3, 3, 3)),
    )

    with pytest.raises(ValueError, match="no valid r=0 centerline samples"):
        plot_axis_centerline(field_map, "H_z")


def test_plotting_without_matplotlib_has_install_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def blocked_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError("blocked for optional-dependency test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match=r"install demag3d\[plot\]"):
        plot_axisymmetric_scalar_map(_synthetic_map(), "H_z")
