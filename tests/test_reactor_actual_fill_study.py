import numpy as np

from demag3d.geometry import triangulated_surface_of_revolution
from examples.reactor_actual_fill_study import (
    _surface_mesh_counts,
    fill_height_for_volume,
    profile_volume_below,
    truncate_profile,
)


def test_fill_height_inverts_analytical_cylinder_volume():
    radius = 2.5
    height = 7.0
    profile = np.array([[0.0, radius], [height, radius]])
    target_height = 3.25
    target_volume = np.pi * radius**2 * target_height

    calculated = fill_height_for_volume(profile, target_volume)

    assert np.isclose(calculated, target_height, rtol=0.0, atol=1.0e-13)
    assert np.isclose(profile_volume_below(profile, calculated), target_volume)


def test_fill_height_inverts_analytical_cone_volume():
    radius = 3.0
    height = 6.0
    profile = np.array([[0.0, 0.0], [height, radius]])
    target_height = 2.4
    target_volume = np.pi * (radius * target_height / height) ** 2 * target_height / 3.0

    calculated = fill_height_for_volume(profile, target_volume)

    assert np.isclose(calculated, target_height, rtol=0.0, atol=1.0e-13)


def test_truncated_profile_has_interpolated_flat_free_surface():
    profile = np.array([[0.0, 1.0], [2.0, 3.0], [5.0, 4.0]])

    truncated = truncate_profile(profile, 3.5)

    np.testing.assert_allclose(truncated, [[0.0, 1.0], [2.0, 3.0], [3.5, 3.5]])


def _partial_fill_fixture():
    full_profile = np.array([[0.0, 0.6], [0.5, 1.0], [2.0, 1.0]])
    z_fill = 1.25
    liquid_profile = truncate_profile(full_profile, z_fill)
    mesh = triangulated_surface_of_revolution(liquid_profile, n_azimuth=12)
    return full_profile, liquid_profile, mesh, z_fill


def test_partial_fill_mesh_is_closed_outward_and_contains_only_liquid():
    full_profile, liquid_profile, mesh, z_fill = _partial_fill_fixture()

    edges = np.sort(
        np.concatenate(
            (
                mesh.faces[:, [0, 1]],
                mesh.faces[:, [1, 2]],
                mesh.faces[:, [2, 0]],
            )
        ),
        axis=1,
    )
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    face_z = mesh.vertices[mesh.faces, 2]
    bottom = np.all(face_z == liquid_profile[0, 0], axis=1)
    top = np.all(face_z == z_fill, axis=1)

    assert np.all(edge_counts == 2)
    assert mesh.signed_volume > 0.0
    assert np.max(mesh.vertices[:, 2]) == z_fill
    assert not np.any(mesh.vertices[:, 2] == full_profile[-1, 0])
    np.testing.assert_allclose(mesh.face_normals[bottom, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[bottom, 2], -1.0)
    np.testing.assert_allclose(mesh.face_normals[top, :2], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(mesh.face_normals[top, 2], 1.0)

    top_vertices = np.unique(mesh.faces[top])
    top_radii = np.linalg.norm(mesh.vertices[top_vertices, :2], axis=1)
    expected_radius = np.interp(z_fill, full_profile[:, 0], full_profile[:, 1])
    np.testing.assert_allclose(top_radii[top_radii > 0.0], expected_radius)


def test_partial_fill_mesh_counts_and_target_volume_are_recovered():
    full_profile, liquid_profile, mesh, z_fill = _partial_fill_fixture()
    counts = _surface_mesh_counts(
        mesh, z_bottom=float(liquid_profile[0, 0]), z_fill=z_fill
    )
    n_azimuth = 12

    assert counts.wall_triangles == 2 * n_azimuth * (len(liquid_profile) - 1)
    assert counts.bottom_triangles == n_azimuth
    assert counts.free_surface_triangles == n_azimuth
    assert counts.total_surface_triangles == len(mesh.faces) == 72

    target_volume = profile_volume_below(full_profile, z_fill)
    calculated_height = fill_height_for_volume(full_profile, target_volume)
    assert np.isclose(calculated_height, z_fill, rtol=0.0, atol=1.0e-13)
    assert np.isclose(
        profile_volume_below(full_profile, calculated_height), target_volume
    )
