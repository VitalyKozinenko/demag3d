import json

import numpy as np

from demag3d import axisymmetric_spatial_grid
from examples.reactor_spatial_ddf_export import SCHEMA_NAME, _npz_arrays, write_export


def test_npz_schema_arrays_match_spatial_grid(tmp_path):
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=3, n_q=2)
    x_parallel = np.linspace(-0.1, 0.1, grid.n_cells)
    path = tmp_path / "grid.npz"

    write_export(path, grid, x_parallel, fill_volume_ml=1.0, fill_height_m=2.0)

    with np.load(path) as payload:
        assert set(payload.files) == set(
            _npz_arrays(grid, x_parallel, 1.0, 2.0)
        )
        assert payload["positions_mm"].shape == (6, 3)
        assert payload["positions_m"].shape == (6, 3)
        assert payload["x_parallel"].shape == (6,)
        assert payload["fill_volume_ml"] == 1.0
        assert payload["fill_height_mm"] == 2000.0
        np.testing.assert_array_equal(payload["cell_id"], np.arange(6))


def test_json_schema_identifier_is_stable(tmp_path):
    metadata = {"schema": {"name": SCHEMA_NAME, "version": "1.0"}}
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["schema"]["name"] == "demag3d.spatial_ddf_grid"
