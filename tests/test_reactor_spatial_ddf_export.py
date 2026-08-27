import json

import numpy as np

from demag3d import axisymmetric_spatial_grid
from examples import reactor_spatial_ddf_export as spatial_export
from examples.reactor_spatial_ddf_export import (
    SCHEMA_NAME,
    _model_b_contract_metadata,
    _npz_arrays,
    write_export,
)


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


def test_grid_metadata_records_finalized_model_b_source_volume_contract():
    contract = _model_b_contract_metadata()

    assert contract["source_cell_volume_folded_into_K_ij"] is True
    assert contract["downstream_operation"] == "q = K @ m"
    assert "DO NOT multiply" in contract["usage_warning"]
    assert "undecided" not in json.dumps(contract).lower()


def test_pre_generation_provenance_is_graceful_without_git(monkeypatch):
    monkeypatch.setattr(
        spatial_export,
        "_repository_provenance",
        lambda: {"commit": "unavailable", "tags_at_commit": []},
    )

    def unavailable_git(*args, **kwargs):
        raise OSError("git is unavailable")

    monkeypatch.setattr(spatial_export.subprocess, "run", unavailable_git)

    provenance = spatial_export._repository_provenance_before_generation()

    assert provenance["commit"] == "unavailable"
    assert provenance["tags_at_commit"] == []
    assert provenance["source_tree_clean_before_generation"] is None
    assert provenance["status_porcelain_before_generation"] is None
