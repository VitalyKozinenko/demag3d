import hashlib
import json
import sys

import numpy as np

from demag3d import axisymmetric_spatial_grid, build_axisymmetric_ddf_kernel
from examples.reactor_spatial_ddf_export import write_export
from examples.reactor_spatial_ddf_kernel import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    _arguments,
    _kernel_handover_metadata,
    _write_json,
    _write_npz,
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_kernel_npz_json_handover_contract_matches_grid_artifact(tmp_path):
    profile = np.array([[0.0, 1.0], [2.0, 1.0]])
    grid = axisymmetric_spatial_grid(profile, n_z=2, n_q=2)
    x_parallel = np.linspace(-0.1, 0.1, grid.n_cells)
    grid_path = tmp_path / "grid.npz"
    write_export(grid_path, grid, x_parallel, fill_volume_ml=2.0, fill_height_m=2.0)
    grid_sha256 = _sha256(grid_path)

    result = build_axisymmetric_ddf_kernel(grid, n_azimuth=24)
    kernel_path = tmp_path / "kernel.npz"
    _write_npz(
        kernel_path,
        grid,
        result.kernel,
        x_parallel,
        result.uniform_response,
        fill_height_m=2.0,
    )
    metadata = {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        **_kernel_handover_metadata(grid_sha256),
        "grid": {
            "sha256": grid_sha256,
            "n_cells": grid.n_cells,
            "ordering": "zero-based cell_id = axial_index * n_q + q_index; axial-major then q-major",
        },
    }
    json_path = tmp_path / "kernel.json"
    _write_json(json_path, metadata)

    with np.load(grid_path) as grid_payload, np.load(kernel_path) as kernel_payload:
        assert kernel_payload["kernel"].shape == (grid.n_cells, grid.n_cells)
        np.testing.assert_array_equal(kernel_payload["cell_id"], np.arange(grid.n_cells))
        np.testing.assert_array_equal(
            kernel_payload["cell_id"], grid_payload["cell_id"]
        )
        np.testing.assert_array_equal(
            kernel_payload["axial_index"], grid_payload["axial_index"]
        )
        np.testing.assert_array_equal(
            kernel_payload["q_index"], grid_payload["q_index"]
        )
        np.testing.assert_array_equal(
            kernel_payload["positions_m"], grid_payload["positions_m"]
        )
        np.testing.assert_array_equal(
            kernel_payload["cell_volume_m3"], grid_payload["cell_volume_m3"]
        )

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    contract = loaded["kernel_contract"]
    assert loaded["schema"] == {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}
    assert loaded["input_grid_sha256"] == _sha256(grid_path)
    assert loaded["grid"]["sha256"] == loaded["input_grid_sha256"]
    assert contract["rows"] == "target cells"
    assert contract["columns"] == "source cells"
    assert contract["equation"] == "q_i,a = sum_j K_ij m_j,a"
    assert contract["downstream_operation"] == "q = K @ m"
    assert contract["source_volume_folded_into_kernel"] is True
    assert "1/3" in contract["self_cell"]
    assert contract["B0_quantization_axis"] == "+z"
    assert contract["units"] == "dimensionless"
    assert contract["geometry_free_D0_required"] is True
    assert "undecided" not in json.dumps(loaded).lower()


def test_kernel_cli_accepts_final_192_sector_production_selection(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["reactor_spatial_ddf_kernel.py", "--n-azimuth", "192"],
    )

    assert _arguments().n_azimuth == 192
