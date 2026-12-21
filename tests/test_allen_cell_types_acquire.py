import json
from pathlib import Path

import numpy as np
import pytest

from data.empirical.allen_cell_types.acquire import (
    acquire_specimen,
    normalize_sweep,
    sha256_file,
    split_for_sweep,
)


def _raw_sweep():
    return {
        "stimulus": np.array([1e-12, 2e-12, 3e-12, 4e-12]),
        "response": np.array([-0.065, -0.064, -0.063, -0.062]),
        "sampling_rate": 20000.0,
        "index_range": [1, 3],
    }


def test_normalize_sweep_converts_units_and_preserves_sample_window():
    metadata, stimulus, response = normalize_sweep(
        _raw_sweep(), specimen_id=123, sweep_number=7
    )
    np.testing.assert_allclose(stimulus, [2.0, 3.0, 4.0])
    np.testing.assert_allclose(response, [-64.0, -63.0, -62.0])
    assert metadata["dt_ms"] == pytest.approx(0.05)
    assert metadata["selected_index_range"] == [1, 3]
    assert metadata["split"] == split_for_sweep(123, 7)


@pytest.mark.parametrize(
    "patch",
    [
        {"sampling_rate": 0},
        {"index_range": [3, 8]},
        {"response": np.array([1.0])},
    ],
)
def test_normalize_sweep_rejects_invalid_data(patch):
    raw = _raw_sweep()
    raw.update(patch)
    with pytest.raises(ValueError):
        normalize_sweep(raw, specimen_id=1, sweep_number=1)


def test_sweep_split_is_deterministic_and_complete_sweep_based():
    assert split_for_sweep(11, 22) == split_for_sweep(11, 22)
    assert split_for_sweep(11, 22) in {"train", "validation", "test"}


class FakeNwbData:
    def get_sweep(self, sweep_number):
        if sweep_number == 0:
            raise KeyError("object 'Sweep_0' doesn't exist")
        result = _raw_sweep()
        result["stimulus"] = result["stimulus"] * sweep_number
        return result


class FakeCache:
    def get_ephys_sweeps(self, specimen_id):
        return [
            {"sweep_number": 3, "stimulus_name": "Long Square"},
            {"sweep_number": 4, "stimulus_name": "Short Square"},
        ]

    def get_ephys_data(self, specimen_id, file_name=None):
        if file_name:
            target = Path(file_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"mock-nwb-payload")
        return FakeNwbData()


def test_acquire_specimen_records_metadata_rows_missing_from_nwb(tmp_path):
    class PlaceholderSweepCache(FakeCache):
        def get_ephys_sweeps(self, specimen_id):
            return [
                {"sweep_number": 0, "stimulus_name": "placeholder"},
                {"sweep_number": 3, "stimulus_name": "Long Square"},
            ]

    manifest = acquire_specimen(
        PlaceholderSweepCache(),
        12345,
        tmp_path,
        mouse_specimen_ids=[12345],
    )

    assert len(manifest["sweeps"]) == 1
    assert manifest["sweeps"][0]["sweep_number"] == 3
    assert manifest["skipped_sweeps"][0]["sweep_number"] == 0
    assert manifest["skipped_sweeps"][0]["reason"] == "missing_nwb_epoch"
    assert manifest["sweep_acquisition_counts"] == {
        "metadata_rows": 2,
        "acquired": 1,
        "skipped_missing_nwb_epoch": 1,
    }


def test_acquire_specimen_writes_npz_and_provenance_manifest(tmp_path):
    specimen_id = 12345
    nwb_dir = tmp_path / "raw" / str(specimen_id)
    nwb_file = nwb_dir / "ephys.nwb"

    manifest = acquire_specimen(
        FakeCache(),
        specimen_id,
        tmp_path,
        mouse_specimen_ids=[specimen_id],
        specimen_metadata={"id": specimen_id, "species": "mouse"},
    )

    manifest_path = tmp_path / f"specimen_{specimen_id}_manifest.json"
    artifact_path = tmp_path / f"specimen_{specimen_id}_derived_sweeps.npz"
    assert manifest_path.is_file()
    assert artifact_path.is_file()
    assert nwb_file.is_file()
    assert manifest["source_nwb"]["sha256"] == sha256_file(nwb_file)
    assert manifest["source_nwb"]["status"] == "hashed"
    assert len(manifest["sweeps"]) == 2
    assert sum(manifest["split_policy"]["counts"].values()) == 2

    with np.load(artifact_path) as arrays:
        assert "sweep_3_stimulus_pA" in arrays
        assert "sweep_4_response_mV" in arrays
        np.testing.assert_allclose(
            arrays["sweep_3_stimulus_pA"], [6.0, 9.0, 12.0]
        )

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["specimen_metadata"]["species"] == "mouse"
    assert saved["license"]["commercial_use_authorized"] is False


def test_acquire_specimen_rejects_non_mouse_or_unverified_id(tmp_path):
    with pytest.raises(ValueError, match="mouse-only"):
        acquire_specimen(
            FakeCache(),
            999,
            tmp_path,
            mouse_specimen_ids=[123],
        )


def test_duplicate_sweep_numbers_rejected(tmp_path):
    class DuplicateCache(FakeCache):
        def get_ephys_sweeps(self, specimen_id):
            return [{"sweep_number": 1}, {"sweep_number": 1}]

    with pytest.raises(ValueError, match="duplicate"):
        acquire_specimen(
            DuplicateCache(), 123, tmp_path, mouse_specimen_ids=[123]
        )
