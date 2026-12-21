import hashlib
import json

import numpy as np
import pytest

from data.empirical.allen_cell_types.characterize import (
    characterize_long_square,
    load_specimen,
)


def _fixture(tmp_path):
    npz_path = tmp_path / "specimen_123_derived_sweeps.npz"
    manifest_path = tmp_path / "specimen_123_manifest.json"
    stimulus = np.zeros(2000, dtype=np.float64)
    stimulus[900:1400] = 100.0
    voltage = np.full(2000, -65.0, dtype=np.float64)
    voltage[:200] = -55.0
    voltage[700:900] = -70.0
    for spike in (950, 1050, 1200):
        voltage[spike - 1] = -30.0
        voltage[spike] = 20.0
    np.savez_compressed(
        npz_path,
        sweep_7_stimulus_pA=stimulus,
        sweep_7_response_mV=voltage,
    )
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    manifest = {
        "dataset_id": "allen-cell-types",
        "species_filter": "mouse",
        "specimen_id": 123,
        "specimen_metadata": {
            "species": "Mus musculus",
            "structure_area_abbrev": "VISp",
            "structure_layer_name": "5",
            "transgenic_line": "Test-Cre",
        },
        "derived_artifact": {"sha256": digest},
        "sweeps": [{
            "sweep_number": 7,
            "sampling_rate_hz": 1000.0,
            "dt_ms": 1.0,
            "selected_index_range": [100, 2099],
            "split": "train",
            "allen_sweep_metadata": {
                "stimulus_name": "Long Square",
                "stimulus_start_time": 1.0,
                "stimulus_duration": 0.5,
            },
        }],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return npz_path, manifest_path, manifest


def test_load_specimen_checks_hash_and_sweep_pair(tmp_path):
    npz_path, manifest_path, manifest = _fixture(tmp_path)
    loaded, sweeps = load_specimen(npz_path, manifest_path)
    assert loaded["specimen_id"] == 123
    assert list(sweeps) == [7]
    np.testing.assert_allclose(sweeps[7][0][900:1400], 100.0)

    manifest["derived_artifact"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_specimen(npz_path, manifest_path)


def test_characterization_uses_recorded_step_and_reports_discrete_threshold(tmp_path):
    npz_path, manifest_path, _ = _fixture(tmp_path)
    manifest, sweeps = load_specimen(npz_path, manifest_path)
    report = characterize_long_square(manifest, sweeps)

    assert report["specimen_id"] == 123
    assert report["sweep_count"] == 1
    assert report["observed_first_spiking_current_pA"] == pytest.approx(100.0)
    assert report["observed_first_spiking_current_is_continuous_rheobase"] is False
    sweep = report["sweeps"][0]
    assert sweep["injected_current_pA"] == pytest.approx(100.0)
    assert sweep["baseline_voltage_mV"] == pytest.approx(-70.0)
    assert sweep["spike_count"] == 3
    assert sweep["firing_rate_hz"] == pytest.approx(6.0)
    assert sweep["interspike_intervals_ms"] == [100.0, 150.0]
    assert sweep["spike_frequency_adaptation_index"] == pytest.approx(0.5)


def test_characterization_ignores_non_long_square_protocols(tmp_path):
    npz_path, manifest_path, manifest = _fixture(tmp_path)
    manifest["sweeps"][0]["allen_sweep_metadata"]["stimulus_name"] = "Ramp"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, sweeps = load_specimen(npz_path, manifest_path)
    report = characterize_long_square(loaded, sweeps)
    assert report["sweep_count"] == 0
    assert report["observed_first_spiking_current_pA"] is None


def test_loader_rejects_non_mouse_and_mismatched_arrays(tmp_path):
    npz_path, manifest_path, manifest = _fixture(tmp_path)
    manifest["species_filter"] = "human"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="mouse specimens only"):
        load_specimen(npz_path, manifest_path)
