import hashlib
import json

import numpy as np

from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_adex_passive_replay import replay_passive_specimen


def _synthetic_rc_specimen(tmp_path):
    specimen_id = 778
    npz_path = tmp_path / f"specimen_{specimen_id}_derived_sweeps.npz"
    manifest_path = tmp_path / f"specimen_{specimen_id}_manifest.json"
    arrays = {}
    rows = []
    sample_count = 1000
    for index, current in enumerate((-120.0, -100.0, -80.0, -60.0, -40.0)):
        sweep_number = index + 1
        stimulus = np.zeros(sample_count, dtype=np.float64)
        stimulus[200:700] = current
        voltage = np.full(sample_count, -70.0, dtype=np.float64)
        time = np.arange(500, dtype=np.float64)
        voltage[200:700] = -70.0 + current / 10.0 * (1.0 - np.exp(-time / 10.0))
        arrays[f"sweep_{sweep_number}_stimulus_pA"] = stimulus
        arrays[f"sweep_{sweep_number}_response_mV"] = voltage
        rows.append({
            "sweep_number": sweep_number,
            "sampling_rate_hz": 1000.0,
            "dt_ms": 1.0,
            "selected_index_range": [100, 1099],
            "split": "train",
            "allen_sweep_metadata": {
                "stimulus_name": "Long Square",
                "stimulus_start_time": 0.3,
                "stimulus_duration": 0.5,
            },
        })
    np.savez_compressed(npz_path, **arrays)
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    manifest = {
        "dataset_id": "allen-cell-types",
        "species_filter": "mouse",
        "specimen_id": specimen_id,
        "specimen_metadata": {
            "species": "Mus musculus",
            "structure_area_abbrev": "VISp",
            "transgenic_line": "Synthetic-Cre",
        },
        "derived_artifact": {"sha256": digest},
        "sweeps": rows,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return npz_path, manifest_path


def test_calibrated_passive_adex_improves_held_out_rc_replay(tmp_path):
    npz_path, manifest_path = _synthetic_rc_specimen(tmp_path)
    manifest, sweeps = load_specimen(npz_path, manifest_path)
    report = replay_passive_specimen(manifest, sweeps)

    assert report["status"] == "replayed"
    assert report["replay_configuration"]["autograd_enabled"] is False
    assert report["replay_configuration"]["adaptation_coupling_nS"] == 0.0
    assert report["replay_configuration"]["spike_adaptation_pA"] == 0.0
    assert report["validation"]["sweep_count"] == 1
    assert report["test"]["sweep_count"] == 1
    assert (
        report["validation"]["candidate_mean_rmse_mV"]
        < report["validation"]["default_mean_rmse_mV"]
    )
    assert (
        report["test"]["candidate_mean_rmse_mV"]
        < report["test"]["default_mean_rmse_mV"]
    )
    assert report["interpretation"]["parameters_applied_to_live_model"] is False


def test_replay_refuses_insufficient_passive_fit(tmp_path):
    specimen_id = 779
    arrays = {}
    rows = []
    for index, current in enumerate((-100.0, -80.0, -60.0, -40.0)):
        sweep_number = index + 1
        stimulus = np.zeros(1000, dtype=np.float64)
        stimulus[200:700] = current
        voltage = np.full(1000, -70.0, dtype=np.float64)
        time = np.arange(500, dtype=np.float64)
        voltage[200:700] = -70.0 + current / 10.0 * (1.0 - np.exp(-time / 10.0))
        arrays[f"sweep_{sweep_number}_stimulus_pA"] = stimulus
        arrays[f"sweep_{sweep_number}_response_mV"] = voltage
        rows.append({
            "sweep_number": sweep_number,
            "sampling_rate_hz": 1000.0,
            "dt_ms": 1.0,
            "selected_index_range": [100, 1099],
            "split": "train",
            "allen_sweep_metadata": {
                "stimulus_name": "Long Square",
                "stimulus_start_time": 0.3,
                "stimulus_duration": 0.5,
            },
        })
    manifest = {
        "specimen_id": specimen_id,
        "sweeps": rows,
        "specimen_metadata": {"species": "Mus musculus"},
    }
    sweeps = {
        index + 1: (
            arrays[f"sweep_{index + 1}_stimulus_pA"],
            arrays[f"sweep_{index + 1}_response_mV"],
        )
        for index in range(4)
    }
    report = replay_passive_specimen(manifest, sweeps)
    assert report["status"] == "insufficient_passive_fit"
    assert report["replay"] is None
