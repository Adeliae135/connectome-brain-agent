import hashlib
import json

import numpy as np
import pytest

from evaluation.allen_passive_calibration import (
    analyze_passive_specimen,
    extract_passive_sweeps,
    fit_passive_parameters,
)
from data.empirical.allen_cell_types.characterize import load_specimen


def _synthetic_specimen(tmp_path, current_levels=(-120.0, -100.0, -80.0, -60.0, -40.0)):
    specimen_id = 777
    npz_path = tmp_path / f"specimen_{specimen_id}_derived_sweeps.npz"
    manifest_path = tmp_path / f"specimen_{specimen_id}_manifest.json"
    arrays = {}
    rows = []
    sample_count = 1000
    dt_ms = 1.0
    for index, current in enumerate(current_levels):
        sweep_number = index + 1
        stimulus = np.zeros(sample_count, dtype=np.float64)
        stimulus[200:700] = current
        voltage = np.full(sample_count, -70.0, dtype=np.float64)
        time = np.arange(500, dtype=np.float64) * dt_ms
        response = -70.0 + current / 10.0 * (1.0 - np.exp(-time / 10.0))
        voltage[200:700] = response
        arrays[f"sweep_{sweep_number}_stimulus_pA"] = stimulus
        arrays[f"sweep_{sweep_number}_response_mV"] = voltage
        rows.append({
            "specimen_id": specimen_id,
            "sweep_number": sweep_number,
            "sampling_rate_hz": 1000.0,
            "dt_ms": dt_ms,
            "selected_index_range": [100, 1099],
            "split": "train" if index % 2 == 0 else "test",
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


def test_passive_fit_recovers_known_rc_parameters_and_holds_out_current_levels(tmp_path):
    npz_path, manifest_path = _synthetic_specimen(tmp_path)
    manifest, sweeps = load_specimen(npz_path, manifest_path)
    measurements = extract_passive_sweeps(manifest, sweeps)
    report = fit_passive_parameters(measurements)

    assert report["status"] == "candidate_fit_not_applied"
    assert report["parameters_applied"] is False
    parameters = report["candidate_parameters"]
    assert parameters["resting_potential_mV"] == pytest.approx(-70.0, abs=0.05)
    assert parameters["leak_conductance_nS"] == pytest.approx(10.0, rel=0.03)
    assert parameters["membrane_time_constant_ms"] == pytest.approx(10.0, rel=0.03)
    assert parameters["capacitance_pF"] == pytest.approx(100.0, rel=0.06)

    split = report["calibration_split"]
    assert len(split["train_current_levels_pA"]) == 3
    assert len(split["validation_current_levels_pA"]) == 1
    assert len(split["test_current_levels_pA"]) == 1
    assert report["fit_quality"]["validation"]["sweep_count"] == 1
    assert report["fit_quality"]["test"]["sweep_count"] == 1


def test_passive_split_keeps_repeats_at_same_current_together(tmp_path):
    npz_path, manifest_path = _synthetic_specimen(
        tmp_path, current_levels=(-120.0, -100.0, -100.0, -80.0, -60.0, -40.0)
    )
    manifest, sweeps = load_specimen(npz_path, manifest_path)
    measurements = extract_passive_sweeps(manifest, sweeps)
    assignments = {}
    for item in measurements:
        level = round(item.injected_current_pA, 1)
        assignments.setdefault(level, set()).add(item.calibration_split)
    assert all(len(partitions) == 1 for partitions in assignments.values())


def test_passive_fit_refuses_too_few_current_levels():
    from evaluation.allen_passive_calibration import PassiveSweep

    measurements = [
        PassiveSweep(
            specimen_id=1,
            sweep_number=index + 1,
            original_split="train",
            calibration_split="insufficient_levels",
            injected_current_pA=-40.0 - index * 20.0,
            baseline_voltage_mV=-70.0,
            steady_voltage_mV=-75.0 - index,
            tau_ms=10.0,
            transient_rmse_mV=0.1,
            time_from_onset_ms=np.arange(10, dtype=np.float64),
            voltage_from_onset_mV=np.full(10, -75.0),
        )
        for index in range(4)
    ]
    report = fit_passive_parameters(measurements)
    assert report["status"] == "insufficient_training_levels"
    assert report["parameters_applied"] is False
