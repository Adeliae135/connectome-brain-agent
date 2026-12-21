import numpy as np

from evaluation.allen_adex_depolarizing_replay import (
    _current_level_partitions,
    _spike_summary,
    replay_depolarizing_specimen,
)


def _synthetic_specimen(positive_levels=(100.0, 120.0, 140.0, 160.0, 180.0),
                        negative_levels=(-120.0, -100.0, -80.0, -60.0, -40.0)):
    specimen_id = 780
    arrays = {}
    rows = []
    sweep_number = 0
    for current in negative_levels:
        sweep_number += 1
        stimulus = np.zeros(1000, dtype=np.float64)
        stimulus[200:700] = current
        voltage = np.full(1000, -70.0, dtype=np.float64)
        time = np.arange(500, dtype=np.float64)
        voltage[200:700] = -70.0 + current / 10.0 * (1.0 - np.exp(-time / 10.0))
        arrays[sweep_number] = (stimulus, voltage)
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
    for current in positive_levels:
        sweep_number += 1
        stimulus = np.zeros(1000, dtype=np.float64)
        stimulus[200:700] = current
        voltage = np.full(1000, -70.0, dtype=np.float64)
        time = np.arange(500, dtype=np.float64)
        voltage[200:700] = -70.0 + current / 10.0 * (1.0 - np.exp(-time / 10.0))
        for spike in (250, 350, 450):
            voltage[spike - 1] = -30.0
            voltage[spike] = 30.0
            voltage[spike + 1] = -60.0
        arrays[sweep_number] = (stimulus, voltage)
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
    return {"specimen_id": specimen_id, "sweeps": rows}, arrays


def test_spike_summary_computes_rate_isi_cv_and_adaptation():
    summary = _spike_summary(np.asarray([10.0, 20.0, 35.0]), duration_ms=100.0)
    assert summary["spike_count"] == 3
    assert summary["firing_rate_hz"] == 30.0
    assert summary["interspike_intervals_ms"] == [10.0, 15.0]
    assert summary["spike_frequency_adaptation_index"] == 0.5
    assert summary["isi_cv"] > 0.0


def test_current_level_split_keeps_repeated_levels_together():
    partitions = _current_level_partitions([100.0, 120.0, 120.0, 140.0, 160.0, 180.0])
    assert len(partitions) == 5
    assert partitions[120.0] == "train"
    assert set(partitions.values()) == {"train", "validation", "test"}


def test_depolarizing_replay_reports_train_validation_and_test_metrics():
    manifest, sweeps = _synthetic_specimen()
    report = replay_depolarizing_specimen(manifest, sweeps)
    assert report["status"] == "replayed"
    assert report["replay_configuration"]["adaptation_enabled"] is True
    assert report["replay_configuration"]["autograd_enabled"] is False
    assert report["training"]["sweep_count"] == 3
    assert report["validation"]["sweep_count"] == 1
    assert report["test"]["sweep_count"] == 1
    assert len(report["sweeps"]) == 5
    assert all(item["default"]["actual"]["spike_count"] == 3 for item in report["sweeps"])
    assert all(item["passive_calibrated"]["actual"]["spike_count"] == 3 for item in report["sweeps"])


def test_depolarizing_replay_refuses_insufficient_passive_or_depolarizing_levels():
    manifest, sweeps = _synthetic_specimen(negative_levels=(-100.0, -80.0, -60.0, -40.0))
    report = replay_depolarizing_specimen(manifest, sweeps)
    assert report["status"] == "insufficient_passive_fit"

    manifest, sweeps = _synthetic_specimen(positive_levels=(100.0, 120.0, 140.0, 160.0))
    report = replay_depolarizing_specimen(manifest, sweeps)
    assert report["status"] == "insufficient_depolarizing_current_levels"
