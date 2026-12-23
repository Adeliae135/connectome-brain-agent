import numpy as np
import pytest

from evaluation import allen_adex_parameter_fit as fit


def test_coverage_penalty_distinguishes_silence_and_missing_spikes():
    assert fit.spike_coverage_penalty(0, 0, 1000) == 0
    assert fit.spike_coverage_penalty(2, 2, 1000) == 0
    assert fit.spike_coverage_penalty(2, 1, 1000) == 0.5
    assert fit.spike_coverage_penalty(2, 0, 1000) == 6
    assert fit.spike_coverage_penalty(0, 2, 1000) == 6


def test_v2_preserves_null_timing_and_increases_score(monkeypatch):
    sweep = fit.DepolarizingSweep(
        specimen_id=1, sweep_number=2, original_split="train",
        calibration_split="train", injected_current_pA=100.0,
        baseline_voltage_mV=-65.0, duration_ms=20.0,
        actual_voltage_mV=np.full(100, -65.0), actual_spike_times_ms=np.array([2., 10.]),
    )
    monkeypatch.setattr(fit, "simulate_adex_batch",
                        lambda *a, **k: (np.full((100, 1), -65.), np.zeros((100, 1), dtype=bool)))
    legacy = fit._evaluate_dataset([sweep], {})
    v2 = fit._evaluate_dataset([sweep], {}, objective_version=fit.COVERAGE_OBJECTIVE)
    assert legacy["objective"] == pytest.approx(3.0)
    assert v2["objective"] == pytest.approx(legacy["objective"] + 1.1)
    assert v2["mean_matched_spike_time_mae_ms"] is None
    assert v2["spike_coverage"]["missed_spiking_sweeps"] == 1
    assert v2["spike_coverage"]["ordinal_matched_spikes"] == 0
    with pytest.raises(ValueError, match="unknown objective"):
        fit._evaluate_dataset([sweep], {}, objective_version="not_valid")


def _validation():
    def result(obj, errors, matched, missed, false):
        return {
            "objective": obj, "mean_spike_count_absolute_error": errors,
            "mean_subthreshold_voltage_rmse_mV": 4.,
            "mean_matched_spike_time_mae_ms": 10.,
            "spike_coverage": {
                "observed_spiking_sweeps": 2, "observed_spikes": 4,
                "ordinal_matched_spikes": matched, "missed_spiking_sweeps": missed,
                "false_spiking_sweeps": false,
            },
        }
    return {"sweep_count": 3, "default": result(10, 3, 4, 0, 1),
            "candidate": result(2, 1, 4, 0, 0)}


def test_validation_requires_complete_spiking_sweep_coverage():
    r = _validation()
    assert fit.select_by_validation(r, {}, {}, require_spike_coverage=True)["candidate_selected"]
    for key, val in [("missed_spiking_sweeps", 1), ("ordinal_matched_spikes", 3),
                     ("false_spiking_sweeps", 2), ("observed_spiking_sweeps", 0)]:
        r = _validation()
        r["candidate"]["spike_coverage"][key] = val
        decision = fit.select_by_validation(r, {}, {}, require_spike_coverage=True)
        assert not decision["candidate_selected"]
        assert not decision["metric_guards"]["spike_coverage_not_regressed"]


def test_validation_fails_closed_for_missing_or_nonspiking_coverage():
    r = _validation()
    del r["candidate"]["spike_coverage"]
    assert not fit.select_by_validation(r, {}, {}, require_spike_coverage=True)["candidate_selected"]
    r = _validation()
    for label in ("default", "candidate"):
        r[label]["spike_coverage"]["observed_spiking_sweeps"] = 0
    assert not fit.select_by_validation(r, {}, {}, require_spike_coverage=True)["candidate_selected"]
