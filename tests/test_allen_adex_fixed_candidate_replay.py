import hashlib
import json

import numpy as np
import pytest

from evaluation import allen_adex_fixed_candidate_replay as replay
from evaluation.allen_adex_parameter_fit import DepolarizingSweep, _evaluate_dataset


PARAMS = {
    "capacitance_pF": 100.0, "leak_conductance_nS": 10.0,
    "resting_potential_mV": -65.0, "slope_factor_mV": 2.0,
    "exponential_threshold_mV": -50.0, "spike_cutoff_mV": -20.0,
    "reset_potential_mV": -65.0, "adaptation_coupling_nS": 2.0,
    "adaptation_time_constant_ms": 100.0, "spike_adaptation_pA": 20.0,
}


def fixture_sweeps(interval):
    return [
        DepolarizingSweep(
            specimen_id=1, sweep_number=n, original_split=split,
            calibration_split=split, injected_current_pA=100.0,
            baseline_voltage_mV=-65.0, duration_ms=10.0,
            actual_voltage_mV=np.full(round(10 / interval), -65.0),
            actual_spike_times_ms=np.array([2.0]) if n == 2 else np.array([]),
        )
        for n, split in [(1, "validation"), (2, "test")]
    ]


def fixture_fit():
    fit = {
        "specimen_id": 1, "parameters_applied": False,
        "model_selection": {"candidate_selected": True, "selected_parameters": PARAMS},
        "baseline_default_parameters": PARAMS, "candidate_parameters": PARAMS,
    }
    for item in fixture_sweeps(0.2):
        r = _evaluate_dataset([item], PARAMS)
        fit[item.calibration_split] = {"default": r, "candidate": r}
    return fit


def test_pinned_json_rejects_changed_content(tmp_path):
    p = tmp_path / "report.json"
    p.write_text('{"id":1}')
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert replay.read_pinned_json(p, digest) == {"id": 1}
    p.write_text('{"id":2}')
    with pytest.raises(ValueError, match="SHA-256"):
        replay.read_pinned_json(p, digest)


def test_frozen_replay_preserves_identity_and_reports_missing_timing(monkeypatch):
    monkeypatch.setattr(replay, "extract_depolarizing_sweeps",
                        lambda *a, fit_interval_ms: fixture_sweeps(fit_interval_ms))
    r = replay.replay_fixed({"specimen_id": 1}, {}, fixture_fit())
    assert r["parameters_applied"] is False
    assert r["optimization_performed"] is False
    assert [x["interval_ms"] for x in r["runs"]] == [0.2, 0.1, 0.05]
    for run in r["runs"]:
        test = run["partitions"]["test"]["candidate"]
        assert test["coverage"]["spiking_sweeps_with_no_prediction"] == 1
        assert test["mean_matched_spike_time_mae_ms"] is None


def test_replay_rejects_nonselected_or_drifted_fit(monkeypatch):
    monkeypatch.setattr(replay, "extract_depolarizing_sweeps",
                        lambda *a, fit_interval_ms: fixture_sweeps(fit_interval_ms))
    fit = fixture_fit()
    fit["model_selection"]["candidate_selected"] = False
    with pytest.raises(ValueError, match="validation-selected"):
        replay.replay_fixed({"specimen_id": 1}, {}, fit)
    fit["model_selection"]["candidate_selected"] = True
    fit["test"]["default"]["objective"] += 1.0
    with pytest.raises(ValueError, match="disagrees"):
        replay.replay_fixed({"specimen_id": 1}, {}, fit)


def test_replay_rejects_changed_heldout_ids(monkeypatch):
    monkeypatch.setattr(replay, "extract_depolarizing_sweeps",
                        lambda *a, fit_interval_ms: fixture_sweeps(fit_interval_ms)[:1])
    with pytest.raises(ValueError, match="identities"):
        replay.replay_fixed({"specimen_id": 1}, {}, fixture_fit())


def test_evaluator_uses_explicit_numerical_interval(monkeypatch):
    from evaluation import allen_adex_parameter_fit as fit
    def simulate(c, v, *, dt_ms, parameters, step_count):
        assert dt_ms == 0.05
        trace = np.full((step_count, 1), -65.0)
        spikes = np.zeros_like(trace, dtype=bool)
        spikes[39, 0] = True
        return trace, spikes
    monkeypatch.setattr(fit, "simulate_adex_batch", simulate)
    item = fixture_sweeps(0.05)[1]
    r = _evaluate_dataset([item], PARAMS, fit_interval_ms=0.05)
    assert r["sweeps"][0]["matched_spike_time_mae_ms"] == 0.0
    with pytest.raises(ValueError, match="finite"):
        _evaluate_dataset([item], PARAMS, fit_interval_ms=float("nan"))
