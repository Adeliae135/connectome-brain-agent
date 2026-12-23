import hashlib
import json

import numpy as np
import pytest

from evaluation import allen_adex_independent_transfer as transfer
from evaluation.allen_adex_parameter_fit import DepolarizingSweep


def target_manifest(i=313862306):
    return {
        "specimen_id": i,
        "specimen_metadata": {
            "donor_id": transfer.TARGET_DONORS[i], "species": "Mus musculus",
            "structure_area_abbrev": "VISp", "structure_layer_name": "6a",
            "transgenic_line": "Sst-IRES-Cre",
        },
        "sweeps": [{"allen_sweep_metadata": {"stimulus_name": "Long Square"}}],
        "derived_artifact": {"sha256": "a"*64},
    }


def test_target_identity_locked():
    m = target_manifest()
    transfer.check_target(m, m["specimen_id"])
    m["specimen_metadata"]["donor_id"] = 1
    with pytest.raises(ValueError, match="preregistration"):
        transfer.check_target(m, m["specimen_id"])


def test_variable_length_groups_preserve_every_sweep(monkeypatch):
    dataset = [
        DepolarizingSweep(
            specimen_id=313862306, sweep_number=i, original_split="train",
            calibration_split="insufficient_levels", injected_current_pA=50.,
            baseline_voltage_mV=-65., duration_ms=n*0.2,
            actual_voltage_mV=np.full(n, -65.),
            actual_spike_times_ms=np.array([2.]),
        ) for i, n in [(2, 20), (1, 40), (3, 20)]
    ]
    called = []
    def evaluate(group, params, **kwargs):
        called.append([len(s.actual_voltage_mV) for s in group])
        assert kwargs["objective_version"] == transfer.COVERAGE_OBJECTIVE
        return {"sweeps": [
            {"sweep_number": s.sweep_number, "objective": 2.,
             "spike_count_absolute_error": 1, "subthreshold_voltage_rmse_mV": 3.,
             "matched_spike_time_mae_ms": None, "actual": {"spike_count": 1},
             "predicted": {"spike_count": 0}} for s in group
        ]}
    monkeypatch.setattr(transfer, "_evaluate_dataset", evaluate)
    result = transfer.evaluate_all_sweeps(dataset, {})
    assert called == [[20, 20], [40]]
    assert [r["sweep_number"] for r in result["sweeps"]] == [1, 2, 3]
    assert result["spike_coverage"]["missed_spiking_sweeps"] == 3
    assert result["mean_matched_spike_time_mae_ms"] is None


def test_incomplete_evidence_retained_as_nonpassing(monkeypatch):
    monkeypatch.setattr(transfer, "extract_depolarizing_sweeps", lambda *a: [])
    result = transfer.evaluate_target(target_manifest(), {}, {"default": {}, "candidate": {}})
    assert result["comparison"]["sweep_count"] == 0
    assert not result["comparative_metrics_passed"]


def test_analysis_rejects_changed_preregistration_and_source(tmp_path):
    p = tmp_path / "fit.json"
    p.write_text(json.dumps({"specimens": []}))
    request = {"source_specimen_id": transfer.SOURCE_ID,
               "target_specimen_ids": list(transfer.TARGET_DONORS),
               "fit_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="exactly one"):
        transfer.analyze(tmp_path, p, request)
    request["target_specimen_ids"] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="locked"):
        transfer.analyze(tmp_path, p, request)
