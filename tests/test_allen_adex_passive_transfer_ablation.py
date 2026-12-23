import pytest

from evaluation import allen_adex_passive_transfer_ablation as ablation
from evaluation.allen_adex_independent_transfer import TARGET_DONORS


def manifest():
    i = 313862306
    return {"specimen_id": i, "specimen_metadata": {
        "donor_id": TARGET_DONORS[i], "species": "Mus musculus",
        "structure_area_abbrev": "VISp", "structure_layer_name": "6a",
        "transgenic_line": "Sst-IRES-Cre",
    }, "derived_artifact": {"sha256": "a"*64}}


def prior():
    return {"specimen_id": 313862306, "derived_sha256": "a"*64,
            "acquired_sweeps": 0, "comparison": {
                "default": {"sweeps": []}, "candidate": {"sweeps": []}}}


def test_replace_only_passive_parameters():
    old = {"capacitance_pF": 50., "leak_conductance_nS": 10.,
           "resting_potential_mV": -60., "reset_potential_mV": -65.,
           "exponential_threshold_mV": -55., "spike_adaptation_pA": 11.}
    new = {"capacitance_pF": 100., "leak_conductance_nS": 5.,
           "resting_potential_mV": -70., "reset_potential_mV": 999.}
    x = ablation.replace_passive(old, new)
    assert x == {**old, **{k: new[k] for k in ablation.PASSIVE_KEYS}}
    assert old["capacitance_pF"] == 50.
    with pytest.raises(ValueError, match="invalid"):
        ablation.replace_passive(old, {**new, "capacitance_pF": 0.})


def test_no_hyperpolarizing_records_retained(monkeypatch):
    monkeypatch.setattr(ablation, "extract_depolarizing_sweeps", lambda *a: [])
    monkeypatch.setattr(ablation, "extract_passive_sweeps", lambda *a: [])
    r = ablation.evaluate_ablation(manifest(), {}, {}, prior())
    assert r["passive_fit"]["status"] == "no_hyperpolarizing_records"
    assert r["target_passive_conditions"] is None


def test_both_conditions_receive_same_passive_properties(monkeypatch):
    monkeypatch.setattr(ablation, "extract_depolarizing_sweeps", lambda *a: [])
    monkeypatch.setattr(ablation, "extract_passive_sweeps", lambda *a: [1])
    passive = {"capacitance_pF": 100., "leak_conductance_nS": 5., "resting_potential_mV": -70.}
    monkeypatch.setattr(ablation, "fit_passive_parameters", lambda *a: {
        "status": "candidate_fit_not_applied", "candidate_parameters": passive})
    monkeypatch.setattr(ablation, "evaluate_all_sweeps", lambda data, params: params)
    r = ablation.evaluate_ablation(manifest(), {}, {
        "default": {"spike_adaptation_pA": 20.}, "candidate": {"spike_adaptation_pA": 7.}}, prior())
    assert r["target_passive_conditions"]["default"] == {**passive, "spike_adaptation_pA": 20.}
    assert r["target_passive_conditions"]["candidate"] == {**passive, "spike_adaptation_pA": 7.}


def test_changed_target_hash_rejected():
    m = manifest(); m["derived_artifact"]["sha256"] = "b"*64
    with pytest.raises(ValueError, match="differs"):
        ablation.evaluate_ablation(m, {}, {}, prior())
