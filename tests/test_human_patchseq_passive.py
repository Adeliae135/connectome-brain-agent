import numpy as np
import pytest

from data.empirical.human_patchseq.calibrate_passive import (
    Observation, current_key, evaluate_cell, negative_level_split, passive_prediction,
    fit_passive, positive_crossings, inspect_observation,
)


def synthetic(level, number, holding=20.):
    params=(120.,8.,-70.)
    rate=1000.
    baseline=params[2]+holding/params[1]
    o=Observation(number,current_key(level),level,holding,rate,1000.,
                  baseline,baseline,np.empty(1100))
    o.native_response_mV=passive_prediction(params,o,np.arange(1100))
    return o


def test_exact_passive_with_nonzero_holding_current_and_recovery():
    o=synthetic(-40.,1)
    p=(120.,8.,-70.)
    actual=passive_prediction(p,o,[0,15,999,1000,1015,1100])
    baseline=-70+20/8
    target=baseline-40/8
    assert actual[0]==pytest.approx(baseline)
    assert actual[1]==pytest.approx(target+(baseline-target)*np.exp(-1))
    assert actual[2]==pytest.approx(target)
    assert actual[3]==pytest.approx(target)
    assert actual[4]==pytest.approx(baseline+(target-baseline)*np.exp(-1))
    assert actual[5]>actual[4]


def test_grouped_levels_repeats_and_positive_excluded():
    levels=[current_key(x) for x in [-100,-100,-80,-60,-60,-40,-20,10,20]]
    split=negative_level_split(levels)
    assert split=={"train":[-100000,-60000,-40000,-20000],"heldout":[-80000],"unassigned":[]}
    assert negative_level_split([-1000,-1000,-2000])["unassigned"]==[-2000,-1000]


def test_known_passive_parameters_and_unseen_level():
    rows=[synthetic(-100,1),synthetic(-100,2),synthetic(-80,3),synthetic(-40,4)]
    fit=fit_passive([rows[0],rows[1],rows[3]])
    assert fit["capacitance_pF"]==pytest.approx(120,rel=1e-4)
    assert fit["leak_conductance_nS"]==pytest.approx(8,rel=1e-4)
    assert fit["resting_potential_mV"]==pytest.approx(-70,rel=1e-4)
    report=evaluate_cell({"asset_id":"synthetic"},[(o,"accepted") for o in rows],[])
    assert report["status"]=="exploratory_criteria_pass"
    assert report["train_sweeps"]==3 and report["heldout_sweeps"]==1
    assert report["heldout_fitted"]["level_balanced_mean_rmse_mV"]<1e-4


def test_failed_heldout_quality_is_not_reassigned():
    rows=[(synthetic(-100.,1),"accepted"),(synthetic(-80.,2),"unstable_voltage_baseline"),
          (synthetic(-40.,3),"accepted")]
    r=evaluate_cell({"asset_id":"synthetic"},rows,[])
    assert r["status"]=="insufficient_quality_after_locked_split"
    assert r["heldout_missing_levels_pA"]==[-80.]
    assert r["train_sweeps"]==2 and r["heldout_sweeps"]==0


def test_insufficient_levels_reported_despite_repetitions():
    rows=[(synthetic(-30.,k),"accepted") for k in range(60)]
    r=evaluate_cell({"asset_id":"synthetic"},rows,[])
    assert r["status"]=="insufficient_distinct_negative_levels"
    assert r["negative_sweep_count"]==60 and "fit" not in r


def test_quality_screen_spiking_and_baseline_drift():
    rate=1000.
    v=np.full(1300,-70.)
    i=np.full(1300,20.)
    i[100:1100]=-20.
    pulse={"start_sample":100,"end_sample_exclusive":1100,"step_pA":-40.}
    v[50:100]=-60.
    o,reason=inspect_observation(v,i,rate,pulse,0)
    assert reason=="unstable_voltage_baseline"
    v[:100]=-70.
    v[750]=0.
    o,reason=inspect_observation(v,i,rate,pulse,0)
    assert reason=="suprathreshold_voltage_in_passive_window"


def test_native_threshold_characterization_no_refractory_double_count():
    v=np.full(100,-70.)
    v[[5,7,20]]=0.
    r=positive_crossings(v,10000,{"start_sample":0,"end_sample_exclusive":100})
    assert r["threshold_crossings"]==2 and r["first_crossing_ms"]==.5


def test_independent_cohort_metadata_is_disjoint_and_frozen():
    import json
    from data.empirical.human_patchseq.acquire import COHORT
    pilot=json.loads(COHORT.read_text())
    independent=json.loads(COHORT.with_name("independent_cohort.json").read_text())
    old={x["asset_id"] for x in pilot["assets"]}
    new={x["asset_id"] for x in independent["assets"]}
    assert set(independent["excluded_exploratory_asset_ids"])==old
    assert not old.intersection(new) and len(new)==3
    assert sum(x["bytes"] for x in independent["assets"])==64030346
    assert independent["cohort_role"]=="independent_donor_groups_predeclared_before_response_acquisition"
    for key,value in independent["predeclared_transfer_candidate"].items():
        assert value==pytest.approx(np.mean([f[key] for f in independent["frozen_source_estimates"]]))


def test_frozen_source_report_provenance_and_estimates():
    import hashlib
    import json
    from data.empirical.human_patchseq.acquire import COHORT
    independent=json.loads(COHORT.with_name("independent_cohort.json").read_text())
    raw=COHORT.with_name("exploratory_passive_report.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==independent["source_exploratory_report_sha256"]
    report=json.loads(raw)
    fitted={x["asset_id"]:x["fit"] for x in report["cells"] if x["status"]=="exploratory_criteria_pass"}
    assert set(fitted)=={x["asset_id"] for x in independent["frozen_source_estimates"]}
    for x in independent["frozen_source_estimates"]:
        for key,value in x.items():
            if key!="asset_id":
                assert value==fitted[x["asset_id"]][key]
