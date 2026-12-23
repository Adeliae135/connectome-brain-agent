import json
import numpy as np
import pytest
from data.empirical.human_patchseq import additional_active as m
from data.empirical.human_patchseq import l1_active_calibration as l


def obs(k,number=1):
    return m.ActiveObservation(number,k,0.,-65.,np.arange(100)*.1,
                               np.full(100,-65.),np.array([]))


def test_repeats_get_equal_current_weight():
    assert m.level_balanced_mean([0.,0.,0.,4.],[10,10,10,20])==2.
    assert np.array_equal(m.level_balanced_mean([[1,1,5],[0,2,3]],[10,10,20]),[3,2])


def test_optimizer_rejects_heldout_and_missing_for_explicit_split():
    train=(10000,20000)
    with pytest.raises(ValueError,match="heldout"):
        m.training_loss(m.DEFAULT[None,:],[obs(30000)],train_levels=train)
    with pytest.raises(ValueError,match="missing"):
        m.fit_train([obs(10000),obs(30000)],train_levels=train)


def test_explicit_passive_and_repeats_in_training(monkeypatch):
    train=(10000,20000)
    passive=(35.,2.,-66.)
    calls=[]
    def objective(batch,rows,*,train_levels,passive):
        assert train_levels==train and passive==(35.,2.,-66.)
        assert [r.level_key for r in rows]==[10000,10000,20000]
        calls.append(len(batch))
        return np.sum((batch-m.DEFAULT)**2,axis=1)
    monkeypatch.setattr(m,"training_loss",objective)
    fit,loss,default=m.fit_train([obs(10000),obs(10000,2),obs(20000,3)],
                                 train_levels=train,passive=passive)
    assert calls==[m.SEARCH_COUNT+1,m.REFINE_COUNT+1]
    assert np.array_equal(fit,m.DEFAULT) and loss==default==0.


def test_silent_holdout_latency_not_applicable():
    silent={"step_pA":12,"sweep_number":1,"actual_spike_count":0,
            "predicted_spike_count":0,"count_absolute_error":0,"first_spike_abs_error_ms":None,
            "event_f1_5ms":1.,"subthreshold_rmse_mV":1.,"subthreshold_coverage":1.}
    assert l.acceptance(silent)["pass"]
    assert l.acceptance(silent)["latency_not_applicable"]
    false_event={**silent,"predicted_spike_count":1,"count_absolute_error":1,"event_f1_5ms":0.}
    assert not l.acceptance(false_event)["pass"]
    assert not l.acceptance(false_event)["latency_ok"]
    assert not l.acceptance({**silent,"subthreshold_coverage":.49})["pass"]
    assert json.loads(json.dumps(l.acceptance({**silent,"actual_spike_count":1,
        "predicted_spike_count":1,"first_spike_abs_error_ms":np.float64(3.)})))["pass"]


def test_ineligible_not_fitted(monkeypatch):
    monkeypatch.setattr(m,"fit_train",lambda *a,**kw:pytest.fail("ineligible optimized"))
    cell={"asset_id":next(iter(l.INELIGIBLE)),
          "passive":{"status":"insufficient_quality_after_locked_split"},
          "active_preflight":{"status":"not_eligible_passive_criteria"}}
    assert not l.evaluate(cell,[])["parameters_optimized"]


def test_pin_cohort_count_and_repeat_accounting():
    assert len(l.PINS)==4 and len(l.INELIGIBLE)==2
    assert sum(len(p[1]) for p in l.PINS.values())==18
    assert sum(len(p[2]) for p in l.PINS.values())==7
    assert sum(len(counts) for p in l.PINS.values() for counts in p[3].values())==27


def test_fit_receives_only_locked_training_rows(monkeypatch):
    asset=next(iter(l.PINS))
    passive,train,held,counts=l.PINS[asset]
    cell={"asset_id":asset,"passive":{"status":"exploratory_criteria_pass",
                                    "fit":dict(zip(l.PASSIVE_KEYS,passive))},
          "active_preflight":{"status":"eligible_for_separate_active_fit_not_fitted",
             "split_levels_pA":{"train":list(train),"heldout":list(held),"unassigned":[]}}}
    rows=[]
    for level,repeat_counts in counts.items():
        for count in repeat_counts:
            row=obs(level*1000,len(rows)+1)
            row.spikes_ms=np.arange(count,dtype=float)
            rows.append(row)
    def fit(received,*,train_levels,passive):
        assert set(r.level_key for r in received)=={k*1000 for k in train}
        assert len(received)==len(train)+2
        assert train_levels==tuple(k*1000 for k in train)
        return m.DEFAULT,0.,0.
    def compare(params,received,*,passive,lif=False):
        assert {r.level_key for r in received}=={k*1000 for k in held}
        return [{"step_pA":r.level_key/1000,"sweep_number":r.sweep_number,
                 "actual_spike_count":len(r.spikes_ms),"predicted_spike_count":len(r.spikes_ms),
                 "count_absolute_error":0,"first_spike_abs_error_ms":0. if len(r.spikes_ms) else None,
                 "event_f1_5ms":1.,"subthreshold_coverage":1.,"subthreshold_rmse_mV":1.}
                for r in received]
    monkeypatch.setattr(m,"fit_train",fit)
    monkeypatch.setattr(m,"compare",compare)
    result=l.evaluate(cell,rows)
    # Perfect baselines are never called a gain.
    assert result["status"]=="exploratory_active_fail"
    assert not result["count_error_improves_vs_both_baselines"]
    assert all(r["pass"] for r in result["criteria"])
