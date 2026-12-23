import numpy as np
import pytest
from data.empirical.human_patchseq import additional_active as m
from data.empirical.human_patchseq import l1_voltage_calibration as v


def observation(level,number=1):
    times=np.arange(1000)*.1
    return m.ActiveObservation(number,level,0.,-65.,times,np.full(len(times),-65.),np.array([]))


def test_metadata_selection_excludes_all_prior_path_groups():
    items=[{"asset_id":f"id{i}","size":20_000_000,"path":f"sub-{i}/a.nwb"} for i in range(10)]
    items.append({"asset_id":"sibling","size":1,"path":"sub-1/b.nwb"})
    selected=v.select_assets(items,{"id1","id2"})
    assert selected==v.select_assets(list(reversed(items)),{"id1","id2"})
    assert len(selected)==6 and sum(x["size"] for x in selected)<=240_000_000
    assert not any(x["path"].split("/")[0] in {"sub-1","sub-2"} for x in selected)
    with pytest.raises(ValueError,match="missing"):
        v.select_assets(items,{"not-in-source"})


def test_voltage_loss_never_receives_heldout():
    with pytest.raises(ValueError,match="heldout"):
        v.voltage_training_loss(m.DEFAULT[None,:],[observation(20000)],train_levels=(10000,),passive=m.PASSIVE)
    with pytest.raises(ValueError,match="missing"):
        v.fit_voltage([observation(20000)],train_levels=(10000,),passive=m.PASSIVE)


def test_fixed_voltage_mask_uses_only_actual_events():
    row=observation(10000)
    row.spikes_ms=np.array([5.])
    assert np.array_equal(v.training_voltage_mask(row,np.arange(10.)),
                          [True,True,True,False,False,False,False,False,True,True])


def test_voltage_training_objective_and_batch_equivalence(monkeypatch):
    monkeypatch.setattr(m,"N_STEPS",1000)
    keys=(10000,80000)
    rows=[observation(k,i) for i,k in enumerate(keys)]
    _,_,_,trace,events=m.simulate(m.DEFAULT[None,:],rows,record=True)
    for j,o in enumerate(rows):
        o.response_mV=trace[:-1,0,j].copy()
        o.spikes_ms=(np.flatnonzero(events[:,0,j])+1)*m.DT_MS
    batch=np.vstack([m.DEFAULT,m.DEFAULT+np.array([1.,0.,1.,0.,0.,0.])])
    val=v.voltage_training_loss(batch,rows,train_levels=keys,passive=m.PASSIVE)
    assert val[0]==pytest.approx(0.) and val[1]>0
    monkeypatch.setattr(v,"BATCH",1)
    assert np.allclose(val,v.voltage_training_loss(batch,rows,train_levels=keys,passive=m.PASSIVE))


def test_voltage_fit_uses_predeclared_search_and_training_only(monkeypatch):
    calls=[]
    def loss(batch,rows,*,train_levels,passive):
        assert tuple(r.level_key for r in rows)==train_levels==(10000,20000)
        assert passive==m.PASSIVE
        calls.append(len(batch))
        return np.sum((batch-m.DEFAULT)**2,axis=1)
    monkeypatch.setattr(v,"voltage_training_loss",loss)
    fit,best,default=v.fit_voltage([observation(10000),observation(20000)],
                                   train_levels=(10000,20000),passive=m.PASSIVE)
    assert calls==[m.SEARCH_COUNT+1,m.REFINE_COUNT+1]
    assert np.array_equal(fit,m.DEFAULT) and best==default==0.


def test_ineligible_cell_does_not_fit(monkeypatch):
    monkeypatch.setattr(v,"fit_voltage",lambda *a,**kw:pytest.fail("ineligible fit"))
    cell={"active_preflight":{"status":"not_eligible_passive_criteria"}}
    assert v.evaluate(cell,[])=={"status":"not_eligible_passive_criteria","parameters_optimized":False}


def test_both_fits_finish_before_any_heldout_comparison(monkeypatch):
    train=(10000,30000,40000)
    held=(20000,)
    rows=[observation(k,i) for i,k in enumerate((*train,*held))]
    cell={"passive":{"fit":dict(zip(v.previous.PASSIVE_KEYS,m.PASSIVE))},
          "active_preflight":{"status":"eligible_for_separate_active_fit_not_fitted",
                              "split_levels_pA":{"train":[10,30,40],"heldout":[20],"unassigned":[]}}}
    order=[]
    def fit(name):
        def inner(received,*,train_levels,passive):
            assert tuple(r.level_key for r in received)==train_levels==train
            order.append(name)
            return m.DEFAULT,0.,0.
        return inner
    def compare(params,received,*,passive,lif=False):
        assert order[:2]==["count","voltage"]
        assert tuple(r.level_key for r in received)==held
        order.append("test")
        return [{"step_pA":20.,"sweep_number":3,"actual_spike_count":0,"predicted_spike_count":0,
                 "count_absolute_error":0,"first_spike_abs_error_ms":None,"event_f1_5ms":1.,
                 "subthreshold_rmse_mV":0.,"subthreshold_coverage":1.}]
    monkeypatch.setattr(m,"fit_train",fit("count"))
    monkeypatch.setattr(v,"fit_voltage",fit("voltage"))
    monkeypatch.setattr(m,"compare",compare)
    r=v.evaluate(cell,rows)
    assert order==["count","voltage","test","test","test","test"]
    assert all(x["status"]=="exploratory_active_fail" for x in r["fits"].values())
