import numpy as np
import pytest
from data.empirical.human_patchseq import additional_active as a


def observation(k,spikes=()):
    times=np.arange(100)*.1
    return a.ActiveObservation(1,k,0.,-65.,times,np.full(100,-65.),np.asarray(spikes,dtype=float))


def test_native_detector_requires_threshold_upstroke_and_peak():
    v=np.full(100,-65.)
    v[10:15]=[-30.,-19.,2.,-15.,-35.]
    v[55:59]=[-25.,-18.,-17.,-35.]
    spikes,ambiguous=a.detect_spikes(v,10000.)
    assert len(spikes)==1 and spikes[0]==pytest.approx(1.1)
    assert ambiguous==1


def test_strict_missing_level_refuses_fit(monkeypatch):
    monkeypatch.setattr(a,"fit_train",lambda *_:pytest.fail("missing levels must not be fitted"))
    rows=[observation(k) for k in (*a.TRAIN,*a.HOLD) if k!=200000]
    r=a.evaluate(rows,[{"step_pA":200.,"reason":"ambiguous_spike_crossing"}],[])
    assert r["status"]=="insufficient_quality_after_locked_split"
    assert r["missing_heldout_levels_pA"]==[200.]
    assert "parameters" not in r


def test_optimizer_never_accepts_heldout():
    with pytest.raises(ValueError,match="heldout"):
        a.training_loss(a.DEFAULT[None,:],[observation(a.HOLD[0])])
    with pytest.raises(ValueError,match="missing"):
        a.fit_train([observation(a.TRAIN[0])])


def test_event_one_to_one_with_misses_and_false_positives():
    assert a.event_f1(np.array([10.,20.]),np.array([11.,12.,34.]))==pytest.approx(.4)
    assert a.event_f1(np.array([]),np.array([]))==1.
    assert a.event_f1(np.array([10.]),np.array([]))==0.


def test_reference_replay_has_finite_state_and_explicit_events(monkeypatch):
    monkeypatch.setattr(a,"N_STEPS",1000)
    rows=[observation(a.TRAIN[0]),observation(a.TRAIN[-1])]
    counts,first,bins,trace,events=a.simulate(a.DEFAULT[None,:],rows,record=True)
    assert trace.shape==(1001,1,2)
    assert np.isfinite(trace).all()
    assert np.array_equal(events.sum(axis=0),counts)
    assert np.array_equal(bins.sum(axis=0),counts)
    assert counts[0,1]>0


def test_core_euler_step_reference_parity(monkeypatch):
    torch=pytest.importorskip("torch")
    from core.adaptive_dynamics import AdExNeuron,AdExParameters
    monkeypatch.setattr(a,"N_STEPS",200)
    o=observation(a.TRAIN[-1])
    _,_,_,trace,events=a.simulate(a.DEFAULT[None,:],[o],record=True)
    c,g,el=a.PASSIVE
    model=AdExNeuron(AdExParameters(capacitance_pF=c,leak_conductance_nS=g,
                                   resting_potential_mV=el,spike_cutoff_mV=-20.))
    state=model.initial_state(1,dtype=torch.float64,initial_voltage_mV=o.initial_mV)
    x=torch.full((200,),o.level_key/1000,dtype=torch.float64)
    replay=model.simulate(x,dt_ms=.1,initial_state=state,substeps=1)
    assert np.array_equal(replay.spikes.detach().numpy().reshape(-1),events[:,0,0])
    assert np.allclose(replay.voltage_mV.detach().numpy().reshape(-1),trace[1:,0,0],atol=1e-9,rtol=0)


def test_bounded_search_training_only_and_repeatable(monkeypatch):
    # Keep deterministic search policy test inexpensive; real simulator
    # tested above, no holdout row enters the synthetic objective.
    calls=[]
    def objective(batch,rows,*,train_levels,passive):
        assert train_levels==a.TRAIN and passive==a.PASSIVE
        assert tuple(o.level_key for o in rows)==a.TRAIN
        calls.append(len(batch))
        return np.sum((batch-a.DEFAULT)**2,axis=1)
    monkeypatch.setattr(a,"training_loss",objective)
    chosen,loss,default=a.fit_train([observation(k) for k in a.TRAIN])
    assert calls==[a.SEARCH_COUNT+1,a.REFINE_COUNT+1]
    assert np.array_equal(chosen,a.DEFAULT) and loss==default==0.


def test_synthetic_default_spikes_recovered_training_only(monkeypatch):
    monkeypatch.setattr(a,"N_STEPS",1000)
    monkeypatch.setattr(a,"SEARCH_COUNT",8)
    monkeypatch.setattr(a,"REFINE_COUNT",4)
    rows=[observation(k) for k in a.TRAIN]
    _,_,_,_,events=a.simulate(a.DEFAULT[None,:],rows,record=True)
    for i,o in enumerate(rows):
        o.spikes_ms=(np.flatnonzero(events[:,0,i])+1)*a.DT_MS
    chosen,loss,default=a.fit_train(rows)
    assert np.array_equal(chosen,a.DEFAULT)
    assert loss==pytest.approx(0.) and default==pytest.approx(0.)
