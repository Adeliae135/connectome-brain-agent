"""Prove the alternate intermediate checks reject the same invalid values."""
from dataclasses import replace
import pytest
import torch
from core.prepared_heterogeneous_circuit import (
    PreparedLearningCircuit, _range_finite, _range_nonnegative, _range_weight_valid,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity
from evaluation.learning_range_validation_benchmark import run


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_scalar_predicates(dtype):
    f=torch.finfo(dtype)
    for value in (float("nan"),float("inf"),-float("inf"),-f.max,f.max,-f.tiny,f.tiny,-1.,0.,-0.,1.):
        t=torch.tensor([value],dtype=dtype)
        assert bool(_range_finite(t))==bool(torch.isfinite(t).all())
        assert bool(_range_nonnegative(t))==bool(torch.isfinite(t).all() & (t>=0).all())
    t=torch.empty((2,0),dtype=dtype)
    assert bool(_range_finite(t)) and bool(_range_nonnegative(t))


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_weight_predicate(dtype):
    f=torch.finfo(dtype)
    original=torch.tensor([.5,.75],dtype=dtype)
    inhibit=torch.tensor([True,False])
    for lower,upper in ((0.,1.),(-f.max,f.max),(-1.,1.),(-1e300,1e300)):
        for value in (float("nan"),float("inf"),-float("inf"),-f.max,f.max,-1.,0.,.5,.75,1.,1.1):
            for idx in (0,1):
                w=original.clone().unsqueeze(0)
                w[0,idx]=value
                try:
                    expected=torch.isfinite(w).all() & torch.where(inhibit,w==original,(w>=lower)&(w<=upper)).all()
                except (RuntimeError,OverflowError) as exc:
                    with pytest.raises(type(exc)):
                        _range_weight_valid(w,original,inhibit,lower,upper)
                else:
                    assert bool(_range_weight_valid(w,original,inhibit,lower,upper))==bool(expected)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_state_predicate_parity_and_corruption(mode):
    base,drive,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,rewards,budget,mode)
    a=PreparedLearningCircuit(cfg)
    b=PreparedLearningCircuit(cfg,validation_mode="range")
    state=a.simulate(drive[:8],modulator=None if signal is None else signal[:8]).final_state.plasticity
    for changed in (True,False):
        assert bool(a._plasticity_valid(state,weights_changed=changed))==bool(b._plasticity_valid(state,weights_changed=changed))
        for field in ("arrival_trace","post_trace","weights_nS","eligibility"):
            if not hasattr(state,field):
                continue
            for value in (float("nan"),float("inf"),-float("inf"),-1.,1e6):
                damaged=getattr(state,field).clone()
                damaged.reshape(-1)[0]=value
                bad=replace(state,**{field:damaged})
                assert bool(a._plasticity_valid(bad,weights_changed=changed))==bool(b._plasticity_valid(bad,weights_changed=changed))
    reference=_ref(cfg)(drive,modulator=signal)
    for model in (a,b):
        result=parity(cfg,reference,model.simulate,drive,signal,8)
        assert result["spike_mismatches"]==0 and result["restored_continuation"]=="passed"


@pytest.mark.parametrize("validation",["reference","range"])
def test_intermediate_corruption_rejected_even_if_later_repaired(validation,monkeypatch):
    base,drive,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,rewards,budget,"pair")
    model=PreparedLearningCircuit(cfg,validation_mode=validation)
    original=model._learner._pair_update
    calls=0
    def inject(*args,**kwargs):
        nonlocal calls
        result=original(*args,**kwargs)
        calls+=1
        if calls==1:
            return replace(result,arrival_trace=torch.full_like(result.arrival_trace,-1.))
        return replace(result,arrival_trace=result.arrival_trace.clamp_min(0.))
    monkeypatch.setattr(model._learner,"_pair_update",inject)
    with pytest.raises(ValueError,match="invalid prepared circuit"):
        model.simulate(drive[:2])
    assert calls==2


def test_small_benchmark_and_mode_validation():
    base,drive,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,rewards,budget,"pair")
    with pytest.raises(ValueError,match="validation_mode"):
        PreparedLearningCircuit(cfg,validation_mode="unknown")
    d=run(torch.device("cpu"),sizes=(32,),modes=("pair",),chunks=(8,),runs=1,profile=False)
    assert len(d["rows"])==1 and d["rows"][0]["parity"]["range"]["spike_mismatches"]==0
