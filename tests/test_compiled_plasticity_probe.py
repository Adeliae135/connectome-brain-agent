"""Preserve arrival order, batch isolation, inhibition and overflow evidence."""
import pytest
import torch
from evaluation.compiled_plasticity_probe import (
    MODES, make_kernel, unpack, pack, inputs, trajectory, comparison,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition


@pytest.mark.parametrize("mode",MODES)
def test_reference_and_kernel_batch_two(mode):
    base,_,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,rewards,budget,mode.split("_")[0])
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    kernel=make_kernel(learner,mode,cfg.dt_ms)
    seq=tuple(inputs(learner,mode,8,batch=2))
    check=trajectory(learner,mode,cfg.dt_ms,kernel,initial,seq)
    assert check["passed"]
    values=initial
    state=pack(initial,mode)
    for t,(spikes,slots,write,signal) in enumerate(seq):
        got=kernel(spikes,*values,slots,write,signal)
        if mode=="pair":
            state=learner.step(spikes,state,logical_step=t,dt_ms=cfg.dt_ms)
        else:
            state=learner.step(spikes,state,logical_step=t,dt_ms=cfg.dt_ms,modulator=signal)
        for expected,actual in zip(unpack(state),got[:5],strict=True):
            torch.testing.assert_close(expected,actual,rtol=1e-4,atol=2e-3)
        assert all(bool(v) for v in got[-3:])
        values=got[:5]
    assert torch.equal(initial[3],torch.zeros_like(initial[3]))
    inh=learner.graph.is_inhibitory
    assert torch.equal(values[2][:,inh],initial[2][:,inh])
    if mode.endswith("_zero"):
        assert torch.equal(values[2],initial[2])


def test_reject_nonfinite_corrupted_history_and_invalid_flags():
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"competitive")
    learner=cfg.learner()
    initial=unpack(learner.initial_state(1))
    spikes,slots,write,signal=next(inputs(learner,"competitive_active",8))
    result=make_kernel(learner,"competitive_active",cfg.dt_ms)(spikes,*initial,slots,write,signal)
    assert comparison(result,result)["passed"]
    bad=list(result)
    bad[2]=bad[2].clone().fill_(float("nan"))
    assert not comparison(result,bad)["passed"]
    bad=list(result)
    bad[3]=~bad[3]
    assert not comparison(result,bad)["passed"]
    bad=list(result)
    bad[-2]=torch.tensor(False)
    assert not comparison(result,bad)["passed"]
    assert not comparison(bad,bad)["passed"]
