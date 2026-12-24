"""Event selection must preserve full exact delta, flags and restored state."""
from dataclasses import replace
import pytest
import torch
from core.compiled_plasticity import unpack
from evaluation.compiled_plasticity_probe import MODES, inputs
from evaluation.sparse_plasticity_probe import exact_trajectory, event_delta
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from core.delayed_pair_stdp import DelayedPairSTDP


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("period",[256,8])
def test_exact_signed_zero_batch_two(mode,period):
    base,_,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,rewards,budget,mode.split("_")[0])
    learner=cfg.learner()
    result=exact_trajectory(learner,mode,cfg.dt_ms,unpack(learner.initial_state(2)),
                            tuple(inputs(learner,mode,period,batch=2)))
    assert result["passed"] and result["exact_signed_zero"] and result["sparse_steps"]==16
    assert result["nonzero_delta"]<=result["selected_visits"]<=result["dense_visits"]


def test_zero_support_and_signed_zero_fallback():
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    learner=cfg.learner()
    s=learner.initial_state(2)
    emitted=torch.zeros_like(s.post_trace,dtype=torch.bool)
    arrived=torch.zeros_like(s.arrival_trace,dtype=torch.bool)
    delta,used,support=event_delta(learner,s.arrival_trace,s.post_trace,emitted,arrived)
    assert used and not support.any() and torch.equal(delta,s.arrival_trace)
    bad=s.arrival_trace.clone()
    bad[0,0]=-0.
    actual,used,_=event_delta(learner,bad,s.post_trace,emitted,arrived)
    p,g=learner.config,learner.graph
    expected=p.a_plus*bad*emitted.index_select(1,g.post_indices).to(g.dtype)-p.a_minus*s.post_trace.index_select(1,g.post_indices)*arrived.to(g.dtype)
    assert not used and torch.equal(torch.signbit(actual),torch.signbit(expected))


def test_overflow_cannot_be_hidden_by_inactive_edges():
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    old=cfg.learner()
    learner=DelayedPairSTDP(old.graph,old.delays,replace(old.config,a_plus=1e20))
    s=learner.initial_state(1)
    arrival=s.arrival_trace.clone().fill_(1e30)
    emitted=torch.zeros_like(s.post_trace,dtype=torch.bool)
    arrived=torch.zeros_like(arrival,dtype=torch.bool)
    delta,used,_=event_delta(learner,arrival,s.post_trace,emitted,arrived)
    assert not used and torch.isnan(delta).all()
    arrival=s.arrival_trace.clone()
    arrival[0,0]=float("inf")
    delta,used,_=event_delta(old,arrival,s.post_trace,emitted,arrived)
    assert not used and torch.isnan(delta[0,0])
