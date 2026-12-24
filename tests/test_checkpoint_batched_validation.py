"""Invalid checkpoints remain invalid with device-side predicate aggregation."""
from dataclasses import replace

import pytest
import torch

from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _prepare


def setup(mode):
    base, drive, rewards, budget = learning_workload(32, 16, torch.device("cpu"))
    cfg, signal = condition(base, rewards, budget, mode)
    call = _prepare(cfg)
    state = call(drive[:8], modulator=None if signal is None else signal[:8]).final_state
    return cfg, call, state, drive[8:9], None if signal is None else signal[8:9]


def bad(tensor, value):
    result = tensor.clone()
    result.reshape(-1)[0] = value
    return result


def check_reject(cfg, call, state, drive, signal, match):
    with pytest.raises(ValueError, match=match):
        state.validate(cfg)
    with pytest.raises(ValueError, match=match):
        call(drive, initial_state=state, modulator=signal)


@pytest.mark.parametrize("field", ["voltage_mV", "adaptation_pA"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_neuron_nonfinite(field, value):
    cfg, call, state, drive, signal = setup("fixed")
    neuron = state.neuron.neuron
    corrupted = replace(state, neuron=replace(state.neuron, neuron=replace(neuron, **{field: bad(getattr(neuron, field), value)})))
    check_reject(cfg, call, corrupted, drive, signal, "finite")


@pytest.mark.parametrize("field", ["excitatory_nS", "inhibitory_nS", "pending_excitatory_nS", "pending_inhibitory_nS"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_circuit_nonfinite_and_negative(field, value):
    cfg, call, state, drive, signal = setup("fixed")
    if field.startswith("pending"):
        corrupted = replace(state, **{field: bad(getattr(state, field), value)})
    else:
        corrupted = replace(state, synapse=replace(state.synapse, **{field: bad(getattr(state.synapse, field), value)}))
    check_reject(cfg, call, corrupted, drive, signal, "finite and non-negative")


@pytest.mark.parametrize("mode", ["pair", "reward", "competitive"])
@pytest.mark.parametrize("field", ["arrival_trace", "post_trace", "weights_nS"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_learning_nonfinite_and_negative(mode, field, value):
    cfg, call, state, drive, signal = setup(mode)
    learning = state.plasticity
    corrupted = replace(state, plasticity=replace(learning, **{field: bad(getattr(learning, field), value)}))
    check_reject(cfg, call, corrupted, drive, signal, "finite and non-negative")


@pytest.mark.parametrize("mode", ["pair", "reward", "competitive"])
def test_bounds_and_inhibitory_checks_remain(mode):
    cfg, call, state, drive, signal = setup(mode)
    learning = state.plasticity
    mask = cfg.connectivity.is_inhibitory
    assert mask.any() and (~mask).any()
    w = learning.weights_nS.clone()
    w[:, mask] += 1.
    check_reject(cfg, call, replace(state, plasticity=replace(learning, weights_nS=w)), drive, signal, "inhibitory")
    w = learning.weights_nS.clone()
    w[:, ~mask] = 1e10
    check_reject(cfg, call, replace(state, plasticity=replace(learning, weights_nS=w)), drive, signal, "bounds")


def test_budget_and_valid_continuation():
    cfg, call, state, drive, signal = setup("competitive")
    learning = state.plasticity
    mask = cfg.connectivity.is_inhibitory
    w = learning.weights_nS.clone()
    # Directly validate the budget predicate with finite values. Bounds checks
    # are covered separately: this test exercises the exact changed predicate.
    learner = cfg.learner()
    w[:, ~mask] = 1e10
    with pytest.raises(ValueError, match="budget"):
        learner._validate_budget(w)
    for value in (float("inf"), float("nan")):
        corrupt = learning.weights_nS.clone()
        corrupt[:, (~mask).nonzero()[0, 0]] = value
        with pytest.raises(ValueError, match="budget"):
            learner._validate_budget(corrupt)
    state.validate(cfg)
    result = call(drive, initial_state=state, modulator=signal)
    assert result.final_state.neuron.logical_step == 9


@pytest.mark.parametrize("device_name",["cpu","mps"])
@pytest.mark.parametrize("polarity",["empty","all_exc","all_inh","mixed"])
@pytest.mark.parametrize("mode",["pair","reward"])
def test_native_mask_predicates_empty_polarity_batch_and_error_priority(device_name,polarity,mode):
    if device_name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    from core.delayed_pair_stdp import DelayedPairSTDP
    from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
    from core.sparse_connectivity import SparseConnectivity
    from evaluation.heterogeneous_learning_benchmark import PAIR, REWARD
    device=torch.device(device_name)
    edges=0 if polarity=="empty" else 3
    mask={"empty":[],"all_exc":[False]*3,"all_inh":[True]*3,
          "mixed":[True,False,True]}[polarity]
    graph=SparseConnectivity(torch.arange(edges,device=device,dtype=torch.int64),
        torch.arange(edges,device=device,dtype=torch.int64),
        torch.tensor([0.,.5,.25][:edges],device=device),
        torch.tensor(mask,device=device,dtype=torch.bool),3,3)
    if mode=="pair":
        learner=DelayedPairSTDP(graph,(2,)*edges,PAIR)
    else:
        learner=DelayedThreeFactorSTDP(graph,(2,)*edges,REWARD)
    state=learner.initial_state(3)
    learner.validate(state,3,0)
    learner.validate(state,3,learner.max_delay)
    if edges:
        w=state.weights_nS.clone()
        w[:,0]=-0.  # torch.equal previously accepted either zero sign.
        learner.validate(replace(state,weights_nS=w),3,learner.max_delay)
    if mode=="reward":
        e=state.eligibility.clone()
        e[:,graph.is_inhibitory]=-0.
        e[:,~graph.is_inhibitory]=-.25
        learner.validate(replace(state,eligibility=e),3,learner.max_delay)
        if any(mask):
            e[:,graph.is_inhibitory]=.25
            with pytest.raises(ValueError,match="inhibitory eligibility"):
                learner.validate(replace(state,eligibility=e),3,learner.max_delay)
            e[:,graph.is_inhibitory]=float("nan")
            with pytest.raises(ValueError,match="eligibility must be finite"):
                learner.validate(replace(state,eligibility=e),3,learner.max_delay)
    # All current state checks must be retained, including when the edge
    # mask is empty and when several independent predicates fail.
    bad_post=state.post_trace.clone()
    bad_post[2,2]=float("nan")
    bad_history=state.spike_history.to(torch.float32)
    with pytest.raises(ValueError,match="finite and non-negative"):
        learner.validate(replace(state,post_trace=bad_post,spike_history=bad_history),3,0)
    with pytest.raises(ValueError,match="history shape"):
        learner.validate(replace(state,spike_history=bad_history),3,0)
    future=state.spike_history.clone()
    future[-1,2,2]=True
    with pytest.raises(ValueError,match="future spikes"):
        learner.validate(replace(state,spike_history=future),3,0)
    if any(mask):
        w=state.weights_nS.clone()
        w[2,graph.is_inhibitory]+=1.
        with pytest.raises(ValueError,match="inhibitory plasticity weights"):
            learner.validate(replace(state,weights_nS=w),3,learner.max_delay)
        with pytest.raises(ValueError,match="future spikes"):
            learner.validate(replace(state,weights_nS=w,spike_history=future),3,0)
    if edges and not all(mask):
        w=state.weights_nS.clone()
        w[2,~graph.is_inhibitory]=10.
        with pytest.raises(ValueError,match="bounds"):
            learner.validate(replace(state,weights_nS=w),3,learner.max_delay)
        if any(mask):
            w[2,graph.is_inhibitory]+=1.
            with pytest.raises(ValueError,match="inhibitory plasticity weights"):
                learner.validate(replace(state,weights_nS=w),3,learner.max_delay)


@pytest.mark.parametrize("device_name",["cpu","mps"])
def test_three_factor_combined_budget_eligibility_preserves_failure_priority(device_name):
    if device_name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
    from core.sparse_connectivity import SparseConnectivity
    from evaluation.heterogeneous_learning_benchmark import REWARD
    d=torch.device(device_name)
    g=SparseConnectivity(torch.tensor([0,1,2],device=d,dtype=torch.int64),
        torch.tensor([1,1,1],device=d,dtype=torch.int64),
        torch.tensor([.25,.25,.25],device=d),
        torch.tensor([False,False,True],device=d),3,3)
    learner=DelayedThreeFactorSTDP(g,(2,2,2),REWARD,excitatory_budget_nS=.5)
    state=learner.initial_state(2)
    learner.validate(state,2,2)
    w=state.weights_nS.clone()
    w[1,0]=.75  # Individually within bounds, but target receives too much.
    too_much=replace(state,weights_nS=w)
    with pytest.raises(ValueError,match="incoming excitatory weights exceed budget"):
        learner.validate(too_much,2,2)
    e=state.eligibility.clone()
    e[1,2]=.1
    with pytest.raises(ValueError,match="inhibitory eligibility"):
        learner.validate(replace(too_much,eligibility=e),2,2)
    e[1,2]=float("nan")
    with pytest.raises(ValueError,match="eligibility must be finite"):
        learner.validate(replace(too_much,eligibility=e),2,2)
    w=w.clone()  # Keep the budget-only fixture independent of later mutations.
    w[1,2]=.75  # Pair inhibitory-weight failure takes precedence over the rest.
    with pytest.raises(ValueError,match="inhibitory plasticity weights"):
        learner.validate(replace(too_much,weights_nS=w,eligibility=e),2,2)
    with pytest.raises(ValueError,match="inhibitory plasticity weights"):
        learner.validate(replace(too_much,weights_nS=w,eligibility=e[:,:1]),2,2)
    with pytest.raises(ValueError,match="eligibility must be finite"):
        learner.validate(replace(too_much,eligibility=e[:,:1]),2,2)
    # Numeric pair failure precedes even malformed eligibility and budget.
    w[1,0]=float("nan")
    with pytest.raises(ValueError,match="finite and non-negative"):
        learner.validate(replace(too_much,weights_nS=w,eligibility=e[:,:1]),2,2)
    # Original valid state was not modified by rejected validation.
    learner.validate(state,2,2)
    assert torch.equal(state.weights_nS,g.weights_nS.expand(2,-1))
