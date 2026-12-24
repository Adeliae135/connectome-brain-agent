"""Prepared compiled learning opt-in preserves validated state and reward branches."""
from dataclasses import replace
import os
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.compiled_plasticity import FactoredArrivalLayout,make_kernel,pack,unpack,plasticity_valid,_range_finite
from core.delayed_pair_stdp import DelayedPairSTDP
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.sparse_connectivity import SparseConnectivity
from evaluation.heterogeneous_learning_benchmark import PAIR,REWARD
from evaluation.compiled_learning_circuit_benchmark import make_runtime
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity

compile_test=pytest.mark.skipif(os.environ.get("ENABLE_COMPILED_CIRCUIT_TESTS")!="1",
                               reason="actual compiler tests run in dedicated workflow")


def test_default_and_invalid_learning_mode():
    base,_,signal,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,signal,budget,"competitive")
    assert PreparedLearningCircuit(cfg).learning_backend_compile_calls=={}
    with pytest.raises(ValueError,match="learning_mode"):
        PreparedLearningCircuit(cfg,learning_mode="invalid")
    with pytest.raises(ValueError,match="compiled_precise"):
        PreparedLearningCircuit(cfg,learning_mode="compiled_whole",dynamics_mode="compiled")
    with pytest.raises(ValueError,match="compiled_precise"):
        PreparedLearningCircuit(cfg,learning_mode="compiled_factored",dynamics_mode="compiled")


@compile_test
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("skip",[True,False])
def test_compiled_learning_batch_restore_and_invalid_checkpoint(mode,skip):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,rewards,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,rewards,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,"compiled_whole",dynamics_mode="eager",projection_mode="dense",skip_zero_reward=skip)
    ref=_ref(cfg)(drive,modulator=signal)
    r=parity(cfg,ref,call,drive,signal,8)
    expected={"pair"} if mode=="pair" else ({mode+"_zero",mode+"_active"} if skip else {mode+"_active"})
    calls=obj.learning_backend_compile_calls
    assert {k for k,v in calls.items() if v>0}==expected
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
    _,eager=make_runtime(cfg,"eager",dynamics_mode="eager",projection_mode="dense")
    first=eager(drive[:8],modulator=None if signal is None else signal[:8])
    later=call(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    ref_later=eager(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    assert torch.equal(later.spikes,ref_later.spikes)
    bad_plasticity=replace(first.final_state.plasticity,weights_nS=first.final_state.plasticity.weights_nS.clone().fill_(float("nan")))
    with pytest.raises(ValueError,match="finite"):
        call(drive[8:12],initial_state=replace(first.final_state,plasticity=bad_plasticity),
             modulator=None if signal is None else signal[8:12])


@compile_test
def test_compiled_reward_rejects_overflow_before_clipping():
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,_=condition(base,reward,budget,"reward")
    cfg=replace(cfg,plasticity_parameters=replace(cfg.plasticity_parameters,learning_rate=1e20))
    signal=reward[:2].clone().fill_(1e20)
    for mode in ("eager","compiled_whole","compiled_validated","compiled_compact_eligibility"):
        _,call=make_runtime(cfg,mode,dynamics_mode="eager",projection_mode="dense")
        with pytest.raises(ValueError,match="non-finite|invalid"):
            call(drive[:2],modulator=signal)


def shared_source_learner(mode,empty=False):
    pre=[] if empty else [0,0,0,0,1,1,1]
    post=[] if empty else [1,2,1,3,0,2,3]
    delays=() if empty else (1,1,3,3,2,2,3)
    g=SparseConnectivity(torch.tensor(pre,dtype=torch.long),torch.tensor(post,dtype=torch.long),
        torch.full((len(pre),),.1),torch.tensor([] if empty else
        [False,True,False,False,False,True,False],dtype=torch.bool),4,4)
    if mode=="pair":
        return DelayedPairSTDP(g,delays,PAIR)
    return DelayedThreeFactorSTDP(g,delays,REWARD,excitatory_budget_nS=.5 if mode=="competitive" else None)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("empty",[False,True])
def test_factored_native_exact_trajectory_and_layout(mode,empty):
    learner=shared_source_learner(mode,empty)
    layout=FactoredArrivalLayout(learner)
    native=learner.initial_state(2)
    factored=layout.compress(native)
    assert layout.source.numel()==(0 if empty else 4)
    assert layout.statistics(2,learner.graph.dtype)["compact_arrival_bytes"]==(0 if empty else 32)
    # Test multiple ring wraps, both reward signs, zero rows, and two
    # independent batch histories, while preserving edge order and flags.
    for step in range(11):
        emitted=(torch.arange(4)[None,:]+step+torch.arange(2)[:,None])%3==0
        signal=torch.tensor([.5,-.75]) if step%3==1 else torch.zeros(2)
        branch="pair" if mode=="pair" else mode+("_active" if step%3==1 else "_zero")
        write=torch.tensor([step%learner.max_delay],dtype=torch.long)
        slots=(write-torch.tensor(learner.delays,dtype=torch.long)).remainder(learner.max_delay)
        compact_slots=(write-layout.delays).remainder(learner.max_delay)
        expected=make_kernel(learner,branch,.2)(emitted,*unpack(native),slots,write,signal)
        actual=make_kernel(learner,branch,.2,arrival_layout=layout)(emitted,*unpack(factored),compact_slots,write,signal)
        native=pack(expected[:5],branch)
        factored=pack(actual[:5],branch)
        expanded=layout.expand(factored)
        for a,b in zip((*unpack(expanded),*actual[5:]),expected,strict=True):
            assert torch.equal(a,b)
        learner.validate(expanded,2,step+1)
        assert torch.equal(layout.compress(expanded).arrival_trace,factored.arrival_trace)


def test_factored_rejects_nonrepresentable_valid_native_checkpoint():
    learner=shared_source_learner("pair")
    state=learner.initial_state(2)
    layout=FactoredArrivalLayout(learner)
    for differing in (1.,-0.):
        arrival=state.arrival_trace.clone()
        arrival[1,1]=differing
        bad=replace(state,arrival_trace=arrival)
        learner.validate(bad,2,0)  # valid native state need not be factorable
        with pytest.raises(ValueError,match="not exactly factorable"):
            layout.compress(bad)
        assert torch.equal(torch.signbit(bad.arrival_trace),torch.signbit(arrival))


@compile_test
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_factored_compiled_full_circuit_and_native_checkpoint(mode):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,"compiled_factored",dynamics_mode="eager",projection_mode="dense")
    ref=_ref(cfg)(drive,modulator=signal)
    result=parity(cfg,ref,call,drive,signal,8)
    assert result["spike_mismatches"]==0 and result["restored_continuation"]=="passed"
    assert all(v>=1 for v in obj.learning_backend_compile_calls.values())
    # Native eager -> factored -> native eager continuation, with a
    # non-aligned start and changed input/modulator.
    _,eager=make_runtime(cfg,"eager",dynamics_mode="eager",projection_mode="dense")
    first=eager(drive[:5],modulator=None if signal is None else signal[:5])
    medium=call(drive[5:10],initial_state=first.final_state,modulator=None if signal is None else -signal[5:10])
    expected=eager(drive[5:10],initial_state=first.final_state,modulator=None if signal is None else -signal[5:10])
    from evaluation.heterogeneous_learning_benchmark import _check_prepared
    _check_prepared(expected,medium,cfg)
    final=eager(drive[10:],initial_state=medium.final_state,modulator=None if signal is None else signal[10:])
    exact=eager(drive[10:],initial_state=expected.final_state,modulator=None if signal is None else signal[10:])
    _check_prepared(exact,final,cfg)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("validation",["reference","range"])
@pytest.mark.parametrize("empty",[False,True])
def test_fused_validation_pure_exact_trajectory_and_scalar(mode,validation,empty):
    learner=shared_source_learner(mode,empty)
    state=learner.initial_state(2)
    for step in range(11):
        emitted=(torch.arange(4)[None,:]+step+torch.arange(2)[:,None])%3==0
        signal=torch.tensor([.5,-.75]) if step%3==1 else torch.zeros(2)
        branch="pair" if mode=="pair" else mode+("_active" if step%3==1 else "_zero")
        write=torch.tensor([step%learner.max_delay],dtype=torch.long)
        slots=(write-torch.tensor(learner.delays,dtype=torch.long)).remainder(learner.max_delay)
        args=(emitted,*unpack(state),slots,write,signal)
        normal=make_kernel(learner,branch,.2)(*args)
        fused=make_kernel(learner,branch,.2,fused_validation=validation)(*args)
        for actual,expected in zip((*fused[:5],*fused[6:]),(*normal[:5],*normal[6:]),strict=True):
            assert torch.equal(actual,expected)
        state=pack(normal[:5],branch)
        delta_valid=_range_finite(normal[5]) if validation=="range" else torch.isfinite(normal[5]).all()
        assert fused[5].shape==() and fused[5].dtype==torch.bool
        assert torch.equal(fused[5],delta_valid & plasticity_valid(learner,state,
            weights_changed=not branch.endswith("_zero"),validation_mode=validation))
        assert fused[5]


@pytest.mark.parametrize("validation",["reference","range"])
def test_fused_validation_rejects_invalid_intermediate_eligibility(validation):
    learner=shared_source_learner("reward")
    state=learner.initial_state(2)
    emitted=torch.zeros((2,4),dtype=torch.bool)
    write=torch.tensor([0],dtype=torch.long)
    slots=(write-torch.tensor(learner.delays,dtype=torch.long)).remainder(learner.max_delay)
    # Private body diagnostic: corrupt excitatory eligibility only, while
    # zero reward leaves the weight tensor untouched. Scalar must be false.
    eligibility=state.eligibility.clone()
    eligibility[0,0]=float("inf")
    bad=replace(state,eligibility=eligibility)
    got=make_kernel(learner,"reward_zero",.2,fused_validation=validation)(
        emitted,*unpack(bad),slots,write,torch.zeros(2))
    assert got[5].shape==() and not got[5]
    assert torch.equal(got[2],state.weights_nS)


@compile_test
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("validation",["reference","range"])
def test_fused_compiled_full_circuit(mode,validation):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,rewards,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,rewards,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,"compiled_validated",dynamics_mode="eager",projection_mode="dense",
                          validation_mode=validation)
    ref=_ref(cfg)(drive,modulator=signal)
    result=parity(cfg,ref,call,drive,signal,8)
    assert result["spike_mismatches"]==0 and result["restored_continuation"]=="passed"
    expected={"pair"} if mode=="pair" else {mode+"_zero",mode+"_active"}
    calls=obj.learning_backend_compile_calls
    assert set(calls)==expected and min(calls.values())>=1
    assert obj._compiled_learning.fused_validation==validation


def test_compact_eligibility_requires_three_factor():
    base,drive,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    with pytest.raises(ValueError,match="three-factor"):
        PreparedLearningCircuit(cfg,learning_mode="compiled_compact_eligibility")


@compile_test
@pytest.mark.parametrize("mode",["reward","competitive"])
@pytest.mark.parametrize("validation",["reference","range"])
@pytest.mark.parametrize("skip",[True,False])
def test_compact_eligibility_compiled_native_boundary(mode,validation,skip):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,"compiled_compact_eligibility",dynamics_mode="eager",projection_mode="dense",
                          validation_mode=validation,skip_zero_reward=skip)
    ref=_ref(cfg)(drive,modulator=signal)
    result=parity(cfg,ref,call,drive,signal,8)
    assert result["spike_mismatches"]==0 and result["restored_continuation"]=="passed"
    expected={mode+"_zero",mode+"_active"} if skip else {mode+"_active"}
    calls=obj.learning_backend_compile_calls
    # The compiler owns both branch objects; only invoked branches count.
    assert {k for k,v in calls.items() if v>0}==expected
    if not skip:
        assert calls[mode+'_zero']==0
    # Arbitrary native checkpoint may contain legal inhibited negative
    # zero; the compact representation rejects rather than normalize it.
    _,eager=make_runtime(cfg,"eager",dynamics_mode="eager",projection_mode="dense")
    first=eager(drive[:5],modulator=signal[:5])
    x=first.final_state.plasticity
    e=x.eligibility.clone()
    idx=obj._compiled_learning.eligibility_layout.inh
    e[0,idx[0]]=-0.
    invalid=replace(first.final_state,plasticity=replace(x,eligibility=e))
    obj._validate_checkpoint(invalid)
    with pytest.raises(ValueError,match="positive zero"):
        call(drive[5:8],initial_state=invalid,modulator=signal[5:8])
    mid=call(drive[5:10],initial_state=first.final_state,modulator=signal[5:10])
    exact=eager(drive[5:10],initial_state=first.final_state,modulator=signal[5:10])
    from evaluation.heterogeneous_learning_benchmark import _check_prepared
    _check_prepared(exact,mid,cfg)
    later=eager(drive[10:],initial_state=mid.final_state,modulator=signal[10:])
    expected_later=eager(drive[10:],initial_state=exact.final_state,modulator=signal[10:])
    _check_prepared(expected_later,later,cfg)
