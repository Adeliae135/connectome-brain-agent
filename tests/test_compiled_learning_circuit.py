"""Prepared compiled learning opt-in preserves validated state and reward branches."""
from dataclasses import replace
import os
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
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
    for mode in ("eager","compiled_whole"):
        _,call=make_runtime(cfg,mode,dynamics_mode="eager",projection_mode="dense")
        with pytest.raises(ValueError,match="non-finite|invalid"):
            call(drive[:2],modulator=signal)
