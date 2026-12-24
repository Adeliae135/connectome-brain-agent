"""Full circuit behavior under explicit group-projection compilation."""
from dataclasses import replace
import os
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.compiled_projection_circuit_benchmark import make_runtime
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity

compile_test=pytest.mark.skipif(os.environ.get("ENABLE_COMPILED_CIRCUIT_TESTS")!="1",
                               reason="actual compiler tests run in dedicated workflow")


def test_default_and_precision_modes():
    cfg,drive,_,_=learning_workload(32,16,torch.device("cpu"))
    obj=PreparedFixedCircuit(cfg)
    obj.simulate(drive[:2])
    assert obj.projection_backend_compile_calls==0
    with pytest.raises(ValueError,match="projection_mode"):
        PreparedFixedCircuit(cfg,projection_mode="invalid")
    with pytest.raises(ValueError,match="compiled_precise"):
        PreparedFixedCircuit(cfg,projection_mode="compiled_group",dynamics_mode="compiled")


@compile_test
@pytest.mark.parametrize("mode",["fixed","pair","reward","competitive"])
@pytest.mark.parametrize("dynamics_mode",["eager","compiled_precise"])
def test_compiled_group_batch_restore_and_rejected_checkpoint(mode,dynamics_mode):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,rewards,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,rewards,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,"compiled_group",dynamics_mode)
    ref=_ref(cfg)(drive,modulator=signal)
    r=parity(cfg,ref,call,drive,signal,8)
    assert obj.projection_backend_compile_calls>=1
    assert (obj.dynamics_backend_compile_calls>=1)==(dynamics_mode=="compiled_precise")
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
    _,eager=make_runtime(cfg,"dense","eager")
    first=eager(drive[:8],modulator=None if signal is None else signal[:8])
    later=call(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    ref_later=eager(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    assert torch.equal(later.spikes,ref_later.spikes)
    bad=first.final_state.pending_inhibitory_nS.clone().fill_(float("nan"))
    with pytest.raises(ValueError,match="finite"):
        call(drive[8:12],initial_state=replace(first.final_state,pending_inhibitory_nS=bad),
             modulator=None if signal is None else signal[8:12])
