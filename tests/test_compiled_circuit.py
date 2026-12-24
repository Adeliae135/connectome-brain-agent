"""Prepared compiled dynamics remain opt-in and preserve recurrent state."""
from dataclasses import replace
import os
import pytest
import torch

from core.compiled_dynamics import precision_cast_options
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.compiled_circuit_benchmark import make_runtime
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity

COMPILE_TESTS=os.environ.get("ENABLE_COMPILED_CIRCUIT_TESTS")=="1"
compile_test=pytest.mark.skipif(not COMPILE_TESTS,reason="actual compiler tests run in dedicated benchmark workflow")


def test_default_and_invalid_mode():
    cfg,drive,_,_=learning_workload(32,16,torch.device("cpu"))
    obj=PreparedFixedCircuit(cfg)
    assert obj.dynamics_backend_compile_calls==0
    obj.simulate(drive[:2])
    assert obj.dynamics_backend_compile_calls==0
    with pytest.raises(ValueError,match="dynamics_mode"):
        PreparedFixedCircuit(cfg,dynamics_mode="invalid")


@compile_test
@pytest.mark.parametrize('dynamics_mode',['compiled','compiled_precise'])
@pytest.mark.parametrize("mode",["fixed","pair","reward","competitive"])
def test_compiled_recurrent_batch_and_restore(mode,dynamics_mode):
    import torch._dynamo as dynamo
    dynamo.reset()
    device=torch.device(os.environ.get("COMPILED_TEST_DEVICE","cpu"))
    base,drive,rewards,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,rewards,budget,mode)
    drive=torch.cat((drive,torch.zeros_like(drive)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    obj,call=make_runtime(cfg,dynamics_mode)
    ref=_ref(cfg)(drive,modulator=signal)
    r=parity(cfg,ref,call,drive,signal,8)
    assert obj.dynamics_backend_compile_calls>=1
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
    eager_obj,eager=make_runtime(cfg,"eager")
    first=eager(drive[:8],modulator=None if signal is None else signal[:8])
    later=call(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    ref_later=eager(drive[8:12],initial_state=first.final_state,modulator=None if signal is None else signal[8:12])
    assert torch.equal(later.spikes,ref_later.spikes)
    bad=first.final_state.pending_inhibitory_nS.clone().fill_(float("nan"))
    with pytest.raises(ValueError,match="finite"):
        call(drive[8:12],initial_state=replace(first.final_state,pending_inhibitory_nS=bad),modulator=None if signal is None else signal[8:12])


def test_precision_scope_restores_even_on_error():
    from torch._inductor import config
    if not hasattr(config,"emulate_precision_casts"):
        with pytest.raises(RuntimeError,match="unavailable"):
            with precision_cast_options(True):
                pass
        return
    original=config.emulate_precision_casts
    with pytest.raises(RuntimeError,match="sentinel"):
        with precision_cast_options(True):
            assert config.emulate_precision_casts is True
            raise RuntimeError("sentinel")
    assert config.emulate_precision_casts==original
