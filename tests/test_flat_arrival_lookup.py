from dataclasses import replace

import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit, _flat_history_local_step
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_realtime_profile import parity
from evaluation.heterogeneous_learning_scaling import _ref


def device_for(name):
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    return torch.device(name)


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("batch",[1,3])
def test_flat_native_history_exact_local_step(name,batch):
    device=device_for(name)
    base,_,reward,budget=learning_workload(32,16,device)
    cfg,_=condition(base,reward,budget,"pair")
    learner=cfg.learner()
    state=learner.initial_state(batch)
    # Noncontiguous delay-major logical history, distinct batch/delay/neuron data.
    h=((torch.arange(batch*learner.max_delay*32,device=device).reshape(batch,learner.max_delay,32)%5)==0).transpose(0,1)
    state=replace(state,spike_history=h,
                  arrival_trace=state.arrival_trace+0.25,post_trace=state.post_trace+0.125)
    original=h.clone()
    for offset in range(2*learner.max_delay):
        logical_step=learner.max_delay+offset
        emitted=(torch.arange(batch*32,device=device).reshape(batch,32)+offset)%7==0
        learner.validate(state,batch,logical_step)
        old=learner._local_step_unchecked(emitted,state,logical_step=logical_step,dt_ms=cfg.dt_ms)
        new=_flat_history_local_step(learner,emitted,state,logical_step=logical_step,dt_ms=cfg.dt_ms)
        for a,b in zip(old,new,strict=True):
            assert torch.equal(a,b)
            if a.is_floating_point():
                assert torch.equal(torch.signbit(a),torch.signbit(b))
        assert torch.equal(state.spike_history,original)


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_flat_prepared_full_multibatch_checkpoint(name,mode):
    device=device_for(name)
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,mode)
    drive=drive.repeat(1,2,1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    reference=_ref(cfg)(drive,modulator=signal)
    flat=PreparedLearningCircuit(cfg,flat_history=True)
    dense=PreparedLearningCircuit(cfg)
    assert flat.config_fingerprint==dense.config_fingerprint
    for circuit in (dense,flat):
        check=parity(cfg,reference,circuit.simulate,drive,signal,8)
        assert check["full_trace_and_final_checkpoint"]=="passed"
        assert check["restored_continuation"]=="passed"
        assert check["spike_mismatches"]==0


def test_flat_history_requires_boolean_and_eager_learning():
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"competitive")
    with pytest.raises(TypeError):
        PreparedLearningCircuit(cfg,flat_history=1)
    with pytest.raises(ValueError):
        PreparedLearningCircuit(cfg,flat_history=True,learning_mode="compiled_validated")


def test_small_full_benchmark():
    from evaluation.flat_arrival_lookup_benchmark import run
    report=run(torch.device("cpu"),sizes=(32,),modes=("competitive",),chunks=(8,16),runs=1)
    assert len(report["rows"])==2
    for r in report["rows"]:
        assert r["baseline_parity"]["spike_mismatches"]==r["candidate_parity"]["spike_mismatches"]==0
        assert r["candidate_steps_s"]>0 and r["flat_index_bytes_batch1"]==32*16*8
