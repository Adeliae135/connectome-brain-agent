import os
import pytest
import torch
from evaluation.native_metal_learning_long_benchmark import planning,count,CHUNKS,N,STEPS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

def test_plan_counts():
    p=planning();assert p["state_allowed"] and p["native_state_elements"]==53*N
    assert CHUNKS=={"compact128":128,"native32":32,"native64":64,"native128":128}
    assert count(32)=={"steps":256,"chunks":8,"last_dispatches":101}
    assert count(64)=={"steps":256,"chunks":4,"last_dispatches":201}
    assert count(128)=={"steps":256,"chunks":2,"last_dispatches":401}
    for x in (0,16,256,1024):
        with pytest.raises(ValueError,match="unbounded"):count(x)

def test_long_actual_mps_reference_and_restores():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,reward,budget=learning_workload(4096,STEPS,torch.device("mps"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    native=NativeMetalLearningCircuit(cfg)
    results={}
    for c in (32,64,128):
        results[c]=_check(cfg,drive,signal,c,_ref(cfg),native.simulate)
        assert results[c]["full_checkpoint_parity"]==results[c]["checkpoint_restore_continuation"]=="passed"
        assert results[c]["spike_mismatches"]==0 and results[c]["changed_batch_edges"]>0
    assert len({v["spikes"] for v in results.values()})==len({v["changed_batch_edges"] for v in results.values()})==1


def test_extended_plan_and_counts():
    from evaluation.native_metal_learning_long_benchmark import methods_for_steps
    p=planning(512);assert p["state_allowed"] and p["native_state_elements"]==53*N
    assert p["estimate_bytes"]>=planning()["estimate_bytes"] and p["estimate_bytes"]>=3*1024**3
    assert methods_for_steps(512)=={"compact256":256,"native128":128,"native256":256}
    assert count(128,512)=={"steps":512,"chunks":4,"last_dispatches":401}
    assert count(256,512)=={"steps":512,"chunks":2,"last_dispatches":801}
    for x in (0,64,512,1024):
        with pytest.raises(ValueError,match="unbounded"):count(x,512)
    with pytest.raises(ValueError,match="unbounded"):planning(1024)

def test_extended_actual_mps_reference_and_restore():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,reward,budget=learning_workload(4096,512,torch.device("mps"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    native=NativeMetalLearningCircuit(cfg)
    results={c:_check(cfg,drive,signal,c,_ref(cfg),native.simulate) for c in (128,256)}
    for r in results.values():
        assert r["full_checkpoint_parity"]==r["checkpoint_restore_continuation"]=="passed"
        assert r["spike_mismatches"]==0 and r["changed_batch_edges"]>0
    assert len({r["spikes"] for r in results.values()})==len({r["changed_batch_edges"] for r in results.values()})==1
