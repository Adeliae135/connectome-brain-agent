"""Strict long-chunk plan and same-drive CUDA streaming boundary checks."""
import os
import pytest
import torch
from evaluation.native_learning_long_chunk_plan import conditions,planning_bytes,expected_counts,NEURONS,STEPS


def test_long_chunk_plan_and_counters():
    c=conditions()
    assert c["neurons"]==65536 and c["steps"]==256 and c["edges"]==1048576
    assert c["method_chunks"]=={"compiled128":128,"active64":64,"active128":128}
    assert expected_counts()=={"active64":{"steps":1536,"chunks":24},"active128":{"steps":1536,"chunks":12}}
    a=planning_bytes(NEURONS,STEPS,64,NEURONS*16,4)
    b=planning_bytes(NEURONS,STEPS,128,NEURONS*16,4)
    assert a["native_state_elements"]==b["native_state_elements"]==53*NEURONS
    assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]
    assert b["state_allowed"] and b["native_state_limit"]==10_000_000


@pytest.mark.parametrize("args",[(131072,256,128,2097152,4),(65536,128,64,1048576,4),
    (65536,256,256,1048576,4),(65536,256,128,1048576,5)])
def test_reject_outside_restored_plan(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)


def test_actual_long_chunk_same_workload_and_restored_checkpoint():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    from evaluation.native_cuda_learning_long_chunk_benchmark import make_methods
    from evaluation.native_learning_long_chunk_plan import METHOD_CHUNKS
    from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
    from evaluation.heterogeneous_learning_scaling import _check,_ref
    cfg,drive,reward,budget=learning_workload(128,STEPS,torch.device("cuda"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    methods=make_methods(cfg);result={}
    for k,c in methods.items():
        result[k]=_check(cfg,drive,signal,METHOD_CHUNKS[k],_ref(cfg),c.simulate)
        assert result[k]["spike_mismatches"]==0 and result[k]["changed_batch_edges"]>0
        assert result[k]["full_checkpoint_parity"]==result[k]["checkpoint_restore_continuation"]=="passed"
    assert len({x["spikes"] for x in result.values()})==1
    assert len({x["changed_batch_edges"] for x in result.values()})==1
    assert methods["active64"]._native_chunk.__name__==methods["active128"]._native_chunk.__name__
