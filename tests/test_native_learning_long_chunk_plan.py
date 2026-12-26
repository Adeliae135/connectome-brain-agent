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



def test_extended_plan_and_counters():
    from evaluation.native_learning_long_chunk_plan import EXTENDED_STEPS
    c=conditions(EXTENDED_STEPS)
    assert c["steps"]==512 and c["method_chunks"]=={"compiled256":256,"active128":128,"active256":256}
    assert expected_counts(EXTENDED_STEPS)=={"active128":{"steps":3072,"chunks":24},"active256":{"steps":3072,"chunks":12}}
    a=planning_bytes(NEURONS,EXTENDED_STEPS,128,NEURONS*16,4)
    b=planning_bytes(NEURONS,EXTENDED_STEPS,256,NEURONS*16,4)
    assert b["native_state_elements"]==a["native_state_elements"]==53*NEURONS
    assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]
    assert b["state_allowed"] and b["native_state_limit"]==10_000_000


@pytest.mark.parametrize("args",[(131072,256,256,2097152,4),(65536,512,64,1048576,4),
    (65536,512,512,1048576,4),(65536,2048,256,1048576,4)])
def test_reject_extended_outside_checked_plan(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)


def test_extended_actual_same_workload_and_restored_checkpoint():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    from evaluation.native_cuda_learning_long_chunk_benchmark import make_methods
    from evaluation.native_learning_long_chunk_plan import EXTENDED_STEPS,methods_for_steps
    from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
    from evaluation.heterogeneous_learning_scaling import _check,_ref
    cfg,drive,reward,budget=learning_workload(128,EXTENDED_STEPS,torch.device("cuda"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    methods=make_methods(cfg,EXTENDED_STEPS);result={}
    chunks=methods_for_steps(EXTENDED_STEPS)
    for k,c in methods.items():
        result[k]=_check(cfg,drive,signal,chunks[k],_ref(cfg),c.simulate)
        assert result[k]["spike_mismatches"]==0 and result[k]["changed_batch_edges"]>0
        assert result[k]["full_checkpoint_parity"]==result[k]["checkpoint_restore_continuation"]=="passed"
    assert len({x["spikes"] for x in result.values()})==1
    assert len({x["changed_batch_edges"] for x in result.values()})==1
    assert methods["active128"]._native_chunk.__name__==methods["active256"]._native_chunk.__name__


def test_longer_plan_and_counters():
    from evaluation.native_learning_long_chunk_plan import LONGER_STEPS
    c=conditions(LONGER_STEPS)
    assert c["steps"]==1024 and c["method_chunks"]=={"compiled512":512,"active256":256,"active512":512}
    assert expected_counts(LONGER_STEPS)=={"active256":{"steps":6144,"chunks":24},"active512":{"steps":6144,"chunks":12}}
    a=planning_bytes(NEURONS,LONGER_STEPS,256,NEURONS*16,4)
    b=planning_bytes(NEURONS,LONGER_STEPS,512,NEURONS*16,4)
    assert b["native_state_elements"]==a["native_state_elements"]==53*NEURONS
    assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]
    assert b["state_allowed"] and b["native_state_limit"]==10_000_000


@pytest.mark.parametrize("args",[(262144,1024,512,4194304,4),(65536,1024,128,1048576,4),
    (65536,1024,1024,1048576,4),(65536,2048,512,1048576,4)])
def test_reject_longer_outside_checked_plan(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)


def test_longer_actual_same_workload_and_restored_checkpoint():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    from evaluation.native_cuda_learning_long_chunk_benchmark import make_methods
    from evaluation.native_learning_long_chunk_plan import LONGER_STEPS,methods_for_steps
    from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
    from evaluation.heterogeneous_learning_scaling import _check,_ref
    cfg,drive,reward,budget=learning_workload(128,LONGER_STEPS,torch.device("cuda"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    methods=make_methods(cfg,LONGER_STEPS);result={}
    chunks=methods_for_steps(LONGER_STEPS)
    for k,c in methods.items():
        result[k]=_check(cfg,drive,signal,chunks[k],_ref(cfg),c.simulate)
        assert result[k]["spike_mismatches"]==0 and result[k]["changed_batch_edges"]>0
        assert result[k]["full_checkpoint_parity"]==result[k]["checkpoint_restore_continuation"]=="passed"
    assert len({x["spikes"] for x in result.values()})==1
    assert len({x["changed_batch_edges"] for x in result.values()})==1
    assert methods["active256"]._native_chunk.__name__==methods["active512"]._native_chunk.__name__



def test_large_plan_and_counters():
    from evaluation.native_learning_long_chunk_plan import LARGE_NEURONS,EXTENDED_STEPS
    c=conditions(EXTENDED_STEPS,LARGE_NEURONS)
    assert c["neurons"]==131072 and c["steps"]==512 and c["edges"]==2097152
    assert c["method_chunks"]=={"compiled256":256,"active128":128,"active256":256}
    assert expected_counts(EXTENDED_STEPS)=={"active128":{"steps":3072,"chunks":24},"active256":{"steps":3072,"chunks":12}}
    a=planning_bytes(LARGE_NEURONS,EXTENDED_STEPS,128,LARGE_NEURONS*16,4)
    b=planning_bytes(LARGE_NEURONS,EXTENDED_STEPS,256,LARGE_NEURONS*16,4)
    assert a["native_state_elements"]==b["native_state_elements"]==53*LARGE_NEURONS
    assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]
    assert b["state_allowed"] and b["native_state_limit"]==10_000_000
    for horizon in (256,2048):
        with pytest.raises(ValueError,match="outside bounded"):
            conditions(horizon,LARGE_NEURONS)


@pytest.mark.parametrize("args",[(262144,512,256,4194304,4),(131072,2048,256,2097152,4),
    (131072,512,512,2097152,4),(131072,512,256,2097152,5)])
def test_reject_large_outside_checked_plan(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)


def test_large_actual_same_workload_and_restored_checkpoint():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    from evaluation.native_cuda_learning_long_chunk_benchmark import make_methods
    from evaluation.native_learning_long_chunk_plan import EXTENDED_STEPS,methods_for_steps
    from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
    from evaluation.heterogeneous_learning_scaling import _check,_ref
    cfg,drive,reward,budget=learning_workload(4096,EXTENDED_STEPS,torch.device("cuda"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    methods=make_methods(cfg,EXTENDED_STEPS);result={}
    chunks=methods_for_steps(EXTENDED_STEPS)
    for k,c in methods.items():
        result[k]=_check(cfg,drive,signal,chunks[k],_ref(cfg),c.simulate)
        assert result[k]["spike_mismatches"]==0 and result[k]["changed_batch_edges"]>0
        assert result[k]["full_checkpoint_parity"]==result[k]["checkpoint_restore_continuation"]=="passed"
    assert len({x["spikes"] for x in result.values()})==1
    assert len({x["changed_batch_edges"] for x in result.values()})==1
    assert methods["active128"]._native_chunk.__name__==methods["active256"]._native_chunk.__name__


def test_scale1024_plan_and_counters():
    from evaluation.native_learning_long_chunk_plan import LARGE_NEURONS,LONGER_STEPS
    c=conditions(LONGER_STEPS,LARGE_NEURONS)
    assert c["neurons"]==131072 and c["steps"]==1024 and c["edges"]==2097152
    assert c["method_chunks"]=={"compiled512":512,"active256":256,"active512":512}
    assert expected_counts(LONGER_STEPS)=={"active256":{"steps":6144,"chunks":24},"active512":{"steps":6144,"chunks":12}}
    a=planning_bytes(LARGE_NEURONS,LONGER_STEPS,256,LARGE_NEURONS*16,4)
    b=planning_bytes(LARGE_NEURONS,LONGER_STEPS,512,LARGE_NEURONS*16,4)
    assert a["native_state_elements"]==b["native_state_elements"]==53*LARGE_NEURONS
    assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]
    assert b["state_allowed"] and b["native_state_limit"]==10_000_000
    for horizon in (256,2048):
        with pytest.raises(ValueError,match="outside bounded"):
            conditions(horizon,LARGE_NEURONS)


@pytest.mark.parametrize("args",[(262144,1024,512,4194304,4),(131072,2048,512,2097152,4),
    (131072,1024,1024,2097152,4),(131072,1024,512,2097152,5)])
def test_reject_scale1024_outside_checked_plan(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)


def test_scale1024_actual_same_workload_and_restored_checkpoint():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    from evaluation.native_cuda_learning_long_chunk_benchmark import make_methods
    from evaluation.native_learning_long_chunk_plan import LONGER_STEPS,methods_for_steps
    from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
    from evaluation.heterogeneous_learning_scaling import _check,_ref
    cfg,drive,reward,budget=learning_workload(4096,LONGER_STEPS,torch.device("cuda"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    methods=make_methods(cfg,LONGER_STEPS);result={}
    chunks=methods_for_steps(LONGER_STEPS)
    for k,c in methods.items():
        result[k]=_check(cfg,drive,signal,chunks[k],_ref(cfg),c.simulate)
        assert result[k]["spike_mismatches"]==0 and result[k]["changed_batch_edges"]>0
        assert result[k]["full_checkpoint_parity"]==result[k]["checkpoint_restore_continuation"]=="passed"
    assert len({x["spikes"] for x in result.values()})==1
    assert len({x["changed_batch_edges"] for x in result.values()})==1
    assert methods["active256"]._native_chunk.__name__==methods["active512"]._native_chunk.__name__
