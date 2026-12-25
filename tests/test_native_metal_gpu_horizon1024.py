import os
import pytest
import torch
from evaluation.native_metal_gpu_horizon1024 import N,STEPS,CHUNKS,TILE,planning_gpu_streamed,expected_calls
from evaluation.native_metal_streamed_drive import create_streamed_workload,generated_chunks
from evaluation.heterogeneous_learning_benchmark import learning_workload

def test_gpu_streamed_ledger_same_floor():
    p=planning_gpu_streamed(N,STEPS,CHUNKS,TILE)
    assert p["native_state_elements"]==3473408 and p["native_state_limit"]==10000000
    assert p["old_required_bytes"]==4496293888 and p["full_drive_tiled_required_bytes"]==3640655872
    assert p["floor_bytes"]==3221225472 and p["extra_headroom_bytes"]==67108864 and p["required_bytes"]==3288334336
    assert p["ledger"]["bounded_drive_and_basis_reserve"]==403448832
    assert p["ledger"]["native_trace_reserve"]==1140850688 and p["ledger"]["reference_trace_reserve"]==285212672
    assert expected_calls(STEPS,256,6)=={"steps":6144,"chunks":24,"last_dispatches":801}
    assert expected_calls(STEPS,512,6)=={"steps":6144,"chunks":12,"last_dispatches":1601}
    with pytest.raises(ValueError):planning_gpu_streamed(N,STEPS,CHUNKS,65)

def test_exact_full_original_1024_cpu_isolated():
    # Original source allocated only in this separate dedicated test process,
    # never in the streaming-only actual MPS benchmark.
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("bounded dedicated job only")
    dev=torch.device("cpu")
    cfg,drive,reward,budget=learning_workload(N,STEPS,dev)
    candidate,base,b2=create_streamed_workload(N,dev)
    assert cfg.fingerprint()==candidate.fingerprint() and b2==budget
    for chunk in CHUNKS:
        count=0
        for end,c,r in generated_chunks(base,STEPS,chunk,dev):
            assert torch.equal(c,drive[end-c.shape[0]:end]) and torch.equal(r,reward[end-r.shape[0]:end])
            count+=c.numel();del c,r
        assert count==N*STEPS
