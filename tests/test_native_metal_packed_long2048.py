"""Conservative admission and exact original input/long-chunk proof."""
import os
import pytest
import torch
from evaluation.native_metal_combined_scale import expected_calls
from evaluation.native_metal_packed_long2048 import N,STEPS,CHUNKS,TILE,planning_packed_long
from evaluation.native_metal_projection_word import planning_projection_word
from evaluation.native_metal_streamed_drive import create_streamed_workload,generated_chunks
from evaluation.heterogeneous_learning_benchmark import learning_workload

@pytest.mark.parametrize("n,required,state",[(4096,3355443200,217088),(65536,4983636992,3473408)])
def test_long_packed_ledger(n,required,state):
    p=planning_packed_long(n)
    assert p["required_bytes"]==required
    assert p["native_state_elements"]==state
    assert p["native_state_limit"]==10000000 and p["state_allowed"]
    assert p["floor_bytes"]==3221225472
    assert p["extra_headroom_bytes"]==134217728
    assert p["ledger"]["second_static_layout_reserve"]==134217728
    assert p["ledger"]["native_trace_reserve"]==2*n*1024*17
    assert p["ledger"]["reference_trace_reserve"]==4*n*64*17
    assert p["ledger"]["bounded_drive_and_basis_reserve"]==12*n*1025+16*1024+1024
    if n==N:
        assert p["required_bytes"]>=planning_projection_word(512)["required_bytes"]
    assert expected_calls(STEPS,512,6)=={"steps":12288,"chunks":24,"last_dispatches":1601}
    assert expected_calls(STEPS,1024,6)=={"steps":12288,"chunks":12,"last_dispatches":3201}

@pytest.mark.parametrize("n",[0,True,4095,65535,131072,262144])
def test_unsupported_scale(n):
    with pytest.raises(ValueError,match="scale"):
        planning_packed_long(n)

def original_proof(n):
    cfg,drive,reward,budget=learning_workload(n,STEPS,torch.device("cpu"))
    candidate,base,b2=create_streamed_workload(n,torch.device("cpu"))
    assert cfg.fingerprint()==candidate.fingerprint() and b2==budget
    for chunk in CHUNKS:
        count=0
        for end,c,r in generated_chunks(base,STEPS,chunk,torch.device("cpu")):
            assert torch.equal(c,drive[end-c.shape[0]:end])
            assert torch.equal(r,reward[end-r.shape[0]:end])
            count+=c.numel()
            del c,r
        assert count==n*STEPS

def test_full_original_4k_cpu():
    original_proof(4096)

def test_full_original_65k_cpu_isolated():
    if os.environ.get("CONNECTOME_M4PRO_LONG_PROOF")!="1":
        pytest.skip("bounded large-memory dedicated M4 job only")
    original_proof(N)

def test_memory_refusal_has_no_execution_evidence():
    from evaluation.native_metal_packed_long2048 import verify_memory_blocked
    from copy import deepcopy
    n=4096
    p=planning_packed_long(n)
    p.update(host_available_bytes=p["required_bytes"]-1,mps_recommended_bytes=2*p["required_bytes"],mps_driver_allocated_bytes=0,allowed=False)
    d={"status":"blocked_memory","environment":{"device_type":"mps","mps_available":True},
       "condition":{"neurons":n,"edges":n*16,"steps":STEPS,"chunks":{"short":512,"long":1024},"reference_tile":TILE,"learning":"competitive"},
       "parity":{},"preflight":p}
    verify_memory_blocked(d,n)
    for key,value in (("status","in_progress"),("timing",{}),("parity",{"short":{}})):
        bad=deepcopy(d);bad[key]=value
        with pytest.raises(AssertionError):
            verify_memory_blocked(bad,n)
    bad=deepcopy(d);bad["preflight"]["host_available_bytes"]=p["required_bytes"]
    with pytest.raises(AssertionError):
        verify_memory_blocked(bad,n)
