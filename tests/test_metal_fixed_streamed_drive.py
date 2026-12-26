"""Bounded generated fixed inputs must match original global pulses exactly."""
import os
import pytest
import torch

from evaluation.heterogeneous_learning_benchmark import learning_workload
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.metal_fixed_streamed_drive import fixed_chunk, fixed_chunks, verify_fixed_drive
from evaluation.metal_streamed_fixed_scale_benchmark import (
    graph_plan, construction_plan, intrinsic_reserve, group_reserve, packed_reserve,
    STEPS, CHUNK, DEGREE, FLAG_RESERVE,
)


@pytest.mark.parametrize("n",[65,509])
@pytest.mark.parametrize("chunk",[1,64,127])
def test_original_global_drive_exact(n,chunk):
    device=torch.device("cpu")
    _,full,_,_=learning_workload(n,512,device)
    base=full[1:2].clone()
    for regime,materialized in (("stress",full),("sparse",sparse_drive(full))):
        seen=0
        for start,current in fixed_chunks(base,512,chunk,regime,device):
            assert start==seen
            assert torch.equal(current,materialized[start:start+len(current)])
            assert current.shape[0]<=chunk
            seen+=len(current)
        assert seen==512
        assert verify_fixed_drive(base,512,chunk,regime)==512*n


@pytest.mark.parametrize("n",[131072,262144])
def test_certified_streamed_reserve_keeps_non_input_factors(n):
    p=graph_plan(n);slots=32*n
    assert p["host_required_bytes"]==n*CHUNK*12+n*DEGREE*128+n*256+256*1024**2+4*n
    assert p["device_required_bytes"]==n*CHUNK*4+n*DEGREE*64+n*128+256*1024**2
    assert p["max_generated_drive_bytes"]==4*n*CHUNK
    assert p["base_cpu_bytes"]==4*n
    assert p["steps"]==STEPS==512 and CHUNK==64
    assert construction_plan(n,slots)["unified_required_bytes"]==p["unified_required_bytes"]+FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n,slots)
    assert intrinsic_reserve(n,slots)==1024*n+8*n*DEGREE+68*slots
    with pytest.raises(ValueError):
        construction_plan(n,n*DEGREE-1)


def test_refuse_invalid_generation():
    base=torch.zeros((1,1,5))
    for regime,start,steps in (("x",0,1),("stress",-1,1),("sparse",0,0)):
        with pytest.raises(ValueError):
            fixed_chunk(base,start,steps,regime,torch.device("cpu"))
    with pytest.raises(ValueError):
        list(fixed_chunks(base,512,513,"sparse",torch.device("cpu")))


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("actual Metal required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_actual_mps_input_bit_exact(mps):
    _,full,_,_=learning_workload(509,512,torch.device("cpu"))
    base=full[1:2].clone()
    for regime,materialized in (("stress",full),("sparse",sparse_drive(full))):
        for start,current in fixed_chunks(base,512,67,regime,mps):
            assert torch.equal(current.cpu(),materialized[start:start+len(current)])
        assert verify_fixed_drive(base,512,67,regime,mps)==512*509
