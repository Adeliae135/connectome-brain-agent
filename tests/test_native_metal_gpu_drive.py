import os
import pytest
import torch
from evaluation.native_metal_gpu_drive import SOURCE,prepare_gpu_base,make_gpu_chunk,gpu_chunks
from evaluation.native_metal_streamed_drive import make_chunk,create_streamed_workload,COMMON
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

def test_gpu_source_formula():
    assert "t%3==0 && i%3==(t/3)%3" in SOURCE
    assert "t%16==13" in SOURCE and "t%8==5" in SOURCE
    assert "if(tid>=uint(n*steps))return" in SOURCE

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual MPS job only")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")
@pytest.mark.parametrize("n,start,steps",[(65,7,43),(1024,251,31),(1,13,2)])
def test_gpu_drive_exact(mps,n,start,steps):
    base=(torch.arange(n).reshape(1,1,n)%5==0).to(torch.float32)*850+50
    gpu=prepare_gpu_base(base,mps)
    exp,r=make_chunk(base,start,steps,mps);out,s=make_gpu_chunk(gpu,start,steps,mps)
    assert torch.equal(exp,out) and torch.equal(r,s)
    assert out.is_contiguous() and s.is_contiguous()
    with pytest.raises(ValueError):make_gpu_chunk(gpu,-1,steps,mps)
    with pytest.raises(ValueError):make_gpu_chunk(gpu,2**31-1,2,mps)

def test_gpu_streamed_full_reference(mps):
    cfg,drive,reward,budget=learning_workload(65,40,mps);cfg,reward=condition(cfg,reward,budget,"competitive")
    _,base,_=create_streamed_workload(65,mps);base=prepare_gpu_base(base,mps)
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
    a,s=check_tiled_chunks(cfg,_chunks(drive,reward,16),40,drive.numel(),5,_ref(cfg),c.simulate)
    b,t=check_tiled_chunks(cfg,gpu_chunks(base,40,16,mps),40,drive.numel(),5,_ref(cfg),c.simulate)
    for key in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions"):
        assert a[key]==b[key]
    assert_exact_sections(cpu_sections(s.to_sections(cfg)),cpu_sections(t.to_sections(cfg)))
