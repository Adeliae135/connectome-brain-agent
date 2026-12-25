import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.native_metal_streamed_drive import make_chunk,generated_chunks,create_streamed_workload,COMMON
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

@pytest.mark.parametrize("n,steps,chunk",[(65,40,13),(32,41,7),(1024,128,64)])
def test_exact_generated_inputs(n,steps,chunk):
    dev=torch.device("cpu");cfg,drive,reward,budget=learning_workload(n,steps,dev)
    candidate,base,b2=create_streamed_workload(n,dev)
    assert cfg.fingerprint()==candidate.fingerprint() and b2==budget
    for end,c,r in generated_chunks(base,steps,chunk,dev):
        assert torch.equal(c,drive[end-c.shape[0]:end]) and torch.equal(r,reward[end-r.shape[0]:end])
    with pytest.raises(ValueError):make_chunk(base,-1,1,dev)
    with pytest.raises(ValueError):make_chunk(base.double(),0,1,dev)

def compare(dev,metal):
    cfg,drive,reward,budget=learning_workload(65,40,dev);cfg,reward=condition(cfg,reward,budget,"competitive")
    _,base,_=create_streamed_workload(65,dev)
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON) if metal else PreparedLearningCircuit(cfg)
    a,s=check_tiled_chunks(cfg,_chunks(drive,reward,16),40,drive.numel(),5,_ref(cfg),c.simulate)
    b,t=check_tiled_chunks(cfg,generated_chunks(base,40,16,dev),40,drive.numel(),5,_ref(cfg),c.simulate)
    for key in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions"):
        assert a[key]==b[key]
    assert_exact_sections(cpu_sections(s.to_sections(cfg)),cpu_sections(t.to_sections(cfg)))

def test_streamed_cpu_full_reference():
    compare(torch.device("cpu"),False)

def test_streamed_actual_mps_full_reference():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual MPS job only")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    compare(torch.device("mps"),True)
