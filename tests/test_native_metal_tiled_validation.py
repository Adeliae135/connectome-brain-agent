from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_check
from evaluation.native_metal_tiled_validation import check_tiled,cpu_sections,assert_exact_sections,COMMON
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

def case(device):
    cfg,drive,reward,budget=learning_workload(65,40,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    return cfg,drive,signal

def compare(cfg,drive,signal,c):
    old=_check(cfg,drive,signal,16,_ref(cfg),c.simulate)
    a,first=check_tiled(cfg,drive,signal,16,16,_ref(cfg),c.simulate)
    b,second=check_tiled(cfg,drive,signal,16,5,_ref(cfg),c.simulate)
    for key in ("spikes","changed_batch_edges","checkpoint_tensor_bytes","spike_mismatches"):
        assert old[key]==a[key]==b[key]
    assert a["native_chunks"]==b["native_chunks"]==3
    assert a["reference_tiles"]==3 and b["reference_tiles"]==10
    assert a["compared_spike_positions"]==b["compared_spike_positions"]==drive.numel()
    assert a["compared_analog_positions"]==b["compared_analog_positions"]==4*drive.numel()
    assert a["max_reference_trace_bytes"]==65*16*17 and b["max_reference_trace_bytes"]==65*5*17
    assert a["max_simultaneous_trace_bytes"]==65*32*17 and b["max_simultaneous_trace_bytes"]==65*21*17
    assert_exact_sections(cpu_sections(first.to_sections(cfg)),cpu_sections(second.to_sections(cfg)))

def test_tiled_validation_cpu():
    cfg,drive,signal=case(torch.device("cpu"));compare(cfg,drive,signal,PreparedLearningCircuit(cfg))

@pytest.mark.parametrize("field",["spikes","voltage_mV"])
def test_tiled_validation_detects_later_tile_fault(field):
    cfg,drive,signal=case(torch.device("cpu"));c=PreparedLearningCircuit(cfg)
    def bad(current,**kwargs):
        out=c.simulate(current,**kwargs)
        value=getattr(out,field).clone()
        if field=="spikes":value[13,0,0]=~value[13,0,0]
        else:value[13,0,0]+=1000.
        return replace(out,**{field:value})
    with pytest.raises(AssertionError):
        check_tiled(cfg,drive,signal,16,5,_ref(cfg),bad)

def test_tiled_validation_actual_mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual MPS job only")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,signal=case(torch.device("mps"));compare(cfg,drive,signal,NativeMetalLearningCircuit(cfg,target_block=True,**COMMON))
