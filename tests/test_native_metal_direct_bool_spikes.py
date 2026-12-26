"""Exact bool-buffer view contract; no change to native shader arithmetic."""
import os
import pytest
import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_large_sparse import create_sparse_workload
from evaluation.native_metal_combined_scale import COMMON
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_benchmark import _check_prepared
from core.learning_execution import prepare_learning_circuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState


def test_cpu_bool_view_preserves_one_byte_storage():
    canonical=torch.zeros(8,dtype=torch.bool)
    raw=canonical.view(torch.uint8)
    assert raw.element_size()==canonical.element_size()==1
    assert raw.shape==canonical.shape
    raw[::2]=1
    assert torch.equal(canonical,torch.tensor([True,False]*4))
    canonical[1]=True
    assert raw[1].item()==1


def test_direct_bool_spikes_is_opt_in_and_restricted():
    with pytest.raises(TypeError,match="direct_bool_spikes"):
        NativeMetalLearningCircuit(None,direct_bool_spikes=1)
    with pytest.raises(ValueError,match="requires exact unconditional intrinsic dictionary"):
        NativeMetalLearningCircuit(None,direct_bool_spikes=True)


def require_mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")


def test_actual_mps_uchar_writes_direct_bool():
    require_mps()
    source="""#include <metal_stdlib>
using namespace metal;
kernel void write_binary(device uchar* out [[buffer(0)]],uint id [[thread_position_in_grid]]) {
    if(id<64)out[id]=uchar(id%2==0);
}"""
    storage=torch.empty(64,device="mps",dtype=torch.bool)
    alias=storage.view(torch.uint8)
    torch.mps.compile_shader(source).write_binary(alias,threads=[64,1,1],group_size=[64,1,1])
    torch.mps.synchronize()
    expected=(torch.arange(64)%2==0)
    assert torch.equal(storage.cpu(),expected)
    assert torch.equal(alias.cpu(),expected.to(torch.uint8))


def test_actual_mps_direct_bool_spikes_full_learning_and_restore():
    require_mps()
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    common=dict(target_block=True,projection_word=True,edge_group_size=256,compact_neuron_parameters=True,**COMMON)
    old=NativeMetalLearningCircuit(cfg,**common)
    direct=NativeMetalLearningCircuit(cfg,direct_bool_spikes=True,**common)
    ref=prepare_learning_circuit(cfg)
    x,r=make_chunk(base,0,256,dev)
    before=old.simulate(x,modulator=r);after=direct.simulate(x,modulator=r)
    assert before.spikes.dtype==after.spikes.dtype==torch.bool
    assert after.final_state.plasticity.spike_history.dtype==torch.bool
    exact_signed(cfg,before,after)
    assert_exact_sections(cpu_sections(before.final_state.to_sections(cfg)),cpu_sections(after.final_state.to_sections(cfg)))
    _check_prepared(ref.simulate(x,modulator=r),after,cfg)
    start=old.simulate(x[:128],modulator=r[:128])
    sections=start.final_state.to_sections(cfg)
    restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=128)
    a=old.simulate(x[128:],initial_state=restored,modulator=r[128:])
    b=direct.simulate(x[128:],initial_state=restored,modulator=r[128:])
    exact_signed(cfg,a,b)
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    assert direct.last_native_dispatches==old.last_native_dispatches
