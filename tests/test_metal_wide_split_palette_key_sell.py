"""Exact source-ID partition boundaries and certified padded layout."""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import MetalBlockWeightPaletteDictionarySellCircuit
from evaluation.metal_split_palette_key_sell_circuit import split_palette_key_shader_source
from evaluation.metal_wide_split_palette_key_sell_circuit import (
    MetalWideSplitPaletteKeySellCircuit, wide_split_palette_key_shader_source,
    source_high_bits, wide_split_palette_keys, planned_sell_slots, REPLACEMENTS,
)
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections


def test_shader_reversible():
    source=wide_split_palette_key_shader_source()
    for old,new,count in reversed(REPLACEMENTS):
        assert source.count(new)==count
        source=source.replace(new,old)
    assert source==split_palette_key_shader_source()


@pytest.mark.parametrize("n,high",[(65536,0),(65537,1),(131072,1),(131073,2),(262144,2),(524288,3),(1048576,4)])
def test_partition_exact_and_refusal(n,high):
    assert source_high_bits(n)==high
    max_id=(1<<(8-high))-1
    source=torch.tensor([0,1,32767,32768,65535,n-1],dtype=torch.int32)
    ids=torch.tensor([0,max_id,1,max_id,0,max_id],dtype=torch.int32)
    keys=(ids<<20)|source
    data=wide_split_palette_keys(keys,n)
    count=keys.numel()
    assert data.dtype==torch.uint8 and data.numel()==3*count
    upper=data[2*count:].long()
    low=data[:2*count].view(torch.int16).long()&65535
    assert torch.equal(low|((upper&((1<<high)-1))<<16),source.long())
    assert torch.equal(upper>>high,ids.long())
    with pytest.raises(ValueError,match="source or local ID"):
        wide_split_palette_keys(torch.tensor([(max_id+1)<<20],dtype=torch.int32),n)
    if n<1048576:
        with pytest.raises(ValueError,match="source or local ID"):
            wide_split_palette_keys(torch.tensor([n],dtype=torch.int32),n)


def test_exact_planned_slots_and_reject_rank_overflow():
    g=SimpleNamespace(n_pre=65,n_post=65,edge_count=7,post_indices=torch.tensor([0,0,31,32,33,64,64]))
    assert planned_sell_slots(g)==32*(2+1+2)
    g.edge_count=256;g.post_indices=torch.zeros(256,dtype=torch.long)
    with pytest.raises(ValueError,match="rank exceeds"):
        planned_sell_slots(g)
    with pytest.raises(ValueError):
        source_high_bits(1048577)
    with pytest.raises(ValueError):
        source_high_bits(True)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("actual Metal required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_real_source_high_bit_and_cross_chunk(mps):
    # Sparse controlled graph with one source above the old 65535 bound.
    cfg,drive=workload(65537,16,mps,edges_per_neuron=1)
    g=cfg.connectivity
    pre=g.pre_indices.clone();post=g.post_indices.clone();inh=g.is_inhibitory.clone()
    pre[0]=65536;post[0]=0;inh[0]=False
    cfg=replace(cfg,connectivity=replace(g,pre_indices=pre,post_indices=post,is_inhibitory=inh))
    base=MetalBlockWeightPaletteDictionarySellCircuit(cfg)
    candidate=MetalWideSplitPaletteKeySellCircuit(cfg)
    assert base._incoming[2].numel()==planned_sell_slots(cfg.connectivity)
    assert candidate._incoming[2].numel()==3*base._incoming[2].numel()
    drive.fill_(50.)
    drive[0,0,65536]=100000.
    drive[7,0,65536]=100000.
    drive[9,0,::511]=100000.
    states=[None,None]
    for start in (0,8):
        a=base.simulate(drive[start:start+8],initial_state=states[0])
        b=candidate.simulate(drive[start:start+8],initial_state=states[1])
        assert torch.equal(a.spikes,b.spikes)
        if start==0:
            assert bool(a.spikes[0,0,65536])
            assert float(a.excitatory_current_pA[1,0,0])>0.
        assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(8,-1).any(1).int())
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x,y=getattr(a,field),getattr(b,field)
            assert torch.equal(x,y)
            assert torch.equal(torch.signbit(x),torch.signbit(y))
        sa,sb=a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        states=[HeterogeneousCircuitState.from_sections(x,cfg,expected_logical_step=start+8) for x in (sa,sb)]
    assert states[0].neuron.logical_step==states[1].neuron.logical_step==16
