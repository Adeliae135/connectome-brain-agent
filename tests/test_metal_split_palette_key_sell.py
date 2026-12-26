"""Exact split palette key source and actual MPS proof."""
from dataclasses import replace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import (
    MetalBlockWeightPaletteDictionarySellCircuit, block_weight_palette_dictionary_shader_source, block_palette_sell_layout,
)
from evaluation.metal_split_palette_key_sell_circuit import (
    MetalSplitPaletteKeySellCircuit, split_palette_key_shader_source,
    split_palette_keys, split_palette_sell_layout, SOURCE_MASK, REPLACEMENTS,
)
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections


def test_split_shader_reversible_only():
    candidate=split_palette_key_shader_source()
    for old,new,count in reversed(REPLACEMENTS):
        assert candidate.count(new)==count
        candidate=candidate.replace(new,old)
    assert candidate==block_weight_palette_dictionary_shader_source()


def test_split_keys_all_bit_boundaries_and_refusal():
    source=torch.tensor([0,1,32767,32768,65535],dtype=torch.int32)
    ids=torch.tensor([0,1,127,128,255],dtype=torch.int32)
    keys=(ids<<20)|source
    packed=split_palette_keys(keys,65536)
    assert packed.dtype==torch.uint8 and packed.numel()==3*keys.numel()
    assert torch.equal(packed[:10].view(torch.int16).int()&65535,source)
    assert torch.equal(packed[10:].int(),ids)
    with pytest.raises(ValueError,match="source or byte ID"):
        split_palette_keys(torch.tensor([65536],dtype=torch.int32),65536)
    with pytest.raises(ValueError,match="source or byte ID"):
        split_palette_keys(torch.tensor([256<<20],dtype=torch.int32),65536)
    with pytest.raises(ValueError,match="<=65536"):
        split_palette_keys(keys,65537)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_exact_flags_sparse_stress_and_carry(mps):
    cfg,drive=workload(65,48,mps)
    weights=torch.tensor([-0.,0.,.125,.25,.375,.5,.625],dtype=torch.float32)[torch.arange(cfg.connectivity.edge_count)%7].to(mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    base=MetalBlockWeightPaletteDictionarySellCircuit(cfg)
    candidate=MetalSplitPaletteKeySellCircuit(cfg)
    assert candidate._incoming[3].numel()<=((65+31)//32)*7
    drive.fill_(50.)
    drive[0,0,7]=100000.
    drive[15,0,15]=100000.
    drive[32:40,0,::3]=100000.
    states=[None,None]
    flag_counts=[]
    for start in range(0,48,16):
        a=base.simulate(drive[start:start+16],initial_state=states[0])
        b=candidate.simulate(drive[start:start+16],initial_state=states[1])
        assert torch.equal(a.spikes,b.spikes)
        flags=candidate.last_activity_flags
        assert flags.shape==(16,) and flags.dtype==torch.int32
        actual=b.spikes.reshape(16,-1).any(dim=1).to(torch.int32)
        assert torch.equal(flags,actual)
        flag_counts.extend(flags.cpu().tolist())
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x,y=getattr(a,field),getattr(b,field)
            assert torch.equal(x,y)
            assert torch.equal(torch.signbit(x),torch.signbit(y))
        sa,sb=a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        states=[HeterogeneousCircuitState.from_sections(x,cfg,expected_logical_step=start+16)
                for x in (sa,sb)]
        assert base.last_native_dispatches==candidate.last_native_dispatches==17
    assert 0 in flag_counts and 1 in flag_counts
    threshold=threshold_check(cfg,candidate,PreparedFixedCircuit(cfg))
    assert threshold["spike_mismatches"]==threshold["outside_voltage_tolerance"]==0


def test_empty_incoming_rows_and_single_delay_rejected(mps):
    cfg,drive=workload(65,16,mps)
    g=cfg.connectivity
    # One real edge of delay four, all other target rows empty.
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:1],post_indices=g.post_indices[:1],
        weights_nS=g.weights_nS[:1],is_inhibitory=g.is_inhibitory[:1]),delay_steps=(4,))
    base=MetalBlockWeightPaletteDictionarySellCircuit(cfg)
    candidate=MetalSplitPaletteKeySellCircuit(cfg)
    a,b=base.simulate(drive),candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    other=replace(cfg,delay_steps=(1,))
    with pytest.raises(ValueError,match="four delay"):
        MetalSplitPaletteKeySellCircuit(other)


def test_logical_key_visits_exact_known_flags():
    from evaluation.metal_split_palette_key_sell_benchmark import (
        group_visit_counts, CHUNK, STEPS, DELAYS,
    )
    count=[0,3,5,7,11]
    assert len(count)==DELAYS+1
    all_zero=[[0]*CHUNK for _ in range(STEPS//CHUNK)]
    result=group_visit_counts(all_zero,count)
    assert result["logical_group_candidate_step_key_visits"]==0
    total=STEPS*sum(count)
    assert result["logical_base_step_key_visits"]==total
    assert result["logical_empty_step_key_visits_avoided"]+result["logical_invalid_step_key_visits_avoided"]==total
    all_one=[[1]*CHUNK for _ in range(STEPS//CHUNK)]
    result=group_visit_counts(all_one,count)
    assert result["logical_empty_step_key_visits_avoided"]==0
    assert result["logical_invalid_step_key_visits_avoided"]==2*sum(i*x for i,x in enumerate(count))
    all_one[0][0]=2
    with pytest.raises(ValueError):
        group_visit_counts(all_one,count)


def test_split_layout_preserves_all_padded_key_bits_and_weights():
    cfg,_=workload(65,16,torch.device("cpu"))
    g=cfg.connectivity
    values=torch.tensor([-0.,0.,.125,.25,.375,.5,.625])
    g=replace(g,weights_nS=values[torch.arange(g.edge_count)%7])
    ptr,ranks,keys,weights=block_palette_sell_layout(g,cfg.delay_steps,cfg.max_delay)
    p,r,k,w=split_palette_sell_layout(g,cfg.delay_steps,cfg.max_delay)
    slots=keys.numel()
    assert torch.equal(p,ptr) and torch.equal(r,ranks)
    assert torch.equal(w.view(torch.int32),weights.view(torch.int32))
    raw=(k[2*slots:].long()<<20)|(k[:2*slots].view(torch.int16).long()&65535)
    assert torch.equal(raw,keys.long()&0xffffffff)
