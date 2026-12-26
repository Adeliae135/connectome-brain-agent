"""Target presence flags must exactly match original emitted edges."""
from dataclasses import replace
from types import SimpleNamespace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.metal_split_palette_key_sell_circuit import MetalSplitPaletteKeySellCircuit, split_palette_key_shader_source
from evaluation.metal_target_activity_sell_circuit import (
    MetalTargetActivitySellCircuit, target_activity_shader_source,
    outgoing_target_groups, reference_target_activity, REPLACEMENTS,
)
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections


def test_shader_exact_reversible():
    candidate=target_activity_shader_source()
    for old,new,count in reversed(REPLACEMENTS):
        assert candidate.count(new)==count
        candidate=candidate.replace(new,old)
    assert candidate==split_palette_key_shader_source()


def test_group_words_duplicate_unsigned_bit31_padding_and_pending():
    device=torch.device("cpu")
    g=SimpleNamespace(n_pre=5,n_post=5,edge_count=5,device=device,
        pre_indices=torch.tensor([0,0,1,2,4]),post_indices=torch.tensor([3,3,3,4,0]),
        is_inhibitory=torch.tensor([True,True,True,False,False]))
    delays=(1,1,1,4,2)
    ptr,key=outgoing_target_groups(g,delays,4)
    assert ptr.tolist()==[0,2,3,4,4,5]
    assert key.tolist()==[31,31,31,32,4]
    spikes=torch.zeros((5,1,5),dtype=torch.bool)
    spikes[0,0,:3]=True
    spikes[1,0,4]=True
    spikes[4,0,0]=True
    words=torch.zeros((5,2),dtype=torch.int32)
    words[0,0]=-(1<<31)
    words[0,1]=1
    words[1,0]=16
    words[4,0]=-(1<<31)
    assert reference_target_activity(g,delays,spikes,words)=={
        "words_checked":10,"active_target_group_steps":3,"examined_edges":5,"arriving_active_edges":5}
    words[2,1]=1<<8 # false positive in padded target, must also reject
    with pytest.raises(AssertionError,match="word mismatch"):
        reference_target_activity(g,delays,spikes,words)
    with pytest.raises(ValueError):
        outgoing_target_groups(g,(0,1,1,4,2),4)
    with pytest.raises(ValueError):
        outgoing_target_groups(g,delays,3)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("actual Metal required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_actual_flags_and_full_checkpoint(mps):
    cfg,drive=workload(65,48,mps)
    g=cfg.connectivity
    weights=torch.tensor([-0.,0.,.125,.25,.375,.5,.625],dtype=torch.float32)[torch.arange(g.edge_count)%7].to(mps)
    cfg=replace(cfg,connectivity=replace(g,weights_nS=weights))
    base=MetalSplitPaletteKeySellCircuit(cfg)
    candidate=MetalTargetActivitySellCircuit(cfg)
    drive.fill_(50.)
    drive[0,0,7]=100000.
    drive[15,0,15]=100000.
    drive[32:40,0,::3]=100000.
    states=[None,None]
    edges=0
    for start in range(0,48,16):
        a=base.simulate(drive[start:start+16],initial_state=states[0])
        b=candidate.simulate(drive[start:start+16],initial_state=states[1])
        assert torch.equal(a.spikes,b.spikes)
        flags=candidate.last_activity_flags
        assert torch.equal(flags,b.spikes.reshape(16,-1).any(1).int())
        m=reference_target_activity(cfg.connectivity,cfg.delay_steps,b.spikes,candidate.last_target_groups)
        assert m["words_checked"]==16*17
        edges+=m["arriving_active_edges"]
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x,y=getattr(a,field),getattr(b,field)
            assert torch.equal(x,y)
            assert torch.equal(torch.signbit(x),torch.signbit(y))
        sa,sb=a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        states=[HeterogeneousCircuitState.from_sections(x,cfg,expected_logical_step=start+16) for x in (sa,sb)]
        assert base.last_native_dispatches==candidate.last_native_dispatches==17
    assert edges>0
    threshold=threshold_check(cfg,candidate,PreparedFixedCircuit(cfg))
    assert threshold["spike_mismatches"]==threshold["outside_voltage_tolerance"]==0
