"""Bit-packed emission flag source proof and actual exact MPS comparison."""
from dataclasses import replace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_packed_group_end_flag_sell_circuit import (
    MetalPackedGroupEndFlagSellCircuit, packed_group_end_flag_shader_source,
)
from evaluation.metal_bitset_delay_flag_sell_circuit import (
    MetalBitsetDelayFlagSellCircuit, bitset_delay_flag_shader_source, unpack_emission_words, REPLACEMENTS,
)
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections


def test_bitset_shader_reversible_only():
    candidate=bitset_delay_flag_shader_source()
    for old,new,count in reversed(REPLACEMENTS):
        assert candidate.count(new)==count
        candidate=candidate.replace(new,old)
    assert candidate==packed_group_end_flag_shader_source()


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_exact_flags_sparse_stress_and_carry(mps):
    cfg,drive=workload(65,96,mps)
    weights=torch.linspace(0.125,0.625,cfg.connectivity.edge_count,device=mps)
    weights[::5]=-0.0
    weights[1::5]=0.0
    weights[2::5]=torch.finfo(torch.float32).tiny
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    base=MetalPackedGroupEndFlagSellCircuit(cfg)
    candidate=MetalBitsetDelayFlagSellCircuit(cfg)
    drive.fill_(50.)
    drive[0,0,7]=100000.
    drive[15,0,15]=100000.
    drive[15,0,64]=100000.
    drive[31:34,0,::3]=100000.
    drive[79:82,0,::3]=100000.
    states=[None,None]
    flag_counts=[]
    for start in range(0,96,48):
        a=base.simulate(drive[start:start+48],initial_state=states[0])
        b=candidate.simulate(drive[start:start+48],initial_state=states[1])
        assert torch.equal(a.spikes,b.spikes)
        flags=candidate.last_activity_flags
        assert flags.shape==(48,) and flags.dtype==torch.int32
        actual=b.spikes.reshape(48,-1).any(dim=1).to(torch.int32)
        assert torch.equal(flags,actual)
        flag_counts.extend(flags.cpu().tolist())
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x,y=getattr(a,field),getattr(b,field)
            assert torch.equal(x,y)
            assert torch.equal(torch.signbit(x),torch.signbit(y))
        sa,sb=a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        states=[HeterogeneousCircuitState.from_sections(x,cfg,expected_logical_step=start+48)
                for x in (sa,sb)]
        assert base.last_native_dispatches==candidate.last_native_dispatches==49
    assert 0 in flag_counts and 1 in flag_counts
    threshold=threshold_check(cfg,candidate,PreparedFixedCircuit(cfg))
    assert threshold["spike_mismatches"]==threshold["outside_voltage_tolerance"]==0


def test_empty_incoming_rows_and_single_delay_rejected(mps):
    cfg,drive=workload(65,16,mps)
    g=cfg.connectivity
    # One real edge of delay four, all other target rows empty.
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:1],post_indices=g.post_indices[:1],
        weights_nS=g.weights_nS[:1],is_inhibitory=g.is_inhibitory[:1]),delay_steps=(4,))
    base=MetalPackedGroupEndFlagSellCircuit(cfg)
    candidate=MetalBitsetDelayFlagSellCircuit(cfg)
    a,b=base.simulate(drive),candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    other=replace(cfg,delay_steps=(1,))
    with pytest.raises(ValueError,match="four delay"):
        MetalBitsetDelayFlagSellCircuit(other)


def test_logical_key_visits_exact_known_flags():
    from evaluation.metal_bitset_delay_flag_sell_benchmark import (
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


def test_unpack_signed_words_and_partial_tail():
    words=torch.tensor([-2147483647,5],dtype=torch.int32)
    expected=torch.zeros(35,dtype=torch.int32)
    expected[[0,31,32,34]]=1
    assert torch.equal(unpack_emission_words(words,35),expected)
    with pytest.raises(ValueError):
        unpack_emission_words(words,32)


def test_window_word_selection_all_boundaries():
    for steps in (1,16,31,32,33,48,64,65,256):
        flags=[int(i%7 in (0,3) or i%32==31) for i in range(steps)]
        words=[sum(flags[j+k]<<k for k in range(min(32,steps-j)))
               for j in range(0,steps,32)]
        for t in range(steps+4):
            low,high=t-4,t-1
            w0=low//32 if low>=0 else -1
            w1=high//32 if high>=0 else -1
            f0=words[w0] if 0<=w0<len(words) else 0
            f1=f0 if w1==w0 else words[w1] if 0<=w1<len(words) else 0
            for delay in range(1,5):
                emitted=t-delay
                if 0<=emitted<steps:
                    f=f0 if emitted//32==w0 else f1
                    assert (f>>(emitted&31))&1==flags[emitted]
