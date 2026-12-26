"""Exact group-end native SELL layout and actual MPS proof."""
from dataclasses import replace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_activity_flag_sell_circuit import activity_flag_shader_source
from evaluation.metal_group_end_flag_sell_circuit import (
    MetalGroupEndFlagSellCircuit, group_end_flag_shader_source,
    FLAG_BODY, GROUP_END_BODY, group_end_ranks, group_end_sell_layout,
)
from evaluation.metal_single_pass_sell_circuit import MetalSinglePassSellCircuit
from evaluation.metal_sell_circuit import sell_layout
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections


def test_group_end_shader_reversible_only():
    candidate=group_end_flag_shader_source()
    assert candidate.count(GROUP_END_BODY)==1
    assert candidate.replace(GROUP_END_BODY,FLAG_BODY)==activity_flag_shader_source()


def test_group_end_ranks_cover_every_stable_packed_group():
    cfg,_=workload(65,16,torch.device("cpu"))
    g=cfg.connectivity;groups=2*cfg.max_delay
    ptr,degree,key,weights=sell_layout(g,cfg.delay_steps,cfg.max_delay)
    a,b,c,d=group_end_sell_layout(g,cfg.delay_steps,cfg.max_delay)
    assert torch.equal(a,ptr) and torch.equal(c,key) and torch.equal(d,weights)
    ends=b.reshape(g.n_post,groups)
    assert torch.equal(ends,group_end_ranks(g,cfg.delay_steps,cfg.max_delay))
    assert torch.equal(ends[:,-1],degree)
    for target in range(g.n_post):
        start=0;offset=int(ptr[target//32])+target%32
        for group in range(groups):
            end=int(ends[target,group])
            assert start<=end
            for rank in range(start,end):
                assert int(key[offset+rank*32])>>20==group
            start=end
    with pytest.raises(ValueError):
        group_end_ranks(g,cfg.delay_steps,9)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


def test_exact_flags_sparse_stress_and_carry(mps):
    cfg,drive=workload(65,48,mps)
    weights=torch.linspace(0.125,0.625,cfg.connectivity.edge_count,device=mps)
    weights[::5]=-0.0
    weights[1::5]=0.0
    weights[2::5]=torch.finfo(torch.float32).tiny
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    base=MetalSinglePassSellCircuit(cfg)
    candidate=MetalGroupEndFlagSellCircuit(cfg)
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


def test_empty_incoming_rows(mps):
    cfg,drive=workload(65,16,mps)
    g=cfg.connectivity
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
        weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    base=MetalSinglePassSellCircuit(cfg)
    candidate=MetalGroupEndFlagSellCircuit(cfg)
    a,b=base.simulate(drive),candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))


def test_logical_key_visits_exact_known_flags():
    from evaluation.metal_group_end_flag_sell_benchmark import (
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
