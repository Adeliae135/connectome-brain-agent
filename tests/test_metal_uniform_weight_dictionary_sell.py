"""Exact uniform synapse weight source and actual MPS proof."""
from dataclasses import replace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_intrinsic_dictionary_sell_circuit import (
    MetalIntrinsicDictionarySellCircuit, intrinsic_dictionary_sell_shader_source,
)
from evaluation.metal_uniform_weight_dictionary_sell_circuit import (
    MetalUniformWeightDictionarySellCircuit, uniform_weight_dictionary_shader_source,
    exact_uniform_weight, uniform_weight_sell_layout, REPLACEMENTS,
)
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections


def test_uniform_shader_reversible_only():
    candidate=uniform_weight_dictionary_shader_source()
    for old,new in reversed(REPLACEMENTS):
        assert candidate.count(new)==1
        candidate=candidate.replace(new,old)
    assert candidate==intrinsic_dictionary_sell_shader_source()


def test_uniform_bits_and_refuse_mixed_or_nonfinite():
    for value in (.25,0.,-0.):
        x=torch.full((65,),value,dtype=torch.float32)
        one=exact_uniform_weight(x)
        assert one.shape==(1,) and torch.equal(one.view(torch.int32),x[:1].view(torch.int32))
    for x in (torch.tensor([0.,-0.]),torch.tensor([.25,.5]),torch.tensor([float("nan")]),
              torch.tensor([-.1]),torch.empty(0)):
        with pytest.raises(ValueError):
            exact_uniform_weight(x)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


@pytest.mark.parametrize("value",[.25,-0.0])
def test_exact_flags_sparse_stress_and_carry(mps,value):
    cfg,drive=workload(65,48,mps)
    weights=torch.full((cfg.connectivity.edge_count,),value,device=mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    base=MetalIntrinsicDictionarySellCircuit(cfg)
    candidate=MetalUniformWeightDictionarySellCircuit(cfg)
    assert candidate._incoming[3].numel()==1
    assert torch.equal(candidate._incoming[3].cpu().view(torch.int32),weights[:1].cpu().view(torch.int32))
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
    base=MetalIntrinsicDictionarySellCircuit(cfg)
    candidate=MetalUniformWeightDictionarySellCircuit(cfg)
    a,b=base.simulate(drive),candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    other=replace(cfg,delay_steps=(1,))
    with pytest.raises(ValueError,match="four delay"):
        MetalUniformWeightDictionarySellCircuit(other)


def test_logical_key_visits_exact_known_flags():
    from evaluation.metal_uniform_weight_dictionary_sell_benchmark import (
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


def test_uniform_layout_real_slots_and_padded_rows():
    from evaluation.metal_packed_group_end_flag_sell_circuit import (
        packed_group_end_sell_layout, unpack_group_end_ranks,
    )
    cfg,_=workload(65,16,torch.device("cpu"))
    g=cfg.connectivity
    ptr,ranks,keys,weights=packed_group_end_sell_layout(g,cfg.delay_steps,cfg.max_delay)
    p,r,k,w=uniform_weight_sell_layout(g,cfg.delay_steps,cfg.max_delay)
    assert torch.equal(p,ptr) and torch.equal(r,ranks) and torch.equal(k,keys)
    degrees=unpack_group_end_ranks(ranks.reshape(g.n_post,2))[:,-1]
    addresses=[]
    for i,degree in enumerate(degrees.tolist()):
        addresses.extend(int(ptr[i//32])+32*j+i%32 for j in range(degree))
    assert len(addresses)==g.edge_count and len(set(addresses))==g.edge_count
    assert torch.equal(weights[addresses].view(torch.int32),w.expand(len(addresses)).contiguous().view(torch.int32))
    mixed=g.weights_nS.clone()
    mixed[0]=.5
    with pytest.raises(ValueError,match="nonuniform"):
        uniform_weight_sell_layout(replace(g,weights_nS=mixed),cfg.delay_steps,cfg.max_delay)
