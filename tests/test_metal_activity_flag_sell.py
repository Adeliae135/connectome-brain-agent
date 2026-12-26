"""Exact optional native activity flag on actual MPS."""
from dataclasses import replace
import os

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_activity_flag_sell_circuit import (
    MetalActivityFlagSellCircuit, activity_flag_shader_source, REPLACEMENTS,
)
from evaluation.metal_single_pass_sell_circuit import (
    MetalSinglePassSellCircuit, single_pass_shader_source,
)
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections


def test_flag_shader_reversible_only():
    candidate=activity_flag_shader_source()
    for old,new,count in reversed(REPLACEMENTS):
        assert candidate.count(new)==count
        candidate=candidate.replace(new,old)
    assert candidate==single_pass_shader_source()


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
    candidate=MetalActivityFlagSellCircuit(cfg)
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
    candidate=MetalActivityFlagSellCircuit(cfg)
    a,b=base.simulate(drive),candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    assert torch.equal(candidate.last_activity_flags,b.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
