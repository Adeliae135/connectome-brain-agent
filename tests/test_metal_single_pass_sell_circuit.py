"""Single-pass group accumulation and full trace parity on actual Metal."""
from dataclasses import replace
import pytest,torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.metal_skip_inactive_sell_circuit import MetalSkipInactiveSellCircuit,skip_inactive_shader_source
from evaluation.metal_single_pass_sell_circuit import MetalSinglePassSellCircuit,single_pass_shader_source,ORIGINAL,SINGLE_PASS
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check


def test_only_group_traversal_changes():
    old=skip_inactive_shader_source();new=single_pass_shader_source()
    assert old.count(ORIGINAL)==1 and new.count(SINGLE_PASS)==1
    assert new.replace(SINGLE_PASS,ORIGINAL)==old
    assert SINGLE_PASS.count('key[address]')==1


@pytest.fixture
def mps():
    if not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    return torch.device("mps")


def test_exact_nonuniform_zero_signed_zero_and_small_weights(mps):
    cfg,drive=workload(65,32,mps)
    w=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=mps)
    w[::5]=-0.0;w[1::5]=0.0;w[2::5]=torch.finfo(torch.float32).tiny
    assert bool(torch.signbit(w[::5]).all())
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=w))
    drive.fill_(50.);drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    old=MetalSkipInactiveSellCircuit(cfg);new=MetalSinglePassSellCircuit(cfg);dense=PreparedFixedCircuit(cfg)
    a=old.simulate(drive);b=new.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    r=check_streaming(cfg,dense,new,drive,16,reference_chunk=4)
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"


def test_skip_inactive_threshold(mps):
    cfg,_=workload(64,4,mps)
    r=threshold_check(cfg,MetalSinglePassSellCircuit(cfg),PreparedFixedCircuit(cfg))
    assert r["spike_mismatches"]==0 and r["outside_voltage_tolerance"]==0


def test_empty_incoming_rows(mps):
    cfg,drive=workload(65,32,mps)
    g=cfg.connectivity
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
        post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
        is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    old=MetalSkipInactiveSellCircuit(cfg);new=MetalSinglePassSellCircuit(cfg)
    a=old.simulate(drive);b=new.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
