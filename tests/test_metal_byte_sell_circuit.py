"""Exact byte spike storage and longer native chunk boundary behavior."""
from dataclasses import replace
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.metal_sell_circuit import MetalSellFixedCircuit
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit,byte_shader_source
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check


def test_only_spike_type_changes():
    from evaluation.metal_sell_circuit import sell_shader_source
    old=sell_shader_source();new=byte_shader_source()
    restored=new.replace("device uchar* spikes","device int* spikes").replace(
        "spikes[offset]=uchar(emitted);","spikes[offset]=int(emitted);")
    assert restored==old


@pytest.fixture
def mps():
    if not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    return torch.device("mps")


def test_byte_history_actual_restore(mps):
    cfg,drive=workload(65,32,mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,
        weights_nS=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=mps)))
    drive.fill_(50.)
    drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    reference=PreparedFixedCircuit(cfg)
    old=MetalSellFixedCircuit(cfg)
    byte=MetalByteSellFixedCircuit(cfg)
    a=old.simulate(drive);b=byte.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    assert old.last_spike_history_bytes==4*65*32
    assert byte.last_spike_history_bytes==65*32
    check=check_streaming(cfg,reference,byte,drive,chunk=16,reference_chunk=4)
    assert check["spike_mismatches"]==0 and check["restored_continuation"]=="passed"


def test_byte_near_threshold(mps):
    cfg,_=workload(64,4,mps)
    r=threshold_check(cfg,MetalByteSellFixedCircuit(cfg),PreparedFixedCircuit(cfg))
    assert r["spike_mismatches"]==0 and r["outside_voltage_tolerance"]==0
