"""Spike-only contract, native shader invariants and exact boundary state."""
from dataclasses import replace
import pytest,torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedSpikeTrace
from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit,byte_shader_source
from evaluation.metal_spike_only_circuit import MetalSpikeOnlyCircuit,spike_only_shader_source,TRACE_WRITES
from evaluation.metal_spike_only_benchmark import check_streaming,threshold_check


def test_shader_omits_only_four_analog_trace_stores():
    source=byte_shader_source()
    assert source.count(TRACE_WRITES)==1
    assert spike_only_shader_source()==source.replace(TRACE_WRITES,"")
    assert "isfinite(ec) && isfinite(ic) && isfinite(total)" in spike_only_shader_source()
    assert "valid[i]=" in spike_only_shader_source()
    assert "spikes[offset]=uchar(emitted);" in spike_only_shader_source()


@pytest.fixture
def mps():
    if not torch.backends.mps.is_available():
        pytest.skip("actual Metal required")
    return torch.device("mps")


def test_actual_spikes_and_checkpoint(mps):
    cfg,drive=workload(65,32,mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,
        weights_nS=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=mps)))
    drive.fill_(50.);drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    full=MetalByteSellFixedCircuit(cfg);spike=MetalSpikeOnlyCircuit(cfg);dense=PreparedFixedCircuit(cfg)
    r=check_streaming(cfg,dense,full,spike,drive,16,reference_chunk=4)
    assert r["exact_native_checkpoint"] and r["restored_continuation"]=="passed"
    assert full.last_analog_trace_bytes==16*65*16 and spike.last_analog_trace_bytes==4
    out=spike.simulate_spikes(drive)
    assert isinstance(out,PreparedSpikeTrace) and out.spikes.dtype==torch.bool
    assert not hasattr(out,"voltage_mV")
    assert threshold_check(cfg,full,spike,dense)["spike_mismatches"]==0
    with pytest.raises(ValueError,match="explicit simulate_spikes"):
        spike.simulate(drive)
    # Verify invalid input cannot publish a new result or mutate old checkpoint.
    state=out.final_state
    before=state.to_sections(cfg)
    invalid=drive.clone();invalid[0,0,0]=float("nan")
    with pytest.raises(ValueError,match="current must be finite"):
        spike.simulate_spikes(invalid,initial_state=state)
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
