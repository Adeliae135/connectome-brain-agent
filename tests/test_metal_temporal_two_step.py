"""Independent actual Metal parity at both specialized and generic substeps."""
from dataclasses import replace
import os
import pytest
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import (
    MetalBlockWeightPaletteDictionarySellCircuit,block_weight_palette_dictionary_shader_source,
)
from evaluation.metal_temporal_two_step_sell_circuit import (
    LOOP,TWO,MetalTemporalTwoStepSellCircuit,temporal_two_step_shader_source,
)
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections

def test_source_reversible():
    a=temporal_two_step_shader_source()
    assert a.count(TWO)==1
    assert a.replace(TWO,LOOP)==block_weight_palette_dictionary_shader_source()

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")

@pytest.mark.parametrize("substeps",[1,2,3,8])
def test_temporal_state_exact(mps,substeps):
    cfg,drive=workload(65,48,mps)
    cfg=replace(cfg,substeps=substeps)
    drive.fill_(50.)
    drive[0,0,7]=100000.
    drive[15,0,15]=100000.
    drive[32:40,0,::3]=100000.
    a=MetalBlockWeightPaletteDictionarySellCircuit(cfg)
    b=MetalTemporalTwoStepSellCircuit(cfg)
    states=[None,None]
    for t in range(0,48,16):
        x,y=a.simulate(drive[t:t+16],initial_state=states[0]),b.simulate(drive[t:t+16],initial_state=states[1])
        assert torch.equal(x.spikes,y.spikes)
        assert torch.equal(a.last_activity_flags,b.last_activity_flags)
        assert torch.equal(b.last_activity_flags,y.spikes.reshape(16,-1).any(dim=1).to(torch.int32))
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            u,v=getattr(x,field),getattr(y,field)
            assert torch.equal(u,v)
            assert torch.equal(torch.signbit(u),torch.signbit(v))
        sections=[x.final_state.to_sections(cfg),y.final_state.to_sections(cfg)]
        assert_exact_sections(*map(cpu_sections,sections))
        states=[HeterogeneousCircuitState.from_sections(s,cfg,expected_logical_step=t+16) for s in sections]
    th=threshold_check(cfg,b,PreparedFixedCircuit(cfg))
    assert th["spike_mismatches"]==th["outside_voltage_tolerance"]==0
