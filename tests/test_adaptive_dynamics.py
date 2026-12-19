import pytest
import torch

from core.adaptive_dynamics import (
    AdExNeuron,
    AdExParameters,
    ConductanceSynapseParameters,
    ConductanceSynapses,
)


def test_adex_neuron_stays_near_rest_without_input():
    neuron = AdExNeuron()
    trace = neuron.simulate(torch.zeros(100), dt_ms=0.1)
    assert trace.voltage_mV.shape == (100,)
    assert torch.isfinite(trace.voltage_mV).all()
    assert trace.voltage_mV[-1].item() == pytest.approx(-65.0, abs=0.1)
    assert not trace.spikes.any()


def test_adex_emits_spike_resets_and_increments_adaptation():
    params = AdExParameters(
        capacitance_pF=100.0,
        leak_conductance_nS=10.0,
        slope_factor_mV=2.0,
        exponential_threshold_mV=-50.0,
        spike_cutoff_mV=-40.0,
        reset_potential_mV=-65.0,
        adaptation_coupling_nS=0.0,
        spike_adaptation_pA=15.0,
    )
    neuron = AdExNeuron(params)
    state = neuron.initial_state(1)
    next_state, spikes = neuron.step(
        torch.tensor([3000.0]), state, dt_ms=1.0, substeps=10
    )
    assert spikes.item()
    assert next_state.voltage_mV.item() == -65.0
    # The spike increment is followed by the remaining substeps, during
    # which adaptation decays at the reset potential.
    assert next_state.adaptation_pA.item() == pytest.approx(14.985, abs=0.01)


def test_adex_batch_independence_and_synaptic_current_input():
    neuron = AdExNeuron()
    current = torch.zeros((20, 2))
    synaptic = torch.zeros_like(current)
    synaptic[:, 1] = 100.0
    trace = neuron.simulate(
        current, dt_ms=0.1, synaptic_current_pA=synaptic, substeps=4
    )
    assert trace.voltage_mV.shape == (20, 2)
    assert torch.isfinite(trace.voltage_mV).all()
    assert trace.voltage_mV[-1, 1] > trace.voltage_mV[-1, 0]


@pytest.mark.parametrize("dt,substeps", [(0.0, 1), (0.1, 0)])
def test_adex_rejects_invalid_step_configuration(dt, substeps):
    neuron = AdExNeuron()
    state = neuron.initial_state(1)
    with pytest.raises(ValueError):
        neuron.step(torch.zeros(1), state, dt_ms=dt, substeps=substeps)


def test_adex_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="slope_factor"):
        AdExParameters(slope_factor_mV=0)
    with pytest.raises(ValueError, match="spike_cutoff"):
        AdExParameters(spike_cutoff_mV=-70.0)


def test_conductance_synapses_decay_and_compute_reversal_currents():
    synapses = ConductanceSynapses(ConductanceSynapseParameters(
        excitatory_reversal_mV=0.0,
        inhibitory_reversal_mV=-80.0,
        excitatory_decay_ms=5.0,
        inhibitory_decay_ms=10.0,
    ))
    state = synapses.initial_state(1)
    first = synapses.step(
        torch.tensor([-60.0]),
        state,
        dt_ms=1.0,
        excitatory_events_nS=torch.tensor([2.0]),
        inhibitory_events_nS=torch.tensor([1.0]),
    )
    assert first.excitatory_pA.item() > 0
    assert first.inhibitory_pA.item() < 0
    second = synapses.step(torch.tensor([-60.0]), first.state, dt_ms=1.0)
    assert second.state.excitatory_nS.item() < first.state.excitatory_nS.item()
    assert second.state.inhibitory_nS.item() < first.state.inhibitory_nS.item()


def test_conductance_synapses_batch_and_event_validation():
    synapses = ConductanceSynapses()
    state = synapses.initial_state(2)
    with pytest.raises(ValueError, match="non-negative"):
        synapses.step(
            torch.tensor([-60.0, -60.0]),
            state,
            dt_ms=1.0,
            excitatory_events_nS=torch.tensor([1.0, -1.0]),
        )
    with pytest.raises(ValueError, match="dt_ms"):
        synapses.step(torch.tensor([-60.0, -60.0]), state, dt_ms=0.0)


def test_conductance_state_is_explicit_and_independent():
    synapses = ConductanceSynapses()
    first = synapses.initial_state(1)
    second = synapses.initial_state(1)
    updated = synapses.step(
        torch.tensor([-65.0]),
        first,
        dt_ms=1.0,
        excitatory_events_nS=torch.tensor([3.0]),
    )
    assert first.excitatory_nS.item() == 0.0
    assert second.excitatory_nS.item() == 0.0
    assert updated.state.excitatory_nS.item() > 0.0
