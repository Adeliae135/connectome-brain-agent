import pytest
import torch

from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState


def test_passive_membrane_relaxes_toward_rest():
    neuron = LIFNeuron(LIFParameters(
        capacitance_pF=100.0,
        leak_conductance_nS=10.0,
        resting_potential_mV=-65.0,
        reset_potential_mV=-65.0,
        threshold_potential_mV=-40.0,
    ))
    state = neuron.initial_state(1, initial_voltage_mV=-45.0)
    state, spikes = neuron.step(torch.zeros(1), state, dt_ms=1.0)
    assert not spikes.item()
    assert -65.0 < state.voltage_mV.item() < -45.0


def test_constant_current_uses_exact_passive_update():
    neuron = LIFNeuron(LIFParameters(
        capacitance_pF=100.0,
        leak_conductance_nS=10.0,
        resting_potential_mV=-65.0,
        reset_potential_mV=-65.0,
        threshold_potential_mV=100.0,
    ))
    state = neuron.initial_state(1)
    state, _ = neuron.step(torch.tensor([10.0]), state, dt_ms=1.0)
    tau = 10.0
    expected = -64.0 + (-65.0 + 64.0) * torch.exp(torch.tensor(-0.1)).item()
    assert state.voltage_mV.item() == pytest.approx(expected, abs=1e-5)
    assert tau > 0


def test_spike_reset_and_refractory_period():
    neuron = LIFNeuron(LIFParameters(
        capacitance_pF=10.0,
        leak_conductance_nS=10.0,
        resting_potential_mV=-65.0,
        reset_potential_mV=-65.0,
        threshold_potential_mV=-50.0,
        refractory_period_ms=2.0,
    ))
    state = neuron.initial_state(1)
    state, spike = neuron.step(torch.tensor([500.0]), state, dt_ms=1.0)
    assert spike.item()
    assert state.voltage_mV.item() == -65.0
    assert state.refractory_remaining_ms.item() == 2.0

    state, spike = neuron.step(torch.tensor([500.0]), state, dt_ms=1.0)
    assert not spike.item()
    assert state.voltage_mV.item() == -65.0
    assert state.refractory_remaining_ms.item() == 1.0

    state, spike = neuron.step(torch.tensor([500.0]), state, dt_ms=1.0)
    assert not spike.item()
    assert state.refractory_remaining_ms.item() == 0.0

    state, spike = neuron.step(torch.tensor([500.0]), state, dt_ms=1.0)
    assert spike.item()


def test_batched_simulation_keeps_independent_neurons():
    neuron = LIFNeuron()
    currents = torch.tensor([[0.0, 5000.0], [0.0, 5000.0], [0.0, 0.0]])
    trace = neuron.simulate(currents, dt_ms=1.0)
    assert trace.voltage_mV.shape == (3, 2)
    assert trace.spikes.shape == (3, 2)
    assert not trace.spikes[:, 0].any()
    assert trace.spikes[:, 1].any()


def test_one_dimensional_input_returns_one_dimensional_trace():
    trace = LIFNeuron().simulate(torch.zeros(5), dt_ms=0.1)
    assert trace.voltage_mV.shape == (5,)
    assert trace.spikes.shape == (5,)


@pytest.mark.parametrize("dt", [0.0, -0.1])
def test_nonpositive_timestep_rejected(dt):
    neuron = LIFNeuron()
    state = neuron.initial_state(1)
    with pytest.raises(ValueError, match="dt_ms"):
        neuron.step(torch.zeros(1), state, dt_ms=dt)


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError, match="capacitance"):
        LIFParameters(capacitance_pF=0)
    with pytest.raises(ValueError, match="threshold"):
        LIFParameters(threshold_potential_mV=-70.0)


def test_lif_module_does_not_shadow_torch_parameter_api():
    neuron = LIFNeuron()
    assert list(neuron.parameters()) == []


def test_refractory_expiry_inside_step_integrates_remaining_fraction():
    neuron = LIFNeuron(LIFParameters(
        capacitance_pF=10.0,
        leak_conductance_nS=10.0,
        resting_potential_mV=-65.0,
        reset_potential_mV=-65.0,
        threshold_potential_mV=-50.0,
        refractory_period_ms=0.5,
    ))
    state = LIFState(
        voltage_mV=torch.tensor([-65.0]),
        refractory_remaining_ms=torch.tensor([0.5]),
    )
    next_state, spike = neuron.step(torch.tensor([500.0]), state, dt_ms=1.0)
    assert spike.item()
    assert next_state.voltage_mV.item() == -65.0
