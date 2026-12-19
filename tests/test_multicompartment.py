import pytest
import torch

from core.adaptive_dynamics import AdExParameters
from core.multicompartment import (
    MorphologyCompartment, MorphologyConnection, MorphologyError,
    MultiCompartmentDendriticNeuron, NeuronMorphology,
)


def morphology():
    return NeuronMorphology(
        "synthetic-two-compartment",
        (
            MorphologyCompartment("soma", 200.0, 10.0, -65.0, True),
            MorphologyCompartment("basal", 100.0, 2.0, -65.0),
            MorphologyCompartment("distal", 80.0, 1.5, -65.0),
        ),
        (
            MorphologyConnection("soma", "basal", 5.0),
            MorphologyConnection("basal", "distal", 2.0),
        ),
    )


def test_morphology_requires_one_soma_and_connected_acyclic_tree():
    with pytest.raises(MorphologyError, match="exactly one soma"):
        NeuronMorphology(
            "no-soma",
            (MorphologyCompartment("a", 1, 1),),
            (),
        )
    with pytest.raises(MorphologyError, match="acyclic"):
        NeuronMorphology(
            "cycle",
            (
                MorphologyCompartment("s", 200, 10, is_soma=True),
                MorphologyCompartment("a", 100, 2),
                MorphologyCompartment("b", 100, 2),
            ),
            (
                MorphologyConnection("s", "a", 1),
                MorphologyConnection("a", "b", 1),
                MorphologyConnection("b", "s", 1),
            ),
        )


def test_dendritic_current_propagates_to_soma_on_following_explicit_step():
    neuron = MultiCompartmentDendriticNeuron(morphology())
    state = neuron.initial_state(1)
    current = torch.tensor([[0.0, 100.0, 0.0]])

    after_input, spikes = neuron.step(current, state, dt_ms=0.1)
    assert not spikes.any()
    assert after_input.voltage_mV[0, 1] > state.voltage_mV[0, 1]
    # Axial currents use the previous voltage state, so the soma receives
    # the dendritic voltage change on the next explicit integration step.
    assert after_input.voltage_mV[0, 0] == state.voltage_mV[0, 0]

    after_propagation, spikes = neuron.step(
        torch.zeros_like(current), after_input, dt_ms=0.1
    )
    assert not spikes.any()
    assert after_propagation.voltage_mV[0, 0] > after_input.voltage_mV[0, 0]


def test_simulation_returns_time_batch_compartment_traces():
    neuron = MultiCompartmentDendriticNeuron(morphology())
    current = torch.zeros((5, 2, 3))
    current[:, :, 2] = 20.0
    trace = neuron.simulate(current, dt_ms=0.1)
    assert trace.voltage_mV.shape == (5, 2, 3)
    assert trace.spikes.shape == (5, 2)
    assert trace.adaptation_pA.shape == (5, 2)
    assert trace.final_state.voltage_mV.shape == (2, 3)


def test_rejects_time_step_above_conservative_stability_limit():
    neuron = MultiCompartmentDendriticNeuron(morphology())
    state = neuron.initial_state(1)
    with pytest.raises(MorphologyError, match="stability limit"):
        neuron.step(torch.zeros((1, 3)), state, dt_ms=neuron.max_stable_dt_ms * 1.01)


def test_rejects_soma_parameter_mismatch():
    with pytest.raises(MorphologyError, match="must match AdEx"):
        MultiCompartmentDendriticNeuron(
            morphology(),
            AdExParameters(capacitance_pF=150.0),
        )


def test_rejects_invalid_shapes_and_nonfinite_currents():
    neuron = MultiCompartmentDendriticNeuron(morphology())
    state = neuron.initial_state(1)
    with pytest.raises(MorphologyError, match="shape"):
        neuron.step(torch.zeros((1, 2)), state, dt_ms=0.1)
    with pytest.raises(MorphologyError, match="finite"):
        neuron.step(torch.tensor([[float("nan"), 0.0, 0.0]]), state, dt_ms=0.1)


def test_rejects_invalid_compartment_and_connection_parameters():
    with pytest.raises(MorphologyError, match="capacitance"):
        MorphologyCompartment("bad", 0, 1)
    with pytest.raises(MorphologyError, match="axial"):
        MorphologyConnection("a", "b", -1)
