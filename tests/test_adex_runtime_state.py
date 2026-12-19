import pytest
import torch

from core.adaptive_dynamics import AdExNeuron, AdExParameters
from core.adex_runtime_state import AdExRuntimeState
from core.brain_state import BrainStateManager, BrainStateSnapshot


def test_adex_checkpoint_round_trip_resumes_identically(tmp_path):
    neuron = AdExNeuron()
    current = torch.full((40, 2), 180.0)
    dt_ms = 0.1
    substeps = 5

    uninterrupted = neuron.simulate(
        current, dt_ms=dt_ms, substeps=substeps
    )
    first = neuron.simulate(
        current[:17], dt_ms=dt_ms, substeps=substeps
    )
    checkpoint_state = AdExRuntimeState.capture(
        first.final_state,
        logical_step=17,
        dt_ms=dt_ms,
        substeps=substeps,
    )
    manager = BrainStateManager(tmp_path / "adex-checkpoint")
    manager.save(BrainStateSnapshot(
        sections=checkpoint_state.to_sections(),
        logical_step=checkpoint_state.logical_step,
        model_version="adex-default-v1",
    ))
    loaded = manager.load()
    restored = AdExRuntimeState.from_sections(
        loaded.sections, dt_ms=dt_ms, substeps=substeps
    )
    second = neuron.simulate(
        current[17:],
        dt_ms=dt_ms,
        initial_state=restored.neuron,
        substeps=substeps,
    )

    assert restored.logical_step == 17
    assert torch.equal(
        torch.cat((first.voltage_mV, second.voltage_mV)),
        uninterrupted.voltage_mV,
    )
    assert torch.equal(
        torch.cat((first.adaptation_pA, second.adaptation_pA)),
        uninterrupted.adaptation_pA,
    )
    assert torch.equal(
        torch.cat((first.spikes, second.spikes)),
        uninterrupted.spikes,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt_ms": 0.2, "substeps": 4},
        {"dt_ms": 0.1, "substeps": 8},
        {
            "dt_ms": 0.1,
            "substeps": 4,
            "parameters": AdExParameters(spike_adaptation_pA=30.0),
        },
    ],
)
def test_adex_checkpoint_rejects_incompatible_configuration(kwargs):
    neuron = AdExNeuron()
    state = AdExRuntimeState.capture(
        neuron.initial_state(2), logical_step=0, dt_ms=0.1, substeps=4
    )
    with pytest.raises(ValueError, match="configuration does not match"):
        AdExRuntimeState.from_sections(
            state.to_sections(), dt_ms=0.1, substeps=4, **kwargs
        )


def test_adex_checkpoint_rejects_invalid_logical_step():
    neuron = AdExNeuron()
    with pytest.raises(ValueError, match="logical_step"):
        AdExRuntimeState.capture(
            neuron.initial_state(1), logical_step=True, dt_ms=0.1
        )


def test_adex_checkpoint_restores_to_requested_device_and_dtype():
    neuron = AdExNeuron()
    state = AdExRuntimeState.capture(
        neuron.initial_state(2), logical_step=3, dt_ms=0.1
    )
    restored = AdExRuntimeState.from_sections(
        state.to_sections(), dt_ms=0.1, device="cpu", dtype=torch.float64
    )
    assert restored.neuron.voltage_mV.dtype == torch.float64
    assert restored.neuron.adaptation_pA.dtype == torch.float64
