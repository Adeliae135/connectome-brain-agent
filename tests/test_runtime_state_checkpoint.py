import pytest
import torch

from core.adaptive_dynamics import AdExNeuron
from core.adex_runtime_state import AdExRuntimeState
from core.brain_state import BrainStateManager
from core.neural_population_runtime import (
    PopulationRuntimeState,
    PopulationSimulationRequest,
    TorchRecurrentPopulationBackend,
)
from core.runtime_state_checkpoint import load_runtime_state, save_runtime_state
from core.sparse_connectivity import SparseConnectivity


def test_generic_checkpoint_api_round_trips_adex_state(tmp_path):
    neuron = AdExNeuron()
    runtime_state = AdExRuntimeState.capture(
        neuron.initial_state(2), logical_step=12, dt_ms=0.1, substeps=4
    )
    manager = BrainStateManager(tmp_path / "adex")
    save_runtime_state(
        manager,
        runtime_state,
        model_version="adex-v1",
        metadata={"experiment": "generic-checkpoint"},
    )

    restored = load_runtime_state(
        manager,
        AdExRuntimeState,
        expected_model_version="adex-v1",
        restore_kwargs={"dt_ms": 0.1, "substeps": 4, "device": "cpu"},
    )
    assert restored.logical_step == 12
    assert torch.equal(restored.neuron.voltage_mV, runtime_state.neuron.voltage_mV)
    assert torch.equal(restored.neuron.adaptation_pA, runtime_state.neuron.adaptation_pA)


def test_generic_checkpoint_api_round_trips_recurrent_population(tmp_path):
    connectivity = SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([1, 0], dtype=torch.int64),
        weights_nS=torch.tensor([0.2, 0.15]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )
    result = TorchRecurrentPopulationBackend().simulate(
        PopulationSimulationRequest(torch.zeros((3, 1, 2)), 0.1, connectivity)
    )
    runtime_state = result.final_runtime_state
    manager = BrainStateManager(tmp_path / "population")
    save_runtime_state(
        manager, runtime_state, model_version="recurrent-lif-v1"
    )

    restored = load_runtime_state(
        manager, PopulationRuntimeState, expected_model_version="recurrent-lif-v1"
    )
    assert restored.logical_step == runtime_state.logical_step
    assert torch.equal(
        restored.neuron.voltage_mV, runtime_state.neuron.voltage_mV
    )
    assert torch.equal(
        restored.synapse.excitatory_nS, runtime_state.synapse.excitatory_nS
    )
    assert torch.equal(restored.plasticity.weights, runtime_state.plasticity.weights)


def test_generic_checkpoint_api_rejects_wrong_model_version(tmp_path):
    runtime_state = AdExRuntimeState.capture(
        AdExNeuron().initial_state(1), logical_step=0, dt_ms=0.1
    )
    manager = BrainStateManager(tmp_path / "version")
    save_runtime_state(manager, runtime_state, model_version="adex-v1")
    with pytest.raises(ValueError, match="model_version"):
        load_runtime_state(
            manager, AdExRuntimeState, expected_model_version="adex-v2",
            restore_kwargs={"dt_ms": 0.1},
        )
