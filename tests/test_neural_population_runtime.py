import pytest
import torch

from core.neural_population_runtime import (
    PopulationSimulationRequest,
    TorchRecurrentPopulationBackend,
)
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters


def graph(weights=None):
    return SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([1, 0], dtype=torch.int64),
        weights_nS=weights if weights is not None else torch.tensor([0.2, 0.2]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )


def test_recurrent_population_runtime_shapes_and_state():
    request = PopulationSimulationRequest(
        current_pA=torch.zeros((8, 2, 2)),
        dt_ms=0.1,
        connectivity=graph(),
    )
    result = TorchRecurrentPopulationBackend().simulate(request)
    assert result.voltage_mV.shape == (8, 2, 2)
    assert result.spikes.shape == (8, 2, 2)
    assert result.synaptic_current_pA.shape == (8, 2, 2)
    assert result.weights_nS.shape == (8, 2, 2)
    assert result.delta_weights_nS.shape == (8, 2, 2)
    assert result.final_plasticity_state.weights.shape == (2, 2)
    assert result.metadata["event_delay_steps"] == 1


def test_emitted_spikes_are_delayed_before_affecting_synaptic_current():
    weights = torch.tensor([2.0])
    request = PopulationSimulationRequest(
        current_pA=torch.tensor([[[4000.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]]),
        dt_ms=1.0,
        connectivity=SparseConnectivity(
            pre_indices=torch.tensor([0]),
            post_indices=torch.tensor([1]),
            weights_nS=weights,
            is_inhibitory=torch.tensor([False]),
            n_pre=2,
            n_post=2,
        ),
    )
    result = TorchRecurrentPopulationBackend().simulate(request)
    assert result.spikes[0, 0, 0]
    assert result.synaptic_current_pA[0, 0, 1] == 0
    assert result.synaptic_current_pA[1, 0, 1] > 0


def test_stdp_changes_weights_after_causal_pre_post_spikes():
    # Force neuron 0 to spike first and neuron 1 on the following step.
    request = PopulationSimulationRequest(
        current_pA=torch.tensor(
            [[[4000.0, 0.0]], [[0.0, 4000.0]], [[0.0, 0.0]], [[0.0, 0.0]]]
        ),
        dt_ms=1.0,
        connectivity=SparseConnectivity(
            pre_indices=torch.tensor([0]),
            post_indices=torch.tensor([1]),
            weights_nS=torch.tensor([0.1]),
            is_inhibitory=torch.tensor([False]),
            n_pre=2,
            n_post=2,
        ),
        stdp_parameters=PairSTDPParameters(
            tau_plus_ms=20.0, tau_minus_ms=20.0,
            a_plus=0.2, a_minus=0.0,
            weight_min=0.0, weight_max=1.0,
        ),
    )
    result = TorchRecurrentPopulationBackend().simulate(request)
    assert result.spikes[0, 0, 0]
    assert result.spikes[1, 0, 1]
    assert result.weights_nS[-1, 0, 0] > result.weights_nS[0, 0, 0]


def test_batch_lanes_have_independent_plasticity_weights():
    request = PopulationSimulationRequest(
        current_pA=torch.tensor(
            [
                [[4000.0, 0.0], [0.0, 0.0]],
                [[0.0, 4000.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        ),
        dt_ms=1.0,
        connectivity=SparseConnectivity(
            pre_indices=torch.tensor([0]),
            post_indices=torch.tensor([1]),
            weights_nS=torch.tensor([0.1]),
            is_inhibitory=torch.tensor([False]),
            n_pre=2,
            n_post=2,
        ),
        stdp_parameters=PairSTDPParameters(
            a_plus=0.2, a_minus=0.0, weight_min=0.0, weight_max=1.0
        ),
    )
    result = TorchRecurrentPopulationBackend().simulate(request)
    assert result.final_plasticity_state.weights[0, 0] > result.final_plasticity_state.weights[1, 0]


def test_request_rejects_wrong_graph_shape_and_invalid_current():
    with pytest.raises(ValueError, match="dimensions must match"):
        PopulationSimulationRequest(
            current_pA=torch.zeros((3, 1, 4)),
            dt_ms=0.1,
            connectivity=graph(),
        )
    with pytest.raises(ValueError, match="finite"):
        PopulationSimulationRequest(
            current_pA=torch.full((3, 1, 2), float("nan")),
            dt_ms=0.1,
            connectivity=graph(),
        )


def test_empty_graph_runs_without_synaptic_events():
    empty = SparseConnectivity(
        pre_indices=torch.empty(0, dtype=torch.int64),
        post_indices=torch.empty(0, dtype=torch.int64),
        weights_nS=torch.empty(0),
        is_inhibitory=torch.empty(0, dtype=torch.bool),
        n_pre=2,
        n_post=2,
    )
    result = TorchRecurrentPopulationBackend().simulate(
        PopulationSimulationRequest(torch.zeros((3, 1, 2)), 0.1, empty)
    )
    assert torch.count_nonzero(result.synaptic_current_pA) == 0



def test_population_state_round_trip_resumes_identically(tmp_path):
    from core.brain_state import BrainStateManager, BrainStateSnapshot
    from core.neural_population_runtime import PopulationRuntimeState

    currents = torch.tensor(
        [
            [[4000.0, 0.0]],
            [[0.0, 0.0]],
            [[0.0, 4000.0]],
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            [[4000.0, 0.0]],
        ]
    )
    connectivity = SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([1, 0], dtype=torch.int64),
        weights_nS=torch.tensor([0.2, 0.15]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )
    stdp = PairSTDPParameters(
        a_plus=0.15, a_minus=0.08, weight_min=0.0, weight_max=1.0
    )
    backend = TorchRecurrentPopulationBackend()

    uninterrupted = backend.simulate(
        PopulationSimulationRequest(currents, 0.5, connectivity, stdp_parameters=stdp)
    )
    first = backend.simulate(
        PopulationSimulationRequest(currents[:3], 0.5, connectivity, stdp_parameters=stdp)
    )

    checkpoint = BrainStateSnapshot(
        sections=first.final_runtime_state.to_sections(),
        logical_step=first.final_runtime_state.logical_step,
        model_version="recurrent-lif-v1",
        metadata={
            "backend": "torch-reference",
            "dt_ms": 0.5,
            "batch_size": 1,
            "neuron_count": 2,
            "edge_count": connectivity.edge_count,
        },
    )
    manager = BrainStateManager(tmp_path / "brain")
    manager.save(checkpoint)
    restored_snapshot = manager.load()
    restored_state = PopulationRuntimeState.from_sections(
        restored_snapshot.sections, device="cpu", dtype=torch.float32
    )
    assert restored_snapshot.logical_step == 3
    assert restored_state.logical_step == 3

    resumed = backend.simulate(
        PopulationSimulationRequest(
            currents[3:],
            0.5,
            connectivity,
            stdp_parameters=stdp,
            initial_runtime_state=restored_state,
        )
    )

    assert torch.equal(
        uninterrupted.voltage_mV,
        torch.cat((first.voltage_mV, resumed.voltage_mV), dim=0),
    )
    assert torch.equal(
        uninterrupted.spikes,
        torch.cat((first.spikes, resumed.spikes), dim=0),
    )
    assert torch.allclose(
        uninterrupted.weights_nS,
        torch.cat((first.weights_nS, resumed.weights_nS), dim=0),
    )
    assert torch.equal(
        uninterrupted.final_runtime_state.neuron.voltage_mV,
        resumed.final_runtime_state.neuron.voltage_mV,
    )
    assert torch.equal(
        uninterrupted.final_runtime_state.synapse.excitatory_nS,
        resumed.final_runtime_state.synapse.excitatory_nS,
    )
    assert torch.equal(
        uninterrupted.final_runtime_state.plasticity.pre_trace,
        resumed.final_runtime_state.plasticity.pre_trace,
    )
    assert torch.equal(
        uninterrupted.final_runtime_state.pending_excitatory_nS,
        resumed.final_runtime_state.pending_excitatory_nS,
    )
    assert resumed.final_runtime_state.logical_step == currents.shape[0]


def test_restored_population_state_rejects_incompatible_shapes():
    from core.neural_population_runtime import PopulationRuntimeState

    request = PopulationSimulationRequest(
        torch.zeros((2, 1, 2)), 0.1, graph()
    )
    valid = TorchRecurrentPopulationBackend().simulate(request).final_runtime_state
    invalid = PopulationRuntimeState(
        neuron=valid.neuron,
        synapse=valid.synapse,
        plasticity=valid.plasticity,
        pending_excitatory_nS=torch.zeros((1, 3)),
        pending_inhibitory_nS=valid.pending_inhibitory_nS,
        logical_step=valid.logical_step,
        config_fingerprint=valid.config_fingerprint,
    )
    with pytest.raises(ValueError, match="pending excitatory"):
        TorchRecurrentPopulationBackend().simulate(
            PopulationSimulationRequest(
                torch.zeros((1, 1, 2)),
                0.1,
                graph(),
                initial_runtime_state=invalid,
            )
        )


def test_resume_rejects_changed_topology_or_dynamics_configuration():
    request = PopulationSimulationRequest(
        torch.zeros((2, 1, 2)), 0.1, graph(),
        stdp_parameters=PairSTDPParameters(a_plus=0.03),
    )
    state = TorchRecurrentPopulationBackend().simulate(request).final_runtime_state

    changed_topology = SparseConnectivity(
        pre_indices=torch.tensor([1, 0], dtype=torch.int64),
        post_indices=torch.tensor([0, 1], dtype=torch.int64),
        weights_nS=torch.tensor([0.2, 0.2]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )
    with pytest.raises(ValueError, match="configuration does not match"):
        TorchRecurrentPopulationBackend().simulate(
            PopulationSimulationRequest(torch.zeros((1, 1, 2)), 0.1, changed_topology,
                stdp_parameters=PairSTDPParameters(a_plus=0.03), initial_runtime_state=state)
        )

    with pytest.raises(ValueError, match="configuration does not match"):
        TorchRecurrentPopulationBackend().simulate(
            PopulationSimulationRequest(torch.zeros((1, 1, 2)), 0.2, graph(),
                stdp_parameters=PairSTDPParameters(a_plus=0.03), initial_runtime_state=state)
        )

    with pytest.raises(ValueError, match="configuration does not match"):
        TorchRecurrentPopulationBackend().simulate(
            PopulationSimulationRequest(torch.zeros((1, 1, 2)), 0.1, graph(),
                stdp_parameters=PairSTDPParameters(a_plus=0.04), initial_runtime_state=state)
        )
