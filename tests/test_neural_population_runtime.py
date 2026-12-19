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
    weights = torch.tensor([2.0, 0.0])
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
