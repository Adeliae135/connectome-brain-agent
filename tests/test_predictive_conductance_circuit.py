import pytest
import torch

from core.online_predictive_model import (
    OnlinePredictiveConfig,
    OnlinePredictiveModel,
    OnlinePredictiveModelError,
    OnlinePredictiveState,
)
from core.predictive_conductance_circuit import (
    PredictiveConductanceCircuit,
    PredictiveConductanceCircuitError,
)
from core.predictive_sparse_runtime import PredictiveSparseConfig
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.sparse_connectivity import SparseConnectivity


def test_online_predictor_tracks_constant_signal_and_detects_change():
    model = OnlinePredictiveModel(
        OnlinePredictiveConfig(
            velocity_learning_rate=0.5,
            uncertainty_decay=0.5,
            initial_uncertainty=1.0,
        )
    )
    state = model.initial_state(1, 2)
    constant = torch.tensor([[1.0, 0.0]])

    state, first = model.step(constant, state, step_index=0)
    assert first.warmup_mask.all()
    assert torch.equal(first.predicted, torch.zeros_like(constant))

    state, second = model.step(constant, state, step_index=1)
    assert not second.warmup_mask.any()
    assert torch.equal(second.predicted, constant)
    assert torch.equal(state.velocity, torch.zeros_like(constant))

    changed = torch.tensor([[3.0, 0.0]])
    state, third = model.step(changed, state, step_index=2)
    assert torch.equal(third.predicted, constant)
    assert third.uncertainty[0, 0] > 0
    assert state.velocity[0, 0] == pytest.approx(1.0)


def test_predictor_checkpoint_round_trip_preserves_temporal_state():
    model = OnlinePredictiveModel()
    state = model.initial_state(2, 3)
    sample = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    state, _ = model.step(sample, state, step_index=0)
    restored = OnlinePredictiveState.from_sections(
        state.to_sections(),
        expected_config_fingerprint=model.config_fingerprint,
    )
    next_sample = sample + 0.5
    _, original_prediction = model.step(next_sample, state, step_index=1)
    _, restored_prediction = model.step(next_sample, restored, step_index=1)
    assert torch.equal(original_prediction.predicted, restored_prediction.predicted)
    assert torch.equal(original_prediction.uncertainty, restored_prediction.uncertainty)


def test_predictor_rejects_nonconsecutive_steps():
    model = OnlinePredictiveModel()
    state = model.initial_state(1, 1)
    with pytest.raises(OnlinePredictiveModelError, match="consecutive"):
        model.step(torch.zeros((1, 1)), state, step_index=1)


def _small_connectivity():
    return SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([0, 1], dtype=torch.int64),
        weights_nS=torch.tensor([200.0, 200.0]),
        is_inhibitory=torch.tensor([False, False]),
        n_pre=2,
        n_post=2,
    )


def test_predictive_gate_drives_conductance_lif_and_event_local_plasticity():
    circuit = PredictiveConductanceCircuit(
        _small_connectivity(),
        routing_config=PredictiveSparseConfig(threshold=1.0),
        plasticity_parameters=ThreeFactorSTDPParameters(weight_max=200.0),
    )
    state = circuit.initial_state(1)
    first_input = torch.tensor([[1.0, 0.0]])

    state, first = circuit.step(
        first_input, state, step_index=0, dt_ms=5.0, modulator=0.5
    )
    assert first.routing.active_indices.tolist() == [[0, 0], [0, 1]]
    assert first.neural.spikes.any()
    assert first.plasticity.state.logical_step == 0

    state, second = circuit.step(
        first_input, state, step_index=1, dt_ms=5.0
    )
    assert second.routing.active_count == 0
    assert second.neural.active_indices.numel() >= 0
    assert state.logical_step == 1


def test_surprising_feature_is_routed_after_warmup():
    circuit = PredictiveConductanceCircuit(
        _small_connectivity(),
        routing_config=PredictiveSparseConfig(threshold=1.0),
    )
    state = circuit.initial_state(1)
    state, _ = circuit.step(
        torch.tensor([[1.0, 0.0]]), state, step_index=0, dt_ms=1.0
    )
    state, predictable = circuit.step(
        torch.tensor([[1.0, 0.0]]), state, step_index=1, dt_ms=1.0
    )
    assert predictable.routing.active_count == 0

    state, surprise = circuit.step(
        torch.tensor([[3.0, 0.0]]), state, step_index=2, dt_ms=1.0
    )
    assert surprise.routing.active_indices.tolist() == [[0, 0]]


def test_circuit_checkpoint_restore_is_split_run_equivalent():
    circuit = PredictiveConductanceCircuit(_small_connectivity())
    initial = circuit.initial_state(1)
    first_input = torch.tensor([[1.0, 0.0]])
    middle, _ = circuit.step(first_input, initial, step_index=0, dt_ms=2.0)
    restored = circuit.restore_state(middle.to_sections())

    next_input = torch.tensor([[1.5, 0.0]])
    original_next, original_result = circuit.step(
        next_input, middle, step_index=1, dt_ms=2.0, modulator=0.2
    )
    restored_next, restored_result = circuit.step(
        next_input, restored, step_index=1, dt_ms=2.0, modulator=0.2
    )

    assert torch.equal(
        original_result.routing.active_indices,
        restored_result.routing.active_indices,
    )
    assert torch.equal(original_result.neural.spikes, restored_result.neural.spikes)
    assert torch.equal(
        original_next.plasticity.weights_nS,
        restored_next.plasticity.weights_nS,
    )


def test_circuit_rejects_wrong_topology_and_nonconsecutive_steps():
    circuit = PredictiveConductanceCircuit(_small_connectivity())
    state = circuit.initial_state(1)
    with pytest.raises(PredictiveConductanceCircuitError, match="consecutive"):
        circuit.step(torch.zeros((1, 2)), state, step_index=1, dt_ms=1.0)

    other = PredictiveConductanceCircuit(
        SparseConnectivity(
            pre_indices=torch.tensor([0], dtype=torch.int64),
            post_indices=torch.tensor([0], dtype=torch.int64),
            weights_nS=torch.tensor([10.0]),
            is_inhibitory=torch.tensor([False]),
            n_pre=2,
            n_post=2,
        )
    )
    with pytest.raises(PredictiveConductanceCircuitError, match="configuration"):
        other.step(torch.zeros((1, 2)), state, step_index=0, dt_ms=1.0)
