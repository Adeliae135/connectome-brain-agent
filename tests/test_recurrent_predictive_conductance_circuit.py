import pytest
import torch

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.recurrent_predictive_conductance_circuit import (
    RecurrentEventQueue,
    RecurrentEventQueueState,
    RecurrentPredictiveConductanceCircuit,
)
from core.sparse_connectivity import SparseConnectivity


def _graph(pre, post, weights, n_pre, n_post, inhibitory=None):
    if inhibitory is None:
        inhibitory = [False] * len(pre)
    return SparseConnectivity(
        pre_indices=torch.tensor(pre, dtype=torch.int64),
        post_indices=torch.tensor(post, dtype=torch.int64),
        weights_nS=torch.tensor(weights, dtype=torch.float32),
        is_inhibitory=torch.tensor(inhibitory, dtype=torch.bool),
        n_pre=n_pre,
        n_post=n_post,
    )


def _circuit(delay=1):
    sensory = _graph([0], [0], [200.0], 1, 1)
    recurrent = _graph([0], [0], [200.0], 1, 1)
    plasticity = ThreeFactorSTDPParameters(weight_max=200.0)
    return RecurrentPredictiveConductanceCircuit(
        sensory,
        recurrent,
        recurrent_delay_steps=delay,
        sensory_plasticity_parameters=plasticity,
        recurrent_plasticity_parameters=plasticity,
    )


def test_output_spikes_are_delivered_only_after_configured_delay():
    circuit = _circuit(delay=1)
    state = circuit.initial_state(1)

    state, first = circuit.step(
        torch.tensor([[1.0]]), state, step_index=0, dt_ms=5.0
    )
    assert first.neural.spikes.any()
    assert first.delivered_recurrent_spikes.shape == (0, 2)
    assert first.scheduled_recurrent_event_count > 0
    assert state.queue.pending[0].delivery_step == 1

    state, second = circuit.step(
        torch.tensor([[1.0]]), state, step_index=1, dt_ms=5.0
    )
    assert second.delivered_recurrent_spikes.tolist() == [[0, 0]]
    assert second.neural.event_indices.tolist() == [[0, 0]]
    assert state.logical_step == 1


def test_recurrent_delay_of_two_steps_does_not_deliver_early():
    circuit = _circuit(delay=2)
    state = circuit.initial_state(1)
    state, first = circuit.step(
        torch.tensor([[1.0]]), state, step_index=0, dt_ms=5.0
    )
    assert first.scheduled_recurrent_event_count > 0

    state, second = circuit.step(
        torch.tensor([[1.0]]), state, step_index=1, dt_ms=5.0
    )
    assert second.delivered_recurrent_spikes.numel() == 0

    state, third = circuit.step(
        torch.tensor([[1.0]]), state, step_index=2, dt_ms=5.0
    )
    assert third.delivered_recurrent_spikes.tolist() == [[0, 0]]


def test_checkpoint_with_pending_recurrent_events_is_split_run_equivalent():
    circuit = _circuit(delay=2)
    initial = circuit.initial_state(1)
    middle, _ = circuit.step(
        torch.tensor([[1.0]]), initial, step_index=0, dt_ms=5.0
    )
    restored = circuit.restore_state(middle.to_sections())
    assert len(restored.queue.pending) == 1
    assert restored.queue.pending[0].delivery_step == 2

    next_input = torch.tensor([[1.0]])
    original_next, original_result = circuit.step(
        next_input, middle, step_index=1, dt_ms=5.0
    )
    restored_next, restored_result = circuit.step(
        next_input, restored, step_index=1, dt_ms=5.0
    )
    assert torch.equal(
        original_result.delivered_recurrent_spikes,
        restored_result.delivered_recurrent_spikes,
    )
    assert torch.equal(
        original_next.sensory.conductance.voltage_mV,
        restored_next.sensory.conductance.voltage_mV,
    )

    original_final, original_result = circuit.step(
        next_input, original_next, step_index=2, dt_ms=5.0
    )
    restored_final, restored_result = circuit.step(
        next_input, restored_next, step_index=2, dt_ms=5.0
    )
    assert torch.equal(
        original_result.delivered_recurrent_spikes,
        restored_result.delivered_recurrent_spikes,
    )
    assert torch.equal(
        original_final.recurrent_plasticity.weights_nS,
        restored_final.recurrent_plasticity.weights_nS,
    )


def test_recurrent_plasticity_receives_delivered_pre_and_actual_post_spikes():
    circuit = _circuit(delay=1)
    state = circuit.initial_state(1)
    state, _ = circuit.step(
        torch.tensor([[1.0]]), state, step_index=0, dt_ms=5.0
    )
    state, result = circuit.step(
        torch.tensor([[1.0]]), state, step_index=1, dt_ms=5.0,
        recurrent_modulator=0.5,
    )
    assert result.delivered_recurrent_spikes.tolist() == [[0, 0]]
    assert result.recurrent_plasticity.state.logical_step == 1
    assert result.recurrent_plasticity.touched_edge_indices.numel() == 1


def test_recurrent_graph_must_match_output_population():
    sensory = _graph([0], [0], [10.0], 1, 1)
    invalid_recurrent = _graph([0], [0], [10.0], 1, 2)
    with pytest.raises(ValueError, match="square"):
        RecurrentPredictiveConductanceCircuit(sensory, invalid_recurrent)


def test_queue_rejects_same_step_delay_and_time_reversal():
    with pytest.raises(ValueError, match="positive integer"):
        RecurrentPredictiveConductanceCircuit(
            _graph([0], [0], [10.0], 1, 1),
            _graph([0], [0], [10.0], 1, 1),
            recurrent_delay_steps=0,
        )
    state, due = RecurrentEventQueue.pop_due(RecurrentEventQueueState(), step=0)
    assert due == ()
    with pytest.raises(ValueError, match="strictly increasing"):
        RecurrentEventQueue.pop_due(state, step=0)
