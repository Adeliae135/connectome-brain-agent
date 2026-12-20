import pytest
import torch

from core.adaptive_dynamics import (
    ConductanceState,
    ConductanceSynapseParameters,
    ConductanceSynapses,
)
from core.event_driven_conductance import EventDrivenConductanceLIF
from core.event_driven_runtime import (
    ActiveEventProjector,
    SparseConductanceEvents,
    SparseEventQueue,
)
from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState
from core.sparse_connectivity import SparseConnectivity


def sparse_events(batch, post, weights, inhibitory, *, batch_size=1, n_post=3):
    device = torch.device("cpu")
    return SparseConductanceEvents(
        batch_indices=torch.tensor(batch, dtype=torch.int64, device=device),
        post_indices=torch.tensor(post, dtype=torch.int64, device=device),
        weights_nS=torch.tensor(weights, dtype=torch.float32, device=device),
        is_inhibitory=torch.tensor(inhibitory, dtype=torch.bool, device=device),
        batch_size=batch_size,
        n_post=n_post,
    )


def test_sparse_conductance_lif_matches_dense_reference_without_cutoff():
    lif_params = LIFParameters(
        capacitance_pF=180.0,
        leak_conductance_nS=9.0,
        refractory_period_ms=1.2,
    )
    synapse_params = ConductanceSynapseParameters(
        excitatory_reversal_mV=0.0,
        inhibitory_reversal_mV=-78.0,
        excitatory_decay_ms=4.0,
        inhibitory_decay_ms=9.0,
    )
    engine = EventDrivenConductanceLIF(
        lif_params, synapse_params, conductance_cutoff_nS=0.0
    )
    sparse_state = engine.initial_state(1, 3)
    dense_neuron = LIFNeuron(lif_params)
    dense_synapses = ConductanceSynapses(synapse_params)
    dense_neuron_state = dense_neuron.initial_state(3)
    dense_synapse_state = dense_synapses.initial_state(3)
    schedule = {
        0: sparse_events([0, 0], [0, 1], [1.5, 0.8], [False, True]),
        3: sparse_events([0], [2], [0.6], [False]),
        5: sparse_events([0, 0], [0, 2], [0.2, 0.4], [True, True]),
    }

    for step in range(24):
        events = schedule.get(step)
        sparse_state, sparse_output = engine.step(
            events, sparse_state, step_index=step, dt_ms=0.2
        )
        if events is None:
            exc = torch.zeros((3,))
            inh = torch.zeros((3,))
        else:
            exc_batch, inh_batch = events.to_dense()
            exc, inh = exc_batch.reshape(-1), inh_batch.reshape(-1)
        dense_synaptic = dense_synapses.step(
            dense_neuron_state.voltage_mV,
            dense_synapse_state,
            dt_ms=0.2,
            excitatory_events_nS=exc,
            inhibitory_events_nS=inh,
        )
        dense_synapse_state = dense_synaptic.state
        dense_neuron_state, dense_spikes = dense_neuron.step(
            dense_synaptic.total_pA, dense_neuron_state, dt_ms=0.2
        )
        snapshot = engine.materialize(sparse_state)
        assert torch.equal(sparse_output.spikes, dense_spikes[
            sparse_output.event_indices[:, 0] * 3
            + sparse_output.event_indices[:, 1]
        ])
        assert torch.allclose(
            snapshot.voltage_mV.reshape(-1),
            dense_neuron_state.voltage_mV,
            atol=2e-5,
            rtol=2e-5,
        )
        assert torch.allclose(
            snapshot.excitatory_nS.reshape(-1),
            dense_synapse_state.excitatory_nS,
            atol=2e-6,
            rtol=2e-5,
        )
        assert torch.allclose(
            snapshot.inhibitory_nS.reshape(-1),
            dense_synapse_state.inhibitory_nS,
            atol=2e-6,
            rtol=2e-5,
        )


def test_conductance_cutoff_drops_residual_and_records_passive_error_budget():
    engine = EventDrivenConductanceLIF(
        conductance_cutoff_nS=0.02,
        assumed_max_abs_driving_force_mV=150.0,
    )
    state = engine.initial_state(1, 2)
    events = sparse_events([0], [1], [0.01], [False], n_post=2)
    state, _ = engine.step(events, state, step_index=0, dt_ms=0.1)

    expected = 0.01 * engine.synapse_parameters.excitatory_decay_ms * 150.0
    expected /= engine.lif_parameters.capacitance_pF
    assert state.active_indices.numel() == 0
    assert state.excitatory_nS[0, 1].item() == 0.0
    assert state.passive_voltage_error_bound_mV[0, 1].item() == pytest.approx(
        expected, rel=1e-5
    )


def test_residual_conductance_keeps_neuron_active_until_cutoff():
    engine = EventDrivenConductanceLIF(conductance_cutoff_nS=0.2)
    state = engine.initial_state(1, 2)
    event = sparse_events([0], [0], [1.0], [False], n_post=2)
    state, _ = engine.step(event, state, step_index=0, dt_ms=1.0)
    assert state.active_indices.tolist() == [0]

    for step in range(1, 40):
        state, _ = engine.step(None, state, step_index=step, dt_ms=1.0)
        if state.active_indices.numel() == 0:
            break
    assert state.active_indices.numel() == 0
    assert state.excitatory_nS[0, 0].item() == 0.0
    assert state.passive_voltage_error_bound_mV[0, 0].item() > 0.0


def test_reactivated_neuron_lazily_advances_passive_membrane():
    engine = EventDrivenConductanceLIF(
        conductance_cutoff_nS=0.1,
        assumed_max_abs_driving_force_mV=150.0,
    )
    state = engine.initial_state(1, 2)
    first = sparse_events([0], [1], [0.02], [False], n_post=2)
    state, _ = engine.step(first, state, step_index=0, dt_ms=0.1)
    assert state.active_indices.numel() == 0

    state, _ = engine.step(None, state, step_index=1, dt_ms=0.1)
    state, _ = engine.step(None, state, step_index=2, dt_ms=0.1)
    second = sparse_events([0], [1], [0.5], [False], n_post=2)
    state, _ = engine.step(second, state, step_index=3, dt_ms=0.1)
    assert state.last_updated_step[0, 1].item() == 3
    assert state.active_indices.tolist() == [1]
    assert torch.isfinite(state.voltage_mV).all()


def test_sparse_event_queue_delivers_conductance_at_scheduled_step():
    graph = SparseConnectivity(
        pre_indices=torch.tensor([0], dtype=torch.int64),
        post_indices=torch.tensor([1], dtype=torch.int64),
        weights_nS=torch.tensor([0.7]),
        is_inhibitory=torch.tensor([False]),
        n_pre=2,
        n_post=2,
    )
    projector = ActiveEventProjector(graph)
    routed = projector.project(torch.tensor([[0, 0]], dtype=torch.int64), batch_size=1)
    queue = SparseEventQueue()
    assert queue.schedule(routed, current_step=0, delay_steps=2) == 2

    engine = EventDrivenConductanceLIF(conductance_cutoff_nS=0.0)
    state = engine.initial_state(1, 2)
    for step in range(2):
        due = queue.pop_due(step=step)
        state, output = engine.step(due, state, step_index=step, dt_ms=0.1)
        assert output.event_indices.numel() == 0
    due = queue.pop_due(step=2)
    state, output = engine.step(due, state, step_index=2, dt_ms=0.1)
    assert state.excitatory_nS[0, 1].item() > 0.0
    assert state.active_indices.tolist() == [1]
    assert output.event_indices.tolist() == [[0, 1]]


def test_active_conductance_runtime_requires_consecutive_steps_and_fixed_dt():
    engine = EventDrivenConductanceLIF()
    state = engine.initial_state(1, 2)
    state, _ = engine.step(None, state, step_index=0, dt_ms=0.1)
    with pytest.raises(ValueError, match=r"current_step \+ 1"):
        engine.step(None, state, step_index=2, dt_ms=0.1)
    with pytest.raises(ValueError, match="cannot change"):
        engine.step(None, state, step_index=1, dt_ms=0.2)


def test_event_runtime_does_not_mutate_input_state_on_validation_failure():
    engine = EventDrivenConductanceLIF()
    state = engine.initial_state(1, 2)
    state.voltage_mV[0, 1] = float("nan")
    before = state.excitatory_nS.clone()
    event = sparse_events([0], [1], [0.5], [False], n_post=2)
    with pytest.raises(ValueError, match="selected voltage"):
        engine.step(event, state, step_index=0, dt_ms=0.1)
    assert torch.equal(state.excitatory_nS, before)
    assert state.current_step == -1



def test_recurrent_spike_routes_through_queue_into_next_conductance_target():
    graph = SparseConnectivity(
        pre_indices=torch.tensor([0], dtype=torch.int64),
        post_indices=torch.tensor([1], dtype=torch.int64),
        weights_nS=torch.tensor([1000.0]),
        is_inhibitory=torch.tensor([False]),
        n_pre=2,
        n_post=2,
    )
    projector = ActiveEventProjector(graph)
    queue = SparseEventQueue()
    engine = EventDrivenConductanceLIF(conductance_cutoff_nS=0.0)
    state = engine.initial_state(1, 2)

    seed = sparse_events([0], [0], [1000.0], [False], n_post=2)
    state, first = engine.step(seed, state, step_index=0, dt_ms=0.1)
    source_spikes = first.event_indices[first.spikes]
    assert source_spikes.tolist() == [[0, 0]]

    routed = projector.project(source_spikes, batch_size=1)
    assert queue.schedule(routed, current_step=0, delay_steps=1) == 1
    delivered = queue.pop_due(step=1)
    state, second = engine.step(delivered, state, step_index=1, dt_ms=0.1)

    target_rows = second.event_indices[:, 1] == 1
    assert second.spikes[target_rows].item()
    assert state.excitatory_nS[0, 1].item() > 0.0
