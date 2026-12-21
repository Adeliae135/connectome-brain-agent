import pytest
import torch

from core.event_driven_lif import ActiveEventLIF
from core.neuron_dynamics import LIFNeuron, LIFParameters


def _event_inputs(dense_current):
    indices = torch.nonzero(dense_current != 0, as_tuple=False)
    values = dense_current[indices[:, 0], indices[:, 1]]
    return indices.to(torch.int64), values


def _run_event_driven(current, *, dt_ms=0.1, parameters=None):
    batch_size, n_neurons = current.shape[1:]
    engine = ActiveEventLIF(parameters)
    state = engine.initial_state(batch_size, n_neurons, dtype=current.dtype)
    spike_trace = torch.zeros_like(current, dtype=torch.bool)
    for step in range(current.shape[0]):
        indices, values = _event_inputs(current[step])
        state, output = engine.step_events(
            indices, values, state, step_index=step, dt_ms=dt_ms
        )
        if output.event_indices.numel():
            spike_trace[
                step,
                output.event_indices[:, 0],
                output.event_indices[:, 1],
            ] = output.spikes
    state = engine.materialize(
        state, through_step=current.shape[0] - 1, dt_ms=dt_ms
    )
    return state, spike_trace


@pytest.mark.parametrize("dt_ms", [0.05, 0.1, 0.25])
def test_event_driven_lif_matches_dense_reference(dt_ms):
    generator = torch.Generator().manual_seed(812)
    current = torch.zeros((120, 3, 64), dtype=torch.float32)
    active = torch.rand(current.shape, generator=generator) < 0.035
    values = torch.rand(current.shape, generator=generator) * 8000.0 + 70000.0
    current[active] = values[active]

    parameters = LIFParameters(
        capacitance_pF=180.0,
        leak_conductance_nS=9.0,
        refractory_period_ms=1.7,
    )
    dense = LIFNeuron(parameters).simulate(
        current.reshape(current.shape[0], -1), dt_ms=dt_ms
    )
    sparse_state, sparse_spikes = _run_event_driven(
        current, dt_ms=dt_ms, parameters=parameters
    )

    assert dense.spikes.any()
    assert torch.equal(
        sparse_spikes.reshape(current.shape[0], -1), dense.spikes
    )
    assert torch.allclose(
        sparse_state.voltage_mV.reshape(-1), dense.final_state.voltage_mV
    )
    assert torch.allclose(
        sparse_state.refractory_remaining_ms.reshape(-1),
        dense.final_state.refractory_remaining_ms,
        atol=1e-4,
        rtol=1e-5,
    )


def test_duplicate_events_are_summed_before_neuron_update():
    engine = ActiveEventLIF()
    state = engine.initial_state(1, 4)
    indices = torch.tensor([[0, 2], [0, 2], [0, 1]], dtype=torch.int64)
    currents = torch.tensor([120.0, 80.0, 200.0])
    state, output = engine.step_events(
        indices, currents, state, step_index=0, dt_ms=0.1
    )
    assert output.event_indices.tolist() == [[0, 1], [0, 2]]
    assert torch.allclose(output.current_pA, torch.tensor([200.0, 200.0]))
    assert state.last_updated_step.tolist() == [[-1, 0, 0, -1]]


def test_lazy_update_matches_dense_across_long_refractory_gaps():
    parameters = LIFParameters(refractory_period_ms=2.0)
    engine = ActiveEventLIF(parameters)
    state = engine.initial_state(1, 1)
    pulse = torch.tensor([32000.0])
    state, first = engine.step_events(
        torch.tensor([[0, 0]], dtype=torch.int64),
        pulse,
        state,
        step_index=0,
        dt_ms=0.1,
    )
    assert first.spikes.item()

    state, _ = engine.step_events(
        torch.tensor([[0, 0]], dtype=torch.int64),
        torch.tensor([0.0]),
        state,
        step_index=30,
        dt_ms=0.1,
    )
    dense_current = torch.zeros((31, 1))
    dense_current[0, 0] = pulse[0]
    dense = LIFNeuron(parameters).simulate(dense_current, dt_ms=0.1)
    assert torch.allclose(state.voltage_mV[0, 0], dense.final_state.voltage_mV[0])
    assert torch.allclose(
        state.refractory_remaining_ms[0, 0],
        dense.final_state.refractory_remaining_ms[0],
    )


def test_empty_steps_do_not_scan_or_mutate_neuron_state():
    engine = ActiveEventLIF()
    state = engine.initial_state(2, 5)
    voltage_ptr = state.voltage_mV.data_ptr()
    refractory_ptr = state.refractory_remaining_ms.data_ptr()
    last_ptr = state.last_updated_step.data_ptr()
    next_state, output = engine.step_events(
        torch.empty((0, 2), dtype=torch.int64),
        torch.empty((0,), dtype=torch.float32),
        state,
        step_index=4,
        dt_ms=0.1,
    )
    assert next_state is state
    assert output.spikes.numel() == 0
    assert torch.equal(next_state.voltage_mV, state.voltage_mV)
    assert torch.equal(next_state.last_updated_step, state.last_updated_step)
    assert next_state.current_step == 4
    assert next_state.voltage_mV.data_ptr() == voltage_ptr
    assert next_state.refractory_remaining_ms.data_ptr() == refractory_ptr
    assert next_state.last_updated_step.data_ptr() == last_ptr


def test_event_step_updates_state_buffers_in_place():
    engine = ActiveEventLIF()
    state = engine.initial_state(2, 8)
    pointers = (
        state.voltage_mV.data_ptr(),
        state.refractory_remaining_ms.data_ptr(),
        state.last_updated_step.data_ptr(),
    )
    state_ref, output = engine.step_events(
        torch.tensor([[1, 6]], dtype=torch.int64),
        torch.tensor([32000.0]),
        state,
        step_index=0,
        dt_ms=0.1,
    )
    assert state_ref is state
    assert pointers == (
        state.voltage_mV.data_ptr(),
        state.refractory_remaining_ms.data_ptr(),
        state.last_updated_step.data_ptr(),
    )
    assert state.last_updated_step[1, 6].item() == 0
    assert torch.all(state.last_updated_step[0] == -1)
    assert output.event_indices.tolist() == [[1, 6]]


def test_materialize_advances_all_neurons_and_is_resumable():
    engine = ActiveEventLIF()
    state = engine.initial_state(1, 3)
    state, _ = engine.step_events(
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([32000.0]),
        state,
        step_index=0,
        dt_ms=0.1,
    )
    materialized = engine.materialize(state, through_step=9, dt_ms=0.1)
    assert materialized.last_updated_step.tolist() == [[9, 9, 9]]
    assert materialized.current_step == 9
    resumed, _ = engine.step_events(
        torch.tensor([[0, 2]], dtype=torch.int64),
        torch.tensor([32000.0]),
        materialized,
        step_index=10,
        dt_ms=0.1,
    )
    assert resumed.last_updated_step.tolist() == [[9, 9, 10]]


def test_rejects_time_step_change_for_existing_state():
    engine = ActiveEventLIF()
    state = engine.initial_state(1, 2)
    state, _ = engine.step_events(
        torch.empty((0, 2), dtype=torch.int64),
        torch.empty((0,), dtype=torch.float32),
        state,
        step_index=0,
        dt_ms=0.1,
    )
    with pytest.raises(ValueError, match="dt_ms cannot change"):
        engine.step_events(
            torch.empty((0, 2), dtype=torch.int64),
            torch.empty((0,), dtype=torch.float32),
            state,
            step_index=1,
            dt_ms=0.2,
        )


def test_rejects_invalid_event_contracts():
    engine = ActiveEventLIF()
    state = engine.initial_state(1, 2)
    with pytest.raises(ValueError, match="shape"):
        engine.step_events(
            torch.tensor([0, 1]),
            torch.tensor([1.0]),
            state,
            step_index=0,
            dt_ms=0.1,
        )
    with pytest.raises(ValueError, match="outside"):
        engine.step_events(
            torch.tensor([[0, 2]], dtype=torch.int64),
            torch.tensor([1.0]),
            state,
            step_index=0,
            dt_ms=0.1,
        )
    with pytest.raises(ValueError, match="monotonically"):
        engine.step_events(
            torch.empty((0, 2), dtype=torch.int64),
            torch.empty((0,)),
            state,
            step_index=-1,
            dt_ms=0.1,
        )



def test_event_step_validates_only_selected_numeric_state():
    engine = ActiveEventLIF()
    state = engine.initial_state(1, 4)
    state.voltage_mV[0, 0] = float("nan")  # inactive and intentionally untouched

    state, output = engine.step_events(
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([100.0]),
        state,
        step_index=0,
        dt_ms=0.1,
    )
    assert output.event_indices.tolist() == [[0, 1]]
    assert torch.isnan(state.voltage_mV[0, 0])

    with pytest.raises(ValueError, match="selected voltage state must be finite"):
        engine.step_events(
            torch.tensor([[0, 0]], dtype=torch.int64),
            torch.tensor([100.0]),
            state,
            step_index=1,
            dt_ms=0.1,
        )


def test_event_step_rejects_non_contiguous_state_storage():
    engine = ActiveEventLIF()
    state = engine.initial_state(2, 8)
    state.voltage_mV = state.voltage_mV[:, ::2]
    state.refractory_remaining_ms = state.refractory_remaining_ms[:, ::2]
    state.last_updated_step = state.last_updated_step[:, ::2]

    with pytest.raises(ValueError, match="must be contiguous"):
        engine.step_events(
            torch.tensor([[0, 1]], dtype=torch.int64),
            torch.tensor([100.0]),
            state,
            step_index=0,
            dt_ms=0.1,
        )
