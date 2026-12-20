import pytest
import torch

from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters
from core.event_driven_conductance_plasticity import EventDrivenConductancePlasticity
from core.event_driven_runtime import ActiveEventProjector
from core.sparse_connectivity import SparseConnectivity


def graph():
    return SparseConnectivity(
        pre_indices=torch.tensor([0, 0, 1, 2], dtype=torch.int64),
        post_indices=torch.tensor([1, 2, 0, 2], dtype=torch.int64),
        weights_nS=torch.tensor([0.12, 0.18, 0.22, 0.15], dtype=torch.float32),
        is_inhibitory=torch.tensor([False, False, True, False]),
        n_pre=3,
        n_post=3,
    )


def parameters():
    return ThreeFactorSTDPParameters(
        tau_plus_ms=12.0,
        tau_minus_ms=17.0,
        tau_eligibility_ms=80.0,
        a_plus=0.08,
        a_minus=0.06,
        learning_rate=0.4,
        weight_min=0.0,
        weight_max=1.0,
    )


def indices(spikes):
    batch, neuron = torch.nonzero(spikes, as_tuple=True)
    if batch.numel() == 0:
        return torch.empty((0, 2), dtype=torch.int64)
    return torch.stack((batch, neuron), dim=1).to(torch.int64)


def test_event_local_three_factor_matches_dense_reference():
    torch.manual_seed(7)
    topology = graph()
    config = parameters()
    sparse = EventDrivenConductancePlasticity(topology, config)
    dense = ThreeFactorSTDP(topology.pre_indices, topology.post_indices, config)
    sparse_state = sparse.initial_state(2)
    dense_state = dense.initial_state(
        2, topology.n_pre, topology.n_post,
        initial_weights=topology.weights_nS,
    )

    for step in range(18):
        pre = torch.rand((2, topology.n_pre)) < 0.28
        post = torch.rand((2, topology.n_post)) < 0.31
        modulator = torch.tensor([0.0, 0.0]) if step < 5 else torch.tensor(
            [0.7 if step in (5, 11, 17) else 0.0, -0.35 if step in (8, 14) else 0.0]
        )
        result = sparse.step(
            indices(pre), indices(post), sparse_state,
            step_index=step, dt_ms=0.25, modulator=modulator,
        )
        sparse_state = result.state
        dense_result = dense.step(
            pre, post, dense_state, dt_ms=0.25, modulator=modulator
        )
        dense_state = dense_result.state
        snapshot = sparse.materialize(sparse_state)

        assert torch.allclose(snapshot.pre_trace, dense_state.pre_trace, atol=2e-6, rtol=2e-5)
        assert torch.allclose(snapshot.post_trace, dense_state.post_trace, atol=2e-6, rtol=2e-5)
        assert torch.allclose(snapshot.eligibility, dense_state.eligibility, atol=2e-6, rtol=2e-5)
        assert torch.allclose(snapshot.weights_nS, dense_state.weights, atol=2e-6, rtol=2e-5)
        assert result.delta_weights_nS.numel() == result.touched_edge_indices.numel()


def test_delayed_modulator_updates_previously_eligible_edges_without_new_spikes():
    topology = graph()
    config = parameters()
    sparse = EventDrivenConductancePlasticity(topology, config)
    dense = ThreeFactorSTDP(topology.pre_indices, topology.post_indices, config)
    sparse_state = sparse.initial_state(1)
    dense_state = dense.initial_state(
        1, topology.n_pre, topology.n_post,
        initial_weights=topology.weights_nS,
    )

    pre = torch.tensor([[True, False, False]])
    post = torch.tensor([[False, True, False]])
    empty = torch.empty((0, 2), dtype=torch.int64)
    sparse_state = sparse.step(
        indices(pre), empty, sparse_state,
        step_index=0, dt_ms=0.5, modulator=0.0,
    ).state
    dense_state = dense.step(pre, torch.zeros_like(post), dense_state, dt_ms=0.5).state

    for step in (1, 2, 3):
        signal = 1.0 if step == 3 else 0.0
        post_event = indices(post) if step == 1 else empty
        sparse_result = sparse.step(
            empty, post_event, sparse_state, step_index=step,
            dt_ms=0.5, modulator=signal,
        )
        sparse_state = sparse_result.state
        dense_state = dense.step(
            torch.zeros_like(pre), post if step == 1 else torch.zeros_like(post),
            dense_state, dt_ms=0.5, modulator=signal,
        ).state

    snapshot = sparse.materialize(sparse_state)
    assert torch.allclose(snapshot.eligibility, dense_state.eligibility, atol=1e-6)
    assert torch.allclose(snapshot.weights_nS, dense_state.weights, atol=1e-6)
    assert snapshot.weights_nS[0, 0] > topology.weights_nS[0]


def test_sparse_updated_weights_feed_active_event_projector():
    topology = graph()
    rule = EventDrivenConductancePlasticity(topology, parameters())
    state = rule.initial_state(1)
    pre = torch.tensor([[True, False, False]])
    post = torch.tensor([[False, True, False]])
    empty = torch.empty((0, 2), dtype=torch.int64)
    state = rule.step(
        indices(pre), empty, state,
        step_index=0, dt_ms=1.0, modulator=0.0,
    ).state
    state = rule.step(
        empty, indices(post), state,
        step_index=1, dt_ms=1.0, modulator=1.0,
    ).state

    projector = ActiveEventProjector(topology)
    projected = projector.project(
        torch.tensor([[0, 0]], dtype=torch.int64),
        batch_size=1,
        weights_nS=state.weights_nS,
    )
    assert projected.weights_nS[0].item() == pytest.approx(state.weights_nS[0, 0].item())
    assert projected.weights_nS[0].item() > topology.weights_nS[0].item()


def test_sparse_plasticity_checkpoint_round_trip_preserves_dt_and_state():
    topology = graph()
    rule = EventDrivenConductancePlasticity(topology, parameters())
    state = rule.initial_state(1)
    pre = torch.tensor([[True, False, False]])
    post = torch.tensor([[False, True, False]])
    state = rule.step(
        indices(pre), indices(post), state,
        step_index=0, dt_ms=0.2, modulator=0.0,
    ).state
    restored = type(state).from_sections(
        state.to_sections(),
        expected_config_fingerprint=rule.config_fingerprint,
    )
    assert restored.dt_ms == pytest.approx(0.2)
    assert restored.logical_step == state.logical_step
    assert torch.equal(restored.weights_nS, state.weights_nS)
    assert torch.equal(restored.active_edge_indices, state.active_edge_indices)


def test_sparse_plasticity_rejects_timestep_change_and_bad_spike_indices():
    topology = graph()
    rule = EventDrivenConductancePlasticity(topology, parameters())
    state = rule.initial_state(1)
    empty = torch.empty((0, 2), dtype=torch.int64)
    state = rule.step(empty, empty, state, step_index=0, dt_ms=0.1).state
    with pytest.raises(ValueError, match="cannot change"):
        rule.step(empty, empty, state, step_index=1, dt_ms=0.2)
    with pytest.raises(ValueError, match="outside population"):
        rule.step(torch.tensor([[0, 4]], dtype=torch.int64), empty, state,
                  step_index=1, dt_ms=0.1)
