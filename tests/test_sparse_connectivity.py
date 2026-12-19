import pytest
import torch

from core.sparse_connectivity import SparseConnectivity, SparseEventProjector


def make_graph():
    return SparseConnectivity(
        pre_indices=torch.tensor([0, 1, 0, 2], dtype=torch.int64),
        post_indices=torch.tensor([1, 1, 2, 0], dtype=torch.int64),
        weights_nS=torch.tensor([0.5, 1.0, 0.25, 0.75]),
        is_inhibitory=torch.tensor([False, True, False, True]),
        n_pre=3,
        n_post=3,
    )


def test_projects_spikes_to_excitatory_and_inhibitory_channels():
    events = SparseEventProjector(make_graph()).project(
        torch.tensor([[True, True, False], [False, False, True]])
    )
    assert torch.equal(events.excitatory_nS, torch.tensor([[0.0, 0.5, 0.25], [0.0, 0.0, 0.0]]))
    assert torch.equal(events.inhibitory_nS, torch.tensor([[0.0, 1.0, 0.0], [0.75, 0.0, 0.0]]))


def test_duplicate_edges_accumulate_on_same_target():
    graph = SparseConnectivity(
        pre_indices=torch.tensor([0, 1, 2]),
        post_indices=torch.tensor([0, 0, 0]),
        weights_nS=torch.tensor([0.1, 0.2, 0.3]),
        is_inhibitory=torch.tensor([False, False, False]),
        n_pre=3,
        n_post=1,
    )
    events = SparseEventProjector(graph).project(torch.tensor([[True, True, True]]))
    assert events.excitatory_nS.item() == pytest.approx(0.6)


def test_batched_plastic_weights_are_used_without_mutating_graph():
    graph = make_graph()
    projector = SparseEventProjector(graph)
    weights = torch.tensor([[0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9]])
    events = projector.project(
        torch.tensor([[True, True, False], [True, False, True]]),
        weights_nS=weights,
    )
    assert torch.equal(events.excitatory_nS, torch.tensor([[0.0, 0.2, 0.4], [0.0, 0.6, 0.8]]))
    assert torch.equal(events.inhibitory_nS, torch.tensor([[0.0, 0.3, 0.0], [0.9, 0.0, 0.0]]))
    assert torch.equal(graph.weights_nS, torch.tensor([0.5, 1.0, 0.25, 0.75]))


def test_empty_connectivity_returns_zero_events():
    graph = SparseConnectivity(
        pre_indices=torch.empty(0, dtype=torch.int64),
        post_indices=torch.empty(0, dtype=torch.int64),
        weights_nS=torch.empty(0),
        is_inhibitory=torch.empty(0, dtype=torch.bool),
        n_pre=2,
        n_post=3,
    )
    events = SparseEventProjector(graph).project(torch.zeros((4, 2), dtype=torch.bool))
    assert events.excitatory_nS.shape == (4, 3)
    assert torch.count_nonzero(events.excitatory_nS) == 0
    assert torch.count_nonzero(events.inhibitory_nS) == 0


def test_rejects_invalid_population_indices_and_weight_shapes():
    with pytest.raises(ValueError, match="outside population"):
        SparseConnectivity(
            pre_indices=torch.tensor([2]),
            post_indices=torch.tensor([0]),
            weights_nS=torch.tensor([0.1]),
            is_inhibitory=torch.tensor([False]),
            n_pre=2,
            n_post=1,
        )
    projector = SparseEventProjector(make_graph())
    with pytest.raises(ValueError, match="batched weights"):
        projector.project(torch.zeros((2, 3), dtype=torch.bool), weights_nS=torch.ones((2, 3)))
