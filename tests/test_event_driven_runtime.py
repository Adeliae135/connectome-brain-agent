import pytest
import torch
from core.event_driven_runtime import ActiveEventProjector, SparseEventQueue
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector


def graph():
    return SparseConnectivity(
        torch.tensor([2, 0, 1, 0, 2, 1], dtype=torch.int64),
        torch.tensor([0, 1, 2, 2, 1, 0], dtype=torch.int64),
        torch.tensor([0.7, 0.2, 0.4, 0.3, 0.5, 0.6]),
        torch.tensor([True, False, False, True, False, True]),
        3, 3)


def test_active_projection_matches_dense_reference():
    g = graph()
    spikes = torch.tensor([[True, False, True], [False, True, False]])
    reference = SparseEventProjector(g).project(spikes)
    indices = torch.nonzero(spikes, as_tuple=False).to(torch.int64)
    sparse = ActiveEventProjector(g).project(indices, batch_size=2)
    exc, inh = sparse.to_dense()
    assert torch.equal(exc, reference.excitatory_nS)
    assert torch.equal(inh, reference.inhibitory_nS)
    assert sparse.event_count == 6


def test_projection_visits_only_active_sources_outgoing_edges():
    result = ActiveEventProjector(graph()).project(
        torch.tensor([[0, 0]], dtype=torch.int64), batch_size=1)
    assert result.event_count == 2
    assert result.post_indices.tolist() == [1, 2]
    assert result.weights_nS.tolist() == pytest.approx([0.2, 0.3])


def test_batch_specific_weights_are_selected_per_event():
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                            [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]])
    result = ActiveEventProjector(graph()).project(
        torch.tensor([[0, 0], [1, 0]], dtype=torch.int64),
        batch_size=2, weights_nS=weights)
    assert result.weights_nS.tolist() == pytest.approx([0.2, 0.4, 0.5, 0.3])


def test_empty_events_and_empty_graph():
    projector = ActiveEventProjector(graph())
    empty = projector.project(torch.empty((0, 2), dtype=torch.int64), batch_size=2)
    assert empty.event_count == 0
    assert empty.to_dense()[0].shape == (2, 3)
    no_edges = SparseConnectivity(torch.empty(0, dtype=torch.int64),
        torch.empty(0, dtype=torch.int64), torch.empty(0),
        torch.empty(0, dtype=torch.bool), 2, 2)
    result = ActiveEventProjector(no_edges).project(
        torch.tensor([[0, 1]], dtype=torch.int64), batch_size=1)
    assert result.event_count == 0


def test_queue_respects_delay_and_insertion_order():
    projector = ActiveEventProjector(graph())
    first = projector.project(torch.tensor([[0, 0]], dtype=torch.int64), batch_size=1)
    second = projector.project(torch.tensor([[0, 2]], dtype=torch.int64), batch_size=1)
    queue = SparseEventQueue()
    assert queue.schedule(first, current_step=4, delay_steps=1) == 5
    assert queue.schedule(second, current_step=4, delay_steps=2) == 6
    assert queue.pop_due(step=4) == ()
    delivered_first = queue.pop_due(step=5)
    delivered_second = queue.pop_due(step=6)
    assert len(delivered_first) == 1 and delivered_first[0] is first
    assert len(delivered_second) == 1 and delivered_second[0] is second
    assert queue.pending_event_batches == 0


def test_queue_rejects_missed_delivery_and_time_reversal():
    queue = SparseEventQueue()
    empty = ActiveEventProjector(graph()).empty(batch_size=1)
    queue.schedule(empty, current_step=0)
    with pytest.raises(ValueError, match="earlier step"):
        queue.pop_due(step=2)
    queue.pop_due(step=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        queue.pop_due(step=1)


def test_projector_validates_event_indices():
    projector = ActiveEventProjector(graph())
    with pytest.raises(ValueError, match="shape"):
        projector.project(torch.zeros((2, 3), dtype=torch.int64), batch_size=1)
    with pytest.raises(ValueError, match="outside population"):
        projector.project(torch.tensor([[0, 3]], dtype=torch.int64), batch_size=1)
    with pytest.raises(TypeError, match="int64"):
        projector.project(torch.tensor([[0.0, 1.0]]), batch_size=1)



def test_projection_validates_only_selected_plastic_weights():
    g = graph()
    projector = ActiveEventProjector(g)
    # Edges 0 and 4 belong to presynaptic neuron 2 and are inactive here.
    # An unrelated invalid plastic weight must not force an O(E) scan/failure.
    weights = g.weights_nS.clone()
    weights[0] = float("nan")
    result = projector.project(
        torch.tensor([[0, 0]], dtype=torch.int64),
        batch_size=1,
        weights_nS=weights,
    )
    assert result.weights_nS.tolist() == pytest.approx([0.2, 0.3])


def test_projection_rejects_invalid_weight_on_an_active_edge():
    g = graph()
    weights = g.weights_nS.clone()
    weights[1] = float("nan")  # presynaptic neuron 0 -> active edge
    with pytest.raises(ValueError, match="active event weights"):
        ActiveEventProjector(g).project(
            torch.tensor([[0, 0]], dtype=torch.int64),
            batch_size=1,
            weights_nS=weights,
        )
