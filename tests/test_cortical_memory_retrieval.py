import pytest
import torch

from core.cortical_memory_attention import CorticalMemoryAttention
from core.cortical_memory_retrieval import retrieve_cortical_memory
from core.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState


def make_memory(keys, values, trace_ids=None):
    keys = torch.as_tensor(keys, dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32)
    if keys.ndim == 2:
        keys = keys.unsqueeze(1)
        values = values.unsqueeze(1)
    ids = tuple(trace_ids or (f"trace:{index}" for index in range(keys.shape[0])))
    return CorticalAssociativeMemoryState(
        keys=keys,
        values=values,
        trace_ids=ids,
        provenance=tuple(f"source:{item}" for item in ids),
    )


def test_empty_memory_returns_zero_context_and_attention_is_exact_identity():
    module = CorticalMemoryAttention(3)
    memory = CorticalAssociativeMemoryState(
        keys=torch.empty(0, 2, 3),
        values=torch.empty(0, 2, 3),
        trace_ids=(),
        provenance=(),
    )
    query = torch.randn(2, 3)

    output = module(query, memory)

    assert torch.equal(output.fused, query)
    assert torch.equal(output.recalled, torch.zeros_like(query))
    assert torch.equal(output.retrieval.confidence, torch.zeros(2, 1))
    assert torch.equal(output.retrieval.uncertainty, torch.ones(2, 1))
    assert not output.retrieval.accepted.any()
    assert module.last_retrieval is not None
    assert not module.last_retrieval.context.requires_grad


def test_irrelevant_memory_is_rejected_instead_of_injected():
    memory = make_memory(
        keys=[[[0.0, 1.0, 0.0]]],
        values=[[[0.0, 0.0, 1.0]]],
        trace_ids=("unrelated",),
    )
    query = torch.tensor([[1.0, 0.0, 0.0]])
    module = CorticalMemoryAttention(3)

    output = module(query, memory)

    assert not output.retrieval.accepted.item()
    assert output.retrieval.trace_ids == ((),)
    assert torch.equal(output.recalled, torch.zeros_like(query))
    assert torch.equal(output.fused, query)
    assert output.retrieval.confidence.item() == 0.0


def test_relevant_single_association_is_retrieved_with_trace_identity():
    memory = make_memory(
        keys=[[[1.0, 0.0, 0.0]]],
        values=[[[0.0, 1.0, 0.0]]],
        trace_ids=("episode:42",),
    )
    query = torch.tensor([[1.0, 0.0, 0.0]])

    result = retrieve_cortical_memory(query, memory)

    assert result.accepted.item()
    assert result.trace_ids == (("episode:42",),)
    assert torch.allclose(result.context, torch.tensor([[0.0, 1.0, 0.0]]))
    assert result.confidence.item() > 0.99
    assert result.uncertainty.item() < 0.01
    assert result.conflict.item() == 0.0


def test_conflicting_retrieved_values_are_rejected():
    memory = make_memory(
        keys=[
            [[1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
        ],
        values=[
            [[0.0, 1.0, 0.0]],
            [[0.0, -1.0, 0.0]],
        ],
        trace_ids=("claim:a", "claim:b"),
    )
    query = torch.tensor([[1.0, 0.0, 0.0]])

    result = retrieve_cortical_memory(
        query, memory, top_k=2, max_conflict=0.25
    )

    assert result.conflict.item() > 0.99
    assert not result.accepted.item()
    assert torch.equal(result.context, torch.zeros_like(query))
    assert result.confidence.item() == 0.0
    assert set(result.trace_ids[0]) == {"claim:a", "claim:b"}


def test_consistent_retrieved_values_are_combined():
    memory = make_memory(
        keys=[
            [[1.0, 0.0, 0.0]],
            [[0.99, 0.01, 0.0]],
        ],
        values=[
            [[0.0, 1.0, 0.0]],
            [[0.0, 0.99, 0.1]],
        ],
        trace_ids=("episode:a", "episode:b"),
    )
    query = torch.tensor([[1.0, 0.0, 0.0]])

    result = retrieve_cortical_memory(query, memory, top_k=2)

    assert result.accepted.item()
    assert set(result.trace_ids[0]) == {"episode:a", "episode:b"}
    assert result.conflict.item() < 0.1
    assert torch.isfinite(result.context).all()


def test_retrieval_isolated_per_batch_and_reports_per_stream_trace_ids():
    keys = torch.tensor([
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    ])
    values = torch.tensor([
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ])
    memory = make_memory(keys, values, ("slot:a", "slot:b"))
    query = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    result = retrieve_cortical_memory(query, memory, top_k=1)

    assert result.trace_ids == (("slot:a",), ("slot:b",))
    assert torch.allclose(result.context[0], torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(result.context[1], torch.tensor([0.0, 0.0, 1.0]))


def test_attention_gate_receives_gradients_but_diagnostics_are_detached():
    memory = make_memory(
        keys=[[[1.0, 0.0, 0.0]]],
        values=[[[0.0, 1.0, 0.0]]],
        trace_ids=("trainable",),
    )
    query = torch.tensor([[1.0, 0.1, 0.0]], requires_grad=True)
    module = CorticalMemoryAttention(3)

    output = module(query, memory)
    output.fused.square().mean().backward()

    assert query.grad is not None
    assert module.gate_network[-1].bias.grad is not None
    assert module.last_retrieval is not None
    assert not module.last_retrieval.context.requires_grad
    assert output.retrieval.context.requires_grad


@pytest.mark.parametrize("kwargs", [
    {"top_k": 0},
    {"top_k": True},
    {"min_similarity": -0.1},
    {"min_similarity": 1.1},
    {"max_conflict": -0.1},
    {"max_conflict": 1.1},
    {"temperature": 0.0},
    {"temperature": float("inf")},
])
def test_invalid_retrieval_configuration_is_rejected(kwargs):
    memory = make_memory(
        keys=[[[1.0, 0.0, 0.0]]],
        values=[[[0.0, 1.0, 0.0]]],
    )
    with pytest.raises(ValueError):
        retrieve_cortical_memory(torch.ones(1, 3), memory, **kwargs)


def test_retrieval_rejects_non_finite_query_and_batch_mismatch():
    memory = make_memory(
        keys=[[[1.0, 0.0, 0.0]]],
        values=[[[0.0, 1.0, 0.0]]],
    )
    with pytest.raises(ValueError, match="finite"):
        retrieve_cortical_memory(torch.tensor([[float("nan"), 0.0, 0.0]]), memory)
    with pytest.raises(ValueError, match="shape"):
        retrieve_cortical_memory(torch.ones(2, 3), memory)


def test_attention_rejects_invalid_memory_state_type():
    module = CorticalMemoryAttention(3)
    with pytest.raises(TypeError, match="CorticalAssociativeMemoryState"):
        module(torch.ones(1, 3), object())
