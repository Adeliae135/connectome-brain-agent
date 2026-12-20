import pytest
import torch

from core.cortical_memory_retrieval import retrieve_cortical_memory


def test_empty_memory_returns_zero_context_and_maximum_uncertainty():
    query = torch.randn(2, 4)
    empty = torch.empty(2, 0, 4)
    result = retrieve_cortical_memory(query, empty, empty, ())

    assert torch.equal(result.context, torch.zeros_like(query))
    assert result.slot_ids == ((), ())
    assert torch.equal(result.accepted, torch.zeros(2, 1, dtype=torch.bool))
    assert torch.equal(result.confidence, torch.zeros(2, 1))
    assert torch.equal(result.uncertainty, torch.ones(2, 1))


def test_relevant_single_association_is_retrieved_with_provenance():
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    keys = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    values = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    result = retrieve_cortical_memory(query, keys, values, ("episode:42",))

    assert result.accepted.item()
    assert result.slot_ids == (("episode:42",),)
    assert torch.allclose(result.context, values[:, 0, :])
    assert result.confidence.item() > 0.99
    assert result.uncertainty.item() < 0.01
    assert result.conflict.item() == 0.0


def test_unrelated_memory_is_rejected_instead_of_always_injected():
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    keys = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    values = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]])
    result = retrieve_cortical_memory(query, keys, values, ("unrelated",))

    assert not result.accepted.item()
    assert torch.equal(result.context, torch.zeros_like(query))
    assert result.slot_ids == ((),)
    assert result.confidence.item() == 0.0


def test_conflicting_values_are_rejected():
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    keys = torch.tensor([[
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]])
    values = torch.tensor([[
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
    ]])
    result = retrieve_cortical_memory(
        query, keys, values, ("claim:a", "claim:b"),
        top_k=2, max_conflict=0.25,
    )

    assert result.conflict.item() > 0.99
    assert not result.accepted.item()
    assert torch.equal(result.context, torch.zeros_like(query))
    assert result.confidence.item() == 0.0


def test_consistent_multiple_values_are_combined():
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    keys = torch.tensor([[
        [1.0, 0.0, 0.0, 0.0],
        [0.99, 0.01, 0.0, 0.0],
    ]])
    values = torch.tensor([[
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.0],
    ]])
    result = retrieve_cortical_memory(
        query, keys, values, ("episode:a", "episode:b"), top_k=2,
    )

    assert result.accepted.item()
    assert set(result.slot_ids[0]) == {"episode:a", "episode:b"}
    assert result.conflict.item() < 0.1
    assert torch.isfinite(result.context).all()


@pytest.mark.parametrize("kwargs", [
    {"top_k": 0},
    {"top_k": True},
    {"min_similarity": -0.1},
    {"max_conflict": 1.1},
    {"temperature": 0.0},
])
def test_invalid_retrieval_configuration_is_rejected(kwargs):
    query = torch.randn(1, 4)
    keys = torch.randn(1, 1, 4)
    values = torch.randn(1, 1, 4)
    with pytest.raises(ValueError):
        retrieve_cortical_memory(query, keys, values, ("x",), **kwargs)


def test_duplicate_slot_ids_are_rejected():
    query = torch.randn(1, 4)
    memory = torch.randn(1, 2, 4)
    with pytest.raises(ValueError, match="uniquely"):
        retrieve_cortical_memory(query, memory, memory, ("same", "same"))
