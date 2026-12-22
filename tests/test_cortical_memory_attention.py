import pytest
import torch

from core.brain_model import HemisphericDualCortex
from core.cortical_memory_attention import CorticalMemoryAttention
from core.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState


def make_empty(batch=2, hidden=8):
    return CorticalAssociativeMemoryState(
        torch.empty(0, batch, hidden),
        torch.empty(0, batch, hidden),
        (),
        (),
    )


def make_memory(batch=2, hidden=8):
    keys = torch.ones(1, batch, hidden)
    values = torch.full((1, batch, hidden), 10.0)
    return CorticalAssociativeMemoryState(keys, values, ("trace:0",), ("test",))


def test_empty_memory_is_exact_identity():
    module = CorticalMemoryAttention(8)
    query = torch.randn(2, 8)
    result = module(query, make_empty())
    assert torch.equal(result.fused, query)
    assert torch.equal(result.recalled, torch.zeros_like(query))
    assert torch.allclose(result.gate, torch.full((2, 1), 0.05), atol=1e-6)
    assert not result.retrieval.accepted.any()
    assert module.last_retrieval is not None
    assert not module.last_retrieval.context.requires_grad


def test_recalled_context_is_norm_bounded_and_gated():
    module = CorticalMemoryAttention(8, initial_gate=0.1, max_context_ratio=0.5)
    query = torch.ones(2, 8)
    result = module(query, make_memory())
    bounded = result.recalled * result.context_scale
    assert result.retrieval.accepted.all()
    assert torch.all(result.gate > 0)
    assert torch.all(
        torch.linalg.vector_norm(bounded, dim=-1)
        <= torch.linalg.vector_norm(query, dim=-1) * 0.5 + 1e-5
    )
    assert torch.allclose(
        torch.linalg.vector_norm(result.fused - query, dim=-1),
        torch.linalg.vector_norm(bounded, dim=-1) * result.gate.squeeze(-1),
        atol=1e-5,
    )


def test_gate_and_query_receive_gradients():
    module = CorticalMemoryAttention(8)
    query = torch.ones(2, 8, requires_grad=True)
    result = module(query, make_memory())
    result.fused.square().mean().backward()
    assert result.retrieval.accepted.all()
    assert query.grad is not None
    assert module.gate_network[-1].bias.grad is not None
    assert module.last_retrieval is not None
    assert not module.last_retrieval.context.requires_grad


def test_attention_rejects_incompatible_memory():
    module = CorticalMemoryAttention(8)
    with pytest.raises(ValueError, match="batch sizes"):
        module(torch.randn(2, 8), make_empty(batch=1))
    with pytest.raises(ValueError, match="hidden dimension"):
        module(torch.randn(2, 8), make_empty(hidden=4))


def test_memory_attention_is_wired_into_cortical_forward():
    torch.manual_seed(121)
    cortex = HemisphericDualCortex(
        hidden_dim=8,
        num_experts=4,
        hcp_adj=torch.eye(4),
        h01_mask=torch.ones(8, 8),
        top_k=2,
    ).eval()
    query = torch.randn(2, 8)
    state = cortex.initial_state(2)
    focus = torch.ones(2, 1)
    explore = torch.zeros(2, 1)
    matching_memory = CorticalAssociativeMemoryState(
        keys=query.unsqueeze(0),
        values=torch.full((1, 2, 8), 10.0),
        trace_ids=("trace:matching",),
        provenance=("test:matching",),
    )

    baseline, _ = cortex(
        query, 0.2, focus, explore, state=state,
        update_state=False, return_state=True,
    )
    attended, _ = cortex(
        query, 0.2, focus, explore, state=state,
        update_state=False, return_state=True,
        associative_memory_state=matching_memory,
    )
    assert attended.shape == baseline.shape
    assert torch.isfinite(attended).all()
    assert not torch.equal(attended, baseline)
    retrieval = cortex.memory_attention.last_retrieval
    assert retrieval is not None
    assert retrieval.accepted.all()
    assert not retrieval.context.requires_grad


def test_conflicting_memory_is_not_injected_by_cortical_attention():
    module = CorticalMemoryAttention(
        3, top_k=2, min_similarity=0.2, max_conflict=0.25,
    )
    query = torch.tensor([[1.0, 0.0, 0.0]])
    conflicting = CorticalAssociativeMemoryState(
        keys=torch.tensor([
            [[1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
        ]),
        values=torch.tensor([
            [[0.0, 1.0, 0.0]],
            [[0.0, -1.0, 0.0]],
        ]),
        trace_ids=("positive", "negative"),
        provenance=("source:positive", "source:negative"),
    )

    result = module(query, conflicting)

    assert not result.retrieval.accepted.item()
    assert result.retrieval.conflict.item() > 0.99
    assert torch.equal(result.recalled, torch.zeros_like(query))
    assert torch.equal(result.fused, query)
