import pytest
import torch

from core.cortical_memory_attention import CorticalMemoryAttention
from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    HippocampalCorticalConsolidator,
)


def make_state(batch=2, hidden=8):
    return HippocampalCorticalConsolidator().initial_state(batch, hidden)


def test_empty_memory_preserves_query():
    module = CorticalMemoryAttention(8)
    query = torch.randn(2, 8)
    output = module(query, make_state())
    assert torch.equal(output.fused, query)
    assert torch.equal(output.recalled, torch.zeros_like(query))
    assert torch.allclose(output.gate, torch.full((2, 1), 0.05), atol=1e-6)


def test_recalled_context_is_gated_and_norm_bounded():
    module = CorticalMemoryAttention(8, initial_gate=0.1, max_context_ratio=0.5)
    query = torch.ones(2, 8)
    state = make_state()
    state = CorticalAssociativeMemoryState(
        slow_weights=torch.full((2, 8, 8), 100.0),
        consolidation_counts=state.consolidation_counts,
    )
    output = module(query, state)
    delta = output.fused - query
    bounded = output.recalled * output.context_scale
    assert torch.all(output.gate > 0)
    assert torch.all(torch.linalg.vector_norm(output.recalled, dim=-1) > 0)
    assert torch.all(
        torch.linalg.vector_norm(bounded, dim=-1)
        <= torch.linalg.vector_norm(query, dim=-1) * 0.5 + 1e-5
    )
    assert torch.allclose(
        torch.linalg.vector_norm(delta, dim=-1),
        torch.linalg.vector_norm(bounded, dim=-1) * output.gate.squeeze(-1),
        atol=1e-4,
    )


def test_attention_rejects_incompatible_memory_shape():
    module = CorticalMemoryAttention(8)
    with pytest.raises(ValueError, match="batch sizes"):
        module(torch.randn(2, 8), make_state(batch=1))


def test_attention_rejects_hidden_dimension_mismatch():
    module = CorticalMemoryAttention(8)
    with pytest.raises(ValueError, match="hidden dimension"):
        module(torch.randn(2, 8), make_state(hidden=4))


def test_gate_parameters_receive_gradients():
    module = CorticalMemoryAttention(8)
    query = torch.randn(2, 8, requires_grad=True)
    state = CorticalAssociativeMemoryState(
        slow_weights=torch.eye(8).unsqueeze(0).repeat(2, 1, 1),
        consolidation_counts=torch.zeros(2, dtype=torch.int64),
    )
    output = module(query, state)
    output.fused.square().mean().backward()
    assert query.grad is not None
    assert module.gate_network[-1].bias.grad is not None
