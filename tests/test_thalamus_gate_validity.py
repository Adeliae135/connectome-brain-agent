import pytest
import torch
from perception.thalamus_gate import ThalamusAttentionGate


def test_invalid_modalities_receive_no_attention_weight():
    gate = ThalamusAttentionGate(8)
    inputs = [torch.randn(3, 8) for _ in range(3)]
    mask = torch.tensor([[True, False, True], [False, True, False], [True, True, True]])
    fused, weights, surprise = gate(*inputs, modality_mask=mask)
    assert fused.shape == (3, 8) and surprise == 1.0
    assert torch.equal(weights[~mask], torch.zeros_like(weights[~mask]))
    assert torch.allclose(weights.sum(-1), torch.ones(3))


def test_gate_rejects_empty_or_malformed_validity_rows():
    gate = ThalamusAttentionGate(8)
    inputs = [torch.randn(2, 8) for _ in range(3)]
    with pytest.raises(ValueError, match="at least one"):
        gate(*inputs, modality_mask=torch.tensor([[True, False, False], [False, False, False]]))
    with pytest.raises(ValueError, match="shape"):
        gate(*inputs, modality_mask=torch.ones(2, 2, dtype=torch.bool))


def test_surprise_preserves_scalar_contract_and_checks_previous_state():
    gate = ThalamusAttentionGate(8)
    inputs = [torch.randn(2, 8) for _ in range(3)]
    fused, _, surprise = gate(*inputs, prev_state=torch.zeros(2, 8))
    assert isinstance(surprise, float)
    assert surprise == pytest.approx(torch.linalg.vector_norm(fused, dim=-1).mean().item())
    with pytest.raises(ValueError, match="prev_state"):
        gate(*inputs, prev_state=torch.zeros(2, 7))
