import pytest
import torch
from perception.thalamus_gate import ThalamusAttentionGate


def make_inputs():
    gen = torch.Generator().manual_seed(42)
    return tuple(torch.randn(2, 8, generator=gen) for _ in range(3))


def test_invalid_modalities_receive_zero_weight():
    gate = ThalamusAttentionGate(8)
    s, c, a = make_inputs()
    mask = torch.tensor([[True, False, True], [False, True, False]])
    fused, weights, surprise = gate(s, c, a, modality_mask=mask)
    assert fused.shape == (2, 8)
    assert torch.equal(weights[~mask], torch.zeros_like(weights[~mask]))
    assert torch.allclose(weights.sum(-1), torch.ones(2))
    assert surprise == 1.0


def test_invalid_embedding_cannot_change_fused_result():
    gate = ThalamusAttentionGate(8)
    s, c, a = make_inputs()
    mask = torch.tensor([[True, False, True], [True, True, True]])
    first, first_weights, _ = gate(s, c, a, modality_mask=mask)
    second, second_weights, _ = gate(s, c + 1000.0, a, modality_mask=mask)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first_weights[0], second_weights[0])


def test_rejects_batch_item_without_any_valid_modality():
    gate = ThalamusAttentionGate(8)
    s, c, a = make_inputs()
    mask = torch.tensor([[True, False, True], [False, False, False]])
    with pytest.raises(ValueError, match="at least one valid modality"):
        gate(s, c, a, modality_mask=mask)


def test_rejects_bad_mask_and_previous_state_shapes():
    gate = ThalamusAttentionGate(8)
    s, c, a = make_inputs()
    with pytest.raises(ValueError, match="shape"):
        gate(s, c, a, modality_mask=torch.ones(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="prev_state"):
        gate(s, c, a, prev_state=torch.zeros(2, 7))


def test_default_assumes_all_modalities_valid():
    gate = ThalamusAttentionGate(8)
    s, c, a = make_inputs()
    _, weights, _ = gate(s, c, a)
    assert torch.all(weights > 0)
    assert torch.allclose(weights.sum(-1), torch.ones(2))
