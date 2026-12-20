import pytest
import torch

from perception.thalamus_gate import ThalamusAttentionGate


def test_invalid_sensor_modalities_are_masked_before_attention():
    torch.manual_seed(5)
    gate = ThalamusAttentionGate(hidden_dim=8)
    screen = torch.randn(1, 8)
    camera = torch.randn(1, 8)
    audio = torch.randn(1, 8)
    mask = torch.tensor([[True, False, True]])

    fused_a, weights_a, _ = gate(
        screen, camera, audio, modality_mask=mask,
    )
    fused_b, weights_b, _ = gate(
        screen, torch.randn_like(camera) * 1000.0, audio, modality_mask=mask,
    )

    assert torch.allclose(fused_a, fused_b)
    assert torch.allclose(weights_a, weights_b)
    assert torch.equal(weights_a[:, 1], torch.zeros(1))


def test_legacy_three_sensor_attention_api_remains_compatible():
    gate = ThalamusAttentionGate(hidden_dim=8)
    embeddings = torch.randn(2, 8)
    fused, weights, _ = gate(embeddings, embeddings, embeddings)
    assert fused.shape == (2, 8)
    assert weights.shape == (2, 3)


def test_sensor_gate_rejects_empty_modality_mask():
    gate = ThalamusAttentionGate(hidden_dim=8)
    zeros = torch.zeros(1, 8)
    with pytest.raises(ValueError, match="at least one valid modality"):
        gate(
            zeros, zeros, zeros,
            modality_mask=torch.zeros(1, 3, dtype=torch.bool),
        )
