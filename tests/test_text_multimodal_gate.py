import torch

from perception.thalamus_gate import ThalamusAttentionGate


def test_text_only_attention_excludes_missing_sensor_modalities():
    torch.manual_seed(5)
    gate = ThalamusAttentionGate(hidden_dim=8)
    zeros = torch.zeros(1, 8)
    text = torch.randn(1, 8)
    mask = torch.tensor([[False, False, False, True]])
    fused, weights, surprise = gate(
        zeros, zeros, zeros, modality_mask=mask, text_emb=text,
    )

    assert fused.shape == (1, 8)
    assert torch.equal(weights[:, :3], torch.zeros(1, 3))
    assert torch.equal(weights[:, 3], torch.ones(1))
    assert surprise == 1.0


def test_four_way_attention_masks_invalid_sensor_without_affecting_text():
    torch.manual_seed(8)
    gate = ThalamusAttentionGate(hidden_dim=8)
    screen = torch.randn(2, 8)
    camera = torch.randn(2, 8)
    audio = torch.randn(2, 8)
    text = torch.randn(2, 8)
    mask = torch.tensor([
        [True, False, True, True],
        [False, True, False, True],
    ])
    fused, weights, _ = gate(
        screen, camera, audio, modality_mask=mask, text_emb=text,
    )

    assert fused.shape == (2, 8)
    assert weights.shape == (2, 4)
    assert torch.equal(weights[0, 1], torch.tensor(0.0))
    assert torch.equal(weights[1, 0], torch.tensor(0.0))
    assert torch.equal(weights[1, 2], torch.tensor(0.0))
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2))


def test_legacy_three_sensor_attention_api_remains_compatible():
    gate = ThalamusAttentionGate(hidden_dim=8)
    embeddings = torch.randn(2, 8)
    fused, weights, _ = gate(embeddings, embeddings, embeddings)
    assert fused.shape == (2, 8)
    assert weights.shape == (2, 3)


def test_text_attention_rejects_empty_modality_mask():
    gate = ThalamusAttentionGate(hidden_dim=8)
    zeros = torch.zeros(1, 8)
    with torch.testing.assertRaisesRegex(ValueError, "at least one valid modality"):
        gate(
            zeros, zeros, zeros,
            modality_mask=torch.zeros(1, 4, dtype=torch.bool),
            text_emb=zeros,
        )
