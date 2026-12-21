import torch
import pytest

from perception.cross_modal_association import (
    CrossModalAssociativeEncoder,
    build_cross_modal_pairs,
    cross_modal_retrieval_accuracy,
    symmetric_association_loss,
)


def _session(offset=0):
    return {
        "visual_embeddings": torch.randn(4, 6),
        "audio_embeddings": torch.randn(4, 9),
        "visual_timestamps_ns": torch.tensor([0, 100, 200, 300]) + offset,
        "audio_timestamps_ns": torch.tensor([5, 105, 205, 305]) + offset,
    }


def test_timestamp_matching_is_one_to_one_and_session_local():
    batch = build_cross_modal_pairs(
        {"session-a": _session(), "session-b": _session(1000)},
        tolerance_ns=10,
    )
    assert batch.visual.shape == (8, 6)
    assert batch.audio.shape == (8, 9)
    assert batch.session_ids.count("session-a") == 4
    assert batch.session_ids.count("session-b") == 4
    assert torch.all(batch.delta_ns == 5)


def test_uncertainty_widens_match_window_but_reduces_confidence():
    data = _session()
    data["audio_timestamps_ns"] = torch.tensor([20, 120, 220, 320])
    with pytest.raises(ValueError, match="no visual/audio pairs"):
        build_cross_modal_pairs({"s": data}, tolerance_ns=5)
    data["visual_uncertainty_ns"] = torch.full((4,), 10, dtype=torch.int64)
    data["audio_uncertainty_ns"] = torch.full((4,), 10, dtype=torch.int64)
    batch = build_cross_modal_pairs({"s": data}, tolerance_ns=5)
    assert batch.visual.shape[0] == 4
    assert torch.all(batch.confidence < 1)


def test_associative_encoder_maps_different_dimensions_to_shared_space():
    model = CrossModalAssociativeEncoder(visual_dim=6, audio_dim=9, shared_dim=5, hidden_dim=12)
    visual, audio = model(torch.randn(4, 6), torch.randn(4, 9))
    assert visual.shape == audio.shape == (4, 5)
    assert torch.allclose(visual.norm(dim=1), torch.ones(4), atol=1e-5)
    assert torch.allclose(audio.norm(dim=1), torch.ones(4), atol=1e-5)


def test_symmetric_infonce_is_finite_and_differentiable():
    visual = torch.nn.functional.normalize(torch.randn(8, 7), dim=1).requires_grad_()
    audio = torch.nn.functional.normalize(torch.randn(8, 7), dim=1).requires_grad_()
    loss = symmetric_association_loss(visual, audio, torch.ones(8))
    loss.backward()
    assert torch.isfinite(loss)
    assert visual.grad is not None and audio.grad is not None


def test_confidence_zero_pairs_do_not_contribute_and_batch_needs_negatives():
    visual = torch.eye(3)
    audio = torch.eye(3)
    loss = symmetric_association_loss(visual, audio, torch.tensor([1.0, 0.0, 0.0]))
    assert torch.isfinite(loss)
    with pytest.raises(ValueError, match="at least two pairs"):
        symmetric_association_loss(visual[:1], audio[:1])


def test_retrieval_accuracy_returns_both_directions():
    embeddings = torch.eye(4)
    assert cross_modal_retrieval_accuracy(embeddings, embeddings) == (1.0, 1.0)


def test_rejects_non_monotonic_timestamps():
    data = _session()
    data["visual_timestamps_ns"] = torch.tensor([0, 200, 100, 300])
    with pytest.raises(ValueError, match="monotonically"):
        build_cross_modal_pairs({"s": data}, tolerance_ns=10)
