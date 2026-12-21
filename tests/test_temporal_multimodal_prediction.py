import torch

from perception.temporal_prediction import (
    TemporalEmbeddingPredictor,
    TemporalVisualPredictor,
    build_temporal_windows,
    split_session_ids,
)
from training.train_temporal_predictor import build_split_windows, load_embedding_sessions


def test_modality_agnostic_predictor_supports_audio_and_vision_latents():
    for model_type in (TemporalEmbeddingPredictor, TemporalVisualPredictor):
        model = model_type(embedding_dim=12, hidden_dim=20, horizon=3)
        output = model(torch.randn(2, 5, 12))
        assert output.shape == (2, 3, 12)


def test_train_validation_windows_never_share_sessions():
    sessions = {
        f"recording-{index}": torch.randn(30, 8)
        for index in range(6)
    }
    train, validation, train_ids, validation_ids = build_split_windows(
        sessions, context_length=4, horizon=2, stride=2,
        validation_fraction=0.33, seed=7,
    )
    assert set(train_ids).isdisjoint(validation_ids)
    assert set(train.session_ids).issubset(train_ids)
    assert set(validation.session_ids).issubset(validation_ids)


def test_session_window_builder_preserves_audio_segment_order():
    sequence = torch.arange(40, dtype=torch.float32).reshape(20, 2)
    batch = build_temporal_windows(
        {"audio-session": sequence}, context_length=3, horizon=2, stride=2
    )
    assert torch.equal(batch.contexts[0], sequence[:3])
    assert torch.equal(batch.targets[0], sequence[3:5])
    assert batch.session_ids[0] == "audio-session"


def test_load_embedding_sessions_accepts_tensor_files(tmp_path):
    torch.save(torch.randn(12, 5), tmp_path / "session-a.pt")
    torch.save({"embeddings": torch.randn(14, 5)}, tmp_path / "session-b.pt")
    loaded = load_embedding_sessions(tmp_path)
    assert set(loaded) == {"session-a", "session-b"}
    assert loaded["session-a"].shape == (12, 5)
