import numpy as np
import pytest
import torch

from perception import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.audio import AudioPreprocessor, AudioSensorEncoder, SelfSupervisedAudioEncoder, audio_reconstruction_loss


def test_preprocessor_downmixes_resamples_and_pads():
    samples = np.ones((400, 2), dtype=np.float32) * 0.25
    result = AudioPreprocessor(sample_rate_hz=16000, window_samples=1024)(
        samples, {"sample_rate_hz": 8000}
    )
    assert result.shape == (1, 1024)
    assert torch.allclose(result[:, :800], torch.full((1, 800), 0.25), atol=1e-5)
    assert torch.count_nonzero(result[:, 800:]) == 0


def test_preprocessor_validates_metadata_and_samples():
    processor = AudioPreprocessor(window_samples=512)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        processor(np.zeros(512, dtype=np.float32), {})
    with pytest.raises(ValueError, match="non-finite"):
        processor(np.array([float("nan")] * 512, dtype=np.float32), {"sample_rate_hz": 16000})
    with pytest.raises(ValueError, match="normalized"):
        processor(np.full(512, 2.0, dtype=np.float32), {"sample_rate_hz": 16000})


def test_encoder_forward_and_loss_backpropagate():
    model = SelfSupervisedAudioEncoder(embedding_dim=32, window_samples=1024)
    waveform = torch.randn(2, 1, 1024).clamp(-1, 1)
    output = model(waveform)
    assert output["embedding"].shape == (2, 32)
    assert output["reconstruction"].shape == waveform.shape
    loss = audio_reconstruction_loss(waveform, output)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encoder[0].weight.grad is not None


def test_sensor_encoder_uses_latest_valid_audio_packet():
    older = SensorPacket(
        SensorModality.MICROPHONE, 10, 1, "mic", SensorStatus.VALID,
        np.zeros(1024, dtype=np.float32), {"sample_rate_hz": 16000},
    )
    newer = SensorPacket(
        SensorModality.SYSTEM_AUDIO, 20, 2, "loopback", SensorStatus.VALID,
        np.full(1024, 0.1, dtype=np.float32), {"sample_rate_hz": 16000},
    )
    model = SelfSupervisedAudioEncoder(embedding_dim=16, window_samples=1024)
    encoder = AudioSensorEncoder(model, window_samples=1024)
    result = encoder.encode(SensorBatch((newer, older), timestamp_ns=21))
    assert result.audio is not None and result.audio.shape == (16,)
    assert result.source_sample_rate_hz == 16000
    assert result.source_sequences == (("system_audio", 2, "valid"), ("microphone", 1, "valid"))


def test_missing_audio_is_not_replaced_with_zeros():
    missing = SensorPacket.unavailable(
        SensorModality.MICROPHONE, source="mic", status=SensorStatus.PERMISSION_DENIED
    )
    result = AudioSensorEncoder(
        SelfSupervisedAudioEncoder(window_samples=512), window_samples=512
    ).encode(SensorBatch((missing,), timestamp_ns=10))
    assert result.audio is None
