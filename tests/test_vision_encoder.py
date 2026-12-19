import numpy as np
import pytest
import torch

from perception import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.vision import FramePreprocessor, SelfSupervisedVisionEncoder, VisionSensorEncoder, reconstruction_loss


def test_preprocessor_converts_bgr_hwc_uint8_to_rgb_bchw():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    frame[..., 0] = 255
    result = FramePreprocessor(32)(frame, {"channel_order": "BGR"})
    assert result.shape == (1, 3, 32, 32)
    assert torch.allclose(result[:, 2], torch.ones_like(result[:, 2]))
    assert torch.count_nonzero(result[:, 0]) == 0


def test_preprocessor_requires_explicit_channel_order_and_rejects_ambiguous_layout():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="channel_order"):
        FramePreprocessor()(frame, {})
    with pytest.raises(ValueError, match="ambiguous"):
        FramePreprocessor()(np.zeros((3, 20, 3), dtype=np.uint8), {"channel_order": "RGB"})


def test_preprocessor_rejects_unsupported_dtype_and_float_range():
    with pytest.raises(TypeError):
        FramePreprocessor()(np.zeros((20, 30, 3), dtype=np.int16), {"channel_order": "RGB"})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FramePreprocessor()(np.full((20, 30, 3), 2.0, dtype=np.float32), {"channel_order": "RGB"})


def test_autoencoder_returns_embedding_and_reconstruction_and_loss():
    model = SelfSupervisedVisionEncoder(embedding_dim=48, image_size=64)
    images = torch.rand(2, 3, 64, 64)
    output = model(images)
    assert output["embedding"].shape == (2, 48)
    assert output["reconstruction"].shape == images.shape
    loss = reconstruction_loss(images, output)
    assert torch.isfinite(loss) and loss.item() >= 0
    loss.backward()


def test_vision_sensor_encoder_preserves_missing_modalities_and_provenance():
    packet = SensorPacket(
        modality=SensorModality.SCREEN, timestamp_ns=10, sequence=4,
        source="display", status=SensorStatus.VALID,
        payload=np.zeros((32, 32, 3), dtype=np.uint8),
        metadata={"channel_order": "BGR"},
    )
    batch = SensorBatch((packet,), timestamp_ns=11)
    encoder = VisionSensorEncoder(SelfSupervisedVisionEncoder(image_size=64), image_size=64)
    encoded = encoder.encode(batch)
    assert encoded.screen is not None and encoded.screen.shape == (256,)
    assert encoded.camera is None
    assert encoded.source_sequences == (("screen", 4, "valid"),)
    assert encoded.source_timestamp_ns == 11


def test_vision_sensor_encoder_skips_invalid_packets():
    packet = SensorPacket.unavailable(
        SensorModality.CAMERA, source="camera", sequence=2,
        status=SensorStatus.PERMISSION_DENIED,
    )
    encoded = VisionSensorEncoder(SelfSupervisedVisionEncoder(), image_size=64).encode(
        SensorBatch((packet,), timestamp_ns=20)
    )
    assert encoded.camera is None


def test_vision_sensor_encoder_selects_newest_packet_not_batch_order():
    older = SensorPacket(
        modality=SensorModality.SCREEN, timestamp_ns=10, sequence=9,
        source="display", status=SensorStatus.VALID,
        payload=np.zeros((32, 32, 3), dtype=np.uint8),
        metadata={"channel_order": "BGR"},
    )
    newer_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    newer_frame[..., 1] = 255
    newer = SensorPacket(
        modality=SensorModality.SCREEN, timestamp_ns=20, sequence=10,
        source="display", status=SensorStatus.VALID,
        payload=newer_frame, metadata={"channel_order": "BGR"},
    )
    model = SelfSupervisedVisionEncoder(image_size=64)
    encoder = VisionSensorEncoder(model, image_size=64)
    captured = []
    original_encode = model.encode

    def capture(images):
        captured.append(images.detach().clone())
        return original_encode(images)

    model.encode = capture
    encoder.encode(SensorBatch((newer, older), timestamp_ns=21))
    assert len(captured) == 1
    assert torch.allclose(captured[0][:, 1], torch.ones_like(captured[0][:, 1]))
