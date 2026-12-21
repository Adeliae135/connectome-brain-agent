import numpy as np
import pytest
import torch

from perception.audio import AudioSensorEncoder, SelfSupervisedAudioEncoder
from perception.contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.sensory_cortex import SensoryCortex
from perception.sensory_encoder_adapters import (
    AudioSensoryEncoderAdapter,
    VisionSensoryEncoderAdapter,
    register_existing_sensory_encoders,
)
from perception.vision import SelfSupervisedVisionEncoder, VisionSensorEncoder


def _packet(modality, payload, metadata, *, source="test-device", sequence=3, timestamp=1234):
    return SensorPacket(
        modality=modality,
        timestamp_ns=timestamp,
        sequence=sequence,
        source=source,
        status=SensorStatus.VALID,
        payload=payload,
        metadata=metadata,
    )


def test_vision_adapter_preserves_packet_provenance_and_embedding_shape():
    model = SelfSupervisedVisionEncoder(embedding_dim=12, image_size=16)
    encoder = VisionSensorEncoder(model, image_size=16)
    adapter = VisionSensoryEncoderAdapter(encoder, SensorModality.SCREEN, version="vision-test")
    cortex = SensoryCortex()
    cortex.register_encoder(adapter)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    packet = _packet(SensorModality.SCREEN, frame, {"channel_order": "RGB"})

    result = cortex.process(SensorBatch((packet,), timestamp_ns=packet.timestamp_ns))

    assert len(result.signals) == 1
    signal = result.signals[0]
    assert signal.source == packet.source
    assert signal.sequence == packet.sequence
    assert signal.timestamp_ns == packet.timestamp_ns
    assert signal.encoder_version == "vision-test"
    assert tuple(signal.representation.shape) == (12,)
    assert result.unsupported_packets == ()


def test_audio_adapter_preserves_packet_provenance_and_embedding_shape():
    model = SelfSupervisedAudioEncoder(embedding_dim=10, window_samples=512)
    encoder = AudioSensorEncoder(
        model, sample_rate_hz=16000, window_samples=512
    )
    adapter = AudioSensoryEncoderAdapter(
        encoder, SensorModality.SYSTEM_AUDIO, version="audio-test"
    )
    cortex = SensoryCortex()
    cortex.register_encoder(adapter)
    waveform = np.zeros(512, dtype=np.float32)
    packet = _packet(
        SensorModality.SYSTEM_AUDIO,
        waveform,
        {"sample_rate_hz": 16000},
        source="loopback",
        sequence=8,
        timestamp=9876,
    )

    result = cortex.process(SensorBatch((packet,), timestamp_ns=packet.timestamp_ns))

    assert len(result.signals) == 1
    signal = result.signals[0]
    assert signal.source == "loopback"
    assert signal.sequence == 8
    assert signal.timestamp_ns == 9876
    assert signal.encoder_version == "audio-test"
    assert tuple(signal.representation.shape) == (10,)


def test_register_existing_encoders_registers_only_available_modalities():
    vision = VisionSensorEncoder(
        SelfSupervisedVisionEncoder(embedding_dim=8, image_size=16), image_size=16
    )
    cortex = register_existing_sensory_encoders(SensoryCortex(), vision=vision)

    assert set(cortex.registered_modalities) == {
        SensorModality.SCREEN,
        SensorModality.CAMERA,
    }


def test_adapter_rejects_wrong_modality():
    encoder = VisionSensorEncoder(
        SelfSupervisedVisionEncoder(embedding_dim=8, image_size=16), image_size=16
    )
    with pytest.raises(ValueError):
        VisionSensoryEncoderAdapter(encoder, SensorModality.MICROPHONE)
