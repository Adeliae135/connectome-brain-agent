"""Adapters connecting the existing batch vision/audio encoders to SensoryCortex.

The legacy encoders remain unchanged. Each incoming packet is wrapped in a
single-packet SensorBatch so the existing preprocessing/model path is reused
without losing the packet's source identity or timestamp.
"""
from __future__ import annotations

from typing import Any

from .audio import AudioSensorEncoder
from .contracts import SensorBatch, SensorModality, SensorPacket
from .sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryDomain,
)
from .vision import VisionSensorEncoder


class VisionSensoryEncoderAdapter:
    """Expose a VisionSensorEncoder as a packet-level SensoryCortex encoder."""

    def __init__(
        self,
        encoder: VisionSensorEncoder,
        modality: SensorModality,
        *,
        version: str = "1",
    ) -> None:
        if not isinstance(encoder, VisionSensorEncoder):
            raise TypeError("encoder must be a VisionSensorEncoder")
        if modality not in (SensorModality.SCREEN, SensorModality.CAMERA):
            raise ValueError("vision adapter modality must be SCREEN or CAMERA")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("version must be a non-empty string")
        self.encoder = encoder
        self._descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id=f"self_supervised_vision:{modality.value}",
            version=version,
            output_dim=encoder.model.embedding_dim,
            output_kind="vector",
        )

    @property
    def descriptor(self) -> EncoderDescriptor:
        return self._descriptor

    def encode(self, packet: SensorPacket) -> EncodedSensorySignal:
        if not isinstance(packet, SensorPacket):
            raise TypeError("packet must be a SensorPacket")
        if packet.modality is not self.descriptor.modality or not packet.is_valid:
            raise ValueError("vision adapter received an incompatible or invalid packet")
        batch = SensorBatch((packet,), timestamp_ns=packet.timestamp_ns)
        encoded = self.encoder.encode(batch)
        representation = (
            encoded.screen if packet.modality is SensorModality.SCREEN else encoded.camera
        )
        if representation is None:
            raise RuntimeError("vision encoder did not produce an embedding for the packet")
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=representation,
            domain=SensoryDomain.EXTERNAL,
        )


class AudioSensoryEncoderAdapter:
    """Expose an AudioSensorEncoder as a packet-level SensoryCortex encoder."""

    def __init__(
        self,
        encoder: AudioSensorEncoder,
        modality: SensorModality,
        *,
        version: str = "1",
    ) -> None:
        if not isinstance(encoder, AudioSensorEncoder):
            raise TypeError("encoder must be an AudioSensorEncoder")
        if modality not in (SensorModality.MICROPHONE, SensorModality.SYSTEM_AUDIO):
            raise ValueError("audio adapter modality must be MICROPHONE or SYSTEM_AUDIO")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("version must be a non-empty string")
        self.encoder = encoder
        self._descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id=f"self_supervised_audio:{modality.value}",
            version=version,
            output_dim=encoder.model.embedding_dim,
            output_kind="vector",
        )

    @property
    def descriptor(self) -> EncoderDescriptor:
        return self._descriptor

    def encode(self, packet: SensorPacket) -> EncodedSensorySignal:
        if not isinstance(packet, SensorPacket):
            raise TypeError("packet must be a SensorPacket")
        if packet.modality is not self.descriptor.modality or not packet.is_valid:
            raise ValueError("audio adapter received an incompatible or invalid packet")
        batch = SensorBatch((packet,), timestamp_ns=packet.timestamp_ns)
        encoded = self.encoder.encode(batch)
        if encoded.audio is None:
            raise RuntimeError("audio encoder did not produce an embedding for the packet")
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=encoded.audio,
            domain=SensoryDomain.EXTERNAL,
        )


def register_existing_sensory_encoders(
    cortex: Any,
    *,
    vision: VisionSensorEncoder | None = None,
    audio: AudioSensorEncoder | None = None,
    version: str = "1",
) -> Any:
    """Register supplied legacy encoders without constructing models implicitly.

    A single vision model can serve screen and camera packets; a single audio
    model can serve microphone and system-loopback packets. Registration is
    explicit, and absent encoders leave those modalities unsupported.
    """
    from .sensory_cortex import SensoryCortex

    if not isinstance(cortex, SensoryCortex):
        raise TypeError("cortex must be a SensoryCortex")
    if vision is not None:
        cortex.register_encoder(VisionSensoryEncoderAdapter(vision, SensorModality.SCREEN, version=version))
        cortex.register_encoder(VisionSensoryEncoderAdapter(vision, SensorModality.CAMERA, version=version))
    if audio is not None:
        cortex.register_encoder(AudioSensoryEncoderAdapter(audio, SensorModality.MICROPHONE, version=version))
        cortex.register_encoder(AudioSensoryEncoderAdapter(audio, SensorModality.SYSTEM_AUDIO, version=version))
    return cortex


__all__ = [
    "AudioSensoryEncoderAdapter",
    "VisionSensoryEncoderAdapter",
    "register_existing_sensory_encoders",
]
