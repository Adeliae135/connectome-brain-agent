"""Modality-neutral Sensory Cortex contracts and sparse encoder dispatch.

This layer routes only valid observations to explicitly registered encoders.
It does not fabricate representations for unsupported or unavailable senses.
Encoder implementations remain independently replaceable and may use
PyTorch, MLX, native code, or another backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Protocol, runtime_checkable

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus


class SensoryDomain(str, Enum):
    EXTERNAL = "external"
    LINGUISTIC = "linguistic"
    INTERNAL = "internal"
    PROPRIOCEPTIVE = "proprioceptive"
    DERIVED = "derived"


@dataclass(frozen=True, slots=True)
class SpatialReference:
    """Coordinate-frame declaration; coordinates are never assumed to be SI."""

    frame_id: str
    axes: tuple[str, ...]
    unit: str
    handedness: str = "not_applicable"

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(self.axes))
        if not self.frame_id.strip():
            raise ValueError("frame_id must be non-empty")
        if not self.axes or any(not axis.strip() for axis in self.axes):
            raise ValueError("axes must contain non-empty axis names")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("axes must be unique")
        if not self.unit.strip():
            raise ValueError("unit must be non-empty")
        if self.handedness not in {"left", "right", "not_applicable"}:
            raise ValueError("handedness must be left, right, or not_applicable")


@dataclass(frozen=True, slots=True)
class SensoryQuality:
    """Calibratable quality estimates, not claims of objective certainty."""

    quality: float = 1.0
    confidence: float = 1.0
    uncertainty: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("quality", self.quality),
            ("confidence", self.confidence),
            ("uncertainty", self.uncertainty),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class EncoderDescriptor:
    """Versioned output contract for one modality-specific encoder."""

    modality: SensorModality
    encoder_id: str
    version: str
    output_dim: int
    output_kind: str = "vector"
    normalized: bool = False
    temporal_stride_ns: int | None = None
    coordinate_frame: SpatialReference | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if not self.encoder_id.strip() or not self.version.strip():
            raise ValueError("encoder_id and version must be non-empty")
        if isinstance(self.output_dim, bool) or not isinstance(self.output_dim, int) or self.output_dim <= 0:
            raise ValueError("output_dim must be a positive integer")
        if self.output_kind not in {"vector", "sequence", "structured"}:
            raise ValueError("output_kind must be vector, sequence, or structured")
        if self.temporal_stride_ns is not None and (
            isinstance(self.temporal_stride_ns, bool)
            or not isinstance(self.temporal_stride_ns, int)
            or self.temporal_stride_ns <= 0
        ):
            raise ValueError("temporal_stride_ns must be a positive integer")
        if self.unit is not None and not self.unit.strip():
            raise ValueError("unit must be non-empty when provided")


@dataclass(frozen=True, slots=True)
class EncodedSensorySignal:
    """An encoder result retaining exact source and model-version provenance."""

    modality: SensorModality
    source: str
    sequence: int
    timestamp_ns: int
    encoder_id: str
    encoder_version: str
    representation: Any
    quality: SensoryQuality = field(default_factory=SensoryQuality)
    domain: SensoryDomain | None = None
    coordinate_frame: SpatialReference | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if not isinstance(self.domain, (SensoryDomain, type(None))):
            raise TypeError("domain must be a SensoryDomain or None")
        if not self.source.strip() or not self.encoder_id.strip() or not self.encoder_version.strip():
            raise ValueError("source and encoder identity fields must be non-empty")
        if self.sequence < 0 or self.timestamp_ns < 0:
            raise ValueError("sequence and timestamp_ns must be non-negative")
        if self.representation is None:
            raise ValueError("representation cannot be None")
        if self.unit is not None and not self.unit.strip():
            raise ValueError("unit must be non-empty when provided")


@runtime_checkable
class SensoryEncoder(Protocol):
    """A modality-specific encoder operating on one raw SensorPacket."""

    @property
    def descriptor(self) -> EncoderDescriptor:
        ...

    def encode(self, packet: SensorPacket) -> EncodedSensorySignal:
        ...


@dataclass(frozen=True, slots=True)
class SensoryCortexBatch:
    """Encoded signals plus explicit unsupported and unavailable observations."""

    signals: tuple[EncodedSensorySignal, ...]
    unsupported_packets: tuple[SensorPacket, ...]
    invalid_packets: tuple[SensorPacket, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "signals", tuple(self.signals))
        object.__setattr__(self, "unsupported_packets", tuple(self.unsupported_packets))
        object.__setattr__(self, "invalid_packets", tuple(self.invalid_packets))


def default_sensory_domain(modality: SensorModality) -> SensoryDomain:
    """Classify the information source, not the biological status of its sensor."""
    if modality in {
        SensorModality.SCREEN, SensorModality.CAMERA, SensorModality.MICROPHONE,
        SensorModality.SYSTEM_AUDIO, SensorModality.TOUCH, SensorModality.SMELL,
        SensorModality.TASTE,
    }:
        return SensoryDomain.EXTERNAL
    if modality is SensorModality.TEXT:
        return SensoryDomain.LINGUISTIC
    if modality in {SensorModality.INTEROCEPTION, SensorModality.SYSTEM_TELEMETRY}:
        return SensoryDomain.INTERNAL
    if modality is SensorModality.PROPRIOCEPTION:
        return SensoryDomain.PROPRIOCEPTIVE
    return SensoryDomain.DERIVED


class SensoryCortex:
    """Dispatch valid observations to independently registered modality encoders.

    Dispatch is event-driven: each packet is encoded once when supplied. The
    cortex does not poll devices, retain an unbounded queue, or re-encode old
    packets. Queueing, capture scheduling, and temporal fusion remain explicit
    upstream/runtime responsibilities.
    """

    def __init__(self) -> None:
        self._encoders: dict[SensorModality, SensoryEncoder] = {}

    def register_encoder(self, encoder: SensoryEncoder, *, replace: bool = False) -> None:
        descriptor = getattr(encoder, "descriptor", None)
        if not isinstance(descriptor, EncoderDescriptor):
            raise TypeError("encoder must expose an EncoderDescriptor")
        if not callable(getattr(encoder, "encode", None)):
            raise TypeError("encoder must provide encode(packet)")
        if descriptor.modality in self._encoders and not replace:
            raise ValueError(f"an encoder is already registered for {descriptor.modality.value}")
        self._encoders[descriptor.modality] = encoder

    def unregister_encoder(self, modality: SensorModality) -> SensoryEncoder | None:
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        return self._encoders.pop(modality, None)

    def encoder_descriptor(self, modality: SensorModality) -> EncoderDescriptor | None:
        """Return the active versioned encoder contract for one modality."""
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        encoder = self._encoders.get(modality)
        return None if encoder is None else encoder.descriptor

    @property
    def registered_modalities(self) -> tuple[SensorModality, ...]:
        return tuple(sorted(self._encoders, key=lambda item: item.value))

    @staticmethod
    def _validate_representation(representation: Any, descriptor: EncoderDescriptor) -> None:
        """Check declared vector/sequence dimensions without moving tensors."""
        if descriptor.output_kind == "structured":
            return
        shape = getattr(representation, "shape", None)
        if shape is not None:
            dimensions = tuple(int(size) for size in shape)
        else:
            if isinstance(representation, (str, bytes, bytearray)):
                raise TypeError("vector and sequence representations cannot be text or bytes")
            try:
                outer_length = len(representation)
            except TypeError as exc:
                raise TypeError("representation must expose a shape or sequence length") from exc
            if descriptor.output_kind == "vector":
                dimensions = (outer_length,)
            else:
                if outer_length == 0:
                    raise ValueError("sequence representation cannot be empty")
                try:
                    inner_length = len(representation[0])
                except TypeError as exc:
                    raise TypeError("sequence representation must contain feature vectors") from exc
                dimensions = (outer_length, inner_length)
        if descriptor.output_kind == "vector":
            if len(dimensions) != 1 or dimensions[0] != descriptor.output_dim:
                raise ValueError(f"vector representation must have shape ({descriptor.output_dim},)")
        elif len(dimensions) < 2 or dimensions[-1] != descriptor.output_dim:
            raise ValueError(f"sequence representation final dimension must be {descriptor.output_dim}")
    def process(self, batch: SensorBatch) -> SensoryCortexBatch:
        if not isinstance(batch, SensorBatch):
            raise TypeError("batch must be a SensorBatch")
        signals: list[EncodedSensorySignal] = []
        unsupported: list[SensorPacket] = []
        invalid: list[SensorPacket] = []

        for packet in batch.packets:
            if packet.status is not SensorStatus.VALID:
                invalid.append(packet)
                continue
            encoder = self._encoders.get(packet.modality)
            if encoder is None:
                unsupported.append(packet)
                continue
            signal = encoder.encode(packet)
            descriptor = encoder.descriptor
            if not isinstance(signal, EncodedSensorySignal):
                raise TypeError("encoder must return EncodedSensorySignal")
            expected = (
                packet.modality, packet.source, packet.sequence, packet.timestamp_ns,
                descriptor.encoder_id, descriptor.version,
            )
            actual = (
                signal.modality, signal.source, signal.sequence, signal.timestamp_ns,
                signal.encoder_id, signal.encoder_version,
            )
            if actual != expected:
                raise ValueError("encoder output provenance does not match its source packet and descriptor")
            self._validate_representation(signal.representation, descriptor)
            if not isinstance(signal.quality, SensoryQuality):
                raise TypeError("signal quality must be a SensoryQuality instance")
            if signal.domain is None:
                signal = EncodedSensorySignal(
                    modality=signal.modality,
                    source=signal.source,
                    sequence=signal.sequence,
                    timestamp_ns=signal.timestamp_ns,
                    encoder_id=signal.encoder_id,
                    encoder_version=signal.encoder_version,
                    representation=signal.representation,
                    quality=signal.quality,
                    domain=default_sensory_domain(signal.modality),
                    coordinate_frame=signal.coordinate_frame or descriptor.coordinate_frame,
                    unit=signal.unit or descriptor.unit,
                )
            signals.append(signal)

        return SensoryCortexBatch(
            signals=tuple(signals),
            unsupported_packets=tuple(unsupported),
            invalid_packets=tuple(invalid),
        )


__all__ = [
    "EncodedSensorySignal",
    "EncoderDescriptor",
    "SensoryCortex",
    "SensoryCortexBatch",
    "SensoryDomain",
    "SensoryEncoder",
    "SensoryQuality",
    "SpatialReference",
    "default_sensory_domain",
]
