"""Common, backend-neutral contracts for timestamped sensory observations.

Payloads remain modality-specific. This module deliberately does not convert
missing or failed observations into numeric zero tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable
import time


class SensorModality(str, Enum):
    SCREEN = "screen"
    CAMERA = "camera"
    MICROPHONE = "microphone"
    SYSTEM_AUDIO = "system_audio"
    TEXT = "text"
    TOUCH = "touch"
    SMELL = "smell"
    TASTE = "taste"
    PROPRIOCEPTION = "proprioception"
    INTEROCEPTION = "interoception"
    SPATIAL = "spatial"
    TEMPORAL = "temporal"
    SYSTEM_TELEMETRY = "system_telemetry"
    ACTION = "action"


class SensorStatus(str, Enum):
    VALID = "valid"
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"
    PERMISSION_DENIED = "permission_denied"
    DEVICE_ERROR = "device_error"
    CAPTURE_ERROR = "capture_error"


@dataclass(frozen=True, slots=True)
class SensorPacket:
    """One observation or an explicit statement that one was not obtained.

    timestamp_ns is Unix time in nanoseconds for cross-process correlation.
    monotonic_ns is local-process monotonic time for latency measurement and
    must not be compared across machines. Sequence numbers are contiguous and
    monotonic per (modality, source), and each capture attempt consumes one
    number even when the observation is unavailable or capture fails.
    """

    modality: SensorModality
    timestamp_ns: int
    sequence: int
    source: str
    status: SensorStatus
    payload: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    monotonic_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if not isinstance(self.status, SensorStatus):
            raise TypeError("status must be a SensorStatus")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")
        if self.monotonic_ns is not None and (
            isinstance(self.monotonic_ns, bool)
            or not isinstance(self.monotonic_ns, int)
            or self.monotonic_ns < 0
        ):
            raise ValueError("monotonic_ns must be a non-negative integer")
        if self.status is SensorStatus.VALID and self.payload is None:
            raise ValueError("valid packets require a payload")
        if self.status is not SensorStatus.VALID and self.payload is not None:
            raise ValueError("non-valid packets must not contain a payload")
        if self.error is not None and (not isinstance(self.error, str) or not self.error.strip()):
            raise ValueError("error must be non-empty when provided")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def is_valid(self) -> bool:
        return self.status is SensorStatus.VALID

    @classmethod
    def unavailable(
        cls,
        modality: SensorModality,
        *,
        source: str,
        sequence: int = 0,
        status: SensorStatus = SensorStatus.UNAVAILABLE,
        error: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "SensorPacket":
        if status is SensorStatus.VALID:
            raise ValueError("unavailable packets cannot have VALID status")
        return cls(
            modality=modality,
            timestamp_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
            sequence=sequence,
            source=source,
            status=status,
            metadata=metadata or {},
            error=error,
        )


@dataclass(frozen=True, slots=True)
class SensorBatch:
    """A collection of observations from one adapter read cycle."""

    packets: tuple[SensorPacket, ...]
    timestamp_ns: int = field(default_factory=time.time_ns)

    def __post_init__(self) -> None:
        packets = tuple(self.packets)
        if any(not isinstance(packet, SensorPacket) for packet in packets):
            raise TypeError("packets must contain only SensorPacket instances")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        object.__setattr__(self, "packets", packets)

    def for_modality(self, modality: SensorModality) -> tuple[SensorPacket, ...]:
        """Return all packets for a modality; multiple devices are permitted."""
        return tuple(packet for packet in self.packets if packet.modality is modality)

    @property
    def valid_packets(self) -> tuple[SensorPacket, ...]:
        return tuple(packet for packet in self.packets if packet.is_valid)


@runtime_checkable
class SensorAdapter(Protocol):
    """Synchronous adapter contract; blocking capture belongs off the event loop."""

    def read_all(self) -> SensorBatch:
        """Capture one cycle and return valid or explicitly invalid packets."""
        ...
