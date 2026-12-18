"""Timestamped, validity-aware sensor observations.

Packets describe acquisition facts, not semantic embeddings. A missing or failed
sensor is represented explicitly and must never be interpreted as a measured zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import torch


@dataclass(frozen=True)
class SensorPacket:
    modality: str
    payload: Any | None
    captured_at: datetime
    valid: bool
    source: str
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.modality.strip():
            raise ValueError("modality must be non-empty")
        if not self.source.strip():
            raise ValueError("source must be non-empty")
        if self.captured_at.tzinfo is None or self.captured_at.utcoffset() is None:
            raise ValueError("captured_at must be timezone-aware")
        if self.valid and self.payload is None:
            raise ValueError("a valid packet must contain a payload")
        if not self.valid and self.payload is not None:
            raise ValueError("an invalid packet must not contain a payload")
        if self.valid and self.error is not None:
            raise ValueError("a valid packet cannot contain an acquisition error")

    @classmethod
    def success(cls, modality: str, payload: Any, *, source: str) -> "SensorPacket":
        return cls(modality, payload, datetime.now(timezone.utc), True, source)

    @classmethod
    def failure(
        cls, modality: str, error: str, *, source: str
    ) -> "SensorPacket":
        return cls(
            modality, None, datetime.now(timezone.utc), False, source,
            error or "unspecified acquisition failure",
        )


@dataclass(frozen=True)
class MultimodalObservation:
    screen: SensorPacket
    camera: SensorPacket
    microphone: SensorPacket
    system_audio: SensorPacket

    def __post_init__(self) -> None:
        expected = {
            "screen": self.screen,
            "camera": self.camera,
            "microphone": self.microphone,
            "system_audio": self.system_audio,
        }
        for name, packet in expected.items():
            if packet.modality != name:
                raise ValueError(f"{name} field requires modality={name!r}")

    @property
    def validity(self) -> dict[str, bool]:
        return {
            "screen": self.screen.valid,
            "camera": self.camera.valid,
            "microphone": self.microphone.valid,
            "system_audio": self.system_audio.valid,
        }
