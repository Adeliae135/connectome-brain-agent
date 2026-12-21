"""Small reference adapters implementing the perception packet contract."""
from __future__ import annotations

from collections.abc import Iterable
import time

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus


class UnavailableSensorAdapter:
    """Explicitly report configured modalities that have no capture backend.

    This is useful for headless systems and tests. It never fabricates zero
    observations, and each modality maintains its own monotonically increasing
    sequence number.
    """

    def __init__(
        self,
        modalities: Iterable[SensorModality] = tuple(SensorModality),
        *,
        source: str = "unavailable-adapter",
        status: SensorStatus = SensorStatus.UNAVAILABLE,
        reason: str = "no capture backend is configured",
    ) -> None:
        if status is SensorStatus.VALID:
            raise ValueError("status must describe an unavailable observation")
        self._modalities = tuple(modalities)
        if any(not isinstance(item, SensorModality) for item in self._modalities):
            raise TypeError("modalities must contain SensorModality values")
        if len(set(self._modalities)) != len(self._modalities):
            raise ValueError("modalities must not contain duplicates")
        if not source or not source.strip():
            raise ValueError("source must be a non-empty string")
        if not reason or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        self._source = source
        self._status = status
        self._reason = reason
        self._sequences = {modality: 0 for modality in self._modalities}

    def read_all(self) -> SensorBatch:
        packets = []
        for modality in self._modalities:
            sequence = self._sequences[modality]
            packets.append(
                SensorPacket.unavailable(
                    modality,
                    source=self._source,
                    sequence=sequence,
                    status=self._status,
                    error=self._reason,
                )
            )
            self._sequences[modality] = sequence + 1
        return SensorBatch(tuple(packets), timestamp_ns=time.time_ns())
