"""Timestamp-aware multimodal sensor window assembly.

Sensor timestamps are treated as Unix nanoseconds. Per-source offsets allow
known clock-domain differences to be corrected before temporal alignment.
Monotonic timestamps remain local latency measurements and are never mixed
with wall-clock timestamps here.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus


@dataclass(frozen=True, slots=True)
class AlignedSensorPacket:
    """A packet with its corrected wall-clock timestamp and applied offset."""

    packet: SensorPacket
    aligned_timestamp_ns: int
    clock_offset_ns: int

    def __post_init__(self) -> None:
        if self.aligned_timestamp_ns < 0:
            raise ValueError("aligned_timestamp_ns must be non-negative")


@dataclass(frozen=True, slots=True)
class SensorWindow:
    """Immutable set of packets whose corrected times fall in one interval."""

    start_timestamp_ns: int
    end_timestamp_ns: int
    packets_by_modality: Mapping[SensorModality, tuple[AlignedSensorPacket, ...]]
    missing_modalities: tuple[SensorModality, ...]

    def __post_init__(self) -> None:
        if self.start_timestamp_ns < 0 or self.end_timestamp_ns < self.start_timestamp_ns:
            raise ValueError("invalid sensor window interval")
        normalized = {
            modality: tuple(packets)
            for modality, packets in self.packets_by_modality.items()
        }
        object.__setattr__(self, "packets_by_modality", MappingProxyType(normalized))
        object.__setattr__(self, "missing_modalities", tuple(self.missing_modalities))

    @property
    def valid_packets(self) -> tuple[AlignedSensorPacket, ...]:
        return tuple(
            aligned
            for packets in self.packets_by_modality.values()
            for aligned in packets
            if aligned.packet.status is SensorStatus.VALID
        )


class TimestampedSensorWindowAssembler:
    """Collect packets and assemble deterministic, time-bounded sensor windows.

    Args:
        window_duration_ns: Width of each requested window.
        max_lateness_ns: Accepted out-of-order tolerance relative to the
            greatest corrected timestamp observed so far.
        clock_offsets_ns: Per-source correction added to packet.timestamp_ns.
            Positive values move a source forward; negative values move it back.
        required_modalities: Modalities that must have at least one VALID packet
            for the resulting window to be considered complete.

    Duplicate identity is (modality, source, sequence). Duplicate tracking is
    bounded by max_seen_identities; an identity older than this recent-history
    horizon may be accepted again. Invalid packets are retained for diagnostics
    but do not satisfy a required modality.
    """

    def __init__(
        self,
        *,
        window_duration_ns: int,
        max_lateness_ns: int = 0,
        clock_offsets_ns: Mapping[str, int] | None = None,
        required_modalities: tuple[SensorModality, ...] = tuple(SensorModality),
        max_seen_identities: int = 100_000,
    ) -> None:
        if isinstance(window_duration_ns, bool) or not isinstance(window_duration_ns, int) or window_duration_ns <= 0:
            raise ValueError("window_duration_ns must be a positive integer")
        if isinstance(max_lateness_ns, bool) or not isinstance(max_lateness_ns, int) or max_lateness_ns < 0:
            raise ValueError("max_lateness_ns must be a non-negative integer")
        if isinstance(max_seen_identities, bool) or not isinstance(max_seen_identities, int) or max_seen_identities < 1:
            raise ValueError("max_seen_identities must be a positive integer")
        offsets = dict(clock_offsets_ns or {})
        if any(not isinstance(source, str) or not source.strip() for source in offsets):
            raise ValueError("clock offset source names must be non-empty strings")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in offsets.values()):
            raise TypeError("clock offsets must be integer nanoseconds")
        required = tuple(required_modalities)
        if any(not isinstance(modality, SensorModality) for modality in required):
            raise TypeError("required_modalities must contain SensorModality values")
        self.window_duration_ns = int(window_duration_ns)
        self.max_lateness_ns = int(max_lateness_ns)
        self.clock_offsets_ns = MappingProxyType(offsets)
        self.required_modalities = tuple(dict.fromkeys(required))
        self.max_seen_identities = max_seen_identities
        self._pending: dict[tuple[SensorModality, str, int], AlignedSensorPacket] = {}
        self._seen: set[tuple[SensorModality, str, int]] = set()
        self._seen_order: deque[tuple[SensorModality, str, int]] = deque()
        self._max_seen_timestamp_ns: int | None = None
        self.duplicate_count = 0
        self.late_count = 0
        self.stale_count = 0

    def ingest(self, batch: SensorBatch) -> int:
        """Add packets from a batch; return the number accepted.

        Packets outside the lateness bound and duplicate identities are
        rejected and counted. Input order within a batch does not affect the
        final ordering of an assembled window.
        """
        if not isinstance(batch, SensorBatch):
            raise TypeError("batch must be a SensorBatch")
        accepted = 0
        ordered_packets = sorted(
            batch.packets,
            key=lambda packet: (
                packet.timestamp_ns + self.clock_offsets_ns.get(packet.source, 0),
                packet.modality.value,
                packet.source,
                packet.sequence,
            ),
        )
        for packet in ordered_packets:
            identity = (packet.modality, packet.source, packet.sequence)
            if identity in self._seen:
                self.duplicate_count += 1
                continue
            self._seen.add(identity)
            self._seen_order.append(identity)
            while len(self._seen_order) > self.max_seen_identities:
                expired = self._seen_order.popleft()
                self._seen.discard(expired)
            offset = self.clock_offsets_ns.get(packet.source, 0)
            aligned_timestamp = packet.timestamp_ns + offset
            if aligned_timestamp < 0:
                self.late_count += 1
                continue
            if (
                self._max_seen_timestamp_ns is not None
                and aligned_timestamp < self._max_seen_timestamp_ns - self.max_lateness_ns
            ):
                self.late_count += 1
                continue
            self._max_seen_timestamp_ns = (
                aligned_timestamp
                if self._max_seen_timestamp_ns is None
                else max(self._max_seen_timestamp_ns, aligned_timestamp)
            )
            self._pending[identity] = AlignedSensorPacket(
                packet=packet,
                aligned_timestamp_ns=aligned_timestamp,
                clock_offset_ns=offset,
            )
            accepted += 1
        return accepted

    def build_window(self, *, end_timestamp_ns: int) -> SensorWindow:
        """Return and consume packets in [end-duration, end].

        Packets newer than the requested end remain buffered. Packets older
        than the window start are discarded as stale rather than misaligned
        into a later window.
        """
        if isinstance(end_timestamp_ns, bool) or not isinstance(end_timestamp_ns, int):
            raise TypeError("end_timestamp_ns must be an integer")
        if end_timestamp_ns < 0:
            raise ValueError("end_timestamp_ns must be non-negative")
        start = max(0, end_timestamp_ns - self.window_duration_ns)
        selected = {modality: [] for modality in SensorModality}
        consumed = []
        for identity, aligned in self._pending.items():
            timestamp = aligned.aligned_timestamp_ns
            if timestamp <= end_timestamp_ns:
                consumed.append(identity)
                if timestamp >= start:
                    selected[aligned.packet.modality].append(aligned)
                else:
                    self.stale_count += 1
        for identity in consumed:
            del self._pending[identity]
        for packets in selected.values():
            packets.sort(key=lambda item: (
                item.aligned_timestamp_ns,
                item.packet.source,
                item.packet.sequence,
            ))
        missing = tuple(
            modality
            for modality in self.required_modalities
            if not any(
                item.packet.status is SensorStatus.VALID
                for item in selected[modality]
            )
        )
        return SensorWindow(
            start_timestamp_ns=start,
            end_timestamp_ns=end_timestamp_ns,
            packets_by_modality={key: tuple(value) for key, value in selected.items()},
            missing_modalities=missing,
        )

    @property
    def pending_count(self) -> int:
        return len(self._pending)


__all__ = [
    "AlignedSensorPacket",
    "SensorWindow",
    "TimestampedSensorWindowAssembler",
]
