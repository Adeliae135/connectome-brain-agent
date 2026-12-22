"""Bounded replay of archived raw sensory events through current encoders.

The archive stores opaque bytes. Decoding is therefore explicit and supplied
by the caller; this adapter never guesses codecs or deserializes payloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from memory.multimodal_sensory_archive import (
    MultimodalSensoryArchive,
    SensoryEventRecord,
)
from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from .sensory_cortex import EncodedSensorySignal, SensoryCortex, SensoryCortexBatch


PayloadDecoder = Callable[[bytes, Mapping[str, Any]], Any]

_ARCHIVE_MODALITIES = {
    SensorModality.SCREEN: "vision",
    SensorModality.CAMERA: "vision",
    SensorModality.MICROPHONE: "audio",
    SensorModality.SYSTEM_AUDIO: "audio",
    SensorModality.TEXT: "text",
    SensorModality.ACTION: "action",
    SensorModality.TOUCH: "other",
    SensorModality.SMELL: "other",
    SensorModality.TASTE: "other",
    SensorModality.PROPRIOCEPTION: "other",
    SensorModality.INTEROCEPTION: "other",
    SensorModality.SPATIAL: "other",
    SensorModality.TEMPORAL: "other",
    SensorModality.SYSTEM_TELEMETRY: "other",
}


@dataclass(frozen=True, slots=True)
class ReplayedSensoryEvent:
    """One archived event and the signal produced by the active encoder, if any."""

    event_id: str
    packet: SensorPacket
    signal: EncodedSensorySignal | None


@dataclass(frozen=True, slots=True)
class SensoryArchiveReplayResult:
    """A bounded replay page with event-to-signal provenance preserved."""

    episode_id: str | None
    events: tuple[ReplayedSensoryEvent, ...]
    encoded: SensoryCortexBatch

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(item.event_id for item in self.events)

    @property
    def signals(self) -> tuple[EncodedSensorySignal, ...]:
        return tuple(item.signal for item in self.events if item.signal is not None)


class SensoryArchiveReplayAdapter:
    """Decode archive bytes into packets and re-encode them with a SensoryCortex.

    A decoder is required per replayed modality. It receives the verified raw
    payload and immutable event metadata, and must return the modality-native
    packet payload expected by the active encoder (for example an RGB ndarray
    or a PCM waveform ndarray). No implicit pickle, image, or audio decoding is
    performed.
    """

    def __init__(
        self,
        archive: MultimodalSensoryArchive,
        cortex: SensoryCortex,
        *,
        payload_decoders: Mapping[SensorModality, PayloadDecoder],
    ) -> None:
        if not isinstance(archive, MultimodalSensoryArchive):
            raise TypeError("archive must be a MultimodalSensoryArchive")
        if not isinstance(cortex, SensoryCortex):
            raise TypeError("cortex must be a SensoryCortex")
        if not isinstance(payload_decoders, Mapping) or not payload_decoders:
            raise ValueError("payload_decoders must be a non-empty modality mapping")
        decoders = dict(payload_decoders)
        for modality, decoder in decoders.items():
            if not isinstance(modality, SensorModality):
                raise TypeError("payload decoder keys must be SensorModality values")
            if not callable(decoder):
                raise TypeError(f"payload decoder for {modality.value} must be callable")
        self.archive = archive
        self.cortex = cortex
        self.payload_decoders = decoders

    @staticmethod
    def _packet_metadata(record: SensoryEventRecord) -> tuple[SensorModality, str, int, SensorStatus, int | None, str | None]:
        metadata = record.metadata
        raw_modality = metadata.get("sensor_modality")
        try:
            modality = SensorModality(raw_modality)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"archive event {record.event_id} has no valid original sensor_modality metadata"
            ) from exc
        expected_archive_modality = _ARCHIVE_MODALITIES.get(modality)
        if expected_archive_modality != record.modality:
            raise ValueError(
                f"archive event {record.event_id} modality metadata conflicts with its archive index"
            )

        source = metadata.get("source")
        sequence = metadata.get("sequence")
        status_value = metadata.get("status", SensorStatus.VALID.value)
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"archive event {record.event_id} has invalid source metadata")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError(f"archive event {record.event_id} has invalid sequence metadata")
        try:
            status = SensorStatus(status_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"archive event {record.event_id} has invalid status metadata") from exc
        if status is not SensorStatus.VALID:
            raise ValueError(
                f"archive event {record.event_id} contains a non-valid capture status"
            )
        monotonic_ns = metadata.get("monotonic_ns")
        if monotonic_ns is not None and (
            isinstance(monotonic_ns, bool)
            or not isinstance(monotonic_ns, int)
            or monotonic_ns < 0
        ):
            raise ValueError(f"archive event {record.event_id} has invalid monotonic_ns metadata")
        error = metadata.get("error")
        if error is not None and (not isinstance(error, str) or not error.strip()):
            raise ValueError(f"archive event {record.event_id} has invalid error metadata")
        return modality, source, sequence, status, monotonic_ns, error

    @staticmethod
    def _signal_key(signal: EncodedSensorySignal) -> tuple[SensorModality, str, int, int]:
        return signal.modality, signal.source, signal.sequence, signal.timestamp_ns

    def _query_records(
        self, *, episode_id: str | None, modality: SensorModality | None,
        start_ns: int | None, end_ns: int | None, limit: int, offset: int,
    ) -> tuple[SensoryEventRecord, ...]:
        archive_modality = None if modality is None else _ARCHIVE_MODALITIES[modality]
        if modality is None:
            return tuple(self.archive.iter_events(
                episode_id=episode_id, modality=None, start_ns=start_ns,
                end_ns=end_ns, limit=limit, offset=offset,
            ))

        # The archive index groups related original sensors (e.g. screen and
        # camera under vision). Filter by the exact original modality while
        # paginating, so modality-specific offsets/counts remain correct.
        if limit == 0:
            tuple(self.archive.iter_events(
                episode_id=episode_id, modality=archive_modality,
                start_ns=start_ns, end_ns=end_ns, limit=0, offset=offset,
            ))
            return ()
        page_size = max(64, min(limit, 512))
        raw_offset = 0
        matching_offset = offset
        selected: list[SensoryEventRecord] = []
        while len(selected) < limit:
            page = tuple(self.archive.iter_events(
                episode_id=episode_id, modality=archive_modality,
                start_ns=start_ns, end_ns=end_ns,
                limit=page_size, offset=raw_offset,
            ))
            if not page:
                break
            raw_offset += len(page)
            for record in page:
                original_modality = self._packet_metadata(record)[0]
                if original_modality is not modality:
                    continue
                if matching_offset:
                    matching_offset -= 1
                    continue
                selected.append(record)
                if len(selected) >= limit:
                    break
            if len(page) < page_size:
                break
        return tuple(selected)

    def replay(
        self,
        *,
        episode_id: str | None = None,
        modality: SensorModality | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> SensoryArchiveReplayResult:
        """Replay one stable, bounded archive page through the current cortex."""
        if modality is not None and not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality or None")
        if modality is not None and modality not in self.payload_decoders:
            raise KeyError(f"no payload decoder registered for {modality.value}")

        records = self._query_records(
            episode_id=episode_id, modality=modality, start_ns=start_ns,
            end_ns=end_ns, limit=limit, offset=offset,
        )
        packets: list[SensorPacket] = []
        event_ids: list[str] = []
        seen: set[tuple[SensorModality, str, int, int]] = set()

        for record in records:
            original_modality, source, sequence, status, monotonic_ns, error = (
                self._packet_metadata(record)
            )
            decoder = self.payload_decoders.get(original_modality)
            if decoder is None:
                raise KeyError(
                    f"no payload decoder registered for archived modality {original_modality.value}"
                )
            raw_payload = self.archive.load_payload(record.event_id, verify=True)
            decoded_payload = decoder(raw_payload, record.metadata)
            if decoded_payload is None:
                raise ValueError(
                    f"payload decoder returned None for archive event {record.event_id}"
                )
            packet = SensorPacket(
                modality=original_modality,
                timestamp_ns=record.timestamp_ns,
                sequence=sequence,
                source=source,
                status=status,
                payload=decoded_payload,
                metadata=record.metadata,
                error=error,
                monotonic_ns=monotonic_ns,
            )
            identity = (packet.modality, packet.source, packet.sequence, packet.timestamp_ns)
            if identity in seen:
                raise ValueError("archive page contains duplicate source packet provenance")
            seen.add(identity)
            packets.append(packet)
            event_ids.append(record.event_id)

        if packets:
            batch = SensorBatch(tuple(packets), timestamp_ns=max(p.timestamp_ns for p in packets))
            encoded = self.cortex.process(batch)
        else:
            encoded = SensoryCortexBatch((), (), ())

        signals_by_identity = {self._signal_key(signal): signal for signal in encoded.signals}
        if len(signals_by_identity) != len(encoded.signals):
            raise ValueError("cortex produced duplicate encoded signal provenance")
        events = tuple(
            ReplayedSensoryEvent(
                event_id=event_id,
                packet=packet,
                signal=signals_by_identity.get((
                    packet.modality, packet.source, packet.sequence, packet.timestamp_ns
                )),
            )
            for event_id, packet in zip(event_ids, packets)
        )
        return SensoryArchiveReplayResult(episode_id, events, encoded)


__all__ = [
    "ReplayedSensoryEvent",
    "SensoryArchiveReplayAdapter",
    "SensoryArchiveReplayResult",
]
