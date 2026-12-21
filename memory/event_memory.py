"""Persistent event-level memory and explicit temporal sequence links."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

from memory.long_term_memory import LongTermMemory, LongTermMemoryRecord
from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from perception.event_segmentation import SegmentedEvent


@dataclass(frozen=True)
class EventMemoryRecord:
    event_id: str
    memory_id: str
    episode_id: str
    start_timestamp_ns: int
    end_timestamp_ns: int
    observation_count: int
    visual_observation_count: int
    audio_observation_count: int
    mean_prediction_error: float | None
    max_boundary_score: float
    source_sensory_event_ids: tuple[str, ...]
    previous_event_id: str | None
    embedding: torch.Tensor

    @property
    def duration_ns(self) -> int:
        return self.end_timestamp_ns - self.start_timestamp_ns


class EventMemoryStore:
    """Persist event embeddings and temporal provenance in LongTermMemory.

    Temporal adjacency is represented by a previous-event pointer. It does not
    imply semantic similarity, shared cause, or causation.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        memory: LongTermMemory,
        *,
        sensory_archive: MultimodalSensoryArchive | None = None,
    ) -> None:
        self.memory = memory
        self.sensory_archive = sensory_archive

    @staticmethod
    def _validate_id(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")

    @staticmethod
    def _from_memory_record(
        record: LongTermMemoryRecord, embedding: torch.Tensor
    ) -> EventMemoryRecord:
        metadata = record.metadata
        return EventMemoryRecord(
            event_id=metadata["event_id"],
            memory_id=record.memory_id,
            episode_id=metadata["episode_id"],
            start_timestamp_ns=metadata["start_timestamp_ns"],
            end_timestamp_ns=metadata["end_timestamp_ns"],
            observation_count=metadata["observation_count"],
            visual_observation_count=metadata["visual_observation_count"],
            audio_observation_count=metadata["audio_observation_count"],
            mean_prediction_error=metadata["mean_prediction_error"],
            max_boundary_score=metadata["max_boundary_score"],
            source_sensory_event_ids=tuple(metadata["source_sensory_event_ids"]),
            previous_event_id=metadata["previous_event_id"],
            embedding=embedding,
        )

    def _find_by_event_id(self, event_id: str) -> LongTermMemoryRecord | None:
        for record in self.memory.iter_records(memory_type="episodic"):
            if (
                record.metadata.get("record_kind") == "segmented_event"
                and record.metadata.get("event_id") == event_id
            ):
                return record
        return None

    def store_event(
        self,
        event: SegmentedEvent,
        *,
        episode_id: str,
        source_sensory_event_ids: Sequence[str] = (),
        previous_event_id: str | None = None,
        event_id: str | None = None,
    ) -> EventMemoryRecord:
        """Persist one completed event and its temporal/source provenance."""
        self._validate_id(episode_id, "episode_id")
        if event_id is None:
            event_id = uuid.uuid4().hex
        self._validate_id(event_id, "event_id")
        if previous_event_id is not None:
            self._validate_id(previous_event_id, "previous_event_id")
        if not isinstance(event, SegmentedEvent):
            raise TypeError("event must be a SegmentedEvent")

        if event.start_timestamp_ns < 0 or event.end_timestamp_ns < event.start_timestamp_ns:
            raise ValueError("event timestamps must be non-negative and ordered")
        if event.observation_count < 1:
            raise ValueError("event must contain at least one observation")
        if event.visual_observation_count < 0 or event.audio_observation_count < 0:
            raise ValueError("modality observation counts must be non-negative")
        if event.visual_observation_count + event.audio_observation_count < 1:
            raise ValueError("event must contain at least one sensory modality")
        if event.mean_prediction_error is not None and (
            not 0.0 <= event.mean_prediction_error <= 1.0
        ):
            raise ValueError("mean_prediction_error must be in [0, 1]")
        if not 0.0 <= event.max_boundary_score <= 1.0:
            raise ValueError("max_boundary_score must be in [0, 1]")

        embedding = event.embedding
        if not torch.is_tensor(embedding) or embedding.ndim != 1 or embedding.numel() == 0:
            raise ValueError("event embedding must be a non-empty rank-1 tensor")
        if not embedding.is_floating_point() or not torch.isfinite(embedding).all():
            raise ValueError("event embedding must contain finite floating-point values")

        source_ids = tuple(source_sensory_event_ids)
        for source_id in source_ids:
            self._validate_id(source_id, "source sensory event ID")
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("source_sensory_event_ids must be unique")
        if self.sensory_archive is not None:
            for source_id in source_ids:
                source = self.sensory_archive.get_event(source_id)
                if source is None:
                    raise KeyError(f"unknown sensory archive event: {source_id}")
                if source.episode_id != episode_id:
                    raise ValueError("source sensory event belongs to a different episode")

        if self._find_by_event_id(event_id) is not None:
            raise ValueError(f"event_id already exists: {event_id}")

        if previous_event_id is not None:
            previous_record = self._find_by_event_id(previous_event_id)
            if previous_record is None:
                raise KeyError(f"previous event does not exist: {previous_event_id}")
            previous = self._from_memory_record(
                previous_record, self.memory.load_tensor(previous_record.memory_id)
            )
            if previous.episode_id != episode_id:
                raise ValueError("previous event belongs to a different episode")
            if previous.end_timestamp_ns > event.start_timestamp_ns:
                raise ValueError("previous event must not end after the new event starts")

        metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "record_kind": "segmented_event",
            "event_id": event_id,
            "episode_id": episode_id,
            "start_timestamp_ns": int(event.start_timestamp_ns),
            "end_timestamp_ns": int(event.end_timestamp_ns),
            "duration_ns": int(event.duration_ns),
            "observation_count": int(event.observation_count),
            "visual_observation_count": int(event.visual_observation_count),
            "audio_observation_count": int(event.audio_observation_count),
            "mean_prediction_error": (
                None if event.mean_prediction_error is None
                else float(event.mean_prediction_error)
            ),
            "max_boundary_score": float(event.max_boundary_score),
            "source_sensory_event_ids": list(source_ids),
            "previous_event_id": previous_event_id,
            "temporal_relation": "follows" if previous_event_id else None,
        }
        record = self.memory.store_tensor(
            embedding.detach(),
            memory_type="episodic",
            provenance="perception.event_segmentation",
            metadata=metadata,
        )
        return self._from_memory_record(record, self.memory.load_tensor(record.memory_id))

    def get_event(
        self, event_id: str, *, load_embedding: bool = True
    ) -> EventMemoryRecord | None:
        self._validate_id(event_id, "event_id")
        record = self._find_by_event_id(event_id)
        if record is None:
            return None
        embedding = (
            self.memory.load_tensor(record.memory_id)
            if load_embedding else torch.empty(0, dtype=torch.float32)
        )
        return self._from_memory_record(record, embedding)

    def iter_events(
        self,
        *,
        episode_id: str | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        source_sensory_event_id: str | None = None,
        limit: int | None = None,
        load_embeddings: bool = False,
    ) -> Iterator[EventMemoryRecord]:
        """Iterate event metadata in temporal order, optionally loading vectors."""
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer or None")
        if start_ns is not None and (
            isinstance(start_ns, bool) or not isinstance(start_ns, int) or start_ns < 0
        ):
            raise ValueError("start_ns must be a non-negative integer")
        if end_ns is not None and (
            isinstance(end_ns, bool) or not isinstance(end_ns, int) or end_ns < 0
        ):
            raise ValueError("end_ns must be a non-negative integer")
        if start_ns is not None and end_ns is not None and end_ns < start_ns:
            raise ValueError("end_ns must be greater than or equal to start_ns")

        selected = []
        for record in self.memory.iter_records(memory_type="episodic"):
            metadata = record.metadata
            if metadata.get("record_kind") != "segmented_event":
                continue
            if episode_id is not None and metadata.get("episode_id") != episode_id:
                continue
            if start_ns is not None and metadata["end_timestamp_ns"] < start_ns:
                continue
            if end_ns is not None and metadata["start_timestamp_ns"] > end_ns:
                continue
            if (
                source_sensory_event_id is not None
                and source_sensory_event_id not in metadata["source_sensory_event_ids"]
            ):
                continue
            selected.append(record)
        selected.sort(key=lambda item: (
            item.metadata["start_timestamp_ns"],
            item.metadata["end_timestamp_ns"],
            item.metadata["event_id"],
        ))
        if limit is not None:
            selected = selected[:limit]
        for record in selected:
            embedding = (
                self.memory.load_tensor(record.memory_id)
                if load_embeddings else torch.empty(0, dtype=torch.float32)
            )
            yield self._from_memory_record(record, embedding)

    def get_previous_event(
        self, event_id: str, *, load_embedding: bool = False
    ) -> EventMemoryRecord | None:
        current = self.get_event(event_id, load_embedding=False)
        if current is None or current.previous_event_id is None:
            return None
        return self.get_event(current.previous_event_id, load_embedding=load_embedding)

    def get_next_events(
        self, event_id: str, *, load_embeddings: bool = False
    ) -> tuple[EventMemoryRecord, ...]:
        """Return events whose explicit temporal predecessor is event_id."""
        self._validate_id(event_id, "event_id")
        return tuple(
            item for item in self.iter_events(load_embeddings=load_embeddings)
            if item.previous_event_id == event_id
        )


__all__ = ["EventMemoryRecord", "EventMemoryStore"]
