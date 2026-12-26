"""Explicit, bounded ingestion from sensory archive replay into hippocampal traces.

This module deliberately owns neither live perception nor lifecycle policy.
The caller supplies a pure, versioned temporal trace encoder that maps a bounded
window of already-encoded sensory signals into one [batch, hidden] hippocampal input.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Callable, Sequence

import torch

from core.memory.sleep_runtime import EpisodicTensorTrace, HippocampalEpisodicReplayBuffer
from memory.long_term_memory import LongTermMemory
from perception.sensory_archive_replay import SensoryArchiveReplayResult
from perception.sensory_cortex import EncodedSensorySignal


TraceEncoder = Callable[[tuple[EncodedSensorySignal, ...]], torch.Tensor]


@dataclass(frozen=True)
class SensoryTraceCandidate:
    """A validated trace and its structured archive-event provenance."""

    trace: EpisodicTensorTrace
    episode_id: str
    event_ids: tuple[str, ...]


@dataclass(frozen=True)
class SensoryTraceIngestionReport:
    candidate_trace_ids: tuple[str, ...]
    persisted_memory_ids: tuple[str, ...]
    inserted_trace_ids: tuple[str, ...]
    already_present_trace_ids: tuple[str, ...]
    evicted_trace_ids: tuple[str, ...]


class SensoryTracePersistenceError(RuntimeError):
    """Partial durable writes; the active replay buffer remains unchanged."""

    def __init__(self, message: str, persisted_memory_ids: Sequence[str]):
        super().__init__(message)
        self.persisted_memory_ids = tuple(persisted_memory_ids)


class SensoryHippocampalReplayBridge:
    """Build candidates and explicitly commit them to LTM then a bounded buffer.

    Temporal grouping is deterministic: event timestamps are bucketed by
    timestamp_ns // window_ns within one episode. One trace represents one
    bounded window, potentially containing multiple modalities. The supplied
    encoder owns modality-aware projection and temporal aggregation; it must be
    pure and versioned. Different encoder versions for the same modality inside
    one window are rejected rather than mixed.

    Commit order is durable LTM first, active replay buffer second. If a
    multi-record LTM write fails, already-written deterministic IDs are
    reported and the buffer is untouched. Retrying is safe because LTM writes
    with the same ID and identical content are idempotent. If buffer insertion
    fails after persistence, retry the same candidates; durable records remain.
    """

    def build_candidates(
        self,
        replay: SensoryArchiveReplayResult,
        *,
        window_ns: int,
        trace_encoder: TraceEncoder,
        aggregator_id: str,
        aggregator_version: str,
        hidden_dim: int,
        created_step: int,
        batch_size: int = 1,
        importance: float = 0.5,
        conflict: float = 0.0,
        max_events: int = 512,
        max_candidates: int = 128,
    ) -> tuple[SensoryTraceCandidate, ...]:
        if not isinstance(replay, SensoryArchiveReplayResult):
            raise TypeError("replay must be a SensoryArchiveReplayResult")
        if not isinstance(replay.episode_id, str) or not replay.episode_id.strip():
            raise ValueError("replay must identify one episode")
        if isinstance(window_ns, bool) or not isinstance(window_ns, int) or window_ns < 1:
            raise ValueError("window_ns must be a positive integer")
        for name, value in (("max_events", max_events), ("max_candidates", max_candidates)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if len(replay.events) > max_events:
            raise ValueError("replay page exceeds the configured event bound")
        if not callable(trace_encoder):
            raise TypeError("trace_encoder must be callable")
        if isinstance(trace_encoder, torch.nn.Module) and any(
            module.training for module in trace_encoder.modules()
        ):
            raise ValueError("module trace_encoders must be in eval mode to avoid stateful training behavior")
        if not isinstance(aggregator_id, str) or not aggregator_id.strip():
            raise ValueError("aggregator_id must be non-empty")
        if not isinstance(aggregator_version, str) or not aggregator_version.strip():
            raise ValueError("aggregator_version must be non-empty")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(created_step, bool) or not isinstance(created_step, int) or created_step < 0:
            raise ValueError("created_step must be a non-negative integer")
        for name, value in (("importance", importance), ("conflict", conflict)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be within [0, 1]")

        grouped: dict[int, list[tuple[str, EncodedSensorySignal]]] = {}
        seen_event_ids: set[str] = set()
        for event in replay.events:
            if not isinstance(event.event_id, str) or not event.event_id.strip():
                raise ValueError("replay event IDs must be non-empty strings")
            if event.event_id in seen_event_ids:
                raise ValueError("replay page contains duplicate archive event IDs")
            seen_event_ids.add(event.event_id)
            if event.signal is None:
                continue
            if not isinstance(event.signal, EncodedSensorySignal):
                raise TypeError("replay event signal has an invalid type")
            packet = event.packet
            signal = event.signal
            if (
                signal.modality is not packet.modality
                or signal.source != packet.source
                or signal.sequence != packet.sequence
                or signal.timestamp_ns != packet.timestamp_ns
            ):
                raise ValueError("encoded signal provenance does not match its archived packet")
            grouped.setdefault(packet.timestamp_ns // window_ns, []).append(
                (event.event_id, signal)
            )
        if len(grouped) > max_candidates:
            raise ValueError("temporal grouping exceeds the configured candidate bound")

        candidates = []
        for bucket, pairs in sorted(grouped.items()):
            pairs.sort(key=lambda item: (
                item[1].timestamp_ns, item[1].modality.value,
                item[1].source, item[1].sequence, item[0],
            ))
            signals = tuple(signal for _, signal in pairs)
            versions: dict[str, set[tuple[str, str]]] = {}
            for signal in signals:
                versions.setdefault(signal.modality.value, set()).add(
                    (signal.encoder_id, signal.encoder_version)
                )
            if any(len(items) != 1 for items in versions.values()):
                raise ValueError("one temporal window cannot mix encoder versions for a modality")

            event_provenance = [
                {
                    "event_id": event_id,
                    "modality": signal.modality.value,
                    "source": signal.source,
                    "sequence": signal.sequence,
                    "timestamp_ns": signal.timestamp_ns,
                    "encoder_id": signal.encoder_id,
                    "encoder_version": signal.encoder_version,
                }
                for event_id, signal in pairs
            ]
            projection = {
                "aggregator_id": aggregator_id,
                "aggregator_version": aggregator_version,
            }
            provenance = {
                "schema_version": 1,
                "episode_id": replay.episode_id,
                "window": {"width_ns": window_ns, "bucket": bucket},
                "archive_events": event_provenance,
                "projection": projection,
            }
            canonical = json.dumps(
                provenance, sort_keys=True, ensure_ascii=False,
                separators=(",", ":"), allow_nan=False,
            )
            trace_id = "sensory-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            with torch.inference_mode():
                embedding = trace_encoder(signals)
            if not torch.is_tensor(embedding) or embedding.ndim != 2:
                raise ValueError("trace_encoder must return a [batch, hidden] tensor")
            if tuple(embedding.shape) != (batch_size, hidden_dim):
                raise ValueError(
                    f"trace_encoder must return exactly [{batch_size}, {hidden_dim}] "
                    "to match the configured hippocampal input shape"
                )
            if not embedding.is_floating_point() or not torch.isfinite(embedding).all().item():
                raise ValueError("trace_encoder output must be finite floating point")
            uncertainty = sum(signal.quality.uncertainty for signal in signals) / len(signals)
            trace = EpisodicTensorTrace(
                trace_id=trace_id,
                embedding=embedding.detach(),
                importance=float(importance),
                recency=1.0,
                uncertainty=float(uncertainty),
                conflict=float(conflict),
                created_step=created_step,
                provenance=canonical,
                metadata=provenance,
            )
            candidates.append(SensoryTraceCandidate(
                trace=trace,
                episode_id=replay.episode_id,
                event_ids=tuple(item[0] for item in pairs),
            ))
        return tuple(candidates)

    def commit(
        self,
        candidates: Sequence[SensoryTraceCandidate],
        *,
        long_term_memory: LongTermMemory,
        replay_buffer: HippocampalEpisodicReplayBuffer,
    ) -> SensoryTraceIngestionReport:
        """Persist all candidates before one atomic bounded-buffer mutation."""
        if not isinstance(long_term_memory, LongTermMemory):
            raise TypeError("long_term_memory must be a LongTermMemory")
        if not isinstance(replay_buffer, HippocampalEpisodicReplayBuffer):
            raise TypeError("replay_buffer must be a HippocampalEpisodicReplayBuffer")
        batch = tuple(candidates)
        if any(not isinstance(item, SensoryTraceCandidate) for item in batch):
            raise TypeError("all candidates must be SensoryTraceCandidate instances")
        trace_ids = [item.trace.trace_id for item in batch]
        if len(trace_ids) != len(set(trace_ids)):
            raise ValueError("candidate batch contains duplicate trace IDs")

        # A stable archive-derived trace ID may be re-imported at a later
        # lifecycle step. Reuse durable scoring metadata from its first commit.
        normalized_batch = []
        for item in batch:
            trace = item.trace
            record = long_term_memory.get_record(trace.trace_id)
            if record is not None:
                metadata = record.metadata
                if (
                    record.memory_type != "episodic"
                    or record.provenance != trace.provenance
                    or metadata.get("trace_id") != trace.trace_id
                    or metadata.get("episode_id") != item.episode_id
                    or metadata.get("source_event_ids") != list(item.event_ids)
                    or metadata.get("source_provenance") != trace.metadata
                    or metadata.get("ingestion_status") != "durable"
                ):
                    raise ValueError(
                        f"durable sensory trace provenance collision: {trace.trace_id}"
                    )
                stored_embedding = long_term_memory.load_tensor(
                    trace.trace_id, verify=True
                )
                if (
                    stored_embedding.shape != trace.embedding.shape
                    or stored_embedding.dtype != trace.embedding.dtype
                    or not torch.equal(stored_embedding, trace.embedding)
                ):
                    raise ValueError(
                        f"durable sensory trace tensor collision: {trace.trace_id}"
                    )
                try:
                    trace = replace(
                        trace,
                        importance=float(metadata["importance"]),
                        recency=float(metadata["recency"]),
                        uncertainty=float(metadata["uncertainty"]),
                        conflict=float(metadata["conflict"]),
                        created_step=int(metadata["created_step"]),
                        replay_count=int(metadata["replay_count"]),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"durable sensory trace scoring metadata is malformed: {trace.trace_id}"
                    ) from exc
                item = replace(item, trace=trace)
            normalized_batch.append(item)
        batch = tuple(normalized_batch)

        for item in batch:
            metadata = item.trace.metadata
            projection = metadata.get("projection")
            sources = metadata.get("archive_events")
            if (
                not isinstance(projection, dict)
                or not isinstance(projection.get("aggregator_id"), str)
                or not projection["aggregator_id"].strip()
                or not isinstance(projection.get("aggregator_version"), str)
                or not projection["aggregator_version"].strip()
                or not isinstance(sources, list)
                or not sources
            ):
                raise ValueError("candidate is missing versioned projection or source provenance")
            for source in sources:
                if (
                    not isinstance(source, dict)
                    or any(not isinstance(source.get(key), str) or not source[key].strip()
                           for key in ("event_id", "modality", "source", "encoder_id", "encoder_version"))
                    or isinstance(source.get("sequence"), bool)
                    or not isinstance(source.get("sequence"), int)
                    or source["sequence"] < 0
                    or isinstance(source.get("timestamp_ns"), bool)
                    or not isinstance(source.get("timestamp_ns"), int)
                    or source["timestamp_ns"] < 0
                ):
                    raise ValueError("candidate contains malformed archive event provenance")

        active_traces = replay_buffer.traces()
        existing = {item.trace_id: item for item in active_traces}
        if batch and active_traces and any(
            item.metadata.get("projection") is None for item in active_traces
        ):
            raise ValueError(
                "unversioned legacy traces cannot be mixed with imported sensory traces"
            )
        projections = {
            json.dumps(item.metadata.get("projection"), sort_keys=True)
            for item in active_traces
            if item.metadata.get("projection") is not None
        }
        candidate_projections = {
            json.dumps(item.trace.metadata.get("projection"), sort_keys=True)
            for item in batch
        }
        if len(projections | candidate_projections) > 1:
            raise ValueError(
                "incompatible aggregator versions cannot share one active replay buffer"
            )

        encoder_versions: dict[str, set[tuple[str, str]]] = {}
        for trace in active_traces:
            if trace.metadata.get("projection") is None:
                continue
            active_sources = trace.metadata.get("archive_events")
            if not isinstance(active_sources, list) or not active_sources:
                raise ValueError(
                    "active sensory traces have malformed encoder provenance"
                )
            for source in active_sources:
                if (
                    not isinstance(source, dict)
                    or not isinstance(source.get("modality"), str)
                    or not isinstance(source.get("encoder_id"), str)
                    or not isinstance(source.get("encoder_version"), str)
                ):
                    raise ValueError(
                        "active sensory traces have malformed encoder provenance"
                    )
                encoder_versions.setdefault(source["modality"], set()).add(
                    (source["encoder_id"], source["encoder_version"])
                )
        for item in batch:
            for source in item.trace.metadata.get("archive_events", []):
                encoder_versions.setdefault(source["modality"], set()).add(
                    (source["encoder_id"], source["encoder_version"])
                )
        if any(len(versions) > 1 for versions in encoder_versions.values()):
            raise ValueError(
                "incompatible sensory encoder versions cannot share one active replay buffer"
            )

        expected_shape = active_traces[0].embedding.shape if active_traces else None
        expected_dtype = active_traces[0].embedding.dtype if active_traces else None
        for item in batch:
            trace = item.trace
            metadata = trace.metadata
            if metadata.get("episode_id") != item.episode_id:
                raise ValueError("candidate episode provenance does not match its trace")
            event_metadata = metadata.get("archive_events")
            if (
                not isinstance(event_metadata, list)
                or tuple(
                    event.get("event_id") for event in event_metadata
                    if isinstance(event, dict)
                ) != item.event_ids
                or len(event_metadata) != len(item.event_ids)
                or len(set(item.event_ids)) != len(item.event_ids)
            ):
                raise ValueError("candidate archive-event provenance is inconsistent")
            canonical = json.dumps(
                metadata, sort_keys=True, ensure_ascii=False,
                separators=(",", ":"), allow_nan=False,
            )
            expected_id = "sensory-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if trace.provenance != canonical or trace.trace_id != expected_id:
                raise ValueError("candidate trace identity does not match its provenance")
            if expected_shape is None:
                expected_shape, expected_dtype = trace.embedding.shape, trace.embedding.dtype
            if trace.embedding.shape != expected_shape or trace.embedding.dtype != expected_dtype:
                raise ValueError("candidate embeddings are incompatible with the active replay buffer")
            current = existing.get(trace.trace_id)
            if current is not None and (
                not torch.equal(current.embedding, trace.embedding)
                or current.metadata != trace.metadata
                or current.provenance != trace.provenance
                or (
                    current.importance, current.recency, current.uncertainty,
                    current.conflict, current.created_step,
                ) != (
                    trace.importance, trace.recency, trace.uncertainty,
                    trace.conflict, trace.created_step,
                )
            ):
                raise ValueError(f"active replay trace ID collision: {trace.trace_id}")

        persisted: list[str] = []
        for item in batch:
            trace = item.trace
            try:
                long_term_memory.store_tensor(
                    trace.embedding,
                    memory_type="episodic",
                    provenance=trace.provenance,
                    metadata={
                        "trace_id": trace.trace_id,
                        "episode_id": item.episode_id,
                        "source_event_ids": list(item.event_ids),
                        "source_provenance": trace.metadata,
                        "importance": trace.importance,
                        "recency": trace.recency,
                        "uncertainty": trace.uncertainty,
                        "conflict": trace.conflict,
                        "created_step": trace.created_step,
                        "replay_count": trace.replay_count,
                        "ingestion_status": "durable",
                    },
                    memory_id=trace.trace_id,
                )
            except Exception as exc:
                raise SensoryTracePersistenceError(
                    f"long-term persistence failed for {trace.trace_id}: {exc}",
                    persisted,
                ) from exc
            persisted.append(trace.trace_id)

        before = set(existing)
        evicted = replay_buffer.add_many(tuple(item.trace for item in batch))
        after = {item.trace_id for item in replay_buffer.traces()}
        inserted = tuple(
            trace_id for trace_id in trace_ids if trace_id not in before and trace_id in after
        )
        already_present = tuple(
            trace_id for trace_id in trace_ids if trace_id in before and trace_id in after
        )
        return SensoryTraceIngestionReport(
            candidate_trace_ids=tuple(trace_ids),
            persisted_memory_ids=tuple(persisted),
            inserted_trace_ids=inserted,
            already_present_trace_ids=already_present,
            evicted_trace_ids=tuple(evicted),
        )

    def recover_persisted(
        self,
        trace_ids: Sequence[str],
        *,
        long_term_memory: LongTermMemory,
        replay_buffer: HippocampalEpisodicReplayBuffer,
    ) -> SensoryTraceIngestionReport:
        """Rebuild candidates from durable LTM records after an interrupted commit."""
        if not isinstance(long_term_memory, LongTermMemory):
            raise TypeError("long_term_memory must be a LongTermMemory")
        requested_ids = tuple(trace_ids)
        if len(requested_ids) > 128:
            raise ValueError("recovery request exceeds the 128-trace bound")
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("recovery request contains duplicate trace IDs")
        candidates = []
        for trace_id in requested_ids:
            record = long_term_memory.get_record(trace_id)
            if record is None:
                raise KeyError(f"persisted sensory trace not found: {trace_id}")
            metadata = record.metadata
            if record.memory_type != "episodic" or metadata.get("ingestion_status") != "durable":
                raise ValueError(f"memory record is not a durable sensory trace: {trace_id}")
            provenance = metadata.get("source_provenance")
            event_ids = metadata.get("source_event_ids")
            episode_id = metadata.get("episode_id")
            if (
                not isinstance(provenance, dict)
                or not isinstance(event_ids, list)
                or not event_ids
                or any(not isinstance(value, str) or not value for value in event_ids)
                or not isinstance(episode_id, str)
                or not episode_id
            ):
                raise ValueError(f"persisted sensory provenance is malformed: {trace_id}")
            canonical = json.dumps(
                provenance, sort_keys=True, ensure_ascii=False,
                separators=(",", ":"), allow_nan=False,
            )
            if canonical != record.provenance:
                raise ValueError(f"persisted sensory provenance mismatch: {trace_id}")
            trace = EpisodicTensorTrace(
                trace_id=trace_id,
                embedding=long_term_memory.load_tensor(trace_id, verify=True),
                importance=float(metadata["importance"]),
                recency=float(metadata["recency"]),
                uncertainty=float(metadata["uncertainty"]),
                conflict=float(metadata["conflict"]),
                created_step=int(metadata["created_step"]),
                provenance=canonical,
                replay_count=int(metadata["replay_count"]),
                metadata=provenance,
            )
            candidates.append(SensoryTraceCandidate(
                trace=trace, episode_id=episode_id, event_ids=tuple(event_ids)
            ))
        return self.commit(
            candidates,
            long_term_memory=long_term_memory,
            replay_buffer=replay_buffer,
        )


__all__ = [
    "TraceEncoder",
    "SensoryTraceCandidate",
    "SensoryTraceIngestionReport",
    "SensoryTracePersistenceError",
    "SensoryHippocampalReplayBridge",
]
