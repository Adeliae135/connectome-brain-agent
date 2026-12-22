"""Synchronous adaptive sensory capture and processing runtime."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable, Mapping

from .contracts import SensorAdapter, SensorBatch, SensorModality, SensorPacket
from .sensory_adaptive_dispatch import ScheduledSensoryCortexBatch, process_adaptive
from .sensory_budget import BoundedSensoryQueue, OverflowPolicy
from .sensory_cortex import SensoryCortex
from .top_down_prediction import SensoryPredictionError, TopDownPredictionBuffer
from .top_down_learning import TopDownLearningObservation

ScoreProvider = Callable[[SensorPacket], Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class ArchivedSensoryEvent:
    """Stable link from a persisted raw event to its originating sensor packet."""

    event_id: str
    episode_id: str
    modality: SensorModality
    source: str
    sequence: int
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class SensoryStreamStep:
    captured_batch: SensorBatch
    scheduled: ScheduledSensoryCortexBatch
    queue_depth: int
    dropped_count: int
    rejected_count: int
    requested_modalities: tuple[SensorModality, ...] = ()
    capture_cadence_supported: bool = False
    prediction_errors: tuple[SensoryPredictionError, ...] = ()
    prediction_learning: tuple[TopDownLearningObservation, ...] = ()
    archived_event_ids: tuple[str, ...] = ()
    archived_events: tuple[ArchivedSensoryEvent, ...] = ()

    @property
    def plasticity_modulators(self) -> tuple[tuple[SensorModality, float], ...]:
        """Positive prediction-error salience values for explicit local-plasticity use."""
        return tuple(
            (item.prediction_error.modality, item.plasticity_modulator)
            for item in self.prediction_learning
        )

    @property
    def encoded_signals(self):
        return self.scheduled.encoded.signals

    @property
    def deferred_packets(self) -> tuple[SensorPacket, ...]:
        return self.scheduled.deferred_packets


class SensoryStreamRuntime:
    """Capture due modalities, dispatch encoders, and feed back temporal error.

    Prediction error is computed after encoding and can only influence a later
    capture cycle. Selective adapters avoid invoking non-due hardware callbacks.
    """

    _SCORE_KEYS = frozenset({"prediction_error", "novelty", "quality"})

    def __init__(
        self, adapter: SensorAdapter, cortex: SensoryCortex, controller, *,
        queue_capacity: int = 256, overflow: OverflowPolicy = OverflowPolicy.DROP_OLDEST,
        score_provider: ScoreProvider | None = None, temporal_feedback=None,
        capture_modalities: Iterable[SensorModality] | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        top_down_predictions: TopDownPredictionBuffer | None = None,
        top_down_learning_runtime=None,
        sensory_archive=None,
        archive_episode_id: str | Callable[[SensorPacket], str] | None = None,
        archive_payload_encoder: Callable[[SensorPacket], bytes] | None = None,
    ) -> None:
        if not callable(getattr(adapter, "read_all", None)):
            raise TypeError("adapter must provide read_all()")
        if not isinstance(cortex, SensoryCortex):
            raise TypeError("cortex must be a SensoryCortex")
        if not callable(getattr(controller, "evaluate", None)):
            raise TypeError("controller must provide evaluate(...)")
        if score_provider is not None and not callable(score_provider):
            raise TypeError("score_provider must be callable")
        if temporal_feedback is not None and not callable(getattr(temporal_feedback, "observe", None)):
            raise TypeError("temporal_feedback must provide observe(signal)")
        if not callable(clock_ns):
            raise TypeError("clock_ns must be callable")
        if sensory_archive is not None and not callable(getattr(sensory_archive, "store_event", None)):
            raise TypeError("sensory_archive must provide store_event(...)")
        if sensory_archive is not None and not (
            isinstance(archive_episode_id, str) and archive_episode_id.strip()
            or callable(archive_episode_id)
        ):
            raise ValueError("archive_episode_id must be a non-empty string or callable when archiving is enabled")
        if archive_payload_encoder is not None and not callable(archive_payload_encoder):
            raise TypeError("archive_payload_encoder must be callable")
        if sensory_archive is None and (archive_episode_id is not None or archive_payload_encoder is not None):
            raise ValueError("archive options require sensory_archive")
        if top_down_predictions is not None and not isinstance(top_down_predictions, TopDownPredictionBuffer):
            raise TypeError("top_down_predictions must be a TopDownPredictionBuffer or None")
        if top_down_learning_runtime is not None:
            if not callable(getattr(top_down_learning_runtime, "observe", None)):
                raise TypeError("top_down_learning_runtime must provide observe(signal)")
            runtime_buffer = getattr(top_down_learning_runtime, "buffer", None)
            if not isinstance(runtime_buffer, TopDownPredictionBuffer):
                raise TypeError("top_down_learning_runtime must expose a TopDownPredictionBuffer")
            if top_down_predictions is not None and top_down_predictions is not runtime_buffer:
                raise ValueError("top_down_predictions must be the learning runtime's own buffer")

        self.capture_cadence_supported = callable(getattr(adapter, "read_modalities", None))
        configured = capture_modalities
        if configured is None:
            configured = getattr(adapter, "configured_modalities", None)
        if configured is None:
            configured = tuple(SensorModality)
        configured = tuple(configured)
        if any(not isinstance(item, SensorModality) for item in configured):
            raise TypeError("capture_modalities must contain SensorModality values")
        if len(set(configured)) != len(configured):
            raise ValueError("capture_modalities must not contain duplicates")

        self.adapter, self.cortex, self.controller = adapter, cortex, controller
        self.sensory_archive = sensory_archive
        self.archive_episode_id = archive_episode_id
        self.archive_payload_encoder = archive_payload_encoder
        self.score_provider, self.temporal_feedback = score_provider, temporal_feedback
        self.top_down_learning_runtime = top_down_learning_runtime
        self.top_down_predictions = (
            top_down_learning_runtime.buffer
            if top_down_learning_runtime is not None
            else top_down_predictions
        )
        self._latest_top_down_errors: dict[SensorModality, tuple[str, str, float]] = {}
        self.capture_modalities, self.clock_ns = configured, clock_ns
        self._next_capture_ns: dict[SensorModality, int] = {}
        self._last_clock_ns: int | None = None
        self._latest_prediction_errors: dict[SensorModality, tuple[str, str, float]] = {}
        self.queue: BoundedSensoryQueue[SensorPacket] = BoundedSensoryQueue(
            queue_capacity, overflow=overflow
        )

    def _now_ns(self) -> int:
        now = self.clock_ns()
        if isinstance(now, bool) or not isinstance(now, int) or now < 0:
            raise ValueError("clock_ns must return a non-negative integer")
        if self._last_clock_ns is not None and now < self._last_clock_ns:
            raise ValueError("monotonic clock must not move backwards")
        self._last_clock_ns = now
        return now

    def _initial_interval_ns(self) -> int:
        interval = getattr(getattr(self.controller, "policy", None), "initial_interval_ns", 100_000_000)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
            raise ValueError("controller initial interval must be a positive integer")
        return interval

    def _due_modalities(self, now_ns: int) -> tuple[SensorModality, ...]:
        return tuple(
            modality for modality in self.capture_modalities
            if modality not in self._next_capture_ns or now_ns >= self._next_capture_ns[modality]
        )

    def _with_scores(self, packet: SensorPacket) -> SensorPacket:
        if not packet.is_valid:
            return packet
        scores: dict[str, float] = {}
        previous = self._latest_prediction_errors.get(packet.modality)
        descriptor = self.cortex.encoder_descriptor(packet.modality)
        if previous is not None and descriptor is not None:
            if (previous[0], previous[1]) == (descriptor.encoder_id, descriptor.version):
                scores["prediction_error"] = previous[2]
            else:
                self._latest_prediction_errors.pop(packet.modality, None)
        previous_top_down = self._latest_top_down_errors.get(packet.modality)
        if previous_top_down is not None:
            if descriptor is not None and (previous_top_down[0], previous_top_down[1]) == (
                descriptor.encoder_id, descriptor.version
            ):
                scores["prediction_error"] = max(scores.get("prediction_error", 0.0), previous_top_down[2])
            else:
                self._latest_top_down_errors.pop(packet.modality, None)
        if self.score_provider is not None:
            supplied = self.score_provider(packet)
            if not isinstance(supplied, Mapping):
                raise TypeError("score_provider must return a mapping")
            unknown = set(supplied) - self._SCORE_KEYS
            if unknown:
                raise ValueError(f"unsupported sensory score keys: {sorted(unknown)}")
            scores.update(supplied)
        metadata = dict(packet.metadata)
        metadata.update(scores)
        return SensorPacket(
            modality=packet.modality, timestamp_ns=packet.timestamp_ns,
            sequence=packet.sequence, source=packet.source, status=packet.status,
            payload=packet.payload, metadata=metadata, error=packet.error,
            monotonic_ns=packet.monotonic_ns,
        )

    def _update_deadlines(self, requested, scheduled, now_ns: int) -> None:
        intervals = {
            decision.modality: decision.recommended_interval_ns
            for decision in scheduled.decisions
            if isinstance(getattr(decision, "recommended_interval_ns", None), int)
            and not isinstance(decision.recommended_interval_ns, bool)
            and decision.recommended_interval_ns > 0
        }
        fallback = self._initial_interval_ns()
        for modality in requested:
            self._next_capture_ns[modality] = now_ns + intervals.get(modality, fallback)

    @staticmethod
    def _archive_modality(modality: SensorModality) -> str:
        if modality in (SensorModality.SCREEN, SensorModality.CAMERA):
            return "vision"
        if modality in (SensorModality.MICROPHONE, SensorModality.SYSTEM_AUDIO):
            return "audio"
        if modality is SensorModality.TEXT:
            return "text"
        if modality is SensorModality.ACTION:
            return "action"
        return "other"

    def _archive_captured_batch(self, captured: SensorBatch) -> tuple[ArchivedSensoryEvent, ...]:
        """Persist valid raw payloads before queueing or encoder-side filtering."""
        if self.sensory_archive is None:
            return ()
        archived_events = []
        for packet in captured.valid_packets:
            payload = (
                self.archive_payload_encoder(packet)
                if self.archive_payload_encoder is not None
                else packet.payload
            )
            if not isinstance(payload, bytes):
                raise TypeError(
                    "sensory archive payloads must be bytes; provide archive_payload_encoder for other payload types"
                )
            episode_id = (
                self.archive_episode_id(packet)
                if callable(self.archive_episode_id)
                else self.archive_episode_id
            )
            metadata = dict(packet.metadata)
            metadata.update({
                "source": packet.source,
                "sensor_modality": packet.modality.value,
                "sequence": packet.sequence,
                "status": packet.status.value,
            })
            if packet.error is not None:
                metadata["error"] = packet.error
            if packet.monotonic_ns is not None:
                metadata["monotonic_ns"] = packet.monotonic_ns
            duration_ns = metadata.get("duration_ns", 0)
            if isinstance(duration_ns, bool) or not isinstance(duration_ns, int) or duration_ns < 0:
                raise ValueError("packet metadata duration_ns must be a non-negative integer")
            media_type = metadata.get("media_type", "application/octet-stream")
            record = self.sensory_archive.store_event(
                payload,
                episode_id=episode_id,
                modality=self._archive_modality(packet.modality),
                timestamp_ns=packet.timestamp_ns,
                duration_ns=duration_ns,
                media_type=media_type,
                metadata=metadata,
            )
            archived_events.append(ArchivedSensoryEvent(
                event_id=record.event_id,
                episode_id=episode_id,
                modality=packet.modality,
                source=packet.source,
                sequence=packet.sequence,
                timestamp_ns=packet.timestamp_ns,
            ))
        return tuple(archived_events)

    def _update_temporal_feedback(self, scheduled: ScheduledSensoryCortexBatch) -> None:
        if self.temporal_feedback is None:
            return
        for signal in scheduled.encoded.signals:
            result = self.temporal_feedback.observe(signal)
            if getattr(result, "ready", False):
                error = getattr(result, "normalized_error", None)
                if isinstance(error, bool) or not isinstance(error, (int, float)) or not 0.0 <= error <= 1.0:
                    raise ValueError("temporal feedback must return normalized_error in [0, 1]")
                self._latest_prediction_errors[signal.modality] = (
                    signal.encoder_id, signal.encoder_version, float(error)
                )

    def step(self) -> SensoryStreamStep:
        now_ns = self._now_ns()
        if self.capture_cadence_supported:
            requested = self._due_modalities(now_ns)
            captured = self.adapter.read_modalities(requested)
        else:
            requested = self.capture_modalities
            captured = self.adapter.read_all()
        if not isinstance(captured, SensorBatch):
            raise TypeError("sensor adapter must return SensorBatch")

        archived_events = self._archive_captured_batch(captured)
        archived_event_ids = tuple(item.event_id for item in archived_events)
        for packet in captured.packets:
            self.queue.push(self._with_scores(packet))
        queued = []
        while True:
            packet = self.queue.pop()
            if packet is None:
                break
            queued.append(packet)

        scheduled = process_adaptive(
            self.cortex, SensorBatch(tuple(queued), timestamp_ns=captured.timestamp_ns),
            self.controller,
        )
        if self.capture_cadence_supported:
            self._update_deadlines(requested, scheduled, now_ns)
        self._update_temporal_feedback(scheduled)
        prediction_errors: tuple[SensoryPredictionError, ...] = ()
        prediction_learning: tuple[TopDownLearningObservation, ...] = ()
        if self.top_down_learning_runtime is not None:
            learned: list[TopDownLearningObservation] = []
            for signal in scheduled.encoded.signals:
                result = self.top_down_learning_runtime.observe(signal)
                if result is not None:
                    learned.append(result)
                    error = result.prediction_error
                    self._latest_top_down_errors[signal.modality] = (
                        signal.encoder_id, signal.encoder_version, error.precision_weighted_error
                    )
            prediction_learning = tuple(learned)
            prediction_errors = tuple(item.prediction_error for item in learned)
        elif self.top_down_predictions is not None:
            observations: list[SensoryPredictionError] = []
            for signal in scheduled.encoded.signals:
                error = self.top_down_predictions.compare(signal)
                if error is not None:
                    observations.append(error)
                    self._latest_top_down_errors[signal.modality] = (
                        signal.encoder_id, signal.encoder_version, error.precision_weighted_error
                    )
            prediction_errors = tuple(observations)
        return SensoryStreamStep(
            captured_batch=captured, scheduled=scheduled, queue_depth=len(self.queue),
            dropped_count=self.queue.dropped_count, rejected_count=self.queue.rejected_count,
            requested_modalities=requested,
            capture_cadence_supported=self.capture_cadence_supported,
            prediction_errors=prediction_errors,
            prediction_learning=prediction_learning,
            archived_event_ids=archived_event_ids,
            archived_events=archived_events,
        )


__all__ = ["ArchivedSensoryEvent", "SensoryStreamRuntime", "SensoryStreamStep"]
