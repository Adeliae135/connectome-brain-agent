"""Synchronous orchestration for bounded, adaptive sensory processing.

The runtime coordinates capture, bounded buffering, and SensoryCortex dispatch.
It deliberately does not create background threads or claim to adapt hardware
capture cadence; callers control when step() is invoked.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .contracts import SensorAdapter, SensorBatch, SensorPacket
from .sensory_adaptive_dispatch import ScheduledSensoryCortexBatch, process_adaptive
from .sensory_budget import BoundedSensoryQueue, OverflowPolicy
from .sensory_cortex import SensoryCortex
from .top_down_prediction import SensoryPredictionError, TopDownPredictionBuffer
from .contracts import SensorModality


ScoreProvider = Callable[[SensorPacket], Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class SensoryStreamStep:
    """Observable result and bounded-queue counters for one capture cycle."""

    captured_batch: SensorBatch
    scheduled: ScheduledSensoryCortexBatch
    queue_depth: int
    dropped_count: int
    rejected_count: int
    prediction_errors: tuple[SensoryPredictionError, ...] = ()

    @property
    def encoded_signals(self):
        return self.scheduled.encoded.signals

    @property
    def deferred_packets(self) -> tuple[SensorPacket, ...]:
        return self.scheduled.deferred_packets


class SensoryStreamRuntime:
    """Coordinate one capture cycle with bounded adaptive cortex dispatch.

    A step reads one SensorBatch, optionally attaches caller-computed urgency
    metadata, queues packets, and dispatches the drained batch. Deferred packets
    are reported explicitly and are not silently retried with stale timestamps.
    """

    _SCORE_KEYS = frozenset({"prediction_error", "novelty", "quality"})

    def __init__(
        self,
        adapter: SensorAdapter,
        cortex: SensoryCortex,
        controller,
        *,
        queue_capacity: int = 256,
        overflow: OverflowPolicy = OverflowPolicy.DROP_OLDEST,
        score_provider: ScoreProvider | None = None,
        top_down_predictions: TopDownPredictionBuffer | None = None,
    ) -> None:
        if not callable(getattr(adapter, "read_all", None)):
            raise TypeError("adapter must provide read_all()")
        if not isinstance(cortex, SensoryCortex):
            raise TypeError("cortex must be a SensoryCortex")
        if not callable(getattr(controller, "evaluate", None)):
            raise TypeError("controller must provide evaluate(...)")
        if score_provider is not None and not callable(score_provider):
            raise TypeError("score_provider must be callable")
        if top_down_predictions is not None and not isinstance(top_down_predictions, TopDownPredictionBuffer):
            raise TypeError("top_down_predictions must be a TopDownPredictionBuffer or None")
        self.adapter = adapter
        self.cortex = cortex
        self.controller = controller
        self.score_provider = score_provider
        self.top_down_predictions = top_down_predictions
        self._latest_top_down_errors: dict[SensorModality, tuple[str, str, float]] = {}
        self.queue: BoundedSensoryQueue[SensorPacket] = BoundedSensoryQueue(
            queue_capacity, overflow=overflow
        )

    def _with_scores(self, packet: SensorPacket) -> SensorPacket:
        if not packet.is_valid:
            return packet
        scores: dict[str, float] = {}
        if self.score_provider is not None:
            provided = self.score_provider(packet)
            if not isinstance(provided, Mapping):
                raise TypeError("score_provider must return a mapping")
            scores.update(provided)
        previous = self._latest_top_down_errors.get(packet.modality)
        descriptor = self.cortex.encoder_descriptor(packet.modality)
        if previous is not None:
            if descriptor is not None and (previous[0], previous[1]) == (descriptor.encoder_id, descriptor.version):
                scores["prediction_error"] = max(float(scores.get("prediction_error", 0.0)), previous[2])
            else:
                self._latest_top_down_errors.pop(packet.modality, None)
        if not scores:
            return packet
        unknown = set(scores) - self._SCORE_KEYS
        if unknown:
            raise ValueError(f"unsupported sensory score keys: {sorted(unknown)}")
        metadata = dict(packet.metadata)
        metadata.update(scores)
        return SensorPacket(
            modality=packet.modality,
            timestamp_ns=packet.timestamp_ns,
            sequence=packet.sequence,
            source=packet.source,
            status=packet.status,
            payload=packet.payload,
            metadata=metadata,
            error=packet.error,
            monotonic_ns=packet.monotonic_ns,
        )

    def _update_top_down_feedback(self, scheduled: ScheduledSensoryCortexBatch) -> tuple[SensoryPredictionError, ...]:
        if self.top_down_predictions is None:
            return ()
        observations: list[SensoryPredictionError] = []
        for signal in scheduled.encoded.signals:
            result = self.top_down_predictions.compare(signal)
            if result is None:
                continue
            observations.append(result)
            self._latest_top_down_errors[signal.modality] = (
                signal.encoder_id, signal.encoder_version, result.precision_weighted_error
            )
        return tuple(observations)

    def step(self) -> SensoryStreamStep:
        """Capture and process one cycle; capture exceptions remain adapter-owned."""
        captured = self.adapter.read_all()
        if not isinstance(captured, SensorBatch):
            raise TypeError("adapter.read_all() must return SensorBatch")

        for packet in captured.packets:
            self.queue.push(self._with_scores(packet))

        queued: list[SensorPacket] = []
        while True:
            packet = self.queue.pop()
            if packet is None:
                break
            queued.append(packet)

        batch = SensorBatch(tuple(queued), timestamp_ns=captured.timestamp_ns)
        scheduled = process_adaptive(self.cortex, batch, self.controller)
        prediction_errors: tuple[SensoryPredictionError, ...] = ()
        if self.top_down_predictions is not None:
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
            captured_batch=captured,
            scheduled=scheduled,
            queue_depth=len(self.queue),
            dropped_count=self.queue.dropped_count,
            rejected_count=self.queue.rejected_count,
            prediction_errors=prediction_errors,
        )


__all__ = ["SensoryStreamRuntime", "SensoryStreamStep"]
