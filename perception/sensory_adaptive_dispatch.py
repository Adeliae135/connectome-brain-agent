"""Optional adaptive compute gating for SensoryCortex encoder dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from .sensory_cortex import SensoryCortexBatch


class ProcessingDecision(Protocol):
    should_process: bool
    modality: SensorModality
    timestamp_ns: int


class SensoryProcessingController(Protocol):
    """Duck-typed controller contract; implementations own their policy/state."""

    def evaluate(
        self,
        modality: SensorModality,
        timestamp_ns: int,
        *,
        prediction_error: float,
        novelty: float,
        quality: float,
    ) -> ProcessingDecision:
        ...


@dataclass(frozen=True, slots=True)
class ScheduledSensoryCortexBatch:
    """Encoded result plus valid observations deferred by the compute gate."""

    encoded: SensoryCortexBatch
    deferred_packets: tuple[SensorPacket, ...]
    decisions: tuple[ProcessingDecision, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "deferred_packets", tuple(self.deferred_packets))
        object.__setattr__(self, "decisions", tuple(self.decisions))


def process_adaptive(
    cortex: Any,
    batch: SensorBatch,
    controller: SensoryProcessingController,
) -> ScheduledSensoryCortexBatch:
    """Gate registered, valid observations before expensive encoder execution.

    Prediction error, novelty, and quality are caller-supplied metadata values
    calibrated to [0, 1]. Invalid and unsupported packets bypass the gate so
    the ordinary SensoryCortex result continues to report them explicitly.
    """
    from .sensory_cortex import SensoryCortex

    if not isinstance(cortex, SensoryCortex):
        raise TypeError("cortex must be a SensoryCortex")
    if not isinstance(batch, SensorBatch):
        raise TypeError("batch must be a SensorBatch")
    if not callable(getattr(controller, "evaluate", None)):
        raise TypeError("controller must provide evaluate(...)")

    process_packets: list[SensorPacket] = []
    deferred: list[SensorPacket] = []
    decisions: list[ProcessingDecision] = []

    for packet in batch.packets:
        if packet.status is not SensorStatus.VALID or packet.modality not in cortex.registered_modalities:
            process_packets.append(packet)
            continue
        decision = controller.evaluate(
            packet.modality,
            packet.timestamp_ns,
            prediction_error=packet.metadata.get("prediction_error", 0.0),
            novelty=packet.metadata.get("novelty", 0.0),
            quality=packet.metadata.get("quality", 1.0),
        )
        if not isinstance(getattr(decision, "should_process", None), bool):
            raise TypeError("controller decisions must expose a boolean should_process")
        if getattr(decision, "modality", packet.modality) is not packet.modality:
            raise ValueError("controller decision modality does not match its packet")
        if getattr(decision, "timestamp_ns", packet.timestamp_ns) != packet.timestamp_ns:
            raise ValueError("controller decision timestamp does not match its packet")
        decisions.append(decision)
        (process_packets if decision.should_process else deferred).append(packet)

    encoded = cortex.process(SensorBatch(tuple(process_packets), timestamp_ns=batch.timestamp_ns))
    return ScheduledSensoryCortexBatch(encoded, tuple(deferred), tuple(decisions))


__all__ = [
    "ProcessingDecision",
    "ScheduledSensoryCortexBatch",
    "SensoryProcessingController",
    "process_adaptive",
]
