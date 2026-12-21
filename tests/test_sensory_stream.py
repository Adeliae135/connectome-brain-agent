from dataclasses import dataclass

import pytest
import torch

from perception.contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
)
from perception.sensory_stream import SensoryStreamRuntime
from perception.sensory_budget import OverflowPolicy


@dataclass(frozen=True)
class Decision:
    modality: SensorModality
    timestamp_ns: int
    should_process: bool


class Controller:
    def evaluate(self, modality, timestamp_ns, *, prediction_error, novelty, quality):
        return Decision(modality, timestamp_ns, novelty >= 0.5)


class Encoder:
    def __init__(self):
        self.descriptor = EncoderDescriptor(
            modality=SensorModality.SCREEN,
            encoder_id="test-screen",
            version="1",
            output_dim=2,
        )
        self.calls = 0

    def encode(self, packet):
        self.calls += 1
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=torch.tensor([1.0, 0.0]),
        )


class Adapter:
    def __init__(self, packets):
        self.packets = tuple(packets)

    def read_all(self):
        return SensorBatch(self.packets, timestamp_ns=100)


def packet(sequence, *, timestamp=None, status=SensorStatus.VALID):
    kwargs = dict(
        modality=SensorModality.SCREEN,
        timestamp_ns=sequence + 1 if timestamp is None else timestamp,
        sequence=sequence,
        source="test-screen",
        status=status,
    )
    if status is SensorStatus.VALID:
        kwargs["payload"] = b"frame"
    return SensorPacket(**kwargs)


def test_runtime_dispatches_only_packets_allowed_by_controller():
    encoder = Encoder()
    cortex = SensoryCortex()
    cortex.register_encoder(encoder)
    runtime = SensoryStreamRuntime(
        Adapter([packet(0), packet(1)]),
        cortex,
        Controller(),
        score_provider=lambda item: {"novelty": 1.0 if item.sequence == 0 else 0.0},
    )

    result = runtime.step()

    assert len(result.encoded_signals) == 1
    assert result.encoded_signals[0].sequence == 0
    assert [item.sequence for item in result.deferred_packets] == [1]
    assert encoder.calls == 1
    assert result.queue_depth == 0


def test_runtime_preserves_invalid_packets_for_explicit_reporting():
    cortex = SensoryCortex()
    runtime = SensoryStreamRuntime(
        Adapter([packet(0, status=SensorStatus.UNAVAILABLE)]),
        cortex,
        Controller(),
    )

    result = runtime.step()

    assert len(result.scheduled.encoded.invalid_packets) == 1
    assert result.scheduled.encoded.invalid_packets[0].status is SensorStatus.UNAVAILABLE


def test_runtime_applies_bounded_queue_overflow_policy():
    packets = [packet(i) for i in range(3)]
    runtime = SensoryStreamRuntime(
        Adapter(packets),
        SensoryCortex(),
        Controller(),
        queue_capacity=2,
        overflow=OverflowPolicy.DROP_OLDEST,
    )

    result = runtime.step()

    assert result.dropped_count == 1
    assert result.rejected_count == 0
    assert result.queue_depth == 0
    assert [item.sequence for item in result.scheduled.encoded.unsupported_packets] == [1, 2]


def test_score_provider_rejects_unknown_fields():
    runtime = SensoryStreamRuntime(
        Adapter([packet(0)]),
        SensoryCortex(),
        Controller(),
        score_provider=lambda _: {"confidence_magic": 1.0},
    )

    with pytest.raises(ValueError, match="unsupported sensory score keys"):
        runtime.step()
