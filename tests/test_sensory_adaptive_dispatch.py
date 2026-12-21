from dataclasses import dataclass

import pytest

from perception import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensorBatch,
    SensorModality,
    SensorPacket,
    SensorStatus,
    SensoryCortex,
)
from perception.sensory_adaptive_dispatch import process_adaptive


class StubEncoder:
    def __init__(self):
        self.calls = 0
        self._descriptor = EncoderDescriptor(
            modality=SensorModality.TEXT,
            encoder_id="stub",
            version="1",
            output_dim=2,
        )

    @property
    def descriptor(self):
        return self._descriptor

    def encode(self, packet):
        self.calls += 1
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=(0.2, 0.8),
        )


@dataclass(frozen=True)
class Decision:
    modality: SensorModality
    timestamp_ns: int
    should_process: bool


class StubController:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.calls = []

    def evaluate(self, modality, timestamp_ns, **scores):
        self.calls.append((modality, timestamp_ns, scores))
        return Decision(modality, timestamp_ns, self.allowed)


def packet(sequence=0, **metadata):
    return SensorPacket(
        modality=SensorModality.TEXT,
        timestamp_ns=100 + sequence,
        sequence=sequence,
        source="text-input",
        status=SensorStatus.VALID,
        payload="hello",
        metadata=metadata,
    )


def test_adaptive_dispatch_skips_encoder_for_deferred_packets():
    cortex = SensoryCortex()
    encoder = StubEncoder()
    cortex.register_encoder(encoder)
    controller = StubController(allowed=False)

    result = process_adaptive(cortex, SensorBatch((packet(),)), controller)

    assert encoder.calls == 0
    assert result.encoded.signals == ()
    assert result.deferred_packets == (packet(),)
    assert len(result.decisions) == 1


def test_adaptive_dispatch_encodes_allowed_packet_and_passes_scores():
    cortex = SensoryCortex()
    encoder = StubEncoder()
    cortex.register_encoder(encoder)
    controller = StubController(allowed=True)
    observation = packet(2, prediction_error=0.7, novelty=0.4, quality=0.9)

    result = process_adaptive(cortex, SensorBatch((observation,)), controller)

    assert encoder.calls == 1
    assert len(result.encoded.signals) == 1
    assert result.deferred_packets == ()
    assert controller.calls[0][2] == {
        "prediction_error": 0.7,
        "novelty": 0.4,
        "quality": 0.9,
    }


def test_invalid_and_unsupported_packets_bypass_scheduler():
    cortex = SensoryCortex()
    controller = StubController()
    invalid = SensorPacket.unavailable(
        SensorModality.TEXT, source="text-input", status=SensorStatus.UNAVAILABLE
    )
    unsupported = SensorPacket(
        modality=SensorModality.TOUCH,
        timestamp_ns=10,
        sequence=1,
        source="touch-array",
        status=SensorStatus.VALID,
        payload=b"raw",
    )

    result = process_adaptive(
        cortex, SensorBatch((invalid, unsupported)), controller
    )

    assert controller.calls == []
    assert result.encoded.invalid_packets == (invalid,)
    assert result.encoded.unsupported_packets == (unsupported,)


def test_decision_provenance_must_match_packet():
    class WrongController:
        def evaluate(self, modality, timestamp_ns, **scores):
            return Decision(SensorModality.CAMERA, timestamp_ns, True)

    cortex = SensoryCortex()
    cortex.register_encoder(StubEncoder())
    with pytest.raises(ValueError, match="modality"):
        process_adaptive(cortex, SensorBatch((packet(),)), WrongController())


def test_adaptive_dispatch_requires_valid_contracts():
    with pytest.raises(TypeError):
        process_adaptive(object(), SensorBatch(()), StubController())
