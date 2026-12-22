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


from perception.top_down_prediction import TopDownPredictionBuffer, TopDownSensoryPrediction


def test_top_down_prediction_error_flows_back_into_next_processing_cycle():
    class SequenceAdapter:
        def __init__(self):
            self.sequence = 0

        def read_all(self):
            self.sequence += 1
            return SensorBatch(
                (packet(self.sequence - 1, timestamp=self.sequence),),
                timestamp_ns=self.sequence,
            )

    class RecordingController:
        def __init__(self):
            self.errors = []

        def evaluate(self, modality, timestamp_ns, *, prediction_error, novelty, quality):
            self.errors.append(prediction_error)
            return Decision(modality, timestamp_ns, True)

    encoder = Encoder()
    cortex = SensoryCortex()
    cortex.register_encoder(encoder)
    predictions = TopDownPredictionBuffer()
    predictions.publish(TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=1,
        generated_timestamp_ns=0,
        source_region="association_cortex",
        encoder_id=encoder.descriptor.encoder_id,
        encoder_version=encoder.descriptor.version,
        expected_representation=torch.tensor([-1.0, 0.0]),
        confidence=1.0,
    ))
    controller = RecordingController()
    runtime = SensoryStreamRuntime(
        SequenceAdapter(), cortex, controller, top_down_predictions=predictions
    )

    first = runtime.step()
    assert len(first.prediction_errors) == 1
    assert first.prediction_errors[0].precision_weighted_error == pytest.approx(1.0)
    assert controller.errors == [0.0]

    runtime.step()
    assert controller.errors[-1] == pytest.approx(1.0)


def test_top_down_prediction_error_is_discarded_after_encoder_version_change():
    encoder = Encoder()
    cortex = SensoryCortex()
    cortex.register_encoder(encoder)
    predictions = TopDownPredictionBuffer()
    predictions.publish(TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=1,
        generated_timestamp_ns=0,
        source_region="association_cortex",
        encoder_id=encoder.descriptor.encoder_id,
        encoder_version="old-version",
        expected_representation=torch.tensor([1.0, 0.0]),
    ))
    runtime = SensoryStreamRuntime(
        Adapter([packet(0, timestamp=1)]), cortex, Controller(),
        score_provider=lambda _: {"novelty": 1.0},
        top_down_predictions=predictions,
    )

    result = runtime.step()

    assert result.prediction_errors == ()
    assert predictions.discarded_incompatible == 1


def test_explicit_score_provider_overrides_cached_top_down_prediction_error():
    class SequenceAdapter:
        def __init__(self):
            self.sequence = 0

        def read_all(self):
            self.sequence += 1
            return SensorBatch(
                (packet(self.sequence - 1, timestamp=self.sequence),),
                timestamp_ns=self.sequence,
            )

    class RecordingController:
        def __init__(self):
            self.errors = []

        def evaluate(self, modality, timestamp_ns, *, prediction_error, novelty, quality):
            self.errors.append(prediction_error)
            return Decision(modality, timestamp_ns, True)

    encoder = Encoder()
    cortex = SensoryCortex()
    cortex.register_encoder(encoder)
    predictions = TopDownPredictionBuffer()
    predictions.publish(TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=1,
        generated_timestamp_ns=0,
        source_region="association_cortex",
        encoder_id=encoder.descriptor.encoder_id,
        encoder_version=encoder.descriptor.version,
        expected_representation=torch.tensor([-1.0, 0.0]),
    ))
    controller = RecordingController()
    runtime = SensoryStreamRuntime(
        SequenceAdapter(), cortex, controller,
        score_provider=lambda _: {"prediction_error": 0.25},
        top_down_predictions=predictions,
    )
    runtime.step()
    runtime.step()
    assert controller.errors[-1] == pytest.approx(0.25)


def test_sensory_stream_runs_online_top_down_learning_and_exposes_plasticity_signal():
    from perception.top_down_learning import TopDownSensoryLearningRuntime

    class SequenceAdapter:
        def read_all(self):
            return SensorBatch(
                (packet(0, timestamp=1),),
                timestamp_ns=1,
            )

    encoder = Encoder()
    cortex = SensoryCortex()
    cortex.register_encoder(encoder)
    learning = TopDownSensoryLearningRuntime()
    learning.register_predictor(
        SensorModality.SCREEN,
        encoder.descriptor.encoder_id,
        encoder.descriptor.version,
        context_dim=3,
        embedding_dim=2,
        hidden_dim=8,
    )
    learning.publish(
        torch.tensor([0.2, -0.1, 0.7]),
        modality=SensorModality.SCREEN,
        target_timestamp_ns=1,
        generated_timestamp_ns=0,
        source_region="association_cortex",
        encoder_id=encoder.descriptor.encoder_id,
        encoder_version=encoder.descriptor.version,
        prediction_id="screen-frame-1",
    )
    runtime = SensoryStreamRuntime(
        SequenceAdapter(),
        cortex,
        Controller(),
        score_provider=lambda _: {"novelty": 1.0},
        top_down_learning_runtime=learning,
    )

    result = runtime.step()

    assert len(result.prediction_errors) == 1
    assert len(result.prediction_learning) == 1
    assert result.prediction_learning[0].optimizer_step == 1
    assert result.plasticity_modulators == (
        (SensorModality.SCREEN, result.prediction_errors[0].precision_weighted_error),
    )


def test_sensory_stream_rejects_a_different_prediction_buffer_with_learning_runtime():
    from perception.top_down_learning import TopDownSensoryLearningRuntime
    from perception.top_down_prediction import TopDownPredictionBuffer

    learning = TopDownSensoryLearningRuntime()
    with pytest.raises(ValueError, match="own buffer"):
        SensoryStreamRuntime(
            Adapter([]),
            SensoryCortex(),
            Controller(),
            top_down_predictions=TopDownPredictionBuffer(),
            top_down_learning_runtime=learning,
        )


def test_sensory_stream_runtime_is_exported_from_package():
    from perception import SensoryStreamRuntime as PublicRuntime
    from perception import SensoryStreamStep as PublicStep
    from perception.sensory_stream import SensoryStreamRuntime, SensoryStreamStep

    assert PublicRuntime is SensoryStreamRuntime
    assert PublicStep is SensoryStreamStep
