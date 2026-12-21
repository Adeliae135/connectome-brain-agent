from dataclasses import replace

import pytest
import torch

from perception.contracts import SensorModality
from perception.sensory_cortex import EncodedSensorySignal
from perception.top_down_learning import (
    TopDownPredictionRequest,
    TopDownSensoryLearningRuntime,
)


def signal(*, timestamp=20, version="v1", vector=None):
    return EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="screen-0",
        sequence=1,
        timestamp_ns=timestamp,
        encoder_id="vision-latent",
        encoder_version=version,
        representation=(
            torch.tensor([0.25, -0.5, 0.75, 1.0])
            if vector is None else vector
        ),
    )


def make_runtime():
    runtime = TopDownSensoryLearningRuntime(learning_rate=1e-3)
    predictor = runtime.register_predictor(
        SensorModality.SCREEN,
        "vision-latent",
        "v1",
        context_dim=6,
        embedding_dim=4,
        hidden_dim=12,
    )
    return runtime, predictor


def publish(runtime, *, prediction_id="screen-20", target=20, version="v1"):
    return runtime.publish(
        torch.randn(6),
        modality=SensorModality.SCREEN,
        target_timestamp_ns=target,
        generated_timestamp_ns=target - 1,
        source_region="association_cortex",
        encoder_id="vision-latent",
        encoder_version=version,
        prediction_id=prediction_id,
    )


def test_matching_observation_trains_predictor_and_exposes_error_signal():
    runtime, predictor = make_runtime()
    before = {
        name: value.detach().clone()
        for name, value in predictor.state_dict().items()
    }
    publish(runtime)

    result = runtime.observe(signal())

    assert result is not None
    assert result.prediction_error.timestamp_ns == 20
    assert result.prediction_error.prediction_id == "screen-20"
    assert result.optimizer_step == 1
    assert torch.isfinite(torch.tensor(result.training_loss))
    assert 0.0 <= result.plasticity_modulator <= 1.0
    assert runtime.pending_count() == 0
    assert any(
        not torch.equal(before[name], value)
        for name, value in predictor.state_dict().items()
    )


def test_observation_before_target_keeps_prediction_pending():
    runtime, _ = make_runtime()
    publish(runtime, target=30)

    result = runtime.observe(signal(timestamp=20))

    assert result is None
    assert runtime.pending_count(SensorModality.SCREEN) == 1
    assert runtime.buffer.pending_count(SensorModality.SCREEN) == 1


def test_late_observation_discards_stale_context_without_training():
    runtime, _ = make_runtime()
    publish(runtime, target=20)

    result = runtime.observe(signal(timestamp=21))

    assert result is None
    assert runtime.buffer.discarded_stale == 1
    assert runtime.pending_count() == 0


def test_incompatible_encoder_version_discards_pair():
    runtime, _ = make_runtime()
    publish(runtime)

    result = runtime.observe(signal(version="v2"))

    assert result is None
    assert runtime.buffer.discarded_incompatible == 1
    assert runtime.pending_count() == 0


def test_prediction_context_queue_obeys_buffer_capacity():
    runtime = TopDownSensoryLearningRuntime(max_pending_per_modality=2)
    runtime.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4,
    )
    publish(runtime, prediction_id="p1", target=20)
    publish(runtime, prediction_id="p2", target=30)
    publish(runtime, prediction_id="p3", target=40)

    assert runtime.pending_count(SensorModality.SCREEN) == 2
    assert runtime.buffer.pending_count(SensorModality.SCREEN) == 2
    assert runtime.buffer.discarded_overflow == 1


def test_checkpoint_roundtrip_restores_predictor_and_optimizer_steps():
    runtime, predictor = make_runtime()
    publish(runtime)
    result = runtime.observe(signal())
    assert result is not None
    checkpoint = runtime.state_dict()

    restored, restored_predictor = make_runtime()
    restored.load_state_dict(checkpoint)

    assert restored.pending_count() == 0
    assert restored_predictor.state_dict().keys() == predictor.state_dict().keys()
    for name, value in predictor.state_dict().items():
        assert torch.equal(value, restored_predictor.state_dict()[name])
    assert restored._bindings[
        (SensorModality.SCREEN, "vision-latent", "v1")
    ].optimizer_steps == 1


def test_checkpoint_rejects_different_encoder_bindings():
    runtime, _ = make_runtime()
    checkpoint = runtime.state_dict()
    other = TopDownSensoryLearningRuntime()
    other.register_predictor(
        SensorModality.SCREEN, "different-encoder", "v1",
        context_dim=6, embedding_dim=4,
    )
    with pytest.raises(ValueError, match="bindings"):
        other.load_state_dict(checkpoint)



def test_cortical_context_batch_publishes_future_sensory_predictions():
    runtime = TopDownSensoryLearningRuntime()
    runtime.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4, hidden_dim=12,
    )
    contexts = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ])
    requests = (
        TopDownPredictionRequest(
            batch_index=0, modality=SensorModality.SCREEN,
            target_timestamp_ns=20, generated_timestamp_ns=10,
            encoder_id="vision-latent", encoder_version="v1",
            prediction_id="screen-20",
        ),
        TopDownPredictionRequest(
            batch_index=1, modality=SensorModality.SCREEN,
            target_timestamp_ns=30, generated_timestamp_ns=10,
            encoder_id="vision-latent", encoder_version="v1",
            prediction_id="screen-30",
        ),
    )

    predictions = runtime.publish_from_cortical_contexts(contexts, requests)

    assert len(predictions) == 2
    assert runtime.pending_count(SensorModality.SCREEN) == 2
    assert predictions[0].prediction_id == "screen-20"
    assert predictions[1].prediction_id == "screen-30"
    assert predictions[0].source_region == "association_cortex"


def test_cortical_context_batch_rejects_duplicate_rows_before_publication():
    runtime = TopDownSensoryLearningRuntime()
    runtime.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4,
    )
    request = TopDownPredictionRequest(
        batch_index=0, modality=SensorModality.SCREEN,
        target_timestamp_ns=20, generated_timestamp_ns=10,
        encoder_id="vision-latent", encoder_version="v1",
        prediction_id="screen-20",
    )

    with pytest.raises(ValueError, match="duplicate prediction target"):
        runtime.publish_from_cortical_contexts(
            torch.zeros(1, 6), (request, replace(request, prediction_id='screen-20-duplicate'))
        )
    assert runtime.pending_count() == 0



def test_sequence_addressed_observation_trains_despite_timestamp_jitter():
    runtime, _ = make_runtime()
    runtime.publish(
        torch.randn(6),
        modality=SensorModality.SCREEN,
        target_timestamp_ns=15,
        generated_timestamp_ns=10,
        source_region="association_cortex",
        encoder_id="vision-latent",
        encoder_version="v1",
        prediction_id="screen-sequence-8",
        target_source="screen-0",
        target_sequence=8,
    )
    observed = EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="screen-0",
        sequence=8,
        timestamp_ns=24,
        encoder_id="vision-latent",
        encoder_version="v1",
        representation=torch.tensor([0.25, -0.5, 0.75, 1.0]),
    )

    result = runtime.observe(observed)

    assert result is not None
    assert result.prediction_error.timestamp_ns == 24
    assert result.prediction_error.prediction_id == "screen-sequence-8"
    assert runtime.pending_count() == 0


def test_cortical_context_can_predict_multiple_modalities_from_one_batch_row():
    runtime = TopDownSensoryLearningRuntime()
    runtime.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4,
    )
    runtime.register_predictor(
        SensorModality.SYSTEM_AUDIO, "audio-latent", "v1",
        context_dim=6, embedding_dim=3,
    )
    requests = (
        TopDownPredictionRequest(
            batch_index=0, modality=SensorModality.SCREEN,
            target_timestamp_ns=20, generated_timestamp_ns=10,
            encoder_id="vision-latent", encoder_version="v1",
            prediction_id="screen-next", target_source="screen-0",
            target_sequence=2,
        ),
        TopDownPredictionRequest(
            batch_index=0, modality=SensorModality.SYSTEM_AUDIO,
            target_timestamp_ns=20, generated_timestamp_ns=10,
            encoder_id="audio-latent", encoder_version="v1",
            prediction_id="audio-next", target_source="loopback-0",
            target_sequence=2,
        ),
    )

    predictions = runtime.publish_from_cortical_contexts(torch.ones(1, 6), requests)

    assert len(predictions) == 2
    assert runtime.pending_count(SensorModality.SCREEN) == 1
    assert runtime.pending_count(SensorModality.SYSTEM_AUDIO) == 1
