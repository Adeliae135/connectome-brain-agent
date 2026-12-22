from types import SimpleNamespace

import pytest
import torch
from torch import nn

from perception.contracts import SensorModality
from perception.sensory_cortex import EncoderDescriptor, EncodedSensorySignal, SensoryCortex
from perception.sensory_agent import SensoryAgentCoordinator
from perception.top_down_learning import TopDownSensoryLearningRuntime


class _Encoder:
    def __init__(self, modality, output_dim):
        self.descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id=f"test:{modality.value}",
            version="1",
            output_dim=output_dim,
        )

    def encode(self, packet):
        raise NotImplementedError


class _Agent(nn.Module):
    def __init__(self, hidden_dim=4, result=("agent-result",)):
        super().__init__()
        self.thalamus = SimpleNamespace(screen_proj=nn.Linear(hidden_dim, hidden_dim))
        self.anchor = nn.Parameter(torch.zeros(()))
        self.last_call = None
        self.result = result

    def step(self, screen, camera, audio, **kwargs):
        self.last_call = (screen, camera, audio, kwargs)
        return self.result


class _Stream:
    def __init__(self, signals, cortex, learning_runtime=None):
        self._signals = signals
        self.cortex = cortex
        self.top_down_learning_runtime = learning_runtime
        self.calls = 0

    def step(self):
        self.calls += 1
        return SimpleNamespace(encoded_signals=self._signals)


def _signal(modality, source, sequence, dim):
    return EncodedSensorySignal(
        modality=modality,
        source=source,
        sequence=sequence,
        timestamp_ns=100 + sequence,
        encoder_id=f"test:{modality.value}",
        encoder_version="1",
        representation=torch.arange(1, dim + 1, dtype=torch.float32),
    )


def _cortex(*specs):
    cortex = SensoryCortex()
    for modality, dim in specs:
        cortex.register_encoder(_Encoder(modality, dim))
    return cortex


def test_coordinator_projects_available_channels_and_publishes_next_sequences():
    cortex = _cortex(
        (SensorModality.SCREEN, 3),
        (SensorModality.MICROPHONE, 2),
        (SensorModality.SYSTEM_AUDIO, 5),
    )
    runtime = TopDownSensoryLearningRuntime(device="cpu")
    signals = (
        _signal(SensorModality.SCREEN, "display-0", 7, 3),
        _signal(SensorModality.MICROPHONE, "mic-0", 12, 2),
        _signal(SensorModality.SYSTEM_AUDIO, "loopback-0", 4, 5),
    )
    agent = _Agent()
    coordinator = SensoryAgentCoordinator(agent, _Stream(signals, cortex, runtime))

    result = coordinator.step()

    assert result.agent_result == ("agent-result",)
    assert result.predictions_published is True
    assert result.modality_mask.tolist() == [[True, False, True]]
    screen, camera, audio, kwargs = agent.last_call
    assert screen.shape == camera.shape == audio.shape == (1, 4)
    assert torch.count_nonzero(camera) == 0
    assert kwargs["modality_mask"].tolist() == [[True, False, True]]
    requests = result.prediction_requests
    assert {(item.modality, item.target_source, item.target_sequence) for item in requests} == {
        (SensorModality.SCREEN, "display-0", 8),
        (SensorModality.MICROPHONE, "mic-0", 13),
        (SensorModality.SYSTEM_AUDIO, "loopback-0", 5),
    }
    assert runtime.predictor_for(
        SensorModality.SCREEN, "test:screen", "1"
    ) is not None
    assert len(tuple(coordinator.parameters())) > 0


def test_coordinator_does_not_fabricate_an_agent_input_when_no_signal_is_encoded():
    cortex = _cortex((SensorModality.SCREEN, 3))
    agent = _Agent()
    coordinator = SensoryAgentCoordinator(agent, _Stream((), cortex))

    result = coordinator.step()

    assert result.agent_result is None
    assert result.modality_mask.tolist() == [[False, False, False]]
    assert agent.last_call is None
    assert result.prediction_requests == ()


def test_coordinator_rejects_representation_dimension_mismatch():
    cortex = _cortex((SensorModality.SCREEN, 3))
    signal = _signal(SensorModality.SCREEN, "display-0", 1, 2)
    coordinator = SensoryAgentCoordinator(_Agent(), _Stream((signal,), cortex))

    with pytest.raises(ValueError, match="must be a vector of 3 features"):
        coordinator.step()


def test_coordinator_requires_vector_encoders():
    cortex = SensoryCortex()
    encoder = _Encoder(SensorModality.SCREEN, 3)
    encoder.descriptor = EncoderDescriptor(
        modality=SensorModality.SCREEN,
        encoder_id="test:screen",
        version="1",
        output_dim=3,
        output_kind="sequence",
    )
    cortex.register_encoder(encoder)

    with pytest.raises(ValueError, match="must declare vector output"):
        SensoryAgentCoordinator(_Agent(), _Stream((), cortex))


def test_coordinator_does_not_report_predictions_for_agent_fast_skip_paths():
    cortex = _cortex((SensorModality.SCREEN, 3))
    runtime = TopDownSensoryLearningRuntime(device="cpu")
    signal = _signal(SensorModality.SCREEN, "display-0", 1, 3)
    agent = _Agent(result=(None, None, None, None, 0.0, "IDLE_SKIP"))
    coordinator = SensoryAgentCoordinator(
        agent, _Stream((signal,), cortex, runtime)
    )

    result = coordinator.step()

    assert result.predictions_published is False
    assert result.prediction_requests == ()



def test_project_signals_uses_same_validation_without_live_capture():
    cortex = _cortex((SensorModality.SCREEN, 3), (SensorModality.CAMERA, 3))
    signals = (
        _signal(SensorModality.SCREEN, "display-0", 2, 3),
        _signal(SensorModality.CAMERA, "camera-0", 4, 3),
    )
    stream = _Stream((), cortex)
    coordinator = SensoryAgentCoordinator(_Agent(), stream)

    channels, mask, reports = coordinator.project_signals(signals)

    assert stream.calls == 0
    assert channels.shape == (1, 3, 4)
    assert mask.tolist() == [[True, True, False]]
    assert reports == ()


def test_project_signals_rejects_stale_encoder_provenance_without_capture():
    cortex = _cortex((SensorModality.SCREEN, 3))
    stale = EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="display-0",
        sequence=3,
        timestamp_ns=103,
        encoder_id="test:screen",
        encoder_version="old",
        representation=torch.ones(3),
    )
    stream = _Stream((), cortex)
    coordinator = SensoryAgentCoordinator(_Agent(), stream)

    with pytest.raises(ValueError, match="does not match the active encoder"):
        coordinator.project_signals((stale,))
    assert stream.calls == 0



@pytest.mark.parametrize(
    ("modality", "width", "expected_mask"),
    [
        (SensorModality.SCREEN, 3, [True, False, False]),
        (SensorModality.CAMERA, 4, [False, True, False]),
        (SensorModality.MICROPHONE, 2, [False, False, True]),
        (SensorModality.SYSTEM_AUDIO, 5, [False, False, True]),
    ],
)
def test_project_signals_supports_each_individual_sensory_modality(
    modality, width, expected_mask
):
    cortex = _cortex((modality, width))
    signal = _signal(modality, "source-0", 9, width)
    stream = _Stream((), cortex)
    coordinator = SensoryAgentCoordinator(_Agent(), stream)

    channels, mask, _ = coordinator.project_signals((signal,))

    assert stream.calls == 0
    assert channels.shape == (1, 3, 4)
    assert mask.tolist() == [expected_mask]
