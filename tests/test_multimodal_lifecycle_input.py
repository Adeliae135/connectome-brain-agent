import pytest
import torch

from data.connectome_loader import ConnectomeGraphBuilder
from evolution.brain_lifecycle import (
    BrainLifecycleConfig,
    ContinuousBrainLifecycleRuntime,
)
from main_agent import FullConnectomeAGIAgent
from perception.contracts import SensorModality
from perception.sensory_agent import SensoryAgentCoordinator
from perception.sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
)


HIDDEN_DIM = 32


@pytest.fixture(autouse=True)
def use_small_synthetic_h01_mask(monkeypatch):
    monkeypatch.setattr(
        ConnectomeGraphBuilder,
        "build_h01_block_sparse_mask",
        lambda builder: torch.ones(builder.hidden_dim, builder.hidden_dim),
    )


class _Encoder:
    def __init__(self, modality, output_dim):
        self.descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id=f"multimodal:{modality.value}",
            version="1",
            output_dim=output_dim,
        )

    def encode(self, packet):
        raise NotImplementedError


class _StreamRuntime:
    def __init__(self, cortex):
        self.cortex = cortex
        self.top_down_learning_runtime = None
        self.calls = 0

    def step(self):
        self.calls += 1
        raise AssertionError("caller-supplied multimodal input must not capture live sensors")


def make_agent(tmp_path):
    config = tmp_path / "tiny-brain.yaml"
    config.write_text(
        "model:\n"
        "  hidden_dim: 32\n"
        "  num_experts: 4\n"
        "  top_k_experts: 1\n"
        "  block_size: 32\n",
        encoding="utf-8",
    )
    return FullConnectomeAGIAgent(
        hidden_dim=HIDDEN_DIM,
        action_dim=4,
        config_path=str(config),
        data_mode="synthetic_demo",
    ).eval()


def make_signal(modality, source, sequence, width):
    return EncodedSensorySignal(
        modality=modality,
        source=source,
        sequence=sequence,
        timestamp_ns=1000 + sequence,
        encoder_id=f"multimodal:{modality.value}",
        encoder_version="1",
        representation=torch.linspace(0.1, 0.9, width),
    )


def make_coordinator(agent):
    cortex = SensoryCortex()
    cortex.register_encoder(_Encoder(SensorModality.SCREEN, 3))
    cortex.register_encoder(_Encoder(SensorModality.CAMERA, 4))
    cortex.register_encoder(_Encoder(SensorModality.MICROPHONE, 2))
    return SensoryAgentCoordinator(agent, _StreamRuntime(cortex))


def test_agent_step_accepts_text_only_without_invoking_thalamic_gate(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    zeros = torch.zeros(1, HIDDEN_DIM)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("text-only input must bypass the sensory gate")

    monkeypatch.setattr(agent.thalamus, "forward", fail_if_called)
    result = agent.step(
        zeros,
        zeros,
        zeros,
        modality_mask=torch.zeros(1, 3, dtype=torch.bool),
        text_token_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
    )

    assert len(result) == 6
    assert result[1].shape == (1, HIDDEN_DIM)
    assert torch.isfinite(result[1]).all()


def test_agent_step_fuses_text_with_a_partial_sensory_mask(tmp_path):
    agent = make_agent(tmp_path)
    screen = torch.randn(1, HIDDEN_DIM)
    camera = torch.zeros_like(screen)
    audio = torch.randn(1, HIDDEN_DIM)
    result = agent.step(
        screen,
        camera,
        audio,
        modality_mask=torch.tensor([[True, False, True]]),
        text_token_ids=torch.tensor([[4, 5, 6]], dtype=torch.long),
    )

    assert len(result) == 6
    assert result[1].shape == (1, 32)
    assert torch.isfinite(result[1]).all()


def test_lifecycle_step_text_runs_without_a_sensory_coordinator(tmp_path):
    agent = make_agent(tmp_path)
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
    )

    result = runtime.step_text(
        "Remember the current task context.",
        surprise=0.2,
        provenance="text-only:turn-1",
    )

    assert result.agent_result
    assert runtime.session.previous_sensory_state is not None
    assert torch.isfinite(runtime.session.previous_sensory_state).all()
    assert runtime.session.ssm_state is not None


def test_lifecycle_multimodal_input_projects_signals_without_live_capture(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    coordinator = make_coordinator(agent)
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
        sensory_agent_coordinator=coordinator,
    )
    stream = coordinator.stream_runtime
    captured_masks = []
    original_forward = agent.thalamus.forward

    def capture_mask(*args, **kwargs):
        captured_masks.append(kwargs.get("modality_mask"))
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(agent.thalamus, "forward", capture_mask)
    signals = (
        make_signal(SensorModality.SCREEN, "display-0", 1, 3),
        make_signal(SensorModality.CAMERA, "camera-0", 2, 4),
        make_signal(SensorModality.MICROPHONE, "mic-0", 3, 2),
    )

    result = runtime.step_multimodal(
        signals=signals,
        text="The user is interacting with the display.",
        surprise=0.2,
        provenance="desktop-session:step-1",
    )

    assert result.agent_result
    assert stream.calls == 0
    assert len(captured_masks) == 1
    assert captured_masks[0].tolist() == [[True, True, True]]
    assert runtime.session.previous_sensory_state is not None


def test_multimodal_step_rejects_empty_input_and_duplicate_signal_identity(tmp_path):
    agent = make_agent(tmp_path)
    coordinator = make_coordinator(agent)
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
        sensory_agent_coordinator=coordinator,
    )
    signal = make_signal(SensorModality.SCREEN, "display-0", 1, 3)

    with pytest.raises(ValueError, match="at least one"):
        runtime.step_multimodal(surprise=0.2)

    with pytest.raises(ValueError, match="duplicate modality/source/sequence"):
        runtime.step_multimodal(
            signals=(signal, signal),
            surprise=0.2,
        )



def test_text_only_lifecycle_step_with_coordinator_does_not_capture_live_sensors(tmp_path):
    agent = make_agent(tmp_path)
    coordinator = make_coordinator(agent)
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
        sensory_agent_coordinator=coordinator,
    )

    result = runtime.step_text(
        "A text-only experience.",
        surprise=0.2,
        provenance="text-only:coordinator",
    )

    assert result.agent_result
    assert coordinator.stream_runtime.calls == 0
    assert runtime.session.previous_sensory_state is not None



def test_multimodal_step_rejects_unsupported_encoded_modalities(tmp_path):
    agent = make_agent(tmp_path)
    coordinator = make_coordinator(agent)
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
        sensory_agent_coordinator=coordinator,
    )
    text_signal = make_signal(SensorModality.TEXT, "text-source", 1, 2)

    with pytest.raises(ValueError, match="supports screen, camera"):
        runtime.step_multimodal(
            signals=(text_signal,),
            surprise=0.2,
        )
