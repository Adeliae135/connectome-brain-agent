from types import SimpleNamespace

import pytest
import torch
from torch import nn

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters
from perception.contracts import SensorModality
from perception.projection_plasticity import SensoryProjectionPlasticityRuntime
from perception.sensory_agent import SensoryAgentCoordinator
from perception.sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
)


def _runtime(projection):
    return SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: projection},
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0,
            tau_minus_ms=20.0,
            tau_eligibility_ms=500.0,
            a_plus=0.1,
            a_minus=0.1,
            learning_rate=1.0,
            weight_min=0.0,
            weight_max=2.0,
        ),
        local_parameters=LocalPlasticityParameters(
            hebbian_learning_rate=0.0,
            hebbian_tau_ms=100.0,
        ),
    )


def _observe(runtime, pre, post, *, stream="display-0", modulator=0.0):
    with torch.no_grad():
        return runtime.observe(
            SensorModality.SCREEN,
            stream,
            pre,
            post,
            dt_ms=10.0,
            modulator=modulator,
        )


def test_projection_stdp_updates_shared_weight_with_signed_third_factor():
    projection = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    runtime = _runtime(projection)
    before = projection.weight.detach().clone()

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    report = _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        modulator=1.0,
    )

    assert report.updated_synapses > 0
    assert projection.weight[0, 0] > before[0, 0]
    assert torch.equal(projection.weight[0, 1:], before[0, 1:])
    assert torch.equal(projection.weight[1], before[1])


def test_negative_third_factor_depresses_eligible_projection_synapse():
    projection = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    runtime = _runtime(projection)
    before = projection.weight.detach().clone()

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        modulator=-1.0,
    )

    assert projection.weight[0, 0] < before[0, 0]


def test_projection_eligibility_is_independent_per_sensor_source():
    projection = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    runtime = _runtime(projection)
    before = projection.weight.detach().clone()

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2), stream="screen-A")
    _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        stream="screen-B",
        modulator=1.0,
    )
    assert torch.equal(projection.weight, before)

    _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        stream="screen-A",
        modulator=1.0,
    )
    assert projection.weight[0, 0] > before[0, 0]


def test_projection_plasticity_checkpoint_restores_stream_eligibility():
    projection = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    runtime = _runtime(projection)
    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    sections = runtime.to_sections()

    restored = _runtime(projection)
    restored.load_sections(sections)
    before = projection.weight.detach().clone()
    _observe(
        restored,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        modulator=1.0,
    )

    assert projection.weight[0, 0] > before[0, 0]


def test_projection_plasticity_requires_no_grad_and_no_pending_optimizer_gradient():
    projection = nn.Linear(2, 2, bias=False)
    runtime = _runtime(projection)
    with pytest.raises(RuntimeError, match="torch.no_grad"):
        runtime.observe(
            SensorModality.SCREEN, "screen-A",
            torch.ones(1, 2), torch.ones(1, 2),
            dt_ms=10.0, modulator=0.0,
        )

    projection.weight.grad = torch.zeros_like(projection.weight)
    with torch.no_grad(), pytest.raises(RuntimeError, match="pending gradient"):
        runtime.observe(
            SensorModality.SCREEN, "screen-A",
            torch.ones(1, 2), torch.ones(1, 2),
            dt_ms=10.0, modulator=0.0,
        )


class _Encoder:
    descriptor = EncoderDescriptor(
        modality=SensorModality.SCREEN,
        encoder_id="screen-test",
        version="1",
        output_dim=2,
    )

    def encode(self, packet):
        raise NotImplementedError


class _Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.thalamus = SimpleNamespace(screen_proj=nn.Linear(3, 3))
        self.anchor = nn.Parameter(torch.zeros(()))

    def step(self, screen, camera, audio, **kwargs):
        return ("agent-result",)


class _Stream:
    def __init__(self, cortex):
        self.cortex = cortex
        self.top_down_learning_runtime = None

    def step(self):
        signal = EncodedSensorySignal(
            modality=SensorModality.SCREEN,
            source="display-0",
            sequence=1,
            timestamp_ns=100,
            encoder_id="screen-test",
            encoder_version="1",
            representation=torch.tensor([1.0, 0.0]),
        )
        return SimpleNamespace(encoded_signals=(signal,))


def test_coordinator_runs_attached_local_projection_plasticity_explicitly():
    cortex = SensoryCortex()
    cortex.register_encoder(_Encoder())
    agent = _Agent()
    stream = _Stream(cortex)
    coordinator = SensoryAgentCoordinator(agent, stream)
    with torch.no_grad():
        coordinator.projections["screen"].weight.fill_(0.5)
    runtime = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: coordinator.projections["screen"]}
    )
    coordinator.attach_plasticity_runtime(runtime)

    result = coordinator.step(plasticity_dt_ms=10.0, plasticity_modulator=0.0)

    assert result.agent_result == ("agent-result",)
    assert len(result.plasticity_reports) == 1
    assert result.plasticity_reports[0].stream_id == "display-0"
    assert result.plasticity_reports[0].modality is SensorModality.SCREEN


def test_coordinator_rejects_plasticity_without_explicit_third_factor():
    cortex = SensoryCortex()
    cortex.register_encoder(_Encoder())
    coordinator = SensoryAgentCoordinator(_Agent(), _Stream(cortex))
    runtime = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: coordinator.projections["screen"]}
    )
    coordinator.attach_plasticity_runtime(runtime)

    with pytest.raises(ValueError, match="explicit plasticity_dt_ms"):
        coordinator.step(plasticity_dt_ms=10.0)


def test_coordinator_rejects_runtime_bound_to_another_projection():
    cortex = SensoryCortex()
    cortex.register_encoder(_Encoder())
    coordinator = SensoryAgentCoordinator(_Agent(), _Stream(cortex))
    unrelated_projection = nn.Linear(2, 3)
    runtime = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: unrelated_projection}
    )

    with pytest.raises(ValueError, match="exact projection modules"):
        coordinator.attach_plasticity_runtime(runtime)


def test_projection_plasticity_supports_different_pre_and_post_population_widths():
    projection = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    runtime = _runtime(projection)

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 3))
    report = _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0, 0.0]]),
        modulator=1.0,
    )

    assert report.updated_synapses > 0
    assert report.state.three_factor.pre_trace.shape == (1, 2)
    assert report.state.three_factor.post_trace.shape == (1, 3)


def test_projection_plasticity_preserves_signed_synapse_polarity_and_bias():
    projection = nn.Linear(2, 2, bias=True)
    with torch.no_grad():
        projection.weight.copy_(torch.tensor([[0.5, -0.5], [0.5, -0.5]]))
        projection.bias.fill_(0.25)
    runtime = _runtime(projection)
    before_bias = projection.bias.detach().clone()

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        modulator=1.0,
    )

    assert projection.weight[0, 0] > 0
    assert projection.weight[0, 1] < 0
    assert projection.weight[1, 0] > 0
    assert projection.weight[1, 1] < 0
    assert torch.equal(projection.bias, before_bias)



def test_sparse_connectivity_mask_limits_plasticity_to_anatomical_edges():
    projection = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    mask = torch.tensor([[True, False], [False, True]])
    runtime = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: projection},
        connectivity_masks={SensorModality.SCREEN: mask},
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0,
            tau_minus_ms=20.0,
            tau_eligibility_ms=500.0,
            a_plus=0.1,
            a_minus=0.1,
            learning_rate=1.0,
            weight_min=0.0,
            weight_max=2.0,
        ),
    )
    before = projection.weight.detach().clone()

    _observe(runtime, torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    report = _observe(
        runtime,
        torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]),
        modulator=1.0,
    )

    assert report.state.three_factor.weights.shape == (1, 2)
    assert report.updated_synapses == 1
    assert projection.weight[0, 0] > before[0, 0]
    assert torch.equal(projection.weight[0, 1], before[0, 1])
    assert torch.equal(projection.weight[1, 0], before[1, 0])
    assert torch.equal(projection.weight[1, 1], before[1, 1])


def test_sparse_connectivity_mask_is_part_of_checkpoint_topology():
    projection = nn.Linear(2, 2, bias=False)
    first_mask = torch.tensor([[True, False], [False, True]])
    second_mask = torch.tensor([[False, True], [True, False]])
    first = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: projection},
        connectivity_masks={SensorModality.SCREEN: first_mask},
    )
    second = SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: projection},
        connectivity_masks={SensorModality.SCREEN: second_mask},
    )

    with pytest.raises(ValueError, match="configuration does not match"):
        second.load_sections(first.to_sections())
