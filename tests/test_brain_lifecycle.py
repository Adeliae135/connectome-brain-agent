import pytest
import torch
from torch import nn

from core.brain_model import HemisphericDualCortex
from core.neural_state import CortexState
from core.sleep_runtime import SleepPressureConfig, SleepPressureController
from evolution.brain_lifecycle import BrainLifecycleConfig, ContinuousBrainLifecycleRuntime


class LifecycleAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cortex = HemisphericDualCortex(
            hidden_dim=4, num_experts=4, hcp_adj=torch.eye(4),
            h01_mask=torch.ones(4, 4), top_k=2,
        )
        self.projection = nn.Linear(4, 4)

    def step(self, x, *, cortex_state=None, return_cortex_state=False):
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                x.shape[0], device=x.device, dtype=x.dtype
            )
        output, next_state = self.cortex(
            x, surprise=0.4,
            focus_gain=torch.ones(x.shape[0], 1, device=x.device),
            explore_gain=torch.zeros(x.shape[0], 1, device=x.device),
            state=cortex_state, update_state=True, return_state=True,
        )
        result = (output, output, self.projection(output), None, 0.5, "TEST", next_state)
        return result if return_cortex_state else result[:-1]


class FakeStructuralEvolution:
    def __init__(self):
        self.calls = []

    def step(self, cortex, cortex_state, recent_surprise, optimizer=None,
             *, pruning_stream_index=None):
        self.calls.append((recent_surprise, pruning_stream_index))
        return type("Report", (), {"candidate_state": cortex_state})()


class FakeParameterEvolution:
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def step(self):
        self.calls += 1
        return {"generation": self.calls}


def make_runtime(*, evolve=True):
    agent = LifecycleAgent()
    pressure = SleepPressureConfig(
        experience_weight=0.0, memory_weight=0.0,
        prediction_error_weight=1.0, conflict_weight=0.0,
        elapsed_time_weight=0.0, ema_alpha=1.0,
        trigger_threshold=0.5, urgency_defer_threshold=0.9,
        consecutive_steps=1, cooldown_steps=0,
    )
    structural = FakeStructuralEvolution()
    evolution = FakeParameterEvolution(agent) if evolve else None
    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(
            replay_capacity=8, replay_limit=2, sleep_interval_steps=20,
            sleep_pressure=pressure,
        ),
        sleep_controller=SleepPressureController(pressure),
        structural_evolution=structural,
        parameter_evolution=evolution,
    )
    return runtime, structural, evolution


def test_lifecycle_records_experience_runs_sleep_replay_and_evolution():
    torch.manual_seed(11)
    runtime, structural, evolution = make_runtime()
    result = runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.8,
        conflict=0.2, provenance="test:input-1", pruning_stream_index=0,
    )
    assert result.sleep_decision.should_sleep
    assert len(result.replay_reports) == 2
    assert all(report.replayed_trace_ids for report in result.replay_reports)
    assert isinstance(runtime.session.cortex_state, CortexState)
    assert structural.calls == [(0.9, 0)]
    assert evolution.calls == 1
    assert result.evolution_result == {"generation": 1}
    assert len(runtime.replay_buffer) == 1


def test_lifecycle_defers_sleep_for_urgent_work_and_keeps_recording():
    runtime, structural, evolution = make_runtime()
    result = runtime.step(torch.randn(1, 4), surprise=0.9, urgency=1.0)
    assert result.sleep_decision.deferred_for_urgency
    assert not result.sleep_decision.should_sleep
    assert result.replay_reports == ()
    assert structural.calls == []
    assert evolution.calls == 0
    assert len(runtime.replay_buffer) == 1


def test_lifecycle_runs_without_optional_evolution_adapters():
    runtime, structural, evolution = make_runtime(evolve=False)
    result = runtime.step(torch.randn(1, 4), surprise=0.9)
    assert result.sleep_decision.should_sleep
    assert len(result.replay_reports) == 2
    assert structural.calls == [(0.9, None)]
    assert evolution is None
    assert result.evolution_result is None


def test_lifecycle_state_dict_round_trip_preserves_replay_and_pressure_state():
    runtime, _, _ = make_runtime()
    runtime.step(torch.randn(1, 4), surprise=0.2, importance=0.7, provenance="roundtrip")
    saved = runtime.state_dict()
    restored, _, _ = make_runtime()
    restored.load_state_dict(saved)
    assert restored.step_index == runtime.step_index
    assert restored.awake_steps == runtime.awake_steps
    assert restored.sleep_pressure_state == runtime.sleep_pressure_state
    assert len(restored.replay_buffer) == 1
    assert restored.replay_buffer.traces()[0].provenance == "roundtrip"
    assert torch.equal(
        restored.replay_buffer.traces()[0].embedding,
        runtime.replay_buffer.traces()[0].embedding,
    )


def test_lifecycle_rejects_external_override_of_managed_state():
    runtime, _, _ = make_runtime()
    with pytest.raises(ValueError, match="lifecycle-managed"):
        runtime.step(torch.randn(1, 4), surprise=0.1, cortex_state=None)
