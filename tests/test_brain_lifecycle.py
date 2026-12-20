import pytest
import torch
from torch import nn

from core.brain_model import HemisphericDualCortex
from core.cortical_memory_attention import CorticalMemoryAttention
from core.neural_state import CortexState
from core.sleep_runtime import SleepPressureConfig, SleepPressureController
from evolution.brain_lifecycle import BrainLifecycleConfig, ContinuousBrainLifecycleRuntime
from evolution.efficiency_evolution import EvolutionMetrics
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.parameter_evolution import ParameterSpec
from evolution.module_evolution import ModuleParameterEvolutionSession, ModuleParameterTarget
from evolution.structural_controller import CortexStructuralEvolutionController
from runtime.persistence import RuntimeCheckpointStore


class LifecycleAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cortex = HemisphericDualCortex(
            hidden_dim=4, num_experts=4, hcp_adj=torch.eye(4),
            h01_mask=torch.ones(4, 4), top_k=2,
        )
        self.projection = nn.Linear(4, 4)
        self.cortical_memory_attention = CorticalMemoryAttention(4)
        self.last_memory_attention = None

    def step(self, x, *, cortex_state=None, return_cortex_state=False,
             cortical_memory_state=None):
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                x.shape[0], device=x.device, dtype=x.dtype
            )
        if cortical_memory_state is not None:
            self.last_memory_attention = self.cortical_memory_attention(
                x, cortical_memory_state
            )
            x = self.last_memory_attention.fused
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



def test_lifecycle_integrates_real_structural_and_parameter_evolution():
    torch.manual_seed(41)
    agent = LifecycleAgent()
    spec = ParameterSpec(
        "projection_bias_0", "unitless", -2.0, 2.0, 0.25,
        "engineering_prior", "lifecycle integration test",
    )
    target = ModuleParameterTarget(
        "projection_bias_0", "projection.bias", (0,),
    )

    def evaluator(candidate):
        return EvolutionMetrics(
            cognitive_score=0.5,
            biological_fidelity=0.5,
            stability_score=0.5,
            latency_ms=1.0,
            operation_count=100.0,
            peak_memory_bytes=4096.0,
        )

    evolution = ModuleParameterEvolutionSession(
        agent,
        (spec,),
        evaluator,
        evaluation_suite_id="lifecycle-integration",
        environment_fingerprint="cpu",
        run_id="lifecycle-integration",
        seed=13,
        mutation_rate=1.0,
        targets=(target,),
    )
    structural = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.5, max_experts=None)
    )
    pressure = SleepPressureConfig(
        experience_weight=0.0, memory_weight=0.0,
        prediction_error_weight=1.0, conflict_weight=0.0,
        elapsed_time_weight=0.0, ema_alpha=1.0,
        trigger_threshold=0.5, urgency_defer_threshold=0.9,
        consecutive_steps=1, cooldown_steps=0,
    )
    runtime = ContinuousBrainLifecycleRuntime(
        evolution.model,
        parameter_evolution=evolution,
        structural_evolution=structural,
        config=BrainLifecycleConfig(
            replay_capacity=8, replay_limit=1, sleep_interval_steps=10,
            sleep_pressure=pressure,
        ),
        sleep_controller=SleepPressureController(pressure),
    )

    result = runtime.step(torch.randn(1, 4), surprise=0.9)

    assert result.structural_report.grown_hemispheres == ("left", "right")
    assert len(runtime.agent.cortex.left_experts) == 3
    assert len(runtime.agent.cortex.right_experts) == 3
    assert runtime.session.cortex_state.left_router.fatigue.shape == (1, 3)
    assert evolution.generation == 1
    assert runtime.agent is evolution.model


def test_lifecycle_rejects_genes_bound_to_prunable_expert_indices():
    agent = LifecycleAgent()
    spec = ParameterSpec(
        "expert_gene", "unitless", -2.0, 2.0, 0.1,
        "engineering_prior", "invalid topology-bound gene test",
    )
    target = ModuleParameterTarget(
        "expert_gene", "cortex.left_experts.0.w_in", (0, 0),
    )
    evolution = ModuleParameterEvolutionSession(
        agent,
        (spec,),
        lambda _candidate: EvolutionMetrics(
            0.5, 0.5, 0.5, 1.0, 1.0, 1024.0,
        ),
        evaluation_suite_id="invalid-binding",
        environment_fingerprint="cpu",
        run_id="invalid-binding",
        targets=(target,),
    )
    structural = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.5, max_experts=None)
    )
    with pytest.raises(ValueError, match="ModuleList indices"):
        ContinuousBrainLifecycleRuntime(
            evolution.model,
            parameter_evolution=evolution,
            structural_evolution=structural,
        )


def test_lifecycle_runtime_checkpoint_round_trip_restores_cortex_and_replay(tmp_path):
    path = tmp_path / "brain-lifecycle.pt"
    runtime, _, _ = make_runtime()
    runtime.checkpoint_store = RuntimeCheckpointStore(path)
    runtime.step(
        torch.randn(1, 4), surprise=0.2,
        importance=0.6, provenance="checkpoint-trace",
    )
    runtime.save_checkpoint()

    restored_agent = LifecycleAgent()
    restored = ContinuousBrainLifecycleRuntime(
        restored_agent,
        config=runtime.config,
        checkpoint_store=RuntimeCheckpointStore(path),
    )
    report = restored.restore_checkpoint(map_location="cpu")

    assert report["topology_restored"]
    assert restored.step_index == runtime.step_index
    assert restored.session.turn_count == runtime.session.turn_count
    assert restored.session.cortex_state.left_router.fatigue.shape == (1, 2)
    assert len(restored.replay_buffer) == 1
    assert restored.replay_buffer.traces()[0].provenance == "checkpoint-trace"


def test_sleep_lifecycle_consolidates_replayed_traces_into_persistent_cortical_memory():
    runtime, _, _ = make_runtime()
    result = runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.9,
        provenance="sleep-transfer-test",
    )

    assert result.sleep_decision.should_sleep
    assert len(result.replay_reports) == 2
    assert len(result.consolidation_reports) == 2
    assert all(report.transferred_associations == 1 for report in result.consolidation_reports)
    assert runtime.cortical_memory_state is not None
    assert runtime.cortical_memory_state.consolidation_counts.tolist() == [2]
    recalled = runtime.recall_cortical_memory(result.agent_result[1])
    assert recalled.shape == result.agent_result[1].shape
    assert torch.isfinite(recalled).all()

    payload = runtime.state_dict()
    restored, _, _ = make_runtime()
    restored.load_state_dict(payload)
    assert torch.equal(
        restored.cortical_memory_state.slow_weights,
        runtime.cortical_memory_state.slow_weights,
    )
    assert torch.equal(
        restored.cortical_memory_state.consolidation_counts,
        runtime.cortical_memory_state.consolidation_counts,
    )



def test_lifecycle_routes_persistent_cortical_memory_into_next_agent_step():
    runtime, _, _ = make_runtime(evolve=False)
    first = runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.9,
        provenance="memory-routing",
    )
    assert first.sleep_decision.should_sleep
    assert runtime.cortical_memory_state is not None

    runtime.agent.last_memory_attention = None
    second = runtime.step(torch.randn(1, 4), surprise=0.2)
    assert second.agent_result
    assert runtime.agent.last_memory_attention is not None
    assert runtime.agent.last_memory_attention.recalled.shape == (1, 4)
    assert torch.isfinite(runtime.agent.last_memory_attention.fused).all()


def test_lifecycle_rejects_external_cortical_memory_override():
    runtime, _, _ = make_runtime(evolve=False)
    with pytest.raises(ValueError, match="lifecycle-managed"):
        runtime.step(
            torch.randn(1, 4), surprise=0.1, cortical_memory_state=None
        )
