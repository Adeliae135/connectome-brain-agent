import pytest
import torch
from torch import nn

from core.brain_model import HemisphericDualCortex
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
    assert result.cortical_consolidation_report.added_trace_ids == ("experience:1",)
    assert runtime.session.cortex_state.cortical_memory_ids == ("experience:1",)
    assert runtime.session.cortex_state.cortical_memory_keys.shape == (1, 1, 4)
    assert runtime.session.cortex_state.cortical_memory_values.shape == (1, 1, 4)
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
        torch.randn(1, 4), surprise=0.9,
        importance=0.6, provenance="checkpoint-trace",
    )
    assert runtime.session.cortex_state.cortical_memory_ids == ("experience:1",)
    assert runtime.session.cortex_state.cortical_memory_keys.shape == (1, 1, 4)
    assert runtime.session.cortex_state.cortical_memory_values.shape == (1, 1, 4)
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
    assert restored.session.cortex_state.cortical_memory_ids == runtime.session.cortex_state.cortical_memory_ids
    assert torch.equal(
        restored.session.cortex_state.cortical_memory_keys,
        runtime.session.cortex_state.cortical_memory_keys,
    )
    assert torch.equal(
        restored.session.cortex_state.cortical_memory_values,
        runtime.session.cortex_state.cortical_memory_values,
    )
    assert len(restored.replay_buffer) == 1
    assert restored.replay_buffer.traces()[0].provenance == "checkpoint-trace"



def test_cortical_consolidation_is_local_and_does_not_mutate_baseline():
    from core.sleep_runtime import HippocampalToCorticalConsolidator
    from core.sleep_runtime import EpisodicTensorTrace, HippocampalEpisodicReplayBuffer

    torch.manual_seed(73)
    cortex = HemisphericDualCortex(
        hidden_dim=4, num_experts=4, hcp_adj=torch.eye(4),
        h01_mask=torch.ones(4, 4), top_k=2,
    )
    state = cortex.initial_state(1)
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    buffer.add(EpisodicTensorTrace(
        trace_id="memory-a",
        embedding=torch.tensor([[0.2, -0.1, 0.4, 0.7]]),
        importance=1.0,
        recency=1.0,
        uncertainty=0.8,
        provenance="unit-test",
    ))
    buffer.add(EpisodicTensorTrace(
        trace_id="not-replayed",
        embedding=torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
        importance=0.1,
        recency=0.2,
        uncertainty=0.1,
        provenance="not-replayed",
    ))
    replay = buffer.replay(cortex.hippocampus, state.hippocampus, limit=1)
    assert replay.replayed_trace_ids == ("memory-a",)
    baseline = type(state)(
        state.left_router, state.right_router, state.astrocyte,
        replay.candidate_state, state.cortical_memory_keys,
        state.cortical_memory_values, state.cortical_memory_ids,
    )
    before_keys = baseline.cortical_memory_keys.clone()
    before_values = baseline.cortical_memory_values.clone()
    report = HippocampalToCorticalConsolidator(learning_rate=0.05).consolidate(
        cortex.hippocampus, buffer, baseline, limit=1,
        trace_ids=replay.replayed_trace_ids,
    )

    assert report.added_trace_ids == ("memory-a",)
    assert report.memory_count == 1
    assert torch.equal(baseline.cortical_memory_keys, before_keys)
    assert torch.equal(baseline.cortical_memory_values, before_values)
    assert report.candidate_state.cortical_memory_ids == ("memory-a",)
    assert report.candidate_state.cortical_memory_keys.shape == (1, 1, 4)
    assert report.candidate_state.cortical_memory_values.shape == (1, 1, 4)
    assert torch.isfinite(report.candidate_state.cortical_memory_keys).all()
    assert torch.isfinite(report.candidate_state.cortical_memory_values).all()
    import torch.nn.functional as F
    target = F.normalize(cortex.hippocampus.read(
        torch.tensor([[0.2, -0.1, 0.4, 0.7]]), replay.candidate_state
    ), dim=-1)
    retrieved = report.candidate_state.cortical_memory_values[:, 0, :]
    assert torch.allclose(retrieved, target, atol=1e-6, rtol=1e-5)

    repeated = HippocampalToCorticalConsolidator(learning_rate=0.05).consolidate(
        cortex.hippocampus, buffer, report.candidate_state, limit=1,
        trace_ids=replay.replayed_trace_ids,
    )
    assert repeated.added_trace_ids == ()
    assert repeated.updated_trace_ids == ("memory-a",)
    assert repeated.memory_count == 1

    query = torch.tensor([[0.2, -0.1, 0.4, 0.7]])
    focus = torch.ones(1, 1)
    explore = torch.zeros(1, 1)
    baseline_output = cortex(
        query, surprise=0.1, focus_gain=focus, explore_gain=explore,
        state=baseline, update_state=False,
    )
    recalled_output = cortex(
        query, surprise=0.1, focus_gain=focus, explore_gain=explore,
        state=report.candidate_state, update_state=False,
    )
    assert not torch.allclose(baseline_output, recalled_output)


def test_text_only_and_mixed_multimodal_lifecycle_inputs(tmp_path):
    from main_agent import FullConnectomeAGIAgent

    torch.manual_seed(91)
    config_path = tmp_path / "test-brain.yaml"
    config_path.write_text(
        "model:\n  hidden_dim: 8\n  num_experts: 4\n  top_k_experts: 2\n  block_size: 8\n",
        encoding="utf-8",
    )
    agent = FullConnectomeAGIAgent(
        hidden_dim=8, action_dim=4,
        config_path=str(config_path),
        data_mode="synthetic_demo",
    )
    runtime = ContinuousBrainLifecycleRuntime(agent)

    text_result = runtime.step_text(
        "해마 기억을 피질 장기 기억으로 통합한다.",
        surprise=0.2,
        provenance="text:test",
    )
    assert len(text_result.agent_result) == 7
    assert runtime.session.ssm_state is not None
    first_ssm_step = runtime.session.ssm_state[2]
    assert runtime.session.cortex_state.cortical_memory_keys.shape == (1, 0, 8)
    assert runtime.session.cortex_state.cortical_memory_values.shape == (1, 0, 8)

    screen = torch.randn(1, 8, device=next(agent.parameters()).device)
    audio = torch.randn_like(screen)
    mixed_text = "화면과 음성의 맥락을 함께 처리한다."
    mixed_result = runtime.step_multimodal(
        screen_embedding=screen,
        audio_embedding=audio,
        text=mixed_text,
        surprise=0.3,
        provenance="screen-audio-text:test",
    )
    assert len(mixed_result.agent_result) == 7
    expected_ssm_step = first_ssm_step + len(agent.tokenizer.encode(mixed_text)) + 1
    assert runtime.session.ssm_state[2] == expected_ssm_step
    assert runtime.session.cortex_state.cortical_memory_keys.shape == (1, 0, 8)
    assert runtime.session.cortex_state.cortical_memory_values.shape == (1, 0, 8)


def test_multimodal_input_requires_at_least_one_real_modality():
    runtime, _, _ = make_runtime()
    with pytest.raises(ValueError, match="at least one"):
        runtime.step_multimodal(surprise=0.1)



def test_legacy_cortex_state_mapping_without_cortical_slots_remains_loadable():
    from evolution.brain_lifecycle import _cortex_state_from_mapping

    legacy = {
        "left_router": {"fatigue": torch.ones(1, 2)},
        "right_router": {"fatigue": torch.ones(1, 2)},
        "astrocyte": {"context": torch.zeros(1, 4)},
        "hippocampus": {"fast_weights": torch.zeros(1, 4, 4)},
    }
    restored = _cortex_state_from_mapping(legacy, torch.device("cpu"))

    assert restored.cortical_memory_keys is None
    assert restored.cortical_memory_values is None
    assert restored.cortical_memory_ids == ()
