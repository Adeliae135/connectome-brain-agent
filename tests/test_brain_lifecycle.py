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
from memory.long_term_memory import LongTermMemory


class LifecycleAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cortex = HemisphericDualCortex(
            hidden_dim=4, num_experts=4, hcp_adj=torch.eye(4),
            h01_mask=torch.ones(4, 4), top_k=2,
        )
        self.projection = nn.Linear(4, 4)
        self.received_temporal = []

    def step(self, x, *, cortex_state=None, return_cortex_state=False,
             cortical_associative_memory_state=None,
             top_down_learning_runtime=None, top_down_prediction_requests=(),
             prev_s=None, prev_p=None, ssm_s=None,
             text_token_ids=None, modality_mask=None):
        self.received_top_down_learning_runtime = top_down_learning_runtime
        self.received_temporal.append({
            "prev_s": None if prev_s is None else prev_s.detach().clone(),
            "prev_p": None if prev_p is None else prev_p.detach().clone(),
            "ssm_s": None if ssm_s is None else ssm_s.detach().clone(),
            "text_token_ids": text_token_ids,
            "modality_mask": modality_mask,
        })
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                x.shape[0], device=x.device, dtype=x.dtype
            )
        output, next_state = self.cortex(
            x, surprise=0.4,
            focus_gain=torch.ones(x.shape[0], 1, device=x.device),
            explore_gain=torch.zeros(x.shape[0], 1, device=x.device),
            state=cortex_state, update_state=True, return_state=True,
            associative_memory_state=cortical_associative_memory_state,
        )
        result = (output, output, self.projection(output), output.detach().clone(), 0.5, "TEST", next_state)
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


def make_runtime(*, evolve=True, long_term_memory=None):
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
        long_term_memory=long_term_memory,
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


def test_lifecycle_feeds_previous_sensory_prediction_and_ssm_state_into_next_step():
    runtime, _, _ = make_runtime(evolve=False)
    runtime.step(torch.randn(1, 4), surprise=0.1, provenance="temporal:first")
    expected_previous_sensory = runtime.session.previous_sensory_state.clone()
    expected_previous_prediction = runtime.session.previous_prediction.clone()
    expected_ssm_state = runtime.session.ssm_state.clone()

    runtime.step(torch.randn(1, 4), surprise=0.1, provenance="temporal:second")

    received = runtime.agent.received_temporal[-1]
    assert torch.equal(received["prev_s"], expected_previous_sensory)
    assert torch.equal(received["prev_p"], expected_previous_prediction)
    assert torch.equal(received["ssm_s"], expected_ssm_state)


def test_lifecycle_rejects_external_temporal_state_overrides():
    runtime, _, _ = make_runtime(evolve=False)
    with pytest.raises(ValueError, match="lifecycle-managed"):
        runtime.step(
            torch.randn(1, 4), surprise=0.1, prev_s=torch.zeros(1, 4)
        )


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
    assert torch.equal(
        restored.session.previous_sensory_state,
        runtime.session.previous_sensory_state,
    )
    assert torch.equal(
        restored.session.previous_prediction,
        runtime.session.previous_prediction,
    )
    assert torch.equal(restored.session.ssm_state, runtime.session.ssm_state)


def test_lifecycle_transfers_replayed_hippocampal_targets_into_cortex():
    torch.manual_seed(73)
    runtime, _, _ = make_runtime()
    before = [
        parameter.detach().clone()
        for parameter in runtime.agent.cortex.parameters()
    ]

    result = runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.9,
        provenance="sleep-transfer:example",
    )

    report = result.cortical_transfer_report
    assert report is not None
    assert report.example_count == 1
    assert report.optimizer_steps == 1
    assert report.provenance == ("sleep-transfer:example",)
    assert torch.isfinite(torch.tensor(report.initial_loss))
    assert torch.isfinite(torch.tensor(report.final_loss))
    # Sleep transfer must never mutate the live serving cortex in place.
    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(before, runtime.agent.cortex.parameters())
    )
    assert runtime.cortical_transfer_candidate is not None
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, runtime.cortical_transfer_candidate.parameters())
    )


def test_lifecycle_checkpoint_round_trips_cortical_transfer_candidate():
    runtime, _, _ = make_runtime()
    runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.9,
        provenance="candidate-checkpoint",
    )
    assert runtime.cortical_transfer_candidate is not None
    payload = runtime.state_dict()

    restored, _, _ = make_runtime()
    restored.load_state_dict(payload)
    assert restored.cortical_transfer_candidate is not None
    for key, value in runtime.cortical_transfer_candidate.state_dict().items():
        assert torch.equal(
            value.detach().cpu(),
            restored.cortical_transfer_candidate.state_dict()[key].detach().cpu(),
        )
    assert all(
        candidate.untyped_storage().data_ptr() != live.untyped_storage().data_ptr()
        for candidate, live in zip(
            restored.cortical_transfer_candidate.parameters(),
            restored.agent.cortex.parameters(),
        )
    )


def test_lifecycle_skips_cortical_transfer_when_no_trace_was_replayed():
    runtime, _, _ = make_runtime()
    result = runtime.step(
        torch.randn(1, 4), surprise=0.9, replay_limit=0,
        provenance="not-replayed",
    )
    assert result.sleep_decision.should_sleep
    assert result.cortical_transfer_report is None



def test_lifecycle_persists_all_experiences_beyond_bounded_replay_buffer(tmp_path):
    memory = LongTermMemory(tmp_path / "long-term-memory")
    runtime, _, _ = make_runtime(long_term_memory=memory)

    first_result = runtime.step(
        torch.full((1, 4), 0.0),
        surprise=0.1,
        provenance="persistent-experience:0",
    )
    first_embedding = first_result.agent_result[1].detach().cpu()
    for index in range(1, 12):
        runtime.step(
            torch.full((1, 4), float(index)),
            surprise=0.1,
            provenance=f"persistent-experience:{index}",
        )

    # The hippocampal replay buffer remains bounded, while the archive grows.
    assert len(runtime.replay_buffer) == runtime.replay_buffer.capacity == 8
    records = tuple(memory.iter_records(memory_type="episodic"))
    assert len(records) == 12
    assert {record.provenance for record in records} == {
        f"persistent-experience:{index}" for index in range(12)
    }
    archived = [
        record for record in records
        if record.metadata["trace_id"] == "experience:1"
    ]
    assert len(archived) == 1
    assert torch.equal(
        memory.load_tensor(archived[0].memory_id),
        first_embedding,
    )


def test_lifecycle_checkpoint_persists_top_down_predictor_and_optimizer(tmp_path):
    from perception.contracts import SensorModality
    from perception.sensory_cortex import EncodedSensorySignal
    from perception.top_down_learning import TopDownSensoryLearningRuntime

    path = tmp_path / "top-down-lifecycle.pt"
    runtime, _, _ = make_runtime()
    learning = TopDownSensoryLearningRuntime(learning_rate=1e-3)
    predictor = learning.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4, hidden_dim=12,
    )
    learning.publish(
        torch.randn(6), modality=SensorModality.SCREEN,
        target_timestamp_ns=20, generated_timestamp_ns=10,
        source_region="association_cortex", encoder_id="vision-latent",
        encoder_version="v1", prediction_id="screen-20",
    )
    observed = learning.observe(EncodedSensorySignal(
        modality=SensorModality.SCREEN, source="screen-0", sequence=1,
        timestamp_ns=20, encoder_id="vision-latent", encoder_version="v1",
        representation=torch.tensor([0.25, -0.5, 0.75, 1.0]),
    ))
    assert observed is not None
    runtime = ContinuousBrainLifecycleRuntime(
        runtime.agent, config=runtime.config,
        checkpoint_store=RuntimeCheckpointStore(path),
        top_down_learning_runtime=learning,
    )
    runtime.step(torch.randn(1, 4), surprise=0.2)
    assert runtime.agent.received_top_down_learning_runtime is learning
    runtime.save_checkpoint()

    restored_learning = TopDownSensoryLearningRuntime(learning_rate=1e-3)
    restored_predictor = restored_learning.register_predictor(
        SensorModality.SCREEN, "vision-latent", "v1",
        context_dim=6, embedding_dim=4, hidden_dim=12,
    )
    restored = ContinuousBrainLifecycleRuntime(
        LifecycleAgent(), config=runtime.config,
        checkpoint_store=RuntimeCheckpointStore(path),
        top_down_learning_runtime=restored_learning,
    )
    restored.restore_checkpoint(map_location="cpu")

    assert restored_learning.pending_count() == 0
    assert restored_learning._bindings[
        (SensorModality.SCREEN, "vision-latent", "v1")
    ].optimizer_steps == 1
    for name, value in predictor.state_dict().items():
        assert torch.equal(value, restored_predictor.state_dict()[name])
    source_optimizer = learning._bindings[
        (SensorModality.SCREEN, "vision-latent", "v1")
    ].optimizer.state_dict()
    restored_optimizer = restored_learning._bindings[
        (SensorModality.SCREEN, "vision-latent", "v1")
    ].optimizer.state_dict()
    assert source_optimizer["state"].keys() == restored_optimizer["state"].keys()
    for key, state in source_optimizer["state"].items():
        for state_name, value in state.items():
            other = restored_optimizer["state"][key][state_name]
            if torch.is_tensor(value):
                assert torch.equal(value, other)
            else:
                assert value == other



class FakeSensoryPlasticityState:
    def __init__(self, value=1.0):
        self.value = torch.tensor([value])

    def to_sections(self):
        return {"trace": self.value.clone()}

    def load_sections(self, sections):
        self.value = sections["trace"].clone()


class FakeSensoryCoordinator(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.agent = agent
        self.projection = nn.Linear(4, 4)
        self.plasticity_runtime = FakeSensoryPlasticityState()


def test_lifecycle_checkpoint_persists_sensory_projection_and_plasticity(tmp_path):
    path = tmp_path / "sensory-lifecycle.pt"
    agent = LifecycleAgent()
    coordinator = FakeSensoryCoordinator(agent)
    with torch.no_grad():
        coordinator.projection.weight.fill_(0.375)
        coordinator.plasticity_runtime.value.fill_(7.0)

    runtime = ContinuousBrainLifecycleRuntime(
        agent,
        config=BrainLifecycleConfig(replay_capacity=8, replay_limit=1),
        checkpoint_store=RuntimeCheckpointStore(path),
        sensory_agent_coordinator=coordinator,
    )
    runtime.save_checkpoint()

    restored_agent = LifecycleAgent()
    restored_coordinator = FakeSensoryCoordinator(restored_agent)
    with torch.no_grad():
        restored_coordinator.projection.weight.zero_()
        restored_coordinator.plasticity_runtime.value.zero_()
    restored = ContinuousBrainLifecycleRuntime(
        restored_agent,
        config=runtime.config,
        checkpoint_store=RuntimeCheckpointStore(path),
        sensory_agent_coordinator=restored_coordinator,
    )
    restored.restore_checkpoint(map_location="cpu")

    assert torch.equal(
        restored_coordinator.projection.weight,
        coordinator.projection.weight,
    )
    assert torch.equal(
        restored_coordinator.plasticity_runtime.value,
        coordinator.plasticity_runtime.value,
    )


def test_lifecycle_rejects_sensory_coordinator_for_different_agent():
    agent = LifecycleAgent()
    other_agent = LifecycleAgent()
    coordinator = FakeSensoryCoordinator(other_agent)
    with pytest.raises(ValueError, match="must wrap the lifecycle agent"):
        ContinuousBrainLifecycleRuntime(
            agent, sensory_agent_coordinator=coordinator,
        )


def test_lifecycle_round_trips_and_restores_verified_cortical_recovery_point():
    from evolution.cortical_candidate_promotion import CorticalCandidatePromoter

    runtime, _, _ = make_runtime()
    recovery = {
        key: value.detach().cpu().clone()
        for key, value in runtime.agent.cortex.state_dict().items()
    }
    digest = CorticalCandidatePromoter.state_digest(recovery)
    runtime.cortical_live_recovery_state = recovery
    runtime.cortical_live_recovery_digest = digest
    runtime.cortical_candidate_training_provenance = {
        "replay-source:previous-cycle",
        "replay-source:current-cycle",
    }
    runtime.cortical_candidate_promoter._record_observation(
        baseline_loss=1.0,
        candidate_loss=0.8,
        relative_improvement=0.2,
        required_improvement=0.01,
        example_count=5,
        promoted=True,
        provenance="checkpointed-promotion-history",
    )

    with torch.no_grad():
        for parameter in runtime.agent.cortex.parameters():
            parameter.add_(1.0)

    payload = runtime.state_dict()
    restored, _, _ = make_runtime()
    restored.load_state_dict(payload)
    assert restored.cortical_live_recovery_digest == digest
    assert restored.cortical_candidate_training_provenance == {
        "replay-source:previous-cycle",
        "replay-source:current-cycle",
    }
    assert restored.cortical_candidate_promoter.history[-1]["provenance"] == (
        "checkpointed-promotion-history"
    )
    assert restored.cortical_promotion_metrics["observation_count"] == 1
    assert restored.cortical_promotion_metrics["promotion_count"] == 1
    restored.restore_cortical_live_recovery()

    assert CorticalCandidatePromoter.state_digest(
        restored.agent.cortex.state_dict()
    ) == digest


def test_lifecycle_rejects_corrupted_cortical_recovery_checkpoint():
    from evolution.cortical_candidate_promotion import CorticalCandidatePromoter

    runtime, _, _ = make_runtime()
    state = {
        key: value.detach().cpu().clone()
        for key, value in runtime.agent.cortex.state_dict().items()
    }
    runtime.cortical_live_recovery_state = state
    runtime.cortical_live_recovery_digest = CorticalCandidatePromoter.state_digest(state)
    payload = runtime.state_dict()
    payload["cortical_live_recovery"]["state"][next(iter(state))] = torch.zeros_like(
        state[next(iter(state))]
    ).tolist()
    restored, _, _ = make_runtime()
    with pytest.raises(ValueError, match="digest mismatch"):
        restored.load_state_dict(payload)


def test_lifecycle_records_and_restores_longitudinal_sleep_cycle_metrics():
    torch.manual_seed(31)
    runtime, _, _ = make_runtime(evolve=False)
    result = runtime.step(
        torch.randn(1, 4), surprise=0.9, importance=0.8,
        conflict=0.2, provenance="sleep-metrics:experience",
    )

    metrics = runtime.sleep_cycle_metrics
    assert metrics["cycle_count"] == 1
    assert metrics["total_replayed_traces"] == sum(
        len(report.replayed_trace_ids) for report in result.replay_reports
    )
    assert metrics["total_skipped_traces"] == sum(
        len(report.skipped_trace_ids) for report in result.replay_reports
    )
    assert metrics["cortical_transfer_examples"] == (
        0 if result.cortical_transfer_report is None
        else result.cortical_transfer_report.example_count
    )
    assert metrics["total_cycle_wall_seconds"] >= 0.0

    payload = runtime.state_dict()
    restored, _, _ = make_runtime(evolve=False)
    restored.load_state_dict(payload)
    assert restored.sleep_cycle_metrics == metrics
