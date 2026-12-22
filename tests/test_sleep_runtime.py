import pytest

from core.sleep_runtime import (
    MemoryReplaySelector, ReplayMemory, SleepConsolidationRunner,
    EpisodicTensorTrace, HippocampalEpisodicReplayBuffer, HippocampalReplayRunner,
    SleepEvaluationPolicy, SleepPressureConfig, SleepPressureController,
    SleepPressureState, SleepQualityMetrics, SleepSignals, SleepStage,
    SleepStageManager, SleepStageSegment, SleepStageState,
)


def signals(urgency=0.0):
    return SleepSignals(0.9, 0.9, 0.9, 0.9, 0.9, urgency)


def test_pressure_debounce_and_trigger():
    controller = SleepPressureController(SleepPressureConfig(consecutive_steps=3))
    state = SleepPressureState()
    decisions = []
    for step in range(3):
        decision, state = controller.step(signals(), state, step)
        decisions.append(decision)
    assert [d.should_sleep for d in decisions] == [False, False, True]


def test_urgency_defers_and_cooldown_prevents_retrigger():
    controller = SleepPressureController(SleepPressureConfig(
        consecutive_steps=1, cooldown_steps=5))
    state = SleepPressureState()
    decision, state = controller.step(signals(0.95), state, 0)
    assert decision.deferred_for_urgency and not decision.should_sleep
    decision, state = controller.step(signals(), state, 1)
    assert decision.should_sleep
    decision, state = controller.step(signals(), state, 2)
    assert decision.reason == "cooldown" and not decision.should_sleep


def test_pressure_validates_inputs_and_monotonic_steps():
    controller = SleepPressureController()
    with pytest.raises(ValueError):
        SleepSignals(1.1, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        controller.step(signals(), SleepPressureState(last_step=4), 4)


def test_stage_manager_cycles_and_finishes():
    manager = SleepStageManager((
        SleepStageSegment(SleepStage.NREM_SLOW_WAVE, 2),
        SleepStageSegment(SleepStage.NREM_SPINDLE, 1),
        SleepStageSegment(SleepStage.REM, 1),
    ))
    snap = manager.start(SleepStageState())
    assert snap.stage is SleepStage.NREM_SLOW_WAVE
    snap = manager.advance(snap.state)
    snap = manager.advance(snap.state)
    assert snap.stage is SleepStage.NREM_SPINDLE
    snap = manager.advance(snap.state)
    assert snap.stage is SleepStage.REM
    snap = manager.advance(snap.state)
    assert snap.stage is SleepStage.NREM_SLOW_WAVE
    assert snap.state.completed_cycles == 1
    assert not manager.finish(snap.state).active


def test_replay_selection_is_deterministic_and_preserves_provenance():
    selector = MemoryReplaySelector()
    memories = (
        ReplayMemory("low", .1, .1, .1, provenance="source:a"),
        ReplayMemory("high", 1, .9, .8, .7, provenance="source:b"),
        ReplayMemory("old", 1, .9, .8, .7, replay_count=20),
    )
    result = selector.select(memories, 2)
    assert [item.memory_id for item in result] == ["high", "low"]
    assert result[0].provenance == "source:b"
    assert selector.select(memories, 0) == ()


def test_replay_rejects_duplicates_and_invalid_limit():
    selector = MemoryReplaySelector()
    item = ReplayMemory("x", .5, .5, .5)
    with pytest.raises(ValueError):
        selector.select((item, item), 1)
    with pytest.raises(ValueError):
        selector.select((item,), -1)


def test_existing_sleep_consolidator_is_called_only_for_nrem():
    class FakeConsolidator:
        def __init__(self):
            self.calls = []
        def consolidate(self, buffer, optimizer, *, live_model, provenance):
            self.calls.append((buffer, optimizer, live_model, provenance))
            return 2

    runner = SleepConsolidationRunner()
    consolidator = FakeConsolidator()
    buffer, optimizer = [("experience",)], object()
    result = runner.run(
        consolidator, buffer, optimizer, SleepStage.NREM_SPINDLE,
        baseline_snapshot_id="baseline-v1", candidate_snapshot_id="candidate-v1",
        live_model=object(), provenance="sleep-replay:test",
    )
    assert result.updates == 2
    assert result.stage is SleepStage.NREM_SPINDLE
    assert len(consolidator.calls) == 1
    assert consolidator.calls[0][:2] == (buffer, optimizer)
    assert consolidator.calls[0][3] == "sleep-replay:test"


@pytest.mark.parametrize("stage", [SleepStage.AWAKE, SleepStage.REM])
def test_existing_consolidator_is_not_called_outside_nrem(stage):
    class FakeConsolidator:
        def consolidate(self, buffer, optimizer, *, live_model, provenance):
            raise AssertionError("must not be called")

    with pytest.raises(ValueError, match="NREM"):
        SleepConsolidationRunner().run(
            FakeConsolidator(), [], object(), stage,
            baseline_snapshot_id="base", candidate_snapshot_id="candidate",
            live_model=object(), provenance="sleep-replay:test",
        )


def test_consolidation_requires_distinct_snapshot_ids():
    class FakeConsolidator:
        def consolidate(self, buffer, optimizer, *, live_model, provenance):
            return 0

    with pytest.raises(ValueError, match="distinct"):
        SleepConsolidationRunner().run(
            FakeConsolidator(), [], object(), SleepStage.NREM_SLOW_WAVE,
            baseline_snapshot_id="same", candidate_snapshot_id="same",
            live_model=object(), provenance="sleep-replay:test",
        )


def test_quality_gate_rejects_regressions_and_accepts_safe_candidate():
    baseline = SleepQualityMetrics(.9, .8, .2, .85)
    degraded = SleepQualityMetrics(.86, .82, .24, .84)
    result = SleepEvaluationPolicy().evaluate(baseline, degraded, "bad")
    assert not result.accepted
    assert set(result.regressions) == {"retention", "interference"}
    improved = SleepQualityMetrics(.91, .82, .18, .86)
    result = SleepEvaluationPolicy().evaluate(baseline, improved, "good")
    assert result.accepted and result.regressions == ()


def test_quality_gate_flags_regression_above_tolerance_boundary():
    baseline = SleepQualityMetrics(.9, .8, .2, .85)
    candidate = SleepQualityMetrics(.9, .8, .2, .838)
    result = SleepEvaluationPolicy().evaluate(baseline, candidate)
    assert not result.accepted
    assert result.regressions == ("predictive_calibration",)


def test_policy_rejects_invalid_tolerance():
    with pytest.raises(ValueError):
        SleepEvaluationPolicy(retention_tolerance=-.1)


def test_runner_integrates_with_repository_sleep_consolidator_on_candidate_model():
    import torch
    from torch import nn
    from evolution.sleep_consolidator import SleepConsolidator

    class TinyCandidateBrain(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 1, bias=False)

        def cerebellum(self, state):
            return self.linear(state), None

    candidate_model = TinyCandidateBrain()
    optimizer = torch.optim.SGD(candidate_model.parameters(), lr=0.1)
    consolidator = SleepConsolidator(candidate_model, rigidity=0.0)
    state_x = torch.tensor([[1.0, -1.0]])
    target = torch.tensor([[0.5]])
    before = candidate_model.linear.weight.detach().clone()

    result = SleepConsolidationRunner().run(
        consolidator, [(state_x, target, 0.9)], optimizer,
        SleepStage.NREM_SLOW_WAVE,
        baseline_snapshot_id="immutable-baseline",
        candidate_snapshot_id="isolated-candidate",
        live_model=TinyCandidateBrain(),
        provenance="episodic-buffer:verified-test",
    )

    assert result.updates == 1
    assert not torch.equal(before, candidate_model.linear.weight.detach())



def test_sleep_consolidator_rejects_live_parameter_storage_aliases():
    import torch
    from torch import nn
    from evolution.sleep_consolidator import SleepConsolidator

    class TinyBrain(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 1, bias=False)

        def cerebellum(self, state):
            return self.linear(state), None

    candidate = TinyBrain()
    live = TinyBrain()
    live.linear.weight = candidate.linear.weight
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    consolidator = SleepConsolidator(candidate, rigidity=0.0)
    before = candidate.linear.weight.detach().clone()
    with pytest.raises(PermissionError, match="share parameter storage"):
        consolidator.consolidate(
            [(torch.ones(1, 2), torch.zeros(1, 1), 0.9)],
            optimizer,
            live_model=live,
            provenance="sleep-replay:alias-test",
        )
    assert torch.equal(candidate.linear.weight, before)


def test_sleep_consolidator_rejects_shared_live_buffer_storage():
    import torch
    from torch import nn
    from evolution.sleep_consolidator import SleepConsolidator

    class TinyBrain(nn.Module):
        def __init__(self, shared_buffer):
            super().__init__()
            self.linear = nn.Linear(2, 1, bias=False)
            self.register_buffer("running_context", shared_buffer)

        def cerebellum(self, state):
            return self.linear(state) + self.running_context.sum() * 0.0, None

    shared = torch.zeros(2)
    candidate = TinyBrain(shared)
    live = TinyBrain(shared)
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    consolidator = SleepConsolidator(candidate, rigidity=0.0)
    with pytest.raises(PermissionError, match="parameter or buffer storage"):
        consolidator.consolidate(
            [(torch.ones(1, 2), torch.zeros(1, 1), 0.9)],
            optimizer,
            live_model=live,
            provenance="sleep-replay:buffer-alias-test",
        )


def test_sleep_consolidator_rolls_back_partial_optimizer_failure():
    import torch
    from torch import nn
    from evolution.sleep_consolidator import SleepConsolidator

    class TinyBrain(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 1, bias=False)

        def cerebellum(self, state):
            return self.linear(state), None

    candidate = TinyBrain()
    live = TinyBrain()
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1, momentum=0.9)
    consolidator = SleepConsolidator(candidate, rigidity=0.0)
    before = candidate.linear.weight.detach().clone()

    def mutate_then_fail(*args, **kwargs):
        with torch.no_grad():
            candidate.linear.weight.add_(10.0)
        raise RuntimeError("simulated optimizer interruption")

    optimizer.step = mutate_then_fail
    with pytest.raises(RuntimeError, match="simulated optimizer interruption"):
        consolidator.consolidate(
            [(torch.ones(1, 2), torch.zeros(1, 1), 0.9)],
            optimizer,
            live_model=live,
            provenance="sleep-replay:rollback-test",
        )
    assert torch.equal(candidate.linear.weight, before)


def test_sleep_consolidator_requires_provenance_and_live_model_reference():
    import torch
    from torch import nn
    from evolution.sleep_consolidator import SleepConsolidator

    class TinyBrain(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 1, bias=False)

        def cerebellum(self, state):
            return self.linear(state), None

    candidate = TinyBrain()
    live = TinyBrain()
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    consolidator = SleepConsolidator(candidate)
    batch = [(torch.ones(1, 2), torch.zeros(1, 1), 0.9)]
    with pytest.raises(ValueError, match="source provenance"):
        consolidator.consolidate(
            batch, optimizer, live_model=live, provenance=" "
        )
    with pytest.raises(PermissionError, match="live model"):
        consolidator.consolidate(
            batch, optimizer, live_model=candidate, provenance="sleep:test"
        )


def test_hippocampal_replay_updates_only_cloned_fast_weight_state():
    import torch
    from core.dynamic_circuits import HippocampalFastMemory

    torch.manual_seed(7)
    hippocampus = HippocampalFastMemory(hidden_dim=4, lr=0.1, decay=1.0)
    baseline = hippocampus.initial_state(batch_size=2)
    original_state = baseline.fast_weights.clone()
    original_parameters = [p.detach().clone() for p in hippocampus.parameters()]
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    embedding = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0, 0.0]])
    buffer.add(EpisodicTensorTrace(
        "episode-1", embedding, importance=0.9, recency=0.8,
        uncertainty=0.7, provenance="sensor:screen/frame:12",
    ))

    report = buffer.replay(hippocampus, baseline, limit=1)

    assert report.replayed_trace_ids == ("episode-1",)
    assert report.skipped_trace_ids == ()
    assert report.baseline_state_unchanged
    assert report.module_parameters_unchanged
    assert torch.equal(baseline.fast_weights, original_state)
    assert not torch.equal(report.candidate_state.fast_weights, original_state)
    assert all(torch.equal(old, new) for old, new in zip(
        original_parameters, hippocampus.parameters()
    ))
    assert report.provenance == ("sensor:screen/frame:12",)
    assert buffer.traces()[0].replay_count == 1


def test_hippocampal_replay_is_deterministic_and_respects_replay_penalty():
    import torch
    from core.dynamic_circuits import HippocampalFastMemory

    hippocampus = HippocampalFastMemory(hidden_dim=3, lr=0.05, decay=1.0)
    state = hippocampus.initial_state(batch_size=1)
    buffer = HippocampalEpisodicReplayBuffer(capacity=3)
    for trace_id, importance, step in (("a", .8, 1), ("b", .8, 2)):
        buffer.add(EpisodicTensorTrace(
            trace_id, torch.ones(1, 3) * step, importance, .8, .5,
            created_step=step, provenance=f"episode:{trace_id}",
        ))
    first = buffer.replay(hippocampus, state, limit=1)
    assert first.replayed_trace_ids == ("a",)
    second = buffer.replay(hippocampus, state, limit=1)
    assert second.replayed_trace_ids == ("b",)


def test_hippocampal_replay_buffer_capacity_evicts_oldest():
    import torch

    buffer = HippocampalEpisodicReplayBuffer(capacity=2)
    for trace_id, step in (("a", 1), ("b", 2), ("c", 3)):
        evicted = buffer.add(EpisodicTensorTrace(
            trace_id, torch.ones(1, 2), .5, .5, .5, created_step=step
        ))
    assert evicted == "a"
    assert [trace.trace_id for trace in buffer.traces()] == ["b", "c"]


def test_hippocampal_replay_rejects_invalid_trace_and_state():
    import torch
    from core.dynamic_circuits import HippocampalFastMemory
    from core.neural_state import HippocampalMemoryState

    with pytest.raises(ValueError):
        EpisodicTensorTrace("bad", torch.ones(1, 2), 1.2, .5, .5)
    buffer = HippocampalEpisodicReplayBuffer(capacity=2)
    hippocampus = HippocampalFastMemory(hidden_dim=2)
    wrong_batch_state = hippocampus.initial_state(batch_size=1)
    buffer.add(EpisodicTensorTrace("batch-two", torch.ones(2, 2), .5, .5, .5))
    report = buffer.replay(hippocampus, wrong_batch_state, limit=1)
    assert report.replayed_trace_ids == ()
    assert report.skipped_trace_ids == ("batch-two",)
    with pytest.raises(ValueError):
        buffer.replay(hippocampus, wrong_batch_state, limit=-1)
    with pytest.raises(TypeError):
        buffer.replay(hippocampus, object(), limit=1)



def test_hippocampal_replay_runner_enforces_slow_wave_stage():
    import torch
    from core.dynamic_circuits import HippocampalFastMemory

    hippocampus = HippocampalFastMemory(hidden_dim=2)
    state = hippocampus.initial_state(batch_size=1)
    buffer = HippocampalEpisodicReplayBuffer(capacity=2)
    buffer.add(EpisodicTensorTrace("e1", torch.ones(1, 2), .5, .5, .5))
    runner = HippocampalReplayRunner()
    with pytest.raises(ValueError, match="NREM_SLOW_WAVE"):
        runner.run(buffer, hippocampus, state, SleepStage.REM, limit=1)
    result = runner.run(
        buffer, hippocampus, state, SleepStage.NREM_SLOW_WAVE, limit=1
    )
    assert result.replayed_trace_ids == ("e1",)



def test_cortex_sleep_integrator_returns_candidate_state_without_mutating_baseline():
    import torch
    from types import SimpleNamespace
    from core.dynamic_circuits import HippocampalFastMemory
    from core.neural_state import CortexState, RouterState, AstrocyteState
    from core.sleep_runtime import CortexSleepIntegrator

    torch.manual_seed(19)
    hippocampus = HippocampalFastMemory(hidden_dim=3, lr=0.1, decay=1.0)
    baseline_memory = hippocampus.initial_state(batch_size=1)
    baseline = CortexState(
        left_router=RouterState(torch.tensor([[0.2, 0.3]])),
        right_router=RouterState(torch.tensor([[0.4, 0.5]])),
        astrocyte=AstrocyteState(torch.tensor([[0.1, 0.2, 0.3]])),
        hippocampus=baseline_memory,
    )
    original_memory = baseline_memory.fast_weights.clone()
    original_left = baseline.left_router.fatigue.clone()
    original_right = baseline.right_router.fatigue.clone()
    original_astro = baseline.astrocyte.context.clone()
    buffer = HippocampalEpisodicReplayBuffer(capacity=2)
    buffer.add(EpisodicTensorTrace(
        "awake-experience-1",
        torch.tensor([[1.0, 0.0, 0.5]]),
        importance=0.9,
        recency=0.9,
        uncertainty=0.8,
        provenance="cortex-hidden-state:test",
    ))
    cortex = SimpleNamespace(hippocampus=hippocampus)

    report = CortexSleepIntegrator().run(
        buffer, cortex, baseline, SleepStage.NREM_SLOW_WAVE, limit=1
    )

    assert report.baseline_state_unchanged
    assert report.replay_report.replayed_trace_ids == ("awake-experience-1",)
    assert torch.equal(baseline.hippocampus.fast_weights, original_memory)
    assert not torch.equal(
        report.candidate_state.hippocampus.fast_weights, original_memory
    )
    assert torch.equal(baseline.left_router.fatigue, original_left)
    assert torch.equal(baseline.right_router.fatigue, original_right)
    assert torch.equal(baseline.astrocyte.context, original_astro)
    assert report.candidate_state.left_router is baseline.left_router
    assert report.candidate_state.right_router is baseline.right_router
    assert report.candidate_state.astrocyte is baseline.astrocyte


def test_cortex_sleep_integrator_rejects_non_nrem_without_state_changes():
    import torch
    from types import SimpleNamespace
    from core.dynamic_circuits import HippocampalFastMemory
    from core.neural_state import CortexState, RouterState, AstrocyteState
    from core.sleep_runtime import CortexSleepIntegrator

    hippocampus = HippocampalFastMemory(hidden_dim=2)
    memory = hippocampus.initial_state(batch_size=1)
    baseline = CortexState(
        RouterState(torch.ones(1, 1)),
        RouterState(torch.ones(1, 1)),
        AstrocyteState(torch.ones(1, 2)),
        memory,
    )
    buffer = HippocampalEpisodicReplayBuffer(capacity=1)
    before = memory.fast_weights.clone()

    with pytest.raises(ValueError, match="NREM_SLOW_WAVE"):
        CortexSleepIntegrator().run(
            buffer, SimpleNamespace(hippocampus=hippocampus),
            baseline, SleepStage.REM, limit=1,
        )

    assert torch.equal(memory.fast_weights, before)
