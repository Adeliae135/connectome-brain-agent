import pytest

from core.sleep_runtime import (
    MemoryReplaySelector, ReplayMemory, SleepConsolidationRunner,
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
        def consolidate(self, buffer, optimizer):
            self.calls.append((buffer, optimizer))
            return 2

    runner = SleepConsolidationRunner()
    consolidator = FakeConsolidator()
    buffer, optimizer = [("experience",)], object()
    result = runner.run(
        consolidator, buffer, optimizer, SleepStage.NREM_SPINDLE,
        baseline_snapshot_id="baseline-v1", candidate_snapshot_id="candidate-v1",
    )
    assert result.updates == 2
    assert result.stage is SleepStage.NREM_SPINDLE
    assert consolidator.calls == [(buffer, optimizer)]


@pytest.mark.parametrize("stage", [SleepStage.AWAKE, SleepStage.REM])
def test_existing_consolidator_is_not_called_outside_nrem(stage):
    class FakeConsolidator:
        def consolidate(self, buffer, optimizer):
            raise AssertionError("must not be called")

    with pytest.raises(ValueError, match="NREM"):
        SleepConsolidationRunner().run(
            FakeConsolidator(), [], object(), stage,
            baseline_snapshot_id="base", candidate_snapshot_id="candidate",
        )


def test_consolidation_requires_distinct_snapshot_ids():
    class FakeConsolidator:
        def consolidate(self, buffer, optimizer):
            return 0

    with pytest.raises(ValueError, match="distinct"):
        SleepConsolidationRunner().run(
            FakeConsolidator(), [], object(), SleepStage.NREM_SLOW_WAVE,
            baseline_snapshot_id="same", candidate_snapshot_id="same",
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
    )

    assert result.updates == 1
    assert not torch.equal(before, candidate_model.linear.weight.detach())
