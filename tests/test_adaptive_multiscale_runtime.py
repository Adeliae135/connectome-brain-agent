import pytest

from core.adaptive_multiscale_runtime import (
    AdaptiveMultiScaleRuntime,
    CircuitExecutionRequest,
    CircuitRuntimeState,
    MissingStateAdapterError,
    MissingTierExecutorError,
    StateTransitionError,
    TierExecutionResult,
)
from core.adaptive_resolution import CircuitDemand, ResolutionTier


def make_demand(circuit_id="circuit", *, criticality=1.0, minimum=ResolutionTier.MACRO):
    return CircuitDemand(
        circuit_id=circuit_id,
        salience=0.0,
        prediction_error=0.0,
        uncertainty=0.0,
        task_criticality=criticality,
        minimum_tier=minimum,
    )


class RecordingExecutor:
    def __init__(self, tier, *, step_increment=1):
        self.tier = tier
        self.step_increment = step_increment
        self.contexts = []

    def execute(self, context):
        self.contexts.append(context)
        prior_value = 0 if context.state is None else context.state
        return TierExecutionResult(
            output={"tier": self.tier.name, "payload": context.payload},
            state=prior_value + 1,
            logical_step=context.logical_step + self.step_increment,
            config_fingerprint=f"{self.tier.name.lower()}-config-v1",
        )


class IncrementingStateAdapter:
    def convert(self, state, target_tier):
        return CircuitRuntimeState(
            circuit_id=state.circuit_id,
            tier=target_tier,
            state=state.state,
            logical_step=state.logical_step,
            config_fingerprint=f"{target_tier.name.lower()}-config-v1",
        )


class BrokenStepAdapter:
    def convert(self, state, target_tier):
        return CircuitRuntimeState(
            circuit_id=state.circuit_id,
            tier=target_tier,
            state=state.state,
            logical_step=state.logical_step + 1,
            config_fingerprint="broken",
        )


def test_runtime_executes_selected_tier_and_returns_caller_owned_state():
    runtime = AdaptiveMultiScaleRuntime()
    macro = RecordingExecutor(ResolutionTier.MACRO)
    runtime.register_executor(ResolutionTier.MACRO, macro)

    result = runtime.run(
        [CircuitExecutionRequest(make_demand(criticality=0.0), payload="input")],
        budget=1.0,
    )

    assert result.plan.by_circuit["circuit"].tier == ResolutionTier.MACRO
    assert result.by_circuit["circuit"].tier == ResolutionTier.MACRO
    assert result.states["circuit"].state == 1
    assert result.states["circuit"].logical_step == 1
    assert macro.contexts[0].state is None
    assert macro.contexts[0].logical_step == 0


def test_runtime_reuses_same_tier_state_without_adapter():
    runtime = AdaptiveMultiScaleRuntime()
    meso = RecordingExecutor(ResolutionTier.MESO)
    runtime.register_executor(ResolutionTier.MESO, meso)
    initial = CircuitRuntimeState(
        circuit_id="circuit",
        tier=ResolutionTier.MESO,
        state=7,
        logical_step=12,
        config_fingerprint="meso-config-v1",
    )

    result = runtime.run(
        [CircuitExecutionRequest(make_demand(minimum=ResolutionTier.MESO), "x", initial)],
        budget=4.0,
    )

    assert meso.contexts[0].state == 7
    assert meso.contexts[0].logical_step == 12
    assert result.states["circuit"].logical_step == 13
    assert result.by_circuit["circuit"].previous_tier == ResolutionTier.MESO


def test_runtime_requires_explicit_state_adapter_for_tier_change():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(
        ResolutionTier.MICRO, RecordingExecutor(ResolutionTier.MICRO)
    )
    initial = CircuitRuntimeState(
        "circuit", ResolutionTier.MACRO, 2, 5, "macro-v1"
    )

    with pytest.raises(MissingStateAdapterError, match="MACRO->MICRO"):
        runtime.run(
            [CircuitExecutionRequest(make_demand(), "x", initial)],
            budget=16.0,
        )


def test_runtime_uses_registered_adapter_and_preserves_logical_time():
    runtime = AdaptiveMultiScaleRuntime()
    micro = RecordingExecutor(ResolutionTier.MICRO)
    runtime.register_executor(ResolutionTier.MICRO, micro)
    runtime.register_state_adapter(
        ResolutionTier.MACRO,
        ResolutionTier.MICRO,
        IncrementingStateAdapter(),
    )
    initial = CircuitRuntimeState(
        "circuit", ResolutionTier.MACRO, 2, 5, "macro-v1"
    )

    result = runtime.run(
        [CircuitExecutionRequest(make_demand(), "x", initial)],
        budget=16.0,
    )

    assert micro.contexts[0].state == 2
    assert micro.contexts[0].logical_step == 5
    assert micro.contexts[0].config_fingerprint == "micro-config-v1"
    assert result.states["circuit"].tier == ResolutionTier.MICRO
    assert result.states["circuit"].logical_step == 6


def test_runtime_rejects_adapter_that_changes_logical_time():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(
        ResolutionTier.MICRO, RecordingExecutor(ResolutionTier.MICRO)
    )
    runtime.register_state_adapter(
        ResolutionTier.MACRO, ResolutionTier.MICRO, BrokenStepAdapter()
    )
    initial = CircuitRuntimeState(
        "circuit", ResolutionTier.MACRO, 2, 5, "macro-v1"
    )

    with pytest.raises(StateTransitionError, match="logical_step"):
        runtime.run(
            [CircuitExecutionRequest(make_demand(), "x", initial)],
            budget=16.0,
        )


def test_runtime_fails_if_selected_tier_has_no_executor():
    runtime = AdaptiveMultiScaleRuntime()
    with pytest.raises(MissingTierExecutorError, match="MACRO"):
        runtime.run(
            [CircuitExecutionRequest(make_demand(criticality=0.0), "x")],
            budget=1.0,
        )


def test_runtime_sorts_records_and_rejects_duplicate_circuits():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(
        ResolutionTier.MACRO, RecordingExecutor(ResolutionTier.MACRO)
    )
    result = runtime.run(
        [
            CircuitExecutionRequest(make_demand("z", criticality=0.0), "z"),
            CircuitExecutionRequest(make_demand("a", criticality=0.0), "a"),
        ],
        budget=2.0,
    )
    assert [item.circuit_id for item in result.records] == ["a", "z"]
    assert list(result.states) == ["a", "z"]

    with pytest.raises(ValueError, match="unique"):
        runtime.run(
            [
                CircuitExecutionRequest(make_demand("same"), "a"),
                CircuitExecutionRequest(make_demand("same"), "b"),
            ],
            budget=32.0,
        )


def test_runtime_rejects_executor_logical_step_regression():
    class RegressingExecutor:
        def execute(self, context):
            return TierExecutionResult(
                output=None,
                state=0,
                logical_step=context.logical_step - 1,
                config_fingerprint="valid",
            )

    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(ResolutionTier.MESO, RegressingExecutor())
    initial = CircuitRuntimeState(
        "circuit", ResolutionTier.MESO, 1, 4, "meso-v1"
    )
    with pytest.raises(ValueError, match="backwards"):
        runtime.run(
            [CircuitExecutionRequest(make_demand(minimum=ResolutionTier.MESO), "x", initial)],
            budget=4.0,
        )


def test_runtime_does_not_return_partial_state_when_later_circuit_fails():
    class FailOnPayload:
        def execute(self, context):
            if context.payload == "fail":
                raise RuntimeError("synthetic executor failure")
            return TierExecutionResult(
                output=context.payload,
                state=1,
                logical_step=1,
                config_fingerprint="macro-v1",
            )

    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(ResolutionTier.MACRO, FailOnPayload())
    requests = [
        CircuitExecutionRequest(make_demand("a", criticality=0.0), "ok"),
        CircuitExecutionRequest(make_demand("b", criticality=0.0), "fail"),
    ]
    with pytest.raises(RuntimeError, match="synthetic"):
        runtime.run(requests, budget=2.0)
