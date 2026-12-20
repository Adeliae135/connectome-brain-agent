import pytest
import torch

from core.adaptive_multiscale_runtime import (
    AdaptiveMultiScaleRuntime,
    CircuitExecutionRequest,
    CircuitRuntimeState,
)
from core.adaptive_resolution import CircuitDemand, ResolutionTier
from core.macro_rate_runtime import (
    MacroRateParameters,
    MacroRatePopulation,
    MacroRateRequest,
    MacroRateState,
    MacroRateTierExecutor,
)


def make_request(*, steps=6, initial_state=None, current=None):
    if current is None:
        current = torch.full((steps, 2, 3), 8.0, dtype=torch.float32)
    return MacroRateRequest(
        input_current_pA=current,
        weights=torch.tensor(
            [[0.0, 0.4, 0.2], [0.3, 0.0, 0.1], [0.2, 0.2, 0.0]],
            dtype=current.dtype,
            device=current.device,
        ),
        inhibitory=torch.tensor([False, True, False], device=current.device),
        dt_ms=1.0,
        parameters=MacroRateParameters(
            tau_rate_ms=10.0,
            tau_adaptation_ms=50.0,
            gain_per_pA=0.03,
            threshold_pA=2.0,
            adaptation_gain_pA=0.1,
            maximum_rate_hz=80.0,
        ),
        initial_state=initial_state,
    )


def test_macro_rate_population_shapes_bounds_and_logical_step():
    result = MacroRatePopulation().simulate(make_request())
    assert result.activity_hz.shape == (6, 2, 3)
    assert result.adaptation.shape == (6, 2, 3)
    assert result.final_state.logical_step == 6
    assert torch.all(result.activity_hz >= 0)
    assert torch.all(result.activity_hz <= 80.0)
    assert result.metadata["individual_spikes_represented"] is False


def test_macro_rate_population_split_resume_matches_uninterrupted():
    population = MacroRatePopulation()
    whole = population.simulate(make_request(steps=8))
    first = population.simulate(make_request(steps=3))
    second = population.simulate(
        make_request(steps=5, initial_state=first.final_state)
    )
    torch.testing.assert_close(
        torch.cat((first.activity_hz, second.activity_hz)),
        whole.activity_hz,
    )
    torch.testing.assert_close(
        second.final_state.activity_hz, whole.final_state.activity_hz
    )
    torch.testing.assert_close(
        second.final_state.adaptation, whole.final_state.adaptation
    )
    assert second.final_state.logical_step == whole.final_state.logical_step == 8


def test_macro_rate_population_rejects_changed_topology_on_resume():
    first = MacroRatePopulation().simulate(make_request(steps=2))
    request = make_request(steps=2, initial_state=first.final_state)
    changed = MacroRateRequest(
        input_current_pA=request.input_current_pA,
        weights=request.weights * 2,
        inhibitory=request.inhibitory,
        dt_ms=request.dt_ms,
        parameters=request.parameters,
        initial_state=first.final_state,
    )
    with pytest.raises(ValueError, match="configuration"):
        MacroRatePopulation().simulate(changed)


def test_macro_rate_population_requires_explicit_euler_stable_step_bound():
    request = make_request()
    with pytest.raises(ValueError, match="explicit Euler"):
        MacroRateRequest(
            input_current_pA=request.input_current_pA,
            weights=request.weights,
            inhibitory=request.inhibitory,
            dt_ms=11.0,
            parameters=request.parameters,
        )


def test_macro_rate_population_rejects_negative_weights():
    request = make_request()
    with pytest.raises(ValueError, match="non-negative"):
        MacroRateRequest(
            input_current_pA=request.input_current_pA,
            weights=-request.weights,
            inhibitory=request.inhibitory,
            dt_ms=request.dt_ms,
            parameters=request.parameters,
        )


def test_macro_executor_integrates_with_adaptive_runtime_and_resumes():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(ResolutionTier.MACRO, MacroRateTierExecutor())
    demand = CircuitDemand(
        circuit_id="visual-cortex",
        salience=0.0,
        prediction_error=0.0,
        uncertainty=0.0,
        task_criticality=0.0,
    )
    first = runtime.run(
        [CircuitExecutionRequest(demand, make_request(steps=2))],
        budget=1.0,
    )
    state = first.states["visual-cortex"]
    assert state.tier == ResolutionTier.MACRO
    assert isinstance(state.state, MacroRateState)
    assert state.logical_step == 2

    second = runtime.run(
        [
            CircuitExecutionRequest(
                demand,
                make_request(steps=3),
                initial_state=state,
            )
        ],
        budget=1.0,
    )
    assert second.states["visual-cortex"].logical_step == 5
    assert second.by_circuit["visual-cortex"].logical_step_before == 2


def test_macro_executor_rejects_wrong_tier():
    executor = MacroRateTierExecutor()
    from core.adaptive_multiscale_runtime import TierExecutionContext

    with pytest.raises(ValueError, match="MACRO"):
        executor.execute(
            TierExecutionContext(
                circuit_id="x",
                tier=ResolutionTier.MESO,
                payload=make_request(),
                state=None,
                logical_step=0,
                config_fingerprint=None,
            )
        )


def test_macro_rate_state_rejects_invalid_initial_rate():
    request = make_request()
    invalid = MacroRateState(
        activity_hz=torch.full((2, 3), 100.0),
        adaptation=torch.zeros((2, 3)),
        logical_step=0,
        config_fingerprint="not-used",
    )
    with pytest.raises(ValueError, match="rate range"):
        MacroRateRequest(
            input_current_pA=request.input_current_pA,
            weights=request.weights,
            inhibitory=request.inhibitory,
            dt_ms=request.dt_ms,
            parameters=request.parameters,
            initial_state=invalid,
        )
