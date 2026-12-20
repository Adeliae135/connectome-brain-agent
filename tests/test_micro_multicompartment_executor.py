import pytest
import torch

from core.adaptive_multiscale_runtime import (
    AdaptiveMultiScaleRuntime,
    CircuitExecutionRequest,
    TierExecutionContext,
)
from core.adaptive_resolution import CircuitDemand, ResolutionTier
from core.micro_multicompartment_executor import (
    MicroMultiCompartmentTierExecutor,
    MicroRuntimeState,
    MicroSimulationOutput,
    MicroSimulationRequest,
)
from core.multicompartment import (
    MorphologyCompartment,
    MorphologyConnection,
    NeuronMorphology,
)


def make_morphology():
    return NeuronMorphology(
        "synthetic-micro-cell-v1",
        (
            MorphologyCompartment("soma", 200.0, 10.0, -65.0, True),
            MorphologyCompartment("basal", 100.0, 2.0, -65.0),
            MorphologyCompartment("distal", 80.0, 1.5, -65.0),
        ),
        (
            MorphologyConnection("soma", "basal", 5.0),
            MorphologyConnection("basal", "distal", 2.0),
        ),
    )


def make_request(current=None):
    if current is None:
        current = torch.zeros((4, 1, 3), dtype=torch.float32)
        current[:, :, 2] = 30.0
    return MicroSimulationRequest(
        injected_current_pA=current,
        morphology=make_morphology(),
        dt_ms=0.1,
        soma_substeps=4,
    )


def execute(request, state=None, logical_step=0, fingerprint=None):
    return MicroMultiCompartmentTierExecutor().execute(
        TierExecutionContext(
            "micro-cell",
            ResolutionTier.MICRO,
            request,
            state,
            logical_step,
            fingerprint,
        )
    )


def test_micro_executor_runs_existing_multicompartment_model():
    result = execute(make_request())
    assert isinstance(result.output, MicroSimulationOutput)
    assert isinstance(result.state, MicroRuntimeState)
    assert result.output.voltage_mV.shape == (4, 1, 3)
    assert result.output.spikes.shape == (4, 1)
    assert result.output.adaptation_pA.shape == (4, 1)
    assert result.logical_step == 4
    assert result.config_fingerprint == result.state.config_fingerprint


def test_micro_executor_resumes_with_continuous_logical_time():
    request = make_request()
    first = execute(request)
    second = execute(
        make_request(torch.zeros((2, 1, 3))),
        first.state,
        first.logical_step,
        first.config_fingerprint,
    )
    assert second.logical_step == 6
    assert second.state.logical_step == 6
    assert second.config_fingerprint == first.config_fingerprint


def test_micro_split_run_matches_uninterrupted_run():
    current = torch.zeros((6, 1, 3), dtype=torch.float32)
    current[:, :, 2] = 35.0
    whole = execute(make_request(current))
    first = execute(make_request(current[:2]))
    resumed = execute(
        make_request(current[2:]),
        first.state,
        first.logical_step,
        first.config_fingerprint,
    )
    torch.testing.assert_close(
        torch.cat((first.output.voltage_mV, resumed.output.voltage_mV)),
        whole.output.voltage_mV,
    )
    torch.testing.assert_close(
        torch.cat((first.output.spikes, resumed.output.spikes)),
        whole.output.spikes,
    )
    torch.testing.assert_close(
        resumed.state.neuron_state.adaptation_pA,
        whole.state.neuron_state.adaptation_pA,
    )


def test_micro_executor_rejects_wrong_tier_and_payload():
    executor = MicroMultiCompartmentTierExecutor()
    with pytest.raises(ValueError, match="MICRO"):
        executor.execute(
            TierExecutionContext("x", ResolutionTier.MESO, make_request(), None, 0, None)
        )
    with pytest.raises(TypeError, match="MicroSimulationRequest"):
        executor.execute(
            TierExecutionContext("x", ResolutionTier.MICRO, object(), None, 0, None)
        )


def test_micro_executor_rejects_missing_state_for_nonzero_step():
    with pytest.raises(ValueError, match="without runtime state"):
        execute(make_request(), logical_step=10)


def test_micro_executor_rejects_state_fingerprint_and_step_mismatch():
    first = execute(make_request())
    with pytest.raises(ValueError, match="logical_step"):
        execute(make_request(), first.state, 99, first.config_fingerprint)
    with pytest.raises(ValueError, match="fingerprint"):
        execute(make_request(), first.state, first.logical_step, "wrong")


def test_micro_executor_integrates_with_adaptive_runtime():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(
        ResolutionTier.MICRO, MicroMultiCompartmentTierExecutor()
    )
    demand = CircuitDemand(
        circuit_id="micro-cell",
        salience=1.0,
        prediction_error=1.0,
        uncertainty=1.0,
        task_criticality=1.0,
        minimum_tier=ResolutionTier.MICRO,
        maximum_tier=ResolutionTier.MICRO,
    )
    first = runtime.run(
        [CircuitExecutionRequest(demand, make_request())],
        budget=16.0,
    )
    state = first.states["micro-cell"]
    assert state.tier == ResolutionTier.MICRO
    assert state.logical_step == 4
    second = runtime.run(
        [CircuitExecutionRequest(demand, make_request(torch.zeros((2, 1, 3))), state)],
        budget=16.0,
    )
    assert second.states["micro-cell"].logical_step == 6


def test_micro_request_rejects_compartment_dimension_mismatch():
    with pytest.raises(ValueError, match="dimension"):
        make_request(torch.zeros((2, 1, 2)))
