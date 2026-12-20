import pytest
import torch

from core.adaptive_multiscale_runtime import (
    AdaptiveMultiScaleRuntime,
    CircuitExecutionRequest,
    CircuitRuntimeState,
    TierExecutionContext,
)
from core.adaptive_resolution import CircuitDemand, ResolutionTier
from core.meso_recurrent_executor import MesoRecurrentLIFTierExecutor
from core.neural_population_runtime import (
    PopulationRuntimeState,
    PopulationSimulationRequest,
)
from core.sparse_connectivity import SparseConnectivity


def make_graph():
    return SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([1, 0], dtype=torch.int64),
        weights_nS=torch.tensor([0.2, 0.2]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )


def make_request(steps=4, state=None, current=None):
    if current is None:
        current = torch.zeros((steps, 1, 2), dtype=torch.float32)
    return PopulationSimulationRequest(
        current_pA=current,
        dt_ms=0.1,
        connectivity=make_graph(),
        initial_runtime_state=state,
    )


def make_demand():
    return CircuitDemand(
        circuit_id="somatosensory-cortex",
        salience=0.5,
        prediction_error=0.4,
        uncertainty=0.3,
        task_criticality=0.8,
        minimum_tier=ResolutionTier.MESO,
        maximum_tier=ResolutionTier.MESO,
    )


def test_meso_executor_runs_existing_recurrent_population():
    executor = MesoRecurrentLIFTierExecutor()
    result = executor.execute(
        TierExecutionContext(
            circuit_id="cortex",
            tier=ResolutionTier.MESO,
            payload=make_request(),
            state=None,
            logical_step=0,
            config_fingerprint=None,
        )
    )
    assert result.logical_step == 4
    assert isinstance(result.state, PopulationRuntimeState)
    assert result.output["spikes"].shape == (4, 1, 2)
    assert result.output["voltage_mV"].shape == (4, 1, 2)
    assert result.config_fingerprint == result.state.config_fingerprint


def test_meso_executor_resumes_without_losing_logical_time():
    executor = MesoRecurrentLIFTierExecutor()
    first = executor.execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO, make_request(steps=3),
            None, 0, None,
        )
    )
    second = executor.execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO, make_request(steps=2),
            first.state, 3, first.config_fingerprint,
        )
    )
    assert second.logical_step == 5
    assert second.state.logical_step == 5
    assert second.config_fingerprint == first.config_fingerprint


def test_meso_executor_rejects_context_state_and_payload_state_conflict():
    first = MesoRecurrentLIFTierExecutor().execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO, make_request(steps=1),
            None, 0, None,
        )
    )
    request = make_request(steps=1, state=first.state)
    with pytest.raises(ValueError, match="either in context or payload"):
        MesoRecurrentLIFTierExecutor().execute(
            TierExecutionContext(
                "cortex", ResolutionTier.MESO, request,
                first.state, 1, first.config_fingerprint,
            )
        )


def test_meso_executor_rejects_wrong_tier_and_payload():
    executor = MesoRecurrentLIFTierExecutor()
    with pytest.raises(ValueError, match="MESO"):
        executor.execute(
            TierExecutionContext(
                "cortex", ResolutionTier.MACRO, make_request(),
                None, 0, None,
            )
        )
    with pytest.raises(TypeError, match="PopulationSimulationRequest"):
        executor.execute(
            TierExecutionContext(
                "cortex", ResolutionTier.MESO, object(),
                None, 0, None,
            )
        )


def test_meso_executor_rejects_nonzero_step_without_state():
    with pytest.raises(ValueError, match="without runtime state"):
        MesoRecurrentLIFTierExecutor().execute(
            TierExecutionContext(
                "cortex", ResolutionTier.MESO, make_request(),
                None, 12, None,
            )
        )


def test_meso_executor_integrates_with_adaptive_runtime_and_resumes():
    runtime = AdaptiveMultiScaleRuntime()
    runtime.register_executor(
        ResolutionTier.MESO, MesoRecurrentLIFTierExecutor()
    )
    first = runtime.run(
        [CircuitExecutionRequest(make_demand(), make_request(steps=2))],
        budget=4.0,
    )
    state = first.states["somatosensory-cortex"]
    assert state.tier == ResolutionTier.MESO
    assert state.logical_step == 2
    assert isinstance(state.state, PopulationRuntimeState)

    second = runtime.run(
        [
            CircuitExecutionRequest(
                make_demand(), make_request(steps=3), initial_state=state
            )
        ],
        budget=4.0,
    )
    assert second.states["somatosensory-cortex"].logical_step == 5
    assert second.by_circuit["somatosensory-cortex"].logical_step_before == 2


def test_meso_runtime_resume_matches_uninterrupted_simulation():
    currents = torch.tensor(
        [
            [[4000.0, 0.0]],
            [[0.0, 0.0]],
            [[0.0, 4000.0]],
            [[0.0, 0.0]],
            [[0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    executor = MesoRecurrentLIFTierExecutor()
    whole = executor.execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO,
            make_request(steps=5, current=currents),
            None, 0, None,
        )
    )
    first = executor.execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO,
            make_request(steps=2, current=currents[:2]),
            None, 0, None,
        )
    )
    resumed = executor.execute(
        TierExecutionContext(
            "cortex", ResolutionTier.MESO,
            make_request(steps=3, current=currents[2:]),
            first.state, 2, first.config_fingerprint,
        )
    )
    torch.testing.assert_close(
        torch.cat((first.output["voltage_mV"], resumed.output["voltage_mV"])),
        whole.output["voltage_mV"],
    )
    torch.testing.assert_close(
        torch.cat((first.output["spikes"], resumed.output["spikes"])),
        whole.output["spikes"],
    )
    torch.testing.assert_close(
        resumed.state.plasticity.weights,
        whole.state.plasticity.weights,
    )
    assert resumed.logical_step == whole.logical_step == 5
