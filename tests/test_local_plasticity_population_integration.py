import pytest
import torch

from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.plasticity_engine import LocalPlasticityParameters
from core.sparse_connectivity import SparseConnectivity
from core.three_factor_population_runtime import (
    ThreeFactorPopulationRuntimeState,
    ThreeFactorPopulationSimulationRequest,
    TorchThreeFactorRecurrentPopulationBackend,
)


def graph():
    return SparseConnectivity(
        pre_indices=torch.tensor([0], dtype=torch.int64),
        post_indices=torch.tensor([1], dtype=torch.int64),
        weights_nS=torch.tensor([0.1]),
        is_inhibitory=torch.tensor([False]),
        n_pre=2,
        n_post=2,
    )


def simultaneous_spikes_current(steps=3):
    current = torch.zeros((steps, 1, 2), dtype=torch.float32)
    current[0, 0, :] = 4000.0
    return current


def local_parameters():
    return LocalPlasticityParameters(
        hebbian_learning_rate=0.05,
        hebbian_tau_ms=100.0,
    )


def request(current, *, initial_runtime_state=None, enabled=True):
    return ThreeFactorPopulationSimulationRequest(
        current_pA=current,
        dt_ms=1.0,
        connectivity=graph(),
        reward_modulators=torch.zeros(current.shape[0]),
        initial_runtime_state=initial_runtime_state,
        local_plasticity_parameters=local_parameters() if enabled else None,
    )


def test_local_plasticity_changes_real_recurrent_weights_from_lif_spikes():
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(
        request(simultaneous_spikes_current())
    )

    assert result.spikes[0, 0].all()
    assert result.weights_nS[0, 0, 0] > 0.1
    assert result.delta_weights_nS[0, 0, 0] > 0.0
    assert result.final_local_plasticity_state is not None
    assert result.final_runtime_state.local_plasticity is not None
    assert result.metadata["local_plasticity_enabled"] is True
    assert result.metadata["plasticity"] == "three_factor_stdp+local_hebbian"


def test_local_plasticity_checkpoint_resume_matches_uninterrupted(tmp_path):
    current = simultaneous_spikes_current(steps=4)
    backend = TorchThreeFactorRecurrentPopulationBackend()

    uninterrupted = backend.simulate(request(current))
    first = backend.simulate(request(current[:1]))

    manager = BrainStateManager(tmp_path / "brain")
    manager.save(
        BrainStateSnapshot(
            sections=first.final_runtime_state.to_sections(),
            logical_step=first.final_runtime_state.logical_step,
            model_version="three-factor-recurrent-lif-local-plasticity-v1",
            metadata={"dt_ms": 1.0},
        )
    )
    snapshot = manager.load()
    expected_local_fingerprint = (
        first.final_local_plasticity_state.engine_fingerprint
    )
    restored = ThreeFactorPopulationRuntimeState.from_sections(
        snapshot.sections,
        expected_config_fingerprint=first.final_runtime_state.config_fingerprint,
        expected_plasticity_fingerprint=(
            first.final_plasticity_state.config_fingerprint
        ),
        expected_local_plasticity_fingerprint=expected_local_fingerprint,
        device="cpu",
        dtype=torch.float32,
    )
    resumed = backend.simulate(
        request(current[1:], initial_runtime_state=restored)
    )

    assert torch.equal(
        uninterrupted.spikes,
        torch.cat((first.spikes, resumed.spikes), dim=0),
    )
    assert torch.equal(
        uninterrupted.weights_nS,
        torch.cat((first.weights_nS, resumed.weights_nS), dim=0),
    )
    assert torch.equal(
        uninterrupted.final_local_plasticity_state.hebbian_trace,
        resumed.final_local_plasticity_state.hebbian_trace,
    )
    assert resumed.final_runtime_state.logical_step == current.shape[0]


def test_local_plasticity_state_cannot_resume_with_feature_disabled():
    backend = TorchThreeFactorRecurrentPopulationBackend()
    first = backend.simulate(request(simultaneous_spikes_current(steps=1)))

    with pytest.raises(ValueError, match="configuration does not match"):
        backend.simulate(
            request(
                simultaneous_spikes_current(steps=1),
                initial_runtime_state=first.final_runtime_state,
                enabled=False,
            )
        )


def test_default_runtime_keeps_existing_three_factor_path_unchanged():
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(
        request(simultaneous_spikes_current(), enabled=False)
    )

    assert result.final_local_plasticity_state is None
    assert result.final_runtime_state.local_plasticity is None
    assert result.metadata["local_plasticity_enabled"] is False
    assert result.metadata["plasticity"] == "three_factor_stdp"
    assert "local_plasticity" not in result.final_runtime_state.to_sections()[
        "three_factor_recurrent_population"
    ]
