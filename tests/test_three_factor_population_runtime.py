import pytest
import torch

from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.neural_population_runtime import (
    TorchRecurrentPopulationBackend,
)
from core.sparse_connectivity import SparseConnectivity
from core.three_factor_population_runtime import (
    ThreeFactorPopulationRuntimeState,
    ThreeFactorPopulationSimulationRequest,
    TorchThreeFactorRecurrentPopulationBackend,
)


def one_edge_graph():
    return SparseConnectivity(
        pre_indices=torch.tensor([0], dtype=torch.int64),
        post_indices=torch.tensor([1], dtype=torch.int64),
        weights_nS=torch.tensor([0.1]),
        is_inhibitory=torch.tensor([False]),
        n_pre=2,
        n_post=2,
    )


def causal_spike_currents(batch_size=1):
    current = torch.zeros((4, batch_size, 2))
    current[0, :, 0] = 4000.0
    current[1, :, 1] = 4000.0
    return current


def params():
    return ThreeFactorSTDPParameters(
        tau_plus_ms=20.0,
        tau_minus_ms=20.0,
        tau_eligibility_ms=500.0,
        a_plus=0.2,
        a_minus=0.0,
        learning_rate=1.0,
        weight_min=0.0,
        weight_max=1.0,
    )


def test_three_factor_population_integrates_recurrent_spikes_and_rewards():
    rewards = torch.tensor([0.0, 0.0, 0.0, 1.0])
    request = ThreeFactorPopulationSimulationRequest(
        current_pA=causal_spike_currents(),
        dt_ms=1.0,
        connectivity=one_edge_graph(),
        reward_modulators=rewards,
        plasticity_parameters=params(),
    )
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(request)

    assert result.spikes[0, 0, 0]
    assert result.spikes[1, 0, 1]
    assert result.synaptic_current_pA[0, 0, 1] == 0
    assert result.synaptic_current_pA[1, 0, 1] > 0
    assert result.weights_nS[-1, 0, 0] > 0.1
    assert result.delta_weights_nS[:3].count_nonzero() == 0
    assert result.delta_weights_nS[3, 0, 0] > 0
    assert result.metadata["plasticity"] == "three_factor_stdp"
    assert result.final_runtime_state.logical_step == 4


def test_eligibility_accumulates_without_reward_but_weights_do_not_change():
    request = ThreeFactorPopulationSimulationRequest(
        current_pA=causal_spike_currents(),
        dt_ms=1.0,
        connectivity=one_edge_graph(),
        reward_modulators=torch.zeros(4),
        plasticity_parameters=params(),
    )
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(request)

    assert result.eligibility[1, 0, 0] > 0
    assert torch.equal(result.weights_nS[-1], torch.tensor([[0.1]]))
    assert torch.count_nonzero(result.delta_weights_nS) == 0


def test_reward_updates_only_eligible_edges():
    graph = SparseConnectivity(
        pre_indices=torch.tensor([0, 1], dtype=torch.int64),
        post_indices=torch.tensor([1, 0], dtype=torch.int64),
        weights_nS=torch.tensor([0.1, 0.1]),
        is_inhibitory=torch.tensor([False, True]),
        n_pre=2,
        n_post=2,
    )
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(
        ThreeFactorPopulationSimulationRequest(
            current_pA=causal_spike_currents(),
            dt_ms=1.0,
            connectivity=graph,
            reward_modulators=torch.tensor([0.0, 0.0, 0.0, 1.0]),
            plasticity_parameters=params(),
        )
    )
    assert result.weights_nS[-1, 0, 0] > 0.1
    assert result.weights_nS[-1, 0, 1] == pytest.approx(0.1)


def test_batch_reward_modulators_keep_plasticity_lanes_independent():
    current = causal_spike_currents(batch_size=2)
    current[:, 1] = 0.0
    rewards = torch.zeros((4, 2))
    rewards[3, :] = 1.0
    result = TorchThreeFactorRecurrentPopulationBackend().simulate(
        ThreeFactorPopulationSimulationRequest(
            current_pA=current,
            dt_ms=1.0,
            connectivity=one_edge_graph(),
            reward_modulators=rewards,
            plasticity_parameters=params(),
        )
    )
    assert result.weights_nS[-1, 0, 0] > 0.1
    assert result.weights_nS[-1, 1, 0] == pytest.approx(0.1)


def test_three_factor_population_checkpoint_resume_matches_uninterrupted(tmp_path):
    current = causal_spike_currents()
    rewards = torch.tensor([0.0, 0.0, 0.0, 1.0])
    graph = one_edge_graph()
    backend = TorchThreeFactorRecurrentPopulationBackend()

    uninterrupted = backend.simulate(
        ThreeFactorPopulationSimulationRequest(
            current, 1.0, graph, rewards, plasticity_parameters=params()
        )
    )
    first = backend.simulate(
        ThreeFactorPopulationSimulationRequest(
            current[:2], 1.0, graph, rewards[:2], plasticity_parameters=params()
        )
    )
    manager = BrainStateManager(tmp_path / "brain")
    manager.save(
        BrainStateSnapshot(
            sections=first.final_runtime_state.to_sections(),
            logical_step=first.final_runtime_state.logical_step,
            model_version="three-factor-recurrent-lif-v1",
            metadata={"dt_ms": 1.0},
        )
    )
    snapshot = manager.load()
    restored = ThreeFactorPopulationRuntimeState.from_sections(
        snapshot.sections,
        expected_config_fingerprint=first.final_runtime_state.config_fingerprint,
        expected_plasticity_fingerprint=first.final_plasticity_state.config_fingerprint,
        device="cpu",
        dtype=torch.float32,
    )
    resumed = backend.simulate(
        ThreeFactorPopulationSimulationRequest(
            current[2:],
            1.0,
            graph,
            rewards[2:],
            plasticity_parameters=params(),
            initial_runtime_state=restored,
        )
    )

    assert torch.equal(
        uninterrupted.spikes,
        torch.cat((first.spikes, resumed.spikes), dim=0),
    )
    assert torch.equal(
        uninterrupted.voltage_mV,
        torch.cat((first.voltage_mV, resumed.voltage_mV), dim=0),
    )
    assert torch.equal(
        uninterrupted.weights_nS,
        torch.cat((first.weights_nS, resumed.weights_nS), dim=0),
    )
    assert torch.equal(
        uninterrupted.final_plasticity_state.eligibility,
        resumed.final_plasticity_state.eligibility,
    )
    assert torch.equal(
        uninterrupted.final_plasticity_state.weights,
        resumed.final_plasticity_state.weights,
    )
    assert resumed.final_runtime_state.logical_step == 4


def test_resume_rejects_changed_learning_configuration():
    backend = TorchThreeFactorRecurrentPopulationBackend()
    graph = one_edge_graph()
    first = backend.simulate(
        ThreeFactorPopulationSimulationRequest(
            causal_spike_currents(),
            1.0,
            graph,
            plasticity_parameters=params(),
        )
    )
    with pytest.raises(ValueError, match="configuration does not match"):
        backend.simulate(
            ThreeFactorPopulationSimulationRequest(
                torch.zeros((1, 1, 2)),
                1.0,
                graph,
                plasticity_parameters=ThreeFactorSTDPParameters(a_plus=0.3),
                initial_runtime_state=first.final_runtime_state,
            )
        )


def test_reward_schedule_validation_and_pair_stdp_reference_remains_unchanged():
    with pytest.raises(ValueError, match="reward_modulators"):
        ThreeFactorPopulationSimulationRequest(
            torch.zeros((4, 1, 2)),
            1.0,
            one_edge_graph(),
            reward_modulators=torch.zeros((3,)),
        )
    baseline = TorchRecurrentPopulationBackend().simulate(
        __import__("core.neural_population_runtime", fromlist=["PopulationSimulationRequest"])
        .PopulationSimulationRequest(
            torch.zeros((2, 1, 2)), 0.1, one_edge_graph()
        )
    )
    assert baseline.metadata["plasticity"] == "pair_stdp"
