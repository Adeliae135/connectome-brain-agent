import pytest
import torch

from core.connectome_moe import H01MicroExpert
from core.cortical_local_plasticity import CorticalExpertLocalPlasticity
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters, LocalPlasticityState


def make_expert():
    torch.manual_seed(7)
    mask = torch.ones(4, 4)
    mask[0, 3] = 0
    return H01MicroExpert(4, mask, use_ternary=False)


def make_adapter(expert):
    return CorticalExpertLocalPlasticity(
        expert,
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0, tau_minus_ms=20.0, tau_eligibility_ms=500.0,
            a_plus=0.2, a_minus=0.0, learning_rate=1.0,
            weight_min=0.0, weight_max=2.0,
        ),
        local_parameters=LocalPlasticityParameters(
            hebbian_learning_rate=0.0, hebbian_tau_ms=100.0,
        ),
    )


def test_local_plasticity_changes_real_cortical_synapse_without_backward():
    expert = make_expert()
    adapter = make_adapter(expert)
    state = adapter.initial_state()
    before = expert.w_in.detach().clone()

    pre = torch.tensor([[True, False, False, False]])
    no_post = torch.zeros((1, 4), dtype=torch.bool)
    state = adapter.step(pre, no_post, state, dt_ms=1.0).state

    no_pre = torch.zeros((1, 4), dtype=torch.bool)
    post = torch.tensor([[True, False, False, False]])
    result = adapter.step(no_pre, post, state, dt_ms=1.0, modulator=1.0)

    assert result.updated_synapses > 0
    assert not torch.equal(expert.w_in, before)
    assert expert.w_in.grad is None
    assert not result.delta_weights.requires_grad


def test_local_updates_are_confined_to_anatomical_mask():
    expert = make_expert()
    adapter = make_adapter(expert)
    state = adapter.initial_state()
    before = expert.w_in.detach().clone()

    spikes = torch.ones((1, 4), dtype=torch.bool)
    result = adapter.step(spikes, spikes, state, dt_ms=1.0, modulator=0.0)

    forbidden = expert.h01_mask == 0
    assert torch.equal(expert.w_in[forbidden], before[forbidden])
    assert result.updated_synapses == 0


def test_local_plasticity_state_can_be_checkpointed():
    adapter = make_adapter(make_expert())
    state = adapter.initial_state()
    restored = LocalPlasticityState.from_sections(
        state.to_sections(),
        expected_config_fingerprint=adapter.rule.config_fingerprint,
        expected_engine_fingerprint=adapter.engine.config_fingerprint,
    )
    assert torch.equal(restored.three_factor.weights, state.three_factor.weights)
    assert torch.equal(restored.hebbian_trace, state.hebbian_trace)


def test_adapter_rejects_multiple_streams_and_wrong_shapes():
    adapter = make_adapter(make_expert())
    state = adapter.initial_state()
    with pytest.raises(ValueError, match="shape"):
        adapter.step(
            torch.zeros((2, 4), dtype=torch.bool),
            torch.zeros((2, 4), dtype=torch.bool),
            state, dt_ms=1.0,
        )
    with pytest.raises(TypeError, match="boolean"):
        adapter.step(
            torch.zeros((1, 4)),
            torch.zeros((1, 4), dtype=torch.bool),
            state, dt_ms=1.0,
        )
