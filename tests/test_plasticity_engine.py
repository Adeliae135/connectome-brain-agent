import pytest
import torch

from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters
from core.plasticity_engine import (
    LocalPlasticityEngine,
    LocalPlasticityParameters,
    LocalPlasticityState,
)


def make_engine(*, hebbian_learning_rate=0.0):
    pre = torch.tensor([0, 1], dtype=torch.int64)
    post = torch.tensor([0, 1], dtype=torch.int64)
    rule = ThreeFactorSTDP(
        pre,
        post,
        ThreeFactorSTDPParameters(
            a_plus=0.2,
            a_minus=0.2,
            learning_rate=1.0,
            weight_min=0.0,
            weight_max=2.0,
        ),
    )
    return LocalPlasticityEngine(
        rule,
        LocalPlasticityParameters(
            hebbian_learning_rate=hebbian_learning_rate,
            hebbian_tau_ms=100.0,
        ),
    )


def test_engine_updates_weights_from_local_three_factor_trace():
    engine = make_engine()
    state = engine.initial_state(1, 2, 2)
    pre = torch.tensor([[True, False]])
    post = torch.tensor([[False, False]])
    state = engine.step(pre, post, state, dt_ms=1.0).state

    pre_off = torch.zeros((1, 2), dtype=torch.bool)
    post_on = torch.tensor([[True, False]])
    result = engine.step(
        pre_off, post_on, state, dt_ms=1.0, modulator=1.0
    )

    assert result.state.three_factor.weights[0, 0] > state.three_factor.weights[0, 0]
    assert result.state.three_factor.logical_step == 2
    assert not result.delta_weights.requires_grad


def test_hebbian_trace_changes_weights_without_global_modulator():
    engine = make_engine(hebbian_learning_rate=0.1)
    state = engine.initial_state(1, 2, 2)
    spikes = torch.tensor([[True, False]])
    result = engine.step(spikes, spikes, state, dt_ms=1.0, modulator=0.0)

    assert result.hebbian_delta[0, 0] == pytest.approx(0.1)
    assert result.state.three_factor.weights[0, 0] > state.three_factor.weights[0, 0]
    assert result.state.hebbian_trace[0, 0] == pytest.approx(1.0)


def test_hebbian_trace_decays_and_checkpoint_round_trips():
    engine = make_engine(hebbian_learning_rate=0.0)
    state = engine.initial_state(1, 2, 2)
    spikes = torch.tensor([[True, False]])
    state = engine.step(spikes, spikes, state, dt_ms=1.0).state
    sections = state.to_sections()

    restored = LocalPlasticityState.from_sections(
        sections,
        expected_config_fingerprint=engine.rule.config_fingerprint,
        expected_engine_fingerprint=engine.config_fingerprint,
    )
    assert torch.equal(restored.hebbian_trace, state.hebbian_trace)
    assert restored.three_factor.logical_step == state.three_factor.logical_step

    silent = torch.zeros((1, 2), dtype=torch.bool)
    decayed = engine.step(silent, silent, restored, dt_ms=10.0)
    assert decayed.state.hebbian_trace[0, 0] < restored.hebbian_trace[0, 0]


def test_engine_clamps_combined_updates_to_configured_weight_bounds():
    engine = make_engine(hebbian_learning_rate=10.0)
    state = engine.initial_state(
        1,
        2,
        2,
        initial_weights=torch.tensor([1.9, 1.9]),
    )
    spikes = torch.tensor([[True, True]])
    result = engine.step(spikes, spikes, state, dt_ms=1.0)
    assert torch.all(result.state.three_factor.weights <= 2.0)


def test_engine_rejects_autograd_managed_state():
    engine = make_engine()
    state = engine.initial_state(1, 2, 2)
    state.three_factor.weights.requires_grad_(True)
    spikes = torch.zeros((1, 2), dtype=torch.bool)

    with pytest.raises(ValueError, match="must not require gradients"):
        engine.step(spikes, spikes, state, dt_ms=1.0)


def test_engine_rejects_invalid_hebbian_configuration():
    with pytest.raises(ValueError):
        LocalPlasticityParameters(hebbian_learning_rate=-0.1)
    with pytest.raises(ValueError):
        LocalPlasticityParameters(hebbian_tau_ms=0.0)


def test_engine_rejects_autograd_managed_modulator():
    engine = make_engine()
    state = engine.initial_state(1, 2, 2)
    spikes = torch.zeros((1, 2), dtype=torch.bool)
    modulator = torch.tensor(1.0, requires_grad=True)

    with pytest.raises(ValueError, match="modulator must not require gradients"):
        engine.step(spikes, spikes, state, dt_ms=1.0, modulator=modulator)


def test_checkpoint_rejects_different_engine_configuration():
    source = make_engine(hebbian_learning_rate=0.1)
    state = source.initial_state(1, 2, 2)
    sections = state.to_sections()
    different = make_engine(hebbian_learning_rate=0.2)

    with pytest.raises(ValueError, match="configuration does not match"):
        LocalPlasticityState.from_sections(
            sections,
            expected_config_fingerprint=different.rule.config_fingerprint,
            expected_engine_fingerprint=different.config_fingerprint,
        )
