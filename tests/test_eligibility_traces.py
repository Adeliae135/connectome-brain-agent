import pytest
import torch

from core.synaptic_plasticity import PairSTDP
from core.eligibility_traces import (
    ThreeFactorSTDP,
    ThreeFactorSTDPParameters,
    ThreeFactorSTDPState,
)


def make_rule(**overrides):
    values = dict(
        tau_plus_ms=20.0,
        tau_minus_ms=20.0,
        tau_eligibility_ms=100.0,
        a_plus=0.1,
        a_minus=0.12,
        learning_rate=0.5,
        weight_min=0.0,
        weight_max=1.0,
    )
    values.update(overrides)
    return ThreeFactorSTDP(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        ThreeFactorSTDPParameters(**values),
    )


def make_state(rule, batch=1):
    return rule.initial_state(batch, 1, 1, device="cpu")


def test_local_pre_before_post_creates_positive_eligibility_without_reward():
    rule = make_rule()
    state = make_state(rule)
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    result = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state,
                       dt_ms=1.0, modulator=0.0)
    assert result.state.eligibility.item() > 0
    assert result.state.weights.item() == pytest.approx(0.5)
    assert result.delta_weights.item() == 0.0


def test_positive_modulator_reinforces_eligible_synapse():
    rule = make_rule()
    state = make_state(rule)
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    state = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state,
                      dt_ms=1.0).state
    result = rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                       dt_ms=1.0, modulator=1.0)
    assert result.state.weights.item() > state.weights.item()


def test_negative_modulator_depresses_eligible_synapse():
    rule = make_rule()
    state = make_state(rule)
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    state = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state,
                      dt_ms=1.0).state
    result = rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                       dt_ms=1.0, modulator=-1.0)
    assert result.state.weights.item() < state.weights.item()


def test_eligibility_decays_when_no_new_spikes():
    rule = make_rule()
    state = make_state(rule)
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    state = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state,
                      dt_ms=1.0).state
    before = state.eligibility.clone()
    after = rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    assert torch.all(after.eligibility.abs() < before.abs())


def test_batch_modulators_are_isolated():
    rule = make_rule()
    state = make_state(rule, batch=2)
    state = rule.step(torch.tensor([[True], [True]]), torch.tensor([[False], [False]]),
                      state, dt_ms=1.0).state
    state = rule.step(torch.tensor([[False], [False]]), torch.tensor([[True], [True]]),
                      state, dt_ms=1.0).state
    result = rule.step(torch.tensor([[False], [False]]), torch.tensor([[False], [False]]),
                       state, dt_ms=1.0, modulator=torch.tensor([1.0, -1.0]))
    assert result.delta_weights[0, 0] > 0
    assert result.delta_weights[1, 0] < 0


def test_simultaneous_spikes_do_not_create_pair_eligibility():
    rule = make_rule()
    result = rule.step(torch.tensor([[True]]), torch.tensor([[True]]),
                       make_state(rule), dt_ms=1.0, modulator=1.0)
    assert result.local_eligibility_delta.item() == 0.0
    assert result.state.eligibility.item() == 0.0
    assert result.delta_weights.item() == 0.0


def test_weight_bounds_are_enforced():
    rule = make_rule(learning_rate=10.0)
    state = rule.initial_state(1, 1, 1, initial_weights=torch.tensor([0.99]))
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    state = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state,
                      dt_ms=1.0).state
    result = rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                       dt_ms=1.0, modulator=100.0)
    assert result.state.weights.item() == 1.0


def test_state_sections_round_trip_and_reject_incompatible_config():
    rule = make_rule()
    state = make_state(rule)
    state = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state,
                      dt_ms=1.0).state
    restored = ThreeFactorSTDPState.from_sections(
        state.to_sections(), expected_config_fingerprint=rule.config_fingerprint
    )
    assert restored.logical_step == state.logical_step
    assert torch.equal(restored.pre_trace, state.pre_trace)
    assert torch.equal(restored.eligibility, state.eligibility)
    assert torch.equal(restored.weights, state.weights)
    other = make_rule(tau_eligibility_ms=200.0)
    with pytest.raises(ValueError, match="configuration"):
        ThreeFactorSTDPState.from_sections(
            state.to_sections(), expected_config_fingerprint=other.config_fingerprint
        )


def test_continuous_and_interrupted_learning_match():
    rule = make_rule()
    initial = make_state(rule)
    events = [
        (True, False, 0.0),
        (False, True, 0.0),
        (False, False, 1.0),
        (False, False, 0.0),
        (True, False, 0.0),
        (False, True, -0.5),
    ]

    def run(state, segment):
        for pre, post, modulator in segment:
            state = rule.step(torch.tensor([[pre]]), torch.tensor([[post]]), state,
                              dt_ms=1.0, modulator=modulator).state
        return state

    continuous = run(initial, events)
    first = run(initial, events[:3])
    restored = ThreeFactorSTDPState.from_sections(
        first.to_sections(), expected_config_fingerprint=rule.config_fingerprint
    )
    resumed = run(restored, events[3:])
    assert torch.equal(continuous.pre_trace, resumed.pre_trace)
    assert torch.equal(continuous.post_trace, resumed.post_trace)
    assert torch.equal(continuous.eligibility, resumed.eligibility)
    assert torch.equal(continuous.weights, resumed.weights)
    assert continuous.logical_step == resumed.logical_step


def test_rejects_nonfinite_modulator_and_bad_timestep():
    rule = make_rule()
    state = make_state(rule)
    with pytest.raises(ValueError, match="modulator"):
        rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                  dt_ms=1.0, modulator=float("nan"))
    with pytest.raises(ValueError, match="dt_ms"):
        rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state,
                  dt_ms=0.0)


def test_pair_stdp_reference_remains_available():
    rule = PairSTDP(torch.tensor([0]), torch.tensor([0]))
    assert rule.initial_state(1, 1, 1).weights.shape == (1, 1)
