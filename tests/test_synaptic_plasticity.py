import pytest
import torch
from core.synaptic_plasticity import PairSTDP, PairSTDPParameters


def make_rule(**overrides):
    params = dict(tau_plus_ms=20.0, tau_minus_ms=20.0, a_plus=0.1,
                  a_minus=0.12, weight_min=0.0, weight_max=1.0)
    params.update(overrides)
    return PairSTDP(torch.tensor([0]), torch.tensor([0]), PairSTDPParameters(**params))


def make_state(rule, batch=1, weights=None):
    return rule.initial_state(batch, 1, 1, device="cpu",
                              initial_weights=weights if weights is not None else torch.full((batch, 1), 0.5))


def test_pre_before_post_potentiates():
    rule, state = make_rule(), None
    state = make_state(rule)
    trace = rule.simulate(torch.tensor([[[True]], [[False]]]),
                          torch.tensor([[[False]], [[True]]]), state, dt_ms=1.0)
    assert trace.final_state.weights.item() > 0.5
    assert trace.delta_weights[1, 0, 0] > 0


def test_post_before_pre_depresses():
    rule = make_rule()
    trace = rule.simulate(torch.tensor([[[False]], [[True]]]),
                          torch.tensor([[[True]], [[False]]]), make_state(rule), dt_ms=1.0)
    assert trace.final_state.weights.item() < 0.5
    assert trace.delta_weights[1, 0, 0] < 0


def test_simultaneous_events_have_no_pair_update():
    rule = make_rule()
    state, delta = rule.step(torch.tensor([[True]]), torch.tensor([[True]]),
                             make_state(rule), dt_ms=1.0)
    assert delta.item() == 0.0
    assert state.weights.item() == 0.5


def test_weight_clipping():
    rule = make_rule(a_plus=2.0, a_minus=0.0)
    state = make_state(rule, weights=torch.tensor([[0.99]]))
    state, _ = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), state, dt_ms=1.0)
    state, _ = rule.step(torch.tensor([[False]]), torch.tensor([[True]]), state, dt_ms=1.0)
    assert state.weights.item() == 1.0


def test_no_spikes_preserve_weights_and_decay_traces():
    rule = make_rule()
    state, _ = rule.step(torch.tensor([[True]]), torch.tensor([[False]]), make_state(rule), dt_ms=1.0)
    previous = state.pre_trace.clone()
    state, delta = rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state, dt_ms=1.0)
    assert torch.equal(state.weights, torch.tensor([[0.5]]))
    assert delta.item() == 0.0
    assert torch.all(state.pre_trace < previous)


def test_batch_lanes_are_isolated():
    rule = make_rule()
    state = make_state(rule, batch=2)
    state, _ = rule.step(torch.tensor([[True], [False]]), torch.tensor([[False], [True]]), state, dt_ms=1.0)
    state, delta = rule.step(torch.tensor([[False], [False]]), torch.tensor([[True], [False]]), state, dt_ms=1.0)
    assert delta[0, 0] > 0
    assert delta[1, 0] == 0


def test_reproducible_simulation():
    rule = make_rule()
    pre = torch.tensor([[[True]], [[False]], [[False]]])
    post = torch.tensor([[[False]], [[True]], [[False]]])
    a = rule.simulate(pre, post, make_state(rule), dt_ms=1.0)
    b = rule.simulate(pre, post, make_state(rule), dt_ms=1.0)
    assert torch.equal(a.weights, b.weights)
    assert torch.equal(a.delta_weights, b.delta_weights)


def test_invalid_timestep_and_shape():
    rule, state = make_rule(), None
    state = make_state(rule)
    with pytest.raises(ValueError, match="finite and positive"):
        rule.step(torch.tensor([[False]]), torch.tensor([[False]]), state, dt_ms=0.0)
    with pytest.raises(ValueError, match="shape"):
        rule.step(torch.tensor([False]), torch.tensor([False]), state, dt_ms=1.0)


def test_initial_weights_clamped():
    rule = make_rule()
    state = make_state(rule, weights=torch.tensor([[2.0]]))
    assert state.weights.item() == 1.0
