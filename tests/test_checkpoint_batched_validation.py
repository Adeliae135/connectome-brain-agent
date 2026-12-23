"""Invalid checkpoints remain invalid with device-side predicate aggregation."""
from dataclasses import replace

import pytest
import torch

from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _prepare


def setup(mode):
    base, drive, rewards, budget = learning_workload(32, 16, torch.device("cpu"))
    cfg, signal = condition(base, rewards, budget, mode)
    call = _prepare(cfg)
    state = call(drive[:8], modulator=None if signal is None else signal[:8]).final_state
    return cfg, call, state, drive[8:9], None if signal is None else signal[8:9]


def bad(tensor, value):
    result = tensor.clone()
    result.reshape(-1)[0] = value
    return result


def check_reject(cfg, call, state, drive, signal, match):
    with pytest.raises(ValueError, match=match):
        state.validate(cfg)
    with pytest.raises(ValueError, match=match):
        call(drive, initial_state=state, modulator=signal)


@pytest.mark.parametrize("field", ["voltage_mV", "adaptation_pA"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_neuron_nonfinite(field, value):
    cfg, call, state, drive, signal = setup("fixed")
    neuron = state.neuron.neuron
    corrupted = replace(state, neuron=replace(state.neuron, neuron=replace(neuron, **{field: bad(getattr(neuron, field), value)})))
    check_reject(cfg, call, corrupted, drive, signal, "finite")


@pytest.mark.parametrize("field", ["excitatory_nS", "inhibitory_nS", "pending_excitatory_nS", "pending_inhibitory_nS"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_circuit_nonfinite_and_negative(field, value):
    cfg, call, state, drive, signal = setup("fixed")
    if field.startswith("pending"):
        corrupted = replace(state, **{field: bad(getattr(state, field), value)})
    else:
        corrupted = replace(state, synapse=replace(state.synapse, **{field: bad(getattr(state.synapse, field), value)}))
    check_reject(cfg, call, corrupted, drive, signal, "finite and non-negative")


@pytest.mark.parametrize("mode", ["pair", "reward", "competitive"])
@pytest.mark.parametrize("field", ["arrival_trace", "post_trace", "weights_nS"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_learning_nonfinite_and_negative(mode, field, value):
    cfg, call, state, drive, signal = setup(mode)
    learning = state.plasticity
    corrupted = replace(state, plasticity=replace(learning, **{field: bad(getattr(learning, field), value)}))
    check_reject(cfg, call, corrupted, drive, signal, "finite and non-negative")


@pytest.mark.parametrize("mode", ["pair", "reward", "competitive"])
def test_bounds_and_inhibitory_checks_remain(mode):
    cfg, call, state, drive, signal = setup(mode)
    learning = state.plasticity
    mask = cfg.connectivity.is_inhibitory
    assert mask.any() and (~mask).any()
    w = learning.weights_nS.clone()
    w[:, mask] += 1.
    check_reject(cfg, call, replace(state, plasticity=replace(learning, weights_nS=w)), drive, signal, "inhibitory")
    w = learning.weights_nS.clone()
    w[:, ~mask] = 1e10
    check_reject(cfg, call, replace(state, plasticity=replace(learning, weights_nS=w)), drive, signal, "bounds")


def test_budget_and_valid_continuation():
    cfg, call, state, drive, signal = setup("competitive")
    learning = state.plasticity
    mask = cfg.connectivity.is_inhibitory
    w = learning.weights_nS.clone()
    # Directly validate the budget predicate with finite values. Bounds checks
    # are covered separately: this test exercises the exact changed predicate.
    learner = cfg.learner()
    w[:, ~mask] = 1e10
    with pytest.raises(ValueError, match="budget"):
        learner._validate_budget(w)
    for value in (float("inf"), float("nan")):
        corrupt = learning.weights_nS.clone()
        corrupt[:, (~mask).nonzero()[0, 0]] = value
        with pytest.raises(ValueError, match="budget"):
            learner._validate_budget(corrupt)
    state.validate(cfg)
    result = call(drive, initial_state=state, modulator=signal)
    assert result.final_state.neuron.logical_step == 9
