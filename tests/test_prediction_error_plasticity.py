import pytest
import torch

from core.eligibility_traces import ThreeFactorSTDP
from core.prediction_error_plasticity import PredictionErrorPlasticityBridge


def make_rule():
    return ThreeFactorSTDP(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
    )


def test_zero_prediction_error_preserves_base_modulator():
    rule = make_rule()
    state = rule.initial_state(1, 1, 1)
    bridge = PredictionErrorPlasticityBridge(rule, error_gain=2.0)
    modulation = bridge.effective_modulator(
        prediction_error=0.0, precision=1.0, task_modulator=-0.5
    )
    assert modulation.gain == pytest.approx(1.0)
    assert modulation.effective_modulator == pytest.approx(-0.5)


def test_prediction_error_scales_magnitude_without_changing_direction():
    rule = make_rule()
    bridge = PredictionErrorPlasticityBridge(rule, error_gain=3.0)
    positive = bridge.effective_modulator(
        prediction_error=0.8, precision=0.5, task_modulator=0.25
    )
    negative = bridge.effective_modulator(
        prediction_error=0.8, precision=0.5, task_modulator=-0.25
    )
    assert positive.gain == pytest.approx(2.2)
    assert positive.effective_modulator == pytest.approx(0.55)
    assert negative.effective_modulator == pytest.approx(-0.55)


def test_precision_zero_disables_error_dependent_gain():
    bridge = PredictionErrorPlasticityBridge(make_rule(), error_gain=4.0)
    modulation = bridge.effective_modulator(
        prediction_error=1.0, precision=0.0, task_modulator=0.3
    )
    assert modulation.gain == pytest.approx(1.0)


def test_step_passes_effective_modulator_into_three_factor_rule():
    rule = make_rule()
    state = rule.initial_state(1, 1, 1)
    bridge = PredictionErrorPlasticityBridge(rule, error_gain=1.0)
    pre = torch.tensor([[True]], dtype=torch.bool)
    post = torch.tensor([[False]], dtype=torch.bool)
    result, modulation = bridge.step(
        pre, post, state, dt_ms=1.0, prediction_error=0.5,
        precision=0.8, task_modulator=-0.2,
    )
    assert modulation.effective_modulator == pytest.approx(-0.28)
    assert result.state.logical_step == 1


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_prediction_error_and_precision_are_bounded(value):
    bridge = PredictionErrorPlasticityBridge(make_rule())
    with pytest.raises(ValueError):
        bridge.effective_modulator(
            prediction_error=value, precision=1.0, task_modulator=0.1
        )
    with pytest.raises(ValueError):
        bridge.effective_modulator(
            prediction_error=0.5, precision=value, task_modulator=0.1
        )


def test_error_gain_must_be_nonnegative():
    with pytest.raises(ValueError):
        PredictionErrorPlasticityBridge(make_rule(), error_gain=-1.0)
