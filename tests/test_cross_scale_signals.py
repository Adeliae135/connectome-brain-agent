import pytest
import torch

from core.adaptive_resolution import ResolutionTier
from core.cross_scale_signals import (
    CrossScaleProjection,
    CrossScaleSignal,
    CrossScaleSignalError,
    spikes_to_rate,
)


def test_spikes_to_rate_uses_fixed_bin_duration_and_preserves_alignment():
    spikes = torch.tensor(
        [[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]], [[0.0, 0.0]]]
    )
    signal = spikes_to_rate(
        spikes,
        tier=ResolutionTier.MESO,
        dt_ms=1.0,
        bin_steps=2,
        logical_start_step=12,
    )
    assert signal.values.shape == (2, 1, 2)
    torch.testing.assert_close(
        signal.values, torch.tensor([[[500.0, 500.0]], [[500.0, 500.0]]]),
        rtol=1e-6, atol=1e-5,
    )
    assert signal.dt_ms == 2.0
    assert signal.logical_start_step == 12
    assert signal.semantics == "population_firing_rate"
    assert signal.units == "Hz"


def test_spikes_to_rate_accepts_boolean_spikes():
    spikes = torch.tensor([[[True, False]], [[False, True]]])
    result = spikes_to_rate(
        spikes, tier=ResolutionTier.MICRO, dt_ms=0.5, bin_steps=2
    )
    torch.testing.assert_close(
        result.values, torch.tensor([[[1000.0, 1000.0]]]),
        rtol=1e-6, atol=1e-4,
    )


def test_spikes_to_rate_rejects_partial_bin():
    with pytest.raises(CrossScaleSignalError, match="divisible"):
        spikes_to_rate(
            torch.zeros((3, 1, 2)),
            tier=ResolutionTier.MESO,
            dt_ms=1.0,
            bin_steps=2,
        )


def test_spikes_to_rate_rejects_non_binary_float_values():
    with pytest.raises(CrossScaleSignalError, match="only 0 or 1"):
        spikes_to_rate(
            torch.tensor([[[0.5]]]),
            tier=ResolutionTier.MESO,
            dt_ms=1.0,
            bin_steps=1,
        )


def test_projection_maps_features_without_changing_time_alignment():
    signal = CrossScaleSignal(
        values=torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]),
        tier=ResolutionTier.MACRO,
        semantics="population_activity",
        units="Hz",
        dt_ms=5.0,
        logical_start_step=20,
    )
    projection = CrossScaleProjection(
        source_tier=ResolutionTier.MACRO,
        target_tier=ResolutionTier.MESO,
        weights=torch.tensor([[2.0, 0.0], [0.0, 3.0]]),
        source_semantics="population_activity",
        source_units="Hz",
        target_semantics="external_drive",
        target_units="pA",
    )
    output = projection.apply(signal)
    assert torch.equal(output.values, torch.tensor([[[2.0, 6.0]], [[6.0, 12.0]]]))
    assert output.tier == ResolutionTier.MESO
    assert output.dt_ms == signal.dt_ms
    assert output.logical_start_step == signal.logical_start_step
    assert output.units == "pA"


def test_projection_rejects_semantic_or_unit_mismatch():
    signal = CrossScaleSignal(
        values=torch.ones((1, 1, 2)),
        tier=ResolutionTier.MACRO,
        semantics="other",
        units="Hz",
        dt_ms=1.0,
    )
    projection = CrossScaleProjection(
        source_tier=ResolutionTier.MACRO,
        target_tier=ResolutionTier.MICRO,
        weights=torch.ones((1, 2)),
        source_semantics="population_activity",
        source_units="Hz",
        target_semantics="current",
        target_units="pA",
    )
    with pytest.raises(CrossScaleSignalError, match="semantics/units"):
        projection.apply(signal)


def test_projection_rejects_time_or_feature_contract_violations():
    projection = CrossScaleProjection(
        source_tier=ResolutionTier.MESO,
        target_tier=ResolutionTier.MICRO,
        weights=torch.ones((2, 3)),
        source_semantics="population_firing_rate",
        source_units="Hz",
        target_semantics="compartment_current",
        target_units="pA",
    )
    wrong_features = CrossScaleSignal(
        values=torch.ones((2, 1, 4)),
        tier=ResolutionTier.MESO,
        semantics="population_firing_rate",
        units="Hz",
        dt_ms=1.0,
    )
    with pytest.raises(CrossScaleSignalError, match="feature count"):
        projection.apply(wrong_features)


def test_signal_rejects_invalid_time_and_non_finite_values():
    with pytest.raises(CrossScaleSignalError, match="finite"):
        CrossScaleSignal(
            values=torch.tensor([[[float("nan")]]]),
            tier=ResolutionTier.MACRO,
            semantics="activity",
            units="Hz",
            dt_ms=1.0,
        )
