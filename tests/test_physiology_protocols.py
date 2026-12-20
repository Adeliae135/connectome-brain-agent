import pytest

from evaluation.biological_physiology import PopulationActivity, StimulusProtocol
from evaluation.physiology_protocols import (
    StimulusResponseCurve,
    StimulusResponsePoint,
    evaluate_ei_population_balance,
    summarize_stimulus_response_curve,
)


def _protocol():
    return StimulusProtocol(
        duration_ms=1000.0,
        baseline_ms=(0.0, 200.0),
        early_ms=(200.0, 500.0),
        late_ms=(500.0, 1000.0),
    )


def _activity(population_id, polarity, trains, protocol=None):
    return PopulationActivity(
        population_id=population_id,
        polarity=polarity,
        spikes_by_neuron_ms=tuple(tuple(train) for train in trains),
        protocol=protocol or _protocol(),
    )


def test_ei_balance_reports_population_normalized_rates_and_raw_counts():
    excitatory = _activity("exc", "excitatory", [
        (250.0, 300.0, 550.0),
        (260.0, 360.0, 560.0),
    ])
    inhibitory = _activity("inh", "inhibitory", [
        (250.0, 400.0),
    ])
    report = evaluate_ei_population_balance(excitatory, inhibitory)
    assert report["excitatory"]["neuron_count"] == 2
    assert report["excitatory"]["spike_count"] == 4
    assert report["excitatory"]["population_mean_rate_hz"] == pytest.approx(20.0 / 3.0)
    assert report["inhibitory"]["population_mean_rate_hz"] == pytest.approx(20.0 / 3.0)
    assert report["derived"]["excitatory_to_inhibitory_rate_ratio"] == pytest.approx(1.0)
    assert report["derived"]["normalized_rate_imbalance"] == pytest.approx(0.0)
    assert report["interpretation"]["is_synaptic_current_balance"] is False


def test_ei_balance_zero_inhibitory_rate_is_explicitly_undefined():
    excitatory = _activity("exc", "excitatory", [(250.0,)])
    inhibitory = _activity("inh", "inhibitory", [()])
    report = evaluate_ei_population_balance(excitatory, inhibitory)
    assert report["derived"]["excitatory_to_inhibitory_rate_ratio"] is None
    assert report["derived"]["normalized_rate_imbalance"] == pytest.approx(1.0)


def test_ei_balance_rejects_wrong_polarity_and_protocol_mismatch():
    excitatory = _activity("exc", "inhibitory", [(250.0,)])
    inhibitory = _activity("inh", "inhibitory", [(250.0,)])
    with pytest.raises(ValueError, match="excitatory polarity"):
        evaluate_ei_population_balance(excitatory, inhibitory)

    excitatory = _activity("exc", "excitatory", [(250.0,)])
    other_protocol = StimulusProtocol(
        1000.0, (0.0, 100.0), (100.0, 500.0), (500.0, 1000.0)
    )
    inhibitory = _activity("inh", "inhibitory", [(250.0,)], other_protocol)
    with pytest.raises(ValueError, match="identical"):
        evaluate_ei_population_balance(excitatory, inhibitory)


def test_stimulus_response_curve_summarizes_each_intensity_without_monotonicity_rule():
    curve = StimulusResponseCurve(
        intensity_unit="pA",
        points=(
            StimulusResponsePoint(0.0, _activity("exc", "excitatory", [(50.0,)])),
            StimulusResponsePoint(50.0, _activity("exc", "excitatory", [(50.0, 250.0, 300.0)])),
            StimulusResponsePoint(100.0, _activity("exc", "excitatory", [(50.0, 260.0)])),
        ),
    )
    report = summarize_stimulus_response_curve(curve)
    observations = report["observations"]
    assert [item["intensity"] for item in observations] == [0.0, 50.0, 100.0]
    assert observations[0]["early_response_rate_hz"] == pytest.approx(0.0)
    assert observations[1]["early_response_rate_hz"] == pytest.approx(20.0 / 3.0)
    assert observations[2]["early_response_rate_hz"] == pytest.approx(10.0 / 3.0)
    assert report["interpretation"]["monotonicity_assumed"] is False


def test_stimulus_response_curve_rejects_duplicate_or_mismatched_observations():
    activity = _activity("exc", "excitatory", [(250.0,)])
    with pytest.raises(ValueError, match="strictly increasing"):
        StimulusResponseCurve(
            "pA",
            (StimulusResponsePoint(10.0, activity), StimulusResponsePoint(10.0, activity)),
        )
    different_population = _activity("other", "excitatory", [(250.0,)])
    with pytest.raises(ValueError, match="same population"):
        StimulusResponseCurve(
            "pA",
            (StimulusResponsePoint(10.0, activity), StimulusResponsePoint(20.0, different_population)),
        )


def test_stimulus_response_curve_validates_units_and_point_count():
    with pytest.raises(ValueError, match="intensity_unit"):
        StimulusResponseCurve("", ())
    with pytest.raises(ValueError, match="at least two"):
        StimulusResponseCurve("pA", (StimulusResponsePoint(10.0, _activity("p", "unknown", [()])),))
    with pytest.raises(ValueError, match="non-negative"):
        StimulusResponsePoint(-1.0, _activity("p", "unknown", [()]))
