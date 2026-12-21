import pytest

from evaluation.biological_physiology import EvidenceProvenance
from evaluation.current_clamp import (
    CurrentClampProtocol,
    CurrentClampSeries,
    CurrentClampTrace,
    evaluate_current_clamp_series,
    summarize_current_clamp_trace,
)


def _protocol():
    return CurrentClampProtocol(
        duration_ms=100.0,
        baseline_ms=(0.0, 20.0),
        stimulus_ms=(20.0, 80.0),
        spike_threshold_mV=-20.0,
        minimum_spike_interval_ms=2.0,
    )


def _trace(current, spikes=(), trial="trial", cell="cell-1"):
    times = tuple(float(i) for i in range(101))
    voltages = [-65.0] * len(times)
    for spike in spikes:
        voltages[int(spike) - 1] = -30.0
        voltages[int(spike)] = 20.0
    return CurrentClampTrace(
        cell_id=cell,
        trial_id=trial,
        injected_current_pA=float(current),
        time_ms=times,
        voltage_mV=tuple(voltages),
        protocol=_protocol(),
    )


def test_trace_summary_detects_spikes_and_computes_adaptation():
    report = summarize_current_clamp_trace(_trace(100.0, spikes=(30, 40, 60)))
    assert report["spike_times_ms"] == (30.0, 40.0, 60.0)
    assert report["spike_count"] == 3
    assert report["firing_rate_hz"] == pytest.approx(50.0)
    assert report["interspike_intervals_ms"] == (10.0, 20.0)
    assert report["spike_frequency_adaptation_index"] == pytest.approx(1.0)
    assert report["isi_cv"] == pytest.approx(1.0 / 3.0)


def test_rheobase_is_lowest_tested_level_meeting_response_fraction():
    series = CurrentClampSeries((
        _trace(20.0, (), "a"),
        _trace(50.0, (30,), "b"),
        _trace(50.0, (), "c"),
        _trace(80.0, (30,), "d"),
        _trace(80.0, (35,), "e"),
    ))
    report = evaluate_current_clamp_series(series, minimum_responsive_fraction=0.5)
    assert report["rheobase"]["value_pA"] == 50.0
    assert report["current_levels"][1]["responsive_fraction"] == 0.5
    assert report["rheobase"]["is_continuous_threshold_estimate"] is False


def test_rheobase_can_be_unavailable_when_no_level_evokes_spikes():
    series = CurrentClampSeries((_trace(10.0, (), "a"), _trace(20.0, (), "b")))
    report = evaluate_current_clamp_series(series)
    assert report["rheobase"]["value_pA"] is None


def test_series_rejects_mixed_cells_sampling_grids_and_current_levels():
    with pytest.raises(ValueError, match="same cell"):
        CurrentClampSeries((_trace(10, (), "a", "cell-a"), _trace(20, (), "b", "cell-b")))
    altered = CurrentClampTrace(
        cell_id="cell-1", trial_id="b", injected_current_pA=20.0,
        time_ms=tuple(float(i) * 0.5 for i in range(201)),
        voltage_mV=tuple([-65.0] * 201), protocol=_protocol()
    )
    with pytest.raises(ValueError, match="identical sampling grid"):
        CurrentClampSeries((_trace(10, (), "a"), altered))
    with pytest.raises(ValueError, match="at least two distinct"):
        CurrentClampSeries((_trace(10, (), "a"), _trace(10, (), "b")))


def test_protocol_and_trace_validation():
    with pytest.raises(ValueError, match="must not overlap"):
        CurrentClampProtocol(100.0, (0.0, 30.0), (20.0, 80.0))
    with pytest.raises(ValueError, match="strictly increasing"):
        CurrentClampTrace(
            "cell", "trial", 10.0, (0.0, 1.0, 1.0), (-65.0, -65.0, -65.0), _protocol()
        )


def test_empirical_provenance_is_preserved():
    provenance = EvidenceProvenance(
        evidence_class="measured",
        description="Cell-matched current clamp recording",
        species="mouse",
        dataset_id="dataset-x",
        dataset_version="v1",
        record_id="cell-42",
        protocol="square current step",
    )
    series = CurrentClampSeries((_trace(20.0, (), "a"), _trace(80.0, (30, 40, 50), "b")))
    report = evaluate_current_clamp_series(series, provenance=provenance)
    assert report["evidence"]["eligible_as_empirical_validation"] is True
    assert report["rheobase"]["value_pA"] == 80.0
