from __future__ import annotations

import numpy as np

from data.empirical.microns.functional_roi_metadata import (
    _json_safe,
    _timebase_comparison,
    _timestamps,
)


class _Series:
    def __init__(self, timestamps=None, shape=(4, 2), starting_time=None, rate=None):
        self.timestamps = timestamps
        self.data = _Data(shape)
        self.starting_time = starting_time
        self.rate = rate


class _Data:
    def __init__(self, shape):
        self.shape = shape


def test_timebase_comparison_reports_offset_without_assuming_index_identity():
    roi = np.array([10.0, 10.2, 10.4, 10.6])
    imaging = np.array([9.95, 10.05, 10.15, 10.25, 10.35, 10.45, 10.55, 10.65])
    result = _timebase_comparison(roi, imaging)
    assert result["available"] is True
    assert result["roi_samples_inside_two_photon_time_range"] == 4
    assert abs(result["nearest_two_photon_timestamp_delta_seconds_median"] - 0.05) < 1e-9
    assert "not proof of frame-index equivalence" in result["interpretation"]


def test_timebase_comparison_fails_closed_for_non_monotonic_timestamps():
    result = _timebase_comparison(
        np.array([1.0, 0.5, 2.0]),
        np.array([0.0, 1.0, 2.0]),
    )
    assert result["available"] is False
    assert "not monotonic" in result["reason"]


def test_timestamp_reader_uses_explicit_timestamps_when_present():
    values, source = _timestamps(_Series(timestamps=np.array([1.0, 1.1, 1.2, 1.3])))
    assert source == "explicit_timestamps"
    np.testing.assert_allclose(values, [1.0, 1.1, 1.2, 1.3])


def test_timestamp_reader_falls_back_to_starting_time_and_rate():
    values, source = _timestamps(_Series(starting_time=2.0, rate=2.0))
    assert source == "starting_time_and_rate"
    np.testing.assert_allclose(values, [2.0, 2.5, 3.0, 3.5])


def test_timestamp_reader_reports_unavailable_without_valid_timebase():
    values, source = _timestamps(_Series(starting_time=2.0, rate=0.0))
    assert values is None
    assert source == "unavailable"



def test_json_safe_replaces_non_finite_values_and_reports_paths():
    paths = []
    result = _json_safe(
        {
            "finite": np.float64(1.25),
            "nested": [float("nan"), {"positive_infinity": float("inf")}],
            "negative_infinity": np.float64("-inf"),
        },
        non_finite_paths=paths,
    )
    assert result == {
        "finite": 1.25,
        "nested": [None, {"positive_infinity": None}],
        "negative_infinity": None,
    }
    assert paths == [
        "$.nested[0]",
        "$.nested[1].positive_infinity",
        "$.negative_infinity",
    ]
