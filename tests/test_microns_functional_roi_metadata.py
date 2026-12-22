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


from data.empirical.microns.functional_roi_spatial import (
    mask_geometry,
    pairwise_mask_relationships,
)


def test_mask_geometry_reports_bbox_centroid_and_degenerate_single_pixel():
    mask = np.zeros((6, 7), dtype=np.float32)
    mask[2:4, 3:6] = 1.0
    result = mask_geometry(mask)
    assert result["support_pixels"] == 6
    assert result["bounding_box_row_col_exclusive"] == [2, 3, 4, 6]
    np.testing.assert_allclose(result["centroid_row_col"], [2.5, 4.0])
    assert result["eccentricity"] is not None

    single = np.zeros((3, 3), dtype=np.float32)
    single[1, 2] = 1.0
    one = mask_geometry(single)
    assert one["support_pixels"] == 1
    assert one["centroid_row_col"] == [1.0, 2.0]
    assert one["major_axis_orientation_degrees_from_column_axis"] is None


def test_mask_geometry_excludes_non_finite_pixels_from_support():
    mask = np.array([[1.0, np.nan], [0.0, np.inf]])
    result = mask_geometry(mask)
    assert result["support_pixels"] == 1
    assert result["bounding_box_row_col_exclusive"] == [0, 0, 1, 1]


def test_pairwise_mask_relationships_reports_exact_overlap_and_distance():
    first = np.zeros((5, 5), dtype=np.uint8)
    second = np.zeros((5, 5), dtype=np.uint8)
    first[1:3, 1:3] = 1
    second[2:4, 2:4] = 1
    result = pairwise_mask_relationships({10: first, 20: second})
    assert len(result) == 1
    pair = result[0]
    assert pair["intersection_pixels"] == 1
    assert pair["union_pixels"] == 7
    assert pair["intersection_over_union"] == 1 / 7
    assert pair["centroid_distance_pixels"] == np.sqrt(2)


def test_pairwise_mask_relationships_fails_on_mismatched_shapes():
    with np.testing.assert_raises(ValueError):
        pairwise_mask_relationships({
            1: np.zeros((2, 2)),
            2: np.zeros((3, 2)),
        })


def test_plain_converts_non_finite_float_metadata_to_json_null():
    from data.empirical.microns.functional_roi_metadata import _plain

    assert _plain(float("nan")) is None
    assert _plain(float("inf")) is None
    assert _plain(float("-inf")) is None
    assert _plain(np.float64("nan")) is None
    assert _plain(np.float64("inf")) is None
