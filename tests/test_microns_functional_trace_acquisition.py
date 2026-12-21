import numpy as np
import pandas as pd
import pytest

from data.empirical.microns.functional_trace_acquisition import (
    build_asset_path,
    extract_from_nwb,
    resolve_roi_positions,
)


class FakeSeries:
    def __init__(self, roi_region=(0, 1, 2)):
        self.data = np.arange(30, dtype=np.float32).reshape(10, 3)
        self.timestamps = np.arange(10, dtype=np.float64) * 0.1
        self.unit = "a.u."
        self.rois = type("Region", (), {"data": np.asarray(roi_region)})()


class FakePlane:
    def __init__(self, index=(0, 1, 2)):
        self._frame = pd.DataFrame({"id": list(index)}, index=list(index))
        self.image_mask = np.arange(12).reshape(3, 2, 2)

    def to_dataframe(self):
        return self._frame


class FakeNWB:
    def __init__(self):
        self.processing = {
            "ophys": type("Ophys", (), {
                "data_interfaces": {
                    "ImageSegmentation": type("ImageSeg", (), {
                        "plane_segmentations": {"PlaneSegmentation2": FakePlane()}
                    })(),
                    "Fluorescence": type("Fluor", (), {
                        "roi_response_series": {"RoiResponseSeries2": FakeSeries()}
                    })(),
                }
            })()
        }


def test_asset_path_uses_versioned_microns_subject_session_and_scan():
    assert build_asset_path("sub-17797", 9, 4) == (
        "sub-17797/sub-17797_ses-9-scan-4_behavior+image+ophys.nwb"
    )


def test_rejects_invalid_subject_or_nonpositive_scan():
    with pytest.raises(ValueError):
        build_asset_path("../sub-17797", 9, 4)
    with pytest.raises(ValueError):
        build_asset_path("sub-17797", 0, 4)


def test_resolves_mask_id_through_nwb_table_region():
    plane = FakePlane(index=(10, 11, 12))
    region = type("Region", (), {"data": np.asarray([2, 0, 1])})()
    assert resolve_roi_positions(plane, region, 10) == (0, 1)


def test_rejects_missing_or_ambiguous_table_region_mapping():
    missing = type("Region", (), {"data": np.asarray([1, 2])})()
    with pytest.raises(ValueError, match="occur exactly once"):
        resolve_roi_positions(FakePlane(), missing, 0)
    duplicate = type("Region", (), {"data": np.asarray([0, 0, 1, 2])})()
    with pytest.raises(ValueError, match="occur exactly once"):
        resolve_roi_positions(FakePlane(), duplicate, 0)


def test_extracts_only_selected_trace_window_and_optional_mask():
    result = extract_from_nwb(
        FakeNWB(), field=2, mask_id=1,
        start_sample=2, stop_sample=5, include_mask=True,
    )
    np.testing.assert_array_equal(result["trace"], [7, 10, 13])
    np.testing.assert_allclose(result["timestamps_seconds"], [0.2, 0.3, 0.4])
    np.testing.assert_array_equal(result["image_mask"], [[4, 5], [6, 7]])
    assert result["metadata"]["sample_count"] == 3
    assert result["metadata"]["plane_row_position"] == 1
    assert result["metadata"]["roi_column_position"] == 1


def test_uses_dynamic_table_region_order_for_signal_column_and_mask_row():
    nwb = FakeNWB()
    interfaces = nwb.processing["ophys"].data_interfaces
    interfaces["ImageSegmentation"].plane_segmentations["PlaneSegmentation2"] = (
        FakePlane(index=(0, 2, 1))
    )
    interfaces["Fluorescence"].roi_response_series["RoiResponseSeries2"] = (
        FakeSeries(roi_region=(2, 0, 1))
    )
    result = extract_from_nwb(
        nwb, field=2, mask_id=1, start_sample=2, stop_sample=5,
        include_mask=True,
    )
    # mask_id 1 is PlaneSegmentation row 2, while the NWB region maps
    # that row to fluorescence column 0.
    np.testing.assert_array_equal(result["trace"], [6, 9, 12])
    np.testing.assert_array_equal(result["image_mask"], [[8, 9], [10, 11]])
    assert result["metadata"]["plane_row_position"] == 2
    assert result["metadata"]["roi_column_position"] == 0


def test_rejects_out_of_range_or_excessive_sample_window():
    with pytest.raises(ValueError, match="Invalid sample range"):
        extract_from_nwb(FakeNWB(), field=2, mask_id=1, start_sample=8, stop_sample=11)
    with pytest.raises(ValueError, match="cap"):
        extract_from_nwb(FakeNWB(), field=2, mask_id=1, stop_sample=200_001)


def test_rejects_unknown_field_and_missing_roi_table_region_mapping():
    with pytest.raises(ValueError, match="field"):
        extract_from_nwb(FakeNWB(), field=9, mask_id=1)
    with pytest.raises(ValueError, match="must identify exactly one PlaneSegmentation row"):
        extract_from_nwb(FakeNWB(), field=2, mask_id=3)

    nwb = FakeNWB()
    nwb.processing["ophys"].data_interfaces["ImageSegmentation"].plane_segmentations[
        "PlaneSegmentation2"
    ] = FakePlane(index=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="must occur exactly once in RoiResponseSeries.rois"):
        extract_from_nwb(nwb, field=2, mask_id=3)
