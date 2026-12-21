import pandas as pd
import pytest

from data.empirical.microns.roi_mapping import join_coregistration_to_scanunit


def _coreg():
    return pd.DataFrame({
        "id": [101, 102, 103],
        "pt_root_id": ["864691135738685297", "864691135614842827", "864691135502985397"],
        "session": [7, 7, 9],
        "scan_idx": [5, 4, 4],
        "unit_id": [4909, 9575, 8066],
        "field": [4, 6, 6],
        "residual": [6.1, 8.5, 5.6],
        "score": [9.5, -0.7, 8.9],
    })


def _scanunit():
    return pd.DataFrame({
        "session": [7, 9],
        "scan_idx": [5, 4],
        "unit_id": [4909, 8066],
        "field": [4, 6],
        "mask_id": [17, 29],
    })


def test_explicit_four_key_join_matches_and_retains_unmatched():
    joined, report = join_coregistration_to_scanunit(_coreg(), _scanunit())
    assert joined["mapping_status"].tolist() == ["matched", "no_scanunit_match", "matched"]
    assert joined["mask_id"].iloc[0] == 17
    assert joined["mask_id"].iloc[1] != joined["mask_id"].iloc[1]  # NaN remains explicit
    assert joined["mask_id"].iloc[2] == 29
    assert report["matched_rows"] == 2
    assert report["unmatched_coregistration_rows"] == 1
    assert joined["pt_root_id"].iloc[0] == "864691135738685297"


def test_rejects_ambiguous_scanunit_key_with_different_masks():
    units = pd.concat([_scanunit(), pd.DataFrame({
        "session": [7], "scan_idx": [5], "unit_id": [4909], "field": [4], "mask_id": [18]
    })], ignore_index=True)
    with pytest.raises(ValueError, match="Ambiguous ScanUnit"):
        join_coregistration_to_scanunit(_coreg(), units)


def test_collapses_identical_duplicate_scanunit_rows():
    units = pd.concat([_scanunit(), _scanunit().iloc[[0]]], ignore_index=True)
    joined, report = join_coregistration_to_scanunit(_coreg(), units)
    assert report["scanunit_rows_after_identical_duplicate_collapse"] == 2
    assert joined["mask_id"].iloc[0] == 17


def test_rejects_inexact_or_invalid_root_ids():
    coreg = _coreg()
    coreg.loc[0, "pt_root_id"] = "86469113573868529x"
    with pytest.raises(ValueError, match="Invalid exact pt_root_id"):
        join_coregistration_to_scanunit(coreg, _scanunit())


def test_requires_field_in_join():
    units = _scanunit().drop(columns=["field"])
    with pytest.raises(ValueError, match="ScanUnit mapping missing"):
        join_coregistration_to_scanunit(_coreg(), units)
