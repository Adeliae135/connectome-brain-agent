import pandas as pd
import pytest

from data.empirical.microns.coregistration_acquisition import (
    MAX_ROWS_PER_TABLE,
    _exact_root_id,
    normalize_coregistration_frame,
)


def sample_frame():
    frame = pd.DataFrame([
        {"id": 10, "session": 4, "scan_idx": 7, "unit_id": 11,
         "field": 1, "residual": 2.1, "score": 3.2},
        {"id": 10, "session": 4, "scan_idx": 7, "unit_id": 11,
         "field": 2, "residual": 2.4, "score": 3.0},
        {"id": 12, "session": 4, "scan_idx": 7, "unit_id": 13,
         "field": 1, "residual": 1.0, "score": 1.0},
    ])
    frame["pt_root_id"] = pd.array(
        [864691136968109774, 864691136968109774, None], dtype="Int64"
    )
    return frame


def test_normalization_preserves_field_duplicates_and_counts_unique_pairs():
    normalized, counts = normalize_coregistration_frame(
        sample_frame(), "coregistration_manual_v4"
    )
    assert len(normalized) == 2
    assert normalized["pt_root_id"].iloc[0] == "864691136968109774"
    assert counts["rows_returned"] == 3
    assert counts["rows_with_complete_cell_and_unit_ids"] == 2
    assert counts["unique_root_ids"] == 1
    assert counts["unique_functional_units"] == 1
    assert counts["duplicate_root_unit_pairs"] == 1


def test_zero_root_id_sentinel_is_excluded_and_counted():
    frame = sample_frame()
    frame.loc[2, "pt_root_id"] = 0
    normalized, counts = normalize_coregistration_frame(
        frame, "coregistration_manual_v4"
    )
    assert len(normalized) == 2
    assert counts["rows_with_zero_root_id_sentinel"] == 1
    assert counts["rows_dropped_invalid_root_id"] == 1
    assert counts["rows_with_complete_cell_and_unit_ids"] == 2


def test_missing_required_columns_fail_closed():
    with pytest.raises(ValueError, match="missing required columns"):
        normalize_coregistration_frame(pd.DataFrame([{"id": 1}]), "bad_table")


def test_table_cap_is_explicitly_below_cave_global_synapse_cap():
    assert MAX_ROWS_PER_TABLE == 100_000


def test_exact_root_id_rejects_float64_precision_loss():
    with pytest.raises(ValueError, match="unsafe floating-point"):
        _exact_root_id(float(864691136968109774))


def test_exact_root_id_preserves_integer_string_exactly():
    assert _exact_root_id(864691136968109774) == "864691136968109774"
