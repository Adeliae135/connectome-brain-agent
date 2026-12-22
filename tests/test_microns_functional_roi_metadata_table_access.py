from __future__ import annotations

import numpy as np
import pytest

from data.empirical.microns.functional_roi_metadata import (
    _resolve_selected_roi_positions,
)


class _Column:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return self.values[index]


class _Plane:
    def __init__(self, ids):
        self.id = _Column(ids)


class _Region:
    def __init__(self, indices):
        self.data = _Column(indices)


def test_selected_roi_position_resolves_row_and_signal_column_without_dataframe():
    plane = _Plane([10, 485, 766, 1126])
    region = _Region([3, 1, 0, 2])
    assert _resolve_selected_roi_positions(plane, region, 766) == (2, 3)


def test_selected_roi_position_rejects_missing_or_duplicate_mask_id():
    with pytest.raises(ValueError, match="exactly one"):
        _resolve_selected_roi_positions(_Plane([10, 485]), _Region([0, 1]), 766)
    with pytest.raises(ValueError, match="exactly one"):
        _resolve_selected_roi_positions(_Plane([485, 485]), _Region([0, 1]), 485)


def test_selected_roi_position_rejects_missing_dynamic_table_region():
    class MissingRegion:
        data = None

    with pytest.raises(ValueError, match="DynamicTableRegion"):
        _resolve_selected_roi_positions(_Plane([485]), MissingRegion(), 485)


def test_selected_roi_position_rejects_non_unique_roi_region_mapping():
    with pytest.raises(ValueError, match="must occur exactly once"):
        _resolve_selected_roi_positions(_Plane([485, 766]), _Region([0, 0, 1]), 485)
