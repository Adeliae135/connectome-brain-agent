import pytest

from data.empirical.microns.selected_cell_pilot import parse_root_ids


def test_parse_root_ids_deduplicates_and_preserves_order():
    assert parse_root_ids("123, 456,123", 5) == [123, 456]


@pytest.mark.parametrize("raw", ["", "abc", "1,-2", "0"])
def test_parse_root_ids_rejects_invalid_values(raw):
    with pytest.raises(ValueError):
        parse_root_ids(raw, 5)


def test_parse_root_ids_enforces_explicit_count_cap():
    with pytest.raises(ValueError):
        parse_root_ids("1,2,3", 2)
