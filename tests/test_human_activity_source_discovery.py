from unittest.mock import patch

import pytest

from data.empirical.human_activity import discover_sources as d


def row(i, group, size, ext=".nwb"):
    return {"asset_id": f"{i:08x}-0000-0000-0000-000000000001",
            "path": f"sub-{group}/record-{i}{ext}", "size": size}


def test_full_priority_bounded_and_range_only_fill():
    rows = [row(0, 0, 80_000_000), row(1, 0, 60_000_000),
            row(2, 1, 800_000_000), row(3, 2, 900_000_000)]
    selected, groups, full = d.select_assets(rows, "000055")
    assert selected == d.select_assets(list(reversed(rows)), "000055")[0]
    assert groups == 3 and full == 1
    assert selected[0] == (rows[1], "bounded_full_file_candidate")
    assert selected[1][1] == "range_only_candidate"
    assert len({r["path"].split("/")[0] for r, _ in selected}) == 2


def test_all_large_is_range_only():
    rows = [row(i, i, 8_000_000_000) for i in range(3)]
    selected, groups, full = d.select_assets(rows, "000055")
    assert groups == 3 and full == 0
    assert len(selected) == 2 and all(s == "range_only_candidate" for _, s in selected)


def test_duplicate_or_invalid_inventory_rejected():
    r = row(0, 0, 100)
    with pytest.raises(ValueError, match="duplicate"):
        d.select_assets([r, r], "000055")
    with pytest.raises(ValueError, match="size"):
        d.select_assets([{**r, "size": 0}], "000055")


def test_pin_no_path_or_unverified_digest():
    r = row(0, 0, 100)
    meta = {"access": [{"status": "dandi:OpenAccess"}], "contentSize": 100,
            "path": r["path"], "encodingFormat": "application/x-nwb",
            "digest": {"dandi:sha2-256": "a" * 64}}
    with patch.object(d, "_read_json", return_value=meta):
        assert d.verify_pins([(r, "bounded_full_file_candidate")]) == [
            {"asset_id": r["asset_id"], "bytes": 100, "sha256": "a" * 64,
             "candidate_access": "bounded_full_file_candidate"}
        ]
    with patch.object(d, "_read_json", return_value={**meta, "digest": {}}):
        with pytest.raises(ValueError, match="digest"):
            d.verify_pins([(r, "range_only_candidate")])


def test_wrong_release_fails_closed():
    with patch.object(d, "_read_json", return_value={"identifier": "DANDI:000055"}):
        with pytest.raises(ValueError, match="identity"):
            d.discover_source(d.SOURCES[0])
