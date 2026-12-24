from unittest.mock import patch

import pytest

from data.empirical.human_patchseq import discover_000142 as d


def row(i, group, size=30_000_000, extension=".nwb"):
    return {"asset_id": f"{i:08x}-0000-0000-0000-000000000001",
            "path": f"sub-{group}/record-{i}{extension}", "size": size}


def metadata(r, digest):
    return {"access": [{"status": "dandi:OpenAccess"}], "path": r["path"],
            "contentSize": r["size"], "encodingFormat": "application/x-nwb",
            "digest": {"dandi:sha2-256": digest}}


def test_rank_is_stable_bounded_and_distinct():
    rows = [row(i, i, 35_000_000) for i in range(10)]
    rows += [row(20, 0, 60_000_000), row(21, 1, 100_000_000),
             row(22, 9, extension=".txt")]
    a, eligible, excluded = d.rank_assets(rows, {rows[1]["asset_id"]})
    b, _, _ = d.rank_assets(list(reversed(rows)), {rows[1]["asset_id"]})
    assert a == b
    assert eligible == 9 and excluded == 1
    assert 0 < len(a) <= d.MAX_ASSETS
    assert sum(r["size"] for r in a) <= d.MAX_TOTAL_BYTES
    assert len({r["path"].split("/")[0] for r in a}) == len(a)
    assert all(not r["path"].startswith("sub-1/") for r in a)
    if any(r["path"].startswith("sub-0/") for r in a):
        assert rows[10] in a


def test_reject_duplicate_inventory_and_non_subject_path():
    r = row(1, 1)
    with pytest.raises(ValueError, match="duplicate"):
        d.rank_assets([r, r], set())
    with pytest.raises(ValueError, match="subject path"):
        d.rank_assets([{**r, "path": "record.nwb"}], set())


def test_exact_hash_overlap_excluded_and_no_path_in_output():
    a, b, c = [row(i, i) for i in range(3)]
    with patch.object(d, "_read_json", side_effect=[
        metadata(a, "a" * 64), metadata(b, "b" * 64), metadata(c, "b" * 64)
    ]):
        pins, rejected = d.verify_pins([a, b, c], set(), {"a" * 64})
    assert rejected == 2
    assert pins == [{"asset_id": b["asset_id"], "bytes": b["size"], "sha256": "b" * 64}]


def test_wrong_asset_metadata_fails_closed():
    r = row(1, 1)
    with patch.object(d, "_read_json", return_value={**metadata(r, "c" * 64), "contentSize": 1}):
        with pytest.raises(ValueError, match="metadata/digest"):
            d.verify_pins([r], set(), set())


def test_prior_actual_source_manifest():
    ids, hashes = d.previous_assets()
    assert len(ids) == len(hashes) == 45


def test_inventory_rejects_unpublished_or_wrong_license():
    with patch.object(d, "_read_json", return_value={"identifier": "DANDI:000142"}):
        with pytest.raises(ValueError, match="release identity"):
            d.release_inventory()
