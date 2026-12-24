import uuid
import pytest

from data.empirical.human_activity import discover_sternberg_replication as d


def row(n, group, session, size):
    return {"asset_id": str(uuid.UUID(int=n)), "path": f"sub-{group}/sub-{group}_ses-{session}.nwb", "size": size}


def test_rank_excludes_previous_groups_screening_and_oversize():
    old = [row(1, "a", 2, 40), row(2, "b", 2, 40)]
    rows = old + [row(3, "a", 2, 1), row(4, "b", 1, 1),
                  row(5, "c", 1, 1), row(6, "c", 2, 45),
                  row(7, "d", 2, 50), row(8, "e", 2, d.MAX_ASSET + 1)]
    rows[2]["path"] = "sub-a/sub-a_ses-2_run-2.nwb"
    ids = {r["asset_id"] for r in old}
    selected, eligible, excluded = d.rank_assets(rows, ids, ids)
    assert eligible == excluded == 2
    assert {r["asset_id"] for r in selected} == {rows[5]["asset_id"], rows[6]["asset_id"]}
    assert d.rank_assets(rows[::-1], ids, ids) == (selected, eligible, excluded)


def test_no_screening_replacement_or_duplicate():
    old = [row(1, "a", 2, 40), row(2, "b", 2, 40)]
    ids = {r["asset_id"] for r in old}
    assert d.rank_assets(old + [row(3, "c", 1, 20)], ids, ids) == ([], 0, 2)
    with pytest.raises(Exception, match="duplicate source inventory"):
        d.rank_assets(old + old[:1], ids, ids)


def test_prior_pins_complete_scope():
    ids, hashes, pins = d.previous_assets()
    assert len(ids) == len(hashes) == 54
    assert len(pins) == 2 and all(p["asset_id"] in ids and p["sha256"] in hashes for p in pins)
