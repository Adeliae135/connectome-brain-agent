import uuid
from data.empirical.hippocampal_replay import discover_sources as d


def row(n, group, size):
    return {"asset_id": str(uuid.UUID(int=n)), "path": f"sub-{group}/sub-{group}_ses-{n}.nwb", "size": size}


def test_rank_full_before_range_and_no_group_overlap():
    rows = [row(1, "a", 10), row(2, "a", 20), row(3, "b", d.MAX_ASSET+1), row(4, "c", 40)]
    chosen, groups, eligible, excluded = d.rank_assets(rows, "000115", set())
    assert groups == 3 and eligible == 2 and excluded == 0
    assert {r["asset_id"] for r, _ in chosen} == {rows[i]["asset_id"] for i in (0, 3)}
    assert all(strategy == "bounded_full_file_candidate" for _, strategy in chosen)
    chosen, _, _, excluded = d.rank_assets(rows, "000115", {rows[0]["asset_id"]})
    assert excluded == 1
    assert [strategy for _, strategy in chosen] == ["bounded_full_file_candidate", "range_only_candidate"]
    assert len(chosen) == 2


def test_previous_scope_contains_56_pins():
    ids, hashes = d.previous_assets()
    assert len(ids) == len(hashes) == 56
