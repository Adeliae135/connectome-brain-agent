from data.empirical.hippocampal_replay import discover_processed_replay as d
import pytest


def item(n, name, size, digest=None):
    checksum = digest or f"{n:032x}"
    return {"id": n, "name": name, "size": size, "computed_md5": checksum,
            "supplied_md5": checksum, "is_link_only": False}


def test_selection_prefers_replay_and_applies_budget():
    rows = d.normalize_files([item(1, "notes.json", 20), item(2, "ripples.mat", 70_000_000),
                             item(3, "replay.mat", 70_000_000), item(4, "swr.mat", 90_000_000)])
    assert [p["file_id"] for p in d.select_files(rows)] == [2, 3, 1]


def test_reject_path_and_checksum_disagreement():
    with pytest.raises(ValueError, match="invalid file identity"):
        d.normalize_files([item(1, "../a.mat", 10)])
    row = item(2, "ripples.mat", 10)
    row["supplied_md5"] = "f" * 32
    assert d.select_files(d.normalize_files([row])) == []
    assert d.license_label({"license": {"url": "https://creativecommons.org/licenses/by/4.0/"}}) == "CC-BY-4.0"
    assert d.license_label({"license": {"url": "https://creativecommons.org/licenses/by-nc/4.0/"}}) is None
