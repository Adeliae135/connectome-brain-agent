from data.empirical.allen_cell_types.discover import (
    discover_pilot_candidates,
    summarize_specimen,
)


def test_summarize_specimen_reports_protocol_coverage_deterministically():
    cell = {"id": 10, "species": "mouse", "name": "cell-10"}
    rows = [
        {"sweep_number": 3, "stimulus_name": "Long Square"},
        {"sweep_number": 1, "stimulus_name": "Short Square"},
        {"sweep_number": 2, "stimulus_name": "Ramp"},
    ]
    result = summarize_specimen(cell, rows)
    assert result["specimen_id"] == 10
    assert result["sweep_numbers"] == [1, 2, 3]
    assert result["protocol_counts"] == {
        "Long Square": 1,
        "Ramp": 1,
        "Short Square": 1,
    }
    assert result["has_long_square"]
    assert result["has_short_square"]
    assert result["has_ramp"]


def test_discovery_limits_metadata_queries_and_sorts_by_sweep_count():
    class FakeCache:
        def __init__(self):
            self.queried = []

        def get_ephys_sweeps(self, specimen_id):
            self.queried.append(specimen_id)
            return [
                {"sweep_number": n, "stimulus_name": "Long Square"}
                for n in range(specimen_id % 4 + 1)
            ]

    cache = FakeCache()
    cells = [{"id": value, "species": "mouse"} for value in [9, 2, 7, 1]]
    result = discover_pilot_candidates(cache, cells, limit=3, min_sweeps=3)
    assert cache.queried == [1, 2, 7]
    assert [item["specimen_id"] for item in result] == [7, 2]


def test_discovery_rejects_invalid_limits():
    import pytest

    class EmptyCache:
        def get_ephys_sweeps(self, specimen_id):
            return []

    with pytest.raises(ValueError, match="limit"):
        discover_pilot_candidates(EmptyCache(), [], limit=0)
    with pytest.raises(ValueError, match="min_sweeps"):
        discover_pilot_candidates(EmptyCache(), [], min_sweeps=0)


def test_duplicate_sweep_numbers_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="duplicate"):
        summarize_specimen(
            {"id": 1},
            [
                {"sweep_number": 1, "stimulus_name": "Long Square"},
                {"sweep_number": 1, "stimulus_name": "Ramp"},
            ],
        )
