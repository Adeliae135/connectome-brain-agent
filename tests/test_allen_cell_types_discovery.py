import hashlib
import urllib.error

import pytest

from data.empirical.allen_cell_types.discover import (
    DEFAULT_SELECTION_SEED,
    discover_pilot_candidates,
    select_specimen_metadata,
    summarize_specimen,
    retry_transient_call,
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


def test_seeded_selection_is_reproducible_and_independent_of_input_order():
    cells = [{"id": value, "species": "mouse"} for value in range(1, 101)]
    first = select_specimen_metadata(cells, limit=12, seed=42)
    second = select_specimen_metadata(reversed(cells), limit=12, seed=42)
    expected = sorted(
        range(1, 101),
        key=lambda specimen_id: hashlib.sha256(
            f"allen-cell-types-pilot:42:{specimen_id}".encode()
        ).hexdigest(),
    )[:12]
    assert [cell["id"] for cell in first] == expected
    assert [cell["id"] for cell in second] == expected
    assert all(cell["id"] > 0 for cell in first)


def test_seed_changes_the_bounded_sample():
    cells = [{"id": value} for value in range(1, 101)]
    first = select_specimen_metadata(cells, limit=12, seed=42)
    second = select_specimen_metadata(cells, limit=12, seed=43)
    assert [cell["id"] for cell in first] != [cell["id"] for cell in second]


def test_discovery_limits_metadata_queries_and_sorts_candidates():
    class FakeCache:
        def __init__(self):
            self.queried = []

        def get_ephys_sweeps(self, specimen_id):
            self.queried.append(specimen_id)
            return [
                {"sweep_number": n, "stimulus_name": "Long Square"}
                for n in range(specimen_id % 4 + 1)
            ]

    cells = [{"id": value, "species": "mouse"} for value in range(1, 21)]
    selected = select_specimen_metadata(cells, limit=6, seed=7)
    cache = FakeCache()
    result = discover_pilot_candidates(
        cache, selected, limit=6, min_sweeps=1, seed=7
    )
    assert cache.queried == [cell["id"] for cell in selected]
    assert [item["specimen_id"] for item in result] == sorted(
        [cell["id"] for cell in selected],
        key=lambda specimen_id: (-(specimen_id % 4 + 1), specimen_id),
    )


def test_discovery_rejects_invalid_limits_and_duplicate_specimen_ids():
    class EmptyCache:
        def get_ephys_sweeps(self, specimen_id):
            return []

    with pytest.raises(ValueError, match="limit"):
        discover_pilot_candidates(EmptyCache(), [], limit=0)
    with pytest.raises(ValueError, match="min_sweeps"):
        discover_pilot_candidates(EmptyCache(), [], min_sweeps=0)
    with pytest.raises(ValueError, match="duplicate specimen"):
        select_specimen_metadata([{"id": 1}, {"id": 1}], limit=1)


def test_duplicate_sweep_numbers_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        summarize_specimen(
            {"id": 1},
            [
                {"sweep_number": 1, "stimulus_name": "Long Square"},
                {"sweep_number": 1, "stimulus_name": "Ramp"},
            ],
        )


def test_default_selection_seed_is_explicit_and_stable():
    assert DEFAULT_SELECTION_SEED == 20261219


def test_discovery_retries_transient_http_errors(monkeypatch):
    class FlakyCache:
        def __init__(self):
            self.calls = 0

        def get_ephys_sweeps(self, specimen_id):
            self.calls += 1
            if self.calls < 3:
                raise urllib.error.HTTPError(
                    "https://api.brain-map.org", 503, "temporarily unavailable", {}, None
                )
            return [{"sweep_number": 1, "stimulus_name": "Long Square"}]

    monkeypatch.setattr("data.empirical.allen_cell_types.discover.time.sleep", lambda _: None)
    cache = FlakyCache()
    failures = []
    result = discover_pilot_candidates(
        cache, [{"id": 10, "species": "mouse"}], limit=1, min_sweeps=1,
        failures=failures, retry_attempts=3, retry_backoff_seconds=0,
    )
    assert cache.calls == 3
    assert [item["specimen_id"] for item in result] == [10]
    assert failures == []


def test_discovery_records_exhausted_http_errors_and_continues(monkeypatch):
    class PartiallyUnavailableCache:
        def __init__(self, failing_id):
            self.failing_id = failing_id
            self.calls = {}

        def get_ephys_sweeps(self, specimen_id):
            self.calls[specimen_id] = self.calls.get(specimen_id, 0) + 1
            if specimen_id == self.failing_id:
                raise urllib.error.HTTPError(
                    "https://api.brain-map.org", 503, "temporarily unavailable", {}, None
                )
            return [{"sweep_number": 1, "stimulus_name": "Long Square"}]

    monkeypatch.setattr("data.empirical.allen_cell_types.discover.time.sleep", lambda _: None)
    cells = [{"id": 10, "species": "mouse"}, {"id": 11, "species": "mouse"}]
    selected = select_specimen_metadata(cells, limit=2, seed=7)
    failing_id = selected[0]["id"]
    cache = PartiallyUnavailableCache(failing_id)
    failures = []
    result = discover_pilot_candidates(
        cache, selected, limit=2, min_sweeps=1, seed=7,
        failures=failures, retry_attempts=2, retry_backoff_seconds=0,
    )
    assert cache.calls[failing_id] == 2
    assert len(failures) == 1
    assert failures[0]["specimen_id"] == failing_id
    assert failures[0]["status_code"] == 503
    assert len(result) == 1
    assert result[0]["specimen_id"] != failing_id


def test_initial_metadata_query_retries_transient_http_errors(monkeypatch):
    calls = []
    delays = []

    def flaky_initial_query():
        calls.append(len(calls) + 1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(
                "https://api.brain-map.org", 503, "temporarily unavailable", {}, None
            )
        return "cache-and-mouse-cells"

    monkeypatch.setattr(
        "data.empirical.allen_cell_types.discover.time.sleep", delays.append
    )
    result = retry_transient_call(
        flaky_initial_query, retry_attempts=3, retry_backoff_seconds=0.25
    )
    assert result == "cache-and-mouse-cells"
    assert len(calls) == 3
    assert delays == [0.25, 0.5]


def test_initial_metadata_query_stops_after_retry_budget(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "data.empirical.allen_cell_types.discover.time.sleep", lambda _: None
    )

    def unavailable_initial_query():
        calls.append(1)
        raise urllib.error.HTTPError(
            "https://api.brain-map.org", 503, "temporarily unavailable", {}, None
        )

    with pytest.raises(urllib.error.HTTPError):
        retry_transient_call(
            unavailable_initial_query, retry_attempts=2, retry_backoff_seconds=0
        )
    assert len(calls) == 2
