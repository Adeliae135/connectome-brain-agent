import json
from unittest.mock import patch
from urllib.request import Request

import pytest

from data.empirical.public_datasets.discover import (
    DandiAPIError,
    DandiArchiveClient,
    discover,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_client_rejects_non_official_api_host():
    with pytest.raises(ValueError):
        DandiArchiveClient(base_url="https://example.com/api/")


def test_client_rejects_pagination_outside_official_host():
    responses = [
        {"results": [{"identifier": "000409"}], "next": "https://example.com/steal"}
    ]
    client = DandiArchiveClient(
        opener=lambda request, timeout: FakeResponse(responses.pop(0))
    )
    with pytest.raises(DandiAPIError):
        client.search_dandisets("brain", max_pages=2)


def test_search_is_bounded_and_sends_json_headers():
    calls = []
    payloads = [
        {"results": [{"identifier": "000409"}], "next": "?page=2"},
        {"results": [{"identifier": "000402"}], "next": "?page=3"},
    ]

    def fake_open(request, timeout):
        calls.append((request, timeout))
        return FakeResponse(payloads.pop(0))

    client = DandiArchiveClient(opener=fake_open)
    results = client.search_dandisets("connectome", max_pages=2, page_size=25)
    assert [item["identifier"] for item in results] == ["000409", "000402"]
    assert len(calls) == 2
    assert isinstance(calls[0][0], Request)
    assert calls[0][0].get_header("Accept") == "application/json"


def test_get_dandiset_resolves_published_version_without_assets():
    payloads = [
        {
            "identifier": "000409",
            "name": "IBL Brain-wide Map",
            "most_recent_published_version": "0.1.0",
        },
        {
            "version": "0.1.0",
            "status": "Published",
            "asset_count": 459,
            "size": 123456,
            "metadata": {
                "name": "IBL Brain-wide Map",
                "license": [" CC-BY-4.0 "],
                "species": [{"name": "Mus musculus"}],
            },
        },
    ]

    def fake_open(request, timeout):
        return FakeResponse(payloads.pop(0))

    client = DandiArchiveClient(opener=fake_open)
    result = client.get_dandiset("000409")
    assert result["version"] == "0.1.0"
    assert result["asset_count"] == 459
    assert result["metadata_only"] is True
    assert result["asset_payloads_downloaded"] is False


def test_discovery_deduplicates_search_and_seed_ids_and_reports_errors():
    class FakeClient:
        def search_dandisets(self, query, **kwargs):
            return [{"identifier": "000409"}, {"identifier": "000402"}]

        def get_dandiset(self, identifier):
            return {
                "dandiset_id": identifier,
                "name": f"Dataset {identifier}",
                "metadata_only": True,
                "asset_payloads_downloaded": False,
            }

    report = discover(
        FakeClient(),
        queries=("connectome",),
        dandiset_ids=("000409", "000055"),
        max_pages=1,
        page_size=10,
    )
    assert report["candidate_count"] == 3
    assert report["resolved_count"] == 3
    assert {row["dandiset_id"] for row in report["records"]} == {
        "000409", "000402", "000055"
    }
    assert report["operation"] == "metadata_only_no_asset_download"



def test_discovery_caps_resolved_candidates_and_prioritizes_curated_ids():
    class FakeClient:
        def search_dandisets(self, query, **kwargs):
            return [
                {"identifier": "000728"},
                {"identifier": "000350"},
                {"identifier": "000971"},
            ]

        def get_dandiset(self, identifier):
            return {
                "dandiset_id": identifier,
                "metadata_only": True,
                "asset_payloads_downloaded": False,
            }

    report = discover(
        FakeClient(),
        queries=("visual",),
        dandiset_ids=("000409", "000402"),
        max_pages=1,
        page_size=10,
        max_candidates=3,
    )
    assert report["discovered_candidate_count"] == 5
    assert report["candidate_count"] == 3
    assert report["truncated_candidate_count"] == 2
    assert [row["dandiset_id"] for row in report["records"]] == [
        "000409", "000402", "000728"
    ]

def test_get_dandiset_rejects_invalid_identifier():
    with pytest.raises(ValueError):
        DandiArchiveClient(opener=lambda *args, **kwargs: None).get_dandiset("../bad")
