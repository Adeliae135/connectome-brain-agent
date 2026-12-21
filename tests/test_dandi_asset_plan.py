import json

import pytest

from data.empirical.public_datasets.asset_plan import (
    build_download_plan,
    list_dandiset_assets,
)
from data.empirical.public_datasets.discover import DandiAPIError


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


class FakeClient:
    base_url = "https://api.dandiarchive.org/api/"

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.urls = []

    def _get_json(self, url):
        self.urls.append(url)
        return self.payloads.pop(0)


def test_asset_inventory_is_paginated_and_metadata_only():
    client = FakeClient([
        {"results": [{"asset_id": "a1", "path": "sub-1/a.nwb", "size": 100}], "next": "?page=2"},
        {"results": [{"asset_id": "a2", "path": "sub-2/b.nwb", "size": 200}], "next": None},
    ])
    result = list_dandiset_assets(client, "000409", "0.240827.1809", max_pages=2)
    assert result["asset_count_seen"] == 2
    assert result["truncated"] is False
    assert "metadata=true" in client.urls[0]
    assert result["operation"] == "asset_metadata_only_no_payload_download"



def test_asset_inventory_can_optionally_include_zarr_metadata():
    client = FakeClient([
        {"results": [{"asset_id": "n1", "path": "session.nwb", "size": 100}], "next": None},
        {"results": [{"asset_id": "z1", "path": "image.zarr", "size": 500}], "next": None},
    ])
    result = list_dandiset_assets(
        client, "000409", "draft", max_pages=1, include_zarr=True
    )
    assert result["asset_count_seen"] == 2
    assert result["pages_read"] == 2
    assert any("zarr=true" in url for url in client.urls)
    assert any("zarr=false" in url for url in client.urls)
    assert next(a for a in result["assets"] if a["asset_id"] == "z1")["zarr"] is True


def test_asset_inventory_rejects_untrusted_pagination():
    client = FakeClient([
        {"results": [], "next": "https://example.com/steal"}
    ])
    with pytest.raises(DandiAPIError):
        list_dandiset_assets(client, "000409", "draft", max_pages=2)


def test_asset_inventory_rejects_invalid_identifiers_and_versions():
    client = FakeClient([])
    with pytest.raises(ValueError):
        list_dandiset_assets(client, "../bad", "draft")
    with pytest.raises(ValueError):
        list_dandiset_assets(client, "000409", "../../secret")
    with pytest.raises(ValueError):
        list_dandiset_assets(client, "000409", "draft", page_size=1001)


def test_budget_plan_selects_only_nwb_under_total_and_per_file_caps():
    assets = [
        {"asset_id": "large", "path": "large.nwb", "size": 900},
        {"asset_id": "small", "path": "small.nwb", "size": 300},
        {"asset_id": "mid", "path": "mid.nwb", "size": 400},
        {"asset_id": "json", "path": "metadata.json", "size": 20},
        {"asset_id": "zarr", "path": "image.zarr", "size": 10, "zarr": True},
        {"asset_id": "unknown", "path": "unknown.nwb"},
    ]
    result = build_download_plan(
        assets,
        max_total_bytes=700,
        max_asset_bytes=500,
        allowed_extensions=(".nwb",),
    )
    assert [item["asset_id"] for item in result["selected_assets"]] == ["small", "mid"]
    assert result["selected_total_bytes"] == 700
    reasons = {item["asset_id"]: item["reason"] for item in result["skipped_assets"]}
    assert reasons["large"] == "asset_exceeds_per_file_budget"
    assert reasons["json"] == "extension_not_allowed"
    assert reasons["zarr"] == "zarr_excluded_by_default"
    assert reasons["unknown"] == "unknown_size"
    assert result["payloads_downloaded"] is False


def test_budget_plan_does_not_emit_download_url_without_provenance():
    result = build_download_plan(
        [{"asset_id": "a", "path": "a.nwb", "size": 1}],
        max_total_bytes=1,
        max_asset_bytes=1,
    )
    assert result["selected_assets"][0]["download_url"] is None


def test_budget_plan_can_include_zarr_only_when_explicit():
    result = build_download_plan(
        [{"asset_id": "z", "path": "image.zarr", "size": 10, "zarr": True}],
        max_total_bytes=10,
        max_asset_bytes=10,
        include_zarr=True,
    )
    assert result["selected_count"] == 1
