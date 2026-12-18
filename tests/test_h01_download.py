import base64
import hashlib
import io
import json
from urllib.parse import urlparse, parse_qs

import pytest

from data.microconnectome.h01_download import (
    DownloadError, download_h01_dataset, download_object, iter_gcs_objects,
)


class FakeResponse:
    def __init__(self, body, status=200):
        self.body = body
        self.status = status
        self.position = 0

    def read(self, size=-1):
        if size < 0:
            size = len(self.body) - self.position
        chunk = self.body[self.position:self.position + size]
        self.position += len(chunk)
        return chunk

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_listing_follows_all_pages():
    payloads = [
        {"items": [{"name": "prefix/a", "size": "3"}], "nextPageToken": "next"},
        {"items": [{"name": "prefix/b", "size": "4"}]},
    ]
    urls = []

    def opener(request, timeout=60):
        urls.append(request.full_url)
        return FakeResponse(json.dumps(payloads.pop(0)).encode())

    items = list(iter_gcs_objects(prefix="prefix/", opener=opener))
    assert [x["name"] for x in items] == ["prefix/a", "prefix/b"]
    assert "pageToken=next" in urls[1]


def test_download_verifies_md5_and_writes_sha256(tmp_path):
    content = b"small-avro-shard"
    md5 = base64.b64encode(hashlib.md5(content).digest()).decode()

    def opener(request, timeout=60):
        assert "alt=media" in request.full_url
        return FakeResponse(content)

    item = {"name": "prefix/shard.avro", "size": str(len(content)), "md5Hash": md5}
    result = download_object(item, tmp_path / "shard.avro", prefix="prefix/" if False else None,
                             opener=opener) if False else download_object(item, tmp_path / "shard.avro", opener=opener)
    assert result["status"] == "downloaded"
    assert result["sha256"] == hashlib.sha256(content).hexdigest()
    assert (tmp_path / "shard.avro").read_bytes() == content


def test_download_rejects_size_mismatch(tmp_path):
    def opener(request, timeout=60):
        return FakeResponse(b"bad")
    item = {"name": "prefix/shard", "size": "10"}
    with pytest.raises(DownloadError, match="Size mismatch"):
        download_object(item, tmp_path / "shard", retries=0, opener=opener)


def test_dataset_download_defaults_to_one_shard_and_dry_run(tmp_path):
    def opener(request, timeout=60):
        return FakeResponse(json.dumps({"items": [
            {"name": "prefix/a", "size": "10"},
            {"name": "prefix/b", "size": "20"},
        ]}).encode())
    result = download_h01_dataset(tmp_path, prefix="prefix/", dry_run=True,
                                  opener=opener)
    assert result["object_count"] == 1
    assert result["objects"][0]["status"] == "planned"
    assert not tmp_path.exists()


def test_dataset_download_enforces_total_size_limit(tmp_path):
    def opener(request, timeout=60):
        return FakeResponse(json.dumps({"items": [
            {"name": "prefix/a", "size": str(2 * 1024 * 1024)},
        ]}).encode())
    with pytest.raises(DownloadError, match="exceeding"):
        download_h01_dataset(tmp_path, prefix="prefix/", max_shards=None,
                             max_download_mb=1, opener=opener)
