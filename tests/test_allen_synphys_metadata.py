from data.empirical.allen_synphys import discover_database as d
from urllib.error import HTTPError
import pytest


def test_only_stable_canonical_small_release():
    meta={"default_url_path":d.BASE,"databases":[
        {"file":"synphys_r2.0_small.sqlite","schema_version":"22"},
        {"file":"synphys_r2.1_small.sqlite","schema_version":"22"},
        {"file":"synphys_r3.0-pre1_small.sqlite","schema_version":"23"},
        {"file":"synphys_r4.0_full.sqlite","schema_version":"24"}]}
    assert [v["release_version"] for v in d.small_versions(meta)]==["2.1","2.0"]


def test_wrong_host_and_no_access_fallback(monkeypatch):
    with pytest.raises(ValueError,match="unexpected metadata URL"):
        d.safe_url("https://example.com/a",d.HOST)
    meta={"default_url_path":d.BASE,"databases":[
        {"file":"synphys_r2.0_small.sqlite","schema_version":"22"},
        {"file":"synphys_r2.1_small.sqlite","schema_version":"22"}]}
    monkeypatch.setattr(d,"read_manifest",lambda:(meta,"a"*64))
    calls=[]
    def head(pin):
        calls.append(pin["release_version"])
        raise HTTPError(d.BASE,403,"Forbidden",None,None)
    monkeypatch.setattr(d,"head_metadata",head)
    r=d.discover()
    assert calls==["2.1"] and r["http_status"]==403
    assert r["status"]=="published_object_metadata_unavailable"
    assert r["selected_database"] is None and r["database_bytes_downloaded"]==0
