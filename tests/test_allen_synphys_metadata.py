from data.empirical.allen_synphys import discover_database as d
import pytest


def row(key,size):
    return {"key":key,"bytes":size,"etag": '"'+("a"*32)+'"',
            "last_modified":"2022-03-24T00:00:00.000Z"}


def test_small_only_latest_bounded_release():
    rows=[row("synphys_r1.0_2019-08-29_small.sqlite",40),
          row("database/synphys_r2.0_small.sqlite",100),
          row("synphys_r3.0_small.sqlite",d.MAX_DATABASE_BYTES+1),
          row("synphys_r4.0_full.sqlite",10)]
    versions,pin=d.select(rows)
    assert len(versions)==3 and versions[0]["release_version"]=="3.0"
    assert pin["release_version"]=="2.0" and pin["bytes"]==100


def test_untrusted_path_and_no_full_fallback():
    assert d.select([row("synphys_r2.0_full.sqlite",20)])==([],None)
    with pytest.raises(ValueError,match="invalid database"):
        d.select([row("../synphys_r2.0_small.sqlite",10)])
    with pytest.raises(ValueError,match="unexpected public S3"):
        d.safe_url("https://example.com/synphys_r2.0_small.sqlite")
