"""Offline contract tests for the human-only public pilot."""
import hashlib
from io import BytesIO
import json
from types import SimpleNamespace
import numpy as np
import pytest

from data.empirical.human_patchseq import acquire as hp


@pytest.mark.parametrize("url",["http://api.dandiarchive.org/api","https://evil.example/nwb",
                                "https://user@api.dandiarchive.org/api","https://api.dandiarchive.org:444/api"])
def test_reject_unsafe_urls(url):
    with pytest.raises(ValueError):
        hp._safe_url(url)


def test_predeclared_cohort_bounded_and_unique():
    c=json.loads(hp.COHORT.read_text())
    hp._validate_cohort(c)
    c["assets"][1]["asset_id"]=c["assets"][0]["asset_id"]
    with pytest.raises(ValueError,match="duplicate"):
        hp._validate_cohort(c)


def test_provider_release_and_selection_locked(monkeypatch):
    c=json.loads(hp.COHORT.read_text())
    groups=sorted([f"sub-demo{i}" for i in range(4)],
                  key=lambda g:hashlib.sha256(f"{c['selection_seed']}:{g}".encode()).hexdigest())
    rows=[{"path":f"{g}/file.nwb","asset_id":a["asset_id"],"size":a["bytes"]}
          for g,a in zip(groups,c["assets"])]
    rows += [{"path":f"sub-other{i}/large.nwb","asset_id":f"large{i}","size":hp.MAX_ASSET_BYTES+1}
             for i in range(32)]
    version={"identifier":"DANDI:000288","version":c["version"],"doi":c["doi"],"publishedBy":True,
             "license":[c["license"]],"access":[{"status":"dandi:OpenAccess"}],
             "assetsSummary":{"species":[{"identifier":hp.HUMAN_SPECIES_ID}]}}
    monkeypatch.setattr(hp,"_read_json",lambda url:{"count":36,"next":None,"results":rows}
                        if "/assets/" in url else version)
    assert hp.resolve_release(c) is version
    version["access"]=[{"status":"dandi:EmbargoedAccess"}]
    with pytest.raises(ValueError,match="open access"):
        hp.resolve_release(c)
    version["access"]=[{"status":"dandi:OpenAccess"}]
    version["assetsSummary"]["species"]=[{"identifier":"mouse"}]
    with pytest.raises(ValueError,match="human"):
        hp.resolve_release(c)


class FakeDownload(BytesIO):
    def geturl(self):
        return "https://dandiarchive.s3.amazonaws.com/blobs/example"


def test_hash_pinned_download_and_existing_cache(tmp_path,monkeypatch):
    body=b"fake NWB bytes"
    digest=hashlib.sha256(body).hexdigest()
    asset={"asset_id":"a","bytes":len(body),"sha256":digest}
    metadata={"access":[{"status":"dandi:OpenAccess"}],"contentSize":len(body),
              "digest":{"dandi:sha2-256":digest},"encodingFormat":"application/x-nwb",
              "contentUrl":["https://dandiarchive.s3.amazonaws.com/blobs/example"]}
    monkeypatch.setattr(hp,"_read_json",lambda url:metadata)
    monkeypatch.setattr(hp,"_open",lambda url:FakeDownload(body))
    p=hp.acquire_asset(asset,tmp_path)
    assert p.read_bytes()==body
    assert hp.acquire_asset(asset,tmp_path)==p
    p.write_bytes(b"altered")
    with pytest.raises(ValueError,match="existing NWB"):
        hp.acquire_asset(asset,tmp_path)
    p.unlink()
    monkeypatch.setattr(hp,"_open",lambda url:FakeDownload(body+b"extra"))
    with pytest.raises(ValueError,match="exceeds"):
        hp.acquire_asset(asset,tmp_path)
    assert not list(tmp_path.iterdir())


def pair():
    electrode=object()
    common=dict(sweep_number=4,electrode=electrode,stimulus_description="synthetic",
                rate=1000.,starting_time=1.,offset=0.)
    response=type("CurrentClampSeries",(SimpleNamespace,),{})(**common,
        unit="volts",conversion=.001,data=np.array([-70.,-60.]))
    stimulus=type("CurrentClampStimulusSeries",(SimpleNamespace,),{})(**common,
        unit="amperes",conversion=1e-12,data=np.array([10.,20.]))
    return response,stimulus


def test_paired_si_conversion_and_identity():
    a,b=pair()
    x,y,rate,kind=hp.paired_arrays(a,b)
    np.testing.assert_allclose(x,[-.07,-.06])
    np.testing.assert_allclose(y,[1e-11,2e-11])
    assert rate==1000 and kind=="CurrentClampSeries"


@pytest.mark.parametrize("field,value",[("rate",500.),("unit","pA"),("starting_time",2.),
                                        ("electrode",object()),("sweep_number",5),
                                        ("data",np.array([np.nan,0.])),("conversion",0.)])
def test_reject_corrupt_pair(field,value):
    a,b=pair()
    setattr(b,field,value)
    with pytest.raises(ValueError):
        hp.paired_arrays(a,b)


def test_duplicate_sweep_rejected():
    a,_=pair()
    with pytest.raises(ValueError,match="duplicate"):
        hp._series_by_sweep([a,a])


def test_candidate_pretest_and_holding_current():
    x=np.full(1000,15.)
    x[60:70]=5.
    x[300:750]=115.
    r=hp.square_main_pulse(x,1000)
    assert r["status"]=="candidate"
    assert r["start_sample"]==300 and r["end_sample_exclusive"]==750
    assert r["step_pA"]==100 and r["holding_current_pA"]==15
    assert r["preceding_test_pulses"]==1
    x[300:750]=np.linspace(25,115,450)
    assert hp.square_main_pulse(x,1000)["status"]=="nonflat_step"


def test_reject_multiple_steps_and_post_excursion():
    x=np.zeros(1600)
    x[200:600]=50
    x[800:1200]=100
    assert hp.square_main_pulse(x,1000)["status"]=="not_one_sustained_step"
    x[800:1200]=0
    x[900:920]=-10
    assert hp.square_main_pulse(x,1000)["status"]=="unqualified_secondary_excursions"


def test_early_five_ms_access_test_pulse_is_not_mistaken_for_holding_current():
    x=np.zeros(2000)
    x[5:15]=50
    x[1020:1520]=-90
    r=hp.square_main_pulse(x,1000)
    assert r["status"]=="candidate" and r["start_sample"]==1020
    assert r["step_pA"]==-90 and r["preceding_test_pulses"]==1
