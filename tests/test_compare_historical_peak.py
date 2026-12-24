import copy
import pytest
from evaluation import compare_historical_peak as c


def sample(sha,t=1.):
    env={"github_sha":sha,"github_run_id":"same","device_type":"cpu","python":"3.12","pytorch":"2.16",
         "machine":"x64","platform":"linux","logical_cpu_count":4,"torch_num_threads":2}
    config={"seed":5,"steps":16,"dt_ms":.2,"batch":1,"dtype":"float32","edges_per_cell":16,"substeps":2,"runs":3}
    rows=[{"neurons":n,"mode":m,"chunk":ch,"edges":1048576,
           "activity":{"spikes":100},"parity":{"spike_mismatches":0,"full_trace_and_final_checkpoint":"passed",
                 "restored_continuation":"passed" if ch==8 else "not_applicable_single_chunk"},
           "timing":{"samples_seconds":[t,t,t]}} for n,m,ch in c.EXPECTED]
    return {"benchmark_kind":"heterogeneous_realtime_profile_v1","config":config,"environment":env,"results":rows}


def test_counterbalanced_result():
    old=[sample(c.OLD),sample(c.OLD,1.1)]
    new=[sample(c.CURRENT,1.2),sample(c.CURRENT,1.3)]
    x=c.compare(old,new,device="cpu",chip="test")
    assert len(x["rows"])==4
    assert all(r["consistent_regression"] and r["current_over_old"]<1 for r in x["rows"])


@pytest.mark.parametrize("fault",["sha","activity","parity","environment","coverage"])
def test_fail_closed(fault):
    a=[sample(c.OLD),sample(c.OLD)]
    b=[sample(c.CURRENT),sample(c.CURRENT)]
    r=b[0]
    if fault=="sha": r["environment"]["github_sha"]=c.OLD
    if fault=="activity": r["results"][0]["activity"]["spikes"]=99
    if fault=="parity": r["results"][0]["parity"]["spike_mismatches"]=1
    if fault=="environment": r["environment"]["torch_num_threads"]=3
    if fault=="coverage": r["results"].pop()
    with pytest.raises(ValueError):
        c.compare(a,b,device="cpu",chip="test")
