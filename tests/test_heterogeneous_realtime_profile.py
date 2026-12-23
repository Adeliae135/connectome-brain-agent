import pytest
import torch
from evaluation.heterogeneous_realtime_profile import run,bounds


def test_small_chunk_parity_and_realtime_metrics():
    report=run(torch.device("cpu"),sizes=(32,),chunks=(4,16),modes=("fixed","competitive"),runs=1,profile=False)
    assert len(report["results"])==4
    for r in report["results"]:
        assert r["activity"]["dense_edge_visits"]==32*16*16
        assert 0<=r["activity"]["potential_outgoing_event_fraction"]<=1
        assert r["parity"]["spike_mismatches"]==0
        assert r["parity"]["full_trace_and_final_checkpoint"]=="passed"
        assert r["parity"]["restored_continuation"]==("passed" if r["chunk"]<16 else "not_applicable_single_chunk")
        assert r["realtime"]["target_steps_per_second"]==5000
        assert r["realtime"]["steps_per_second"]>0
        assert r["timing"]["median_seconds"]>0


def test_separate_host_profile():
    report=run(torch.device("cpu"),sizes=(32,),chunks=(8,),modes=("fixed",),runs=1,profile=True)
    p=report["results"][0]["instrumentation"]
    assert p["inclusive_host_phase_times"]["_check_static_graph"]["calls"]==4
    assert p["inclusive_host_phase_times"]["_validate_checkpoint"]["calls"]==3
    assert p["operator_profile"]["status"]=="measured_host_only"
    assert p["operator_profile"]["all_operator_calls"]>0


@pytest.mark.parametrize("args",[
    ((65537,),(8,),("fixed",),1),((32,),(3,),("fixed",),1),((32,),(8,),("unknown",),1),
    ((32,),(8,),("fixed",),0),((32,32),(8,),("fixed",),1)
])
def test_bounds(args):
    with pytest.raises(ValueError):
        bounds(*args)
