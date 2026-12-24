import pytest
import torch
from unittest.mock import patch
from evaluation import large_circuit_projection_scaling as s

def test_invalid_scale_fails_before_allocation():
    with pytest.raises(ValueError):
        s.run(torch.device("cpu"),size=262145)

def test_preflight_refuses_without_allocating():
    with patch.object(s,"preflight",return_value={"status":"insufficient_planning_headroom"}),patch.object(s,"learning_workload") as workload:
        r=s.run(torch.device("cpu"),size=262144)
    assert r["status"]=="insufficient_planning_headroom"
    assert r["rows"]==[]
    workload.assert_not_called()

def test_small_actual_full_circuit():
    with patch.object(s,"preflight",return_value={"status":"ready"}):
        r=s.run(torch.device("cpu"),size=128,rules=("fixed",),runs=1)
    assert r["status"]=="measured" and len(r["rows"])==2
    for row in r["rows"]:
        assert row["edges"]==2048
        for v in row["variants"].values():
            assert v["steps_s"]>0
            assert v["parity"]["spike_mismatches"]==0
            assert v["parity"]["restored_continuation"]=="passed"
            assert v["timing"]["host_rss_sampled_peak_bytes"]>=v["timing"]["host_rss_baseline_bytes"]
        assert row["variants"]["dense"]["layout_bytes"]>row["variants"]["fused_active_csr_i32"]["layout_bytes"]

def test_memory_bound_positive():
    r=s.preflight(262144,torch.device("cpu"))
    assert r["host_planning_min_bytes"]==262144*14000
    assert r["host_total_bytes"]>=r["host_available_bytes"]
