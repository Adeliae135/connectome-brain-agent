import copy
import os
import statistics
import pytest
import torch
from evaluation.native_metal_large_stage_profile import (spec,validate_shape,profile_shape,SHAPES,TEST_SHAPES)
from evaluation.native_metal_learning_profile import PROBE,STAGES,expected_probe_counts,event_interval_available


def test_equal_edge_structural_spec():
    a,b=(spec(*s) for s in SHAPES)
    assert a["edges"]==b["edges"]==2097152
    assert a["state_elements"]==6946816 and b["state_elements"]==7602176
    assert a["probe_steps"]==b["probe_steps"]==32


@pytest.mark.parametrize("n,degree",[(True,8),(262144,16),(131072,8),(4096,11)])
def test_reject_unbounded_profile(n,degree):
    with pytest.raises(ValueError):spec(n,degree)


def fixture(n,degree):
    # Unit validator fixture, not actual profile.
    counts=expected_probe_counts();stages={}
    for k in STAGES:
        count=counts[k];v=[[.1]*count for _ in range(3)]
        stages[k]={"calls_per_probe":count,"samples_ms":v,
            "median_interval_sum_ms":statistics.median(map(sum,v)),
            "median_per_call_ms":.1,"instrumented_chunk_ms":[1.]*3}
    return {"condition":spec(n,degree),"independent_reference":"passed","changed_edges":1,
            "max_abs_trace_errors":dict.fromkeys(("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"),0.),
            "probe":{"mode":"mps_event","probe_steps":PROBE,"restored_checkpoint":"passed","exact_output":"passed",
                     "uninstrumented_chunk_ms":[1.]*3,"stages":stages}}


def test_reject_mismatched_stage_probe():
    x=fixture(262144,8);validate_shape(x,262144,8,"mps_event")
    for mutate in (
        lambda d:d["condition"].update(edges=4194304),
        lambda d:d.update(independent_reference="failed"),
        lambda d:d["probe"].update(restored_checkpoint="failed"),
        lambda d:d["probe"]["stages"]["update_edge"].update(calls_per_probe=31),
        lambda d:d["probe"]["stages"]["emit_project"].update(samples_ms=[[1.]]),
        lambda d:d["probe"]["stages"]["apply_budget"].update(median_interval_sum_ms=999),
    ):
        bad=copy.deepcopy(x);mutate(bad)
        with pytest.raises(AssertionError):validate_shape(bad,262144,8,"mps_event")


@pytest.mark.parametrize("n,degree",TEST_SHAPES)
def test_actual_mps_stage_profile(n,degree):
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    supported,_=event_interval_available();mode="mps_event" if supported else "synchronized_wall"
    row=profile_shape(n,degree,mode)
    validate_shape(row,n,degree,mode)


def test_archived_actual_long_horizon_measurement():
    import hashlib
    import json
    from pathlib import Path
    from evaluation.native_metal_large_sparse import validate_report
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for name,digest in {
        "circleci_m4pro_large_long.json":"90838dd36d38cb8bcf0da507da611239d4242650740ab614e0ad120cbd64d65a",
        "circleci_m4pro_large_long_manifest.json":"5d9afe4878cbb8f4a290b513c372bf772e404847820daf3b751d23e5b82e5183",
    }.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    report=json.loads((root/"circleci_m4pro_large_long.json").read_text())
    validate_report(report,262144,True)
    assert report["selection"]["qualified"] and report["selection"]["selected"]=="long"
    manifest=json.loads((root/"circleci_m4pro_large_long_manifest.json").read_text())
    assert manifest["source_head"]=="412c6176b327ed926ad7601eaafbf9821122ee16"
    assert manifest["source_tree"]=="31c3f9fefaf466a5a9ebbe23690658f68fd6fb67"
    assert manifest["circle_build_num"]=="13"
