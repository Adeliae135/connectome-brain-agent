"""CPU planning/activity checks for the fixed-weight MPS diagnostic."""
import pytest
from evaluation.metal_fixed_activity_scale import (
    construction_plan, activity_metrics, SIZES, STEPS, CHUNK, DEGREE,
)


@pytest.mark.parametrize("n", SIZES)
def test_scale_comparable(n):
    p=construction_plan(n)
    assert p["neurons"]==n and p["edges"]==n*DEGREE
    assert p["steps"]==STEPS and p["chunk"]==CHUNK==256
    assert p["unified_required_bytes"]==p["host_required_bytes"]+p["device_required_bytes"]


def test_activity_counts_are_actual_integer_denominators():
    a=activity_metrics(4,16,8,3,12)
    assert a["spike_positions"]==32 and a["dense_edge_visits"]==128
    assert a["spike_fraction"]==3/32
    assert a["potential_outgoing_event_fraction"]==12/128
    with pytest.raises(ValueError):
        activity_metrics(4,16,8,33,12)
    with pytest.raises(ValueError):
        activity_metrics(4,16,8,3,129)
    with pytest.raises(TypeError):
        activity_metrics(4,16,8,3.0,12)


@pytest.mark.parametrize("n",[True,65536.0,65537,0])
def test_unchecked_scale_refused(n):
    with pytest.raises(ValueError):
        construction_plan(n)


def test_explicit_refusal_has_no_measured_rows():
    from evaluation.metal_fixed_activity_scale import validate_report, REGIMES
    n=262144
    p=construction_plan(n)
    mem=dict(p,host_available_bytes=p["unified_required_bytes"]-1,
             mps_recommended_bytes=p["unified_required_bytes"]*2,
             mps_driver_allocated_bytes=0,allowed=False)
    # Synthetic test fixture only, never emitted as actual hardware evidence.
    d=dict(kind="metal_fixed_activity_scale_v1",status="complete",
           environment=dict(device_type="mps",mps_available=True),
           condition=dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,degree=DEGREE),
           construction=mem,rows=[],threshold={},
           skipped=[dict(regime=r,reason="insufficient_construction_headroom",memory=mem) for r in REGIMES])
    validate_report(d,n)
    d["skipped"].pop()
    with pytest.raises(AssertionError):
        validate_report(d,n)
