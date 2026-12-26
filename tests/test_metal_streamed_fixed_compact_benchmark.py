"""The bounded benchmark uses smaller live input/output tiles, not weaker reserves."""
import pytest
from evaluation import metal_streamed_fixed_scale_benchmark as baseline
from evaluation.metal_streamed_fixed_compact_benchmark import (
    N,STEPS,CHUNK,TILE,FLAG_RESERVE,compact_configuration,compact_memory_plan,
)


def test_compact_scope_and_memory_factor_exact():
    original=(baseline.SIZES,baseline.CHUNK,baseline.TILE,baseline.FLAG_RESERVE)
    assert original==((131072,262144),64,32,512)
    slots=6501920
    before=baseline.construction_plan(N,slots)
    after=compact_memory_plan(slots)
    assert before["padded_slots"]==after["padded_slots"]==slots
    assert before["neurons"]==after["neurons"]==N
    assert before["steps"]==after["steps"]==STEPS==512
    assert before["edges"]==after["edges"]==N*16
    assert before["host_required_bytes"]-after["host_required_bytes"]==N*(64-CHUNK)*12
    assert before["device_required_bytes"]-after["device_required_bytes"]==N*(64-CHUNK)*4
    assert before["max_generated_drive_bytes"]-after["max_generated_drive_bytes"]==N*(64-CHUNK)*4
    assert before["flag_reserve_bytes"]-after["flag_reserve_bytes"]==512-FLAG_RESERVE
    for key in ("base_cpu_bytes","group_reserve_bytes","packed_reserve_bytes","intrinsic_reserve_bytes"):
        assert before[key]==after[key]
    assert (baseline.SIZES,baseline.CHUNK,baseline.TILE,baseline.FLAG_RESERVE)==original
    with pytest.raises(RuntimeError,match="test failure"):
        with compact_configuration():
            assert baseline.SIZES==(N,) and baseline.CHUNK==CHUNK==32
            assert baseline.TILE==TILE==16 and baseline.FLAG_RESERVE==FLAG_RESERVE
            raise RuntimeError("test failure")
    assert (baseline.SIZES,baseline.CHUNK,baseline.TILE,baseline.FLAG_RESERVE)==original


def test_refusal_is_not_weakened():
    with pytest.raises(ValueError):
        compact_memory_plan(N*16-1)
    with compact_configuration():
        assert baseline.intrinsic_reserve(N,6501920)==1024*N+8*N*16+68*6501920


def test_isolated_regime_scope_and_restore():
    original=baseline.REGIMES
    for regime in ("sparse","stress"):
        with compact_configuration(regime):
            assert baseline.REGIMES==(regime,)
        assert baseline.REGIMES==original
    with pytest.raises(ValueError,match="unsupported regime"):
        with compact_configuration("unknown"):
            pass
    with pytest.raises(RuntimeError):
        with compact_configuration("stress"):
            raise RuntimeError("restore")
    assert baseline.REGIMES==original


def test_cancelled_evidence_retained_not_complete():
    import hashlib,json
    from pathlib import Path
    from evaluation.metal_streamed_fixed_compact_benchmark import validate_compact_report
    p=Path(__file__).resolve().parents[1]/"evaluation/results/metal_streamed_fixed_compact_262144_partial.json"
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="316078d661bfbdda0c86f97dc1b182beb0f28e9d9c032e83e3e9c3765e89dbd9"
    d=json.loads(raw)
    assert d["status"]=="in_progress" and [r["regime"] for r in d["rows"]]==["sparse"]
    assert d["environment"]["github_run_id"]=="51950732008"
    assert d["environment"]["github_sha"]=="d3628b2ef486f1f9c37e03c04e7a3c036aaf7133"
    with pytest.raises(AssertionError):
        validate_compact_report(d,"sparse")
    # Validate the completed row structurally, not the incomplete run.
    row_only=dict(d,status="complete")
    validate_compact_report(row_only,"sparse")
    with pytest.raises(AssertionError):
        validate_compact_report(row_only)
