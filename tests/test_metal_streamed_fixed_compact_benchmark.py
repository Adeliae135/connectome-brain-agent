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
