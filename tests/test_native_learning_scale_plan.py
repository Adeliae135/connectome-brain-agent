"""Bounded planning keeps existing learner capacity rather than increasing it."""
import pytest
from evaluation.native_learning_scale_plan import conditions,planning_bytes,SIZES,STEPS,CHUNKS,REPEATS


def test_learning_scale_exact_matrix_and_limits():
    assert len(conditions())==4 and REPEATS==5
    assert set((c["neurons"],c["chunk"]) for c in conditions())=={(n,k) for n in SIZES for k in CHUNKS}
    for n in SIZES:
        a=planning_bytes(n,STEPS,16,n*16,4)
        b=planning_bytes(n,STEPS,64,n*16,4)
        assert a["native_state_elements"]==b["native_state_elements"]==53*n
        assert a["native_state_limit"]==10_000_000 and a["state_allowed"]
        assert b["host_estimate_bytes"]>a["host_estimate_bytes"] and b["device_estimate_bytes"]>a["device_estimate_bytes"]


@pytest.mark.parametrize("args",[(262144,128,64,4194304,4),(65536,32,16,1048576,4),(65536,128,128,1048576,4)])
def test_learning_scale_rejects_unplanned_conditions(args):
    with pytest.raises(ValueError,match="outside bounded"):
        planning_bytes(*args)
