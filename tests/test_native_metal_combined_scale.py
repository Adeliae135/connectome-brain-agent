import os
import pytest
import torch
from evaluation.native_metal_combined_scale import CASES,planning,expected_calls,init_report,measure_case

def test_bounded_scale_plans():
    for n,s,chunks in CASES.values():
        p=planning(n,s,chunks)
        assert p["state_allowed"] and p["required_bytes"]>p["estimate_bytes"]
        for c in chunks:
            assert expected_calls(s,c,6)=={"steps":6*s,"chunks":6*s//c,"last_dispatches":3*c+c//8+1}
    with pytest.raises(ValueError):planning(262144,128,(64,64))
    with pytest.raises(ValueError):planning(65536,128,(128,64))

@pytest.mark.parametrize("chunks",[(16,16),(8,16)])
def test_actual_scale_harness(chunks):
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual named MPS job only")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    n,s=1024,32
    r=init_report("smoke",n,s,chunks)
    measure_case(n,s,chunks,r,lambda:None,repeats=1)
    assert r["status"]=="complete" and r["native_exact_checkpoint"]=="passed"
