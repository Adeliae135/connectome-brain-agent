import os
import pytest
import torch
from evaluation.native_metal_large_sparse import N,planning
from evaluation.native_metal_ragged_long import (
    STEPS,CHUNKS,chunk_lengths,condition_report,planning_ragged,ragged_calls,run,validate_report,
)
from evaluation.native_metal_streamed_drive import make_chunk


def test_ragged_plan_keeps_admission():
    assert STEPS==2560 and CHUNKS=={"base":1024,"long":1280}
    assert chunk_lengths(1024)==(1024,1024,512)
    assert chunk_lengths(1280)==(1280,1280)
    assert ragged_calls(1024,6)=={"steps":15360,"chunks":18,"last_dispatches":1601}
    assert ragged_calls(1280,6)=={"steps":15360,"chunks":12,"last_dispatches":4001}
    report=condition_report(N)
    assert report["chunk_lengths"]=={"base":[1024,1024,512],"long":[1280,1280]}
    assert report["edges"]==2097152 and report["reference_tile"]==64
    before=planning(N,extra_long_horizon=True);after=planning_ragged(N)
    assert all(after["ledger"][k]>=v for k,v in before["ledger"].items())
    assert after["required_bytes"]==19265508752>before["required_bytes"]
    assert after["state_allowed"] and after["plasticity_limit"]==before["plasticity_limit"]
    assert after["pending_limit"]==before["pending_limit"]


@pytest.mark.parametrize("bad",[0,640,2560,1024.0,True])
def test_reject_unchecked_chunk(bad):
    with pytest.raises(ValueError,match="unsupported"):
        chunk_lengths(bad)


def test_every_ragged_input_matches_full_cpu_waveform():
    dev=torch.device("cpu")
    base=torch.arange(128,dtype=torch.float32).reshape(1,1,128)
    drive,signal=make_chunk(base,0,STEPS,dev)
    assert int((signal>0).sum())==int((signal<0).sum())==160
    for chunk in CHUNKS.values():
        start=0
        for size in chunk_lengths(chunk):
            x,r=make_chunk(base,start,size,dev)
            end=start+size
            assert torch.equal(drive[start:end],x)
            assert torch.equal(signal[start:end],r)
            start=end
        assert start==STEPS


def test_actual_mps_ragged_full_learning(tmp_path):
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps" or not torch.backends.mps.is_available():
        pytest.skip("dedicated actual Metal job required")
    import json
    path=tmp_path/"actual.json"
    run(path,4096)
    report=json.loads(path.read_text())
    validate_report(report,4096)
    assert report["parity"]["base"]["native_chunks"]==3
    assert report["parity"]["long"]["native_chunks"]==2
