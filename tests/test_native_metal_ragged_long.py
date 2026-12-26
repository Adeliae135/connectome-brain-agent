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


def test_full_benchmark_admission_still_requires_original_floor(monkeypatch):
    import sys
    from types import SimpleNamespace
    from evaluation.native_metal_ragged_long import preflight_ragged
    required=planning_ragged(4096)["required_bytes"]
    # Core regression jobs intentionally omit optional psutil; test the
    # exact admission predicate with a controlled fake module.
    psutil=SimpleNamespace(virtual_memory=lambda:SimpleNamespace(available=required-1))
    monkeypatch.setitem(sys.modules,"psutil",psutil)
    monkeypatch.setattr(torch.mps,"recommended_max_memory",lambda:required*2)
    monkeypatch.setattr(torch.mps,"driver_allocated_memory",lambda:0)
    assert not preflight_ragged(4096)["allowed"]
    monkeypatch.setattr(psutil,"virtual_memory",lambda:SimpleNamespace(available=required))
    assert preflight_ragged(4096)["allowed"]


def test_actual_mps_ragged_full_learning(tmp_path):
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps" or not torch.backends.mps.is_available():
        pytest.skip("dedicated actual Metal job required")
    # This is the bounded functional proof, not a complete timed benchmark.
    # Preserve the production benchmark memory admission: the small free
    # GitHub runner can lack its 3GiB floor. Use a separate proof budget with
    # the complete conservative ledger + headroom and no repeated timings.
    from evaluation.native_metal_ragged_long import preflight_ragged
    from evaluation.native_metal_large_sparse import create_sparse_workload,prepare_dictionary,verify_intrinsic_layout
    from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
    from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
    from evaluation.heterogeneous_learning_scaling import _ref
    n=4096
    p=preflight_ragged(n)
    proof_required=sum(p["ledger"].values())+p["extra_headroom_bytes"]
    available=min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])
    assert p["state_allowed"] and available>=proof_required, (available,proof_required)
    # A refused full benchmark must remain refused; don't call run with
    # lowered estimates or substitute this functional proof for speed evidence.
    dev=torch.device("mps")
    cfg,base=create_sparse_workload(n,dev)
    gpu=prepare_gpu_base(base,dev)
    c=prepare_dictionary(cfg)
    verify_intrinsic_layout(c,n)
    final=None
    for k,chunk in CHUNKS.items():
        proof,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,chunk,dev),STEPS,n*STEPS,64,_ref(cfg),c.simulate)
        assert proof["full_checkpoint_parity"]==proof["checkpoint_restore_continuation"]=="passed"
        assert proof["spike_mismatches"]==0 and proof["changed_batch_edges"]>0
        assert proof["compared_spike_positions"]==n*STEPS and proof["compared_analog_positions"]==4*n*STEPS
        assert proof["native_chunks"]==len(chunk_lengths(chunk)) and proof["reference_tiles"]==STEPS//64
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
    del final,sections
