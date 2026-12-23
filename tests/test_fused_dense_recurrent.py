"""Fused group reduction preserves emission-time weights, delays and state."""
from dataclasses import replace
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.active_csr_recurrent_benchmark import prepared_projection, pattern_drive, run
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity
from test_prepared_heterogeneous_circuit import config, drive


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("empty", [False, True])
def test_fixed_duplicate_edges_mixed_delay_batch(dtype, empty):
    cfg=config(dtype,empty)
    x=drive(dtype)
    ref=_ref(cfg)(x)
    fused=prepared_projection(cfg,"fused_dense")
    report=parity(cfg,ref,fused,x,None,8)
    assert report["spike_mismatches"]==0
    assert report["restored_continuation"]=="passed"


@pytest.mark.parametrize("mode", ["pair","reward","competitive"])
@pytest.mark.parametrize("pattern", ["silent","sparse_pulses","stress"])
def test_learning_mixed_batches_checkpoint(mode,pattern):
    base,original,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,reward,budget,mode)
    x=pattern_drive(original,pattern)
    x=torch.cat((x,torch.zeros_like(x)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    ref=_ref(cfg)(x,modulator=signal)
    p=parity(cfg,ref,prepared_projection(cfg,"fused_dense"),x,signal,8)
    assert p["spike_mismatches"]==0 and p["restored_continuation"]=="passed"


def test_flat_reduction_preserves_untouched_ring_slots_and_existing_sums():
    cfg=config()
    p=PreparedFixedCircuit(cfg,projection_mode="fused_dense")
    batch,count=2,3
    shape=cfg.pending_shape(batch)
    # Nonzero existing sums plus signed-zero untouched slots.
    exc=torch.full(shape,-0.,dtype=torch.float64)
    inh=torch.full(shape,-0.,dtype=torch.float64)
    exc[1].fill_(3.)
    inh[3 % shape[0]].fill_(2.)
    a,b=exc.clone(),inh.clone()
    emitted=torch.tensor([[True,False,False],[True,True,False]])
    current=torch.zeros((batch,count),dtype=torch.float64)
    dense=PreparedFixedCircuit(cfg)
    for delay, pol,rows,pre,post,weights in dense._groups:
        out=current.new_zeros((batch,count))
        out.index_add_(1,post,emitted.index_select(1,pre).to(weights.dtype)*weights)
        (b if pol else a)[delay % shape[0]].add_(out)
    p._project_fused_dense(current,emitted,None,0,exc,inh)
    assert torch.equal(exc,a) and torch.equal(inh,b)
    assert torch.equal(torch.signbit(exc),torch.signbit(a))
    assert torch.equal(torch.signbit(inh),torch.signbit(b))
    assert p._fused_index.numel()==cfg.connectivity.edge_count
    assert len(p._fused_groups)<=2*cfg.max_delay


def test_cross_mode_checkpoint_and_invalid_state():
    cfg=config()
    x=drive()
    a=PreparedFixedCircuit(cfg,projection_mode="fused_dense")
    b=PreparedFixedCircuit(cfg)
    first=b.simulate(x[:2])
    fused=a.simulate(x[2:8],initial_state=first.final_state)
    dense=b.simulate(x[2:8],initial_state=first.final_state)
    assert torch.equal(fused.spikes,dense.spikes)
    invalid=first.final_state.pending_inhibitory_nS.clone().fill_(float("inf"))
    with pytest.raises(ValueError,match="finite"):
        a.simulate(x[2:8],initial_state=replace(first.final_state,pending_inhibitory_nS=invalid))


def test_small_matched_fused_benchmark():
    r=run(torch.device("cpu"),sizes=(32,),modes=("fixed",),patterns=("silent","sparse_pulses","stress"),chunks=(8,),runs=1,projection_mode="fused_dense")
    assert len(r["rows"])==3
    assert all(x["parity"]["fused_dense"]["spike_mismatches"]==0 and x["fused_speedup"]>0 for x in r["rows"])
