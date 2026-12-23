"""CSR projection must preserve delays, learning and checkpoint integrity."""
from dataclasses import replace
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.active_csr_recurrent_benchmark import prepared_csr, pattern_drive, run
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity
from test_prepared_heterogeneous_circuit import config, drive


@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("empty", [False,True])
def test_fixed_duplicate_edges_delays_multi_batch(dtype, empty):
    cfg=config(dtype,empty)
    x=drive(dtype)
    # Reference includes duplicate postsynaptic edges, varied delay,
    # inhibitory edges, inactive neurons and two independent batch rows.
    ref=_ref(cfg)(x)
    call=prepared_csr(cfg)
    result=parity(cfg,ref,call,x,None,8)
    assert result["spike_mismatches"]==0
    assert result["restored_continuation"]=="passed"


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("pattern",["silent","sparse_pulses","stress"])
def test_learning_restore_and_mixed_batches(mode,pattern):
    base,original,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,reward,budget,mode)
    x=pattern_drive(original,pattern)
    x=torch.cat((x,torch.zeros_like(x)),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    ref=_ref(cfg)(x,modulator=signal)
    call=prepared_csr(cfg)
    p=parity(cfg,ref,call,x,signal,8)
    assert p["spike_mismatches"]==0 and p["restored_continuation"]=="passed"


def test_csr_order_and_zero_degree():
    order=torch.tensor([1,3,0,2,4])
    ptr=torch.tensor([0,2,2,5,5])
    active=torch.tensor([0,2,3])
    assert PreparedFixedCircuit._active_group_rows(active,order,ptr).tolist()==[0,1,2,3,4]
    assert PreparedFixedCircuit._active_group_rows(torch.tensor([1,3]),order,ptr).numel()==0


def test_invalid_checkpoint_rejected_and_cross_mode():
    cfg=config()
    x=drive()
    a=PreparedFixedCircuit(cfg,projection_mode="active_csr")
    b=PreparedFixedCircuit(cfg)
    first=b.simulate(x[:2])
    csr=a.simulate(x[2:8],initial_state=first.final_state)
    dense=b.simulate(x[2:8],initial_state=first.final_state)
    assert torch.equal(csr.spikes,dense.spikes)
    bad=first.final_state.pending_excitatory_nS.clone()
    bad.fill_(float("nan"))
    with pytest.raises(ValueError,match="finite"):
        a.simulate(x[2:8],initial_state=replace(first.final_state,pending_excitatory_nS=bad))
    with pytest.raises(ValueError,match="projection_mode"):
        PreparedFixedCircuit(cfg,projection_mode="invalid")


def test_small_matched_benchmark():
    r=run(torch.device("cpu"),sizes=(32,),modes=("fixed",),patterns=("silent","sparse_pulses","stress"),chunks=(8,),runs=1)
    assert len(r["rows"])==3
    assert all(x["parity"]["active_csr"]["spike_mismatches"]==0 and x["csr_speedup"]>0 for x in r["rows"])
