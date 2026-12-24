from types import SimpleNamespace
from dataclasses import replace
import pytest
import torch
from core.sparse_connectivity import SparseConnectivity
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.fused_active_projection_benchmark import prepare,layout_bytes,run
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity

def device_for(name):
    if name=="mps" and not torch.backends.mps.is_available(): pytest.skip("actual MPS unavailable")
    return torch.device(name)

@pytest.mark.parametrize("name",["cpu","mps"])
def test_global_selection_duplicates_rings_silence_and_learned(name):
    device=device_for(name)
    cfg,_,_,_=learning_workload(32,16,device)
    g=SparseConnectivity(torch.tensor([0,0,0,1,2,2,3],device=device),
                         torch.tensor([1,1,2,3,3,4,5],device=device),
                         torch.tensor([.25,.5,0.,2.,4.,8.,-0.],device=device),
                         torch.tensor([0,0,0,1,0,0,1],dtype=torch.bool,device=device),32,32)
    cfg=replace(cfg,connectivity=g,delay_steps=(1,1,2,2,1,3,3))
    dense=PreparedFixedCircuit(cfg,projection_mode="fused_dense")
    active=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr")
    emitted=torch.zeros((3,32),dtype=torch.bool,device=device)
    emitted[0,0]=True;emitted[1,1:4]=True
    current=torch.zeros((3,32),device=device)
    for learned in (None,SimpleNamespace(weights_nS=torch.stack((g.weights_nS,g.weights_nS*2,g.weights_nS*3)))):
        for step in (0,2,7):
            # Existing pending conductances must receive same fresh sums.
            exc=torch.ones((4,3,32),device=device)
            inh=torch.ones_like(exc)
            e2,i2=exc.clone(),inh.clone()
            dense._project_fused_dense(current,emitted,learned,step,exc,inh)
            active._project_fused_active(current,emitted,learned,step,e2,i2)
            assert torch.equal(exc,e2) and torch.equal(inh,i2)
    assert active._global_ptr[-1].item()==7

@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("rule",["fixed","pair","reward","competitive"])
def test_complete_multibatch(name,rule):
    device=device_for(name)
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,rule)
    drive=drive.repeat(1,2,1)
    if signal is not None: signal=torch.cat((signal,-signal),dim=1)
    ref=_ref(cfg)(drive,modulator=signal)
    for mode in ("dense","active_csr","fused_active_csr"):
        c,call=prepare(cfg,mode)
        p=parity(cfg,ref,call,drive,signal,8)
        assert p["spike_mismatches"]==0 and p["restored_continuation"]=="passed"
        assert layout_bytes(c)>0

def test_small_sparse_and_stress():
    r=run(torch.device("cpu"),sizes=(128,),rules=("fixed",),runs=1)
    assert len(r["rows"])==2
    assert r["rows"][0]["activity"]["potential_outgoing_event_fraction"]<r["rows"][1]["activity"]["potential_outgoing_event_fraction"]
    for row in r["rows"]:
        assert all(v["parity"]["spike_mismatches"]==0 for v in row["variants"].values())
