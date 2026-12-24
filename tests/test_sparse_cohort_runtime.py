"""Sparse I/O, active neuron state, delayed mailbox, exact restore."""
import pytest
import torch

from dataclasses import replace
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import workload, _assert_sections
from evaluation.sparse_cohort_runtime import SparseCohortCircuit, SparseValues
from evaluation.sparse_cohort_benchmark import encode_drive, check, run


@pytest.fixture(params=["cpu","mps"])
def device(request):
    if request.param=="mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    return torch.device(request.param)


def test_no_events_and_wake_with_delay(device):
    cfg,drive=workload(64,16,device)
    drive.fill_(50.)
    drive[3,0,7]=100000.
    drive[8,0,5]=-100.
    dense=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32")
    sparse=SparseCohortCircuit(cfg)
    ref=dense.simulate(drive)
    out=sparse.simulate_sparse(encode_drive(drive),debug=True)
    check(cfg,ref,out.spikes,out.final_state,out.debug)
    assert out.active_counts[:3]==(5,5,5)
    assert out.active_counts[3]==6
    assert sum(out.edge_visits)>0
    assert max(out.active_counts[4:])>6


def test_autonomous_background_and_recurrent_events(device):
    cfg,drive=workload(32,8,device)
    drive.fill_(100000.)
    ref=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32").simulate(drive)
    out=SparseCohortCircuit(cfg,background_current_pA=100000.).simulate_sparse(
        encode_drive(drive,100000.),debug=True)
    check(cfg,ref,out.spikes,out.final_state,out.debug)
    assert len(out.spikes[0])==32
    assert out.active_counts[0]==5


def test_arbitrary_native_restore(device):
    cfg,drive=workload(64,16,device)
    dense=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32")
    sparse=SparseCohortCircuit(cfg)
    first=dense.simulate(drive[:5]).final_state
    initial=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=5)
    ref=dense.simulate(drive[5:],initial_state=first)
    out=sparse.simulate_sparse(encode_drive(drive[5:]),initial_state=initial,debug=True)
    check(cfg,ref,out.spikes,out.final_state,out.debug)


def test_signed_zero_pending_rejected_without_mutation(device):
    cfg,drive=workload(16,4,device)
    dense=PreparedFixedCircuit(cfg)
    initial=dense.simulate(drive[:1]).final_state
    q=initial.pending_excitatory_nS.clone()
    q[0,0,0]=-0.
    modified=replace(initial,pending_excitatory_nS=q)
    with pytest.raises(ValueError,match="negative-zero"):
        SparseCohortCircuit(cfg).simulate_sparse(encode_drive(drive[1:]),initial_state=modified)
    assert bool(torch.signbit(q[0,0,0]))


@pytest.mark.parametrize("ids,values",[
    ([1,1],[2.,3.]),([3,2],[1.,2.]),([-1],[1.]),([16],[1.]),([1],[float("nan")])
])
def test_invalid_current(device,ids,values):
    cfg,_=workload(16,4,device)
    c=SparseCohortCircuit(cfg)
    record=SparseValues(torch.tensor(ids,device=device,dtype=torch.long),
                        torch.tensor(values,device=device,dtype=torch.float32))
    with pytest.raises(ValueError):
        c.simulate_sparse([record])


def test_benchmark_smoke(device):
    r=run(device,sizes=(64,),chunks=(8,),runs=1)
    assert len(r["rows"])==2
    for row in r["rows"]:
        assert len(row["evaluated_neuron_counts"])==16
        assert row["parity"]["sparse"]["full_checkpoint"]=="exact"
        assert row["parity"]["sparse"]["spike_mismatches"]==0
        assert row["timing"]["sparse"]["steps_s"]>0
