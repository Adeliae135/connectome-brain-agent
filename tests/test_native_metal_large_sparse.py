import copy
import os
import statistics
from pathlib import Path

import pytest
import torch

from core.learning_execution import prepare_learning_circuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,_check_prepared
from evaluation.native_metal_large_sparse import (N,STEPS,CHUNKS,TILE,FANOUT,dimensions,planning,
    condition_report,create_sparse_workload,validate_report)
from evaluation.native_metal_combined_scale import expected_calls
from evaluation.native_metal_launch_geometry import sample_orders,paired_selection
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_learning_profile import exact_signed


def test_scale_state_limit_unchanged():
    d=dimensions(N)
    assert d["edges"]==2097152 and d["plasticity_elements"]==7602176
    assert d["pending_elements"]==2097152 and d["state_allowed"]
    assert d["plasticity_limit"]==d["pending_limit"]==10_000_000
    dense=dimensions(N,16)
    assert dense["edges"]==4194304 and dense["plasticity_elements"]==13893632
    assert not dense["state_allowed"]
    assert dimensions(N,11)["state_allowed"] and not dimensions(N,12)["state_allowed"]


@pytest.mark.parametrize("n",[4096,N])
def test_planning_conservative(n):
    p=planning(n)
    assert p["ledger"]["native_trace_reserve"]==2*n*max(CHUNKS.values())*17
    assert p["ledger"]["reference_trace_reserve"]==4*n*TILE*17
    assert p["ledger"]["edge_reserve"]==n*FANOUT*256
    assert p["ledger"]["bounded_drive_and_basis_reserve"]==12*n*(max(CHUNKS.values())+1)+16*max(CHUNKS.values())+1024
    assert p["estimate_bytes"]==max(p["floor_bytes"],sum(p["ledger"].values()))
    assert p["required_bytes"]==p["estimate_bytes"]+p["extra_headroom_bytes"]
    assert p["state_allowed"]


@pytest.mark.parametrize("n",[True,0,65536,131072,N+1])
def test_reject_unbounded_dimensions(n):
    with pytest.raises(ValueError):dimensions(n)


def test_default_density_identical_and_new_graph():
    dev=torch.device("cpu")
    a,drive,reward,budget=learning_workload(65,16,dev)
    b,x,z,bb=learning_workload(65,16,dev,edges_per_neuron=16)
    for attr in ("pre_indices","post_indices","weights_nS","is_inhibitory"):
        assert torch.equal(getattr(a.connectivity,attr),getattr(b.connectivity,attr))
    assert a.delay_steps==b.delay_steps and torch.equal(drive,x) and torch.equal(reward,z) and budget==bb
    c,base=create_sparse_workload(4096,dev)
    _,xx,rr,_=learning_workload(4096,27,dev,edges_per_neuron=8)
    y,r=make_chunk(base,0,27,dev)
    assert torch.equal(xx,y) and torch.equal(rr,r) and c.connectivity.edge_count==32768


def test_actual_large_cpu_state():
    if os.environ.get("CONNECTOME_LARGE_SPARSE_CPU_PROOF")!="1":pytest.skip("bounded 262K CPU proof")
    torch.set_num_threads(2)
    cfg,base=create_sparse_workload(N,torch.device("cpu"))
    learner=cfg.learner();state=learner.initial_state(1)
    learner.validate(state,1,0)
    count=sum(getattr(state,k).numel() for k in ("arrival_trace","post_trace","weights_nS","eligibility","spike_history"))
    assert count==dimensions(N)["plasticity_elements"]
    assert base.shape==(1,1,N) and state.weights_nS.numel()==2097152
    assert state.spike_history.numel()==N*4


def _fixture(n):
    # Validator unit-test fixture only, not actual performance evidence.
    plan=planning(n)
    d={"benchmark_kind":"native_metal_large_sparse_v1","status":"complete",
       "environment":{"device_type":"mps","mps_available":True},"condition":condition_report(n),
       "preflight":dict(plan,allowed=True,host_available_bytes=plan["required_bytes"],mps_recommended_bytes=plan["required_bytes"],mps_driver_allocated_bytes=0),
       "basis_bytes":n*8,"native_exact_checkpoint":"passed","threshold":{"native":{"spikes":1,"spike_mismatches":0,"max_abs_voltage_error":0.,"checkpoint":"passed"}},
       "input_exact":{},"parity":{},"timing":{},"native_calls":{},"sample_orders":sample_orders(tuple(CHUNKS))}
    for k,c in CHUNKS.items():
        d["input_exact"][k]={"drive_positions":n*STEPS,"reward_positions":STEPS,"positive":STEPS//16,"negative":STEPS//16,
                            "max_generated_drive_bytes":n*c*4}
        d["parity"][k]={"full_checkpoint_parity":"passed","checkpoint_restore_continuation":"passed",
                        "spike_mismatches":0,"spikes":1,"changed_batch_edges":1,"checkpoint_tensor_bytes":1,
                        "compared_spike_positions":n*STEPS,"compared_analog_positions":4*n*STEPS,
                        "native_chunks":STEPS//c,"reference_tiles":STEPS//TILE,
                        "max_native_trace_bytes":n*c*17,"max_reference_trace_bytes":n*TILE*17,
                        "max_simultaneous_trace_bytes":n*(c+TILE)*17}
        d["native_calls"][k]=expected_calls(STEPS,c,6)
        seconds=[1.]*5 if k=="base" else [.9]*5
        med=statistics.median(seconds)
        d["timing"][k]={"samples_seconds":seconds,"median_seconds":med,"steps_s":STEPS/med,"neuron_steps_s":n*STEPS/med}
    d["paired"],d["selection"]=paired_selection(d["timing"],tuple(CHUNKS))
    return d


def test_report_rejects_incomplete_mismatched_or_overlimit():
    d=_fixture(N);validate_report(d,N)
    for field,key,value in [("condition","edges",4194304),("preflight","plasticity_limit",20000000),
          ("preflight","host_available_bytes",1),("input_exact","base",{}),("parity","long",{}),
          ("native_calls","long",{}),("selection","selected","base")]:
        bad=copy.deepcopy(d);bad[field][key]=value
        with pytest.raises((AssertionError,KeyError)):validate_report(bad,N)


def test_actual_mps_sparse_full_state_and_chunk_continuation():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    circuit=prepare_learning_circuit(cfg,profile="metal-packed")
    ref=prepare_learning_circuit(cfg)
    x,r=make_chunk(base,0,27,dev)
    native=circuit.simulate(x,modulator=r)
    truth=ref.simulate(x,modulator=r);_check_prepared(truth,native,cfg)
    a=circuit.simulate(x[:9],modulator=r[:9])
    b=circuit.simulate(x[9:],initial_state=a.final_state,modulator=r[9:])
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
    restored=HeterogeneousCircuitState.from_sections(a.final_state.to_sections(cfg),cfg,expected_logical_step=9)
    exact_signed(cfg,b,circuit.simulate(x[9:],initial_state=restored,modulator=r[9:]))
    for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        assert torch.equal(torch.cat([getattr(a,field),getattr(b,field)]),getattr(native,field))
    from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
    assert_exact_sections(cpu_sections(b.final_state.to_sections(cfg)),cpu_sections(native.final_state.to_sections(cfg)))
