import copy
import hashlib
import json
import os
import statistics
from pathlib import Path

import pytest
import torch

from core.learning_execution import prepare_learning_circuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,_check_prepared
from evaluation.native_metal_large_sparse import (N,STEPS,CHUNKS,TILE,FANOUT,dimensions,planning,
    condition_report,create_sparse_workload,validate_report,horizon_spec,benchmark_kind,
    intrinsic_layout,prepare_dictionary,verify_intrinsic_layout)
from evaluation.native_metal_combined_scale import expected_calls
from evaluation.native_metal_launch_geometry import sample_orders,paired_selection
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_vector_output import exact_signed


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


def _fixture(n,long_horizon=False,*,extra_long_horizon=False):
    steps,chunks=horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    # Validator unit-test fixture only, not actual performance evidence.
    plan=planning(n,long_horizon,extra_long_horizon=extra_long_horizon)
    d={"benchmark_kind":benchmark_kind(long_horizon,extra_long_horizon=extra_long_horizon),"status":"complete",
       "environment":{"device_type":"mps","mps_available":True},"condition":condition_report(n,long_horizon,extra_long_horizon=extra_long_horizon),
       "preflight":dict(plan,allowed=True,host_available_bytes=plan["required_bytes"],mps_recommended_bytes=plan["required_bytes"],mps_driver_allocated_bytes=0),
       "basis_bytes":n*8,"native_exact_checkpoint":"passed","threshold":{"native":{"spikes":1,"spike_mismatches":0,"max_abs_voltage_error":0.,"checkpoint":"passed"}},
       "input_exact":{},"parity":{},"timing":{},"native_calls":{},"sample_orders":sample_orders(tuple(chunks))}
    if extra_long_horizon:
        d["intrinsic_table"]=intrinsic_layout(n)
        d["threshold"]["native"]["spikes"]={4096:1820,N:116508}[n]
    for k,c in chunks.items():
        d["input_exact"][k]={"drive_positions":n*steps,"reward_positions":steps,"positive":steps//16,"negative":steps//16,
                            "max_generated_drive_bytes":n*c*4}
        d["parity"][k]={"full_checkpoint_parity":"passed","checkpoint_restore_continuation":"passed",
                        "spike_mismatches":0,"spikes":1,"changed_batch_edges":1,"checkpoint_tensor_bytes":1,
                        "compared_spike_positions":n*steps,"compared_analog_positions":4*n*steps,
                        "native_chunks":steps//c,"reference_tiles":steps//TILE,
                        "max_native_trace_bytes":n*c*17,"max_reference_trace_bytes":n*TILE*17,
                        "max_simultaneous_trace_bytes":n*(c+TILE)*17}
        d["native_calls"][k]=expected_calls(steps,c,6)
        seconds=[1.]*5 if k=="base" else [.9]*5
        med=statistics.median(seconds)
        d["timing"][k]={"samples_seconds":seconds,"median_seconds":med,"steps_s":steps/med,"neuron_steps_s":n*steps/med}
    d["paired"],d["selection"]=paired_selection(d["timing"],tuple(chunks))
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


def test_long_horizon_plan_and_schema():
    assert horizon_spec(False)==(512,{"base":128,"long":256})
    assert horizon_spec(True)==(1024,{"base":256,"long":512})
    for n in (4096,N):
        a,b=planning(n),planning(n,True)
        assert a["plasticity_elements"]==b["plasticity_elements"]
        assert a["pending_elements"]==b["pending_elements"]
        assert b["required_bytes"]>=a["required_bytes"]
        assert b["ledger"]["native_trace_reserve"]==2*n*512*17
        assert b["ledger"]["reference_trace_reserve"]==4*n*TILE*17
        assert b["ledger"]["bounded_drive_and_basis_reserve"]==12*n*513+16*512+1024
        d=_fixture(n,True);validate_report(d,n,True)
        with pytest.raises(AssertionError):validate_report(d,n)
        with pytest.raises(AssertionError):validate_report(_fixture(n),n,True)
        bad=copy.deepcopy(d);bad["parity"]["long"]["compared_analog_positions"]//=2
        with pytest.raises(AssertionError):validate_report(bad,n,True)
    with pytest.raises(TypeError):horizon_spec(1)


def test_archived_actual_sparse_measurement():
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for name,digest in {
        "circleci_m4pro_large_sparse.json":"3f80463f48e4e61f114aa026757ddaa24bd261294937c746438497d3702e28a4",
        "circleci_m4pro_large_sparse_manifest.json":"7a889653ff100d8f2bf1c92be3d0d84b7e9d89d9370bf1a2427caa39c7a0abf0",
    }.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    d=json.loads((root/"circleci_m4pro_large_sparse.json").read_text())
    validate_report(d,N)
    assert d["selection"]["qualified"] and d["selection"]["selected"]=="long"
    m=json.loads((root/"circleci_m4pro_large_sparse_manifest.json").read_text())
    assert m["source_head"]=="0ecf7758f65e0d0e41f3ba1edc304c307613f727"
    assert m["source_tree"]=="ab4ac2e1c033e26fb1a6379b243a2b5fd35043ef"
    assert m["circle_build_num"]=="12"


def test_extra_long_horizon_fails_closed_and_keeps_old_decoders():
    assert horizon_spec(extra_long_horizon=True)==(2048,{"base":512,"long":1024})
    with pytest.raises(ValueError):horizon_spec(True,extra_long_horizon=True)
    with pytest.raises(TypeError):horizon_spec(extra_long_horizon=1)
    for n in (4096,N):
        a,b,c=planning(n),planning(n,True),planning(n,extra_long_horizon=True)
        assert a["plasticity_elements"]==b["plasticity_elements"]==c["plasticity_elements"]
        assert a["pending_elements"]==b["pending_elements"]==c["pending_elements"]
        assert a["required_bytes"]<=b["required_bytes"]<=c["required_bytes"]
        assert c["ledger"]["native_trace_reserve"]==2*n*1024*17
        assert c["ledger"]["reference_trace_reserve"]==4*n*TILE*17
        assert c["ledger"]["bounded_drive_and_basis_reserve"]==12*n*1025+16*1024+1024
        assert c["ledger"]["intrinsic_dictionary_and_guard"]==2*(5*40+4*n)
        d=_fixture(n,extra_long_horizon=True);validate_report(d,n,extra_long_horizon=True)
        assert d["condition"]["compact_neuron_parameters"] is True
        bad=copy.deepcopy(d);bad["intrinsic_table"]["unique_rows"]=6
        with pytest.raises(AssertionError):validate_report(bad,n,extra_long_horizon=True)
        bad=copy.deepcopy(d);bad["threshold"]["native"]["spikes"]-=1
        with pytest.raises(AssertionError):validate_report(bad,n,extra_long_horizon=True)
        for flag in (False,True):
            with pytest.raises(AssertionError):validate_report(d,n,flag)
            with pytest.raises(AssertionError):validate_report(_fixture(n,flag),n,extra_long_horizon=True)
        bad=copy.deepcopy(d);bad["parity"]["long"]["compared_spike_positions"]//=2
        with pytest.raises(AssertionError):validate_report(bad,n,extra_long_horizon=True)


def test_actual_mps_dictionary_chunk_continuation():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    c=prepare_dictionary(cfg)
    assert verify_intrinsic_layout(c,4096)==intrinsic_layout(4096)
    x,r=make_chunk(base,0,128,dev)
    native=c.simulate(x,modulator=r)
    ref=prepare_learning_circuit(cfg).simulate(x,modulator=r)
    _check_prepared(ref,native,cfg)
    a=c.simulate(x[:64],modulator=r[:64])
    b=c.simulate(x[64:],initial_state=a.final_state,modulator=r[64:])
    restored=HeterogeneousCircuitState.from_sections(a.final_state.to_sections(cfg),cfg,expected_logical_step=64)
    exact_signed(cfg,b,c.simulate(x[64:],initial_state=restored,modulator=r[64:]))
    for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        assert torch.equal(torch.cat([getattr(a,field),getattr(b,field)]),getattr(native,field))
    assert_exact_sections(cpu_sections(b.final_state.to_sections(cfg)),cpu_sections(native.final_state.to_sections(cfg)))


def test_archived_actual_extra_long_dictionary_measurement():
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for name,digest in {
        "circleci_m4pro_large_xlong_dictionary.json":"bdd1470b830d6f533606bb465a2bb29e88e6f79efdb7f6ae91d1e58433155286",
        "circleci_m4pro_large_xlong_dictionary_manifest.json":"698693bdb04143ec5fc46258644c722115c0f5d3fea927b9f3e3285b55d1bd22",
    }.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    d=json.loads((root/"circleci_m4pro_large_xlong_dictionary.json").read_text())
    validate_report(d,N,extra_long_horizon=True)
    assert d["selection"]["qualified"] and d["selection"]["selected"]=="long"
    m=json.loads((root/"circleci_m4pro_large_xlong_dictionary_manifest.json").read_text())
    assert m["source_head"]=="f1c552ee087bd8bd15e75ad3388a01aa6012248b"
    assert m["source_tree"]=="323ea7d43d69dd614ace2e5a134b40624cbd4589"
    assert m["circle_build_num"]=="17" and m["cpu"]=="Apple M4 Pro (Virtual)"
