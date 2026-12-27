"""Prospective held-out CPU mixed selector full-boundary screen."""
from __future__ import annotations
import argparse
from dataclasses import replace
from hashlib import sha1
from pathlib import Path
import json
import os
import platform
import time
import numpy as np
import torch

from core.adaptive_dynamics import AdExParameters
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from scripts import active_mask_compaction_actual_cpu as old
from scripts import mixed_active_projection_cpu as candidate
from scripts import mixed_active_projection_prereg as prereg
from scripts import mixed_active_projection_workloads as w


def fixture(rule,regime):
    x=w.inputs(regime)
    a={k:torch.tensor(v) for k,v in x.items()}
    g=SparseConnectivity(a["pre"],a["post"],a["weight"],a["inhibitory"],w.N,w.N)
    neurons=HeterogeneousAdExConfiguration(tuple(f"mixed:{i}" for i in range(w.N)),
         tuple(AdExParameters(capacitance_pF=100.+25.*(i%5),leak_conductance_nS=5.+i%5) for i in range(w.N)))
    cfg=HeterogeneousCircuitConfiguration(neurons,g,tuple(int(v) for v in a["delay"]),.2,substeps=2)
    reward=None
    if rule=="competitive":
        incoming=torch.zeros(w.N,dtype=torch.float32).scatter_add_(0,g.post_indices,
                              torch.where(g.is_inhibitory,0.,g.weights_nS))
        cfg=replace(cfg,plasticity_parameters=ThreeFactorSTDPParameters(a_plus=.03,a_minus=.02,
                              tau_eligibility_ms=20.,weight_max=1.),
                    excitatory_budget_nS=float(incoming.max()))
        reward=a["reward"]
    elif rule!="fixed":
        raise ValueError("unknown frozen rule")
    used={"pre":g.pre_indices,"post":g.post_indices,"weight":g.weights_nS,"inhibitory":g.is_inhibitory,
          "delay":torch.tensor(cfg.delay_steps,dtype=torch.int64),"drive":a["drive"],"reward":a["reward"]}
    hashes={k:w.digest(v.detach().cpu().numpy()) for k,v in used.items()}
    expected={k:w.digest(v) for k,v in x.items()}
    if hashes!=expected:raise RuntimeError("actual graph/tensor input changed")
    return cfg,a["drive"],reward,hashes


def prepare(cfg,method):
    if method=="csr":return old.prepare(cfg,False)
    if method=="mask":return old.prepare(cfg,True)
    if method!="mixed":raise ValueError("unknown prepared runtime")
    return (candidate.MixedActiveFixedCircuit(cfg) if cfg.plasticity_parameters is None
            else candidate.MixedActiveLearningCircuit(cfg))


def audit_routes(cfg,ref,mixed,csr):
    # Exact route replay on *actual* chronological reference spikes, outside
    # paired timing. Confirm chosen rows and count with both pinned routes.
    degree=torch.bincount(cfg.connectivity.pre_indices,minlength=cfg.connectivity.n_pre)
    E=cfg.connectivity.edge_count
    rows=[];summary={"none":0,"csr":0,"mask":0}
    for t,step in enumerate(ref.spikes):
        for b,emitted in enumerate(step):
            active=emitted.nonzero(as_tuple=False).flatten()
            count=int(degree.index_select(0,active).sum())
            expect=w.logical_route(active.numel(),count,E)
            actual,route,actual_count=mixed._select_mixed_rows(emitted)
            a=csr._active_group_rows(active,csr._global_order,csr._global_ptr)
            m=emitted.index_select(0,cfg.connectivity.pre_indices).nonzero(as_tuple=False).flatten()
            if not (count==actual_count==actual.numel() and expect==route
                    and torch.equal(a,m) and torch.equal(actual,m)):
                raise AssertionError("actual degree-aware route/canonical order differs")
            summary[route]+=1
            rows.append({"step":t,"batch_row":b,"route":route,"active_sources":active.numel(),
                         "outgoing_events":count,"source_fraction":active.numel()/cfg.connectivity.n_pre,
                         "event_fraction":count/E if E else 0.})
    return {"scope":"untimed exact route replay on actual reference emissions; no pulse/biological assumption",
            "counts":summary,"rows":rows}


def measure_case(rule,regime,index,deadline,row,expected):
    cfg,drive,reward,digests=fixture(rule,regime)
    if digests!=expected["tensor_sha256"]:raise AssertionError("held-out actual input hash mismatch")
    row.update({"status":"budget_incomplete","qualified":False,"raw_triplets":[],
       "neurons":w.N,"edges":w.E,"steps":w.STEPS,"chunk":w.CHUNK,"batch":1,
       "input_tensor_sha256":digests})
    prepared={};prep={}
    for method in ("csr","mask","mixed"):
        prepared[method],prep[method+"_ms"]=old.timed(lambda:prepare(cfg,method))
    row["preparation_ms"]=prep
    ref=simulate_heterogeneous_circuit(cfg,drive,modulator=reward)
    activity=old.observed(cfg,ref);row["actual_activity"]=activity
    if not (activity["spikes"] and activity["E_current_nonzero"] and activity["I_current_nonzero"]):
        raise AssertionError("actual held-out workload activity or E/I delivery vacuous")
    if rule=="competitive" and regime!="sparse_control" and not activity["changed_batch_edges_numeric"]:
        raise AssertionError("actual held-out competitive learning vacuous")
    # Warmed exact full boundary and all actual disk restore paths, before
    # any timing; also prove equal partial-state checkpoint sections.
    split_sections=None
    for method,c in prepared.items():
        full=old.full(c,drive,reward);old.exact(ref,full,cfg)
        resume,first=old.actual_disk_continue(c,cfg,drive,reward)
        old.exact(ref,resume,cfg)
        actual_sections=first.to_sections(cfg)
        if split_sections is None:split_sections=actual_sections
        elif not old.tree_equal(split_sections,actual_sections):
            raise AssertionError("actual split checkpoint state differs")
    routes=audit_routes(cfg,ref,prepared["mixed"],prepared["csr"])
    row["actual_routes"]=routes
    if regime.startswith("mixed_") and not (routes["counts"]["csr"]>0 and routes["counts"]["mask"]>0):
        raise AssertionError("actual representative mixed workload did not exercise both routes")
    mixed=prepared["mixed"]
    row["added_guard_bytes_vs_pure_mask"]=sum(x.numel()*x.element_size() for x in
                              (mixed._mixed_order_guard,mixed._mixed_ptr_guard))
    row["actual_trace_state_restore_bitwise"]=True
    for i in range(w.PAIRS):
        if time.monotonic()>=deadline:break
        order=w.ORDERS[(index+i)%len(w.ORDERS)]
        sample={"order":list(order)};row["raw_triplets"].append(sample)
        for method in order:
            start=time.perf_counter_ns()
            try:result=old.full(prepared[method],drive,reward)
            except Exception:
                sample[method+"_failed_elapsed_ms"]=(time.perf_counter_ns()-start)/1e6
                raise
            sample[method+"_ms"]=(time.perf_counter_ns()-start)/1e6
            old.exact(ref,result,cfg)
        sample["actual_bitwise_parity"]=True
        sample["csr_over_mixed"]=sample["csr_ms"]/sample["mixed_ms"]
        sample["mask_over_mixed"]=sample["mask_ms"]/sample["mixed_ms"]
    if time.monotonic()<deadline:
        gate=prereg.timing_gate(regime,row["raw_triplets"])
        row.update(gate)
        if gate["status"]=="incomplete":row["status"]="budget_incomplete"
    return row


def _blob(path):
    b=Path(path).read_bytes()
    return sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()


def screen():
    start=time.monotonic();deadline=start+w.SOFT_SECONDS
    plan=prereg.load()
    if (candidate.THRESHOLD_DENOMINATOR!=w.THRESHOLD_DENOMINATOR
            or old.STEPS!=w.STEPS or old.CHUNK!=w.CHUNK):
        raise RuntimeError("fixed candidate policy or shared full boundary differs from plan")
    candidate.verify_dependencies();candidate.stable.verify_sources()
    expected={x["case"]:x for x in plan["workloads"]};rows=[]
    with old.controlled_cpu():
        for i,(rule,regime) in enumerate(w.MODES):
            row={"rule":rule,"regime":regime}
            if time.monotonic()>=deadline:
                row.update({"status":"budget_not_run","qualified":False})
            else:
                try:measure_case(rule,regime,i,deadline,row,expected[regime])
                except Exception as e:
                    row.update({"status":"failure","qualified":False,"error_type":type(e).__name__,"error":str(e)})
            rows.append(row)
    failed=sum(x["status"]=="failure" for x in rows)
    complete=all(x["status"]=="complete" for x in rows) and time.monotonic()<deadline
    qualified=complete and all(x["qualified"] for x in rows) and not failed
    return {"schema":"mixed_active_selector_actual_cpu_v1","no_default_promotion":True,
       "scope":"actual small synthetic CPU eager reference/restore/full warmed boundary only",
       "python":platform.python_version(),"numpy":np.__version__,"torch":str(torch.__version__),
       "platform":platform.platform(),"device":"cpu","torch_threads_during_run":1,
       "strict_deterministic_algorithms":True,"reported_checkout_commit":os.environ.get("GITHUB_SHA"),
       "reported_run_id":os.environ.get("GITHUB_RUN_ID"),"prereg_sha256":prereg.SHA256,
       "policy_denominator":candidate.THRESHOLD_DENOMINATOR,"source_blobs":
       {**candidate.stable.SOURCE_BLOBS,**plan["source_blobs"]},
       "candidate_runtime_blob":_blob(candidate.__file__),"runner_blob":_blob(__file__),
       "prereg_loader_blob":_blob(prereg.__file__),"rows":rows,"complete":complete,
       "experimental_gate_qualified":qualified,"failed_cases":failed,
       "elapsed_seconds":time.monotonic()-start,
       "status":"failure_no_qualification" if failed else
                 ("budget_incomplete_no_qualification" if not complete else
                  ("complete_experimental_no_default" if qualified else "complete_negative_stop"))}


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    r=screen()
    args.output.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    if r["failed_cases"]:raise SystemExit(1)

if __name__=="__main__":main()
