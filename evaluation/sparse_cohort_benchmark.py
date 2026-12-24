"""Sparse-state AdEx circuit: matched spikes and native checkpoints."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch

from evaluation.sparse_cohort_runtime import SparseCohortCircuit, SparseValues
from evaluation.quiescent_cohort_adex import _same_bits
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _sync, _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import activity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=16
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")


def encode_drive(drive,background=50.):
    if drive.ndim!=3 or drive.shape[1]!=1:
        raise ValueError("require dense source time,batch-one,neurons")
    common=drive.new_tensor(background)
    out=[]
    for row in drive[:,0].unbind(0):
        ids=(~_same_bits(row,common)).nonzero(as_tuple=False).flatten()
        out.append(SparseValues(ids,row.index_select(0,ids)))
    return tuple(out)


def dense_stream(circuit,drive,chunk):
    state=None
    spikes=[]
    for offset in range(0,len(drive),chunk):
        trace=circuit.simulate(drive[offset:offset+chunk],initial_state=state)
        state=trace.final_state
        spikes.extend(row[0].nonzero(as_tuple=False).flatten() for row in trace.spikes)
    return tuple(spikes),state


def sparse_stream(circuit,records,chunk,*,debug=False,restore=False):
    state=None
    spikes,counts,edges,debug_steps=[],[],[],[]
    for offset in range(0,len(records),chunk):
        out=circuit.simulate_sparse(records[offset:offset+chunk],initial_state=state,debug=debug)
        state=out.final_state
        spikes.extend(out.spikes)
        counts.extend(out.active_counts)
        edges.extend(out.edge_visits)
        if debug:
            debug_steps.extend(out.debug)
        if restore and offset+chunk<len(records):
            state=HeterogeneousCircuitState.from_sections(
                state.to_sections(circuit._config),circuit._config,expected_logical_step=offset+chunk)
    return tuple(spikes),state,tuple(counts),tuple(edges),tuple(debug_steps)


def check(cfg,reference,spikes,state,debug=None):
    for row,indices in zip(reference.spikes,spikes,strict=True):
        want=row[0].nonzero(as_tuple=False).flatten()
        if not torch.equal(want,indices):
            raise AssertionError("sparse spike ID mismatch")
    _assert_sections(state.to_sections(cfg),reference.final_state.to_sections(cfg),rtol=0,atol=0)
    errors={}
    if debug is not None:
        for i,field in enumerate(FIELDS):
            got=torch.stack([d[i] for d in debug])
            want=getattr(reference,field)
            torch.testing.assert_close(got,want,rtol=0,atol=0)
            errors[field]=float((got-want).abs().max())
    return {"spike_mismatches":0,"full_checkpoint":"exact",
            "debug_trace_errors":errors if debug is not None else None}


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(8,16),runs=4):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (8,16) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=6:
        raise ValueError("invalid runs")
    if device.type not in ("cpu","mps","cuda") or (
            device.type=="mps" and not torch.backends.mps.is_available()) or (
            device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested hardware unavailable")
    report={"benchmark_kind":"sparse_cohort_mailbox_v1","environment":_metadata(device),"rows":[],
            "limitations":[
                "Batch-one fixed weights. Both return identical requested spike IDs/native checkpoint.",
                "Dense reference API internally materializes all traces; sparse-only deliberately does not.",
                "Sparse debug comparison materializes all trace fields for equal observable output.",
                "Sparse drive is encoded from the same dense input once; conversion time separately reported.",
                "Native checkpoint at each chunk still O(N); active sparse state/mailbox only between boundaries.",
                "Counts are actual evaluations and outgoing edges, not total FLOPs or cognition."]}
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32")
        sparse=SparseCohortCircuit(cfg,background_current_pA=50.)
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            ref=_ref(cfg)(drive)
            act=activity(cfg,ref,STEPS)
            _sync(device);begin=time.perf_counter()
            records=encode_drive(drive)
            _sync(device);encode_seconds=time.perf_counter()-begin
            for chunk in chunks:
                a=dense_stream(dense,drive,chunk)
                b=sparse_stream(sparse,records,chunk,debug=True,restore=True)
                checks={"dense":check(cfg,ref,*a),"sparse":check(cfg,ref,b[0],b[1],b[4])}
                counts,edges=b[2:4]
                del a,b
                if len(counts)!=STEPS or any(not 1<=c<=n+sparse.cohorts.cohorts for c in counts):
                    raise AssertionError("bad realized active count")
                if sum(edges)!=act["potential_outgoing_edge_events"]:
                    raise AssertionError("sparse edge visitation does not reflect emitted events")
                fns={"dense":lambda:dense_stream(dense,drive,chunk),
                     "sparse":lambda:sparse_stream(sparse,records,chunk),
                     "sparse_debug":lambda:sparse_stream(sparse,records,chunk,debug=True)}
                times={k:[] for k in fns}
                for rep in range(runs):
                    order=tuple(fns) if rep%2==0 else tuple(reversed(fns))
                    for key in order:
                        _sync(device);start=time.perf_counter()
                        out=fns[key]()
                        _sync(device);elapsed=time.perf_counter()-start
                        del out
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid timing")
                        times[key].append(elapsed)
                measurements={k:{"samples_seconds":t,"median_seconds":statistics.median(t),
                                 "steps_s":STEPS/statistics.median(t)} for k,t in times.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"activity":act,"chunk":chunk,"native_input_encoding_seconds":encode_seconds,
                    "input_override_count":sum(x.ids.numel() for x in records),
                    "evaluated_neuron_counts":counts,"evaluated_fraction":sum(counts)/(n*STEPS),
                    "visited_edges_per_step":edges,"parity":checks,"timing":measurements,
                    "sparse_vs_dense":measurements["sparse"]["steps_s"]/measurements["dense"]["steps_s"],
                    "sparse_debug_vs_dense":measurements["sparse_debug"]["steps_s"]/measurements["dense"]["steps_s"]})
            del ref
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device(a.device))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(report,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
