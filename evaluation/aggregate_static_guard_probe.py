"""Isolated exact static-graph guard aggregation in prepared fixed circuits."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_stream
from evaluation.heterogeneous_realtime_profile import activity,parity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

NAMES=("pre_indices","post_indices","weights_nS","is_inhibitory")
STEPS=16


class AggregatedGuardFixedCircuit(PreparedFixedCircuit):
    """Only the host decision changes; no preparation/dynamics/guard removal."""
    def _check_static_graph(self):
        if self._config is not self._bound_config:
            raise ValueError("prepared static configuration changed; reprepare circuit")
        graph=self._config.connectivity
        if (graph.n_pre,graph.n_post)!=self._bound_dimensions:
            raise ValueError("prepared static graph changed; reprepare circuit")
        values=[]
        for name,original in zip(NAMES,self._graph_guard,strict=True):
            value=getattr(graph,name)
            if (value.shape!=original.shape or value.dtype!=original.dtype or value.device!=original.device):
                raise ValueError("prepared static graph changed; reprepare circuit")
            values.append((value,original))
        # Same exact equality and signed-zero checks, device scalar only.
        predicates=[(value==original).all() for value,original in values]
        predicates.append((torch.signbit(graph.weights_nS)==self._weight_sign_guard).all())
        if not bool(torch.stack(predicates).all()):
            raise ValueError("prepared static graph changed; reprepare circuit")


def timed_pair(a,b,drive,chunk,runs):
    device=drive.device
    results={"native":[],"aggregate":[]}
    funcs={"native":a,"aggregate":b}
    for rep in range(runs):
        # Alternate order within pair to reduce thermal/dispatch drift.
        order=("native","aggregate") if rep%2==0 else ("aggregate","native")
        for mode in order:
            _sync(device);start=time.perf_counter()
            final=_stream(funcs[mode],drive,None,chunk)
            _sync(device)
            elapsed=time.perf_counter()-start
            del final
            if not math.isfinite(elapsed) or elapsed<=0: raise AssertionError("invalid measured timing")
            results[mode].append(elapsed)
    return {k:{"samples_seconds":v,"median_seconds":statistics.median(v),
               "steps_s":STEPS/statistics.median(v)} for k,v in results.items()}


def guard_profile(circuit,device,runs=8):
    # Separate isolated guard latency and host-returning operator counts,
    # not full circuit timing or GPU kernel attribution.
    _sync(device);start=time.perf_counter()
    for _ in range(runs): circuit._check_static_graph()
    _sync(device)
    elapsed=time.perf_counter()-start
    report={"seconds_per_guard":elapsed/runs,"host_operator_status":"unavailable"}
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            circuit._check_static_graph()
            _sync(device)
        counts={x.key:x.count for x in prof.key_averages()}
        report.update(host_operator_status="measured_host_only",
                      aten_equal=counts.get("aten::equal",0),aten_item=counts.get("aten::item",0),
                      aten_local_scalar_dense=counts.get("aten::_local_scalar_dense",0))
    except (RuntimeError,NotImplementedError):
        pass
    return report


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(8,16),activities=("sparse","stress"),runs=6):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid bounded sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(x not in (8,16) for x in chunks):
        raise ValueError("invalid chunks")
    if not activities or len(set(activities))!=len(activities) or any(x not in ("sparse","stress") for x in activities):
        raise ValueError("invalid activity")
    if type(runs) is not int or not 1<=runs<=6: raise ValueError("invalid runs")
    if device.type not in ("cpu","mps") or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unavailable; no fallback")
    report={"benchmark_kind":"aggregate_static_guard_probe_v1","environment":_metadata(device),"rows":[],
            "limitations":["Synthetic fixed eager dense full trace, not cognitive/biological performance.",
                           "Only exact static graph predicate aggregation; original metadata/value/sign checks retained.",
                           "Counterbalanced paired warm runs; separate guard timing/operator counts are not GPU kernel times.",
                           "No production code or default change until measured benefit and integrity verified."]}
    for n in sizes:
        base,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(base,reward,budget,"fixed")
        a=PreparedFixedCircuit(cfg)
        b=AggregatedGuardFixedCircuit(cfg)
        def adapt(c):
            def call(current,*,initial_state=None,modulator=None):
                return c.simulate(current,initial_state=initial_state)
            return call
        ac,bc=adapt(a),adapt(b)
        profiles={k:guard_profile(c,device) for k,c in (("native",a),("aggregate",b))}
        for regime in activities:
            drive=sparse_drive(stress) if regime=="sparse" else stress
            reference=_ref(cfg)(drive,modulator=None)
            act=activity(cfg,reference,STEPS)
            checks={chunk:{"native":parity(cfg,reference,ac,drive,None,chunk),
                           "aggregate":parity(cfg,reference,bc,drive,None,chunk)} for chunk in chunks}
            del reference
            for chunk in chunks:
                timed=timed_pair(ac,bc,drive,chunk,runs)
                ratios=[x/y for x,y in zip(timed["native"]["samples_seconds"],timed["aggregate"]["samples_seconds"],strict=True)]
                report["rows"].append({"neurons":n,"edges":n*16,"activity_regime":regime,"activity":act,
                        "chunk":chunk,"guard_profile":profiles,"parity":checks[chunk],"timing":timed,
                        "paired_speed_ratios":ratios,"aggregate_vs_native":timed["aggregate"]["steps_s"]/timed["native"]["steps_s"]})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    r=run(torch.device(a.device))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
