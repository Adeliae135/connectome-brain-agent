"""Matched MPS full competitive-learning scale and long-chunk checks."""
import argparse
from pathlib import Path
import math
import statistics
import time

import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

CASES={"scale-65k":(65536,128,(64,64)),
       "scale-131k":(131072,128,(64,64)),
       "long-65k":(65536,512,(128,256))}
GIB=1024**3
MIB=1024**2
STATE_LIMIT=10000000
COMMON=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,
            budget_identity=True,target_major=True,aggregate_edge_validity=True)

def planning(n,steps,chunks):
    # Same native-state accounting and conservative preflight formula
    # as the prior long native Metal benchmark. Add headroom for newer
    # target-major maps, guard clones and private gathers.
    if n<1 or n>131072 or steps<16 or len(chunks)!=2 or any(c<1 or steps%c or c>=steps or c%8 for c in chunks):
        raise ValueError("invalid bounded scale condition")
    e=n*16;state=3*e+5*n
    minimum=3*GIB if steps>256 else 5*GIB//2
    estimate=max(minimum,n*steps*12+n*max(chunks)*17*4+e*256+GIB)
    extra=64*MIB if chunks[0]!=chunks[1] else (256*MIB if n==131072 else 128*MIB)
    return {"native_state_elements":state,"native_state_limit":STATE_LIMIT,"state_allowed":state<=STATE_LIMIT,
            "estimate_bytes":estimate,"extra_headroom_bytes":extra,"required_bytes":estimate+extra}

def preflight(n,steps,chunks):
    # Optional host-memory probe is required only for an actual MPS run.
    import psutil
    p=planning(n,steps,chunks)
    host=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory());used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,mps_driver_allocated_bytes=used,
                allowed=p["state_allowed"] and min(host,recommended-used)>=p["required_bytes"])

def expected_calls(steps,chunk,runs):
    return {"steps":steps*runs,"chunks":steps//chunk*runs,"last_dispatches":3*chunk+chunk//8+1}

@torch.no_grad()
def measure_case(n,steps,chunks,report,publish,*,repeats=5):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report["preflight"]=preflight(n,steps,chunks);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("MPS unified memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(n,steps,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==n*16 and cfg.max_delay==4
    report["nonzero_reward_steps"]=int((signal!=0).sum())
    report["negative_reward_steps"]=int((signal<0).sum())
    assert (report["nonzero_reward_steps"],report["negative_reward_steps"])==(steps//8,steps//16)
    if chunks[0]==chunks[1]:
        names=("combined","block")
        methods={names[0]:NativeMetalLearningCircuit(cfg,**COMMON),
                 names[1]:NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)}
    else:
        names=("short","long")
        native=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
        methods={k:native for k in names}  # no duplicate resident graphs
    chunk_by=dict(zip(names,chunks,strict=True))
    report["chunks"]=chunk_by
    report["threshold"]=threshold(cfg,methods,device);publish()
    for k,c in methods.items():
        report["current"]={"validation":k};publish()
        report["parity"][k]=_check(cfg,drive,signal,chunk_by[k],_ref(cfg),c.simulate)
        publish()
    assert len({p["spikes"] for p in report["parity"].values()})==1
    assert len({p["changed_batch_edges"] for p in report["parity"].values()})==1
    # Canonical state comparison even when chunk boundaries differ.
    a=_stream(methods[names[0]].simulate,drive,signal,chunks[0]);b=_stream(methods[names[1]].simulate,drive,signal,chunks[1])
    _assert_sections(a.to_sections(cfg),b.to_sections(cfg),rtol=0,atol=0)
    for k in ("arrival_trace","post_trace","weights_nS","spike_history","eligibility"):
        x,y=getattr(a.plasticity,k),getattr(b.plasticity,k)
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    del a,b
    report["native_exact_checkpoint"]="passed"
    counts={k:{"steps":0,"chunks":0,"last_dispatches":0} for k in names}
    def execute(k):
        c=methods[k];before=(c.native_steps,c.native_chunk_calls)
        result=_stream(c.simulate,drive,signal,chunk_by[k])
        _sync(device)
        dc={"steps":c.native_steps-before[0],"chunks":c.native_chunk_calls-before[1],"last_dispatches":c.last_native_dispatches}
        assert dc==expected_calls(steps,chunk_by[k],1)
        counts[k]["steps"]+=dc["steps"];counts[k]["chunks"]+=dc["chunks"];counts[k]["last_dispatches"]=dc["last_dispatches"]
        del result
    for k in names:execute(k)
    timing={k:[] for k in names};orders=[]
    for i in range(repeats):
        order=names if i%2==0 else names[::-1]
        orders.append(order)
        for k in order:
            _sync(device);start=time.perf_counter()
            execute(k)
            elapsed=time.perf_counter()-start
            assert elapsed>0 and math.isfinite(elapsed)
            timing[k].append(elapsed)
    assert counts=={k:expected_calls(steps,chunk_by[k],repeats+1) for k in names}
    rates={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":steps/statistics.median(v),
              "neuron_steps_s":n*steps/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing[names[0]],timing[names[1]],strict=True)]
    report.update(timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(r>1 for r in ratios),"median_throughput_ratio":rates[names[1]]["steps_s"]/rates[names[0]]["steps_s"]},
        native_calls=counts,sample_orders=orders,status="complete")
    report.pop("current",None);publish()

def init_report(case,n,steps,chunks):
    return {"benchmark_kind":"native_metal_combined_scale_v1","case":case,"environment":_metadata(torch.device("mps")),
            "status":"in_progress","condition":{"neurons":n,"edges":n*16,"steps":steps,"learning":"competitive","activity":"stress"},
            "limitations":["Synthetic FP32 full recurrent learning; no language, cognition or biological claim.",
              "Separate runners may vary; compare paired throughput only within a case; scale ratios cross-run.",
              "Scale cases use matched horizon/chunk; long case reuses one circuit for both chunks.",
              "All runtime validity checks retained, no default change or state-limit relaxation."],"parity":{}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--case",choices=CASES,required=True);p.add_argument("--output",required=True,type=Path)
    args=p.parse_args();torch.set_num_threads(2);args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    n,s,chunks=CASES[args.case];report=init_report(args.case,n,s,chunks)
    measure_case(n,s,chunks,report,lambda:write_report(args.output,report))
if __name__=="__main__":main()
