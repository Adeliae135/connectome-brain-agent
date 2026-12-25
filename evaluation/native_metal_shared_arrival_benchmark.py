"""Matched native Metal shared arrival ablation."""
import argparse
import math
from pathlib import Path
import statistics
import time
import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_learning_long_benchmark import preflight
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=65536
STEPS=256
CHUNK=128
REPEATS=5

@torch.no_grad()
def run(output):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_learning_shared_arrival_v1","environment":_metadata(device),
        "status":"in_progress","condition":{"neurons":N,"edges":N*16,"steps":STEPS,"chunk":CHUNK,
            "learning":"competitive","activity":"stress"},
        "limitations":["Full synthetic FP32 competitive learning, full analog, same chunk and workload.",
            "Exact source/delay grouping and factorable canonical state only; no approximation.",
            "Both use packed edge, single-pass projection, shared post factor, identity budget and target-major layout.",
            "No default promotion."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight(STEPS)
    p=report["preflight"];p["extra_headroom_bytes"]=256*1024**2
    p["allowed"]=p["allowed"] and min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["estimate_bytes"]+p["extra_headroom_bytes"]
    publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("MPS memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(N,STEPS,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==N*16 and cfg.max_delay==4
    report["nonzero_reward_steps"]=int((signal!=0).sum());report["negative_reward_steps"]=int((signal<0).sum())
    assert (report["nonzero_reward_steps"],report["negative_reward_steps"])==(32,16)
    common=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=True)
    methods={"combined":NativeMetalLearningCircuit(cfg,**common),
             "arrival":NativeMetalLearningCircuit(cfg,shared_arrival=True,**common)}
    plain,single=methods.values()
    groups,representatives,present=single._shared_arrival_tensors
    e=cfg.connectivity.edge_count
    dense=representatives.numel()
    extra=sum(t.numel()*t.element_size() for t in single._shared_arrival_tensors)
    report["layout"]={"edge_count":e,"dense_group_count":dense,"used_group_count":int(present.sum()),
        "extra_static_bytes":extra,"extra_guard_bytes":extra,
        "baseline_trace_bytes":4*e,"group_trace_and_decayed_bytes":8*dense}
    assert dense==N*4 and extra==8*e+9*dense
    report["threshold"]=threshold(cfg,methods,device);publish()
    for k,c in methods.items():
        report["current"]={"validation":k};publish()
        report["parity"][k]=_check(cfg,drive,signal,CHUNK,_ref(cfg),c.simulate)
        print("PASSED",k,flush=True);publish()
    assert len({p["spikes"] for p in report["parity"].values()})==1
    assert len({p["changed_batch_edges"] for p in report["parity"].values()})==1
    # Pairwise bit-exact final native state. Independent reference verified above.
    a=_stream(plain.simulate,drive,signal,CHUNK);b=_stream(single.simulate,drive,signal,CHUNK)
    _assert_sections(a.to_sections(cfg),b.to_sections(cfg),rtol=0,atol=0)
    for k in ("arrival_trace","post_trace","weights_nS","spike_history","eligibility"):
        x,y=getattr(a.plasticity,k),getattr(b.plasticity,k)
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    del a,b
    report["native_exact_checkpoint"]="passed"
    before={k:(v.native_steps,v.native_chunk_calls) for k,v in methods.items()}
    for c in methods.values():_stream(c.simulate,drive,signal,CHUNK)
    _sync(device)
    timings={k:[] for k in methods};orders=[]
    for i in range(REPEATS):
        order=tuple(methods) if i%2==0 else tuple(reversed(methods));orders.append(order)
        for k in order:
            _sync(device);start=time.perf_counter()
            result=_stream(methods[k].simulate,drive,signal,CHUNK)
            _sync(device);elapsed=time.perf_counter()-start;del result
            assert elapsed>0 and math.isfinite(elapsed);timings[k].append(elapsed)
    counts={}
    for k,c in methods.items():
        s,h=before[k];counts[k]={"steps":c.native_steps-s,"chunks":c.native_chunk_calls-h,"last_dispatches":c.last_native_dispatches}
        assert counts[k]=={"steps":1536,"chunks":12,"last_dispatches":401}
    timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),
        "neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timings.items()}
    ratios=[p/q for p,q in zip(timings["combined"],timings["arrival"],strict=True)]
    report.update(timing=timing,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),"faster_pairs":sum(x>1 for x in ratios),
        "median_throughput_ratio":timing["arrival"]["steps_s"]/timing["combined"]["steps_s"]},
        sample_orders=orders,native_calls=counts,status="complete")
    report.pop("current",None);publish()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output)
if __name__=="__main__":main()
