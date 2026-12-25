"""65K 768-step full learning, bounded tiled reference and 192/384 chunks."""
import argparse
import gc
import math
from pathlib import Path
import statistics
import time
import torch
from evaluation.native_metal_combined_scale import planning,expected_calls,COMMON,GIB,MIB,STATE_LIMIT
from evaluation.native_metal_tiled_validation import check_tiled,cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_scaling import _ref,_stream
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=65536;STEPS=768;CHUNKS=(192,384);TILE=64
def planning_tiled(n,steps,chunks,tile):
    old=planning(n,steps,chunks)
    if type(tile) is not int or tile<1 or any(c%tile for c in chunks):
        raise ValueError("reference tile must divide both native chunks")
    # #455 verified exact tiled reference: one native output retained, one
    # smaller reference output. Reserve two complete native trace copies
    # and four complete reference tiles for transient comparison/stacking.
    # Retain the prior full-drive, topology and 1 GiB reserves and minimum.
    # This is a tiled-path-specific estimate; never used for full-ref checks.
    copies={"full_drive_reserve":n*steps*12,"native_trace_reserve":2*n*max(chunks)*17,
        "reference_trace_reserve":4*n*tile*17,"edge_reserve":n*16*256,"fixed_reserve":GIB}
    floor=3*GIB if steps>256 else 5*GIB//2
    estimate=max(floor,sum(copies.values()))
    return {"old_required_bytes":old["required_bytes"],"native_state_elements":old["native_state_elements"],
        "native_state_limit":STATE_LIMIT,"state_allowed":old["state_allowed"],"ledger":copies,"floor_bytes":floor,
        "estimate_bytes":estimate,"extra_headroom_bytes":old["extra_headroom_bytes"],
        "required_bytes":estimate+old["extra_headroom_bytes"]}

def preflight_tiled(n,steps,chunks,tile):
    import psutil
    p=planning_tiled(n,steps,chunks,tile)
    host=int(psutil.virtual_memory().available);recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,mps_driver_allocated_bytes=used,
                allowed=p["state_allowed"] and min(host,recommended-used)>=p["required_bytes"])

@torch.no_grad()
def run(output):
    import psutil
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_tiled_horizon_v1","environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"chunks":{"short":CHUNKS[0],"long":CHUNKS[1]},"reference_tile":TILE,"learning":"competitive"},
        "limitations":["Full native FP32 learning; all traces retained and compared to tiled independent reference.",
                       "Tiled memory ledger reserves two full native traces and four reference tiles; prior state limit, floor, headroom and nontrace reserves retained.",
                       "Boundary memory samples are not true peaks; no wider admission or default change."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_tiled(N,STEPS,CHUNKS,TILE);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("tiled memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(N,STEPS,dev);cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==N*16 and cfg.max_delay==4
    report["reward_steps"]=[int((signal!=0).sum()),int((signal<0).sum())]
    assert report["reward_steps"]==[96,48]
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    proc=psutil.Process();names=("short","long");chunk_by=dict(zip(names,CHUNKS,strict=True))
    final=None
    for k in names:
        gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
        samples=[]
        def sample():
            _sync(dev)
            samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                            "mps_driver":torch.mps.driver_allocated_memory()})
        sample()
        p,state=check_tiled(cfg,drive,signal,chunk_by[k],TILE,_ref(cfg),c.simulate,sample)
        sample()
        # Retain separate memory diagnostics; no memory probes during timing.
        p["sampled_memory"]={"samples":len(samples),"baseline_bytes":samples[0],
            "boundary_peak_bytes":{x:max(s[x] for s in samples) for x in samples[0]}}
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        report["parity"][k]=p;publish()
    del final,sections
    a,b=report["parity"].values()
    for key in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"):
        assert a[key]==b[key]
    report["native_exact_checkpoint"]="passed";publish()
    counts={k:dict(steps=0,chunks=0,last_dispatches=0) for k in names}
    def execute(k):
        before=(c.native_steps,c.native_chunk_calls)
        state=_stream(c.simulate,drive,signal,chunk_by[k]);_sync(dev)
        dc=dict(steps=c.native_steps-before[0],chunks=c.native_chunk_calls-before[1],last_dispatches=c.last_native_dispatches)
        assert dc==expected_calls(STEPS,chunk_by[k],1)
        counts[k]["steps"]+=dc["steps"];counts[k]["chunks"]+=dc["chunks"];counts[k]["last_dispatches"]=dc["last_dispatches"]
        del state
    for k in names:execute(k)
    timing={k:[] for k in names};orders=[]
    for i in range(5):
        order=names if i%2==0 else names[::-1];orders.append(order)
        for k in order:
            _sync(dev);start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0
            timing[k].append(elapsed)
    assert counts=={k:expected_calls(STEPS,chunk_by[k],6) for k in names}
    rates={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),"neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing["short"],timing["long"],strict=True)]
    report.update(status="complete",timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(v>1 for v in ratios),"median_throughput_ratio":rates["long"]["steps_s"]/rates["short"]["steps_s"]},
        native_calls=counts,sample_orders=orders);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output)
if __name__=="__main__":main()
