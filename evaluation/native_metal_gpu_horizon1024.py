"""65K full MPS 1024-step learning with exact streamed GPU input only."""
import argparse
import gc
import math
from pathlib import Path
import statistics
import time
import torch
from evaluation.native_metal_combined_scale import expected_calls,COMMON
from evaluation.native_metal_tiled_horizon import planning_tiled
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_learning_benchmark import condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata
N=65536;STEPS=1024;CHUNKS=(256,512);TILE=64

def planning_gpu_streamed(n,steps,chunks,tile):
    old=planning_tiled(n,steps,chunks,tile)
    ledger=dict(old["ledger"])
    # Exact generated chunks proven in #457/#458. This path never allocates
    # full-horizon drive. Retain 12 B/current-chunk position for up to three
    # FP32 copies during independent CPU/GPU input verification, plus 12 B
    # per basis position and small reward/shape buffers. Keep every other
    # reserve, floor, headroom, and state cap from the tiled ledger.
    del ledger["full_drive_reserve"]
    ledger["bounded_drive_and_basis_reserve"]=12*n*(max(chunks)+1)+16*max(chunks)+1024
    estimate=max(old["floor_bytes"],sum(ledger.values()))
    return {k:v for k,v in old.items() if k not in ("ledger","estimate_bytes","required_bytes")} | {
        "full_drive_tiled_required_bytes":old["required_bytes"],"ledger":ledger,
        "estimate_bytes":estimate,"required_bytes":estimate+old["extra_headroom_bytes"]}

def preflight_gpu_streamed(n,steps,chunks,tile):
    import psutil
    p=planning_gpu_streamed(n,steps,chunks,tile)
    host=int(psutil.virtual_memory().available);recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,mps_driver_allocated_bytes=used,
                allowed=p["state_allowed"] and min(host,recommended-used)>=p["required_bytes"])

@torch.no_grad()
def run(output):
    import psutil
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_gpu_horizon1024_v1","environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"chunks":{"short":256,"long":512},"reference_tile":TILE,"learning":"competitive"},
        "limitations":["Only exact synthetic GPU-generated inputs, full independent tiled reference and all native analog/spike outputs.",
                       "Streamed-specific reserve includes three current-drive copies for input parity, basis and rewards; old full-drive estimate and safety floor retained.",
                       "Boundary memory samples not peak; no generalized workload or default claim."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_gpu_streamed(N,STEPS,CHUNKS,TILE);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("GPU streamed memory preflight blocked")
    cfg,base,budget=create_streamed_workload(N,dev)
    cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    assert cfg.connectivity.edge_count==N*16 and cfg.max_delay==4
    names=("short","long");chunk_by=dict(zip(names,CHUNKS,strict=True))
    for k in names:
        count=reward_count=positive=negative=0
        for end,current,r in gpu_chunks(gpu,STEPS,chunk_by[k],dev):
            expected,s=make_chunk(base,end-current.shape[0],current.shape[0],dev)
            assert torch.equal(current,expected) and torch.equal(r,s)
            count+=current.numel();reward_count+=r.numel();positive+=int((r>0).sum());negative+=int((r<0).sum())
            del current,r,expected,s
        assert (count,reward_count,positive,negative)==(N*STEPS,STEPS,64,64)
        report.setdefault("input_exact",{})[k]={"drive_positions":count,"reward_positions":reward_count,
            "positive":positive,"negative":negative,"max_generated_drive_bytes":N*chunk_by[k]*4}
    report["basis_bytes"]=base.numel()*base.element_size()+gpu.numel()*gpu.element_size()
    assert report["basis_bytes"]==524288
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    proc=psutil.Process();final=None
    for k in names:
        gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
        samples=[]
        def sample():
            _sync(dev);samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                                       "mps_driver":torch.mps.driver_allocated_memory()})
        sample()
        p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,chunk_by[k],dev),STEPS,N*STEPS,TILE,_ref(cfg),c.simulate,sample)
        sample()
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
        state=stream_generated(c.simulate,gpu_chunks(gpu,STEPS,chunk_by[k],dev));_sync(dev)
        dc=dict(steps=c.native_steps-before[0],chunks=c.native_chunk_calls-before[1],last_dispatches=c.last_native_dispatches)
        assert dc==expected_calls(STEPS,chunk_by[k],1)
        counts[k]["steps"]+=dc["steps"];counts[k]["chunks"]+=dc["chunks"];counts[k]["last_dispatches"]=dc["last_dispatches"];del state
    for k in names:execute(k)
    timing={k:[] for k in names};orders=[]
    for i in range(5):
        order=names if i%2==0 else names[::-1];orders.append(order)
        for k in order:
            _sync(dev);start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;timing[k].append(elapsed)
    assert counts=={k:expected_calls(STEPS,chunk_by[k],6) for k in names}
    rates={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),
              "neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing["short"],timing["long"],strict=True)]
    report.update(status="complete",timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(v>1 for v in ratios),"median_throughput_ratio":rates["long"]["steps_s"]/rates["short"]["steps_s"]},
        native_calls=counts,sample_orders=orders);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output)
if __name__=="__main__":main()
