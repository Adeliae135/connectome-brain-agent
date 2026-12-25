"""Matched packed projection word in bounded 65K or 131K Metal learning."""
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
from evaluation.native_metal_gpu_horizon1024 import planning_gpu_streamed
from evaluation.matched_neural_step_benchmark import _metadata
N=65536;STEPS=1024;CHUNK=512;TILE=64

def planning_projection_word(chunk,neurons=N):
    if type(neurons) is not int or neurons not in (N,2*N):raise ValueError("unsupported matched scale")
    if chunk not in (256,512):raise ValueError("unsupported matched chunk")
    p=planning_gpu_streamed(neurons,STEPS,(chunk,chunk),TILE)
    # Two prepared static circuit layouts reside simultaneously. Keep all
    # previous reserves and add 128 MiB for the additional private layout.
    p["ledger"]["second_static_layout_reserve"]=128*1024**2*(neurons//N)
    p["estimate_bytes"]=max(p["floor_bytes"],sum(p["ledger"].values()))
    p["required_bytes"]=p["estimate_bytes"]+p["extra_headroom_bytes"]
    return p

def preflight_projection_word(chunk,neurons=N):
    import psutil
    p=planning_projection_word(chunk,neurons)
    host=int(psutil.virtual_memory().available);recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,mps_driver_allocated_bytes=used,
                allowed=p["state_allowed"] and min(host,recommended-used)>=p["required_bytes"])

@torch.no_grad()
def run(output,chunk=CHUNK,neurons=N):
    n=neurons
    import psutil
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_projection_word_v1","environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":n,"edges":n*16,"steps":STEPS,"chunk":chunk,"reference_tile":TILE,"learning":"competitive"},
        "limitations":["Same exact synthetic GPU-generated input, same horizon/chunk, full independent tiled reference and all native analog/spike outputs.",
                       "One target-local packed word replaces source/group plus per-slot row; existing budget pointer gives row base. All validity checks, precision and traversal order retained.",
                       "Boundary memory samples not peak; no generalized workload or default claim."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_projection_word(chunk,n);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("projection word memory preflight blocked")
    cfg,base,budget=create_streamed_workload(n,dev)
    cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    assert cfg.connectivity.edge_count==n*16 and cfg.max_delay==4
    names=("plain","packed");chunk_by=dict.fromkeys(names,chunk)
    for k in names:
        count=reward_count=positive=negative=0
        for end,current,r in gpu_chunks(gpu,STEPS,chunk_by[k],dev):
            expected,s=make_chunk(base,end-current.shape[0],current.shape[0],dev)
            assert torch.equal(current,expected) and torch.equal(r,s)
            count+=current.numel();reward_count+=r.numel();positive+=int((r>0).sum());negative+=int((r<0).sum())
            del current,r,expected,s
        assert (count,reward_count,positive,negative)==(n*STEPS,STEPS,64,64)
        report.setdefault("input_exact",{})[k]={"drive_positions":count,"reward_positions":reward_count,
            "positive":positive,"negative":negative,"max_generated_drive_bytes":n*chunk_by[k]*4}
    report["basis_bytes"]=base.numel()*base.element_size()+gpu.numel()*gpu.element_size()
    assert report["basis_bytes"]==n*8
    methods={"plain":NativeMetalLearningCircuit(cfg,target_block=True,**COMMON),
             "packed":NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,**COMMON)}
    p,q=methods.values()
    report["projection_bytes"]={
        "plain_key_rows":sum(t.numel()*t.element_size() for t in p._native_layout[2:4]),
        "packed_word_and_shared_pointer":sum(t.numel()*t.element_size() for t in q._native_layout[2:4]),
        "packed_unique_word":q._native_layout[2].numel()*q._native_layout[2].element_size(),
        "shared_pointer":q._native_layout[3].numel()*q._native_layout[3].element_size()}
    assert q._native_layout[3] is q._budget_layout[0]
    assert report["projection_bytes"]["plain_key_rows"]==2*report["projection_bytes"]["packed_unique_word"]
    assert report["projection_bytes"]["packed_word_and_shared_pointer"]<report["projection_bytes"]["plain_key_rows"]
    report["threshold"]=threshold(cfg,methods,dev);publish()
    proc=psutil.Process();final=None
    for k in names:
        gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
        samples=[]
        def sample():
            _sync(dev);samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                                       "mps_driver":torch.mps.driver_allocated_memory()})
        sample()
        p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,chunk_by[k],dev),STEPS,n*STEPS,TILE,_ref(cfg),methods[k].simulate,sample)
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
        c=methods[k]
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
              "neuron_steps_s":n*STEPS/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing["plain"],timing["packed"],strict=True)]
    report.update(status="complete",timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(v>1 for v in ratios),"median_throughput_ratio":rates["packed"]["steps_s"]/rates["plain"]["steps_s"]},
        native_calls=counts,sample_orders=orders);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--chunk",type=int,choices=(256,512),default=CHUNK);p.add_argument("--neurons",type=int,choices=(N,2*N),default=N);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output,a.chunk,a.neurons)
if __name__=="__main__":main()
