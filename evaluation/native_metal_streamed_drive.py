"""Exact periodic synthetic drive generation without a full-horizon tensor."""
import argparse
import gc
import math
from dataclasses import replace
from pathlib import Path
import statistics
import time
import torch
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _chunks,_ref,_stream
from evaluation.native_metal_combined_scale import COMMON,expected_calls
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.native_metal_tiled_horizon import preflight_tiled
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

def make_chunk(base,start,steps,device):
    if base.device.type!="cpu" or base.dtype!=torch.float32 or base.ndim!=3 or base.shape[:2]!=(1,1) or base.shape[-1]<1:
        raise ValueError("base row must be CPU FP32 [1,1,n]")
    if type(start) is not int or type(steps) is not int or start<0 or steps<1:
        raise ValueError("invalid chunk time")
    drive=base.expand(steps,1,base.shape[-1]).clone()
    # Original learning_workload: every third global step, phase
    # (step//3)%3 determines which neurons receive the identical 100000 pA.
    for phase in range(3):
        drive[(3*phase-start)%9::9,0,phase::3]=100_000.
    reward=torch.zeros((steps,1),dtype=base.dtype)
    reward[(5-start)%8::8]=1.
    reward[(13-start)%16::16]=-1.
    return drive.to(device),reward.to(device)

def generated_chunks(base,steps,chunk,device):
    if type(steps) is not int or type(chunk) is not int or not 1<=chunk<=steps:
        raise ValueError("invalid generated horizon")
    for start in range(0,steps,chunk):
        end=min(start+chunk,steps)
        # No retained past drive or future drive tensor.
        yield end,*make_chunk(base,start,end-start,device)

def create_streamed_workload(n,device):
    cfg,drive,_,budget=learning_workload(n,2,torch.device("cpu"))
    base=drive[1:2].clone();del drive
    g=cfg.connectivity
    g=replace(g,pre_indices=g.pre_indices.to(device),post_indices=g.post_indices.to(device),
              weights_nS=g.weights_nS.to(device),is_inhibitory=g.is_inhibitory.to(device))
    return replace(cfg,connectivity=g),base,budget

def stream_generated(c,source):
    state=None
    for _,current,reward in source:
        trace=c(current,initial_state=state,modulator=reward)
        state=trace.final_state
        del trace,current,reward
    return state

N=65536;STEPS=768;CHUNK=384;TILE=64
@torch.no_grad()
def run(output,*,generation_backend="cpu",prepare_base=lambda b,d:b,source_fn=generated_chunks):
    import psutil
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_streamed_drive_v1" if generation_backend=="cpu" else "native_metal_gpu_drive_v1","generation_backend":generation_backend,"environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"native_chunk":CHUNK,"reference_tile":TILE,"learning":"competitive"},
        "limitations":["Same exact synthetic workload; generated timing includes "+("CPU generation and GPU transfer." if generation_backend=="cpu" else "native GPU generation."),
                       "Validation bound unchanged from #456; logical drive bytes, not measured peak.",
                       "Separate boundary memory samples not true allocator peaks, no runtime/default change."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_tiled(N,STEPS,(192,384),TILE);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged memory preflight blocked")
    cfg,full,signal,budget=learning_workload(N,STEPS,dev);cfg,signal=condition(cfg,signal,budget,"competitive")
    raw_cfg,base,raw_budget=create_streamed_workload(N,dev)
    raw_cfg,_=condition(raw_cfg,signal,raw_budget,"competitive")
    assert raw_budget==budget and raw_cfg.fingerprint()==cfg.fingerprint()
    del raw_cfg
    prepared_base=prepare_base(base,dev)
    report["prepared_gpu_base_bytes"]=prepared_base.numel()*prepared_base.element_size() if prepared_base.device.type=="mps" else 0
    matched=nonzero=negative=0
    for end,c,r in source_fn(prepared_base,STEPS,CHUNK,dev):
        assert torch.equal(c,full[end-c.shape[0]:end]) and torch.equal(r,signal[end-r.shape[0]:end])
        matched+=c.numel();nonzero+=int((r!=0).sum());negative+=int((r<0).sum());del c,r
    assert matched==N*STEPS and (nonzero,negative)==(96,48)
    report["input_exact"]={"drive_positions":matched,"reward_positions":STEPS,"nonzero":nonzero,"negative":negative,
        "full_drive_bytes":full.numel()*full.element_size(),"max_generated_drive_bytes":N*CHUNK*4,"base_cpu_bytes":base.numel()*base.element_size()}
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    proc=psutil.Process()
    def validate(k,source):
        samples=[]
        def sample():
            _sync(dev)
            samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                            "mps_driver":torch.mps.driver_allocated_memory()})
        sample()
        p,state=check_tiled_chunks(cfg,source,STEPS,N*STEPS,TILE,_ref(cfg),c.simulate,sample)
        sample()
        p["sampled_memory"]={"samples":len(samples),"baseline_bytes":samples[0],
            "boundary_peak_bytes":{x:max(s[x] for s in samples) for x in samples[0]}}
        report["parity"][k]=p;publish()
        return cpu_sections(state.to_sections(cfg))
    names=("materialized","generated")
    # Paired timing explicitly includes exact input materialization for
    # generated path; full input is resident for the matched comparison.
    counts={k:dict(steps=0,chunks=0,last_dispatches=0) for k in names}
    def execute(k):
        before=(c.native_steps,c.native_chunk_calls)
        if k=="materialized":state=_stream(c.simulate,full,signal,CHUNK)
        else:state=stream_generated(c.simulate,source_fn(prepared_base,STEPS,CHUNK,dev))
        _sync(dev);dc=dict(steps=c.native_steps-before[0],chunks=c.native_chunk_calls-before[1],last_dispatches=c.last_native_dispatches)
        assert dc==expected_calls(STEPS,CHUNK,1)
        counts[k]["steps"]+=dc["steps"];counts[k]["chunks"]+=dc["chunks"];counts[k]["last_dispatches"]=dc["last_dispatches"]
        del state
    for k in names:execute(k)
    timing={k:[] for k in names};orders=[]
    for i in range(5):
        order=names if i%2==0 else names[::-1];orders.append(order)
        for k in order:
            _sync(dev);start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;timing[k].append(elapsed)
    assert counts=={k:expected_calls(STEPS,CHUNK,6) for k in names}
    rates={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),"neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing["materialized"],timing["generated"],strict=True)]
    report.update(timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(v>1 for v in ratios),"median_throughput_ratio":rates["generated"]["steps_s"]/rates["materialized"]["steps_s"]},
        native_calls=counts,sample_orders=orders);publish()
    gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
    a=validate("materialized",_chunks(full,signal,CHUNK))
    del full,signal;gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
    b=validate("generated",source_fn(prepared_base,STEPS,CHUNK,dev))
    assert_exact_sections(a,b);report["native_exact_checkpoint"]="passed"
    for key in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions"):
        assert report["parity"]["materialized"][key]==report["parity"]["generated"][key]
    report["status"]="complete";publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output)
if __name__=="__main__":main()
