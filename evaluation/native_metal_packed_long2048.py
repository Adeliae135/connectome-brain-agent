"""Matched packed Metal learning chunks 512/1024 on a 2048-step horizon."""
import argparse
import gc
import math
from pathlib import Path
import statistics
import time
import torch
from evaluation.native_metal_combined_scale import expected_calls,COMMON
from evaluation.native_metal_gpu_horizon1024 import planning_gpu_streamed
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
N=65536;STEPS=2048;CHUNKS=(512,1024);TILE=64

def planning_packed_long(neurons):
    if type(neurons) is not int or neurons not in (4096,N):
        raise ValueError("unsupported bounded scale")
    # Keep the equal-chunk admission headroom, including the previous
    # extra static-layout reserve even though only one circuit is used.
    p=planning_gpu_streamed(neurons,STEPS,(CHUNKS[1],CHUNKS[1]),TILE)
    p["ledger"]["second_static_layout_reserve"]=128*1024**2
    p["estimate_bytes"]=max(p["floor_bytes"],sum(p["ledger"].values()))
    p["required_bytes"]=p["estimate_bytes"]+p["extra_headroom_bytes"]
    return p

def preflight_packed_long(neurons):
    import psutil
    p=planning_packed_long(neurons)
    host=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,
        mps_driver_allocated_bytes=used,
        allowed=p["state_allowed"] and min(host,recommended-used)>=p["required_bytes"])

@torch.no_grad()
def run(output,neurons=N):
    n=neurons
    planning_packed_long(n)
    import psutil
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_packed_long2048_v1","environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":n,"edges":n*16,"steps":STEPS,"chunks":{"short":CHUNKS[0],"long":CHUNKS[1]},"reference_tile":TILE,"learning":"competitive"},
        "limitations":["Only exact synthetic GPU-generated inputs, full independent tiled reference and all native analog/spike outputs.",
                       "Same target-local packed projection and full precision; only chunk length changes. Larger chunk retains the same-chunk reserve, independent tiled reference, original state cap and floor.",
                       "Boundary memory samples not peak; no generalized workload or default claim."],"parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_packed_long(n);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("GPU streamed memory preflight blocked")
    cfg,base,budget=create_streamed_workload(n,dev)
    cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    assert cfg.connectivity.edge_count==n*16 and cfg.max_delay==4
    names=("short","long");chunk_by=dict(zip(names,CHUNKS,strict=True))
    for k in names:
        count=reward_count=positive=negative=0
        for end,current,r in gpu_chunks(gpu,STEPS,chunk_by[k],dev):
            expected,s=make_chunk(base,end-current.shape[0],current.shape[0],dev)
            assert torch.equal(current,expected) and torch.equal(r,s)
            count+=current.numel();reward_count+=r.numel();positive+=int((r>0).sum());negative+=int((r<0).sum())
            del current,r,expected,s
        assert (count,reward_count,positive,negative)==(n*STEPS,STEPS,128,128)
        report.setdefault("input_exact",{})[k]={"drive_positions":count,"reward_positions":reward_count,
            "positive":positive,"negative":negative,"max_generated_drive_bytes":n*chunk_by[k]*4}
    report["basis_bytes"]=base.numel()*base.element_size()+gpu.numel()*gpu.element_size()
    assert report["basis_bytes"]==n*8
    c=NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,**COMMON)
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    proc=psutil.Process();final=None
    for k in names:
        gc.collect();_sync(dev);torch.mps.empty_cache();_sync(dev)
        samples=[]
        def sample():
            _sync(dev);samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                                       "mps_driver":torch.mps.driver_allocated_memory()})
        sample()
        p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,chunk_by[k],dev),STEPS,n*STEPS,TILE,_ref(cfg),c.simulate,sample)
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
              "neuron_steps_s":n*STEPS/statistics.median(v)} for k,v in timing.items()}
    ratios=[a/b for a,b in zip(timing["short"],timing["long"],strict=True)]
    report.update(status="complete",timing=rates,paired={"ratios":ratios,"median_ratio":statistics.median(ratios),
        "faster_pairs":sum(v>1 for v in ratios),"median_throughput_ratio":rates["long"]["steps_s"]/rates["short"]["steps_s"]},
        native_calls=counts,sample_orders=orders);publish()

def verify_memory_blocked(d,n):
    """Recognize only admission refusal, never a failed or incomplete run."""
    assert d["status"]=="blocked_memory" and d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]=={"neurons":n,"edges":n*16,"steps":STEPS,"chunks":{"short":512,"long":1024},"reference_tile":TILE,"learning":"competitive"}
    p=d["preflight"];plan=planning_packed_long(n)
    assert all(p[k]==v for k,v in plan.items()) and p["state_allowed"] and p["allowed"] is False
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])<p["required_bytes"]
    assert d["parity"]=={} and all(k not in d for k in ("timing","threshold","input_exact","native_exact_checkpoint","native_calls"))

def verify_report(d,n):
    """Fail closed for incomplete, unmatched, or CPU-fallback results."""
    assert d["status"]=="complete" and d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]=={"neurons":n,"edges":n*16,"steps":STEPS,"chunks":{"short":512,"long":1024},"reference_tile":TILE,"learning":"competitive"}
    plan=planning_packed_long(n)
    p=d["preflight"]
    assert p["allowed"] and all(p[k]==v for k,v in plan.items())
    assert d["native_exact_checkpoint"]=="passed" and d["basis_bytes"]==n*8
    assert d["native_calls"]=={k:expected_calls(STEPS,c,6) for k,c in zip(("short","long"),CHUNKS,strict=True)}
    t=d["threshold"]["native"]
    assert t["spikes"]>0 and t["spike_mismatches"]==0 and t["max_abs_voltage_error"]==0 and t["checkpoint"]=="passed"
    for k,c in zip(("short","long"),CHUNKS,strict=True):
        assert d["input_exact"][k]=={"drive_positions":n*STEPS,"reward_positions":STEPS,"positive":128,"negative":128,"max_generated_drive_bytes":n*c*4}
        p=d["parity"][k]
        assert p["full_checkpoint_parity"]==p["checkpoint_restore_continuation"]=="passed"
        assert p["spike_mismatches"]==0 and p["spikes"]>0 and p["changed_batch_edges"]>0
        assert p["compared_spike_positions"]==n*STEPS and p["compared_analog_positions"]==4*n*STEPS
        assert p["native_chunks"]==STEPS//c and p["reference_tiles"]==STEPS//TILE
        assert p["max_native_trace_bytes"]==n*c*17 and p["max_reference_trace_bytes"]==n*TILE*17
        assert p["max_simultaneous_trace_bytes"]==n*(c+TILE)*17 and p["sampled_memory"]["samples"]>0
        t=d["timing"][k];samples=t["samples_seconds"]
        assert len(samples)==5 and all(math.isfinite(x) and x>0 for x in samples)
        assert math.isclose(t["median_seconds"],statistics.median(samples)) and math.isclose(t["steps_s"],STEPS/statistics.median(samples))
        assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
    a,b=(d["parity"][k] for k in ("short","long"))
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    ratios=[a/b for a,b in zip(d["timing"]["short"]["samples_seconds"],d["timing"]["long"]["samples_seconds"],strict=True)]
    assert d["paired"]["ratios"]==ratios and d["paired"]["faster_pairs"]==sum(x>1 for x in ratios)
    assert math.isclose(d["paired"]["median_ratio"],statistics.median(ratios))
    assert math.isclose(d["paired"]["median_throughput_ratio"],d["timing"]["long"]["steps_s"]/d["timing"]["short"]["steps_s"])
    assert d["sample_orders"]==[["short","long"] if i%2==0 else ["long","short"] for i in range(5)]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--neurons",type=int,choices=(4096,N),default=N);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output,a.neurons)
if __name__=="__main__":main()
