"""Full native trace compared to exact reference in bounded tiles.
No runtime or memory-admission policy change; measure validation memory only.
"""
import argparse
import gc
import math
from pathlib import Path
import time
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_learning_scaling import FIELDS,_chunks,_tensor_bytes,_ref
from evaluation.heterogeneous_circuit_benchmark import _assert_sections,_sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_combined_scale import preflight,COMMON
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

def trace_bytes(trace):
    return sum(getattr(trace,k).numel()*getattr(trace,k).element_size() for k in (*FIELDS,"spikes"))

@torch.no_grad()
def check_tiled(cfg,drive,signal,chunk,tile,ref,native,sample=lambda:None):
    """Every field and spike inspected once at its original logical offset.
    Native checkpoint restored once at the original chunk boundary; reference
    state advances independently through tiles. Never substitute native state.
    """
    if type(chunk) is not int or type(tile) is not int or not 1<=tile<=chunk<drive.shape[0]:
        raise ValueError("invalid reference tile or native chunk")
    return check_tiled_chunks(cfg,_chunks(drive,signal,chunk),drive.shape[0],drive.numel(),tile,ref,native,sample)

@torch.no_grad()
def check_tiled_chunks(cfg,source,total_steps,total_positions,tile,ref,native,sample=lambda:None):
    """Same verification for either materialized or exact generated inputs."""
    if type(total_steps) is not int or type(total_positions) is not int or total_steps<2 or total_positions<total_steps or type(tile) is not int or tile<1:
        raise ValueError("invalid streamed tiled source")
    old=new=None;spikes=positions=tiles=chunks=0;restored=False
    errors=dict.fromkeys(FIELDS,0.)
    max_native=max_reference=max_pair=0;previous=0
    for end,current,reward in source:
        if end!=previous+current.shape[0] or end>total_steps or current.shape[0]<1:
            raise ValueError("invalid streamed logical boundary")
        previous=end
        b=native(current,initial_state=new,modulator=reward)
        chunks+=1
        nb=trace_bytes(b);max_native=max(max_native,nb);sample()
        for start in range(0,current.shape[0],tile):
            stop=min(start+tile,current.shape[0])
            a=ref(current[start:stop],initial_state=old,modulator=None if reward is None else reward[start:stop])
            tiles+=1
            ab=trace_bytes(a);max_reference=max(max_reference,ab);max_pair=max(max_pair,nb+ab);sample()
            for field in FIELDS:
                x=getattr(b,field)[start:stop];y=getattr(a,field)
                torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-3)
                errors[field]=max(errors[field],float((x-y).abs().max()))
                del x,y
            if not torch.equal(a.spikes,b.spikes[start:stop]):
                raise AssertionError("streaming spike mismatch")
            spikes+=int(a.spikes.sum());positions+=a.spikes.numel()
            old=a.final_state;sample();del a
        ra,rb=old.to_sections(cfg),b.final_state.to_sections(cfg)
        _assert_sections(rb,ra,rtol=1e-4,atol=2e-3)
        new=b.final_state
        if not restored and end<total_steps:
            new=HeterogeneousCircuitState.from_sections(rb,cfg,expected_logical_step=end)
            restored=True
        checkpoint_bytes=_tensor_bytes(rb);sample();del ra,rb,b,current,reward
    assert restored and previous==total_steps and positions==total_positions
    diff=(new.plasticity.weights_nS-cfg.connectivity.weights_nS).abs()
    if torch.any(diff[:,cfg.connectivity.is_inhibitory]!=0):raise AssertionError("inhibitory weights changed")
    changed=int(diff.count_nonzero())
    if not changed:raise AssertionError("stress workload did not exercise learning")
    return {"full_checkpoint_parity":"passed","checkpoint_restore_continuation":"passed",
            "max_abs_trace_errors":errors,"spike_mismatches":0,"spikes":spikes,
            "changed_batch_edges":changed,"checkpoint_tensor_bytes":checkpoint_bytes,
            "compared_spike_positions":positions,"compared_analog_positions":4*positions,
            "native_chunks":chunks,"reference_tiles":tiles,
            "max_native_trace_bytes":max_native,"max_reference_trace_bytes":max_reference,
            "max_simultaneous_trace_bytes":max_pair},new

def cpu_sections(x):
    if isinstance(x,dict):return {k:cpu_sections(v) for k,v in x.items()}
    if torch.is_tensor(x):return x.detach().cpu().clone()
    return x

def assert_exact_sections(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_exact_sections(a[k],b[k])
    elif torch.is_tensor(a):
        assert torch.equal(a,b)
        if a.is_floating_point():assert torch.equal(torch.signbit(a),torch.signbit(b))
    else:assert a==b

def memory_pass(cfg,drive,signal,chunk,tile,circuit):
    import psutil
    proc=psutil.Process()
    # Same already prepared circuit, clear unused cache between cases only.
    gc.collect();_sync(drive.device);torch.mps.empty_cache();_sync(drive.device)
    samples=[]
    def sample():
        _sync(drive.device)
        samples.append({"rss":proc.memory_info().rss,"mps_live":torch.mps.current_allocated_memory(),
                        "mps_driver":torch.mps.driver_allocated_memory()})
    sample()
    start=time.perf_counter()
    r,state=check_tiled(cfg,drive,signal,chunk,tile,_ref(cfg),circuit.simulate,sample)
    sample()
    elapsed=time.perf_counter()-start
    assert math.isfinite(elapsed) and elapsed>0
    r["sampled_memory"]={"samples":len(samples),"baseline_bytes":samples[0],
        "boundary_peak_bytes":{k:max(x[k] for x in samples) for k in samples[0]}}
    r["instrumented_validation_seconds"]=elapsed
    final=cpu_sections(state.to_sections(cfg))
    del state
    return r,final

N=65536;STEPS=512;CHUNK=256;TILE=64
@torch.no_grad()
def run(output):
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_tiled_validation_v1","environment":_metadata(dev),"status":"in_progress",
        "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"native_chunk":CHUNK,"reference_tiles":[CHUNK,TILE],"learning":"competitive"},
        "limitations":["Validation-only memory experiment; no runtime performance claim.",
                       "Logical trace bytes exclude allocator overhead; synchronized boundary memory samples are not true allocation peaks.",
                       "Memory preflight is unchanged; no claim about larger circuit feasibility."],"passes":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight(N,STEPS,(128,256));publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("MPS preflight blocked")
    cfg,drive,reward,budget=learning_workload(N,STEPS,dev);cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==N*16
    assert (int((signal!=0).sum()),int((signal<0).sum()))==(64,32)
    c=NativeMetalLearningCircuit(cfg,target_block=True,**COMMON)
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    report["passes"]["whole"],before=memory_pass(cfg,drive,signal,CHUNK,CHUNK,c);publish()
    report["passes"]["tiled"],after=memory_pass(cfg,drive,signal,CHUNK,TILE,c);publish()
    assert_exact_sections(before,after);report["native_exact_checkpoint"]="passed"
    a,b=report["passes"].values()
    for key in ("compared_spike_positions","compared_analog_positions","spikes","changed_batch_edges","checkpoint_tensor_bytes","max_native_trace_bytes"):
        assert a[key]==b[key]
    report["logical_pair_bytes_reduction"]=1-b["max_simultaneous_trace_bytes"]/a["max_simultaneous_trace_bytes"]
    report["status"]="complete";publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output)
if __name__=="__main__":main()
