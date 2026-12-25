"""Matched structural diagnostic: equal edge count, distinct neuron/density shapes."""
import argparse
import gc
import math
import statistics
from pathlib import Path
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.learning_execution import prepare_learning_circuit
from evaluation.heterogeneous_learning_benchmark import condition,_check_prepared
from evaluation.native_metal_large_sparse import create_sparse_workload,preflight,planning,N
from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk
from evaluation.native_metal_learning_profile import (probe,event_interval_available,marker_control,
    expected_probe_counts,STAGES,PROBE)
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

WARM=128
SHAPES=((131072,16),(262144,8))
TEST_SHAPES=((4096,16),(4096,8))

def spec(n,degree):
    if type(n) is not int or type(degree) is not int or (n,degree) not in SHAPES+TEST_SHAPES:raise ValueError("unsupported controlled diagnostic")
    e=n*degree
    return {"neurons":n,"edges":e,"edges_per_neuron":degree,"warm_steps":WARM,
            "probe_steps":PROBE,"state_elements":3*e+5*n,"edge_group_size":256}

def construct(n,degree,dev):
    spec(n,degree)
    if degree==8:return create_sparse_workload(n,dev)
    cfg,base,budget=create_streamed_workload(n,dev)
    cfg,_=condition(cfg,None,budget,"competitive")
    return cfg,base

@torch.no_grad()
def profile_shape(n,degree,mode):
    dev=torch.device("mps")
    cfg,base=construct(n,degree,dev)
    assert cfg.connectivity.edge_count==n*degree
    gpu=prepare_gpu_base(base,dev)
    public=prepare_learning_circuit(cfg,profile="metal-packed")
    reference=prepare_learning_circuit(cfg)
    # Generate exact warm and probe inputs independently of chunk layout.
    source=list(gpu_chunks(gpu,WARM+PROBE,WARM,dev))
    assert [end for end,_,_ in source]==[WARM,WARM+PROBE]
    _,a,r=source[0];_,b,s=source[1]
    for start,x,y in ((0,a,r),(WARM,b,s)):
        xx,yy=make_chunk(base,start,x.shape[0],dev)
        assert torch.equal(x,xx) and torch.equal(y,yy)
        del xx,yy
    first=public.simulate(a,modulator=r)
    truth=reference.simulate(a,modulator=r)
    _check_prepared(truth,first,cfg)
    restored=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=WARM)
    baseline=public.simulate(b,initial_state=restored,modulator=s)
    independent=reference.simulate(b,initial_state=truth.final_state,modulator=s)
    errors=_check_prepared(independent,baseline,cfg)
    exact_signed(cfg,baseline,public.simulate(b,initial_state=first.final_state,modulator=s))
    changed=int((baseline.final_state.plasticity.weights_nS!=cfg.connectivity.weights_nS).sum())
    assert changed>0
    del first,truth,baseline,independent,a,r,source
    result=probe(cfg,public,b,s,restored,mode)
    return {"condition":spec(n,degree),"independent_reference":"passed","changed_edges":changed,
            "max_abs_trace_errors":errors,"probe":result}

def samples(values,length,*,positive=False):
    assert len(values)==length
    assert all(math.isfinite(x) and (x>0 if positive else x>=0) for x in values)


def validate_shape(row,n,degree,mode):
    assert row["condition"]==spec(n,degree)
    assert row["independent_reference"]=="passed" and row["changed_edges"]>0
    assert set(row["max_abs_trace_errors"])=={"voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"}
    assert all(math.isfinite(x) and x>=0 for x in row["max_abs_trace_errors"].values())
    q=row["probe"]
    assert q["mode"]==mode and q["probe_steps"]==PROBE
    assert q["restored_checkpoint"]==q["exact_output"]=="passed"
    samples(q["uninstrumented_chunk_ms"],3,positive=True)
    assert set(q["stages"])==set(STAGES)
    counts=expected_probe_counts()
    for k in STAGES:
        stage=q["stages"][k]
        assert stage["calls_per_probe"]==counts[k]
        values=stage["samples_ms"];assert len(values)==3
        for sample in values:samples(sample,counts[k])
        samples(stage["instrumented_chunk_ms"],3,positive=True)
        assert math.isclose(stage["median_interval_sum_ms"],statistics.median(map(sum,values)))
        assert math.isclose(stage["median_per_call_ms"],statistics.median(x for v in values for x in v))


def validate_report(report):
    assert report["benchmark_kind"]=="native_metal_large_stage_profile_v1" and report["status"]=="complete"
    assert report["environment"]["mps_available"] and report["environment"]["device_type"]=="mps"
    p=report["preflight"]
    assert p["allowed"] and all(p[k]==v for k,v in planning(N).items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    mode=report["mode"];assert mode in ("mps_event","synchronized_wall")
    assert report["event_capability"]["supported"]==(mode=="mps_event")
    samples(report["marker_control_ms"],16)
    assert set(report["profiles"])=={"131k16","262k8"}
    for key,(n,degree) in zip(("131k16","262k8"),SHAPES,strict=True):
        validate_shape(report["profiles"][key],n,degree,mode)
    assert report["profiles"]["131k16"]["condition"]["edges"]==report["profiles"]["262k8"]["condition"]["edges"]==2097152


def run(output):
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    p=preflight(N);report={"benchmark_kind":"native_metal_large_stage_profile_v1",
        "environment":_metadata(torch.device("mps")),"status":"in_progress","preflight":p,
        "limitations":["Equal total edges, different synthetic neuron/density shapes; not capability equivalence.",
            "Separate stage markers perturb execution. No summation into total GPU cost or comparison with uninstrumented full-horizon throughput."],
        "profiles":{}}
    def publish():write_report(output,report)
    publish()
    if not p["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged large workload resource admission refused")
    supported,reason=event_interval_available()
    mode="mps_event" if supported else "synchronized_wall"
    try:control=marker_control(mode)
    except (RuntimeError,AttributeError,TypeError) as exc:
        if not supported:raise
        supported=False;reason=type(exc).__name__;mode="synchronized_wall";control=marker_control(mode)
    report["mode"]=mode;report["event_capability"]={"supported":supported,"reason":reason}
    report["marker_control_ms"]=control;publish()
    for k,(n,degree) in zip(("131k16","262k8"),SHAPES,strict=True):
        gc.collect();torch.mps.synchronize();torch.mps.empty_cache()
        row=profile_shape(n,degree,mode)
        validate_shape(row,n,degree,mode);report["profiles"][k]=row;publish()
    report["status"]="complete";validate_report(report);publish()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(args.output)

if __name__=="__main__":main()
