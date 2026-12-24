"""Experimental fullgraph Inductor probe for pure neuron/conductance dynamics.

Not an end-to-end recurrent/learning benchmark; no production path changes.
Compiler failure or numerical rejection is reported without eager fallback.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.compiled_dynamics import make_dynamics_step, precision_cast_options
from core.heterogeneous_adex import HeterogeneousAdExNeuron
from evaluation.heterogeneous_learning_benchmark import learning_workload
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
STEPS=16
FIELDS=("voltage_mV","adaptation_pA","excitatory_nS","inhibitory_nS","spikes","excitatory_current_pA","inhibitory_current_pA","total_pA")


def make_step(cfg, *, first_substep=False):
    p=HeterogeneousAdExNeuron(cfg.neurons)._vectors(cfg.connectivity.device,cfg.connectivity.dtype)
    decay_exc=torch.exp(cfg.connectivity.weights_nS.new_tensor(-cfg.dt_ms/cfg.conductance.excitatory_decay_ms))
    decay_inh=torch.exp(cfg.connectivity.weights_nS.new_tensor(-cfg.dt_ms/cfg.conductance.inhibitory_decay_ms))
    # Keep the original outer conductance decay, even when diagnosing only
    # the first Euler substep of the original outer step.
    step=make_dynamics_step(p,cfg.conductance,decay_exc,decay_inh,
        dt_ms=cfg.dt_ms/cfg.substeps if first_substep else cfg.dt_ms,
        substeps=1 if first_substep else cfg.substeps)
    return step,p


def workload(n,device):
    cfg,drive,_,_=learning_workload(n,STEPS,device)
    step,p=make_step(cfg)
    initial=HeterogeneousAdExNeuron(cfg.neurons).initial_state(1,device=device,dtype=drive.dtype)
    zeros=torch.zeros_like(initial.voltage_mV)
    exc=torch.zeros_like(drive)
    inh=torch.zeros_like(drive)
    exc[1::3,:,::7]=.75
    inh[2::3,:,1::11]=.25
    state=(initial.voltage_mV,initial.adaptation_pA,zeros,zeros.clone())
    return cfg,step,p,state,drive,exc,inh


def stream(step,state,drive,exc,inh,*,trace=False):
    rows=[]
    for current,e,i in zip(drive.unbind(0),exc.unbind(0),inh.unbind(0)):
        result=step(current,*state,e,i)
        state=result[:4]
        if trace:
            rows.append(result)
    return rows if trace else result


def errors(reference,candidate):
    report={"max_abs_errors":{},"spike_mismatches":0,"reference_spikes":0,"candidate_spikes":0,
            "finite_and_nonnegative":True,"within_tolerance":True}
    for a,b in zip(reference,candidate,strict=True):
        ref_spikes=a[4]; got_spikes=b[4]
        report["spike_mismatches"]+=int((ref_spikes!=got_spikes).sum())
        report["reference_spikes"]+=int(ref_spikes.sum())
        report["candidate_spikes"]+=int(got_spikes.sum())
        for i,name in enumerate(FIELDS):
            if i==4:
                continue
            x,y=a[i],b[i]
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()) or i in (2,3) and (bool((x<0).any()) or bool((y<0).any())):
                report["finite_and_nonnegative"]=False
                report["within_tolerance"]=False
                continue
            diff=float((x-y).abs().max())
            if not math.isfinite(diff):
                report["within_tolerance"]=False
                report["nonfinite_difference"]=True
                continue
            report["max_abs_errors"][name]=max(report["max_abs_errors"].get(name,0.),diff)
            if not torch.allclose(x,y,rtol=1e-4,atol=2e-3):
                report["within_tolerance"]=False
    report["passed"]=report["within_tolerance"] and report["finite_and_nonnegative"] and report["spike_mismatches"]==0
    return report


def threshold_inputs(p,state,cfg):
    """Construct currents near the eager first-substep threshold."""
    dt=cfg.dt_ms/cfg.substeps
    v=(p.spike_cutoff_mV-.1).expand_as(state[0]).clone()
    w=torch.zeros_like(v)
    zero=torch.zeros_like(v)
    exponent=((v-p.exponential_threshold_mV)/p.slope_factor_mV).clamp(-50.,20.)
    exp_current=p.leak_conductance_nS*p.slope_factor_mV*torch.exp(exponent)
    target=p.capacitance_pF*((p.spike_cutoff_mV-v)/dt)+p.leak_conductance_nS*(v-p.resting_potential_mV)-exp_current
    # Several ULP-scale perturbations around the solved current. No assumption
    # of a particular spike count after two substeps.
    shift=(torch.arange(v.shape[-1],device=v.device)%9-4).to(v.dtype)
    current=target+shift*(target.abs().clamp_min(1.)*torch.finfo(v.dtype).eps)
    return (current.contiguous(),v,w,zero,zero.clone(),zero.clone(),zero.clone())


def threshold_voltage_details(reference, candidate, inputs):
    """Locate finite voltage disagreement independently of the outer spike flag."""
    x,y=reference[0],candidate[0]
    if not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
        return {"status":"nonfinite"}
    error=(x-y).abs()
    if not bool(torch.isfinite(error).all()):
        return {"status":"nonfinite_difference"}
    i=int(error.reshape(-1).argmax())
    n=x.shape[-1]
    close=torch.isclose(x,y,rtol=1e-4,atol=2e-3)
    return {"status":"finite","outside_tolerance":int((~close).sum()),
            "outside_tolerance_same_spike":int(((~close)&(reference[4]==candidate[4])).sum()),
            "worst":{"batch_index":i//n,"neuron_index":i%n,"perturbation_index":i%n%9-4,
                     "current_pA":float(inputs[0].reshape(-1)[i]),
                     "initial_voltage_mV":float(inputs[1].reshape(-1)[i]),
                     "reference_voltage_mV":float(x.reshape(-1)[i]),
                     "candidate_voltage_mV":float(y.reshape(-1)[i]),
                     "reference_spike":bool(reference[4].reshape(-1)[i]),
                     "candidate_spike":bool(candidate[4].reshape(-1)[i]),
                     "abs_error_mV":float(error.reshape(-1)[i])}}


def compiler_options(cuda_no_fp_fusion):
    if not cuda_no_fp_fusion:
        return nullcontext()
    # This is a strictly scoped diagnostic, not a claim that FMA caused the
    # observed error. Missing config raises rather than silently ignoring it.
    from torch._inductor import config
    if not hasattr(config.triton,"enable_fp_fusion"):
        raise RuntimeError("Inductor triton.enable_fp_fusion unavailable")
    return config.patch({"triton.enable_fp_fusion":False})


def first_substep_diagnostic(cfg, threshold, cuda_no_fp_fusion, emulate_precision_casts=False):
    """Separate compilation on the first Euler step, never included in timing."""
    calls=0
    try:
        from torch._dynamo.backends.registry import lookup_backend
        import torch._dynamo as dynamo
        eager,_=make_step(cfg,first_substep=True)
        backend=lookup_backend("inductor")
        def counted(gm,example_inputs):
            nonlocal calls
            calls+=1
            with compiler_options(cuda_no_fp_fusion), precision_cast_options(emulate_precision_casts):
                return backend(gm,example_inputs)
        dynamo.reset()
        with dynamo.config.patch(suppress_errors=False), precision_cast_options(emulate_precision_casts):
            compiled=torch.compile(eager,backend=counted,fullgraph=True,dynamic=False)
            expected=eager(*threshold)
            actual=compiled(*threshold)
        if calls<1:
            raise RuntimeError("first substep compiler backend not invoked")
        return {"status":"measured","backend_compile_calls":calls,
                "parity":errors([expected],[actual]),
                "voltage_details":threshold_voltage_details(expected,actual,threshold)}
    except Exception as exc:
        return {"status":"compiler_error","backend_compile_calls":calls,
                "diagnostic":f"{type(exc).__name__}: {str(exc)[:1600]}"}


def measure(step,state,drive,exc,inh,runs):
    vals=[]
    for _ in range(runs):
        _sync(drive.device); start=time.perf_counter()
        stream(step,state,drive,exc,inh)
        _sync(drive.device); vals.append(time.perf_counter()-start)
    return {"samples_seconds":vals,"median_seconds":statistics.median(vals),
            "neuron_steps_s":drive.numel()/statistics.median(vals)}


def probe_one(n,device,runs,*,cuda_no_fp_fusion=False,emulate_precision_casts=False):
    cfg,eager,p,state,drive,exc,inh=workload(n,device)
    ref=stream(eager,state,drive,exc,inh,trace=True)
    threshold=threshold_inputs(p,state,cfg)
    threshold_ref=eager(*threshold)
    result={"neurons":n,"steps":STEPS,"dt_ms":cfg.dt_ms,"substeps":cfg.substeps,
            "batch":1,"dtype":str(drive.dtype),"backend":"inductor","fullgraph":True,
            "cuda_no_fp_fusion":cuda_no_fp_fusion, "emulate_precision_casts":emulate_precision_casts,
            "eager_timing":measure(eager,state,drive,exc,inh,runs)}
    compile_calls=0
    try:
        # Record actual entry into the explicitly selected backend. A compiled
        # callable merely returned by torch.compile is not proof of compilation.
        from torch._dynamo.backends.registry import lookup_backend
        import torch._dynamo as dynamo
        dynamo.reset()
        backend=lookup_backend("inductor")
        def counted_backend(gm,example_inputs):
            nonlocal compile_calls
            compile_calls+=1
            with compiler_options(cuda_no_fp_fusion), precision_cast_options(emulate_precision_casts):
                return backend(gm,example_inputs)
        with dynamo.config.patch(suppress_errors=False), precision_cast_options(emulate_precision_casts):
            compiled=torch.compile(eager,backend=counted_backend,fullgraph=True,dynamic=False)
            _sync(device); start=time.perf_counter()
            compiled(drive[0],*state,exc[0],inh[0])
            _sync(device)
            result["cold_first_call_seconds"]=time.perf_counter()-start
            if compile_calls<1:
                raise RuntimeError("compiler backend was not invoked")
            result["trajectory_parity"]=errors(ref,stream(compiled,state,drive,exc,inh,trace=True))
            threshold_candidate=compiled(*threshold)
            result["threshold_parity"]=errors([threshold_ref],[threshold_candidate])
            result["threshold_voltage_details"]=threshold_voltage_details(threshold_ref,threshold_candidate,threshold)
            if not result["trajectory_parity"]["passed"] or not result["threshold_parity"]["passed"]:
                result["status"]="parity_rejected"
            else:
                # One additional warm stream before time. A compilation during
                # timed passes invalidates the warm-speed comparison.
                stream(compiled,state,drive,exc,inh)
                count_before=compile_calls
                t=measure(compiled,state,drive,exc,inh,runs)
                if compile_calls!=count_before:
                    result["status"]="recompiled_during_timing"
                else:
                    result["status"]="compiled_ok"
                    result["compiled_warm_timing"]=t
                    result["kernel_only_speedup"]=result["eager_timing"]["median_seconds"]/t["median_seconds"]
            result["backend_compile_calls"]=compile_calls
    except Exception as exc:
        result["status"]="compiler_error"
        result["backend_compile_calls"]=compile_calls
        result["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
    if result.get("threshold_parity",{}).get("passed") is False:
        result["first_substep_diagnostic"]=first_substep_diagnostic(cfg,threshold,cuda_no_fp_fusion,emulate_precision_casts)
    return result


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3,cuda_no_fp_fusion=False,emulate_precision_casts=False):
    if type(emulate_precision_casts) is not bool or emulate_precision_casts and cuda_no_fp_fusion:
        raise ValueError('precision diagnostic options must be boolean and mutually exclusive')
    if type(cuda_no_fp_fusion) is not bool or cuda_no_fp_fusion and device.type!='cuda':
        raise ValueError('cuda_no_fp_fusion requires CUDA')
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded probe")
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unavailable, no fallback")
    d={"benchmark_kind":"compiled_dynamics_probe_v1","environment":_metadata(device),
       "results":[probe_one(n,device,runs,cuda_no_fp_fusion=cuda_no_fp_fusion,emulate_precision_casts=emulate_precision_casts) for n in sizes],
       "limitations":["Pure AdEx+conductance kernels only: no recurrent projection, local learning, or checkpoint time.",
       "Same input events, trajectory and near-threshold spike parity required before reporting a warm speed.",
       "First call includes compile/cache load; warm timings exclude compilation. No unsupported accelerator fallback.",
       "Experimental only; no production change or claim of real-time whole-agent speed."]}
    if device.type=="cuda":
        d["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--runs",type=int,default=3)
    precision=p.add_mutually_exclusive_group()
    precision.add_argument("--cuda-no-fp-fusion",action="store_true",help="CUDA-only diagnostic: disable Triton FP multiply-add contraction")
    precision.add_argument("--emulate-precision-casts",action="store_true",help="Scope the available Inductor precision preservation option")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device(a.device),sizes=a.sizes,runs=a.runs,cuda_no_fp_fusion=a.cuda_no_fp_fusion,emulate_precision_casts=a.emulate_precision_casts)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(d,allow_nan=False,indent=2)+"\n")
    print(json.dumps(d,allow_nan=False))

if __name__=="__main__":
    main()
