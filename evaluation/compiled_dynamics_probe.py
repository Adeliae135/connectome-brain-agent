"""Experimental fullgraph Inductor probe for pure neuron/conductance dynamics.

Not an end-to-end recurrent/learning benchmark; no production path changes.
Compiler failure or numerical rejection is reported without eager fallback.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.adaptive_dynamics import AdExState, ConductanceState, _integrate_adex_step, _integrate_conductance_step
from core.heterogeneous_adex import HeterogeneousAdExNeuron
from evaluation.heterogeneous_learning_benchmark import learning_workload
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
STEPS=16
FIELDS=("voltage_mV","adaptation_pA","excitatory_nS","inhibitory_nS","spikes","excitatory_current_pA","inhibitory_current_pA","total_pA")


def make_step(cfg):
    p=HeterogeneousAdExNeuron(cfg.neurons)._vectors(cfg.connectivity.device,cfg.connectivity.dtype)
    decay_exc=torch.exp(cfg.connectivity.weights_nS.new_tensor(-cfg.dt_ms/cfg.conductance.excitatory_decay_ms))
    decay_inh=torch.exp(cfg.connectivity.weights_nS.new_tensor(-cfg.dt_ms/cfg.conductance.inhibitory_decay_ms))
    def step(current,voltage,adaptation,g_exc,g_inh,exc_events,inh_events):
        syn=_integrate_conductance_step(voltage,ConductanceState(g_exc,g_inh),exc_events,inh_events,
                                       cfg.conductance,decay_exc,decay_inh)
        neuron,spikes=_integrate_adex_step(current,AdExState(voltage,adaptation),p,dt_ms=cfg.dt_ms,
                                         synaptic_current_pA=syn.total_pA,substeps=cfg.substeps)
        return (neuron.voltage_mV,neuron.adaptation_pA,syn.state.excitatory_nS,syn.state.inhibitory_nS,
                spikes,syn.excitatory_pA,syn.inhibitory_pA,syn.total_pA)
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


def measure(step,state,drive,exc,inh,runs):
    vals=[]
    for _ in range(runs):
        _sync(drive.device); start=time.perf_counter()
        stream(step,state,drive,exc,inh)
        _sync(drive.device); vals.append(time.perf_counter()-start)
    return {"samples_seconds":vals,"median_seconds":statistics.median(vals),
            "neuron_steps_s":drive.numel()/statistics.median(vals)}


def probe_one(n,device,runs):
    cfg,eager,p,state,drive,exc,inh=workload(n,device)
    ref=stream(eager,state,drive,exc,inh,trace=True)
    threshold=threshold_inputs(p,state,cfg)
    threshold_ref=eager(*threshold)
    result={"neurons":n,"steps":STEPS,"dt_ms":cfg.dt_ms,"substeps":cfg.substeps,
            "batch":1,"dtype":str(drive.dtype),"backend":"inductor","fullgraph":True,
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
            return backend(gm,example_inputs)
        with dynamo.config.patch(suppress_errors=False):
            compiled=torch.compile(eager,backend=counted_backend,fullgraph=True,dynamic=False)
            _sync(device); start=time.perf_counter()
            compiled(drive[0],*state,exc[0],inh[0])
            _sync(device)
            result["cold_first_call_seconds"]=time.perf_counter()-start
            if compile_calls<1:
                raise RuntimeError("compiler backend was not invoked")
            result["trajectory_parity"]=errors(ref,stream(compiled,state,drive,exc,inh,trace=True))
            result["threshold_parity"]=errors([threshold_ref],[compiled(*threshold)])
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
    return result


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded probe")
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unavailable, no fallback")
    d={"benchmark_kind":"compiled_dynamics_probe_v1","environment":_metadata(device),
       "results":[probe_one(n,device,runs) for n in sizes],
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
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device(a.device),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(d,allow_nan=False,indent=2)+"\n")
    print(json.dumps(d,allow_nan=False))

if __name__=="__main__":
    main()
