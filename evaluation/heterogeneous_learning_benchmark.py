"""Matched end-to-end fixed, local STDP, delayed reward and competition runtime."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import torch

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex_circuit import simulate_heterogeneous_circuit
from core.synaptic_plasticity import PairSTDPParameters
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import (
    SIZES, DT_MS, SEED, workload, _measure, _assert_sections, _sync,
)
from evaluation.matched_neural_step_benchmark import _metadata

MODES = ("fixed", "pair", "reward", "competitive")
PAIR = PairSTDPParameters(a_plus=.03, a_minus=.02, weight_max=1.)
REWARD = ThreeFactorSTDPParameters(a_plus=.03, a_minus=.02, tau_eligibility_ms=20., weight_max=1.)


def learning_workload(count, steps, device, *, edges_per_neuron=16):
    base, drive = workload(count, steps, torch.device("cpu"), edges_per_neuron=edges_per_neuron)
    # Identical deterministic pulsed stimulation across modes, on top of
    # the heterogeneous fixed benchmark background. Sufficient events to
    # exercise arrival traces and reward modulation even in small cases.
    for step in range(0,steps,3):
        drive[step,0,(step//3)%3::3] = 100_000.
    reward = torch.zeros((steps,1), dtype=drive.dtype)
    reward[5::8] = 1.
    reward[13::16] = -1.
    g = base.connectivity
    incoming = torch.zeros(count,dtype=g.dtype).scatter_add_(0,g.post_indices,
                                      torch.where(g.is_inhibitory,0.,g.weights_nS))
    budget = float(incoming.max())
    graph = replace(g,pre_indices=g.pre_indices.to(device),post_indices=g.post_indices.to(device),
                    weights_nS=g.weights_nS.to(device),is_inhibitory=g.is_inhibitory.to(device))
    return replace(base,connectivity=graph),drive.to(device),reward.to(device),budget


def condition(base, reward, budget, mode):
    if mode == "fixed":
        return base,None
    if mode == "pair":
        return replace(base,plasticity_parameters=PAIR),None
    if mode == "reward":
        return replace(base,plasticity_parameters=REWARD),reward
    if mode == "competitive":
        return replace(base,plasticity_parameters=REWARD,excitatory_budget_nS=budget),reward
    raise ValueError("unknown learning mode")


def _device_parity(device):
    if device.type=="cpu":
        return {"status":"cpu_reference"}
    cpu=learning_workload(32,16,torch.device("cpu"))
    gpu=learning_workload(32,16,device)
    report={}
    for mode in MODES:
        a,ar=condition(cpu[0],cpu[2],cpu[3],mode)
        b,br=condition(gpu[0],gpu[2],gpu[3],mode)
        ref=simulate_heterogeneous_circuit(a,cpu[1],modulator=ar)
        test=simulate_heterogeneous_circuit(b,gpu[1],modulator=br)
        errors={}
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x,y=getattr(test,field).cpu(),getattr(ref,field)
            torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-3)
            errors[field]=float((x-y).abs().max())
        if not torch.equal(test.spikes.cpu(),ref.spikes):
            raise AssertionError("accelerator spike mismatch")
        _assert_sections(test.final_state.to_sections(b),ref.final_state.to_sections(a),rtol=1e-4,atol=2e-3)
        report[mode]={"status":"passed","max_abs_trace_errors":errors,"spike_mismatches":0,
                      "full_checkpoint_parity":"passed"}
    return report


def _check_prepared(reference, candidate, cfg):
    errors={}
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        a,b=getattr(candidate,field),getattr(reference,field)
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
        errors[field]=float((a-b).abs().max())
    if not torch.equal(candidate.spikes,reference.spikes):
        raise AssertionError("prepared learning spike mismatch")
    _assert_sections(candidate.final_state.to_sections(cfg),reference.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    return errors


def _compare_prepared(cfg,drive,signal,*,warmup,runs,reference_seconds):
    prepared=PreparedLearningCircuit(cfg)
    ref=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
    out=prepared.simulate(drive,modulator=signal)
    errors=_check_prepared(ref,out,cfg)
    split=drive.shape[0]//2
    first=prepared.simulate(drive[:split],modulator=None if signal is None else signal[:split])
    rest=prepared.simulate(drive[split:],modulator=None if signal is None else signal[split:],
                           initial_state=first.final_state)
    _assert_sections(rest.final_state.to_sections(cfg),out.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA","spikes"):
        torch.testing.assert_close(torch.cat([getattr(first,field),getattr(rest,field)]),
                                   getattr(out,field),rtol=1e-4,atol=2e-3)
    del ref,out,first,rest
    def measure(fn):
        for _ in range(warmup):
            fn()
            _sync(drive.device)
        times=[]
        for _ in range(runs):
            _sync(drive.device)
            start=time.perf_counter()
            result=fn()
            _sync(drive.device)
            times.append(time.perf_counter()-start)
            del result
        return statistics.median(times)
    cold=measure(lambda:PreparedLearningCircuit(cfg).simulate(drive,modulator=signal))
    cached=measure(lambda:prepared.simulate(drive,modulator=signal))
    comparison={"cold_seconds":cold,"cached_seconds":cached,"cold_speedup":reference_seconds/cold,
                "cached_speedup":reference_seconds/cached,"max_abs_trace_errors":errors,
                "spike_mismatches":0,"full_checkpoint_parity":"passed","checkpoint_continuation":"passed"}
    if signal is not None:
        dense=PreparedLearningCircuit(cfg,skip_zero_reward=False)
        eager=dense.simulate(drive,modulator=signal)
        skipped=prepared.simulate(drive,modulator=signal)
        _check_prepared(eager,skipped,cfg)
        del eager,skipped
        dense_seconds=measure(lambda:dense.simulate(drive,modulator=signal))
        comparison.update({"all_steps_cached_seconds":dense_seconds,
                           "zero_reward_skip_speedup":dense_seconds/cached,
                           "zero_reward_skip_parity":"passed"})
    return comparison


def _profile_scalar_calls(compare_prepared=False):
    base,drive,reward,budget=learning_workload(32,16,torch.device("cpu"))
    counts={}
    for mode in MODES:
        cfg,signal=condition(base,reward,budget,mode)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
        events={x.key:x.count for x in prof.key_averages()}
        counts[mode]={key:events.get(key,0) for key in ("aten::item","aten::_local_scalar_dense","aten::scatter_add_")}
    if compare_prepared:
        for mode in MODES[1:]:
            cfg,signal=condition(base,reward,budget,mode)
            prepared=PreparedLearningCircuit(cfg)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                prepared.simulate(drive,modulator=signal)
            events={x.key:x.count for x in prof.key_averages()}
            counts["prepared_"+mode]={key:events.get(key,0) for key in ("aten::item","aten::_local_scalar_dense","aten::scatter_add_")}
            if signal is not None:
                dense=PreparedLearningCircuit(cfg,skip_zero_reward=False)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    dense.simulate(drive,modulator=signal)
                events={x.key:x.count for x in prof.key_averages()}
                counts["all_steps_"+mode]={key:events.get(key,0) for key in ("aten::item","aten::_local_scalar_dense","aten::scatter_add_")}
    return counts


def run(device,*,warmup=2,runs=3,quick=False,compare_prepared=False):
    if warmup<0 or runs<1:
        raise ValueError("invalid repetition counts")
    sizes=(32,) if quick else SIZES
    steps=16 if quick else 64
    report={"benchmark_kind":"heterogeneous_adex_learning_v1","environment":_metadata(device),
            "configuration":{"seed":SEED,"dt_ms":DT_MS,"substeps":2,"dtype":"float32",
                             "warmup":warmup,"runs":runs,"reward_pulses":"5+8k; every second pulse negative",
                             "input":"matched deterministic pulsed stress workload, 16 edges/cell"},
            "accelerator_parity":_device_parity(device),"results":[],
            "limitations":["Synthetic local-learning stress, not biological fidelity or task accuracy.",
                           "Same graph/input; learning changes dynamics so spike activity can differ.",
                           "Timing includes validation, fingerprint, trace and checkpoint; no gradient computation.",
                           "Process RSS sampled separately; MPS live allocation is not peak CUDA memory.",
                           "Measured checkpoint tensor bytes exclude Python/runtime overhead."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for count in sizes:
        base,drive,reward,budget=learning_workload(count,steps,device)
        fixed_seconds=None
        for mode in MODES:
            cfg,signal=condition(base,reward,budget,mode)
            measured=_measure(cfg,drive,warmup=warmup,runs=runs,modulator=signal)
            if mode=="fixed":
                fixed_seconds=measured["median_seconds"]
            elif measured["learning"]["changed_batch_edges"]==0:
                raise AssertionError(f"{mode} workload did not exercise weight changes")
            measured.update({"mode":mode,"relative_to_fixed":measured["median_seconds"]/fixed_seconds,
                             "excitatory_budget_nS":cfg.excitatory_budget_nS,
                             "reward_nonzero_steps":0 if signal is None else int(signal.count_nonzero())})
            if compare_prepared and mode!="fixed":
                measured["prepared_comparison"]=_compare_prepared(cfg,drive,signal,warmup=warmup,runs=runs,
                                                                  reference_seconds=measured["median_seconds"])
            report["results"].append(measured)
    if device.type=="cpu" and not quick:
        report["cpu_scalar_operator_profile"]=_profile_scalar_calls(compare_prepared)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--runs",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--compare-prepared-learning",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    if ((device.type=="cuda" and not torch.cuda.is_available())
            or (device.type=="mps" and not torch.backends.mps.is_available())):
        report={"status":"unavailable","environment":_metadata(device)}
    else:
        report=run(device,warmup=args.warmup,runs=args.runs,quick=args.quick,compare_prepared=args.compare_prepared_learning)
    output=json.dumps(report,indent=2,allow_nan=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
