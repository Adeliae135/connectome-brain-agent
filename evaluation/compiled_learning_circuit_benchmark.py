"""Matched full circuit benchmark isolating compiled whole learning."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition, _device_parity
from evaluation.heterogeneous_learning_scaling import _ref, _measure
from evaluation.heterogeneous_realtime_profile import activity, parity, STEPS
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
CHUNKS=(8,16)
MODES=("pair","reward","competitive")


def make_runtime(cfg, learning_mode, *, dynamics_mode="compiled_precise", projection_mode="compiled_group", skip_zero_reward=True, validation_mode="reference"):
    obj=PreparedLearningCircuit(cfg,projection_mode=projection_mode,dynamics_mode=dynamics_mode,
                                learning_mode=learning_mode,skip_zero_reward=skip_zero_reward,validation_mode=validation_mode)
    return obj,obj.simulate


def counts(obj):
    return {"dynamics":obj.dynamics_backend_compile_calls,"projection":obj.projection_backend_compile_calls,
            "learning":obj.learning_backend_compile_calls}


@torch.no_grad()
def run(device,*,sizes=SIZES,modes=MODES,chunks=CHUNKS,runs=2,factor_arrival=False,fuse_validation=False,compact_eligibility=False):
    if type(factor_arrival) is not bool:
        raise TypeError('factor_arrival must be boolean')
    if type(fuse_validation) is not bool or type(compact_eligibility) is not bool or sum((factor_arrival,fuse_validation,compact_eligibility))>1:
        raise ValueError("select at most one learning experiment")
    if compact_eligibility and "pair" in modes:
        raise ValueError("compact eligibility requires three-factor modes")
    baseline,candidate=(('compiled_validated','compiled_compact_eligibility') if compact_eligibility else
                        ('compiled_whole','compiled_validated') if fuse_validation else
                        ('compiled_whole','compiled_factored') if factor_arrival else
                        ('eager','compiled_whole'))
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in CHUNKS for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid chunks or repetitions")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compact_eligibility_circuit_v1" if compact_eligibility else "fused_validation_circuit_v1" if fuse_validation else "factored_arrival_circuit_v1" if factor_arrival else "compiled_learning_circuit_v1","environment":_metadata(device),
        "config":{"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"steps":STEPS,"dt_ms":.2,
                  "substeps":2,"batch":1,"edges_per_cell":16,"runs":runs,"dynamics_mode":"compiled_precise",
                  "projection_mode":"compiled_group","baseline_learning":baseline,"candidate_learning":candidate},
        "accelerator_small_reference":_device_parity(device),"rows":[],
        "limitations":["Synthetic recurrent workloads, not cognition or biological fidelity.",
         "Both paths use the same precise compiled dynamics and group projection; only learning differs.",
         "Warm timing includes full prepared runtime and boundary validation, excludes restore checking.",
         "No timing reported unless full parity and actual compilation pass; no fallback."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            ref=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,ref,STEPS)
            dynamo.reset()
            runtimes={}
            preparation={}
            cold={}
            for label,learning in (("baseline",baseline),("candidate",candidate)):
                _sync(device); start=time.perf_counter()
                obj,call=make_runtime(cfg,learning)
                _sync(device); preparation[label]=time.perf_counter()-start
                _sync(device); start=time.perf_counter()
                first=call(drive,modulator=signal)
                _sync(device); cold[label]=time.perf_counter()-start
                del first
                actual=counts(obj)
                expected={"pair"} if mode=="pair" else {mode+"_zero",mode+"_active"}
                if actual["dynamics"]<1 or actual["projection"]<1:
                    raise AssertionError("required dynamics/projection compiler backend was not invoked")
                if learning!="eager" and (set(actual["learning"])!=expected or min(actual["learning"].values())<1):
                    raise AssertionError("required learning branches were not compiled")
                if learning=="eager" and actual["learning"]:
                    raise AssertionError("eager baseline unexpectedly compiled learning")
                runtimes[label]=(obj,call)
            checks={c:{label:parity(cfg,ref,call,drive,signal,c)
                       for label,(obj,call) in runtimes.items()} for c in chunks}
            del ref
            layout = runtimes["candidate"][0]._compiled_learning.arrival_layout
            layout_stats = None if layout is None else layout.statistics(drive.shape[1],drive.dtype)
            eligibility_layout = runtimes['candidate'][0]._compiled_learning.eligibility_layout
            eligibility_stats = None if eligibility_layout is None else eligibility_layout.sizes(drive.shape[1],drive.dtype)
            for chunk in chunks:
                timings={}
                before={label:counts(obj) for label,(obj,call) in runtimes.items()}
                for label,(obj,call) in runtimes.items():
                    timings[label]=_measure(call,drive,signal,chunk,runs)
                if before!={label:counts(obj) for label,(obj,call) in runtimes.items()}:
                    raise AssertionError("compiler recompiled during warm timing")
                a,b=(timings[k]["median_seconds"] for k in ("baseline","candidate"))
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk,
                    "activity":act,"arrival_layout":layout_stats,"eligibility_layout":eligibility_stats,"parity":checks[chunk],"preparation_seconds":preparation,
                    "cold_first_full_chunk_seconds":cold,"backend_compile_calls":before,"warm_recompile":False,
                    "baseline_timing":timings["baseline"],"candidate_timing":timings["candidate"],
                    "baseline_steps_s":STEPS/a,"candidate_steps_s":STEPS/b,"speedup":a/b})
            del runtimes,obj,call
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    experiments=p.add_mutually_exclusive_group()
    experiments.add_argument("--factor-arrival",action="store_true")
    experiments.add_argument("--fuse-validation",action="store_true")
    experiments.add_argument("--compact-eligibility",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    modes=a.modes if a.modes is not None else (("reward","competitive") if a.compact_eligibility else MODES)
    report=run(torch.device(a.device),sizes=a.sizes,modes=modes,chunks=a.chunks,runs=a.runs,factor_arrival=a.factor_arrival,fuse_validation=a.fuse_validation,compact_eligibility=a.compact_eligibility)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
