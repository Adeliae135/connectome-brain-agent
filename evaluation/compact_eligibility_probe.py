"""Static excitatory-only eligibility experiment; no production changes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.compiled_dynamics import CompiledDynamics
from core.compiled_plasticity import make_kernel, unpack, pack, EligibilityLayout, make_compact_kernel
from evaluation.compiled_plasticity_probe import (
    SIZES, STEPS, inputs, comparison, reference, trajectory,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

MODES=("reward_zero","reward_active","competitive_zero","competitive_active")


def check_trajectory(learner,mode,dt,call,layout,initial,seq):
    ref=initial
    got=layout.compress(initial)
    largest=0.
    exact=True
    for t,(spikes,slots,write,reward) in enumerate(seq):
        expected=reference(learner,mode,dt,spikes,ref,t,reward)
        actual=call(spikes,*got,slots,write,reward)
        native=(*layout.expand(actual[:5]),*actual[5:])
        check=comparison(expected,native)
        if not check["passed"]:
            raise AssertionError(f"compact eligibility numerical parity rejected at step {t}: {check}")
        exact=exact and all(torch.equal(a,b) and (not a.is_floating_point() or torch.equal(torch.signbit(a),torch.signbit(b)))
                            for a,b in zip(expected,native,strict=True))
        largest=max(largest,check["max_abs_error"])
        ref,got=expected[:5],actual[:5]
        learner.validate(pack(ref,mode),spikes.shape[0],t+1)
        learner.validate(pack(native[:5],mode),spikes.shape[0],t+1)
    return {"passed":True,"exact_signed_bits":exact,"max_abs_error":largest}


def measure_chunk(call, initial, seq, device, runs, layout=None):
    # Time one native-to-native chunk including compression and expansion;
    # actual native learner validation is performed independently above.
    samples=[]
    for _ in range(runs):
        _sync(device);start=time.perf_counter()
        values=initial if layout is None else layout.compress(initial)
        for spikes,slots,write,reward in seq:
            values=call(spikes,*values,slots,write,reward)[:5]
        if layout is not None:
            values=layout.expand(values)
        _sync(device);samples.append(time.perf_counter()-start)
    median=statistics.median(samples)
    return {"median_seconds":median,"samples_seconds":samples,"steps_per_second":len(seq)/median}


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=3:
        raise ValueError("invalid bounded compact eligibility experiment")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compact_eligibility_v1","environment":_metadata(device),"rows":[],
            "limitations":["Isolated learning state; no recurrent projection/dynamics/boundary validation timing.",
            "Full edge deltas, traces, weights, history and budget sums are retained.",
            "Native-to-native timing includes compact conversion, all flags and full output; only eligibility state is smaller.",
            "Separate eager and actual precision-compiled baselines; no speed on rejected candidate.",
            "Index layout bytes separately reported; no total memory or cognition claim."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,rewards,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,rewards,budget,mode.split("_")[0])
            learner=cfg.learner(); initial=unpack(learner.initial_state(1))
            layout=EligibilityLayout(learner)
            native=make_kernel(learner,mode,cfg.dt_ms)
            compact=make_compact_kernel(learner,mode,cfg.dt_ms,layout)
            dynamo.reset()
            nc=CompiledDynamics(native,emulate_precision_casts=True)
            cc=CompiledDynamics(compact,emulate_precision_casts=True)
            for period in (256,8):
                seq=tuple(inputs(learner,mode,period))
                if not trajectory(learner,mode,cfg.dt_ms,native,initial,seq)["passed"]:
                    raise AssertionError("native eager baseline rejected")
                row={"neurons":n,"mode":mode,"period":period,"steps":STEPS,"layout":layout.sizes(1,learner.graph.dtype),
                     "eager_native":measure_chunk(native,initial,seq,device,runs)}
                try:
                    row["eager_parity"]=check_trajectory(learner,mode,cfg.dt_ms,compact,layout,initial,seq)
                    row["eager_compact"]=measure_chunk(compact,initial,seq,device,runs,layout)
                    row["eager_speedup"]=row["eager_native"]["median_seconds"]/row["eager_compact"]["median_seconds"]
                except Exception as exc:
                    row["eager_diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1200]}"
                try:
                    with nc.guard(),cc.guard():
                        ref=trajectory(learner,mode,cfg.dt_ms,nc,initial,seq)
                        if not ref["passed"]:
                            raise AssertionError("native compiler parity rejected")
                        parity=check_trajectory(learner,mode,cfg.dt_ms,cc,layout,initial,seq)
                        before=[nc.backend_compile_calls,cc.backend_compile_calls]
                        if min(before)<1:
                            raise AssertionError("required compiler not invoked")
                        nt=measure_chunk(nc,initial,seq,device,runs)
                        ct=measure_chunk(cc,initial,seq,device,runs,layout)
                        if before!=[nc.backend_compile_calls,cc.backend_compile_calls]:
                            raise AssertionError("warm recompile")
                        row.update(compiled_native=nt,compiled_compact=ct,compiled_parity=parity,
                                   native_compiled_parity=ref,compile_calls=before,warm_recompile=False,
                                   compiled_speedup=nt["median_seconds"]/ct["median_seconds"])
                except Exception as exc:
                    row["compiled_diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1200]}"
                report["rows"].append(row)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True,choices=("cpu","mps","cuda"))
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--runs",type=int,default=3)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device(a.device),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps(d,allow_nan=False))


if __name__=="__main__":
    main()
