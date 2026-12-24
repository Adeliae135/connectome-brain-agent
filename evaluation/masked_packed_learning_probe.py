"""Matched native/index/mask packed-state diagnostic, no production changes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from core.compiled_plasticity import make_kernel,unpack
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from evaluation.packed_learning_state_probe import PackedLayout,packed_kernel,check,measure,MODES
from evaluation.compiled_plasticity_probe import inputs,STEPS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.matched_neural_step_benchmark import _metadata


@torch.no_grad()
def run(device,*,sizes=(65536,131072),modes=MODES,runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=131072 for n in sizes):
        raise ValueError("probe must stay within native comparison bound")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("unknown mode")
    if type(runs) is not int or not 1<=runs<=3: raise ValueError("invalid runs")
    if device.type not in ("cpu","mps") or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unsupported; no fallback")
    report={"benchmark_kind":"masked_packed_learning_state_v1","environment":_metadata(device),
            "native_element_limit":MAX_PLASTICITY_ELEMENTS,"rows":[],
            "limitations":["Isolated learning kernel, not full circuit or cognitive accuracy.",
                           "Mask reuses canonical graph polarity; inversion, dynamic selection and scatter are transient and timed.",
                           "Native-to-native includes exact boundary conversion and all validity flags.",
                           "Logical state and extra static layout bytes exclude transient/allocator memory; no native limit/schema change."]}
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mi,mode in enumerate(modes):
            cfg,_=condition(base,reward,budget,mode.split("_")[0])
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            native=make_kernel(learner,mode,cfg.dt_ms)
            native.learner,native.mode=learner,mode
            layouts={m:PackedLayout(learner,index_mode=m) for m in ("index","mask")}
            kernels={m:packed_kernel(learner,mode,cfg.dt_ms,l) for m,l in layouts.items()}
            sizes_report={m:l.sizes(initial,l.compress(initial)) for m,l in layouts.items()}
            assert layouts["mask"].exc is None
            assert sizes_report["index"]["packed_state_bytes"]==sizes_report["mask"]["packed_state_bytes"]
            for pi,period in enumerate((256,8)):
                seq=tuple(inputs(learner,mode,period))
                variants={}
                order=("index","mask") if (mi+pi)%2==0 else ("mask","index")
                for m in order:
                    result=check(learner,mode,cfg.dt_ms,native,kernels[m],layouts[m],initial,seq)
                    variants[m]={"layout":sizes_report[m],"parity":result}
                nt=measure(native,initial,seq,device,runs)
                for m in order:
                    pt=measure(kernels[m],initial,seq,device,runs,layout=layouts[m])
                    variants[m]["timing"]=pt
                    variants[m]["speedup_vs_native"]=pt["steps_per_second"]/nt["steps_per_second"]
                report["rows"].append({"neurons":n,"mode":mode,"period":period,"steps":STEPS,
                    "order":list(order),"native":nt,"variants":variants,
                    "mask_vs_index":variants["mask"]["timing"]["steps_per_second"]/variants["index"]["timing"]["steps_per_second"]})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(65536,131072))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    r=run(torch.device(a.device),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
