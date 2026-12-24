"""Fixed-shape block-relative eligibility indexing and precise compilation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from core.compiled_dynamics import CompiledDynamics
from core.compiled_plasticity import make_kernel,unpack,pack,plasticity_valid
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from evaluation.packed_learning_state_probe import PackedLayout,packed_kernel,check,measure,exact
from evaluation.compiled_plasticity_probe import inputs,STEPS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.matched_neural_step_benchmark import _metadata

MODES=("competitive_zero","competitive_active")
BLOCK=64


class RelativeIndex:
    """Stable sorted int32 indices encoded in fixed 64-position blocks.

    Use int32 base and uint8 relative offsets. Reject any block spanning
    more than 255 edge positions rather than truncate or silently widen.
    Pad final block with its last valid index. No full decoded index
    retained between calls.
    """
    def __init__(self,indices):
        if indices.ndim!=1 or indices.dtype!=torch.int32:
            raise ValueError("relative input must be int32 vector")
        self.count=indices.numel()
        if self.count==0:
            self.bases=indices.new_empty((0,))
            self.offsets=indices.new_empty((0,BLOCK),dtype=torch.uint8)
            return
        if not bool((indices>=0).all() & (indices[1:]>indices[:-1]).all()):
            raise ValueError("relative index must be strictly increasing and nonnegative")
        pad=(-self.count)%BLOCK
        values=torch.cat((indices,indices[-1:].expand(pad))) if pad else indices
        blocks=values.reshape(-1,BLOCK)
        self.bases=blocks[:,0].clone()
        relative=blocks-self.bases[:,None]
        if not bool(((relative>=0)&(relative<=255)).all()):
            raise ValueError("relative index block exceeds uint8 range")
        self.offsets=relative.to(torch.uint8)
        if not torch.equal(self.decode(),indices):
            raise ValueError("relative index roundtrip mismatch")

    def decode(self):
        return (self.offsets.to(torch.int32)+self.bases[:,None]).reshape(-1)[:self.count]

    def bytes(self):
        return self.bases.numel()*self.bases.element_size()+self.offsets.numel()*self.offsets.element_size()


class RelativePackedLayout(PackedLayout):
    def __init__(self,learner):
        super().__init__(learner,index_mode="index")
        self.relative=RelativeIndex(self.exc)
        self.exc=None
        self.index_mode="relative"

    def resolve_exc(self):
        return self.relative.decode()

    def sizes(self,native,packed):
        r=super().sizes(native,packed)
        code_bytes=self.relative.bytes()
        r["extra_static_index_bytes"]+=code_bytes
        r["packed_plus_extra_indices_bytes"]+=code_bytes
        r.update(encoded_offset_bytes=self.relative.offsets.numel(),
                 encoded_base_bytes=self.relative.bases.numel()*self.relative.bases.element_size(),
                 block_positions=BLOCK,decoded_temporary_bytes=self.exc_count*4)
        return r


def native_validated(learner,mode,dt):
    kernel=make_kernel(learner,mode,dt)
    def step(*args):
        result=kernel(*args)
        valid=plasticity_valid(learner,pack(result[:5],mode),weights_changed=not mode.endswith("_zero"))
        return (*result,valid)
    return step


def benchmark_variant(learner,mode,dt,initial,seq,layouts,kernels,device,runs,order):
    native=kernels["native"]
    result={}
    for m in order:
        layout=layouts[m]
        candidate=kernels[m]
        result[m]={"parity":check(learner,mode,dt,native,candidate,layout,initial,seq)}
    result["native_timing"]=measure(native,initial,seq,device,runs)
    for m in order:
        t=measure(kernels[m],initial,seq,device,runs,layout=layouts[m])
        result[m].update(timing=t,speedup_vs_native=t["steps_per_second"]/result["native_timing"]["steps_per_second"])
    result["relative_vs_index"]=result["relative"]["timing"]["steps_per_second"]/result["index"]["timing"]["steps_per_second"]
    return result


@torch.no_grad()
def run(device,*,sizes=(65536,131072),modes=MODES,runs=2,compile_probe=True):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=131072 for n in sizes):
        raise ValueError("probe outside native comparison bound")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid mode")
    if type(runs) is not int or not 1<=runs<=3 or type(compile_probe) is not bool:
        raise ValueError("invalid runs or compile flag")
    if device.type not in ("cpu","mps") or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unsupported; no fallback")
    import torch._dynamo as dynamo
    from contextlib import ExitStack
    report={"benchmark_kind":"relative_packed_learning_state_v1","environment":_metadata(device),
            "native_element_limit":MAX_PLASTICITY_ELEMENTS,"rows":[],
            "limitations":["Isolated learning state comparison, not whole circuit, cognitive accuracy or allocator memory.",
                           "Fixed-shape uint8 offsets plus int32 base; decoded index is transient, exact roundtrip required.",
                           "Native-to-native timing includes conversion and all validity flags; precise fullgraph compiler explicitly checked.",
                           "Unsupported or numerically rejected compilation gets no timings and no eager fallback count.",
                           "Existing native state element limit and checkpoint schema unchanged."]}
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mi,mode in enumerate(modes):
            cfg,_=condition(base,reward,budget,"competitive")
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            layouts={"index":PackedLayout(learner),"relative":RelativePackedLayout(learner)}
            stats={k:l.sizes(initial,l.compress(initial)) for k,l in layouts.items()}
            assert layouts["relative"].exc is None
            assert torch.equal(layouts["relative"].resolve_exc(),layouts["index"].exc)
            kernels={"native":native_validated(learner,mode,cfg.dt_ms)}
            kernels.update({k:packed_kernel(learner,mode,cfg.dt_ms,l) for k,l in layouts.items()})
            dynamo.reset()
            comp={k:CompiledDynamics(v,emulate_precision_casts=True) for k,v in kernels.items()} if compile_probe else {}
            for pi,period in enumerate((256,8)):
                seq=tuple(inputs(learner,mode,period))
                order=("index","relative") if (mi+pi)%2==0 else ("relative","index")
                row={"neurons":n,"mode":mode,"period":period,"steps":STEPS,"layout":stats,
                     "eager":benchmark_variant(learner,mode,cfg.dt_ms,initial,seq,layouts,kernels,device,runs,order)}
                if compile_probe:
                    try:
                        with ExitStack() as stack:
                            for kernel in comp.values(): stack.enter_context(kernel.guard())
                            # Warm and check all variants independently before timing.
                            for m in order:
                                check(learner,mode,cfg.dt_ms,comp["native"],comp[m],layouts[m],initial,seq)
                            before={k:v.backend_compile_calls for k,v in comp.items()}
                            if min(before.values())<1:
                                raise AssertionError("required compiler not invoked")
                            result=benchmark_variant(learner,mode,cfg.dt_ms,initial,seq,layouts,comp,device,runs,order)
                            if before!={k:v.backend_compile_calls for k,v in comp.items()}:
                                raise AssertionError("warm recompile")
                            row.update(compiled=result,compile_calls=before,warm_recompile=False,compiled_status="passed")
                    except Exception as exc:
                        row.update(compiled_status="rejected",compiled_diagnostic=f"{type(exc).__name__}: {str(exc)[:600]}")
                else:
                    row["compiled_status"]="not_requested"
                report["rows"].append(row)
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
