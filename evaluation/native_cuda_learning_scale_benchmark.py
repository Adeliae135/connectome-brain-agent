"""Longer matched native CUDA learning chunks and inactive-weight ablation."""
from __future__ import annotations
import argparse
import gc
import statistics
import time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.adaptive_dynamics import AdExState,ConductanceState
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
from evaluation.native_learning_scale_plan import SIZES,STEPS,CHUNKS,REPEATS,conditions,planning_bytes
from evaluation.metal_incoming_benchmark import threshold_inputs
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections,psutil
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report


def preflight(n,chunk,device,compact_ablation=False):
    p=planning_bytes(n,STEPS,chunk,n*16,4)
    if compact_ablation:
        # Additional private int32 endpoint/delay arrays plus guard copies.
        extra=n*16*3*4*2
        p["compact_extra_conservative_bytes"]=extra
        p["host_estimate_bytes"]+=extra
        p["device_estimate_bytes"]+=extra
    if psutil is None:raise RuntimeError("host memory preflight unavailable")
    host=int(psutil.virtual_memory().available)
    free,total=torch.cuda.mem_get_info(device)
    reclaim=max(0,int(torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)))
    return dict(p,host_available_bytes=host,cuda_free_bytes=int(free),cuda_reclaimable_bytes=reclaim,
                cuda_total_bytes=int(total),allowed=p["state_allowed"] and host>=p["host_estimate_bytes"]
                and int(free)+reclaim>=p["device_estimate_bytes"])


def threshold(cfg,methods,device):
    n=cfg.connectivity.n_pre
    ref=PreparedLearningCircuit(cfg)
    model=ref._model.initial_state(1,device=device,dtype=cfg.connectivity.dtype)
    current,v,w,ge,gi,exc,inh=threshold_inputs(ref._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
    zero=current.new_zeros(cfg.pending_shape(1))
    state=HeterogeneousCircuitState(ref._capture_neuron(AdExState(v,w),0),
        ConductanceState(ge,gi),zero,zero.clone(),ref.config_fingerprint,ref._learner.initial_state(1))
    signal=current.new_zeros((1,1))
    a=ref.simulate(current.view(1,1,n),initial_state=state,modulator=signal)
    out={}
    for k in methods:
        if k=="compiled":continue
        b=methods[k].simulate(current.view(1,1,n),initial_state=state,modulator=signal)
        assert torch.equal(a.spikes,b.spikes)
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=1e-4,atol=2e-3)
        _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
        out[k]={"spikes":int(a.spikes.sum()),"spike_mismatches":0,
            "max_abs_voltage_error":float((a.voltage_mV-b.voltage_mV).abs().max()),"checkpoint":"passed"}
    return out


@torch.no_grad()
def run(output,neurons=None,chunk=None,compact_ablation=False):
    selected=conditions(neurons,chunk)
    if compact_ablation and selected!=conditions(131072,64):
        raise ValueError("compact ablation requires bounded 131K/chunk64 shard")
    device=torch.device("cuda")
    if not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    report={"benchmark_kind":"native_cuda_learning_compact_indices_v1" if compact_ablation else "native_cuda_learning_scale_v1","environment":_metadata(device),
        "status":"in_progress","rows":[],"skipped":[],"threshold":{},"construction":{},
        "selected_conditions":selected,
        "limitations":["Full competitive FP32 learning, batch one, no state-cap relaxation.",
            "128-step horizon and 16/64 chunks differ from earlier 32-step shard.",
            "Native active path removes only inactive projection weight loads; all intermediate and boundary validity retained.",
            "Five counterbalanced repetitions; paired ratios retained to expose variable hardware timing.",
            "No default or semantic cognition claim."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(0)
    def publish():write_report(output,report)
    publish()
    for n in dict.fromkeys(s["neurons"] for s in selected):
        selected_for_size=[s for s in selected if s["neurons"]==n]
        print("BEGIN scale",n,flush=True)
        mem=preflight(n,max(s["chunk"] for s in selected_for_size),device,compact_ablation)
        report["construction"][str(n)]=mem
        if not mem["allowed"]:
            for select in selected_for_size:
                report["skipped"].append(dict(select,reason="construction headroom",memory=mem))
            publish();continue
        cfg,drive,reward,budget=learning_workload(n,STEPS,device)
        cfg,signal=condition(cfg,reward,budget,"competitive")
        assert cfg.connectivity.edge_count==n*16 and cfg.max_delay==4
        methods={"compiled":PreparedLearningCircuit(cfg,dynamics_mode="compiled_precise",
                    projection_mode="compiled_group",learning_mode="compiled_validated")}
        if compact_ablation:
            methods["active"]=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True)
            methods["compact"]=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,compact_indices=True)
            g=cfg.connectivity
            native=methods["active"];compact=methods["compact"]
            a=(g.pre_indices,g.post_indices,native._native_delay)
            q=(*compact._native_compact_endpoints,compact._native_delay)
            assert all(x.dtype==torch.int64 and y.dtype==torch.int32 and torch.equal(x,y.long()) for x,y in zip(a,q,strict=True))
            report["index_load_layout"]={"active_bytes":sum(x.numel()*x.element_size() for x in a),
                "compact_bytes":sum(x.numel()*x.element_size() for x in q),
                "compact_private_guard_bytes":sum(x.numel()*x.element_size() for x in q),
                "canonical_graph_preserved":True,"roundtrip":"exact"}
        else:
            methods["native"]=NativeCudaChunkLearningCircuit(cfg)
            methods["active"]=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True)
        native_names=tuple(k for k in methods if k!="compiled")
        modules={k:methods[k]._native_chunk.__name__ for k in native_names}
        assert len(set(modules.values()))==2 and "_active" in modules["active"]
        if compact_ablation:assert "_i32" in modules["compact"] and "_i32" not in modules["active"]
        else:assert "_active" not in modules["native"]
        report.setdefault("native_modules",{})[str(n)]=modules
        report["threshold"][str(n)]=threshold(cfg,methods,device)
        # Drop aliases which would otherwise retain prepared circuit allocations.
        if compact_ablation:del native,compact,g,a,q
        publish()
        c=None
        for select in selected_for_size:
            chunk=select["chunk"]
            print("BEGIN row",n,chunk,flush=True)
            mem=preflight(n,chunk,device,compact_ablation)
            if not mem["allowed"]:
                report["skipped"].append(dict(select,reason="row headroom",memory=mem));publish();continue
            parity={}
            for k,c in methods.items():
                report["current"]={"condition":select,"validation":k};publish()
                parity[k]=_check(cfg,drive,signal,chunk,_ref(cfg),c.simulate)
                assert parity[k]["changed_batch_edges"]>0
                print("PASSED validation",n,chunk,k,flush=True)
            report["current"]={"condition":select,"parity":parity};publish()
            before={k:(c.native_steps,c.native_chunk_calls) for k,c in methods.items() if k!="compiled"}
            for c in methods.values():_stream(c.simulate,drive,signal,chunk)
            _sync(device)
            def counters():
                return {k:{"dynamics":c.dynamics_backend_compile_calls,
                    "projection":c.projection_backend_compile_calls,"learning":c.learning_backend_compile_calls}
                    for k,c in methods.items()}
            cb=counters()
            assert cb["compiled"]["dynamics"]>0 and cb["compiled"]["projection"]>0 and all(v>0 for v in cb["compiled"]["learning"].values())
            assert len(cb["compiled"]["learning"])==2
            assert all(cb[k]=={"dynamics":0,"projection":0,"learning":{}} for k in native_names)
            timings={k:[] for k in methods}
            orders=[]
            names=tuple(methods)
            for rep in range(REPEATS):
                order=tuple(names[(rep+j)%len(names)] for j in range(len(names)))
                if rep%2:order=tuple(reversed(order))
                orders.append(order)
                for k in order:
                    _sync(device);start=time.perf_counter()
                    state=_stream(methods[k].simulate,drive,signal,chunk)
                    _sync(device);elapsed=time.perf_counter()-start;del state
                    if not 0<elapsed<float("inf"):raise AssertionError("invalid elapsed")
                    timings[k].append(elapsed)
            ca=counters()
            assert cb==ca,"warm compilation invalidates timing"
            calls={}
            for k,(s0,c0) in before.items():
                c=methods[k]
                ss,cc=c.native_steps-s0,c.native_chunk_calls-c0
                assert ss==(REPEATS+1)*STEPS and cc==(REPEATS+1)*(STEPS//chunk)
                assert c.last_native_host_calls==1
                calls[k]={"steps":ss,"chunks":cc,"host_calls_per_chunk":1,"last_kernel_launches":c.last_native_dispatches}
            timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                "steps_s":STEPS/statistics.median(v),"neuron_steps_s":n*STEPS/statistics.median(v)}
                for k,v in timings.items()}
            pair={}
            for base,alt in (("compiled",native_names[0]),("compiled",native_names[1]),native_names):
                ratios=[x/y for x,y in zip(timings[base],timings[alt],strict=True)]
                pair[alt+"_vs_"+base]={"ratios":ratios,"median_ratio":statistics.median(ratios),
                    "faster_pairs":sum(x>1 for x in ratios),"median_throughput_ratio":timing[alt]["steps_s"]/timing[base]["steps_s"]}
            report["rows"].append(dict(select,edges=n*16,memory=mem,nonzero_reward_steps=int((signal!=0).sum()),
                negative_reward_steps=int((signal<0).sum()),parity=parity,compile_before=cb,compile_after=ca,
                native_calls=calls,sample_orders=orders,timing=timing,paired=pair))
            report.pop("current",None);publish()
            print("DONE row",n,chunk,flush=True)
        del methods,cfg,drive,reward,budget,signal
        # Avoid retaining prepared circuits via loop locals.
        del c
        gc.collect();torch.cuda.empty_cache()
    report["status"]="complete" if report["rows"] else "blocked_memory"
    publish()
    if not report["rows"]:raise RuntimeError("no measured condition")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--neurons",type=int,choices=SIZES)
    p.add_argument("--chunk",type=int,choices=CHUNKS)
    p.add_argument("--compact-ablation",action="store_true")
    args=p.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output,args.neurons,args.chunk,args.compact_ablation)


if __name__=="__main__":
    main()
