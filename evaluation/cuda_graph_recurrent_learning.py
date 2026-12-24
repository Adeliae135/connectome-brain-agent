"""Diagnostic full recurrent CUDA graph replay with unchanged transaction boundary.

Uses the extracted production numerical body, including every intermediate
validity reduction, not another approximation of the circuit. The experimental
subclass stays in evaluation; no production mode or implicit fallback.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import torch
from core.adaptive_dynamics import AdExState,ConductanceState
from core.compiled_plasticity import unpack,pack
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.cuda_graph_learning_probe import GraphChunk
from evaluation.compiled_learning_circuit_benchmark import make_runtime,counts
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_device_parity,_check_prepared
from evaluation.heterogeneous_learning_scaling import _ref,_measure
from evaluation.heterogeneous_realtime_profile import parity
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
CHUNKS=(8,16)
MODES=("pair","reward","competitive")
STEPS=16


def encode(neural,syn,pending_exc,pending_inh,plasticity):
    return (neural.voltage_mV,neural.adaptation_pA,syn.excitatory_nS,syn.inhibitory_nS,
            pending_exc,pending_inh,*unpack(plasticity))


def decode(values,mode):
    v,w,exc,inh,pe,pi,*learning=values
    return AdExState(v,w),ConductanceState(exc,inh),pe,pi,pack(learning,mode)


def capture_body(runtime,start,plan):
    reward_mode=isinstance(runtime._learner,DelayedThreeFactorSTDP)
    mode="reward" if reward_mode else "pair"
    def body(initial,drive,signal):
        neural,syn,pe,pi,plasticity=decode(initial,mode)
        # The existing body writes pending rings in place. Capture on a
        # fresh ring copy, never mutate the graph input or caller checkpoint.
        result=PreparedLearningCircuit._run_tensor_chunk(
            runtime,drive,neural,syn,pe.clone(),pi.clone(),plasticity,
            start=start,modulator=signal if reward_mode else None,
            reward_active=plan if reward_mode else None)
        v,w,s,exc,inh,neural,syn,pe,pi,plasticity,valid=result
        return (v,w,s,exc,inh),(*encode(neural,syn,pe,pi,plasticity),valid)
    return body


def decode_output(outputs,mode):
    traces,final=outputs
    neural,syn,pe,pi,plasticity=decode(final[:-1],mode)
    return (*traces,neural,syn,pe,pi,plasticity,final[-1])


def validate_warmed_counts(warmed,expected):
    if not warmed["dynamics"] or not warmed["projection"] or any(warmed["learning"].get(k,0)<1 for k in expected):
        raise RuntimeError("graph warmup did not compile required kernels")


class GraphLearningDiagnostic(PreparedLearningCircuit):
    """Evaluation-only eager or precision-preserving compiled graph capture.

    Inherits the public transaction checks before and after the captured body.
    Graph registry is bounded and keyed by shape, ring offsets and schedule.
    """
    def __init__(self,cfg,*,capture_compiled=False):
        if type(capture_compiled) is not bool:
            raise TypeError("capture_compiled must be boolean")
        if cfg.connectivity.device.type!="cuda" or not torch.cuda.is_available():
            raise RuntimeError("actual CUDA required for recurrent graph; no fallback")
        if capture_compiled:
            from torch._inductor import config
            if not hasattr(config.triton,"cudagraphs") or config.triton.cudagraphs:
                raise RuntimeError("compiled graph requires explicitly disabled nested CUDAGraphs")
        options={} if not capture_compiled else dict(dynamics_mode="compiled_precise",
                    projection_mode="compiled_group",learning_mode="compiled_whole")
        super().__init__(cfg,**options)
        self._capture_compiled=capture_compiled
        self._warmed_counts={}
        self._graphs={}
        self.capture_seconds=0.

    @property
    def replays(self):
        return sum(g.replays for g in self._graphs.values())

    @property
    def captures(self):
        return len(self._graphs)

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        reward_mode=isinstance(self._learner,DelayedThreeFactorSTDP)
        if reward_mode and reward_active is None:
            raise ValueError("capture requires a proven fixed reward schedule")
        plan=tuple(reward_active) if reward_mode else (False,)*current_pA.shape[0]
        signal=modulator if reward_mode else current_pA.new_zeros(current_pA.shape[:2])
        values=encode(neural,syn,pending_exc,pending_inh,plasticity)
        key=(tuple(current_pA.shape),current_pA.dtype,current_pA.device,
             start%pending_exc.shape[0],start%self._learner.max_delay,plan)
        if key not in self._graphs:
            if self.captures>=4:
                raise ValueError("bounded recurrent graph cache exhausted; no fallback")
            _sync(current_pA.device); begin=time.perf_counter()
            warmed=None
            def record_warm():
                nonlocal warmed
                warmed=counts(self)
                if self._capture_compiled:
                    prefix="competitive" if reward_mode and self._learner.budget is not None else "reward"
                    expected={"pair"} if not reward_mode else {prefix+("_active" if x else "_zero") for x in plan}
                    validate_warmed_counts(warmed,expected)
            graph=GraphChunk(capture_body(self,start,plan),values,current_pA,signal,plan,on_warmed=record_warm)
            if warmed is None or counts(self)!=warmed:
                raise RuntimeError("compiler unexpectedly recompiled during capture")
            self._warmed_counts[key]=warmed
            _sync(current_pA.device); self.capture_seconds+=time.perf_counter()-begin
            self._graphs[key]=graph
        out=self._graphs[key](values,current_pA,signal)
        # The public _simulate_body checks the flag and validates precisely
        # the returned native checkpoint before publishing any state.
        return decode_output(out,"reward" if reward_mode else "pair")


@torch.no_grad()
def run(device,*,sizes=SIZES,modes=MODES,chunks=CHUNKS,runs=2,capture_compiled=False,on_row=None):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required; no fallback")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in CHUNKS for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid chunks or repetitions")
    if type(capture_compiled) is not bool:
        raise TypeError("capture_compiled must be boolean")
    # Use the same explicit no-nested-CUDAGraph compiler configuration for
    # the plain compiled baseline and the compiled graph candidate.
    guard=nullcontext()
    if capture_compiled:
        from torch._inductor import config
        if not hasattr(config.triton,"cudagraphs"):
            raise RuntimeError("Inductor nested graph configuration unavailable")
        guard=config.patch({"triton.cudagraphs":False})
    with guard:
        return _run(device,sizes,modes,chunks,runs,capture_compiled,on_row)


def _run(device,sizes,modes,chunks,runs,capture_compiled,on_row):
    import torch._dynamo as dynamo
    report={"benchmark_kind":"cuda_graph_compiled_recurrent_v1" if capture_compiled else "cuda_graph_recurrent_learning_v1","environment":_metadata(device),"rows":[],
            "config":{"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"steps":STEPS,"runs":runs,"capture_compiled":capture_compiled,"nested_cudagraphs_disabled":capture_compiled},
            "accelerator_small_reference":_device_parity(device),
            "limitations":["Actual full recurrent path with trace and validated final checkpoint, synthetic workloads only.",
             ("Graph captures the same precise compiled numerical body as the compiled baseline; nested compiler graphs disabled." if capture_compiled else "Graph captures eager dense numerical body; eager baseline same math. Best known precise compiled path also measured separately."),
             "All public input, static graph, aggregate validity and output checkpoint checks are unchanged; graph copies input/output tensors.",
             "Changing drive and reward signs, checkpoint restore and retained-snapshot checks precede timing; no graph speed on rejected capture."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            ref=_ref(cfg)
            original=ref(drive,modulator=signal)
            changed_drive=drive.flip(0).contiguous()*.75
            changed_signal=None if signal is None else -signal
            changed=ref(changed_drive,modulator=changed_signal)
            dynamo.reset()
            eager=PreparedLearningCircuit(cfg).simulate
            compiled,compiled_call=make_runtime(cfg,"compiled_whole")
            first=compiled_call(drive,modulator=signal); del first
            compiled_counts=counts(compiled)
            expected={"pair"} if mode=="pair" else {mode+"_zero",mode+"_active"}
            if not compiled_counts["dynamics"] or not compiled_counts["projection"] or set(compiled_counts["learning"])!=expected or min(compiled_counts["learning"].values())<1:
                raise AssertionError("compiled comparison did not exercise all expected kernels")
            for chunk in chunks:
                row={"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk}
                row["eager_parity"]=parity(cfg,original,eager,drive,signal,chunk)
                row["compiled_parity"]=parity(cfg,original,compiled_call,drive,signal,chunk)
                row["eager"]=_measure(eager,drive,signal,chunk,runs)
                before=counts(compiled)
                row["compiled"]=_measure(compiled_call,drive,signal,chunk,runs)
                if counts(compiled)!=before:
                    raise AssertionError("compiled comparison recompiled during warm measurement")
                row["compiled_counts"]=before
                graph=None
                try:
                    graph=GraphLearningDiagnostic(cfg,capture_compiled=capture_compiled)
                    row["graph_parity"]=parity(cfg,original,graph.simulate,drive,signal,chunk)
                    row["changed_parity"]=parity(cfg,changed,graph.simulate,changed_drive,changed_signal,chunk)
                    one=drive[:chunk]; two=changed_drive[:chunk]
                    r1=None if signal is None else signal[:chunk]
                    r2=None if changed_signal is None else changed_signal[:chunk]
                    first=graph.simulate(one,modulator=r1)
                    # Always serialize and restore, even on the 16-step case.
                    sections=first.final_state.to_sections(cfg)
                    restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=chunk)
                    second=graph.simulate(two,initial_state=restored,modulator=r2)
                    del sections,restored
                    reference_first=ref(one,modulator=r1)
                    reference_second=ref(two,initial_state=reference_first.final_state,modulator=r2)
                    # Retained first trace and full checkpoint must not be
                    # overwritten by reusing graph-managed buffers.
                    row["retained_snapshot_error"]=_check_prepared(reference_first,first,cfg)
                    row["changed_continuation_error"]=_check_prepared(reference_second,second,cfg)
                    del first,second,reference_first,reference_second
                    capture_count=graph.captures; replay_count=graph.replays
                    graph_counts=counts(graph)
                    if capture_count<1:
                        raise AssertionError("actual graph capture absent")
                    timing=_measure(graph.simulate,drive,signal,chunk,runs)
                    if graph.captures!=capture_count or graph.replays<=replay_count or counts(graph)!=graph_counts:
                        raise AssertionError("warm graph was recaptured or not replayed")
                    row.update(status="graph_ok",graph=timing,captures=capture_count,
                        warm_replays=graph.replays-replay_count,capture_seconds=graph.capture_seconds,
                        graph_compiler_counts=graph_counts,restored_changed_continuation="passed",
                        per_capture_warmed_counts=list(graph._warmed_counts.values()),
                        graph_vs_eager=row["eager"]["median_seconds"]/timing["median_seconds"],
                        graph_vs_compiled=row["compiled"]["median_seconds"]/timing["median_seconds"])
                except Exception as exc:
                    row["status"]="graph_error"
                    row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                finally:
                    graph=None
                report["rows"].append(row)
                if on_row is not None:
                    on_row(report)
            del eager,compiled,compiled_call,original,changed
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--capture-compiled",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def persist(report):
        temporary=a.output.with_suffix(a.output.suffix+".tmp")
        temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        temporary.replace(a.output)
    report=run(torch.device("cuda"),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs,
               capture_compiled=a.capture_compiled,on_row=persist)
    persist(report)
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
