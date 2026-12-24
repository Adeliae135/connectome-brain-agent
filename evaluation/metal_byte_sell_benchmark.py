"""Native Metal byte spike history with extended full-trace chunks."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.metal_sell_circuit import MetalSellFixedCircuit
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=256
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")


def preflight(n,chunk,*,reference_chunk=32):
    # Conservative explicit live-buffer estimate, not allocator peak or
    # device capacity. Full candidate trace and streaming reference coexist.
    # Only the dedicated benchmark needs psutil; core tests need no extra dependency.
    import psutil
    available_host=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory())
    active=int(torch.mps.current_allocated_memory())
    available_mps=max(0,recommended-active)
    estimate=2*(n*chunk*25+n*reference_chunk*25)+128*1024**2
    return {"allowed":available_host>=estimate and available_mps>=estimate,
            "estimated_headroom_required_bytes":estimate,
            "host_available_bytes":available_host,"mps_recommended_remaining_bytes":available_mps}


def check_streaming(cfg,reference,candidate,drive,chunk,reference_chunk=32):
    """Full candidate trace vs capped native dense reference chunks.

    Keeps at most one candidate chunk and one short dense trace live while
    comparing every timestep/field. Check canonical checkpoint at every
    candidate boundary and restore explicitly before its next chunk.
    """
    reference_state=candidate_state=None
    errors=dict.fromkeys(FIELDS,0.)
    restored=False
    for offset in range(0,len(drive),chunk):
        inp=drive[offset:offset+chunk]
        out=candidate.simulate(inp,initial_state=candidate_state)
        for j in range(0,len(inp),reference_chunk):
            current=inp[j:j+reference_chunk]
            ref=reference.simulate(current,initial_state=reference_state)
            reference_state=ref.final_state
            for field in FIELDS:
                a=getattr(out,field)[j:j+len(current)]
                b=getattr(ref,field)
                torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
                errors[field]=max(errors[field],float((a-b).abs().max()))
            if not torch.equal(out.spikes[j:j+len(current)],ref.spikes):
                raise AssertionError("extended streaming spike mismatch")
            del ref,a,b
        candidate_state=out.final_state
        a,b=candidate_state.to_sections(cfg),reference_state.to_sections(cfg)
        _assert_sections(a,b,rtol=1e-4,atol=2e-3)
        if not restored and offset+len(inp)<len(drive):
            candidate_state=HeterogeneousCircuitState.from_sections(a,cfg,expected_logical_step=offset+len(inp))
            restored=True
        del a,b,out
    if chunk<len(drive) and not restored:
        raise AssertionError("checkpoint restore not exercised")
    return {"full_trace_and_checkpoint":"passed","spike_mismatches":0,
            "max_abs_trace_errors":errors,"restored_continuation":"passed" if restored else "single_chunk"}


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(64,128,256),runs=3):
    if device.type!="mps" or not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (64,128,256) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=4:
        raise ValueError("invalid runs")
    report={"benchmark_kind":"native_metal_byte_history_extended_chunks_v1","environment":_metadata(device),
            "rows":[],"skipped":[],"threshold":{},"limitations":[
                "Full traces, native checkpoints, fixed FP32 batch-one, same dt and substeps.",
                "Only physical binary spike history changes 32-bit to 8-bit; all equations untouched.",
                "Larger chunks amortize boundary work while increasing trace memory and latency.",
                "Bounded 32-step dense reference streaming checks every trace value and checkpoint.",
                "Memory headroom is conservative estimate, not allocator peak or hardware capacity.",
                "No default change or cognition claim."]}
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        stock=PreparedFixedCircuit(cfg,projection_mode="fused_dense",dynamics_mode="compiled_precise")
        old=MetalSellFixedCircuit(cfg)
        byte=MetalByteSellFixedCircuit(cfg)
        report["threshold"][str(n)]={"sell_int32":threshold_check(cfg,old,dense),
                                     "sell_byte":threshold_check(cfg,byte,dense)}
        models={"compiled_precise":stock,"sell_int32":old,"sell_byte":byte}
        fns={k:adapter(c) for k,c in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            for chunk in chunks:
                memory=preflight(n,chunk)
                if not memory["allowed"]:
                    report["skipped"].append({"neurons":n,"chunk":chunk,"activity_regime":regime,
                        "reason":"insufficient_measured_headroom","memory":memory})
                    continue
                checks={k:check_streaming(cfg,dense,c,drive,chunk) for k,c in models.items()}
                assert old.last_spike_history_bytes==4*n*chunk
                assert byte.last_spike_history_bytes==n*chunk
                assert old.last_native_dispatches==byte.last_native_dispatches==chunk+1
                before=stock.dynamics_backend_compile_calls
                if before<1:
                    raise AssertionError("compiled baseline not invoked")
                times={k:[] for k in fns}
                for rep in range(runs):
                    order=tuple(fns) if rep%2==0 else tuple(reversed(fns))
                    for k in order:
                        _sync(device);t=time.perf_counter()
                        out=_stream(fns[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t
                        del out
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid timing")
                        times[k].append(elapsed)
                if stock.dynamics_backend_compile_calls!=before:
                    raise AssertionError("compiled baseline recompiled")
                timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                            "steps_s":STEPS/statistics.median(v)} for k,v in times.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"chunk":chunk,"memory_preflight":memory,
                    "full_trace_logical_bytes":chunk*n*17,"int32_history_bytes":old.last_spike_history_bytes,
                    "byte_history_bytes":byte.last_spike_history_bytes,
                    "native_dispatches_per_chunk":chunk+1,"parity":checks,"timing":timing,
                    "byte_vs_int32":timing["sell_byte"]["steps_s"]/timing["sell_int32"]["steps_s"],
                    "byte_vs_compiled":timing["sell_byte"]["steps_s"]/timing["compiled_precise"]["steps_s"]})
            # Release cached allocator blocks between activity regimes only,
            # never inside timed samples.
            torch.mps.empty_cache()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device("mps"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(report,indent=2,allow_nan=False)+"\n"
    args.output.write_text(out,encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
