"""Native Metal single-pass SELL, complete analog output and extended chunks."""
from __future__ import annotations
import argparse,json,math,statistics,time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.metal_single_pass_sell_circuit import MetalSinglePassSellCircuit
from evaluation.metal_skip_inactive_sell_circuit import MetalSkipInactiveSellCircuit
from evaluation.metal_byte_sell_benchmark import preflight,check_streaming
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=1024

@torch.no_grad()
def run(device):
    if device.type!="mps" or not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_single_pass_sell_v1","environment":_metadata(device),
        "rows":[],"skipped":[],"threshold":{},"limitations":[
            "Fixed batch-one FP32 full analog trace and native checkpoint; same dt and substeps.",
            "Both variants skip zero-event weight loads; candidate reads each packed key once and flushes group sums in unchanged order.",
            "Inactive fraction is measured from actual emitted spikes; not an estimate of measured GPU memory transactions.",
            "Matched warm timings; reference chunks capped at 32 steps, all states checked.",
            "No default or cognition claim."]}
    for n in (4096,65536):
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        old=MetalSkipInactiveSellCircuit(cfg);candidate=MetalSinglePassSellCircuit(cfg)
        models={"skip_inactive":old,"single_pass":candidate}
        report["threshold"][str(n)]={k:threshold_check(cfg,c,dense) for k,c in models.items()}
        fns={k:adapter(c) for k,c in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            # Untimed, bounded reference activity. Preserve spike counts from
            # every step and exact per-source outgoing fanout.
            out_degree=torch.bincount(cfg.connectivity.pre_indices.cpu().long(),minlength=n)
            state=None;emitted=0;edge_events=0
            for start in range(0,STEPS,32):
                ref=dense.simulate(drive[start:start+32],initial_state=state)
                state=ref.final_state
                events=ref.spikes.cpu()
                emitted+=int(events.sum())
                edge_events+=int((events.to(torch.int64)*out_degree).sum())
                del events
                del ref
            del state
            for chunk in (512,1024):
                mem=preflight(n,chunk)
                if not mem["allowed"]:
                    report["skipped"].append({"neurons":n,"activity_regime":regime,"chunk":chunk,
                        "reason":"insufficient_measured_headroom","memory":mem});continue
                checks={k:check_streaming(cfg,dense,c,drive,chunk) for k,c in models.items()}
                assert old.last_native_dispatches==candidate.last_native_dispatches==chunk+1
                assert old.last_spike_history_bytes==candidate.last_spike_history_bytes==n*chunk
                assert old.last_analog_trace_bytes==candidate.last_analog_trace_bytes==16*n*chunk
                samples={k:[] for k in fns}
                for rep in range(3):
                    for k in tuple(fns) if rep%2==0 else tuple(reversed(fns)):
                        _sync(device);t=time.perf_counter()
                        out=_stream(fns[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t;del out
                        assert math.isfinite(elapsed) and elapsed>0
                        samples[k].append(elapsed)
                times={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                           "steps_s":STEPS/statistics.median(v)} for k,v in samples.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"chunk":chunk,"memory_preflight":mem,
                    "spike_fraction":emitted/(STEPS*n),
                    "potential_outgoing_event_fraction":edge_events/(STEPS*max(1,cfg.connectivity.edge_count)),
                    "full_analog_buffer_bytes":candidate.last_analog_trace_bytes,
                    "native_dispatches_per_chunk":chunk+1,"parity":checks,"timing":times,
                    "single_pass_vs_base":times["single_pass"]["steps_s"]/times["skip_inactive"]["steps_s"]})
            torch.mps.empty_cache()
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    result=run(torch.device("mps"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(result,indent=2,allow_nan=False)+"\n"
    args.output.write_text(out,encoding="utf-8");print(out)

if __name__=="__main__":
    main()
