"""Full recurrent native Metal benchmark, with threshold rejection gate."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch
from core.adaptive_dynamics import AdExState, ConductanceState
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.metal_incoming_circuit import MetalIncomingFixedCircuit
from evaluation.compiled_dynamics_probe import threshold_inputs
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref, _stream
from evaluation.heterogeneous_realtime_profile import activity, parity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=16
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")


def adapter(circuit):
    def call(current,*,initial_state=None,modulator=None):
        if modulator is not None:
            raise ValueError("fixed circuit does not accept modulator")
        return circuit.simulate(current,initial_state=initial_state)
    return call


def threshold_check(cfg,native,reference):
    graph=cfg.connectivity
    n=graph.n_pre
    model=reference._model.initial_state(1,device=graph.device,dtype=graph.dtype)
    raw=threshold_inputs(reference._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
    current,v,w,ge,gi,exc,inh=raw
    zero=current.new_zeros(cfg.pending_shape(1))
    # Arbitrary native checkpoint with near-cutoff voltage, no old events.
    state=HeterogeneousCircuitState(reference._capture_neuron(AdExState(v,w),0),
        ConductanceState(ge,gi),zero,zero.clone(),reference.config_fingerprint,None)
    a=reference.simulate(current.view(1,1,n),initial_state=state)
    b=native.simulate(current.view(1,1,n),initial_state=state)
    errors={f:float((getattr(a,f)-getattr(b,f)).abs().max()) for f in FIELDS}
    mismatch=int((a.spikes!=b.spikes).sum())
    outside=int((~torch.isclose(a.voltage_mV,b.voltage_mV,rtol=1e-4,atol=2e-3)).sum())
    report={"spike_mismatches":mismatch,"outside_voltage_tolerance":outside,"max_abs_trace_errors":errors,
            "reference_spikes":int(a.spikes.sum()),"native_spikes":int(b.spikes.sum())}
    # Keep the preexisting near-threshold acceptance criterion; do not
    # record promising speed for a rejected implementation.
    if mismatch or outside:
        raise AssertionError(f"native threshold parity rejected: {report}")
    for f in FIELDS:
        torch.testing.assert_close(getattr(a,f),getattr(b,f),rtol=1e-4,atol=2e-3)
    return report


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(8,16),runs=4):
    if device.type!="mps" or not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (8,16) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=6:
        raise ValueError("invalid runs")
    report={"benchmark_kind":"native_metal_incoming_full_circuit_v1","environment":_metadata(device),
            "rows":[],"threshold":{},"limitations":[
                "Fixed-weight batch-one FP32, synthetic, full native trace and checkpoint contract.",
                "Native kernel combines delayed incoming gather, conductance and AdEx; full incoming edge traversal.",
                "One actual shader dispatch per step plus final pending rebuild, not biological or LLM ability.",
                "Compilation/setup excluded from matched warm timing and measured separately.",
                "No promotion unless precision threshold and full reference/checkpoint observed."]}
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        _sync(device);t=time.perf_counter()
        native=MetalIncomingFixedCircuit(cfg)
        _sync(device);construct_seconds=time.perf_counter()-t
        models={"dense":PreparedFixedCircuit(cfg),
                "active":PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32"),
                "compiled_precise":PreparedFixedCircuit(cfg,projection_mode="fused_dense",
                                                        dynamics_mode="compiled_precise"),
                "native":native}
        report["threshold"][str(n)]=threshold_check(cfg,native,models["dense"])
        calls={k:adapter(v) for k,v in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            ref=_ref(cfg)(drive)
            act=activity(cfg,ref,STEPS)
            for chunk in chunks:
                checks={k:parity(cfg,ref,fn,drive,None,chunk) for k,fn in calls.items()}
                if native.last_native_dispatches!=chunk+1:
                    raise AssertionError("native shader dispatch count not witnessed")
                compile_before=models["compiled_precise"].dynamics_backend_compile_calls
                if compile_before<1:
                    raise AssertionError("compiled baseline not invoked")
                samples={k:[] for k in calls}
                for rep in range(runs):
                    order=tuple(calls) if rep%2==0 else tuple(reversed(calls))
                    for k in order:
                        _sync(device);t=time.perf_counter()
                        state=_stream(calls[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t
                        del state
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid timing")
                        samples[k].append(elapsed)
                if models["compiled_precise"].dynamics_backend_compile_calls!=compile_before:
                    raise AssertionError("compiled baseline recompiled during timing")
                timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                            "steps_s":STEPS/statistics.median(v)} for k,v in samples.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"activity":act,"chunk":chunk,"parity":checks,
                    "native_dispatches_per_chunk":native.last_native_dispatches,
                    "native_constructor_seconds":construct_seconds,"timing":timing,
                    "native_vs_best":timing["native"]["steps_s"]/max(timing[k]["steps_s"] for k in calls if k!="native")})
            del ref
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device("mps"))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(report,allow_nan=False,indent=2)+"\n"
    a.output.write_text(out,encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
