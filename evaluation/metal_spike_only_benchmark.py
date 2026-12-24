"""Actual Metal spike-only vs full-trace native SELL, fixed arithmetic unchanged."""
from __future__ import annotations
import argparse,json,math,statistics,time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.adaptive_dynamics import AdExState,ConductanceState
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit
from evaluation.metal_spike_only_circuit import MetalSpikeOnlyCircuit
from evaluation.metal_byte_sell_benchmark import preflight,FIELDS
from evaluation.metal_incoming_benchmark import threshold_inputs
from evaluation.heterogeneous_circuit_benchmark import _assert_sections,_sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=512


def threshold_check(cfg,full,spike,dense):
    graph=cfg.connectivity
    model=dense._model.initial_state(1,device=graph.device,dtype=graph.dtype)
    current,v,w,ge,gi,exc,inh=threshold_inputs(dense._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
    zero=current.new_zeros(cfg.pending_shape(1))
    state=HeterogeneousCircuitState(dense._capture_neuron(AdExState(v,w),0),
        ConductanceState(ge,gi),zero,zero.clone(),dense.config_fingerprint,None)
    inp=current.view(1,1,graph.n_pre)
    a=dense.simulate(inp,initial_state=state)
    b=full.simulate(inp,initial_state=state);c=spike.simulate_spikes(inp,initial_state=state)
    assert torch.equal(a.spikes,b.spikes) and torch.equal(b.spikes,c.spikes)
    for field in FIELDS:
        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),c.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    _assert_sections(b.final_state.to_sections(cfg),c.final_state.to_sections(cfg),rtol=0,atol=0)
    return {"spike_mismatches":0,"reference_spikes":int(a.spikes.sum()),"exact_native_checkpoint":True}


def check_streaming(cfg,dense,full,spike,drive,chunk,reference_chunk=32):
    ref_state=full_state=spike_state=None
    restored=False;errors=dict.fromkeys(FIELDS,0.)
    for offset in range(0,len(drive),chunk):
        inp=drive[offset:offset+chunk]
        a=full.simulate(inp,initial_state=full_state)
        b=spike.simulate_spikes(inp,initial_state=spike_state)
        assert torch.equal(a.spikes,b.spikes)
        assert not any(hasattr(b,k) for k in FIELDS)
        for j in range(0,len(inp),reference_chunk):
            cur=inp[j:j+reference_chunk]
            ref=dense.simulate(cur,initial_state=ref_state)
            ref_state=ref.final_state
            for k in FIELDS:
                p=getattr(a,k)[j:j+len(cur)];q=getattr(ref,k)
                torch.testing.assert_close(p,q,rtol=1e-4,atol=2e-3)
                errors[k]=max(errors[k],float((p-q).abs().max()))
            assert torch.equal(a.spikes[j:j+len(cur)],ref.spikes)
            del ref,p,q
        full_state=a.final_state;spike_state=b.final_state
        fa=full_state.to_sections(cfg);sb=spike_state.to_sections(cfg)
        _assert_sections(fa,sb,rtol=0,atol=0)
        _assert_sections(ref_state.to_sections(cfg),sb,rtol=1e-4,atol=2e-3)
        if not restored and offset+len(inp)<len(drive):
            spike_state=HeterogeneousCircuitState.from_sections(sb,cfg,expected_logical_step=offset+len(inp))
            restored=True
        del a,b,fa,sb
    if chunk<len(drive): assert restored
    return {"spike_mismatches":0,"exact_native_checkpoint":True,
            "full_reference_trace_errors":errors,"restored_continuation":"passed" if restored else "single_chunk"}


def timed(fn,drive,chunk,device):
    _sync(device);t=time.perf_counter();state=None
    for offset in range(0,len(drive),chunk):
        out=fn(drive[offset:offset+chunk],initial_state=state)
        state=out.final_state
        del out
    _sync(device);elapsed=time.perf_counter()-t
    assert math.isfinite(elapsed) and elapsed>0
    return elapsed


@torch.no_grad()
def run(device):
    if device.type!="mps" or not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_spike_only_readout_v1","environment":_metadata(device),
        "rows":[],"skipped":[],"threshold":{},"limitations":[
            "Fixed FP32 full neuron/synapse recurrence, exact spikes and canonical checkpoint.",
            "Separate output contract: spikes+checkpoint only, no analog time series.",
            "Compare full analog trace separately; no change to dt, substeps, dynamics, validation or learning.",
            "No default or cognition claim."]}
    for n in (4096,65536):
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg);full=MetalByteSellFixedCircuit(cfg);spike=MetalSpikeOnlyCircuit(cfg)
        report["threshold"][str(n)]=threshold_check(cfg,full,spike,dense)
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            for chunk in (256,512):
                memory=preflight(n,chunk)
                if not memory["allowed"]:
                    report["skipped"].append({"neurons":n,"chunk":chunk,"activity_regime":regime,
                        "reason":"insufficient_measured_headroom","memory":memory});continue
                parity=check_streaming(cfg,dense,full,spike,drive,chunk)
                assert full.last_analog_trace_bytes==16*n*chunk and spike.last_analog_trace_bytes==4
                assert full.last_native_dispatches==spike.last_native_dispatches==chunk+1
                fns={"full_analog":full.simulate,"spikes_checkpoint":spike.simulate_spikes}
                samples={k:[] for k in fns}
                for rep in range(3):
                    for k in tuple(fns) if rep%2==0 else tuple(reversed(fns)):
                        samples[k].append(timed(fns[k],drive,chunk,device))
                times={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                           "steps_s":STEPS/statistics.median(v)} for k,v in samples.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"chunk":chunk,
                    "activity_regime":regime,"parity":parity,"memory_preflight":memory,
                    "full_analog_buffer_bytes":full.last_analog_trace_bytes,
                    "spike_only_dummy_buffer_bytes":spike.last_analog_trace_bytes,
                    "native_dispatches_per_chunk":chunk+1,"timing":times,
                    "spike_only_vs_full":times["spikes_checkpoint"]["steps_s"]/times["full_analog"]["steps_s"]})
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
