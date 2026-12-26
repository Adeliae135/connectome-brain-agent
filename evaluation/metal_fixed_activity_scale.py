"""Matched fixed-weight Metal inference scaling, no learning or default changes."""
from __future__ import annotations

import argparse
import gc
import math
import statistics
import time
from pathlib import Path

import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.metal_skip_inactive_sell_circuit import MetalSkipInactiveSellCircuit
from evaluation.metal_single_pass_sell_circuit import MetalSinglePassSellCircuit
from evaluation.metal_byte_sell_benchmark import preflight, check_streaming
from evaluation.metal_incoming_benchmark import threshold_check, adapter
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.native_metal_launch_geometry import sample_orders, paired_selection
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections

SIZES = (4096, 65536, 131072, 262144)
STEPS, CHUNK, TILE, DEGREE = 512, 256, 32, 16
REGIMES = ("sparse", "stress")
NAMES = ("base", "single")


def construction_plan(n):
    if type(n) is not int or n not in SIZES:
        raise ValueError("unsupported bounded inference size")
    # Retain scaled native CUDA construction estimate on unified memory:
    # the sum is conservative because host and device reservations may overlap.
    host = n * STEPS * 12 + n * DEGREE * 128 + n * 256 + 256 * 1024**2
    device = n * STEPS * 4 + n * DEGREE * 64 + n * 128 + 256 * 1024**2
    return dict(neurons=n, edges=n*DEGREE, steps=STEPS, chunk=CHUNK,
                host_required_bytes=host, device_required_bytes=device,
                unified_required_bytes=host+device)


def construction_preflight(n):
    import psutil
    plan = construction_plan(n)
    host = int(psutil.virtual_memory().available)
    recommended = int(torch.mps.recommended_max_memory())
    driver = int(torch.mps.driver_allocated_memory())
    return dict(plan, host_available_bytes=host, mps_recommended_bytes=recommended,
                mps_driver_allocated_bytes=driver,
                allowed=min(host, max(0, recommended-driver))>=plan["unified_required_bytes"])


def activity_metrics(n, edges, steps, emitted, event_count):
    if any(type(x) is not int for x in (n,edges,steps,emitted,event_count)):
        raise TypeError("activity counts must be integers")
    if min(n,edges,steps)<=0 or not 0<=emitted<=n*steps or not 0<=event_count<=edges*steps:
        raise ValueError("activity counts outside observed domain")
    return dict(spikes=emitted, spike_positions=n*steps, spike_fraction=emitted/(n*steps),
                potential_outgoing_edge_events=event_count, dense_edge_visits=edges*steps,
                potential_outgoing_event_fraction=event_count/(edges*steps))


@torch.no_grad()
def reference_activity(cfg, dense, drive):
    n = cfg.connectivity.n_pre
    degree = torch.bincount(cfg.connectivity.pre_indices.cpu().long(), minlength=n)
    state = None
    emitted = event_count = 0
    for i in range(0,len(drive),TILE):
        ref = dense.simulate(drive[i:i+TILE],initial_state=state)
        state = ref.final_state
        events = ref.spikes.cpu()
        emitted += int(events.sum())
        event_count += int((events.to(torch.int64)*degree).sum())
        del events, ref
    del state
    return activity_metrics(n,cfg.connectivity.edge_count,len(drive),emitted,event_count)


@torch.no_grad()
def exact_boundary_check(cfg, models, drive):
    # Preserve separate state and explicit canonical restore for each path.
    # Discard each full trace before advancing the other path.
    states = dict.fromkeys(NAMES)
    for start in range(0,len(drive),CHUNK):
        inp = drive[start:start+CHUNK]
        sections = {}
        for k in NAMES:
            out = models[k].simulate(inp,initial_state=states[k])
            state = out.final_state
            canonical = state.to_sections(cfg)
            sections[k] = cpu_sections(canonical)
            if start+len(inp)<len(drive):
                state = HeterogeneousCircuitState.from_sections(
                    canonical,cfg,expected_logical_step=start+len(inp))
            states[k] = state
            del out, canonical, state
        assert_exact_sections(sections["base"],sections["single"])
        del sections
    return "passed"


def validate_report(d, n):
    assert d["kind"]=="metal_fixed_activity_scale_v1" and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,degree=DEGREE)
    c=d["construction"]
    assert all(c[k]==v for k,v in construction_plan(n).items())
    assert c["allowed"] == (min(c["host_available_bytes"],max(0,c["mps_recommended_bytes"]-c["mps_driver_allocated_bytes"]))>=c["unified_required_bytes"])
    seen=[]
    for row in d["rows"]:
        assert c["allowed"]
        seen.append(row["regime"])
        a=row["activity"]
        assert a==activity_metrics(n,n*DEGREE,STEPS,a["spikes"],a["potential_outgoing_edge_events"])
        m=row["memory_preflight"]
        assert m["allowed"] and min(m["host_available_bytes"],m["mps_recommended_remaining_bytes"])>=m["estimated_headroom_required_bytes"]
        assert m["estimated_headroom_required_bytes"]==2*(n*CHUNK*25+n*TILE*25)+128*1024**2
        assert row["native_dispatches_per_chunk"]==CHUNK+1
        assert row["full_analog_buffer_bytes"]==16*n*CHUNK
        assert set(row["dense_reference"])==set(NAMES)
        for p in row["dense_reference"].values():
            assert p["spike_mismatches"]==0 and p["full_trace_and_checkpoint"]==p["restored_continuation"]=="passed"
            assert all(math.isfinite(v) and v>=0 for v in p["max_abs_trace_errors"].values())
        p=row["native_exact"]
        assert p["spike_mismatches"]==0 and p["full_trace_and_checkpoint"]==p["restored_continuation"]=="passed"
        assert not any(p["max_abs_trace_errors"].values())
        assert row["native_exact_boundaries"]=="passed"
        assert set(row["timing"])==set(NAMES)
        for t in row["timing"].values():
            samples=t["samples_seconds"]
            assert len(samples)==5 and all(math.isfinite(x) and x>0 for x in samples)
            ms=statistics.median(samples)
            assert math.isclose(t["median_seconds"],ms) and math.isclose(t["steps_s"],STEPS/ms)
            assert math.isclose(t["neuron_steps_s"],n*STEPS/ms)
            assert math.isclose(t["potential_outgoing_events_s"],a["potential_outgoing_edge_events"]/ms)
        assert row["sample_orders"]==sample_orders(NAMES)
        paired,selected=paired_selection(row["timing"],NAMES)
        assert row["paired"]==paired and row["selection"]==selected
    for skip in d["skipped"]:
        seen.append(skip["regime"])
        assert not skip["memory"]["allowed"]
        assert skip["reason"] in ("insufficient_construction_headroom","insufficient_measured_headroom")
    assert sorted(seen)==sorted(REGIMES)
    if d["rows"]:
        assert set(d["threshold"])==set(NAMES)
        assert d["threshold"]["base"]==d["threshold"]["single"]
        th=d["threshold"]["base"]
        assert th["spike_mismatches"]==th["outside_voltage_tolerance"]==0
        assert th["reference_spikes"]==th["native_spikes"] and 0<th["native_spikes"]<=n
        if n in (4096,65536):
            assert th["native_spikes"]=={4096:1820,65536:29126}[n]


@torch.no_grad()
def run(n, output):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    condition_report=dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,degree=DEGREE)
    report=dict(kind="metal_fixed_activity_scale_v1",status="in_progress",environment=_metadata(device),
                condition=condition_report,construction=construction_preflight(n),rows=[],skipped=[],threshold={},
                limitations=["Same fixed-weight full analog FP32 simulation and degree16 at every scale.",
                             "Outgoing event counts are from actual spikes, not hardware transactions.",
                             "No throughput claim for refused workloads; no defaults or cognition claim."])
    def publish():
        write_report(output,report)
    publish()
    mem=report["construction"]
    if not mem["allowed"]:
        report["skipped"]=[dict(regime=r,reason="insufficient_construction_headroom",memory=mem) for r in REGIMES]
        report["status"]="complete";validate_report(report,n);publish()
        return
    cfg, stress, reward, budget=learning_workload(n,STEPS,device)
    cfg,_=condition(cfg,reward,budget,"fixed")
    assert cfg.connectivity.edge_count==n*DEGREE
    dense=PreparedFixedCircuit(cfg)
    models={"base":MetalSkipInactiveSellCircuit(cfg),"single":MetalSinglePassSellCircuit(cfg)}
    fns={name:adapter(c) for name,c in models.items()}
    report["threshold"]={k:threshold_check(cfg,c,dense) for k,c in models.items()}
    publish()
    for regime in REGIMES:
        drive=sparse_drive(stress) if regime=="sparse" else stress
        m=preflight(n,CHUNK,reference_chunk=TILE)
        if not m["allowed"]:
            report["skipped"].append(dict(regime=regime,reason="insufficient_measured_headroom",memory=m))
            publish();del drive
            continue
        counts=reference_activity(cfg,dense,drive)
        dense_checks={k:check_streaming(cfg,dense,c,drive,CHUNK,reference_chunk=TILE) for k,c in models.items()}
        exact=check_streaming(cfg,models["base"],models["single"],drive,CHUNK,reference_chunk=TILE)
        assert not any(exact["max_abs_trace_errors"].values())
        exact_boundaries=exact_boundary_check(cfg,models,drive)
        # Verify restored continuation and full trace at the original chunk shape.
        assert models["single"].last_native_dispatches==CHUNK+1
        assert models["single"].last_analog_trace_bytes==16*n*CHUNK
        samples={k:[] for k in NAMES}
        orders=sample_orders(NAMES)
        for order in orders:
            for k in order:
                _sync(device);start=time.perf_counter()
                out=_stream(fns[k],drive,None,CHUNK)
                _sync(device);elapsed=time.perf_counter()-start;del out
                assert math.isfinite(elapsed) and elapsed>0
                samples[k].append(elapsed)
        times={}
        for k,s in samples.items():
            sec=statistics.median(s)
            times[k]=dict(samples_seconds=s,median_seconds=sec,steps_s=STEPS/sec,
                         neuron_steps_s=n*STEPS/sec,potential_outgoing_events_s=counts["potential_outgoing_edge_events"]/sec)
        paired,selected=paired_selection(times,NAMES)
        report["rows"].append(dict(regime=regime,activity=counts,memory_preflight=m,dense_reference=dense_checks,
            native_exact=exact,native_exact_boundaries=exact_boundaries,native_dispatches_per_chunk=CHUNK+1,full_analog_buffer_bytes=16*n*CHUNK,
            timing=times,sample_orders=orders,paired=paired,selection=selected))
        publish()
        del drive;gc.collect();torch.mps.empty_cache()
    report["status"]="complete";validate_report(report,n);publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons",type=int,required=True,choices=SIZES)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    if a.output.exists():raise FileExistsError("refuse to overwrite measurement evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.neurons,a.output)


if __name__=="__main__":
    main()
