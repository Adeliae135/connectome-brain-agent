"""Matched streamed fixed inference to 262K with graph-certified admission."""
from __future__ import annotations

import argparse
import gc
import math
import statistics
import time
from pathlib import Path
from dataclasses import replace

import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.metal_packed_group_end_flag_sell_circuit import MetalPackedGroupEndFlagSellCircuit
from evaluation.metal_intrinsic_dictionary_sell_circuit import MetalIntrinsicDictionarySellCircuit
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import MetalBlockWeightPaletteDictionarySellCircuit
from evaluation.metal_wide_split_palette_key_sell_circuit import MetalWideSplitPaletteKeySellCircuit, planned_sell_slots, source_high_bits
from evaluation.metal_byte_sell_benchmark import preflight, FIELDS
from evaluation.metal_fixed_streamed_drive import fixed_chunks, verify_fixed_drive
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.heterogeneous_circuit_benchmark import _sync, _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.native_metal_launch_geometry import sample_orders, paired_selection
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections

SIZES = (131072, 262144)
STEPS, CHUNK, TILE, DEGREE = 512, 64, 32, 16
REGIMES = ("sparse", "stress")
NAMES = ("base", "split")
FLAG_RESERVE=2*CHUNK*4

def intrinsic_reserve(n,slots):
    if type(slots) is not int or not n*DEGREE<=slots<=((n+31)//32)*32*255 or slots%32:
        raise ValueError("invalid certified padded slot count")
    return 1024*n+8*n*DEGREE+68*slots
DELAYS=4
LOCAL_VALUES=32

def group_reserve(n):
    return n*2*DELAYS*(8*3+4*2)+2*n*DEGREE*8


def packed_reserve(n):
    return n*(8*8*3+2*4*2)


def graph_plan(n):
    if type(n) is not int or n not in SIZES:
        raise ValueError("unsupported bounded inference size")
    # Retain scaled native CUDA construction estimate on unified memory:
    # the sum is conservative because host and device reservations may overlap.
    host = n * CHUNK * 12 + n * DEGREE * 128 + n * 256 + 256 * 1024**2 + 4*n
    device = n * CHUNK * 4 + n * DEGREE * 64 + n * 128 + 256 * 1024**2
    return dict(neurons=n, edges=n*DEGREE, steps=STEPS, chunk=CHUNK,
                host_required_bytes=host, device_required_bytes=device,
                max_generated_drive_bytes=4*n*CHUNK,base_cpu_bytes=4*n,
                unified_required_bytes=host+device)


def construction_plan(n,slots):
    p=graph_plan(n)
    p.update(padded_slots=slots,flag_reserve_bytes=FLAG_RESERVE,group_reserve_bytes=group_reserve(n),
             packed_reserve_bytes=packed_reserve(n),intrinsic_reserve_bytes=intrinsic_reserve(n,slots))
    p["unified_required_bytes"]+=FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n,slots)
    return p

def construction_preflight(n,slots=None):
    import psutil
    plan = graph_plan(n) if slots is None else construction_plan(n,slots)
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
def reference_activity(cfg, dense, base, regime):
    n = cfg.connectivity.n_pre
    degree = torch.bincount(cfg.connectivity.pre_indices.cpu().long(), minlength=n)
    state = None
    emitted = event_count = 0
    for i,current in fixed_chunks(base,STEPS,TILE,regime,cfg.connectivity.device):
        ref = dense.simulate(current,initial_state=state)
        state = ref.final_state
        events = ref.spikes.cpu()
        emitted += int(events.sum())
        event_count += int((events.to(torch.int64)*degree).sum())
        del events, ref, current
    del state
    return activity_metrics(n,cfg.connectivity.edge_count,STEPS,emitted,event_count)


@torch.no_grad()
def exact_boundary_check(cfg, models, base, regime):
    # Preserve separate state and explicit canonical restore for each path.
    # Discard each full trace before advancing the other path.
    states = dict.fromkeys(NAMES)
    flags_chunks=[]
    for start,inp in fixed_chunks(base,STEPS,CHUNK,regime,cfg.connectivity.device):
        sections = {}
        for k in NAMES:
            out = models[k].simulate(inp,initial_state=states[k])
            flags=models[k].last_activity_flags
            expected=out.spikes.reshape(len(inp),-1).any(dim=1).to(torch.int32)
            assert torch.equal(flags,expected)
            if k=="split":
                flags_chunks.append(flags.cpu().tolist())
            state = out.final_state
            canonical = state.to_sections(cfg)
            sections[k] = cpu_sections(canonical)
            if start+len(inp)<STEPS:
                state = HeterogeneousCircuitState.from_sections(
                    canonical,cfg,expected_logical_step=start+len(inp))
            states[k] = state
            del out, canonical, state
        assert_exact_sections(sections["base"],sections["split"])
        del sections,inp
    return {"checkpoint":"passed","flag_exact":"passed","flags_chunks":flags_chunks}



@torch.no_grad()
def check_streaming_generated(cfg,reference,candidate,base,regime):
    # Same full trace and boundary checks as the earlier materialized
    # check_streaming, but the exact current chunk is generated lazily.
    reference_state=candidate_state=None
    errors=dict.fromkeys(FIELDS,0.)
    restored=False
    for offset,inp in fixed_chunks(base,STEPS,CHUNK,regime,cfg.connectivity.device):
        out=candidate.simulate(inp,initial_state=candidate_state)
        for j in range(0,len(inp),TILE):
            current=inp[j:j+TILE]
            ref=reference.simulate(current,initial_state=reference_state)
            reference_state=ref.final_state
            for field in FIELDS:
                a=getattr(out,field)[j:j+len(current)]
                b=getattr(ref,field)
                torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
                errors[field]=max(errors[field],float((a-b).abs().max()))
            if not torch.equal(out.spikes[j:j+len(current)],ref.spikes):
                raise AssertionError("generated streaming spike mismatch")
            del ref,a,b,current
        candidate_state=out.final_state
        a,b=candidate_state.to_sections(cfg),reference_state.to_sections(cfg)
        _assert_sections(a,b,rtol=1e-4,atol=2e-3)
        if not restored and offset+len(inp)<STEPS:
            candidate_state=HeterogeneousCircuitState.from_sections(a,cfg,expected_logical_step=offset+len(inp))
            restored=True
        del a,b,out,inp
    if not restored:
        raise AssertionError("checkpoint restoration not exercised")
    return {"full_trace_and_checkpoint":"passed","spike_mismatches":0,
            "max_abs_trace_errors":errors,"restored_continuation":"passed"}


def stream_generated(model,base,regime,device):
    state=None
    for start,current in fixed_chunks(base,STEPS,CHUNK,regime,device):
        out=model.simulate(current,initial_state=state)
        state=out.final_state
        del out,current
    return state

def group_visit_counts(flags_chunks, delay_counts):
    if len(flags_chunks)!=STEPS//CHUNK or any(len(f)!=CHUNK for f in flags_chunks):
        raise ValueError("flag chunk shape differs from measured condition")
    if len(delay_counts)!=DELAYS+1 or delay_counts[0]!=0 or any(type(x) is not int or x<0 for x in delay_counts):
        raise ValueError("invalid delay edge counts")
    if any(type(x) is not int or x not in (0,1) for f in flags_chunks for x in f):
        raise ValueError("flag values must be exact 0/1")
    zero=valid=empty=empty_edges=invalid_edges=0
    for f in flags_chunks:
        zero+=f.count(0)
        for t in range(CHUNK):
            for delay in range(1,DELAYS+1):
                if t>=delay:
                    valid+=1
                    if not f[t-delay]:
                        empty+=1
                        empty_edges+=delay_counts[delay]
                else:
                    invalid_edges+=delay_counts[delay]
    total=STEPS*sum(delay_counts)
    return dict(zero_emission_steps=zero,valid_delay_step_pairs=valid,empty_delay_step_pairs=empty,
                logical_base_step_key_visits=total,logical_empty_step_key_visits_avoided=empty_edges,
                logical_invalid_step_key_visits_avoided=invalid_edges,
                logical_group_candidate_step_key_visits=total-empty_edges-invalid_edges)



def group_preflight(n,slots):
    p=preflight(n,CHUNK,reference_chunk=TILE)
    p["flag_reserve_bytes"]=FLAG_RESERVE
    p["group_reserve_bytes"]=group_reserve(n)
    p["packed_reserve_bytes"]=packed_reserve(n)
    p["intrinsic_reserve_bytes"]=intrinsic_reserve(n,slots)
    p["required_with_flags"]=p["estimated_headroom_required_bytes"]+FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n,slots)
    p["allowed"]=p["allowed"] and min(p["host_available_bytes"],p["mps_recommended_remaining_bytes"])>=p["required_with_flags"]
    return p


def validate_report(d, n):
    assert d["kind"]=="metal_streamed_fixed_scale_v1" and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,degree=DEGREE)
    assert d["source_high_bits"]==source_high_bits(n)
    stage=d["graph_preflight"]
    assert all(stage[k]==v for k,v in graph_plan(n).items())
    assert stage["allowed"]==(min(stage["host_available_bytes"],max(0,stage["mps_recommended_bytes"]-stage["mps_driver_allocated_bytes"]))>=stage["unified_required_bytes"])
    c=d["construction"]
    slots=d["certified_padded_slots"]
    if stage["allowed"]:
        assert all(c[k]==v for k,v in construction_plan(n,slots).items())
        assert c["allowed"] == (min(c["host_available_bytes"],max(0,c["mps_recommended_bytes"]-c["mps_driver_allocated_bytes"]))>=c["unified_required_bytes"])
    else:
        assert c is None and slots is None and not d["rows"]
    seen=[]
    for row in d["rows"]:
        assert stage["allowed"] and c["allowed"]
        seen.append(row["regime"])
        a=row["activity"]
        assert a==activity_metrics(n,n*DEGREE,STEPS,a["spikes"],a["potential_outgoing_edge_events"])
        m=row["memory_preflight"]
        assert m["allowed"] and min(m["host_available_bytes"],m["mps_recommended_remaining_bytes"])>=m["required_with_flags"]
        assert m["estimated_headroom_required_bytes"]==2*(n*CHUNK*25+n*TILE*25)+128*1024**2
        assert row["native_dispatches_per_chunk"]==CHUNK+1
        assert row["input_exact_positions"]==n*STEPS
        assert row["max_generated_drive_bytes"]==4*n*CHUNK and row["base_cpu_bytes"]==4*n
        assert row["full_analog_buffer_bytes"]==16*n*CHUNK
        assert set(row["dense_reference"])==set(NAMES)
        for p in row["dense_reference"].values():
            assert p["spike_mismatches"]==0 and p["full_trace_and_checkpoint"]==p["restored_continuation"]=="passed"
            assert all(math.isfinite(v) and v>=0 for v in p["max_abs_trace_errors"].values())
        p=row["native_exact"]
        assert p["spike_mismatches"]==0 and p["full_trace_and_checkpoint"]==p["restored_continuation"]=="passed"
        assert not any(p["max_abs_trace_errors"].values())
        assert m["flag_reserve_bytes"]==FLAG_RESERVE
        assert m["group_reserve_bytes"]==group_reserve(n)
        assert m["packed_reserve_bytes"]==packed_reserve(n)
        assert m["intrinsic_reserve_bytes"]==intrinsic_reserve(n,slots)
        assert m["required_with_flags"]==m["estimated_headroom_required_bytes"]+FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n,slots)
        flags=row["native_exact_boundaries"]
        assert flags["checkpoint"]==flags["flag_exact"]=="passed"
        assert len(row["delay_edge_counts"])==DELAYS+1
        assert sum(row["delay_edge_counts"])==n*DEGREE
        assert row["group_end_table_bytes"]=={"base":n*8,"split":n*8}
        assert row["intrinsic_table"]=={"base":4*(1+n+10*5),"split":4*(1+n+10*5),"unique_rows":5}
        b=row["weight_buffer"]
        assert b["base"]==b["split"]==4*b["palette_count"]
        assert row["key_buffer"]=={"base":4*b["padded_slots"],"split":3*b["padded_slots"]}
        assert b["padded_slots"]==slots
        assert n*DEGREE<=b["padded_slots"]<=n*255 and b["padded_slots"]%32==0
        blocks=(n+31)//32
        assert b["block_count"]==blocks and b["pointer_bytes_added"]==4*(blocks+1)
        assert 4096<b["global_unique_weights"]<=blocks*LOCAL_VALUES
        assert 1<=b["min_local_palette"]<=b["max_local_palette"]<=min(LOCAL_VALUES+1,1<<(8-source_high_bits(n)))
        assert b["min_local_palette"]*blocks<=b["palette_count"]<=b["max_local_palette"]*blocks
        visits=group_visit_counts(flags["flags_chunks"],row["delay_edge_counts"])
        assert row["logical_key_visits"]==visits
        assert visits["valid_delay_step_pairs"]==(STEPS//CHUNK)*(DELAYS*CHUNK-10)
        assert 0<=visits["logical_group_candidate_step_key_visits"]<=visits["logical_base_step_key_visits"]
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
        if not stage["allowed"]:
            assert skip["reason"]=="insufficient_graph_headroom" and skip["memory"]==stage
        elif not c["allowed"]:
            assert skip["reason"]=="insufficient_construction_headroom" and skip["memory"]==c
        else:
            assert skip["reason"]=="insufficient_measured_headroom"
            m=skip["memory"]
            assert m["estimated_headroom_required_bytes"]==2*(n*CHUNK*25+n*TILE*25)+128*1024**2
            assert m["required_with_flags"]==m["estimated_headroom_required_bytes"]+FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n,slots)
            assert min(m["host_available_bytes"],m["mps_recommended_remaining_bytes"])<m["required_with_flags"]
    assert sorted(seen)==sorted(REGIMES)
    if d["rows"]:
        assert set(d["threshold"])==set(NAMES)
        assert d["threshold"]["base"]==d["threshold"]["split"]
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
    report=dict(kind="metal_streamed_fixed_scale_v1",status="in_progress",environment=_metadata(device),
                condition=condition_report,source_high_bits=source_high_bits(n),graph_preflight=construction_preflight(n),
                certified_padded_slots=None,construction=None,rows=[],skipped=[],threshold={},
                limitations=["Same fixed-weight full analog FP32; both variants use identical packed ranks and intrinsic dictionary; candidate splits the same block-local key into uint16 low source and upper byte of remaining source/local ID bits. Both generate exact global drive chunks on demand, measured timing includes generation and transfer.",
                             "Logical native key and weight buffer bytes exclude canonical graph and construction scratch; no physical bandwidth or transaction claim.",
                             "No throughput claim for refused workloads; no defaults or cognition claim."])
    def publish():
        write_report(output,report)
    publish()
    stage=report["graph_preflight"]
    if not stage["allowed"]:
        report["skipped"]=[dict(regime=r,reason="insufficient_graph_headroom",memory=stage) for r in REGIMES]
        report["status"]="complete";validate_report(report,n);publish()
        return
    # Construct only the bounded CPU graph first; certify actual padded slots
    # from its canonical post indices before allocating any native layout.
    cfg, stress, reward, budget=learning_workload(n,2,torch.device("cpu"))
    base=stress[1:2].clone();del stress
    slots=planned_sell_slots(cfg.connectivity)
    report["certified_padded_slots"]=slots
    mem=report["construction"]=construction_preflight(n,slots)
    publish()
    if not mem["allowed"]:
        report["skipped"]=[dict(regime=r,reason="insufficient_construction_headroom",memory=mem) for r in REGIMES]
        report["status"]="complete";validate_report(report,n);publish()
        return
    cfg,_=condition(cfg,reward,budget,"fixed")
    # Exact, nonuniform regional weight levels. Each block has up to
    # 64 values, while the global graph has >4096 distinct values.
    post=cfg.connectivity.post_indices.cpu().long()
    ordinal=torch.arange(cfg.connectivity.edge_count)
    weights=((post//32*LOCAL_VALUES+ordinal%LOCAL_VALUES+1).to(torch.float32)/262144.)
    global_unique=int(torch.unique(weights.view(torch.int32)).numel())
    assert global_unique>4096
    g=cfg.connectivity
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices.to(device),post_indices=g.post_indices.to(device),
                      is_inhibitory=g.is_inhibitory.to(device),weights_nS=weights.to(device)))
    del g,post,ordinal,weights,reward
    gc.collect()
    assert cfg.connectivity.edge_count==n*DEGREE and cfg.max_delay==4
    dense=PreparedFixedCircuit(cfg)
    models={"base":MetalBlockWeightPaletteDictionarySellCircuit(cfg),"split":MetalWideSplitPaletteKeySellCircuit(cfg)}
    delay_counts=torch.bincount(torch.tensor(cfg.delay_steps),minlength=DELAYS+1).tolist()
    table_bytes={k:c._incoming[1].numel()*c._incoming[1].element_size() for k,c in models.items()}
    assert table_bytes=={"base":n*8,"split":n*8}
    intrinsic=dict(base=models["base"]._param_table.numel()*models["base"]._param_table.element_size(),
                   split=models["split"].intrinsic_dictionary_bytes,unique_rows=models["split"].intrinsic_dictionary_count)
    assert intrinsic=={"base":4*(1+n+10*5),"split":4*(1+n+10*5),"unique_rows":5}
    w0=models["base"]._incoming[3];w1=models["split"]._incoming[3]
    assert torch.equal(w0.cpu().view(torch.int32),w1.cpu().view(torch.int32))
    k0=models["base"]._incoming[2];k1=models["split"]._incoming[2]
    assert k0.numel()==slots
    assert k0.dtype==torch.int32 and k1.dtype==torch.uint8 and k1.numel()==3*slots
    key_buffer=dict(base=k0.numel()*k0.element_size(),split=k1.numel()*k1.element_size())
    blocks=(n+31)//32
    ptr=models["split"]._incoming[0].cpu()
    off=ptr[blocks+1:]
    counts=off[1:]-off[:-1]
    assert off.numel()==blocks+1 and int(off[-1])==w1.numel()
    weight_buffer=dict(base=w0.numel()*w0.element_size(),split=w1.numel()*w1.element_size(),
                       padded_slots=slots,palette_count=w1.numel(),global_unique_weights=global_unique,
                       block_count=blocks,pointer_bytes_added=(ptr.numel()-(blocks+1))*4,
                       min_local_palette=int(counts.min()),max_local_palette=int(counts.max()))
    report["threshold"]={k:threshold_check(cfg,c,dense) for k,c in models.items()}
    publish()
    for regime in REGIMES:
        m=group_preflight(n,slots)
        if not m["allowed"]:
            report["skipped"].append(dict(regime=regime,reason="insufficient_measured_headroom",memory=m))
            publish()
            continue
        checked=verify_fixed_drive(base,STEPS,CHUNK,regime,device)
        counts=reference_activity(cfg,dense,base,regime)
        dense_checks={k:check_streaming_generated(cfg,dense,c,base,regime) for k,c in models.items()}
        exact=check_streaming_generated(cfg,models["base"],models["split"],base,regime)
        assert not any(exact["max_abs_trace_errors"].values())
        exact_boundaries=exact_boundary_check(cfg,models,base,regime)
        logical_visits=group_visit_counts(exact_boundaries["flags_chunks"],delay_counts)
        # Verify restored continuation and full trace at the original chunk shape.
        assert models["split"].last_native_dispatches==CHUNK+1
        assert models["split"].last_analog_trace_bytes==16*n*CHUNK
        samples={k:[] for k in NAMES}
        orders=sample_orders(NAMES)
        for order in orders:
            for k in order:
                _sync(device);start=time.perf_counter()
                state=stream_generated(models[k],base,regime,cfg.connectivity.device)
                _sync(device);elapsed=time.perf_counter()-start;del state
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
            delay_edge_counts=delay_counts,logical_key_visits=logical_visits,group_end_table_bytes=table_bytes,intrinsic_table=intrinsic,weight_buffer=weight_buffer,key_buffer=key_buffer,
            input_exact_positions=checked,max_generated_drive_bytes=4*n*CHUNK,base_cpu_bytes=4*n,
            timing=times,sample_orders=orders,paired=paired,selection=selected))
        publish()
        gc.collect();torch.mps.empty_cache()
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
