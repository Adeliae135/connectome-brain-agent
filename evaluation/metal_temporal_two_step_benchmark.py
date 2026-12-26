"""Matched two-substep specialization; small GitHub test, large web-only runs."""
from __future__ import annotations
import argparse,math,statistics,time
from dataclasses import replace
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import MetalBlockWeightPaletteDictionarySellCircuit
from evaluation.metal_temporal_two_step_sell_circuit import MetalTemporalTwoStepSellCircuit
from evaluation.metal_block_weight_palette_dictionary_sell_benchmark import construction_preflight,group_preflight,construction_plan,group_reserve,packed_reserve,intrinsic_reserve,FLAG_RESERVE
from evaluation.metal_fixed_streamed_drive import fixed_chunks,verify_fixed_drive
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.metal_incoming_benchmark import threshold_check
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
from evaluation.native_metal_launch_geometry import sample_orders,paired_selection
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report

SIZES=(4096,65536)
STEPS,CHUNK,TILE,DEGREE=512,256,32,16
NAMES=("base","specialized")
REGIMES=("sparse","stress")
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")

def exact_traces(a,b):
    assert torch.equal(a.spikes,b.spikes)
    for field in FIELDS:
        x,y=getattr(a,field),getattr(b,field)
        assert torch.equal(x,y) and torch.equal(torch.signbit(x),torch.signbit(y))
 
def validate_report(d,n):
    assert d["kind"]=="metal_temporal_two_step_v1" and d["status"]=="complete"
    assert d["condition"]==dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,substeps=2)
    assert d["environment"]["mps_available"] and d["environment"]["device_type"]=="mps"
    c=d["construction"]
    assert all(c[k]==v for k,v in construction_plan(n).items())
    assert c["allowed"]==(min(c["host_available_bytes"],max(0,c["mps_recommended_bytes"]-c["mps_driver_allocated_bytes"]))>=c["unified_required_bytes"])
    assert sorted([x["regime"] for x in d["rows"]]+[x["regime"] for x in d["skipped"]])==sorted(REGIMES)
    for row in d["rows"]:
        m=row["memory"]
        assert c["allowed"] and m["allowed"] and row["input_exact_positions"]==n*STEPS
        assert m["estimated_headroom_required_bytes"]==2*(n*CHUNK*25+n*TILE*25)+128*1024**2
        assert m["flag_reserve_bytes"]==FLAG_RESERVE and m["group_reserve_bytes"]==group_reserve(n) and m["packed_reserve_bytes"]==packed_reserve(n) and m["intrinsic_reserve_bytes"]==intrinsic_reserve(n)
        assert m["required_with_flags"]==m["estimated_headroom_required_bytes"]+FLAG_RESERVE+group_reserve(n)+packed_reserve(n)+intrinsic_reserve(n)
        assert min(m["host_available_bytes"],m["mps_recommended_remaining_bytes"])>=m["required_with_flags"]
        assert row["full_trace_positions"]==4*n*STEPS and row["spike_positions"]==n*STEPS
        assert row["spike_mismatches"]==0 and row["exact_native"]==row["checkpoint_restore"]==row["dense_reference"]=="passed"
        assert row["flags_checked"]==STEPS
        assert row["sample_orders"]==sample_orders(NAMES)
        assert set(row["timing"])==set(NAMES)
        for vals in row["timing"].values():
            x=vals["samples_seconds"]
            assert len(x)==5 and all(math.isfinite(v) and v>0 for v in x)
            assert math.isclose(vals["median_seconds"],statistics.median(x))
            assert math.isclose(vals["steps_s"],STEPS/statistics.median(x))
        p,s=paired_selection(row["timing"],NAMES)
        assert row["paired"]==p and row["selection"]==s
    for row in d["skipped"]:
        m=row["memory"];assert not m["allowed"]
        if not c["allowed"]:assert m==c
        else:assert min(m["host_available_bytes"],m["mps_recommended_remaining_bytes"])<m["required_with_flags"]
    if d["rows"]:
        assert d["threshold"]["base"]==d["threshold"]["specialized"]
        t=d["threshold"]["base"]
        assert t["spike_mismatches"]==t["outside_voltage_tolerance"]==0
        assert t["reference_spikes"]==t["native_spikes"]=={4096:1820,65536:29126}[n]

@torch.no_grad()
def run(n,output):
    assert torch.backends.mps.is_available()
    device=torch.device("mps")
    report=dict(kind="metal_temporal_two_step_v1",status="in_progress",environment=_metadata(device),
        condition=dict(neurons=n,edges=n*DEGREE,steps=STEPS,chunk=CHUNK,substeps=2),
        construction=construction_preflight(n),rows=[],skipped=[],threshold={})
    def publish():write_report(output,report)
    publish()
    if not report["construction"]["allowed"]:
        report["skipped"]=[dict(regime=r,memory=report["construction"]) for r in REGIMES]
    else:
        cfg,stress,reward,budget=learning_workload(n,2,torch.device("cpu"))
        base=stress[1:2].clone();del stress
        cfg,_=condition(cfg,reward,budget,"fixed")
        assert cfg.substeps==2 and cfg.connectivity.edge_count==n*DEGREE
        graph=cfg.connectivity
        post=graph.post_indices.long();ordinal=torch.arange(graph.edge_count)
        weights=(post//32*64+ordinal%64+1).to(torch.float32)/262144.
        cfg=replace(cfg,connectivity=replace(graph,pre_indices=graph.pre_indices.to(device),post_indices=graph.post_indices.to(device),
            is_inhibitory=graph.is_inhibitory.to(device),weights_nS=weights.to(device)))
        del graph,post,ordinal,weights
        dense=PreparedFixedCircuit(cfg)
        models=dict(base=MetalBlockWeightPaletteDictionarySellCircuit(cfg),specialized=MetalTemporalTwoStepSellCircuit(cfg))
        for x,y in zip(models["base"]._incoming,models["specialized"]._incoming):
            assert torch.equal(x,y)
        report["threshold"]={k:threshold_check(cfg,m,dense) for k,m in models.items()}
        publish()
        for regime in REGIMES:
            mem=group_preflight(n)
            if not mem["allowed"]:
                report["skipped"].append(dict(regime=regime,memory=mem));publish();continue
            checked=verify_fixed_drive(base,STEPS,CHUNK,regime,device)
            # Exact native shapes and independent dense tiles, including restoration.
            for model in models.values():
                ref_state=state=None
                for start,inp in fixed_chunks(base,STEPS,CHUNK,regime,device):
                    out=model.simulate(inp,initial_state=state)
                    for off in range(0,len(inp),TILE):
                        ref=dense.simulate(inp[off:off+TILE],initial_state=ref_state)
                        ref_state=ref.final_state
                        for field in FIELDS:
                            torch.testing.assert_close(getattr(out,field)[off:off+len(ref.spikes)],getattr(ref,field),rtol=1e-4,atol=2e-3)
                        assert torch.equal(out.spikes[off:off+len(ref.spikes)],ref.spikes)
                        del ref
                    sections=out.final_state.to_sections(cfg)
                    _assert_sections(sections,ref_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
                    state=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=start+len(inp))
                    del out,sections,inp
                del ref_state,state
            states=dict.fromkeys(NAMES)
            for start,inp in fixed_chunks(base,STEPS,CHUNK,regime,device):
                # Sequentially spill base trace to CPU; keep full exact comparisons.
                a=models["base"].simulate(inp,initial_state=states["base"])
                base_sections=cpu_sections(a.final_state.to_sections(cfg))
                base_data={f:getattr(a,f).cpu() for f in FIELDS}
                base_spikes=a.spikes.cpu();base_flags=models["base"].last_activity_flags.cpu()
                states["base"]=HeterogeneousCircuitState.from_sections(a.final_state.to_sections(cfg),cfg,expected_logical_step=start+len(inp))
                del a
                b=models["specialized"].simulate(inp,initial_state=states["specialized"])
                assert torch.equal(b.spikes.cpu(),base_spikes)
                assert torch.equal(models["specialized"].last_activity_flags.cpu(),base_flags)
                assert torch.equal(base_flags,base_spikes.reshape(len(inp),-1).any(dim=1).to(torch.int32))
                for f in FIELDS:
                    x,y=base_data[f],getattr(b,f).cpu()
                    assert torch.equal(x,y) and torch.equal(torch.signbit(x),torch.signbit(y))
                assert_exact_sections(base_sections,cpu_sections(b.final_state.to_sections(cfg)))
                states["specialized"]=HeterogeneousCircuitState.from_sections(b.final_state.to_sections(cfg),cfg,expected_logical_step=start+len(inp))
                del b,base_data,base_sections,base_spikes,base_flags,x,y,inp
            orders=sample_orders(NAMES);samples={k:[] for k in NAMES}
            for order in orders:
                for k in order:
                    _sync(device);t=time.perf_counter()
                    st=None
                    for _,inp in fixed_chunks(base,STEPS,CHUNK,regime,device):
                        out=models[k].simulate(inp,initial_state=st);st=out.final_state
                        del out,inp
                    _sync(device);samples[k].append(time.perf_counter()-t);del st
            timing={k:dict(samples_seconds=v,median_seconds=statistics.median(v),steps_s=STEPS/statistics.median(v)) for k,v in samples.items()}
            paired,selection=paired_selection(timing,NAMES)
            report["rows"].append(dict(regime=regime,memory=mem,input_exact_positions=checked,
               full_trace_positions=4*n*STEPS,spike_positions=n*STEPS,spike_mismatches=0,flags_checked=STEPS,
               exact_native="passed",checkpoint_restore="passed",dense_reference="passed",
               timing=timing,sample_orders=orders,paired=paired,selection=selection))
            publish()
    report["status"]="complete";validate_report(report,n);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons",type=int,choices=SIZES,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.output.exists():raise FileExistsError("refuse to overwrite")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.neurons,a.output)
if __name__=="__main__":main()
