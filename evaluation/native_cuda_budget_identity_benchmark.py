"""Paired bounded CUDA full-learning screen of budget identity fast path."""
import argparse
import math
import statistics
import time
from pathlib import Path

import torch
from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
from evaluation.native_cuda_learning_long_chunk_benchmark import preflight
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref, _check, _stream
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_metal_tiled_validation import assert_exact_sections, cpu_sections

N, STEPS, CHUNK, REPEATS = 65536, 256, 128, 5
FIELDS = ("spikes", "voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA")
NAMES = ("base", "identity")
DISPATCHES = 4 * CHUNK + CHUNK // 8


def _exact(cfg,a,b):
    for field in FIELDS:
        assert_exact_sections(getattr(a,field),getattr(b,field))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),
                          cpu_sections(b.final_state.to_sections(cfg)))


def validate_report(d):
    assert d["kind"]=="native_cuda_budget_identity_v1" and d["status"]=="complete"
    assert d["condition"]=={"neurons":N,"edges":N*16,"steps":STEPS,"chunk":CHUNK,
                            "learning":"competitive","dtype":"float32"}
    assert d["environment"]["device_type"]=="cuda" and d["environment"]["cuda_available"]
    assert d["preflight"]["allowed"] and d["independent_parity"]["base"]["spikes"]>0
    assert d["threshold"]["base"]["spike_mismatches"]==d["threshold"]["identity"]["spike_mismatches"]==0
    assert d["exact_native"]=={"spike_positions":N*STEPS,"analog_positions":4*N*STEPS,
                               "signed_checkpoint":"passed","restored_continuation":"passed"}
    for k in NAMES:
        a=d["independent_parity"][k]
        assert a["spike_mismatches"]==0 and a["changed_batch_edges"]>0
        assert a["full_checkpoint_parity"]==a["checkpoint_restore_continuation"]=="passed"
        assert d["native_calls"][k]=={"steps":REPEATS*STEPS,"chunks":REPEATS*(STEPS//CHUNK),
                                      "last_dispatches":DISPATCHES,"host_calls":1}
        v=d["samples_seconds"][k]
        assert len(v)==REPEATS and all(math.isfinite(x) and x>0 for x in v)
        assert d["steps_s"][k]==STEPS/statistics.median(v)
    assert all(d["independent_parity"]["base"][k]==d["independent_parity"]["identity"][k] for k in
               ("spikes","changed_batch_edges","checkpoint_tensor_bytes"))
    assert d["sample_orders"]==[list(NAMES if r%2==0 else NAMES[::-1]) for r in range(REPEATS)]
    ratios=[a/b for a,b in zip(*(d["samples_seconds"][k] for k in NAMES),strict=True)]
    assert d["paired_ratios"]==ratios
    assert d["screen_qualified"]==(statistics.median(ratios)>=1.05 and sum(x>1 for x in ratios)>=4)

    if d["profile_requested"]:
        q=d["budget_profile"]
        rows=q["rewarded_steps"]
        expected=list(range(5,STEPS,8))
        assert [r["step"] for r in rows]==expected
        assert q["bitwise_full_output_and_checkpoint"]=="passed"
        assert q["checkpoint_restore"]=="passed" and q["chunk_steps"]==32
        assert all(r["identity_targets"]+r["scaled_targets"]==N and
                   r["identity_edges"]+r["scaled_edges"]==N*16 for r in rows)
        assert q["identity_target_fraction"]==sum(r["identity_targets"] for r in rows)/(N*len(rows))
        assert q["identity_edge_fraction"]==sum(r["identity_edges"] for r in rows)/(N*16*len(rows))
    else:
        assert "budget_profile" not in d


@torch.no_grad()
def profile_case(cfg,drive,signal,baseline):
    """Replay exactly the full workload in bounded untimed 32-step chunks."""
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
    # Extra static reservations already cover two circuits; recheck
    # actual free resource headroom for this diagnostic separately.
    p=preflight(drive.device,STEPS,N)
    reserve=N*16*256+N*32*17+256*1024**2
    if not p["allowed"] or min(p["host_available_bytes"]-p["host_estimate_bytes"],
                              p["cuda_free_bytes"]+p["cuda_reclaimable_bytes"]-p["device_estimate_bytes"])<reserve:
        raise RuntimeError("budget diagnostic memory admission refused")
    diagnostic=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,
        budget_identity=True,budget_identity_profile=True)
    if diagnostic._four_delay_projection or "_emit_four_delay" in diagnostic._native_chunk.__name__:
        raise AssertionError("budget diagnostic cannot stack projection")
    if not diagnostic._native_chunk.__name__.endswith("_budget_identity_profile"):
        raise AssertionError("separate budget diagnostic binary required")
    astate=bstate=None;rows=[]
    for t in range(0,STEPS,32):
        a=baseline.simulate(drive[t:t+32],initial_state=astate,modulator=signal[t:t+32])
        b=diagnostic.simulate(drive[t:t+32],initial_state=bstate,modulator=signal[t:t+32])
        _exact(cfg,a,b)
        counts=diagnostic.last_budget_identity_profile
        assert [r["step"] for r in counts]==list(range(5,32,8))
        rows.extend(dict(r,step=t+r["step"]) for r in counts)
        astate,bstate=a.final_state,b.final_state
        if t==0:
            bstate=HeterogeneousCircuitState.from_sections(bstate.to_sections(cfg),cfg,expected_logical_step=32)
        del a,b
    return {"chunk_steps":32,"rewarded_steps":rows,
            "bitwise_full_output_and_checkpoint":"passed","checkpoint_restore":"passed",
            "identity_target_fraction":sum(r["identity_targets"] for r in rows)/(N*len(rows)),
            "identity_edge_fraction":sum(r["identity_edges"] for r in rows)/(N*16*len(rows))}


@torch.no_grad()
def run(output, profile=False):
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
    if type(profile) is not bool:raise TypeError("profile flag must be boolean")
    if not torch.cuda.is_available() or torch.version.cuda is None or getattr(torch.version,"hip",None):
        raise RuntimeError("actual NVIDIA CUDA required")
    device=torch.device("cuda")
    report={"kind":"native_cuda_budget_identity_v1","status":"in_progress",
            "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"chunk":CHUNK,
                         "learning":"competitive","dtype":"float32"},"environment":_metadata(device),
            "independent_parity":{},"profile_requested":profile,"limitations":"Bounded 256/128 screen only; diagnostic not timed; no default promotion."}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    p=preflight(device,STEPS,N)
    # Original plan permits one full reference/native pair; retain an
    # additional circuit and guarded static layout conservatively.
    extra=N*16*256+N*CHUNK*17+256*1024**2
    p["additional_two_variant_reserve_bytes"]=extra
    p["host_estimate_bytes"]+=extra;p["device_estimate_bytes"]+=extra
    p["allowed"]=p["state_allowed"] and p["host_available_bytes"]>=p["host_estimate_bytes"] and (
        p["cuda_free_bytes"]+p["cuda_reclaimable_bytes"]>=p["device_estimate_bytes"])
    report["preflight"]=p;write_report(output,report)
    if not p["allowed"]:
        report["status"]="blocked_memory";write_report(output,report);raise RuntimeError("memory admission refused")
    cfg,drive,reward,budget=learning_workload(N,STEPS,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.max_delay==4 and cfg.connectivity.edge_count==N*16
    assert int((signal>0).sum())==int((signal<0).sum())==STEPS//16
    circuits={k:NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,
                budget_identity=k=="identity") for k in NAMES}
    report["native_modules"]={k:c._native_chunk.__name__ for k,c in circuits.items()}
    assert len(set(report["native_modules"].values()))==2
    assert report["native_modules"]["base"]=="connectome_native_cuda_learning_chunk_v1_active"
    assert all("_emit_four_delay" not in name for name in report["native_modules"].values())
    assert all(not c._four_delay_projection for c in circuits.values())
    assert report["native_modules"]["identity"].endswith("_budget_identity")
    report["threshold"]=threshold(cfg,circuits,device);write_report(output,report)

    astate=bstate=None
    for start in range(0,STEPS,CHUNK):
        a=circuits["base"].simulate(drive[start:start+CHUNK],initial_state=astate,modulator=signal[start:start+CHUNK])
        b=circuits["identity"].simulate(drive[start:start+CHUNK],initial_state=bstate,modulator=signal[start:start+CHUNK])
        _exact(cfg,a,b)
        astate,bstate=a.final_state,b.final_state
        if start==0:
            # Independently serialize and restore one side before the next
            # full exact comparison, not merely compare metadata.
            bstate=HeterogeneousCircuitState.from_sections(bstate.to_sections(cfg),cfg,expected_logical_step=CHUNK)
        del a,b
    del astate,bstate
    report["exact_native"]={"spike_positions":N*STEPS,"analog_positions":4*N*STEPS,
                            "signed_checkpoint":"passed","restored_continuation":"passed"}
    write_report(output,report)

    for k,c in circuits.items():
        report["independent_parity"][k]=_check(cfg,drive,signal,CHUNK,_ref(cfg),c.simulate)
        write_report(output,report)
    for c in circuits.values():
        _stream(c.simulate,drive,signal,CHUNK)
    torch.cuda.synchronize(device)
    counters={k:(c.native_steps,c.native_chunk_calls) for k,c in circuits.items()}
    report["samples_seconds"]={k:[] for k in NAMES}
    report["sample_orders"]=[]
    for r in range(REPEATS):
        order=NAMES if r%2==0 else NAMES[::-1]
        report["sample_orders"].append(list(order))
        for k in order:
            torch.cuda.synchronize(device);t0=time.perf_counter()
            state=_stream(circuits[k].simulate,drive,signal,CHUNK)
            torch.cuda.synchronize(device)
            report["samples_seconds"][k].append(time.perf_counter()-t0);del state
        write_report(output,report)
    report["native_calls"]={k:dict(steps=c.native_steps-counters[k][0],
                     chunks=c.native_chunk_calls-counters[k][1],last_dispatches=c.last_native_dispatches,
                     host_calls=c.last_native_host_calls) for k,c in circuits.items()}
    report["steps_s"]={k:STEPS/statistics.median(v) for k,v in report["samples_seconds"].items()}
    ratios=[a/b for a,b in zip(*(report["samples_seconds"][k] for k in NAMES),strict=True)]
    report["paired_ratios"]=ratios
    report["screen_qualified"]=statistics.median(ratios)>=1.05 and sum(x>1 for x in ratios)>=4
    if profile:
        # The separately compiled diagnostic must not coexist with both
        # timed circuits or contribute to any published timing sample.
        del c
        del circuits["identity"]
        torch.cuda.empty_cache()
        report["budget_profile"]=profile_case(cfg,drive,signal,circuits["base"])
    report["status"]="complete";validate_report(report);write_report(output,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",action="store_true",help="separate untimed exact identity-count replay after paired benchmark")
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix(args.output.suffix+".tmp").exists():
        raise FileExistsError("refusing to overwrite benchmark evidence")
    run(args.output,args.profile)
