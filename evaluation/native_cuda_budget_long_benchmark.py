"""Matched long-horizon CUDA identity-budget screen; opt-in, no allocation."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation import native_cuda_learning_chunk as native
from evaluation.heterogeneous_circuit_benchmark import _assert_sections,psutil
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_tensor_bytes
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.native_learning_long_chunk_plan import planning_bytes
from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections,trace_bytes
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_budget_long_plan import (
    N65,N131,FIELDS,NAMES,TILE,REPEATS,WRAPPER_BLOB,BASE_NAME,IDENTITY_NAME,
    condition_spec,wrapper_blob,deadline_limit,admission,timing_summary,validate_report,
)

ALL_FIELDS=(*FIELDS,"spikes")


class Deadline:
    def __init__(self,seconds):
        self.end=time.monotonic()+seconds

    def check(self,phase):
        if time.monotonic()>=self.end:
            raise TimeoutError(f"bounded free-runner screen stopped before {phase}")


def host_available():
    if psutil is None:
        raise RuntimeError("host memory preflight unavailable")
    result=int(psutil.virtual_memory().available)
    # A finite cgroup limit must constrain the host's reported memory.
    # Colab/other hosts may not expose cgroup v2; use measured psutil
    # availability there, never a fixed provider-size assumption.
    limit=Path("/sys/fs/cgroup/memory.max");current=Path("/sys/fs/cgroup/memory.current")
    if limit.is_file():
        raw=limit.read_text().strip()
        if raw!="max":
            if not current.is_file():
                raise RuntimeError("finite cgroup memory limit without usage reading")
            result=min(result,max(0,int(raw)-int(current.read_text().strip())))
    return result


def memory_preflight(spec,device):
    torch.cuda.empty_cache()
    old=planning_bytes(spec["neurons"],spec["steps"],spec["chunk"],spec["edges"],4)
    free,total=torch.cuda.mem_get_info(device)
    return admission(spec,old,host_available(),int(free),int(total))


def equal_outputs(a,b,tile):
    # Tile the sign-bit check too, not the actual timed native calls.
    steps=a.spikes.shape[0]
    for k in ALL_FIELDS:
        assert getattr(a,k).shape==getattr(b,k).shape
    for j in range(0,steps,tile):
        for k in ALL_FIELDS:
            assert_exact_sections(getattr(a,k)[j:j+tile],getattr(b,k)[j:j+tile])


def exact_restore(state,sections,cfg,end):
    restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=end)
    assert_exact_sections(cpu_sections(restored.to_sections(cfg)),cpu_sections(state.to_sections(cfg)))
    return restored


def validate_trajectory(cfg,drive,signal,circuits,spec,deadline,report,publish):
    """Full two-native bitwise comparison plus ONE independent reference trajectory."""
    n,t,c=(spec[k] for k in ("neurons","steps","chunk"))
    ref=_ref(cfg)
    astate=bstate=rstate=None
    errors=dict.fromkeys(FIELDS,0.0)
    spikes=positions=0
    max_native_pair=max_native_reference=0
    boundaries={}
    for start in range(0,t,c):
        end=start+c
        deadline.check(f"native parity chunk ending at {end}")
        a=circuits["base"].simulate(drive[start:end],initial_state=astate,modulator=signal[start:end])
        b=circuits["identity"].simulate(drive[start:end],initial_state=bstate,modulator=signal[start:end])
        equal_outputs(a,b,TILE)
        sa=a.final_state.to_sections(cfg);sb=b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        max_native_pair=max(max_native_pair,trace_bytes(a)+trace_bytes(b))
        astate,bstate=a.final_state,b.final_state
        if report["profile_requested"]:
            boundaries[end]=cpu_sections(sa)
        if start==0:
            astate=exact_restore(astate,sa,cfg,end)
            bstate=exact_restore(bstate,sb,cfg,end)
        # Candidate was checked bitwise in full; release its traces before
        # computing the separate reference. The baseline is retained in
        # native-sized chunks for the independent per-position comparisons.
        del b,sb
        for offset in range(0,c,TILE):
            deadline.check(f"independent reference tile {start+offset}")
            a0=start+offset;a1=a0+TILE
            r=ref(drive[a0:a1],initial_state=rstate,modulator=signal[a0:a1])
            max_native_reference=max(max_native_reference,trace_bytes(a)+trace_bytes(r))
            for k in FIELDS:
                x=getattr(a,k)[offset:offset+TILE];y=getattr(r,k)
                torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-3)
                errors[k]=max(errors[k],float((x-y).abs().max()))
                del x,y
            if not torch.equal(a.spikes[offset:offset+TILE],r.spikes):
                raise AssertionError("independent streaming spike mismatch")
            spikes+=int(r.spikes.sum());positions+=r.spikes.numel()
            rstate=r.final_state
            del r
        # Reference state never comes from either native circuit.
        rs=rstate.to_sections(cfg)
        _assert_sections(sa,rs,rtol=1e-4,atol=2e-3)
        checkpoint_bytes=_tensor_bytes(sa)
        del a,sa,rs
        report["progress"]={"phase":"reference_and_exact_native","validated_through_step":end}
        publish()
    diff=(astate.plasticity.weights_nS-cfg.connectivity.weights_nS).abs()
    if torch.any(diff[:,cfg.connectivity.is_inhibitory]!=0):
        raise AssertionError("inhibitory weights changed")
    changed=int(diff.count_nonzero())
    if not changed or positions!=n*t or not spikes:
        raise AssertionError("insufficient full learning validation")
    return {"compared_spike_positions":positions,"compared_analog_positions":4*positions,
            "native_chunks":t//c,"reference_tiles":t//TILE,"native_signed_outputs_and_checkpoint":"passed",
            "base_restore":"passed","identity_restore":"passed","independent_reference":"passed",
            "candidate_reference_via_exact_native":"passed","spike_mismatches":0,
            "spikes":spikes,"changed_batch_edges":changed,"checkpoint_tensor_bytes":checkpoint_bytes,
            "max_abs_trace_errors":errors,"max_native_pair_trace_bytes":max_native_pair,
            "max_native_reference_trace_bytes":max_native_reference},boundaries


def native_stream(circuit,drive,signal,chunk,deadline):
    state=None
    for start in range(0,drive.shape[0],chunk):
        deadline.check("timed native chunk")
        out=circuit.simulate(drive[start:start+chunk],initial_state=state,modulator=signal[start:start+chunk])
        state=out.final_state
        del out
    return state


def profile_case(cfg,drive,signal,base,spec,boundaries,deadline,report,publish):
    """Whole-horizon count replay in 32-step chunks, never in timing."""
    n,t,c=(spec[k] for k in ("neurons","steps","chunk"))
    if not boundaries or set(boundaries)!=set(range(c,t+1,c)):
        raise AssertionError("long partition state evidence missing")
    deadline.check("untimed profile preflight")
    p=memory_preflight(spec,drive.device)
    report["diagnostic_preflight"]=p;publish()
    if not p["allowed"]:
        raise RuntimeError("separate diagnostic memory admission refused")
    prof=native.NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,
        four_delay_projection=False,budget_identity=True,budget_identity_profile=True)
    if prof._native_chunk.__name__!=IDENTITY_NAME+"_profile" or prof._four_delay_projection:
        raise AssertionError("separate generic-emission budget diagnostic required")
    astate=bstate=None;rows=[]
    for start in range(0,t,32):
        deadline.check(f"untimed budget diagnostic chunk {start}")
        end=start+32
        a=base.simulate(drive[start:end],initial_state=astate,modulator=signal[start:end])
        b=prof.simulate(drive[start:end],initial_state=bstate,modulator=signal[start:end])
        equal_outputs(a,b,TILE)
        sa=a.final_state.to_sections(cfg);sb=b.final_state.to_sections(cfg)
        assert_exact_sections(cpu_sections(sa),cpu_sections(sb))
        if end in boundaries:
            assert_exact_sections(cpu_sections(sa),boundaries[end])
            assert_exact_sections(cpu_sections(sb),boundaries[end])
        astate,bstate=a.final_state,b.final_state
        if start==0:
            bstate=exact_restore(bstate,sb,cfg,end)
        counts=prof.last_budget_identity_profile
        if [r["step"] for r in counts]!=list(range(5,32,8)):
            raise AssertionError("missing rewarded budget applications")
        rows.extend(dict(r,step=start+r["step"]) for r in counts)
        del a,b,sa,sb
        if end%128==0:
            report["progress"]={"phase":"untimed_identity_diagnostic","profiled_through_step":end}
            publish()
    return {"chunk_steps":32,"rewarded_steps":rows,"bitwise_full_output_and_checkpoint":"passed",
            "checkpoint_restore":"passed","long_partition_boundary_checkpoints":"passed",
            "identity_target_fraction":sum(r["identity_targets"] for r in rows)/(n*len(rows)),
            "identity_edge_fraction":sum(r["identity_edges"] for r in rows)/(spec["edges"]*len(rows))}


@torch.no_grad()
def run(output,neurons=N65,steps=1024,allow_131k=False,profile=False,deadline_seconds=None):
    spec=condition_spec(neurons,steps,allow_131k)
    timeout=deadline_limit(spec,deadline_seconds);deadline=Deadline(timeout)
    if type(profile) is not bool:
        raise TypeError("diagnostic flag must be boolean")
    if not torch.cuda.is_available() or torch.version.cuda is None or getattr(torch.version,"hip",None):
        raise RuntimeError("actual NVIDIA CUDA required")
    raw=Path(native.__file__).read_bytes()
    if wrapper_blob(raw)!=WRAPPER_BLOB:
        raise RuntimeError("requires the exact validated #522 native wrapper")
    device=torch.device("cuda",torch.cuda.current_device())
    report={"kind":"native_cuda_budget_identity_long_v1","status":"in_progress",
        "condition":spec,"wrapper_blob":WRAPPER_BLOB,"environment":_metadata(device),
        "profile_requested":profile,"deadline_seconds":timeout,
        "limitations":"Separate bounded condition only. Full native bitwise parity permits one independent reference trajectory. Untimed diagnostic uses 32-step chunks; no default change.",
        "progress":{"phase":"preflight"}}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    def publish():write_report(output,report)
    publish()
    try:
        p=memory_preflight(spec,device)
        report["preflight"]=p;publish()
        if not p["allowed"]:
            report["status"]="blocked_memory";publish()
            raise RuntimeError("strict memory admission refused")
        deadline.check("workload construction")
        cfg,drive,reward,budget=learning_workload(neurons,steps,device)
        cfg,signal=condition(cfg,reward,budget,"competitive")
        if cfg.max_delay!=4 or cfg.connectivity.edge_count!=spec["edges"] or tuple(drive.shape)!=(steps,1,neurons):
            raise AssertionError("matched workload shape changed")
        if int((signal>0).sum())!=steps//16 or int((signal<0).sum())!=steps//16:
            raise AssertionError("matched reward schedule changed")
        report["progress"]={"phase":"native_extension_build"};publish()
        circuits={}
        for k in NAMES:
            deadline.check(k+" native construction")
            circuits[k]=native.NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,
                compact_indices=False,four_delay_projection=False,budget_identity=k=="identity")
        report["native_modules"]={k:c._native_chunk.__name__ for k,c in circuits.items()}
        if report["native_modules"]!={"base":BASE_NAME,"identity":IDENTITY_NAME}:
            raise AssertionError("unmatched or stacked binary")
        deadline.check("threshold verification")
        report["threshold"]=threshold(cfg,circuits,device);publish()
        report["validation"],boundaries=validate_trajectory(cfg,drive,signal,circuits,spec,deadline,report,publish)
        publish()
        c=spec["chunk"]
        for circuit in circuits.values():
            state=native_stream(circuit,drive,signal,c,deadline);del state
        torch.cuda.synchronize(device)
        counters={k:(x.native_steps,x.native_chunk_calls) for k,x in circuits.items()}
        report["samples_seconds"]={k:[] for k in NAMES};report["sample_orders"]=[]
        report["progress"]={"phase":"paired warm timing"};publish()
        for rep in range(REPEATS):
            order=NAMES if rep%2==0 else NAMES[::-1]
            report["sample_orders"].append(list(order))
            for k in order:
                deadline.check(k+" timing sample")
                torch.cuda.synchronize(device)
                st=time.perf_counter()
                state=native_stream(circuits[k],drive,signal,c,deadline)
                torch.cuda.synchronize(device)
                report["samples_seconds"][k].append(time.perf_counter()-st);del state
            publish()
        report["native_calls"]={k:dict(steps=x.native_steps-counters[k][0],chunks=x.native_chunk_calls-counters[k][1],
                    last_dispatches=x.last_native_dispatches,host_calls=x.last_native_host_calls)
                    for k,x in circuits.items()}
        report.update(timing_summary(report["samples_seconds"],steps));publish()
        if profile:
            del circuit,circuits["identity"]
            torch.cuda.empty_cache()
            report["budget_profile"]=profile_case(cfg,drive,signal,circuits["base"],spec,boundaries,deadline,report,publish)
        deadline.check("complete report")
        report.pop("progress",None);report["status"]="complete";validate_report(report);publish()
    except TimeoutError as exc:
        report["status"]="blocked_time_budget";report["blocker"]=str(exc);publish()
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons",type=int,choices=(N65,N131),default=N65)
    p.add_argument("--steps",type=int,choices=(512,1024),default=1024)
    p.add_argument("--allow-131k",action="store_true")
    p.add_argument("--deadline-seconds",type=int)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix(args.output.suffix+".tmp").exists():
        raise FileExistsError("refusing to overwrite run evidence")
    run(args.output,args.neurons,args.steps,args.allow_131k,args.profile,args.deadline_seconds)
