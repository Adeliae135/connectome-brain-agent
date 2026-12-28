"""Future standalone CUDA target-major screen, no provisioning/retry."""
import argparse
from pathlib import Path
import time

import torch
from evaluation import native_cuda_learning_chunk as native
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_budget_long_benchmark import (
    Deadline, memory_preflight, validate_trajectory, native_stream,
)
from evaluation.native_cuda_budget_long_plan import deadline_limit
from evaluation.native_cuda_target_major_learning_circuit import (
    NativeCudaTargetMajorLearningCircuit, check_source_pins,
)
from evaluation.native_cuda_target_major_learning_plan import (
    SPEC, KINDS, SOURCE_BLOBS, SOURCE_PIN_COMMIT, MODULES, ADAPTERS, BLOCK,
    additional_admission, timing_summary, validate_report,
)


@torch.no_grad()
def run(output, deadline_seconds=None, *, verified_free=False):
    # This explicit local acknowledgement is not a provider check or a
    # substitute for independently verified free/remaining-runtime eligibility.
    if verified_free is not True:
        raise ValueError("a separately confirmed existing free allocation is required")
    timeout = deadline_limit(SPEC, deadline_seconds)
    if output.exists() or output.with_suffix(output.suffix+".tmp").exists():
        raise FileExistsError("refusing to overwrite measurement")
    check_source_pins()
    if not torch.cuda.is_available() or torch.version.cuda is None or getattr(torch.version,"hip",None):
        raise RuntimeError("actual NVIDIA CUDA required")
    n,t,c,e = (SPEC[k] for k in ("neurons","steps","chunk","edges"))
    device = torch.device("cuda",torch.cuda.current_device())
    report = dict(kind="native_cuda_target_major_learning_long_v1",status="in_progress",
                  condition=SPEC,environment=_metadata(device),source_pin_commit=SOURCE_PIN_COMMIT,
                  source_blobs=SOURCE_BLOBS,
                  profile_requested=False,deadline_seconds=timeout,progress={"phase":"preflight"},
                  limitations="One synthetic full-learning condition; adjacency/payload are logical proxies, not hardware traffic or cache metrics. No stacking, no automatic promotion.")
    report["environment"]["cuda_device_name"] = torch.cuda.get_device_name(device)
    deadline = Deadline(timeout)
    def publish():
        write_report(output,report)
    publish()
    try:
        report["preflight"] = memory_preflight(SPEC,device)
        report["worst_extra_admission"] = additional_admission(report["preflight"],n,e,BLOCK*e)
        publish()
        if not report["worst_extra_admission"]["allowed"]:
            report["status"]="blocked_memory"
            raise RuntimeError("strict worst-case layout memory admission refused")
        deadline.check("workload construction")
        cfg,drive,reward,budget=learning_workload(n,t,device)
        cfg,signal=condition(cfg,reward,budget,"competitive")
        if (cfg.max_delay!=4 or cfg.connectivity.edge_count!=e or tuple(drive.shape)!=(t,1,n)
                or int((signal>0).sum())!=t//16 or int((signal<0).sum())!=t//16):
            raise ValueError("matched workload changed")
        deadline.check("native base construction")
        base=native.NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,
            compact_indices=False,four_delay_projection=False,budget_identity=False,budget_identity_profile=False)
        deadline.check("target-major adapter construction")
        try:
            cand=NativeCudaTargetMajorLearningCircuit(cfg)
        except ValueError as exc:
            if "measured-free reserve refused" in str(exc):
                report["status"]="blocked_memory"
            raise
        circuits=dict(base=base,target_major=cand)
        report["native_modules"]={k:v._native_chunk.__name__ for k,v in circuits.items()}
        report["adapters"]={k:getattr(v._native_chunk,"adapter_name",None) for k,v in circuits.items()}
        report["shared_native_binary"]=base._native_chunk is cand._native_chunk._original
        if (report["native_modules"]!=MODULES or report["adapters"]!=ADAPTERS
                or not report["shared_native_binary"] or any(
                    v._four_delay_projection or v._budget_identity or v._budget_identity_profile
                    or v._native_compact_endpoints for v in circuits.values())):
            raise ValueError("wrong/stacked native binary")
        layout=cand._target_major_layout
        report["private_layout_slots"]=layout.private.rows.numel()
        report["actual_slot_admission"]=additional_admission(
            report["preflight"],n,e,report["private_layout_slots"])
        report["construction_worst_admission"]=cand.target_major_worst_admission
        report["construction_actual_admission"]=cand.target_major_actual_admission
        if not report["actual_slot_admission"]["allowed"]:
            report["status"]="blocked_memory"
            raise ValueError("strict actual-slot layout reserve refused")
        report["locality_proxy"]=cand.target_major_proxy()
        report["retained_private_tensors"]={
            k+"_bytes":sum(x.numel()*x.element_size() for x in getattr(layout,k))
            for k in ("canonical_guard","private","private_guard")}
        report["logical_boundary_reorder"]=dict(
            fp32_positions_per_chunk=6*e,fp32_read_write_payload_bytes=48*e,
            bool_positions_per_chunk=2*e,bool_read_write_payload_bytes=4*e)
        deadline.check("threshold")
        report["threshold"]=threshold(cfg,circuits,device);publish()
        # Existing exact chronological validator reused mechanically with
        # the candidate in the second slot; relabel the restore result.
        validation,_=validate_trajectory(cfg,drive,signal,
              {"base":base,"identity":cand},SPEC,deadline,report,publish)
        validation["target_major_restore"]=validation.pop("identity_restore")
        report["validation"]=validation;publish()
        for circuit in circuits.values():
            result=native_stream(circuit,drive,signal,c,deadline);del result
        torch.cuda.synchronize(device)
        counters={k:(v.native_steps,v.native_chunk_calls) for k,v in circuits.items()}
        report["samples_seconds"]={k:[] for k in KINDS}
        report["sample_orders"]=[]
        report["progress"]={"phase":"paired warm full API timing"};publish()
        for rep in range(5):
            order=KINDS if rep%2==0 else KINDS[::-1]
            report["sample_orders"].append(list(order))
            for k in order:
                deadline.check(k+" timed sample");torch.cuda.synchronize(device)
                start=time.perf_counter()
                result=native_stream(circuits[k],drive,signal,c,deadline)
                torch.cuda.synchronize(device)
                report["samples_seconds"][k].append(time.perf_counter()-start);del result
            publish()
        report["native_calls"]={k:dict(steps=v.native_steps-counters[k][0],
                chunks=v.native_chunk_calls-counters[k][1],last_dispatches=v.last_native_dispatches,
                host_calls=v.last_native_host_calls) for k,v in circuits.items()}
        report.update(timing_summary(report["samples_seconds"]))
        deadline.check("complete report")
        report.pop("progress",None);report["status"]="complete"
        validate_report(report);publish()
    except Exception as exc:
        report["status"]=("blocked_time_budget" if isinstance(exc,TimeoutError) else
                          "blocked_memory" if report["status"]=="blocked_memory" else "failed")
        report["blocker"]=str(exc);publish()
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deadline-seconds",type=int)
    parser.add_argument("--verified-free",action="store_true")
    args=parser.parse_args()
    run(args.output,args.deadline_seconds,verified_free=args.verified_free)
