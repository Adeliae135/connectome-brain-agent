"""Small exact compact-guard versus scratch-guard CPU measurement only.

Requires a separately reviewed free CPU route for the screen. Smoke is
bounded orchestration/correctness, never timing qualification. No default
promotion, GPU, large workload or historical #225 rerun.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch
import weakref

from evaluation.compact_graph_guard_scratch_measurement_plan import (
    ARMS, BASE_COMMIT, BASE_TREE, BASELINE, CANDIDATE, COMPARISON,
    MAX_RAW_BYTES, MODE, REVIEWED_SMOKE_TORCH, SCHEMA, SCOPE, SOURCE_BLOBS,
    THREADS, TILE, configuration, exact_equal, expected_budget_nS, expected_guard_diagnostic,
    expected_public_parity_counts, expected_storage, helper_counts,
    measurement_hashes, ordered_pairs, paired_distribution, plan, retained_storage,
    verify_source_pins,
)

ROOT=Path(__file__).resolve().parents[1]
verify_source_pins(ROOT)

import torch
from evaluation import compact_cpu_storage_measurement as original
from evaluation import compact_graph_guard_storage as compact
from evaluation import compact_graph_guard_reused_scratch as scratch
from evaluation.compact_graph_guard_scratch_measurement_receipt import (
    validate_receipt, validate_runtime_metadata,
)

# Reuse exact prior bounded synthetic workload, checkpoint, reference, storage
# and public timing helpers; do NOT invoke the historical #225 run or case.
require=original.require
HELPERS=(compact._compare_widened,scratch._compare_widened,scratch._compare_reused_widened)
TENSOR_OPS=(torch.empty,torch.equal)


def _unpatched():
    require(compact._compare_widened is HELPERS[0]
            and scratch._compare_widened is HELPERS[1]
            and scratch._compare_reused_widened is HELPERS[2]
            and torch.empty is TENSOR_OPS[0] and torch.equal is TENSOR_OPS[1],
            "untimed instrumentation was not removed")


def _prepare(clock,cfg,arm):
    clock.check()
    if arm==BASELINE:
        cls=compact.CompactGraphGuardLearningCPU
    elif arm==CANDIDATE:
        cls=scratch.ReusedScratchGraphGuardLearningCPU
    else:
        raise AssertionError("unknown scratch measurement arm")
    start=time.perf_counter_ns()
    circuit=cls(cfg,projection_mode=MODE,tile=TILE)
    elapsed=time.perf_counter_ns()-start
    clock.check()
    require(type(circuit) is cls and circuit._projection_mode==MODE
            and circuit._tile==TILE and elapsed>0
            and (arm!=CANDIDATE or circuit._runtime_scratch_enabled is True),
            "prepared scratch arm differs")
    return circuit,elapsed


def _graphs(circuit):
    g=circuit._config.connectivity
    return (tuple(getattr(g,k) for k in original.GRAPH_FIELDS),
            circuit._graph_guard,circuit._weight_sign_guard)


def _storage_pair(base,candidate,n):
    original._compare(_graphs(base),_graphs(candidate),exact=True)
    result={BASELINE:original._storage(base),CANDIDATE:original._storage(candidate),
            "actual_removed_unique_backing_bytes":
                original._storage(base)["four_category_subtotal"]-
                original._storage(candidate)["four_category_subtotal"],
            "both_compact_receipts":{BASELINE:base.storage_receipt(),
                                     CANDIDATE:candidate.storage_receipt()},
            "both_removed_original_endpoint_references_released":
                base.released_tensor_references() and candidate.released_tensor_references(),
            "canonical_and_guard_values_exact":True}
    require(exact_equal(result,expected_storage(n)),"retained compact storage changed")
    return result


@contextmanager
def _helper_counts(edges):
    # No Mock argument logs retain tensors. Count actual calls and verify
    # all endpoint sizes and the exact tile. Only use this in untimed work.
    counts={"baseline_original":0,"candidate_original_fallback":0,"candidate_scratch":0}

    def tracked(name,fn):
        def call(value,guard,tile):
            require(type(value) is type(guard) is torch.Tensor
                    and value.dtype==torch.int64 and guard.dtype==torch.int32
                    and value.device.type==guard.device.type=="cpu"
                    and value.ndim==guard.ndim==1
                    and value.numel()==guard.numel()==edges and tile==TILE,
                    "unexpected endpoint helper scope")
            counts[name]+=1
            return fn(value,guard,tile)
        return call

    _unpatched()
    with patch.object(compact,"_compare_widened",tracked("baseline_original",HELPERS[0])), \
         patch.object(scratch,"_compare_widened",tracked("candidate_original_fallback",HELPERS[1])), \
         patch.object(scratch,"_compare_reused_widened",tracked("candidate_scratch",HELPERS[2])):
        yield counts
    _unpatched()


def _guard_diagnostic(clock,circuit,n,arm):
    """One dedicated untimed guard; observed requests/operands, not allocator calls."""
    clock.check()
    g=circuit._config.connectivity
    edges=g.edge_count
    before=original._storage(circuit)
    before_graph=original._digest(_graphs(circuit))
    before_receipt=circuit.storage_receipt()
    require(exact_equal(before,retained_storage(n)),"diagnostic arm storage differs")
    canon=(g.pre_indices,g.post_indices)
    canonical_ptr=[int(t.untyped_storage().data_ptr()) for t in canon]
    compact_ptr=[int(t.untyped_storage().data_ptr()) for t in circuit._graph_guard[:2]]
    require(len(set(canonical_ptr+compact_ptr))==4,"diagnostic endpoint backing aliases")
    widths=[[],[]];right_bytes=[[],[]];right_ptrs=[[],[]];endpoint_order=[]
    empty_requests=[];empty_refs=[]

    def tracked_empty(*args,**kwargs):
        t=TENSOR_OPS[0](*args,**kwargs)
        require(type(t) is torch.Tensor and t.device.type=="cpu"
                and t.dtype==torch.int64 and t.ndim==1 and t.numel()==TILE,
                "unexpected explicit scratch allocation")
        empty_requests.append((int(t.untyped_storage().data_ptr()),int(t.untyped_storage().nbytes())))
        empty_refs.append(weakref.ref(t))
        return t

    def tracked_equal(a,b):
        # Other unchanged graph guards compare FP32 weights or bool masks.
        # Record only actual endpoint equal operands; never expose pointers.
        if a.dtype==torch.int64 or b.dtype==torch.int64:
            require(a.dtype==b.dtype==torch.int64 and a.device.type==b.device.type=="cpu"
                    and a.ndim==b.ndim==1 and a.shape==b.shape and a.numel()>0
                    and a.is_contiguous() and b.is_contiguous(),
                    "unexpected int64 guard equal operand")
            ap=int(a.untyped_storage().data_ptr())
            bp=int(b.untyped_storage().data_ptr())
            require(ap in canonical_ptr and bp>0 and bp not in canonical_ptr+compact_ptr,
                    "guard comparison backing differs")
            endpoint=canonical_ptr.index(ap)
            require(a.storage_offset()==sum(widths[endpoint])
                    and b.storage_offset()==0 and a.numel()<=TILE,"guard tile order differs")
            endpoint_order.append(endpoint)
            widths[endpoint].append(int(a.numel()))
            right_bytes[endpoint].append(int(b.untyped_storage().nbytes()))
            right_ptrs[endpoint].append(bp)
        return TENSOR_OPS[1](a,b)

    with _helper_counts(edges) as counts:
        with patch.object(torch,"empty",tracked_empty),patch.object(torch,"equal",tracked_equal):
            circuit._check_static_graph()
    _unpatched()
    clock.check()
    require(exact_equal(counts,helper_counts(n,arm,1)),"diagnostic endpoint path differs")
    require(endpoint_order==[0]*len(widths[0])+[1]*len(widths[1]),
            "pre/post comparison order differs")
    require(all(sum(x)==edges for x in widths),"incomplete endpoint equal coverage")
    released=sum(ref() is None for ref in empty_refs)
    if counts["candidate_scratch"]>0:
        require(len(empty_requests)==2,"missing explicit per-endpoint scratch request")
        reuse=[bool(right_ptrs[i]) and all(ptr==empty_requests[i][0] for ptr in right_ptrs[i])
               for i in (0,1)]
        conversions=0
    else:
        require(not empty_requests,"unexpected scratch on original fallback")
        reuse=[]
        # The pinned original helper has one explicit .to(int64) before
        # every observed same-dtype endpoint equal, and has no other wider
        # path. This counts source-level requests, NOT actual allocator calls.
        conversions=sum(len(x) for x in widths)
    explicit_requests=conversions+len(empty_requests)
    payload=8*sum(sum(x) for x in widths)
    require(original._digest(_graphs(circuit))==before_graph,
            "diagnostic modified graph or guard")
    require(exact_equal(original._storage(circuit),before)
            and exact_equal(circuit.storage_receipt(),before_receipt)
            and circuit.released_tensor_references(),"diagnostic altered retained storage")
    result={"dedicated_untimed_guard_checks":1,"helper_calls":counts,
            "observed_int64_equal_widths_per_endpoint":widths,
            "observed_equal_right_backing_bytes_per_endpoint":right_bytes,
            "observed_explicit_scratch_empty_requests":len(empty_requests),
            "observed_explicit_scratch_backing_bytes":[x[1] for x in empty_requests],
            "observed_scratch_reuse_per_endpoint":reuse,
            "scratch_tensor_objects_released":released,
            "source_level_conversion_requests":conversions,
            "source_level_widen_backing_requests":explicit_requests,
            "logical_widen_payload_bytes":payload,"modeled_two_chunk_guard_checks":4,
            "modeled_two_chunk_source_widen_backing_requests":4*explicit_requests,
            "modeled_two_chunk_logical_widen_payload_bytes":4*payload,
            "guard_and_graph_bytes_unchanged":True,"retained_storage_unchanged":True}
    require(exact_equal(result,expected_guard_diagnostic(n,arm)),
            "untimed guard attribution differs from frozen expectation")
    return result


def _case(clock,p,n,regime,index):
    cfg,drive,signal,start,reference,digest,all_drive,all_signal=original._workload(clock,n,regime)
    edges=cfg.connectivity.edge_count
    # The unchanged workload helper already produced its bounded reference.
    # Refuse any budget discrepancy before preparing or timing either arm.
    require(exact_equal(cfg.excitatory_budget_nS,expected_budget_nS(n)),
            "frozen workload configured budget differs")
    offset=index%2
    order=ordered_pairs(2,offset)[0]
    # Instrument completely separate prepared instances (one at a time).
    diagnostics={}
    for arm in order:
        diagnostic,_=_prepare(clock,cfg,arm)
        diagnostics[arm]=_guard_diagnostic(clock,diagnostic,n,arm)
        # No diagnostic circuit, patches, pointer records or scratch survive
        # into the matched measured pair.
        del diagnostic
    _unpatched()

    circuits={};prep={}
    for arm in order:
        circuits[arm],prep[arm]=_prepare(clock,cfg,arm)
    base,candidate=circuits[BASELINE],circuits[CANDIDATE]
    require(all(c.config_fingerprint==digest["configuration_fingerprint"] for c in circuits.values()),
            "prepared configuration fingerprint differs")
    storage=_storage_pair(base,candidate,n)
    graph_digest={arm:original._digest(_graphs(c)) for arm,c in circuits.items()}
    # Actual full/split/cross parity path nonvacuity; helper-only spies,
    # never any timing instrumentation. All actual public calls/references
    # and exact comparisons remain in the original untimed parity helper.
    with _helper_counts(edges) as counts:
        final,parity=original._parity(clock,cfg,drive,signal,start,reference,base,candidate)
    require(exact_equal(counts,expected_public_parity_counts(n)),
            "public parity scratch or fallback path missing")
    _unpatched()
    activity=parity["measured_activity"]
    if regime=="stress":
        require(all(activity[k]>0 for k in ("emitted_spikes","changed_batch_edges_from_start",
                    "nonzero_arrival_trace_final","nonzero_post_trace_final","nonzero_eligibility_final")),
                "stress actual learning nonvacuity failed")
    require(activity["reward_nonzero_steps"]==2,"frozen reward count differs")
    require(exact_equal(activity["configured_budget_nS"],expected_budget_nS(n)),
            "actual parity configured budget differs")

    warmup=[]
    for pair in ordered_pairs(p.warmups,offset):
        for arm in pair:
            _unpatched()
            original._timed_stream(clock,circuits[arm],drive,signal,start,final,cfg)
        warmup.append(list(pair))
    samples={BASELINE:[],CANDIDATE:[]}; measured=[]
    for pair in ordered_pairs(p.repeats,offset):
        for arm in pair:
            _unpatched()
            samples[arm].append(original._timed_stream(clock,circuits[arm],drive,signal,start,final,cfg))
        measured.append(list(pair))
    _unpatched()
    require(exact_equal(_storage_pair(base,candidate,n),storage),"retained storage varied during stream")
    require(all(original._digest(_graphs(c))==graph_digest[arm] for arm,c in circuits.items()),
            "measured stream modified canonical graph or guard")
    require(candidate._runtime_scratch_enabled is True and
            cfg.fingerprint()==digest["configuration_fingerprint"] and
            original._digest(all_drive)==digest["full_stimulus_sha256"] and
            original._digest(all_signal)==digest["full_reward_sha256"] and
            original._digest(drive)==digest["timed_stimulus_sha256"] and
            original._digest(signal)==digest["timed_reward_sha256"] and
            original._digest(start)==digest["start_checkpoint_sha256"],
            "frozen measured configuration or input changed")
    clock.check()
    return {"neurons":n,"edges":edges,"stimulus_profile":regime,
            "comparison":COMPARISON,"own_original_projection_mode":MODE,"arms":dict(ARMS),
            "never_combined":True,"input_and_start_pins":digest,"storage":storage,
            "guard_diagnostic":diagnostics,"public_parity_endpoint_call_counts":counts,
            "parity":parity,"single_preparation_ns_not_distribution":prep,
            "preparation_order":list(order),"warmup_order_discarded":warmup,
            "measured_pair_order":measured,"every_stream_full_final_and_start_checkpoint_exact":True,
            "timing":paired_distribution(samples[BASELINE],samples[CANDIDATE])}


def _runtime():
    return {"python":sys.version.split()[0],"torch":str(torch.__version__),
            "system":platform.system(),"release":platform.release(),"machine":platform.machine(),
            "processor":platform.processor() or "unknown","cpu_threads":torch.get_num_threads(),
            "torch_interop_threads":torch.get_num_interop_threads(),"device":"cpu","dtype":"float32",
            "cuda_build":torch.version.cuda,"hip_build":getattr(torch.version,"hip",None)}


def run(profile):
    p=plan(profile)
    # The separately reviewed manual screen will additionally prove the
    # standard public free CPU route. No GPU use, including in smoke.
    require(torch.get_default_dtype()==torch.float32,"original float32 workload required")
    if profile=="screen":
        require(str(torch.__version__)=="2.16.0+cpu" and torch.version.cuda is None
                and getattr(torch.version,"hip",None) is None and platform.system()=="Linux"
                and platform.machine()=="x86_64" and sys.version_info[:2]==(3,12),
                "screen requires reviewed Linux CPU-only build")
    else:
        require(str(torch.__version__) in REVIEWED_SMOKE_TORCH,"unreviewed smoke Torch build")
    previous=torch.get_num_threads()
    clock=original._Budget(p)
    try:
        torch.set_num_threads(THREADS)
        require(torch.get_num_threads()==THREADS,"cannot enforce CPU thread budget")
        validate_runtime_metadata(_runtime(),profile)
        _unpatched()
        rows=[]
        for n in p.sizes:
            for regime in p.regimes:
                rows.append(_case(clock,p,n,regime,len(rows)))
        require(len(rows)==len(p.sizes)*len(p.regimes)
                and clock.steps==p.max_simulated_outer_steps,"incomplete frozen row or step coverage")
        if "sparse" in p.regimes:
            for n in p.sizes:
                activity={r["stimulus_profile"]:r["parity"]["measured_activity"]
                          for r in rows if r["neurons"]==n}
                require(exact_equal(activity["sparse"]["configured_budget_nS"],
                                    activity["stress"]["configured_budget_nS"]),
                        "same-size actual budget differs across regimes")
                require(activity["sparse"]["emitted_spikes"]<activity["stress"]["emitted_spikes"],
                        "actual activity contrast differs")
        clock.check()
        _unpatched()
        return {"schema":SCHEMA,"status":"completed","profile":profile,
                "timing_measurement_claim_allowed":p.measurement_claim_allowed,
                "source_base_commit":BASE_COMMIT,"source_base_tree":BASE_TREE,
                "existing_source_blob_pins":dict(SOURCE_BLOBS),
                "measurement_source_sha256":measurement_hashes(ROOT),
                "runtime":_runtime(),"configuration":configuration(p,clock.steps),
                "rows":rows,"scope":list(SCOPE)}
    finally:
        torch.set_num_threads(previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("smoke","screen"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    original_threads=torch.get_num_threads()
    result=run(args.profile)
    require(torch.get_num_threads()==original_threads,"CPU thread count not restored")
    _unpatched()
    wire=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8")
    require(len(wire)<=MAX_RAW_BYTES,"scratch receipt byte cap")
    validate_receipt(wire,args.profile,measurement_hashes(ROOT))
    with args.output.open("xb") as out:
        out.write(wire)
    print("completed",args.profile,len(result["rows"]),"scratch matched rows")


if __name__=="__main__":
    main()
