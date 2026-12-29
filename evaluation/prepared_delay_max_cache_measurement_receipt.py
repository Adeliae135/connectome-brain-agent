"""Strict stdlib-only receipt validation for the separate delay maximum measurement."""
import json
import math
import re

from evaluation.prepared_delay_max_cache_measurement_plan import (
    ARMS, BASE_COMMIT, BASE_TREE, BASELINE, CANDIDATE, COMPARISON,
    EDGES_PER_CELL, MAX_RAW_BYTES, MEASUREMENT_FILES, MODE, REVIEWED_SMOKE_TORCH,
    SCHEMA, SCOPE, SOURCE_BLOBS, STEPS, THREADS, configuration, exact_equal,
    expected_budget_nS, expected_diagnostic, expected_storage,
    ordered_pairs, paired_distribution, plan,
)


def require(ok,message):
    if not ok:
        raise ValueError(message)


def _keys(value,keys):
    require(type(value) is dict and set(value)==set(keys),"unexpected receipt fields")


def _same(actual,expected,message):
    require(exact_equal(actual,expected),message)


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}",value) is not None


def _text(value):
    return (type(value) is str and 0<len(value)<=256
            and all(ch.isprintable() for ch in value))


def _positive_int(value,maximum):
    return type(value) is int and 0<value<=maximum


def _pairs(values):
    out={}
    for k,v in values:
        require(k not in out,"duplicate receipt key")
        out[k]=v
    return out


def _constant(_):
    raise ValueError("nonfinite receipt constant")


def _finite_float(raw):
    number=float(raw)
    require(math.isfinite(number),"nonfinite receipt number")
    return number


def parse_receipt(raw):
    require(type(raw) is bytes and 0<len(raw)<=MAX_RAW_BYTES,"receipt byte bound")
    try:
        return json.loads(raw.decode("utf-8"),object_pairs_hook=_pairs,
                          parse_constant=_constant,parse_float=_finite_float)
    except (UnicodeError,RecursionError,OverflowError) as exc:
        raise ValueError("invalid receipt encoding or nesting") from exc


def validate_runtime_metadata(runtime,profile):
    _keys(runtime,("python","torch","numpy","system","release","machine","processor",
                   "cpu_threads","torch_interop_threads","device","dtype","cuda_build","hip_build"))
    require(all(_text(runtime[k]) for k in ("python","torch","numpy","system","release","machine","processor")),
            "invalid runtime strings")
    require(runtime["device"]=="cpu" and runtime["dtype"]=="float32"
            and type(runtime["device"]) is str and type(runtime["dtype"]) is str
            and type(runtime["cpu_threads"]) is int and runtime["cpu_threads"]==THREADS
            and _positive_int(runtime["torch_interop_threads"],1024),"unexpected CPU runtime")
    require(re.fullmatch(r"3\.[0-9]+\.[0-9]+",runtime["python"]) is not None
            and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",runtime["numpy"]) is not None,
            "unexpected Python or NumPy version")
    for key in ("cuda_build","hip_build"):
        require(runtime[key] is None or _text(runtime[key]),"unexpected build metadata")
    if profile=="screen":
        require(runtime["system"]=="Linux" and runtime["machine"]=="x86_64"
                and runtime["python"].split(".")[:2]==["3","12"]
                and runtime["torch"]=="2.16.0+cpu" and runtime["numpy"]=="2.6.0"
                and runtime["cuda_build"] is None and runtime["hip_build"] is None,
                "screen requires reviewed public Linux CPU-only build")
    elif profile=="smoke":
        reviewed_platform_wheels={
            "Linux":("2.16.0+cpu","2.16.0+cu132"),
            "Windows":("2.16.0+cpu",),
            "Darwin":("2.16.0",),
        }
        require(runtime["torch"] in REVIEWED_SMOKE_TORCH
                and runtime["torch"] in reviewed_platform_wheels.get(runtime["system"],())
                and runtime["hip_build"] is None,
                "smoke requires reviewed platform and Torch build")
        if runtime["torch"]=="2.16.0+cu132":
            require(type(runtime["cuda_build"]) is str
                    and re.fullmatch(r"13\.2(?:\.[0-9]+)?",runtime["cuda_build"]) is not None,
                    "CUDA build metadata inconsistent with cu132 wheel")
        else:
            require(runtime["cuda_build"] is None,"unexpected CUDA metadata on non-CUDA wheel")
    else:
        raise ValueError("unknown runtime metadata profile")


def _parity(parity,n,e,regime):
    gates=("full_same_mode_trace_and_checkpoint_exact",
           "full_independent_reference_existing_tolerances",
           "split_checkpoint_exact","cross_restore_exact","inhibitory_weights_unchanged")
    _keys(parity,(*gates,"spike_comparisons_same_mode","analog_comparisons_same_mode",
                  "middle_checkpoint_sha256","final_checkpoint_sha256","measured_activity"))
    require(all(parity[k] is True for k in gates),"failed trace or checkpoint gate")
    require(_sha(parity["middle_checkpoint_sha256"]) and _sha(parity["final_checkpoint_sha256"]),
            "invalid checkpoint hash")
    _same(parity["spike_comparisons_same_mode"],STEPS*n,"spike denominator differs")
    _same(parity["analog_comparisons_same_mode"],4*STEPS*n,"analog denominator differs")
    activity=parity["measured_activity"]
    limits={"emitted_spikes":STEPS*n,"changed_batch_edges_from_start":e,
            "nonzero_arrival_trace_final":e,"nonzero_post_trace_final":n,
            "nonzero_eligibility_final":e,"reward_nonzero_steps":STEPS}
    _keys(activity,(*limits,"spike_fraction","configured_budget_nS"))
    require(all(type(activity[k]) is int and 0<=activity[k]<=limit for k,limit in limits.items()),
            "invalid activity denominator")
    _same(activity["reward_nonzero_steps"],2,"frozen reward pulse count differs")
    require(type(activity["spike_fraction"]) is float
            and math.isfinite(activity["spike_fraction"])
            and activity["spike_fraction"]==activity["emitted_spikes"]/(STEPS*n),
            "invalid activity fraction")
    _same(activity["configured_budget_nS"],expected_budget_nS(n),"frozen configured budget differs")
    require(all(activity[k]>0 for k in ("emitted_spikes","changed_batch_edges_from_start",
                "nonzero_arrival_trace_final","nonzero_post_trace_final","nonzero_eligibility_final")),
            "learning nonvacuity failed")
    return activity


def _timing(row,p,index):
    offset=index%2
    _same(row["preparation_order"],list(ordered_pairs(2,offset)[0]),"preparation order differs")
    _same(row["warmup_order_discarded"],[list(x) for x in ordered_pairs(p.warmups,offset)],
          "warmup order differs")
    _same(row["measured_pair_order"],[list(x) for x in ordered_pairs(p.repeats,offset)],
          "measured pair order differs")
    cap=p.internal_seconds*10**9
    prep=row["single_preparation_ns_not_distribution"]
    _keys(prep,(BASELINE,CANDIDATE))
    require(all(_positive_int(t,cap) for t in prep.values()),"invalid preparation duration")
    timing=row["timing"]
    require(type(timing) is dict,"invalid timing distribution")
    for arm in (BASELINE,CANDIDATE):
        require(type(timing.get(arm)) is dict,"missing timing arm")
        samples=timing[arm].get("samples_ns")
        require(type(samples) is list and len(samples)==p.repeats
                and all(_positive_int(t,cap) for t in samples),"invalid timing samples")
    a,b=timing[BASELINE]["samples_ns"],timing[CANDIDATE]["samples_ns"]
    _same(timing,paired_distribution(a,b),"inconsistent timing distribution")
    return sum(prep.values())+sum(a)+sum(b)


def validate_receipt(raw,profile,expected_hashes):
    """Validate completed exact receipt bytes against independent pinned sources.

    Reject unknown/malformed/partial evidence. No performance threshold.
    """
    try:
        return _validate(parse_receipt(raw),profile,expected_hashes)
    except (KeyError,TypeError,AttributeError,IndexError,RecursionError,OverflowError) as exc:
        raise ValueError("invalid receipt structure or numeric bounds") from exc


def _validate(report,profile,expected_hashes):
    p=plan(profile)
    _keys(expected_hashes,MEASUREMENT_FILES)
    require(all(_sha(x) for x in expected_hashes.values()),"invalid expected source hashes")
    _keys(report,("schema","status","profile","timing_measurement_claim_allowed",
                  "source_base_commit","source_base_tree","existing_source_blob_pins",
                  "measurement_source_sha256","runtime","configuration","rows","scope"))
    _same(report["schema"],SCHEMA,"schema differs")
    _same(report["status"],"completed","receipt incomplete")
    _same(report["profile"],profile,"profile differs")
    _same(report["timing_measurement_claim_allowed"],p.measurement_claim_allowed,"claim scope differs")
    _same(report["source_base_commit"],BASE_COMMIT,"source base differs")
    _same(report["source_base_tree"],BASE_TREE,"source tree differs")
    _same(report["existing_source_blob_pins"],SOURCE_BLOBS,"source blob pin map differs")
    _same(report["measurement_source_sha256"],expected_hashes,"measurement file hashes differ")
    _same(report["scope"],SCOPE,"scope differs")
    _same(report["configuration"],configuration(p,p.max_simulated_outer_steps),"configuration differs")
    validate_runtime_metadata(report["runtime"],profile)
    rows=report["rows"]
    expected=[(n,regime) for n in p.sizes for regime in p.regimes]
    require(type(rows) is list and len(rows)==len(expected),"missing or extra rows")
    inputs={};activities={};graphs={};elapsed=0
    for index,(row,(n,regime)) in enumerate(zip(rows,expected,strict=True)):
        _keys(row,("neurons","edges","stimulus_profile","comparison","own_original_projection_mode",
                   "arms","never_combined","input_and_start_pins","storage","delay_diagnostic",
                   "exact_original_engine_and_binding_checks","graph_guard_digest_sha256","parity",
                   "single_preparation_ns_not_distribution","preparation_order",
                   "warmup_order_discarded","measured_pair_order",
                   "every_stream_full_final_and_start_checkpoint_exact","timing"))
        e=n*EDGES_PER_CELL
        _same([row["neurons"],row["edges"],row["stimulus_profile"],row["comparison"],
               row["own_original_projection_mode"]],[n,e,regime,COMPARISON,MODE],"row scope differs")
        _same(row["arms"],ARMS,"arm identity differs")
        require(row["never_combined"] is True
                and row["every_stream_full_final_and_start_checkpoint_exact"] is True,
                "missing exact pair or per-stream gate")
        pins=row["input_and_start_pins"]
        _keys(pins,("configuration_fingerprint","full_stimulus_sha256","full_reward_sha256",
                   "timed_stimulus_sha256","timed_reward_sha256","start_checkpoint_sha256"))
        require(all(_sha(x) for x in pins.values()),"invalid input or start pins")
        inputs[n,regime]=pins
        _same(row["storage"],expected_storage(n),"retained original storage differs")
        require(row["exact_original_engine_and_binding_checks"] is True
                and _sha(row["graph_guard_digest_sha256"]),"missing original binding or graph evidence")
        graphs[n,regime]=row["graph_guard_digest_sha256"]
        activities[n,regime]=_parity(row["parity"],n,e,regime)
        checkpoint_pins={"start_checkpoint_sha256":pins["start_checkpoint_sha256"],
                         "middle_checkpoint_sha256":row["parity"]["middle_checkpoint_sha256"],
                         "final_checkpoint_sha256":row["parity"]["final_checkpoint_sha256"],
                         "graph_guard_digest_sha256":row["graph_guard_digest_sha256"]}
        _same(row["delay_diagnostic"],{arm:expected_diagnostic(n,arm,checkpoint_pins)
                       for arm in (BASELINE,CANDIDATE)},"untimed real cache/scan coverage differs")
        elapsed+=_timing(row,p,index)
    require(elapsed<=p.internal_seconds*10**9,"recorded timed durations exceed internal bound")
    if "sparse" in p.regimes:
        for n in p.sizes:
            a,b=inputs[n,"stress"],inputs[n,"sparse"]
            require(graphs[n,"stress"]==graphs[n,"sparse"],"same-size canonical graph guard differs")
            require(all(a[k]==b[k] for k in ("configuration_fingerprint","full_reward_sha256",
                                            "timed_reward_sha256"))
                    and a["full_stimulus_sha256"]!=b["full_stimulus_sha256"]
                    and a["timed_stimulus_sha256"]!=b["timed_stimulus_sha256"],
                    "workload regime pins differ from frozen contrast")
            _same(activities[n,"sparse"]["configured_budget_nS"],
                  activities[n,"stress"]["configured_budget_nS"],"same-size budget differs across regimes")
            require(activities[n,"sparse"]["emitted_spikes"]<activities[n,"stress"]["emitted_spikes"],
                    "actual sparse activity contrast failed")
    return report
