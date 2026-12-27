"""Audit compact actual CI opportunity evidence; never run a model/benchmark.

Source material is exact parsed CI marker receipt bytes, NOT raw job-log
bytes or direct recordings. Regeneration requires the separately retained
receipts; compact audit recomputes each case's opportunity and raw timings.
No GPU, default or performance claim outside the bounded screen.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
from copy import deepcopy
import unittest

ROOT=Path(__file__).resolve().parents[1]
BASE="af92402934592ad0995d7656acdf199f09664594"
PROOF_BLOB="d8a9edaae643e5eae632fb8df8f3157aa014d491"
RUNNER_BLOB="35043d4a273ff34448ac059e13b141f2d184bb9d"
TEST_BLOB="0763e406f3a9341379577ee65400d66a788a3c46"
VERDICT="no_driven_workload_opportunity_stop"
FROZEN_CANONICAL_REPORT_SHA256="918831b02ffcd9c91ebfddc7971826ce21611639b1e888a2425a023d976e78fa"
WINDOW=16
PERIOD=4
PAIRS=5
PLAN=tuple({"name":name,"dtype":dtype,"neurons":n,"length":length,"engineered":eng}
    for dtype in ("float32","float64")
    for name,n,length,eng in (("default_rest",8,48,False),
        ("default_displaced",8,48,False),("default_sparse",16,64,False),
        ("default_active",16,48,False),("engineered_stationary",16,48,True)))
WINDOW_COLUMNS=("offset","logical_step","length","canonical_zero_drive",
    "canonical_zero_conductance","canonical_empty_ring","actual_spikes",
    "actual_E_I_nonzero","actual_state_stationary_except_step","reason",
    "certified","replayed","successful_witness_steps")
PAIR_COLUMNS=("order","chronological_ms","attempt_fallback_ms","ratio","actual_bitwise_parity")
CORE_PINS={
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2"
}
RECEIPT_PINS=[
    {
        "job_id": 161170908272,
        "run_id": 52122661242,
        "event": "push",
        "job_name": "tests (macos-15, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170908272.json",
        "parsed_receipt_bytes": 34331,
        "parsed_receipt_sha256": "c8850feec6289feb95b33e40852d2e4f37c68e0b5d5b0d9590e8589d4016bdfd"
    },
    {
        "job_id": 161170908954,
        "run_id": 52122661242,
        "event": "push",
        "job_name": "tests (ubuntu-latest, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170908954.json",
        "parsed_receipt_bytes": 34388,
        "parsed_receipt_sha256": "5cca382bf7d4498c6765b487bf48ac546955245b510c1976904c9d7297472251"
    },
    {
        "job_id": 161170909052,
        "run_id": 52122661242,
        "event": "push",
        "job_name": "tests (windows-latest, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170909052.json",
        "parsed_receipt_bytes": 34097,
        "parsed_receipt_sha256": "0f462c6613efd3fd40024a9c5ede459f92b7e193aedc710045e3f2ccb7d5ac97"
    },
    {
        "job_id": 161170977082,
        "run_id": 52122682667,
        "event": "pull_request",
        "job_name": "tests (windows-latest, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "84bf1472714c6d782489f3fc9e78101142b72d7b",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170977082.json",
        "parsed_receipt_bytes": 34080,
        "parsed_receipt_sha256": "f83a51f458ffeea17ae36aa7d23dcc176aa8f32465731384ba60d14a17eed9b4"
    },
    {
        "job_id": 161170977467,
        "run_id": 52122682667,
        "event": "pull_request",
        "job_name": "tests (ubuntu-latest, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "84bf1472714c6d782489f3fc9e78101142b72d7b",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170977467.json",
        "parsed_receipt_bytes": 34395,
        "parsed_receipt_sha256": "c48cfb4662cfc4457ddbe249491a4e01595b524dbc45aa3a118c5d04fb589c12"
    },
    {
        "job_id": 161170977506,
        "run_id": 52122682667,
        "event": "pull_request",
        "job_name": "tests (macos-15, 3.11)",
        "workflow_head_commit": "0019eb74e1402f7ffa6b5cea2e085dc7f5cf5614",
        "reported_checkout_commit": "84bf1472714c6d782489f3fc9e78101142b72d7b",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161170977506.json",
        "parsed_receipt_bytes": 34334,
        "parsed_receipt_sha256": "ee92adb448ac2c2f248ae20c7733ca0625626c9994801e64536a1fb734f8ac90"
    },
    {
        "job_id": 161173459380,
        "run_id": 52123466851,
        "event": "main_push",
        "job_name": "tests (ubuntu-latest, 3.11)",
        "workflow_head_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "reported_checkout_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161173459380.json",
        "parsed_receipt_bytes": 34377,
        "parsed_receipt_sha256": "b17adee648686e42f5abaab16a8d10774fef4f759e65917d2329bb6fdd8264a7"
    },
    {
        "job_id": 161173459741,
        "run_id": 52123466851,
        "event": "main_push",
        "job_name": "tests (windows-latest, 3.11)",
        "workflow_head_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "reported_checkout_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161173459741.json",
        "parsed_receipt_bytes": 34123,
        "parsed_receipt_sha256": "d2edd8f572cbd57f01f18f4c6adfe82a33f89e17a76a105e62e6475993d84252"
    },
    {
        "job_id": 161173459818,
        "run_id": 52123466851,
        "event": "main_push",
        "job_name": "tests (macos-15, 3.11)",
        "workflow_head_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "reported_checkout_commit": "1b0044797feeb6f617799dc56ae0298e22f3c7f8",
        "parsed_receipt_file": "quiet-span-opportunity-ci-161173459818.json",
        "parsed_receipt_bytes": 34354,
        "parsed_receipt_sha256": "505da9c27d47a68581b0189bcb4d0e989a7ae04ebe7ec280ecfa5531bf3438c2"
    }
]


def require(ok,why):
    if not ok:raise ValueError(why)


def exact_keys(obj,keys,where):
    require(type(obj) is dict and set(obj)==set(keys),where+" exact fields")


def count(value,where):
    require(type(value) is int and value>=0,where+" integer count")
    return value


def finite_pos(value,where):
    require(type(value) in (int,float) and math.isfinite(value) and value>0,where+" finite positive")
    return value


def same_number(actual,want,where):
    require(type(actual) in (int,float) and math.isfinite(actual) and
            math.isclose(actual,want,rel_tol=1e-12,abs_tol=1e-12),where+" recomputation differs")


def hex64(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def file_blob(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()


def verify_sources(root=ROOT):
    allpins={**CORE_PINS,"scripts/quiet_span_actual_cpu.py":PROOF_BLOB,
             "scripts/quiet_span_opportunity_cpu.py":RUNNER_BLOB,
             "tests/test_quiet_span_opportunity_cpu.py":TEST_BLOB}
    for path,want in allpins.items():
        require(file_blob(root/path)==want,"pinned source drift: "+path)
    tree=ast.parse((root/"scripts/quiet_span_actual_cpu.py").read_bytes())
    pins=[ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="SOURCE_BLOBS" for t in n.targets)]
    require(pins==[CORE_PINS],"producer source pin map differs")


def expected_pulses(plan):
    if plan["name"]=="default_sparse":return [[2,0],[34,plan["neurons"]-1]]
    if plan["name"]=="default_active":return [[t,0 if i%2==0 else plan["neurons"]-1]
        for i,t in enumerate(range(0,plan["length"],8))]
    return []


def expected_reasons(plan):
    if plan["engineered"] or (plan["name"]=="default_rest" and plan["dtype"]=="float32"):
        return ["certified_actual_reference_span"]*3
    if plan["name"]=="default_sparse":
        return ["drive_not_canonical_zero_for_entire_span","stored_conductance_not_canonical_zero"]*2
    if plan["name"]=="default_active":return ["drive_not_canonical_zero_for_entire_span"]*3
    return ["nonstationary_actual_reference_state"]*3


def verify_timing(timing,idx):
    exact_keys(timing,("status","raw_pairs","chronological_median_ms","attempt_fallback_median_ms",
               "median_ratio","paired_median_ratio","wins","qualified"),"timing")
    require(timing["status"]=="complete" and type(timing["raw_pairs"]) is list
            and len(timing["raw_pairs"])==PAIRS,"exact five complete measured pairs")
    raw=timing["raw_pairs"];pairs=[]
    for j,r in enumerate(raw):
        exact_keys(r,PAIR_COLUMNS,"pair")
        require(r["order"]==("AB" if (idx+j)%2==0 else "BA"),"alternation differs")
        a=finite_pos(r["chronological_ms"],"reference ms")
        b=finite_pos(r["attempt_fallback_ms"],"candidate ms")
        same_number(r["ratio"],a/b,"raw pair ratio")
        require(r["actual_bitwise_parity"] is True,"raw pair parity")
        pairs.append(a/b)
    a=statistics.median(r["chronological_ms"] for r in raw)
    b=statistics.median(r["attempt_fallback_ms"] for r in raw)
    ratio=a/b;paired=statistics.median(pairs);wins=sum(v>1 for v in pairs)
    qualified=ratio>=1.05 and paired>=1.05 and wins>=4
    for k,v in (("chronological_median_ms",a),("attempt_fallback_median_ms",b),
                ("median_ratio",ratio),("paired_median_ratio",paired)):
        same_number(timing[k],v,k)
    require(type(timing["wins"]) is int and timing["wins"]==wins,
            "timing win count differs")
    require(timing["qualified"] is qualified,"timing qualification differs")
    return {**{k:v for k,v in timing.items() if k!="raw_pairs"},
            "raw_pairs":[[r[k] for k in PAIR_COLUMNS] for r in raw]}


def verify_disk(disk,idx):
    exact_keys(disk,("order","chronological_ms","attempt_fallback_ms","ratio",
        "chronological_payload_bytes","attempt_payload_bytes",
        "chronological_payload_sha256","attempt_payload_sha256"),"disk pair")
    require(disk["order"]==("AB" if idx%2==0 else "BA"),"disk pair order")
    a=finite_pos(disk["chronological_ms"],"disk base ms")
    b=finite_pos(disk["attempt_fallback_ms"],"disk candidate ms")
    same_number(disk["ratio"],a/b,"disk pair ratio")
    for pre in ("chronological_","attempt_"):
        require(count(disk[pre+"payload_bytes"],"disk bytes")>0
                and hex64(disk[pre+"payload_sha256"]),"disk payload receipt differs")


def verify_opportunity(op,plan):
    exact_keys(op,("windows","canonical_zero_drive_windows","actual_no_spike_windows",
        "actual_stationary_boundary_windows","certified_windows","certified_window_fraction",
        "certified_logical_steps","replayed_logical_steps","replayed_logical_step_fraction",
        "successful_witness_steps","refused_windows","silent_but_refused_windows",
        "refusal_reasons","opportunity_rows"),"opportunity")
    rows=op["opportunity_rows"];n=plan["length"]//WINDOW
    require(type(rows) is list and len(rows)==n,"window plan count differs")
    reasons=expected_reasons(plan)
    require(len(reasons)==n,"expected reason plan differs")
    pulses=expected_pulses(plan)
    for i,r in enumerate(rows):
        exact_keys(r,WINDOW_COLUMNS,"actual window")
        for k in ("offset","logical_step","length","actual_spikes","replayed","successful_witness_steps"):
            count(r[k],k)
        require((r["offset"],r["logical_step"],r["length"])==(i*WINDOW,5+i*WINDOW,WINDOW),
                "window chronology differs")
        for k in ("canonical_zero_drive","canonical_zero_conductance","canonical_empty_ring",
                  "actual_E_I_nonzero","actual_state_stationary_except_step","certified"):
            require(type(r[k]) is bool,"window flag "+k)
        require(r["canonical_zero_drive"] is (not any(t//WINDOW==i for t,_ in pulses)),
                "predeclared drive window differs")
        require(r["reason"]==reasons[i],"observed refusal/certificate reason drift; do not force negative record")
        if r["reason"]=="certified_actual_reference_span":
            require(r["certified"] is True and r["canonical_zero_drive"] is True
                    and r["canonical_zero_conductance"] is True and r["canonical_empty_ring"] is True
                    and r["actual_spikes"]==0 and r["actual_state_stationary_except_step"] is True
                    and (r["replayed"],r["successful_witness_steps"])==(WINDOW-PERIOD,PERIOD),
                    "certificate not supported by observed window fields")
        else:
            require(r["certified"] is False and (r["replayed"],r["successful_witness_steps"])==(0,0),
                    "refused window cannot replay")
            if r["reason"]=="drive_not_canonical_zero_for_entire_span":
                require(not r["canonical_zero_drive"],"drive refusal not supported")
            if r["reason"]=="stored_conductance_not_canonical_zero":
                require(r["canonical_zero_drive"] and not r["canonical_zero_conductance"],
                        "conductance refusal not supported")
    cert=[r for r in rows if r["certified"]]
    expected={"windows":n,"canonical_zero_drive_windows":sum(r["canonical_zero_drive"] for r in rows),
          "actual_no_spike_windows":sum(r["actual_spikes"]==0 for r in rows),
          "actual_stationary_boundary_windows":sum(r["actual_state_stationary_except_step"] for r in rows),
          "certified_windows":len(cert),"certified_window_fraction":len(cert)/n,
          "certified_logical_steps":sum(r["length"] for r in cert),
          "replayed_logical_steps":sum(r["replayed"] for r in cert),
          "replayed_logical_step_fraction":sum(r["replayed"] for r in cert)/plan["length"],
          "successful_witness_steps":sum(r["successful_witness_steps"] for r in cert),
          "refused_windows":n-len(cert),
          "silent_but_refused_windows":sum(r["actual_spikes"]==0 and not r["certified"] for r in rows),
          "refusal_reasons":dict(Counter(r["reason"] for r in rows if not r["certified"]))}
    for k,v in expected.items():
        if type(v) is float:same_number(op[k],v,k)
        else:require(type(op[k]) is type(v) and op[k]==v,"opportunity recomputation "+k)
    return {**{k:v for k,v in op.items() if k!="opportunity_rows"},
            "opportunity_rows":[[r[k] for k in WINDOW_COLUMNS] for r in rows]}


CASE_FIELDS=("case","status","neurons","edges","batch","period","start_step","pulse_positions",
    "actual_spikes","actual_E_nonzero","actual_I_nonzero","opportunity","actual_bitwise_parity",
    "actual_checkpoint_restore_reentry_parity","full_disk_checkpoint_reentry_observation_only",
    "in_memory_full_boundary_timing")


def verify_case(case,idx):
    exact_keys(case,CASE_FIELDS,"case")
    plan=PLAN[idx]
    require(case["case"]==plan and case["status"]=="complete","exact prescribed case/order")
    require((case["neurons"],case["edges"],case["batch"],case["period"],case["start_step"])==
            (plan["neurons"],3*plan["neurons"],1,PERIOD,5),"bounded actual workload identity")
    require(case["pulse_positions"]==expected_pulses(plan),"pulse positions differ")
    require(case["actual_bitwise_parity"] is True and case["actual_checkpoint_restore_reentry_parity"] is True,
            "case actual parity/refreshed checkpoint evidence absent")
    count(case["actual_spikes"],"actual full spike count")
    require(type(case["actual_E_nonzero"]) is bool and type(case["actual_I_nonzero"]) is bool,"E/I flags")
    op=verify_opportunity(case["opportunity"],plan)
    require(case["actual_spikes"]==sum(r["actual_spikes"] for r in case["opportunity"]["opportunity_rows"]),
            "case actual spike totals differ")
    if expected_pulses(plan):
        require(case["actual_spikes"]>=len(expected_pulses(plan)) and case["actual_E_nonzero"] is True
                and case["actual_I_nonzero"] is True,"driven case nonvacuity absent")
    disk=case["full_disk_checkpoint_reentry_observation_only"];verify_disk(disk,idx)
    t=verify_timing(case["in_memory_full_boundary_timing"],idx)
    if not plan["engineered"]:require(t["qualified"] is False,"new representative qualification; stop negative record")
    return {**case,"opportunity":op,"in_memory_full_boundary_timing":t}


def expand_case(compact):
    exact_keys(compact,CASE_FIELDS,"compact case")
    o=compact["opportunity"];t=compact["in_memory_full_boundary_timing"]
    def expand(rows,columns,where):
        require(type(rows) is list and all(type(r) is list and len(r)==len(columns) for r in rows),
                where+" compact shape")
        return [dict(zip(columns,r)) for r in rows]
    return {**compact,"opportunity":{**o,"opportunity_rows":expand(o["opportunity_rows"],WINDOW_COLUMNS,"window")},
            "in_memory_full_boundary_timing":{**t,"raw_pairs":expand(t["raw_pairs"],PAIR_COLUMNS,"timing")}}


SUMMARY_FIELDS=("all_cases_complete","base_commit","driven_certified_windows","driven_logical_steps_observed",
    "driven_replayed_logical_steps","driven_windows_observed","elapsed_suite_seconds","failed_cases",
    "planned_pairs","platform","proof_blob","python","qualifying_representative_cases","reported_checkout_commit",
    "reported_run_id","representative_certified_windows","representative_logical_steps_observed",
    "representative_replayed_logical_steps","representative_windows_observed","runner_blob","schema","scope",
    "soft_budget_seconds","source_blobs","torch","verdict","window_steps")


def verify_summary(summary,pin,cases):
    exact_keys(summary,SUMMARY_FIELDS,"CI printed summary")
    require((summary["schema"],summary["base_commit"],summary["proof_blob"],summary["runner_blob"],
             summary["source_blobs"],summary["reported_run_id"],summary["reported_checkout_commit"])==
            ("quiet_span_opportunity_cpu_v1",BASE,PROOF_BLOB,RUNNER_BLOB,CORE_PINS,str(pin["run_id"]),
             pin["reported_checkout_commit"]),"reported checkout/run/source pins differ")
    require(summary["scope"]=="actual CPU bounded engineering workload screen only; not model, biological or hardware-agnostic performance",
            "scope differs")
    require(summary["all_cases_complete"] is True and summary["failed_cases"]==0
            and summary["planned_pairs"]==PAIRS and summary["window_steps"]==WINDOW
            and summary["soft_budget_seconds"]==25 and summary["verdict"]==VERDICT,
            "incomplete or changed stop verdict")
    elapsed=finite_pos(summary["elapsed_suite_seconds"],"observed suite duration")
    require(elapsed<=30,"suite exceeded preregistered 30s target")
    require(type(summary["platform"]) is str and type(summary["python"]) is str and type(summary["torch"]) is str,
            "missing platform/version provenance")
    osn=pin["job_name"]
    require(("macos" in osn and summary["platform"].startswith("macOS-"))
         or ("windows" in osn and summary["platform"].startswith("Windows-"))
         or ("ubuntu" in osn and summary["platform"].startswith("Linux-")),"job platform differs")
    representative=[c for c in cases if not c["case"]["engineered"]]
    driven=[c for c in representative if c["case"]["name"] in ("default_sparse","default_active")]
    for prefix,subset in (("representative",representative),("driven",driven)):
        total={"windows_observed":sum(c["opportunity"]["windows"] for c in subset),
               "logical_steps_observed":sum(c["case"]["length"] for c in subset),
               "certified_windows":sum(c["opportunity"]["certified_windows"] for c in subset),
               "replayed_logical_steps":sum(c["opportunity"]["replayed_logical_steps"] for c in subset)}
        for key,val in total.items():
            require(type(summary[prefix+"_"+key]) is int and summary[prefix+"_"+key]==val,
                    "recomputed "+prefix+" summary differs")
    require(tuple(summary[k] for k in ("representative_windows_observed","representative_logical_steps_observed",
                     "representative_certified_windows","representative_replayed_logical_steps",
                     "driven_windows_observed","driven_logical_steps_observed",
                     "driven_certified_windows","driven_replayed_logical_steps"))==(26,416,3,36,14,224,0,0)
            and summary["qualifying_representative_cases"]==[],"negative result differs")


def verify_receipt(raw,pin):
    require(len(raw)==pin["parsed_receipt_bytes"] and hashlib.sha256(raw).hexdigest()==pin["parsed_receipt_sha256"],
            "source parsed receipt byte pin differs: "+str(pin["job_id"]))
    obj=json.loads(raw)
    exact_keys(obj,("schema","job_id","summary","cases"),"parsed marker receipt")
    require(obj["schema"]=="parsed_ci_marker_receipt_v1" and obj["job_id"]==pin["job_id"],
            "parsed marker receipt identity")
    cases=obj["cases"]
    require(type(cases) is list and len(cases)==len(PLAN),"exact 10-case receipt")
    compact=[verify_case(c,i) for i,c in enumerate(cases)]
    verify_summary(obj["summary"],pin,cases)
    return {"receipt":pin,"summary":{k:v for k,v in obj["summary"].items() if k!="source_blobs"},
            "cases":compact}


def verify_compact_job(job,pin):
    exact_keys(job,("receipt","summary","cases"),"compact job")
    require(job["receipt"]==pin,"compact receipt provenance differs")
    exact_keys(job["summary"],set(SUMMARY_FIELDS)-{"source_blobs"},"compact summary")
    require(type(job["cases"]) is list and len(job["cases"])==len(PLAN),"compact case count differs")
    original=[expand_case(c) for c in job["cases"]]
    for i,c in enumerate(original):
        require(verify_case(c,i)==job["cases"][i],"compact record not canonical")
    verify_summary({**job["summary"],"source_blobs":CORE_PINS},pin,original)


def aggregate_totals(jobs):
    cases=[c for j in jobs for c in j["cases"]]
    representative=[c for c in cases if not c["case"]["engineered"]]
    driven=[c for c in representative if c["case"]["name"] in ("default_sparse","default_active")]
    def metrics(rows):
        return {"case_count":len(rows),"windows":sum(c["opportunity"]["windows"] for c in rows),
            "logical_steps":sum(c["case"]["length"] for c in rows),
            "certified_windows":sum(c["opportunity"]["certified_windows"] for c in rows),
            "replayed_logical_steps":sum(c["opportunity"]["replayed_logical_steps"] for c in rows),
            "silent_but_refused_windows":sum(c["opportunity"]["silent_but_refused_windows"] for c in rows),
            "timing_qualified_cases":sum(c["in_memory_full_boundary_timing"]["qualified"] for c in rows)}
    return {"job_count":len(jobs),"actual_cases":len(cases),"actual_pairs":PAIRS*len(cases),
            "all_cases":metrics(cases),"representative":metrics(representative),"driven":metrics(driven),
            "suite_seconds_min":min(j["summary"]["elapsed_suite_seconds"] for j in jobs),
            "suite_seconds_max":max(j["summary"]["elapsed_suite_seconds"] for j in jobs),
            "actual_bitwise_parity_all_cases":all(c["actual_bitwise_parity"] for c in cases),
            "actual_checkpoint_reentry_parity_all_cases":all(c["actual_checkpoint_restore_reentry_parity"] for c in cases),
            "all_same_negative_verdict":all(j["summary"]["verdict"]==VERDICT for j in jobs)}


def exact_final_pins():
    # Never accept a partial six-job draft or a machine-selected subset.
    pins=RECEIPT_PINS
    require(len(pins)==9 and len({p["job_id"] for p in pins})==9,"all nine exact job receipts required")
    groups=Counter(p["event"] for p in pins)
    require(groups=={"push":3,"pull_request":3,"main_push":3},"exact three OS jobs per event")
    for event in groups:
        group=[p for p in pins if p["event"]==event]
        require(len({p["run_id"] for p in group})==1 and
            {p["job_name"] for p in group}=={"tests (macos-15, 3.11)","tests (ubuntu-latest, 3.11)","tests (windows-latest, 3.11)"},
            "each event requires exact three OS matrix")
    return pins


def build(receipt_dir):
    jobs=[verify_receipt((receipt_dir/p["parsed_receipt_file"]).read_bytes(),p) for p in exact_final_pins()]
    report={"schema":"quiet_span_opportunity_negative_ci_v1","source_kind":"exact parsed CI marker receipts, not raw log bytes",
        "source_proof_blob":PROOF_BLOB,"source_runner_blob":RUNNER_BLOB,"source_test_blob":TEST_BLOB,
        "source_core_blobs":CORE_PINS,"window_columns":list(WINDOW_COLUMNS),"pair_columns":list(PAIR_COLUMNS),
        "verdict":VERDICT,"jobs":jobs,"aggregate":aggregate_totals(jobs)}
    validate(report)
    return report


def validate(report):
    exact_keys(report,("schema","source_kind","source_proof_blob","source_runner_blob","source_test_blob",
        "source_core_blobs","window_columns","pair_columns","verdict","jobs","aggregate"),"aggregate report")
    require((report["schema"],report["source_kind"],report["source_proof_blob"],report["source_runner_blob"],
            report["source_test_blob"],report["source_core_blobs"],report["window_columns"],report["pair_columns"],report["verdict"])==
        ("quiet_span_opportunity_negative_ci_v1","exact parsed CI marker receipts, not raw log bytes",
         PROOF_BLOB,RUNNER_BLOB,TEST_BLOB,CORE_PINS,list(WINDOW_COLUMNS),list(PAIR_COLUMNS),VERDICT),"aggregate schema, source or scope differs")
    require(type(report["jobs"]) is list and len(report["jobs"])==len(exact_final_pins()),"exact final nine compact jobs")
    for job,pin in zip(report["jobs"],exact_final_pins()):verify_compact_job(job,pin)
    agg=aggregate_totals(report["jobs"])
    require(report["aggregate"]==agg,"compact aggregate recomputation differs")
    require((agg["actual_cases"],agg["actual_pairs"],agg["representative"]["windows"],
             agg["representative"]["logical_steps"],agg["representative"]["certified_windows"],
             agg["representative"]["replayed_logical_steps"],agg["representative"]["timing_qualified_cases"],
             agg["driven"]["windows"],agg["driven"]["logical_steps"],agg["driven"]["certified_windows"],
             agg["driven"]["replayed_logical_steps"])==(90,450,234,3744,27,324,0,126,2016,0,0),
             "final negative evidence totals differ")
    require(agg["actual_bitwise_parity_all_cases"] and agg["actual_checkpoint_reentry_parity_all_cases"]
            and agg["all_same_negative_verdict"] and agg["all_cases"]["timing_qualified_cases"]==0,
            "actual parity, no timing qualification or stop verdict not universal")
    return agg


def frozen_digest(report):
    raw=json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_frozen(report):
    aggregate=validate(report)
    require(frozen_digest(report)==FROZEN_CANONICAL_REPORT_SHA256,
            "frozen canonical JSON evidence digest differs")
    return aggregate


class TestQuietSpanNegativeCIEvidence(unittest.TestCase):
    # Historical record audit independent of the future working tree's
    # engine version. The original actual #549/#550 runtime tests still
    # manage their own source gates. No new Torch workload here.
    def test_exact_nine_ci_marker_receipt_record(self):
        report=json.loads((ROOT/"benchmarks/results/quiet_span_opportunity_negative_ci.json").read_bytes())
        result=verify_frozen(report)
        self.assertEqual(result["actual_cases"],90)
        self.assertEqual(result["actual_pairs"],450)
        self.assertEqual(result["representative"]["certified_windows"],27)
        self.assertEqual(result["driven"]["certified_windows"],0)
        self.assertEqual(result["all_cases"]["timing_qualified_cases"],0)

    def test_rejects_incomplete_or_forged_aggregate(self):
        original=json.loads((ROOT/"benchmarks/results/quiet_span_opportunity_negative_ci.json").read_bytes())
        def mutate(which):
            report=deepcopy(original)
            case=report["jobs"][0]["cases"][0]
            if which=="missing_job":report["jobs"].pop()
            elif which=="receipt_sha":report["jobs"][0]["receipt"]["parsed_receipt_sha256"]="0"*64
            elif which=="source_blob":report["source_runner_blob"]="0"*40
            elif which=="fake_speed":case["in_memory_full_boundary_timing"]["median_ratio"]=2.0
            elif which=="false_pair":case["in_memory_full_boundary_timing"]["raw_pairs"][0][-1]=False
            elif which=="false_qualification":case["in_memory_full_boundary_timing"]["qualified"]=True
            elif which=="false_reason":case["opportunity"]["opportunity_rows"][0][WINDOW_COLUMNS.index("reason")]="nonstationary_actual_reference_state"
            elif which=="false_replay":case["opportunity"]["opportunity_rows"][0][WINDOW_COLUMNS.index("replayed")]=99
            elif which=="false_restore":case["actual_checkpoint_restore_reentry_parity"]=False
            elif which=="false_total":report["aggregate"]["actual_pairs"]+=1
            return report
        for which in ("missing_job","receipt_sha","source_blob","fake_speed","false_pair",
                      "false_qualification","false_reason","false_replay","false_restore","false_total"):
            with self.subTest(which=which):
                with self.assertRaises(ValueError):validate(mutate(which))
        # Even a coherent altered metadata field that still satisfies
        # derived values cannot pass the independently frozen record digest.
        changed=deepcopy(original)
        changed["jobs"][0]["summary"]["python"]="invented-version"
        validate(changed)
        with self.assertRaisesRegex(ValueError,"frozen canonical JSON"):verify_frozen(changed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--receipts",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--check",type=Path)
    p.add_argument("--source-root",type=Path,help="optional exact historical checkout for raw source byte verification")
    args=p.parse_args()
    if args.source_root:verify_sources(args.source_root)
    if args.check:
        print(json.dumps(verify_frozen(json.loads(args.check.read_bytes())),sort_keys=True))
    elif args.receipts and args.output:
        report=build(args.receipts)
        verify_frozen(report)
        args.output.write_text(json.dumps(report,sort_keys=True,separators=(",",":"))+"\n",encoding="utf-8")
        print(json.dumps(report["aggregate"],sort_keys=True))
    else:p.error("use --check PATH or --receipts DIR --output PATH")


if __name__=="__main__":main()
