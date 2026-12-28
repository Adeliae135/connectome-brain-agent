"""Frozen 4K-only actual Metal qualification plan and report gate; no Torch."""
from __future__ import annotations
from hashlib import sha1
import math
from pathlib import Path
import re
import subprocess
from evaluation import metal_deferred_dispatch_adapter as adapter
from evaluation.metal_deferred_zero_reward_emission import APPROVED_BASE_SHADER_SHA256,APPROVED_DEFERRED_SHADER_SHA256

REVIEWED_ADAPTER_COMMIT="0150e2f424b2d748f2605df4772581e9174687bd"
REVIEWED_MAIN_MERGE="ab96882583715d6a64ab287bed8bf6e92ebd5933"
N=4096
E=65536
STEPS=128
CHUNK=64
TILE=32
LATE_CHUNK=8
LATE_TILE=4
ORIGINAL_REQUIRED=3355443200
REQUIRED=3356491776
STATE_ELEMENTS=217088
STATE_LIMIT=10_000_000
BASE_SOURCE_BLOBS={
  "evaluation/native_metal_deferred_zero_reward_emission.py": "443a0d194696ab4a7ed64e7b0a4d1dd51982a2e0",
  "evaluation/metal_deferred_dispatch_adapter.py": "18c52802d647f77bb930d74d2b721b797d940464",
  "evaluation/native_metal_tiled_validation.py": "34b855a3cda504252643ceadee7c22c3d02e4b2a",
  "evaluation/native_metal_vector_output.py": "dc0ac2b9b87333a0126de637b5d0770e07eabf8a",
  "evaluation/native_metal_learning_profile.py": "da14fef1ba413fa356e2e31dd7aa7e09a290da77",
  "evaluation/native_metal_streamed_drive.py": "b4801e12f88a60371c1fc0b53254bbe954020d53",
  "evaluation/native_cuda_learning_scale_benchmark.py": "370e75c9ba1fd5d36952dcbd4536a180606379dd",
  "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
  "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
  "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
  "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5",
  "evaluation/metal_incoming_benchmark.py": "7ea6bd1b73572eb45ad4611cfbe87600d6643adc",
  "evaluation/compiled_dynamics_probe.py": "5c9a13d8c91affc3ca45c5b67948c3a13f491c76",
  "evaluation/native_learning_scale_plan.py": "262db8bd09cb5ea78f09414a1c3b50fa69a1b235",
  "tests/test_metal_contiguous_budget.py": "070cc46d43d900188367e105b709150fdcbe022c"
}
SOURCE_BLOBS={**adapter.SOURCE_BLOBS,**BASE_SOURCE_BLOBS}
STATUS_ARGS=["git","status","--porcelain=v1","--untracked-files=all","--ignore-submodules=none"]
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")
LATE_ZERO_REWARD=(0.,1.,0.,0.,-1.,1.,0.,0.)
LATE_REWARDED=(0.,0.,1.,-1.,0.,0.,0.,1.)
CASES=("main_0","main_1","main_restored_replay","late_final_zero","late_final_reward","threshold")


def require(ok,message):
    if not ok:raise RuntimeError("4K qualification refused: "+message)


def verify_sources(root):
    adapter.verify_sources(root)
    for path,want in BASE_SOURCE_BLOBS.items():
        b=(Path(root)/path).read_bytes()
        require(sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==want,"reviewed source drift: "+path)


def sha40(value):return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{40}",value) is not None
def sha64(value):return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None


def checkout(root,expected_commit,expected_tree):
    require(sha40(expected_commit) and sha40(expected_tree),"expected exact checkout commit/tree")
    def git(args):
        return subprocess.run(args,cwd=root,check=True,capture_output=True,text=True,timeout=20).stdout.strip()
    head=git(["git","rev-parse","HEAD"]);tree=git(["git","rev-parse","HEAD^{tree}"])
    status=git(STATUS_ARGS)
    require(head==expected_commit and tree==expected_tree and not status,"checkout commit/tree/clean status differs")
    for reviewed in (REVIEWED_ADAPTER_COMMIT,REVIEWED_MAIN_MERGE):
        subprocess.run(["git","merge-base","--is-ancestor",reviewed,head],
                       cwd=root,check=True,capture_output=True,timeout=20)
    return {"commit":head,"tree":tree,"status_porcelain":status,"reviewed_adapter_ancestor":True,
            "reviewed_main_merge_ancestor":True}


def expected_reward(case):
    if case in ("main_0","main_1","main_restored_replay"):
        start=0 if case=="main_0" else CHUNK
        return tuple(-1. if t%16==13 else 1. if t%8==5 else 0. for t in range(start,start+CHUNK))
    if case=="late_final_zero":return LATE_ZERO_REWARD
    if case=="late_final_reward":return LATE_REWARDED
    if case=="threshold":return (0.,)
    raise ValueError("unknown fixed 4K case")


def dispatch_plan(case):
    reward=expected_reward(case);modes=tuple(1 if v==0. else 2 for v in reward)
    old=3*len(modes)+modes.count(2)+1
    deferred=sum(x==1 for x in modes[:-1])
    return {"steps":len(modes),"rewarded":modes.count(2),"zero_reward":modes.count(1),
            "original":old,"deferred":deferred,"acknowledged":old-deferred,
            "final_mode":modes[-1],"spike_positions":len(modes)*N,"analog_positions":4*len(modes)*N}


def check_preflight(p):
    require(isinstance(p,dict) and isinstance(p.get("baseline"),dict),"missing original preflight")
    q=p["baseline"]
    require(q.get("required_bytes")==ORIGINAL_REQUIRED and q.get("native_state_elements")==STATE_ELEMENTS
            and q.get("native_state_limit")==STATE_LIMIT and q.get("state_allowed") is True,
            "original 4K state/memory gate changed")
    require(p==adapter.tighten_admission(q) and p["required_bytes"]==REQUIRED,"adapter reserve/gate changed")
    return p["allowed"] is True


def check_submission(row,case):
    p=dispatch_plan(case)
    require(row.get("case")==case and row.get("plan")==p,"wrong case or frozen dispatch plan")
    require(row.get("baseline_native_dispatches")==p["original"],"baseline dispatch counter")
    for side in ("baseline","candidate"):
        require(row.get(side+"_native_steps_delta")==p["steps"] and row.get(side+"_native_chunks_delta")==1,
                "native cumulative counter delta")
    r=row.get("candidate_receipt",{})
    want={"steps":p["steps"],"expected_original":p["original"],"original_calls_observed":p["original"],
          "submitted_calls":p["acknowledged"],"deferred_emissions":p["deferred"],
          "fused_integrations":p["deferred"],"complete_submission":True,"attempted_native_calls":p["acknowledged"],
          "unknown_native_calls":0,"poisoned":False,"public_validation_passed":True}
    require(r==want and row.get("candidate_native_dispatches")==p["acknowledged"],
            "candidate exact acknowledged/unknown/fused/public counters")
    require(row.get("mps_synchronized") is True and row.get("native_outputs_checkpoint_exact") is True,
            "native synchronization or exact state missing")
    require(row.get("compared_spike_positions")==p["spike_positions"] and
            row.get("compared_analog_positions")==p["analog_positions"] and
            row.get("inputs_exact") is True and row.get("input_checkpoint_unchanged") is True and
            sha64(row.get("drive_sha256")) and sha64(row.get("reward_sha256")),
            "actual trace/input/checkpoint evidence incomplete")
    return True


def validate_complete(r):
    """Strict actual report shape; a locally mocked/synthetic receipt is not qualification."""
    require(r.get("schema")=="native_metal_deferred_4k_qualification_v1" and r.get("status")=="complete_4k_correctness_only",
            "actual 4K report not complete")
    require(r.get("actual_mps") is True and r.get("performance_measured") is False and
            r.get("qualified_65k") is False and r.get("default_promoted") is False,
            "invalid actual-only scope flags")
    require(r.get("condition")=={"neurons":N,"edges":E,"steps":STEPS,"chunk":CHUNK,"reference_tile":TILE,
                                 "late_chunk":LATE_CHUNK,"late_reference_tile":LATE_TILE,"learning":"competitive","batch":1,"dtype":"float32"},
            "actual workload differs")
    e=r.get("environment",{})
    require(e.get("device")=="mps" and e.get("mps_available") is True and
            e.get("fast_math")=="0" and e.get("fallback")=="0" and isinstance(e.get("torch"),str)
            and isinstance(e.get("platform"),str),"actual MPS environment incomplete")
    a,b=r.get("checkout_before"),r.get("checkout_after")
    require(isinstance(a,dict) and a==b and sha40(a.get("commit")) and sha40(a.get("tree"))
            and a.get("status_porcelain")=="" and a.get("reviewed_adapter_ancestor") is True
            and a.get("reviewed_main_merge_ancestor") is True,
            "checkout changed or untrusted")
    require(r.get("expected_checkout")=={"commit":a["commit"],"tree":a["tree"]} and
            r.get("reviewed_adapter_commit")==REVIEWED_ADAPTER_COMMIT and r.get("reviewed_main_merge")==REVIEWED_MAIN_MERGE and
            r.get("source_blobs")==SOURCE_BLOBS and sha64(r.get("runner_sha256"))
            and sha64(r.get("plan_sha256")) and sha64(r.get("config_fingerprint")) and
            r.get("shader_sha256")=={"base":APPROVED_BASE_SHADER_SHA256[N],"deferred":APPROVED_DEFERRED_SHADER_SHA256[N]},
            "actual same-source provenance incomplete")
    require(check_preflight(r["preflight_initial"]) and check_preflight(r["candidate_construction_preflight"])
            and check_preflight(r["fault_preflight"]) and check_preflight(r["fault_construction_preflight"]),
            "actual memory admission refused")
    rows=r.get("cases",{})
    require(set(rows)==set(CASES),"missing actual case")
    for case in CASES:check_submission(rows[case],case)
    for case in ("main_0","main_1","late_final_zero","late_final_reward"):
        row=rows[case]
        require(row.get("reference_spike_mismatches")==0 and row.get("reference_checkpoint_parity") is True
                and row.get("independent_reference_tiles")==dispatch_plan(case)["steps"]//(TILE if case.startswith("main") else LATE_TILE),
                "independent chronological reference missing")
        require(row.get("compared_spike_positions")==dispatch_plan(case)["spike_positions"]
                and row.get("compared_analog_positions")==dispatch_plan(case)["analog_positions"],"actual trace positions")
        require(set(row.get("reference_errors",{}))=={"baseline","candidate"} and all(
            set(x)==set(FIELDS) and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in x.values())
            for x in row["reference_errors"].values()),"reference numeric receipt")
        require(row.get("inputs_exact") is True and row.get("input_checkpoint_unchanged") is True,
                "input or checkpoint mutation")
    require(rows["main_0"].get("late_pending_e",0)>0 and rows["main_0"].get("late_pending_i",0)>0
            and rows["late_final_zero"].get("last_step_spikes",0)>0 and rows["late_final_zero"].get("late_pending_e",0)>0
            and rows["late_final_zero"].get("late_pending_i",0)>0 and rows["late_final_reward"].get("first_four_e_current_nonzero",0)>0
            and rows["late_final_reward"].get("first_four_i_current_nonzero",0)>0,
            "late E/I/final flush nonvacuity missing")
    require(r.get("signed_zero_initial_pending_positions",0)>0 and r.get("changed_exc_edges",0)>0
            and r.get("inhibitory_weight_changes")==0,"signed zero or learned state vacuous")
    disk=r.get("disk_restore",{})
    require(set(disk)=={"baseline","candidate"} and all(x.get("logical_step")==64
            and x.get("payload_bytes",0)>0 and sha64(x.get("payload_sha256")) and x.get("verified") is True
            and x.get("decoded_sections_bitwise") is True for x in disk.values())
            and rows["main_restored_replay"].get("restored_vs_live_bitwise") is True,
            "actual disk restore and continuation missing")
    threshold=r.get("threshold",{})
    require(set(threshold)=={"baseline","candidate"} and all(x.get("spikes")==1820
            and x.get("spike_mismatches")==0 and x.get("max_abs_voltage_error")==0
            and x.get("checkpoint")=="passed" for x in threshold.values()),"threshold gate")
    fault=r.get("fault",{})
    require(fault.get("fresh_sacrificial_instance") is True and fault.get("native_guard") is True
            and fault.get("private_layout_rejected_before_learning_dispatch") is True
            and fault.get("poisoned") is True and fault.get("retry_refused_without_dispatch") is True
            and fault.get("candidate_initial_counts")==[0,0] and fault.get("candidate_final_counts")==[0,0],
            "actual fault/poison refusal missing")
    f=fault.get("receipt",{})
    require(f=={"steps":1,"expected_original":4,"original_calls_observed":0,"submitted_calls":0,
                "deferred_emissions":0,"fused_integrations":0,"complete_submission":False,
                "attempted_native_calls":0,"unknown_native_calls":0,"poisoned":True,
                "public_validation_passed":False},"fault receipt misleading")
    require(r.get("actual_fused_calls",0)==sum(dispatch_plan(c)["deferred"] for c in CASES)
            and r["actual_fused_calls"]>0,"actual fused execution not demonstrated")
    return True
