"""Verify the immutable prospective input document; no actual timings."""
from hashlib import sha1,sha256
from pathlib import Path
import json
from scripts import mixed_active_projection_workloads as w

ROOT=Path(__file__).resolve().parents[1]
PATH="benchmarks/results/mixed_active_projection_preregistered.json"
SHA256="602a96388692a65838679615bd7112b6ac70d7193a07844db3fb4498bbbe2eea"


def load(root=ROOT,*,verify_runtime=True):
    b=(root/PATH).read_bytes()
    if sha256(b).hexdigest()!=SHA256:
        raise RuntimeError("mixed active prospective evidence changed")
    r=json.loads(b)
    if (r["schema"]!="mixed_active_selector_preregistration_v1" or not r["no_new_results"]
            or not r["no_default"] or r["threshold_denominator"]!=w.THRESHOLD_DENOMINATOR
            or r["paired_triplets"]!=w.PAIRS or r["soft_seconds"]!=w.SOFT_SECONDS
            or r["cases"]!=[list(x) for x in w.MODES] or r["orders"]!=[list(x) for x in w.ORDERS]
            or r["primary"]!={"mixed_ratio_each_baseline_min":1.05,"mixed_paired_each_baseline_min":1.05,
                              "mixed_wins_each_min":4,"specialist_control_ratio_min":.95,
                              "specialist_control_paired_min":.95,"invalid_or_incomplete_qualifies":False}):
        raise RuntimeError("mixed active plan inconsistent")
    for path,want in r["source_blobs"].items():
        if not verify_runtime and path!="scripts/mixed_active_projection_workloads.py":continue
        data=(root/path).read_bytes()
        if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=want:
            raise RuntimeError("mixed active pinned source drift: "+path)
    for want,case in zip(r["workloads"],w.PROFILES,strict=True):
        if w.frozen_workload_record(case)!=want:
            raise RuntimeError("mixed active held-out input drift: "+case)
    return r


def timing_gate(regime,samples):
    """Exact predeclared triplet gate; raw partial receipts never qualify."""
    import math
    import statistics
    if regime not in w.PROFILES:raise ValueError("unknown regime")
    if len(samples)!=w.PAIRS:return {"qualified":False,"comparisons":{},"status":"incomplete"}
    for sample in samples:
        if sample.get("actual_bitwise_parity") is not True or any(
            type(sample.get(k+"_ms")) not in (float,int) or not math.isfinite(sample[k+"_ms"])
            or sample[k+"_ms"]<=0 for k in ("csr","mask","mixed")):
            raise ValueError("invalid triplet evidence")
    med={k:statistics.median(x[k+"_ms"] for x in samples) for k in ("csr","mask","mixed")}
    cmp={}
    for a in ("csr","mask"):
        ratios=[x[a+"_ms"]/x["mixed_ms"] for x in samples]
        cmp[a]={"median_ratio":med[a]/med["mixed"],"paired_median_ratio":statistics.median(ratios),
                "faster_triplets":sum(v>1. for v in ratios)}
    if regime.startswith("mixed_"):
        qualified=all(x["median_ratio"]>=1.05 and x["paired_median_ratio"]>=1.05
                      and x["faster_triplets"]>=4 for x in cmp.values())
    else:
        x=cmp["csr" if regime=="sparse_control" else "mask"]
        qualified=x["median_ratio"]>=.95 and x["paired_median_ratio"]>=.95
    return {"qualified":qualified,"comparisons":cmp,"median_ms":med,"status":"complete"}
