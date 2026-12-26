"""Byte-pinned actual M4 and GitHub memory refusals for PR #481."""
import hashlib
import json
from pathlib import Path

from evaluation.native_metal_direct_bool_spikes import (
    condition_report, planning_bool_spikes, validate_report,
)

RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results"


def evidence(name, sha):
    raw=(RESULTS/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    return json.loads(raw)


def test_actual_m4_direct_bool_evidence():
    report=evidence("native_metal_direct_bool_spikes_m4pro_qc.json",
                    "8cba4f85f49e81f3f3a9a7895e78dccd519aa49dfdf922ab53257742f736129b")
    manifest=evidence("native_metal_direct_bool_spikes_m4pro_manifest.json",
                      "1adf73eaec896c1688cc17ba14bde7bfbd6a42809d9dd90311b589f6286db159")
    validate_report(report,65536)
    assert manifest=={
        "source_head":"3e004165800a2caa8f7a8ba7590fa866475220cc",
        "source_tree":"7611fdb59f8d232f2c245fcabfbdae96c4fb3757",
        "circle_workflow":"7cd43804-5d2a-4022-9602-cf35286a3b6a",
        "circle_build_num":"20",
        "circle_branch":"adelie/circleci-m4pro-direct-bool-spikes",
        "cpu":"Apple M4 Pro (Virtual)","memsize":30064771072,"logical_cpu_count":6,
    }
    assert report["selection"]=={"selected":"base","qualified":False,"min_gain":1.05,"min_wins":4}
    assert report["paired"]["direct"]["faster_pairs"]==4
    assert all(p["spike_mismatches"]==0 for p in report["independent_parity"].values())


def test_github_runner_memory_refusals_are_not_timings():
    for attempt,sha,host in (
        (1,"dc9508a5f0e13bb4c70d56122f58e49037c80b02cbbed037a04aa1e3fe60cee7",3341320192),
        (2,"86102e663562f2a6a6290344418dcce384d655247015030ebd907a30001f0da8",3316252672),
    ):
        d=evidence(f"native_metal_direct_bool_spikes_gha_attempt{attempt}_blocked.json",sha)
        assert d["benchmark_kind"]=="native_metal_direct_bool_spikes_v1"
        assert d["status"]=="blocked_memory" and d["exact_native"]=={} and "timing" not in d
        assert d["environment"]["github_sha"]=="01d30e648fa42bb5ca163675e27a2535ef0858be"
        assert d["environment"]["github_run_id"]=="51923846107"
        assert d["condition"]==condition_report(65536)
        p=d["preflight"]
        assert all(p[k]==v for k,v in planning_bool_spikes(65536).items())
        assert p["host_available_bytes"]==host and p["required_bytes"]==3355443200
        assert p["state_allowed"] and not p["allowed"]
        assert min(host,p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])<p["required_bytes"]
