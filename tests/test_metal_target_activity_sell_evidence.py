"""Exact raw actual MPS target activity flag evidence from PR #496."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_target_activity_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"d31d5a677ed5aeaaf46751e8f963c3a340ca38f5610f887916106c9fa64a9625",
    65536:"c2eaa14d92f8a814430dbb290b8b4eccc50c03d335416c43a8afea180e828e06",
}
VISITS={
    (4096,"sparse"):(11075584,399769,109684,108217),
    (4096,"stress"):(11075584,7907369,3691852,2468013),
    (65536,"sparse"):(186646528,6415434,1754865,1731321),
    (65536,"stress"):(228589568,126620865,59072677,39408811),
}


def test_actual_target_activity_evidence():
    for n,digest in HASHES.items():
        raw=(ROOT/f"metal_target_activity_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="2bb3caf2796370c396c21eb8c7fc1629c7266c4a"
        assert d["environment"]["github_run_id"]=="51945114729"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            v=r["native_exact_boundaries"]["target_metrics"]
            assert v["words_checked"]==512*((n+3)//4)
            assert (r["logical_key_visits"]["logical_group_candidate_step_key_visits"],
                    v["examined_edges"],v["arriving_active_edges"],v["active_target_group_steps"])==VISITS[n,r["regime"]]
            assert r["native_exact"]["spike_mismatches"]==0
            qualified=n==65536 and r["regime"]=="sparse"
            assert r["selection"]["qualified"]==qualified
            if qualified:
                assert r["paired"]["target"]["faster_pairs"]==5
