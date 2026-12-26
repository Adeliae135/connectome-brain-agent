"""Keep the saturated result, not a claim of contextual superiority."""
import hashlib,json
from pathlib import Path
def test_pinned_saturated_spike_report():
    raw=(Path(__file__).resolve().parents[1]/"evaluation/results/contextual_spike_qc.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="cb2f5b41d6c9cc010b7e94d77251d26e1e770c3c0ab1f543f85f9ccaec536742"
    d=json.loads(raw)
    assert d["same_spike_trace"] and d["observed_patterns"]==[list(range(8))]*144
    assert all(v["accepted_correct"]==72 and v["observed_distinct_patterns"]==1 for v in d["rows"].values())
