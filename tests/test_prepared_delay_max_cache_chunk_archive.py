"""Immutable actual CPU evidence: validates receipt only, never reruns."""
import hashlib
import json
from pathlib import Path
import unittest
from evaluation.prepared_delay_max_cache_chunk_plan import new_hashes
from evaluation.prepared_delay_max_cache_chunk_receipt import validate

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"evaluation"/"results"
STEM="prepared_delay_max_cache_chunk_2048_20261229"

class ArchiveTest(unittest.TestCase):
    def test_exact_machine_receipt(self):
        raw=(RESULTS/(STEM+".json")).read_bytes()
        self.assertEqual(len(raw),66288)
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"c4e8bd2373a3f4e2e7409d9b30ed446d71f0051dcf5df421e48ed2de1cce46c6")
        d=validate(raw,new_hashes(ROOT))
        self.assertEqual(sum(x["timing"]["warmed"]["distribution"]["candidate_wins"] for x in d["rows"]),24)
        self.assertEqual(sum(x["timing"]["fresh"]["distribution"]["candidate_wins"] for x in d["rows"]),2)
    def test_supervisor_and_lock(self):
        raw=(RESULTS/(STEM+"_supervisor.json")).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"d514305b437de435f95d7d44b87eba4803079eab5a6131b0860f3e8607d7662b")
        r=json.loads(raw)
        self.assertEqual(r["exit_code"],0);self.assertIsNone(r["stop_reason"])
        self.assertLess(r["elapsed_s"],240)
        self.assertLessEqual(r["sampled_peak_rss_bytes"],2*1024**3)
        self.assertEqual(r["receipt_sha256"],"c4e8bd2373a3f4e2e7409d9b30ed446d71f0051dcf5df421e48ed2de1cce46c6")
        b=(RESULTS/(STEM+"_requirements.lock")).read_bytes()
        self.assertEqual(hashlib.sha256(b).hexdigest(),"65bb776dd153179c784f7483867c246ef2cc1c7735ccd2a2bb2e2c158068a14f")
