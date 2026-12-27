"""Protect the exact CPU/mock dispatch receipt; never interpret it as GPU evidence."""
import hashlib
import json
from pathlib import Path
import unittest

from evaluation import metal_deferred_dispatch_adapter as adapter

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "benchmarks/results/metal_deferred_dispatch_adapter_host.json"
SHA256 = "7b41167c09adb040153921a7b29b2add7515c514970a89dca63bae61d416df6d"


class DeferredDispatchEvidenceArchive(unittest.TestCase):
    def test_mock_only_scope_and_exact_markers(self):
        raw = RECEIPT.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SHA256)
        evidence = json.loads(raw)
        for k in ("actual_mps", "actual_torch", "actual_native_submissions", "timing_collected"):
            self.assertIs(evidence[k], False)
        for k in ("all_ambiguities_poison", "no_default", "public_validation_mock_only"):
            self.assertIs(evidence[k], True)
        self.assertEqual(evidence["tests_passed"], 8)
        self.assertEqual(evidence["source_pins"], adapter.SOURCE_BLOBS)
        for path, digest in evidence["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
        lines = evidence["parsed_literal_host_marker_lines"]
        self.assertEqual(len(lines), 2)
        exhaustive = json.loads(lines[0].removeprefix("DEFERRED_ADAPTER_EXHAUSTIVE "))
        matched = json.loads(lines[1].removeprefix("DEFERRED_ADAPTER_MATCHED "))
        self.assertEqual(exhaustive["schedules"], sum(2 ** n for n in range(1, 9)))
        self.assertEqual(exhaustive["logical"] - exhaustive["removed"], exhaustive["submitted"])
        self.assertEqual(matched["logical"] - matched["removed"], matched["submitted"])
        self.assertEqual(matched["removed"], 446)
        self.assertIs(matched["restored_chunk_fresh"], True)
        for row in evidence["pure_pinned_admission_math_not_actual_resource_probe"].values():
            self.assertEqual(row["native_state_limit"], adapter.STATE_LIMIT)
            self.assertEqual(row["adapter_required_bytes"] - row["original_required_bytes"],
                             adapter.EXTRA_HOST_RESERVE)


if __name__ == "__main__":
    unittest.main()
