"""Receipt regression, not a new run on empirical raw data."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/empirical/fish1_static"
RECEIPT = BASE / "ten_pair_crosscheck_actual.json"
PROTOCOL = BASE / "ten_pair_crosscheck_protocol.json"
SCRIPT = ROOT / "scripts/fish1_ten_pair_crosscheck.py"
TEST = ROOT / "tests/test_fish1_ten_pair_crosscheck.py"
RECEIPT_SHA = "166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_exact_receipt():
    raw = RECEIPT.read_bytes()
    if len(raw) != 5148 or digest(raw) != RECEIPT_SHA:
        raise ValueError("TEN aggregate receipt byte pin mismatch")
    return json.loads(raw)


class TestFish1TenPairCrosscheckActual(unittest.TestCase):
    def test_receipt_and_frozen_protocol_pins(self):
        report = load_exact_receipt()
        protocol = json.loads(PROTOCOL.read_bytes())
        self.assertEqual(protocol["source_archive"], report["archive"])
        self.assertEqual(protocol["base_commit"], report["base_commit"])
        self.assertEqual(protocol["evidence"]["qc_helper_sha256"], report["qc_source"]["sha256"])
        self.assertEqual(protocol["frozen_pre_outcome"]["script_sha256"], digest(SCRIPT.read_bytes()))
        self.assertEqual(protocol["frozen_pre_outcome"]["test_sha256"], digest(TEST.read_bytes()))

    def test_pair_and_row_conservation_nonvacuity(self):
        r = load_exact_receipt()
        o, s = r["outgoing"], r["sizes"]
        self.assertEqual((o["rows"], o["eligible_rows"], o["missing_rows"]), (809, 720, 89))
        self.assertEqual((s["rows"], s["valid_rows"], s["invalid_post_rows"]), (83426, 83323, 103))
        a = r["eligible_query_source_scope"]
        b = r["eligible_query_and_observed_target_scope"]
        self.assertEqual(s["valid_rows"], r["size_rows_excluded_source_not_eligible"] + a["size_total_rows"])
        self.assertEqual(a["size_total_rows"], r["eligible_source_size_rows_excluded_target_not_observed"] + b["size_total_rows"])
        for x, only in ((a, 52164), (b, 1404)):
            self.assertEqual(x["outgoing_positive_pairs"], 12169)
            self.assertEqual(x["both_positive_pairs"], 12169)
            self.assertEqual(x["size_only_positive_pairs"], only)
            self.assertEqual(x["size_positive_pairs"], x["both_positive_pairs"] + only)
            self.assertEqual(x["outgoing_entries_both_positive"], 17720)
            self.assertEqual(x["size_rows_both_positive"], 17904)
            self.assertEqual(x["both_positive_equal_multiplicity_pairs"], 12044)
            self.assertEqual(x["both_positive_larger_size_multiplicity_pairs"], 125)
            self.assertEqual(x["both_positive_larger_outgoing_multiplicity_pairs"], 0)
            self.assertTrue(x["outgoing_all_positive_pairs_size_supported"])
            self.assertFalse(x["outgoing_all_positive_pairs_equal_row_multiplicity"])

    def test_control_limit_and_no_promotion(self):
        r = load_exact_receipt()
        c = r["controls"]
        self.assertEqual(c["reversal"]["comparable_nonself_outgoing_pairs"], 1448)
        self.assertEqual(c["reversal"]["direct_size_supported_pairs"], 1448)
        self.assertEqual(c["reversal"]["both_directions_size_supported_pairs"], 69)
        self.assertEqual(c["cyclic_target_decoy"]["original_supported_pairs"], 12169)
        self.assertEqual(c["cyclic_target_decoy"]["decoy_supported_pairs"], 1067)
        self.assertEqual(c["cyclic_target_decoy"]["fixed_points"], 0)
        self.assertTrue(c["cyclic_target_decoy"]["same_pair_cardinality"])
        self.assertTrue(c["cyclic_target_decoy"]["same_row_multiplicity_total"])
        self.assertFalse(r["functional_integration_ready"])
        self.assertFalse(r["model_promotion"])
        self.assertEqual(r["biological_validation"], "not_established")
        self.assertIn("Not independent", r["scope"])
        self.assertIn("not anatomical negatives", r["observability_limit"])
