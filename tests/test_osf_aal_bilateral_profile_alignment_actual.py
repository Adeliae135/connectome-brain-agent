"""Pinned aggregate receipt regression; no empirical raw-data replay."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/empirical/osf_human_aal"
RECEIPT = DATA / "bilateral_profile_alignment_actual.json"
PROTOCOL = DATA / "bilateral_profile_alignment_protocol.json"
SCRIPT = ROOT / "scripts/osf_aal_bilateral_profile_alignment.py"
TEST = ROOT / "tests/test_osf_aal_bilateral_profile_alignment.py"
RECEIPT_SHA = "4cbce1f339b216e70bd95d359813737a19b897a346f765061791ebe7292eb63a"
PROTOCOL_SHA = "2ec4e340340fc8ec7081128d8c4a6184650467cc2d80462c5e4c0c2be43758bf"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_exact(path, size, sha256):
    raw = path.read_bytes()
    if len(raw) != size or digest(raw) != sha256:
        raise ValueError("AAL alignment aggregate/protocol pin mismatch")
    return json.loads(raw)


class TestAalBilateralProfileAlignmentActual(unittest.TestCase):
    def test_exact_receipt_and_original_refusal_sequence(self):
        r = read_exact(RECEIPT, 12725, RECEIPT_SHA)
        p = read_exact(PROTOCOL, 5379, PROTOCOL_SHA)
        seq = p["sequence_record"]
        self.assertEqual([event["step"] for event in seq], [1,2,3,4])
        self.assertEqual(seq[0]["synthetic_tests_passed"], 10)
        self.assertEqual(seq[1]["error"], "missing exact bilateral label suffix")
        self.assertEqual(seq[1]["source_label_count"], 90)
        self.assertEqual(seq[1]["observed_suffix_matches"], 0)
        self.assertEqual(seq[1]["normalized_matrix_files_opened"], 0)
        self.assertEqual(seq[1]["profile_comparisons_executed"], 0)
        self.assertEqual(seq[2]["synthetic_tests_passed"], 11)
        self.assertEqual(p["schema_revision"]["changed_source_lines"], 4)
        self.assertEqual(seq[2]["revised_prefix_implementation_sha256"], digest(SCRIPT.read_bytes()))
        self.assertEqual(seq[2]["revised_prefix_test_sha256"], digest(TEST.read_bytes()))
        self.assertEqual(p["base_commit"], r["base_commit"])
        self.assertEqual(p["source_pins"]["manifest_sha256"], r["source_provenance"]["manifest_sha256"])

    def test_all_groups_and_denominators(self):
        r = read_exact(RECEIPT, 12725, RECEIPT_SHA)
        self.assertEqual(r["atlas"]["source_labels"], 90)
        self.assertEqual(r["atlas"]["bilateral_named_pairs"], 45)
        self.assertTrue(r["atlas"]["mirror_involution"])
        self.assertTrue(r["atlas"]["decoy_is_fixed_point_free"])
        self.assertEqual(r["atlas"]["compared_columns_each_comparison"], 86)
        groups = r["source_pair_groups"]
        self.assertEqual(r["unordered_source_pair_group_count"], 10)
        self.assertEqual([g["source_pair_group_number"] for g in groups], list(range(1,11)))
        for g in groups:
            self.assertEqual(g["planned_comparisons"], 90)
            self.assertEqual(g["eligible_complete_comparisons"], 90)
            self.assertEqual(g["ineligible_zero_norm_comparisons"], 0)
            self.assertFalse(any(g["zero_norm_by_profile"].values()))
            self.assertFalse(g["zero_norm_reason_patterns"])
        total = r["all"]
        self.assertEqual(total["planned_comparisons"], 900)
        self.assertEqual(total["eligible_complete_comparisons"], 900)
        self.assertEqual(total["ineligible_zero_norm_comparisons"], 0)
        self.assertEqual(sum(g["eligible_complete_comparisons"] for g in groups), 900)

    def test_control_wins_and_group_conservation(self):
        r = read_exact(RECEIPT, 12725, RECEIPT_SHA)
        total = r["all"]
        for baseline, wins, losses in (("versus_wrong_mirrored",899,1),
                                       ("versus_correct_unmirrored",900,0)):
            s = total[baseline]
            self.assertEqual((s["wins"],s["ties"],s["losses"]),(wins,0,losses))
            self.assertTrue(s["strict_majority_win"])
            for key in ("wins","ties","losses"):
                self.assertEqual(sum(g[baseline][key] for g in r["source_pair_groups"]), s[key])
            self.assertTrue(all(g[baseline]["strict_majority_win"] for g in r["source_pair_groups"]))
        self.assertEqual(total["median_cosine_squared"]["correct_mirrored"], 0.7631971485952062)
        self.assertEqual(total["median_cosine_squared"]["wrong_mirrored"], 0.0027740462823747825)
        self.assertEqual(total["median_cosine_squared"]["correct_unmirrored"], 7.06312410163349e-05)

    def test_source_scope_no_raw_or_promotion(self):
        r = read_exact(RECEIPT, 12725, RECEIPT_SHA)
        self.assertEqual(r["source_matrix_count"], 5)
        self.assertEqual(r["source_provenance"]["verified_selected_data_files"], 6)
        self.assertEqual(r["source_provenance"]["verified_selected_data_bytes"], 378773)
        self.assertEqual(r["raw_count_files_opened"], 0)
        for key in ("raw_count_equivalence_established","biological_validation_established",
                    "functional_integration_ready","runtime_changed"):
            self.assertIs(r[key], False)
        self.assertIn("not anatomical homology, population or axonal direction", r["scope"])
        self.assertIn("not statistical nulls", r["control_limit"])
