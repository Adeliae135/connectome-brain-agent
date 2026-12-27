"""Synthetic tests for exact bilateral profile mapping and masks."""
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import osf_aal_bilateral_profile_alignment as t


def labels():
    return [(str(i+1), name) for i, name in enumerate(
        ("L A", "R A", "L B", "R B", "L C", "R C"))]


def matrix():
    return [[Decimal(0) for _ in range(6)] for _ in range(6)]


class TestAalBilateralProfileAlignment(unittest.TestCase):
    def test_exact_map_and_counterpart_wrong_base(self):
        m, d = t.bilateral_mapping(labels(), expected_pairs=3)
        self.assertEqual(m, (1,0,3,2,5,4))
        self.assertEqual(d, (3,2,5,4,1,0))
        self.assertEqual(sorted(d), list(range(6)))

    def test_mapping_uses_labels_not_index_adjacency(self):
        names = ("R C", "L A", "R B", "L C", "L B", "R A")
        shuffled = [(str(i+1), x) for i,x in enumerate(names)]
        m, d = t.bilateral_mapping(shuffled, expected_pairs=3)
        self.assertEqual(m, (3,5,4,0,2,1))
        self.assertEqual(d, (1,2,3,5,0,4))

    def test_prefixed_names_with_exact_publisher_punctuation(self):
        rows = [(str(i+1), x) for i,x in enumerate(
            ("L X (p. Y)", "R X (p. Y)", "L B", "R B", "L C", "R C"))]
        m, _ = t.bilateral_mapping(rows, expected_pairs=3)
        self.assertEqual(m, (1,0,3,2,5,4))
        rows[1] = ("2", "R X (P. Y)")
        with self.assertRaises(ValueError):
            t.bilateral_mapping(rows, expected_pairs=3)

    def test_invalid_atlas_refused(self):
        for row in (("2", "R A"), ("1", "l A"), ("1", "L A "), ("1", "R A"), ("1", "L  A"), ("1", "A_L"),
                    ("1", "L F"), ("1", "A")):
            bad = labels()
            bad[0] = row
            with self.subTest(row=row), self.assertRaises(ValueError):
                t.bilateral_mapping(bad, expected_pairs=3)

    def test_exact_cosine_and_axis_mask(self):
        a, b = matrix(), matrix()
        # A_L->C_L compared with counterpart A_R->C_R, wrong B_R->C_L.
        a[0][4] = Decimal("0.1")
        b[1][5] = Decimal("0.7")
        b[3][4] = Decimal("0.3")
        m, d = t.bilateral_mapping(labels(), expected_pairs=3)
        x, y = t.exact_matrix(a, 6), t.exact_matrix(b, 6)
        v, reasons = t.compare_one(x, y, 0, m, d)
        self.assertFalse(reasons)
        self.assertEqual(v, {"correct_mirrored": Fraction(1), "wrong_mirrored": Fraction(0),
                             "correct_unmirrored": Fraction(0)})
        # Changing excluded seed/decoy columns cannot affect the score.
        a[0][1] = Decimal("1")
        b[1][0] = Decimal("1")
        b[3][0] = Decimal("1")
        self.assertEqual((v, reasons), t.compare_one(t.exact_matrix(a, 6),
                                                    t.exact_matrix(b, 6), 0, m, d))

    def test_noninteger_exact_fraction_similarity(self):
        a = (Fraction(1, 3), Fraction(1, 3))
        b = (Fraction(1, 3), Fraction(0))
        self.assertEqual(t.cosine2(a,b,t.norm2(a),t.norm2(b)), Fraction(1,2))

    def test_zero_norm_no_vacuous_success(self):
        a, b = matrix(), matrix()
        a[0][4] = Decimal("1")
        b[1][5] = Decimal("1")
        m, d = t.bilateral_mapping(labels(), expected_pairs=3)
        v, reasons = t.compare_one(t.exact_matrix(a, 6), t.exact_matrix(b, 6), 0, m, d)
        self.assertIsNone(v)
        self.assertEqual(reasons, ("wrong_mirrored",))
        r = t.analyze(labels(), [matrix(), matrix()], expected_pairs=3)
        self.assertEqual(r["all"]["planned_comparisons"], 6)
        self.assertEqual(r["all"]["eligible_complete_comparisons"], 0)
        self.assertEqual(r["all"]["ineligible_zero_norm_comparisons"], 6)
        self.assertEqual(r["all"]["zero_norm_by_profile"]["source"], 6)
        self.assertIsNone(r["all"]["versus_wrong_mirrored"]["strict_majority_win"])

    def test_group_denominator_and_immutability(self):
        matrices = []
        for _ in range(5):
            x = matrix()
            for i in range(6):
                for j in range(6):
                    if i != j:
                        x[i][j] = Decimal("0.1")
            matrices.append(x)
        before = deepcopy(matrices)
        r = t.analyze(labels(), matrices, expected_pairs=3)
        self.assertEqual(matrices, before)
        self.assertEqual(r["unordered_source_pair_group_count"], 10)
        self.assertEqual(r["all"]["planned_comparisons"], 60)
        self.assertEqual(r["all"]["eligible_complete_comparisons"], 60)
        self.assertEqual(r["all"]["versus_wrong_mirrored"]["ties"], 60)
        self.assertFalse(r["all"]["versus_wrong_mirrored"]["strict_majority_win"])
        self.assertTrue(all(g["planned_comparisons"] == 6 for g in r["source_pair_groups"]))

    def test_bad_source_values_refused(self):
        for i,j,bad in ((0,0,Decimal("0.1")), (0,1,Decimal("NaN")),
                        (0,1,Decimal("-0.1")), (0,1,Decimal("1.1")), (0,1,0.2)):
            m=matrix()
            m[i][j]=bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                t.exact_matrix(m,6)

    def test_exact_ties_and_even_median(self):
        v = {"correct_mirrored": Fraction(1, 3), "wrong_mirrored": Fraction(1, 3),
             "correct_unmirrored": Fraction(1, 4)}
        w = {"correct_mirrored": Fraction(1, 2), "wrong_mirrored": Fraction(3, 4),
             "correct_unmirrored": Fraction(1, 2)}
        r = t.summarize([(v,()), (w,()), (None,("source",))], 3)
        self.assertEqual(r["eligible_complete_comparisons"], 2)
        self.assertEqual(r["versus_wrong_mirrored"]["ties"], 1)
        self.assertEqual(r["versus_wrong_mirrored"]["losses"], 1)
        self.assertEqual(r["versus_correct_unmirrored"]["wins"], 1)
        self.assertEqual(r["median_cosine_squared"]["correct_mirrored"], float(Fraction(5,12)))
        self.assertEqual(r["versus_wrong_mirrored"]["median_paired_cosine_squared_difference"],
                         float(Fraction(-1,8)))

    def test_run_uses_exact_six_input_keys_only(self):
        # Stub data load only. Actual allowlist/source pin behavior is tested
        # in the unchanged prior helper suite and actual run.
        keys = t.prior.ALLOWED
        pin = {key: {"size": 1} for key in keys}
        names = [(str(i+1), f"{'L' if i%2==0 else 'R'} R{i//2}") for i in range(90)]
        zeros = [[Decimal(0) for _ in range(90)] for _ in range(90)]
        with patch.object(t.prior, "verify_exact"), patch.object(t.prior, "validate_source"), \
             patch.object(t.prior, "read_metadata", return_value={}), \
             patch.object(t.prior, "normalized_pins", return_value=pin), \
             patch.object(t.prior, "load_prior_report", return_value=[{}]*5), \
             patch.object(t.prior, "read_one", return_value=b"stub") as read, \
             patch.object(t.prior.qc, "labels", return_value=names), \
             patch.object(t.prior.qc, "matrix", return_value=zeros), \
             patch.object(t.prior, "verify_prior_descriptive"):
            r = t.run(Path("private"), Path("manifest"), Path("report"))
        self.assertEqual([call.args[2] for call in read.call_args_list], list(keys))
        self.assertEqual(r["all"]["planned_comparisons"], 900)
        self.assertEqual(r["all"]["ineligible_zero_norm_comparisons"], 900)
        self.assertEqual(r["raw_count_files_opened"], 0)
        self.assertFalse(r["functional_integration_ready"])
