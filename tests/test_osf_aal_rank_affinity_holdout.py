"""Synthetic controls for the normalized-only frozen human AAL ranking diagnostic."""
from decimal import Decimal as D
from fractions import Fraction
import hashlib
import io
import json
import unittest
from unittest.mock import patch

from scripts import osf_aal_rank_affinity_holdout as a
from scripts import osf_aal_qc_actual as qc


def matrix_from_targets(targets):
    n = len(targets)
    result = [[D(0) for _ in range(n)] for _ in range(n)]
    for seed, choices in enumerate(targets):
        for rank, target in enumerate(choices):
            result[seed][target] = D(1) - D(rank+1)/D(10)
    return result


def asymmetric_fixture():
    return matrix_from_targets([(1,2), (0,2), (0,1), (0,1), (0,3), (0,1)])


def bytes_path(data):
    class File:
        def open(self, mode):
            assert mode == "rb"
            return io.BytesIO(data)
    return File()


class AALRankAffinityTest(unittest.TestCase):
    def test_exact_boundary_tie_and_ineligible_rows(self):
        # Tie inside top-k is allowed, tie across the boundary is not.
        self.assertEqual(a.top_positive([D(0),D(".9"),D(".9"),D(".8")],0,2).targets,(1,2))
        self.assertEqual(a.top_positive([D(0),D(".9"),D(".8"),D(".8")],0,2).status,
                         "boundary_tie")
        self.assertEqual(a.top_positive([D(0),D(".9"),D(0),D(0)],0,2).status,
                         "insufficient_positive")
        self.assertEqual(a.top_positive([D(0)]*4,0,2).status, "insufficient_positive")
        # Decimal precision higher than context must remain exact at kth rank.
        hi = D("0.1234567890123456789012345678901")
        lo = D("0.1234567890123456789012345678900")
        self.assertEqual(a.top_positive([D(0), lo, hi, D(".9")],0,2).targets,(2,3))

    def test_matrix_contract_asymmetry_not_symmetrized(self):
        m = asymmetric_fixture()
        a.validate_matrix(m, 6)
        self.assertGreater(m[4][3], 0)
        self.assertEqual(m[3][4], 0)
        t = a.fit_template([m,m,m], k=2)
        self.assertEqual(t.consensus[4].targets, (0,3))
        self.assertNotIn(4, t.consensus[3].targets)
        for bad in (D("NaN"), D("1.1"), D("-0.1"), 1.0):
            x = [row[:] for row in m]; x[0][1] = bad
            with self.assertRaises(ValueError):
                a.validate_matrix(x,6)
        x = [row[:] for row in m]; x[1][1] = D(".1")
        with self.assertRaises(ValueError):
            a.validate_matrix(x,6)
        with self.assertRaises(ValueError):
            a.validate_matrix(m[:-1],6)

    def test_training_median_and_global_popularity_exact(self):
        m = asymmetric_fixture()
        outlier = [row[:] for row in m]
        outlier[4][3] = D(0)
        outlier[4][2] = D(".99")
        t = a.fit_template([m,m,outlier],k=2)
        self.assertEqual(t.consensus[4].targets,(0,3))
        self.assertEqual(t.popular[4].targets,(0,1))
        self.assertEqual(sum(t.popularity_counts), 3*6*2)
        self.assertEqual(t.individual_train_statuses, ((6,0,0),)*3)
        with self.assertRaises(ValueError):
            a.fit_template([m,m],k=2)
        with self.assertRaises(ValueError):
            a.fit_template([m,m,m,m],k=2)

    def test_common_row_metrics_and_uniform_control(self):
        m = asymmetric_fixture()
        t = a.fit_template([m,m,m], k=2)
        r = a.evaluate(t,m)
        self.assertEqual(r["common_three_way_eligible_rows"], 6)
        x = r["metrics"]
        self.assertEqual(x["consensus_shared_targets"],12)
        self.assertEqual(x["popularity_shared_targets"],11)
        self.assertEqual(x["consensus_hit_fraction"], a.ratio(Fraction(1)))
        self.assertEqual(x["popularity_hit_fraction"], a.ratio(Fraction(11,12)))
        self.assertEqual(x["consensus_mean_jaccard"], a.ratio(Fraction(1)))
        self.assertEqual(x["paired_row_comparison"],
                         {"consensus_more":1,"equal":5,"popularity_more":0})
        self.assertEqual(r["uniform_nonself_chance_shared_targets_per_row"],
                         a.ratio(Fraction(4,5)))
        self.assertTrue(r["directional_descriptive_advantage"]["consensus_more_overlap_than_popularity"])
        self.assertTrue(r["directional_descriptive_advantage"]["consensus_more_overlap_than_uniform_chance"])

    def test_global_popularity_ties_do_not_yield_fake_comparison(self):
        n = 7
        m = matrix_from_targets([((i+1)%n,(i+2)%n) for i in range(n)])
        t = a.fit_template([m,m,m],k=2)
        self.assertEqual(a.status_counts(t.consensus)["eligible"], n)
        self.assertEqual(a.status_counts(t.popular)["boundary_tie"], n)
        r = a.evaluate(t,m)
        self.assertEqual(r["consensus_and_heldout_eligible_rows"], n)
        self.assertEqual(r["common_three_way_eligible_rows"], 0)
        self.assertIsNone(r["metrics"])
        self.assertIsNone(r["directional_descriptive_advantage"])
        p = a.evaluate_pilot(lambda slot:m,k=2)
        self.assertIsNone(p["both_heldouts_directionally_better_than_both_controls"])
        self.assertFalse(p["both_heldouts_common_comparisons_available"])

    def test_heldout_ties_and_insufficient_are_excluded_same_rows(self):
        m = asymmetric_fixture()
        t = a.fit_template([m,m,m],k=2)
        h = [row[:] for row in m]
        h[4][2] = h[4][3]  # crossing top-2 boundary
        h[5] = [D(0)]*6
        r = a.evaluate(t,h)
        self.assertEqual(r["heldout_row_statuses"],
                         {"eligible":4,"insufficient_positive":1,"boundary_tie":1})
        self.assertEqual(r["common_three_way_eligible_rows"],4)
        self.assertEqual(r["excluded_from_common_comparison_rows"],2)
        self.assertEqual(sum(r["metrics"]["consensus_overlap_histogram"].values()),4)
        self.assertEqual(sum(r["metrics"]["popularity_overlap_histogram"].values()),4)
        self.assertEqual(sum(r["selection_status_patterns"].values()),6)

    def test_training_frozen_before_heldout_access_and_no_leakage(self):
        m = asymmetric_fixture()
        bad = [[D(0)]*6 for _ in range(6)]
        calls=[]; fitted=False; original=a.fit_template
        def fit(data,**kwargs):
            nonlocal fitted
            self.assertEqual(calls,[1,2,3])
            result=original(data,**kwargs);fitted=True;return result
        def loader(slot):
            calls.append(slot)
            if slot in a.HELDOUT:
                self.assertTrue(fitted)
                return bad if slot==5 else m
            return m
        with patch.object(a,"fit_template",side_effect=fit):
            r=a.evaluate_pilot(loader,k=2)
        self.assertEqual(calls,[1,2,3,4,5])
        self.assertTrue(r["template_frozen_before_heldout_access"])
        self.assertIsNone(r["heldout_results"][1]["metrics"])
        self.assertIsNone(r["both_heldouts_directionally_better_than_both_controls"])
        other=a.evaluate_pilot(lambda slot:m,k=2)
        self.assertEqual(r["private_template_membership_sha256"],other["private_template_membership_sha256"])
        self.assertTrue(other["both_heldouts_directionally_better_than_both_controls"])

    def test_reader_whitelist_before_path_and_no_counts_loader(self):
        fake={key:{"group":key[0]} for key in a.ALLOWED}
        fake[("counts","S001")]={"group":"counts"}
        with patch.object(a.qc,"checked_manifest",return_value=fake), \
             patch.object(a.qc,"read_verified",side_effect=AssertionError("all-file reader forbidden")):
            selected=a.normalized_pins({})
        self.assertEqual(tuple(selected),a.ALLOWED)
        self.assertNotIn(("counts","S001"),selected)
        with patch.object(a,"Path",side_effect=AssertionError("path accessed before guard")):
            for key in (("counts","S001"),("clinical","x"),("normalized","S006")):
                with self.assertRaises(ValueError):
                    a.read_one("synthetic",fake,key)

    def test_actual_run_only_six_reads_and_fixed_split(self):
        n=90
        m=matrix_from_targets([tuple((i+j+1)%n for j in range(5)) for i in range(n)])
        calls=[]
        def read_one(root,pins,key):
            self.assertIn(key,a.ALLOWED); calls.append(key); return b"synthetic"
        with patch.object(a,"validate_source"), patch.object(a,"read_metadata",return_value={}), \
             patch.object(a,"normalized_pins",return_value={}), \
             patch.object(a,"load_prior_report",return_value=[{}]*5), \
             patch.object(a,"read_one",side_effect=read_one), \
             patch.object(a.qc,"labels",return_value=list(range(n))), \
             patch.object(a.qc,"matrix",return_value=m), \
             patch.object(a,"verify_prior_descriptive"), \
             patch.object(a.qc,"read_verified",side_effect=AssertionError("forbidden all-file reader")):
            r=a.run("synthetic","manifest","report")
        self.assertEqual(tuple(calls),a.ALLOWED)
        self.assertEqual(r["raw_count_files_opened"],0)
        self.assertFalse(r["raw_count_semantic_qc_pass"])
        self.assertFalse(r["raw_count_equivalence_established"])
        self.assertFalse(r["model_promotion"])
        self.assertFalse(r["synaptic_weights_or_physiological_sign_inferred"])
        json.dumps(r,allow_nan=False)

    def test_exact_metadata_and_normalized_descriptive_gate(self):
        raw=b'{"synthetic": true}'
        self.assertEqual(a.read_metadata(bytes_path(raw),a.git_blob(raw),hashlib.sha256(raw).hexdigest()),
                         {"synthetic":True})
        with self.assertRaises(ValueError):
            a.read_metadata(bytes_path(raw+b"x"),a.git_blob(raw),hashlib.sha256(raw).hexdigest())
        m=asymmetric_fixture()
        expected=a.descriptive_stats(m)
        a.verify_prior_descriptive(m,expected)
        changed=dict(expected);changed["nonzero"]+=1
        with self.assertRaises(ValueError):
            a.verify_prior_descriptive(m,changed)


if __name__ == "__main__":
    unittest.main()
