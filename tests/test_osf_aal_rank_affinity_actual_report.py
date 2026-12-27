"""Exact actual normalized-only human AAL rank-affinity receipt guard."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import unittest

REPORT_PATH = (Path(__file__).resolve().parents[1] /
               "data/empirical/osf_human_aal/rank_affinity_holdout_actual.json")
SIZE = 8477
SHA256 = "67f2db9526855d4737de67f14c162482c591a59c6d3e0b599dc38b78b70dfbbe"
BLOB = "a890b405d55b438d78ac63a3496fc3f4877287b1"
N, K, COMMON = 90, 5, 6
ELIGIBLE_ALL = {"eligible": 90, "boundary_tie": 0, "insufficient_positive": 0}
POPULAR = {"eligible": 6, "boundary_tie": 84, "insufficient_positive": 0}


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def parse_receipt(raw):
    require(len(raw) == SIZE, "exact receipt size")
    require(hashlib.sha256(raw).hexdigest() == SHA256, "exact receipt SHA256")
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == BLOB,
            "exact receipt Git blob")
    return json.loads(raw)


def ratio(record, expected):
    expected = Fraction(expected)
    require(type(record["numerator"]) is int and type(record["denominator"]) is int
            and record["numerator"] == expected.numerator
            and record["denominator"] == expected.denominator
            and math.isclose(record["decimal_approximation"], float(expected),
                             rel_tol=1e-14, abs_tol=1e-15), "exact rational metric arithmetic")


def verify_result(d):
    require(d["kind"] == "osf_human_aal_normalized_rank_affinity_holdout_v1"
            and d["base_commit"] == "b20c9e3d1e28b6145e0bda395a5dcc54a616acf9",
            "source protocol")
    require(d["source_doi"] == "10.17605/OSF.IO/YW5VF"
            and d["paper_doi"] == "10.1038/s41597-022-01596-9"
            and d["license"] == "CC BY 4.0", "source metadata")
    require(d["manifest_blob"] == "5c29104e43b05d7566d4b17de5b1d28e1af66f47"
            and d["manifest_sha256"] == "eba194c35af0c72194357c670c8d4364e38caab9c5aa44a2d6b8fa720d83f43b"
            and d["source_parser_blob"] == "277266219ca1a34b5f84d1a76e8256336aed5f0b"
            and d["source_parser_sha256"] == "91524ecdae75df3fb988b442078f89c3efcffc2f92f97cd054b4fe58e0928dbe"
            and d["prior_qc_report_blob"] == "c642afa5b20cf2f4a1db92a1e5468a6def0a525f"
            and d["prior_qc_report_sha256"] == "e35ffee07a1bbc314040307a879260964a2d7960c3d1a940fe0bffe751080432",
            "exact prior pins")
    require(d["verified_normalized_matrices"] == 5 and d["verified_atlas_records_in_source_order"] == N
            and d["verified_normalized_descriptive_qc_unchanged"] is True,
            "normalized-only source QC")
    require(d["raw_count_files_opened"] == d["clinical_demographic_or_mri_files_opened"] == 0
            and d["raw_count_semantic_qc_pass"] is False
            and d["raw_count_equivalence_established"] is False
            and d["source_matrices_renormalized_or_symmetrized"] is False,
            "no raw count/clinical reads or semantic repair")
    require(d["synaptic_weights_or_physiological_sign_inferred"] is False
            and d["whole_human_brain_or_microconnectome_claim"] is False
            and d["biological_validation_established"] is False
            and d["model_promotion"] is False
            and d["no_population_or_biological_generalization_claim"] is True,
            "no physiology or model promotion")
    require(d["train_manifest_slots"] == [1,2,3] and d["heldout_manifest_slots"] == [4,5]
            and d["template_frozen_before_heldout_access"] is True
            and d["top_positive_nonself_targets"] == K, "frozen split and top-k")
    require(d["private_template_membership_sha256"] == "fb6ca9135d393b787e8ae4dcd88e84cf5d03e89f2723cc3d0b646d05898ccefb",
            "private frozen template identity")
    require(d["source_rows"] == N and d["individual_training_row_statuses"] == [ELIGIBLE_ALL]*3
            and d["consensus_training_row_statuses"] == ELIGIBLE_ALL
            and d["global_popularity_training_baseline_row_statuses"] == POPULAR,
            "all 84 baseline boundary-tied rows retained as excluded")
    require([x["heldout_manifest_slot"] for x in d["heldout_results"]] == [4,5],
            "two separate heldout results")
    for row, c_expected, p_expected in zip(d["heldout_results"], (24,23), (1,2), strict=True):
        require(row["source_rows"] == N and row["heldout_row_statuses"] == ELIGIBLE_ALL,
                "heldout availability")
        require(row["consensus_and_heldout_eligible_rows"] == N
                and row["popularity_and_heldout_eligible_rows"] == COMMON
                and row["common_three_way_eligible_rows"] == COMMON
                and row["excluded_from_common_comparison_rows"] == N-COMMON == 84,
                "only six common rows can support paired overlap")
        require(row["selection_status_patterns"] == {
            "consensus:eligible|popularity:boundary_tie|heldout:eligible":84,
            "consensus:eligible|popularity:eligible|heldout:eligible":6},
            "no hidden eligibility changes")
        ratio(row["uniform_nonself_chance_hit_fraction"],Fraction(K,N-1))
        ratio(row["uniform_nonself_chance_shared_targets_per_row"],Fraction(K*K,N-1))
        m = row["metrics"]
        for name, expected in (("consensus",c_expected),("popularity",p_expected)):
            hist=m[name+"_overlap_histogram"]
            require(set(hist) == {str(i) for i in range(K+1)}
                    and all(type(v) is int and v >= 0 for v in hist.values())
                    and sum(hist.values()) == COMMON, "overlap histogram has six rows")
            shared=sum(i*hist[str(i)] for i in range(K+1))
            require(shared == expected == m[name+"_shared_targets"], "shared-target conservation")
            ratio(m[name+"_mean_shared_targets"], Fraction(shared,COMMON))
            ratio(m[name+"_hit_fraction"], Fraction(shared,COMMON*K))
            jaccard=sum((Fraction(i,2*K-i)*hist[str(i)] for i in range(K+1)),Fraction(0))
            ratio(m[name+"_mean_jaccard"],jaccard/COMMON)
        ratio(m["uniform_chance_expected_shared_targets_total"],Fraction(COMMON*K*K,N-1))
        require(m["paired_row_comparison"] == {"consensus_more":6,"equal":0,"popularity_more":0},
                "only six paired rows; never extrapolate")
        advantage=row["directional_descriptive_advantage"]
        require(advantage["consensus_more_overlap_than_popularity"] is (c_expected>p_expected)
                and advantage["consensus_more_overlap_than_uniform_chance"] is
                (c_expected > Fraction(COMMON*K*K,N-1))
                and advantage["not_inferential_significance_or_model_promotion"] is True,
                "conditional descriptive direction only")
    require(d["both_heldouts_common_comparisons_available"] is True
            and d["both_heldouts_directionally_better_than_both_controls"] is True
            and d["empty_comparison_is_not_a_negative_result"] is True,
            "no promotion of excluded rows")


class AALRankAffinityActualReceiptTest(unittest.TestCase):
    def test_exact_receipt_and_arithmetic(self):
        verify_result(parse_receipt(REPORT_PATH.read_bytes()))

    def test_exact_bytes_tamper_refused(self):
        raw=REPORT_PATH.read_bytes()
        with self.assertRaises(AssertionError):
            parse_receipt(raw+b"x")
        with self.assertRaises(AssertionError):
            parse_receipt(raw[:-1]+b" ")

    def test_narrow_denominator_and_raw_count_failure_preserved(self):
        d=parse_receipt(REPORT_PATH.read_bytes())
        changed=deepcopy(d)
        changed["heldout_results"][0]["common_three_way_eligible_rows"]=90
        with self.assertRaises(AssertionError):
            verify_result(changed)
        changed=deepcopy(d)
        changed["global_popularity_training_baseline_row_statuses"]=ELIGIBLE_ALL
        with self.assertRaises(AssertionError):
            verify_result(changed)
        changed=deepcopy(d)
        changed["raw_count_semantic_qc_pass"]=True
        with self.assertRaises(AssertionError):
            verify_result(changed)

    def test_rational_metric_mutation_refused(self):
        d=parse_receipt(REPORT_PATH.read_bytes())
        changed=deepcopy(d)
        changed["heldout_results"][1]["metrics"]["consensus_hit_fraction"]["denominator"]=90
        with self.assertRaises(AssertionError):
            verify_result(changed)


if __name__ == "__main__":
    unittest.main()
