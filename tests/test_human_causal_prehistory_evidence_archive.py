"""Verify immutable public aggregate history; no current-source hash freeze or raw replay."""
import hashlib
import json
import math
import unittest
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parents[1] / "data/empirical/human_patchseq"
FILES = {
    "v1res": ("causal_prehistory_synthetic_v1_qc.json",
        "b879eaf3285f20a35e85b3b9759b93b956752400bc0a75f7b4662eda611a28d5",
        "9c2a6243c1e49a6ba17c61426ff2f676b15a1355"),
    "v2res": ("causal_prehistory_synthetic_v2_qc.json",
        "2beb48d341bfdeded49f35aab73e0bbc85d4ec771370a6a7763b3beca77473ff",
        "7ef8f2c2ccd68bb4af39cc7f3f0432776e279737"),
    "preres": ("l4_causal_prehistory_eligibility_qc.json",
        "ed034463113bf294e72e2c08dc60f9e7f16d7b7f6f0041cdf52f392d51f7499d",
        "cdfd4cdb390fa838fc9fe390a253e62e5c79e014"),
    "resres": ("l4_prehistory_signed_residual_qc.json",
        "bd1c1c16827082616d3eaec861709aef8ff2af2693a5ef78b6e4845826416315",
        "b0ff7df4a30359e087e7bebe0bc66fa3d65228d9"),
    "v1code": ("archive/human_causal_prehistory_diagnostic_v1.py.txt",
        "aa2ce3a1c3968463093ae6c2d782bb100d7b1073b56955b85660baf85d9e25d2",
        "3bedf4f1428fc2df5dbfab773c7a9ef34de350a4"),
    "v1test": ("archive/test_human_causal_prehistory_diagnostic_v1.py.txt",
        "d3320b9e1286340b162369450a3159be4a1eff0049c14132fbcc419221da4d2b",
        "b5a946d4cdf5b6b1b33a8df1e265370875aef114"),
}
HARDENED_SHA256 = "6f7017e83742a5da1ba2738a9b2057701ef3ee7d08b07ec2d01d77017f4d8f54"
HARDENED_BLOB = "ee4baa729ad605634289698b4b0fb8914ca0432a"


class CausalPrehistoryArchiveTests(unittest.TestCase):
    def immutable_bytes(self, key):
        name, sha256, blob = FILES[key]
        data = (ARCHIVE / name).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), sha256, name)
        wire = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
        self.assertEqual(hashlib.sha1(wire).hexdigest(), blob, name)
        return data

    def receipt(self, key):
        return json.loads(self.immutable_bytes(key))

    def test_historical_v1_is_inert_and_v2_hardens_internal_residual(self):
        v1, v2 = self.receipt("v1res"), self.receipt("v2res")
        self.assertEqual(v1["schema"], "human-causal-prehistory-synthetic-v1")
        self.assertEqual(v2["schema"], "human-causal-prehistory-synthetic-hardening-v2")
        for key in ("v1code", "v1test"):
            self.assertTrue(FILES[key][0].endswith(".py.txt"))
            self.immutable_bytes(key)
        self.assertEqual(v2["prior_code_blob"], FILES["v1code"][2])
        self.assertEqual(v2["prior_test_blob"], FILES["v1test"][2])
        self.assertEqual(v2["prior_receipt_blob"], FILES["v1res"][2])
        self.assertIs(v2["prior_receipt_preserved"], True)
        self.assertEqual((v1["test"]["discovered"], v1["test"]["passed"]), (7, 7))
        self.assertIs(v1["test"]["synthetic_only"], True)
        for key in ("real_data_read", "actual_fit", "model_promotion"):
            self.assertIs(v1[key], False, key)
        test = v2["actual_synthetic_test"]
        self.assertEqual((test["discovered"], test["passed"]), (8, 8))
        example = test["adversarial_inconsistent_internal_windows"]
        self.assertIsNone(example["causal_w0_pA"])
        self.assertGreater(example["training_window_residual_rmse_pA"], 5)
        self.assertLessEqual(example["held_last_window_abs_residual_pA"], 5)
        self.assertLessEqual(example["leave_one_window_w0_spread_pA"], 5)
        self.assertEqual(example["status"], "abstain_prehistory_balance_or_identifiability")
        # Only historic receipts and inert source bytes are immutable; live v2 and
        # its imported legacy helpers remain free to evolve in later reviewed work.

    def test_l4_prehistory_abstains_full_cohort_before_positive_post_onset(self):
        r = self.receipt("preres")
        self.assertEqual(r["schema"], "human-L4-causal-prehistory-actual-eligibility-abstention-v1")
        self.assertEqual(r["source_pins"]["hardened_synthetic_estimator_sha256"], HARDENED_SHA256)
        self.assertIs(r["comparative_real_replay_performed"], False)
        self.assertIs(r["optimizer_performed"], False)
        self.assertIs(r["high_holdout_untouched"], True)
        self.assertIs(r["no_model_promotion"], True)
        self.assertIs(r["not_executed_on_actual"], True)
        p = r["predeclared"]
        self.assertIs(p["all_training_prehistories_required"], True)
        self.assertEqual(p["pre_samples_each"] * 23, p["total_positive_pre_sample_positions"])
        self.assertEqual(p["total_positive_pre_sample_positions"], 114908)
        self.assertEqual(tuple(p[key] for key in ("first_four_residual_rmse_tol_pA",
                         "last_abs_residual_tol_pA", "leave_one_spread_tol_pA")), (5, 5, 5))
        a = r["actual"]
        for key in ("original_gate_changed", "real_relabel_as_synthetic", "high_holdout_read",
                    "old_holdout_read", "L3_or_noise_read", "positive_post_onset_response_read",
                    "optimizer_run", "provider_manual_qc_confirmed", "model_promoted"):
            self.assertIs(a[key], False, key)
        self.assertEqual(a["source_hardened_synthetic_estimator_sha256"], HARDENED_SHA256)
        self.assertEqual(a["negative_passive_training"]["accepted"], 4)
        self.assertIs(a["negative_passive_training"]["prior_frozen_match"], True)
        self.assertEqual(a["prehistory_total"], {"planned": 23, "eligible": 20, "refused": 3})
        g = a["prehistory_eligibility"]
        for key, planned, eligible, refused in (("fixed_lower_train_anchor", 15, 15, 0),
                                               ("supra_train", 8, 5, 3)):
            group = g[key]
            self.assertEqual((group["planned"], group["eligible"], group["refused"]),
                             (planned, eligible, refused))
            for metric in ("training_window_residual_rmse_pA", "held_last_window_abs_residual_pA",
                           "leave_one_window_w0_spread_pA"):
                self.assertEqual(group[metric]["available"], planned)
                self.assertEqual(group[metric]["above_5pA"],
                                 refused if metric == "held_last_window_abs_residual_pA" else 0)
        self.assertEqual(a["status"], "abstained_incomplete_full_cohort_prehistory")
        self.assertEqual(a["plan"]["counts"]["supra_holdout"], 5)

    def test_real_aggregate_decomposition_preserves_lock_provenance_and_scope(self):
        v1, r, d = (self.receipt(k) for k in ("v1res", "preres", "resres"))
        self.assertEqual(d["schema"], "human-L4-prehistory-signed-residual-algebra-v1")
        for key, sha in v1["source_pins"].items():
            self.assertEqual(r["source_pins"][key], sha)
            self.assertEqual(d["method"][key], sha)
        self.assertEqual(d["method"]["prior_hardened_estimator_sha256"], HARDENED_SHA256)
        self.assertEqual(d["method"]["prior_hardened_estimator_blob"], HARDENED_BLOB)
        a = d["actual"]
        self.assertEqual(a["source_hardened_estimator_sha256"], HARDENED_SHA256)
        self.assertEqual(a["lock_sha256"], r["actual"]["plan"]["split_sha256"])
        self.assertIs(a["no_causal_inference"], True)
        self.assertIs(a["eligibility_reproduced"], True)
        for key in ("provider_manual_qc_confirmed", "threshold_changed", "optimizer_run",
                    "positive_post_onset_response_read", "high_holdout_read",
                    "old_holdout_read", "L3_or_noise_read", "model_promoted"):
            self.assertIs(a[key], False, key)
        self.assertIs(d["model_promotion"], False)
        self.assertIs(d["biological_validation"], False)
        self.assertEqual((a["total"], a["eligible"]), (23, 20))
        self.assertEqual(a["refused"], {"abstain_prehistory_balance_or_identifiability": 3})
        self.assertEqual(a["status"], "algebraic_decomposition_completed_training_only")

    def test_signed_means_close_but_do_not_imply_biological_causality(self):
        d = self.receipt("resres")
        a = d["actual"]
        tol = d["prospective"]["raw_signed_balance_identity_tol_pA"]
        self.assertEqual(tol, 1e-8)
        self.assertLessEqual(a["max_identity_error_pA"], tol)
        self.assertEqual(d["prospective"]["min_aggregate_n"], 3)
        groups = a["groups"]
        self.assertEqual({key: (g["n"], g["eligible"]) for key, g in groups.items()},
                         {"lower_train": (15, 15), "high_train": (8, 5),
                          "high_eligible": (5, 5), "high_refused": (3, 0)})
        for key, group in groups.items():
            first, last, diff = (group[k] for k in ("mean_signed_first4_components_pA",
                                 "mean_signed_last_components_pA",
                                 "additive_mean_last_minus_first4_components_pA"))
            self.assertEqual(set(first), set(last))
            self.assertEqual(set(last), set(diff))
            self.assertEqual(len(diff), 6)
            for name in diff:
                self.assertAlmostEqual(last[name] - first[name], diff[name], places=10,
                                       msg=f"{key}/{name}")
            for terms, recorded in ((first, "mean_signed_first4_residual_pA"),
                                    (last, "mean_signed_last_residual_pA"),
                                    (diff, "mean_signed_last_minus_first4_residual_pA")):
                self.assertAlmostEqual(math.fsum(terms.values()), group[recorded], places=10)
        refused = groups["high_refused"]["additive_mean_last_minus_first4_components_pA"]
        self.assertAlmostEqual(refused["negative_inferred_initial_state"], 5.996050752227806)
        self.assertEqual(refused["current_integral"], 0)
        assoc = a["high_train_descriptive_rank_associations"]
        for key in ("holding_max_abs_dev_pA", "holding_rms_dev_pA",
                    "last_minus_first4_current_mean_pA", "native_median_abs_delta_v_mV"):
            self.assertEqual(assoc[key], {"n": 8, "spearman_rho": None})
        self.assertIs(d["prospective"]["descriptive_rank_only"], True)
        self.assertIs(a["no_causal_inference"], True)


if __name__ == "__main__":
    unittest.main()
