"""Archive-only checks for the negative TRAIN sag/rebound abstention."""
import hashlib
import json
import unittest
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parents[1] / "data/empirical/human_patchseq"
RECEIPT = "l4_negative_train_sag_rebound_qc.json"
SHA256 = "214c80d0353efbc1c48c7c9d58e7a4827d5e143df628878e9e8a1b8cf50bc302"
GIT_BLOB = "d9e59fc8e7c38df48e1fd7e636a1dc044a7a2e9b"


class HumanL4SagArchiveTests(unittest.TestCase):
    def receipt(self):
        data = (ARCHIVE / RECEIPT).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), SHA256)
        wire = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
        self.assertEqual(hashlib.sha1(wire).hexdigest(), GIT_BLOB)
        return json.loads(data)

    def test_historical_negative_scope_and_provenance(self):
        r = self.receipt()
        self.assertEqual(r["schema"], "human-L4-negative-TRAIN-sag-rebound-diagnostic-v1")
        self.assertEqual(r["previous_evidence"], {
            "persistent_negative_result_blob": "baee11dcb27ae26da9e27efa7b9d413dc993a00a",
            "allen_repeat_negative_result_blob": "8d5241e0c593ced4ebb958e2866fd54447401231",
            "dandi_repeat_negative_result_blob": "5a1608c3cd0ae380f9f239648d3e7789fa3122dd",
        })
        a = r["actual"]
        self.assertEqual(a["scope"], "actual_L4_negative_TRAIN4_sag_rebound_mechanistic_diagnostic_only")
        for key in ("source_verified_before", "source_verified_after", "role_lock_verified",
                    "no_ion_channel_causality_claim"):
            self.assertIs(a[key], True, key)
        for key in ("positive_waveform_read", "high_holdout_read", "old_holdout_read",
                    "active_optimizer_run", "active_parameter_changed", "biological_validation",
                    "model_promoted", "provider_manual_QC_confirmed"):
            self.assertIs(a[key], False, key)
        self.assertIs(r["private_adapter"]["code_distributed"], False)
        self.assertIs(r["biological_validation"], False)
        self.assertIs(r["model_promoted"], False)
        # Cross-check historical passive recomputation without pinning or importing
        # any current live passive helper or reopening any source data.
        prior = json.loads((ARCHIVE / "l4_supra_joint_training_abstention_qc.json").read_bytes())
        passive = a["passive_recovery"]
        self.assertEqual(passive["train_rmse_mV"], prior["actual"]["passive_train"]["train_rmse_mV"])
        self.assertEqual(a["previous_negative_train_response_windows_read"], 4)
        self.assertIs(passive["prior_match"], True)
        self.assertIs(passive["optimizer_success"], True)
        self.assertIs(passive["bound_touched"], False)

    def test_frozen_protocol_and_all_qc_do_not_turn_into_mechanism_admission(self):
        r = self.receipt()
        p, a = r["protocol"], r["actual"]
        self.assertEqual((p["planned_negative_TRAIN_groups"], p["sample_rate_Hz"],
                          p["pre_ms"], p["main_ms"], p["recovery_ms"]), (4, 50000, 100, 1000, 100))
        self.assertEqual(p["early_bins_ms"], [[n, n + 20] for n in range(20, 200, 20)])
        self.assertEqual(p["late_bin_ms"], [800, 1000])
        self.assertEqual(p["release_bins_ms"], [[n, n + 20] for n in range(10, 90, 20)])
        for key in ("all_four_QC_required", "passive_prediction_same_bins", "rebound_corroboration_only"):
            self.assertIs(p[key], True, key)
        for key in ("original_gates_changed", "active_fit"):
            self.assertIs(p[key], False, key)
        self.assertEqual((p["depth_min_mV"], p["signal_min_mV"], p["noise_multiplier"],
                          p["sag_ratio_min"], p["required_sag_group_count"]), (2, 1, 5, 0.1, 3))
        self.assertEqual(a["original_negative_QC"], {"planned": 4, "accepted": 4, "rejected": {}})
        self.assertEqual((a["new_QC_eligible"], a["valid_depth_count"],
                          a["sag_criterion_count"], a["rebound_corroboration_count"]), (4, 3, 0, 0))
        self.assertIs(a["stable_same_cell_cross_level_motivation"], False)
        self.assertEqual(a["status"], "no_predeclared_cross_level_sag_motivation")
        self.assertEqual(r["status"], a["status"])
        self.assertLessEqual(a["elapsed_seconds"], p["elapsed_cap_s"])
        self.assertLessEqual(a["peak_RSS_bytes"], p["peak_RSS_cap_bytes"])

    def test_descriptive_weak_sag_and_rebound_preserve_reported_denominators(self):
        r = self.receipt()
        a, p = r["actual"], r["protocol"]
        agg = a["aggregate"]
        for key, summary in agg.items():
            self.assertEqual(summary["available"], 3 if key == "sag_ratio" else 4, key)
            self.assertLessEqual(summary["positive_count"], summary["available"], key)
        self.assertEqual(agg["sag_mV"]["positive_count"], 4)
        self.assertAlmostEqual(agg["sag_mV"]["median"], 0.31249597668647766)
        self.assertLess(agg["excess_sag_mV"]["median"], p["signal_min_mV"])
        self.assertLess(agg["sag_ratio"]["median"], p["sag_ratio_min"])
        self.assertLess(agg["raw_rebound_above_baseline_mV"]["median"], p["signal_min_mV"])
        self.assertLess(agg["excess_rebound_mV"]["median"], 0)
        # Medians need not subtract additively, and none of these aggregates
        # identifies a cellular conductance or proves its biological absence.
        self.assertEqual(agg["excess_rebound_mV"], agg["rebound_signed_residual_mV"])
        self.assertIs(a["no_ion_channel_causality_claim"], True)
        self.assertIs(a["biological_validation"], False)


if __name__ == "__main__":
    unittest.main()
