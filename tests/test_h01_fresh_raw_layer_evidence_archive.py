"""Archive-only guards for a nonidentifying fresh H01 label attachment."""
import hashlib
import json
from pathlib import Path
import re
import unittest


RECEIPT = Path(__file__).resolve().parents[1] / "data/empirical/h01/h01_fresh_raw_source_layer_attachment_summary.json"
RECEIPT_SHA = "c3e7e4528cc5316ac580f4b1cecaa80c343dd547859d6ca8927a088caa642477"
SOMA_SHA = "cc38c8670bbeb3d61f58af44a529392111a59196ca0b9e0f74849b0afe1ffaff"


class H01FreshLayerEvidenceArchiveTests(unittest.TestCase):
    def receipt(self):
        data = RECEIPT.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), RECEIPT_SHA)
        return json.loads(data)

    def test_public_source_provenance_and_private_commitment_exclusion(self):
        r = self.receipt()
        self.assertEqual(r["kind"], "h01_fresh_raw_source_layer_attachment_public_aggregate_v1")
        self.assertEqual(r["source_soma_generation"], "1634603773378964")
        self.assertEqual(r["source_soma_release"], "20210601/c3")
        self.assertEqual(r["source_soma_bytes"], 6258384)
        self.assertEqual(r["source_soma_sha256"], SOMA_SHA)
        self.assertEqual(r["source_soma_url"],
                         "https://storage.googleapis.com/h01-release/data/20210601/c3/tables/somas.csv?generation=1634603773378964")
        self.assertEqual(r["source_attribution"]["license"], "CC BY 4.0")
        # The sole long hexadecimal source commitment is the official file
        # SHA. Do not disclose private candidate/slot/edge/label commitments.
        self.assertEqual(re.findall(r"\b[0-9a-f]{40,64}\b", RECEIPT.read_text(encoding="utf8")), [SOMA_SHA])
        for key in ("vertices", "prior_edges", "labels_by_frozen_candidate_slot",
                    "private_label_receipt", "private_label_receipt_sha256",
                    "private_label_receipt_bytes", "candidate_sha256", "frozen_pair_digest_before",
                    "frozen_pair_digest_after", "raw_selection_aggregate_sha256",
                    "approved_layer_only_plan_sha256", "executed_script_sha256",
                    "layer_matrix", "source_soma_layer_matrix"):
            self.assertNotIn(key,r)
        self.assertIs(r["individual_segment_or_slot_attributes_exported"], False)

    def test_two_identity_checks_and_selected_source_label_distribution(self):
        r=self.receipt()
        self.assertEqual((r["identity_passes"],r["soma_rows"],r["equal_unique_representatives"]),
                         (2,49379,45079))
        self.assertEqual(r["selected_segments"],15)
        self.assertEqual(r["identity_status_counts"], {
            "verified_same_row":15,"missing_both":0,"missing_strict":0,"missing_manual":0,
            "ambiguous_both":0,"ambiguous_strict":0,"ambiguous_manual":0,
            "discordant_unique_rows":0,"morphology_not_named":0})
        self.assertTrue(all(n==0 for n in r["identity_diagnostics"].values()))
        self.assertIs(r["two_independent_passes_agree"],True)
        self.assertIs(r["all_selected_unique_same_row_named"],True)
        self.assertEqual(r["source_layer_fields_decoded"],15)
        self.assertEqual(r["source_soma_layer_counts"],
                         {"L1":0,"L2":12,"L3":3,"L4":0,"L5":0,"L6":0,"unknown":0})
        self.assertEqual(sum(r["source_soma_layer_counts"].values()),15)
        self.assertEqual(r["unknown_layer_reason_counts"],{"missing_or_empty":0,"unsupported_source_label":0})

    def test_unaltered_raw_directions_and_structural_scope(self):
        r=self.receipt()
        self.assertEqual(r["status"], "fresh_raw_only_source_layer_attachment_complete")
        self.assertEqual((r["frozen_directed_segment_pairs"],r["frozen_site_pair_records"]),(14,14))
        coverage=r["endpoint_layer_coverage"]
        self.assertEqual(set(coverage),{"both_known","pre_only_known","post_only_known","neither_known"})
        for key,counts in coverage.items():
            expected=14 if key=="both_known" else 0
            self.assertEqual(counts,{"directed_segment_pairs":expected,"site_pair_records":expected})
        self.assertEqual(sum(c["directed_segment_pairs"] for c in coverage.values()),14)
        self.assertEqual(sum(c["site_pair_records"] for c in coverage.values()),14)
        self.assertEqual(r["fold_assignment"],"not_applicable")
        for key in ("historical_identity_reconciled","relationship_cache_replayed",
                    "reused_disjoint_layer_aggregate","prior_fold_membership_established",
                    "unselected_layer_values_read","source_coordinates_interpreted",
                    "raw_avro_scan_performed","area_or_atlas_registration_assigned",
                    "polarity_assigned","weight_delay_or_probability_assigned",
                    "synapse_class_assigned","physiological_validation","runtime_activated",
                    "model_promoted"):
            self.assertIs(r[key],False,key)
        for key in ("frozen_candidate_bytes_unchanged","frozen_pair_multiplicity_unchanged",
                    "actual_layer_diagnostic_only"):
            self.assertIs(r[key],True,key)
        self.assertEqual(r["synthetic_gate_tests"],{"discovered":6,"passed":6})
        self.assertEqual(r["affinity_CPU_count"],1)
        self.assertLessEqual(r["wall_seconds"],60.0)
        self.assertLessEqual(r["peak_RSS_bytes"],512*1024*1024)


if __name__=="__main__":
    unittest.main()
