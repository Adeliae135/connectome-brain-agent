"""Discovery for both boundary fixture proof and mandatory real CPU probe."""
import json
import unittest
from scripts.adaptive_checkpoint_boundary_probe import (
    AdaptiveBoundaryFixtures as TestAdaptiveBoundaryFixtures,
    engine_probe,
)


class TestAdaptiveCheckpointBoundaryActualCPU(unittest.TestCase):
    def test_pair_and_three_factor_with_both_resident_weight_modes(self):
        # Future integrated CI has CPU Torch. Missing Torch is a failure,
        # not a skip. The standalone fixture CLI is the local no-Torch path.
        reports=engine_probe()
        print(json.dumps(reports,sort_keys=True))
        self.assertEqual(len(reports),2)
        self.assertEqual({r["mode"] for r in reports},{"pair","three_factor_budget"})
        for report in reports:
            self.assertIs(report["actual_engine_executed"],True)
            self.assertIs(report["fp32_bitwise_continuation"],True)
            self.assertIs(report["both_resident_modes"],True)
            self.assertIs(report["additional_runtime_trace_codec"],False)
            labels={"learned","arrival","post","history","pending_exc","pending_inh"}
            if report["mode"]=="three_factor_budget":
                labels.add("eligibility")
                self.assertIs(report["budget_configured"],True)
            else:self.assertIs(report["budget_configured"],False)
            self.assertTrue(all(report["nonvacuous"][key] for key in labels))
            self.assertEqual(len(report["splits"]),5)
            resident_counts={"sparse":0,"dense":0}
            v1_modes=set()
            learned=[]
            for records in report["splits"].values():
                self.assertEqual(len(records),2)
                self.assertEqual({r["resident_mode"] for r in records},{"sparse","dense"})
                self.assertEqual(records[0]["v1_transport_mode"],records[1]["v1_transport_mode"])
                self.assertEqual(records[0]["changed_bit_count"],records[1]["changed_bit_count"])
                for r in records:
                    resident_counts[r["resident_mode"]]+=1
                    v1_modes.add(r["v1_transport_mode"])
                    learned.append(r["changed_bit_count"])
                    self.assertIs(r["cap_refusal_verified"],True)
                    self.assertEqual(r["canonical_weight_bytes"],4*2*13*3)
                    self.assertGreater(r["canonical_checkpoint_tensor_bytes"],r["canonical_weight_bytes"])
                    self.assertGreater(r["canonical_serialized_payload_bytes"],0)
                    self.assertGreater(r["v1_serialized_payload_bytes"],0)
                    self.assertLessEqual(r["v1_payload_bytes"],r["canonical_weight_bytes"])
                    self.assertEqual(r["expected_v1_checkpoint_tensor_bytes"],
                                     r["canonical_checkpoint_tensor_bytes"]-r["canonical_weight_bytes"]+r["v1_payload_bytes"])
                    self.assertEqual(r["required_packed_coexistence_lower_bound_bytes"],
                                     r["resident_payload_bytes"]+r["canonical_weight_bytes"])
            self.assertEqual(resident_counts,{"sparse":5,"dense":5})
            self.assertTrue(any(x>0 for x in learned))
            # V1 transport mode depends on actual occupancy; do not force
            # a noncanonical mode or claim both were naturally reached.
            self.assertTrue(v1_modes.issubset({"sparse_absolute_bits","dense_absolute_bits"}))
            self.assertTrue(v1_modes)
