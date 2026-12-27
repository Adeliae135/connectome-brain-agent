"""Mandatory actual CPU continuation gate after both proof dependencies merge."""
import json
import unittest
from scripts.adaptive_verified_binding_engine_probe import engine_probe


class TestVerifiedBindingLifecycleActualCPU(unittest.TestCase):
    def test_actual_pair_three_factor_restore_and_epoch_invalidation(self):
        # Requires normal CPU Torch and exact original source pins; no skip.
        reports=engine_probe()
        print(json.dumps(reports,sort_keys=True))
        self.assertEqual({r["mode"] for r in reports},{"pair","three_factor_budget"})
        self.assertEqual(len(reports),2)
        for report in reports:
            self.assertIs(report["actual_engine_executed"],True)
            self.assertIs(report["fp32_bitwise_continuation"],True)
            self.assertIs(report["owner_closed"],True)
            self.assertEqual(report["stale_epoch_refusals"],4)
            self.assertIs(report["additional_runtime_trace_codec"],False)
            labels={"learned","arrival","post","history","pending_exc","pending_inh"}
            if report["mode"]=="three_factor_budget":labels.add("eligibility")
            self.assertTrue(all(report["nonvacuous"][k] for k in labels))
            self.assertEqual(len(report["splits"]),5)
            for step,records in report["splits"].items():
                self.assertEqual({r["resident_mode"] for r in records},{"sparse","dense"})
                self.assertEqual(len(records),2)
                self.assertEqual(records[0]["v1_transport_mode"],records[1]["v1_transport_mode"])
                self.assertEqual(records[0]["changed_bit_count"],records[1]["changed_bit_count"])
                for rec in records:
                    self.assertEqual(rec["logical_step"],int(step))
                    self.assertEqual(rec["canonical_weight_bytes"],312)
                    self.assertEqual(rec["retained_owner_base_bytes"],312)
                    self.assertIs(rec["cap_refusal_verified"],True)
                    self.assertGreater(rec["canonical_serialized_payload_bytes"],0)
                    self.assertGreater(rec["v1_serialized_payload_bytes"],0)
                    self.assertLessEqual(rec["v1_payload_bytes"],312)
