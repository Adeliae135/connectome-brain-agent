"""Mandatory tiny actual CPU smoke: fallback and multi-tile scratch, no speed claim."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.compact_graph_guard_scratch_measurement_plan import (
    BASELINE, CANDIDATE, MAX_RAW_BYTES, expected_budget_nS, expected_guard_diagnostic,
    expected_public_parity_counts, measurement_hashes, plan,
)
from evaluation.compact_graph_guard_scratch_measurement_receipt import validate_receipt

ROOT=Path(__file__).resolve().parents[1]
CHILD_TIMEOUT_SECONDS=110


class CompactScratchMeasurementActualSmoke(unittest.TestCase):
    def test_actual_tiny_fallback_and_multitile_scratch(self):
        # One direct bounded child, no retries or benchmark screen. The
        # test parent has no direct circuit call; actual repo package
        # initialization can itself load Torch. No skips.
        p=plan("smoke")
        self.assertLess(p.internal_seconds,CHILD_TIMEOUT_SECONDS)
        self.assertLess(CHILD_TIMEOUT_SECONDS,120)
        expected_hashes=measurement_hashes(ROOT)
        with tempfile.TemporaryDirectory(prefix="compact-guard-scratch-smoke-") as directory:
            out=Path(directory)/"smoke.json"
            self.assertFalse(out.exists())
            try:
                result=subprocess.run(
                    [sys.executable,"-m","evaluation.compact_graph_guard_scratch_measurement",
                     "--profile","smoke","--output",str(out)],
                    cwd=ROOT,capture_output=True,timeout=CHILD_TIMEOUT_SECONDS,check=False,
                )
            except subprocess.TimeoutExpired:
                self.fail("mandatory scratch measurement smoke exceeded 110s child timeout")
            self.assertEqual(result.returncode,0,
                             "smoke child exited nonzero: "+
                             result.stderr.decode("utf-8",errors="replace")[-2000:])
            self.assertEqual(result.stdout.splitlines(),[b"completed smoke 2 scratch matched rows"])
            self.assertTrue(out.is_file())
            with out.open("rb") as report:
                raw=report.read(MAX_RAW_BYTES+1)
            self.assertGreater(len(raw),0)
            self.assertLessEqual(len(raw),MAX_RAW_BYTES)
            receipt=validate_receipt(raw,"smoke",expected_hashes)

        self.assertIs(receipt["timing_measurement_claim_allowed"],False)
        self.assertEqual(receipt["configuration"]["all_simulated_outer_steps"],432)
        fallback,large=receipt["rows"]
        self.assertEqual((fallback["neurons"],fallback["edges"]),(32,512))
        self.assertEqual((large["neurons"],large["edges"]),(257,4112))
        for row in (fallback,large):
            n=row["neurons"]
            with self.subTest(neurons=n):
                self.assertEqual(row["guard_diagnostic"],{
                    arm:expected_guard_diagnostic(n,arm) for arm in (BASELINE,CANDIDATE)})
                self.assertEqual(row["public_parity_endpoint_call_counts"],expected_public_parity_counts(n))
                self.assertEqual(row["storage"][BASELINE],row["storage"][CANDIDATE])
                self.assertIs(row["every_stream_full_final_and_start_checkpoint_exact"],True)
                budget=row["parity"]["measured_activity"]["configured_budget_nS"]
                self.assertIs(type(budget),float)
                self.assertEqual(budget,expected_budget_nS(n))
                self.assertTrue(all(row["parity"]["measured_activity"][key]>0
                                    for key in ("emitted_spikes","changed_batch_edges_from_start",
                                                "nonzero_arrival_trace_final","nonzero_post_trace_final",
                                                "nonzero_eligibility_final")))
        # Explicitly fail a vacuous actual smoke with no scratch path
        # reached above threshold or scratch erroneously used below it.
        self.assertEqual(fallback["public_parity_endpoint_call_counts"]["candidate_scratch"],0)
        self.assertEqual(fallback["public_parity_endpoint_call_counts"]["candidate_original_fallback"],12)
        self.assertEqual(large["public_parity_endpoint_call_counts"]["candidate_scratch"],12)
        self.assertEqual(large["public_parity_endpoint_call_counts"]["candidate_original_fallback"],0)
        self.assertEqual(large["guard_diagnostic"][CANDIDATE]["observed_int64_equal_widths_per_endpoint"],
                         [[4096,16],[4096,16]])
        self.assertEqual(large["guard_diagnostic"][CANDIDATE]["observed_explicit_scratch_empty_requests"],2)
        self.assertEqual(large["guard_diagnostic"][CANDIDATE]["observed_scratch_reuse_per_endpoint"],[True,True])
        self.assertEqual(large["guard_diagnostic"][CANDIDATE]["scratch_tensor_objects_released"],2)
        # No assertion about a speed ranking, win count or threshold.


if __name__=="__main__":
    unittest.main()
