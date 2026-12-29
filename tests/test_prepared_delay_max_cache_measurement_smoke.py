"""Mandatory actual small CPU smoke of both continuation scan paths.

One bounded child, no speed claim, no GPU or separate screen.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.prepared_delay_max_cache_measurement_plan import (
    BASELINE,CANDIDATE,MAX_RAW_BYTES,expected_budget_nS,expected_diagnostic,
    expected_storage,measurement_hashes,plan,
)
from evaluation.prepared_delay_max_cache_measurement_receipt import validate_receipt

ROOT=Path(__file__).resolve().parents[1]
CHILD_TIMEOUT_SECONDS=110


class DelayCacheMeasurementActualSmoke(unittest.TestCase):
    def test_actual_both_config_scan_paths_and_full_learning(self):
        p=plan("smoke")
        self.assertLess(p.internal_seconds,CHILD_TIMEOUT_SECONDS)
        self.assertLess(CHILD_TIMEOUT_SECONDS,120)
        hashes=measurement_hashes(ROOT)
        with tempfile.TemporaryDirectory(prefix="delay-cache-measurement-smoke-") as directory:
            out=Path(directory)/"smoke.json"
            self.assertFalse(out.exists())
            try:
                result=subprocess.run(
                    [sys.executable,"-m","evaluation.prepared_delay_max_cache_measurement",
                     "--profile","smoke","--output",str(out)],
                    cwd=ROOT,capture_output=True,timeout=CHILD_TIMEOUT_SECONDS,check=False,
                )
            except subprocess.TimeoutExpired:
                self.fail("mandatory delay cache measurement smoke exceeded 110s child timeout")
            self.assertEqual(result.returncode,0,
                             "smoke child exited nonzero: "+
                             result.stderr.decode("utf-8",errors="replace")[-2000:])
            self.assertEqual(result.stdout.splitlines(),[b"completed smoke 1 delay-cache matched rows"])
            self.assertTrue(out.is_file())
            with out.open("rb") as report:
                raw=report.read(MAX_RAW_BYTES+1)
            self.assertGreater(len(raw),0)
            self.assertLessEqual(len(raw),MAX_RAW_BYTES)
            receipt=validate_receipt(raw,"smoke",hashes)

        self.assertIs(receipt["timing_measurement_claim_allowed"],False)
        self.assertEqual(receipt["configuration"]["all_simulated_outer_steps"],248)
        self.assertEqual(receipt["configuration"]["outer_deadline_seconds"],CHILD_TIMEOUT_SECONDS)
        row,=receipt["rows"]
        self.assertEqual((row["neurons"],row["edges"]),(32,512))
        self.assertIs(row["exact_original_engine_and_binding_checks"],True)
        self.assertEqual(row["storage"],expected_storage(32))
        self.assertEqual(row["storage"][BASELINE]["four_category_subtotal"],26244)
        self.assertEqual(row["storage"][BASELINE],row["storage"][CANDIDATE])
        pins={"start_checkpoint_sha256":row["input_and_start_pins"]["start_checkpoint_sha256"],
              "middle_checkpoint_sha256":row["parity"]["middle_checkpoint_sha256"],
              "final_checkpoint_sha256":row["parity"]["final_checkpoint_sha256"],
              "graph_guard_digest_sha256":row["graph_guard_digest_sha256"]}
        self.assertEqual(row["delay_diagnostic"],
                         {arm:expected_diagnostic(32,arm,pins) for arm in (BASELINE,CANDIDATE)})
        # Mandatory actual observations; fail on silent fallback or omitted
        # second continuation, not just a fabricated modeled count.
        old=row["delay_diagnostic"][BASELINE]
        new=row["delay_diagnostic"][CANDIDATE]
        self.assertEqual(old["observed_configuration_tuple_scans_per_chunk"],[6,6])
        self.assertEqual(old["observed_candidate_cache_hits_per_chunk"],[0,0])
        self.assertEqual(new["observed_configuration_tuple_scans_per_chunk"],[0,0])
        self.assertEqual(new["observed_candidate_cache_hits_per_chunk"],[6,6])
        self.assertEqual(new["chunk_start_logical_steps"],[8,16])
        self.assertEqual(new["chunk_end_logical_steps"],[16,24])
        self.assertEqual(old["source_level_logical_tuple_entries_visited"],6144)
        self.assertEqual(new["source_level_logical_tuple_entries_visited"],0)
        self.assertIs(new["patches_removed_after_each_chunk"],True)
        self.assertIs(new["separate_disposable_preparation"],True)
        self.assertIs(row["every_stream_full_final_and_start_checkpoint_exact"],True)
        activity=row["parity"]["measured_activity"]
        self.assertIs(type(activity["configured_budget_nS"]),float)
        self.assertEqual(activity["configured_budget_nS"],expected_budget_nS(32))
        self.assertTrue(all(activity[k]>0 for k in ("emitted_spikes","changed_batch_edges_from_start",
                         "nonzero_arrival_trace_final","nonzero_post_trace_final",
                         "nonzero_eligibility_final")))
        self.assertEqual(row["parity"]["spike_comparisons_same_mode"],512)
        self.assertEqual(row["parity"]["analog_comparisons_same_mode"],2048)
        # No assertion about a speed ranking, win count or threshold.


if __name__=="__main__":
    unittest.main()
