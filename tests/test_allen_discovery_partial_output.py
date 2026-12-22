"""CLI-level checks for cancellation without contacting the Allen service."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from data.empirical.allen_cell_types.discover import main, select_specimen_metadata


FACTORY = "data.empirical.allen_cell_types.acquire.create_allen_cache"


class DiscoveryProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "candidate.json"
        self.journal = Path(temp.name) / "candidate.partial.jsonl"
        self.argv = [
            "--output", str(self.output), "--progress-jsonl", str(self.journal),
            "--limit", "4", "--min-sweeps", "2", "--seed", "7",
        ]
        self.cells = [{"id": i, "species": "mouse"} for i in range(1, 6)]
        self.ids = [c["id"] for c in select_specimen_metadata(self.cells, limit=4, seed=7)]

    def records(self):
        return [json.loads(line) for line in self.journal.read_text().splitlines()]

    def test_preserves_evidence_when_sweep_query_is_interrupted(self):
        cache = Mock()
        rows = [{"sweep_number": 1}, {"sweep_number": 2}]
        cache.get_ephys_sweeps.side_effect = [rows, [], None, KeyboardInterrupt()]
        with patch(FACTORY, return_value=(cache, self.cells)), self.assertRaises(KeyboardInterrupt):
            main(self.argv)

        self.assertFalse(self.output.exists())
        start, selection, *finished = self.records()
        self.assertEqual(start["report_status"], "partial")
        self.assertEqual(selection["sampled_specimen_ids"], self.ids)
        self.assertEqual([r["specimen_id"] for r in finished], self.ids[:3])
        self.assertEqual([r["status"] for r in finished], ["candidate", "below_minimum", "failed"])
        self.assertEqual(finished[0]["summary"]["sweep_numbers"], [1, 2])
        self.assertEqual(finished[1]["sweep_count"], 0)
        self.assertEqual(finished[2]["error"]["error_type"], "MissingSweepMetadata")
        self.assertEqual([c.args[0] for c in cache.get_ephys_sweeps.call_args_list], self.ids)

    def test_list_interruption_does_not_invent_empty_sample(self):
        with patch(FACTORY, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            main(self.argv)
        self.assertFalse(self.output.exists())
        self.assertEqual([r["record"] for r in self.records()], ["start"])

    def test_interrupted_rerun_preserves_the_previous_final(self):
        with patch(FACTORY, return_value=(Mock(), [])):
            self.assertEqual(main(self.argv), 0)
        previous_final = self.output.read_bytes()

        with patch(FACTORY, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            main([*self.argv[:-1], "8"])

        self.assertEqual(self.output.read_bytes(), previous_final)
        self.assertEqual(json.loads(previous_final)["selection_seed"], 7)
        (current_start,) = self.records()
        self.assertEqual(current_start["selection_seed"], 8)
        self.assertEqual(current_start["report_status"], "partial")

    def test_complete_scan_publishes_final_instead_of_partial_report(self):
        cache = Mock()
        cache.get_ephys_sweeps.side_effect = [
            [{"sweep_number": 1}, {"sweep_number": 2}], [], None, [],
        ]
        with patch(FACTORY, return_value=(cache, self.cells)):
            self.assertEqual(main(self.argv), 0)
        self.assertFalse(self.journal.exists())
        report = json.loads(self.output.read_text())
        self.assertEqual(report["sampled_specimen_ids"], self.ids)
        self.assertEqual([r["specimen_id"] for r in report["candidates"]], self.ids[:1])
        self.assertEqual([r["specimen_id"] for r in report["failed_specimens"]], self.ids[2:3])

    def test_same_path_rejected_before_truncation_or_lookup(self):
        self.output.write_text("previous result")
        with patch(FACTORY) as lookup, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--output", str(self.output), "--progress-jsonl", str(self.output)])
        lookup.assert_not_called()
        self.assertEqual(self.output.read_text(), "previous result")


if __name__ == "__main__":
    unittest.main()
