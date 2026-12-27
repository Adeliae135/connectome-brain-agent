"""CI discovery for synthetic codec fixtures and the mandatory CPU probe."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

from scripts.procedural_checkpoint_bridge import (
    BridgeFixtures as TestBridgeFixtures,
    engine_probe,
)


class TestProceduralCheckpointEngine(unittest.TestCase):
    def test_pair_and_three_factor_cpu(self):
        import torch

        previous_threads = torch.get_num_threads()
        output = StringIO()
        try:
            with redirect_stdout(output):
                engine_probe()
        finally:
            torch.set_num_threads(previous_threads)
            print(output.getvalue(), end="")
        reports = [json.loads(line) for line in output.getvalue().splitlines() if line]
        self.assertEqual(len(reports), 2)
        self.assertEqual({r["mode"] for r in reports}, {"pair", "three_factor_budget"})
        for report in reports:
            self.assertIs(report["engine_executed"], True)
            self.assertIs(report["fp32_bitwise_continuation"], True)
            required = {"learned", "arrival", "post", "history", "pending_exc", "pending_inh"}
            if report["mode"] == "three_factor_budget":
                required.add("eligibility")
            self.assertTrue(all(report["nonvacuous"][key] for key in required))
            self.assertEqual(len(report["splits"]), 5)
            self.assertTrue(any(value[1] > 0 for value in report["splits"].values()))
