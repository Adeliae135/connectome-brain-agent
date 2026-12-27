"""Prospective mandatory actual CPU Torch gate for independent source variant.

Not executed by the local NumPy-only synthetic benchmark. No missing-Torch
skip: this test runs the pinned original actual engine continuation twice
and compares both reports. The original and isolated generator-only
variant each enforce exact spikes, all state tensors and v1 restoration.
"""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

from scripts import procedural_checkpoint_bridge as bridge
from scripts.procedural_canonical_generation_probe import load_isolated_codec


class ActualCanonicalGenerationEngineTests(unittest.TestCase):
    def test_pair_and_three_factor_actual_continuation(self):
        candidate,_=load_isolated_codec()
        reports=[]
        for codec in (bridge,candidate):
            out=StringIO()
            with redirect_stdout(out):
                codec.engine_probe()
            data=[json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
            self.assertEqual({x["mode"] for x in data},{"pair","three_factor_budget"})
            self.assertEqual(len(data),2)
            for item in data:
                self.assertTrue(item["engine_executed"])
                self.assertTrue(item["fp32_bitwise_continuation"])
                self.assertEqual(len(item["splits"]),5)
                self.assertTrue(item["nonvacuous"]["learned"])
                self.assertTrue(item["nonvacuous"]["arrival"])
                self.assertTrue(item["nonvacuous"]["post"])
                self.assertTrue(item["nonvacuous"]["history"])
                self.assertTrue(item["nonvacuous"]["pending_exc"])
                self.assertTrue(item["nonvacuous"]["pending_inh"])
                if item["mode"]=="three_factor_budget":
                    self.assertTrue(item["nonvacuous"]["eligibility"])
            reports.append(data)
        self.assertEqual(reports[0],reports[1])
