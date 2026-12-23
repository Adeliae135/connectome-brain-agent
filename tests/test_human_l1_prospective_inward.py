import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import l1_prospective_inward as experiment


def source_result(asset, invalid=False):
    if invalid:
        return {**asset,"source_status":"invalid_source_inventory",
                "active_comparison":{"status":"not_eligible_source","parameters_optimized":False}}
    return {**asset,"source_status":"verified","source_inventory":{
        "clamp_pair_inventory":4,"current_clamp_pairs":2,"voltage_clamp_pairs":1,
        "paired_samples":300,"candidate_count":1,"rejected_pair_counts":{"bad":1}},
        "passive":{"status":"insufficient_distinct_negative_levels"},
        "active_preflight":{"positive_sweeps":[{"status":"suspected_zero_flatline_through_recovery"}]},
        "active_comparison":{"status":"not_eligible_passive_criteria","parameters_optimized":False}}


class ProspectiveL1InwardTest(unittest.TestCase):
    def setUp(self):
        self.pins=json.loads(experiment.COHORT.read_text())

    def test_exact_pins_and_no_overlap(self):
        p=self.pins
        self.assertEqual(len(p["assets"]),5)
        self.assertEqual(sum(a["bytes"] for a in p["assets"]),223787784)
        ids,hashes=experiment.discovery.previous_assets()
        self.assertTrue(all(a["asset_id"] not in ids and a["sha256"] not in hashes for a in p["assets"]))
        with patch.object(experiment.discovery,"discover",return_value=p):
            self.assertEqual(experiment.resolve_manifest(),p)

    def test_mismatch_before_any_acquisition(self):
        different={**self.pins,"planned_bytes":self.pins["planned_bytes"]+1}
        with TemporaryDirectory() as t,patch.object(experiment.discovery,"discover",return_value=different),\
                patch.object(experiment,"acquire_asset",side_effect=AssertionError("must not acquire")):
            with self.assertRaisesRegex(ValueError,"metadata and source selection differ"):
                experiment.run(Path(t))

    def test_shared_frozen_evaluator_and_invalid_source_accounting(self):
        assets=self.pins["assets"]
        outcomes=[source_result(a,invalid=(i==1)) for i,a in enumerate(assets)]
        with TemporaryDirectory() as t,patch.object(experiment,"resolve_manifest",return_value=self.pins),\
                patch.object(experiment,"acquire_asset",side_effect=lambda a,d:d/(a["asset_id"]+".nwb")) as acquire,\
                patch.object(experiment.frozen,"evaluate_file",side_effect=outcomes) as evaluate:
            r=experiment.run(Path(t))
        self.assertEqual(acquire.call_count,evaluate.call_count,5)
        self.assertEqual([c.args[1] for c in evaluate.call_args_list],assets)
        self.assertEqual(r["totals"]["verified_files"],4)
        self.assertEqual(r["totals"]["source_invalid_files"],1)
        self.assertEqual(r["totals"]["rejected_pairs"],4)
        self.assertEqual(r["totals"]["prospective_dropout_rejections"],4)
        self.assertEqual(r["totals"]["bytes"],223787784)
        self.assertFalse(r["policy"]["model_promotion"])
        self.assertEqual(r["cells"][1]["source_status"],"invalid_source_inventory")

    def test_reordered_or_missing_results_fail(self):
        cells=[source_result(a) for a in self.pins["assets"]]
        with self.assertRaisesRegex(ValueError,"source result pins differ"):
            experiment.summarize(self.pins,list(reversed(cells)))
        with self.assertRaisesRegex(ValueError,"source result pins differ"):
            experiment.summarize(self.pins,cells[:-1])


if __name__=="__main__":
    unittest.main()
