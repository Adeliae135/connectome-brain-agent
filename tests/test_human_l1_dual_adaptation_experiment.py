import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from data.empirical.human_patchseq import l1_dual_adaptation_experiment as e


def observation(key,num):
    t=np.arange(1000)*.1
    return e.m.ActiveObservation(num,key,0.,-65.,t,np.full(len(t),-65.),np.array([]))


class DualExperimentTest(unittest.TestCase):
    def setUp(self):
        self.pins=json.loads(e.COHORT.read_text())

    def test_full_pins_before_trace_access(self):
        self.assertEqual(len(self.pins["assets"]),5)
        self.assertEqual(sum(x["bytes"] for x in self.pins["assets"]),232809924)
        ids,hashes=e.discovery.previous_assets()
        self.assertTrue(all(x["asset_id"] not in ids and x["sha256"] not in hashes for x in self.pins["assets"]))
        with patch.object(e.discovery,"discover",return_value=self.pins):
            self.assertEqual(e.resolve_manifest(),self.pins)
        with TemporaryDirectory() as t,patch.object(e.discovery,"discover",return_value={}),\
                patch.object(e,"acquire_asset",side_effect=AssertionError("must not acquire")):
            with self.assertRaisesRegex(ValueError,"metadata and source selection"):
                e.run(Path(t))

    def test_ineligible_and_missing_levels_do_not_fit(self):
        with patch.object(e.dual,"fit_train",side_effect=AssertionError("must not fit")):
            result=e.evaluate({"active_preflight":{"status":"not_eligible_passive_criteria"}},[])
            self.assertFalse(result["parameters_optimized"])
            with self.assertRaisesRegex(ValueError,"missing locked level"):
                e.evaluate(self.eligible(),[observation(10000,1)])

    @staticmethod
    def eligible():
        return {"active_preflight":{"status":"eligible_for_separate_active_fit_not_fitted",
                                   "split_levels_pA":{"train":[10.],"heldout":[20.]}},
                "passive":{"fit":dict(zip(e.prior.PASSIVE_KEYS,e.m.PASSIVE))}}

    def test_paired_fitting_uses_train_only_and_same_heldout(self):
        rows=[observation(10000,1),observation(20000,2)]
        def train(params):
            def fn(rr,*,train_levels,passive):
                self.assertEqual([x.sweep_number for x in rr],[1])
                self.assertEqual(train_levels,(10000,))
                return params,1.,2.
            return fn
        def compare(params,rr,*,passive,lif=False):
            self.assertEqual([x.sweep_number for x in rr],[2])
            return [{"step_pA":20.,"sweep_number":2,"actual_spike_count":0,"predicted_spike_count":0,
                     "count_absolute_error":0,"first_spike_abs_error_ms":None,"event_f1_5ms":1.,
                     "subthreshold_rmse_mV":0.,"subthreshold_coverage":1.}]
        with patch.object(e.m,"N_STEPS",1000),patch.object(e.voltage,"fit_voltage",side_effect=train(e.m.DEFAULT)),\
             patch.object(e.dual,"fit_train",side_effect=train(e.dual.DEFAULT)),\
             patch.object(e.m,"compare",side_effect=compare),patch.object(e.dual,"compare",side_effect=compare):
            result=e.evaluate(self.eligible(),rows)
        self.assertEqual(set(result["fits"]),{"voltage_adex","dual_adaptation_adex"})
        self.assertEqual(result["heldout_sweeps"],1)
        self.assertTrue(all(x["status"]=="exploratory_active_fail" for x in result["fits"].values()))

    def test_invalid_sources_never_become_fits_and_order_preserved(self):
        assets=self.pins["assets"]
        cells=[{**a,"source_status":"invalid_source_inventory",
                "active_comparison":{"status":"not_eligible_source","parameters_optimized":False}} for a in assets]
        r=e.summarize(self.pins,cells)
        self.assertEqual(r["totals"]["source_invalid_files"],5)
        self.assertEqual(r["totals"]["verified_files"],0)
        self.assertFalse(r["policy"]["model_promotion"])
        with self.assertRaisesRegex(ValueError,"source result pins differ"):
            e.summarize(self.pins,list(reversed(cells)))


if __name__=="__main__":
    unittest.main()
