import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from data.empirical.human_patchseq import l1_count_distribution_experiment as e


def observation(k,num,n):
    t=np.arange(1000)*.1
    return e.m.ActiveObservation(num,k,0.,-65.,t,np.full(len(t),-65.),np.arange(n,dtype=float)*10.+20.)


class CountExperimentTest(unittest.TestCase):
    def test_exact_pins_and_mismatch_before_download(self):
        pins=json.loads(e.COHORT.read_text())
        self.assertEqual(len(pins["assets"]),6)
        self.assertEqual(sum(x["bytes"] for x in pins["assets"]),235846113)
        ids,hashes=e.discovery.previous_assets()
        self.assertTrue(all(x["asset_id"] not in ids and x["sha256"] not in hashes for x in pins["assets"]))
        with patch.object(e.discovery,"discover",return_value=pins):
            self.assertEqual(e.resolve_manifest(),pins)
        with TemporaryDirectory() as t,patch.object(e.discovery,"discover",return_value={}),\
                patch.object(e,"acquire_asset",side_effect=AssertionError("must not acquire")):
            with self.assertRaisesRegex(ValueError,"metadata and source selection"):
                e.run(Path(t))

    @staticmethod
    def eligible():
        return {"active_preflight":{"status":"eligible_for_separate_active_fit_not_fitted",
                                   "split_levels_pA":{"train":[10.,30.,50.],"heldout":[20.,40.]}},
                "passive":{"fit":dict(zip(e.prior.PASSIVE_KEYS,e.m.PASSIVE))}}

    def test_ineligible_or_missing_levels_do_not_fit(self):
        with patch.object(e.voltage,"fit_voltage",side_effect=AssertionError("must not fit")):
            r=e.evaluate({"active_preflight":{"status":"not_eligible_passive_criteria"}},[])
            self.assertFalse(r["parameters_optimized"])
            with self.assertRaisesRegex(ValueError,"missing locked level"):
                e.evaluate(self.eligible(),[observation(10000,1,0)])

    def test_model_prediction_only_receives_reduced_inputs(self):
        def simulate(params,rows,*,passive):
            self.assertFalse(any(hasattr(r,"spikes_ms") or hasattr(r,"response_mV") for r in rows))
            return np.array([[2]*len(rows)]),None
        with patch.object(e.m,"simulate",side_effect=simulate):
            self.assertEqual(e.predict_counts(e.m.DEFAULT,[observation(10000,1,3)],e.m.PASSIVE),[2])

    def test_train_only_and_repeated_heldout_metrics(self):
        rows=[observation(10000,1,0),observation(30000,2,2),observation(50000,3,4),
              observation(20000,4,1),observation(20000,5,2),observation(40000,6,3)]
        def fit(rr,*,train_levels,passive):
            self.assertEqual([r.sweep_number for r in rr],[1,2,3])
            return e.m.DEFAULT,1.,2.
        def pred(params,rr,passive):
            return [2]*len(rr)
        def compare(params,rr,*,passive,lif=False):
            self.assertEqual([r.sweep_number for r in rr],[4,5,6])
            return [{"step_pA":o.level_key/1000,"sweep_number":o.sweep_number,"actual_spike_count":len(o.spikes_ms),
                "predicted_spike_count":2,"count_absolute_error":abs(len(o.spikes_ms)-2),"first_spike_abs_error_ms":5.,
                "event_f1_5ms":.5,"subthreshold_rmse_mV":3.,"subthreshold_coverage":1.} for o in rr]
        with patch.object(e.m,"N_STEPS",1000),patch.object(e.voltage,"fit_voltage",side_effect=fit),\
             patch.object(e,"predict_counts",side_effect=pred),patch.object(e.m,"compare",side_effect=compare):
            out=e.evaluate(self.eligible(),rows)
        self.assertEqual(out["train_sweeps"],3)
        self.assertEqual(out["heldout_sweeps"],3)
        self.assertEqual(out["distribution_scores"]["repeated_heldout_levels"]["sweeps"],2)
        self.assertEqual(out["distribution_scores"]["all_heldout"]["levels"],2)
        self.assertAlmostEqual(out["distribution_scores"]["all_heldout"]["means"]["deterministic_adex"]["count_crps"],.75)

    def test_empty_repeated_subset_explicit(self):
        self.assertEqual(e.score_rows([]),{"sweeps":0,"levels":0,"means":None})


if __name__=="__main__":
    unittest.main()
