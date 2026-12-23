import json
from types import SimpleNamespace
import unittest
import numpy as np

from data.empirical.human_patchseq import l1_repeat_variability as r


def obs(num,spikes,holding=0.,initial=-65.,level=10000):
    return SimpleNamespace(sweep_number=num,spikes_ms=np.array(spikes),holding_pA=holding,initial_mV=initial,level_key=level)


class RepeatVariabilityTest(unittest.TestCase):
    def test_complete_source_scope(self):
        pins=json.loads(r.PINS.read_text())
        self.assertEqual(len(r.validate_pins(pins,"inward")),3)
        self.assertEqual(len(r.validate_pins(pins,"dual")),4)
        pins["cohorts"]["inward"]["cells"][0]["bytes"]+=1
        with self.assertRaisesRegex(ValueError,"asset scope"):
            r.validate_pins(pins,"inward")

    def test_grouping_keeps_silent_repeats_and_rejects_bad_quality(self):
        a=[{"sweep_number":2,"step_pA":10.,"observed_qualified_spikes":0,"status":"accepted"},
           {"sweep_number":1,"step_pA":10.,"observed_qualified_spikes":0,"status":"accepted"},
           {"sweep_number":3,"step_pA":10.,"observed_qualified_spikes":None,"status":"ambiguous_spike_crossing"}]
        result=r.group_accepted(a)
        self.assertEqual(result,[{"step_pA":10.,"observations":[{"sweep_number":1,"qualified_spikes":0},
                                                               {"sweep_number":2,"qualified_spikes":0}]}])
        with self.assertRaisesRegex(ValueError,"invalid accepted"):
            r.group_accepted(a+[a[0]])

    def test_pair_metrics_exact_inputs_and_timing(self):
        p=r.pair_metrics(obs(1,[10.,50.,90.]),obs(2,[12.,54.]))
        self.assertEqual(p["absolute_count_difference"],1)
        self.assertEqual(p["exact_input_pair_count_mae_lower_bound"],.5)
        self.assertEqual(p["first_event_signed_difference_ms"],2.)
        self.assertEqual(p["event_f1_5ms"],.8)
        self.assertEqual(p["median_isi_a_ms"],40.)
        self.assertTrue(p["exact_reduced_model_inputs"])

    def test_near_match_not_exact_floor(self):
        p=r.pair_metrics(obs(1,[10.]),obs(2,[],holding=.5,initial=-64.5))
        self.assertTrue(p["near_matched_model_inputs"])
        self.assertFalse(p["exact_reduced_model_inputs"])
        self.assertIsNone(p["exact_input_pair_count_mae_lower_bound"])
        self.assertIsNone(p["first_event_signed_difference_ms"])
        self.assertEqual(p["event_f1_5ms"],0)
        p=r.pair_metrics(obs(1,[]),obs(2,[],initial=-63.))
        self.assertFalse(p["near_matched_model_inputs"])
        self.assertTrue(p["both_silent"])
        self.assertEqual(p["event_f1_5ms"],1.)

    def test_summary_keeps_exact_near_and_silent_separate(self):
        a=r.pair_metrics(obs(1,[10.]),obs(2,[30.,50.]))
        b=r.pair_metrics(obs(1,[]),obs(2,[],holding=.5))
        c=r.pair_metrics(obs(1,[10.]),obs(2,[12.],initial=-63.))
        out=r.aggregate([{"bytes":10,"groups":[{"observations":2,"count_range":1,"pairs":[a]},
                                              {"observations":2,"count_range":0,"pairs":[b,c]}]}])
        self.assertEqual(out["all_pairs"]["pairs"],3)
        self.assertEqual(out["near_matched_pairs"]["pairs"],2)
        self.assertEqual(out["exact_reduced_input_pairs"]["pairs"],1)
        self.assertEqual(out["exact_pair_mean_count_mae_lower_bound"],.5)
        self.assertEqual(out["at_least_one_spike_pairs"]["pairs"],2)


if __name__=="__main__":
    unittest.main()
