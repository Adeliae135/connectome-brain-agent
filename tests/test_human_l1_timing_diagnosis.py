import json
import unittest
from types import SimpleNamespace

import numpy as np

from data.empirical.human_patchseq import l1_prospective_timing_diagnosis as d


class TimingDiagnosisTest(unittest.TestCase):
    def test_frozen_manifest_and_reference_scope(self):
        pins=json.loads(d.PINS.read_text())
        d.validate_pins(pins)
        pins["cells"][0]["heldout_sweeps"]+=1
        with self.assertRaisesRegex(ValueError,"cohort changed"):
            d.validate_pins(pins)

    def test_chronological_match_counts(self):
        matched,missed,extra=d.matched_events([10.,30.,50.],[7.,33.,60.])
        self.assertEqual(matched,[-3.,3.])
        self.assertEqual((missed,extra),(1,1))
        self.assertAlmostEqual(d.m.event_f1(np.array([10.,30.,50.]),np.array([7.,33.,60.])),2/3)

    def test_signed_latency_and_observed_only_regions(self):
        t=np.arange(10001)*.1
        o=SimpleNamespace(spikes_ms=np.array([100.,300.]),sample_times_ms=t,response_mV=np.full(len(t),-65.),
                          level_key=20000,sweep_number=3)
        trace=np.full(len(t),-60.)
        events=np.zeros(10000,dtype=bool)
        events[999+30]=True
        events[2999-20]=True
        previous,x=d.diagnose_observation(o,trace,events)
        self.assertAlmostEqual(x["signed_first_spike_error_ms"],3.)
        self.assertEqual(x["matched_events"],2)
        self.assertAlmostEqual(previous["event_f1_5ms"],1.)
        self.assertAlmostEqual(x["observed_only_voltage"]["all"]["rmse_mV"],5.)
        regions=x["observed_only_voltage"]
        self.assertEqual(regions["all"]["samples"],sum(regions[k]["samples"] for k in
                         ("before_first_event","2_to_10ms_after_observed_event","other_non_event")))
        silent=np.zeros_like(events)
        _,y=d.diagnose_observation(o,trace,silent)
        self.assertEqual(x["observed_only_voltage"],y["observed_only_voltage"])
        self.assertIsNone(y["signed_first_spike_error_ms"])
        self.assertEqual(y["missed_events"],2)

    def test_repeat_reference_requires_all_metrics(self):
        d.verify_reference({"count":2,"voltage":1.5,"latency":None},
                           {"count":2,"voltage":1.5000000001,"latency":None})
        with self.assertRaisesRegex(ValueError,"replay mismatch"):
            d.verify_reference({"count":2},{"count":3})
        with self.assertRaisesRegex(ValueError,"fields differ"):
            d.verify_reference({"a":1},{"b":1})

    def test_intervals_missing_and_quarter_counts(self):
        self.assertIsNone(d.intervals([])["isi_ms"]["median"])
        self.assertIsNone(d.intervals([4.])["isi_ms"]["median"])
        x=d.intervals([10.,20.,40.,70.,110.])
        self.assertEqual(x["early_isi_ms"]["median"],15.)
        self.assertEqual(x["late_isi_ms"]["median"],35.)


if __name__=="__main__":
    unittest.main()
