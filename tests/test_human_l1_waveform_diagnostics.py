import unittest
import numpy as np
from data.empirical.human_patchseq import additional_active as m
from data.empirical.human_patchseq import l1_waveform_diagnostics as d


class WaveformDiagnosticsTest(unittest.TestCase):
    def observation(self,voltage,spikes=()):
        return m.ActiveObservation(1,40000,0.,-65.,np.arange(len(voltage))*.1,
                                   np.asarray(voltage,dtype=float),np.asarray(spikes,dtype=float))

    def test_longest_native_run(self):
        self.assertAlmostEqual(d.longest_run_ms([False,True,True,False,True],.1),.2)
        self.assertEqual(d.longest_run_ms([False,False],.1),0.)
        self.assertAlmostEqual(d.longest_run_ms([True,True],.1),.2)

    def test_observed_spikes_not_conflated_with_plateau(self):
        v=np.full(10000,-65.)
        v[500:520]=20
        v[700:800]=-10
        q=d.summarize_observation(self.observation(v,[50.]))
        self.assertEqual(q["qualified_spikes"],1)
        self.assertAlmostEqual(q["longest_ge_minus20_ms"],10.)
        self.assertEqual(q["mean_event_peak_mV"],20)
        self.assertGreater(q["fraction_non_event_ge_minus20_mV"],0)
        self.assertLess(q["observed_only_mask_coverage"],1.)

    def test_extreme_negative_voltage_kept(self):
        v=np.full(10000,-65.)
        v[8000:9000]=-130
        q=d.summarize_observation(self.observation(v))
        self.assertAlmostEqual(q["longest_le_minus100_ms"],100.)
        self.assertEqual(q["voltage_non_event_quantiles_mV"]["min"],-130.)
        self.assertAlmostEqual(q["fraction_non_event_le_minus100_mV"],.1)

    def test_replay_is_fixed_parameter_comparison(self):
        o=self.observation(np.full(10000,-65.))
        r=d.replay_diagnostics(m.DEFAULT,[o],m.PASSIVE)[0]
        self.assertEqual(r["actual_spike_count"],0)
        self.assertIn("mean_signed_residual_mV",r)
        self.assertEqual(r["fraction_squared_error_observed_ge_minus40_mV"],0.)
        self.assertEqual(r["fraction_squared_error_observed_le_minus100_mV"],0.)

    def test_all_seven_frozen_models_present(self):
        self.assertEqual(len(d.EARLIER),4)
        self.assertEqual(len(d.LATER),3)
        self.assertEqual(set(d.EARLIER),{k[:8] for k in d.prior.PINS})
        self.assertEqual(sum(len(v[1])+len(v[2]) for v in d.LATER.values()),16)


if __name__=="__main__":
    unittest.main()
