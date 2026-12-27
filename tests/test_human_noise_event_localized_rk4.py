import unittest
from dataclasses import replace
import numpy as np
from scripts.human_noise_variable_current_diagnostic import normalize_synthetic_trial
from scripts.human_noise_event_localized_rk4 import (
    LocalizedReplay,localized_replay,compare_substeps,
)
from data.empirical.human_patchseq import additional_active as legacy

def small_trial(current):
    i=np.asarray(current,dtype=np.float64)
    return normalize_synthetic_trial(i,np.full(i.shape,-65.),
        current_unit="pA",voltage_unit="mV",current_conversion=1.,
        voltage_conversion=1.,current_offset_si=0.,voltage_offset_si=0.,
        current_dt_ms=.02,voltage_dt_ms=.02,current_origin_s=0.,voltage_origin_s=0.,
        holding_pA=0.,initial_mV=-65.,origin="synthetic",role="diagnostic_train_only")

class LocalizedRK4Tests(unittest.TestCase):
    def test_short_subthreshold_control_common_grid(self):
        t=small_trial(np.linspace(-10,10,5000))
        p=(200.,10.,-65.)
        a=localized_replay(t,legacy.DEFAULT,passive=p,dt_ms=.01)
        b=localized_replay(t,legacy.DEFAULT,passive=p,dt_ms=.005)
        self.assertEqual(a.common_voltage_mV.shape,(1000,))
        r=compare_substeps(a,b)
        self.assertEqual(r["candidate_events"],0)
        self.assertEqual(r["reference_events"],0)
        self.assertLess(r["full_common_voltage_rmse_mV"],.5)
        self.assertFalse(r["numerically_eligible"]) # silence not active remedy
    def test_short_spiking_localized_timing(self):
        t=small_trial(np.full(10000,300.))
        p=(200.,10.,-65.)
        a=localized_replay(t,legacy.DEFAULT,passive=p,dt_ms=.01)
        b=localized_replay(t,legacy.DEFAULT,passive=p,dt_ms=.005)
        self.assertTrue(len(a.events_ms)>0 and len(b.events_ms)>0)
        self.assertTrue(np.any(np.abs(a.events_ms/.01-np.rint(a.events_ms/.01))>1e-6))
        self.assertTrue(compare_substeps(a,b)["numerically_eligible"])
    def test_real_or_unregistered_grid_refused(self):
        t=small_trial(np.zeros(500))
        p=(200.,10.,-65.)
        for trial,dt in ((replace(t,origin="actual"),.01),(t,.02)):
            with self.assertRaises(ValueError):
                localized_replay(trial,legacy.DEFAULT,passive=p,dt_ms=dt)
    def test_equal_count_does_not_excuse_timing_or_voltage(self):
        a=LocalizedReplay(.01,np.array([1.,2.]),np.zeros(10))
        b=LocalizedReplay(.005,np.array([1.,2.6]),np.zeros(10))
        self.assertFalse(compare_substeps(a,b)["numerically_eligible"])
        b=LocalizedReplay(.005,np.array([1.,2.]),np.ones(10))
        self.assertFalse(compare_substeps(a,b)["numerically_eligible"])
        b=LocalizedReplay(.005,np.array([1.]),np.zeros(10))
        self.assertFalse(compare_substeps(a,b)["numerically_eligible"])

if __name__=="__main__":
    unittest.main()
