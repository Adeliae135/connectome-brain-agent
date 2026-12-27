import unittest
from unittest.mock import patch
from dataclasses import replace
import time
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_variable_current_diagnostic import normalize_synthetic_trial
from scripts import human_noise_adaptive_reference_long as ref

def unit_trial(current,initial=-65.):
    i=np.asarray(current,dtype=np.float64)
    return normalize_synthetic_trial(i,np.full(i.shape,initial),
        current_unit="pA",voltage_unit="mV",current_conversion=1.,
        voltage_conversion=1.,current_offset_si=0.,voltage_offset_si=0.,
        current_dt_ms=.02,voltage_dt_ms=.02,current_origin_s=0.,voltage_origin_s=0.,
        holding_pA=0.,initial_mV=initial,origin="synthetic",role="diagnostic_train_only")

class AdaptiveLongReferenceTests(unittest.TestCase):
    def test_native_bin_upward_event_localization_and_reset_unit(self):
        # Patch fixture length ONLY for single-ms development unit test,
        # never threshold/profile/budget or actual independent 19-s fixture.
        t=unit_trial(np.full(50,35.),initial=-35.)
        p=(200.,10.,-65.);budget=ref.WorkBudget.start()
        with patch.object(ref,"NATIVE_SAMPLES",50),patch.object(ref,"HORIZON_MS",1.):
            a=ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.CANDIDATE,budget=budget)
            b=ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.FINER,budget=budget)
            self.assertEqual(len(a.common_voltage_mV),10)
            self.assertEqual(len(a.events_ms),1)
            self.assertEqual(len(b.events_ms),1)
            self.assertGreater(a.events_ms[0],0.)
            self.assertLess(a.events_ms[0],.02)
            self.assertLess(a.common_voltage_mV[1],legacy.THRESHOLD_MV)
            r=ref.compare_adaptive(a,b)
            self.assertTrue(r["numerically_eligible"])
            self.assertFalse(r["rigorous_crossing_proof"] or r["biological_pass"])
    def test_no_event_unit_control_does_not_qualify(self):
        t=unit_trial(np.zeros(50));p=(200.,10.,-65.);budget=ref.WorkBudget.start()
        with patch.object(ref,"NATIVE_SAMPLES",50),patch.object(ref,"HORIZON_MS",1.):
            a=ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.CANDIDATE,budget=budget)
            b=ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.FINER,budget=budget)
            r=ref.compare_adaptive(a,b)
            self.assertEqual(r["candidate_events"],0)
            self.assertEqual(r["finer_events"],0)
            self.assertLess(r["full_common_voltage_rmse_mV"],.5)
            self.assertFalse(r["numerically_eligible"])
    def test_real_source_and_wrong_production_horizon_rejected(self):
        t=unit_trial(np.zeros(50));p=(200.,10.,-65.)
        with self.assertRaisesRegex(ValueError,"real_source_not_qualified"):
            ref.adaptive_replay(replace(t,origin="actual"),legacy.DEFAULT,
                passive=p,profile=ref.CANDIDATE,budget=ref.WorkBudget.start())
        with self.assertRaisesRegex(ValueError,"not_predeclared_long"):
            ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.CANDIDATE,budget=ref.WorkBudget.start())
        with patch.object(ref,"NATIVE_SAMPLES",50),patch.object(ref,"HORIZON_MS",1.):
            with self.assertRaisesRegex(ValueError,"unregistered_error_control"):
                ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.Profile(1e-6,(1e-7,1e-7),.02),
                                    budget=ref.WorkBudget.start())
    def test_long_profile_bounds_and_reject_short_fixture(self):
        self.assertEqual(ref.NATIVE_SAMPLES,950000)
        self.assertEqual(ref.HORIZON_MS,19000.)
        self.assertEqual(ref.MAX_CPU_SECONDS,1800.)
        self.assertEqual(ref.MAX_RHS_CALLS,150000000)
        self.assertEqual(ref.CANDIDATE,ref.Profile(1e-8,(1e-9,1e-8),.01))
        self.assertEqual(ref.FINER,ref.Profile(1e-10,(1e-11,1e-10),.005))
        self.assertEqual(ref.NUMERICAL_EVENT_TOL_MS,.5)
        self.assertEqual(ref.NUMERICAL_VOLTAGE_RMSE_MV,.5)
        t=unit_trial(np.zeros(50000))
        with self.assertRaisesRegex(ValueError,"not_predeclared_long"):
            ref.adaptive_replay(t,legacy.DEFAULT,passive=(200.,10.,-65.),
                                profile=ref.CANDIDATE,budget=ref.WorkBudget.start())
    def test_budget_guard_abstains(self):
        t=unit_trial(np.zeros(50));p=(200.,10.,-65.)
        with patch.object(ref,"NATIVE_SAMPLES",50),patch.object(ref,"HORIZON_MS",1.):
            with self.assertRaisesRegex(ValueError,"adaptive_work_budget_exhausted"):
                ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.CANDIDATE,
                                    budget=ref.WorkBudget(time.perf_counter()-1.))
            with patch.object(ref,"MAX_RHS_CALLS",0):
                with self.assertRaisesRegex(ValueError,"adaptive_rhs_budget_exhausted"):
                    ref.adaptive_replay(t,legacy.DEFAULT,passive=p,profile=ref.CANDIDATE,
                                        budget=ref.WorkBudget.start())
    def test_near_cutoff_nonupward_ambiguity_refused(self):
        t=unit_trial(np.full(5,-10000.),initial=-20.005)
        p=(200.,1.,-65.);params=np.array([-35.,4.,-65.,2.,100.,20.])
        with patch.object(ref,"NATIVE_SAMPLES",5),patch.object(ref,"HORIZON_MS",.1):
            with self.assertRaisesRegex(ValueError,"unresolved_nonupward_near_cutoff"):
                ref.adaptive_replay(t,params,passive=p,profile=ref.CANDIDATE,budget=ref.WorkBudget.start())
    def test_count_timing_and_full_voltage_match_required(self):
        shape=ref.NATIVE_SAMPLES//5
        a=ref.AdaptiveReplay(ref.CANDIDATE,np.array([1.,2.]),np.zeros(shape))
        for times,v in (([1.],np.zeros(shape)),([1.,2.6],np.zeros(shape)),
                        ([1.,2.],np.ones(shape))):
            b=ref.AdaptiveReplay(ref.FINER,np.array(times),v)
            self.assertFalse(ref.compare_adaptive(a,b)["numerically_eligible"])
        b=ref.AdaptiveReplay(ref.FINER,np.array([1.,2.]),np.zeros(shape))
        self.assertTrue(ref.compare_adaptive(a,b)["numerically_eligible"])
        with self.assertRaisesRegex(ValueError,"wrong_fixed_profiles"):
            ref.compare_adaptive(b,a)

if __name__=="__main__":
    unittest.main()
