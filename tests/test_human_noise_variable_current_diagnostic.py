import unittest
from types import SimpleNamespace
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_variable_current_diagnostic import (
    Replay,normalize_synthetic_trial,rebin_absolute_current,replay,
    actual_native_events,score_training_trial,convergence,
    group_training_objective,synthetic_ensemble_scores,
)

PASSIVE=(200.,10.,-65.)

def trial(i,v=None,**override):
    i=np.asarray(i,dtype=np.float64)
    v=np.full(i.shape,-65.,dtype=np.float64) if v is None else np.asarray(v,dtype=np.float64)
    args={"current_unit":"pA","voltage_unit":"mV","current_conversion":1.,
          "voltage_conversion":1.,"current_offset_si":0.,"voltage_offset_si":0.,
          "current_dt_ms":.02,"voltage_dt_ms":.02,
          "current_origin_s":4.,"voltage_origin_s":4.,
          "holding_pA":0.,"initial_mV":-65.,"origin":"synthetic",
          "role":"diagnostic_train_only"}
    args.update(override)
    return normalize_synthetic_trial(i,v,**args)

def fake(t,events,dt=.1,v=None):
    return Replay(dt,np.asarray(events,dtype=np.float64),
                  t.voltage_mV[::5].copy() if v is None else v)

class VariableNoiseContractTests(unittest.TestCase):
    def test_explicit_units_and_absolute_holding_not_added(self):
        x=trial([10]*5,[-65]*5,holding_pA=10.)
        y=trial([10e-12]*5,[-.065]*5,current_unit="Amps",voltage_unit="Volts",holding_pA=10.)
        np.testing.assert_allclose(x.command_pA,y.command_pA)
        np.testing.assert_allclose(x.voltage_mV,y.voltage_mV)
        self.assertAlmostEqual(rebin_absolute_current(x,.1)[0],10.)
        z=trial([10]*5,[-65]*5,holding_pA=20.)
        self.assertNotEqual(x.group_digest,z.group_digest)
        self.assertNotIn("array(",repr(x))
        self.assertFalse(x.command_pA.flags.writeable or x.voltage_mV.flags.writeable)
    def test_reject_real_holdout_unknown_scale_axis_offset(self):
        for k in ({"origin":"actual"},{"role":"heldout"},{"current_unit":"unknown"},
                  {"voltage_unit":"A"},{"current_conversion":float("nan")},
                  {"voltage_conversion":-1.},{"current_offset_si":1e-12},
                  {"voltage_dt_ms":.04},{"voltage_origin_s":4.01}):
            with self.assertRaises(ValueError):trial(np.zeros(5),**k)
        for i,v in (([0]*5,[0]*4),([0]*6,[0]*6),([float("nan")]*5,[0]*5)):
            with self.assertRaises(ValueError):trial(i,v)
    def test_piecewise_current_overlap_noninteger_native_ratio(self):
        t=trial([0,10,20,30,40])
        np.testing.assert_array_equal(rebin_absolute_current(t,.02),[0,10,20,30,40])
        np.testing.assert_array_equal(rebin_absolute_current(t,.05),[8,32])
        np.testing.assert_array_equal(rebin_absolute_current(t,.1),[20])
        for dt in (.02,.05,.1):
            self.assertAlmostEqual(float(rebin_absolute_current(t,dt).sum())*dt,2.)
        with self.assertRaises(ValueError):rebin_absolute_current(t,.04)
    def test_full_19_second_native_axes_and_distribution_endpoint(self):
        n=950_000
        i=np.full(n,5.,dtype=np.float64)
        for a,b in ((0,250_000),(350_000,600_000),(700_000,950_000)):
            i[a:b]+=np.linspace(-50,150,b-a)
        v=np.full(n,-65.);v[400_000]=-15.;v[400_001]=10.
        t=trial(i,v,holding_pA=5.)
        self.assertEqual(t.horizon_ms,19000.)
        for dt in (.02,.05,.1):
            cur=rebin_absolute_current(t,dt)
            self.assertEqual(len(cur),round(19000./dt))
            self.assertAlmostEqual(float(cur.sum())*dt,float(i.sum())*.02,places=6)
        np.testing.assert_array_equal(actual_native_events(t),[8000.])
        s=synthetic_ensemble_scores(t,[fake(t,[8500.]),fake(t,[])])
        self.assertAlmostEqual(s["first_event_ibs"],3125./19000.)
        self.assertAlmostEqual(s["any_event_brier"],.25)
        self.assertAlmostEqual(s["count_crps"],.25)
    def test_legacy_constant_1s_replay_parity(self):
        for level in (0.,250.):
            hold=5.
            t=trial(np.full(50000,hold+level),holding_pA=hold)
            row=SimpleNamespace(initial_mV=-65.,holding_pA=hold,level_key=int(level*1000))
            _,_,_,trace,events=legacy.simulate(legacy.DEFAULT[None,:],[row],record=True,passive=PASSIVE)
            actual=(np.flatnonzero(events[:,0,0])+1)*legacy.DT_MS
            a=replay(t,legacy.DEFAULT,passive=PASSIVE,dt_ms=.1)
            np.testing.assert_allclose(a.events_ms,actual[actual<1000.],rtol=0,atol=1e-10)
            np.testing.assert_allclose(a.common_voltage_mV,trace[:-1,0,0],rtol=0,atol=1e-8)
    def test_three_grid_numerical_agreement_synthetic_subthreshold(self):
        t=trial(np.linspace(-10,10,5000))
        runs={d:replay(t,legacy.DEFAULT,passive=PASSIVE,dt_ms=d) for d in (.1,.05,.02)}
        r=convergence(t,runs)
        self.assertTrue(r["numerically_eligible"])
        self.assertFalse(r["biological_pass"])
    def test_complete_19s_three_grid_replay_subthreshold(self):
        n=950_000
        tm=np.arange(n)*.02
        i=5.+3.*np.sin(2.*np.pi*tm/200.)
        t=trial(i,holding_pA=5.)
        runs={d:replay(t,legacy.DEFAULT,passive=PASSIVE,dt_ms=d) for d in (.1,.05,.02)}
        self.assertTrue(all(len(x.common_voltage_mV)==190_000 for x in runs.values()))
        self.assertTrue(all(len(x.events_ms)==0 for x in runs.values()))
        self.assertTrue(convergence(t,runs)["numerically_eligible"])
    def test_predeclared_19s_spiking_stress_retains_nonconvergence(self):
        n=950_000
        tm=np.arange(n)*.02
        i=np.full(n,5.)
        for a,b,o,amp,period in ((0,250_000,45.,20.,200.),(350_000,600_000,180.,40.,100.),(700_000,950_000,230.,30.,80.)):
            i[a:b]+=o+amp*np.sin(2.*np.pi*tm[a:b]/period)
        t=trial(i,holding_pA=5.)
        runs={d:replay(t,legacy.DEFAULT,passive=PASSIVE,dt_ms=d) for d in (.1,.05,.02)}
        self.assertTrue(all(len(x.events_ms)>0 for x in runs.values()))
        self.assertFalse(convergence(t,runs)["numerically_eligible"])
    def test_convergence_fails_on_timing_drift_even_with_equal_counts(self):
        t=trial(np.zeros(5000))
        r=convergence(t,{.1:fake(t,[10.6],.1),.05:fake(t,[10.05],.05),.02:fake(t,[10.],.02)})
        self.assertFalse(r["numerically_eligible"])
        self.assertTrue(r["checks"]["0.1"]["same_count"])
        r=convergence(t,{.1:fake(t,[],.1),.05:fake(t,[10.],.05),.02:fake(t,[10.],.02)})
        self.assertFalse(r["checks"]["0.1"]["same_count"])
    def test_loss_counts_first_event_and_observed_only_voltage_mask(self):
        v=np.full(5000,-65.);v[500]=-15.;v[501]=10.
        t=trial(np.zeros(v.shape),v)
        ideal=score_training_trial(t,fake(t,[10.]))
        self.assertAlmostEqual(ideal["score"],0.)
        silent=score_training_trial(t,fake(t,[]))
        self.assertGreater(silent["score"],10.)
        self.assertFalse(silent["training_numeric_checks"])
        # Incorrect extra spike and voltage error at its predicted event time
        # must NOT mask that voltage error.
        changed=t.voltage_mV[::5].copy();changed[500]=20.
        extra=score_training_trial(t,fake(t,[10.,50.],v=changed))
        self.assertGreater(extra["subthreshold_rmse_mV"],0.)
        self.assertLess(extra["event_f1_5ms"],1.)
    def test_group_balance_and_no_silent_success(self):
        t=trial(np.zeros(5000))
        silent=score_training_trial(t,fake(t,[]))
        d=group_training_objective({"a":[silent]*4,"b":[silent]*4})
        self.assertEqual(d["group_balanced_score"],0.)
        self.assertFalse(d["all_training_checks"] or d["promotion"])
        with self.assertRaises(ValueError):group_training_objective({"a":[silent]*3})
        x={**silent,"actual_count":1,"predicted_count":1,"score":4.}
        d=group_training_objective({"a":[silent]*4,"b":[x]*4})
        self.assertEqual(d["group_balanced_score"],2.)
        self.assertTrue(d["all_training_checks"])
    def test_endpoint_and_mixed_ensemble_grid_rejected(self):
        t=trial(np.zeros(5000))
        with self.assertRaises(ValueError):score_training_trial(t,fake(t,[100.]))
        with self.assertRaises(ValueError):synthetic_ensemble_scores(t,[fake(t,[],.1),fake(t,[],.05)])
    def test_ambiguous_crossing_refused(self):
        v=np.full(5000,-65.);v[500]=-19.;v[501]=-30.
        t=trial(np.zeros(v.shape),v)
        with self.assertRaisesRegex(ValueError,"ambiguous_native_spike_crossing"):
            score_training_trial(t,fake(t,[10.]))

if __name__=="__main__":
    unittest.main()
