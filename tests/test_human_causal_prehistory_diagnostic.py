import unittest
from dataclasses import replace
from decimal import Decimal,localcontext
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_causal_prehistory_diagnostic import (
    PRE_SAMPLES,NATIVE_DT_MS,prepare_prehistory,estimate_causal_w0,linear_drive_step,
)

P=(200.,10.,-65.)
PARAM=legacy.DEFAULT.copy()
T=np.arange(-PRE_SAMPLES,0,dtype=np.float64)*NATIVE_DT_MS

def prep(i,v,t=T,**over):
    i=np.asarray(i,dtype=np.float64);v=np.asarray(v,dtype=np.float64)
    kw={"time_unit":"ms","current_unit":"pA","voltage_unit":"mV",
        "current_conversion":1.,"voltage_conversion":1.,
        "current_offset_si":0.,"voltage_offset_si":0.,
        "holding_pA":float(np.median(i)),"legacy_initial_v_mV":float(np.median(v[-250:])),
        "origin":"synthetic","role":"train"}
    kw.update(over)
    return prepare_prehistory(np.asarray(t,dtype=np.float64),i,v,**kw)

def constant():
    c,g,el=P;vt,delta,_,a,tau,_=PARAM
    vv=-64.8;w=a*(vv-el)
    m=-g*(vv-el)+g*delta*np.exp(np.clip((vv-vt)/delta,-50,20))
    return np.full(PRE_SAMPLES,w-m),np.full(PRE_SAMPLES,vv),w

class CausalPrehistoryTests(unittest.TestCase):
    def test_constant_analytic_steady_state_equals_prior_holding(self):
        i,v,w=constant()
        pre=prep(i,v)
        r=estimate_causal_w0(pre,PARAM,passive=P)
        self.assertEqual(r["status"],"synthetic_causal_state_estimate_only")
        self.assertAlmostEqual(r["causal_w0_pA"],w,places=10)
        self.assertAlmostEqual(r["prior_instantaneous_holding_balance_pA"],w,places=10)
        self.assertAlmostEqual(r["held_last_window_abs_residual_pA"],0.,places=10)
        self.assertFalse(r["real_fit_qualified"] or r["biological_pass"])
    def test_varying_known_analytic_history_and_final_preinterval(self):
        c,g,el=P;vt,delta,_,a,tau,_=PARAM
        t=np.arange(PRE_SAMPLES)*NATIVE_DT_MS
        v0=-64.8;slope=.0004;ws=.8
        v=v0+slope*t;f0=a*(v0-el);s=a*slope
        om=-np.expm1(-t/tau)
        w=ws*(1.-om)+f0*om+s*(t-tau*om)
        W=ws*tau*om+f0*(t-tau*om)+s*(t*t/2.-tau*t+tau*tau*om)
        m=-g*(v-el)+g*delta*np.exp(np.clip((v-vt)/delta,-50,20))
        i=np.empty(v.shape)
        # Independent closed form known varying adaptation/current fixture.
        # The synthetic current satisfies the predeclared membrane
        # integral quadrature, not a measured or fitted human response.
        i[:-1]=(c*np.diff(v)+np.diff(W))/NATIVE_DT_MS-.5*(m[:-1]+m[1:])
        i[-1]=i[-2]
        self.assertLess(np.max(np.abs(i-np.median(i))),1.)
        pre=prep(i,v)
        r=estimate_causal_w0(pre,PARAM,passive=P)
        final=w[-1]*np.exp(-NATIVE_DT_MS/tau)+a*(v[-1]-el)*(-np.expm1(-NATIVE_DT_MS/tau))
        self.assertEqual(r["status"],"synthetic_causal_state_estimate_only")
        self.assertAlmostEqual(r["estimated_start_w_pA"],ws,places=8)
        self.assertAlmostEqual(r["causal_w0_pA"],final,places=8)
        self.assertLess(r["held_last_window_abs_residual_pA"],1e-8)
        self.assertEqual(r["post_onset_samples_used"],0)
    def test_expm1_small_step_update_and_integral_high_precision(self):
        for tau in (20.,400.):
            w,f0,f1,dt=.81,.32,.77,.02
            v,integ=linear_drive_step(w,f0,f1,dt,tau)
            with localcontext() as ctx:
                ctx.prec=60
                W,F0,F1,Dt,Tau=map(lambda x:Decimal(str(x)),(w,f0,f1,dt,tau))
                q=Dt/Tau;om=Decimal(1)-(-q).exp();d=F1-F0
                exact=W*(1-om)+F0*om+d*(1-om/q)
                area=W*Tau*om+F0*(Dt-Tau*om)+d*(Dt/2-Tau+Tau*Tau/Dt*om)
            self.assertAlmostEqual(v,float(exact),places=13)
            self.assertAlmostEqual(integ,float(area),places=13)
    def test_explicit_SI_units_same_history(self):
        i,v,_=constant();a=estimate_causal_w0(prep(i,v),PARAM,passive=P)
        b=estimate_causal_w0(prep(i*1e-12,v*1e-3,current_unit="Amps",voltage_unit="Volts",
             holding_pA=float(np.median(i)),legacy_initial_v_mV=float(np.median(v[-250:]))),PARAM,passive=P)
        self.assertAlmostEqual(a["causal_w0_pA"],b["causal_w0_pA"],places=9)
    def test_wrong_units_gap_nonfinite_length_future_real_rejected(self):
        i,v,_=constant()
        for kw in ({"current_unit":"unknown"},{"time_unit":"s"},{"voltage_unit":"A"},
                   {"origin":"actual"},{"role":"heldout"},{"current_offset_si":1.},
                   {"voltage_conversion":float("nan")},{"legacy_initial_v_mV":-60.}):
            with self.assertRaises(ValueError):prep(i,v,**kw)
        for x in (np.r_[T[:-1],0.],T+NATIVE_DT_MS):
            with self.assertRaisesRegex(ValueError,"pre_onset_axis_gap_or_future_sample"):prep(i,v,t=x)
        gap=T.copy();gap[100]+= .01
        with self.assertRaisesRegex(ValueError,"pre_onset_axis_gap_or_future_sample"):prep(i,v,t=gap)
        vv=v.copy();vv[100]=float("nan")
        with self.assertRaisesRegex(ValueError,"nonfinite_pre_history"):prep(i,vv)
        with self.assertRaises(ValueError):prep(i[:-1],v[:-1],t=T[:-1])
    def test_pre_step_qc_and_typed_object_future_refusal(self):
        i,v,_=constant()
        bad=i.copy();bad[100]+=2.
        with self.assertRaisesRegex(ValueError,"nonquiet_measured_holding"):prep(bad,v)
        badv=v.copy();badv[10]=-19.
        with self.assertRaisesRegex(ValueError,"prehistory_suprathreshold"):prep(i,badv)
        badv=v.copy();badv[PRE_SAMPLES//2:]+=3.
        with self.assertRaisesRegex(ValueError,"unstable_pre_history_voltage"):prep(i,badv)
        pre=prep(i,v)
        fake=replace(pre,t_ms=np.r_[T[:-1],0.])
        with self.assertRaisesRegex(ValueError,"pre_onset_axis_gap_or_future_sample"):
            estimate_causal_w0(fake,PARAM,passive=P)
    def test_wrong_pre_history_balance_held_last_window_abstains(self):
        i,v,_=constant();v[-1000:]+=np.linspace(0.,1.5,1000)
        pre=prep(i,v)
        r=estimate_causal_w0(pre,PARAM,passive=P)
        self.assertEqual(r["status"],"abstain_prehistory_balance_or_identifiability")
        self.assertIsNone(r["causal_w0_pA"])
        self.assertGreater(r["held_last_window_abs_residual_pA"],5.)
        self.assertEqual(r["post_onset_samples_used"],0)

    def test_internal_inconsistent_training_windows_must_abstain(self):
        # Independent synthetic triangular voltage discrepancy in first
        # two windows, short tau attenuates onset sensitivity: a last-window
        # check and leave-one onset spread alone can miss this inconsistency.
        i,v,_=constant()
        v[:1000]+=np.linspace(0.,2.,1000)
        v[999:1999]+=np.linspace(0.,-2.,1000) + 2.
        # Index999 receives only peak once, avoiding artificial doubled peak.
        v[999]-=2.
        p=PARAM.copy();p[4]=20.
        pre=prep(i,v)
        r=estimate_causal_w0(pre,p,passive=P)
        self.assertLessEqual(r["held_last_window_abs_residual_pA"],5.)
        self.assertLessEqual(r["leave_one_window_w0_spread_pA"],5.)
        self.assertGreater(r["training_window_residual_rmse_pA"],5.)
        self.assertEqual(r["status"],"abstain_prehistory_balance_or_identifiability")
        self.assertIsNone(r["causal_w0_pA"])

if __name__=="__main__":
    unittest.main()
