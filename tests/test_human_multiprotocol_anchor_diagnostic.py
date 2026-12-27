import unittest,math
from types import SimpleNamespace
import numpy as np

from data.empirical.human_patchseq import additional_active as model
from data.empirical.human_patchseq.first_event_forecast import Distribution
from scripts.human_multiprotocol_anchor_diagnostic import (
    AnchorObservation, anchor_support, event_input_features, first_event_bank,
    lock_roles, prepare_synthetic_command, proper_scores,
)

def command(protocol,v,dt=.1,unit="pA",origin="synthetic"):
    return prepare_synthetic_command(protocol,np.asarray(v,dtype=np.float64),
                                     dt,unit=unit,origin=origin)
PASSIVE=(200.,10.,-65.)

class ProtocolDiagnosticTests(unittest.TestCase):
    def test_charge_conservation_and_explicit_units(self):
        wave=np.arange(15,dtype=float)-4
        a=command("ramp",wave,.02)
        b=command("ramp",wave*1e-12,.02,unit="A")
        np.testing.assert_allclose(a.solver_pA,b.solver_pA)
        np.testing.assert_allclose(a.solver_pA,wave.reshape(3,5).mean(axis=1))
        self.assertAlmostEqual(a.charge_pA_ms,sum(wave)*.02)
        self.assertAlmostEqual(a.charge_pA_ms,sum(a.solver_pA)*model.DT_MS)
        self.assertFalse(a.native_pA.flags.writeable)
        self.assertNotIn("array(",repr(a))
    def test_real_origin_unknown_unit_alignment_nonfinite_reject(self):
        for kw in ({"origin":"verified_source"},{"unit":"unknown"},{"dt":.03}):
            with self.assertRaises(ValueError):command("ramp",[1,2,3,4,5],**kw)
        for dt,v in ((.02,[1,2,3,4]),(.2,[1]),(1e-300,[1])):
            with self.assertRaisesRegex(ValueError,"unaligned_native_solver_grid"):
                command("short_square",v,dt)
        with self.assertRaisesRegex(ValueError,"nonfinite_current"):
            command("ramp",[1,float("nan")])
    def test_waveform_repeats_cannot_cross_roles_or_labels(self):
        a=command("long_square",[50,50])
        b=command("long_square",[50,50])
        self.assertEqual(a.waveform_sha256,b.waveform_sha256)
        self.assertEqual(len(lock_roles([(a,"long_train"),(b,"long_train")])),1)
        with self.assertRaisesRegex(ValueError,"conflicting_duplicate_waveform_group"):
            lock_roles([(a,"long_train"),(b,"long_holdout")])
        c=command("short_square",[50,50])
        with self.assertRaisesRegex(ValueError,"conflicting_duplicate_waveform_group"):
            lock_roles([(a,"long_train"),(c,"anchor_train")])
        with self.assertRaisesRegex(ValueError,"invalid_protocol_role"):
            lock_roles([(c,"long_holdout")])
    def test_constant_square_parity_against_existing_full_simulator(self):
        rng=np.random.default_rng(554)
        params=np.vstack([model.DEFAULT,rng.uniform(model.LOW,model.HIGH,(8,len(model.NAMES)))])
        levels=(0.,25.,100.,150.,200.,250.)
        rows=[SimpleNamespace(initial_mV=-65.,holding_pA=0.,level_key=int(x*1000)) for x in levels]
        _,original,*_=model.simulate(params,rows,passive=PASSIVE)
        generated=np.stack([first_event_bank(command("long_square",np.full(50000,x),.02),
                            params,passive=PASSIVE,initial_mV=-65.) for x in levels],axis=1)
        np.testing.assert_array_equal(generated,original)
        self.assertTrue(np.isfinite(original).any() and np.isnan(original).any())
    def test_variable_ramp_reset_b_invariance(self):
        ramp=command("ramp",np.linspace(0,250,10000))
        p=np.vstack([model.DEFAULT,model.DEFAULT])
        p[1,2]=-80.;p[1,5]=120.
        first=first_event_bank(ramp,p,passive=PASSIVE,initial_mV=-65.)
        self.assertTrue(np.isfinite(first[0]))
        self.assertEqual(first[0],first[1])
    def test_ramp_pre_first_adaptation_can_affect_prediction(self):
        ramp=command("ramp",np.linspace(0,250,10000))
        p=np.vstack([model.DEFAULT,model.DEFAULT])
        p[0,3]=0.;p[1,3]=5.;p[1,4]=20.
        first=first_event_bank(ramp,p,passive=PASSIVE,initial_mV=-65.)
        self.assertTrue(np.isfinite(first[0]))
        self.assertTrue(np.isnan(first[1]) or first[1]!=first[0])
    def test_causal_input_feature_exact_boundary_and_ramp_not_rheobase(self):
        pulse=command("short_square",[100,0])
        x=event_input_features(pulse,.1)
        self.assertAlmostEqual(x["delivered_current_pA"],100)
        self.assertAlmostEqual(x["charge_to_event_pA_ms"],10)
        y=event_input_features(pulse,.15)
        self.assertEqual(y["delivered_current_pA"],0)
        self.assertAlmostEqual(y["charge_to_event_pA_ms"],10)
        ramp=command("ramp",[0,10,20,30])
        z=event_input_features(ramp,.25)
        self.assertEqual(z["delivered_current_pA"],20)
        self.assertAlmostEqual(z["charge_to_event_pA_ms"],2.)
        self.assertIsNone(event_input_features(ramp,None)["delivered_current_pA"])
        with self.assertRaises(ValueError):event_input_features(ramp,0.)
    def test_variable_horizon_proper_scores(self):
        s=proper_scores([10.,None],[1,0],5.,1,horizon_ms=20.,
                        observed_complete=True,ensemble_complete=True)
        self.assertAlmostEqual(s["first_event_ibs"],.375)
        self.assertAlmostEqual(s["any_event_brier"],.25)
        self.assertAlmostEqual(s["count_crps"],.25)
    def test_fixed_1s_IBS_Brier_parity(self):
        observed=550.
        prior=Distribution(((100.,.25),(800.,.25)),.5).score(observed,observed_ms=1000.)
        ext=proper_scores([100.,800.,None,None],[1,2,0,0],observed,1,
                          horizon_ms=1000.,observed_complete=True,ensemble_complete=True)
        self.assertAlmostEqual(prior["first_event_ibs"],ext["first_event_ibs"])
        self.assertAlmostEqual(prior["any_event_brier"],ext["any_event_brier"])
    def test_endpoint_event_distinct_from_silence_and_incomplete_rejected(self):
        s=proper_scores([20.],[1],None,0,horizon_ms=20.,
                        observed_complete=True,ensemble_complete=True)
        self.assertEqual(s,{"first_event_ibs":0.,"any_event_brier":1.,"count_crps":1.})
        t=proper_scores([None],[0],20.,1,horizon_ms=20.,
                        observed_complete=True,ensemble_complete=True)
        self.assertEqual(t,s)
        for events,counts,actual,ac,complete in (
            ([None],[1],None,0,True),([21.],[1],None,0,True),
            ([10.],[1],None,0,False),([10.],[1],None,1,True),
        ):
            with self.assertRaises(ValueError):
                proper_scores(events,counts,actual,ac,horizon_ms=20.,
                              observed_complete=complete,ensemble_complete=True)
    def test_anchor_support_no_silent_success_no_heldout_leak(self):
        a=command("short_square",[5,0,0])
        b=command("short_square",[500,0,0])
        c=command("ramp",[0,1,2])
        d=command("ramp",[0,50,100])
        hold=command("long_square",[5,5,5])
        locked=lock_roles([(q,"anchor_train") for q in (a,b,c,d)]+[(hold,"long_holdout")])
        observations=[]
        for q,event in ((a,None),(b,.1),(c,None),(d,.2)):
            observations.extend([AnchorObservation(q,event,0 if event is None else 1,True)]*4)
        s=anchor_support(locked,observations)
        self.assertEqual(s["status"],"synthetic_anchor_eligible")
        self.assertFalse(s["real_fit_qualified"] or s["long_square_gate_changed"])
        silent=[AnchorObservation(x.command,None,0,True) for x in observations]
        self.assertIn("insufficient",anchor_support(locked,silent)["status"])
        self.assertIn("insufficient",anchor_support(locked,observations[:-1])["status"])
        with self.assertRaisesRegex(ValueError,"not_locked_training_anchor"):
            anchor_support(locked,observations+[AnchorObservation(hold,.1,1,True)])
        with self.assertRaisesRegex(ValueError,"missing_or_unlocked_training_group"):
            anchor_support(locked,observations[:-4])

if __name__=="__main__":
    unittest.main()
