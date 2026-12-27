import unittest
from dataclasses import replace
from collections import Counter
from hashlib import sha256
import numpy as np
from data.empirical.dryad_kim_synaptic.contract import (
    ContractError, SourceConvention, prepare_normalized, split_groups,
    tm_relative_release,
)

def fixture(hz=20, volts=False):
    dt=.1
    times=np.r_[10+np.arange(8)*(1000/hz),
                10+7*(1000/hz)+np.cumsum([250,50,50,50])]
    n=3; m=int((times[-1]+20)/dt)+1
    fields=dict(pretraces=np.full((n,m),-65.),
                posttraces=np.full((n,m),-68.),
                pulse_start=times,recovery_interval=np.array([250.,50.,50.,50.]),
                qc=np.ones((n,12),dtype=bool),
                amp=np.tile(np.linspace(1,.5,8),(n,1)),
                recovery=np.tile([.9,.7,.6,.5],(n,1)))
    if volts:
        for k in ("pretraces","posttraces","amp","recovery"):
            fields[k]=fields[k]/1000
        for k in ("pulse_start","recovery_interval"):
            fields[k]=fields[k]/1000
    c=SourceConvention("a"*64,"V" if volts else "mV",
        "V" if volts else "mV","s" if volts else "ms",dt/1000 if volts else dt,
        True,True,True,True,True,"synthetic")
    return fields,c

class ContractTests(unittest.TestCase):
    def check_error(self,reason,fields,convention,hz=20):
        with self.assertRaisesRegex(ContractError,reason):
            prepare_normalized(fields,convention,hz)
    def test_both_frequencies_and_conversion(self):
        for hz in (20,50):
            f,c=fixture(hz); v,d=fixture(hz,True)
            a=prepare_normalized(f,c,hz); b=prepare_normalized(v,d,hz)
            np.testing.assert_allclose(a.pulse_times_ms,b.pulse_times_ms)
            np.testing.assert_allclose(a.usable_amplitudes_mV,b.usable_amplitudes_mV)
            np.testing.assert_allclose(a.normalized_ratios,b.normalized_ratios)
            self.assertEqual(a.aggregate_counts()["normalized_repeat_count"],3)
            self.assertFalse(a.aggregate_counts()["qualified_for_fit"])
    def test_no_real_source_assumption(self):
        f,c=fixture()
        self.check_error("real_source_not_qualified",f,replace(c,origin="verified_source"))
        self.check_error("missing_convention_receipt",f,replace(c,evidence_sha256="none"))
        for field in ("units_verified","axes_verified","timing_verified","qc_verified",
                      "amplitude_rows_verified"):
            self.check_error("unverified_source_convention",f,replace(c,**{field:False}))
    def test_unknown_units_and_bad_dt(self):
        f,c=fixture()
        for field in ("voltage_unit","amplitude_unit","time_unit"):
            self.check_error("unknown_units",f,replace(c,**{field:"unknown"}))
        for bad in (0,-.1,.51,float("nan"),True):
            self.check_error("invalid_dt",f,replace(c,dt=bad))
    def test_shape_and_alignment(self):
        f,c=fixture(); f["posttraces"]=f["posttraces"][:,:-1]
        self.check_error("unaligned_trace_shape",f,c)
        f,c=fixture(); f["pulse_start"][0]+=.04
        self.check_error("pulse_not_aligned_to_verified_sample_grid",f,c)
    def test_pulse_counts_frequency_recovery_and_window(self):
        f,c=fixture(); f["pulse_start"]=f["pulse_start"][:-1]
        self.check_error("unexpected_pulse_count",f,c)
        f,c=fixture(); self.check_error("wrong_train_frequency",f,c,50)
        f,c=fixture(); f["recovery_interval"][1]+=1
        self.check_error("recovery_interval_mismatch",f,c)
        f,c=fixture(); f["pretraces"]=f["pretraces"][:,:100]
        f["posttraces"]=f["posttraces"][:,:100]
        self.check_error("insufficient_trace_window",f,c)
    def test_order_and_recovery_nonpositive(self):
        f,c=fixture(); f["pulse_start"][1]=f["pulse_start"][0]
        self.check_error("invalid_event_order",f,c)
        f,c=fixture(); f["recovery_interval"][0]=0
        self.check_error("invalid_event_order",f,c)
    def test_qc_mask_is_explicit(self):
        f,c=fixture(); f["qc"]=np.ones((3,12),dtype=int)
        self.check_error("ambiguous_qc_mapping",f,c)
        f,c=fixture(); f["qc"][2,11]=False
        a=prepare_normalized(f,c,20)
        self.assertEqual(a.aggregate_counts()["manual_qc_fail_count"],1)
        self.assertEqual(a.normalized_ratios.shape,(2,12))
    def test_nonfinite_and_objects_reject(self):
        for key,reason in (("pretraces","invalid_pretrace"),("posttraces","invalid_posttrace"),
                           ("amp","invalid_amp"),("recovery","invalid_recovery_amp")):
            f,c=fixture(); f[key].flat[0]=np.nan; self.check_error(reason,f,c)
        f,c=fixture(); f["amp"]=f["amp"].astype(object)
        self.check_error("invalid_amp",f,c)
    def test_amplitudes_remain_signed_and_first_zero_abstains(self):
        f,c=fixture(); f["amp"][0,0]=0; f["amp"][1,1]=-.2
        a=prepare_normalized(f,c,20)
        self.assertEqual(a.normalization_unavailable_count,1)
        self.assertLess(a.usable_amplitudes_mV[1,1],0)
        self.assertLess(a.normalized_ratios[0,1],0)
        self.assertEqual(a.normalized_ratios.shape,(2,12))
    def test_only_whitelisted_fields_return_aggregate_counts(self):
        f,c=fixture()
        class Poison:
            def __array__(self,*a,**k):
                raise AssertionError("unapproved field read")
            def __str__(self):
                raise AssertionError("unapproved field serialized")
            __repr__=__str__
        for key in ("epilepsy","subject","donor","pre_cell","post_cell","extra"):
            f[key]=Poison()
        prepared=prepare_normalized(f,c,20)
        self.assertNotIn("array(",repr(prepared))
        out=prepared.aggregate_counts()
        self.assertEqual(set(out),{"repeat_count","manual_qc_pass_count",
            "manual_qc_fail_count","normalization_unavailable_count",
            "normalized_repeat_count","qualified_for_fit","reason"})
    def test_group_split_determinism_no_leak_and_minimum(self):
        keys=[sha256(("synthetic-group-"+str(i)).encode()).hexdigest() for i in range(25)]
        secret=b"s"*32
        a=split_groups(keys+keys[:3],secret)
        self.assertEqual(a,split_groups(list(reversed(keys)),secret))
        self.assertEqual(Counter(a.values()),{"train":15,"validation":5,"test":5})
        with self.assertRaisesRegex(ContractError,"insufficient_independent_groups"):
            split_groups(keys[:-1],secret)
        with self.assertRaisesRegex(ContractError,"invalid_opaque_group_key"):
            split_groups(["nonopaque"]+keys,secret)
        with self.assertRaisesRegex(ContractError,"invalid_local_split_salt"):
            split_groups(keys,b"short")
    def test_missing_fields_and_amplitude_shape(self):
        f,c=fixture(); del f["qc"]
        self.check_error("missing_fields",f,c)
        f,c=fixture(); self.check_error("unknown_frequency",f,c,10)
        f,c=fixture(); f["amp"]=f["amp"][:,:7]
        self.check_error("amplitude_repeat_mismatch",f,c)
    def test_all_qc_failed_stays_unqualified(self):
        f,c=fixture(); f["qc"][:]=False
        a=prepare_normalized(f,c,20)
        self.assertEqual(a.normalized_ratios.shape,(0,12))
        self.assertEqual(a.aggregate_counts()["manual_qc_fail_count"],3)
        self.assertFalse(a.aggregate_counts()["qualified_for_fit"])
    def test_tm_depression_facilitation_and_recovery(self):
        f,c=fixture(50)
        t=prepare_normalized(f,c,50).pulse_times_ms
        d=tm_relative_release(t,.5,800,0)
        a=tm_relative_release(t,.05,30,500)
        self.assertAlmostEqual(d[0],1)
        self.assertLess(d[7],d[1])
        self.assertGreater(d[8],d[7])
        self.assertGreater(a[1],a[0])
        with self.assertRaisesRegex(ContractError,"invalid_tm_bounds"):
            tm_relative_release(t,0,800,0)
        with self.assertRaisesRegex(ContractError,"invalid_tm_times"):
            tm_relative_release(t[:8],.5,800,0)

if __name__=="__main__":
    unittest.main(verbosity=2)
