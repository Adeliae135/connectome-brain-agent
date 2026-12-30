import hashlib,math,unittest
from dataclasses import replace
import evaluation.repeat_calibrated_passive as m
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def fixture(cells=('a',),train_groups=4,train_repeats=3,held_groups=1,held_repeats=3):
    roles=[];train=[];held=[];floors=[]
    for cell in cells:
        sweep=0
        for tag,ng,nr in [('TRAIN',train_groups,train_repeats),('HOLDOUT',held_groups,held_repeats)]:
            for g in range(ng):
                for j in range(nr):
                    sweep+=1;r=m.Role('donor-'+cell,cell,'negative_square',h(f'{tag}-{g}'),h('axis'),h('source-'+cell),sweep,2,tag);roles.append(r)
                    (train if tag=='TRAIN' else held).append(m.Trace(r,(0.,float(2+2*j)) if tag=='TRAIN' else (0.,0.)))
        floors.append(m.FloorEvidence(cell,'negative_square',.1,h('floor-'+cell),True,True))
    return tuple(roles),tuple(train),tuple(held),tuple(floors)
def predictions(c,held,ratios):
    scale={r.scope:r.scale_mV for r in c.references};return tuple(m.Trace(t.identity,(ratios[t.identity.cell]*scale[t.identity.scope],)*2) for t in held)
class Tests(unittest.TestCase):
    def test_exact_repeat_arithmetic(self):
        _,t,_,_=fixture();self.assertAlmostEqual(m.leave_one_repeat_out_rmse(t[:3]),math.sqrt(2.));self.assertAlmostEqual(m.leave_one_repeat_out_rmse(tuple(reversed(t[:3]))),math.sqrt(2.))
    def test_equal_train_group_not_repeat_weighting(self):
        roles,t,_,floors=fixture();key=t[3].identity.command_sha256;added=tuple(m.Trace(replace(t[3].identity,sweep=100+j),(0.,0.)) for j in range(3));modified=tuple(m.Trace(x.identity,(0.,0.)) if x.identity.command_sha256 in (key,t[9].identity.command_sha256) else x for x in t)+added;c=m.calibrate(roles+tuple(x.identity for x in added),modified,floors);self.assertAlmostEqual(c.references[0].repeat_rmse_mV,math.sqrt(2.)/2.)
    def test_zero_reference_needs_floor(self):
        roles,t,_,fs=fixture();z=tuple(m.Trace(x.identity,(0.,0.)) for x in t);self.assertEqual(m.calibrate(roles,z,fs).references[0].scale_mV,.1)
        for f in ((),(replace(fs[0],resolution_mV=0.),),(replace(fs[0],verified=False),),(replace(fs[0],train_only=False),)):
            c=m.calibrate(roles,z,f);self.assertEqual(c.references[0].status,'insufficient_evidence');self.assertEqual(m.eligible_held_roles(c,c.sha256),())
    def test_functional_pass_fail(self):
        roles,t,held,fs=fixture();c=m.calibrate(roles,t,fs)
        for ratio,status in [(1.05,'pass'),(1.2,'fail')]:
            z=m.freeze_predictions(c,c.sha256,predictions(c,held,{'a':ratio}));r=m.evaluate(c,c.sha256,z,z.sha256,held);self.assertEqual(r['functional_scopes'][0]['functional_status'],status);self.assertAlmostEqual(r['equal_cell_normalized_loss'],ratio);self.assertFalse(r['model_promoted'])
    def test_equal_cell_weighting(self):
        a,t,h1,f=fixture(('a',),held_groups=1);b,u,h2,g=fixture(('b',),held_groups=3);c=m.calibrate(a+b,t+u,f+g);held=h1+h2;z=m.freeze_predictions(c,c.sha256,predictions(c,held,{'a':.5,'b':1.5}));r=m.evaluate(c,c.sha256,z,z.sha256,held);self.assertAlmostEqual(r['equal_cell_normalized_loss'],1.);self.assertEqual(r['cohort_claim'],'descriptive_only_no_population_admission')
    def test_missing_train_repeats(self):
        roles,t,held,fs=fixture(train_repeats=2);c=m.calibrate(roles,t,fs);self.assertEqual(c.references[0].reason,'insufficient_train_repeats');self.assertEqual(m.eligible_held_roles(c,c.sha256),());z=m.freeze_predictions(c,c.sha256,());r=m.evaluate(c,c.sha256,z,z.sha256,());self.assertEqual(r['evaluated_held_sweeps'],0);self.assertEqual(r['functional_scopes'][0]['functional_status'],'insufficient_evidence')
        with self.assertRaisesRegex(m.ProtocolError,'trace_actual_role_or_identity_conflict'):m.evaluate(c,c.sha256,z,z.sha256,held)
    def test_missing_groups_or_held_repeats(self):
        for kw in ({'train_groups':3},{'held_repeats':2}):
            roles,t,held,fs=fixture(**kw);c=m.calibrate(roles,t,fs);self.assertEqual(m.eligible_held_roles(c,c.sha256),())
            with self.assertRaises(m.ProtocolError):m.freeze_predictions(c,c.sha256,held)
    def test_unmatched_stratum(self):
        roles,t,_,fs=fixture();changed=tuple(replace(r,stratum='unmatched') if r.role=='HOLDOUT' else r for r in roles);c=m.calibrate(changed,t,fs);self.assertEqual(m.eligible_held_roles(c,c.sha256),())
    def test_duplicate_and_split_identity(self):
        roles,t,_,fs=fixture()
        with self.assertRaisesRegex(m.ProtocolError,'duplicate_source_sweep'):m.calibrate(roles+(roles[0],),t,fs)
        for bad in [roles[:-1]+(replace(roles[-1],command_sha256=roles[0].command_sha256),),(roles[0],replace(roles[1],axis_sha256=h('different-axis')))+roles[2:]]:
            with self.assertRaisesRegex(m.ProtocolError,'command_group_split_or_axis_conflict'):m.calibrate(bad,t,fs)
    def test_held_poison(self):
        class Poison:
            def __len__(self):raise AssertionError('outcome accessed')
            def __iter__(self):raise AssertionError('outcome accessed')
        roles,t,held,fs=fixture();p=m.Trace(held[0].identity,Poison())
        with self.assertRaisesRegex(m.ProtocolError,'trace_actual_role_or_identity_conflict'):m.calibrate(roles,t+(p,),fs)
    def test_train_exact_and_finite(self):
        roles,t,_,fs=fixture()
        with self.assertRaisesRegex(m.ProtocolError,'incomplete_exact_trace_role'):m.calibrate(roles,t[:-1],fs)
        for val in ((math.nan,1.),(0.,)):
            with self.assertRaisesRegex(m.ProtocolError,'finite_aligned_immutable_voltage'):m.calibrate(roles,(replace(t[0],values_mV=val),)+t[1:],fs)
    def test_tamper(self):
        roles,t,held,fs=fixture();c=m.calibrate(roles,t,fs);z=m.freeze_predictions(c,c.sha256,predictions(c,held,{'a':.5}))
        bad=replace(c,references=(replace(c.references[0],scale_mV=50.),))
        with self.assertRaisesRegex(m.ProtocolError,'calibration_digest_mismatch'):m.evaluate(bad,c.sha256,z,z.sha256,held)
        bad=replace(z,predictions=(replace(z.predictions[0],values_mV=(1.,9.)),)+z.predictions[1:])
        with self.assertRaisesRegex(m.ProtocolError,'prediction_digest_mismatch'):m.evaluate(c,c.sha256,bad,z.sha256,held)
        with self.assertRaisesRegex(m.ProtocolError,'prediction_freeze_identity'):m.evaluate(c,c.sha256,z,h('wrong'),held)
    def test_held_does_not_recalibrate(self):
        roles,t,held,fs=fixture();c=m.calibrate(roles,t,fs);z=m.freeze_predictions(c,c.sha256,predictions(c,held,{'a':.5}));altered=tuple(replace(x,values_mV=(100.,100.)) for x in held);self.assertEqual(m.evaluate(c,c.sha256,z,z.sha256,held)['functional_scopes'][0]['functional_status'],'pass');self.assertEqual(m.evaluate(c,c.sha256,z,z.sha256,altered)['functional_scopes'][0]['functional_status'],'fail');self.assertEqual(m.calibrate(roles,t,fs).sha256,c.sha256)
    def test_physical_independent(self):
        p=m.PhysicalPolicy(.25,.25,5.,.95);pin=m.physical_policy_sha256(p);ints=(m.ParameterInterval('C_pF',200.,180.,220.,True),m.ParameterInterval('gL_nS',10.,9.,11.,True),m.ParameterInterval('EL_mV',-65.,-68.,-62.,True));e=m.PhysicalEvidence('a',h('profile'),h('independent'),True,True,True,True,.95,ints);self.assertEqual(m.physical_eligibility('a',p,pin,e)['physical_identification_status'],'pass')
        for bad in (replace(ints[0],low=10.),replace(ints[0],independent_feature_agrees=False)):
            self.assertEqual(m.physical_eligibility('a',p,pin,replace(e,intervals=(bad,)+ints[1:]))['physical_identification_status'],'fail')
        self.assertEqual(m.physical_eligibility('a',p,pin,replace(e,validated_likelihood=False))['physical_identification_status'],'insufficient_evidence')
        self.assertEqual(m.physical_eligibility('a',p,pin,None)['physical_identification_status'],'insufficient_evidence')
        with self.assertRaisesRegex(m.ProtocolError,'physical_policy_pin'):m.physical_eligibility('a',replace(p,resting_absolute_halfwidth_mV=50.),pin,e)
        with self.assertRaisesRegex(m.ProtocolError,'physical_evidence_identity'):m.physical_eligibility('a',p,pin,replace(e,independent_feature_receipt_sha256=e.profile_receipt_sha256))
        with self.assertRaisesRegex(m.ProtocolError,'invalid_parameter_interval'):m.physical_eligibility('a',p,pin,replace(e,intervals=(replace(ints[0],low=200.,high=200.),)+ints[1:]))
    def test_legacy_labels(self):
        r=m.combine_labels('pass','fail','fail');self.assertEqual(r['permitted_claim_scope'],'functional_surrogate_only_no_validated_physical_parameters');self.assertEqual(r['legacy_strict_diagnostic'],'fail');self.assertFalse(r['model_promoted']);self.assertEqual(m.combine_labels('fail','pass','pass')['permitted_claim_scope'],'physical_support_without_functional_admission')
if __name__=='__main__':unittest.main()
