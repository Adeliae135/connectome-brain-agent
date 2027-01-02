import hashlib
import math
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch
import torch
import evaluation.thalamic_independent_drive_transfer as phase3
from evaluation.thalamic_temporal_transfer import Z, predict


class DirectPredictor(unittest.TestCase):
    def test_exact_fixture_and_fixed_encoder(self):
        self.assertEqual(len(phase3.FIXTURE),12)
        self.assertEqual(len(set(phase3.TRAIN)),6)
        self.assertEqual(len(set(phase3.EVAL)),6)
        self.assertEqual(phase3.TRAIN,tuple(sorted(phase3.TRAIN)))
        self.assertEqual(phase3.EVAL,tuple(sorted(phase3.EVAL)))
        self.assertTrue(set(phase3.TRAIN).isdisjoint(phase3.EVAL))
        self.assertEqual(len({c.fingerprint() for c in phase3._configs()}),3)
        a=phase3.encode_current((-4,0,4)); b=phase3.encode_current((4,0,4))
        self.assertEqual(tuple(float(t[0,0,0]) for t in a),(50.,175.,300.))
        self.assertEqual(tuple(float(t[0,0,0]) for t in b),(250.,175.,300.))
        for t in a:
            self.assertEqual((t.dtype,t.shape,t.device.type),(torch.float64,(16,1,2),'cpu'))
        self.assertTrue(torch.equal(a[1],b[1])); self.assertTrue(torch.equal(a[2],b[2]))
        self.assertIsNone(phase3.encode_current((None,0,4))[0])
        with self.assertRaises(ValueError): phase3.encode_current((True,0,4))

    def test_teacher_not_called_and_current_hash(self):
        x=(-4,0,4)
        with patch.object(phase3,'offline_ann_teacher',side_effect=AssertionError('teacher leak')):
            p,a=phase3.predict_window(x)
        with patch.object(phase3,'offline_ann_teacher',return_value=((1.,0.,0.),(0.,-1.,-1.))):
            q,b=phase3.predict_window(x)
        self.assertEqual(p,q); self.assertEqual(a.state_sha256,b.state_sha256)
        expected=tuple(hashlib.sha256(bytes(t.view(torch.uint8).reshape(-1).tolist())).hexdigest()
                       for t in phase3.encode_current(x))
        self.assertEqual(p.applied_sha256,expected)
        self.assertEqual(p.start_steps,(0,0,0)); self.assertEqual(p.end_steps,(16,16,16))

    def test_pause_and_nonalias_resume(self):
        _,first=phase3.predict_window((0,0,0))
        p,second=phase3.predict_window((None,0,4),first)
        self.assertEqual(p.end_steps,(16,32,32)); self.assertIsNone(p.applied_sha256[0])
        n='heterogeneous_adex_runtime'; k='voltage_mV'
        old=first.sections[0][n][k]; new=second.sections[0][n][k]
        self.assertTrue(torch.equal(old,new)); self.assertNotEqual(old.data_ptr(),new.data_ptr())
        _,again=phase3.predict_window((None,0,4),first)
        self.assertEqual(second.state_sha256,again.state_sha256)

    def test_mutated_state_denied_before_simulate(self):
        _,first=phase3.predict_window((0,0,0))
        with patch.object(phase3,'prepare_fixed_circuit',side_effect=AssertionError('simulation admitted')):
            with self.assertRaises(ValueError): phase3.predict_window((0,0,0),replace(first,clocks=(0,16,16)))
            first.sections[0]['heterogeneous_adex_runtime']['voltage_mV'].add_(0.25)
            with self.assertRaises(ValueError): phase3.predict_window((0,0,0),first)

    def test_wrong_section_and_cross_lane_alias(self):
        _,first=phase3.predict_window((0,0,0))
        n='heterogeneous_adex_runtime'; k='voltage_mV'
        first.sections[1][n][k]=first.sections[0][n][k]
        with patch.object(phase3,'prepare_fixed_circuit',side_effect=AssertionError('simulation admitted')):
            with self.assertRaises(ValueError): phase3.predict_window((0,0,0),first)
        _,first=phase3.predict_window((0,0,0))
        first.sections[2][n]['other']=1
        with patch.object(phase3,'prepare_fixed_circuit',side_effect=AssertionError('simulation admitted')):
            with self.assertRaises(ValueError): phase3.predict_window((0,0,0),first)


    def test_prepared_wrong_fingerprint_denied(self):
        bad=SimpleNamespace(config_fingerprint='0'*64)
        with patch.object(phase3,'prepare_fixed_circuit',return_value=bad):
            with self.assertRaises(ValueError): phase3.predict_window((0,0,0))


class TransferFixture(unittest.TestCase):
    def test_prediction_before_teacher_and_eval_without_teacher(self):
        events=[]; predictor=phase3.predict_window; teacher=phase3.offline_ann_teacher
        def pred(*a,**kw): events.append('predict'); return predictor(*a,**kw)
        def teach(*a,**kw): events.append('teacher'); return teacher(*a,**kw)
        with patch.object(phase3,'predict_window',side_effect=pred),patch.object(phase3,'offline_ann_teacher',side_effect=teach):
            _,state=phase3.step()
        self.assertEqual(events,['predict','teacher'])
        for _ in range(1,6): _,state=phase3.step(state)
        prefix=state
        rng=torch.random.get_rng_state().clone()
        with patch.object(phase3,'offline_ann_teacher',side_effect=AssertionError('teacher on EVAL')),patch.object(phase3,'train_update',side_effect=AssertionError('learner on EVAL')):
            for _ in range(6):
                row,state=phase3.step(state)
                self.assertEqual(row.gains_before,row.gains_after); self.assertFalse(any(row.updates))
                self.assertEqual(row.weights[0],row.weights[1])
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        resumed=prefix
        for _ in range(6): _,resumed=phase3.step(resumed)
        self.assertEqual(state.state_sha256,resumed.state_sha256)
        self.assertEqual(state.native.state_sha256,resumed.native.state_sha256)
        self.assertEqual(state.records,resumed.records)
        report=phase3.summarize(state)
        self.assertEqual(report['denominator'],6); self.assertEqual(report['hard_scored']+report['hard_missing'],6)
        self.assertEqual(report['teacher_scored']+report['teacher_missing'],6)
        self.assertIn(report['status'],('INCONCLUSIVE','MANUFACTURED_INDEPENDENT_DRIVE_WITNESS'))
        with self.assertRaises(ValueError): phase3.step(state)
        with self.assertRaises(ValueError): phase3.summarize(prefix)
        state.native.sections[1]['heterogeneous_adex_runtime']['voltage_mV'].add_(0.25)
        with self.assertRaises(ValueError): phase3.summarize(state)

    def test_forged_resealed_transition_and_current_history_denied(self):
        _,state=phase3.step()
        row=state.records[0]
        def forged(record,gains=None):
            gains=state.gains if gains is None else gains
            records=(record,)
            sha=phase3._digest([phase3.SEAL,state.native.state_sha256,gains,[asdict(record)]])
            return replace(state,gains=gains,records=records,state_sha256=sha)
        altered=list(row.gains_after)
        val=altered[2][0]
        altered[2]=((0.125 if val!=0.125 else 0.25),)+altered[2][1:]
        altered=tuple(altered)
        bad_flags=row.updates[:2]+(not row.updates[2],)+row.updates[3:]
        cases=(forged(replace(row,gains_after=altered),altered),
               forged(replace(row,updates=bad_flags)),
               forged(replace(row,updates=(0,False)+row.updates[2:])),
               forged(replace(row,updates=(True,False)+row.updates[2:])),
               forged(replace(row,drive=replace(row.drive,applied_sha256=('0'*64,)+row.drive.applied_sha256[1:]))),
               forged(replace(row,drive=replace(row.drive,rates_hz=(1000.01,)+row.drive.rates_hz[1:]))),
               forged(replace(row,drive=replace(row.drive,start_steps=(False,0,0)))))
        with patch.object(phase3,'predict_window',side_effect=AssertionError('numerical call admitted')):
            for bad in cases:
                self.assertEqual(state.native.state_sha256,bad.native.state_sha256)
                with self.assertRaises(ValueError): phase3.step(bad)

    def test_forged_historical_native_sha_denied(self):
        _,state=phase3.step(); _,state=phase3.step(state)
        bad=replace(state.records[0],drive=replace(state.records[0].drive,native_sha256='not-sha'))
        rows=(bad,)+state.records[1:]
        sha=phase3._digest([phase3.SEAL,state.native.state_sha256,state.gains,[asdict(r) for r in rows]])
        forged=replace(state,records=rows,state_sha256=sha)
        with patch.object(phase3,'predict_window',side_effect=AssertionError('numerical call admitted')):
            with self.assertRaises(ValueError): phase3.step(forged)

    def fake_rows(self,missing=0,tied=False):
        out=[]
        for i,x in enumerate(phase3.EVAL):
            target=x.index(max(x)); wrong=(target+1)%3
            fixed=tuple(0.6 if j==wrong else 0.2 for j in range(3))
            good=tuple(0.8 if j==target else 0.1 for j in range(3))
            # Pure fabricated metric inputs. Not native execution evidence.
            if tied: good=fixed
            p=(fixed,fixed,good,fixed)
            lp=tuple(tuple(math.log(v) for v in arm) for arm in p)
            if i<missing:
                p=(None,)*4; lp=((None,)*3,)*4
            drive=phase3.DriveReceipt(i+6,x,(True,)*3,(None,)*3,(0,)*3,(0,)*3,Z,'f'*64)
            out.append(phase3.WindowRecord('EVAL',drive,p,lp,(Z,)*4,(Z,)*4,(False,)*4))
        return tuple(out)

    def test_common_denominator_ties_and_metric_controls(self):
        self.assertEqual(phase3._correct((0.5,0.5,0.),0),0)
        self.assertEqual(phase3._correct(None,0),0)
        self.assertEqual(predict(Z,(True,True,True),Z),(None,(None,None,None)))
        a=phase3._metrics(self.fake_rows(),2,True)
        self.assertEqual(a['status'],'MANUFACTURED_INDEPENDENT_DRIVE_WITNESS')
        self.assertEqual(a['correct'],(0,0,6,0,6)); self.assertEqual(a['hard_scored'],6)
        b=phase3._metrics(self.fake_rows(missing=1),2,True)
        self.assertEqual((b['denominator'],b['hard_scored'],b['hard_missing']),(6,5,1))
        self.assertEqual(b['correct'],(0,0,5,0,6))
        self.assertEqual(phase3._metrics(self.fake_rows(missing=2),2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(phase3._metrics(self.fake_rows(tied=True),2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(phase3._metrics(self.fake_rows(),1,True)['status'],'INCONCLUSIVE')
        self.assertEqual(phase3._metrics(self.fake_rows(),2,False)['status'],'INCONCLUSIVE')

if __name__=='__main__': unittest.main()
