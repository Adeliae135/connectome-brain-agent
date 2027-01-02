import hashlib
import math
import unittest
from dataclasses import replace
from unittest.mock import patch
import torch
from evaluation.stochastic_thalamic_witness import _fixture, _SOURCE, _WINDOW_STEPS, _OFFSET_PA, _GAIN_PA
from evaluation.thalamic_replay_shadow import FixedReplaySpec, Observation, ReplaySnapshot
from evaluation.thalamic_sealed_left_replay import LeftBank, LeftLane, seal_fixture_bank, compare_sealed_left_arms
from evaluation.thalamic_temporal_transfer import (
    Z, ETA, predict, score_teacher, train_update, snapshot_seal, schedule_seal,
    step, summarize, temporal_suffix_witness, _decision,
)


class PureReadout(unittest.TestCase):
    def test_projected_ce_update_and_controls(self):
        r, valid, q = (1.,2.,3.), (True,True,True), (0.6,0.3,0.1)
        p, lp = predict(r,valid,Z)
        want = tuple(ETA*(x-y/6.) for x,y in zip(q,r))
        b, updated = train_update(r,valid,Z,q,control='aligned_teacher')
        self.assertTrue(updated)
        for x,y in zip(b,want): self.assertAlmostEqual(x,y,places=14)
        self.assertAlmostEqual(score_teacher(q,valid,lp), -sum(x*math.log(y/6.) for x,y in zip(q,r)))
        self.assertEqual(train_update(r,valid,Z,q,control='fixed'),(Z,False))
        self.assertEqual(train_update(r,valid,Z,q,control='zero'),(Z,False))
        other,_ = train_update(r,valid,Z,q,control='permuted_teacher')
        self.assertNotEqual(b,other)
        for x,y in zip(other,tuple(ETA*(x-y/6.) for x,y in zip((q[1],q[2],q[0]),r))):
            self.assertAlmostEqual(x,y,places=14)
        clipped,_ = train_update(r,valid,(2.,-2.,-2.),(1.,0.,0.),control='aligned_teacher')
        self.assertEqual(clipped[0],2.)

    def test_isolated_causality(self):
        rates,valid = (1.,2.,3.),(True,True,True)
        before = predict(rates,valid,Z)
        a,_ = train_update(rates,valid,Z,(1.,0.,0.),control='aligned_teacher')
        b,_ = train_update(rates,valid,Z,(0.,1.,0.),control='aligned_teacher')
        self.assertEqual(before,predict(rates,valid,Z))
        self.assertNotEqual(predict(rates,valid,a),predict(rates,valid,b))

    def test_missing_support_is_not_fabricated(self):
        p,lp = predict((3.,0.,0.),(True,True,False),Z)
        self.assertEqual(p,(1.,0.,0.))
        self.assertIsNone(score_teacher((0.5,0.5,0.),(True,True,False),lp))
        self.assertEqual(score_teacher((1.,0.,0.),(True,True,False),lp),0.)
        self.assertEqual(train_update((3.,0.,0.),(True,True,False),Z,(1.,0.,0.),control='aligned_teacher'),(Z,False))
        self.assertEqual(predict(Z,(False,False,False),Z),(None,(None,None,None)))
        with self.assertRaises(ValueError): predict((1.,1.,0.),(True,False,False),Z)
        with self.assertRaises(ValueError): predict((float('nan'),0.,0.),(True,False,False),Z)
        with self.assertRaises(ValueError): score_teacher((1.,0.,1.),(True,True,False),lp)


    def test_positive_support_underflow_denied(self):
        tiny = float.fromhex('0x0.0000000000001p-1022')
        huge = float.fromhex('0x1.fffffffffffffp+1023')
        with self.assertRaises(ArithmeticError):
            predict((tiny,huge,0.),(True,True,False),Z)

    def test_frozen_decision_accounting(self):
        good = (1.,1.,0.5,0.75)
        missing = (None,)*4
        a = _decision((good,)*4+(missing,),2,True)
        self.assertEqual((a['status'],a['eval_windows'],a['scored'],a['coverage'],a['mean_ce']),
                         ('MANUFACTURED_READOUT_WITNESS',5,4,0.8,good))
        self.assertEqual(_decision((good,)*4+(missing,)*2,2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision((good,)*3,2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision((good,)*4,1,True)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision((good,)*4,2,False)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision(((1.,1.,1.,0.75),)*4,2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision(((1.,1.,0.74995,0.75),)*4,2,True)['status'],'INCONCLUSIVE')
        self.assertEqual(_decision(((1.,1.,0.7498,0.75),)*4,2,True)['status'],'MANUFACTURED_READOUT_WITNESS')
        self.assertEqual(_decision((missing,)*4,2,True)['mean_ce'],None)
        with self.assertRaises(ValueError): _decision(((1.,1.,None,0.75),),2,True)


class ManufacturedReplay(unittest.TestCase):
    def setUp(self):
        cfg,self.ann,inputs,_ = _fixture()
        self.spec = FixedReplaySpec(cfg,_SOURCE,_WINDOW_STEPS,_OFFSET_PA,_GAIN_PA)
        self.inputs = (inputs[0],inputs[1],torch.tensor([[1.,2.]],dtype=torch.float64))
        values = tuple(torch.zeros((128,1,2),dtype=torch.float64) for _ in range(3))
        lanes = tuple(LeftLane(name,17+i,'b'*64,bytes(t.view(torch.uint8).reshape(-1).tolist()))
                      for i,(name,t) in enumerate(zip(('screen','camera','audio'),values)))
        bank = LeftBank(_SOURCE,'eta_left_pA','pA','torch.float64',1.,0,(128,1,2),lanes,'')
        self.bank = replace(bank,seal_sha256=seal_fixture_bank(bank))
        self.sid = 'shadow:phase2-manufactured'
        self.snapshots = tuple(self.snap(i+1) for i in range(6))
        self.schedule = tuple(('TRAIN' if i<2 else 'EVAL',snapshot_seal(s)) for i,s in enumerate(self.snapshots))
        self.seal = schedule_seal(self.schedule)

    def snap(self,index,inputs=None):
        inp = self.inputs if inputs is None else inputs
        obs = tuple(None if v is None else Observation(lane,index,index*100,lane+'-enc','1')
                    for lane,v in zip(('screen','camera','audio'),inp))
        return ReplaySnapshot(inp,obs,'a'*64)

    def run_step(self,s,prior=None,schedule=None):
        schedule = self.schedule if schedule is None else schedule
        return step(s,self.ann,self.spec,self.bank,expected_bank_sha256=self.bank.seal_sha256,
                    schedule=schedule,expected_schedule_sha256=schedule_seal(schedule),
                    shadow_session_id=self.sid,prior=prior)

    def report(self,state):
        return summarize(state,self.schedule,expected_schedule_sha256=self.seal,
            thalamus=self.ann,spec=self.spec,bank=self.bank,expected_bank_sha256=self.bank.seal_sha256,
            shadow_session_id=self.sid,contract_sha256='a'*64)

    def test_eval_never_calls_learner_and_summary_rechecks_native(self):
        _,prior = self.run_step(self.snapshots[0])
        _,prior = self.run_step(self.snapshots[1],prior)
        with patch('evaluation.thalamic_temporal_transfer.train_update',side_effect=AssertionError('EVAL leak')):
            for snap in self.snapshots[2:]:
                row,prior = self.run_step(snap,prior)
                self.assertEqual(row.gains_before,row.gains_after)
                self.assertFalse(any(row.updates))
        self.assertEqual(self.report(prior)['eval_windows'],4)
        prior.native.states[2].native.channels[0].neuron.neuron.voltage_mV.add_(0.25)
        with self.assertRaises(ValueError): self.report(prior)

    def test_step_rejects_mutated_native_before_simulation(self):
        _,prior = self.run_step(self.snapshots[0])
        prior.native.states[2].native.channels[0].neuron.neuron.voltage_mV.add_(0.25)
        with patch('evaluation.thalamic_temporal_transfer.compare_sealed_left_arms',side_effect=AssertionError('ran simulation')):
            with self.assertRaises(ValueError): self.run_step(self.snapshots[1],prior)

    def test_full_and_split_resume(self):
        before = {k:v.detach().clone() for k,v in self.ann.state_dict().items()}
        rng = torch.random.get_rng_state().clone()
        states = []
        prior = None
        for snap in self.snapshots:
            row,prior = self.run_step(snap,prior); states.append(prior)
            self.assertEqual(row.weights[0],row.weights[1])
            if row.phase=='EVAL':
                self.assertEqual(row.gains_before,row.gains_after)
                self.assertFalse(any(row.updates))
        original = prior
        prior = states[1]
        for snap in self.snapshots[2:]:
            row,prior = self.run_step(snap,prior)
        self.assertEqual(original.state_sha256,prior.state_sha256)
        self.assertEqual(original.native.joint_sha256,prior.native.joint_sha256)
        self.assertEqual(original.rows,prior.rows)
        report = self.report(prior)
        self.assertIn(report['status'],('MANUFACTURED_READOUT_WITNESS','INCONCLUSIVE'))
        self.assertEqual(report['eval_windows'],4)
        self.assertEqual(report['coverage'],report['scored']/4)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        for k,v in self.ann.state_dict().items(): self.assertTrue(torch.equal(v,before[k]))

    def test_changed_checkpoint_and_schedule_denied(self):
        _,prior = self.run_step(self.snapshots[0])
        with self.assertRaises(ValueError): self.run_step(self.snapshots[1],replace(prior,index=2))
        with self.assertRaises(ValueError): self.run_step(self.snapshots[1],replace(prior,gains=((1.,0.,0.),)*4))
        with self.assertRaises(ValueError): self.run_step(self.snapshots[0],prior)
        with self.assertRaises(ValueError): self.run_step(self.snapshots[1],replace(prior,state_sha256='0'*64))
        bad = self.schedule[:1]+(('EVAL',self.schedule[1][1]),)+self.schedule[2:]
        with self.assertRaises(ValueError): self.run_step(self.snapshots[1],prior,bad)
        with self.assertRaises(ValueError): self.report(prior)

    def test_future_snapshot_does_not_change_prefix_outputs(self):
        other = self.snap(6,(self.inputs[0]*2,self.inputs[1],self.inputs[2]))
        schedule = self.schedule[:-1]+(('EVAL',snapshot_seal(other)),)
        row,a = self.run_step(self.snapshots[0])
        alt,b = self.run_step(self.snapshots[0],schedule=schedule)
        self.assertEqual(row,alt)
        self.assertNotEqual(a.state_sha256,b.state_sha256) # whole schedule binding differs

    def _native(self,snapshot,prior=None):
        return compare_sealed_left_arms(snapshot,self.ann,self.spec,self.bank,
            expected_bank_sha256=self.bank.seal_sha256,shadow_session_id=self.sid,prior=prior)

    def test_same_suffix_temporal_witness(self):
        _,a = self._native(self.snap(1))
        _,b = self._native(self.snap(1,(self.inputs[0]*10,self.inputs[1],self.inputs[2])))
        suffix = self.snap(2)
        def run(left,right):
            return temporal_suffix_witness(suffix,self.ann,self.spec,self.bank,
                expected_bank_sha256=self.bank.seal_sha256,shadow_session_id=self.sid,
                left_before=left,right_before=right)
        result = run(a,b)
        self.assertIn(result,('MANUFACTURED_TEMPORAL_WITNESS','INCONCLUSIVE'))
        with patch('evaluation.thalamic_temporal_transfer.compare_sealed_left_arms',side_effect=AssertionError('ran same state')):
            self.assertEqual(run(a,a),'INCONCLUSIVE')
        b.states[2].native.channels[0].neuron.neuron.voltage_mV.add_(0.25)
        with patch('evaluation.thalamic_temporal_transfer.compare_sealed_left_arms',side_effect=AssertionError('ran mutated state')):
            with self.assertRaises(ValueError): run(a,b)

if __name__ == '__main__': unittest.main()
