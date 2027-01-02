from copy import deepcopy
import hashlib
import struct
import unittest
import torch
import evaluation.receipt_bound_temporal_association as s
from core.execution.receipt_bound_learning import initial_native,native_id,restored_native,CIRCUIT

class TestFixtureContract(unittest.TestCase):
    def test_fixed_literal_drive_and_no_output_injection(self):
        h=hashlib.sha256()
        for cue in (0,1,1,0,1,0,0,1):
            for phase in range(4):
                literal=[0.]*20
                if phase==0:literal[cue]=5000.
                if phase==2:literal[2]=5000.
                expected=struct.pack('<20f',*literal)
                x=s.drive(('cue','delay','probe','reward')[phase],cue,5000.)
                actual=bytes(x.view(torch.uint8).reshape(-1).tolist())
                self.assertEqual(actual,expected);self.assertFalse(bool(x[:,:,3:].any()));h.update(expected)
        self.assertEqual(len(s.TRAIN),8);self.assertEqual(s.TRAIN_WINDOWS,32)
        self.assertEqual(s.EVAL,((4000.,0),(4000.,1),(4250.,0),(4250.,1),(4500.,0),(4500.,1),(4750.,0),(4750.,1)))
        for amp in s.AMPLITUDES:
            self.assertEqual(s._current_id(s.drive('probe',0,amp)),s._current_id(s.drive('probe',1,amp)))
        with self.assertRaises(ValueError):s.drive('cue',True,5000.)

    def test_rewards_and_abstention_are_not_encoder_inputs(self):
        x=s._current_id(s.drive('probe',0,5000.))
        p=torch.zeros((4,1,5),dtype=torch.bool);p[0,0,3]=True
        pred,counts=s.decode(p);self.assertEqual((pred,counts),(0,(1,0)))
        self.assertEqual(s.reward_for(pred,0,'aligned'),1.)
        self.assertEqual(s.reward_for(pred,0,'shuffled'),-1.)
        self.assertEqual(s.reward_for(pred,0,'zero'),0.)
        p[1,0,4]=True;self.assertIsNone(s.decode(p)[0]);self.assertEqual(s.reward_for(None,0,'aligned'),0.)
        self.assertEqual(s._current_id(s.drive('probe',0,5000.)),x)

    def test_actor_requires_exact_genesis_and_one_use_token(self):
        c=s.config();a=s.FixtureActor(c,'aligned')
        with self.assertRaises(ValueError):a.open('f'*64,a.expected_anchor,a.genesis_record)
        anchor,record=a.open(a.scope,a.expected_anchor,a.genesis_record)
        x,e,o,token=a.apply();self.assertIsNone(o);self.assertEqual(e['seq'],0)
        self.assertFalse(a.admit(a.scope,object(),anchor,a.request))
        self.assertTrue(a.admit(a.scope,token,anchor,a.request));self.assertFalse(a.admit(a.scope,token,anchor,a.request))
        with self.assertRaises(ValueError):a.observe_committed({})
        self.assertTrue(a.abort(a.scope,a.request));self.assertTrue(a.abort(a.scope,a.request))
        status,after,_=a.resolve(a.scope,a.request);self.assertEqual((status,after),('ABORTED',anchor))

class TestFreshSerializer(unittest.TestCase):
    def test_weight_only_nonweight_genesis_and_noalias(self):
        c=s.config();genesis=initial_native(c);before=native_id(genesis,c,0)
        w=s._weights(genesis).clone();w[0,0]=11.
        fresh,h=s._fresh_from_weights(c,w);self.assertNotEqual(h,before)
        self.assertEqual(s._physical(fresh),s._physical(genesis))
        restored,_=restored_native(fresh,c,0)
        self.assertEqual(restored.neuron.logical_step,0)
        self.assertEqual(float(restored.plasticity.weights_nS[0,0]),11.)
        self.assertFalse(bool(restored.plasticity.eligibility.any()));self.assertFalse(bool(restored.plasticity.spike_history.any()))
        proof=deepcopy(fresh);proof[CIRCUIT]['plasticity']['weights_nS']=s._weights(genesis).clone()
        self.assertEqual(native_id(proof,c,0),before)
        w[0,0]=12.;self.assertEqual(float(s._weights(fresh)[0,0]),11.)
        self.assertEqual(native_id(genesis,c,0),before)
        other,h2=s.fresh_weight_only(c);self.assertEqual(h2,before)
        self.assertEqual(s._weight_id(s._weights(other)),s._weight_id(s._weights(genesis)))

    def test_invalid_weights_and_future_history_refused(self):
        c=s.config();original=s._weights(initial_native(c))
        for edge,bad in ((0,21.),(6,3.),(0,float('nan'))):
            w=original.clone();w[0,edge]=bad
            with self.assertRaises(ValueError):s._fresh_from_weights(c,w)
        sec=initial_native(c);sec[CIRCUIT]['plasticity']['spike_history'][0,0,0]=True
        with self.assertRaises(ValueError):restored_native(sec,c,0)

class TestPureDecision(unittest.TestCase):
    @staticmethod
    def records(correct):
        return tuple({'amplitude':amp,'cue':cue,'prediction':cue if correct else None,
                      'counts':(1,0) if correct and cue==0 else (0,1) if correct else (0,0)} for amp,cue in s.EVAL)
    def test_exact_denominator_and_cue_pair(self):
        good=s.score_trials(self.records(True));bad=s.score_trials(self.records(False))
        self.assertEqual((good['correct'],good['denominator'],good['matched_correct_pairs']),(8,8,4))
        self.assertEqual(good['per_cue_correct'],(4,4));self.assertEqual(bad['abstain'],8);self.assertEqual(bad['zero_count'],8)
        c=s.config();w=s._weights(initial_native(c));changed=w.clone();changed[0,0]+=1.
        weights={'fixed':w,'zero':w,'aligned':changed,'shuffled':w}
        edges={a:s.edge_report(w,x) for a,x in weights.items()}
        metrics={'fixed':bad,'zero':bad,'aligned':good,'shuffled':bad}
        self.assertEqual(s.decision(metrics,edges,weights),'MANUFACTURED_WEIGHT_VECTOR_ASSOCIATION_WITNESS')
        self.assertEqual(s.decision({**metrics,'shuffled':good},edges,weights),'INCONCLUSIVE')
        probe_only=w.clone();probe_only[0,4]+=1.;weights['aligned']=probe_only;edges['aligned']=s.edge_report(w,probe_only)
        self.assertEqual(s.decision(metrics,edges,weights),'INCONCLUSIVE')
        bad_inhibition=w.clone();bad_inhibition[0,6]+=1.
        with self.assertRaises(ValueError):s.edge_report(w,bad_inhibition)

if __name__=='__main__':unittest.main()
