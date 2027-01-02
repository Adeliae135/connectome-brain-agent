from copy import deepcopy
from dataclasses import replace
import struct,unittest
import torch
import evaluation.receipt_bound_temporal_order_association as s
from core.execution.receipt_bound_learning import initial_native,native_id,restored_native,CIRCUIT
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit

class TestTemporalContract(unittest.TestCase):
    def test_equal_energy_order_and_no_teacher_current(self):
        self.assertEqual(s.TRAIN,(0,1,0,1,1,0,1,0));self.assertEqual(s.WINDOW,8);self.assertEqual(s.N,7);self.assertEqual(s.TRAIN_WINDOWS,32)
        for amp in s.AMPLITUDES+(5000.,):
            for cue in (0,1):
                literal=[0.]*56;literal[cue]=amp;literal[14+(1-cue)]=amp
                x=s.drive('cue',cue,amp);self.assertEqual(bytes(x.view(torch.uint8).reshape(-1).tolist()),struct.pack('<56f',*literal));self.assertEqual(float(x.sum()),2*amp);self.assertFalse(bool(x[:,:,2:].any()))
            p=s.drive('probe',0,amp);expected=[0.]*56;expected[4*7+4]=5000.
            self.assertEqual(bytes(p.view(torch.uint8).reshape(-1).tolist()),struct.pack('<56f',*expected));self.assertEqual(s._current_id(p),s._current_id(s.drive('probe',1,amp)))
        self.assertFalse(bool(s.drive('cue',None,4500.).any()));self.assertFalse(bool(s.drive('reward',0,5000.).any()))
        with self.assertRaises(ValueError):s.drive('cue',True,5000.)
    @torch.no_grad()
    def test_native_known_emission_arrival_ring_wrap(self):
        c=replace(s.config(),plasticity_parameters=None);sim=PreparedFixedCircuit(c,recheck_configuration=True)
        x=torch.zeros((20,1,s.N),dtype=torch.float32,device='cpu');x[0,0,0]=5000.;x[2,0,1]=5000.
        result=sim.simulate(x);sp=result.spikes;exc=result.excitatory_current_pA
        self.assertTrue(bool(sp[0,0,0]));self.assertTrue(bool(sp[2,0,1]));self.assertFalse(bool(sp[:2,0,1].any()))
        self.assertFalse(bool(exc[:16,0,2].any()));self.assertGreater(float(exc[16,0,2]),0.)
        self.assertFalse(bool(exc[:18,0,3].any()));self.assertGreater(float(exc[18,0,3]),0.);self.assertEqual(result.final_state.neuron.logical_step,20)
    def test_earliest_not_count_and_relay_emitted_spikes(self):
        p=torch.zeros((8,1,7),dtype=torch.bool);p[2,0,5]=True;p[4:7,0,6]=True;p[1,0,3]=True;p[3,0,2]=True
        self.assertEqual(s.decode(p),(0,(1,3),(2,4)));self.assertEqual(s.decode_pair(p,(2,3)),(1,(1,1),(3,1)))
        self.assertEqual(s.reward_for(0,0,'aligned'),1.);self.assertEqual(s.reward_for(0,0,'shuffled'),-1.);self.assertEqual(s.reward_for(0,0,'zero'),0.)
        p[2,0,6]=True;self.assertIsNone(s.decode(p)[0]);self.assertEqual(s.reward_for(None,0,'aligned'),0.)
        p[:,:,5:]=False;self.assertEqual(s.decode(p),(None,(0,0),(None,None)));p[7,0,6]=True;self.assertEqual(s.decode(p),(1,(0,1),(None,7)))
    def test_actor_scope_token_and_abort(self):
        c=s.config();a=s.FixtureActor(c,'aligned')
        with self.assertRaises(ValueError):a.open('f'*64,a.expected_anchor,a.genesis_record)
        anchor,_=a.open(a.scope,a.expected_anchor,a.genesis_record);x,e,o,token=a.apply();self.assertIsNone(o);self.assertEqual(e['step'],0)
        self.assertFalse(a.admit(a.scope,object(),anchor,a.request));self.assertTrue(a.admit(a.scope,token,anchor,a.request));self.assertFalse(a.admit(a.scope,token,anchor,a.request))
        with self.assertRaises(ValueError):a.observe_committed({})
        self.assertTrue(a.abort(a.scope,a.request));self.assertTrue(a.abort(a.scope,a.request));status,after,_=a.resolve(a.scope,a.request);self.assertEqual((status,after),('ABORTED',anchor))

class TestFreshAndDecision(unittest.TestCase):
    def test_weight_only_restore_and_invalid_history_bounds(self):
        c=s.config();g=initial_native(c);gh=native_id(g,c,0);w=s._weights(g).clone();w[0,2]=9.
        fresh,h=s._fresh_from_weights(c,w);self.assertNotEqual(h,gh);self.assertEqual(s._physical(fresh),s._physical(g));state,_=restored_native(fresh,c,0)
        self.assertEqual(float(state.plasticity.weights_nS[0,2]),9.);self.assertFalse(bool(state.plasticity.eligibility.any()));self.assertFalse(bool(state.plasticity.spike_history.any()))
        proof=deepcopy(fresh);proof[CIRCUIT]['plasticity']['weights_nS']=s._weights(g).clone();self.assertEqual(native_id(proof,c,0),gh)
        w[0,2]=10.;self.assertEqual(float(s._weights(fresh)[0,2]),9.);self.assertEqual(native_id(g,c,0),gh)
        for edge,bad in ((0,21.),(8,3.),(0,float('nan'))):
            w=s._weights(g).clone();w[0,edge]=bad
            with self.assertRaises(ValueError):s._fresh_from_weights(c,w)
        sec=initial_native(c);sec[CIRCUIT]['plasticity']['spike_history'][0,0,0]=True
        with self.assertRaises(ValueError):restored_native(sec,c,0)
    @staticmethod
    def records(correct,relay_correct):
        out=[]
        for amp,cue in s.EVAL:
            p=cue if correct else None;rp=cue if relay_correct else None
            first=(0,2) if p==0 else (2,0) if p==1 else (None,None);rf=(0,2) if rp==0 else (2,0) if rp==1 else (None,None)
            out.append({'amplitude':amp,'cue':cue,'prediction':p,'counts':(1,1) if p is not None else (0,0),'first':first,'relay_prediction':rp,'relay_counts':(1,1) if rp is not None else (0,0),'relay_first':rf})
        return tuple(out)
    def test_exact_roster_two_independent_relay_gates_and_pathway_change(self):
        r=self.records(True,True);good=s.score_trials(r);rg=s.score_trials(r,relay=True);bad=s.score_trials(self.records(False,False))
        self.assertEqual((good['correct'],good['denominator'],good['matched_correct_pairs']),(8,8,4));self.assertEqual(good['per_cue_correct'],(4,4));self.assertEqual((bad['abstain'],bad['zero_count']),(8,8))
        bad_record=list(r);bad_record[0]={**bad_record[0],'first':(1,1)}
        with self.assertRaises(ValueError):s.score_trials(tuple(bad_record))
        c=s.config();w=s._weights(initial_native(c));changed=w.clone();changed[0,2]+=1.
        weights={'fixed':w,'zero':w,'aligned':changed,'shuffled':w};edges={a:s.edge_report(w,x) for a,x in weights.items()};metrics={'fixed':bad,'zero':bad,'aligned':good,'shuffled':bad};relay={'fixed':rg,'zero':rg,'aligned':rg,'shuffled':rg}
        self.assertEqual(s.decision(metrics,relay,edges,weights),('MANUFACTURED_TEMPORAL_ORDER_WEIGHT_VECTOR_ASSOCIATION_WITNESS',True))
        self.assertEqual(s.decision(metrics,{**relay,'fixed':bad},edges,weights),('INCONCLUSIVE',False));self.assertEqual(s.decision(metrics,{**relay,'zero':bad},edges,weights),('INCONCLUSIVE',False))
        self.assertEqual(s.decision(metrics,{**relay,'zero':{**rg,'matched_correct_pairs':1}},edges,weights),('INCONCLUSIVE',False))
        self.assertEqual(s.decision({**metrics,'shuffled':good},relay,edges,weights),('INCONCLUSIVE',True))
        probe=w.clone();probe[0,6]+=1.;weights['aligned']=probe;edges['aligned']=s.edge_report(w,probe);self.assertEqual(s.decision(metrics,relay,edges,weights),('INCONCLUSIVE',True))
        self.assertEqual(tuple(x['kind'] for x in s.edge_report(w,w)),('cue_to_relay','cue_to_relay','relay_to_out','relay_to_out','relay_to_out','relay_to_out','probe','probe','inhibitory','inhibitory'))
        inh=w.clone();inh[0,8]+=1.
        with self.assertRaises(ValueError):s.edge_report(w,inh)

if __name__=='__main__':unittest.main()
