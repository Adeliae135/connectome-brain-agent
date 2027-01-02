import unittest
import torch
from evaluation import receipt_bound_temporal_order_readout_capacity as s
from evaluation import receipt_bound_temporal_order_association as prior


class TestCapacityContract(unittest.TestCase):
    def test_graph_only_readout_changes_and_totals(self):
        for arm in s.ARMS:
            edges=s.edge_rows(arm);r=s.ROWS[arm]
            self.assertEqual((r[0]+r[1],r[2]+r[3],r[0]+r[2],r[1]+r[3],sum(r)),(14.,14.,16.,12.,28.))
            self.assertEqual(tuple(e[2] for e in edges[2:6]),r)
            for i,(e,old) in enumerate(zip(edges,s.BASE_EDGES)):
                self.assertEqual(e[:2]+e[3:],old[:2]+old[3:])
                if i not in range(2,6):self.assertEqual(e,old)
            c=s.config(arm);self.assertIsNone(c.plasticity_parameters);self.assertIsNone(c.excitatory_budget_nS)
            self.assertEqual(tuple(c.connectivity.weights_nS.tolist()),tuple(e[2] for e in edges))
        self.assertEqual(len(set(s.config(a).fingerprint() for a in s.ARMS)),3)
        self.assertEqual(len(set(s.weight_id(s.config(a)) for a in s.ARMS)),3)
        with self.assertRaises(ValueError):s.edge_rows('aligned')

    def test_literal_current_roster_and_no_label_injection(self):
        s.check_source_contract();self.assertEqual(len(s.ROSTER),8);self.assertEqual(3*(len(s.ROSTER)+1)*len(s.ROLES),81)
        for amp,cue in s.ROSTER:
            for kind in s.ROLES:
                expect=torch.zeros((8,1,7),dtype=torch.float32)
                if kind=='cue':expect[0,0,cue]=amp;expect[2,0,1-cue]=amp
                if kind=='probe':expect[4,0,4]=5000.
                x=prior.drive(kind,cue,amp);self.assertTrue(torch.equal(x,expect));self.assertFalse(bool(x[:,:,2:4].any() or x[:,:,5:].any()))
        for kind in s.ROLES:
            x=prior.drive(kind,None,4500.);self.assertFalse(bool(x[:,:,:4].any() or x[:,:,5:].any()))

    def test_decoder_first_not_count_and_exact_tie(self):
        p=torch.zeros((8,1,7),dtype=torch.bool);p[2,0,5]=True;p[3:6,0,6]=True
        self.assertEqual(s.decode_pair(p,(5,6)),(0,(1,3),(2,3)))
        p[2,0,6]=True;self.assertEqual(s.decode_pair(p,(5,6)),(None,(1,4),(2,2)))
        p.zero_();self.assertEqual(s.decode_pair(p,(5,6)),(None,(0,0),(None,None)))
        with self.assertRaises(ValueError):s.first_prediction((True,1))

    @staticmethod
    def records(mode):
        def triple(p):
            return (None,(0,0),(None,None)) if p is None else (0,(1,0),(2,None)) if p==0 else (1,(0,1),(None,2))
        out=[]
        for amp,cue in s.ROSTER:
            p=cue if mode=='identity' else 1-cue if mode=='reverse' else None
            p,c,f=triple(p);rp,rc,rf=triple(cue)
            out.append({'amplitude':amp,'cue':cue,'prediction':p,'counts':c,'first':f,'relay_prediction':rp,'relay_counts':rc,'relay_first':rf})
        return tuple(out)

    def test_identity_reverse_scoring_and_pairs(self):
        ident=self.records('identity');reverse=self.records('reverse');silent=self.records('silent')
        self.assertEqual((s.score(ident)['correct'],s.score(ident)['matched_correct_pairs']),(8,4))
        self.assertEqual((s.score(reverse,reverse=True)['correct'],s.score(reverse,reverse=True)['matched_correct_pairs']),(8,4))
        self.assertEqual((s.score(reverse)['correct'],s.score(reverse)['matched_correct_pairs']),(0,0))
        self.assertEqual((s.score(silent)['abstain'],s.score(silent)['zero_count']),(8,8))
        self.assertEqual(s.score(reverse,relay=True)['matched_correct_pairs'],4)

    def test_scoring_rejects_mutation_and_wrong_roster(self):
        rows=self.records('identity')
        with self.assertRaises(ValueError):s.score(rows[::-1])
        bad=dict(rows[0],counts=(0,0));bad_rows=(bad,)+rows[1:]
        with self.assertRaises(ValueError):s.score(bad_rows)
        with self.assertRaises(ValueError):s.score(rows,relay=True,reverse=True)

    def test_capacity_gate_and_no_cue_are_scientific(self):
        silent=s.score(self.records('silent'));good=s.score(self.records('identity'));rev=s.score(self.records('reverse'),reverse=True)
        relays={a:good for a in s.ARMS};no_cue={a:True for a in s.ARMS}
        self.assertEqual(s.decision(silent,silent,good,rev,relays,no_cue)[0],'MANUFACTURED_FIXED_READOUT_CAPACITY_WITNESS')
        self.assertEqual(s.decision(good,silent,good,rev,relays,no_cue)[0],'INCONCLUSIVE')
        self.assertEqual(s.decision(silent,silent,good,silent,relays,no_cue)[0],'INCONCLUSIVE')
        self.assertEqual(s.decision(silent,silent,good,rev,{**relays,'crossed':silent},no_cue)[0],'INCONCLUSIVE')
        self.assertEqual(s.decision(silent,silent,good,rev,relays,{**no_cue,'reverse':False})[0],'INCONCLUSIVE')


if __name__=='__main__':unittest.main()
