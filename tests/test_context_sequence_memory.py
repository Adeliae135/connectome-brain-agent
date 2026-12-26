import copy,json
import unittest
from core.context_sequence_memory import ContextSequenceConfig,ContextSequenceMemory

A,B,C,X,Y,Z=(0,1),(2,3),(4,5),(6,7),(8,9),(10,11)
def model(depth=2,cap=4096):
    return ContextSequenceMemory(ContextSequenceConfig(64,depth,4,cap,2,.6))
def episode(m,s,patterns,learn=True):
    s=m.begin_episode(s);obs=[]
    for p in patterns:
        s,o=m.observe(p,s,step_index=s.step+1,learn=learn);obs.append(o)
    return s,obs

def trained(m):
    s=m.initial_state()
    for _ in range(8):
        for seq in ((A,B,X),(C,B,Y)):
            s,_=episode(m,s,seq)
    return s

class ContextSequenceTests(unittest.TestCase):
    def test_ambiguity_first_order_vs_context_no_test_training(self):
        a,b=model(1),model(2);s,t=trained(a),trained(b);r=t.rows
        for seq in ((A,B,X),(C,B,Y))*8:
            s,o=episode(a,s,seq,False);assert not o[-1].prediction.accepted
            t,o=episode(b,t,seq,False)
            assert o[-1].prediction.accepted and o[-1].prediction.outcomes==((seq[-1],1.),)
            assert o[-1].residual==()
        assert t.rows==r

    def test_prediction_error_before_learning_and_unknown_abstention(self):
        m=model();s=trained(m);old=s
        s,o=episode(m,s,(A,B,Y),False)
        assert o[-1].prediction.outcomes==((X,1.),)
        assert o[-1].residual==((6,-1.),(7,-1.),(8,1.),(9,1.))
        assert old.rows==s.rows
        _,o=episode(m,s,(Z,B,X),False)
        assert not o[-1].prediction.accepted and o[-1].residual is None

    def test_restore_isolation_capacity_and_validation(self):
        m=model();s=trained(m);p=m.to_sections(s)
        assert m.from_sections(json.loads(json.dumps(p)))==s
        a,o=episode(m,s,(C,B,Y),False)
        b,u=episode(m,m.from_sections(p),(C,B,Y),False)
        assert a==b and o==u
        assert m.initial_state().rows==() and s==m.from_sections(p)
        bad=copy.deepcopy(p);bad["context_sequence_memory"]["rows"][0][2]=10**10
        with self.assertRaises(ValueError):m.from_sections(bad)
        with self.assertRaises(ValueError):model(1).from_sections(p)
        k=model(cap=1);t,_=episode(k,k.initial_state(),(A,B,X))
        u=k.begin_episode(t)
        for pat in (C,B):u,_=k.observe(pat,u,step_index=u.step+1)
        old=u
        with self.assertRaisesRegex(ValueError,"capacity"):k.observe(Y,u,step_index=u.step+1)
        assert u==old
        with self.assertRaises(ValueError):m.observe((3,3),s,step_index=s.step+1)
        with self.assertRaises(ValueError):m.observe(A,s,step_index=s.step+2)

    def test_frozen_held_out_shared_cue_metrics(self):
        from evaluation.context_sequence_memory_benchmark import run
        a=run()
        assert a["test_episodes"]==128
        assert a["rows"]["1"]["forced_top1_accuracy"]==1/16
        assert a["rows"]["1"]["coverage"]==0
        assert a["rows"]["2"]["forced_top1_accuracy"]==a["rows"]["2"]["coverage"]==1
        assert a["rows"]["2"]["multiclass_brier"]==0
        assert a["rows"]["1"]["multiclass_brier"]==15/16
