import math
import unittest
from evaluation.joint_sweep_energy import Atom,Observation,JointForecast,SweepIdentity,WindowPlan,event_vector
KEY=SweepIdentity('fabricated_cell','fabricated_group',7)
def law(plan,rows):
    return JointForecast(plan,KEY,tuple(Atom(str(i),w,times) for i,(w,times) in enumerate(rows)))
def observation(plan,times): return Observation(plan,KEY,plan.edges_ms[-1],times)
class JointEnergyFixtures(unittest.TestCase):
    def test_deterministic_and_duplicate_support(self):
        plan=WindowPlan('synthetic',(0,10,20),2,True)
        t=(0.,10.,20.);obs=observation(plan,t)
        exact=law(plan,[(1.,t)])
        self.assertEqual(exact.score(obs)['joint_energy_score'],0.)
        miss=law(plan,[(1.,())])
        expected=math.dist(event_vector(plan,()),event_vector(plan,t))
        self.assertAlmostEqual(miss.score(obs)['joint_energy_score'],expected,places=14)
        duplicate=law(plan,[(.3,t),(.7,t)])
        self.assertEqual(duplicate.score(obs)['atom_count'],2)
        self.assertEqual(duplicate.score(obs)['joint_energy_score'],0.)
    def test_equal_marginals_but_different_coupling(self):
        plan=WindowPlan('synthetic_coupling',(0,10,20,30,40,50),1,True)
        p_times=((5.,15.,25.),(5.,35.,45.))
        q_times=((5.,15.,35.),(5.,25.,45.))
        p=law(plan,[(.5,t) for t in p_times]);q=law(plan,[(.5,t) for t in q_times])
        self.assertEqual(sorted(map(len,p_times)),sorted(map(len,q_times)))
        self.assertEqual(sorted(t[0] for t in p_times),sorted(t[0] for t in q_times))
        for j in range(5):
            self.assertEqual(sorted(event_vector(plan,t)[3*j:3*j+3] for t in p_times),
                             sorted(event_vector(plan,t)[3*j:3*j+3] for t in q_times))
        a=1.5/math.sqrt(15.)
        for t in p_times:
            y=observation(plan,t);ps=p.score(y);qs=q.score(y)
            self.assertAlmostEqual(ps['observation_distance'],a,places=14)
            self.assertAlmostEqual(ps['half_pair_distance'],.5*a,places=14)
            self.assertAlmostEqual(ps['joint_energy_score'],.5*a,places=14)
            self.assertAlmostEqual(qs['joint_energy_score'],(math.sqrt(2.)-.5)*a,places=14)
            self.assertLess(ps['joint_energy_score'],qs['joint_energy_score'])
        for t in q_times:
            self.assertLess(q.score(observation(plan,t))['joint_energy_score'],p.score(observation(plan,t))['joint_energy_score'])
    def test_window_boundary_and_silence_are_distinct(self):
        plan=WindowPlan('synthetic_edge',(0,10,20),2,True)
        scale=1/math.sqrt(2*(1+2*2))
        v=event_vector(plan,(0.,10.,20.))
        self.assertEqual(v,(.5*scale,scale,0.,0.,0.,scale,scale,0.,scale,scale))
        self.assertNotEqual(event_vector(plan,()),event_vector(plan,(0.,)))
        self.assertNotEqual(event_vector(plan,()),event_vector(plan,(20.,)))
        a=law(plan,[(1.,())]);self.assertGreater(a.score(observation(plan,(20.,)))['joint_energy_score'],0.)
        half=WindowPlan('synthetic_edge',(0,10,20),2,False)
        with self.assertRaises(ValueError):event_vector(half,(20.,))
        with self.assertRaises(ValueError):a.score(observation(half,()))
        self.assertEqual(WindowPlan('noise_scope',(0,27270),2,False).edges_ms[-1],27270.)
        self.assertEqual(WindowPlan('cap',(0,60000),2,False).edges_ms[-1],60000.)
        with self.assertRaises(ValueError):WindowPlan('cap',(0,60001),2,False)
        with self.assertRaises(ValueError):WindowPlan('invalid',(0,10),2,1)
    def test_plan_identity_observation_guards(self):
        plan=WindowPlan('synthetic',(0,10,20),2,True)
        q=law(plan,[(1.,())])
        bad=[Observation(plan,KEY,19.99,()),Observation(plan,KEY,float('nan'),()),
             Observation(plan,SweepIdentity(KEY.cell,KEY.group,8),20.,()),
             Observation(WindowPlan('other',(0,10,20),2,True),KEY,20.,()),
             Observation(WindowPlan('synthetic',(0,11,20),2,True),KEY,20.,()),
             Observation(WindowPlan('synthetic',(0,10,20),3,True),KEY,20.,())]
        for obs in bad:
            with self.assertRaises(ValueError):q.score(obs)
        for events in ((21.,),(-1.,),(5.,5.),(7.,4.),(1.,2.,3.),(True,),[1.]):
            with self.assertRaises(ValueError):q.score(Observation(plan,KEY,20.,events))
        for edges in ((1,10),(0,10,10),(0,float('inf')),(0,True)):
            with self.assertRaises(ValueError):WindowPlan('synthetic',edges,2,True)
    def test_atoms_cannot_be_dropped_or_repaired(self):
        plan=WindowPlan('synthetic',(0,10,20),2,True)
        bad=[(Atom('same',.5,()),Atom('same',.5,(1.,))),
             (Atom('x',.5,()),),
             (Atom('x',True,()),),
             (Atom('x',0.,()),Atom('y',1.,())),
             (Atom('x',float('nan'),()),),
             (Atom('ok',.5,()),Atom('overflow',.5,(1.,2.,3.))),
             (Atom('ok',.5,()),Atom('invalid',.5,(25.,)))]
        for atoms in bad:
            with self.assertRaises(ValueError):JointForecast(plan,KEY,atoms)
        q=law(plan,[(.5,()),(.5-4e-13,())])
        score=q.score(observation(plan,()))
        self.assertEqual(score['atom_count'],2)
        self.assertLess(score['supplied_mass'],1.)
        self.assertEqual(score['joint_energy_score'],0.)
if __name__=='__main__':unittest.main()
