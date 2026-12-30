import ast,hashlib,unittest
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PLAN='evaluation/prepared_delay_max_cache_plan.py'
PLAN_SHA='6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e'
try: import torch
except ModuleNotFoundError as e:
    if e.name!='torch': raise
    torch=None
if torch is not None:
    from core.adaptive_dynamics import AdExParameters
    from core.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,HeterogeneousCircuitState,simulate_heterogeneous_circuit
    from core.sparse_connectivity import SparseConnectivity
    from core.delayed_pair_stdp import DelayedPairSTDP
    from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
    from core.synaptic_plasticity import PairSTDPParameters
    from core.eligibility_traces import ThreeFactorSTDPParameters
    from evaluation.prepared_delay_slot_mask_cpu import DelaySlotMaskLearningCPU,_SlotMaskPair,_verify_step
FIELDS=('voltage_mV','adaptation_pA','spikes','excitatory_current_pA','inhibitory_current_pA')
def blob(p):
    raw=(ROOT/p).read_bytes();return hashlib.sha1(b'blob '+str(len(raw)).encode('ascii')+b'\0'+raw).hexdigest()
class ManifestTests(unittest.TestCase):
    def test_literal_manifest_and_inputs(self):
        self.assertEqual(blob(PLAN),PLAN_SHA)
        tree=ast.parse((ROOT/PLAN).read_text(encoding='utf-8'))
        values=[s.value for s in tree.body if isinstance(s,ast.Assign) and len(s.targets)==1
                and isinstance(s.targets[0],ast.Name) and s.targets[0].id=='SOURCE_BLOBS']
        self.assertEqual(len(values),1);pins=ast.literal_eval(values[0]);self.assertEqual(len(pins),28)
        attrs=set((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines())
        self.assertIn(PLAN+' -text',attrs)
        for p,want in pins.items():
            with self.subTest(path=p):
                self.assertEqual(blob(p),want);self.assertIn(p+' -text',attrs)
def exact(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for k in a: exact(a[k],b[k])
    elif torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
        assert torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),b.detach().contiguous().reshape(-1).view(torch.uint8))
    else: assert type(a) is type(b) and a==b
def close(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for k in a: close(a[k],b[k])
    elif torch.is_tensor(a) and a.is_floating_point(): torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
    else: exact(a,b)
def graph(d):
    g=SparseConnectivity(torch.tensor([1,1,0,0]*d,dtype=torch.int64),torch.tensor([2,2,3,3]*d,dtype=torch.int64),
        torch.full((4*d,),.25,dtype=torch.float32),torch.tensor([False,False,True,True]*d,dtype=torch.bool),4,4)
    return g,tuple(i for i in range(1,d+1) for _ in range(4))
def fixture(mode,depth=4):
    g,delays=graph(depth);p=AdExParameters(capacitance_pF=100.,leak_conductance_nS=5.,adaptation_coupling_nS=0.,spike_adaptation_pA=0.)
    n=HeterogeneousAdExConfiguration(tuple(f'slot-{i}' for i in range(4)),(p,)*4)
    c=HeterogeneousCircuitConfiguration(n,g,delays,.2,substeps=2)
    x=torch.zeros((16,2,4),dtype=torch.float32);x[0,0,:3]=100000.;x[1,1,:3]=100000.;x[7,:,:2]=100000.
    s=torch.zeros_like(x,dtype=torch.bool);s[0,0,:3]=True;s[1,1,:3]=True;s[7,:,:2]=True
    if mode=='pair': return replace(c,plasticity_parameters=PairSTDPParameters(a_plus=.03,a_minus=.02,weight_max=1.)),x,None,s
    p=ThreeFactorSTDPParameters(a_plus=.03,a_minus=.02,tau_eligibility_ms=20.,weight_max=1.)
    r=torch.zeros((16,2),dtype=torch.float32);r[6]=1.;r[14]=1.
    return replace(c,plasticity_parameters=p,excitatory_budget_nS=.5*depth),x,r,s
def run(c,x,r,s=None): return c.simulate(x,modulator=r,initial_state=s)
@unittest.skipUnless(torch is not None,'Torch not installed; dynamic parity unmeasured')
class TinyParityTests(unittest.TestCase):
    def test_local_exact_all_depths(self):
        _verify_step();p=PairSTDPParameters(a_plus=.03,a_minus=.02,weight_max=1.)
        for d in (1,2,3,4):
            with self.subTest(depth=d):
                g,delays=graph(d);dt=torch.tensor(delays,dtype=torch.int64)
                if d==4:
                    for k in range(4): exact((k-dt).bitwise_and(3),(k-dt).remainder(4))
                a=DelayedPairSTDP(g,delays,p);b=_SlotMaskPair(g,delays,p);s=a.initial_state(2)
                ar=s.arrival_trace.clone();ar[0,0]=-0.;pt=s.post_trace.clone();pt[1,1]=-0.
                h=s.spike_history.transpose(1,2).contiguous().transpose(1,2);self.assertFalse(h.is_contiguous())
                s=replace(s,arrival_trace=ar,post_trace=pt,spike_history=h)
                for step in range(2*d+2):
                    e=torch.zeros((2,4),dtype=torch.bool);e[0,step%4]=True;e[1,(step+2)%4]=True
                    old=s.spike_history.clone();u=a._local_step(e,s,logical_step=step,dt_ms=.2);v=b._local_step(e,s,logical_step=step,dt_ms=.2)
                    for x,y in zip(u,v,strict=True): exact(x,y)
                    exact(s.spike_history,old);s1=a._pair_update(s,*u);s2=b._pair_update(s,*v)
                    for k in ('arrival_trace','post_trace','weights_nS','spike_history'): exact(getattr(s1,k),getattr(s2,k))
                    a.validate(s1,2,step+1);b.validate(s2,2,step+1);s=s1
    def test_full_checkpoint_parity(self):
        for mode in ('pair','competitive'):
            with self.subTest(mode=mode):
                cfg,x,r,expected=fixture(mode);a=PreparedLearningCircuit(cfg,projection_mode='fused_active_csr_i32');b=DelaySlotMaskLearningCPU(cfg)
                self.assertIs(b._learner.graph,b._config.connectivity);self.assertEqual(a.config_fingerprint,b.config_fingerprint)
                old=run(a,x,r);new=run(b,x,r);ref=simulate_heterogeneous_circuit(cfg,x,modulator=r)
                exact(old.spikes,expected);self.assertEqual(int(old.spikes.sum()),10)
                for k in FIELDS: exact(getattr(old,k),getattr(new,k));close(getattr(ref,k),getattr(new,k))
                final=old.final_state.to_sections(cfg);exact(final,new.final_state.to_sections(cfg));close(ref.final_state.to_sections(cfg),final)
                w=new.final_state.plasticity.weights_nS;inh=cfg.connectivity.is_inhibitory
                self.assertTrue(bool((w[:,~inh]<.25).all()));exact(w[:,inh],cfg.connectivity.weights_nS[inh].expand(2,-1))
                for c,d in ((a,b),(b,a)):
                    u,v=(None,None) if r is None else (r[:8],r[8:]);first=run(c,x[:8],u);sec=first.final_state.to_sections(cfg)
                    self.assertGreater(int(first.final_state.pending_excitatory_nS.count_nonzero()),0);self.assertGreater(int(first.final_state.pending_inhibitory_nS.count_nonzero()),0)
                    restored=HeterogeneousCircuitState.from_sections(sec,cfg,expected_logical_step=8);tail=run(d,x[8:],v,restored)
                    for k in FIELDS: exact(getattr(tail,k),getattr(old,k)[8:])
                    exact(tail.final_state.to_sections(cfg),final);exact(restored.to_sections(cfg),sec)
                badw=restored.plasticity.weights_nS.clone();badw[:,inh]=.375;before=badw.clone()
                bad=replace(restored,plasticity=replace(restored.plasticity,weights_nS=badw))
                for c in (a,b):
                    with self.assertRaisesRegex(ValueError,'inhibitory'): run(c,x[8:],v,bad)
                    exact(bad.plasticity.weights_nS,before)
                b._config.connectivity.weights_nS.data[0]=.5
                self.assertEqual(float(cfg.connectivity.weights_nS[0]),.25)
                with self.assertRaisesRegex(ValueError,'prepared static graph changed'): run(b,x,r)
    def test_five_delays_refused(self):
        cfg,_,_,_=fixture('pair',5)
        with self.assertRaisesRegex(ValueError,'bounded CPU FP32'): DelaySlotMaskLearningCPU(cfg)
if __name__=='__main__': unittest.main()
