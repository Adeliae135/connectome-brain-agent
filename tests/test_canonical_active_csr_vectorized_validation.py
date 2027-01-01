"""Prospective manufactured equivalence/guard tests; no task or benchmark."""
from __future__ import annotations

import random
import unittest
from unittest.mock import patch

import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.sparse_connectivity import SparseConnectivity
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.canonical_active_csr import CanonicalActiveCSRFixedCircuit
from core.execution.canonical_csr_layout import (
    validate_canonical_tile, validate_canonical_layout,
)
from core.execution.canonical_active_csr_vectorized_validation import (
    VectorizedCanonicalActiveCSRFixedCircuit, validate_canonical_tensor_tile,
)
from evaluation.fixed_cpu_storage_inventory import (
    fixed_cpu_inventory, summarize_named_tensors,
)


def tensor_tile(rows, sources, actual, flags, delays, key, E, previous=(-1,-1)):
    return validate_canonical_tensor_tile(
        torch.tensor(rows,dtype=torch.int64),
        torch.tensor(sources,dtype=torch.int64),
        torch.tensor(actual,dtype=torch.int64),
        torch.tensor(flags,dtype=torch.bool),
        delays,key,E,previous)


def fixture_groups(pre, flags, delays, n):
    # Independent ordinary Python projection partition; no production
    # preparation/validation implementation is used to derive this oracle.
    result=[]
    for key in sorted(set(zip(delays,flags,strict=True))):
        order=sorted((i for i in range(len(pre)) if (delays[i],flags[i])==key),
                     key=lambda i:(pre[i],i))
        counts=[0]*n
        for i in order:counts[pre[i]]+=1
        ptr=[0]
        for count in counts:ptr.append(ptr[-1]+count)
        result.append((key,order,ptr))
    return result


class TensorTileEquivalence(unittest.TestCase):
    def test_randomized_valid_layouts_arbitrary_source_order(self):
        # Independent reproducible pure fixtures, including empty graphs,
        # empty source intervals, interleaved delay/polarity and repeated
        # source IDs (canonical row IDs remain unique).
        rnd=random.Random(20270101)
        for trial in range(48):
            n=rnd.randrange(1,12);E=rnd.randrange(0,120)
            pre=tuple(rnd.randrange(n) for _ in range(E))
            flags=tuple(bool(rnd.randrange(2)) for _ in range(E))
            delays=tuple(rnd.randrange(1,5) for _ in range(E))
            groups=fixture_groups(pre,flags,delays,n)
            self.assertEqual(validate_canonical_layout(pre,flags,delays,n,groups),E)
            for key,order,ptr in groups:
                expected=[source for source,(a,b) in enumerate(zip(ptr[:-1],ptr[1:]))
                          for _ in range(a,b)]
                for width in (1,5,17,4096):
                    prior=(-1,-1)
                    for lo in range(0,len(order),width):
                        rows=order[lo:lo+width]
                        sources=expected[lo:lo+width]
                        actual=[pre[r] for r in rows];f=[flags[r] for r in rows]
                        oracle=validate_canonical_tile(rows,sources,actual,f,delays,key,E,prior)
                        self.assertEqual(tensor_tile(rows,sources,actual,f,delays,key,E,prior),oracle)
                        prior=oracle
        self.assertEqual(tensor_tile([],[],[],[],(),(1,False),0),(-1,-1))

    def test_exact_invalid_membership_and_order_matches_pure_oracle(self):
        valid=([0,1,2,3],[0,0,1,1],[0,0,1,1],[False]*4,(1,1,1,1),(1,False),4,(-1,-1))
        self.assertEqual(tensor_tile(*valid),validate_canonical_tile(*valid))
        bad=[
            ([0,1,2,4],*valid[1:]),
            ([-1,1,2,3],*valid[1:]),
            ([0,0,2,3],*valid[1:]),
            ([1,0,2,3],*valid[1:]),
            (valid[0],[0,1,0,1],[0,1,0,1],*valid[3:]),
            (valid[0],valid[1],[0,1,1,1],*valid[3:]),
            (*valid[:3],[False,True,False,False],*valid[4:]),
            (*valid[:4],(1,2,1,1),*valid[5:]),
            (*valid[:-1],(0,0)),
            (valid[0],[-1,0,1,1],[-1,0,1,1],*valid[3:]),
            (valid[0],valid[1],valid[2],valid[3][:-1],*valid[4:]),
        ]
        for i,args in enumerate(bad):
            with self.subTest(case=i):
                with self.assertRaises(ValueError):validate_canonical_tile(*args)
                with self.assertRaises(ValueError):tensor_tile(*args)

    def test_4096_tile_transition_and_singleton(self):
        E=4097;delays=(1,)*E;rows=list(range(4096));src=[0]*4096;flags=[False]*4096
        p=tensor_tile(rows,src,src,flags,delays,(1,False),E)
        self.assertEqual(p,validate_canonical_tile(rows,src,src,flags,delays,(1,False),E))
        self.assertEqual(p,(0,4095))
        self.assertEqual(tensor_tile([4096],[0],[0],[False],delays,(1,False),E,p),(0,4096))
        for row in (4095,4094):
            with self.assertRaises(ValueError):
                validate_canonical_tile([row],[0],[0],[False],delays,(1,False),E,p)
            with self.assertRaises(ValueError):
                tensor_tile([row],[0],[0],[False],delays,(1,False),E,p)
        self.assertEqual(tensor_tile([0],[1],[1],[False],delays,(1,False),E,p),(1,0))

    def test_explicit_admitted_tensor_domain(self):
        r=torch.tensor([0],dtype=torch.int64);f=torch.tensor([False],dtype=torch.bool)
        args=(r,r,r,f,(1,),(1,False),1)
        for changed in ((r.float(),*args[1:]),(*args[:3],f.int(),*args[4:]),
                        (r.reshape(1,1),*args[1:]),(*args[:4],[1],*args[5:])):
            with self.assertRaises(ValueError):validate_canonical_tensor_tile(*changed)
        huge=torch.zeros(4097,dtype=torch.int64)
        with self.assertRaises(ValueError):
            validate_canonical_tensor_tile(huge,huge,huge,torch.zeros_like(huge,dtype=torch.bool),
                                           (1,),(1,False),1)


def config_for(pre,post,weight,flags,delays,n):
    graph=SparseConnectivity(torch.tensor(pre,dtype=torch.int64),
                              torch.tensor(post,dtype=torch.int64),
                              torch.tensor(weight,dtype=torch.float32),
                              torch.tensor(flags,dtype=torch.bool),n,n)
    neurons=HeterogeneousAdExConfiguration(tuple("fabricated-"+str(i) for i in range(n)),
                                          (AdExParameters(),)*n)
    return HeterogeneousCircuitConfiguration(neurons,graph,tuple(delays),.2)


def tiny_config():
    # Unsorted canonical rows, duplicate pairs, signed zero, mixed delay
    # and polarity. Tiny fabricated engineering parameters, no human data.
    return config_for(
        [2,0,2,1,0,1,2,3,0,2,3,4,4,1],
        [3,1,3,2,1,0,3,0,3,0,0,2,1,4],
        [-0.,.25,1e-5,.6,0.,.9,.3,.2,.01,.1,.4,.11,.2,.12],
        [False,True,False,False,True,True,False,False,False,True,False,True,True,False],
        [2,1,2,1,1,2,2,1,2,1,1,2,1,2],5)


def drive():
    x=torch.full((8,2,5),350.,dtype=torch.float32)
    x[0,0,:3]=1e6;x[1,1,2:]=1e6;x[3,0,2:]=1e6
    return x


def engines(cfg):
    return (PreparedFixedCircuit(cfg,projection_mode="active_csr"),
            CanonicalActiveCSRFixedCircuit(cfg),
            VectorizedCanonicalActiveCSRFixedCircuit(cfg))


class FullEngineEquivalence(unittest.TestCase):
    fields=("voltage_mV","adaptation_pA","spikes",
            "excitatory_current_pA","inhibitory_current_pA")

    def eq_tensor(self,a,b):
        self.assertEqual(a.dtype,b.dtype);self.assertEqual(a.device,b.device)
        self.assertEqual(a.shape,b.shape);self.assertTrue(torch.equal(a,b))
        if a.is_floating_point():self.assertTrue(torch.equal(torch.signbit(a),torch.signbit(b)))

    def state_tensors(self,s):
        return (s.neuron.neuron.voltage_mV,s.neuron.neuron.adaptation_pA,
                s.synapse.excitatory_nS,s.synapse.inhibitory_nS,
                s.pending_excitatory_nS,s.pending_inhibitory_nS)

    def eq_state(self,a,b):
        self.assertEqual(a.config_fingerprint,b.config_fingerprint)
        self.assertEqual(a.neuron.config_fingerprint,b.neuron.config_fingerprint)
        self.assertEqual(a.neuron.neuron_ids,b.neuron.neuron_ids)
        self.assertEqual(a.neuron.logical_step,b.neuron.logical_step)
        self.assertIsNone(a.plasticity);self.assertIsNone(b.plasticity)
        for x,y in zip(self.state_tensors(a),self.state_tensors(b)):self.eq_tensor(x,y)

    def eq_trace(self,a,b):
        for k in self.fields:self.eq_tensor(getattr(a,k),getattr(b,k))
        self.eq_state(a.final_state,b.final_state)

    def test_full_bitwise_trace_and_cross_engine_checkpoints(self):
        x=drive();a,b,c=engines(tiny_config());full=[v.simulate(x) for v in (a,b,c)]
        self.assertTrue(bool(full[0].spikes.any()))
        self.assertTrue(bool(full[0].excitatory_current_pA.ne(0).any()))
        self.assertTrue(bool(full[0].inhibitory_current_pA.ne(0).any()))
        self.eq_trace(full[0],full[1]);self.eq_trace(full[0],full[2])
        prefixes=[v.simulate(x[:4]) for v in (a,b,c)]
        for i,first in enumerate(prefixes):
            for j,target in enumerate((a,b,c)):
                with self.subTest(source=i,target=j):
                    tail=target.simulate(x[4:],initial_state=first.final_state)
                    for k in self.fields:
                        self.eq_tensor(torch.cat((getattr(first,k),getattr(tail,k)),dim=0),getattr(full[j],k))
                    self.eq_state(tail.final_state,full[j].final_state)

    def test_named_storage_unchanged_and_no_new_retained_edge_arrays(self):
        cfg=tiny_config();a,b,c=engines(cfg)
        ab=fixed_cpu_inventory(a);bb=summarize_named_tensors(b._retained_slots());cb=summarize_named_tensors(c._retained_slots())
        self.assertEqual(bb,cb)
        self.assertEqual(set(b.__dict__),set(c.__dict__))
        E=cfg.connectivity.edge_count
        self.assertEqual(ab["logical_tensor_bytes"]-cb["logical_tensor_bytes"],28*E)
        self.assertEqual(ab["unique_named_backing_bytes"]-cb["unique_named_backing_bytes"],28*E)
        self.assertEqual(ab["cross_name_overlap_bytes"],cb["cross_name_overlap_bytes"])
        self.assertTrue(all(all(v is None for v in group[2:]) for group in c._groups))

    def test_public_two_guards_and_post_mutation_refusal(self):
        c=VectorizedCanonicalActiveCSRFixedCircuit(tiny_config());x=drive()
        with patch.object(c,"_check_static_graph",wraps=c._check_static_graph) as calls:
            c.simulate(x)
            self.assertEqual(calls.call_count,2)
        prior=CanonicalActiveCSRFixedCircuit(tiny_config()).simulate(x[:2]).final_state
        old=[t.clone() for t in self.state_tensors(prior)];original=x.clone()
        original_body=c._run_tensor_chunk
        def corrupt_after_numerics(*args,**kwargs):
            value=original_body(*args,**kwargs)
            order,_=c._outgoing[0]
            order.data[0]=order.data[1]
            return value
        with patch.object(c,"_run_tensor_chunk",side_effect=corrupt_after_numerics):
            with self.assertRaisesRegex(ValueError,"canonical CSR"):
                c.simulate(x[2:],initial_state=prior)
        self.eq_tensor(x,original)
        for before,after in zip(old,self.state_tensors(prior)):self.eq_tensor(before,after)

    def test_pointer_order_binding_and_graph_mutations(self):
        for mode in ("duplicate","ptr","binding","signed_zero","delay_tuple","cache"):
            c=VectorizedCanonicalActiveCSRFixedCircuit(tiny_config())
            o,p=c._outgoing[0]
            if mode=="duplicate":o.data[0]=o.data[1]
            elif mode=="ptr":p.data[1]=int(p[-1])+1
            elif mode=="binding":o.data=o.detach().clone()
            elif mode=="signed_zero":c._config.connectivity.weights_nS.data[0]=0.
            elif mode=="delay_tuple":
                object.__setattr__(c._config,"delay_steps",tuple(list(c._config.delay_steps)))
            else:
                g=c._groups[0];c._groups[0]=(g[0],g[1],torch.empty(0,dtype=torch.int64),None,None,None)
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):c.simulate(drive())

    def test_cross_tile_order_mutation_refused_before_projection(self):
        E=4097;cfg=config_for([0]*E,[i%2 for i in range(E)],[.1]*E,[False]*E,[1]*E,2)
        c=VectorizedCanonicalActiveCSRFixedCircuit(cfg);order,_=c._outgoing[0]
        t=int(order[4095]);order.data[4095]=order.data[4096];order.data[4096]=t
        with self.assertRaisesRegex(ValueError,"invalid canonical CSR row membership or order"):
            c.simulate(torch.zeros((1,1,2),dtype=torch.float32))

    def test_empty_graph_default_and_unsupported_scope(self):
        cfg=config_for([],[],[],[],[],2);a,b,c=engines(cfg)
        x=torch.full((4,1,2),350.,dtype=torch.float32)
        self.eq_trace(a.simulate(x),b.simulate(x));self.eq_trace(a.simulate(x),c.simulate(x))
        self.assertEqual(PreparedFixedCircuit(cfg)._projection_mode,"dense")
        with self.assertRaises(ValueError):c.simulate(x.double())
        with self.assertRaises(ValueError):c.simulate(x[:0])
        with self.assertRaises(ValueError):c.simulate(torch.zeros((65,1,2),dtype=torch.float32))
        with self.assertRaises(ValueError):c.simulate(torch.zeros((1,5,2),dtype=torch.float32))


if __name__=="__main__":
    unittest.main()
