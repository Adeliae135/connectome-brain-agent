"""Mandatory bounded actual CPU exact-guard tests; no skip/fallback."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.compact_graph_guard_storage import (
    CompactGraphGuardLearningCPU, compact_endpoint_guard, _compare_widened,
    unique_canonical_graph_bytes, unique_guard_storage_bytes,
)
import torch
from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager,BrainStateSnapshot
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,HeterogeneousCircuitState,simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit,PreparedFixedCircuit
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters

FIELDS=("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA")


def fixture(mode, *, empty=False,dtype=torch.float32):
    neurons=HeterogeneousAdExConfiguration(("synthetic:e","synthetic:i","synthetic:post"),
        (AdExParameters(),AdExParameters(capacitance_pF=100.),AdExParameters()))
    # Same independently frozen synthetic group topology pattern, not the
    # previous experiment's prepared subclass. Parallel E, delayed E, I and
    # signed-zero edge; largest initial incoming E sum is exactly 1.0.
    graph=SparseConnectivity(torch.tensor([] if empty else [0,0,0,1,0],dtype=torch.int64),
        torch.tensor([] if empty else [2,2,2,2,1],dtype=torch.int64),
        torch.tensor([] if empty else [.25,.25,.5,2.,-0.],dtype=dtype),
        torch.tensor([] if empty else [False,False,False,True,False],dtype=torch.bool),3,3)
    p=(PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=1.) if mode=="pair" else
       ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,weight_max=1.)
       if mode in ("reward","competitive") else None)
    cfg=HeterogeneousCircuitConfiguration(neurons,graph,() if empty else (1,1,3,2,4),
        .2,plasticity_parameters=p,excitatory_budget_nS=1. if mode=="competitive" else None)
    drive=torch.zeros((12,2,3),dtype=dtype)
    drive[0,0,:2]=1e6;drive[2,0,2]=1e6;drive[4,0,:2]=1e6
    drive[1,1,0]=1e6;drive[3,1,2]=1e6;drive[6,1,1]=1e6
    signal=None
    if mode in ("reward","competitive"):
        signal=torch.zeros((12,2),dtype=dtype)
        signal[2,0]=1.;signal[3,1]=-.5;signal[5,0]=-.4
    return cfg,drive,signal


def base_circuit(cfg,**kwargs):
    return PreparedLearningCircuit(cfg,projection_mode="fused_active_csr_i32",**kwargs)


def _compare(a,b,*,exact):
    assert type(a) is type(b)
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and a.shape==b.shape
        if exact:
            assert torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                               b.detach().contiguous().reshape(-1).view(torch.uint8))
        elif a.is_floating_point():
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
        else:
            assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:_compare(a[k],b[k],exact=exact)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b,strict=True):_compare(x,y,exact=exact)
    else:
        assert a==b


def _trace(a,b,cfg,*,exact=True):
    for field in FIELDS:_compare(getattr(a,field),getattr(b,field),exact=exact)
    _compare(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),exact=exact)


class CompactGraphGuardCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_actual_endpoint_domain_and_no_wrap(self):
        original=torch.tensor([0,(1<<31)-1],dtype=torch.int64)
        compact=compact_endpoint_guard(original,1<<31,1)
        self.assertEqual(compact.dtype,torch.int32)
        self.assertTrue(_compare_widened(original,compact,1))
        for v,pop in ((-1,1<<31),((1<<31),1<<31),(1,1)):
            with self.subTest(v=v,pop=pop),self.assertRaises(ValueError):
                compact_endpoint_guard(torch.tensor([v],dtype=torch.int64),pop,1)
        for wrap in ((1<<32),-(1<<32)):
            changed=original.clone();changed[0]+=wrap
            self.assertFalse(_compare_widened(changed,compact,1))

    def test_actual_storage_exact_full_learning_and_continuation(self):
        for mode in ("pair","reward","competitive"):
            with self.subTest(mode=mode):
                cfg,drive,signal=fixture(mode)
                base=base_circuit(cfg)
                c=CompactGraphGuardLearningCPU(cfg,tile=2)
                rec=c.storage_receipt()
                self.assertEqual(unique_guard_storage_bytes(base),110)
                self.assertEqual(unique_guard_storage_bytes(c),70)
                self.assertEqual(unique_canonical_graph_bytes(base),105)
                self.assertEqual(unique_canonical_graph_bytes(c),105)
                self.assertEqual(rec["actual_removed_unique_guard_bytes"],40)
                self.assertEqual(rec["max_single_int64_widen_tile_logical_bytes"],16)
                self.assertTrue(c.released_tensor_references())
                self.assertFalse(rec["array_allocator_memory_measured"])
                self.assertTrue(all(t.dtype==torch.int32 for t in c._graph_guard[:2]))
                self.assertTrue(all(getattr(c._config.connectivity,n).dtype==torch.int64
                                    for n in ("pre_indices","post_indices")))
                for a,b in zip(base._graph_guard[:2],c._graph_guard[:2],strict=True):
                    self.assertTrue(torch.equal(a,b.to(torch.int64)))
                for a,b in zip(base._graph_guard[2:],c._graph_guard[2:],strict=True):
                    _compare(a,b,exact=True)
                _compare(base._weight_sign_guard,c._weight_sign_guard,exact=True)
                for name in ("pre_indices","post_indices","weights_nS","is_inhibitory"):
                    _compare(getattr(base._config.connectivity,name),
                             getattr(c._config.connectivity,name),exact=True)
                for name in ("_fused_index","_global_order","_global_ptr"):
                    _compare(getattr(base,name),getattr(c,name),exact=True)

                def mod(a,b):return {} if signal is None else {"modulator":signal[a:b]}
                ref=simulate_heterogeneous_circuit(cfg,drive,**mod(0,12))
                baseline=base.simulate(drive,**mod(0,12))
                got=c.simulate(drive,**mod(0,12))
                _trace(baseline,ref,cfg,exact=False)
                _trace(got,baseline,cfg,exact=True)
                _trace(got,ref,cfg,exact=False)
                self.assertTrue(bool(got.spikes.any()))
                if mode=="competitive":
                    without=replace(cfg,excitatory_budget_nS=None)
                    uncapped=simulate_heterogeneous_circuit(without,drive[:3],modulator=signal[:3])
                    capped=c.simulate(drive[:3],modulator=signal[:3])
                    mask=(~cfg.connectivity.is_inhibitory)&(cfg.connectivity.post_indices==2)
                    tol=16*torch.finfo(torch.float32).eps
                    self.assertGreater(float(uncapped.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                    self.assertLessEqual(float(capped.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                seen=dict(learned=False,arrival=False,post=False,history=False,eligibility=False,pending_e=False,pending_i=False)
                for split in (1,2,3,5,8):
                    left=base.simulate(drive[:split],**mod(0,split))
                    right=c.simulate(drive[:split],**mod(0,split))
                    _trace(left,right,cfg)
                    a=left.final_state.to_sections(cfg)
                    b=right.final_state.to_sections(cfg)
                    _compare(a,b,exact=True)
                    p=right.final_state.plasticity
                    seen["learned"]|=not torch.equal(p.weights_nS,cfg.connectivity.weights_nS.expand(p.weights_nS.shape))
                    for n,k in (("arrival_trace","arrival"),("post_trace","post"),
                                ("spike_history","history"),("eligibility","eligibility")):
                        if hasattr(p,n):seen[k]|=bool(torch.count_nonzero(getattr(p,n)))
                    seen["pending_e"]|=bool(torch.count_nonzero(right.final_state.pending_excitatory_nS))
                    seen["pending_i"]|=bool(torch.count_nonzero(right.final_state.pending_inhibitory_nS))
                    if split==3:
                        with tempfile.TemporaryDirectory() as d:
                            manager=BrainStateManager(Path(d))
                            manager.save(BrainStateSnapshot(sections=b,logical_step=split,
                                model_version="compact-guard-probe-v1",metadata={"scope":"synthetic_cpu"}))
                            snap=manager.load(map_location="cpu")
                            self.assertEqual(snap.logical_step,split)
                            self.assertEqual(snap.model_version,"compact-guard-probe-v1")
                            self.assertEqual(snap.metadata,{"scope":"synthetic_cpu"})
                            _compare(snap.sections,b,exact=True)
                            from_b=HeterogeneousCircuitState.from_sections(snap.sections,cfg,expected_logical_step=split)
                    else:
                        from_b=HeterogeneousCircuitState.from_sections(b,cfg,expected_logical_step=split)
                    from_a=HeterogeneousCircuitState.from_sections(a,cfg,expected_logical_step=split)
                    tail_a=base.simulate(drive[split:],initial_state=from_b,**mod(split,12))
                    tail_b=c.simulate(drive[split:],initial_state=from_a,**mod(split,12))
                    _trace(tail_a,tail_b,cfg)
                    for field in FIELDS:
                        _compare(torch.cat((getattr(left,field),getattr(tail_b,field))),getattr(got,field),exact=True)
                        _compare(torch.cat((getattr(right,field),getattr(tail_a,field))),getattr(baseline,field),exact=True)
                    _compare(tail_b.final_state.to_sections(cfg),got.final_state.to_sections(cfg),exact=True)
                    _compare(left.final_state.to_sections(cfg),a,exact=True)
                    _compare(right.final_state.to_sections(cfg),b,exact=True)
                    _compare(from_a.to_sections(cfg),a,exact=True);_compare(from_b.to_sections(cfg),b,exact=True)
                need=["learned","arrival","post","history","pending_e","pending_i"]
                if mode!="pair":need.append("eligibility")
                self.assertTrue(all(seen[k] for k in need),str(seen))
                self.assertEqual(unique_guard_storage_bytes(c),70)

    def _reject_both(self,mutate,message="static graph changed",*,empty=False):
        cfg,drive,_=fixture("pair",empty=empty)
        for c in (base_circuit(cfg),CompactGraphGuardLearningCPU(cfg,tile=2)):
            state=c.simulate(drive[:1]).final_state
            saved=state.to_sections(cfg)
            mutate(c)
            with self.assertRaisesRegex(ValueError,message):
                c.simulate(drive[1:],initial_state=state)
            _compare(state.to_sections(cfg),saved,exact=True)

    def test_actual_private_index_wrap_negative_and_tile_boundary_rejection(self):
        for name in ("pre_indices","post_indices"):
            for row in (1,2,4): # before/at tile boundary and final short tile
                for delta in (1<<32,-(1<<32)):
                    with self.subTest(field=name,row=row,delta=delta):
                        self._reject_both(lambda c:getattr(c._config.connectivity,name).data.__setitem__(
                            row,int(getattr(c._config.connectivity,name)[row])+delta))
            self._reject_both(lambda c:getattr(c._config.connectivity,name).data.__setitem__(
                2,(int(getattr(c._config.connectivity,name)[2])+1)%3))

    def test_actual_metadata_and_weight_polarity_sign_failure_order(self):
        for name in ("pre_indices","post_indices"):
            self._reject_both(lambda c:object.__setattr__(c._config.connectivity,name,
                              getattr(c._config.connectivity,name).to(torch.int32)))
            self._reject_both(lambda c:object.__setattr__(c._config.connectivity,name,
                              getattr(c._config.connectivity,name)[:-1].clone()))
            # A metadata-only device mismatch, not GPU allocation. Both
            # original and compact guards must reject before reading values.
            self._reject_both(lambda c:object.__setattr__(c._config.connectivity,name,
                              torch.empty_like(getattr(c._config.connectivity,name),device="meta")))
        self._reject_both(lambda c:c._config.connectivity.weights_nS.data.__setitem__(0,.75))
        self._reject_both(lambda c:c._config.connectivity.is_inhibitory.data.__setitem__(0,True))
        self._reject_both(lambda c:c._config.connectivity.weights_nS.data.__setitem__(4,0.)) # -0 -> +0
        def malformed_after_pre(c):
            c._config.connectivity.pre_indices.data[0]+=1<<32
            # Original sequence must reject pre before touching a malformed later slot.
            object.__setattr__(c._config.connectivity,"weights_nS",None)
        self._reject_both(malformed_after_pre)
        def config_before_graph(c):
            c._config=replace(c._config)
            c._config.connectivity.pre_indices.data[0]+=1<<32
        self._reject_both(config_before_graph,"static configuration changed")
        def dimensions_before_pre(c):
            object.__setattr__(c._config.connectivity,"n_pre",4)
            object.__setattr__(c._config.connectivity,"pre_indices",None)
        self._reject_both(dimensions_before_pre)

    def test_actual_removed_guard_alias_refused_before_replacement(self):
        cfg,_,_=fixture("pair")
        original=PreparedFixedCircuit._prepare
        def alias(self,*args,**kwargs):
            original(self,*args,**kwargs)
            # Original canonical metadata and values still match exactly,
            # but the pre guard would now alias a survivor.
            self._graph_guard=(self._config.connectivity.pre_indices,*self._graph_guard[1:])
        with patch.object(PreparedFixedCircuit,"_prepare",alias):
            with self.assertRaisesRegex(ValueError,"aliases surviving state"):
                CompactGraphGuardLearningCPU(cfg,tile=2)

    def test_actual_caller_isolation_and_existing_recheck_flags(self):
        cfg,drive,signal=fixture("competitive")
        base=base_circuit(cfg,recheck_configuration=True,skip_zero_reward=False)
        c=CompactGraphGuardLearningCPU(cfg,tile=2,recheck_configuration=True,skip_zero_reward=False)
        original=base.simulate(drive,modulator=signal)
        _trace(c.simulate(drive,modulator=signal),original,c._config)
        # Modify caller-owned indices/weights, not either independently
        # protected private prepared snapshot. Decode with c's original config.
        cfg.connectivity.pre_indices.data[0]=1
        cfg.connectivity.weights_nS.data[0]=.75
        _trace(c.simulate(drive,modulator=signal),original,c._config)
        _trace(base.simulate(drive,modulator=signal),original,c._config)

    def test_actual_empty_and_unsupported_modes(self):
        cfg,drive,signal=fixture("competitive",empty=True)
        c=CompactGraphGuardLearningCPU(cfg,tile=2)
        self.assertEqual(unique_guard_storage_bytes(c),0)
        self.assertTrue(c.released_tensor_references())
        _trace(c.simulate(drive,modulator=signal),base_circuit(cfg).simulate(drive,modulator=signal),cfg)
        # Empty values never forgive metadata mismatches; the equality
        # loop has no value tiles, but the original metadata gate remains.
        for name in ("pre_indices","post_indices"):
            for dtype,shape,device in ((torch.int32,(0,),"cpu"),
                                       (torch.int64,(0,1),"cpu"),
                                       (torch.int64,(0,),"meta")):
                with self.subTest(field=name,dtype=dtype,shape=shape,device=device):
                    self._reject_both(lambda c:object.__setattr__(c._config.connectivity,name,
                        torch.empty(shape,dtype=dtype,device=device)),empty=True)
        cfg,_,_=fixture("pair")
        for kwargs in ({"projection_mode":"dense"},{"projection_mode":"active_csr"},
                       {"projection_mode":"fused_active_csr"},{"dynamics_mode":"compiled_precise"},
                       {"learning_mode":"compiled_factored"},{"validation_mode":"range"},
                       {"flat_history":True},{"tile":0}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                CompactGraphGuardLearningCPU(cfg,**kwargs)
        fixed,_,_=fixture("fixed")
        with self.assertRaises(ValueError):CompactGraphGuardLearningCPU(fixed)
        wrong_dtype,_,_=fixture("pair",dtype=torch.float64)
        with self.assertRaises(ValueError):CompactGraphGuardLearningCPU(wrong_dtype)

    def test_actual_last_tile_mutation_after_valid_chunk_rejection_atomic(self):
        cfg,drive,_=fixture("pair")
        original=PreparedFixedCircuit._run_tensor_chunk
        for c in (base_circuit(cfg),CompactGraphGuardLearningCPU(cfg,tile=2)):
            with self.subTest(circuit=type(c).__name__):
                state=c.simulate(drive[:1]).final_state
                saved=deepcopy(state.to_sections(cfg))
                # Prove this identical initial state can reach the normal
                # public continuation before injecting a post-chunk mutation.
                valid=c.simulate(drive[1:],initial_state=state)
                self.assertEqual(valid.final_state.neuron.logical_step,12)
                _compare(state.to_sections(cfg),saved,exact=True)
                seen=[]
                def mutate_after(circuit,*args,**kwargs):
                    result=original(circuit,*args,**kwargs)
                    self.assertIs(circuit,c)
                    self.assertTrue(bool(result[-1]))
                    edges=circuit._config.connectivity.pre_indices
                    self.assertEqual((edges.dtype,edges.numel()),(torch.int64,5))
                    # Final row is alone in the last tile (tile=2, E=5).
                    # Its new canonical int64 value aliases the original
                    # int32 word modulo 2^32 but must not pass the guard.
                    before=int(edges[4])
                    edges.data[4]+=1<<32
                    after=int(edges[4])
                    self.assertEqual(after,before+(1<<32))
                    seen.append((before,after))
                    return result
                with patch.object(PreparedFixedCircuit,"_run_tensor_chunk",mutate_after):
                    with self.assertRaisesRegex(ValueError,"static graph changed"):
                        c.simulate(drive[1:],initial_state=state)
                self.assertEqual(seen,[(0,1<<32)])
                _compare(state.to_sections(cfg),saved,exact=True)

    def test_actual_checkpoint_and_intermediate_overflow_rejection_atomic(self):
        cfg,drive,_=fixture("pair")
        for c in (base_circuit(cfg),CompactGraphGuardLearningCPU(cfg,tile=2)):
            state=c.simulate(drive[:1]).final_state
            saved=state.to_sections(cfg)
            with self.assertRaises(ValueError):
                c.simulate(drive[1:],initial_state=replace(state,plasticity=None))
            call=c._learner._local_step_unchecked
            def bad(*args,**kwargs):
                a,b,d,h=call(*args,**kwargs)
                if kwargs["logical_step"]==2:
                    d=d.clone();d[0,0]=float("inf")
                return a,b,d,h
            with patch.object(c._learner,"_local_step_unchecked",bad):
                with self.assertRaisesRegex(ValueError,"chunk rejected"):
                    c.simulate(drive[1:],initial_state=state)
            _compare(state.to_sections(cfg),saved,exact=True)


if __name__=="__main__":
    unittest.main()
