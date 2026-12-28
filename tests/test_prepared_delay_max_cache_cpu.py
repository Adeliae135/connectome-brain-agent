"""Mandatory actual small CPU tests for the isolated delay maximum cache.

No skips, GPU, native compilation, timing screen or compact experiment.
"""
import builtins
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.prepared_delay_max_cache import DelayMaxCacheLearningCPU
from evaluation.prepared_delay_max_cache_plan import delay_scan_plan
import torch
import core.dynamics.heterogeneous_adex_circuit as circuit_module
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
    # Same independently frozen synthetic topology pattern, not the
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
        .2,provenance_fingerprint="a"*64,plasticity_parameters=p,excitatory_budget_nS=1. if mode=="competitive" else None)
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
        assert a.dtype==b.dtype and a.shape==b.shape and a.device==b.device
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



class PreparedDelayCacheCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_actual_owned_config_and_replaced_tuple_identity(self):
        cfg,drive,signal=fixture("competitive")
        base=base_circuit(cfg)
        candidate=DelayMaxCacheLearningCPU(cfg)
        owned=candidate._config
        self.assertIs(type(cfg),HeterogeneousCircuitConfiguration)
        self.assertIs(type(base._config),HeterogeneousCircuitConfiguration)
        self.assertIsNot(owned,cfg)
        self.assertIsNot(type(owned),type(cfg))
        self.assertIs(type(owned).__base__,type(cfg))
        self.assertIs(owned,candidate._bound_config)
        self.assertIs(owned.delay_steps,cfg.delay_steps)
        self.assertIs(base._config.delay_steps,cfg.delay_steps)
        self.assertEqual(owned.max_delay,cfg.max_delay)
        self.assertEqual(fields(owned),fields(cfg))
        recreated=replace(owned)
        self.assertIs(type(recreated),type(owned))
        self.assertIs(recreated.delay_steps,cfg.delay_steps)
        self.assertIsNot(recreated,owned)
        self.assertEqual(recreated.fingerprint(),cfg.fingerprint())
        self.assertEqual(owned.provenance_fingerprint,"a"*64)
        self.assertEqual(candidate.config_fingerprint,base.config_fingerprint)
        # The unchanged delayed pair constructor stores the graph and
        # tuple(delay_steps); three-factor inherits that constructor.
        for arm in (base,candidate):
            self.assertIs(arm._learner.graph,arm._config.connectivity)
            self.assertIsNot(arm._learner.graph,cfg.connectivity)
            self.assertIs(arm._learner.delays,arm._config.delay_steps)
            self.assertIs(arm._learner.delays,cfg.delay_steps)
            self.assertEqual(arm._learner.delays,cfg.delay_steps)
            self.assertEqual(arm._learner.max_delay,max(cfg.delay_steps,default=1))
        self.assertIsNot(owned.neurons,cfg.neurons)
        self.assertIsNot(owned.conductance,cfg.conductance)
        self.assertIsNot(owned.plasticity_parameters,cfg.plasticity_parameters)
        self.assertIsNot(owned.connectivity,cfg.connectivity)
        for name,guard in zip(("pre_indices","post_indices","weights_nS","is_inhibitory"),
                              candidate._graph_guard,strict=True):
            source=getattr(cfg.connectivity,name)
            local=getattr(owned.connectivity,name)
            self.assertNotEqual(local.data_ptr(),source.data_ptr())
            self.assertNotEqual(guard.data_ptr(),local.data_ptr())
            _compare(local,source,exact=True)
            _compare(guard,local,exact=True)
        before=base.simulate(drive,modulator=signal)
        # Caller graph mutation is not private graph mutation; both original
        # independently owned configurations remain detached.
        cfg.connectivity.pre_indices.data[0]=1
        cfg.connectivity.weights_nS.data[0]=.75
        _trace(candidate.simulate(drive,modulator=signal),before,owned)
        _trace(base.simulate(drive,modulator=signal),before,owned)

    def test_actual_direct_live_property_fallback_and_cap(self):
        cfg,_,_=fixture("pair")
        base=base_circuit(cfg)._config
        candidate=DelayMaxCacheLearningCPU(cfg)._config
        bound=cfg.delay_steps
        scans=[]
        def spy(*args,**kwargs):
            if len(args)==1:scans.append(args[0])
            return builtins.max(*args,**kwargs)
        # Direct property/shape tests only: private delay replacement does not
        # imply a valid new graph schedule or permission to continue simulation.
        def result(call):
            try:return (True,call())
            except (ValueError,TypeError) as exc:return (False,type(exc),str(exc))
        for replacement in (tuple(list(bound)),(8,1,3,2,4),[1,1,3,2,4],(),(1,"invalid")):
            with self.subTest(replacement=replacement):
                self.assertIsNot(replacement,bound)
                for owned in (base,candidate):
                    object.__setattr__(owned,"delay_steps",replacement)
                scans.clear()
                with patch.object(circuit_module,"max",spy,create=True):
                    expected=result(lambda:base.max_delay)
                    observed=result(lambda:candidate.max_delay)
                    self.assertEqual(observed,expected)
                    self.assertEqual(len(scans),2)
                    self.assertTrue(all(value is replacement for value in scans))
                    self.assertEqual(result(lambda:candidate.pending_shape(2)),
                                     result(lambda:base.pending_shape(2)))
        for owned in (base,candidate):
            object.__setattr__(owned,"delay_steps",bound)
        scans.clear()
        original=HeterogeneousCircuitConfiguration.__dict__["max_delay"]
        def changed(obj):return original.fget(obj)+7
        with patch.object(circuit_module,"max",spy,create=True):
            with patch.object(HeterogeneousCircuitConfiguration,"max_delay",property(changed)):
                self.assertEqual(candidate.max_delay,base.max_delay)
                self.assertEqual(candidate.max_delay,11)
                self.assertEqual(len(scans),3)
            scans.clear()
            self.assertEqual(candidate.max_delay,4)
            self.assertEqual(scans,[])

        # The actual original cap at equality and one over; shape only,
        # never allocate the huge pending array.
        ns=HeterogeneousAdExConfiguration(("synthetic:a","synthetic:b"),
                                         (AdExParameters(),AdExParameters()))
        empty=SparseConnectivity(torch.empty(0,dtype=torch.int64),
            torch.empty(0,dtype=torch.int64),torch.empty(0,dtype=torch.float32),
            torch.empty(0,dtype=torch.bool),2,2)
        empty_cfg=replace(cfg,neurons=ns,connectivity=empty,delay_steps=())
        orig=base_circuit(empty_cfg)
        opt=DelayMaxCacheLearningCPU(empty_cfg)
        self.assertEqual(circuit_module.MAX_PENDING_ELEMENTS,10_000_000)
        for trial in (orig,opt):
            self.assertEqual(trial._config.max_delay,1)
            self.assertEqual(trial._config.pending_shape(2_500_000),(1,2_500_000,2))
            with self.assertRaisesRegex(ValueError,"pending event buffer exceeds element limit"):
                trial._config.pending_shape(2_500_001)
        drive=torch.zeros((3,2,2),dtype=torch.float32)
        _trace(opt.simulate(drive),orig.simulate(drive),empty_cfg)

    def test_actual_config_scan_elimination_and_nonvacuous_hits(self):
        cfg,drive,signal=fixture("competitive")
        base=base_circuit(cfg)
        candidate=DelayMaxCacheLearningCPU(cfg)
        bound=cfg.delay_steps
        self.assertIs(base._config.delay_steps,bound)
        self.assertIs(candidate._config.delay_steps,bound)
        self.assertIs(candidate._config,candidate._bound_config)
        source_descriptor=HeterogeneousCircuitConfiguration.__dict__["max_delay"]
        candidate_type=type(candidate._config)
        actual_descriptor=candidate_type.__dict__["max_delay"]
        self.assertIsNot(actual_descriptor,source_descriptor)
        self.assertIs(circuit_module.HeterogeneousCircuitConfiguration,HeterogeneousCircuitConfiguration)
        self.assertIs(source_descriptor.fget.__globals__,vars(circuit_module))
        scans=[]
        hits=[]
        def spy(*args,**kwargs):
            if len(args)==1 and args[0] is bound:
                scans.append(args[0])
            return builtins.max(*args,**kwargs)
        def probe(obj):
            self.assertIs(obj,candidate._config)
            self.assertIs(obj.delay_steps,bound)
            self.assertIs(HeterogeneousCircuitConfiguration.__dict__["max_delay"],source_descriptor)
            before=len(scans)
            value=actual_descriptor.fget(obj)   # exactly the candidate property
            self.assertEqual(len(scans),before)
            self.assertEqual(value,4)
            hits.append(value)
            return value

        # Prefix independently valid; instrumentation covers only public
        # simulation calls, never serialization/reference/learner module max.
        seed=base.simulate(drive[:3],modulator=signal[:3]).final_state
        for prefix,whole,mod,initial,expected in (
                (1,drive[:3],signal[:3],None,4),
                (0,drive[3:11],signal[3:11],seed,6)):
            with self.subTest(expected=expected):
                plan=delay_scan_plan(len(bound),prefix,1-prefix)
                self.assertEqual(plan["original_config_tuple_scans"],expected)
                scans.clear();hits.clear()
                with patch.object(circuit_module,"max",spy,create=True), \
                        patch.object(candidate_type,"max_delay",property(probe)):
                    left=base.simulate(whole,initial_state=initial,modulator=mod)
                    self.assertEqual(len(scans),expected)
                    self.assertEqual(hits,[])
                    scans.clear()
                    right=candidate.simulate(whole,initial_state=initial,modulator=mod)
                    self.assertEqual(len(scans),0)
                    self.assertEqual(hits,[4]*expected)
                _trace(right,left,cfg)
                self.assertTrue(bool(right.spikes.any()))
        # Independent, untimed proof of the restored fallback: equal content
        # but a distinct tuple requires the original module's max again.
        replacement=tuple(list(bound))
        self.assertIsNot(replacement,bound)
        object.__setattr__(candidate._config,"delay_steps",replacement)
        live=[]
        def restored(*args,**kwargs):
            if len(args)==1 and args[0] is replacement:live.append(args[0])
            return builtins.max(*args,**kwargs)
        with patch.object(circuit_module,"max",restored,create=True):
            self.assertEqual(candidate._config.max_delay,4)
        self.assertEqual(len(live),1)

    def test_actual_unsupported_modes_and_exact_constructor_domain(self):
        cfg,_,_=fixture("pair")
        for kwargs in ({"projection_mode":"dense"},{"projection_mode":"active_csr"},
                       {"projection_mode":"fused_active_csr"},
                       {"dynamics_mode":"compiled_precise"},{"learning_mode":"compiled_factored"},
                       {"validation_mode":"range"},{"flat_history":True},
                       {"recheck_configuration":True},{"skip_zero_reward":False},
                       {"recheck_configuration":0},{"skip_zero_reward":1}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                DelayMaxCacheLearningCPU(cfg,**kwargs)
        fixed,_,_=fixture("fixed")
        with self.assertRaises(ValueError):DelayMaxCacheLearningCPU(fixed)
        wrong_dtype,_,_=fixture("pair",dtype=torch.float64)
        with self.assertRaisesRegex(ValueError,"requires CPU float32"):
            DelayMaxCacheLearningCPU(wrong_dtype)
        # Metadata-only mock of unsupported device; no GPU allocation.
        with patch.object(SparseConnectivity,"device",property(lambda _:torch.device("meta"))):
            with self.assertRaisesRegex(ValueError,"requires CPU float32"):
                DelayMaxCacheLearningCPU(cfg)
        class Derived(HeterogeneousCircuitConfiguration):pass
        derived=Derived(**{f.name:getattr(cfg,f.name) for f in fields(cfg)})
        with self.assertRaisesRegex(ValueError,"exact original delay configuration"):
            DelayMaxCacheLearningCPU(derived)

    def test_actual_full_learning_checkpoint_cross_restore_and_nonvacuity(self):
        for mode in ("pair","reward","competitive"):
            with self.subTest(mode=mode):
                cfg,drive,signal=fixture(mode)
                base=base_circuit(cfg)
                c=DelayMaxCacheLearningCPU(cfg)
                self.assertEqual(base.config_fingerprint,c.config_fingerprint)
                self.assertEqual(c.config_fingerprint,cfg.fingerprint())
                for arm in (base,c):
                    self.assertIs(arm._learner.graph,arm._config.connectivity)
                    self.assertIsNot(arm._learner.graph,cfg.connectivity)
                    self.assertIs(arm._learner.delays,arm._config.delay_steps)
                    self.assertEqual(arm._learner.delays,cfg.delay_steps)
                    self.assertEqual(arm._learner.max_delay,max(cfg.delay_steps,default=1))
                for a,b in zip(base._graph_guard,c._graph_guard,strict=True):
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
                    b=right.final_state.to_sections(c._config)
                    _compare(b,right.final_state.to_sections(cfg),exact=True)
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
                                model_version="delay-max-cache-probe-v1",metadata={"scope":"synthetic_cpu"}))
                            snap=manager.load(map_location="cpu")
                            self.assertEqual(snap.logical_step,split)
                            self.assertEqual(snap.model_version,"delay-max-cache-probe-v1")
                            self.assertEqual(snap.metadata,{"scope":"synthetic_cpu"})
                            _compare(snap.sections,b,exact=True)
                            from_b=HeterogeneousCircuitState.from_sections(snap.sections,cfg,expected_logical_step=split)
                    else:
                        from_b=HeterogeneousCircuitState.from_sections(b,cfg,expected_logical_step=split)
                    from_a=HeterogeneousCircuitState.from_sections(a,c._config,expected_logical_step=split)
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
                self.assertIs(c._config.delay_steps,cfg.delay_steps)

    def _reject_both(self,mutate,message="static graph changed",*,empty=False):
        cfg,drive,_=fixture("pair",empty=empty)
        for c in (base_circuit(cfg),DelayMaxCacheLearningCPU(cfg)):
            state=c.simulate(drive[:1]).final_state
            saved=state.to_sections(cfg)
            mutate(c)
            with self.assertRaisesRegex(ValueError,message):
                c.simulate(drive[1:],initial_state=state)
            _compare(state.to_sections(cfg),saved,exact=True)

    def test_actual_original_private_index_wrap_and_value_rejection(self):
        for name in ("pre_indices","post_indices"):
            for row in (1,2,4): # multiple canonical rows; original guard, not a tiled guard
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
            # original and cache candidate guards must reject before reading values.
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


    def test_actual_graph_mutation_after_valid_chunk_rejection_atomic(self):
        cfg,drive,_=fixture("pair")
        original=PreparedFixedCircuit._run_tensor_chunk
        for c in (base_circuit(cfg),DelayMaxCacheLearningCPU(cfg)):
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
                    # Original int64 guard must still reject a canonical
                    # +2^32 change after a successful numerical body.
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
        for c in (base_circuit(cfg),DelayMaxCacheLearningCPU(cfg)):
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

    def test_actual_invalid_pending_and_checkpoint_failure_order(self):
        cfg,drive,_=fixture("pair")
        for c in (base_circuit(cfg),DelayMaxCacheLearningCPU(cfg)):
            state=c.simulate(drive[:3]).final_state
            before=state.to_sections(cfg)
            malformed=[
                (replace(state,config_fingerprint="f"*64),
                 "checkpoint configuration does not match"),
                (replace(state,pending_excitatory_nS=state.pending_excitatory_nS[:-1].clone()),
                 "pending event state shape, dtype or device mismatch"),
                (replace(state,pending_excitatory_nS=state.pending_excitatory_nS.to(torch.float64)),
                 "pending event state shape, dtype or device mismatch"),
                (replace(state,pending_inhibitory_nS=torch.full_like(state.pending_inhibitory_nS,-1.)),
                 "pending events must be finite and non-negative"),
                (replace(state,pending_inhibitory_nS=torch.full_like(state.pending_inhibitory_nS,float("nan"))),
                 "pending events must be finite and non-negative"),
                (replace(state,plasticity=None),"missing plasticity state"),
            ]
            for invalid,message in malformed:
                e=invalid.pending_excitatory_nS.clone()
                i=invalid.pending_inhibitory_nS.clone()
                with self.subTest(message=message,circuit=type(c).__name__):
                    with self.assertRaisesRegex(ValueError,message):
                        c.simulate(drive[3:],initial_state=invalid)
                    _compare(invalid.pending_excitatory_nS,e,exact=True)
                    _compare(invalid.pending_inhibitory_nS,i,exact=True)
                    _compare(state.to_sections(cfg),before,exact=True)


if __name__=="__main__":
    unittest.main()
