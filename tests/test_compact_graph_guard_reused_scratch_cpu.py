"""Required tiny actual CPU parity/guard checks for the separate scratch opt-in.

No timing assertion or skip. Existing #588 nine actual tests stay unchanged
and independently discoverable; these tests actually exercise new behavior.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch

from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, simulate_heterogeneous_circuit,
)
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters
from evaluation.compact_graph_guard_storage import (
    CompactGraphGuardLearningCPU, _compare_widened, unique_guard_storage_bytes,
    unique_canonical_graph_bytes,
)
import evaluation.compact_graph_guard_reused_scratch as candidate

FIELDS = ("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA")
E = 4097  # Minimal default-tile overflow; final tile has one row.


def fixture(mode, *, padded=True):
    # Existing #588 explicit small learning fixture pattern; zero-weight
    # fixed inhibitory padding exercises two actual 4096-row guard tiles
    # without increasing the neuron count or changing the test's E budget.
    neurons=HeterogeneousAdExConfiguration(("synthetic:e","synthetic:i","synthetic:post"),
        (AdExParameters(),AdExParameters(capacitance_pF=100.),AdExParameters()))
    pre=torch.tensor([0,0,0,1,0],dtype=torch.int64)
    post=torch.tensor([2,2,2,2,1],dtype=torch.int64)
    weight=torch.tensor([.25,.25,.5,2.,-0.],dtype=torch.float32)
    inhibitory=torch.tensor([False,False,False,True,False],dtype=torch.bool)
    delay=(1,1,3,2,4)
    if padded:
        count=E-5
        pre=torch.cat((pre,torch.full((count,),1,dtype=torch.int64)))
        post=torch.cat((post,torch.full((count,),2,dtype=torch.int64)))
        weight=torch.cat((weight,torch.zeros(count,dtype=torch.float32)))
        inhibitory=torch.cat((inhibitory,torch.ones(count,dtype=torch.bool)))
        delay=delay+(2,)*count
    graph=SparseConnectivity(pre,post,weight,inhibitory,3,3)
    p=(PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=1.) if mode=="pair" else
       ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,weight_max=1.)
       if mode in ("reward","competitive") else None)
    cfg=HeterogeneousCircuitConfiguration(neurons,graph,delay,.2,
        plasticity_parameters=p,excitatory_budget_nS=1. if mode=="competitive" else None)
    drive=torch.zeros((12,2,3),dtype=torch.float32)
    drive[0,0,:2]=1e6;drive[2,0,2]=1e6;drive[4,0,:2]=1e6
    drive[1,1,0]=1e6;drive[3,1,2]=1e6;drive[6,1,1]=1e6
    signal=None
    if mode in ("reward","competitive"):
        signal=torch.zeros((12,2),dtype=torch.float32)
        signal[2,0]=1.;signal[3,1]=-.5;signal[5,0]=-.4
    return cfg,drive,signal


def _compare(a,b,*,exact=True):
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


class CompactGraphGuardScratchCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_actual_direct_helper_tail_domain_and_local_scratch_reuse(self):
        v=torch.tensor([0,1,(1<<31)-1,8,2],dtype=torch.int64)
        packed=v.to(torch.int32)
        for tile in (1,2,4,4096):
            self.assertTrue(candidate._compare_reused_widened(v,packed,tile))
            for row in (0,1,2,4):
                for replacement in (int(v[row])+(1<<32),int(v[row])-(1<<32),-(1<<63),(1<<63)-1,-1):
                    changed=v.clone();changed[row]=replacement
                    with self.subTest(tile=tile,row=row,replacement=replacement):
                        self.assertFalse(_compare_widened(changed,packed,tile))
                        self.assertFalse(candidate._compare_reused_widened(changed,packed,tile))
        # Count actual explicit backing request and observed equal operands;
        # no allocator/peak/throughput claim. Test singleton short tail and
        # scratch tensor object release. Do not hold strong scratch references.
        refs=[]; seen=[]
        empty=torch.empty;equal=torch.equal
        def tracked_empty(*args,**kwargs):
            t=empty(*args,**kwargs)
            refs.append(weakref.ref(t))
            return t
        def tracked_equal(a,b):
            seen.append((b.numel(),b.untyped_storage().data_ptr(),b.untyped_storage().nbytes()))
            return equal(a,b)
        with patch.object(candidate.torch,"empty",tracked_empty),patch.object(candidate.torch,"equal",tracked_equal):
            self.assertTrue(candidate._compare_reused_widened(v,packed,2))
        self.assertEqual(len(refs),1)
        self.assertIsNone(refs[0]())
        self.assertEqual([x[0] for x in seen],[2,2,1])
        self.assertEqual(len({x[1] for x in seen}),1)
        self.assertTrue(all(x[2]==16 for x in seen))
        _compare(v,torch.tensor([0,1,(1<<31)-1,8,2],dtype=torch.int64))
        _compare(packed,v.to(torch.int32))

    def test_actual_empty_noncontiguous_metadata_and_small_original_fallback(self):
        for n,tile in ((0,1),(1,1),(5,2),(4095,4096),(4096,2)):
            v=torch.arange(n,dtype=torch.int64)
            c=v.to(torch.int32)
            with patch.object(candidate,"_compare_widened",wraps=_compare_widened) as old, \
                 patch.object(candidate,"_compare_reused_widened",wraps=candidate._compare_reused_widened) as scratch:
                self.assertTrue(candidate._compare_runtime(v,c,tile))
                self.assertEqual(old.call_count,1)
                self.assertEqual(scratch.call_count,0)
        v=torch.arange(E,dtype=torch.int64)
        c=v.to(torch.int32)
        vv=torch.empty(2*E,dtype=torch.int64)[::2];vv.copy_(v)
        cc=torch.empty(2*E,dtype=torch.int32)[::2];cc.copy_(c)
        self.assertFalse(vv.is_contiguous());self.assertFalse(cc.is_contiguous())
        with patch.object(candidate,"_compare_widened",wraps=_compare_widened) as old:
            self.assertTrue(candidate._compare_runtime(vv,cc,4096))
            vv[4096]+=1<<32
            self.assertFalse(candidate._compare_runtime(vv,cc,4096))
            self.assertEqual(old.call_count,2)
        for lhs,rhs in ((v.to(torch.int32),c),(v[:-1],c),(v.reshape(-1,1),c.reshape(-1,1)),
                        (torch.empty_like(v,device="meta"),c),(v,c.to(torch.int64)),
                        (torch.empty(0,dtype=torch.int32),torch.empty(0,dtype=torch.int32)),
                        (torch.empty((0,1),dtype=torch.int64),torch.empty(0,dtype=torch.int32))):
            with self.subTest(lhs=lhs.shape,rhs=rhs.shape),self.assertRaisesRegex(ValueError,"static graph changed"):
                candidate._compare_runtime(lhs,rhs,4096)
        with self.assertRaisesRegex(ValueError,"static graph changed"):
            candidate._compare_runtime(None,c,4096)

    def test_actual_named_subclass_fallback_original_error_order(self):
        # A fresh unnamed scratch may change named-tensor dispatch, and a
        # Tensor subclass can override even numel. Neither is eligible.
        # Compare the original exact return or exception type/message on
        # this installed Torch; do not assume named equality support.
        v=torch.arange(E,dtype=torch.int64)
        c=v.to(torch.int32)
        seen=[]
        class NumelTrap(torch.Tensor):
            def numel(self):
                seen.append("numel")
                raise RuntimeError("test subclass numel reached")
        vs=v.as_subclass(NumelTrap)
        cs=c.as_subclass(NumelTrap)

        def observe(fn,a,b,tile):
            seen.clear()
            try:
                result=("return",fn(a,b,tile))
            except Exception as exc:
                result=("raise",type(exc),str(exc))
            return result,tuple(seen)

        bad_tile=("raise",ValueError,"invalid compact guard tile")
        bad_metadata=("raise",ValueError,candidate.GRAPH_ERROR)
        trap=("raise",RuntimeError,"test subclass numel reached")
        def require_fallback(cases):
            for label,a,b,tile,expected,expected_seen in cases:
                with self.subTest(case=label):
                    baseline=observe(_compare_widened,a,b,tile)
                    if expected is not None:
                        self.assertEqual(baseline,(expected,expected_seen))
                    with patch.object(candidate,"_compare_widened",wraps=_compare_widened) as old, \
                         patch.object(candidate,"_compare_reused_widened",side_effect=AssertionError("scratch not eligible")) as scratch:
                        actual=observe(candidate._compare_runtime,a,b,tile)
                        self.assertEqual(old.call_count,1)
                        self.assertEqual(scratch.call_count,0)
                    self.assertEqual(actual,baseline)
                    with patch.object(candidate,"_compare_widened",wraps=_compare_widened) as old:
                        direct=observe(candidate._compare_reused_widened,a,b,tile)
                        self.assertEqual(old.call_count,1)
                    self.assertEqual(direct,baseline)

        # Subclass dispatch/error ordering is mandatory on EVERY build,
        # including versions that removed named tensors.
        require_fallback((
            ("subclass-left",vs,c,4096,trap,("numel",)),
            ("subclass-right",v,cs,4096,None,None),
            ("subclass-tile-before-metadata",vs,vs,0,bad_tile,()),
            ("subclass-metadata-before-numel",vs,v,4096,bad_metadata,()),
            ("subclass-right-metadata",v,vs,4096,bad_metadata,()),
            ("subclass-left-invalid-tile",vs,c,0,bad_tile,()),
        ))
        supports_names=(callable(getattr(torch.Tensor,"has_names",None))
                        and callable(getattr(torch.Tensor,"refine_names",None)))
        if supports_names:
            vn=v.refine_names("edge")
            cn=c.refine_names("edge")
            self.assertFalse(v.has_names());self.assertTrue(vn.has_names())
            self.assertTrue(cn.has_names())
            require_fallback((
                ("named-left",vn,c,4096,None,None),
                ("named-right",v,cn,4096,None,None),
                ("named-both",vn,cn,4096,None,None),
                ("named-tile-before-metadata",vn,vn,0,bad_tile,()),
                ("named-metadata",vn,vn,4096,bad_metadata,()),
                ("named-shape",v,cn[:-1],4096,bad_metadata,()),
            ))
        else:
            # PyTorch 2.13 removed names, not merely one method. Verify
            # the actual capability-absent contract on the exact reviewed
            # 2.16.0 builds, never skip the test or accept an unknown build.
            self.assertIn(str(torch.__version__),("2.16.0","2.16.0+cpu","2.16.0+cu132"))
            for name in ("has_names","names","refine_names","rename","rename_","align_as","align_to"):
                with self.subTest(absent_method=name):
                    self.assertFalse(hasattr(torch.Tensor,name))
                    self.assertFalse(hasattr(v,name));self.assertFalse(hasattr(c,name))
            self.assertFalse(hasattr(torch,"align_tensors"))
            for factory in (torch.empty,torch.zeros,torch.ones):
                with self.subTest(absent_factory=factory.__name__),self.assertRaises(TypeError):
                    factory((1,),dtype=torch.int64,device="cpu",names=("edge",))
            with self.assertRaises(AttributeError):
                v.refine_names("edge")
            self.assertTrue(candidate._plain_unnamed_pair(v,c))
            # This documented nameless build still executes real multi-tile
            # scratch on an ordinary valid pair, never a vacuous fallback.
            baseline=observe(_compare_widened,v,c,4096)
            self.assertEqual(baseline,(("return",True),()))
            with patch.object(candidate,"_compare_widened",wraps=_compare_widened) as old, \
                 patch.object(candidate,"_compare_reused_widened",wraps=candidate._compare_reused_widened) as scratch:
                self.assertEqual(observe(candidate._compare_runtime,v,c,4096),baseline)
                self.assertEqual(old.call_count,0);self.assertEqual(scratch.call_count,1)

            # Test conservative unknown and partial capability decisions
            # without fabricating a named tensor on a nameless build.
            # The tensors and original fallback comparisons here are real.
            changed=v.clone();changed[-1]+=1<<32
            ambiguous=(
                ("unknown-ordinary",v,c,4096,("return",True),()),
                ("unknown-wrap",changed,c,4096,("return",False),()),
                ("unknown-tile-before-metadata",v,v,0,bad_tile,()),
                ("unknown-metadata",v,v,4096,bad_metadata,()),
            )
            with patch.object(candidate.torch,"__version__","2.16.0+unreviewed"):
                self.assertFalse(candidate._plain_unnamed_pair(v,c))
                require_fallback(ambiguous)
            with patch.object(candidate.torch,"align_tensors",None,create=True):
                self.assertFalse(candidate._plain_unnamed_pair(v,c))
                require_fallback(ambiguous)

    def test_actual_large_constructor_original_and_runtime_scratch_released_no_extra_storage(self):
        cfg,_,_=fixture("pair")
        old=CompactGraphGuardLearningCPU(cfg,tile=4096)
        with patch.object(candidate,"_compare_runtime",wraps=candidate._compare_runtime) as probe:
            new=candidate.ReusedScratchGraphGuardLearningCPU(cfg,tile=4096)
        self.assertEqual(probe.call_count,0,"constructor must use original")
        self.assertEqual(unique_guard_storage_bytes(old),14*E)
        self.assertEqual(unique_guard_storage_bytes(new),14*E)
        self.assertEqual(unique_canonical_graph_bytes(old),21*E)
        self.assertEqual(unique_canonical_graph_bytes(new),21*E)
        self.assertEqual(old.storage_receipt(),new.storage_receipt())
        self.assertTrue(new.released_tensor_references())
        for a,b in zip(old._graph_guard,new._graph_guard,strict=True):_compare(a,b)
        for name in ("pre_indices","post_indices","weights_nS","is_inhibitory"):
            _compare(getattr(old._config.connectivity,name),getattr(new._config.connectivity,name))
        refs=[]; widths=[]; backing=[]
        empty=torch.empty;equal=torch.equal
        def tracked_empty(*args,**kwargs):
            t=empty(*args,**kwargs)
            refs.append(weakref.ref(t));backing.append(t.untyped_storage().nbytes())
            return t
        def tracked_equal(a,b):
            if a.dtype==b.dtype==torch.int64:widths.append((a.numel(),b.untyped_storage().data_ptr()))
            return equal(a,b)
        with patch.object(candidate.torch,"empty",tracked_empty),patch.object(candidate.torch,"equal",tracked_equal):
            new._check_static_graph()
        self.assertEqual(len(refs),2,"actual large guard must allocate one scratch per endpoint")
        self.assertEqual(backing,[32768,32768]);self.assertTrue(all(x() is None for x in refs))
        self.assertEqual([x[0] for x in widths],[4096,1,4096,1])
        self.assertEqual(widths[0][1],widths[1][1]);self.assertEqual(widths[2][1],widths[3][1])
        self.assertEqual(old.storage_receipt(),new.storage_receipt())
        self.assertEqual(unique_guard_storage_bytes(new),14*E)

    def test_actual_padded_three_rules_full_split_disk_and_independent_reference(self):
        for mode in ("pair","reward","competitive"):
            with self.subTest(mode=mode):
                cfg,drive,signal=fixture(mode)
                base=CompactGraphGuardLearningCPU(cfg,tile=4096)
                test=candidate.ReusedScratchGraphGuardLearningCPU(cfg,tile=4096)
                def mod(a,b):return {} if signal is None else {"modulator":signal[a:b]}
                ref=simulate_heterogeneous_circuit(cfg,drive,**mod(0,12))
                expected=base.simulate(drive,**mod(0,12))
                with patch.object(candidate,"_compare_reused_widened",wraps=candidate._compare_reused_widened) as scratch:
                    got=test.simulate(drive,**mod(0,12))
                self.assertEqual(scratch.call_count,4,
                    "one valid chunk must check both large endpoints before and after execution")
                self.assertTrue(all(call.args[0].numel()==E and call.args[2]==4096 for call in scratch.call_args_list))
                _trace(expected,ref,cfg,exact=False);_trace(got,ref,cfg,exact=False)
                _trace(got,expected,cfg)
                self.assertTrue(bool(got.spikes.any()))
                if mode=="competitive":
                    uncapped=simulate_heterogeneous_circuit(replace(cfg,excitatory_budget_nS=None),
                                                             drive[:3],modulator=signal[:3])
                    capped=test.simulate(drive[:3],modulator=signal[:3])
                    mask=(~cfg.connectivity.is_inhibitory)&(cfg.connectivity.post_indices==2)
                    tol=16*torch.finfo(torch.float32).eps
                    self.assertGreater(float(uncapped.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                    self.assertLessEqual(float(capped.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                seen=dict(learned=False,arrival=False,post=False,history=False,eligibility=False,
                          pending_e=False,pending_i=False)
                for split in (1,2,3,5,8):
                    a=base.simulate(drive[:split],**mod(0,split))
                    b=test.simulate(drive[:split],**mod(0,split))
                    _trace(a,b,cfg)
                    sa,sb=a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)
                    _compare(sa,sb)
                    p=b.final_state.plasticity
                    seen["learned"]|=not torch.equal(p.weights_nS,cfg.connectivity.weights_nS.expand(p.weights_nS.shape))
                    for name,key in (("arrival_trace","arrival"),("post_trace","post"),("spike_history","history"),
                                     ("eligibility","eligibility")):
                        if hasattr(p,name):seen[key]|=bool(torch.count_nonzero(getattr(p,name)))
                    seen["pending_e"]|=bool(torch.count_nonzero(b.final_state.pending_excitatory_nS))
                    seen["pending_i"]|=bool(torch.count_nonzero(b.final_state.pending_inhibitory_nS))
                    if split==3:
                        with tempfile.TemporaryDirectory() as directory:
                            manager=BrainStateManager(Path(directory))
                            manager.save(BrainStateSnapshot(sections=sb,logical_step=split,
                                model_version="scratch-guard-probe-v1",metadata={"scope":"synthetic_cpu"}))
                            snap=manager.load(map_location="cpu")
                            self.assertEqual(snap.logical_step,split)
                            self.assertEqual(snap.model_version,"scratch-guard-probe-v1")
                            self.assertEqual(snap.metadata,{"scope":"synthetic_cpu"})
                            _compare(snap.sections,sb)
                            from_b=HeterogeneousCircuitState.from_sections(snap.sections,cfg,expected_logical_step=split)
                    else:
                        from_b=HeterogeneousCircuitState.from_sections(sb,cfg,expected_logical_step=split)
                    from_a=HeterogeneousCircuitState.from_sections(sa,cfg,expected_logical_step=split)
                    tail_base=base.simulate(drive[split:],initial_state=from_b,**mod(split,12))
                    tail_test=test.simulate(drive[split:],initial_state=from_a,**mod(split,12))
                    _trace(tail_base,tail_test,cfg)
                    for field in FIELDS:
                        _compare(torch.cat((getattr(a,field),getattr(tail_test,field))),getattr(got,field))
                        _compare(torch.cat((getattr(b,field),getattr(tail_base,field))),getattr(expected,field))
                    _compare(tail_test.final_state.to_sections(cfg),got.final_state.to_sections(cfg))
                    _compare(a.final_state.to_sections(cfg),sa);_compare(b.final_state.to_sections(cfg),sb)
                    _compare(from_a.to_sections(cfg),sa);_compare(from_b.to_sections(cfg),sb)
                need=["learned","arrival","post","history","pending_e","pending_i"]
                if mode!="pair":need.append("eligibility")
                self.assertTrue(all(seen[x] for x in need),str(seen))
                self.assertEqual(base.storage_receipt(),test.storage_receipt())

    def _reject_both_large(self,mutate,message="static graph changed"):
        cfg,drive,_=fixture("pair")
        for c in (CompactGraphGuardLearningCPU(cfg,tile=4096),
                  candidate.ReusedScratchGraphGuardLearningCPU(cfg,tile=4096)):
            state=c.simulate(drive[:1]).final_state
            saved=deepcopy(state.to_sections(cfg))
            mutate(c)
            with self.assertRaisesRegex(ValueError,message):
                c.simulate(drive[1:],initial_state=state)
            _compare(state.to_sections(cfg),saved)

    def test_actual_padded_private_mutation_and_failure_order(self):
        for name in ("pre_indices","post_indices"):
            for row,delta in ((4095,-(1<<32)),(4096,1<<32)):
                with self.subTest(name=name,row=row,delta=delta):
                    self._reject_both_large(lambda c:getattr(c._config.connectivity,name).data.__setitem__(
                        row,int(getattr(c._config.connectivity,name)[row])+delta))
        self._reject_both_large(lambda c:object.__setattr__(c._config.connectivity,"pre_indices",
                                      c._config.connectivity.pre_indices.to(torch.int32)))
        self._reject_both_large(lambda c:object.__setattr__(c._config.connectivity,"post_indices",
                                      c._config.connectivity.post_indices[:-1].clone()))
        def bad_pre_later_none(c):
            c._config.connectivity.pre_indices.data[4096]+=1<<32
            object.__setattr__(c._config.connectivity,"post_indices",None)
        self._reject_both_large(bad_pre_later_none)
        def bad_post_later_none(c):
            c._config.connectivity.post_indices.data[4096]+=1<<32
            object.__setattr__(c._config.connectivity,"weights_nS",None)
        self._reject_both_large(bad_post_later_none)
        def config_before_graph(c):
            c._config=replace(c._config)
            c._config.connectivity.pre_indices.data[4096]+=1<<32
        self._reject_both_large(config_before_graph,"static configuration changed")
        def dimensions_before_pre(c):
            object.__setattr__(c._config.connectivity,"n_pre",4)
            object.__setattr__(c._config.connectivity,"pre_indices",None)
        self._reject_both_large(dimensions_before_pre)
        self._reject_both_large(lambda c:c._config.connectivity.weights_nS.data.__setitem__(0,.75))
        self._reject_both_large(lambda c:c._config.connectivity.is_inhibitory.data.__setitem__(0,True))
        self._reject_both_large(lambda c:c._config.connectivity.weights_nS.data.__setitem__(4,0.))

    def test_actual_padded_after_valid_chunk_mutation_atomic(self):
        cfg,drive,_=fixture("pair")
        original=PreparedFixedCircuit._run_tensor_chunk
        for c in (CompactGraphGuardLearningCPU(cfg,tile=4096),
                  candidate.ReusedScratchGraphGuardLearningCPU(cfg,tile=4096)):
            with self.subTest(circuit=type(c).__name__):
                state=c.simulate(drive[:1]).final_state
                saved=deepcopy(state.to_sections(cfg))
                valid=c.simulate(drive[1:],initial_state=state)
                self.assertEqual(valid.final_state.neuron.logical_step,12)
                _compare(state.to_sections(cfg),saved)
                seen=[]
                def mutate_after(circuit,*args,**kwargs):
                    result=original(circuit,*args,**kwargs)
                    self.assertIs(circuit,c);self.assertTrue(bool(result[-1]))
                    edges=circuit._config.connectivity.pre_indices
                    self.assertEqual((edges.dtype,edges.numel()),(torch.int64,E))
                    before=int(edges[4096]);edges.data[4096]+=1<<32
                    seen.append((before,int(edges[4096])))
                    return result
                with patch.object(PreparedFixedCircuit,"_run_tensor_chunk",mutate_after):
                    with self.assertRaisesRegex(ValueError,"static graph changed"):
                        c.simulate(drive[1:],initial_state=state)
                self.assertEqual(seen,[(1,1+(1<<32))])
                _compare(state.to_sections(cfg),saved)

    def test_actual_padded_invalid_checkpoint_and_intermediate_overflow_atomic(self):
        cfg,drive,_=fixture("pair")
        for c in (CompactGraphGuardLearningCPU(cfg,tile=4096),
                  candidate.ReusedScratchGraphGuardLearningCPU(cfg,tile=4096)):
            state=c.simulate(drive[:1]).final_state
            saved=deepcopy(state.to_sections(cfg))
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
            _compare(state.to_sections(cfg),saved)


if __name__=="__main__":
    unittest.main()
