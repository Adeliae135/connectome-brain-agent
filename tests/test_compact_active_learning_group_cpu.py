"""Required real bounded CPU tests, no missing Torch skip or fallback."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

# Candidate module verifies exact existing core source pins before actual
# engine imports. No original repository source may be drifted.
from evaluation.compact_active_learning_group_storage import (
    CompactActiveLearningGroups, unique_projection_storage_bytes, _verify_owned_topology, _storage_keys,
)
import torch
from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState,
    simulate_heterogeneous_circuit,
)
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters


FIELDS=("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA")


def fixture(mode, *, empty=False, dtype=torch.float32):
    neurons=HeterogeneousAdExConfiguration(("fixture:e","fixture:i","fixture:post"),
        (AdExParameters(),AdExParameters(capacitance_pF=100.),AdExParameters()))
    # Deliberate parallel E edges in same group, delayed E, I and negative
    # zero E edge. No measured anatomy. Initial largest incoming E sum 1.0.
    pre=[] if empty else [0,0,0,1,0]
    post=[] if empty else [2,2,2,2,1]
    weights=[] if empty else [.25,.25,.5,2.,-0.]
    inh=[] if empty else [False,False,False,True,False]
    delays=() if empty else (1,1,3,2,4)
    graph=SparseConnectivity(torch.tensor(pre,dtype=torch.int64),
        torch.tensor(post,dtype=torch.int64),torch.tensor(weights,dtype=dtype),
        torch.tensor(inh,dtype=torch.bool),3,3)
    pair=PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=1.)
    reward_params=ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,
                                          weight_max=1.)
    p=pair if mode=="pair" else reward_params if mode in ("reward","competitive") else None
    cap=1. if mode=="competitive" else None
    cfg=HeterogeneousCircuitConfiguration(neurons,graph,delays,.2,
                                         plasticity_parameters=p,excitatory_budget_nS=cap)
    drive=torch.zeros((12,2,3),dtype=dtype)
    drive[0,0,:2]=1e6
    drive[2,0,2]=1e6
    drive[4,0,:2]=1e6
    drive[1,1,0]=1e6
    drive[3,1,2]=1e6
    drive[6,1,1]=1e6
    modulator=None
    if mode in ("reward","competitive"):
        modulator=torch.zeros((12,2),dtype=dtype)
        modulator[2,0]=1.
        modulator[3,1]=-.5
        modulator[5,0]=-.4
    return cfg,drive,modulator


def _raw_equal(a,b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape
        assert torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                           b.detach().contiguous().reshape(-1).view(torch.uint8))
    elif type(a) is dict:
        assert type(b) is dict and a.keys()==b.keys()
        for key in a: _raw_equal(a[key],b[key])
    elif type(a) in (tuple,list):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b,strict=True): _raw_equal(x,y)
    else:
        assert type(a) is type(b) and a==b


def _reference_equal(a,b):
    # Preserve existing prepared-vs-independent reference tolerance, not
    # the much stronger exact same-mode proof used for the candidate.
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape
        if a.is_floating_point():
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
        else:
            assert torch.equal(a,b)
    elif type(a) is dict:
        assert type(b) is dict and a.keys()==b.keys()
        for key in a: _reference_equal(a[key],b[key])
    elif type(a) in (tuple,list):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b,strict=True): _reference_equal(x,y)
    else:
        assert type(a) is type(b) and a==b


def _trace_equal(a,b,cfg,*,exact=True):
    fn=_raw_equal if exact else _reference_equal
    for field in FIELDS: fn(getattr(a,field),getattr(b,field))
    fn(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg))


def _storage_snapshot(c):
    g=c._config.connectivity
    # Expose actual original array values as immutable clones for testing,
    # not as a new public API or changed runtime.
    return (g.pre_indices.clone(),g.post_indices.clone(),
            g.weights_nS.clone(),g.is_inhibitory.clone(),
            tuple(t.clone() for t in c._graph_guard),c._weight_sign_guard.clone())


class CompactActiveLearningGroupsCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_actual_storage_full_exact_learning_and_continuations(self):
        for mode in ("pair","reward","competitive"):
            with self.subTest(mode=mode):
                cfg,drive,signal=fixture(mode)
                baseline=PreparedLearningCircuit(cfg,projection_mode="active_csr")
                candidate=CompactActiveLearningGroups(cfg)
                self.assertTrue(candidate.released_tensor_references())
                self.assertEqual(unique_projection_storage_bytes(baseline),308)
                self.assertEqual(unique_projection_storage_bytes(candidate),248)
                receipt=candidate.storage_receipt()
                self.assertEqual(receipt["actual_removed_unique_storage_bytes"],60)
                self.assertFalse(receipt["allocator_memory_measured"])
                self.assertTrue(all(g[3] is None and g[5] is None for g in candidate._groups))
                _raw_equal(_storage_snapshot(baseline),_storage_snapshot(candidate))
                for old,new,out_old,out_new in zip(baseline._groups,candidate._groups,
                        baseline._outgoing,candidate._outgoing,strict=True):
                    self.assertEqual(old[:2],new[:2])
                    _raw_equal(old[2],new[2]); _raw_equal(old[4],new[4])
                    _raw_equal(out_old,out_new)
                def mod(a,b):
                    return {} if signal is None else {"modulator":signal[a:b]}
                reference=simulate_heterogeneous_circuit(cfg,drive,**mod(0,12))
                old=baseline.simulate(drive,**mod(0,12))
                new=candidate.simulate(drive,**mod(0,12))
                _trace_equal(old,reference,cfg,exact=False)
                _trace_equal(new,old,cfg)
                _trace_equal(new,reference,cfg,exact=False)
                self.assertTrue(bool(new.spikes.any()))
                if mode=="competitive":
                    # Frozen reward at t=2 follows arrival of same-group
                    # parallel E edges. Compare immediately at t=3.
                    without=replace(cfg,excitatory_budget_nS=None)
                    uncap=simulate_heterogeneous_circuit(without,drive[:3],modulator=signal[:3])
                    capped=candidate.simulate(drive[:3],modulator=signal[:3])
                    mask=(~cfg.connectivity.is_inhibitory)&(cfg.connectivity.post_indices==2)
                    tol=16*torch.finfo(torch.float32).eps
                    self.assertGreater(float(uncap.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                    self.assertLessEqual(float(capped.final_state.plasticity.weights_nS[0,mask].sum()),1.+tol)
                seen=dict(learned=False,arrival=False,post=False,history=False,eligibility=False,
                          pending_exc=False,pending_inh=False)
                for split in (1,2,3,5,8):
                    a=baseline.simulate(drive[:split],**mod(0,split))
                    b=candidate.simulate(drive[:split],**mod(0,split))
                    _trace_equal(a,b,cfg)
                    sa=a.final_state.to_sections(cfg)
                    sb=b.final_state.to_sections(cfg)
                    _raw_equal(sa,sb)
                    p=b.final_state.plasticity
                    base=cfg.connectivity.weights_nS.expand(p.weights_nS.shape)
                    seen["learned"]|=not torch.equal(p.weights_nS,base)
                    for name,key in (("arrival_trace","arrival"),("post_trace","post"),
                                     ("spike_history","history"),("eligibility","eligibility")):
                        if hasattr(p,name):
                            seen[key]|=bool(torch.count_nonzero(getattr(p,name)))
                    seen["pending_exc"]|=bool(torch.count_nonzero(b.final_state.pending_excitatory_nS))
                    seen["pending_inh"]|=bool(torch.count_nonzero(b.final_state.pending_inhibitory_nS))
                    # One real disk roundtrip; all other splits still cross
                    # original canonical section restore, not hidden private state.
                    if split==3:
                        with tempfile.TemporaryDirectory() as directory:
                            manager=BrainStateManager(Path(directory))
                            manager.save(BrainStateSnapshot(sections=sb,logical_step=split,
                                     model_version="compact-group-probe-v1",metadata={"scope":"synthetic_cpu"}))
                            snap=manager.load(map_location="cpu")
                            self.assertEqual(snap.logical_step,split)
                            self.assertEqual(snap.model_version,"compact-group-probe-v1")
                            self.assertEqual(snap.metadata,{"scope":"synthetic_cpu"})
                            _raw_equal(sb,snap.sections)
                            restored_b=HeterogeneousCircuitState.from_sections(snap.sections,cfg,
                                                               expected_logical_step=split)
                    else:
                        restored_b=HeterogeneousCircuitState.from_sections(sb,cfg,expected_logical_step=split)
                    restored_a=HeterogeneousCircuitState.from_sections(sa,cfg,expected_logical_step=split)
                    rest_old=baseline.simulate(drive[split:],initial_state=restored_b,**mod(split,12))
                    rest_new=candidate.simulate(drive[split:],initial_state=restored_a,**mod(split,12))
                    _trace_equal(rest_old,rest_new,cfg)
                    for field in FIELDS:
                        _raw_equal(torch.cat((getattr(b,field),getattr(rest_old,field))),getattr(old,field))
                        _raw_equal(torch.cat((getattr(a,field),getattr(rest_new,field))),getattr(new,field))
                    _raw_equal(rest_new.final_state.to_sections(cfg),new.final_state.to_sections(cfg))
                    _raw_equal(restored_a.to_sections(cfg),sa)
                    _raw_equal(restored_b.to_sections(cfg),sb)
                    _raw_equal(a.final_state.to_sections(cfg),sa)
                    _raw_equal(b.final_state.to_sections(cfg),sb)
                required=["learned","arrival","post","history","pending_exc","pending_inh"]
                if mode!="pair": required.append("eligibility")
                self.assertTrue(all(seen[k] for k in required),str(seen))
                self.assertEqual(unique_projection_storage_bytes(candidate),248)
                _raw_equal(_storage_snapshot(baseline),_storage_snapshot(candidate))

    def test_actual_empty_and_missing_required_learning_rejected(self):
        cfg,drive,signal=fixture("competitive",empty=True)
        candidate=CompactActiveLearningGroups(cfg)
        baseline=PreparedLearningCircuit(cfg,projection_mode="active_csr")
        self.assertEqual(candidate.storage_receipt()["actual_removed_unique_storage_bytes"],0)
        self.assertTrue(candidate.released_tensor_references())
        _trace_equal(candidate.simulate(drive,modulator=signal),
                     baseline.simulate(drive,modulator=signal),cfg)
        state=candidate.simulate(drive[:1],modulator=signal[:1]).final_state
        before=state.to_sections(cfg)
        with self.assertRaises(ValueError):
            candidate.simulate(drive[1:],modulator=signal[1:],initial_state=replace(state,plasticity=None))
        _raw_equal(before,state.to_sections(cfg))

    def test_actual_original_graph_guard_and_caller_isolation(self):
        cfg,drive,_=fixture("pair")
        c=CompactActiveLearningGroups(cfg)
        full=c.simulate(drive)
        state=c.simulate(drive[:1]).final_state
        before=state.to_sections(c._config)
        # Change caller-owned graph after original preparation: no output change.
        cfg.connectivity.weights_nS.data[0]=.75
        _trace_equal(c.simulate(drive),full,c._config)
        # Change privately owned canonical negative zero only, preserving numeric
        # equality. Original exact sign guard must fail, before returning state.
        c._config.connectivity.weights_nS.data[4]=0.
        with self.assertRaisesRegex(ValueError,"static graph changed"):
            c.simulate(drive[1:],initial_state=state)
        # Use original unchanged caller configuration for state validation.
        independent,_,_=fixture("pair")
        _raw_equal(before,state.to_sections(independent))

    def test_actual_intermediate_overflow_rejects_without_mutating_checkpoint(self):
        cfg,drive,_=fixture("pair")
        for c in (PreparedLearningCircuit(cfg,projection_mode="active_csr"),
                  CompactActiveLearningGroups(cfg)):
            state=c.simulate(drive[:1]).final_state
            before=state.to_sections(cfg)
            original=c._learner._local_step_unchecked
            def bad(*args,**kwargs):
                a,b,d,h=original(*args,**kwargs)
                if kwargs["logical_step"]==2:
                    d=d.clone()
                    d[0,0]=float("inf")
                return a,b,d,h
            with patch.object(c._learner,"_local_step_unchecked",bad):
                with self.assertRaisesRegex(ValueError,"chunk rejected"):
                    c.simulate(drive[1:],initial_state=state)
            _raw_equal(before,state.to_sections(cfg))

    def test_actual_removed_storage_alias_to_surviving_budget_or_graph_refused(self):
        # One E edge, one group, FP32 base weight exactly equals valid budget.
        # Reuse original preparation; only inject the adversarial private alias
        # before topology/alias verification. No shape/value/identity mismatch.
        cfg,drive,signal=fixture("competitive")
        graph=SparseConnectivity(torch.tensor([0],dtype=torch.int64),
            torch.tensor([2],dtype=torch.int64),torch.tensor([1.],dtype=torch.float32),
            torch.tensor([False],dtype=torch.bool),3,3)
        cfg=replace(cfg,connectivity=graph,delay_steps=(1,))
        for alias in ("budget","canonical_graph"):
            with self.subTest(alias=alias):
                prepared=PreparedLearningCircuit(cfg,projection_mode="active_csr")
                before=prepared.simulate(drive[:1],modulator=signal[:1]).final_state
                saved=before.to_sections(cfg)
                group=prepared._groups[0]
                delay,inh,rows,pre,post,fixed=group
                original_group_storage=unique_projection_storage_bytes(prepared)
                if alias=="budget":
                    self.assertEqual(fixed.numel(),1)
                    self.assertTrue(torch.equal(prepared._learner.budget,fixed.reshape(())))
                    # Budget remains exactly 1.0 numerically, sharing the
                    # otherwise dropped fixed-weight copy's backing storage.
                    prepared._learner.budget=fixed.reshape(())
                    self.assertEqual(prepared._learner.budget.untyped_storage().data_ptr(),
                                     fixed.untyped_storage().data_ptr())
                else:
                    self.assertTrue(torch.equal(fixed,prepared._config.connectivity.weights_nS))
                    prepared._groups[0]=(delay,inh,rows,pre,post,
                                         prepared._config.connectivity.weights_nS)
                with self.assertRaisesRegex(ValueError,"aliases surviving state"):
                    _verify_owned_topology(prepared)
                self.assertIsNotNone(prepared._groups[0][3])
                self.assertIsNotNone(prepared._groups[0][5])
                self.assertEqual(unique_projection_storage_bytes(prepared),original_group_storage)
                _raw_equal(saved,before.to_sections(cfg))

    def test_actual_direct_private_no_plasticity_rejects_before_mutation(self):
        cfg,drive,_=fixture("pair")
        c=CompactActiveLearningGroups(cfg)
        state=c.simulate(drive[:1]).final_state
        before=state.to_sections(cfg)
        # The probe must reject even a directly called private body without
        # learning, before the original numerical body or any ring mutation.
        with patch.object(PreparedLearningCircuit,"_run_tensor_chunk",
                          side_effect=AssertionError("original numerical body reached")) as body:
            with self.assertRaisesRegex(ValueError,"cannot use fixed weights"):
                c._run_tensor_chunk(drive[1:2],state.neuron.neuron,state.synapse,
                    state.pending_excitatory_nS,state.pending_inhibitory_nS,None,
                    start=1,modulator=None,reward_active=None)
            body.assert_not_called()
        _raw_equal(before,state.to_sections(cfg))

    def test_actual_allowed_original_recheck_and_zero_reward_flags(self):
        cfg,drive,signal=fixture("competitive")
        baseline=PreparedLearningCircuit(cfg,projection_mode="active_csr",
                                         recheck_configuration=True,skip_zero_reward=False)
        candidate=CompactActiveLearningGroups(cfg,recheck_configuration=True,
                                                skip_zero_reward=False)
        self.assertTrue(candidate._recheck_configuration)
        self.assertFalse(candidate._skip_zero_reward)
        self.assertEqual(candidate.storage_receipt()["actual_removed_unique_storage_bytes"],60)
        full=baseline.simulate(drive,modulator=signal)
        compact=candidate.simulate(drive,modulator=signal)
        _trace_equal(full,compact,cfg)
        reference=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
        _trace_equal(full,reference,cfg,exact=False)
        first=baseline.simulate(drive[:3],modulator=signal[:3])
        saved=first.final_state.to_sections(cfg)
        state=HeterogeneousCircuitState.from_sections(saved,cfg,expected_logical_step=3)
        rest=candidate.simulate(drive[3:],modulator=signal[3:],initial_state=state)
        for field in FIELDS:
            _raw_equal(torch.cat((getattr(first,field),getattr(rest,field))),getattr(full,field))
        _raw_equal(rest.final_state.to_sections(cfg),full.final_state.to_sections(cfg))
        _raw_equal(saved,state.to_sections(cfg))

    def test_actual_malformed_storage_slot_rejected_before_dereference(self):
        with self.assertRaisesRegex(ValueError,"expected existing CPU tensor storage"):
            _storage_keys([None,"not a tensor"],tight=True)

    def test_actual_unsupported_combinations_fail_and_no_silent_fallback(self):
        cfg,drive,_=fixture("pair")
        for kwargs in ({"projection_mode":"dense"},{"projection_mode":"fused_active_csr_i32"},
                       {"dynamics_mode":"compiled_precise"},{"learning_mode":"compiled_factored"},
                       {"validation_mode":"range"},{"flat_history":True}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                CompactActiveLearningGroups(cfg,**kwargs)
        fixed,_,_=fixture("fixed")
        with self.assertRaises(ValueError):
            CompactActiveLearningGroups(fixed)
        wrong_dtype,_,_=fixture("pair",dtype=torch.float64)
        with self.assertRaises(ValueError):
            CompactActiveLearningGroups(wrong_dtype)
        c=CompactActiveLearningGroups(cfg)
        c._projection_mode="dense"
        with self.assertRaisesRegex(ValueError,"mode/learner changed"):
            c.simulate(drive)


if __name__=="__main__":
    unittest.main()
