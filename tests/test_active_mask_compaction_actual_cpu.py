"""Mandatory small actual CPU eager prepared parity/restore and speed screen."""
from dataclasses import replace
from types import SimpleNamespace
import json
import unittest
import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.sparse_connectivity import SparseConnectivity
from scripts import active_mask_compaction_actual_cpu as p
from scripts import active_mask_compaction_cpu as c


def make_config(graph,delay):
    return HeterogeneousCircuitConfiguration(
        HeterogeneousAdExConfiguration(tuple(f"mask-small:{i}" for i in range(graph.n_pre)),
                                      tuple(AdExParameters() for _ in range(graph.n_pre))),
        graph,tuple(delay),.2,substeps=2)


class ActualCPUStableMask(unittest.TestCase):
    def test_actual_arbitrary_canonical_order_duplicate_signed_zero_batch(self):
        with p.controlled_cpu():
            g=SparseConnectivity(torch.tensor([2,0,2,1,0,3,2]),torch.tensor([1,1,1,1,2,0,1]),
                torch.tensor([1.,2.**-24,2.**-24,-0.,-0.,1.,.5]),torch.tensor([0,0,0,0,1,1,0],dtype=torch.bool),4,4)
            cfg=make_config(g,(1,1,1,1,3,3,1))
            old=PreparedFixedCircuit(cfg,projection_mode="fused_active_csr")
            new=c.StableMaskFixedCircuit(cfg)
            dense=PreparedFixedCircuit(cfg,projection_mode="fused_dense")
            sp=torch.tensor([[False,False,False,False],[True,False,True,False],[True,True,True,True]],dtype=torch.bool)
            cur=torch.zeros((3,4))
            for batch_sp in sp:
                active=batch_sp.nonzero(as_tuple=False).flatten()
                expected=old._active_group_rows(active,old._global_order,old._global_ptr)
                actual=batch_sp.index_select(0,new._config.connectivity.pre_indices).nonzero(as_tuple=False).flatten()
                self.assertTrue(torch.equal(expected,actual))
            for learned in (None,SimpleNamespace(weights_nS=torch.stack((g.weights_nS,g.weights_nS*.5,g.weights_nS*.75)))):
                for step in (0,2,7):
                    with self.subTest(learned=learned is not None,step=step):
                        a=torch.full((3,3,4),-0.);b=a.clone()
                        a[step%3,1,0]=.125;b[step%3,2,1]=.25
                        x,y=a.clone(),b.clone();u,v=a.clone(),b.clone()
                        old._project_fused_active(cur,sp,learned,step,a,b)
                        new._project_fused_active(cur,sp,learned,step,x,y)
                        dense._project_fused_dense(cur,sp,learned,step,u,v)
                        for i,j in ((a,x),(b,y),(a,u),(b,v)):self.assertTrue(p.raw_equal(i,j))
                        # Delay 2 target cells remain untouched in both E/I
                        # rings: globally absent group, not skipped +0 flush.
                        self.assertTrue(bool(torch.signbit(x[(step+2)%3]).all()))
                        self.assertTrue(bool(torch.signbit(y[(step+2)%3]).all()))

    def test_actual_fixed_and_competitive_multibatch_complete_restore(self):
        with p.controlled_cpu():
            for dtype in (torch.float32,torch.float64):
                for rule in ("fixed","competitive"):
                    with self.subTest(dtype=str(dtype),rule=rule):
                        cfg,drive,signal=p.fixture(32,rule,"stress",batch=2,dtype=dtype)
                        a,b=p.prepare(cfg,False),p.prepare(cfg,True)
                        ref=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
                        p.exact(ref,p.full(a,drive,signal),cfg);p.exact(ref,p.full(b,drive,signal),cfg)
                        aa,sa=p.actual_disk_continue(a,cfg,drive,signal);bb,sb=p.actual_disk_continue(b,cfg,drive,signal)
                        p.exact(aa,bb,cfg);p.exact(ref,bb,cfg)
                        self.assertTrue(p.tree_equal(sa.to_sections(cfg),sb.to_sections(cfg)))
                        self.assertTrue(bool((sb.pending_excitatory_nS!=0).any()))
                        self.assertTrue(bool((sb.pending_inhibitory_nS!=0).any()))
                        stats=p.observed(cfg,ref)
                        self.assertGreater(stats["spikes"],0)
                        self.assertTrue(stats["E_current_nonzero"] and stats["I_current_nonzero"])
                        if rule=="competitive":self.assertGreater(stats["changed_batch_edges_numeric"],0)

    def test_actual_late_delivery_across_checkpoint_and_empty_graph(self):
        with p.controlled_cpu():
            graph=SparseConnectivity(torch.tensor([0,3,0,3]),torch.tensor([1,2,2,1]),
                             torch.tensor([.5,.25,.75,-0.]),torch.tensor([False,True,False,True]),4,4)
            cfg=make_config(graph,(4,3,2,4));drive=torch.zeros((16,1,4));drive[7,0,0]=drive[7,0,3]=100000.
            a,b=p.prepare(cfg,False),p.prepare(cfg,True)
            ref=simulate_heterogeneous_circuit(cfg,drive)
            aa,sa=p.actual_disk_continue(a,cfg,drive,None);bb,sb=p.actual_disk_continue(b,cfg,drive,None)
            p.exact(ref,aa,cfg);p.exact(ref,bb,cfg)
            self.assertTrue(bool(ref.spikes[7,0,0]) and bool(ref.spikes[7,0,3]))
            self.assertTrue(bool((sa.pending_excitatory_nS!=0).any()) and bool((sa.pending_inhibitory_nS!=0).any()))
            self.assertTrue(p.tree_equal(sa.to_sections(cfg),sb.to_sections(cfg)))
            self.assertGreater(float(ref.excitatory_current_pA[11,0,1]),0.)
            self.assertLess(float(ref.inhibitory_current_pA[10,0,2]),0.)
            empty=SparseConnectivity(torch.empty(0,dtype=torch.int64),torch.empty(0,dtype=torch.int64),
                         torch.empty(0,dtype=torch.float32),torch.empty(0,dtype=torch.bool),4,4)
            cfg=make_config(empty,())
            old,new=p.prepare(cfg,False),p.prepare(cfg,True)
            p.exact(p.full(old,drive,None),p.full(new,drive,None),cfg)

    def test_corrupted_private_layout_and_original_graph_are_rejected(self):
        with p.controlled_cpu():
            cfg,drive,_=p.fixture(32,"fixed","stress")
            new=p.prepare(cfg,True);first=new.simulate(drive[:8]);before=first.final_state.to_sections(cfg)
            new._fused_index[0]=new._fused_index[0]+1
            with self.assertRaisesRegex(ValueError,"mask projection layout changed"):
                new.simulate(drive[8:],initial_state=first.final_state)
            self.assertTrue(p.tree_equal(before,first.final_state.to_sections(cfg)))
            new=p.prepare(cfg,True);new._config.connectivity.pre_indices.data[0]=(
                new._config.connectivity.pre_indices[0]+1)%cfg.connectivity.n_pre
            with self.assertRaisesRegex(ValueError,"prepared static graph changed"):
                new.simulate(drive[8:],initial_state=first.final_state)


def test_actual_bounded_cpu_profile_and_timing(capsys):
    # Passed host proxy is NOT actual speed evidence. This remains a small
    # actual CPU screen (1K/16K, 16 steps/chunks8), no GPU or default.
    report=p.screen()
    with capsys.disabled():
        for row in report["rows"]:
            print("STABLE_MASK_ACTUAL_CPU_CASE "+json.dumps(row,sort_keys=True,allow_nan=False),flush=True)
        print("STABLE_MASK_ACTUAL_CPU_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True,allow_nan=False),flush=True)
    assert len(report["rows"])==len(p.MODES)
    assert report["failed_cases"]==0
    if report["complete"]:
        assert all(r["actual_trace_state_restore_bitwise"] and len(r["raw_pairs"])==p.PAIRS for r in report["rows"])
    else:
        assert report["status"]=="budget_incomplete_no_qualification"
