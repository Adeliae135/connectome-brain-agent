"""Mandatory bounded actual CPU parity/restore and held-out timing screen."""
from types import SimpleNamespace
import json
import unittest
import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.sparse_connectivity import SparseConnectivity
from scripts import active_mask_compaction_actual_cpu as old
from scripts import mixed_active_projection_actual_cpu as p
from scripts import mixed_active_projection_cpu as c
from scripts import mixed_active_projection_workloads as w
def make_config(graph,delay):
    return HeterogeneousCircuitConfiguration(
        HeterogeneousAdExConfiguration(tuple(f"mixed-small:{i}" for i in range(graph.n_pre)),
                                      tuple(AdExParameters() for _ in range(graph.n_pre))),
        graph,tuple(delay),.2,substeps=2)


class ActualMixedSelectionCPU(unittest.TestCase):
    def test_degree_not_source_count_boundary_and_signed_zero(self):
        with old.controlled_cpu():
            # One source with 7 vs 8 of 128 edges selects CSR vs exact
            # threshold mask; source 3 emits with no outgoing rows.
            pre=torch.tensor([0]*7+[1]*8+[2]*113)
            perm=(torch.arange(128)*53)%128;pre=pre[perm]
            post=torch.ones(128,dtype=torch.int64)
            wgt=torch.full((128,),2.**-24);wgt[0]=1.;wgt[1::5]=-0.
            inh=pre.remainder(2).eq(1)
            delay=tuple(1 if i%3 else 3 for i in range(128))
            cfg=make_config(SparseConnectivity(pre,post,wgt,inh,4,4),delay)
            a,b,m=(p.prepare(cfg,method) for method in ("csr","mask","mixed"))
            dense=PreparedFixedCircuit(cfg,projection_mode="fused_dense")
            active=torch.tensor([[True,False,False,False],[False,True,False,False],
                                 [False,False,False,True],[False,False,True,False],
                                 [False,False,False,False]],dtype=torch.bool)
            expected=("csr","mask","none","mask","none")
            for sp,route in zip(active,expected,strict=True):
                actual,kind,count=m._select_mixed_rows(sp)
                ref=sp.index_select(0,pre).nonzero(as_tuple=False).flatten()
                self.assertEqual(kind,route);self.assertEqual(count,ref.numel())
                self.assertTrue(torch.equal(actual,ref))
            cur=torch.zeros((5,4))
            for learned in (None,SimpleNamespace(weights_nS=torch.stack(
                    (wgt,wgt*.5,wgt*.75,wgt*1.25,wgt*.25)))):
                for step in (0,2,7):
                    rings=[]
                    for runtime in (a,b,m,dense):
                        e=torch.full((3,5,4),-0.);i=e.clone()
                        e[step%3,1,0]=.125;i[step%3,2,1]=.25
                        if runtime is dense:
                            runtime._project_fused_dense(cur,active,learned,step,e,i)
                        else:
                            runtime._project_fused_active(cur,active,learned,step,e,i)
                        rings.append((e,i))
                    for e,i in rings[1:]:
                        self.assertTrue(old.raw_equal(e,rings[0][0]) and old.raw_equal(i,rings[0][1]))
                        self.assertTrue(bool(torch.signbit(e[(step+2)%3]).all()))
                        self.assertTrue(bool(torch.signbit(i[(step+2)%3]).all()))

    def test_fixed_and_competitive_fp32_fp64_multibatch_restore(self):
        with old.controlled_cpu():
            for dtype in (torch.float32,torch.float64):
                for rule in ("fixed","competitive"):
                    with self.subTest(dtype=str(dtype),rule=rule):
                        # Small mandatory #554 reference fixture, NOT held-out timing input.
                        cfg,drive,signal=old.fixture(32,rule,"stress",batch=2,dtype=dtype)
                        ref=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
                        parts=[];runtimes={}
                        for method in ("csr","mask","mixed"):
                            runtime=p.prepare(cfg,method);runtimes[method]=runtime
                            old.exact(ref,old.full(runtime,drive,signal),cfg)
                            out,first=old.actual_disk_continue(runtime,cfg,drive,signal)
                            old.exact(ref,out,cfg)
                            parts.append(first.to_sections(cfg))
                            self.assertTrue(bool((first.pending_excitatory_nS!=0).any()))
                            self.assertTrue(bool((first.pending_inhibitory_nS!=0).any()))
                        self.assertTrue(all(old.tree_equal(parts[0],o) for o in parts[1:]))
                        audit=p.audit_routes(cfg,ref,runtimes["mixed"],runtimes["csr"])
                        self.assertEqual(sum(audit["counts"].values()),32)
                        self.assertGreater(audit["counts"]["mask"],0)
                        stats=old.observed(cfg,ref)
                        self.assertTrue(stats["E_current_nonzero"] and stats["I_current_nonzero"])
                        if rule=="competitive":self.assertGreater(stats["changed_batch_edges_numeric"],0)

    def test_late_delivery_and_empty_graph(self):
        with old.controlled_cpu():
            g=SparseConnectivity(torch.tensor([0,3,0,3]),torch.tensor([1,2,2,1]),
                             torch.tensor([.5,.25,.75,-0.]),torch.tensor([False,True,False,True]),4,4)
            cfg=make_config(g,(4,3,2,4));drive=torch.zeros((16,1,4))
            drive[7,0,0]=drive[7,0,3]=100000.
            ref=simulate_heterogeneous_circuit(cfg,drive)
            states=[]
            for method in ("csr","mask","mixed"):
                result,state=old.actual_disk_continue(p.prepare(cfg,method),cfg,drive,None)
                old.exact(ref,result,cfg)
                states.append(state.to_sections(cfg))
                self.assertTrue(bool((state.pending_excitatory_nS!=0).any()))
                self.assertTrue(bool((state.pending_inhibitory_nS!=0).any()))
            self.assertTrue(all(old.tree_equal(states[0],s) for s in states[1:]))
            self.assertGreater(float(ref.excitatory_current_pA[11,0,1]),0.)
            self.assertLess(float(ref.inhibitory_current_pA[10,0,2]),0.)
            empty=SparseConnectivity(torch.empty(0,dtype=torch.int64),torch.empty(0,dtype=torch.int64),
                         torch.empty(0,dtype=torch.float32),torch.empty(0,dtype=torch.bool),4,4)
            cfg=make_config(empty,())
            ref=simulate_heterogeneous_circuit(cfg,drive)
            for method in ("csr","mask","mixed"):
                old.exact(ref,old.full(p.prepare(cfg,method),drive,None),cfg)

    def test_guard_corruptions_reject_before_resume(self):
        with old.controlled_cpu():
            cfg,drive,_=old.fixture(32,"fixed","stress")
            for path,pattern in (("_global_order","mixed CSR layout changed"),
                   ("_global_ptr","mixed CSR layout changed"),
                   ("_fused_index","mask projection layout changed"),
                   ("graph","prepared static graph changed")):
                with self.subTest(path=path):
                    runtime=p.prepare(cfg,"mixed");first=runtime.simulate(drive[:8])
                    before=first.final_state.to_sections(cfg)
                    if path=="graph":
                        x=runtime._config.connectivity.pre_indices
                        x.data[0]=(x[0]+1)%cfg.connectivity.n_pre
                    else:
                        x=getattr(runtime,path);x.data[0]=x[0]+1
                    with self.assertRaisesRegex(ValueError,pattern):
                        runtime.simulate(drive[8:],initial_state=first.final_state)
                    self.assertTrue(old.tree_equal(before,first.final_state.to_sections(cfg)))


def test_actual_heldout_mixed_selector_cpu_triplets(capsys):
    report=p.screen()
    with capsys.disabled():
        for row in report["rows"]:
            print("MIXED_ACTIVE_SELECTOR_CPU_CASE "+json.dumps(row,sort_keys=True,allow_nan=False),flush=True)
        print("MIXED_ACTIVE_SELECTOR_CPU_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="rows"},
                      sort_keys=True,allow_nan=False),flush=True)
    assert len(report["rows"])==len(w.MODES)
    assert report["failed_cases"]==0
    if report["complete"]:
        assert all(r["actual_trace_state_restore_bitwise"] and len(r["raw_triplets"])==w.PAIRS for r in report["rows"])
        assert report["experimental_gate_qualified"]==all(r["qualified"] for r in report["rows"])
    else:
        assert not report["experimental_gate_qualified"]
        assert report["status"]=="budget_incomplete_no_qualification"
