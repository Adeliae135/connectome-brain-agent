"""Bounded synthetic state/selection tests; no empirical source required."""
import json
import unittest

from scripts import fish1_ten_recurrent_reference as t


class TestTenRecurrentReference(unittest.TestCase):
    def test_strict_source_pair_selection(self):
        out={(10,20):2,(20,10):1,(20,30):1,(30,20):2,(30,40):3,(40,30):3}
        size={(10,20):2,(20,10):1,(20,30):2,(30,20):2,(30,40):3,(40,30):3}
        p=t.strict_pairs(out,{10,20,30},size)
        self.assertEqual(p,{(10,20):2,(20,10):1,(30,20):2})
        g, report=t.select(out,{10,20,30},size)
        self.assertEqual(g,t.Graph(2,((0,1,2),(1,0,1))))
        self.assertEqual(report["selected_source_list_entries"],3)
        self.assertEqual(report["selected_directed_edges"],2)

    def test_scc_independent_checks_and_tie(self):
        p={(10,20):1,(20,10):1,(30,40):1,(40,30):1,(20,30):1}
        self.assertEqual(t.components({10,20,30,40,50},p),((10,20),(30,40),(50,)))
        g,r=t.select(p,{10,20,30,40,50},p)
        self.assertEqual(g,t.Graph(2,((0,1,1),(1,0,1))))
        self.assertEqual(r["component_size_histogram"],{"1":1,"2":2})
        p[20,10]=2
        g,r=t.select(p,{10,20,30,40,50},p)
        self.assertEqual(g.edges,((0,1,1),(1,0,2)))

    def test_no_cyclic_component_and_cap(self):
        g,r=t.select({(1,2):1},{1,2},{(1,2):1})
        self.assertIsNone(g)
        self.assertEqual(r["selection_status"],"no_nontrivial_component_within_cap")
        n=t.MAX_N+1
        edges={(i,(i+1)%n):1 for i in range(n)}
        g,r=t.select(edges,set(range(n)),edges)
        self.assertIsNone(g)
        self.assertEqual(r["components_above_vertex_cap"],1)

    def test_invalid_graph_rejection(self):
        for g in (t.Graph(1,()),t.Graph(2,((0,1,1),(0,1,2))),
                  t.Graph(2,((2,1,1),)),t.Graph(2,((0,1,0),)),
                  t.Graph(2,((1,0,1),(0,1,1)))):
            with self.subTest(g=g),self.assertRaises(ValueError):
                t.validate_graph(g)

    def test_impulse_delay_leak_and_refractory(self):
        g=t.Graph(2,((0,1,5),(1,0,1))) # counts do not change modeled current.
        d=t.dense_projector(g,1);s=t.sparse_projector(g,1)
        a=t.initial(2);b=a
        a,b=t.advance(a,d,0),t.advance(b,s,0)
        self.assertEqual(a,b)
        self.assertEqual((a.spikes,a.refractory,a.pending),((1,0),(1,0),(0,2)))
        a,b=t.advance(a,d,0),t.advance(b,s,0)
        self.assertEqual(a,b)
        self.assertEqual((a.spikes,a.refractory,a.pending),((0,1),(0,1),(2,0)))
        a,b=t.advance(a,d,0),t.advance(b,s,0)
        self.assertEqual(a,b)
        self.assertEqual(a.spikes,(1,0))

    def test_expected_positive_and_negative_control(self):
        g=t.Graph(2,((0,1,1),(1,0,1)))
        r=t.model_experiments(g)
        a=r["observed_induced"]["scenarios"]["all_positive_modeled"]
        b=r["observed_induced"]["scenarios"]["all_negative_modeled"]
        self.assertEqual(a["starts_with_return_to_seed"],2)
        self.assertEqual(a["starts_active_final_step"],2)
        self.assertEqual(a["post_initial_modeled_spikes"],2*(t.STEPS-1))
        self.assertEqual(b["post_initial_modeled_spikes"],0)
        self.assertEqual(r["feedback_cut_dag"]["directed_edges"],1)
        self.assertEqual(r["feedback_cut_dag"]["scenarios"]["all_positive_modeled"]["starts_with_return_to_seed"],0)
        self.assertEqual(r["disconnected"]["scenarios"]["all_positive_modeled"]["post_initial_modeled_spikes"],0)

    def test_full_state_restore_cross_projection(self):
        g=t.Graph(2,((0,1,1),(1,0,1)))
        d=t.dense_projector(g,1);s=t.sparse_projector(g,1)
        state=t.advance(t.initial(2),d,0)
        fp=t.fingerprint(g,1,0)
        restored=t.restore(t.checkpoint(state,fp),g,fp,s)
        self.assertEqual(restored,state)
        self.assertEqual(t.advance(restored,s,0),t.advance(state,d,0))
        with self.assertRaisesRegex(ValueError,"configuration"):
            t.restore(t.checkpoint(state,fp),g,t.fingerprint(g,1,1),s)

    def test_checkpoint_corruption_and_invariants(self):
        g=t.Graph(2,((0,1,1),(1,0,1)))
        d=t.dense_projector(g,1)
        state=t.advance(t.initial(2),d,0)
        fp=t.fingerprint(g,1,0); raw=t.checkpoint(state,fp)
        envelope=json.loads(raw)
        envelope["body"]["state"]["pending"]=[0,0]
        with self.assertRaisesRegex(ValueError,"digest"):
            t.restore(t.canonical(envelope),g,fp,d)
        envelope["sha256"]=t.digest(t.canonical(envelope["body"]))
        with self.assertRaisesRegex(ValueError,"state invariant"):
            t.restore(t.canonical(envelope),g,fp,d)
        envelope=json.loads(raw);envelope["body"]["state"]["spikes"]=[True,False]
        envelope["sha256"]=t.digest(t.canonical(envelope["body"]))
        with self.assertRaisesRegex(ValueError,"exact type"):
            t.restore(t.canonical(envelope),g,fp,d)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            t.restore(b'{"body":{},"body":{},"sha256":"bad"}',g,fp,d)

    def test_all_modeled_checks_nonvacuous(self):
        g=t.Graph(3,((0,1,1),(1,2,1),(2,0,1)))
        r=t.experiment(g,1)
        self.assertEqual(r["pulsed_starts"],3)
        self.assertEqual(r["silent_control_steps"],64)
        self.assertEqual(r["dense_sparse_full_state_checks"],4*64)
        self.assertEqual(r["checkpoint_roundtrips"],8)
        self.assertEqual(r["restored_full_state_checks"],4*32*2)
        self.assertGreater(r["starts_with_return_to_seed"],0)

    def test_feedback_cut_acyclic(self):
        g=t.Graph(3,((0,1,1),(0,2,1),(1,2,1),(2,0,1)))
        r=t.model_experiments(g)["feedback_cut_dag"]
        self.assertEqual(r["directed_edges"],3)
        self.assertEqual(r["scenarios"]["all_positive_modeled"]["spikes_after_vertex_count_steps"],0)
