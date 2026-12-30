"""Fabricated controls and tiny optional real CPU Torch correctness tests only."""
from dataclasses import replace
import copy
import importlib.util
import unittest

from evaluation import fixed_cpu_storage_inventory as inv
from evaluation import shared_equal_fixed_csr_orders as sharing


class PlanAndAccounting(unittest.TestCase):
    def test_exact_stable_equivalence(self):
        reps, elements = sharing._representatives(((0, 1), (1, 0), (0, 1), (0,), (0,)))
        self.assertEqual(reps, (0, 1, 0, 3, 3))
        self.assertEqual(elements, 3)

    def test_adverse_distinct_and_invalid_orders(self):
        self.assertEqual(sharing._representatives(((0, 1), (1, 0), (0, 1, 2))), ((0, 1, 2), 0))
        self.assertEqual(sharing._representatives(()), ((), 0))
        for orders in (((),), ((True,),), ((0, 0),), ((1,),), ((-1,),), ([0],)):
            with self.subTest(orders=orders), self.assertRaises(ValueError):
                sharing._representatives(orders)

    def test_same_name_alias_and_cross_name_rejection(self):
        raw = [("csr.order", 100, 16, 16), ("csr.order", 200, 16, 16),
               ("csr.ptr", 300, 24, 24), ("guard.pre_indices", 400, 16, 16)]
        after_raw = [raw[0], ("csr.order", 100, 16, 16), raw[2], raw[3]]
        before, after = inv._summarize_spans(raw), inv._summarize_spans(after_raw)
        self.assertEqual(before["by_name"]["csr.order"]["logical_tensor_bytes"], 32)
        self.assertEqual(after["by_name"]["csr.order"]["logical_tensor_bytes"], 32)
        self.assertEqual(after["by_name"]["csr.order"]["tensor_slots"], 2)
        self.assertEqual(after["by_name"]["csr.order"]["unique_backing_bytes"], 16)
        self.assertEqual(after["cross_name_overlap_bytes"], 0)
        sharing._assert_inventory_delta(before, after, 16)
        cross = inv._summarize_spans([("csr.order", 400, 16, 16),
                                    ("csr.order", 400, 16, 16), raw[2], raw[3]])
        self.assertEqual(cross["cross_name_overlap_bytes"], 16)
        with self.assertRaises(ValueError):
            sharing._assert_inventory_delta(before, cross, 16)
        bad = copy.deepcopy(after)
        bad["by_name"]["guard.pre_indices"]["unique_backing_bytes"] = 0
        with self.assertRaises(ValueError):
            sharing._assert_inventory_delta(before, bad, 16)

    def test_binding_identity_and_storage_rebind(self):
        class Fake:
            def __init__(self, meta):
                self.meta = meta
        first = Fake((100, 16))
        bindings = (("csr.order", first, first.meta), ("csr.order", first, first.meta))
        current = (("csr.order", first), ("csr.order", first))
        describe = lambda t: t.meta
        sharing._check_binding_identity(bindings, current, describe)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            sharing._check_binding_identity(bindings, (current[0], ("csr.order", Fake(first.meta))), describe)
        first.meta = (200, 16)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            sharing._check_binding_identity(bindings, current, describe)

    def test_overlap_refusal_before_sharing(self):
        sharing._require_disjoint_order_spans([(100, 116), (116, 132), (300, 324)], [0, 1])
        for spans in ([(100, 116), (110, 130)], [(100, 116), (100, 116)], [(100, 100), (200, 216)]):
            with self.assertRaises(ValueError):
                sharing._require_disjoint_order_spans(spans, [0])

    def test_prediction_is_not_zero_or_negative(self):
        for n in (0, -1, True):
            with self.assertRaises(ValueError):
                sharing._assert_inventory_delta({}, {}, n)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires CPU PyTorch")
class TinyFixedEngine(unittest.TestCase):
    @staticmethod
    def config(distinct=False):
        import torch
        from core.adaptive_dynamics import AdExParameters
        from core.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from core.sparse_connectivity import SparseConnectivity
        neurons = HeterogeneousAdExConfiguration(("e0", "e1", "i0", "i1"),
                                                  (AdExParameters(),) * 4)
        pre = [0, 2, 3, 1] if distinct else [0, 2, 1, 3, 0, 1, 2, 3]
        post = [1, 0, 0, 2] if distinct else [1, 0, 3, 2, 3, 2, 1, 2]
        w = [.2, -0., .4, .1] if distinct else [.2, -0., .4, .1, .3, .2, .5, .6]
        flags = [False, False, True, True] if distinct else [False, False, True, True, False, False, True, True]
        delays = (1, 1, 1, 1) if distinct else (1, 1, 1, 1, 2, 2, 2, 2)
        graph = SparseConnectivity(torch.tensor(pre, dtype=torch.int64),
                                   torch.tensor(post, dtype=torch.int64),
                                   torch.tensor(w, dtype=torch.float32),
                                   torch.tensor(flags, dtype=torch.bool), 4, 4)
        return HeterogeneousCircuitConfiguration(neurons, graph, delays, .2)

    @staticmethod
    def equal(a, b):
        import torch
        for name in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
            x, y = getattr(a, name), getattr(b, name)
            assert torch.equal(x, y), name
            if x.is_floating_point():
                assert torch.equal(torch.signbit(x), torch.signbit(y)), name
        s, t = a.final_state, b.final_state
        assert s.config_fingerprint == t.config_fingerprint
        assert s.neuron.logical_step == t.neuron.logical_step
        assert s.plasticity is None and t.plasticity is None
        fields = [(s.neuron.neuron.voltage_mV, t.neuron.neuron.voltage_mV),
                  (s.neuron.neuron.adaptation_pA, t.neuron.neuron.adaptation_pA),
                  (s.synapse.excitatory_nS, t.synapse.excitatory_nS),
                  (s.synapse.inhibitory_nS, t.synapse.inhibitory_nS),
                  (s.pending_excitatory_nS, t.pending_excitatory_nS),
                  (s.pending_inhibitory_nS, t.pending_inhibitory_nS)]
        for x, y in fields:
            assert torch.equal(x, y) and torch.equal(torch.signbit(x), torch.signbit(y))

    @staticmethod
    def drive():
        import torch
        x = torch.full((5, 2, 4), 350., dtype=torch.float32)
        x[0, 0, :2] = 1e6
        x[1, 1, 2:] = 1e6
        return x

    def test_exact_storage_and_cross_checkpoint_replay(self):
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        config = self.config()
        base = PreparedFixedCircuit(config, projection_mode="active_csr")
        candidate = sharing.SharedEqualFixedCSROrders(config)
        old, new = inv.fixed_cpu_inventory(base), candidate.inventory()
        sharing._assert_inventory_delta(old, new, 48)
        self.assertEqual(candidate.retained_order_bytes_removed, 48)
        self.assertEqual(old["by_name"]["csr.order"]["unique_backing_bytes"], 64)
        self.assertEqual(new["by_name"]["csr.order"]["unique_backing_bytes"], 16)
        self.assertEqual(new["by_name"]["csr.order"]["logical_tensor_bytes"], 64)
        self.assertEqual(new["cross_name_overlap_bytes"], old["cross_name_overlap_bytes"])
        self.assertEqual(len({id(o) for o, _ in candidate._engine._outgoing}), 1)
        self.assertEqual(len({id(p) for _, p in candidate._engine._outgoing}), 4)
        x = self.drive()
        self.equal(base.simulate(x), candidate.simulate(x))
        a = base.simulate(x[:3])
        b = candidate.simulate(x[:3])
        self.equal(a, b)
        self.equal(base.simulate(x[3:], initial_state=b.final_state),
                   candidate.simulate(x[3:], initial_state=a.final_state))
        r1 = inv.fixed_cpu_inventory(base, checkpoint=a.final_state)
        r2 = candidate.inventory(checkpoint=b.final_state)
        sharing._assert_inventory_delta(r1, r2, 48)
        with self.assertRaises(ValueError):
            candidate.simulate(x[3:], initial_state=replace(a.final_state, config_fingerprint="foreign"))

    def test_signed_zero_and_caller_ownership(self):
        import torch
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        config = self.config()
        base = PreparedFixedCircuit(config, projection_mode="active_csr")
        cand = sharing.SharedEqualFixedCSROrders(config)
        config.connectivity.weights_nS[0] = .9  # caller-owned, original engine retains own snapshot
        self.equal(base.simulate(self.drive()), cand.simulate(self.drive()))
        owned = cand._engine._config.connectivity.weights_nS
        self.assertTrue(bool(torch.signbit(owned[1])))
        self.assertTrue(bool(cand._engine._weight_sign_guard[1]))
        owned[1] = 0.0
        with self.assertRaisesRegex(ValueError, "static graph changed"):
            cand.simulate(self.drive())
        cand = sharing.SharedEqualFixedCSROrders(self.config())
        cand._engine._graph_guard[0][0] = 3
        with self.assertRaisesRegex(ValueError, "static graph changed"):
            cand.simulate(self.drive())

    def test_order_mutation_and_same_value_rebind_refuse(self):
        cand = sharing.SharedEqualFixedCSROrders(self.config())
        order, _ = cand._engine._outgoing[0]
        order[0] = 1
        with self.assertRaisesRegex(ValueError, "CSR order/pointer changed"):
            cand.simulate(self.drive())
        cand = sharing.SharedEqualFixedCSROrders(self.config())
        _, ptr = cand._engine._outgoing[0]
        ptr[0] = 1
        with self.assertRaisesRegex(ValueError, "CSR order/pointer changed"):
            cand.inventory()
        cand = sharing.SharedEqualFixedCSROrders(self.config())
        order, ptr = cand._engine._outgoing[0]
        cand._engine._outgoing[0] = (order.clone(), ptr)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            cand.inventory()
        cand = sharing.SharedEqualFixedCSROrders(self.config())
        w = cand._engine._config.connectivity.weights_nS
        w.data = w.detach().clone()
        with self.assertRaisesRegex(ValueError, "binding changed"):
            cand.simulate(self.drive())

    def test_foreign_domain_and_no_equal_orders(self):
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        config = self.config(distinct=True)
        with self.assertRaisesRegex(ValueError, "no exactly equal"):
            sharing.SharedEqualFixedCSROrders(config)
        base = PreparedFixedCircuit(config, projection_mode="active_csr")
        self.assertEqual(len(base._outgoing), 2)
        self.assertEqual(base._outgoing[0][0].tolist(), [0, 1])
        self.assertEqual(base._outgoing[1][0].tolist(), [1, 0])


if __name__ == "__main__":
    unittest.main()
