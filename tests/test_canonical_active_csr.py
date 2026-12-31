"""Correctness only: fabricated layouts and tiny genuine CPU Torch cases."""
from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from core.execution.canonical_csr_layout import (
    removed_group_payload_bytes, validate_canonical_layout, validate_canonical_tile,
)

BASE_SHA = "4cb642b3b854703aeb7c7517910d570d0a85c99f"
SOURCE_PINS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/__init__.py": "8f135acb6a6300987414104e8924a502d2c62814",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/fixed_cpu_storage_inventory.py": "4c5296d11cbfda19066c5764eb42d4608bd0bf4c",
    "evaluation/learning_dynamics.py": "973c47cc080af9ecdba48254c414062305d0462c",
    "evaluation/task_benchmark.py": "b632c49cd2b15d4300268aaa0e1b1eab58ee4249"
}


class FabricatedLayoutTests(unittest.TestCase):
    @staticmethod
    def layout():
        # Distinct, interleaved group keys, unsorted inputs, repeated sources,
        # empty source intervals; global row IDs are never local positions.
        pre = [2, 1, 2, 0, 2, 1]
        flags = [False, True, False, False, True, False]
        delays = [2, 1, 2, 2, 1, 2]
        groups = [
            ((1, True), [1, 4], [0, 0, 1, 2, 2]),
            ((2, False), [3, 5, 0, 2], [0, 1, 2, 4, 4]),
        ]
        return pre, flags, delays, 4, groups

    def test_global_sorted_selection_equals_local(self):
        pre, flags, delays, n_pre, groups = self.layout()
        self.assertEqual(validate_canonical_layout(pre, flags, delays, n_pre, groups), 6)
        for key, global_order, ptr in groups:
            rows = [i for i, pair in enumerate(zip(delays, flags, strict=True)) if pair == key]
            local_order = sorted(range(len(rows)), key=lambda i: pre[rows[i]])
            for mask in range(1 << n_pre):
                sources = [i for i in range(n_pre) if mask & (1 << i)]
                indices = [j for i in sources for j in range(ptr[i], ptr[i + 1])]
                expected = [rows[j] for j in sorted(local_order[k] for k in indices)]
                self.assertEqual(sorted(global_order[k] for k in indices), expected)

    def test_wrong_membership_duplicate_or_order_refuse(self):
        pre, flags, delays, n_pre, groups = self.layout()
        for replacement in ([3, 5, 2, 0], [3, 5, 0, 0], [3, 5, 0, 4], [3, 5, 0, 6]):
            with self.subTest(order=replacement), self.assertRaises(ValueError):
                validate_canonical_layout(pre, flags, delays, n_pre,
                                          [groups[0], (groups[1][0], replacement, groups[1][2])])

    def test_wrong_pointer_missing_group_or_row_refuse(self):
        pre, flags, delays, n_pre, groups = self.layout()
        for replacement in ([0, 2, 1, 4, 4], [1, 1, 2, 4, 4], [0, 0, 2, 4, 4]):
            with self.subTest(ptr=replacement), self.assertRaises(ValueError):
                validate_canonical_layout(pre, flags, delays, n_pre,
                                          [groups[0], (groups[1][0], groups[1][1], replacement)])
        for bad in ([groups[0]], [groups[1], groups[0]],
                    [groups[0], groups[0], groups[1]],
                    [groups[0], (groups[1][0], [3, 5, 0], [0, 1, 2, 3, 3])]):
            with self.subTest(groups=bad), self.assertRaises(ValueError):
                validate_canonical_layout(pre, flags, delays, n_pre, bad)

    def test_tile_boundary_exact_stable_order(self):
        delays = [1, 1, 1, 1]
        key = (1, False)
        last = validate_canonical_tile([0, 2], [0, 0], [0, 0],
                                       [False, False], delays, key, 4)
        self.assertEqual(last, (0, 2))
        self.assertEqual(validate_canonical_tile([1, 3], [1, 1], [1, 1],
                                                  [False, False], delays, key, 4, last), (1, 3))
        with self.assertRaises(ValueError):
            validate_canonical_tile([1], [0], [0], [False], delays, key, 4, last)

    def test_empty_and_exact_conditional_bytes(self):
        self.assertEqual(validate_canonical_layout([], [], (), 4, []), 0)
        self.assertEqual(removed_group_payload_bytes(0), 0)
        self.assertEqual(removed_group_payload_bytes(1), 28)
        self.assertEqual(removed_group_payload_bytes(1_048_576), 29_360_128)
        for invalid in (-1, False, 1.2):
            with self.assertRaises(ValueError):
                removed_group_payload_bytes(invalid)

    def test_exact_pins_and_common_preparation_prefix(self):
        root = Path(__file__).resolve().parents[1]
        for name, expected in SOURCE_PINS.items():
            raw = (root / name).read_bytes()
            actual = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
            self.assertEqual(actual, expected, name)

        def method(path, cls, fn):
            node = ast.parse(path.read_text(encoding="utf-8"))
            target = next(x for x in node.body if isinstance(x, ast.ClassDef) and x.name == cls)
            return next(x for x in target.body if isinstance(x, ast.FunctionDef) and x.name == fn)

        original = method(root / "core/execution/prepared_heterogeneous_circuit.py",
                          "PreparedFixedCircuit", "_prepare")
        new = method(root / "core/execution/canonical_active_csr.py",
                     "CanonicalActiveCSRFixedCircuit", "_prepare")
        boundary = next(i + 1 for i, s in enumerate(original.body)
                        if isinstance(s, ast.Assign) and
                        any(isinstance(t, ast.Attribute) and t.attr == "_global_order" for t in s.targets))
        self.assertEqual([ast.dump(s) for s in original.body[:boundary]],
                         [ast.dump(s) for s in new.body[1:boundary + 1]])
        # Source is directly prepared, not a call to the original group
        # builder followed by release of its fully materialized copies.
        tail = new.body[boundary + 1:]
        appends = [n for s in tail for n in ast.walk(s)
                   if isinstance(n, ast.Call) and ast.unparse(n.func) == "self._groups.append"]
        self.assertEqual(len(appends), 1)
        self.assertEqual(ast.unparse(appends[0].args[0]),
                         "(delay, inhibitory, None, None, None, None)")
        self.assertFalse(any(isinstance(n, ast.Call) and "_prepare" in ast.unparse(n.func)
                             for s in tail for n in ast.walk(s)))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires CPU PyTorch")
class TinyCanonicalEngineTests(unittest.TestCase):
    @staticmethod
    def config(empty=False):
        import torch
        from core.adaptive_dynamics import AdExParameters
        from core.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from core.sparse_connectivity import SparseConnectivity
        neurons = HeterogeneousAdExConfiguration(tuple(f"n{i}" for i in range(4)),
                                                  (AdExParameters(),) * 4)
        pre = [2, 0, 2, 1, 0, 1, 2, 3, 0, 2, 3]
        post = [3, 1, 3, 2, 1, 0, 3, 0, 3, 0, 0]
        weight = [.5, .25, 1e-5, .6, -0., .9, .3, .2, .01, .1, .4]
        flags = [False, True, False, False, True, True, False, False, False, True, False]
        delay = (2, 1, 2, 1, 1, 2, 2, 1, 2, 1, 1)
        if empty:
            pre, post, weight, flags, delay = [], [], [], [], ()
        graph = SparseConnectivity(torch.tensor(pre, dtype=torch.int64),
                                   torch.tensor(post, dtype=torch.int64),
                                   torch.tensor(weight, dtype=torch.float32),
                                   torch.tensor(flags, dtype=torch.bool), 4, 4)
        return HeterogeneousCircuitConfiguration(neurons, graph, delay, .2)

    @staticmethod
    def engines(cfg):
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        from core.execution.canonical_active_csr import CanonicalActiveCSRFixedCircuit
        return (PreparedFixedCircuit(cfg, projection_mode="active_csr"),
                CanonicalActiveCSRFixedCircuit(cfg))

    @staticmethod
    def drive():
        import torch
        x = torch.full((6, 2, 4), 350., dtype=torch.float32)
        x[0, 0, :2] = 1e6
        x[1, 1, 2:] = 1e6
        x[3, 0, 2:] = 1e6
        return x

    def equal_tensor(self, x, y):
        import torch
        self.assertTrue(torch.equal(x, y))
        if x.is_floating_point():
            self.assertTrue(torch.equal(torch.signbit(x), torch.signbit(y)))

    def equal_trace(self, a, b):
        for n in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
            self.equal_tensor(getattr(a, n), getattr(b, n))
        s, t = a.final_state, b.final_state
        self.assertEqual(s.config_fingerprint, t.config_fingerprint)
        self.assertEqual(s.neuron.logical_step, t.neuron.logical_step)
        self.assertIsNone(s.plasticity)
        self.assertIsNone(t.plasticity)
        for x, y in [(s.neuron.neuron.voltage_mV, t.neuron.neuron.voltage_mV),
                     (s.neuron.neuron.adaptation_pA, t.neuron.neuron.adaptation_pA),
                     (s.synapse.excitatory_nS, t.synapse.excitatory_nS),
                     (s.synapse.inhibitory_nS, t.synapse.inhibitory_nS),
                     (s.pending_excitatory_nS, t.pending_excitatory_nS),
                     (s.pending_inhibitory_nS, t.pending_inhibitory_nS)]:
            self.equal_tensor(x, y)

    def test_exact_group_projection_every_activity_mask(self):
        import torch
        base, cand = self.engines(self.config())
        self.assertEqual(len(base._groups), len(cand._groups))
        self.assertTrue(any(not torch.equal(order, rows.index_select(0, order))
                            for (_, _, rows, *_), (order, _) in zip(base._groups, base._outgoing, strict=True)))
        current = torch.zeros((2, 4), dtype=torch.float32)
        for mask in range(16):
            active = [torch.tensor([i for i in range(4) if mask & (1 << i)], dtype=torch.int64),
                      torch.tensor([i for i in range(4) if not mask & (1 << i)], dtype=torch.int64)]
            for group, ((_, _, rows, _, post, wgt), (old_order, old_ptr)) in enumerate(
                    zip(base._groups, base._outgoing, strict=True)):
                new_order, new_ptr = cand._outgoing[group]
                self.equal_tensor(rows.index_select(0, old_order), new_order)
                self.equal_tensor(old_ptr, new_ptr)
                self.equal_tensor(base._project_active_group(current, active, rows, post, wgt, None, group),
                                  cand._project_active_group(current, active, None, None, None, None, group))

    def test_named_backing_payload_and_no_cached_group_tensors(self):
        from evaluation.fixed_cpu_storage_inventory import fixed_cpu_inventory, summarize_named_tensors
        cfg = self.config()
        base, cand = self.engines(cfg)
        before, after = fixed_cpu_inventory(base), summarize_named_tensors(cand._retained_slots())
        edge_count = cfg.connectivity.edge_count
        removed = {"group.row_indices": 8 * edge_count, "group.pre_indices": 8 * edge_count,
                   "group.post_indices": 8 * edge_count, "group.weights_nS": 4 * edge_count}
        self.assertEqual(set(before["by_name"]) - set(after["by_name"]), set(removed))
        self.assertFalse(set(after["by_name"]) - set(before["by_name"]))
        for name, n in removed.items():
            self.assertEqual(before["by_name"][name]["unique_backing_bytes"], n)
            self.assertEqual(before["by_name"][name]["logical_tensor_bytes"], n)
        for name in after["by_name"]:
            self.assertEqual(before["by_name"][name], after["by_name"][name], name)
        delta = removed_group_payload_bytes(edge_count)
        for key in ("unique_named_backing_bytes", "logical_tensor_bytes"):
            self.assertEqual(before[key] - after[key], delta)
        self.assertEqual(before["cross_name_overlap_bytes"], after["cross_name_overlap_bytes"])
        self.assertTrue(all(all(v is None for v in group[2:]) for group in cand._groups))
        self.assertEqual(sum(t.numel() for t, _ in cand._outgoing), edge_count)

    def test_full_trace_and_cross_path_checkpoint(self):
        base, cand = self.engines(self.config())
        x = self.drive()
        # Force a tile boundary within the same source on this tiny case;
        # production uses 4,096 IDs per tile, identical predicate.
        with patch("core.execution.canonical_active_csr.VALIDATION_TILE", 2):
            a, b = base.simulate(x), cand.simulate(x)
        self.equal_trace(a, b)
        self.assertTrue(bool(a.spikes.any()))
        self.assertTrue(bool((a.excitatory_current_pA != 0).any()) or
                        bool((a.inhibitory_current_pA != 0).any()))
        a, b = base.simulate(x[:3]), cand.simulate(x[:3])
        self.equal_trace(a, b)
        self.equal_trace(base.simulate(x[3:], initial_state=b.final_state),
                         cand.simulate(x[3:], initial_state=a.final_state))
        with self.assertRaises(ValueError):
            cand.simulate(x[3:], initial_state=replace(a.final_state, config_fingerprint="foreign"))

    def test_empty_graph_and_original_default_unchanged(self):
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        cfg = self.config(empty=True)
        base, cand = self.engines(cfg)
        self.assertFalse(cand._groups)
        self.assertFalse(cand._outgoing)
        self.equal_trace(base.simulate(self.drive()), cand.simulate(self.drive()))
        default = PreparedFixedCircuit(cfg)
        self.assertEqual(default._projection_mode, "dense")
        self.assertIs(type(default), PreparedFixedCircuit)

    def test_caller_ownership_signed_zero_and_guard_rejection(self):
        cfg = self.config()
        base, cand = self.engines(cfg)
        cfg.connectivity.weights_nS[0] = .95
        cfg.connectivity.post_indices[0] = 2
        self.equal_trace(base.simulate(self.drive()), cand.simulate(self.drive()))
        owned = cand._config.connectivity.weights_nS
        import torch
        self.assertTrue(bool(torch.signbit(owned[4])))
        self.assertTrue(bool(cand._weight_sign_guard[4]))
        owned[4] = 0.
        with self.assertRaisesRegex(ValueError, "static graph changed"):
            cand.simulate(self.drive())

    def test_exact_order_pointer_and_binding_mutation_refuse(self):
        _, cand = self.engines(self.config())
        index = next(i for i, (order, _) in enumerate(cand._outgoing) if order.numel() >= 2)
        cand._outgoing[index][0][1] = cand._outgoing[index][0][0]
        with self.assertRaisesRegex(ValueError, "canonical CSR row"):
            cand.simulate(self.drive())
        _, cand = self.engines(self.config())
        cand._outgoing[0][1][0] = 1
        with self.assertRaisesRegex(ValueError, "CSR pointer"):
            cand.simulate(self.drive())
        _, cand = self.engines(self.config())
        order, ptr = cand._outgoing[0]
        cand._outgoing[0] = (order.clone(), ptr)
        with self.assertRaisesRegex(ValueError, "tensor binding"):
            cand.simulate(self.drive())

    def test_post_chunk_rejection_and_unsupported_profile(self):
        from core.execution.canonical_active_csr import CanonicalActiveCSRFixedCircuit
        from core.synaptic_plasticity import PairSTDPParameters
        cfg = self.config()
        _, cand = self.engines(cfg)
        run = cand._run_tensor_chunk

        def mutate_after(*a, **kw):
            result = run(*a, **kw)
            cand._outgoing[0][1][0] = 1
            return result

        with patch.object(cand, "_run_tensor_chunk", side_effect=mutate_after):
            with self.assertRaisesRegex(ValueError, "CSR pointer"):
                cand.simulate(self.drive())
        # Non-finite/malformed requests and non-fixed configs never become
        # unsupported fallback paths.
        _, cand = self.engines(cfg)
        with self.assertRaises(ValueError):
            cand.simulate(self.drive()[:0])
        with self.assertRaises(ValueError):
            cand.simulate(self.drive().double())
        learning = replace(cfg, plasticity_parameters=PairSTDPParameters())
        with self.assertRaises(ValueError):
            CanonicalActiveCSRFixedCircuit(learning)
