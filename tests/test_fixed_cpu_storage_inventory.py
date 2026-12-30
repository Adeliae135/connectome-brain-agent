"""Fabricated fixtures only: no source data, device allocation or timing benchmark."""
from dataclasses import replace
import importlib.util
import sys
import unittest
from evaluation import fixed_cpu_storage_inventory as inv


class Spans(unittest.TestCase):
    def test_alias_views_and_incomplete_overlap(self):
        rows = [("graph.weights", 100, 16, 16), ("graph.weights", 100, 16, 8),
                ("checkpoint.alias", 108, 16, 16), ("empty", 0, 0, 0)]
        report = inv._summarize_spans(rows)
        self.assertEqual(report, inv._summarize_spans(reversed(rows)))
        self.assertEqual(report["unique_named_backing_bytes"], 24)
        self.assertEqual(report["cross_name_overlap_bytes"], 8)
        self.assertEqual(report["logical_tensor_bytes"], 40)
        self.assertEqual(report["by_name"]["graph.weights"],
                         dict(tensor_slots=2, logical_tensor_bytes=24, unique_backing_bytes=16))
        self.assertEqual(report["by_name"]["empty"]["unique_backing_bytes"], 0)
        self.assertNotIn("address", str(report))

    def test_repeated_and_nested_and_touching(self):
        spans = [(21, 23), (9, 31), (10, 20), (31, 35), (8, 9), (50, 55)]
        self.assertEqual(inv._union_bytes(spans), 32)
        report = inv._summarize_spans([("zero_view", 10, 16, 0)])
        self.assertEqual(report["unique_named_backing_bytes"], 16)
        self.assertEqual(report["logical_tensor_bytes"], 0)
        self.assertEqual(inv._summarize_spans([])["unique_named_backing_bytes"], 0)

    def test_reject_bad_extents(self):
        for name, start, length, logical in [
            ("x", 0, 8, 1), ("x", 0, 0, 1), ("x", -1, 1, 1), ("x", True, 8, 1),
            ("x", 8, -1, 1), ("x", 8, 1, -1), ("white space", 8, 1, 1), ("", 8, 1, 1),
        ]:
            with self.subTest(name=name, start=start, length=length, logical=logical):
                with self.assertRaises(ValueError):
                    inv._summarize_spans([(name, start, length, logical)])

    def test_limit(self):
        with self.assertRaisesRegex(ValueError, "too many"):
            inv._summarize_spans(("row", 0, 0, 0) for _ in range(inv.MAX_SLOTS + 1))

    def test_group_arity_and_semantic_fields(self):
        g = (3, False, "rows", "pre", "post", "weights")
        outgoing = [("order", "ptr")]
        self.assertEqual(dict(inv._group_slots([g], outgoing)), {
            "group.row_indices": "rows", "group.pre_indices": "pre",
            "group.post_indices": "post", "group.weights_nS": "weights",
            "csr.order": "order", "csr.ptr": "ptr",
        })
        for groups, csr in [([g[:-1]], outgoing), ([g], []),
                            ([(True, *g[1:])], outgoing), ([(3, 0, *g[2:])], outgoing)]:
            with self.assertRaises(ValueError):
                list(inv._group_slots(groups, csr))


class LinuxStatus(unittest.TestCase):
    def test_os_units(self):
        report = inv._parse_linux_status("Name: test\nVmHWM:\t20 kB\nVmRSS:\t12 kB\n")
        self.assertEqual(report, dict(current_process_rss_bytes=12288,
                                      process_lifetime_peak_rss_bytes=20480))

    def test_unavailable_or_bad_is_not_zero(self):
        for status in ["", "VmRSS: 1 kB", "VmRSS: 1 MB\nVmHWM: 1 kB",
                       "VmRSS: -1 kB\nVmHWM: 2 kB", "VmRSS: 2 kB\nVmHWM: 1 kB",
                       "VmRSS: 1 kB\nVmRSS: 1 kB\nVmHWM: 2 kB"]:
            with self.subTest(status=status), self.assertRaises(ValueError):
                inv._parse_linux_status(status)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_actual_os_reader_not_a_timing_measurement(self):
        m = inv.linux_process_memory()
        self.assertGreater(m["current_process_rss_bytes"], 0)
        self.assertGreaterEqual(m["process_lifetime_peak_rss_bytes"], m["current_process_rss_bytes"])


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires CPU PyTorch")
class TinyTorch(unittest.TestCase):
    def test_strided_and_empty_views(self):
        import torch
        value = torch.arange(8, dtype=torch.float32)
        report = inv.summarize_named_tensors([("even", value[::2]), ("odd", value[1::2]),
                                               ("empty_view", value[:0])])
        self.assertEqual(report["logical_tensor_bytes"], 32)
        self.assertEqual(report["unique_named_backing_bytes"], 32)
        self.assertEqual(report["by_name"]["even"]["unique_backing_bytes"], 32)
        self.assertEqual(report["cross_name_overlap_bytes"], 64)

    @staticmethod
    def engine(mode="active_csr"):
        import torch
        from core.adaptive_dynamics import AdExParameters
        from core.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from core.sparse_connectivity import SparseConnectivity
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        neurons = HeterogeneousAdExConfiguration(("e", "i", "target"),
                                                  tuple(AdExParameters() for _ in range(3)))
        graph = SparseConnectivity(torch.tensor([0, 0, 1, 0, 1], dtype=torch.int64),
                                   torch.tensor([2, 2, 2, 1, 2], dtype=torch.int64),
                                   torch.tensor([.2, .4, .3, -0., .1], dtype=torch.float32),
                                   torch.tensor([False, False, True, False, True]), 3, 3)
        cfg = HeterogeneousCircuitConfiguration(neurons, graph, (1, 3, 3, 2, 1), .2)
        return PreparedFixedCircuit(cfg, projection_mode=mode)

    def test_graph_checkpoint_and_real_distinct_roles(self):
        import torch
        engine = self.engine()
        r = inv.fixed_cpu_inventory(engine)
        for name, size in [("graph.weights_nS", 20), ("guard.weights_nS", 20),
                           ("guard.weight_sign", 5), ("group.weights_nS", 20),
                           ("group.post_indices", 40)]:
            self.assertEqual(r["by_name"][name]["unique_backing_bytes"], size, name)
        self.assertFalse(r["checkpoint_included"])
        st = engine.simulate(torch.zeros(1, 1, 3, dtype=torch.float32)).final_state
        r2 = inv.fixed_cpu_inventory(engine, checkpoint=st)
        self.assertTrue(r2["checkpoint_included"])
        self.assertEqual(r2["by_name"]["checkpoint.voltage_mV"]["logical_tensor_bytes"], 12)
        with self.assertRaises(ValueError):
            inv.fixed_cpu_inventory(engine, checkpoint=replace(st, config_fingerprint="not-the-bound-graph"))

    def test_signed_zero_mutation_and_unsupported_profile(self):
        with self.assertRaises(ValueError):
            inv.fixed_cpu_inventory(self.engine("dense"))
        eng = self.engine()
        eng._config.connectivity.weights_nS[3] = 0.0
        with self.assertRaisesRegex(ValueError, "static graph changed"):
            inv.fixed_cpu_inventory(eng)


if __name__ == "__main__":
    unittest.main()
