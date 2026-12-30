"""Fabricated-only unit tests for the bounded scaling experiment."""
from collections import Counter
import copy
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation import fixed_cpu_storage_scaling as scaling


def example(case):
    return {
        "case": case.name, "neurons": case.neurons, "degree": case.degree, "edges": case.edges,
        "groups": 4, "max_delay": 2, "batch": 2, "steps": 4,
        "engine": scaling.predicted(case), "engine_plus_checkpoint": scaling.predicted(case, True),
        "rss": {phase: {"current_process_rss_bytes": 4096, "process_lifetime_peak_rss_bytes": 8192}
                for phase in scaling.OS_PHASES},
        "source_pins": scaling.SOURCE_PINS, "checkpoint_logical_step": 4,
        "configuration_fingerprint": "a" * 64,
        "torch_version": "dummy", "python_version": "dummy",
    }


class ModelCases(unittest.TestCase):
    def test_exact_names_sizes_and_fixed_topology(self):
        for case in scaling.CASES:
            with self.subTest(case=case):
                pre, post, w, inh, delay = scaling._topology(case)
                self.assertEqual(len(pre), case.edges)
                self.assertEqual(len(set(zip(pre, post))), case.edges)
                self.assertTrue(all(a != b and 0 <= a < case.neurons and 0 <= b < case.neurons
                                    for a, b in zip(pre, post)))
                self.assertEqual(set(w), {.25})
                self.assertEqual(set(Counter(zip(delay, inh)).values()), {case.edges // 4})
                self.assertEqual(set(Counter(pre).values()), {case.degree})
                self.assertEqual(set(Counter(post).values()), {case.degree})
                # All outgoing edges of a source obey the same synthetic polarity.
                self.assertTrue(all(flag == bool(a % 2) for a, flag in zip(pre, inh)))
        unsupported = scaling.Case("other", 128, 4)
        with self.assertRaises(ValueError):
            scaling._topology(unsupported)
        with self.assertRaises(ValueError):
            scaling.predicted(unsupported)

    def test_named_prediction_totals_and_controls(self):
        cases = scaling.CASES
        totals = [scaling.predicted(c)["unique_named_backing_bytes"] for c in cases]
        checkpoint_totals = [scaling.predicted(c, True)["unique_named_backing_bytes"] for c in cases]
        self.assertEqual(totals, [49704, 198696, 684072])
        self.assertEqual(checkpoint_totals, [57896, 231464, 716840])
        self.assertEqual(totals[1] - 40, 4 * (totals[0] - 40))
        self.assertEqual(totals[2] - totals[1], 79 * (cases[2].edges - cases[1].edges))
        names = scaling.predicted(cases[2])["by_name"]
        self.assertEqual(names["graph.weights_nS"]["unique_backing_bytes"], 4 * cases[2].edges)
        self.assertEqual(names["group.weights_nS"]["unique_backing_bytes"], 4 * cases[2].edges)
        self.assertEqual(names["group.post_indices"]["unique_backing_bytes"], 8 * cases[2].edges)
        self.assertEqual(names["guard.weight_sign"]["unique_backing_bytes"], cases[2].edges)
        self.assertEqual(names["csr.ptr"]["unique_backing_bytes"], 32 * (cases[2].neurons + 1))

    def test_prediction_disagreement_not_silently_promoted(self):
        case = scaling.CASES[0]
        good = scaling.predicted(case)
        scaling._compare(good, case, False)
        bad = copy.deepcopy(good)
        bad["by_name"]["group.weights_nS"]["unique_backing_bytes"] *= 2
        with self.assertRaisesRegex(ValueError, "group.weights_nS"):
            scaling._compare(bad, case, False)
        bad = copy.deepcopy(good)
        bad["cross_name_overlap_bytes"] = 4
        with self.assertRaises(ValueError):
            scaling._compare(bad, case, False)


class ReceiptTests(unittest.TestCase):
    def test_reject_malformed_receipt_and_hwm(self):
        case = scaling.CASES[0]
        valid = example(case)
        scaling._validate_result(valid, case)
        for mutation in (
            lambda r: r.pop("engine_plus_checkpoint"),
            lambda r: r.update({"checkpoint_logical_step": 3}),
            lambda r: r.update({"source_pins": {}}),
            lambda r: r.update({"configuration_fingerprint": "z" * 64}),
            lambda r: r["rss"].pop(scaling.OS_PHASES[0]),
            lambda r: r["rss"][scaling.OS_PHASES[-1]].update(
                {"process_lifetime_peak_rss_bytes": 4096}),
            lambda r: r["rss"][scaling.OS_PHASES[-1]].update(
                {"current_process_rss_bytes": 0}),
        ):
            modified = copy.deepcopy(valid)
            mutation(modified)
            with self.subTest(modified=mutation), self.assertRaises(ValueError):
                scaling._validate_result(modified, case)

    def test_worker_timeout_not_retried(self):
        case = scaling.CASES[0]
        with patch.object(scaling.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired("worker", scaling.WORKER_TIMEOUT_S)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                scaling._launch(case)
            run.assert_called_once()

    def test_worker_failure_receipt_keeps_case_reason(self):
        case = scaling.CASES[0]
        with patch.object(scaling.subprocess, "run", return_value=SimpleNamespace(
            returncode=2, stderr="named-storage prediction mismatch",
        )) as run:
            with self.assertRaisesRegex(RuntimeError, "base failed: named-storage prediction mismatch"):
                scaling._launch(case)
            run.assert_called_once()

    def test_git_blob_pin_rejects_changed_bytes(self):
        self.assertEqual(scaling._blob_sha(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        class FakeRoot:
            def __init__(self, raw):
                self.raw = raw

            def __truediv__(self, path):
                return self

            def is_file(self):
                return True

            def stat(self):
                return SimpleNamespace(st_size=len(self.raw))

            def read_bytes(self):
                return self.raw

        with patch.object(scaling, "SOURCE_PINS", {"f": scaling._blob_sha(b"correct")}):
            scaling._verify_pins(FakeRoot(b"correct"))
            with self.assertRaisesRegex(ValueError, "pinned source changed"):
                scaling._verify_pins(FakeRoot(b"changed"))


if __name__ == "__main__":
    unittest.main()
