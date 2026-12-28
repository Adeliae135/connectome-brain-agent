import copy
import hashlib
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data/empirical/human_patchseq/finer_streamed_stochastic_synthetic_numerics_qc.json"
spec = importlib.util.spec_from_file_location("guard", ROOT / "scripts/validate_finer_streamed_stochastic_synthetic_numerics.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
a = json.loads(P.read_text(encoding="utf-8"))


class HistoricalFinerStreamed(unittest.TestCase):
    def change(self, path, value):
        c = copy.deepcopy(a)
        q = c
        for k in path[:-1]:
            q = q[k]
        q[path[-1]] = value
        return c

    def test_actual(self):
        self.assertTrue(g.validate(a))

    def test_exact_historical_bytes(self):
        self.assertEqual(len(P.read_bytes()), 7329)
        self.assertEqual(hashlib.sha256(P.read_bytes()).hexdigest(),
                         "b540422eafbd03809b9b08ca605dc80f444749e19cff1dc3366c3ab0b0093e36")

    def test_computed_resource_ratios_and_limits(self):
        for path, val in [
            (["ratios", "new_over_previous_wall"], 1),
            (["ratios", "peak_RSS_reduction_fraction"], .99),
            (["new_finer_streamed_compiled", "wall_s"], 121),
            (["new_finer_streamed_compiled", "CPU_s"], float("nan")),
            (["new_finer_streamed_compiled", "peak_RSS_KiB"], 131073),
            (["new_finer_streamed_compiled", "full_stages"], 7),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                g.validate(self.change(path, val))

    def test_unchanged_grid_and_comparison_scope(self):
        for path, val in [
            (["ratios", "same_dt_kernel_speedup_claim"], True),
            (["ratios", "hardware_only_claim"], True),
            (["ratios", "cross_grid_same_Brownian_paths_claim"], True),
            (["new_finer_streamed_compiled", "primary_dt_ms"], .02),
            (["workload", "finer_steps"], 2727000),
            (["guard", "event_match_window_ms"], .2),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                g.validate(self.change(path, val))

    def test_independent_integer_event_and_mask_counts(self):
        for key, val in [
            ("matched_events", 11),
            ("matched_events", 10),
            ("event_f1_0_1ms", .81),
            ("valid_samples", 2722924),
            ("compared_samples", 2727000),
            ("conditional_first_abs_ms", .021),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.validate(self.change(["guard", "path_aggregate_results", 0, key], val))

    def test_gate_and_aggregate_consistency(self):
        for path, val in [
            (["guard", "path_aggregate_results", 0, "pass"], True),
            (["guard", "path_aggregate_results", 0, "event_pass"], True),
            (["guard", "path_aggregate_results", 0, "failures"], []),
            (["guard", "paired_pass"], 8),
            (["guard", "pooled_event_F1"], 1),
            (["guard", "mean_per_path_F1"], 1),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                g.validate(self.change(path, val))

    def test_no_qualification_or_data_access_claim(self):
        for path, val in [
            (["claims", "actual_fit"], True),
            (["claims", "model_promotion"], True),
            (["claims", "strict_numerical_qualification"], True),
            (["claims", "source_or_observed_waveform_values_read"], 1),
            (["claims", "holdout_response_values_read"], 1),
            (["claims", "source_identifier"], "private"),
            (["synthetic_selection", "synthetic_candidate_selected"], True),
            (["synthetic_selection", "waveform_all_draw_voltage_guard"], True),
            (["claims", "no_fallback_or_rerun"], False),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                g.validate(self.change(path, val))


if __name__ == "__main__":
    unittest.main(verbosity=2)
