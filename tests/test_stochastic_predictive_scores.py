"""Manufactured immutable forecasts only; no data source, fitting or simulator."""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from data.empirical.human_patchseq import count_distribution as old_count
import evaluation.stochastic_predictive_scores as m


def _fixture(draws=((0.0, 2.0),), observed=(1.0, 0.0),
             pred_events=((0, 3),), actual=(2,), *,
             cell="cell-a", condition="command-a", sweep="sweep-a", spec=None):
    if spec is None:
        spec = m.WindowSpec("whole", 0, 4, tuple(range(len(observed))), 2)
    design = m.EnsembleDesign("point" if len(draws) == 1 else "independent",
                              tuple(f"{i + 1:064x}" for i in range(len(draws))))
    f = m.FrozenForecast(cell, condition, sweep, design,
                         (m.ForecastWindow(spec, draws, pred_events),))
    o = m.HeldObservation(cell, condition, sweep,
                          (m.ObservedWindow(spec, observed, actual),))
    return f, o


def _score(f, o):
    # Only manufactured test fixtures may self-pin here. A real expected
    # digest must originate from an independent pre-outcome freeze.
    return m.score_sweep(f, o, expected_forecast_sha256=m.forecast_sha256(f))


def _metrics(f, o):
    return dict(_score(f, o).metrics)


def _pair_oracle(xs, y, fair):
    n = len(xs)
    first = sum(abs(x - y) for x in xs) / n
    if n == 1:
        return first
    pairs = sum(abs(x - z) for i, x in enumerate(xs)
                for j, z in enumerate(xs) if i != j)
    return first - pairs / (2 * n * (n - 1 if fair else n))


class Scores(unittest.TestCase):
    def test_deterministic_point_mass_exact(self):
        f, o = _fixture()
        s = _score(f, o)
        d = dict(s.metrics)
        self.assertEqual(d["voltage_crps_empirical_mV"], 1.5)
        self.assertEqual(d["voltage_crps_fair_mV"], 1.5)
        self.assertEqual(d["voltage_mean_bias_mV"], .5)
        self.assertAlmostEqual(d["voltage_rmse_of_mean_mV"], math.sqrt(2.5))
        self.assertAlmostEqual(d["voltage_root_expected_mse_mV"], math.sqrt(2.5))
        self.assertEqual(d["count_rps_empirical"], 1.)
        self.assertEqual(d["count_crps_fair"], 1.)
        self.assertEqual(d["first_brier_empirical"], .5)
        self.assertEqual(d["first_brier_fair"], .5)
        self.assertEqual(d["bin_event_brier_empirical"], .5)
        self.assertEqual(d["bin_event_brier_fair"], .5)
        self.assertEqual(s.windows[0].no_fire_probability, 0.)
        self.assertEqual(s.windows[0].observed_count, 1)
        for level in (50, 80, 95):
            self.assertEqual(d[f"coverage_{level}"], 0.)
            self.assertEqual(d[f"width_{level}_mV"], 0.)

    def test_identical_three_draws_nextafter_exact_zero(self):
        y = math.nextafter(1.5, math.inf)
        f, o = _fixture(((y,), (y,), (y,)), (y,), ((), (), ()), ())
        d = _metrics(f, o)
        for name in ("voltage_crps_empirical_mV", "voltage_crps_fair_mV",
                     "voltage_mean_bias_mV", "voltage_rmse_of_mean_mV",
                     "voltage_root_expected_mse_mV"):
            self.assertEqual(d[name], 0.)
        for level in (50, 80, 95):
            self.assertEqual(d[f"coverage_{level}"], 1.)
            self.assertEqual(d[f"width_{level}_mV"], 0.)

    def test_two_independent_draws_fair_not_empirical(self):
        f, o = _fixture(((0.,), (2.,)), (1.,), ((), (0, 2)), (1,))
        s = _score(f, o)
        d = dict(s.metrics)
        self.assertEqual(d["voltage_crps_empirical_mV"], .5)
        self.assertEqual(d["voltage_crps_fair_mV"], 0.)
        self.assertEqual(d["voltage_rmse_of_mean_mV"], 0.)
        self.assertEqual(d["voltage_root_expected_mse_mV"], 1.)
        self.assertEqual(d["count_rps_empirical"], .5)
        self.assertEqual(d["count_crps_fair"], 0.)
        self.assertEqual(s.windows[0].no_fire_probability, .5)
        for prefix in ("first_brier", "no_fire_brier", "bin_event_brier"):
            self.assertEqual(d[prefix + "_empirical"], .25)
            self.assertEqual(d[prefix + "_fair"], 0.)
        for level in (50, 80, 95):
            self.assertEqual(d[f"coverage_{level}"], 1.)
            self.assertEqual(d[f"width_{level}_mV"], 2.)

    def test_sorted_cdf_matches_pair_oracle_and_existing_count(self):
        xs = (-4., -1., -1., 5.)  # identical numeric draws are allowed
        events = ((), (0,), (1,), (0, 1, 2))
        f, o = _fixture(tuple((x,) for x in xs), (2.,), events, (0, 3))
        d = _metrics(f, o)
        counts = tuple(map(len, events))
        for suffix, observed, values, empirical, fair in (
            ("voltage", 2., xs, "voltage_crps_empirical_mV", "voltage_crps_fair_mV"),
            ("count", 2, counts, "count_rps_empirical", "count_crps_fair"),
        ):
            with self.subTest(kind=suffix):
                self.assertAlmostEqual(d[empirical], _pair_oracle(values, observed, False))
                self.assertAlmostEqual(d[fair], _pair_oracle(values, observed, True))
        existing = old_count.distribution([(k, 1.) for k in counts])
        self.assertAlmostEqual(d["count_rps_empirical"], existing.crps(2))

    def test_first_and_no_fire_exact_boundary(self):
        f, o = _fixture(((0.,), (0.,)), (0.,), ((), (3,)), ())
        d = _metrics(f, o)
        self.assertEqual(d["first_brier_empirical"], .25 / 4)
        self.assertEqual(d["first_brier_fair"], 0.)
        self.assertEqual(d["no_fire_brier_empirical"], .25)
        self.assertEqual(d["no_fire_brier_fair"], 0.)
        for predicted, actual, expected_first, expected_none in (
            ((3,), (), .25, 1.), ((), (), 0., 0.),
            ((), (0,), 1., 1.), ((0,), (3,), .75, 0.),
        ):
            f, o = _fixture(((0.,),), (0.,), (predicted,), actual)
            d = _metrics(f, o)
            self.assertEqual(d["first_brier_empirical"], expected_first)
            self.assertEqual(d["first_brier_fair"], expected_first)
            self.assertEqual(d["no_fire_brier_fair"], expected_none)

    def test_first_cdf_shifted_near_max_index_integer_oracle(self):
        start = m.MAX_INDEX - 4
        stop = m.MAX_INDEX
        events = ((), (start,), (stop - 1,))
        actual = (start + 1,)
        spec = m.WindowSpec("whole", start, stop, (start,), 2)
        f, o = _fixture(((0.,), (0.,), (0.,)), (0.,), events, actual, spec=spec)
        d = _metrics(f, o)
        issued = fair = 0
        for tick in range(start, stop):
            truth = bool(actual and actual[0] <= tick)
            misses = sum(bool(e and e[0] <= tick) != truth for e in events)
            issued += misses * misses
            fair += misses * (misses - 1)
        self.assertEqual(d["first_brier_empirical"], issued / (3 * 3 * 4))
        self.assertEqual(d["first_brier_fair"], fair / (3 * 2 * 4))
        f0, o0 = _fixture(((0.,), (0.,), (0.,)), (0.,), ((), (0,), (3,)), (1,))
        d0 = _metrics(f0, o0)
        for name in m.EVENT_METRICS:
            self.assertEqual(d[name], d0[name])

    def test_bin_event_occupancy_not_count(self):
        f, o = _fixture(((0.,),), (0.,), ((0, 1),), (2, 3))
        d = _metrics(f, o)
        self.assertEqual(d["count_rps_empirical"], 0.)
        self.assertEqual(d["bin_event_brier_empirical"], 1.)
        self.assertEqual(d["bin_event_brier_fair"], 1.)

    def test_exact_nearest_rank_and_inclusive_endpoints(self):
        f, o = _fixture(((0.,), (1.,), (2.,), (3.,)), (3.,),
                        ((), (), (), ()), ())
        d = _metrics(f, o)
        self.assertEqual((d["coverage_50"], d["width_50_mV"]), (0., 2.))
        self.assertEqual((d["coverage_80"], d["width_80_mV"]), (1., 3.))
        self.assertEqual((d["coverage_95"], d["width_95_mV"]), (1., 3.))

    def test_window_weight_not_tick_weight_and_explicit_event_only(self):
        a = m.WindowSpec("one", 0, 2, (0,), 1)
        b = m.WindowSpec("three", 2, 6, (2, 3, 4), 2)
        c = m.WindowSpec("event-only", 6, 8, (), 1)
        f, o = _fixture(((2.,),), (0.,), ((),), (), spec=a)
        f = replace(f, windows=f.windows + (m.ForecastWindow(b, ((0., 0., 0.),), ((),)),
                                            m.ForecastWindow(c, ((),), ((7,),))))
        o = replace(o, windows=o.windows + (m.ObservedWindow(b, (0., 0., 0.), ()),
                                            m.ObservedWindow(c, (), ())))
        s = _score(f, o)
        d = dict(s.metrics)
        self.assertEqual(d["voltage_crps_fair_mV"], 1.)
        self.assertAlmostEqual(d["count_crps_fair"], 1 / 3)
        self.assertNotIn("voltage_crps_fair_mV", dict(s.windows[2].metrics))
        self.assertEqual(s.windows[2].spec.voltage_ticks, ())

    def test_forecast_hash_guard_before_outcome_and_signed_zero(self):
        f, o = _fixture(((-0.,),), (0.,), ((),), ())
        p = m.forecast_sha256(f)
        self.assertEqual(len(p), 64)
        self.assertEqual(_score(f, o).forecast_sha256, p)
        f2 = replace(f, windows=(replace(f.windows[0], voltage_mV=((0.,),)),))
        self.assertNotEqual(m.forecast_sha256(f2), p)

        class Poison:
            def __getattribute__(self, key):
                raise AssertionError("outcome accessed before exact freeze")

        with self.assertRaisesRegex(m.ScoreError, "forecast_differs"):
            m.score_sweep(f2, Poison(), expected_forecast_sha256=p)
        with self.assertRaisesRegex(m.ScoreError, "forecast_differs"):
            m.score_sweep(f, Poison(), expected_forecast_sha256="not-a-pin")
        with self.assertRaisesRegex(m.ScoreError, "forecast_differs"):
            m.score_sweep(f2, o, expected_forecast_sha256=p)

    def test_bad_draw_designs(self):
        f, o = _fixture(((0.,), (1.,)), (0.,), ((), ()), ())
        for design in (
            m.EnsembleDesign("point", f.design.draw_keys),
            m.EnsembleDesign("independent", (f.design.draw_keys[0],)),
            m.EnsembleDesign("independent", ("a" * 64, "a" * 64)),
            m.EnsembleDesign("independent", ("a" * 64, "G" * 64)),
            m.EnsembleDesign("weighted", f.design.draw_keys),
            m.EnsembleDesign("independent", list(f.design.draw_keys)),
        ):
            with self.subTest(design=design), self.assertRaises(m.ScoreError):
                _score(replace(f, design=design), o)

    def test_invalid_voltage_types_nonfinite_and_dimension(self):
        f, o = _fixture(((0.,),), (0.,), ((),), ())
        for value in (True, "0", None, math.nan, math.inf, -math.inf, 10 ** 500):
            with self.subTest(value=type(value)), self.assertRaises(m.ScoreError):
                _score(replace(f, windows=(replace(f.windows[0], voltage_mV=((value,),)),)), o)
            with self.assertRaises(m.ScoreError):
                _score(f, replace(o, windows=(replace(o.windows[0], voltage_mV=(value,)),)))
        for bad in ((), ((0., 1.),), ([0.],), [[0.]]):
            with self.assertRaises(m.ScoreError):
                _score(replace(f, windows=(replace(f.windows[0], voltage_mV=bad),)), o)
        with self.assertRaises(m.ScoreError):
            _score(f, replace(o, windows=(replace(o.windows[0], voltage_mV=()),)))
        huge, obs = _fixture(((1e308,),), (-1e308,), ((),), ())
        with self.assertRaises(m.ScoreError):
            _score(huge, obs)

    def test_integer_to_float_binding_must_be_exact(self):
        bad = 2 ** 53 + 1
        f, o = _fixture(((0.,),), (0.,), ((),), ())
        with self.assertRaisesRegex(m.ScoreError, "lossy_integer"):
            m.forecast_sha256(replace(f, windows=(replace(f.windows[0], voltage_mV=((bad,),)),)))
        with self.assertRaisesRegex(m.ScoreError, "lossy_integer"):
            _score(f, replace(o, windows=(replace(o.windows[0], voltage_mV=(bad,)),)))
        exact = 2 ** 53 + 2
        f, o = _fixture(((exact,), (exact,), (exact,)), (exact,), ((), (), ()), ())
        d = _metrics(f, o)
        self.assertEqual(d["voltage_mean_bias_mV"], 0.)
        self.assertEqual(d["voltage_crps_fair_mV"], 0.)
        self.assertEqual(d["voltage_root_expected_mse_mV"], 0.)

    def test_axis_identity_and_half_open_event_validation(self):
        f, o = _fixture(((0.,),), (0.,), ((),), ())
        spec = f.windows[0].spec
        for bad in (replace(spec, voltage_ticks=(4,)), replace(spec, voltage_ticks=(-1,)),
                    replace(spec, voltage_ticks=(True,)), replace(spec, voltage_ticks=(0, 0)),
                    replace(spec, voltage_ticks=[0]), replace(spec, bin_width_ticks=3),
                    replace(spec, start_tick=True), replace(spec, stop_tick=0)):
            with self.assertRaises(m.ScoreError):
                _score(replace(f, windows=(replace(f.windows[0], spec=bad),)), o)
        for events in ((-1,), (4,), (0, 0), (2, 1), (1.0,), (True,), [0]):
            with self.assertRaises(m.ScoreError):
                _score(replace(f, windows=(replace(f.windows[0], event_ticks=(events,)),)), o)
            with self.assertRaises(m.ScoreError):
                _score(f, replace(o, windows=(replace(o.windows[0], event_ticks=events),)))
        with self.assertRaisesRegex(m.ScoreError, "window_identity"):
            _score(f, replace(o, windows=(replace(o.windows[0], spec=replace(spec, voltage_ticks=(1,))),)))
        with self.assertRaisesRegex(m.ScoreError, "sweep_identity"):
            _score(f, replace(o, sweep_key="different"))
        with self.assertRaisesRegex(m.ScoreError, "window_identity_or_overlap"):
            _score(replace(f, windows=f.windows + f.windows), o)
        with self.assertRaisesRegex(m.ScoreError, "incomplete_window"):
            _score(f, replace(o, windows=()))

    def test_no_implicit_voltage_skip(self):
        spec = m.WindowSpec("event-only", 0, 4, (), 2)
        f, o = _fixture(((),), (), ((),), (), spec=spec)
        with self.assertRaisesRegex(m.ScoreError, "no_predeclared_voltage_support"):
            _score(f, o)

    def test_limits_never_truncate(self):
        f, o = _fixture()
        with patch.object(m, "MAX_VALUES", 3), self.assertRaisesRegex(m.ScoreError, "resource_limit"):
            _score(f, o)
        with patch.object(m, "MAX_TOTAL_EVENTS", 2), self.assertRaisesRegex(m.ScoreError, "resource_limit"):
            _score(f, o)
        with patch.object(m, "MAX_EVENTS", 1), self.assertRaises(m.ScoreError):
            _score(f, o)


def _group(cell, condition, n, error, *, observed=0., suffix=""):
    out = []
    for i in range(n):
        f, o = _fixture(((observed + error,),), (observed,), ((),), (),
                        cell=cell, condition=condition, sweep=f"{cell}-{condition}-{i}{suffix}")
        out.append(_score(f, o))
    return tuple(out)


class AggregationTests(unittest.TestCase):
    def test_equal_sweep_command_cell_means(self):
        scores = (_group("a", "short", 4, 0.) + _group("a", "long", 8, 2.)
                  + _group("b", "short", 4, 4.))
        expected = tuple(s.key for s in scores)
        summary = m.summarize_sweeps(scores, expected)
        self.assertEqual(summary["status"], "descriptive_only_no_biological_admission")
        self.assertEqual(summary["sweeps"], 16)
        self.assertEqual(summary["cells"][0]["means"]["voltage_crps_fair_mV"], 1.)
        self.assertEqual(summary["equal_cell_means"]["voltage_crps_fair_mV"], 2.5)
        self.assertEqual(m.summarize_sweeps(tuple(reversed(scores)), expected), summary)

    def test_roster_full_independent_repeats_and_no_duplicate(self):
        three = _group("a", "short", 3, 1.)
        with self.assertRaisesRegex(m.ScoreError, "insufficient_repeat"):
            m.summarize_sweeps(three, tuple(s.key for s in three))
        scores = _group("a", "short", 4, 1.)
        expected = tuple(s.key for s in scores)
        with patch.object(m, "MAX_ROSTER_AXIS_POINTS", 3), self.assertRaisesRegex(m.ScoreError, "roster_resource_limit"):
            m.summarize_sweeps(scores, expected)
        with self.assertRaisesRegex(m.ScoreError, "duplicate_planned"):
            m.summarize_sweeps(scores, expected[:-1] + (expected[0],))
        with self.assertRaisesRegex(m.ScoreError, "duplicate_actual"):
            m.summarize_sweeps(scores[:-1] + (scores[0],), expected)
        with self.assertRaisesRegex(m.ScoreError, "incomplete_exact"):
            m.summarize_sweeps(scores, expected[:-1] + (("a", "short", "extra"),))
        f, o = _fixture(((1.,),), (0.,), ((),), (), cell="a", condition="short",
                        sweep=scores[-1].key[2], spec=m.WindowSpec("whole", 0, 4, (1,), 2))
        changed = scores[:-1] + (_score(f, o),)
        with self.assertRaisesRegex(m.ScoreError, "repeat_support"):
            m.summarize_sweeps(changed, expected)

    def test_paired_rows_bind_exact_outcome_and_support(self):
        baseline = _group("a", "short", 4, 2.)
        candidate = _group("a", "short", 4, 1.)
        expected = tuple(s.key for s in baseline)
        rows = m.paired_sweep_differences(candidate, baseline, expected)
        self.assertEqual(len(rows), 4)
        for key, deltas in rows:
            self.assertIn(key, expected)
            self.assertEqual(dict(deltas)["voltage_crps_fair_mV"], -1.)
        changed_observation = _group("a", "short", 4, 1., observed=1.)
        with self.assertRaisesRegex(m.ScoreError, "paired_support_or_observation"):
            m.paired_sweep_differences(changed_observation, baseline, expected)

    def test_summary_rejects_changed_metrics_and_mixed_ensemble(self):
        scores = _group("a", "short", 4, 1.)
        expected = tuple(s.key for s in scores)
        altered = replace(scores[-1], metrics=scores[-1].metrics[:-1] +
                          ((scores[-1].metrics[-1][0], 99.),))
        with self.assertRaisesRegex(m.ScoreError, "scored_summary_mismatch"):
            m.summarize_sweeps(scores[:-1] + (altered,), expected)
        f, o = _fixture(((0.,), (1.,)), (0.,), ((), ()), (),
                        cell="a", condition="short", sweep=scores[-1].key[2])
        with self.assertRaisesRegex(m.ScoreError, "mixed_ensemble"):
            m.summarize_sweeps(scores[:-1] + (_score(f, o),), expected)


if __name__ == "__main__":
    unittest.main()
