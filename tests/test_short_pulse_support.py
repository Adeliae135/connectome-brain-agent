"""Fabricated, in-memory arithmetic tests; no recordings or solver runs."""
from dataclasses import replace
from itertools import combinations
from math import sqrt
import unittest

from evaluation.joint_sweep_energy import event_vector
from evaluation.short_pulse_support import (
    LegacyMasks, NS_PER_MS as M, PARTS, PulseGrid, Trace, diagnose,
)


def grid(*, step=100_000, onsets=(4, 16, 27), terminal=True, cap=64):
    return PulseGrid("fabricated/three-pulse", step, 40 * M,
                     tuple(x * M for x in onsets), terminal, cap)


def path(g, events=(), volts=None):
    return Trace(g, g.end_ns, volts if volts is not None else (-60.0,) * g.sample_count,
                 tuple(events))


def masks(g, aa=None, bb=None):
    aa = (True,) * g.sample_count if aa is None else tuple(aa)
    bb = (True,) * g.sample_count if bb is None else tuple(bb)
    return LegacyMasks(aa, bb, tuple(x and y for x, y in zip(aa, bb, strict=True)))


def rows(r):
    return {x["part"]: x for x in r["windows"]}


class SyntheticShortPulseSupport(unittest.TestCase):
    def test_exact_boundary_ownership_and_bins(self):
        g = grid()
        e = (0, 4*M, 5*M, 11*M+999_999, 12*M, 16*M, 24*M, 27*M, 35*M, 40*M)
        r = diagnose(path(g, e), path(g, e), masks(g), coarse_step_us=10)
        w = rows(r)
        self.assertEqual(tuple(w), PARTS)
        self.assertEqual([s["coarse"]["count"] for s in w.values()], [1, 3, 1, 1, 1, 1, 2])
        self.assertEqual(w["pulse1"]["coarse"]["one_ms_counts"], (1, 1, 0, 0, 0, 0, 0, 1))
        self.assertEqual(w["recovery"]["reference"]["first_latency_ns"], 0)
        self.assertEqual(w["recovery"]["native_range"], (350, 401))
        self.assertEqual(sum(x["native_n"] for x in w.values()), 401)
        self.assertEqual(r["max_rank_error_ns"], 0)
        self.assertTrue(r["equal_ordered_partition_ownership"])
        self.assertFalse(r["terminal_owner_discord"])

    def test_adjacent_pulses_have_structural_zero_gaps(self):
        g = grid(onsets=(4, 12, 20), cap=4)
        ev = (12*M, 20*M, 28*M)
        w = rows(diagnose(path(g, ev), path(g, ev), masks(g), coarse_step_us=10))
        for name in ("gap12", "gap23"):
            self.assertEqual(w[name]["support"], "structural_zero_length")
            self.assertEqual(w[name]["native_n"], 0)
            self.assertNotIn("rmse_within_proposed_tolerance", w[name])
        self.assertEqual([w[k]["coarse"]["count"] for k in ("pulse1","pulse2","pulse3")],
                         [0, 1, 1])
        plan = g.joint_window_plan()
        self.assertEqual(plan.edges_ms, (0., 4., 12., 20., 28., 40.))
        # Compare actual #621 prefix of each rank-vector block.
        k = plan.max_events_per_window
        vec = event_vector(plan, tuple(t/M for t in ev))
        scale = 1 / sqrt(5 * (1 + 2*k))
        self.assertEqual(tuple(round(vec[i*(1+2*k)]/scale*k) for i in range(5)),
                         (0, 0, 1, 1, 1))

    def test_terminal_policy_and_silence_are_explicit(self):
        g = grid(terminal=False)
        r = diagnose(path(g), path(g), masks(g), coarse_step_us=10)
        self.assertEqual(r["grid_n"], 400)
        self.assertTrue(r["equal_count"])
        self.assertIsNone(r["timing_within_proposed_tolerance"])
        self.assertIsNone(rows(r)["pulse1"]["coarse"]["first_latency_ns"])
        with self.assertRaises(ValueError):
            diagnose(path(g, (g.end_ns,)), path(g), masks(g), coarse_step_us=10)
        with self.assertRaises(ValueError):
            diagnose(replace(path(g), observed_through_ns=g.end_ns-1), path(g), masks(g),
                     coarse_step_us=10)

    def test_cross_only_and_self_insufficient_have_same_denominator(self):
        g = grid()
        aa = [True]*g.sample_count
        bb = aa.copy()
        aa[80:120] = [False]*40
        bb[40:80] = [False]*40
        aa[192:240] = [False]*48
        w = rows(diagnose(path(g), path(g), masks(g, aa, bb), coarse_step_us=10))
        p = w["pulse1"]
        self.assertEqual(p["legacy_coverage"], "cross_only")
        self.assertEqual(p["insufficient_self"], ())
        self.assertEqual([p["errors"][k]["coverage"] for k in ("AA", "BB", "AB")],
                         [.5, .5, 0.])
        self.assertEqual(p["excluded_native_runs"],
                         {"AA": ((80, 120),), "BB": ((40, 80),), "AB": ((40, 120),)})
        self.assertIsNone(p["errors"]["AB"]["rmse_mV"])
        self.assertEqual(w["pulse2"]["legacy_coverage"], "self_insufficient")
        self.assertEqual(w["pulse2"]["insufficient_self"], ("AA",))
        self.assertEqual(w["pulse2"]["errors"]["AA"]["n"], 32)
        self.assertEqual(w["pulse3"]["legacy_coverage"], "sufficient_legacy_coverage")
        self.assertTrue(p["rmse_within_proposed_tolerance"])
        self.assertEqual(p["errors"]["AB"]["n"], 0)  # no reclassification

    def test_reference_voltage_threshold_does_not_discard_coarse_excursion(self):
        g = grid()
        rv = [-60.]*g.sample_count
        rv[40:120] = [-40.]*80
        rv[42] = -39.
        cv = rv.copy()
        cv[40] = -20.
        cv[42] = 61.
        r = diagnose(path(g, volts=tuple(cv)), path(g, volts=tuple(rv)),
                     masks(g), coarse_step_us=20)
        s = rows(r)["pulse1"]["errors"]
        self.assertEqual((s["ref_only"]["n"],s["ref_and_owner"]["max_abs_mV"]), (79, 20.))
        self.assertAlmostEqual(s["ref_only"]["rmse_mV"], 20./sqrt(79))
        self.assertEqual(s["full"]["max_abs_mV"], 100.)
        self.assertAlmostEqual(r["full_grid"]["rmse_mV"], sqrt(10_400/g.sample_count))
        self.assertFalse(rows(r)["pulse1"]["rmse_within_proposed_tolerance"])

    def test_right_continuous_reset_and_exact_intervals(self):
        g = grid()
        re, ce = (5*M, 5*M+400_000), (5*M+300_000, 5*M+800_000)
        cv = [-60.]*g.sample_count
        cv[50] = -30.
        c, r = path(g, ce, tuple(cv)), path(g, re)
        strict = diagnose(c, r, masks(g), coarse_step_us=10)
        loose = diagnose(c, r, masks(g), coarse_step_us=20)
        self.assertEqual(strict["owner_discord_intervals_ns"],
                         ((5*M, 5*M+300_000),(5*M+400_000, 5*M+800_000)))
        self.assertEqual(strict["max_rank_error_ns"], 400_000)
        self.assertFalse(strict["timing_within_proposed_tolerance"])
        self.assertTrue(loose["timing_within_proposed_tolerance"])
        s = rows(strict)["pulse1"]
        self.assertEqual(s["owner_discord_samples"], 7)
        self.assertEqual(s["errors"]["ref_and_owner"]["n"], 73)
        self.assertEqual(s["errors"]["ref_and_owner"]["max_abs_mV"], 0.)
        self.assertEqual(s["errors"]["ref_only"]["max_abs_mV"], 30.)

    def test_overlapping_rank_intervals_report_contiguous_duration(self):
        g = grid()
        r = diagnose(path(g, (5*M+250_000, 5*M+350_000)), path(g, (5*M, 5*M+100_000)),
                     masks(g), coarse_step_us=20)
        self.assertEqual(r["owner_discord_intervals_ns"], ((5*M, 5*M+350_000),))
        self.assertEqual(r["max_owner_discord_ns"], 350_000)
        self.assertEqual(r["max_rank_error_ns"], 250_000)
        self.assertEqual(rows(r)["pulse1"]["owner_discord_samples"], 4)

    def test_different_partition_ownership_is_separate_from_timing(self):
        g = grid()
        r = diagnose(path(g,(12*M-50_000,)), path(g,(12*M+50_000,)), masks(g),
                     coarse_step_us=10)
        self.assertTrue(r["equal_count"])
        self.assertTrue(r["timing_within_proposed_tolerance"])  # exactly at .1 ms
        self.assertFalse(r["equal_ordered_partition_ownership"])
        self.assertEqual(rows(r)["gap12"]["reference"]["count"], 1)
        self.assertEqual(rows(r)["pulse1"]["reference"]["count"], 0)

    def test_unmatched_terminal_event_has_point_discord_not_positive_duration(self):
        g = grid()
        r = diagnose(path(g), path(g,(g.end_ns,)), masks(g), coarse_step_us=20)
        self.assertFalse(r["equal_count"])
        self.assertIsNone(r["max_rank_error_ns"])
        self.assertTrue(r["terminal_owner_discord"])
        self.assertEqual(r["owner_discord_intervals_ns"], ())
        self.assertEqual(rows(r)["recovery"]["owner_discord_samples"], 1)

    def test_support_floor_and_fraction_apply_per_window_without_pooling(self):
        g = grid()
        v = [-30.]*g.sample_count
        v[40:79] = [-60.]*39  # >=20 but less than half: insufficient
        v[160:200] = [-60.]*40  # exactly half: scorable
        w = rows(diagnose(path(g, volts=tuple(v)), path(g, volts=tuple(v)), masks(g),
                          coarse_step_us=10))
        self.assertEqual(w["pulse1"]["supplemental_support"], "insufficient")
        self.assertIsNone(w["pulse1"]["rmse_within_proposed_tolerance"])
        self.assertEqual(w["pulse2"]["supplemental_support"], "scorable")
        small = grid(step=M)
        p = rows(diagnose(path(small), path(small), masks(small), coarse_step_us=10))["pulse1"]
        self.assertEqual(p["errors"]["ref_and_owner"]["coverage"], 1.)
        self.assertEqual(p["errors"]["ref_and_owner"]["n"], 8)
        self.assertEqual(p["supplemental_support"], "insufficient")
        self.assertIsNone(p["rmse_within_proposed_tolerance"])

    def test_masks_are_supplied_not_reconstructed_or_coerced(self):
        g = grid()
        m = masks(g)
        for bad in (replace(m,joint=(False,)*g.sample_count),
                    replace(m,coarse_self=(1,)*g.sample_count),
                    replace(m,reference_self=()), None):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(ValueError):
                diagnose(path(g), path(g), bad, coarse_step_us=10)

    def test_reject_incomplete_nonfinite_unrepresentable_and_unsorted(self):
        g = grid()
        base = path(g)
        for e in ((-1,), (True,), (2, 2), (3, 2), (g.end_ns+1,), tuple(range(65))):
            with self.subTest(events=len(e)), self.assertRaises(ValueError):
                diagnose(path(g, e), base, masks(g), coarse_step_us=10)
        for x in (True, float("nan"), float("inf"), 10**999):
            with self.subTest(kind=type(x).__name__), self.assertRaises(ValueError):
                diagnose(replace(base,voltage_mV=(x,)+base.voltage_mV[1:]),base,masks(g),
                         coarse_step_us=10)
        for bad in (replace(base,voltage_mV=()), replace(base,observed_through_ns=True),
                    path(replace(g, fixture="fabricated/different"))):
            with self.assertRaises(ValueError):
                diagnose(bad,base,masks(g),coarse_step_us=10)
        for bad in (True, 5, 10.):
            with self.assertRaises(ValueError):
                diagnose(base,base,masks(g),coarse_step_us=bad)

    def test_plan_refusals(self):
        g = grid()
        for change in (dict(fixture="cell"),dict(fixture="fabricated/"),
                       dict(fixture="fabricated/x "),dict(step_ns=0),
                       dict(step_ns=3333),dict(step_ns=100),dict(onsets_ns=(0,16*M,27*M)),
                       dict(onsets_ns=(4*M,11*M,27*M)),dict(include_terminal=1),dict(event_cap=65)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(g, **change)

    def test_exhaustive_two_event_discord_against_sample_oracle(self):
        # Fresh independent small-grid oracle: compare the reported half-open sets
        # to direct cumulative counts at EVERY native index for both event lists.
        g = grid(step=M)
        ticks = (3*M, 4*M, 4*M+100_000, 4*M+700_000, 5*M)
        choices = tuple(combinations(ticks,2))
        for c in choices:
            for r in choices:
                out = diagnose(path(g,c), path(g,r), masks(g), coarse_step_us=10)
                hits = set()
                for i in range(g.sample_count):
                    t = i*g.step_ns
                    want = sum(e<=t for e in c) != sum(e<=t for e in r)
                    got = any(a<=t<b for a,b in out["owner_discord_intervals_ns"])
                    self.assertEqual(got, want)
                    if want:
                        hits.add(i)
                self.assertEqual(sum(x.get("owner_discord_samples",0) for x in out["windows"]),
                                 len(hits))


if __name__ == "__main__":
    unittest.main()
