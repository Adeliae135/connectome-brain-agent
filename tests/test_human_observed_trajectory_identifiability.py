"""Manufactured observed-path tests only; no physical voltage solver."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from data.empirical.human_patchseq import observed_trajectory_identifiability as m


FD_RTOL = 2e-5
FD_ATOL = 1e-6
ANALYTIC_RTOL = 2e-10
ANALYTIC_ATOL = 1e-8


def cell(**kw):
    v = m.KnownCell(150., 10., -70., -50., 2., -20., -60.,
                    -70., -65., 0., 0.)
    return replace(v, **kw)


def parameters(**kw):
    return replace(m.Parameters(.1, 100., 2., 150., 30.), **kw)


def constant_segments(v, duration, current=0.):
    return (m.Segment(0., duration, v, v, current),)


def expected_filter(q0, x, slope, t, tau):
    # Independent elementary closed form, moderate t/tau in fixtures.
    e = math.exp(-t/tau)
    return q0*e + x*(1-e) + slope*(t-tau*(1-e))


def expected_w_int(w0, x, slope, a, t, tau):
    # Primitive of the exact linear-driven filter, not an ODE solver.
    u = tau*(1-math.exp(-t/tau))
    d = t-u
    return w0*u + a*(x*d + slope*(t*t/2-tau*d))


def expected_E_int(cell, v0, v1, t):
    # kappa=0, unclipped manufactured trace; integral exp(linear voltage).
    E0 = cell.leak_nS*cell.delta_mV*math.exp(
        (v0-cell.threshold_mV)/cell.delta_mV)
    z = (v1-v0)/cell.delta_mV
    return E0*t if z == 0. else E0*t*math.expm1(z)/z


class ObservedTrajectoryIdentifiability(unittest.TestCase):
    def test_constant_voltage_closed_form_kappa_zero(self):
        c = cell()
        p = parameters(kappa=0., tau_h_ms=50., tau_w_ms=80.)
        L, I, v = 20., 90., c.v0_mV
        d = m.diagnose(c, p, constant_segments(v, L, I), ((0, 1),))
        x, hx = v-c.resting_mV, v-c.baseline_mV
        B = c.leak_nS*c.delta_mV*math.exp(
            (v-c.threshold_mV)/c.delta_mV)
        beta = B/c.delta_mV
        ew = math.exp(-L/p.tau_w_ms)
        Dh = L-p.tau_h_ms*(1-math.exp(-L/p.tau_h_ms))
        Dw = L-p.tau_w_ms*(1-ew)
        Dwprime = -(1-ew)+(L/p.tau_w_ms)*ew
        expected = (c.leak_nS*x-I)*L-B*L+p.a_nS*x*Dw
        J = (beta*hx*Dh, 0., x*Dw, p.a_nS*x*Dwprime, 0.)
        np.testing.assert_allclose(d.residual_pA_ms, (expected,),
                                   rtol=ANALYTIC_RTOL, atol=ANALYTIC_ATOL)
        np.testing.assert_allclose(d.jacobian, (J,), rtol=ANALYTIC_RTOL,
                                   atol=ANALYTIC_ATOL)
        self.assertEqual(d.event_count, 0)
        self.assertEqual(d.clip_pieces_interior, 1)
        self.assertEqual(d.jacobian[0][1], 0.)  # kappa=0
        self.assertEqual(d.jacobian[0][4], 0.)  # no spikes

    def test_nonzero_kappa_constant_history_equilibrium(self):
        c = cell(h0_mV=5., w0_pA=3.)
        p = parameters(kappa=.12)
        L = 17.
        v = c.v0_mV
        x = v-c.resting_mV
        d = m.diagnose(c, p, constant_segments(v, L), ((0, 1),))
        E = c.leak_nS*c.delta_mV*math.exp(
            (v-c.threshold_mV-p.kappa*c.h0_mV)/c.delta_mV)
        w_int = expected_w_int(c.w0_pA, x, 0., p.a_nS, L, p.tau_w_ms)
        R = c.leak_nS*x*L-E*L+w_int
        self.assertAlmostEqual(d.residual_pA_ms[0], R, places=8)
        self.assertAlmostEqual(d.jacobian[0][0], E/c.delta_mV*5.*L, places=9)
        self.assertAlmostEqual(d.terminal_state.h_mV, 5., places=12)
        self.assertAlmostEqual(d.jacobian[0][1], 0., places=12)

    def test_linear_observed_voltage_exact_filters(self):
        c = cell(v0_mV=-68., h0_mV=1.3, w0_pA=2.4)
        p = parameters(kappa=0., tau_h_ms=40., tau_w_ms=90.)
        L, v1 = 11., -62.
        slope = (v1-c.v0_mV)/L
        h = expected_filter(c.h0_mV, c.v0_mV-c.baseline_mV,
                            slope, L, p.tau_h_ms)
        w = expected_filter(c.w0_pA,
                            p.a_nS*(c.v0_mV-c.resting_mV),
                            p.a_nS*slope, L, p.tau_w_ms)
        d = m.diagnose(c, p, (m.Segment(0., L, c.v0_mV, v1, 85.),),
                       ((0, 1),))
        self.assertAlmostEqual(d.terminal_state.h_mV, h, places=12)
        self.assertAlmostEqual(d.terminal_state.w_pA, w, places=12)
        # Independent tau finite difference on the closed-form filter.
        step = 1e-4
        ht = (expected_filter(c.h0_mV, c.v0_mV-c.baseline_mV, slope,
                              L, p.tau_h_ms+step)
              - expected_filter(c.h0_mV, c.v0_mV-c.baseline_mV, slope,
                                L, p.tau_h_ms-step))/(2*step)
        wt = (expected_filter(c.w0_pA, p.a_nS*(c.v0_mV-c.resting_mV),
                              p.a_nS*slope, L, p.tau_w_ms+step)
              - expected_filter(c.w0_pA, p.a_nS*(c.v0_mV-c.resting_mV),
                                p.a_nS*slope, L, p.tau_w_ms-step))/(2*step)
        self.assertAlmostEqual(d.terminal_state.h_tau_mV_per_ms, ht, places=9)
        self.assertAlmostEqual(d.terminal_state.w_tau_pA_per_ms, wt, places=9)

    def test_explicit_reset_jump_capacitive_integral_and_b_impulse(self):
        c = cell(v0_mV=-60., delta_mV=4., threshold_mV=-35.,
                 reset_mV=-65., h0_mV=1., w0_pA=3.)
        p = parameters(kappa=0., tau_h_ms=40., tau_w_ms=80.)
        l1, l2 = 5., 7.
        mid = (c.v0_mV+c.cutoff_mV)/2
        s0 = m.Segment(0., l1/2, c.v0_mV, mid, 120.)
        s1 = m.Segment(l1/2, l1, mid, c.cutoff_mV, 120., c.reset_mV)
        s2 = m.Segment(l1, l1+l2, c.reset_mV, c.reset_mV, 0.)
        d = m.diagnose(c, p, (s0, s1, s2), ((0, 2), (2, 3)))
        slope = (c.cutoff_mV-c.v0_mV)/l1
        w_pre = expected_filter(c.w0_pA, p.a_nS*(c.v0_mV-c.resting_mV),
                                p.a_nS*slope, l1, p.tau_w_ms)
        h_pre = expected_filter(c.h0_mV, c.v0_mV-c.baseline_mV,
                                slope, l1, p.tau_h_ms)
        W1 = expected_w_int(c.w0_pA, c.v0_mV-c.resting_mV, slope,
                            p.a_nS, l1, p.tau_w_ms)
        W2 = expected_w_int(w_pre+p.b_pA, c.reset_mV-c.resting_mV, 0.,
                            p.a_nS, l2, p.tau_w_ms)
        R1 = (c.capacitance_pF*(c.cutoff_mV-c.v0_mV)
              + l1*(c.leak_nS*((c.v0_mV+c.cutoff_mV)/2-c.resting_mV)-120.)
              - expected_E_int(c, c.v0_mV, c.cutoff_mV, l1)+W1)
        R2 = (l2*c.leak_nS*(c.reset_mV-c.resting_mV)
              - expected_E_int(c, c.reset_mV, c.reset_mV, l2)+W2)
        np.testing.assert_allclose(d.residual_pA_ms, (R1, R2),
                                   rtol=ANALYTIC_RTOL, atol=ANALYTIC_ATOL)
        self.assertEqual(d.event_count, 1)
        self.assertEqual(d.jacobian[0][4], 0.)
        self.assertAlmostEqual(d.jacobian[1][4],
                               p.tau_w_ms*(-math.expm1(-l2/p.tau_w_ms)),
                               places=9)
        h2 = expected_filter(h_pre, c.reset_mV-c.baseline_mV, 0., l2,
                             p.tau_h_ms)
        self.assertAlmostEqual(d.terminal_state.h_mV, h2, places=11)
        self.assertAlmostEqual(d.terminal_state.w_pA, expected_filter(
            w_pre+p.b_pA, p.a_nS*(c.reset_mV-c.resting_mV), 0., l2, p.tau_w_ms),
            places=11)
        together = m.diagnose(c, p, (s0, s1, s2), ((0, 3),))
        self.assertAlmostEqual(together.residual_pA_ms[0], R1+R2, places=8)
        np.testing.assert_allclose(together.jacobian[0], np.sum(d.jacobian, axis=0),
                                   rtol=ANALYTIC_RTOL, atol=ANALYTIC_ATOL)

    def _finite_differences(self, c, p, segments, windows):
        base = m.diagnose(c, p, segments, windows)
        cols = []
        for key in m.PARAMETER_ORDER:
            v = getattr(p, key)
            step = 1e-5*max(1., abs(v))
            plus = m.diagnose(c, replace(p, **{key: v+step}), segments, windows)
            minus = m.diagnose(c, replace(p, **{key: v-step}), segments, windows)
            cols.append((np.array(plus.residual_pA_ms) -
                         np.array(minus.residual_pA_ms))/(2*step))
        np.testing.assert_allclose(np.array(base.jacobian), np.stack(cols, axis=1),
                                   rtol=FD_RTOL, atol=FD_ATOL)
        return base

    def test_all_five_analytic_derivatives_fixed_observed_path(self):
        c = cell(v0_mV=-67., threshold_mV=-35., delta_mV=4.,
                 reset_mV=-65., h0_mV=1.2, w0_pA=4.5)
        p = parameters(kappa=.12, tau_h_ms=43., a_nS=1.8,
                       tau_w_ms=95., b_pA=24.)
        seg = (m.Segment(0., 4., -67., -55., 90.),
               m.Segment(4., 8., -55., -35., 130.),
               m.Segment(8., 12., -35., -20., 130., -65.),
               m.Segment(12., 22., -65., -60., 85.),
               m.Segment(22., 30., -60., -63., 75.))
        d = self._finite_differences(c, p, seg, ((0, 3), (3, 5)))
        self.assertEqual(d.clip_pieces_high+d.clip_pieces_low, 0)

    def test_all_five_finite_differences_with_mixed_clip(self):
        # Small positive synthetic g keeps the artificial clipped current
        # moderate for finite-difference subtraction; not a neuron estimate.
        c = cell(v0_mV=-70., leak_nS=1e-6, threshold_mV=-55.,
                 delta_mV=1., reset_mV=-65., h0_mV=1., w0_pA=4.5)
        p = parameters(kappa=.12, tau_h_ms=43., a_nS=1.8,
                       tau_w_ms=95., b_pA=24.)
        # Fixed linear observed ramp, represented on ten adjacent segments.
        # Each interval spans five mV, avoiding artificial long-interval
        # quadrature stiffness while retaining the true cap crossing.
        seg = tuple(m.Segment(float(k), float(k+1), -70.+5*k,
                              -65.+5*k, 130., -65. if k==9 else None)
                    for k in range(10)) + (m.Segment(10., 18., -65., -60., 85.),)
        d = self._finite_differences(c, p, seg, ((0, 10), (10, 11)))
        self.assertGreater(d.clip_pieces_high, 0)
        self.assertGreater(d.clip_pieces_interior, 0)
        self.assertLessEqual(d.maximum_clip_root_bracket_ms, 1e-12)
        self.assertGreater(d.jacobian[1][4], 0.)

    def test_wholly_clipped_plateau_and_exact_kink_rejection(self):
        c = cell(v0_mV=-40., threshold_mV=-75., delta_mV=1.,
                 h0_mV=30., leak_nS=1e-6)
        p = parameters(kappa=.1)
        d = m.diagnose(c, p, constant_segments(-40., 10.), ((0, 1),))
        self.assertEqual(d.clip_pieces_high, 1)
        self.assertEqual(d.jacobian[0][:2], (0., 0.))
        self.assertGreater(d.jacobian[0][2], 0.)
        c = cell(v0_mV=-120., h0_mV=-50., delta_mV=1.)
        d = m.diagnose(c, p, constant_segments(-120., 10.), ((0, 1),))
        self.assertEqual(d.clip_pieces_low, 1)
        self.assertEqual(d.jacobian[0][:2], (0., 0.))
        c = cell(v0_mV=-35., threshold_mV=-55., delta_mV=1.)
        with self.assertRaisesRegex(m.DiagnosticError, "clip_boundary"):
            m.diagnose(c, parameters(kappa=0.),
                       constant_segments(-35., 10.), ((0, 1),))

    def test_analytic_dependence_at_equal_tau_kappa_zero(self):
        c = cell()
        p = parameters(kappa=0., tau_h_ms=80., tau_w_ms=80.)
        v = c.v0_mV
        seg = (m.Segment(0., 2., v, v, 50.), m.Segment(2., 7., v, v, 50.),
               m.Segment(7., 17., v, v, 50.))
        d = m.diagnose(c, p, seg, ((0, 1), (1, 2), (2, 3)))
        J = np.array(d.jacobian)
        beta = c.leak_nS*math.exp((v-c.threshold_mV)/c.delta_mV)
        np.testing.assert_allclose(J[:, 0], beta*J[:, 2],
                                   rtol=ANALYTIC_RTOL, atol=1e-13)
        np.testing.assert_array_equal(J[:, 1], np.zeros(3))
        np.testing.assert_array_equal(J[:, 4], np.zeros(3))
        r = m.rank_report(J, (1.,)*5, np.eye(3))
        self.assertLessEqual(r.numerical_rank, 2)
        self.assertIsNone(r.condition_number)
        self.assertFalse(r.full_rank_at_declared_noise_scale)

    def test_explicit_covariance_scaling_and_correlated_rank(self):
        j = np.diag([1., 2., 3., 4., 5.])
        scales = (1., .5, 1/3, .25, .2)
        r = m.rank_report(j, scales, np.eye(5), minimum_scaled_singular=.9)
        np.testing.assert_allclose(r.singular_values, np.ones(5))
        self.assertEqual(r.numerical_rank, 5)
        self.assertTrue(r.full_rank_at_declared_noise_scale)
        r = m.rank_report(j, scales, np.diag([1., 4., 9., 16., 25.]))
        np.testing.assert_allclose(r.singular_values, scales)
        self.assertAlmostEqual(r.condition_number, 5.)
        self.assertFalse(r.full_rank_at_declared_noise_scale)
        cov = np.eye(5)
        cov[0, 1] = cov[1, 0] = .2
        r = m.rank_report(np.eye(5), (1.,)*5, cov)
        np.testing.assert_allclose(r.singular_values,
                                   (1/math.sqrt(.8), 1., 1., 1., 1/math.sqrt(1.2)))
        r = m.rank_report(np.eye(5)[:2], (1.,)*5, np.eye(2))
        self.assertEqual(r.numerical_rank, 2)
        self.assertEqual(r.singular_values[-3:], (0., 0., 0.))
        self.assertIsNone(r.condition_number)

    def test_reject_malformed_observations_uncertainty_and_convergence(self):
        c = cell()
        p = parameters()
        v = c.v0_mV
        s = m.Segment(0., 1., v, v, 0.)
        bad = (
            ((replace(s, t0_ms=.1),), ((0, 1),)),
            ((replace(s, t1_ms=0.),), ((0, 1),)),
            ((replace(s, current_pA=float("nan")),), ((0, 1),)),
            ((replace(s, current_pA=True),), ((0, 1),)),
            ((replace(s, v_start_mV=v+1),), ((0, 1),)),
            ((replace(s, v_end_pre_mV=c.cutoff_mV),), ((0, 1),)),
            ((replace(s, reset_post_mV=c.reset_mV),), ((0, 1),)),
            ((replace(s, v_end_pre_mV=c.cutoff_mV, reset_post_mV=-59.),), ((0, 1),)),
            ((s, m.Segment(1., 2., v+1, v+1, 0.)), ((0, 2),)),
            ((s, m.Segment(2., 3., v, v, 0.)), ((0, 2),)),
            ((s, m.Segment(1., 2., v, v, 0.)), ((0, 1),)),
            ((s, m.Segment(1., 2., v, v, 0.)), ((0, 1), (0, 2))),
        )
        for seg, windows in bad:
            with self.subTest(segment=seg, windows=windows):
                with self.assertRaises(m.DiagnosticError):
                    m.diagnose(c, p, seg, windows)
        with self.assertRaises(m.DiagnosticError):
            m.diagnose(replace(c, capacitance_pF=10**1000), p, (s,), ((0, 1),))
        with self.assertRaises(m.DiagnosticError):
            m.diagnose(c, p, (s,), ((0, 1),),
                       tolerance=m.QuadratureTolerance((0.,)*6, 0.))
        for cov in (np.zeros((5, 5)), np.eye(4),
                    np.eye(5)+np.triu(np.ones((5, 5)), 1)):
            with self.assertRaises(m.DiagnosticError):
                m.rank_report(np.eye(5), (1.,)*5, cov)
        with self.assertRaises(m.DiagnosticError):
            m.rank_report(np.eye(5), (1., 1., 1., 1., 0.), np.eye(5))
        # Force a known quadrature disagreement to test fail-closed routing;
        # no physical solve or output tuning.
        with patch.object(m, "_quadrature", side_effect=[
                (0.,)*6, (1.,)*6]):
            with self.assertRaisesRegex(m.DiagnosticError, "quadrature_convergence"):
                m.diagnose(c, p, (s,), ((0, 1),))


if __name__ == "__main__":
    unittest.main()
