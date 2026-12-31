"""Frozen manufactured scalar identities; no voltage solver or data."""
from dataclasses import replace
from decimal import Decimal, localcontext
import unittest

from data.empirical.human_patchseq import ordinary_equilibrium_marker_candidate as m


P = m.Parameters(50., 3., -65., -50., 2., 1., 20., -20.)
ABS = Decimal("2e-12")
REL = Decimal("3e-12")


def D(x):
    return x if type(x) is Decimal else Decimal.from_float(float(x))


def stationary(p, voltage):
    """Independent stationary I(V), trace and determinant from Jacobian entries."""
    C, g, el, vt, delta, a, tau = (
        D(getattr(p, k)) for k in
        ("capacitance_pF", "leak_nS", "resting_mV", "threshold_mV",
         "delta_mV", "adaptation_nS", "tau_ms"))
    v = D(voltage)
    z = (v-vt)/delta
    if not Decimal(-50) < z < Decimal(20):
        raise ValueError("oracle_not_interior")
    drive = z.exp()
    current = g*(v-el)-g*delta*drive+a*(v-el)
    j11 = (-g+g*drive)/C
    j12 = -1/C
    j21 = a/tau
    j22 = -1/tau
    return current, j11+j22, j11*j22-j12*j21


class Tests(unittest.TestCase):
    def close(self, actual, expected):
        self.assertLessEqual(abs(D(actual)-D(expected)),
                             ABS+REL*abs(D(expected)))

    def check_marker(self, p, kind):
        r = m._marker(p)
        self.assertEqual(r.kind, kind)
        center = stationary(p, r.voltage_mV)
        for got, want in zip((r.current_pA, r.trace_per_ms,
                              r.determinant_per_ms2), center):
            self.close(got, want)
        v = D(r.voltage_mV)
        below = stationary(p, v-Decimal(".01"))
        above = stationary(p, v+Decimal(".01"))
        self.assertLess(below[1], 0)
        self.assertGreater(below[2], 0)
        if kind == "determinant_zero_first":
            self.assertEqual(r.determinant_per_ms2, 0.)
            self.assertLess(r.trace_per_ms, 0.)
            self.assertLess(above[2], 0)
        elif kind == "trace_zero_first":
            self.assertEqual(r.trace_per_ms, 0.)
            self.assertGreater(r.determinant_per_ms2, 0.)
            self.assertGreater(above[1], 0)
            self.assertGreater(above[2], 0)
        else:
            self.assertEqual((r.trace_per_ms, r.determinant_per_ms2), (0., 0.))
            self.assertGreater(above[1], 0)
            self.assertLess(above[2], 0)
        return r

    def test_frozen_local_stability_and_threshold_inverse(self):
        with localcontext() as ctx:
            ctx.prec = 80
            self.check_marker(P, "determinant_zero_first")
            trace_p = replace(P, adaptation_nS=4., tau_ms=100.)
            self.check_marker(trace_p, "trace_zero_first")
            self.check_marker(replace(P, tau_ms=50.), "double_zero")
            zero_p = replace(P, adaptation_nS=0.)
            zero = self.check_marker(zero_p, "determinant_zero_first")
            self.assertEqual(zero.voltage_mV, zero_p.threshold_mV)

            # More than a scalar inversion identity: the exact stationary
            # Jacobian remains on the same instability surface and current
            # shift equals the independently derived total conductance.
            for p, kind, target in ((P, "determinant_zero_first", 55.),
                                    (trace_p, "trace_zero_first", 90.)):
                base = m._marker(p)
                for offset in (-1., 1.):
                    shifted = m._marker(replace(p, threshold_mV=p.threshold_mV+offset))
                    self.assertEqual(shifted.kind, kind)
                    self.close(D(shifted.current_pA)-D(base.current_pA),
                               (D(p.leak_nS)+D(p.adaptation_nS))*D(offset))
                    self.close(D(shifted.voltage_mV)-D(base.voltage_mV), offset)
                inv = m._threshold_for_marker(p, target)
                ip = replace(p, threshold_mV=inv.threshold_mV)
                self.assertEqual(inv.achieved, self.check_marker(ip, kind))
                self.close(stationary(ip, inv.achieved.voltage_mV)[0], target)
                self.close(inv.returned_current_minus_target_pA, 0.)
                self.assertEqual(D(inv.returned_current_minus_target_pA),
                                 D(inv.achieved.current_pA)-D(target))

    def test_frozen_abstentions(self):
        with self.assertRaisesRegex(m.MarkerError, "at_or_after_upper_clip"):
            m._marker(replace(P, leak_nS=1e-12, cutoff_mV=100.))
        with self.assertRaisesRegex(m.MarkerError, "at_or_after_cutoff"):
            m._marker(replace(P, adaptation_nS=0., cutoff_mV=P.threshold_mV))
        with self.assertRaisesRegex(m.MarkerError, "at_or_after_cutoff"):
            m._threshold_for_marker(P, 1e4)
        with self.assertRaisesRegex(m.MarkerError, "invalid_parameters"):
            m._marker(replace(P, delta_mV=0.))
        with self.assertRaisesRegex(m.MarkerError, "invalid_parameters"):
            m._marker(replace(P, adaptation_nS=-1.))
        with self.assertRaisesRegex(m.MarkerError, "invalid_scalar"):
            m._marker(replace(P, threshold_mV=float("nan")))
        with self.assertRaisesRegex(m.MarkerError, "invalid_scalar"):
            m._marker(replace(P, capacitance_pF=True))
        with self.assertRaisesRegex(m.MarkerError, "unrepresentable_ratio"):
            m._marker(replace(P, capacitance_pF=1e308, adaptation_nS=1e300,
                              leak_nS=1e-300, tau_ms=1.))
        # The intended exponent is interior and V is below cutoff, but
        # rounding V to binary64 can place the returned point on a plateau
        # or move its exponent substantially while remaining interior.
        rounding = m.Parameters(1e8, 1., float(2**53), float(2**53),
                                .09, 1e6, 1., float(2**53+4))
        with self.assertRaisesRegex(m.MarkerError, "returned_exponent_at_or_after_clip"):
            m._marker(rounding)
        with self.assertRaisesRegex(m.MarkerError, "returned_exponent_displacement"):
            m._marker(replace(rounding, delta_mV=.2))
        with self.assertRaisesRegex(m.MarkerError, "not_admitted"):
            m.execute_actual()
        self.assertFalse(m.RELEASE_ENABLED)
