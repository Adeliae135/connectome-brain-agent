"""Synthetic-only mixed-precision analytic checks, no source data or live runtime dispatch."""
from dataclasses import replace
import math
import unittest

import numpy as np

from scripts.synthetic_biexponential_mixed_precision_fixture import (
    MixedPrecisionBiexponentialFixture, SyntheticChannel, arrival_tick,
)


TAUS = ((0.5, 4.0), (1.0, 10.0), (2.0, 20.0))
DTS = (0.2, 0.1, 0.05)
TOLERANCES = {np.float64: (1e-10, 1e-12), np.float32: (1e-5, 1e-6)}
# Deliberately arbitrary engineering fixture potentials, not biological data.
REVERSALS = (3.0, -8.0)


def independent_peak_time(rise, decay):
    return math.log(decay / rise) / (1.0 / rise - 1.0 / decay)


def independent_shape(age, rise, decay):
    if age <= 0:
        return 0.0
    peak = independent_peak_time(rise, decay)
    denominator = math.exp(-peak / decay) - math.exp(-peak / rise)
    return (math.exp(-age / decay) - math.exp(-age / rise)) / denominator


def independent_convolution(tick, dt, channel, events):
    # Direct sum over all delivered events; does not use state recurrence,
    # candidate coefficients, stable difference, or candidate peak formula.
    return math.fsum(
        weight * independent_shape((tick - arrival) * dt,
                                   channel.rise_ms, channel.decay_ms)
        for arrival, weight in events if arrival <= tick
    )


def fixture(dtype=np.float64, tau=(0.5, 4.0), dt=0.1):
    channels = (SyntheticChannel(*tau, REVERSALS[0]),
                SyntheticChannel(1.0, 10.0, REVERSALS[1]))
    return MixedPrecisionBiexponentialFixture(channels, dt_ms=dt, output_dtype=dtype), channels


class TestMixedPrecisionBiexponentialFixture(unittest.TestCase):

    def test_declared_grid_delay(self):
        self.assertEqual(arrival_tick(7, 0.6, 0.2), 10)
        self.assertEqual(arrival_tick(0, 0.15, 0.05), 3)
        for args in [(0, 0, 0.2), (0, 0.15, 0.2), (0, 0.2000000001, 0.2),
                     (False, 0.2, 0.2), (-1, 0.2, 0.2),
                     (0, float("inf"), 0.2), (0, 0.2, 0)]:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                arrival_tick(*args)

    def test_quiet_and_arrival_onset(self):
        f, _ = fixture()
        z = np.zeros(2, dtype=np.float64)
        v = np.array([0.0, 0.0])
        declared_arrival = arrival_tick(1, 0.3, 0.1)
        for tick in range(declared_arrival):
            s = f.step(z, v)
            self.assertEqual(s.tick, tick)
            np.testing.assert_array_equal(s.conductance_nS, z)
            np.testing.assert_array_equal(s.current_pA, z)
        w = np.array([1.0, 2.0])
        s = f.step(w, v)
        self.assertEqual(s.tick, declared_arrival)
        np.testing.assert_array_equal(s.conductance_nS, z)
        self.assertTrue(np.all(f.step(z, v).conductance_nS > 0))
        # Independent old immediate-jump baseline formula has g(0)=w.
        # This checks intentional behavior distinction, not live torch parity.
        np.testing.assert_array_equal(w * math.exp(-0.0 / 4.0), w)

    def test_convolution_all_predeclared_arms(self):
        for dtype, (rtol, atol) in TOLERANCES.items():
            for tau in TAUS:
                for dt in DTS:
                    with self.subTest(dtype=dtype.__name__, tau=tau, dt=dt):
                        f, channels = fixture(dtype, tau, dt)
                        self.assertEqual(f.output_dtype, np.dtype(dtype))
                        self.assertEqual(f.state_dtype, np.dtype(np.float64))
                        # Every arm uses the same tick events. Two coincident
                        # events are combined by arrival magnitude in fixture.
                        a = [(0, 1.0), (7, 0.25), (7, 0.75), (31, 2.0)]
                        b = [(3, 0.5), (17, 1.0), (31, 0.25)]
                        traces = (a, b)
                        count = int(round(80.0 / dt)) + 1
                        self.assertLessEqual(count, 3000)
                        observed = np.empty((count, 2), dtype=dtype)
                        currents = np.empty_like(observed)
                        exact = np.empty_like(observed, dtype=np.float64)
                        exact_currents = np.empty_like(exact)
                        for tick in range(count):
                            arrivals = np.array([
                                sum(w for k, w in ev if k == tick) for ev in traces],
                                dtype=dtype)
                            # Sweep across reversal without integrating a neuron.
                            voltage = np.array([2.0 if tick % 2 else 4.0,
                                                -9.0 if tick % 2 else -7.0],
                                               dtype=dtype)
                            s = f.step(arrivals, voltage)
                            self.assertEqual(s.tick, tick)
                            observed[tick] = s.conductance_nS
                            currents[tick] = s.current_pA
                            exact[tick] = [independent_convolution(tick, dt, c, ev)
                                           for c, ev in zip(channels, traces)]
                            exact_currents[tick] = exact[tick] * (
                                np.array(REVERSALS) - voltage.astype(np.float64))
                        self.assertEqual(observed.dtype, np.dtype(dtype))
                        self.assertEqual(s.conductance_nS.dtype, np.dtype(dtype))
                        self.assertEqual(s.current_pA.dtype, np.dtype(dtype))
                        self.assertEqual(f.checkpoint().fast_trace_nS.dtype, np.dtype(np.float64))
                        self.assertEqual(f.checkpoint().conductance_nS.dtype, np.dtype(np.float64))
                        self.assertTrue(np.all(observed >= 0))
                        np.testing.assert_allclose(observed, exact, rtol=rtol, atol=atol)
                        np.testing.assert_allclose(currents, exact_currents,
                                                   rtol=rtol, atol=atol)

    def test_impulse_peak_and_decay(self):
        for dtype, (rtol, atol) in TOLERANCES.items():
            for tau in TAUS:
                for dt in DTS:
                    with self.subTest(dtype=dtype.__name__, tau=tau, dt=dt):
                        f, channels = fixture(dtype, tau, dt)
                        self.assertEqual(f.output_dtype, np.dtype(dtype))
                        self.assertEqual(f.state_dtype, np.dtype(np.float64))
                        z = np.zeros(2, dtype=dtype)
                        v = np.array([0.0, 0.0], dtype=dtype)
                        count = int(round(80.0 / dt)) + 1
                        g = np.array([
                            f.step(np.array([2.0, 0.0], dtype=dtype) if k == 0 else z,
                                   v).conductance_nS
                            for k in range(count)])
                        self.assertEqual(g.dtype, np.dtype(dtype))
                        self.assertEqual(f.checkpoint().fast_trace_nS.dtype, np.dtype(np.float64))
                        self.assertEqual(f.checkpoint().conductance_nS.dtype, np.dtype(np.float64))
                        t = np.arange(count) * dt
                        peak = independent_peak_time(*tau)
                        ref = np.array([2.0 * independent_shape(x, *tau) for x in t])
                        self.assertAlmostEqual(independent_shape(peak, *tau), 1.0)
                        np.testing.assert_allclose(g[:, 0], ref, rtol=rtol, atol=atol)
                        np.testing.assert_array_equal(g[:, 1], np.zeros(count))
                        self.assertEqual(float(g[0, 0]), 0.0)
                        i = int(np.argmax(g[:, 0]))
                        self.assertLessEqual(abs(i * dt - peak), dt)
                        # Finite precision can exceed the continuous bound only
                        # within the predeclared comparison tolerance.
                        self.assertLessEqual(float(g[i, 0]), 2 + atol + 2 * rtol)
                        self.assertGreater(float(g[i, 0]), float(g[-1, 0]))
                        self.assertTrue(np.all(np.diff(g[i:, 0]) <= atol))
                        # Independently sum the finite geometric series of
                        # sampled impulse responses for exact grid area.
                        rise, decay = tau
                        def geometric(tau_ms):
                            q = math.exp(-dt / tau_ms)
                            return q * (-math.expm1(-(count-1)*dt/tau_ms)) / (-math.expm1(-dt/tau_ms))
                        denominator = math.exp(-peak/decay)-math.exp(-peak/rise)
                        expected_area = 2.0 * dt * (geometric(decay)-geometric(rise)) / denominator
                        area = math.fsum(float(x) for x in g[:, 0]) * dt
                        np.testing.assert_allclose(area, expected_area, rtol=rtol, atol=atol)

    def test_reversal_zero_and_sign_crossing(self):
        for dtype in TOLERANCES:
            f, _ = fixture(dtype)
            z = np.zeros(2, dtype=dtype)
            reversal = np.array(REVERSALS, dtype=dtype)
            f.step(np.array([1.0, 1.0], dtype=dtype), reversal)
            zero = f.step(z, reversal)
            self.assertTrue(np.all(zero.conductance_nS > 0))
            np.testing.assert_array_equal(zero.current_pA, z)
            positive = f.step(z, reversal - dtype(1.0))
            negative = f.step(z, reversal + dtype(1.0))
            self.assertTrue(np.all(positive.current_pA > 0))
            self.assertTrue(np.all(negative.current_pA < 0))
            np.testing.assert_array_equal(positive.current_pA, positive.conductance_nS)
            np.testing.assert_array_equal(negative.current_pA, -negative.conductance_nS)

    def test_checkpoint_and_failed_step_are_exact(self):
        for dtype in TOLERANCES:
            f, _ = fixture(dtype)
            zero = np.zeros(2, dtype=dtype)
            e = np.array([1.0, 2.0], dtype=dtype)
            v = np.array([0.0, -4.0], dtype=dtype)
            f.step(e, v)
            for _ in range(9):
                f.step(zero, v)
            cp = f.checkpoint()
            self.assertEqual(cp.fast_trace_nS.dtype, np.dtype(np.float64))
            self.assertEqual(cp.conductance_nS.dtype, np.dtype(np.float64))
            self.assertEqual(cp.contract[-2:], (np.dtype(dtype).name, "float64"))
            self.assertEqual(cp.contract[0], "mixed_state_float64_v2")
            # Check a rejected step cannot mutate or advance the fixture.
            for bad in (np.array([-1.0, 0.0], dtype=dtype),
                        np.array([float("nan"), 0.0], dtype=dtype),
                        np.array([float("inf"), 0.0], dtype=dtype),
                        np.array([0.0], dtype=dtype),
                        zero.astype(np.int64)):
                with self.assertRaises((TypeError, ValueError)):
                    f.step(bad, v)
            with self.assertRaises(ValueError):
                f.step(e, np.array([0.0, float("nan")], dtype=dtype))
            same = f.checkpoint()
            self.assertEqual(same.tick, cp.tick)
            np.testing.assert_array_equal(same.fast_trace_nS, cp.fast_trace_nS)
            np.testing.assert_array_equal(same.conductance_nS, cp.conductance_nS)
            replay, _ = fixture(dtype)
            replay.restore(cp)
            for tick in range(50):
                x = f.step(e if tick % 7 == 0 else zero, v)
                y = replay.step(e if tick % 7 == 0 else zero, v)
                self.assertEqual(x.tick, y.tick)
                self.assertEqual(x.conductance_nS.dtype, np.dtype(dtype))
                self.assertEqual(x.current_pA.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(f.checkpoint().fast_trace_nS,
                                              replay.checkpoint().fast_trace_nS)
                np.testing.assert_array_equal(f.checkpoint().conductance_nS,
                                              replay.checkpoint().conductance_nS)
                np.testing.assert_array_equal(x.conductance_nS, y.conductance_nS)
                np.testing.assert_array_equal(x.current_pA, y.current_pA)
            with self.assertRaises(ValueError):
                replay.restore(replace(cp, tick=-2))
            with self.assertRaises(ValueError):
                replay.restore(replace(cp, tick=-1))
            with self.assertRaises(TypeError):
                replay.restore(replace(cp, fast_trace_nS=cp.fast_trace_nS.astype(np.float32)))
            other_dtype = np.float32 if dtype is np.float64 else np.float64
            other_precision, _ = fixture(other_dtype)
            with self.assertRaises(ValueError):
                other_precision.restore(cp)
            other, _ = fixture(dtype, dt=0.2)
            with self.assertRaises(ValueError):
                other.restore(cp)
            # Snapshot and sample arrays do not alias live state.
            cp.fast_trace_nS[:] = 0
            x.conductance_nS[:] = 0
            self.assertTrue(np.all(replay.checkpoint().fast_trace_nS > 0))
            self.assertTrue(np.all(f.checkpoint().conductance_nS > 0))

    def test_validation(self):
        for args in [(0, 4, 0), (1, 1, 0), (2, 1, 0), (1, 1.001, 0),
                     (float("nan"), 4, 0), (0.5, float("inf"), 0),
                     (0.5, 4, float("inf")), (True, 4, 0)]:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                SyntheticChannel(*args)
        channel = SyntheticChannel(0.5, 4, 0)
        for args in [((), 0.1, np.float64), ((channel,), 0, np.float64),
                     ((channel,), float("nan"), np.float64),
                     ((channel,), 0.1, np.int32),
                     ((channel,), 1e-12, np.float32)]:
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                MixedPrecisionBiexponentialFixture(args[0], dt_ms=args[1], output_dtype=args[2])
        f = MixedPrecisionBiexponentialFixture((channel,), dt_ms=0.1, output_dtype=np.float32)
        original = f.checkpoint()
        self.assertEqual(f.output_dtype, np.dtype(np.float32))
        self.assertEqual(f.state_dtype, np.dtype(np.float64))
        for coefficient in (f._fast, f._slow, f._difference, f._normalization,
                            f._reversal_mV):
            self.assertEqual(coefficient.dtype, np.dtype(np.float64))
        with self.assertRaises(ValueError):
            f.step(np.array([np.finfo(np.float32).max], dtype=np.float32),
                   np.zeros(1, dtype=np.float32))
        self.assertEqual(f.checkpoint().tick, original.tick)


if __name__ == "__main__":
    unittest.main()
