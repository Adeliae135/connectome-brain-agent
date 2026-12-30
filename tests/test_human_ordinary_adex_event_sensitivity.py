"""Independent primal-only FD comparisons at two frozen radii."""
import math
import unittest
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from data.empirical.human_patchseq import ordinary_adex_event_sensitivity as m
SCALES = (1., 20., 5.)
RADII = (1e-3, 5e-4)
DERIV_ATOL = 2e-4
DERIV_RTOL = 2e-3
TIME_ATOL = 2e-5
CELL = m.Cell(100., 5., -65., -50., 2., -60., -20., -65., 0.)
FIXTURES = (
    (CELL, (1.5,100.,8.), ((60.,260.),(100.,220.),(180.,260.)), ((0.,60.),(100.,180.))),
    (replace(CELL,v0=-62.,w0=12.), (2.,80.,12.), ((45.,180.),(85.,240.),(150.,190.)), ((0.,45.),(85.,150.))),
)
def independent_primal(cell, theta, command, windows):
    """Separate two-state DOP853 (no tangent implementation or helper shared)."""
    a, tau, b = theta
    now = 0.
    state = (cell.v0, cell.w0)
    result = []
    calls = 0
    edges = [0.] + [s for s,_ in command] + [q for w in windows for q in w]
    def crossing(t, x):
        return float(x[0])-cell.cutoff
    crossing.terminal = True
    crossing.direction = 1
    for seg,(stop,current) in enumerate(command):
        def primal_rhs(t, x):
            nonlocal calls
            calls += 1
            if calls > 100_000 or not all(math.isfinite(q) and abs(q) <= 1e12 for q in x):
                raise ValueError('independent_oracle_divergence')
            v, w = x
            z = min(20.,max(-50.,(v-cell.vt)/cell.delta))
            dv = (current-w+cell.g*(cell.el-v+cell.delta*math.exp(z)))/cell.c
            dw = (a*(v-cell.el)-w)/tau
            return (dv,dw)
        while now < stop:
            sol = solve_ivp(primal_rhs, (now,stop), state, method='DOP853', rtol=2.5e-12, atol=1e-12, max_step=.125,events=crossing)
            if not sol.success or not np.isfinite(sol.y).all():
                raise ValueError('independent_oracle_failed')
            if not len(sol.t_events[0]):
                if sol.t[-1] != stop or sol.y[0,-1] >= cell.cutoff:
                    raise ValueError('independent_oracle_incomplete')
                now, state = stop, tuple(sol.y[:,-1])
                continue
            event = float(sol.t_events[0][0])
            v,w = sol.y_events[0][0]
            if (abs(v-cell.cutoff)>2e-6 or event-now<=1e-7 or event>=stop or min(abs(event-q) for q in edges)<.01 or len(result)>=64):
                raise ValueError('independent_oracle_event_guard')
            window = next((j for j,(p,q) in enumerate(windows) if p<=event<q),None)
            result.append((event,seg,window))
            now,state = event,(cell.reset,float(w)+b)
    if now != command[-1][0]:
        raise ValueError('independent_oracle_incomplete')
    return tuple(result)
def topology(events):
    return tuple((e[1],e[2]) for e in events)
class TestOrdinaryEventSensitivity(unittest.TestCase):
    def test_frozen_complete_command_fd(self):
        for fixture, (cell,theta,cmd,windows) in enumerate(FIXTURES):
            with self.subTest(fixture=fixture):
                w = m.witness(cell,theta,cmd,windows)
                baseline = independent_primal(cell,theta,cmd,windows)
                self.assertGreaterEqual(len(w.events),3)
                self.assertTrue(any(e.window is None for e in w.events))
                self.assertEqual({e.window for e in w.events if e.window is not None},{0,1})
                self.assertEqual(tuple((e.segment,e.window) for e in w.events),topology(baseline))
                np.testing.assert_allclose([e.time_ms for e in w.events],[e[0] for e in baseline],atol=TIME_ATOL,rtol=0.)
                self.assertEqual(w.events[0].gradient[2],0.)
                self.assertTrue(any(abs(e.gradient[2])>1e-5 for e in w.events[1:]))
                self.assertLessEqual(w.rhs_calls,100_000)
                for j,scale in enumerate(SCALES):
                    analytic = np.array([e.gradient[j]*scale for e in w.events])
                    fd = []
                    for radius in RADII:
                        plus,minus = list(theta),list(theta)
                        plus[j] += radius*scale
                        minus[j] -= radius*scale
                        p = independent_primal(cell,tuple(plus),cmd,windows)
                        n = independent_primal(cell,tuple(minus),cmd,windows)
                        self.assertEqual(topology(p),topology(baseline))
                        self.assertEqual(topology(n),topology(baseline))
                        derivative=(np.array([e[0] for e in p])-np.array([e[0] for e in n]))/(2.*radius)
                        np.testing.assert_allclose(analytic,derivative,atol=DERIV_ATOL,rtol=DERIV_RTOL)
                        fd.append(derivative)
                    np.testing.assert_allclose(fd[0],fd[1],atol=DERIV_ATOL,rtol=DERIV_RTOL)
    def test_saltation_hand_calculation(self):
        dt,S = m._saltation(np.array([2.,3.]),np.array([4.,5.]),np.array([[1.,2.,3.],[7.,8.,9.]]))
        np.testing.assert_array_equal(dt,[-.5,-1.,-1.5])
        np.testing.assert_array_equal(S,[[2.,4.,6.],[8.,10.,13.]])
    def test_silent_no_timing_claim(self):
        r=m.witness(CELL,(1.5,100.,8.),((80.,0.),),((0.,80.),))
        self.assertEqual(r.events,())
    def test_grazing_divergence_refusals(self):
        with self.assertRaisesRegex(m.WitnessError,'nontransverse_event'):
            m._saltation(np.array([1e-6,0.]),np.ones(2),np.ones((2,3)))
        with self.assertRaisesRegex(m.WitnessError,'invalid_tangent'):
            m._saltation(np.array([np.nan,0.]),np.ones(2),np.ones((2,3)))
        with self.assertRaisesRegex(m.WitnessError,'divergent_tangent'):
            m._saltation(np.array([1e-5,0.]),np.ones(2),np.full((2,3),1e12))
    def test_boundary_stall_and_input_guards(self):
        with self.assertRaisesRegex(m.WitnessError,'event_at_boundary'):
            m._check_event(20.,0.,(0.,20.,40.))
        with self.assertRaisesRegex(m.WitnessError,'stalled_event'):
            m._check_event(6.,6.,(0.,20.))
        with self.assertRaisesRegex(m.WitnessError,'bad_clip_domain'):
            m.witness(replace(CELL,cutoff=-5.),(1.5,100.,8.),((10.,0.),),((0.,10.),))
        with self.assertRaisesRegex(m.WitnessError,'bad_theta'):
            m.witness(CELL,(1.5,0.,8.),((10.,0.),),((0.,10.),))
        with self.assertRaisesRegex(m.WitnessError,'bad_window'):
            m.witness(CELL,(1.5,100.,8.),((10.,0.),),((0.,11.),))
if __name__ == '__main__':
    unittest.main()
