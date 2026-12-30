"""Manufactured-only continuous ordinary-AdEx event tangent witness.
No fitting, data acquisition, parameter selection or runtime integration.
Not the derivative of the quantized Euler timestamps in the existing scorer.
"""
from dataclasses import dataclass
from math import exp, isfinite
import numpy as np
from scipy.integrate import solve_ivp
MAX_TIME = 250.0
MAX_SEGMENTS = 8
MAX_EVENTS = 64
MAX_RHS = 100_000
EDGE_MS = 0.01
MIN_INTERVAL_MS = 1e-7
MIN_SLOPE = 1e-6
ROOT_TOL_MV = 2e-6
STATE_LIMIT = 1e12
class WitnessError(ValueError):
    pass
def _require(ok, reason):
    if not ok:
        raise WitnessError(reason)
def _number(x):
    if type(x) not in (int,float):
        return False
    try:
        return isfinite(x)
    except (OverflowError,ValueError):
        return False
@dataclass(frozen=True)
class Cell:
    c: float
    g: float
    el: float
    vt: float
    delta: float
    reset: float
    cutoff: float
    v0: float
    w0: float
@dataclass(frozen=True)
class Event:
    time_ms: float
    segment: int
    window: int | None
    gradient: tuple
@dataclass(frozen=True)
class Result:
    events: tuple
    rhs_calls: int
def _finite_state(x):
    return np.isfinite(x).all() and (np.abs(x) <= STATE_LIMIT).all()
def _validate(cell, theta, command, windows):
    _require(type(cell) is Cell and all(_number(x) for x in vars(cell).values()), 'bad_cell')
    _require(cell.c > 0 and cell.g > 0 and cell.delta > 0 and max(abs(x) for x in vars(cell).values()) <= 10_000, 'bad_cell')
    floor = cell.vt + cell.delta * (-50. + 1e-6)
    ceiling = cell.vt + cell.delta * (20. - 1e-6)
    _require(floor < min(cell.v0, cell.reset) and max(cell.v0, cell.reset) < cell.cutoff < ceiling, 'bad_clip_domain')
    _require(type(theta) is tuple and len(theta) == 3 and all(_number(x) for x in theta), 'bad_theta')
    a, tau, b = theta
    _require(0 <= a <= 5 and 20 <= tau <= 400 and 0 <= b <= 120, 'bad_theta')
    _require(type(command) is tuple and 1 <= len(command) <= MAX_SEGMENTS, 'bad_command')
    prev = 0.
    for row in command:
        _require(type(row) is tuple and len(row) == 2 and all(_number(x) for x in row), 'bad_segment')
        stop, current = row
        _require(prev < stop <= MAX_TIME and abs(current) <= 10_000, 'bad_segment')
        prev = stop
    _require(type(windows) is tuple and 1 <= len(windows) <= MAX_SEGMENTS, 'bad_windows')
    end = 0.
    for row in windows:
        _require(type(row) is tuple and len(row) == 2 and all(_number(x) for x in row), 'bad_window')
        left, right = row
        _require(end <= left < right <= prev, 'bad_window')
        end = right
    return floor
def _flow(cell, theta, x, current):
    v, w = (float(q) for q in x)
    a, tau, b = theta
    z = (v-cell.vt)/cell.delta
    e = exp(max(-50., min(20., z)))
    drive = cell.g * cell.delta * e
    adapt = a*(v-cell.el)-w
    f = np.array([(-cell.g*(v-cell.el)+drive-w+current)/cell.c, adapt/tau])
    d = cell.g*e if -50. < z < 20. else 0.
    A = np.array([[(-cell.g+d)/cell.c, -1./cell.c], [a/tau, -1./tau]])
    B = np.array([[0., 0., 0.], [(v-cell.el)/tau, -adapt/tau**2, 0.]])
    return f, A, B
def _saltation(pre, post, S):
    _require(np.shape(pre) == (2,) and np.shape(post) == (2,) and np.shape(S) == (2, 3) and _finite_state(pre) and _finite_state(post) and _finite_state(S), 'invalid_tangent')
    _require(pre[0] > MIN_SLOPE, 'nontransverse_event')
    timing = -S[0]/pre[0]
    # S+ = D R (S- + f- ⊗ t_theta) + R_theta - f+ ⊗ t_theta.
    after = np.zeros((2, 3))
    after[1] = S[1]+pre[1]*timing
    after[1, 2] += 1.
    after -= post[:, None]*timing[None, :]
    _require(_finite_state(timing) and _finite_state(after), 'divergent_tangent')
    return timing, after
def _check_event(time, last, boundaries):
    _require(isfinite(time) and time-last > MIN_INTERVAL_MS, 'stalled_event')
    _require(all(abs(time-t) >= EDGE_MS for t in boundaries), 'event_at_boundary')
def witness(cell, theta, command, windows):
    """Integrate fixed-clock state tangents with event/reset jumps.
    command: tuple of (absolute stop time in ms, absolute current pA).
    windows: ordered half-open absolute times; all gaps still integrated.
    No observations. Any unsupported case fails closed, no partial result.
    """
    floor = _validate(cell, theta, command, windows)
    boundaries = (0.,) + tuple(t for t, _ in command) + tuple(t for w in windows for t in w)
    y = np.r_[cell.v0, cell.w0, np.zeros(6)]
    t = 0.
    events = []
    calls = 0
    def up(t, y):
        return y[0]-cell.cutoff
    up.direction = 1
    up.terminal = True
    def low(t, y):
        return y[0]-floor
    low.direction = -1
    low.terminal = True
    for segment, (end, current) in enumerate(command):
        def rhs(t, y):
            nonlocal calls
            calls += 1
            _require(calls <= MAX_RHS and _finite_state(y), 'divergent_or_budget')
            f, A, B = _flow(cell, theta, y[:2], current)
            out = np.r_[f, (A @ y[2:].reshape(2, 3)+B).ravel()]
            _require(_finite_state(out), 'divergent_rhs')
            return out
        while t < end:
            sol = solve_ivp(rhs, (t, end), y, method='RK45', rtol=1e-10, atol=1e-11, max_step=.25, events=(up, low))
            _require(sol.success and _finite_state(sol.y), 'solver_failure')
            _require(not len(sol.t_events[1]) and (sol.y[0] > floor).all(), 'clip_domain_exit')
            if not len(sol.t_events[0]):
                _require(sol.t[-1] == end and sol.y[0,-1] < cell.cutoff, 'incomplete_segment')
                t, y = end, sol.y[:,-1].copy()
                continue
            _require(len(sol.t_events[0]) == 1 and len(events) < MAX_EVENTS, 'event_budget_or_ambiguity')
            event_t = float(sol.t_events[0][0])
            _check_event(event_t, t, boundaries)
            _require(event_t < end, 'event_at_boundary')
            pre_y = sol.y_events[0][0]
            _require(abs(pre_y[0]-cell.cutoff) <= ROOT_TOL_MV, 'unresolved_crossing')
            vpre = np.array([cell.cutoff, pre_y[1]])
            vpost = np.array([cell.reset, pre_y[1]+theta[2]])
            pre = _flow(cell, theta, vpre, current)[0]
            post = _flow(cell, theta, vpost, current)[0]
            timing, after = _saltation(pre, post, pre_y[2:].reshape(2, 3))
            found = next((j for j,(left,right) in enumerate(windows) if left <= event_t < right), None)
            events.append(Event(event_t, segment, found, tuple(float(x) for x in timing)))
            t, y = event_t, np.r_[vpost, after.ravel()]
    _require(t == command[-1][0], 'incomplete_command')
    return Result(tuple(events), calls)
