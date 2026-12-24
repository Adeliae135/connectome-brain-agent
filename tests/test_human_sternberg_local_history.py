import numpy as np
import pytest
from data.empirical.human_activity import sternberg_local_history as s


def test_local_activity_learns_and_bias_control_has_no_slope():
    history = np.tile(np.array([[0,3],[6,3]], dtype=np.int64), (40,1))
    targets = np.tile(np.array([[0,2],[8,2]], dtype=np.int64), (40,1))
    m = s.fit_local(history, targets, np.array([4.,2.]), use_history=True)
    b = s.fit_local(history, targets, np.array([4.,2.]), use_history=False)
    query = np.array([[0,3],[6,3]], dtype=np.int64)
    x = s.predict_local(m, query)
    assert m.slope[0] > 0 and m.slope[1] == 0
    assert x[1,0] > x[0,0]
    assert np.all(b.slope == 0) and np.array_equal(s.predict_local(b,query)[0],s.predict_local(b,query)[1])


def test_frozen_predictor_does_not_update_with_test_query():
    history = np.array([[0],[1],[3]], dtype=np.int64)
    target = np.array([[0],[1],[2]], dtype=np.int64)
    m = s.fit_local(history, target, np.array([1.]), use_history=True)
    before = m.slope.copy()
    p = s.predict_local(m, np.array([[4]], dtype=np.int64))
    s.predict_local(m, np.array([[100]], dtype=np.int64))
    assert np.array_equal(m.slope, before)
    assert np.array_equal(p, s.predict_local(m, np.array([[4]], dtype=np.int64)))
    with pytest.raises(ValueError):
        m.slope[0] = 0


def test_fail_closed_noninteger_and_out_of_range():
    with pytest.raises(ValueError, match="training"):
        s.fit_local(np.array([[1.2]]), np.array([[1]]), np.array([1.]), use_history=True)
    m = s.fit_local(np.array([[1]]), np.array([[9]]), np.array([1.]), use_history=True)
    assert np.all(s.predict_local(m,np.array([[100000]])) <= s.MAX_RATE*(1+1e-12))
    with pytest.raises(ValueError, match="history"):
        s.predict_local(m, np.array([[-1]]))
