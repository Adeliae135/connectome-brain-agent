from types import SimpleNamespace
import numpy as np
import pytest
from data.empirical.human_patchseq import holding_initialization as h

def test_holding_balance_exact_current_equilibrium():
    voltage=np.array([[-65.,-63.]])
    holding=np.array([[0.,5.]])
    vt,delta,g,el=-50.,2.,5.,-65.
    w=h.m.holding_balance(voltage,holding,vt,delta,g,el)
    assert np.allclose(-g*(voltage-el)+g*delta*np.exp((voltage-vt)/delta)-w+holding,0,atol=1e-12)

def test_zero_default_and_opt_in_input_only():
    r=SimpleNamespace(level_key=20000,holding_pA=2.,initial_mV=-63.)
    p=np.asarray(h.m.DEFAULT)[None,:]
    default=h.m.simulate(p,[r],record=True)
    explicit=h.m.simulate(p,[r],record=True,steady_holding=False)
    for a,b in zip(default,explicit):
        assert np.array_equal(a,b,equal_nan=True)
    candidate=h.m.simulate(p,[r],record=True,steady_holding=True)
    assert not np.array_equal(default[3],candidate[3])
    with pytest.raises(ValueError): h.m.simulate(p,[r],lif=True,steady_holding=True)

def test_silence_and_latency_presence_are_separate():
    rows=[dict(step_pA=20,actual_spike_count=1,predicted_spike_count=0,
               first_spike_abs_error_ms=None,count_absolute_error=1,event_f1_5ms=0.,
               censored_latency_error_ms=900.,subthreshold_rmse_mV=3.),
          dict(step_pA=20,actual_spike_count=0,predicted_spike_count=0,
               first_spike_abs_error_ms=None,count_absolute_error=0,event_f1_5ms=1.,
               censored_latency_error_ms=0.,subthreshold_rmse_mV=2.)]
    s=h.scores(rows)
    assert s["missed_firing"]==1 and s["false_firing"]==0 and s["both_fired"]==0
    assert s["conditional_latency_mae_ms"] is None and s["censored_latency_mae_ms"]==450.
