"""Frozen distinct 19-s synthetic held-out challenges; no measured inputs."""
import numpy as np
from scripts.human_noise_variable_current_diagnostic import normalize_synthetic_trial

FIXTURE_IDS=("chopped_chirp","modulated_pulse_bursts")
def frozen_fixture(name):
    n=950_000
    t=np.arange(n,dtype=np.float64)*.02
    i=np.full(n,8.,dtype=np.float64)
    if name=="chopped_chirp":
        # 400-ms baseline; deterministic 130-ms pauses every 911ms.
        # Later drive increases without altering exact waveforms after test.
        q=t-400.
        mask=(q>=0.)&(np.mod(q,911.)>=130.)
        drive=np.where(t<10500.,115.,155.)
        i[mask]+=drive[mask]+58.*np.sin(2.*np.pi*q[mask]/137.)+17.*np.sin(2.*np.pi*q[mask]/41.)
        passive=(180.,9.,-67.)
        params=np.array([-51.,1.6,-66.,2.2,110.,24.])
    elif name=="modulated_pulse_bursts":
        q=t-600.
        mask=(q>=0.)&(np.mod(q,145.)<30.)
        i+=12.*np.sin(2.*np.pi*t/900.)
        i[mask]+=240.+35.*np.sin(2.*np.pi*q[mask]/1700.)
        passive=(120.,6.,-68.)
        params=np.array([-54.,1.1,-70.,1.2,75.,40.])
    else:raise ValueError("unknown_frozen_synthetic_fixture")
    # Constant synthetic dummy voltage, not known truth or a fitted target.
    # Numerical convergence compares every common sample between solvers.
    trial=normalize_synthetic_trial(i,np.full(n,passive[2]),
        current_unit="pA",voltage_unit="mV",current_conversion=1.,
        voltage_conversion=1.,current_offset_si=0.,voltage_offset_si=0.,
        current_dt_ms=.02,voltage_dt_ms=.02,current_origin_s=0.,voltage_origin_s=0.,
        holding_pA=8.,initial_mV=passive[2],origin="synthetic",
        role="diagnostic_train_only")
    return trial,params,passive
