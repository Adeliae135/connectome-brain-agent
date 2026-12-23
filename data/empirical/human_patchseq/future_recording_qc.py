"""Prospective current-clamp recording quality guard for new cohorts only.

The disclosed L1 trials and their results are immutable. This conservative
signature targets a voltage channel pinned very close to zero across the
end of the main pulse AND complete recovery interval. It is not a general
depolarization-block detector or a diagnosis of recording failure.
"""
from __future__ import annotations

import math
import numpy as np

from .acquire import _require
from .calibrate_passive import current_key
from . import additional_active as active
from . import l1_raw_calibration as l1_raw

ZERO_TOLERANCE_MV=.05
FLAT_RANGE_MV=1e-5
TAIL_SECONDS=.100
RECOVERY_SECONDS=.100
PRE_BASELINE_MAX_MV=-40.


def recording_dropout_signature(voltage,rate,pulse):
    """Return an explicit prospective QC reason and aggregate evidence.

    Only an essentially constant, near-zero level spanning the final 100
    ms of an accepted pulse and full 100 ms post-pulse recovery, with
    physiological negative pre-baseline, is flagged. A nonzero plateau,
    transient zero excursion, or normal recovery is deliberately retained.
    """
    v=np.asarray(voltage,dtype=np.float64)
    _require(v.ndim==1 and np.isfinite(v).all() and math.isfinite(rate) and rate>0,
             "invalid voltage/rate")
    a,b=pulse["start_sample"],pulse["end_sample_exclusive"]
    tail=max(1,math.ceil(rate*TAIL_SECONDS))
    post=max(1,math.ceil(rate*RECOVERY_SECONDS))
    _require(0<=a<b<=len(v) and a>=post and b-a>=tail and b+post<=len(v),
             "insufficient fixed pre/pulse/recovery windows")
    pre=float(np.median(v[a-post:a]))
    window=v[b-tail:b+post]
    max_abs=float(np.max(np.abs(window)))
    spread=float(np.ptp(window))
    flagged=pre<PRE_BASELINE_MAX_MV and max_abs<=ZERO_TOLERANCE_MV and spread<=FLAT_RANGE_MV
    return {"flagged":bool(flagged),"reason":"suspected_zero_flatline_through_recovery" if flagged else None,
            "pre_median_mV":pre,"terminal_and_recovery_max_abs_mV":max_abs,
            "terminal_and_recovery_range_mV":spread,
            "terminal_ms":tail*1000/rate,"recovery_ms":post*1000/rate}


def prospective_active_observation(v,i,rate,pulse,number):
    """Preserve original voltage/spike quality rules, then apply new guard."""
    _require(pulse.get("status")=="candidate" and 0<current_key(pulse["step_pA"])<=250000,
             "outside prospective active current scope")
    spikes,status=l1_raw.positive_quality(v,rate,pulse)
    if status!="accepted":
        return None,status,None
    diagnostic=recording_dropout_signature(v,rate,pulse)
    if diagnostic["flagged"]:
        return None,diagnostic["reason"],diagnostic
    obs,obs_status=active.read_observation(v,i,rate,pulse,number,
                                         allowed_levels=(current_key(pulse["step_pA"]),))
    _require(obs_status=="accepted" and len(obs.spikes_ms)==spikes,"prior qualification disagrees")
    return obs,"accepted",diagnostic
