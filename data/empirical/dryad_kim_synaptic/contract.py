"""Prospective normalized Kim/Dryad STP contract; not a raw MATLAB reader.

Only synthetic fixtures are qualified. Real source use must first verify the
immutable archive and source-defined units, axes, timings, QC/repeat
correspondence and presynaptic spike validity. No source values or IDs in reports.
"""
from dataclasses import dataclass, field
import hashlib
import hmac
import math
import re
import numpy as np

MAX_REPEATS = 64
MAX_SAMPLES = 2_000_000
MAX_SIGNAL_VALUES = 16_000_000
MIN_GROUPS = 25
READ_FIELDS = frozenset(("pretraces","posttraces","pulse_start","recovery_interval",
                         "qc","amp","recovery"))
TIME_TO_MS = {"s":1000.0,"ms":1.0}
VOLT_TO_MV = {"V":1000.0,"mV":1.0}

class ContractError(ValueError):
    """Fixed diagnostic code, never user/source field values."""

def require(condition, reason):
    if not condition:
        raise ContractError(reason)

@dataclass(frozen=True)
class SourceConvention:
    """Explicit normalization receipt; its existence is not provenance proof."""
    evidence_sha256: str
    voltage_unit: str
    amplitude_unit: str
    time_unit: str
    dt: float
    # Canonical fields use zero-relative millisecond-convertible times, all
    # twelve events, recovery intervals between consecutive events, repeat
    # rows, and per-event QC. These are NOT assumptions about the original MAT.
    units_verified: bool
    axes_verified: bool
    timing_verified: bool
    qc_verified: bool
    amplitude_rows_verified: bool
    origin: str

    def verify(self):
        require(self.origin=="synthetic","real_source_not_qualified")
        require(isinstance(self.evidence_sha256,str)
                and re.fullmatch(r"[0-9a-f]{64}",self.evidence_sha256)
                is not None,"missing_convention_receipt")
        require(all(x is True for x in (
            self.units_verified,self.axes_verified,self.timing_verified,
            self.qc_verified,self.amplitude_rows_verified)),
            "unverified_source_convention")
        require(self.voltage_unit in VOLT_TO_MV and
                self.amplitude_unit in VOLT_TO_MV and
                self.time_unit in TIME_TO_MS,"unknown_units")
        require(type(self.dt) in (float,int) and math.isfinite(self.dt),
                "invalid_dt")
        dt_ms = self.dt * TIME_TO_MS[self.time_unit]
        require(0 < dt_ms <= 0.5,"invalid_dt")
        return dt_ms

@dataclass(frozen=True)
class PreparedPair:
    # All arrays are in-memory calibration inputs, never serialized as reports.
    frequency_hz: int
    pulse_times_ms: np.ndarray = field(repr=False)
    usable_amplitudes_mV: np.ndarray = field(repr=False)
    normalized_ratios: np.ndarray = field(repr=False)
    repeat_count: int
    manual_qc_pass_count: int
    normalization_unavailable_count: int

    def aggregate_counts(self):
        return {"repeat_count":self.repeat_count,
                "manual_qc_pass_count":self.manual_qc_pass_count,
                "manual_qc_fail_count":self.repeat_count-self.manual_qc_pass_count,
                "normalization_unavailable_count":self.normalization_unavailable_count,
                "normalized_repeat_count":int(self.normalized_ratios.shape[0]),
                "qualified_for_fit":False,
                "reason":"presynaptic_spike_and_real_source_gate_not_executed"}

def number_array(value, reason):
    # Do not coerce strings, object arrays or untrusted custom conversion.
    require(type(value) is np.ndarray and
            value.dtype.kind in ("i","u","f"),reason)
    require(value.size <= MAX_SIGNAL_VALUES and np.isfinite(value).all(),reason)
    return value.astype(np.float64,copy=False)

def prepare_normalized(fields, convention, frequency_hz):
    """Validate *normalized* fixture inputs, not arbitrary raw MAT fields.

    Only READ_FIELDS values are accessed. The caller must have whitelisted
    source loading separately and guarantee that no clinical fields entered
    the loader. This function deliberately does not read pre_cell/post_cell,
    epilepsy, names, filenames, or arbitrary structs.
    """
    dt_ms=convention.verify()
    require(type(fields) is dict and READ_FIELDS <= fields.keys(),"missing_fields")
    require(type(frequency_hz) is int and frequency_hz in (20,50),"unknown_frequency")
    vscale=VOLT_TO_MV[convention.voltage_unit]
    ascale=VOLT_TO_MV[convention.amplitude_unit]
    tscale=TIME_TO_MS[convention.time_unit]
    pre=number_array(fields["pretraces"],"invalid_pretrace")
    post=number_array(fields["posttraces"],"invalid_posttrace")
    require(pre.ndim==2 and pre.shape==post.shape,"unaligned_trace_shape")
    n,m=pre.shape
    require(1<=n<=MAX_REPEATS and 1<=m<=MAX_SAMPLES and n*m<=MAX_SIGNAL_VALUES,
            "trace_shape_outside_bound")
    require(np.isfinite(pre*vscale).all() and np.isfinite(post*vscale).all(),
            "nonfinite_converted_voltage")
    times=number_array(fields["pulse_start"],"invalid_pulse_times")*tscale
    intervals=number_array(fields["recovery_interval"],"invalid_recovery")*tscale
    require(times.shape==(12,) and intervals.shape==(4,),"unexpected_pulse_count")
    require(np.isfinite(times).all() and np.isfinite(intervals).all()
            and np.all(np.diff(times)>0) and np.all(intervals>0),"invalid_event_order")
    require(times[0]>=2 and times[-1]+10 <= (m-1)*dt_ms,
            "insufficient_trace_window")
    require(np.all(np.abs(times/dt_ms-np.rint(times/dt_ms))<=0.25),
            "pulse_not_aligned_to_verified_sample_grid")
    require(np.all(np.abs(np.diff(times[:8])-1000/frequency_hz)<=1.5*dt_ms),
            "wrong_train_frequency")
    require(np.all(np.abs(np.diff(times[7:])-intervals)<=1.5*dt_ms),
            "recovery_interval_mismatch")
    qc=fields["qc"]
    require(type(qc) is np.ndarray and qc.dtype.kind=="b" and qc.shape==(n,12),
            "ambiguous_qc_mapping")
    train=number_array(fields["amp"],"invalid_amp")*ascale
    recovery=number_array(fields["recovery"],"invalid_recovery_amp")*ascale
    require(train.shape==(n,8) and recovery.shape==(n,4),"amplitude_repeat_mismatch")
    amps=np.concatenate((train,recovery),axis=1)
    require(np.isfinite(amps).all(),"nonfinite_converted_amplitude")
    manual_pass=qc.all(axis=1)
    usable=amps[manual_pass]
    eligibility=usable[:,0]>0
    ratios=usable[eligibility]/usable[eligibility,0,None]
    require(np.isfinite(ratios).all(),"nonfinite_normalized_amplitude")
    return PreparedPair(frequency_hz,times.copy(),usable.copy(),ratios.copy(),
                        n,int(manual_pass.sum()),int((~eligibility).sum()))

def split_groups(groups, secret):
    """Private, metadata-only group partition before any response is read.

    Caller supplies opaque per-session group digests from a validated source
    crosswalk; presynaptic groups and all repeats/frequencies stay within a
    session. Never publish mapping or salt; never re-seed after observing QC.
    """
    require(isinstance(secret,bytes) and len(secret)>=32,"invalid_local_split_salt")
    require(type(groups) in (list,tuple) and all(
                isinstance(g,str) and re.fullmatch(r"[0-9a-f]{64}",g)
                for g in groups),"invalid_opaque_group_key")
    unique=set(groups)
    require(len(unique)>=MIN_GROUPS,"insufficient_independent_groups")
    order=sorted(unique,key=lambda g:(hmac.new(secret,g.encode("ascii"),
                                              hashlib.sha256).digest(),g))
    n=len(order); ntest=n//5; nval=n//5
    return {g: ("test" if idx<ntest else "validation" if idx<ntest+nval else "train")
            for idx,g in enumerate(order)}

def tm_relative_release(times_ms, U, tau_rec_ms, tau_fac_ms):
    """Event-only candidate comparator; ratios, not conductance or firing fit."""
    times=number_array(times_ms,"invalid_tm_times")
    require(times.shape==(12,) and np.all(np.diff(times)>0),"invalid_tm_times")
    require(all(type(x) in (int,float) and math.isfinite(x)
                for x in (U,tau_rec_ms,tau_fac_ms)) and
            0.01<=U<=0.95 and 5<=tau_rec_ms<=5000 and 0<=tau_fac_ms<=5000,
            "invalid_tm_bounds")
    u=0.; r=1.; last=float(times[0]); release=[]
    for t in times:
        elapsed=float(t)-last
        u=0. if tau_fac_ms==0 else u*math.exp(-elapsed/tau_fac_ms)
        r=1-(1-r)*math.exp(-elapsed/tau_rec_ms)
        u=u+U*(1-u)
        q=u*r
        release.append(q/U)
        r-=q
        last=float(t)
    ratios=np.array(release,dtype=np.float64)
    require(np.isfinite(ratios).all() and np.all(ratios>=0),"invalid_tm_output")
    return ratios
