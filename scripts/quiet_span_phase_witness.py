"""Bounded FP32 no-event refusal/witness proof; not actual Torch execution.

Each NumPy operation follows the pinned reference's expression order but is
not a guarantee of Torch transcendental or native-backend bitwise equivalence.
No production integration, no biology calibration, no throughput benchmark.
"""
from dataclasses import dataclass, fields, replace
import math
import json
import unittest
import numpy as np

F=np.float32
MAX_PHASE=16
MAX_STEPS=256
MAX_CELLS=64
MAX_EDGES=256

@dataclass(frozen=True)
class P:
    capacitance_pF:float=200.0
    leak_conductance_nS:float=10.0
    resting_potential_mV:float=-65.0
    slope_factor_mV:float=2.0
    exponential_threshold_mV:float=-50.0
    spike_cutoff_mV:float=0.0
    reset_potential_mV:float=-65.0
    adaptation_coupling_nS:float=2.0
    adaptation_time_constant_ms:float=100.0
    spike_adaptation_pA:float=20.0

@dataclass(frozen=True)
class Edge:
    pre:int
    post:int
    weight:float
    inhibitory:bool
    delay:int

@dataclass(frozen=True)
class Config:
    parameters:tuple
    edges:tuple
    dt_ms:float=.2
    substeps:int=4
    exc_reversal:float=0.
    inh_reversal:float=-75.
    exc_tau:float=5.
    inh_tau:float=10.
    learning:bool=False
    def __post_init__(self):
        if type(self.parameters) is not tuple or not 1<=len(self.parameters)<=MAX_CELLS:
            raise ValueError("bounded parameter count")
        if type(self.edges) is not tuple or len(self.edges)>MAX_EDGES:
            raise ValueError("bounded explicit topology")
        if type(self.learning) is not bool:
            raise ValueError("invalid mode")
        if type(self.substeps) is not int or not 1<=self.substeps<=16:
            raise ValueError("invalid substeps")
        for x in (self.dt_ms,self.exc_tau,self.inh_tau):
            if not math.isfinite(x) or x<=0 or not np.isfinite(F(x)) or F(x)<=0:
                raise ValueError("invalid positive scalar")
        if not all(np.isfinite(F(x)) for x in (self.exc_reversal,self.inh_reversal)):
            raise ValueError("invalid reversal potential")
        for p in self.parameters:
            if type(p) is not P or not all(np.isfinite(F(getattr(p,f.name))) for f in fields(P)):
                raise ValueError("invalid FP32 parameters")
            if min(F(p.capacitance_pF),F(p.leak_conductance_nS),F(p.slope_factor_mV),
                   F(p.adaptation_time_constant_ms))<=0:
                raise ValueError("nonpositive FP32 parameter")
            if p.adaptation_coupling_nS<0 or p.spike_adaptation_pA<0 or F(p.spike_cutoff_mV)<=F(p.reset_potential_mV):
                raise ValueError("invalid adaptation / cutoff parameters")
        for e in self.edges:
            if (type(e) is not Edge or type(e.pre) is not int or type(e.post) is not int
                    or not 0<=e.pre<self.n or not 0<=e.post<self.n
                    or type(e.delay) is not int or not 1<=e.delay<=MAX_PHASE
                    or type(e.inhibitory) is not bool or not np.isfinite(F(e.weight)) or e.weight<0):
                raise ValueError("invalid explicit edge")
    @property
    def n(self):return len(self.parameters)
    @property
    def phase_count(self):return max((e.delay for e in self.edges),default=1)

@dataclass
class State:
    step:int
    voltage:np.ndarray
    adaptation:np.ndarray
    g_exc:np.ndarray
    g_inh:np.ndarray
    pending_exc:np.ndarray
    pending_inh:np.ndarray

@dataclass
class StepTrace:
    voltage:np.ndarray
    adaptation:np.ndarray
    spikes:np.ndarray
    exc_current:np.ndarray
    inh_current:np.ndarray

@dataclass
class Run:
    state:State
    trace:tuple
    evaluated_steps:int
    skipped_steps:int

def _copy_state(s,step=None):
    return State(s.step if step is None else step,
                 *(getattr(s,f.name).copy() for f in fields(State) if f.name!="step"))

def _same_array(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()

def _same_state(a,b,include_step=True):
    return ((not include_step or a.step==b.step)
            and all(_same_array(getattr(a,f.name),getattr(b,f.name))
                    for f in fields(State) if f.name!="step"))

def _same_trace(a,b):
    return all(_same_array(getattr(a,f.name),getattr(b,f.name)) for f in fields(StepTrace))

def _copy_trace(t):
    return StepTrace(*(getattr(t,f.name).copy() for f in fields(StepTrace)))

def _all_positive_zero(a):
    return a.dtype==np.float32 and np.all(a.view(np.uint32)==0)

def _validate(s,c):
    if type(s) is not State or not isinstance(c,Config) or type(s.voltage) is not np.ndarray:
        raise ValueError("invalid state/configuration")
    if type(s.step) is not int or not 0<=s.step<=2**63-1:
        raise ValueError("invalid logical step")
    shape=s.voltage.shape
    if len(shape)!=2 or not 1<=shape[0]<=4 or shape[1]!=c.n:
        raise ValueError("invalid bounded circuit shape")
    for f in fields(State):
        if f.name=="step":continue
        a=getattr(s,f.name);expected=(c.phase_count,*shape) if f.name.startswith("pending_") else shape
        if type(a) is not np.ndarray or a.dtype!=np.float32 or a.shape!=expected or not np.isfinite(a).all():
            raise ValueError("invalid state array")
        if (f.name.startswith("pending_") or f.name.startswith("g_")) and np.any(a<0):
            raise ValueError("negative conductance")

def _drive_span(current,s,c):
    _validate(s,c)
    if (type(current) is not np.ndarray or current.dtype!=np.float32
            or current.ndim!=3 or current.shape[1:]!=s.voltage.shape
            or not 1<=len(current)<=MAX_STEPS or s.step+len(current)>2**63-1
            or not np.isfinite(current).all()):
        raise ValueError("invalid bounded drive span")
    return current.copy()

def _vectors(c):
    return {f.name:np.array([getattr(p,f.name) for p in c.parameters],dtype=np.float32)
            for f in fields(P)}

def initial(c,batch=2,step=0):
    shape=(batch,c.n)
    v=np.broadcast_to(_vectors(c)["resting_potential_mV"],shape).copy()
    z=lambda:np.zeros(shape,dtype=np.float32)
    r=lambda:np.zeros((c.phase_count,*shape),dtype=np.float32)
    return State(step,v,z(),z(),z(),r(),r())

def _integrate_adex(v,w,drive,total,c):
    """NumPy FP32 expression-order mirror of pinned shared AdEx substeps."""
    p=_vectors(c)
    spiked=np.zeros_like(v,dtype=bool)
    dt=F(c.dt_ms/c.substeps)
    for _ in range(c.substeps):
        exponent=np.clip((v-p["exponential_threshold_mV"])/p["slope_factor_mV"],F(-50),F(20))
        exp_current=p["leak_conductance_nS"]*p["slope_factor_mV"]*np.exp(exponent)
        dv=(-p["leak_conductance_nS"]*(v-p["resting_potential_mV"])
              +exp_current-w+drive+total)/p["capacitance_pF"]
        dw=(p["adaptation_coupling_nS"]*(v-p["resting_potential_mV"])
             -w)/p["adaptation_time_constant_ms"]
        candidate=v+dt*dv
        w=w+dt*dw
        crossing=(~spiked)&(candidate>=p["spike_cutoff_mV"])
        v=np.where(spiked|crossing,p["reset_potential_mV"],candidate)
        w=np.where(crossing,w+p["spike_adaptation_pA"],w)
        spiked=spiked|crossing
    return v,w,spiked

def reference_step(c,s,drive):
    """Synthetic fixed-weight recurrence; no actual engine imports."""
    if c.learning:raise ValueError("learning deliberately unsupported")
    _validate(s,c)
    if type(drive) is not np.ndarray or drive.dtype!=np.float32 or drive.shape!=s.voltage.shape or not np.isfinite(drive).all():
        raise ValueError("invalid current")
    slot=s.step%c.phase_count
    g_e=s.g_exc*np.exp(F(-c.dt_ms/c.exc_tau))+s.pending_exc[slot]
    g_i=s.g_inh*np.exp(F(-c.dt_ms/c.inh_tau))+s.pending_inh[slot]
    exc=g_e*(F(c.exc_reversal)-s.voltage)
    inh=g_i*(F(c.inh_reversal)-s.voltage)
    total=exc+inh
    v,w,spikes=_integrate_adex(s.voltage,s.adaptation,drive,total,c)
    pe=s.pending_exc.copy();pi=s.pending_inh.copy()
    pe[slot].fill(F(0));pi[slot].fill(F(0))
    # Like the reference: each delay group first accumulates into its own
    # zero E/I buffer, then that buffer is added to the due ring position.
    for delay in sorted({e.delay for e in c.edges}):
        exc_buf=np.zeros_like(g_e);inh_buf=np.zeros_like(g_i)
        for e in c.edges:
            if e.delay!=delay:continue
            target=inh_buf if e.inhibitory else exc_buf
            target[:,e.post]+=spikes[:,e.pre].astype(np.float32)*F(e.weight)
        arrival=(s.step+delay)%c.phase_count
        pe[arrival]+=exc_buf;pi[arrival]+=inh_buf
    ns=State(s.step+1,v,w,g_e,g_i,pe,pi)
    _validate(ns,c)
    t=StepTrace(v.copy(),w.copy(),spikes,exc,inh)
    if not all(np.isfinite(getattr(t,f.name)).all() for f in fields(StepTrace) if f.name!="spikes"):
        raise ValueError("nonfinite trace")
    return ns,t

def reference_run(c,s,current):
    cur=_drive_span(current,s,c);state=_copy_state(s);trace=[]
    for drive in cur:
        state,t=reference_step(c,state,drive);trace.append(t)
    return Run(state,tuple(trace),len(cur),0)

def attempt_quiet_span(c,s,current):
    """Return (certified result or None, reason).

    No partial commitment; evaluate every ring phase as a stationary-state
    witness. A successful certificate applies only to this exact invocation.
    """
    cur=_drive_span(current,s,c);state=_copy_state(s)
    if c.learning:return None,"learning_state_requires_regular_update"
    if len(cur)<=c.phase_count:return None,"no_steps_beyond_witness"
    if not _all_positive_zero(cur):return None,"drive_not_canonical_zero_for_entire_span"
    if not all(_all_positive_zero(a) for a in (state.g_exc,state.g_inh)):
        return None,"stored_conductance_not_canonical_zero"
    if not all(_all_positive_zero(a) for a in (state.pending_exc,state.pending_inh)):
        return None,"pending_ring_not_canonical_empty"
    if any(np.signbit(F(e.weight)) for e in c.edges):
        return None,"noncanonical_weight_zero"
    witness=[]
    for drive in cur[:c.phase_count]:
        nxt,t=reference_step(c,state,drive)
        if np.any(t.spikes):
            return None,"spontaneous_or_other_spike_under_zero_input"
        if not _same_state(s,nxt,include_step=False):
            return None,"nonstationary_reference_state"
        witness.append(t);state=nxt
    # Fixed state per phase, deterministic same FP32 operations/graph/drive.
    # Repeat each witnessed analog output including signed zero; do not
    # manufacture zero currents or discard the last logical step.
    output=tuple(_copy_trace(witness[i%c.phase_count]) for i in range(len(cur)))
    return Run(_copy_state(s,s.step+len(cur)),output,c.phase_count,len(cur)-c.phase_count),"certified_synthetic_stationary_span"

def run_with_gate(c,s,current):
    result,reason=attempt_quiet_span(c,s,current)
    if result is None:
        if c.learning:raise ValueError("route learning to actual dense runtime; not implemented here")
        return reference_run(c,s,current),reason
    return result,reason

def _assert_run_exact(a,b):
    assert _same_state(a.state,b.state)
    assert len(a.trace)==len(b.trace)
    assert all(_same_trace(x,y) for x,y in zip(a.trace,b.trace))

def quiet_fixture():
    # Extreme capacitance is a deliberate stationary numerical fixture,
    # not calibrated biological values. Heterogeneous parameters remain.
    base=P(capacitance_pF=1e9,adaptation_coupling_nS=0.)
    cfg=Config((base,replace(base,resting_potential_mV=-63.),
                replace(base,resting_potential_mV=-62.)),
               (Edge(0,1,.5,False,1),Edge(1,2,.75,False,3),
                Edge(2,0,.25,True,4),Edge(0,2,.2,False,2)))
    return cfg

def _learning_counterexamples():
    """Exact expression-order FP32 illustrative scalars, not engine STDP execution."""
    dt=.2
    a=F(.75);p=F(.5);e=F(.25);weight=F(.5)
    # No events/no postsynaptic spikes; prior nonzero traces still decay.
    arrival=a*F(math.exp(-dt/20))
    post=p*F(math.exp(-dt/20))
    eligibility=e*F(math.exp(-dt/500))
    # Reward can update eligibility-bearing edges even when no spikes occur.
    updated=np.clip(weight+F(1.)*F(1.)*eligibility,F(0),F(1))
    # A prior history spike can arrive even if no new spikes emit.
    delayed_arrival=arrival+F(True)
    local_delta=F(.1)*arrival*F(False)-F(.12)*post*F(True)
    return {"arrival_before":float(a),"arrival_after":float(arrival),
            "post_before":float(p),"post_after":float(post),
            "eligibility_before":float(e),"eligibility_after":float(eligibility),
            "weight_before":float(weight),"weight_after_nonzero_reward":float(updated),
            "arrival_after_old_history_spike":float(delayed_arrival),
            "pair_delta_from_old_history":float(local_delta)}

def _decay_counterexample():
    initial=F(.7);dt=.2;tau=5.;steps=100
    factor=np.exp(F(-dt/tau));repeated=initial
    for _ in range(steps):repeated=F(repeated*factor)
    closed=F(initial*np.exp(F(-steps*dt/tau)))
    return repeated,closed


def fixture_checkpoint_roundtrip(state,c):
    """Synthetic in-memory array roundtrip, not repository BrainStateManager."""
    from io import BytesIO
    stream=BytesIO()
    payload={f.name:getattr(state,f.name) for f in fields(State) if f.name!="step"}
    np.savez(stream,step=np.asarray(state.step,dtype=np.int64),**payload)
    stream.seek(0)
    with np.load(stream,allow_pickle=False) as archive:
        restored=State(int(archive["step"]),*(archive[f.name].copy() for f in fields(State) if f.name!="step"))
    _validate(restored,c)
    return restored

class RefusalProof(unittest.TestCase):
    def test_all_ring_phases_and_spans(self):
        c=quiet_fixture()
        spans=witness_steps=skipped_steps=0
        for start in range(c.phase_count):
            for length in (5,17,65):
                s=initial(c,2,start)
                drive=np.zeros((length,2,c.n),dtype=np.float32)
                candidate,reason=attempt_quiet_span(c,s,drive)
                self.assertEqual(reason,"certified_synthetic_stationary_span")
                self.assertIsNotNone(candidate)
                ref=reference_run(c,s,drive)
                _assert_run_exact(ref,candidate)
                self.assertEqual(candidate.state.step,start+length)
                restored=fixture_checkpoint_roundtrip(candidate.state,c)
                self.assertTrue(_same_state(restored,ref.state))
                self.assertEqual(candidate.evaluated_steps,4)
                self.assertEqual(candidate.skipped_steps,length-4)
                spans+=1;witness_steps+=4;skipped_steps+=length-4
        print(json.dumps({"exact_stationary_spans":spans,
                           "witness_phase_steps":witness_steps,
                           "logical_steps_replayed_not_integrated":skipped_steps},sort_keys=True))
    def test_signed_zero_analog_output_and_no_alias(self):
        c=quiet_fixture();s=initial(c)
        drive=np.zeros((12,2,c.n),dtype=np.float32)
        result,_=attempt_quiet_span(c,s,drive)
        self.assertTrue(np.all(result.trace[0].exc_current.view(np.uint32)==0))
        self.assertTrue(np.all(result.trace[0].inh_current.view(np.uint32)==0x80000000))
        result.trace[0].voltage[0,0]=-1.
        self.assertEqual(result.trace[1].voltage[0,0],s.voltage[0,0])
        self.assertEqual(result.state.voltage[0,0],s.voltage[0,0])
    def test_default_rest_is_not_a_universal_proof(self):
        c=Config((P(),),());s=initial(c,1)
        drive=np.zeros((20,1,1),dtype=np.float32)
        candidate,reason=run_with_gate(c,s,drive)
        _assert_run_exact(candidate,reference_run(c,s,drive))
        first,trace=reference_step(c,s,drive[0])
        print(json.dumps({"default_rest_fp32_fixture_reason":reason,
                          "initial_voltage":float(s.voltage[0,0]),
                          "after_one_step":float(first.voltage[0,0]),
                          "after_one_adaptation":float(first.adaptation[0,0])},sort_keys=True))
    def test_no_spike_does_not_mean_stationary(self):
        c=Config((P(),),());s=initial(c,1);s.voltage[0,0]=F(-55)
        drive=np.zeros((12,1,1),dtype=np.float32)
        _,t=reference_step(c,s,drive[0])
        self.assertFalse(np.any(t.spikes))
        self.assertFalse(_same_array(t.voltage,s.voltage))
        self.assertFalse(_same_array(t.adaptation,s.adaptation))
        proposed,reason=attempt_quiet_span(c,s,drive)
        self.assertIsNone(proposed)
        self.assertEqual(reason,"nonstationary_reference_state")
        actual,why=run_with_gate(c,s,drive)
        _assert_run_exact(actual,reference_run(c,s,drive))
        self.assertEqual(actual.skipped_steps,0)
        print(json.dumps({"silent_drift_voltage_before":float(s.voltage[0,0]),
                          "silent_drift_voltage_after":float(t.voltage[0,0]),
                          "adaptation_before":float(s.adaptation[0,0]),
                          "adaptation_after":float(t.adaptation[0,0])},sort_keys=True))
    def test_zero_external_spontaneous_spike(self):
        c=Config((P(),),());s=initial(c,1);s.voltage[0,0]=F(-25)
        drive=np.zeros((12,1,1),dtype=np.float32)
        _,trace=reference_step(c,s,drive[0])
        self.assertTrue(trace.spikes[0,0])
        proposed,reason=attempt_quiet_span(c,s,drive)
        self.assertIsNone(proposed);self.assertEqual(reason,"spontaneous_or_other_spike_under_zero_input")
        _assert_run_exact(run_with_gate(c,s,drive)[0],reference_run(c,s,drive))
    def test_nonzero_adaptation_and_conductance(self):
        c=Config((P(),),());drive=np.zeros((12,1,1),dtype=np.float32)
        s=initial(c,1);s.adaptation[0,0]=F(5)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"nonstationary_reference_state")
        s=initial(c,1);s.g_inh[0,0]=F(.75)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"stored_conductance_not_canonical_zero")
        nxt,_=reference_step(c,s,drive[0])
        self.assertFalse(_same_array(s.g_inh,nxt.g_inh))
        self.assertLess(float(nxt.g_inh[0,0]),float(s.g_inh[0,0]))
        _assert_run_exact(run_with_gate(c,s,drive)[0],reference_run(c,s,drive))
    def test_future_ring_and_future_drive(self):
        c=quiet_fixture();s=initial(c,1,step=1)
        drive=np.zeros((12,1,c.n),dtype=np.float32)
        next_slot=(s.step+2)%c.phase_count
        s.pending_exc[next_slot,0,1]=F(.5)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"pending_ring_not_canonical_empty")
        ref=reference_run(c,s,drive)
        self.assertEqual(ref.trace[0].exc_current[0,1],0.)
        self.assertGreater(ref.trace[2].exc_current[0,1],0.)
        _assert_run_exact(run_with_gate(c,s,drive)[0],ref)
        s=initial(c,1);drive[8,0,0]=F(1e12)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"drive_not_canonical_zero_for_entire_span")
        actual,_=run_with_gate(c,s,drive);self.assertTrue(np.any(actual.trace[8].spikes))
        _assert_run_exact(actual,reference_run(c,s,drive))
    def test_noncanonical_empty_and_short_span(self):
        c=quiet_fixture();s=initial(c,1)
        drive=np.zeros((8,1,c.n),dtype=np.float32)
        drive[1,0,0]=F(-0.)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"drive_not_canonical_zero_for_entire_span")
        drive.fill(F(0));s.pending_inh[1,0,0]=F(-0.)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"pending_ring_not_canonical_empty")
        s=initial(c,1);s.g_exc[0,0]=F(-0.)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"stored_conductance_not_canonical_zero")
        edge=replace(c.edges[0],weight=-0.)
        bad=replace(c,edges=(edge,*c.edges[1:]))
        s=initial(bad,1)
        self.assertEqual(attempt_quiet_span(bad,s,drive)[1],"noncanonical_weight_zero")
        s=initial(c,1)
        self.assertEqual(attempt_quiet_span(c,s,drive[:4])[1],"no_steps_beyond_witness")
    def test_learning_is_refused_and_obligations_not_zero(self):
        c=replace(quiet_fixture(),learning=True);s=initial(c,1)
        drive=np.zeros((12,1,c.n),dtype=np.float32)
        self.assertEqual(attempt_quiet_span(c,s,drive)[1],"learning_state_requires_regular_update")
        with self.assertRaises(ValueError):run_with_gate(c,s,drive)
        witness=_learning_counterexamples()
        for name in ("arrival","post","eligibility"):
            self.assertLess(witness[name+"_after"],witness[name+"_before"])
        self.assertGreater(witness["weight_after_nonzero_reward"],witness["weight_before"])
        self.assertLess(witness["pair_delta_from_old_history"],0)
        self.assertGreater(witness["arrival_after_old_history_spike"],witness["arrival_after"])
        print(json.dumps({"illustrative_learning_obligations":witness},sort_keys=True))
    def test_closed_form_decay_not_bitwise_equal(self):
        a,b=_decay_counterexample()
        self.assertNotEqual(a.view(np.uint32),b.view(np.uint32))
        print(json.dumps({"repeated_decay_value":float(a),"collapsed_decay_value":float(b),
                          "repeated_bits":int(a.view(np.uint32)),
                          "collapsed_bits":int(b.view(np.uint32))},sort_keys=True))
    def test_checkpoint_reentry_and_chunk_split(self):
        c=quiet_fixture();s=initial(c,2,step=2)
        quiet=np.zeros((31,2,c.n),dtype=np.float32)
        q,why=run_with_gate(c,s,quiet)
        self.assertEqual(why,"certified_synthetic_stationary_span")
        restored=fixture_checkpoint_roundtrip(q.state,c)
        active=np.zeros((12,2,c.n),dtype=np.float32)
        active[0,0,0]=F(1e12);active[3,0,2]=F(1e12)
        resumed=reference_run(c,restored,active)
        uninterrupted=reference_run(c,s,np.concatenate((quiet,active),axis=0))
        self.assertTrue(any(np.any(t.spikes) for t in resumed.trace))
        self.assertTrue(any(np.any(t.exc_current!=0) for t in resumed.trace))
        self.assertTrue(any(np.any(t.inh_current!=0) for t in resumed.trace))
        self.assertTrue(_same_state(resumed.state,uninterrupted.state))
        self.assertTrue(all(_same_trace(x,y) for x,y in zip(q.trace+resumed.trace,uninterrupted.trace)))
        self.assertEqual(resumed.state.step,45)
    def test_empty_graph_phase(self):
        c=replace(quiet_fixture(),edges=());s=initial(c,1)
        drive=np.zeros((8,1,c.n),dtype=np.float32)
        result,_=attempt_quiet_span(c,s,drive)
        self.assertEqual(result.evaluated_steps,1)
        self.assertEqual(result.skipped_steps,7)
        _assert_run_exact(result,reference_run(c,s,drive))
    def test_invalid_data_is_rejected(self):
        c=quiet_fixture();s=initial(c)
        drive=np.zeros((12,2,c.n),dtype=np.float32)
        for bad in (drive.astype(np.float64),drive[:,:,:1],drive[:0]):
            with self.assertRaises(ValueError):attempt_quiet_span(c,s,bad)
        bad=drive.copy();bad[0,0,0]=np.nan
        with self.assertRaises(ValueError):attempt_quiet_span(c,s,bad)
        s.pending_exc[0,0,0]=F(-.1)
        with self.assertRaises(ValueError):attempt_quiet_span(c,s,drive)
        s.pending_exc[0,0,0]=F(0);s.step=2**63-3
        with self.assertRaises(ValueError):attempt_quiet_span(c,s,drive)

if __name__=="__main__":
    unittest.main(verbosity=2)
