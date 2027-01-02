"""Manufactured fixed direct-current SNN predictor, separate offline ANN teacher."""
from dataclasses import dataclass, asdict
from itertools import permutations
import hashlib
import math
import torch
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters, ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState
from core.execution.fixed_execution import prepare_fixed_circuit
from core.multiscale.adaptive_resolution import ResolutionTier
from core.multiscale.cross_scale_signals import spikes_to_rate
from evaluation.thalamic_replay_shadow import _bytes, _precision_binding
from evaluation.thalamic_temporal_transfer import Z, READOUTS, ETA, BOUND, ROTATE, predict, train_update, score_teacher, _digest, _gains

LANES = ('screen','camera','audio')
STEPS = 16
OFFSETS = (-25,0,25)
TRAIN = tuple(permutations((-4,0,4)))
EVAL = tuple(permutations((-3,1,3)))
FIXTURE = tuple(('TRAIN',x) for x in TRAIN) + tuple(('EVAL',x) for x in EVAL)
MARGIN = 0.0001
CONTRACT = ('manufactured-independent-drive-v1','529d9a0a9c67cf2dbd19c32c0e5f945a49494044',LANES,STEPS,1.0,OFFSETS,175,25,FIXTURE,MARGIN,5,2)
SEAL = _digest(CONTRACT)
_NEURON = 'heterogeneous_adex_runtime'
_CIRCUIT = 'heterogeneous_adex_circuit'
_META = ('schema_version','logical_step','config_fingerprint')
_NT = ('voltage_mV','adaptation_pA')
_CT = ('excitatory_nS','inhibitory_nS','pending_excitatory_nS','pending_inhibitory_nS')


def _configs():
    # Every previous manufactured two-neuron parameter is explicit.
    p = AdExParameters(capacitance_pF=20.,leak_conductance_nS=1.,resting_potential_mV=-65.,
                      slope_factor_mV=2.,exponential_threshold_mV=-50.,spike_cutoff_mV=-40.,
                      reset_potential_mV=-65.,adaptation_coupling_nS=0.,
                      adaptation_time_constant_ms=100.,spike_adaptation_pA=0.)
    out = []
    for lane in LANES:
        graph = SparseConnectivity(torch.tensor([0,1],dtype=torch.int64,device='cpu'),
            torch.tensor([1,0],dtype=torch.int64,device='cpu'),
            torch.tensor([0.2,0.1],dtype=torch.float64,device='cpu'),
            torch.tensor([False,True],dtype=torch.bool,device='cpu'),2,2)
        out.append(HeterogeneousCircuitConfiguration(HeterogeneousAdExConfiguration(('fixture-e','fixture-i'),(p,p)),
            graph,(1,2),1.,substeps=1,conductance=ConductanceSynapseParameters(
                excitatory_reversal_mV=0.,inhibitory_reversal_mV=-75.,excitatory_decay_ms=5.,inhibitory_decay_ms=10.),
            provenance_fingerprint=_digest([SEAL,'fixed-direct-current',lane]),plasticity_parameters=None,excitatory_budget_nS=None))
    return tuple(out)


def _observations(x):
    if (type(x) is not tuple or len(x) != 3 or any(v is not None and
            (type(v) is not int or not -4 <= v <= 4) for v in x)):
        raise ValueError('expected bounded manufactured quarter-unit lanes')
    return tuple(v is not None for v in x)


def encode_current(x):
    _observations(x)
    return tuple(None if v is None else torch.full((STEPS,1,2),175+25*v+off,
        dtype=torch.float64,device='cpu') for v,off in zip(x,OFFSETS))


def _tensor(t,shape,seen):
    if (type(t) is not torch.Tensor or t.dtype != torch.float64 or t.device.type != 'cpu'
            or t.shape != shape or t.layout != torch.strided or not t.is_contiguous()
            or t.storage_offset()!=0 or t.requires_grad or not bool(torch.isfinite(t).all())):
        raise ValueError('invalid native tensor')
    storage = t.untyped_storage(); start = storage.data_ptr(); end = start+storage.nbytes()
    if (start<=0 or storage.nbytes()!=t.numel()*t.element_size()
            or any(start<hi and lo<end for lo,hi in seen)):
        raise ValueError('aliased or oversized native storage')
    seen.append((start,end))
    return hashlib.sha256(_bytes(t)).hexdigest()


def _serialized(sections,cfg,step,seen):
    if type(sections) is not dict or set(sections)!= {_NEURON,_CIRCUIT}:
        raise ValueError('invalid native sections')
    n,c = sections[_NEURON],sections[_CIRCUIT]
    if (type(n) is not dict or type(c) is not dict or set(n)!=set(_META+('neuron_ids',)+_NT)
            or set(c)!=set(_META+_CT)):
        raise ValueError('invalid native section fields')
    for row,fp in ((n,cfg.neurons.fingerprint(dt_ms=1.,substeps=1)),(c,cfg.fingerprint())):
        if (type(row['schema_version']) is not int or row['schema_version']!=1
                or type(row['logical_step']) is not int or row['logical_step']!=step
                or row['config_fingerprint']!=fp):
            raise ValueError('wrong native clock or configuration')
    if type(n['neuron_ids']) is not list or tuple(n['neuron_ids'])!=cfg.neurons.neuron_ids:
        raise ValueError('wrong native neuron roster')
    dig = [(k,_tensor(n[k],(1,2),seen)) for k in _NT]
    for k in _CT:
        t = c[k]; dig.append((k,_tensor(t,(2,1,2) if k.startswith('pending_') else (1,2),seen)))
        if bool((t<0).any()): raise ValueError('negative conductance state')
    return _digest([tuple(n[k] for k in _META),tuple(c[k] for k in _META),n['neuron_ids'],dig])


@dataclass(frozen=True,eq=False)
class NativeCheckpoint:
    binding: str
    cursor: int
    clocks: tuple
    sections: tuple
    state_sha256: str


def _binding(cfg,precision):
    return _digest([SEAL,[c.fingerprint() for c in cfg],precision])


def _native_digest(binding,cursor,clocks,sections,cfg):
    if (type(cursor) is not int or not 0<=cursor<=len(FIXTURE) or type(clocks) is not tuple
            or type(sections) is not tuple or len(clocks)!=3 or len(sections)!=3):
        raise ValueError('invalid native checkpoint roster')
    seen=[]; ids=[]
    for clock,sec,c in zip(clocks,sections,cfg):
        if type(clock) is not int or not 0<=clock<=cursor*STEPS or clock%STEPS:
            raise ValueError('invalid native lane clock')
        if clock==0:
            if sec is not None: raise ValueError('nonempty genesis lane')
            ids.append(None)
        else:
            ids.append(_serialized(sec,c,clock,seen))
    return _digest([binding,cursor,clocks,ids])


def _check_native(prior,cfg,binding):
    if (type(prior) is not NativeCheckpoint or prior.binding!=binding
            or _native_digest(binding,prior.cursor,prior.clocks,prior.sections,cfg)!=prior.state_sha256):
        raise ValueError('native checkpoint hash or binding mismatch')
    for sec,c,t in zip(prior.sections,cfg,prior.clocks):
        if sec is not None:
            HeterogeneousCircuitState.from_sections(sec,c,expected_logical_step=t)


@dataclass(frozen=True)
class DriveReceipt:
    cursor: int
    values: tuple
    valid: tuple
    applied_sha256: tuple
    start_steps: tuple
    end_steps: tuple
    rates_hz: tuple
    native_sha256: str


@torch.no_grad()
def predict_window(x,prior=None):
    """Fixed direct-current predictor; no teacher inputs, calls or ANN import here."""
    valid=_observations(x)
    precision=_precision_binding(); cfg=_configs(); binding=_binding(cfg,precision)
    if prior is None:
        cursor=0; clocks=(0,0,0); sections=(None,)*3
    else:
        _check_native(prior,cfg,binding)
        cursor=prior.cursor; clocks=prior.clocks; sections=prior.sections
    if cursor>=len(FIXTURE): raise ValueError('native horizon exhausted')
    # Check and restore every prior lane before preparing any numerical call.
    old=tuple(None if sec is None else HeterogeneousCircuitState.from_sections(sec,c,
        expected_logical_step=t) for sec,c,t in zip(sections,cfg,clocks))
    currents=encode_current(x)
    rates=[]; end=[]; after=[]; applied=[]
    for i,(current,c,t,state) in enumerate(zip(currents,cfg,clocks,old)):
        if current is None:
            rates.append(0.); end.append(t); applied.append(None)
            after.append(None if state is None else state.to_sections(c)); continue
        prepared=prepare_fixed_circuit(c,profile='reference')
        if prepared.config_fingerprint!=c.fingerprint():
            raise ValueError('prepared circuit fingerprint mismatch')
        result=prepared.simulate(current,initial_state=state)
        if result.final_state.neuron.logical_step!=t+STEPS or result.spikes.dtype!=torch.bool or result.spikes.shape!=(STEPS,1,2):
            raise ArithmeticError('native clock or spike shape mismatch')
        signal=spikes_to_rate(result.spikes,tier=ResolutionTier.MESO,dt_ms=1.,bin_steps=STEPS,logical_start_step=t)
        rate=float(signal.values[0,0].to(dtype=torch.float64).mean())
        if not math.isfinite(rate) or not 0.<=rate<=1000.: raise ArithmeticError('invalid native rate')
        rates.append(rate); end.append(t+STEPS)
        applied.append(hashlib.sha256(_bytes(current)).hexdigest())
        after.append(result.final_state.to_sections(c))
    clocks2=tuple(end); sections2=tuple(after)
    native_sha=_native_digest(binding,cursor+1,clocks2,sections2,cfg)
    if _precision_binding()!=precision: raise ArithmeticError('CPU precision drift')
    nxt=NativeCheckpoint(binding,cursor+1,clocks2,sections2,native_sha)
    _check_native(nxt,cfg,binding)
    return DriveReceipt(cursor,x,valid,tuple(applied),clocks,clocks2,tuple(rates),native_sha),nxt


def offline_ann_teacher(x):
    """Analytic identity projection / lane-local spotlight 2*x, zero bias.
    Quarter-unit integer x means logits x/2. Separate caller, never predictor.
    """
    if not all(_observations(x)): raise ValueError('full fixture teacher only')
    logits=tuple(v/2. for v in x); m=max(logits)
    lse=m+math.log(math.fsum(math.exp(v-m) for v in logits))
    lp=tuple(v-lse for v in logits)
    return tuple(math.exp(v) for v in lp),lp


@dataclass(frozen=True)
class WindowRecord:
    phase: str
    drive: DriveReceipt
    weights: tuple
    logp: tuple
    gains_before: tuple
    gains_after: tuple
    updates: tuple


@dataclass(frozen=True,eq=False)
class TransferCheckpoint:
    native: NativeCheckpoint
    gains: tuple
    records: tuple
    state_sha256: str


def _sha_syntax(value):
    return (type(value) is str and len(value)==64
            and all(c in '0123456789abcdef' for c in value))


def _validate_train_transition(x,rates,before,weights):
    """Pure receipt validation: no offline teacher or learner callback.
    Reconstruct the declared soft target and exact projected CE transition.
    """
    qualified=all(v>0. for v in rates)
    if not qualified:
        return before,(False,)*4
    logits=tuple(v/2. for v in x); m=max(logits)
    lse=m+math.log(math.fsum(math.exp(v-m) for v in logits))
    raw=tuple(math.exp(v-lse) for v in logits)
    total=math.fsum(raw)
    q=tuple(v/total for v in raw)
    permuted=tuple(q[i] for i in ROTATE)
    after=list(before)
    for i,target in ((2,q),(3,permuted)):
        after[i]=tuple(max(-BOUND,min(BOUND,b+ETA*(t-p)))
                       for b,t,p in zip(before[i],target,weights[i]))
    return tuple(after),(False,False,True,True)


def _transfer_digest(native,gains,records):
    if type(records) is not tuple or not records or len(records)!=native.cursor or type(gains) is not tuple or len(gains)!=4:
        raise ValueError('invalid transfer roster')
    before=(Z,)*4
    for i,row in enumerate(records):
        if (type(row) is not WindowRecord or type(row.drive) is not DriveReceipt
                or type(row.drive.cursor) is not int or row.drive.cursor!=i
                or type(row.phase) is not str or type(row.drive.values) is not tuple
                or (row.phase,row.drive.values)!=FIXTURE[i]
                or type(row.drive.start_steps) is not tuple or type(row.drive.end_steps) is not tuple
                or any(type(t) is not int for t in row.drive.start_steps+row.drive.end_steps)
                or row.drive.start_steps!=(i*STEPS,)*3 or row.drive.end_steps!=((i+1)*STEPS,)*3
                or type(row.drive.valid) is not tuple or len(row.drive.valid)!=3
                or any(type(v) is not bool for v in row.drive.valid) or row.drive.valid!=(True,)*3
                or type(row.drive.rates_hz) is not tuple or len(row.drive.rates_hz)!=3
                or any(type(v) is not float or not math.isfinite(v) or not 0.<=v<=1000. for v in row.drive.rates_hz)
                or not _sha_syntax(row.drive.native_sha256)
                or type(row.updates) is not tuple or len(row.updates)!=4
                or any(type(v) is not bool for v in row.updates) or any(row.updates[:2])
                or type(row.gains_before) is not tuple or type(row.gains_after) is not tuple
                or len(row.gains_before)!=4 or len(row.gains_after)!=4
                or _digest(row.gains_before)!=_digest(before)
                or _digest(row.gains_after[:2])!=_digest((Z,Z))):
            raise ValueError('transfer history mismatch')
        expected_applied=tuple(hashlib.sha256(_bytes(t)).hexdigest() for t in encode_current(row.drive.values))
        if (type(row.drive.applied_sha256) is not tuple or row.drive.applied_sha256!=expected_applied):
            raise ValueError('recorded current differs from fixed encoder')
        for b in row.gains_after: _gains(b)
        pred=tuple(predict(row.drive.rates_hz,row.drive.valid,b) for b in before)
        weights=tuple(p for p,_ in pred)
        if (_digest(row.weights)!=_digest(weights)
                or _digest(row.logp)!=_digest(tuple(lp for _,lp in pred))):
            raise ValueError('readout record differs from actual rates')
        if row.phase=='TRAIN':
            expected_gains,expected_flags=_validate_train_transition(row.drive.values,row.drive.rates_hz,before,weights)
        else:
            expected_gains,expected_flags=before,(False,)*4
        if row.updates!=expected_flags or _digest(row.gains_after)!=_digest(expected_gains):
            raise ValueError('recorded gain transition differs from fixed algorithm')
        before=row.gains_after
    if (_digest(before)!=_digest(gains) or records[-1].drive.native_sha256!=native.state_sha256
            or native.clocks!=(native.cursor*STEPS,)*3): raise ValueError('transfer terminal mismatch')
    return _digest([SEAL,native.state_sha256,gains,[asdict(r) for r in records]])


def _check_transfer(prior):
    if type(prior) is not TransferCheckpoint: raise ValueError('invalid transfer checkpoint')
    cfg=_configs(); _check_native(prior.native,cfg,_binding(cfg,_precision_binding()))
    if _transfer_digest(prior.native,prior.gains,prior.records)!=prior.state_sha256:
        raise ValueError('transfer checkpoint hash mismatch')


def step(prior=None):
    """Fixed chronological fixture only; teacher invoked after TRAIN prediction."""
    if prior is None: j=0; native=None; gains=(Z,)*4; records=()
    else:
        _check_transfer(prior)
        j=prior.native.cursor; native=prior.native; gains=prior.gains; records=prior.records
    if j>=len(FIXTURE): raise ValueError('fixture exhausted')
    phase,x=FIXTURE[j]
    drive,next_native=predict_window(x,native)
    out=tuple(predict(drive.rates_hz,drive.valid,b) for b in gains)
    weights=tuple(p for p,_ in out); lp=tuple(v for _,v in out)
    if _digest(weights[0])!=_digest(weights[1]): raise ArithmeticError('fixed/zero mismatch')
    if phase=='TRAIN':
        q,_=offline_ann_teacher(x)
        updates=tuple(train_update(drive.rates_hz,drive.valid,b,q,control=arm) for b,arm in zip(gains,READOUTS))
    else: updates=tuple((b,False) for b in gains)
    after,flags=tuple(b for b,_ in updates),tuple(flag for _,flag in updates)
    row=WindowRecord(phase,drive,weights,lp,gains,after,flags); records=records+(row,)
    return row,TransferCheckpoint(next_native,after,records,_transfer_digest(next_native,after,records))


def _correct(p,target):
    return int(p is not None and p[target]==max(p) and sum(v==max(p) for v in p)==1)


def _metrics(records,updates,distinct):
    # Separate offline scorer called only after sealed fixture output exists.
    correct=[0]*5; ce=[]; teacher_ce=[]; ann_hard=[]; ann_teacher=[]
    for row in records:
        x=row.drive.values; target=x.index(max(x)); q,ann_lp=offline_ann_teacher(x)
        ann_hard.append(-ann_lp[target]); ann_teacher.append(score_teacher(q,row.drive.valid,ann_lp))
        probs=row.weights+(q,); logp=row.logp+(ann_lp,)
        for i,p in enumerate(probs): correct[i]+=_correct(p,target)
        if all(lp[target] is not None for lp in logp): ce.append(tuple(-lp[target] for lp in logp))
        tc=tuple(score_teacher(q,row.drive.valid,lp) for lp in logp)
        if all(v is not None for v in tc): teacher_ce.append(tc)
    def means(rows):
        return tuple(math.fsum(r[i] for r in rows)/len(rows) for i in range(5)) if rows else None
    hard=means(ce)
    improves=bool(len(ce)>=5 and updates>=2 and distinct and correct[2]>max(correct[0],correct[3])
                   and hard[2]+MARGIN<min(hard[0],hard[3]))
    return {'status':'MANUFACTURED_INDEPENDENT_DRIVE_WITNESS' if improves else 'INCONCLUSIVE',
            'order':READOUTS+('fixed_ann',),'correct':tuple(correct),'denominator':6,
            'hard_scored':len(ce),'hard_missing':6-len(ce),'hard_ce':hard,
            'teacher_scored':len(teacher_ce),'teacher_missing':6-len(teacher_ce),'teacher_ce':means(teacher_ce),
            'ann_hard_ce_all':math.fsum(ann_hard)/6,'ann_teacher_ce_all':math.fsum(ann_teacher)/6,
            'train_updates':updates}


def summarize(prior):
    _check_transfer(prior)
    if prior.native.cursor!=len(FIXTURE): raise ValueError('incomplete fixture')
    updates=sum(int(r.updates[2]) for r in prior.records)
    return _metrics(prior.records[len(TRAIN):],updates,_digest(prior.gains[2])!=_digest(prior.gains[3]))
