"""Prospective independent manufactured relation receipt and trace custody.

Source only. No task cases, graph construction, receipts, native simulation
or scoring on import. This is a trusted synchronous in-memory actor, not a
real action authority or durable/malicious-process isolation boundary.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import math
import struct
from threading import RLock

import torch

from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession,NATIVE,CIRCUIT,TRACE_FIELDS,canonical,fingerprint,digest_ok,identity,integer,
    initial_native,native_id,checked_record,checked_config,validate_offer,tensor_id,trace_payload_id,
)
from core.execution.receipt_bound_weight_lineage import (
    TrainEpisode,WeightExport,terminal_candidate,derive_next_train_config,
    FrozenEvaluator,FrozenCaseResult,EvalQuery,EvalReceipt,evaluation_request,
)
from evaluation.native_temporal_relation_plan import (
    TRAIN_SEEDS,TrainSlot,manifest_digest,require,
)
from evaluation.native_temporal_relation_authority import (
    TrainLanePlan,observation_digest,IndependentEvalRegistry,IndependentPrivateScorer,SealedPredictions,
    validate_task_lanes,independent_lane_approvals,frozen_configuration_digest,
)
from evaluation.native_temporal_relation_fixture import (
    N,WINDOW,RawCurrent,TrainCommand,RenderedCase,scheduled_command,command_digest,
    expected_train_observation,SyntheticRelationEnvironment,initial_relation_source,relation_configuration,
    verify_relation_configuration,
)


def raw_tensor_digest(raw,shape,dtype):
    require(type(shape) is tuple and all(type(x) is int and x>0 for x in shape)
            and dtype in ('torch.float32','torch.bool') and type(raw) is bytes
            and len(raw)==math.prod(shape)*(1 if dtype=='torch.bool' else 4),
            'exact raw tensor evidence backing')
    if dtype=='torch.bool':
        require(all(v in (0,1) for v in raw),'noncanonical raw bool evidence')
    else:
        require(all(math.isfinite(v) for v in struct.unpack('<'+str(math.prod(shape))+'f',raw)),
                'nonfinite raw FP32 evidence')
    return fingerprint({'dtype':dtype,'shape':list(shape),'raw_sha256':sha256(raw).hexdigest()})


@dataclass(frozen=True)
class TraceEvidence:
    """Owned immutable actual normal trace bytes, never a reconstructed trace."""
    steps: int
    neurons: int
    fields: tuple[tuple[str,bytes],...]
    digest: str

    def verify(self):
        require(type(self.fields) is tuple and tuple(k for k,_ in self.fields)==TRACE_FIELDS
                and integer(self.steps,1,32) and integer(self.neurons,1,16),'trace evidence geometry')
        digests={name:raw_tensor_digest(raw,(self.steps,1,self.neurons),
                     'torch.bool' if name=='spikes' else 'torch.float32') for name,raw in self.fields}
        require(digest_ok(self.digest) and fingerprint(digests)==self.digest,
                'trace evidence digest mismatch')


def own_normal_trace(trace,steps,expected,neurons=N):
    require(trace_payload_id(trace,steps,neurons)==expected,
            'actual normal trace differs from canonical receipt')
    owned={k:trace[k].detach().clone() for k in TRACE_FIELDS}
    require(trace_payload_id(owned,steps,neurons)==expected
            and trace_payload_id(trace,steps,neurons)==expected,'normal trace changed during copy')
    evidence=TraceEvidence(steps,neurons,tuple((k,owned[k].numpy().tobytes(order='C'))
                            for k in TRACE_FIELDS),expected)
    evidence.verify()
    return owned,evidence


@dataclass(frozen=True)
class TrainDiagnostic:
    """Diagnostic choice only, never the scheduled applied action or label."""
    choice: str
    conjunction_spikes: int
    margin_pA: float


def train_query_readout(normal_trace,digest):
    """Exact same predeclared query-relative readout as frozen evaluation.

    Query is always offset 0 in its actual TRAIN window. No context or
    conjunction identity, label, actor score, learned weights or ANN SSM.
    """
    require(trace_payload_id(normal_trace,WINDOW,N)==digest,'confirmed normal TRAIN query trace required')
    count=int(normal_trace['spikes'][1:3,0,6:10].sum().item())
    a=float(normal_trace['excitatory_current_pA'][2:4,0,10].mean().item())
    b=float(normal_trace['excitatory_current_pA'][2:4,0,11].mean().item())
    margin=abs(a-b)
    require(math.isfinite(a) and math.isfinite(b) and math.isfinite(margin),'finite TRAIN choice currents')
    choice='ABSTAIN' if count!=1 or max(a,b)<=0. or margin<1. else ('SAME' if a>b else 'DIFFERENT')
    return TrainDiagnostic(choice,count,margin)


@dataclass(frozen=True)
class AppliedObservation:
    command: TrainCommand
    current: RawCurrent
    experience: bytes


@dataclass(frozen=True)
class TensorEvidence:
    name: str
    shape: tuple[int,...]
    dtype: str
    raw: bytes
    digest: str

    def verify(self,name,shape,dtype):
        require((self.name,self.shape,self.dtype)==(name,shape,dtype)
                and self.digest==raw_tensor_digest(self.raw,shape,dtype),
                'native raw field digest mismatch')
        return self.digest


def own_field(name,value,shape,dtype):
    digest=tensor_id(value,shape,dtype)
    result=TensorEvidence(name,shape,str(dtype),value.numpy().tobytes(order='C'),digest)
    result.verify(name,shape,str(dtype))
    return result


def native_geometry(c):
    n=c.connectivity.n_pre; e=c.connectivity.edge_count; d=c.max_delay
    return (
        ('voltage_mV',(1,n),torch.float32),('adaptation_pA',(1,n),torch.float32),
        ('excitatory_nS',(1,n),torch.float32),('inhibitory_nS',(1,n),torch.float32),
        ('pending_excitatory_nS',(d,1,n),torch.float32),('pending_inhibitory_nS',(d,1,n),torch.float32),
        ('arrival_trace',(1,e),torch.float32),('post_trace',(1,n),torch.float32),
        ('weights_nS',(1,e),torch.float32),('spike_history',(d,1,n),torch.bool),
        ('eligibility',(1,e),torch.float32),
    )


@dataclass(frozen=True)
class PlasticityEvidence:
    """Actual canonical boundary words, not same-step reward eligibility."""
    fields: tuple[TensorEvidence,...]

    def verify(self,c):
        geometry=native_geometry(c)[6:]
        require(type(self.fields) is tuple and len(self.fields)==len(geometry)
                and all(type(x) is TensorEvidence for x in self.fields),'plasticity custody geometry')
        return {name:ev.verify(name,shape,str(dtype))
                for ev,(name,shape,dtype) in zip(self.fields,geometry)}


@dataclass(frozen=True)
class NativeBoundaryEvidence:
    """Complete actual native_id preimage and raw field custody.

    Each field, including every immutable plasticity raw word, is linked
    to the separately anchored native_after, not a local rehash alone.
    """
    preimage: bytes
    fields: tuple[TensorEvidence,...]  # six non-plasticity native fields
    plasticity: PlasticityEvidence

    def verify(self,c,step,expected_native):
        geometry=native_geometry(c)[:6]
        require(type(self.preimage) is bytes and type(self.fields) is tuple
                and len(self.fields)==len(geometry) and all(type(x) is TensorEvidence for x in self.fields)
                and type(self.plasticity) is PlasticityEvidence
                and digest_ok(expected_native),'complete canonical native evidence')
        digests={name:ev.verify(name,shape,str(dtype))
                 for ev,(name,shape,dtype) in zip(self.fields,geometry)}
        digests.update(self.plasticity.verify(c))
        expected={'step':step,'config':c.fingerprint(),
                  'neuron_config':c.neurons.fingerprint(dt_ms=c.dt_ms,substeps=c.substeps),
                  'neurons':list(c.neurons.neuron_ids),'sections':digests}
        require(self.preimage==canonical(expected) and fingerprint(expected)==expected_native,
                'native boundary preimage differs from canonical native_after')


def own_native_boundary(sections,c,step,expected_native):
    # Pinned native_id verifies exact schemas/dtypes/backing/nonaliasing
    # before any copy; the independent raw preimage is verified again.
    require(native_id(sections,c,step)==expected_native,'actual native boundary identity')
    a=sections[NATIVE]; b=sections[CIRCUIT]; p=b['plasticity']
    geometry=native_geometry(c)
    values=(a['voltage_mV'],a['adaptation_pA'],b['excitatory_nS'],b['inhibitory_nS'],
            b['pending_excitatory_nS'],b['pending_inhibitory_nS'],p['arrival_trace'],p['post_trace'],
            p['weights_nS'],p['spike_history'],p['eligibility'])
    evidence=tuple(own_field(name,t,shape,dtype)
                   for (name,shape,dtype),t in zip(geometry,values))
    preimage=canonical({'step':step,'config':b['config_fingerprint'],
                       'neuron_config':a['config_fingerprint'],'neurons':a['neuron_ids'],
                       'sections':{ev.name:ev.digest for ev in evidence}})
    result=NativeBoundaryEvidence(preimage,evidence[:6],PlasticityEvidence(evidence[6:]))
    result.verify(c,step,expected_native)
    require(native_id(sections,c,step)==expected_native,'actual native boundary changed during copy')
    return result


def prefix_anchor(scope,ledger,native):
    require(digest_ok(scope) and type(ledger) is list and digest_ok(native),'canonical prefix identity')
    return fingerprint({'scope':scope,'ledger':ledger,'native':native})


@dataclass(frozen=True)
class NormalCommitEvidence:
    scope: str
    sequence: int
    prior_anchor: str
    anchor: str
    experience_digest: str
    native_digest: str
    trace: TraceEvidence
    native: NativeBoundaryEvidence

    def verify(self,c,scope,ledger,window,genesis_native):
        require(self.scope==scope and integer(self.sequence,0,len(ledger)-1)
                and type(self.trace) is TraceEvidence and type(self.native) is NativeBoundaryEvidence,
                'normal commit evidence scope/index')
        seq=self.sequence; entry=ledger[seq]
        previous=genesis_native if seq==0 else ledger[seq-1]['native_after']
        require(self.prior_anchor==prefix_anchor(scope,ledger[:seq],previous)
                and self.anchor==prefix_anchor(scope,ledger[:seq+1],entry['native_after'])
                and self.experience_digest==fingerprint(entry['experience'])
                and self.native_digest==entry['native_after'],
                'historical normal commit anchor/native prefix mismatch')
        require(self.trace.steps==window and self.trace.neurons==c.connectivity.n_pre
                and self.trace.digest==entry['trace'],'historical normal trace receipt mismatch')
        self.trace.verify()
        self.native.verify(c,(seq+1)*window,entry['native_after'])


@dataclass(frozen=True)
class NormalCommitCapture:
    """Internal normal-return result, mutable owned trace never authoritative."""
    evidence: NormalCommitEvidence
    owned_trace: dict


def commit_normal_custody(learner,configuration,actor,*,scope,prior_anchor,candidate,grant,window):
    """Protocol-independent public #657 normal commit + exact custody.

    Used by the actual task driver AND separate non-task boundary tests.
    Requires an externally granted ALREADY STAGED native candidate;
    never invokes propose/simulate, retries or reconcile. A lost ACK
    or postcommit read failure returns no normal evidence, even if
    canonical state later reconciles.
    """
    require(type(learner) is ReceiptBoundLearningSession and learner.scope==scope
            and digest_ok(prior_anchor) and digest_ok(candidate) and grant is not None
            and integer(window,1,16),'normal commit custody scope/grant')
    c=checked_config(configuration,configuration.provenance_fingerprint,window)
    genesis_native=native_id(initial_native(c),c,0)
    a,prior=actor.read(scope); h,_,_=checked_record(prior,scope,c,window,genesis_native)
    require(a==h==prior_anchor,'normal commit custody stale prior anchor')
    staged=learner.staged_record(candidate); stage,_,_=checked_record(staged,scope,c,window,genesis_native)
    require(stage==candidate and len(staged['ledger'])==len(prior['ledger'])+1
            and staged['ledger'][:-1]==prior['ledger'],'exact normal staged prefix')
    trace=learner.commit(grant,candidate)
    anchor,snapshot=learner.snapshot()
    actor_anchor,canonical_record=actor.read(scope)
    state,_,native=checked_record(snapshot,scope,c,window,genesis_native)
    actual,_,actual_native=checked_record(canonical_record,scope,c,window,genesis_native)
    require(anchor==actor_anchor==state==actual==candidate and native==actual_native
            and snapshot['ledger']==canonical_record['ledger']==staged['ledger'],
            'normal public commit canonical snapshot identity')
    seq=len(prior['ledger']); entry=canonical_record['ledger'][seq]
    owned,trace_ev=own_normal_trace(trace,window,entry['trace'],c.connectivity.n_pre)
    boundary=own_native_boundary(canonical_record['native'],c,(seq+1)*window,native)
    ev=NormalCommitEvidence(scope,seq,prior_anchor,anchor,fingerprint(entry['experience']),native,
                            trace_ev,boundary)
    ev.verify(c,scope,canonical_record['ledger'],window,genesis_native)
    return NormalCommitCapture(ev,owned)


@dataclass(frozen=True)
class TrainWindowEvidence:
    normal: NormalCommitEvidence
    current: RawCurrent
    diagnostic: TrainDiagnostic | None

    @property
    def sequence(self):
        return self.normal.sequence

    @property
    def anchor(self):
        return self.normal.anchor

    @property
    def trace(self):
        return self.normal.trace

    @property
    def experience_digest(self):
        return self.normal.experience_digest

    @property
    def native_digest(self):
        return self.normal.native_digest

    @property
    def plasticity(self):
        return self.normal.native.plasticity


@dataclass(frozen=True)
class ClosedTrainAudit:
    """External audit/baseline owner only; not model input or HELD feedback."""
    episode: TrainEpisode
    export_digest: str
    actually_applied_choice: str
    true_feedback: int
    intervention_outcome_digest: str
    windows: tuple[TrainWindowEvidence,...]


@dataclass(frozen=True)
class BaselineTrainInput:
    """Allowlisted actual observed input through query+3, no native evidence."""
    task_id: str
    seed: str
    stage: str
    ordinal: int
    query_step: int
    current: RawCurrent


@dataclass(frozen=True)
class BaselineTrainFeedback:
    """Separate actual TRAIN action/outcome supervision receipt, not features."""
    task_id: str
    seed: str
    stage: str
    ordinal: int
    applied_choice: str
    true_feedback: int
    outcome_digest: str
    action_experience_digest: str
    terminal_export_digest: str


def project_train_for_baseline(audit):
    """External owner only; never hand ClosedTrainAudit to actual trainer."""
    require(type(audit) is ClosedTrainAudit and type(audit.episode) is TrainEpisode
            and audit.episode.kind=='TRAIN_EPISODE' and audit.episode.arm=='signed'
            and len(audit.windows)==audit.episode.expected_windows in (4,5)
            and all(type(x) is TrainWindowEvidence for x in audit.windows)
            and tuple(x.sequence for x in audit.windows)==tuple(range(len(audit.windows)))
            and audit.actually_applied_choice in ('SAME','DIFFERENT')
            and type(audit.true_feedback) is int and audit.true_feedback in (-1,1)
            and digest_ok(audit.intervention_outcome_digest) and digest_ok(audit.export_digest),
            'independently closed signed TRAIN baseline audit required')
    ep=audit.episode; qseq=ep.expected_windows-3; q=qseq*WINDOW
    require(audit.windows[qseq].diagnostic is not None
            and all(x.current.steps==WINDOW for x in audit.windows),'actual normal TRAIN query receipt')
    raw=b''.join(x.current.raw for x in audit.windows[:qseq+1])[:4*(q+4)*N]
    current=RawCurrent(q+4,raw); current.digest()
    inputs=BaselineTrainInput(ep.task_id,ep.seed,ep.stage,ep.ordinal,q,current)
    feedback=BaselineTrainFeedback(ep.task_id,ep.seed,ep.stage,ep.ordinal,
                   audit.actually_applied_choice,audit.true_feedback,audit.intervention_outcome_digest,
                   audit.windows[qseq+1].experience_digest,audit.export_digest)
    return inputs,feedback


class ManufacturedRelationReceiptActor:
    """Externally preauthorized exact one-episode synthetic receipt actor.

    No model-selected commands, out-of-plan outcomes or externally supplied
    canonical state authority. Independently owned config/slot/genesis,
    monotonic deterministic logical clocks and actual command applications.
    Only the external trusted normal runner may consume its grants.
    """
    def __init__(self,configuration,episode,slot,*,approved_fingerprint,approved_scope,approved_genesis):
        require(type(episode) is TrainEpisode and type(slot) is TrainSlot,'independent TRAIN scope')
        episode.validate(); slot.validate()
        require(episode.kind=='TRAIN_EPISODE' and episode.arm in ('signed','zero','wrong')
                and episode.seed==slot.seed and episode.stage==slot.phase and episode.ordinal==slot.ordinal
                and episode.task_id==slot.task_id() and episode.window_steps==WINDOW
                and episode.expected_windows==slot.expected_windows,'exact authorized relation episode')
        self._c=verify_relation_configuration(configuration,configuration.provenance_fingerprint,
                                               initial=episode.ordinal==0)
        self._episode=episode; self._slot=slot; self._environment=SyntheticRelationEnvironment(slot)
        self._scope=episode.scope(self._c); native=initial_native(self._c)
        self._genesis_native=native_id(native,self._c,0)
        self._record={'scope':self._scope,'ledger':[],'native':native}
        self._anchor,_,_=checked_record(self._record,self._scope,self._c,WINDOW,self._genesis_native)
        require(self._c.fingerprint()==approved_fingerprint and self._scope==approved_scope
                and self._anchor==approved_genesis,'independent approved scope/genesis mismatch')
        self._fp=approved_fingerprint; self._genesis=self._anchor
        self._lock=RLock(); self._phase='PREAUTHORIZED'; self._retired=False
        self._observations=[]; self._evidence=[]; self._outcome=None; self._true_feedback=None
        self._attempt=None; self._admission=None; self._grant=None; self._candidate=None
        self._terminal=None; self._closed=None

    @property
    def scope(self):
        return self._scope

    @property
    def episode(self):
        return self._episode

    def _guard(self):
        require(self._c.fingerprint()==self._fp and self._episode.scope(self._c)==self._scope,
                'actor-owned configuration drift')
        a,_,native=checked_record(self._record,self._scope,self._c,WINDOW,self._genesis_native)
        require(a==self._anchor and len(self._record['ledger'])<=len(self._observations)
                <=self._episode.expected_windows,'canonical actor receipt drift')
        for seq,entry in enumerate(self._record['ledger']):
            observed=self._observations[seq]
            # Pure reference verification, not a repeated numerical run
            # or second command application. All earlier context/query/wait
            # and action records must be the actual actor-owned observations.
            require(observed.command==scheduled_command(self._slot,seq)
                    and observed.current==expected_train_observation(self._slot,observed.command)
                    and canonical(entry['experience'])==observed.experience
                    and entry['experience']['current']==observed.current.digest()
                    and entry['experience']['observation_sha']==observation_digest(self._episode.task_id,
                                                                                    entry['experience']),
                    'canonical TRAIN prefix differs from observed context/query/action')
            expected=self._outcome if seq==self._slot.reward_sequence else None
            require((entry['outcome'] is None if expected is None
                     else canonical(entry['outcome'])==expected),'canonical TRAIN outcome drift')
        require(len(self._evidence)<=len(self._record['ledger']),'normal trace/evidence chronology')
        for seq,ev in enumerate(self._evidence):
            entry=self._record['ledger'][seq]
            require(type(ev) is TrainWindowEvidence and ev.sequence==seq
                    and ev.current==self._observations[seq].current,
                    'retained normal observation receipt drift')
            ev.normal.verify(self._c,self._scope,self._record['ledger'],WINDOW,self._genesis_native)
        return native

    def open(self,scope,anchor,record):
        with self._lock:
            require(not self._retired and self._phase=='PREAUTHORIZED' and scope==self._scope
                    and anchor==self._genesis and not record['ledger'],
                    'preauthorized fresh TRAIN scope only')
            h,_,native=checked_record(record,scope,self._c,WINDOW,self._genesis_native)
            require(h==anchor and native==self._genesis_native,'foreign TRAIN genesis')
            self._guard(); self._phase='READY'
            return self._anchor,deepcopy(self._record)

    def read(self,scope):
        with self._lock:
            require(scope==self._scope and self._phase!='PREAUTHORIZED','unknown TRAIN canonical scope')
            self._guard()
            return self._anchor,deepcopy(self._record)

    def _ready(self):
        require(not self._retired and self._phase=='READY' and self._attempt is None
                and len(self._evidence)==len(self._record['ledger'])==len(self._observations),
                'all prior normal TRAIN receipts and traces must be confirmed')
        self._guard()

    def _apply_next(self):
        """Actually apply the actor-owned synthetic command once, then observe."""
        self._ready()
        try:
            return self._apply_ready()
        except BaseException:
            self._retired=True
            raise

    def _apply_ready(self):
        seq=len(self._record['ledger'])
        command=scheduled_command(self._slot,seq)
        # The deterministic environment accepts this exact typed command.
        # Its actual returned effect is a distinct immutable raw buffer.
        # There are no external actions, clocks, or teacher target pulses.
        requested=command_digest(self._episode.task_id,command)
        applied,observed=self._environment.apply(command)
        require(applied==command and observed==expected_train_observation(self._slot,command),
                'independent actual synthetic command/effect mismatch')
        native=self._guard()
        ident=lambda tag:fingerprint({'schema':'relation-actor-id-v1','scope':self._scope,
                                     'seq':seq,'kind':tag})
        e=dict(schema='experience-v1',scope=self._scope,role='TRAIN',seq=seq,step=seq*WINDOW,
               native=native,id=ident('experience'),action=ident('action'),requested=requested,
               applied=command_digest(self._episode.task_id,applied),ack=ident('ack'),
               ack_ns=10*seq+2,observation=ident('observation'),observed_ns=10*seq+3,
               observation_sha='',current=observed.digest())
        e['observation_sha']=observation_digest(self._episode.task_id,e)
        validate_offer(e,None,scope=self._scope,ledger=self._record['ledger'],native=native,
                       window=WINDOW,current=observed.digest())
        self._observations.append(AppliedObservation(applied,observed,canonical(e)))
        self._phase='OBSERVED'
        return e,observed

    def read_applied_choice(self,scope,action_id):
        with self._lock:
            self._ready(); seq=self._slot.action_sequence
            require(scope==self._scope and len(self._evidence)==seq+1
                    and self._evidence[seq-1].diagnostic is not None,'actual prior query/action confirmation')
            observed=self._observations[seq]; e=json.loads(observed.experience)
            require(observed.command.kind=='applied-choice' and action_id==e['action']
                    and observed.command==scheduled_command(self._slot,seq),'actual typed applied action')
            return observed.command.choice,observed.current.tensor()

    def read_reward_window(self,scope,action_id):
        with self._lock:
            try:
                actual,_=self.read_applied_choice(scope,action_id)
                p=self._record['ledger'][-1]['experience']
                e,current=self._apply_next()
                require(e['seq']==self._slot.reward_sequence
                        and self._observations[-1].command.kind=='reward-quiet',
                        'independently observed blank reward window')
                true_value=self._environment.true_feedback(actual)
                mod={'signed':true_value,'zero':0.,'wrong':-true_value}[self._episode.arm]
                issued=e['observed_ns']+1  # sealed after quiet observation, before admission
                o=dict(schema='outcome-v1',scope=scope,role='TRAIN',
                       id=fingerprint({'schema':'relation-feedback-id-v1','scope':scope,
                           'task_id':self._episode.task_id,'prior_action':p['action']}),
                       prior_experience=fingerprint(p),prior_action=p['action'],
                       prior_observation_sha=p['observation_sha'],issued_ns=issued,
                       target_experience=fingerprint(e),value_bits=struct.pack('<f',mod).hex())
                validate_offer(e,o,scope=scope,ledger=self._record['ledger'],native=self._guard(),
                               window=WINDOW,current=current.digest())
                self._outcome=canonical(o); self._true_feedback=(actual,int(true_value))
                return deepcopy(e),current.tensor(),issued

            except BaseException:
                self._retired=True
                raise

    def prepare_offer(self,outcome=None):
        with self._lock:
            require(not self._retired,'retired TRAIN scope')
            if self._phase=='READY':
                # Reward quiet window must be observed/sealed separately
                # via the independent feedback authority, never here.
                require(len(self._record['ledger'])<self._slot.reward_sequence
                        and outcome is None,'independent reward observation and seal required')
                self._apply_next()
            require(self._phase=='OBSERVED' and len(self._observations)==len(self._evidence)+1
                    and self._attempt is None,'one actual observed TRAIN window required')
            obs=self._observations[-1]; e=json.loads(obs.experience)
            expected=self._outcome if obs.command.kind=='reward-quiet' else None
            require((outcome is None if expected is None else canonical(outcome)==expected)
                    and (obs.command.kind!='reward-quiet' or expected is not None),
                    'exact independently sealed TRAIN outcome required')
            native=self._guard()
            validate_offer(e,outcome,scope=self._scope,ledger=self._record['ledger'],native=native,
                           window=WINDOW,current=obs.current.digest())
            req=fingerprint({'schema':'admission-v1','anchor':self._anchor,'experience':e,
                             'outcome':outcome,'current':obs.current.digest()})
            self._attempt=req; self._admission=object(); self._phase='AUTHORIZED'
            return obs.current.tensor(),deepcopy(e),deepcopy(outcome),self._admission,req

    def admit(self,scope,token,anchor,request):
        with self._lock:
            if (self._retired or self._phase!='AUTHORIZED' or token is None
                    or token is not self._admission or scope!=self._scope
                    or anchor!=self._anchor or request!=self._attempt):
                return False  # definitive no consumption in this invocation
            self._guard(); self._admission=None; self._phase='ADMITTED'
            return True

    def _check_candidate(self,candidate,record):
        self._guard()
        h,_,_=checked_record(record,self._scope,self._c,WINDOW,self._genesis_native)
        require(h==candidate and len(record['ledger'])==len(self._record['ledger'])+1
                and record['ledger'][:-1]==self._record['ledger'],'exact staged canonical TRAIN prefix')
        entry=record['ledger'][-1]; obs=self._observations[-1]
        expected=self._outcome if obs.command.kind=='reward-quiet' else None
        require(canonical(entry['experience'])==obs.experience
                and (entry['outcome'] is None if expected is None else canonical(entry['outcome'])==expected)
                and self._attempt==fingerprint({'schema':'admission-v1','anchor':self._anchor,
                         'experience':entry['experience'],'outcome':entry['outcome'],
                         'current':obs.current.digest()}),'staged record differs from admitted actual observation')
        before=self._record['native'][CIRCUIT]['plasticity']['weights_nS']
        after=record['native'][CIRCUIT]['plasticity']['weights_nS']
        inh=self._c.connectivity.is_inhibitory
        require(torch.equal(before.view(torch.int32)[:,inh],after.view(torch.int32)[:,inh])
                and bool(((after>=0.)&(after<=200.)).all()),'TRAIN weight/inhibition drift')
        if expected is None or json.loads(expected)['value_bits']=='00000000':
            require(torch.equal(before.view(torch.int32),after.view(torch.int32)),
                    'no-outcome/zero feedback changed weight words')

    def issue_commit_grant(self,candidate,record):
        with self._lock:
            require(not self._retired and self._phase=='ADMITTED' and self._grant is None,
                    'exact one-use TRAIN commit grant')
            self._check_candidate(candidate,record)
            self._candidate=candidate; self._grant=object(); self._phase='GRANTED'
            return self._grant

    def commit(self,scope,grant,anchor,request,candidate,record):
        with self._lock:
            if (self._retired or self._phase!='GRANTED' or grant is None or grant is not self._grant
                    or scope!=self._scope or anchor!=self._anchor or request!=self._attempt
                    or candidate!=self._candidate):
                return False  # definite no commit
            self._check_candidate(candidate,record)
            owned=deepcopy(record)
            self._check_candidate(candidate,owned)
            self._record=owned; self._anchor=candidate; self._grant=None
            self._terminal=(request,'COMMITTED',candidate)
            self._phase='AWAIT_TRACE'
            return True

    def abort(self,scope,request):
        with self._lock:
            require(scope==self._scope and request==self._attempt,'foreign TRAIN abort')
            if self._terminal==(request,'ABORTED',self._anchor):
                return True
            require(self._phase in ('ADMITTED','GRANTED'),'actor cannot abort a committed request')
            self._terminal=(request,'ABORTED',self._anchor); self._grant=None
            self._retired=True; self._phase='ABORTED'
            return True

    def resolve(self,scope,request):
        """Only actor-known canonical disposition; no trace or rerun."""
        with self._lock:
            require(scope==self._scope and self._terminal is not None
                    and self._terminal[0]==request and self._terminal[2]==self._anchor,
                    'unknown TRAIN terminal disposition')
            self._guard()
            return self._terminal[1],self._anchor,deepcopy(self._record)

    def capture_normal(self,capture):
        """Only the public normal-commit custody primitive's result."""
        with self._lock:
            require(not self._retired and self._phase=='AWAIT_TRACE'
                    and type(capture) is NormalCommitCapture
                    and capture.evidence.anchor==self._anchor,
                    'no normal canonical TRAIN commit to capture')
            self._guard()
            require(len(self._record['ledger'])==len(self._evidence)+1,
                    'actual normal TRAIN snapshot mismatch')
            seq=len(self._evidence); ev=capture.evidence
            require(ev.sequence==seq,'actual normal TRAIN sequence mismatch')
            ev.verify(self._c,self._scope,self._record['ledger'],WINDOW,self._genesis_native)
            require(trace_payload_id(capture.owned_trace,WINDOW,N)==ev.trace.digest,
                    'normal TRAIN caller-owned trace drift')
            obs=self._observations[seq]
            diagnostic=(train_query_readout(capture.owned_trace,ev.trace.digest)
                        if obs.command.kind=='query' else None)
            result=TrainWindowEvidence(ev,obs.current,diagnostic)
            self._evidence.append(result); self._attempt=None; self._candidate=None
            self._phase='READY'; self._guard()
            return result

    def park(self):
        """Terminalize future admission; retain exact known disposition/state."""
        with self._lock:
            self._retired=True

    def close_episode(self,scope,anchor,export_digest):
        with self._lock:
            self._ready()
            require(scope==self._scope and anchor==self._anchor
                    and len(self._evidence)==self._episode.expected_windows
                    and self._outcome is not None,'complete normal TRAIN episode required')
            seal=terminal_candidate(self._c,self._episode,self._anchor,self._record)
            require(seal.digest==export_digest,'independent terminal export mismatch')
            self._closed=seal; self._retired=True; self._phase='CLOSED'
            return self._anchor,deepcopy(self._record)

    def closed_export(self):
        with self._lock:
            require(self._phase=='CLOSED' and self._closed is not None,'old scope not terminal')
            self._guard()
            require(terminal_candidate(self._c,self._episode,self._anchor,self._record)==self._closed,
                    'closed actor export drift')
            return self._closed,deepcopy(self._c)

    def closed_train_audit(self):
        with self._lock:
            seal,_=self.closed_export()
            require(self._true_feedback is not None and self._outcome is not None,
                    'actual external applied-action feedback audit')
            actual,true=self._true_feedback
            require(actual==self._observations[self._slot.action_sequence].command.choice,
                    'recorded actual applied action drift')
            return ClosedTrainAudit(self._episode,seal.digest,actual,true,
                fingerprint(json.loads(self._outcome)),tuple(self._evidence))


class IndependentRelationActorFactory:
    """Separately approved TRAIN lane, exact initial and next-genesis authority.

    The caller cannot supply a different slot/config and rehash its own scope.
    Each successor is independently derived from the prior ACTUAL closed actor
    export; no dynamics or eligibility state transfer, no branch/replay.
    """
    def __init__(self,lane,source_bundle_sha):
        require(type(lane) is TrainLanePlan and digest_ok(source_bundle_sha),'independent actor factory plan')
        lane.validate()
        source=initial_relation_source(lane.plan_sha,source_bundle_sha,lane.seed,lane.arm,
                                       lane.source_id,lane.mapping_version)
        c=relation_configuration(source)
        require(source==lane.initial_source_sha and c.fingerprint()==lane.initial_config_fingerprint,
                'exact independently approved initial TRAIN graph')
        self._lane=lane; self._initial=c; self._previous=None; self._ordinal=0
        self._audits=[]; self._held=False; self._lock=RLock()

    def __call__(self,configuration,episode,slot):
        with self._lock:
            require(not self._held and self._ordinal<16,'actor factory terminal/held')
            try:
                if self._ordinal==0:
                    expected_episode=self._lane.episode(0,None)
                    expected=deepcopy(self._initial)
                    scope=expected_episode.scope(expected)
                    native=initial_native(expected); gn=native_id(native,expected,0)
                    genesis,_,_=checked_record({'scope':scope,'ledger':[],'native':native},
                                               scope,expected,WINDOW,gn)
                else:
                    seal,previous_config=self._previous.closed_export()
                    audit=self._previous.closed_train_audit()
                    require(audit.export_digest==seal.digest and audit.episode.ordinal==len(self._audits),
                            'actual preceding closed TRAIN audit lineage')
                    self._audits.append(audit)
                    expected_episode=self._lane.episode(self._ordinal,seal.digest)
                    expected,proposal=derive_next_train_config(seal,previous_config,expected_episode)
                    scope=proposal.scope; genesis=proposal.genesis
                owned=verify_relation_configuration(configuration,configuration.provenance_fingerprint,
                                                     initial=self._ordinal==0)
                require(episode==expected_episode and slot==self._lane.slots[self._ordinal]
                        and owned.fingerprint()==expected.fingerprint()
                        and episode.scope(owned)==scope,'foreign actual TRAIN factory scope')
                actor=ManufacturedRelationReceiptActor(owned,episode,slot,
                         approved_fingerprint=expected.fingerprint(),approved_scope=scope,
                         approved_genesis=genesis)
                self._previous=actor; self._ordinal+=1
                return actor
            except BaseException:
                self._held=True
                raise

    def current_actor(self,episode):
        """External owner only; exact active actor for the normal runner."""
        with self._lock:
            require(not self._held and self._previous is not None
                    and self._previous.episode==episode,'unknown independently authorized TRAIN actor')
            return self._previous

    def completed_audits(self):
        """Independent audit/baseline handoff after all 16 TRAIN scopes close."""
        with self._lock:
            require(not self._held and self._ordinal==16 and len(self._audits)==15,
                    'complete independent actual TRAIN audit required')
            final=self._previous.closed_train_audit()
            result=tuple(self._audits)+(final,)
            require(tuple(a.episode.ordinal for a in result)==tuple(range(16))
                    and all(a.episode.seed==self._lane.seed and a.episode.arm==self._lane.arm for a in result),
                    'exact independent TRAIN audit sequence')
            return result

    def completed_baseline_projection(self):
        """External baseline handoff, separate observed inputs and TRAIN feedback."""
        with self._lock:
            require(self._lane.arm=='signed','actual signed TRAIN evidence only for baseline')
            projected=tuple(project_train_for_baseline(a) for a in self.completed_audits())
            return tuple(x[0] for x in projected),tuple(x[1] for x in projected)


def proposed_initial_fixed_export(lane,source_bundle_sha):
    """Pure baseline seal candidate, NOT independent external approval.

    No TRAIN simulation/rewards. The owner must independently authorize
    exact initial fixed source/plan and candidate before any fixed grant.
    """
    require(type(lane) is TrainLanePlan and digest_ok(source_bundle_sha),'initial-fixed owner plan')
    lane.validate()
    source=initial_relation_source(lane.plan_sha,source_bundle_sha,lane.seed,'initial-fixed',
                                   lane.source_id,lane.mapping_version)
    c=relation_configuration(source)
    identity=fingerprint({'schema':'relation-initial-fixed-scope-v1','plan':lane.plan_sha,'seed':lane.seed})
    ep=TrainEpisode(lane.plan_sha,'initial-fixed',lane.seed,'A',0,None,identity,lane.authority_id,
                    identity,lane.source_id,lane.mapping_version,WINDOW,0,'INITIAL_FIXED')
    scope=ep.scope(c); n=initial_native(c); gn=native_id(n,c,0)
    record={'scope':scope,'ledger':[],'native':n}
    anchor,_,_=checked_record(record,scope,c,WINDOW,gn)
    return terminal_candidate(c,ep,anchor,record),c


class NormalRelationTrainRunner:
    """Actual normal #657 commit, one numerical invocation per permit.

    External driver only, not policy code. Receives the actor exclusively
    from the independent factory and learner from normal authorized open.
    No access to learner private methods/state, no caller-supplied trace.
    """
    def __init__(self,learner,actor,configuration):
        require(type(learner) is ReceiptBoundLearningSession
                and type(actor) is ManufacturedRelationReceiptActor
                and learner.scope==actor.scope,'authorized TRAIN learner/actor identity')
        a,s=learner.snapshot(); b,r=actor.read(actor.scope)
        require(a==b and not s['ledger'] and not r['ledger'],'fresh TRAIN runner scope')
        self._c=verify_relation_configuration(configuration,configuration.provenance_fingerprint,
                                               initial=actor.episode.ordinal==0)
        require(actor.episode.scope(self._c)==actor.scope,'normal TRAIN runner configuration identity')
        self._learner=learner; self._actor=actor; self._held=False; self._lock=RLock()

    def run_next(self,outcome=None):
        with self._lock:
            require(not self._held,'TRAIN runner permanently held')
            try:
                prior_anchor,_=self._actor.read(self._actor.scope)
                current,e,o,token,request=self._actor.prepare_offer(outcome)
                require(self._learner.describe_offer(current,e,o)==request,'actual actor admission digest')
                candidate=self._learner.propose(current,e,o,admission_token=token)
                staged=self._learner.staged_record(candidate)
                grant=self._actor.issue_commit_grant(candidate,staged)
                capture=commit_normal_custody(self._learner,self._c,self._actor,scope=self._actor.scope,
                          prior_anchor=prior_anchor,candidate=candidate,grant=grant,window=WINDOW)
                return self._actor.capture_normal(capture)
            except BaseException:
                self._held=True; self._actor.park()
                # If #657 remains STAGED there is no public abort/reconcile;
                # retire this scope. If UNRESOLVED an owner may reconcile
                # actor-known disposition for audit only; never resume or
                # recover a trace/choice/learning claim from that attempt.
                raise


@dataclass(frozen=True)
class FrozenCaseEvidence:
    """Actual normal fixed receipt and immutable trace, external evaluator only."""
    case_id: str
    descriptor_digest: str
    input_digest: str
    query: EvalQuery
    receipt: EvalReceipt
    trace: TraceEvidence

    def verify(self,descriptor,neurons):
        require(type(self.query) is EvalQuery and type(self.receipt) is EvalReceipt
                and type(self.trace) is TraceEvidence
                and self.query.case_id==self.case_id and self.query.role=='EVAL_ONLY'
                and self.input_digest==self.query.current_digest
                and self.receipt.request_digest==evaluation_request(descriptor,self.query).digest
                and self.descriptor_digest==self.receipt.descriptor_digest==descriptor.digest
                and self.trace.steps==self.receipt.steps==self.query.steps
                and self.trace.neurons==neurons and self.trace.digest==self.receipt.trace_digest
                and digest_ok(self.receipt.fixed_state_digest),'exact fixed normal query/receipt/trace evidence')
        payload=asdict(self.receipt); digest=payload.pop('digest')
        require(digest==fingerprint({'schema':'frozen-eval-receipt-v1',**payload}),
                'immutable fixed receipt rehash mismatch')
        self.trace.verify()


@dataclass(frozen=True)
class FixedNormalCapture:
    evidence: FrozenCaseEvidence
    result: FrozenCaseResult


def capture_fixed_normal(evaluator,query,current,*,evaluation_token,descriptor,neurons):
    """Protocol-independent #661 normal result custody, not task admission.

    Caller must already have an independently issued actual EVAL_ONLY
    token. This primitive neither creates a registry nor scores a task.
    Used by the exclusively admitted task orchestrator and tiny non-task
    tests; never retries a lost fixed completion.
    """
    require(type(evaluator) is FrozenEvaluator and evaluator.descriptor==descriptor
            and type(query) is EvalQuery and evaluation_token is not None
            and integer(neurons,1,16),'fixed normal custody scope')
    req=evaluation_request(descriptor,query)
    require(tensor_id(current,(query.steps,1,neurons),torch.float32)==query.current_digest,
            'fixed normal custody input identity')
    result=evaluator.run_case(query,current,evaluation_token=evaluation_token)
    require(type(result) is FrozenCaseResult and result.receipt.request_digest==req.digest,
            'actual fixed normal receipt identity')
    _,trace=own_normal_trace(result.trace,query.steps,result.receipt.trace_digest,neurons)
    ev=FrozenCaseEvidence(query.case_id,descriptor.digest,query.current_digest,query,result.receipt,trace)
    ev.verify(descriptor,neurons)
    return FixedNormalCapture(ev,result)


class _FrozenRelationLaneRunner:
    """Task-only internal lane, never accepts an externally supplied registry."""
    def __init__(self,owner,evaluator,case_inputs,runner_grant):
        require(type(owner) is TaskFrozenOrchestrator and owner._phase=='RUNNING'
                and runner_grant is owner._runner_grant and runner_grant is not None
                and type(evaluator) is FrozenEvaluator and type(case_inputs) is tuple
                and len(case_inputs)==123 and all(type(x) is RenderedCase for x in case_inputs),
                'actual admitted task-only lane owner required')
        registry=owner._registry; desc=evaluator.descriptor; sp=desc.spec
        require(desc==registry.descriptor(sp.eval_id) and sp.seed in TRAIN_SEEDS
                and sp.max_cases==123 and evaluator.phase=='IDLE'
                and owner._active_lane==sp.eval_id,'exact designated fixed task lane')
        for item in case_inputs:
            item.validate()
        rows=tuple(x.commitment for x in case_inputs)
        require(manifest_digest(rows)==sp.manifest_sha and sum(r.steps for r in rows)<=sp.max_total_steps,
                'exact frozen input-only manifest')
        order_seed='relation-eval-v1-'+sp.seed[-2:]
        self._inputs=tuple(sorted(case_inputs,key=lambda x:fingerprint({
            'schema':'relation-eval-order-v1','seed':order_seed,'case_id':x.commitment.case_id})))
        self._owner=owner; self._evaluator=evaluator; self._registry=registry; self._desc=desc
        self._position=0; self._custody=[]; self._held=False

    def run_next(self):
        require(not self._held and self._position<len(self._inputs)
                and self._owner._phase=='RUNNING' and self._owner._registry is self._registry
                and self._owner._active_lane==self._desc.spec.eval_id,'admitted task lane terminal/held')
        try:
            item=self._inputs[self._position]; row=item.commitment
            item.validate(); eid=self._desc.spec.eval_id
            self._owner._before_case(eid,row)
            require(self._evaluator.descriptor==self._desc==self._registry.descriptor(eid),
                    'fixed evaluator/registry descriptor drift')
            token,q=self._registry.issue_case_token(eid,row.case_id)
            require(q.role=='EVAL_ONLY' and q.case_id==row.case_id and q.steps==row.steps
                    and q.query_step==row.query_step and q.current_digest==row.current_digest,
                    'actual frozen query differs from sealed observations')
            actual=capture_fixed_normal(self._evaluator,q,item.current.tensor(),evaluation_token=token,
                                       descriptor=self._desc,neurons=N)
            ev=actual.evidence
            self._custody.append(ev)  # BEFORE capture_prediction
            self._owner._partial_custody[eid].append(ev)
            prediction=self._registry.capture_prediction(eid,q.case_id,actual.result)
            require(prediction.trace_digest==ev.trace.digest
                    and prediction.receipt_digest==ev.receipt.digest,'fixed prediction/actual trace mismatch')
            self._position+=1; self._owner._after_case(eid,row)
        except BaseException:
            self._held=True
            self._owner._phase='HELD'
            raise

    def completed_custody(self):
        require(not self._held and self._position==len(self._inputs)==len(self._custody)
                and self._evaluator.phase=='IDLE','complete actual normal fixed trace custody required')
        for item,ev in zip(self._inputs,self._custody):
            ev.verify(self._desc,N)
            require(item.commitment.case_id==ev.case_id
                    and item.commitment.current_digest==ev.input_digest,'fixed custody case drift')
        return self._desc.spec.eval_id,tuple(self._custody)


def confirm_all_fixed_custody(registry,packet,completed_lanes):
    """Exact no-target custody verification, required inside task orchestrator."""
    require(type(registry) is IndependentEvalRegistry and type(packet) is SealedPredictions
            and registry.confirmed_predictions()==packet and sha256(packet.payload).hexdigest()==packet.digest
            and type(completed_lanes) is tuple and len(completed_lanes)==65,
            'complete actual fixed custody and registry packet')
    parsed=json.loads(packet.payload)
    indexed={eid:rows for eid,rows in completed_lanes}
    expected={lane['eval_id']:lane for lane in parsed['lanes']}
    require(len(indexed)==len(expected)==65 and set(indexed)==set(expected),
            'complete exact fixed custody lanes')
    for eid,lane in expected.items():
        rows=indexed[eid]
        require(type(rows) is tuple and len(rows)==123
                and all(type(r) is FrozenCaseEvidence for r in rows),'complete actual fixed case custody')
        c={r.case_id:r for r in rows}; p={r['case_id']:r for r in lane['predictions']}
        require(len(c)==len(p)==123 and set(c)==set(p),'exact custody prediction case inventory')
        desc=registry.descriptor(eid)
        require(desc.digest==lane['descriptor'],'custody locked lane descriptor')
        for case,ev in c.items():
            ev.verify(desc,N)
            require(ev.trace.digest==p[case]['trace_digest']
                    and ev.receipt.digest==p[case]['receipt_digest'],'exact actual trace receipt custody')
    return fingerprint({'schema':'relation-fixed-custody-v1','registry_packet':packet.digest,
                        'lanes':sorted(indexed)})


@dataclass(frozen=True)
class FrozenTaskAdmission:
    run_id: str
    source_bundle_sha: str
    plan_sha: str
    private_target_commitment: str
    configuration_lock: str
    normal_manifest: str
    memoryless_manifest: str
    baseline_barrier_digest: str
    lane_count: int
    case_count: int
    planned_steps: int
    digest: str


@dataclass(frozen=True)
class FrozenTaskCompletion:
    admission_digest: str
    packet_digest: str
    custody_digest: str
    cases: int
    outer_steps: int
    digest: str


class TaskFrozenOrchestrator:
    """SOLE actual relation fixed-task entry; trusted external one-shot owner.

    No caller registry. Constructs for_relation_task (mandatory score lock),
    binds exact independent scorer before any token, and owns every lane.
    The separate independently trusted actual authority MUST preauthorize
    source/split/recipe byte verification, closed native and ANN artifacts,
    exact configuration lock and one permitted run. No task execution
    merely from digest knowledge or a model-supplied approval boolean.
    In-process reference, not malicious-Python or durable isolation.
    """
    def __init__(self,approved_exports,lanes,normal_cases,memoryless_cases,private_scorer,
                 *,run_id,source_bundle_sha,authority,admission_token):
        require(type(private_scorer) is IndependentPrivateScorer and identity(run_id)
                and digest_ok(source_bundle_sha) and authority is not None and admission_token is not None
                and all(callable(getattr(authority,k,None)) for k in
                    ('admit_frozen_task','allow_frozen_resources','complete_frozen_task','park_frozen_task'))
                and type(normal_cases) is tuple and type(memoryless_cases) is tuple
                and all(type(x) is RenderedCase for x in normal_cases+memoryless_cases),
                'independent actual frozen task authority and corpus')
        for case in normal_cases+memoryless_cases:
            case.validate()
        normal=tuple(x.commitment for x in normal_cases); memoryless=tuple(x.commitment for x in memoryless_cases)
        ids=validate_task_lanes(lanes,normal,memoryless)
        approvals=independent_lane_approvals(approved_exports,lanes,ids)
        require(len({x.specification.plan_sha for x in lanes})==1,'one actual frozen plan')
        plan_sha=lanes[0].specification.plan_sha
        barrier=private_scorer.required_baselines
        cases=sum(len(x.commitments) for x in lanes)
        steps=sum(r.steps for x in lanes for r in x.commitments)
        require(barrier.plan_sha==plan_sha and barrier.private_target_commitment==private_scorer.commitment
                and len(ids)==65 and cases==65*123 and cases<=8610 and steps<=275520,
                'exact actual task baseline plan and resource envelope')
        payload=dict(run_id=run_id,source_bundle_sha=source_bundle_sha,plan_sha=plan_sha,
                     private_target_commitment=private_scorer.commitment,
                     configuration_lock=frozen_configuration_digest(approvals),normal_manifest=manifest_digest(normal),
                     memoryless_manifest=manifest_digest(memoryless),baseline_barrier_digest=barrier.digest,
                     lane_count=len(ids),case_count=cases,planned_steps=steps)
        self._proposal=FrozenTaskAdmission(**payload,digest=fingerprint({'schema':'relation-frozen-task-admission-v1',
                                                                         **payload}))
        self._authority=authority; self._phase='ADMITTING'; self._lock=RLock()
        self._scorer=private_scorer; self._registry=None; self._runner_grant=None; self._active_lane=None
        self._cases=0; self._steps=0; self._custody=None; self._packet=None; self._completion=None
        self._partial_custody={}
        try:
            require(authority.admit_frozen_task(admission_token,self._proposal) is True,
                    'independent one-shot actual frozen task admission not confirmed')
            # This class NEVER takes any generic registry. The actual
            # factory enforces its mandatory score-lock gate and complete
            # 65-lane plan; scorer independently designates exactly once.
            self._registry=IndependentEvalRegistry.for_relation_task(approved_exports,lanes,normal,memoryless,
                                            private_target_commitment=private_scorer.commitment)
            require(self._registry.configuration_lock()==approvals,'actual task registry configuration drift')
            private_scorer.bind_registry(self._registry)
            self._configs={seal.digest:(seal,deepcopy(c)) for seal,c in approved_exports}
            self._lanes=tuple(sorted(lanes,key=lambda x:x.specification.eval_id))
            self._normal=normal_cases; self._memoryless=memoryless_cases
            self._phase='READY'
        except BaseException:
            self._hold()
            raise

    def _hold(self):
        self._phase='HELD'; self._runner_grant=None; self._active_lane=None
        # External authority must terminalize future attempts without
        # undoing any confirmed receipt/commit or ambiguous disposition.
        try:
            self._authority.park_frozen_task(self._proposal)
        except BaseException:
            pass

    def _before_case(self,eid,row):
        require(self._phase=='RUNNING' and self._active_lane==eid
                and self._cases<self._proposal.case_count
                and self._steps+row.steps<=self._proposal.planned_steps,
                'actual frozen task case/step budget')
        # The external resource owner measures the actual wall/RSS/CPU
        # limits independently. Local counters cannot grant resources.
        require(self._authority.allow_frozen_resources(self._proposal,self._cases,self._steps) is True,
                'actual independent frozen resource gate not confirmed')

    def _after_case(self,eid,row):
        require(self._phase=='RUNNING' and self._active_lane==eid,'actual fixed task lane drift')
        self._cases+=1; self._steps+=row.steps

    def run_all(self):
        """Exactly once after explicit actual admission; any failure holds ALL."""
        with self._lock:
            require(self._phase=='READY','actual frozen task terminal/held')
            self._phase='RUNNING'; completed=[]
            try:
                for lane in self._lanes:
                    sp=lane.specification; self._active_lane=sp.eval_id; self._runner_grant=object()
                    self._partial_custody[sp.eval_id]=[]
                    seal,c=self._configs[lane.export.digest]
                    require(seal==lane.export,'locked actual frozen export drift')
                    evaluator=FrozenEvaluator(seal,c,sp,authority=self._registry)
                    inputs=self._memoryless if sp.arm=='memoryless' else self._normal
                    runner=_FrozenRelationLaneRunner(self,evaluator,inputs,self._runner_grant)
                    self._runner_grant=None
                    for _ in range(sp.max_cases):
                        runner.run_next()
                    completed.append(runner.completed_custody())
                    self._active_lane=None
                require(self._cases==self._proposal.case_count and self._steps==self._proposal.planned_steps
                        and self._authority.allow_frozen_resources(self._proposal,self._cases,self._steps) is True,
                        'complete actual frozen case/resource gate')
                packet=self._registry.seal_predictions()
                custody=tuple(completed)
                custody_digest=confirm_all_fixed_custody(self._registry,packet,custody)
                payload=dict(admission_digest=self._proposal.digest,packet_digest=packet.digest,
                             custody_digest=custody_digest,cases=self._cases,outer_steps=self._steps)
                completion=FrozenTaskCompletion(**payload,digest=fingerprint({
                    'schema':'relation-frozen-task-completion-v1',**payload}))
                self._phase='COMPLETING'
                require(self._authority.complete_frozen_task(self._proposal,completion,packet,custody) is True,
                        'independent actual complete frozen custody not confirmed')
                # Recheck immutable actual custody after external callback.
                require(confirm_all_fixed_custody(self._registry,packet,custody)==custody_digest,
                        'actual frozen custody changed after confirmation')
                self._packet=packet; self._custody=custody; self._completion=completion
                self._phase='COMPLETE'
                return completion
            except BaseException:
                self._hold()
                raise

    def held_custody_for_external_audit(self):
        """Only invalid partial evidence, never a packet/score or restart grant."""
        with self._lock:
            require(self._phase=='HELD','only held task partial audit')
            return tuple((eid,tuple(rows)) for eid,rows in sorted(self._partial_custody.items()))

    def score_once(self,*,baseline_authority,baseline_token):
        """Required custody-before-private-score gate; no registry exposed."""
        with self._lock:
            require(self._phase=='COMPLETE' and self._completion is not None,
                    'complete actual one-shot frozen task and custody required')
            self._phase='SCORING'
            try:
                require(confirm_all_fixed_custody(self._registry,self._packet,self._custody)
                        ==self._completion.custody_digest,'actual frozen custody pre-score drift')
                result=self._scorer.score_once(self._registry,self._packet,baseline_authority=baseline_authority,
                                                baseline_token=baseline_token)
                self._phase='SCORED'
                return result
            except BaseException:
                self._hold()
                raise
