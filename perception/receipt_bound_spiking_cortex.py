"""Opt-in manufactured receipt-bound native SNN to actual ANN representation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from threading import RLock

import torch
from core.cognition.brain_model import HemisphericDualCortex, NeuromodulatorAndMetabolism
from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.cognition.volume_transmission import VolumeTransmissionField
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession, CIRCUIT, NATIVE, EXP, fields, need,
    digest_ok, identity, integer, fingerprint, tensor_id, trace_payload_id,
)
from perception.contracts import SensorModality
from perception.sensory_agent import SensoryAgentCoordinator
from perception.sensory_cortex import EncodedSensorySignal, SensoryDomain
from perception.spiking_cortex_bridge import (
    _binding, _copy_ann, _execution_precision, _same_owners, _vector,
)
from perception.thalamus_gate import ThalamusAttentionGate

# A deliberately tiny manufactured lane, not a generic sensory transducer.
WINDOW=4
NEURONS=3
PULSE_PA=5000.
READOUT_OFFSET=1
READOUT_NEURON=2
CURRENT_SCALE_PA=100.
MAX_READOUT_PA=100000.
ENCODER_ID='manufactured-pulse-vector'
ENCODER_VERSION='1'
MAPPING_VERSION='receipt-cortex-pulse-f32-v1'
UNIT='pulse-bit'


@dataclass(frozen=True)
class ReceiptCortexContract:
    authority_id: str
    session_id: str
    source_id: str
    source_sha256: str
    native_config_fingerprint: str

    def scope(self):
        need(all(identity(x) for x in (self.authority_id,self.session_id,self.source_id))
             and digest_ok(self.source_sha256) and digest_ok(self.native_config_fingerprint),
             'invalid reviewed manufactured scope')
        return fingerprint({
            'schema':'receipt-bound-synthetic-v1','authority':self.authority_id,
            'session':self.session_id,'source':self.source_id,'mapping':MAPPING_VERSION,
            'provenance':self.source_sha256,'config':self.native_config_fingerprint,
            'window':WINDOW,'dtype':'float32','device':'cpu','batch':1,
        })


@dataclass(frozen=True,eq=False)
class ReceiptCortexAnnSnapshot:
    """One object's copied ANN state; NOT a mixed or durable checkpoint."""
    phase: str
    native_anchor: str
    native_windows: int
    ann_windows: int
    previous_fusion: torch.Tensor | None
    ssm_state: tuple | None
    cortex_state: object | None


@dataclass(frozen=True,eq=False)
class ReceiptCortexResult:
    status: str
    native_anchor: str
    native_windows: int
    ann_windows: int
    spike_fraction: float
    absolute_current_pA: float
    gain: float
    trace_digest: str
    fused: torch.Tensor | None
    cortical_output: torch.Tensor | None
    field_output: torch.Tensor | None


def _same_tensor(a,b):
    return (type(a) is torch.Tensor and type(b) is torch.Tensor
            and a.dtype==b.dtype==torch.float32
            and a.device.type==b.device.type=='cpu' and a.shape==b.shape
            and torch.equal(a.detach().contiguous().reshape(-1).view(torch.int32),
                            b.detach().contiguous().reshape(-1).view(torch.int32)))


def _freeze_modules(modules):
    """Copy only the actual bounded ANN modules; never run live weights here."""
    for module in modules:
        for child in module.modules():
            need(not child.training and not child._forward_hooks
                 and not child._forward_pre_hooks and not child._backward_hooks,
                 'frozen ANN staging refuses training or local hooks')
    copies=tuple(deepcopy(module) for module in modules)
    originals=[tensor for module in modules for tensor in module.state_dict().values()]
    fresh=[tensor for module in copies for tensor in module.state_dict().values()]
    original_storage={tensor.untyped_storage().data_ptr() for tensor in originals}
    need(all(t.untyped_storage().data_ptr() not in original_storage for t in fresh),
         'ANN stage aliases live module storage')
    for original,copy in zip(modules,copies,strict=True):
        a,b=original.state_dict(),copy.state_dict()
        need(a.keys()==b.keys() and all(_same_tensor(a[key],b[key]) for key in a),
             'ANN stage differs from frozen weights')
    return copies


def _native_readout(trace):
    """Fixed absolute engineering readout; not normalized across modalities."""
    trace_digest=trace_payload_id(trace,WINDOW,NEURONS)
    spikes=trace['spikes']
    current=trace['excitatory_current_pA']
    need(bool((current.abs()<=MAX_READOUT_PA).all()),'native readout current outside declared engineering bound')
    spike_fraction=float(spikes.sum().item())/(WINDOW*NEURONS)
    absolute=float(current[READOUT_OFFSET,0,READOUT_NEURON].abs().item())
    gain=.5*spike_fraction+.5*absolute/(CURRENT_SCALE_PA+absolute)
    need(math.isfinite(gain) and 0<=gain<=1,'invalid native gain')
    return trace_digest,spike_fraction,absolute,gain


@torch.no_grad()
def _stage_ann(agent,coordinator,vector,gain,prior):
    hidden=coordinator.hidden_dim
    modules=(coordinator.projections[SensorModality.SCREEN.value],agent.thalamus.screen_proj,
             agent.oscillatory_ssm,agent.modulator,agent.cortex,agent.volume_field)
    projection,thalamus,ssm_model,modulator,cortex_model,volume=_freeze_modules(modules)
    previous,ssm,cortex=_copy_ann(agent,*prior,hidden)
    embedding=_vector(thalamus(projection(vector.unsqueeze(0))),(1,hidden))
    fused=_vector(embedding*gain,(1,hidden))
    surprise=1. if previous is None else float(torch.linalg.vector_norm(fused-previous,dim=-1).mean().item())
    need(math.isfinite(surprise),'invalid native-derived surprise')
    latent,new_ssm=ssm_model(fused,ssm)
    latent=_vector(latent,(1,hidden))
    if cortex is None:
        cortex=cortex_model.initial_state(1,device=latent.device,dtype=latent.dtype)
    eg,fg,_=modulator(latent)
    output,new_cortex=cortex_model(latent,surprise=surprise,focus_gain=fg,explore_gain=eg,
                                  state=cortex,update_state=True,return_state=True)
    output=_vector(output,(1,hidden)); field=_vector(volume(output),(1,hidden))
    next_ann=_copy_ann(agent,fused,new_ssm,new_cortex,hidden)
    # No live module forward or live session state modification.
    return next_ann,fused.detach().clone(),output,field


class ReceiptBoundSpikingCortex:
    """Fresh, bounded, serialized in-process bridge. Not a durable actor.

    The independent actor mints admission and commit grants. This adapter
    calls the existing learner's public methods; it does not invent reward,
    run a second simulator, or own canonical SNN persistence. The live
    agent's exact ANN modules supply frozen stage weights and the caller
    can consume the separate representation, never a policy/action result.
    """
    def __init__(self,agent,coordinator,learner,*,contract):
        from main_agent import FullConnectomeAGIAgent

        need(type(agent) is FullConnectomeAGIAgent
             and type(coordinator) is SensoryAgentCoordinator and coordinator.agent is agent
             and type(learner) is ReceiptBoundLearningSession
             and type(contract) is ReceiptCortexContract,'exact bound bridge participants required')
        need(type(agent.thalamus) is ThalamusAttentionGate
             and type(agent.oscillatory_ssm) is MultiTimescaleOscillatorySSM
             and type(agent.modulator) is NeuromodulatorAndMetabolism
             and type(agent.cortex) is HemisphericDualCortex
             and type(agent.volume_field) is VolumeTransmissionField,'exact ANN modules required')
        self._agent=agent; self._coordinator=coordinator; self._learner=learner
        self._contract=contract; self._scope=contract.scope()
        need(learner.scope==self._scope,'foreign native authority/session/config')
        self._lock=RLock(); self._phase='OPENING'; self._pending=None
        self._ann_bundle=(0,(None,None,None)); self._native_windows=0
        self._binding,self._owners,self._encoders=self._read_binding()
        anchor,record=learner.snapshot()
        ref=self._record_window(record,0)
        need(ref is None and record['ledger']==[] and digest_ok(anchor),
             'fresh native genesis only; hybrid restore not supported')
        self._anchor=anchor
        self._phase='IDLE'

    @property
    def _ann_windows(self):
        return self._ann_bundle[0]

    @property
    def _ann(self):
        return self._ann_bundle[1]

    def _read_binding(self):
        agent,coordinator=self._agent,self._coordinator
        need(coordinator.agent is agent and coordinator.plasticity_runtime is None
             and coordinator.top_down_learning_runtime is None
             and all(not m.training for m in agent.modules())
             and all(not m.training for m in coordinator.modules()),'eval-only representation scope')
        hidden=coordinator.hidden_dim
        need(type(hidden) is int and 1<=hidden<=64 and hidden==agent.cortex.hidden_dim
             and hidden==agent.oscillatory_ssm.hidden_dim
             and 1<=len(agent.cortex.left_experts)<=8 and 1<=len(agent.cortex.right_experts)<=8,
             'bounded cortical width/expert count')
        _execution_precision()
        binding,owners,encoders=_binding(agent,coordinator)
        declared=encoders.get(SensorModality.SCREEN)
        need(declared is not None and declared.encoder_id==ENCODER_ID
             and declared.version==ENCODER_VERSION and declared.output_dim==WINDOW*NEURONS
             and declared.unit==UNIT and declared.coordinate_frame is None
             and declared.temporal_stride_ns is None and declared.normalized is False,
             'manufactured pulse-vector encoder registration required')
        return binding,(agent,coordinator,self._learner,*owners),encoders

    def _guard(self):
        digest,owners,encoders=self._read_binding()
        need(digest==self._binding and _same_owners(owners,self._owners)
             and encoders==self._encoders and self._learner.scope==self._scope
             and self._contract.scope()==self._scope,'bridge binding changed')

    def _record_window(self,record,windows):
        # The exact #657 public snapshot/staged-record API already validates
        # the complete native checkpoint. This is an additional bridge bind.
        fields(record,{'scope','ledger','native'})
        need(record['scope']==self._scope and type(record['ledger']) is list
             and len(record['ledger'])==windows and integer(windows,0,64),'native/bridge window mismatch')
        native=record['native']
        need(native[CIRCUIT]['config_fingerprint']==self._contract.native_config_fingerprint
             and native[CIRCUIT]['logical_step']==windows*WINDOW
             and native[NATIVE]['logical_step']==windows*WINDOW
             and native[NATIVE]['voltage_mV'].shape==(1,NEURONS),'native/bridge geometry mismatch')
        return None if windows==0 else record['ledger'][-1]

    def _idle(self):
        need(self._phase=='IDLE' and self._pending is None,'bridge not idle')
        self._guard()
        anchor,record=self._learner.snapshot()
        self._record_window(record,self._native_windows)
        need(anchor==self._anchor,'foreign or externally advanced native anchor')

    def _observation(self,signal):
        need(type(signal) is EncodedSensorySignal and signal.modality is SensorModality.SCREEN
             and signal.domain is SensoryDomain.DERIVED and type(signal.source) is str
             and signal.source==self._contract.source_id and integer(signal.sequence,self._native_windows,self._native_windows)
             and integer(signal.timestamp_ns,1,2**63-1) and type(signal.encoder_id) is str and signal.encoder_id==ENCODER_ID
             and type(signal.encoder_version) is str and signal.encoder_version==ENCODER_VERSION
             and type(signal.unit) is str and signal.unit==UNIT
             and signal.coordinate_frame is None,'invalid manufactured encoded observation')
        v=signal.representation; shape=(WINDOW*NEURONS,)
        vector_digest=tensor_id(v,shape,torch.float32)
        need(bool(((v==0.)|(v==1.)).all()) and not bool(torch.signbit(v).any()),
             'pulse vector must contain exact nonnegative binary words')
        owned=v.detach().clone()
        need(tensor_id(owned,shape,torch.float32)==vector_digest,'changed observation during copy')
        need(bool(((owned==0.)|(owned==1.)).all()) and not bool(torch.signbit(owned).any()),
             'owned pulse vector is not binary')
        current=owned.reshape(WINDOW,1,NEURONS)*PULSE_PA
        current_digest=tensor_id(current,(WINDOW,1,NEURONS),torch.float32)
        observation=fingerprint({
            'schema':'receipt-cortex-observation-v1','scope':self._scope,'modality':'screen',
            'source':signal.source,'sequence':signal.sequence,'observed_ns':signal.timestamp_ns,
            'encoder_id':ENCODER_ID,'encoder_version':ENCODER_VERSION,'unit':UNIT,
            'representation':vector_digest,'current':current_digest,
        })
        return owned,current,vector_digest,current_digest,observation

    def describe_observation(self,signal):
        """Copied bytes/digests for independent actor verification only."""
        with self._lock:
            self._idle()
            _,current,_,ch,obs=self._observation(signal)
            return current,ch,obs

    def _verify_pending(self):
        self._guard()
        pending=self._pending
        need(type(pending) is tuple and len(pending)==6,'missing bridge stage')
        candidate,vector,vd,request,experience_hash,outcome_hash=pending
        need(tensor_id(vector,(WINDOW*NEURONS,),torch.float32)==vd,'staged signal changed')
        record=self._learner.staged_record(candidate)
        entry=self._record_window(record,self._native_windows+1)
        exp=entry['experience']
        need(fingerprint(exp)==experience_hash and fingerprint(entry['outcome'])==outcome_hash,
             'candidate receipt differs from offered observation')
        need(request==fingerprint({'schema':'admission-v1','anchor':self._anchor,
                                  'experience':exp,'outcome':entry['outcome'],'current':exp['current']}),
             'staged native request changed')
        return record

    def propose(self,signal,experience=None,outcome=None,*,admission_token=None):
        """Validate manufactured observation before the sole admitted SNN call."""
        with self._lock:
            self._idle()
            if signal is None:
                need(experience is None and outcome is None and admission_token is None,
                     'absence cannot carry a reward or admission')
                return None
            vector,current,vd,ch,obs=self._observation(signal)
            fields(experience,EXP)
            e=deepcopy(experience); o=deepcopy(outcome)
            fields(e,EXP)
            need(type(e['scope']) is str and e['scope']==self._scope
                 and integer(e['seq'],signal.sequence,signal.sequence)
                 and integer(e['observed_ns'],signal.timestamp_ns,signal.timestamp_ns)
                 and digest_ok(e['current']) and e['current']==ch
                 and digest_ok(e['observation_sha']) and e['observation_sha']==obs,
                 'owned receipt not bound to exact encoded observation/current')
            eh=fingerprint(e); oh=fingerprint(o)
            need(fingerprint(experience)==eh and fingerprint(outcome)==oh,'receipt changed during copy')
            # Bind the actual owned receipt before the non-consuming
            # description and before the learner's independent admission.
            request=self._learner.describe_offer(current,e,o)
            self._phase='PROPOSING'
            try:
                candidate=self._learner.propose(current,e,o,admission_token=admission_token)
            except BaseException:
                # A public, validated unchanged snapshot proves this #657
                # attempt is no longer in a claimed/pending phase. A
                # definite admission refusal is permanently unconsumed for
                # this bridge; no retry or fictional reconciliation.
                self._phase='HELD'
                try:
                    anchor,record=self._learner.snapshot()
                    self._record_window(record,self._native_windows)
                    need(anchor==self._anchor,'native anchor changed on refusal')
                except BaseException:
                    pass  # no public evidence of an unchanged settled state
                else:
                    self._phase='TERMINAL_UNCONSUMED'
                raise
            self._pending=(candidate,vector,vd,request,eh,oh)
            try:
                self._verify_pending()
            except BaseException:
                # A successful native propose left its public stage
                # outstanding. It has no public abort/reconcile transition.
                self._phase='STAGED_RETIRED'
                raise
            self._phase='STAGED'
            return candidate

    def staged_record(self,candidate_digest):
        """Independent actor reviews a copy before issuing its distinct grant."""
        with self._lock:
            need(self._phase=='STAGED' and self._pending is not None
                 and digest_ok(candidate_digest) and candidate_digest==self._pending[0],'no exact bridge stage')
            try:
                return self._verify_pending()
            except BaseException:
                self._phase='STAGED_RETIRED'
                raise

    def commit(self,grant,candidate_digest):
        """Publish ANN state only after one confirmed canonical native commit."""
        with self._lock:
            need(self._phase=='STAGED' and self._pending is not None
                 and digest_ok(candidate_digest) and candidate_digest==self._pending[0],
                 'no matching bridge candidate')
            stage=self._pending; candidate,vector,vd,request,eh,oh=stage
            self._phase='PRECOMMIT'
            try:
                self._verify_pending()
            except BaseException:
                # #657 is still STAGED and exposes no public reconcile
                # transition from there. Permanently retire this bridge
                # with the outstanding native stage; no invented grant.
                self._phase='STAGED_RETIRED'
                raise
            self._phase='COMMITTING'
            try:
                trace=self._learner.commit(grant,candidate)
            except BaseException:
                self._phase='HELD'
                raise
            # Successful #657 commit returns ONLY the verified owned trace
            # after canonical actor record validation. It is consumed even
            # if our readout, copy, binding or computation then fails.
            self._anchor=candidate
            self._native_windows+=1
            self._phase='NATIVE_COMMITTED'
            try:
                anchor,record=self._learner.snapshot()
                entry=self._record_window(record,self._native_windows)
                need(anchor==candidate and fingerprint(entry['experience'])==eh
                     and fingerprint(entry['outcome'])==oh,'canonical committed receipt differs')
                need(tensor_id(vector,(WINDOW*NEURONS,),torch.float32)==vd,'signal changed during native commit')
                td=trace_payload_id(trace,WINDOW,NEURONS)
                need(td==entry['trace'],'canonical ledger/trace mismatch')
                td2,fraction,current,gain=_native_readout(trace)
                need(td==td2,'trace changed during readout')
                self._guard()
                if fraction==0.:
                    result=ReceiptCortexResult('NO_SPIKE_RATE',anchor,self._native_windows,
                                               self._ann_windows,fraction,current,gain,td,None,None,None)
                else:
                    next_ann,fused,output,field=_stage_ann(self._agent,self._coordinator,vector,gain,self._ann)
                    need(trace_payload_id(trace,WINDOW,NEURONS)==td,'native trace changed during ANN stage')
                    self._guard()
                    # Publish fresh caller-owned ANN state only after all
                    # computations and identity checks. No model mutation.
                    next_ann=_copy_ann(self._agent,*next_ann,self._coordinator.hidden_dim)
                    result=ReceiptCortexResult('READY',anchor,self._native_windows,
                                               self._ann_windows+1,fraction,current,gain,td,
                                               fused.detach().clone(),output.detach().clone(),field.detach().clone())
                    self._ann_bundle=(self._ann_windows+1,next_ann)
            except BaseException:
                self._phase='TERMINAL'
                self._pending=None
                raise  # verified SNN anchor consumed; ANN state unchanged
            self._pending=None; self._phase='IDLE'
            return result

    def reconcile_native_only(self):
        """Read terminal learner authority; never publish an ANN or trace."""
        with self._lock:
            need(self._phase=='HELD','no held bridge attempt')
            self._phase='RESOLVING'
            try:
                status=self._learner.reconcile()
            except BaseException:
                self._phase='HELD'
                raise
            # A successful #657 reconciliation already verified and
            # installed canonical state, and cannot be repeated. Retire
            # immediately, before any secondary public snapshot can fail.
            pending=self._pending
            self._pending=None; self._phase='TERMINAL'
            if status=='COMMITTED':
                need(pending is not None and digest_ok(pending[0]),
                     'unknown committed bridge candidate')
                self._anchor=pending[0]
                self._native_windows+=1
            else:
                need(status=='ABORTED','unknown terminal authority status')
            anchor,record=self._learner.snapshot()
            need(anchor==self._anchor,'resolved canonical anchor differs')
            self._record_window(record,self._native_windows)
            return status

    def snapshot_ann(self):
        """Read-only copied representation state; not a native checkpoint."""
        with self._lock:
            need(self._phase in ('IDLE','HELD','TERMINAL','TERMINAL_UNCONSUMED',
                                  'STAGED_RETIRED'),'bridge has an in-flight phase')
            v,s,c=_copy_ann(self._agent,*self._ann,self._coordinator.hidden_dim)
            return ReceiptCortexAnnSnapshot(self._phase,self._anchor,self._native_windows,
                                            self._ann_windows,v,s,c)
