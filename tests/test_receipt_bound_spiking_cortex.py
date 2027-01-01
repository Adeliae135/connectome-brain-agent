"""Prospective manufactured actual native-to-ANN integration tests only."""
from copy import deepcopy
from dataclasses import fields,is_dataclass,replace
from hashlib import sha256
import json
import struct
from types import SimpleNamespace

import pytest
import torch

from main_agent import FullConnectomeAGIAgent
from core.cognition.brain_model import HemisphericDualCortex, NeuromodulatorAndMetabolism
from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.cognition.volume_transmission import VolumeTransmissionField
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession, CIRCUIT, NATIVE, canonical, fingerprint,
    tensor_id, native_id, initial_native, checked_record, trace_payload_id, TRACE_FIELDS,
)
from perception.contracts import SensorModality
from perception.sensory_cortex import EncodedSensorySignal, EncoderDescriptor, SensoryCortex, SensoryDomain
from perception.sensory_agent import SensoryAgentCoordinator
from perception.thalamus_gate import ThalamusAttentionGate
from perception.receipt_bound_spiking_cortex import ReceiptBoundSpikingCortex, ReceiptCortexContract
import perception.receipt_bound_spiking_cortex as bridge_module

# Reuse only the existing bounded #657 configuration and manufactured
# actor's admission/commit/abort/resolve implementation. No old run replay.
from test_receipt_bound_learning import fixture_config, ManufacturedActor

SOURCE=sha256(b'manufactured-receipt-snn-ann-postreward-v1').hexdigest()
ACTOR='manufactured-cortex-actor'
SESSION='receipt-cortex-fixture'
SOURCE_ID='manufactured-cortex-buffer'
MAPPING='receipt-cortex-pulse-f32-v1'
ENCODER='manufactured-pulse-vector'
VERSION='1'
UNIT='pulse-bit'
# New integration-only witness: reward at t4, *later observed window*
# t8..11 with repeated pre/post command; t9 fast arrival (delay=1).
COMMANDS=(((0,0),(0,1),(2,2)),(),((0,0),(0,1),(2,2)))


def exact(a,b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.dtype!=b.dtype or a.shape!=b.shape:
            return False
        if a.dtype==torch.float32:
            return torch.equal(a.detach().reshape(-1).view(torch.int32),
                               b.detach().reshape(-1).view(torch.int32))
        return torch.equal(a,b)
    if is_dataclass(a) and is_dataclass(b):
        return type(a) is type(b) and all(exact(getattr(a,f.name),getattr(b,f.name)) for f in fields(a))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):
        return type(a) is type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def same_ann(a,b):
    return (a.ann_windows==b.ann_windows and exact(a.previous_fusion,b.previous_fusion)
            and exact(a.ssm_state,b.ssm_state) and exact(a.cortex_state,b.cortex_state))


def literal_current():
    # Independent literal; never generated from COMMANDS or adapter mapping.
    return torch.tensor([
        [[5000.,5000.,0.]], [[0.,0.,0.]], [[0.,0.,5000.]], [[0.,0.,0.]],
        [[0.,0.,0.]], [[0.,0.,0.]], [[0.,0.,0.]], [[0.,0.,0.]],
        [[5000.,5000.,0.]], [[0.,0.,0.]], [[0.,0.,5000.]], [[0.,0.,0.]],
    ],dtype=torch.float32)


def independent_hash(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),
                             ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()


class IntegrationActor(ManufacturedActor):
    """Synchronous test-only actor with distinct scope and observed buffer."""
    def __init__(self,c,mode):
        super().__init__(c,mode)
        # Replace the unused historical fixture identity *before* open.
        # No receipt, claim or execution exists at this point.
        allowed={'schema':'receipt-bound-synthetic-v1','authority':ACTOR,
                 'session':SESSION,'source':SOURCE_ID,'mapping':MAPPING,
                 'provenance':SOURCE,'config':self.c.fingerprint(),'window':4,
                 'dtype':'float32','device':'cpu','batch':1}
        self.scope=independent_hash(allowed)
        initial=initial_native(self.c); self.genesis=native_id(initial,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':initial}
        self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,4,self.genesis)

    def apply(self):
        assert self.status=='IDLE' and self.admission is None and self.record is not None
        n=len(self.record['ledger']); coords=COMMANDS[n]
        requested=canonical([list(x) for x in coords]); applied=[]
        current=torch.zeros(4,1,3,dtype=torch.float32)
        representation=torch.zeros(12,dtype=torch.float32)
        for t,i in coords:
            current[t,0,i]=5000.
            representation[t*3+i]=1.
            applied.append([t,i])
        # Independent actor applies a manufactured command into its actual
        # synthetic device buffer, observes the effect and seals outcome.
        cd=tensor_id(current,(4,1,3),torch.float32)
        vd=tensor_id(representation,(12,),torch.float32)
        observed_ns=10*n+2
        signal=EncodedSensorySignal(SensorModality.SCREEN,SOURCE_ID,n,observed_ns,
                                   ENCODER,VERSION,representation,domain=SensoryDomain.DERIVED,unit=UNIT)
        observation=independent_hash({
            'schema':'receipt-cortex-observation-v1','scope':self.scope,'modality':'screen',
            'source':SOURCE_ID,'sequence':n,'observed_ns':observed_ns,'encoder_id':ENCODER,
            'encoder_version':VERSION,'unit':UNIT,'representation':vd,'current':cd,
        })
        e=dict(schema='experience-v1',scope=self.scope,role='TRAIN',seq=n,step=n*4,
               native=native_id(self.record['native'],self.c,n*4),id=f'cortex-exp-{n}',
               action=f'cortex-action-{n}',requested=sha256(requested).hexdigest(),
               applied=sha256(canonical(applied)).hexdigest(),ack=f'cortex-ack-{n}',ack_ns=10*n+1,
               observation=f'cortex-obs-{n}',observed_ns=observed_ns,
               observation_sha=observation,current=cd)
        assert e['requested']==e['applied']
        o=None
        if n==1 and self.mode is not None:
            p=self.record['ledger'][-1]['experience']
            # Manufactured intervention: exact accepted prior command is
            # positive; reversed sign is deliberate wrong-value control.
            # Explicit zero and absent outcome remain separate arms.
            o=dict(schema='outcome-v1',scope=self.scope,role='TRAIN',id='cortex-outcome-0',
                   prior_experience=independent_hash(p),prior_action=p['action'],
                   prior_observation_sha=p['observation_sha'],issued_ns=observed_ns+1,
                   target_experience=independent_hash(e),value_bits=struct.pack('<f',self.mode).hex())
        self.request=independent_hash({'schema':'admission-v1','anchor':self.anchor,
                                       'experience':e,'outcome':o,'current':cd})
        self.admission=object()
        return signal,e,o,self.admission,current


def actual_components():
    # Same exact small actual agent class/ANN components as #653,
    # but a 12-bit manufactured pulse descriptor, not captured media.
    agent=FullConnectomeAGIAgent.__new__(FullConnectomeAGIAgent)
    torch.nn.Module.__init__(agent)
    def refused(*args,**kwargs):
        raise AssertionError('no live capture or encoder execution')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20270101)
        agent.thalamus=ThalamusAttentionGate(4)
        agent.oscillatory_ssm=MultiTimescaleOscillatorySSM(4)
        agent.modulator=NeuromodulatorAndMetabolism(4)
        agent.cortex=HemisphericDualCortex(4,4,torch.ones(4,4),torch.eye(4),top_k=1)
        agent.volume_field=VolumeTransmissionField(4)
        agent.eval()
        registry=SensoryCortex()
        descriptor=EncoderDescriptor(SensorModality.SCREEN,ENCODER,VERSION,12,unit=UNIT)
        registry.register_encoder(SimpleNamespace(descriptor=descriptor,encode=refused))
        coord=SensoryAgentCoordinator(agent,SimpleNamespace(cortex=registry,step=refused)).eval()
    with torch.no_grad():
        # Frozen nonzero projection of the declared t0/t2 command,
        # preregistered rather than adjusted using observed outcomes.
        p=coord.projections[SensorModality.SCREEN.value]
        p.weight.zero_(); p.bias.zero_()
        p.weight[0,0]=1.; p.weight[1,1]=-1.; p.weight[2,8]=.5; p.weight[3,0]=.25
        agent.thalamus.screen_proj.weight.copy_(torch.eye(4))
        agent.thalamus.screen_proj.bias.zero_()
    return agent,coord


def lane(mode):
    c=replace(fixture_config(),provenance_fingerprint=SOURCE)
    actor=IntegrationActor(c,mode)
    learner=ReceiptBoundLearningSession(c,synthetic_source_sha256=SOURCE,authority_id=ACTOR,
        session_id=SESSION,source_id=SOURCE_ID,mapping_version=MAPPING,window_steps=4,actor=actor)
    agent,coord=actual_components()
    contract=ReceiptCortexContract(ACTOR,SESSION,SOURCE_ID,SOURCE,c.fingerprint())
    bridge=ReceiptBoundSpikingCortex(agent,coord,learner,contract=contract)
    return c,actor,learner,agent,coord,bridge,contract


def spy_native(monkeypatch,learner):
    calls=[]; original=learner._sim.simulate
    def counted(*args,**kw):
        calls.append(1)
        return original(*args,**kw)
    monkeypatch.setattr(learner._sim,'simulate',counted)
    return calls


def stage(bridge,actor):
    signal,e,o,t,current=actor.apply()
    described,ch,obs=bridge.describe_observation(signal)
    assert exact(described,current) and ch==e['current'] and obs==e['observation_sha']
    candidate=bridge.propose(signal,e,o,admission_token=t)
    grant=actor.authorize(bridge.staged_record(candidate))
    return candidate,grant,signal,e,o,t,current


def accepted(bridge,actor):
    h,g,signal,e,o,t,current=stage(bridge,actor)
    return bridge.commit(g,h),current


@torch.no_grad()
def direct_ann(agent,coord,vector,gain,prior):
    # Independent direct actual components with frozen source module weights.
    previous,ssm,cortex=prior
    projected=agent.thalamus.screen_proj(coord.projections[SensorModality.SCREEN.value](vector.unsqueeze(0)))
    fused=projected*gain
    surprise=1. if previous is None else float(torch.linalg.vector_norm(fused-previous,dim=-1).mean().item())
    latent,new_ssm=agent.oscillatory_ssm(fused,ssm)
    if cortex is None:
        cortex=agent.cortex.initial_state(1,device=latent.device,dtype=latent.dtype)
    eg,fg,_=agent.modulator(latent)
    output,new_cortex=agent.cortex(latent,surprise=surprise,focus_gain=fg,explore_gain=eg,
                                  state=cortex,update_state=True,return_state=True)
    return (fused,new_ssm,new_cortex),output,agent.volume_field(output)


def test_actual_later_snn_current_changes_actual_ann_with_matched_controls(monkeypatch):
    # No threshold selection, no retry/tune. If the causal witness fails,
    # keep the actual failure and do not promote the candidate.
    literal=literal_current()
    assert sha256(literal.numpy().tobytes(order='C')).hexdigest()=='197628e2e0af1362562d4288a6bb1b952435ee2cad8048448a2b3d13069406fd'
    assert tensor_id(literal,(12,1,3),torch.float32)=='c8a30be1a83d7077a0e36827e5d4ce4b197a75ca98b5155cbf773b8f532e66e9'
    cases={}
    for label,mode in (('absent',None),('zero',0.),('signed',1.),('wrong',-1.)):
        c,a,learner,agent,coord,b,contract=lane(mode)
        calls=spy_native(monkeypatch,learner)
        aw=deepcopy(agent.state_dict()); cw=deepcopy(coord.state_dict())
        initial=b.snapshot_ann(); states=[]; results=[]; native=[]; current=[]
        for _ in range(3):
            result,i=accepted(b,a); results.append(result); current.append(i)
            states.append(b.snapshot_ann()); native.append(learner.snapshot()[1])
        assert len(calls)==a.claims==3 and a.commit_attempts==3 and a.abort_calls==0
        assert exact(torch.cat(current),literal_current())
        assert [r.status for r in results]==['READY','NO_SPIKE_RATE','READY']
        assert [s.native_windows for s in states]==[1,2,3]
        assert [s.ann_windows for s in states]==[1,1,2]
        assert same_ann(states[0],states[1])  # quiet observed reward window didn't advance ANN
        assert exact(agent.state_dict(),aw) and exact(coord.state_dict(),cw)
        if mode is None:
            assert native[1]['ledger'][1]['outcome'] is None
        else:
            assert native[1]['ledger'][1]['outcome']['value_bits']==struct.pack('<f',mode).hex()
        cases[label]=(c,agent,coord,results,states,native,initial,aw,cw)

    c,agent,coord,zero,zstate,znative,initial,aw,cw=cases['zero']
    absent=cases['absent'][3]; positive=cases['signed'][3]; wrong=cases['wrong'][3]
    # Frozen ANN state and same later observation, distinct admitted reward.
    for label in ('absent','signed','wrong'):
        _,_,_,res,state,native,_,aw2,cw2=cases[label]
        assert exact(aw,aw2) and exact(cw,cw2)
        assert same_ann(zstate[0],state[0]) and same_ann(zstate[1],state[1])
        assert exact(zero[0].field_output,res[0].field_output)
        assert res[2].spike_fraction==zero[2].spike_fraction
        # Equal native dynamics through the reward window; only learned
        # excitatory weights can differ before the later pulse.
        prior=deepcopy(native[1]['native'])
        baseline=deepcopy(znative[1]['native'])
        prior[CIRCUIT]['plasticity'].pop('weights_nS')
        baseline[CIRCUIT]['plasticity'].pop('weights_nS')
        assert exact(prior,baseline)
    assert exact(zero[2].field_output,absent[2].field_output)
    assert positive[2].absolute_current_pA>zero[2].absolute_current_pA>wrong[2].absolute_current_pA
    assert positive[2].gain>zero[2].gain>wrong[2].gain
    # This requires a genuine downstream effect, not merely a learned
    # weight or a gain scalar; fail if actual cortical state is unchanged.
    for label in ('signed','wrong'):
        result=cases[label][3][2]; state=cases[label][4][2]
        assert not exact(result.fused,zero[2].fused)
        assert not exact(state.ssm_state,zstate[2].ssm_state)
        assert not exact(state.cortex_state,zstate[2].cortex_state)
        assert not exact(result.field_output,zero[2].field_output)

    # Independent fixed native reference on exactly the same current;
    # no receipt spoofing and no duplicate actual scientific run.
    fixed=PreparedFixedCircuit(replace(c,plasticity_parameters=None)).simulate(literal_current())
    prior=(None,None,None)
    for n in range(3):
        start=n*4; stop=start+4
        trace={name:getattr(fixed,name)[start:stop].clone() for name in TRACE_FIELDS}
        assert trace_payload_id(trace,4,3)==zero[n].trace_digest==absent[n].trace_digest
        fraction=float(trace['spikes'].sum().item())/12
        absolute=float(trace['excitatory_current_pA'][1,0,2].abs().item())
        gain=.5*fraction+.5*absolute/(100.+absolute)
        assert (fraction,absolute,gain)==(zero[n].spike_fraction,zero[n].absolute_current_pA,zero[n].gain)
        if fraction==0.:
            assert zero[n].field_output is None
            continue
        vector=(literal_current()[start:stop].reshape(12)/5000.).clone()
        before=prior
        prior,output,field=direct_ann(agent,coord,vector,gain,prior)
        assert exact(prior[0],zero[n].fused) and exact(output,zero[n].cortical_output)
        assert exact(field,zero[n].field_output)
        assert exact(prior[1],zstate[n].ssm_state) and exact(prior[2],zstate[n].cortex_state)
        if n==2:
            ungated,_,_=direct_ann(agent,coord,vector,1.,before)
            assert not exact(ungated[0],zero[n].fused)  # no single-lane renormalization
    assert exact(agent.state_dict(),aw) and exact(coord.state_dict(),cw)


def test_absence_invalid_or_held_receipt_no_native_or_ann_publication(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); anchor=l.snapshot()[0]
    assert b.propose(None) is None
    assert same_ann(old,b.snapshot_ann()) and l.snapshot()[0]==anchor and not calls
    signal,e,o,t,current=a.apply()
    invalid=replace(signal,encoder_version='foreign')
    with pytest.raises(ValueError):
        b.propose(invalid,e,o,admission_token=t)
    changed=signal.representation.clone(); changed[0]=0.
    with pytest.raises(ValueError):
        b.propose(replace(signal,representation=changed),e,o,admission_token=t)
    held=dict(e,role='HELD')
    with pytest.raises(ValueError):
        b.propose(signal,held,o,admission_token=t)
    assert not calls and a.claims==0 and same_ann(old,b.snapshot_ann()) and l.snapshot()[0]==anchor


def test_definite_admission_false_is_terminal_unconsumed_without_simulation(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); anchor,record=l.snapshot()
    signal,e,o,t,current=a.apply()
    resolutions=[]; previous_resolve=a.resolve
    def resolved(*args,**kw):
        resolutions.append(1)
        return previous_resolve(*args,**kw)
    monkeypatch.setattr(a,'resolve',resolved)
    with pytest.raises(ValueError,match='admission refused before simulate'):
        b.propose(signal,e,o,admission_token=object())
    final=b.snapshot_ann()
    assert final.phase=='TERMINAL_UNCONSUMED' and final.native_anchor==anchor and final.native_windows==0
    assert same_ann(old,final) and exact(l.snapshot(),(anchor,record))
    assert not calls and a.claims==a.commit_attempts==a.abort_calls==0 and a.admission is t
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    with pytest.raises(ValueError):
        b.reconcile_native_only()
    assert not resolutions and not calls


def test_ambiguous_admission_keeps_hold_without_retry_or_simulation(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann()
    signal,e,o,t,current=a.apply(); a.fail_admit_after_claim=True
    with pytest.raises(RuntimeError):
        b.propose(signal,e,o,admission_token=t)
    assert b.snapshot_ann().phase=='HELD'
    assert same_ann(old,b.snapshot_ann()) and not calls and a.claims==1
    with pytest.raises(ValueError):
        b.reconcile_native_only()  # actor cannot yet supply terminal record
    assert b.snapshot_ann().phase=='HELD' and same_ann(old,b.snapshot_ann())
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    assert not calls and a.claims==1 and a.commit_attempts==a.abort_calls==0


def test_owned_receipt_observation_binding_before_native_description(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); anchor=l.snapshot()[0]
    signal,e,o,t,current=a.apply(); descriptions=[]
    def altered_copy(value):
        copied=deepcopy(value)
        if value is e:
            copied['observation_sha']='a'*64
        return copied
    original_describe=l.describe_offer
    def counted_describe(*args,**kwargs):
        descriptions.append(1)
        return original_describe(*args,**kwargs)
    monkeypatch.setattr(bridge_module,'deepcopy',altered_copy)
    monkeypatch.setattr(l,'describe_offer',counted_describe)
    with pytest.raises(ValueError,match='owned receipt not bound'):
        b.propose(signal,e,o,admission_token=t)
    assert not descriptions and not calls and a.claims==0
    assert b.snapshot_ann().phase=='IDLE' and same_ann(old,b.snapshot_ann()) and l.snapshot()[0]==anchor


@pytest.mark.parametrize('boundary',['staged-record','precommit'])
def test_precommit_drift_retires_outstanding_native_stage_without_commit(boundary,monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); anchor,record=l.snapshot()
    h,g,signal,e,o,t,current=stage(b,a)
    # Alter a bound ANN module after the real native proposal. The learner
    # stays STAGED; this bridge must not fabricate a grant/abort/resolve.
    with torch.no_grad():
        agent.thalamus.screen_proj.bias[0]+=1.
    resolutions=[]; previous_resolve=a.resolve
    def resolved(*args,**kw):
        resolutions.append(1)
        return previous_resolve(*args,**kw)
    monkeypatch.setattr(a,'resolve',resolved)
    with pytest.raises(ValueError):
        if boundary=='staged-record':
            b.staged_record(h)
        else:
            b.commit(g,h)
    final=b.snapshot_ann()
    assert final.phase=='STAGED_RETIRED' and final.native_anchor==anchor and final.native_windows==0
    assert same_ann(old,final) and exact((a.anchor,a.record),(anchor,record))
    assert len(calls)==a.claims==1 and a.commit_attempts==a.abort_calls==0 and a.status=='CLAIMED'
    assert l.staged_record(h)['ledger'][-1]['experience']==e
    with pytest.raises(ValueError):
        l.snapshot()  # public #657 stage is still outstanding
    with pytest.raises(ValueError):
        b.reconcile_native_only()
    with pytest.raises(ValueError):
        b.commit(g,h)
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    assert not resolutions and len(calls)==1 and a.commit_attempts==a.abort_calls==0


def test_lost_native_commit_ack_reconciles_without_ann_or_replay(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann()
    h,g,signal,e,o,t,current=stage(b,a); a.fail_after_commit=True
    with pytest.raises(RuntimeError):
        b.commit(g,h)
    assert same_ann(old,b.snapshot_ann()) and b.snapshot_ann().phase=='HELD'
    assert b.reconcile_native_only()=='COMMITTED'
    final=b.snapshot_ann()
    assert final.phase=='TERMINAL' and final.native_anchor==h and final.native_windows==1
    assert same_ann(old,final) and len(calls)==a.claims==1 and a.abort_calls==0
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    with pytest.raises(ValueError):
        b.commit(g,h)
    assert len(calls)==1


def test_reconcile_success_consumes_anchor_before_second_snapshot_failure(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); h,g,signal,e,o,t,current=stage(b,a)
    a.fail_after_commit=True
    with pytest.raises(RuntimeError):
        b.commit(g,h)
    assert b.snapshot_ann().phase=='HELD' and same_ann(old,b.snapshot_ann())
    resolutions=[]; previous_resolve=a.resolve; real_snapshot=l.snapshot
    def counted_resolve(*args,**kw):
        resolutions.append(1)
        return previous_resolve(*args,**kw)
    def failed_snapshot():
        raise RuntimeError('post-resolution snapshot unavailable')
    monkeypatch.setattr(a,'resolve',counted_resolve)
    monkeypatch.setattr(l,'snapshot',failed_snapshot)
    with pytest.raises(RuntimeError,match='post-resolution snapshot'):
        b.reconcile_native_only()
    final=b.snapshot_ann()
    assert final.phase=='TERMINAL' and final.native_anchor==h and final.native_windows==1
    assert same_ann(old,final) and real_snapshot()[0]==h and a.anchor==h
    with pytest.raises(ValueError):
        b.reconcile_native_only()
    with pytest.raises(ValueError):
        b.commit(g,h)
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    assert len(calls)==a.claims==len(resolutions)==1 and a.abort_calls==0


def test_wrong_commit_grant_never_publishes_ann(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    old=b.snapshot_ann(); h,g,signal,e,o,t,current=stage(b,a)
    with pytest.raises(ValueError):
        b.commit(t,h)  # admission token is not commit grant
    assert b.reconcile_native_only()=='ABORTED'
    final=b.snapshot_ann()
    assert final.phase=='TERMINAL' and final.native_anchor==old.native_anchor
    assert final.native_windows==0 and same_ann(old,final)
    assert len(calls)==a.claims==1 and a.abort_calls==1


@pytest.mark.parametrize('failure',['trace-copy','actual-ann-stage'])
def test_confirmed_native_commit_publishes_no_ann_state_on_failure(failure,monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    aw=deepcopy(agent.state_dict()); cw=deepcopy(coord.state_dict())
    old=b.snapshot_ann(); h,g,signal,e,o,t,current=stage(b,a)
    if failure=='trace-copy':
        old_commit=l.commit
        def changed_trace(*args,**kwargs):
            trace=old_commit(*args,**kwargs)
            trace['excitatory_current_pA'][1,0,2]+=1.
            return trace
        monkeypatch.setattr(l,'commit',changed_trace)
    else:
        def failed_volume(self,x):
            raise RuntimeError('staged volume failed')
        monkeypatch.setattr(VolumeTransmissionField,'forward',failed_volume)
    with pytest.raises((ValueError,RuntimeError)):
        b.commit(g,h)
    final=b.snapshot_ann()
    assert final.phase=='TERMINAL' and final.native_anchor==h and final.native_windows==1
    assert l.snapshot()[0]==h and same_ann(old,final)
    assert exact(agent.state_dict(),aw) and exact(coord.state_dict(),cw)
    assert len(calls)==a.claims==1 and a.abort_calls==0
    with pytest.raises(ValueError):
        b.commit(g,h)
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    assert len(calls)==1


def test_returned_ann_copies_and_fresh_only_bridge_prevent_replay(monkeypatch):
    c,a,l,agent,coord,b,contract=lane(None); calls=spy_native(monkeypatch,l)
    h,g,signal,e,o,t,current=stage(b,a)
    result=b.commit(g,h); saved=b.snapshot_ann()
    result.fused.zero_(); result.cortical_output.zero_(); result.field_output.zero_()
    other=b.snapshot_ann()
    other.previous_fusion.zero_()
    other.ssm_state[0].zero_()
    other.cortex_state.hippocampus.fast_weights.zero_()
    assert same_ann(saved,b.snapshot_ann())
    with pytest.raises(ValueError):
        b.propose(signal,e,o,admission_token=t)
    with pytest.raises(ValueError):
        ReceiptBoundSpikingCortex(agent,coord,l,contract=contract)
    assert len(calls)==a.claims==1
