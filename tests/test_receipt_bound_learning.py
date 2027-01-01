"""Unexecuted prospective manufactured reference/receipt tests."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import struct
import json

import pytest
import torch

from core.dynamics.adaptive_dynamics import AdExParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from core.execution.prepared_heterogeneous_circuit import PreparedLearningCircuit, PreparedFixedCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession, canonical, fingerprint, tensor_id, native_id,
    initial_native, checked_record, CIRCUIT, TRACE_FIELDS,
)

SOURCE=sha256(b'receipt-synthetic-timing-v1').hexdigest()
COMMANDS=(((0,0),(0,1),(2,2)),((2,0),(2,1)),())  # fixed 12 steps; t6 emission strictly after t4 reward


def fixture_config():
    neurons=HeterogeneousAdExConfiguration(('exc','inh','post'),tuple(AdExParameters(capacitance_pF=10.) for _ in range(3)))
    graph=SparseConnectivity(torch.tensor([0,0,1]),torch.tensor([2,2,2]),torch.tensor([.5,.5,2.],dtype=torch.float32),torch.tensor([False,False,True]),3,3)
    return HeterogeneousCircuitConfiguration(neurons,graph,(1,3,2),.2,substeps=1,provenance_fingerprint=SOURCE,plasticity_parameters=ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,tau_eligibility_ms=10.))


def expected_current():
    # Independent literal, not generated from COMMANDS or the actor mapping.
    return torch.tensor([
        [[5000.,5000.,0.]], [[0.,0.,0.]], [[0.,0.,5000.]], [[0.,0.,0.]],
        [[0.,0.,0.]], [[0.,0.,0.]], [[5000.,5000.,0.]], [[0.,0.,0.]],
        [[0.,0.,0.]], [[0.,0.,0.]], [[0.,0.,0.]], [[0.,0.,0.]],
    ],dtype=torch.float32)


LITERAL_RAW_SHA='5f28bb7260a940ad4545246f51aede6f3f5e01fa8d92ac78a2daefb8ef533f8d'
LITERAL_TENSOR_ID='f53b8561923dd3200a7ec05458df168a461914d3e6cf82769b0e170d386ce548'


class ManufacturedActor:
    """Test-only synchronous authority; no process/disk crash guarantees."""
    def __init__(self,c,mode):
        assert mode in (None,0.,1.,-1.)
        self.c=deepcopy(c); self.mode=mode
        # External allowed identity/config and genesis determined BEFORE open.
        allowed={'schema':'receipt-bound-synthetic-v1','authority':'manufactured','session':'test','source':'buffer','mapping':'v1','provenance':SOURCE,'config':self.c.fingerprint(),'window':4,'dtype':'float32','device':'cpu','batch':1}
        self.scope=sha256(json.dumps(allowed,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()
        initial=initial_native(self.c); self.genesis=native_id(initial,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':initial}
        self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,4,self.genesis)
        self.anchor=None; self.record=None
        self.status='IDLE'; self.request=None; self.commit_candidate=None; self.admission=None; self.grant=None
        self.terminal=None; self.claims=0; self.commit_attempts=0; self.abort_calls=0
        self.fail_commit=False; self.fail_after_commit=False; self.fail_read=False
        self.fail_admit_after_claim=False; self.on_admit=None; self.on_commit=None; self.on_resolve=None; self.on_read=None

    def open(self,scope,anchor,genesis):
        if scope!=self.scope or anchor!=self.expected_anchor:
            raise ValueError('scope/genesis not pre-authorized')
        supplied,_,_=checked_record(genesis,scope,self.c,4,self.genesis)
        if supplied!=self.expected_anchor or genesis['ledger']:
            raise ValueError('foreign initial record')
        if self.status!='IDLE' or self.admission is not None or self.grant is not None:
            raise ValueError('authority closed or busy')
        if self.record is None:
            self.anchor=self.expected_anchor; self.record=deepcopy(self.genesis_record)
        return self.read(scope)

    def read(self,scope):
        if scope!=self.scope or self.record is None:
            raise ValueError('foreign authority')
        if self.on_read is not None:
            self.on_read()
        if self.fail_read:
            raise RuntimeError('canonical read unavailable')
        return self.anchor,deepcopy(self.record)

    def apply(self):
        assert self.status=='IDLE' and self.admission is None and self.record is not None
        n=len(self.record['ledger']); coords=COMMANDS[n]; command=canonical([list(x) for x in coords]); applied=[]
        current=torch.zeros(4,1,3,dtype=torch.float32)
        for t,i in coords:
            current[t,0,i]=5000.; applied.append([t,i])
        current_digest=tensor_id(current,(4,1,3),torch.float32)
        e=dict(schema='experience-v1',scope=self.scope,role='TRAIN',seq=n,step=n*4,native=native_id(self.record['native'],self.c,n*4),id=f'exp-{n}',action=f'action-{n}',requested=sha256(command).hexdigest(),applied=sha256(canonical(applied)).hexdigest(),ack=f'ack-{n}',ack_ns=10*n+1,observation=f'obs-{n}',observed_ns=10*n+2,observation_sha=fingerprint({'applied':applied,'current':current_digest}),current=current_digest)
        o=None
        if n==1 and self.mode is not None:
            p=self.record['ledger'][-1]['experience']
            o=dict(schema='outcome-v1',scope=self.scope,role='TRAIN',id='outcome-0',prior_experience=fingerprint(p),prior_action=p['action'],prior_observation_sha=p['observation_sha'],issued_ns=e['observed_ns']+1,target_experience=fingerprint(e),value_bits=struct.pack('<f',self.mode).hex())
        # Only the actor creates the token after applying the command and
        # observing the manufactured buffer/result. No digest is authority.
        self.request=fingerprint({'schema':'admission-v1','anchor':self.anchor,'experience':e,'outcome':o,'current':current_digest}); self.admission=object()
        return current,e,o,self.admission

    def admit(self,scope,token,anchor,request):
        if self.status!='IDLE' or scope!=self.scope or anchor!=self.anchor or request!=self.request or token is not self.admission or token is None:
            return False  # guaranteed no token consumed
        self.admission=None; self.status='CLAIMED'; self.claims+=1
        if self.on_admit is not None:
            self.on_admit()
        if self.fail_admit_after_claim:
            raise RuntimeError('admission acknowledgment lost after claim')
        return True

    def authorize(self,record):
        assert self.status=='CLAIMED' and self.grant is None
        h,_,_=checked_record(record,self.scope,self.c,4,self.genesis)
        assert record['ledger'][:-1]==self.record['ledger'] and len(record['ledger'])==len(self.record['ledger'])+1
        entry=record['ledger'][-1]; ex=entry['experience']; request=fingerprint({'schema':'admission-v1','anchor':self.anchor,'experience':ex,'outcome':entry['outcome'],'current':ex['current']})
        assert request==self.request
        self.commit_candidate=h; self.grant=object()
        return self.grant

    def commit(self,scope,grant,anchor,request,candidate,record):
        self.commit_attempts+=1
        if self.status!='CLAIMED' or scope!=self.scope or grant is not self.grant or grant is None or anchor!=self.anchor or request!=self.request or candidate!=self.commit_candidate:
            return False  # guaranteed no commit; learner must terminalize
        h,_,_=checked_record(record,scope,self.c,4,self.genesis)
        assert h==candidate
        if self.on_commit is not None:
            self.on_commit()
        if self.fail_commit:
            return False  # guaranteed no commit, terminal abort follows
        self.grant=None
        # One synchronous canonical record+anchor swap. No durable or
        # concurrent guarantee; terminal request survives lost callback.
        self.record,self.anchor=deepcopy(record),candidate
        self.terminal=(request,'COMMITTED',candidate); self.status='IDLE'
        if self.fail_after_commit:
            raise RuntimeError('lost acknowledgment')
        return True

    def abort(self,scope,request):
        self.abort_calls+=1
        if scope!=self.scope or request!=self.request:
            return False
        if self.terminal==(request,'ABORTED',self.anchor):
            return True
        if self.status!='CLAIMED':
            return False  # never undo a committed record
        self.status='ABORTED'; self.grant=None
        self.terminal=(request,'ABORTED',self.anchor)
        return True

    def resolve(self,scope,request):
        if scope!=self.scope:
            raise ValueError('foreign authority')
        if self.on_resolve is not None:
            self.on_resolve()
        # Idempotent lookup of authoritative terminal record, independent
        # of whether the wrapper received commit acknowledgment.
        if self.terminal is not None and self.terminal[0]==request and self.terminal[2]==self.anchor:
            return self.terminal[1],self.anchor,deepcopy(self.record)
        return 'PENDING',self.anchor,deepcopy(self.record)


def new_session(c,a,**changes):
    kw=dict(synthetic_source_sha256=SOURCE,authority_id='manufactured',session_id='test',source_id='buffer',mapping_version='v1',window_steps=4,actor=a)
    kw.update(changes)
    return ReceiptBoundLearningSession(c,**kw)


def simulator_spy(monkeypatch,s):
    calls=[]; original=s._sim.simulate
    def wrapped(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(s._sim,'simulate',wrapped)
    return calls


def accepted(session,actor):
    i,e,o,token=actor.apply()
    h=session.propose(i,e,o,admission_token=token)
    grant=actor.authorize(session.staged_record(h))
    trace=session.commit(grant,h)
    return i,trace


def exact(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    if a.dtype==torch.float32:
        assert torch.equal(a.view(torch.int32),b.view(torch.int32))
    else:
        assert torch.equal(a,b)


@pytest.mark.parametrize('mode',[None,0.,-0.,1.,-1.])
def test_receipt_split_exact_native_and_reward(mode):
    c=fixture_config(); a=ManufacturedActor(c,mode); s=new_session(c,a); currents=[]; traces=[]
    for _ in range(3):
        i,t=accepted(s,a); currents.append(i); traces.append(t)
        old=s.snapshot(); s=new_session(c,a)  # authoritative restore, not caller-supplied checkpoint
        assert s.snapshot()[0]==old[0]
    joined=torch.cat(currents); literal=expected_current()
    assert sha256(literal.numpy().tobytes(order='C')).hexdigest()==LITERAL_RAW_SHA
    assert tensor_id(literal,(12,1,3),torch.float32)==LITERAL_TENSOR_ID
    exact(joined,literal)
    rewards=torch.zeros(12,1,dtype=torch.float32); rewards[4,0]=0 if mode is None else mode
    control=PreparedLearningCircuit(c).simulate(joined,modulator=rewards)
    skip_off=PreparedLearningCircuit(c,skip_zero_reward=False).simulate(joined,modulator=rewards)
    for name in traces[0]:
        actual=torch.cat([t[name] for t in traces]); exact(actual,getattr(control,name)); exact(actual,getattr(skip_off,name))
    _,r=s.snapshot(); assert len(r['ledger'])==3 and a.claims==3
    assert r['ledger'][0]['outcome'] is None and r['ledger'][2]['outcome'] is None
    if mode is None:
        assert r['ledger'][1]['outcome'] is None
    else:
        assert r['ledger'][1]['outcome']['value_bits']==struct.pack('<f',mode).hex()
    assert native_id(r['native'],c,12)==native_id(control.final_state.to_sections(c),c,12)==native_id(skip_off.final_state.to_sections(c),c,12)
    # Preregistered natural eligibility witness: no manually seeded state.
    assert control.spikes[0,0,:2].all() and control.spikes[2,0,2] and control.spikes[6,0,:2].all()
    zero=PreparedLearningCircuit(c).simulate(joined,modulator=torch.zeros_like(rewards))
    pre_update=PreparedLearningCircuit(c).simulate(joined[:5],modulator=torch.zeros(5,1,dtype=torch.float32)).final_state.plasticity
    assert pre_update.eligibility[0,0]>0 and pre_update.eligibility[0,1]<0 and pre_update.eligibility[0,2]==0
    p=c.plasticity_parameters; signal=float(rewards[4,0]); expected=torch.where(c.connectivity.is_inhibitory,c.connectivity.weights_nS,(c.connectivity.weights_nS+p.learning_rate*signal*pre_update.eligibility).clamp(p.weight_min,p.weight_max))
    exact(control.final_state.plasticity.weights_nS,expected)
    if mode is None or mode==0:
        fixed=PreparedFixedCircuit(replace(c,plasticity_parameters=None)).simulate(joined)
        for name in traces[0]:
            exact(getattr(control,name),getattr(fixed,name))
        exact(control.final_state.plasticity.weights_nS,c.connectivity.weights_nS[None,:])
    else:
        for name in traces[0]:
            exact(getattr(control,name)[:7].contiguous(),getattr(zero,name)[:7].contiguous())
        assert (control.excitatory_current_pA[7,0,2]-zero.excitatory_current_pA[7,0,2])*signal>0  # actual future t6 emission, no t4 claim
        assert not torch.equal(control.final_state.plasticity.weights_nS,zero.final_state.plasticity.weights_nS)


@pytest.mark.parametrize('key,bad',[('role','HELD'),('seq',1),('step',4),('scope','0'*64),('applied','0'*64),('observed_ns',1),('current','0'*64),('native','0'*64),('id',''),('ack_ns',True)])
def test_refusal_before_admission_and_simulation(key,bad,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply(); anchor=s.snapshot()[0]
    e[key]=bad
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert not calls and a.claims==0 and s.snapshot()[0]==anchor


def test_missing_receipt_and_wrong_token(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply(); anchor=s.snapshot()[0]
    for ex,token in ((None,t),(e,object())):
        with pytest.raises(ValueError):
            s.propose(i,ex,o,admission_token=token)
        assert not calls and a.claims==0 and s.snapshot()[0]==anchor


def test_replay_and_outcome_refusal(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,1.); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); accepted(s,a); i,e,o,t=a.apply(); anchor=s.snapshot()[0]
    for key,bad in (('role','HELD'),('prior_experience','0'*64),('target_experience','0'*64),('value_bits','0000807f'),('issued_ns',1)):
        candidate=dict(o); candidate[key]=bad
        with pytest.raises(ValueError):
            s.propose(i,e,candidate,admission_token=t)
        assert len(calls)==a.claims==1 and s.snapshot()[0]==anchor
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h)); s.commit(grant,h); assert len(calls)==a.claims==2
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    with pytest.raises(ValueError):
        s.commit(grant,h)
    assert len(calls)==a.claims==2


def test_expired_outcome_and_first_window_outcome_refused(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s)
    i,e,_,t=a.apply(); fake=dict(schema='outcome-v1',scope=s.scope,role='TRAIN',id='too-early',prior_experience='0'*64,prior_action='none',prior_observation_sha='0'*64,issued_ns=3,target_experience=fingerprint(e),value_bits=struct.pack('<f',1.).hex())
    with pytest.raises(ValueError):
        s.propose(i,e,fake,admission_token=t)
    assert not calls and a.claims==0
    h=s.propose(i,e,admission_token=t); s.commit(a.authorize(s.staged_record(h)),h)
    accepted(s,a)  # absent outcome in immediate next window => prior outcome expired
    i,e,_,t=a.apply(); prior=a.record['ledger'][0]['experience']
    late=dict(schema='outcome-v1',scope=s.scope,role='TRAIN',id='late',prior_experience=fingerprint(prior),prior_action=prior['action'],prior_observation_sha=prior['observation_sha'],issued_ns=e['observed_ns']+1,target_experience=fingerprint(e),value_bits=struct.pack('<f',1.).hex())
    with pytest.raises(ValueError):
        s.propose(i,e,late,admission_token=t)
    assert len(calls)==a.claims==2


def test_one_external_admission_across_synchronous_forks(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s1=new_session(c,a); s2=new_session(c,a)
    calls1=simulator_spy(monkeypatch,s1); calls2=simulator_spy(monkeypatch,s2)
    i,e,o,t=a.apply(); h=s1.propose(i,e,o,admission_token=t)
    with pytest.raises(ValueError):
        s2.propose(i,e,o,admission_token=t)
    s1.commit(a.authorize(s1.staged_record(h)),h)
    with pytest.raises(ValueError):
        s2.propose(i,e,o,admission_token=t)
    assert len(calls1)==a.claims==1 and not calls2


def test_terminal_native_failure(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); anchor=s.snapshot()[0]; i,e,o,t=a.apply(); called=[]
    def refused(*args,**kw):
        called.append(1); raise ValueError('native failure')
    monkeypatch.setattr(s._sim,'simulate',refused)
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert len(called)==1 and a.claims==1 and s.reconcile()=='ABORTED' and s.snapshot()[0]==anchor
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    with pytest.raises(ValueError):
        new_session(c,a)
    assert len(called)==1


@pytest.mark.parametrize('failure',['precommit-refusal','lost-commit-ack','lost-canonical-read'])
def test_commit_uncertainty_reconciles_without_resimulation(failure,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]; i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
    a.fail_commit=failure=='precommit-refusal'; a.fail_after_commit=failure=='lost-commit-ack'; a.fail_read=failure=='lost-canonical-read'
    with pytest.raises((ValueError,RuntimeError)):
        s.commit(grant,h)
    with pytest.raises(ValueError):
        s.snapshot()
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    committed=failure!='precommit-refusal'
    a.fail_read=False
    assert s.reconcile()==('COMMITTED' if committed else 'ABORTED')
    assert s.snapshot()[0]==(h if committed else old) and len(calls)==a.claims==1 and a.commit_attempts==1
    assert a.abort_calls==(0 if committed else 1)


def test_checkpoint_actor_anchor_blocks_rehashed_tamper(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); accepted(s,a); old=s.snapshot()[0]
    local=s.snapshot()[1]; local['native'][CIRCUIT]['plasticity']['eligibility'].zero_()
    assert s.snapshot()[0]==old  # returned record isolated
    anchor,r=a.read(s.scope); r['native'][CIRCUIT]['plasticity']['weights_nS'][0,0]=.25
    r['ledger'][-1]['native_after']=native_id(r['native'],c,4)
    computed,_,_=checked_record(r,s.scope,c,4,a.genesis)
    assert computed!=anchor
    # Internally consistent forgery still cannot replace the external anchor.
    monkeypatch.setattr(a,'read',lambda scope:(anchor,r))
    with pytest.raises(ValueError):
        new_session(c,a)


@pytest.mark.parametrize('kind',['dtype','shape','large-backing','strided-alias','overlap-alias','mutated','nan','overcap'])
def test_bad_current_has_zero_native_calls(kind,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,token=a.apply(); old=s.snapshot()[0]
    if kind=='dtype':
        i=i.double()
    elif kind=='shape':
        i=torch.zeros(4,1,4,dtype=torch.float32)
    elif kind=='large-backing':
        i=torch.cat((i,i),dim=0)[:4]  # logical shape correct, larger aliased storage
    elif kind=='strided-alias':
        i=torch.zeros(4,1,6,dtype=torch.float32)[:,:,::2]
    elif kind=='overlap-alias':
        i=torch.zeros(1,dtype=torch.float32).expand(4,1,3)
    elif kind=='mutated':
        i[0,0,0]=4999.
    elif kind=='nan':
        i[0,0,0]=float('nan')
    else:
        i[0,0,0]=5001.
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=token)
    assert not calls and a.claims==0 and s.snapshot()[0]==old


@pytest.mark.parametrize('key',['action','ack','observation','observation_sha','requested','applied'])
def test_missing_observation_or_action_fields_have_zero_calls(key,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply(); old=s.snapshot()[0]
    del e[key]
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert not calls and a.claims==0 and s.snapshot()[0]==old


def test_foreign_scope_and_foreign_token_are_not_authority(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None)
    with pytest.raises(ValueError):
        new_session(c,a,authority_id='foreign')
    assert a.record is None
    s=new_session(c,a); calls=simulator_spy(monkeypatch,s)
    i,e,o,t=a.apply()
    b=ManufacturedActor(c,None); new_session(c,b); _,_,_,foreign_token=b.apply()
    # Even identical metadata from another manufactured actor cannot
    # authorize this actor's slot. No global durability claim.
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=foreign_token)
    forged=dict(e); forged['observation_sha']='1'*64  # rehash alone is not authority
    assert s.describe_offer(i,forged,o)!=a.request
    with pytest.raises(ValueError):
        s.propose(i,forged,o,admission_token=t)
    assert not calls and a.claims==0


def test_caller_alias_mutating_after_admission_cannot_change_owned_input(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply()
    alias=i.view(4,1,3)  # whole matching storage allowed only because input is copied
    a.on_admit=lambda: alias.zero_()
    h=s.propose(i,e,o,admission_token=t); actual=s.commit(a.authorize(s.staged_record(h)),h)
    assert not i.any() and len(calls)==a.claims==1
    expected=PreparedLearningCircuit(c).simulate(expected_current()[:4].clone(),modulator=torch.zeros(4,1,dtype=torch.float32))
    for name in actual:
        exact(actual[name],getattr(expected,name))


def test_gap_after_first_window_has_no_additional_call(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); accepted(s,a); i,e,o,t=a.apply()
    e['seq']=2; e['step']=8
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert len(calls)==a.claims==1


def test_native_admission_unknown_never_simulates_or_retries(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]
    i,e,o,t=a.apply(); a.fail_admit_after_claim=True
    with pytest.raises(RuntimeError):
        s.propose(i,e,o,admission_token=t)
    with pytest.raises(ValueError):
        s.reconcile()  # PENDING, no terminal record
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert not calls and a.claims==1 and a.abort_calls==0 and a.commit_attempts==0
    assert a.abort(s.scope,a.request) is True  # explicit actor-side terminalization
    assert s.reconcile()=='ABORTED' and s.snapshot()[0]==old
    assert not calls


@pytest.mark.parametrize('grant_kind',['admission','foreign-object'])
def test_wrong_commit_grant_terminalizes_claim(grant_kind,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]; i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
    wrong=t if grant_kind=='admission' else object()
    with pytest.raises(ValueError):
        s.commit(wrong,h)
    with pytest.raises(ValueError):
        s.commit(grant,h)
    with pytest.raises(ValueError):
        s.propose(i,e,o,admission_token=t)
    assert s.reconcile()=='ABORTED' and s.snapshot()[0]==old
    assert len(calls)==a.claims==1 and a.commit_attempts==a.abort_calls==1
    assert a.abort(s.scope,a.request) is True  # idempotent again; no rollback


@pytest.mark.parametrize('tamper',['native','trace'])
def test_staged_private_drift_aborts_before_actor_commit(tamper,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]; i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
    if tamper=='native':
        s._pending[2]['native'][CIRCUIT]['plasticity']['weights_nS'][0,0]=.25
    else:
        s._pending[3]['voltage_mV'][0,0,0]=123.
    with pytest.raises(ValueError):
        s.commit(grant,h)
    assert a.commit_attempts==0 and a.abort_calls==1
    assert s.reconcile()=='ABORTED' and s.snapshot()[0]==old and len(calls)==1


def test_digest_preflight_and_staged_record_are_nonconsuming_copies(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]; i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t)
    copy=s.staged_record(h); copy['native'][CIRCUIT]['plasticity']['weights_nS'][0,0]=.25; copy['ledger'][-1]['trace']='0'*64
    grant=a.authorize(s.staged_record(h))
    with pytest.raises(ValueError):
        s.commit(grant,'0'*64)
    assert a.commit_attempts==0 and a.abort_calls==0 and a.anchor==old
    s.commit(grant,h)
    assert s.snapshot()[0]==h and len(calls)==1 and a.commit_attempts==1
    returned=s.snapshot()[1]; returned['ledger'][-1]['experience']['current']='0'*64
    new=new_session(c,a); assert new.snapshot()[0]==h and new.snapshot()[1]['ledger'][-1]['experience']['current']==e['current']


def test_committed_trace_drift_recovers_state_only(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
    a.on_read=lambda: s._pending[3]['voltage_mV'].fill_(123.)
    with pytest.raises(ValueError):
        s.commit(grant,h)
    a.on_read=None
    assert s.reconcile()=='COMMITTED' and s.snapshot()[0]==h
    assert len(calls)==a.claims==1 and a.abort_calls==0 and a.commit_attempts==1
    # Reconcile returns terminal status only, never the corrupted trace.


def test_callback_reentry_commit_and_resolve_refused(monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); i,e,o,t=a.apply()
    h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
    def reentrant():
        with pytest.raises(ValueError):
            s.commit(grant,h)
        with pytest.raises(ValueError):
            s.reconcile()
        with pytest.raises(ValueError):
            s.snapshot()
        with pytest.raises(ValueError):
            s.propose(i,e,o,admission_token=t)
    a.on_commit=reentrant; a.fail_after_commit=True
    with pytest.raises(RuntimeError):
        s.commit(grant,h)
    a.on_resolve=reentrant
    assert s.reconcile()=='COMMITTED' and s.snapshot()[0]==h
    assert len(calls)==a.claims==1 and a.commit_attempts==1 and a.abort_calls==0


@pytest.mark.parametrize('phase',['before-admit','after-admit','after-commit'])
def test_precision_or_config_callback_guard(phase,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); calls=simulator_spy(monkeypatch,s); old=s.snapshot()[0]; i,e,o,t=a.apply()
    if phase=='before-admit':
        with torch.autocast('cpu',enabled=True):
            with pytest.raises(ValueError):
                s.propose(i,e,o,admission_token=t)
        assert not calls and a.claims==0
    elif phase=='after-admit':
        # Deliberate configuration tamper on the fixture only. Hold before
        # the native call; restore exact words for aborted-state readback.
        before=s._c.connectivity.weights_nS.clone()
        a.on_admit=lambda: s._c.connectivity.weights_nS.fill_(.25)
        with pytest.raises(ValueError):
            s.propose(i,e,o,admission_token=t)
        s._c.connectivity.weights_nS.copy_(before)
        assert s.reconcile()=='ABORTED' and s.snapshot()[0]==old
        assert not calls and a.claims==1 and a.abort_calls==1
    else:
        h=s.propose(i,e,o,admission_token=t); grant=a.authorize(s.staged_record(h))
        # Simulate a callback disturbing default FP32 precision context.
        original=torch.get_default_dtype
        a.on_commit=lambda: monkeypatch.setattr(torch,'get_default_dtype',lambda: torch.float64)
        with pytest.raises(ValueError):
            s.commit(grant,h)
        monkeypatch.setattr(torch,'get_default_dtype',original)
        assert s.reconcile()=='COMMITTED' and s.snapshot()[0]==h
        assert len(calls)==a.claims==1 and a.abort_calls==0


@pytest.mark.parametrize('field',['current','trace'])
def test_rehashed_forged_ledger_cannot_replace_external_anchor(field,monkeypatch):
    c=fixture_config(); a=ManufacturedActor(c,None); s=new_session(c,a); accepted(s,a)
    anchor,r=a.read(s.scope)
    if field=='current':
        r['ledger'][-1]['experience']['current']='1'*64
    else:
        r['ledger'][-1]['trace']='2'*64
    computed,_,_=checked_record(r,s.scope,c,4,a.genesis)
    assert computed!=anchor
    monkeypatch.setattr(a,'read',lambda scope:(anchor,r))
    with pytest.raises(ValueError):
        new_session(c,a)
