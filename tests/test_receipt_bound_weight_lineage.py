"""Prospective manufactured lineage/fixed-evaluation boundary tests.

No relation task, held inputs, task scores, resource benchmark or real actor.
The existing tiny native learning fixture is a software control only.
"""
from copy import deepcopy
from dataclasses import asdict,replace
from hashlib import sha256
import json
import struct

import pytest
import torch

from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedLearningCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession,CIRCUIT,TRACE_FIELDS,canonical,fingerprint,
    tensor_id,native_id,initial_native,checked_record,trace_payload_id,
)
from core.execution.receipt_bound_weight_lineage import (
    TrainEpisode,WeightExport,terminal_candidate,export_terminal_weights,
    derive_next_train_config,open_next_train,FrozenEvalSpec,derive_frozen_config,
    EvalQuery,evaluation_observation_id,evaluation_request,FrozenEvaluator,
)
from test_receipt_bound_learning import fixture_config,ManufacturedActor
from test_receipt_bound_spiking_temporal import exact

SOURCE=sha256(b'manufactured-weight-lineage-unit-v1').hexdigest()
PLAN=sha256(b'manufactured-weight-lineage-boundary-plan-v1').hexdigest()


def independent_hash(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()


def initial_spec(kind='TRAIN_EPISODE',suffix=''):
    fixed=kind=='INITIAL_FIXED'
    return TrainEpisode(PLAN,'unit-initial' if fixed else 'unit-signed','unit-seed'+suffix,
        'A',0,None,'boundary-episode-0'+suffix,'boundary-authority','boundary-session-0'+suffix,
        'boundary-buffer','boundary-map-v1',4,0 if fixed else 3,kind)


class EpisodeActor(ManufacturedActor):
    """Independent preauthorized scope/genesis; one opening in this fixture."""
    def __init__(self,c,spec,mode):
        super().__init__(c,mode)
        allowed={'schema':'receipt-bound-synthetic-v1','authority':spec.authority_id,
                 'session':spec.session_id,'source':spec.source_id,'mapping':spec.mapping_version,
                 'provenance':self.c.provenance_fingerprint,'config':self.c.fingerprint(),
                 'window':spec.window_steps,'dtype':'float32','device':'cpu','batch':1}
        self.scope=independent_hash(allowed)
        initial=initial_native(self.c); self.genesis=native_id(initial,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':initial}
        self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,
                                                spec.window_steps,self.genesis)
        self.opened=False

    def open(self,scope,anchor,genesis):
        if self.opened:
            raise ValueError('episode open already consumed')
        result=super().open(scope,anchor,genesis)
        self.opened=True
        return result


class BoundaryAuthority:
    """Test-only synchronous authority with its own canonical actor record.

    It never trusts candidate-supplied rehashes: recompute pure inspection
    from the preauthorized plan/config and actual actor-owned record.
    Nothing here is a durable external service or real task authority.
    """
    def __init__(self,c,spec,actor):
        self.c=deepcopy(c); self.spec=spec; self.actor=actor
        self.terminal_token=object(); self.closed=None; self.close_calls=0
        self.next_token=object(); self.next_spec=None; self.next_actor=None; self.next_calls=0
        self.evaluations={}; self.admit_calls=0; self.complete_calls=0
        self.completed=[]; self.lost_completion=False

    def close_train(self,token,proposal):
        self.close_calls+=1
        if (token is not self.terminal_token or token is None or self.closed is not None
                or self.actor.status!='IDLE' or self.actor.admission is not None
                or self.actor.grant is not None or len(self.actor.record['ledger'])!=self.spec.expected_windows):
            return False
        expected=terminal_candidate(self.c,self.spec,self.actor.anchor,deepcopy(self.actor.record))
        if proposal!=expected:
            return False
        # External actor owns its own lifecycle and atomically closes
        # admission/open before returning the authoritative record.
        # This does not patch ReceiptBoundLearningSession internals.
        self.terminal_token=None; self.actor.status='CLOSED_LINEAGE'; self.closed=expected
        return self.actor.anchor,deepcopy(self.actor.record)

    def allow_next(self,episode):
        assert self.closed is not None and self.actor.status=='CLOSED_LINEAGE'
        self.next_spec=episode

    def authorize_next_train(self,token,seal,proposal):
        self.next_calls+=1
        if (token is not self.next_token or token is None or seal!=self.closed
                or self.next_spec is None or self.next_actor is not None):
            return False
        # Independently derive using authority's original config/seal,
        # not a caller-modified config, weights or genesis.
        c,expected=derive_next_train_config(self.closed,self.c,self.next_spec)
        if expected!=proposal:
            return False
        self.next_token=None
        self.next_actor=EpisodeActor(c,self.next_spec,None)
        return self.next_actor

    def allow_evaluation(self,spec,queries):
        assert self.closed is not None and self.actor.status=='CLOSED_LINEAGE'
        assert spec.eval_id not in self.evaluations
        _,descriptor=derive_frozen_config(self.closed,self.c,spec)
        requests={q.case_id:evaluation_request(descriptor,q) for q in queries}
        assert len(requests)==len(queries)<=spec.max_cases
        # Independently locked case IDs and exact input-only request digests.
        tokens={name:object() for name in requests}
        self.evaluations[spec.eval_id]=dict(descriptor=descriptor,requests=requests,tokens=tokens,
            active=None,steps=0,done={})
        return tokens,descriptor

    def admit_eval(self,token,seal,descriptor,request):
        self.admit_calls+=1
        a=self.evaluations.get(descriptor.spec.eval_id)
        if (a is None or seal!=self.closed or descriptor!=a['descriptor']
                or request.query.role!='EVAL_ONLY' or request.query.case_id not in a['requests']):
            return False
        name=request.query.case_id
        if (request!=a['requests'][name] or token is None or token is not a['tokens'].get(name)
                or a['active'] is not None or name in a['done']
                or a['steps']+request.query.steps>descriptor.spec.max_total_steps):
            return False
        a['tokens'][name]=None; a['active']=request; a['steps']+=request.query.steps
        return True

    def complete_eval(self,request,receipt):
        self.complete_calls+=1
        active=[a for a in self.evaluations.values() if a['active']==request]
        if len(active)!=1:
            return False
        a=active[0]; payload=asdict(receipt); digest=payload.pop('digest')
        if (set(payload)!={'request_digest','descriptor_digest','trace_digest','fixed_state_digest','steps'}
                or receipt.request_digest!=request.digest
                or receipt.descriptor_digest!=a['descriptor'].digest or receipt.steps!=request.query.steps
                or digest!=independent_hash({'schema':'frozen-eval-receipt-v1',**payload})):
            return False
        a['active']=None; a['done'][request.query.case_id]=receipt
        self.completed.append(receipt)
        if self.lost_completion:
            raise RuntimeError('evaluation completion acknowledgment lost')
        return True


def train_fixture(monkeypatch,kind='TRAIN_EPISODE',suffix=''):
    c=replace(fixture_config(),provenance_fingerprint=SOURCE)
    spec=initial_spec(kind,suffix); a=EpisodeActor(c,spec,None if kind=='INITIAL_FIXED' else 1.)
    l=ReceiptBoundLearningSession(c,synthetic_source_sha256=SOURCE,authority_id=spec.authority_id,
        session_id=spec.session_id,source_id=spec.source_id,mapping_version=spec.mapping_version,
        window_steps=spec.window_steps,actor=a)
    calls=[]; real=PreparedLearningCircuit.simulate
    def counted(instance,*args,**kwargs):
        calls.append(1)
        return real(instance,*args,**kwargs)
    monkeypatch.setattr(PreparedLearningCircuit,'simulate',counted)
    for _ in range(spec.expected_windows):
        i,e,o,t=a.apply()
        h=l.propose(i,e,o,admission_token=t)
        g=a.authorize(l.staged_record(h))
        l.commit(g,h)
    assert len(calls)==spec.expected_windows==a.claims==a.commit_attempts
    auth=BoundaryAuthority(c,spec,a)
    return c,spec,a,l,auth,calls


def closed_fixture(monkeypatch,kind='TRAIN_EPISODE',suffix=''):
    c,spec,a,l,auth,calls=train_fixture(monkeypatch,kind,suffix)
    seal=export_terminal_weights(l,c,spec,authority=auth,terminal_token=auth.terminal_token)
    assert seal==auth.closed and a.status=='CLOSED_LINEAGE'
    return c,spec,a,l,auth,calls,seal


def planned_next(spec,seal):
    return replace(spec,stage='B',ordinal=1,prior_export=seal.digest,
                   session_id='boundary-session-1',task_id='boundary-episode-1')


def old_refused_offer(l,c):
    # Deliberately unauthorized next input, never an applied task or
    # approved observation. The *closed* actor must refuse even if
    # this locally structured envelope satisfies receipt preflight.
    anchor,record=l.snapshot(); n=len(record['ledger'])
    p=record['ledger'][-1]['experience']
    i=torch.zeros(4,1,3,dtype=torch.float32)
    digest='a'*64
    e=dict(schema='experience-v1',scope=l.scope,role='TRAIN',seq=n,step=n*4,
           native=native_id(record['native'],c,n*4),id='closed-refused-exp',
           action='closed-refused-act',requested=digest,applied=digest,
           ack='closed-refused-ack',ack_ns=p['observed_ns']+1,
           observation='closed-refused-obs',observed_ns=p['observed_ns']+2,
           observation_sha=digest,current=tensor_id(i,(4,1,3),torch.float32))
    return i,e


def test_actual_terminal_export_next_fresh_train_genesis_and_retirement(monkeypatch):
    c,spec,a,l,auth,calls,seal=closed_fixture(monkeypatch)
    before=l.snapshot()
    assert type(seal.weights) is bytes and type(seal.metadata) is bytes
    weights=before[1]['native'][CIRCUIT]['plasticity']['weights_nS']
    assert seal.weights==weights.numpy().tobytes(order='C')
    assert seal.weights!=c.connectivity.weights_nS.numpy().tobytes(order='C')  # actual local learning
    assert len(calls)==3 and auth.close_calls==1 and a.status=='CLOSED_LINEAGE'
    # Even a syntactically valid next offer cannot numerically reopen
    # the independently closed old actor scope.
    i,e=old_refused_offer(l,c)
    with pytest.raises(ValueError,match='admission refused before simulate'):
        l.propose(i,e,admission_token=object())
    assert len(calls)==3 and exact(l.snapshot(),before) and a.claims==3

    ns=planned_next(spec,seal); auth.allow_next(ns)
    with pytest.raises(ValueError,match='next lineage mismatch'):
        derive_next_train_config(seal,c,replace(ns,ordinal=2))
    assert auth.next_calls==0
    token=auth.next_token
    fresh=open_next_train(seal,c,ns,authority=auth,next_token=token)
    anchor,record=fresh.learner.snapshot()
    assert anchor==fresh.proposal.genesis and record['ledger']==[]
    assert fresh.configuration.connectivity.weights_nS.numpy().tobytes(order='C')==seal.weights
    assert fresh.configuration.provenance_fingerprint!=c.provenance_fingerprint
    assert exact(record['native'],initial_native(fresh.configuration))  # no dynamics/trace carry
    assert len(calls)==3 and auth.next_actor.opened and auth.next_calls==1
    with pytest.raises(ValueError,match='next TRAIN grant not confirmed'):
        open_next_train(seal,c,ns,authority=auth,next_token=token)
    assert len(calls)==3 and exact(l.snapshot(),before)


def test_locally_rehashed_weight_export_not_actor_authority(monkeypatch):
    c,spec,a,l,auth,calls,seal=closed_fixture(monkeypatch)
    ns=planned_next(spec,seal); auth.allow_next(ns)
    m=json.loads(seal.metadata)
    count=c.connectivity.edge_count
    w=torch.tensor(struct.unpack('<'+str(count)+'f',seal.weights),dtype=torch.float32).reshape(1,count)
    w[0,0]=.25 if float(w[0,0].item())!=.25 else .375
    raw=w.numpy().tobytes(order='C')
    m['weight_tensor']=tensor_id(w,(1,count),torch.float32)
    m['weight_raw_sha']=sha256(raw).hexdigest()
    blob=canonical(m)
    forged=WeightExport(seal.episode,blob,raw,sha256(blob).hexdigest())
    assert forged!=seal
    # Rehashing can make a locally self-consistent new config proposal;
    # the independent actor has not authorized it. Prior export pointer
    # is changed to match the forged digest, but preallowed plan remains
    # the original next episode.
    forged_ns=replace(ns,prior_export=forged.digest)
    _,proposal=derive_next_train_config(forged,c,forged_ns)
    assert proposal.previous_export==forged.digest
    with pytest.raises(ValueError,match='next TRAIN grant not confirmed'):
        open_next_train(forged,c,forged_ns,authority=auth,next_token=auth.next_token)
    assert auth.next_actor is None and auth.next_calls==1 and len(calls)==3
    # Independently approved real frozen case cannot be used with the
    # locally rehashed export, even though derivation is consistent.
    spec_eval,queries,currents=query_fixture(c,seal,'forged-eval',('case-0',))
    tokens,_=auth.allow_evaluation(spec_eval,queries); fixed_calls=spy_fixed(monkeypatch)
    forged_eval=FrozenEvaluator(forged,c,replace(spec_eval,export_digest=forged.digest),authority=auth)
    with pytest.raises(ValueError,match='admission not confirmed'):
        forged_eval.run_case(queries[0],currents['case-0'],evaluation_token=tokens['case-0'])
    assert auth.admit_calls==1 and not fixed_calls and forged_eval.phase=='TERMINAL'
    assert exact(l.snapshot(),(a.anchor,a.record))


def test_initial_fixed_terminal_kind_and_wrong_closure_token(monkeypatch):
    # Explicitly untrained baseline genesis; never claimed as learning.
    c,spec,a,l,auth,calls=train_fixture(monkeypatch,'INITIAL_FIXED')
    prior=l.snapshot()
    with pytest.raises(ValueError,match='terminal closure not confirmed'):
        export_terminal_weights(l,c,spec,authority=auth,terminal_token=object())
    assert auth.closed is None and a.status=='IDLE' and exact(l.snapshot(),prior) and not calls
    # Independent fresh baseline scope (no retry of failed authority).
    c2,sp2,a2,l2,au2,ca2,seal=closed_fixture(monkeypatch,'INITIAL_FIXED','-other')
    assert seal.weights==c2.connectivity.weights_nS.numpy().tobytes(order='C') and not ca2
    nxt=replace(planned_next(sp2,seal),kind='TRAIN_EPISODE',expected_windows=3)
    with pytest.raises(ValueError,match='next lineage mismatch'):
        derive_next_train_config(seal,c2,nxt)
    assert au2.next_calls==0 and not ca2


def query_fixture(c,seal,eval_id,names,profile='fixed',cut_edges=()):
    currents={name:torch.tensor([[[0.,0.,0.]],[[0.,0.,120.]],
                               [[0.,0.,0.]],[[0.,0.,0.]]],dtype=torch.float32) for name in names}
    # Evaluator-side input manifest; this is a manufactured boundary
    # control, NOT a future task/held example or label manifest.
    entries=[{'case':name,'id':tensor_id(currents[name],(4,1,3),torch.float32),
              'steps':4,'query_step':1} for name in names]
    spec=FrozenEvalSpec(seal.episode.plan_sha,eval_id,'unit-frozen',seal.episode.seed,
        seal.episode.stage,seal.digest,independent_hash(entries),
        sha256(b'boundary-readout-none').hexdigest(),len(names),4,len(names)*4,profile,cut_edges)
    queries=[]
    for row in entries:
        q=EvalQuery('EVAL_ONLY',row['case'],
                    evaluation_observation_id(spec,row['case'],row['id'],row['steps'],row['query_step']),
                    row['id'],row['steps'],row['query_step'])
        queries.append(q)
    return spec,queries,currents


def spy_fixed(monkeypatch):
    calls=[]; actual=PreparedFixedCircuit.simulate
    def counted(instance,current,**kwargs):
        assert kwargs=={'initial_state':None}  # no modulator or learned continuation
        calls.append(1)
        return actual(instance,current,**kwargs)
    monkeypatch.setattr(PreparedFixedCircuit,'simulate',counted)
    return calls


def test_frozen_evaluation_uses_normal_fixed_trace_and_fresh_state_no_training_mutation(monkeypatch):
    c,sp,a,l,auth,training,seal=closed_fixture(monkeypatch)
    before=l.snapshot()
    spec,queries,currents=query_fixture(c,seal,'fixed-eval',('case-0','case-1'))
    config,descriptor=derive_frozen_config(seal,c,spec)
    assert config.plasticity_parameters is None and config.excitatory_budget_nS is None
    assert config.connectivity.weights_nS.numpy().tobytes(order='C')==seal.weights
    # Explicit authorized ablation derivation, not learning or modifying
    # canonical weights. Test the edge selection alone; no eval run here.
    cut_spec=replace(spec,eval_id='fixed-cut',profile='recurrence-cut',cut_edges=(0,))
    cut,cd=derive_frozen_config(seal,c,cut_spec)
    expected=config.connectivity.weights_nS.clone(); expected[0]=0.
    assert exact(cut.connectivity.weights_nS,expected) and cd.digest!=descriptor.digest
    assert config.connectivity.weights_nS.numpy().tobytes(order='C')==seal.weights
    with pytest.raises(ValueError,match='frozen ablation polarity'):
        derive_frozen_config(seal,c,replace(cut_spec,cut_edges=(2,)))
    tokens,expected_descriptor=auth.allow_evaluation(spec,queries)
    ev=FrozenEvaluator(seal,c,spec,authority=auth)
    assert ev.descriptor==expected_descriptor and ev.phase=='IDLE'
    calls=spy_fixed(monkeypatch)
    first_token=tokens['case-0']
    assert first_token is not None
    first=ev.run_case(queries[0],currents['case-0'],evaluation_token=first_token)
    assert tokens['case-0'] is None
    assert first.receipt.trace_digest==trace_payload_id(first.trace,4,3)
    pristine={k:v.clone() for k,v in first.trace.items()}
    first.trace['voltage_mV'][0,0,0]+=1.  # returned caller-owned copy only
    assert trace_payload_id(first.trace,4,3)!=first.receipt.trace_digest
    second=ev.run_case(queries[1],currents['case-1'],evaluation_token=tokens['case-1'])
    assert exact(second.trace,pristine)  # fresh fixed genesis even after first output edit
    assert first.receipt.fixed_state_digest==second.receipt.fixed_state_digest
    assert first.receipt.trace_digest==second.receipt.trace_digest
    assert len(calls)==auth.admit_calls==auth.complete_calls==2 and len(training)==3
    assert exact(l.snapshot(),before) and exact((a.anchor,a.record),before)
    # No label, action response, score, eligibility or learned state is
    # exposed by a frozen query receipt; evaluation owner scores outside.
    assert set(asdict(second.receipt))=={'request_digest','descriptor_digest','trace_digest',
                                       'fixed_state_digest','steps','digest'}
    with pytest.raises(ValueError,match='frozen case replay or budget'):
        ev.run_case(queries[0],currents['case-0'],evaluation_token=first_token)
    assert ev.phase=='TERMINAL' and len(calls)==auth.admit_calls==auth.complete_calls==2 and len(training)==3
    assert tokens['case-0'] is None and len(auth.completed)==2
    assert exact(l.snapshot(),before) and exact((a.anchor,a.record),before)


def test_wrong_role_observation_or_unauthorized_eval_refuse_before_simulation(monkeypatch):
    c,sp,a,l,auth,training,seal=closed_fixture(monkeypatch,'INITIAL_FIXED')
    before=l.snapshot(); calls=spy_fixed(monkeypatch)
    spec,queries,currents=query_fixture(c,seal,'wrong-role',('case-0',))
    tokens,_=auth.allow_evaluation(spec,queries); ev=FrozenEvaluator(seal,c,spec,authority=auth)
    with pytest.raises(ValueError,match='evaluation input-only query'):
        ev.run_case(replace(queries[0],role='TRAIN'),currents['case-0'],evaluation_token=tokens['case-0'])
    assert ev.phase=='TERMINAL' and auth.admit_calls==0 and not calls and not training

    # New independently declared scope/manifest, not a retry. A digest
    # over arbitrary input metadata is not the input-only observation.
    spec2,qs2,cs2=query_fixture(c,seal,'wrong-observation',('case-1',))
    ts2,_=auth.allow_evaluation(spec2,qs2); ev2=FrozenEvaluator(seal,c,spec2,authority=auth)
    with pytest.raises(ValueError,match='observation digest'):
        ev2.run_case(replace(qs2[0],observation_digest='a'*64),cs2['case-1'],evaluation_token=ts2['case-1'])
    assert ev2.phase=='TERMINAL' and auth.admit_calls==0 and not calls
    spec3,qs3,cs3=query_fixture(c,seal,'wrong-current',('case-2',))
    ts3,_=auth.allow_evaluation(spec3,qs3); ev3=FrozenEvaluator(seal,c,spec3,authority=auth)
    altered=cs3['case-2'].clone(); altered[1,0,2]+=1.
    with pytest.raises(ValueError,match='evaluation current identity'):
        ev3.run_case(qs3[0],altered,evaluation_token=ts3['case-2'])
    assert ev3.phase=='TERMINAL' and auth.admit_calls==0 and not calls

    spec4,qs4,cs4=query_fixture(c,seal,'wrong-token',('case-3',))
    auth.allow_evaluation(spec4,qs4); ev4=FrozenEvaluator(seal,c,spec4,authority=auth)
    with pytest.raises(ValueError,match='admission not confirmed'):
        ev4.run_case(qs4[0],cs4['case-3'],evaluation_token=object())
    assert ev4.phase=='TERMINAL' and auth.admit_calls==1 and not calls and not training
    assert exact(l.snapshot(),before) and not auth.completed


def test_lost_fixed_completion_no_trace_publication_or_replay(monkeypatch):
    c,sp,a,l,auth,training,seal=closed_fixture(monkeypatch,'INITIAL_FIXED')
    before=l.snapshot(); calls=spy_fixed(monkeypatch)
    spec,queries,currents=query_fixture(c,seal,'lost-completion',('case-0',))
    tokens,_=auth.allow_evaluation(spec,queries)
    ev=FrozenEvaluator(seal,c,spec,authority=auth)
    auth.lost_completion=True
    with pytest.raises(RuntimeError,match='completion acknowledgment lost'):
        ev.run_case(queries[0],currents['case-0'],evaluation_token=tokens['case-0'])
    assert ev.phase=='TERMINAL' and auth.admit_calls==auth.complete_calls==len(calls)==1
    assert len(auth.completed)==1 and not training
    with pytest.raises(ValueError,match='not idle'):
        ev.run_case(queries[0],currents['case-0'],evaluation_token=tokens['case-0'])
    assert len(calls)==1 and exact(l.snapshot(),before) and exact((a.anchor,a.record),before)


def test_lost_train_closure_ack_produces_no_export(monkeypatch):
    c,sp,a,l,auth,training=train_fixture(monkeypatch,'INITIAL_FIXED','-lost')
    before=l.snapshot()
    real=auth.close_train
    def lost(*args,**kwargs):
        result=real(*args,**kwargs)
        assert type(result) is tuple
        raise RuntimeError('terminal closure acknowledgment lost')
    monkeypatch.setattr(auth,'close_train',lost)
    with pytest.raises(RuntimeError,match='closure acknowledgment lost'):
        export_terminal_weights(l,c,sp,authority=auth,terminal_token=auth.terminal_token)
    assert auth.closed is not None and auth.terminal_token is None and a.status=='CLOSED_LINEAGE'
    assert auth.close_calls==1 and exact(l.snapshot(),before) and not training


def test_outstanding_native_stage_cannot_be_terminal_exported(monkeypatch):
    c=replace(fixture_config(),provenance_fingerprint=SOURCE)
    sp=initial_spec('TRAIN_EPISODE','-pending')
    a=EpisodeActor(c,sp,1.)
    l=ReceiptBoundLearningSession(c,synthetic_source_sha256=SOURCE,authority_id=sp.authority_id,
        session_id=sp.session_id,source_id=sp.source_id,mapping_version=sp.mapping_version,
        window_steps=sp.window_steps,actor=a)
    auth=BoundaryAuthority(c,sp,a)
    i,e,o,t=a.apply(); h=l.propose(i,e,o,admission_token=t)
    assert a.status=='CLAIMED' and l.staged_record(h)['ledger'][-1]['experience']==e
    with pytest.raises(ValueError,match='pending grant'):
        export_terminal_weights(l,c,sp,authority=auth,terminal_token=auth.terminal_token)
    assert auth.close_calls==0 and auth.closed is None and a.commit_attempts==a.abort_calls==0
    # Outstanding stage remains uncommitted; no fabricated abort or
    # commit merely to complete the unit test.
