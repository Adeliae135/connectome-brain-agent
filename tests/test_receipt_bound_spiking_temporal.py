"""Unexecuted engineering-only native recurrent temporal witness.

No held data, optimizer, gradient training, live sensors/action or benchmark.
"""
from copy import deepcopy
from dataclasses import fields,is_dataclass,replace
from hashlib import sha256
import json
import struct

import pytest
import torch

from main_agent import FullConnectomeAGIAgent
from core.cognition.brain_model import HemisphericDualCortex,NeuromodulatorAndMetabolism
from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.cognition.volume_transmission import VolumeTransmissionField
from core.dynamics.adaptive_dynamics import AdExParameters,ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession,CIRCUIT,TRACE_FIELDS,canonical,fingerprint,
    tensor_id,native_id,initial_native,checked_record,trace_payload_id,
)
from perception.receipt_bound_spiking_temporal import TemporalContract,commit_temporal_window
from test_receipt_bound_learning import ManufacturedActor

SOURCE=sha256(b'manufactured-native-temporal-recurrence-pilot-v1').hexdigest()
AUTHORITY='manufactured-temporal-actor'
SOURCE_ID='manufactured-temporal-buffer'
MAPPING='receipt-temporal-recurrent-v1'


def graph_config(cut=False):
    # Ordered excitatory recurrent loops and feedforward inhibition.
    # The context-to-relay-to-context loop delays sum to eight steps.
    # Node 7 is externally driven, has no recurrence, and sends only
    # inhibitory edges to output cells. Output cells never receive
    # external current, and the shared cue has no context label.
    names=('context-a','context-b','relay-a','relay-b','cue','output-a','output-b','inhibitory')
    neurons=HeterogeneousAdExConfiguration(names,tuple(
        AdExParameters(capacitance_pF=10.,exponential_threshold_mV=0.) for _ in names))
    graph=SparseConnectivity(
        torch.tensor([0,1,2,3,0,1,4,4,7,7],dtype=torch.int64),
        torch.tensor([2,3,0,1,5,6,5,6,5,6],dtype=torch.int64),
        torch.tensor([100.,100.,0. if cut else 100.,0. if cut else 100.,
                      30.,30.,30.,30.,2.,2.],dtype=torch.float32),
        torch.tensor([False]*8+[True,True],dtype=torch.bool),8,8)
    return HeterogeneousCircuitConfiguration(
        neurons,graph,(1,1,7,7,1,1,1,1,2,2),.2,substeps=1,
        conductance=ConductanceSynapseParameters(excitatory_decay_ms=.1,inhibitory_decay_ms=.1),
        provenance_fingerprint=SOURCE,
        plasticity_parameters=ThreeFactorSTDPParameters(
            a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,weight_max=200.))


def independent_hash(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),
                             ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()


def exact(a,b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.dtype!=b.dtype or a.shape!=b.shape:
            return False
        if a.dtype==torch.float32:
            return torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
        return torch.equal(a,b)
    if is_dataclass(a) and is_dataclass(b):
        return type(a) is type(b) and all(exact(getattr(a,x.name),getattr(b,x.name)) for x in fields(a))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return type(a) is type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


# Independent literal stimulus positions (not generated from actor commands).
def literal_current(context,cue=True):
    current=torch.zeros(28,1,8,dtype=torch.float32)
    if context=='a':
        current[0,0,0]=5000.
    if context=='b':
        current[0,0,1]=5000.
    if cue:
        current[8,0,4]=5000.; current[24,0,4]=5000.
    current[8,0,7]=5000.; current[24,0,7]=5000.
    return current


LITERALS={
    'a':('f7820ec26d73e02a878e9f1d6b406d5c705ac00f091824c5280ab8bf3c2a94f7',
                  '15fb975341b63b0246b1f547ab4d66530026cb0d7782438525ba038fb2e337aa'),
    'b':('16c47487b1e882776b27f856734f2c590585f939589a72961b8aec8c8211ebb6',
                  'e60753017fb8f890b28e3857d905161da42880dcb9949d35602b490de83dd4d4'),
    'cue_only':('bf8bd73e56931844e91f0739c9d46d0a2a05a2826450b79e8745d49cfb7363b2',
                  'c8a973f251671eb1202a197e5ff62bdbe0098df4e45621d78001d1e645af6305'),
    'context_only':('863b26b49739acedee88291799b6107e80c8d44372c34fa48101fc0f88109fda',
                  '2ac748ca3e234f79b4d0a179c19f080e07b3a0c7ffefc398492d1e24461b9b25'),
}


class TemporalActor(ManufacturedActor):
    """Independent manufactured buffer and sealed receipt, no live reward."""
    def __init__(self,c,session,context,cue,mode):
        super().__init__(c,mode)
        self.context=context
        self.cue=cue
        # Allowed identity and genesis computed independently before open.
        allowed={'schema':'receipt-bound-synthetic-v1','authority':AUTHORITY,
                 'session':session,'source':SOURCE_ID,'mapping':MAPPING,
                 'provenance':SOURCE,'config':self.c.fingerprint(),
                 'window':4,'dtype':'float32','device':'cpu','batch':1}
        self.scope=independent_hash(allowed)
        initial=initial_native(self.c); self.genesis=native_id(initial,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':initial}
        self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,4,self.genesis)

    def apply(self):
        assert self.status=='IDLE' and self.admission is None and self.record is not None
        n=len(self.record['ledger'])
        assert 0<=n<7
        # Actor actually applies the independent external command into
        # a manufactured observation buffer. None is a valid empty
        # command only when a real observation is still recorded.
        targets=[]
        if n==0 and self.context is not None:
            targets.append(0 if self.context=='a' else 1)
        if n in (2,6):
            if self.cue:
                targets.append(4)
            targets.append(7)
        command=canonical(targets); applied=[]
        current=torch.zeros(4,1,8,dtype=torch.float32)
        for target in targets:
            current[0,0,target]=5000.
            applied.append(target)
        cd=tensor_id(current,(4,1,8),torch.float32)
        observed_ns=10*n+2
        obs=independent_hash({'schema':'temporal-buffer-v1','source':SOURCE_ID,
                              'scope':self.scope,'sequence':n,'observed_ns':observed_ns,
                              'applied':applied,'current':cd})
        e=dict(schema='experience-v1',scope=self.scope,role='TRAIN',seq=n,step=n*4,
               native=native_id(self.record['native'],self.c,n*4),
               id=f'temporal-exp-{n}',action=f'temporal-act-{n}',
               requested=sha256(command).hexdigest(),applied=sha256(canonical(applied)).hexdigest(),
               ack=f'temporal-ack-{n}',ack_ns=10*n+1,observation=f'temporal-obs-{n}',
               observed_ns=observed_ns,observation_sha=obs,current=cd)
        o=None
        if n==3 and self.mode is not None:
            p=self.record['ledger'][-1]['experience']
            # Preregistered signed intervention bound to the previous
            # actual manufactured cue observation (t8..11); not a score
            # inferred from the model, nor real-world task success.
            assert p['seq']==2
            o=dict(schema='outcome-v1',scope=self.scope,role='TRAIN',
                   id='temporal-outcome-2',prior_experience=independent_hash(p),
                   prior_action=p['action'],prior_observation_sha=p['observation_sha'],
                   issued_ns=observed_ns+1,target_experience=independent_hash(e),
                   value_bits=struct.pack('<f',self.mode).hex())
        assert e['requested']==e['applied']
        self.request=independent_hash({'schema':'admission-v1','anchor':self.anchor,
                                       'experience':e,'outcome':o,'current':cd})
        self.admission=object()
        return current,e,o,self.admission


def new_arm(label,context='a',cue=True,mode=None,cut=False):
    c=graph_config(cut=cut)
    session='temporal-'+label
    a=TemporalActor(c,session,context,cue,mode)
    l=ReceiptBoundLearningSession(c,synthetic_source_sha256=SOURCE,
        authority_id=AUTHORITY,session_id=session,source_id=SOURCE_ID,
        mapping_version=MAPPING,window_steps=4,actor=a)
    contract=TemporalContract(AUTHORITY,session,SOURCE_ID,SOURCE,c.fingerprint())
    return c,a,l,contract


def arm(label,monkeypatch,*,context='a',cue=True,mode=None,cut=False):
    c,a,l,contract=new_arm(label,context,cue,mode,cut)
    calls=[]; real=l._sim.simulate
    def counted(*args,**kw):
        calls.append(1)
        return real(*args,**kw)
    monkeypatch.setattr(l._sim,'simulate',counted)
    inputs=[]; results=[]; records=[]
    for seq in range(7):
        i,e,o,t=a.apply()
        assert l.describe_offer(i,e,o)==a.request
        h=l.propose(i,e,o,admission_token=t)
        g=a.authorize(l.staged_record(h))
        read=commit_temporal_window(l,contract=contract,candidate_digest=h,grant=g,
            sequence=seq,experience_digest=independent_hash(e),current_digest=e['current'])
        anchor,record=l.snapshot()
        assert anchor==read.native_anchor==h and read.logical_step==(seq+1)*4
        assert read.trace_digest==record['ledger'][-1]['trace']
        inputs.append(i); results.append(read); records.append(record)
    assert len(calls)==a.claims==a.commit_attempts==7 and a.abort_calls==0
    joined=torch.cat(inputs)
    identity_name=('cue_only' if context is None else ('context_only' if not cue else context))
    raw,ident=LITERALS[identity_name]
    assert sha256(joined.numpy().tobytes(order='C')).hexdigest()==raw
    assert tensor_id(joined,(28,1,8),torch.float32)==ident
    assert exact(joined,literal_current(context,cue))
    trace={name:torch.cat([r.trace[name] for r in results]) for name in TRACE_FIELDS}
    return dict(config=c,current=joined,read=results,records=records,trace=trace,learner=l)


def weights(case,n):
    return case['records'][n]['native'][CIRCUIT]['plasticity']['weights_nS']


def prior_eligibility(case,n):
    return case['records'][n]['native'][CIRCUIT]['plasticity']['eligibility']


@torch.no_grad()
def downstream(agent,features):
    # Exact real downstream ANN components only. No SSM, no ANN sensory
    # projection, no live policy; every comparison starts same state.
    eg,fg,_=agent.modulator(features)
    initial=agent.cortex.initial_state(1,device=features.device,dtype=features.dtype)
    output,state=agent.cortex(features,surprise=1.,focus_gain=fg,explore_gain=eg,
                              state=initial,update_state=True,return_state=True)
    return state,agent.volume_field(output)


def observed_windows(case):
    # Identical external information for a separate unchanged ANN SSM
    # baseline: binary observed command presence per input lane/window.
    # No native trace, target label or reward enters this ANN baseline.
    i=case['current'].reshape(7,4,8)
    return (i[:,:,[0,1,4,7]]>0.).any(dim=1).to(torch.float32).unsqueeze(0)


def test_native_recurrence_and_local_reward_causally_replace_temporal_computation(monkeypatch):
    # Tiny manufactured engineering comparison, no held role or tuning.
    cases={
        'absent':arm('a-absent',monkeypatch),
        'zero':arm('a-zero',monkeypatch,mode=0.),
        'positive':arm('a-pos',monkeypatch,mode=1.),
        'wrong':arm('a-neg',monkeypatch,mode=-1.),
        'b':arm('b-zero',monkeypatch,context='b',mode=0.),
        'cut':arm('a-cut',monkeypatch,mode=0.,cut=True),
        'cue':arm('cue-only',monkeypatch,context=None,mode=0.),
        'context':arm('context-only',monkeypatch,cue=False,mode=0.),
    }
    z=cases['zero']; pos=cases['positive']; neg=cases['wrong']; other=cases['b']
    for label in ('absent','positive','wrong','b','cut'):
        assert exact(z['current'][4:],cases[label]['current'][4:])
    assert exact(z['current'],cases['cut']['current'])
    assert not bool(z['current'][:,:,[2,3,5,6]].any())  # never drive relays or outputs
    # Genuine endogenous context return and later cue-dependent output.
    for case,ctx,relay,out,other_out in ((z,0,2,5,6),(other,1,3,6,5)):
        sp=case['trace']['spikes']
        assert bool(sp[0,0,ctx]) and bool(sp[1,0,relay])
        for t in (8,16,24):
            assert not bool(case['current'][t,0,ctx]) and bool(sp[t,0,ctx])
            assert bool(sp[t+1,0,relay])
        for t in (9,25):
            assert bool(sp[t,0,out]) and not bool(sp[t,0,other_out])
        # The external inhibitory node really emits at the two cue
        # windows. Its actual inhibitory currents arrive at t10/t26,
        # AFTER t9/t25 readout. This does not establish recurrent
        # inhibitory feedback or a causal readout benefit.
        assert bool(sp[[8,24],0,7].all())
        inhibitory=case['trace']['inhibitory_current_pA'][[10,26],0,5:7]
        assert bool(torch.isfinite(inhibitory).all()) and bool((inhibitory!=0.).all())
        assert not bool(sp[1,0,5:7].any()) and not bool(sp[17,0,5:7].any())
        assert bool(sp.any()) and not bool(sp.all(dim=2).any())
    # The same later cue without recurrence or the earlier context must
    # not elicit the selected output; context alone is insufficient.
    for label in ('cut','cue','context'):
        trace=cases[label]['trace']['spikes']
        assert not bool(trace[[9,25],0,5:7].any())
    assert not bool(cases['cut']['trace']['spikes'][[8,16,24],0,0:2].any())
    assert bool(cases['context']['trace']['spikes'][[8,16,24],0,0].all())

    # At t11 genuinely accumulated signed eligibility, not manually
    # seeded. Feedback 2->0 has prior post(t0)/arrival(t8) LTD;
    # context->output has prior arrival(t1)/post(t9) LTP.
    for case in (z,pos,neg):
        assert prior_eligibility(case,2)[0,2]<0.
        assert prior_eligibility(case,2)[0,4]>0.
    assert weights(pos,3)[0,2]<weights(z,3)[0,2]<weights(neg,3)[0,2]
    assert weights(pos,3)[0,4]>weights(z,3)[0,4]>weights(neg,3)[0,4]
    for label,case in cases.items():
        assert exact(weights(case,6)[0,8:],case['config'].connectivity.weights_nS[8:])
        assert all(x['outcome'] is None for x in case['records'][-1]['ledger'] if x['experience']['seq']!=3)
        o=case['records'][-1]['ledger'][3]['outcome']
        if label=='absent':
            assert o is None
        else:
            expected={'positive':1.,'wrong':-1.}.get(label,0.)
            assert o['value_bits']==struct.pack('<f',expected).hex()
    assert exact(weights(z,6),z['config'].connectivity.weights_nS.unsqueeze(0))
    assert exact(weights(cases['absent'],6),weights(z,6))
    assert exact(weights(cases['cut'],6),cases['cut']['config'].connectivity.weights_nS.unsqueeze(0))

    # Reward t12 AFTER emission t9; due t16 feedback must still use
    # its pre-update in-flight weights. t17 emitted feedback arrives
    # t24, first actual postreward feedback contrast at this loop.
    for name in TRACE_FIELDS:
        assert exact(pos['trace'][name][:17],z['trace'][name][:17])
        assert exact(neg['trace'][name][:17],z['trace'][name][:17])
        assert exact(cases['absent']['trace'][name],z['trace'][name])
    fb=lambda case: case['trace']['excitatory_current_pA'][24,0,0]
    assert fb(pos)<fb(z)<fb(neg)
    assert exact(pos['trace']['spikes'][24:26],z['trace']['spikes'][24:26])
    assert exact(neg['trace']['spikes'][24:26],z['trace']['spikes'][24:26])
    assert not exact(pos['read'][6].features,z['read'][6].features)
    assert not exact(neg['read'][6].features,z['read'][6].features)

    # Independent same-topology fixed numerical reference, only the
    # declared TRAIN current. No duplicated authority/receipt,
    # no held scoring or benchmark.
    fixed=PreparedFixedCircuit(replace(z['config'],plasticity_parameters=None)).simulate(literal_current('a'))
    for name in TRACE_FIELDS:
        assert exact(getattr(fixed,name),z['trace'][name])

    # Native readout actually replaces the ANN temporal calculation on
    # this explicit research path: no ANN SSM call or learned projection.
    # Compare the real downstream modules on identical fresh ANN state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20270101)
        agent=FullConnectomeAGIAgent.__new__(FullConnectomeAGIAgent)
        torch.nn.Module.__init__(agent)
        agent.oscillatory_ssm=MultiTimescaleOscillatorySSM(4)
        agent.modulator=NeuromodulatorAndMetabolism(4)
        agent.cortex=HemisphericDualCortex(4,4,torch.ones(4,4),torch.eye(4),top_k=1)
        agent.volume_field=VolumeTransmissionField(4)
        agent.eval()
    before=deepcopy(agent.state_dict())
    with monkeypatch.context() as guard:
        def forbidden(*args,**kwargs):
            raise AssertionError('ANN SSM entered native replacement path')
        guard.setattr(agent.oscillatory_ssm,'forward',forbidden)
        base_state,base_output=downstream(agent,z['read'][6].features)
        for case in (other,pos,neg):
            state,output=downstream(agent,case['read'][6].features)
            assert not exact(state,base_state) and not exact(output,base_output)
    assert exact(agent.state_dict(),before)

    # Separate unchanged/untrained actual ANN SSM baseline. This is
    # interface/chronology evidence, not an assertion of superiority.
    za=observed_windows(z); zb=observed_windows(other)
    assert exact(za[:,1:],zb[:,1:])
    with torch.no_grad():
        out_a,state_a=agent.oscillatory_ssm(za)
        out_b,state_b=agent.oscillatory_ssm(zb)
        reset_a,reset_state_a=agent.oscillatory_ssm(za[:,6:])
        reset_b,reset_state_b=agent.oscillatory_ssm(zb[:,6:])
    assert out_a.shape==out_b.shape==(1,7,4)
    assert state_a[2]==state_b[2]==7
    assert bool(torch.isfinite(out_a).all()) and bool(torch.isfinite(out_b).all())
    # A reset/memoryless invocation with identical later observation has
    # identical output/state, unlike the native context-specific cue.
    assert exact(reset_a,reset_b) and exact(reset_state_a,reset_state_b)
    assert reset_state_a[2]==1
    assert exact(agent.state_dict(),before)

    # Callers own mutable feature/trace copies, not immutable data.
    # Alter them after all comparisons and check fresh public canonical
    # native state/ledger. No numerical rerun or authority call needed.
    snapshot=z['learner'].snapshot()
    returned=z['read'][6]
    original_features=returned.features.clone()
    original_trace_digest=returned.trace_digest
    assert trace_payload_id(returned.trace,4,8)==original_trace_digest
    returned.features[0,0]+=1.
    returned.trace['excitatory_current_pA'][1,0,5]+=1.
    assert not exact(returned.features,original_features)
    assert trace_payload_id(returned.trace,4,8)!=original_trace_digest
    assert exact(z['learner'].snapshot(),snapshot)
    assert snapshot[1]['ledger'][-1]['trace']==original_trace_digest


def test_native_readout_requires_canonical_normal_commit_and_cannot_replay(monkeypatch):
    c,a,l,contract=new_arm('trace-failure')
    i,e,o,t=a.apply(); candidate=l.propose(i,e,o,admission_token=t)
    g=a.authorize(l.staged_record(candidate))
    real=l.commit; calls=[]
    def changed(*args,**kw):
        calls.append(1)
        trace=real(*args,**kw)
        trace['excitatory_current_pA'][1,0,5]+=1.
        return trace
    monkeypatch.setattr(l,'commit',changed)
    with pytest.raises(ValueError,match='canonical temporal trace mismatch'):
        commit_temporal_window(l,contract=contract,candidate_digest=candidate,grant=g,
            sequence=0,experience_digest=independent_hash(e),current_digest=e['current'])
    anchor,record=l.snapshot()
    assert anchor==candidate and len(record['ledger'])==1 and len(calls)==a.claims==1
    with pytest.raises(ValueError):
        commit_temporal_window(l,contract=contract,candidate_digest=candidate,grant=g,
            sequence=0,experience_digest=independent_hash(e),current_digest=e['current'])
    assert len(calls)==a.commit_attempts==1
