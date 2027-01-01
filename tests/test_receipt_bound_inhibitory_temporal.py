"""Unexecuted engineering-only endogenous inhibitory feedback witness.

Uses the exact #657 receipt learner and #659 temporal commit/readout.
No held tasks, live capture, optimizer, biological fit or benchmark.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import struct

import torch

from main_agent import FullConnectomeAGIAgent
from core.cognition.brain_model import HemisphericDualCortex,NeuromodulatorAndMetabolism
from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.cognition.volume_transmission import VolumeTransmissionField
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession,CIRCUIT,TRACE_FIELDS,canonical,
    tensor_id,native_id,initial_native,checked_record,
)
from perception.receipt_bound_spiking_temporal import MAPPING,TemporalContract,commit_temporal_window
from perception.receipt_bound_inhibitory_temporal import (
    SYNTHETIC_SOURCE_SHA256,manufactured_feedback_configuration,
)
from test_receipt_bound_learning import ManufacturedActor
from test_receipt_bound_spiking_temporal import exact,independent_hash,downstream

AUTHORITY='manufactured-closed-feedback-actor'
SOURCE_ID='manufactured-closed-feedback-buffer'


def literal_current(context,cue=True):
    # Independent literal positions, not derived from actor commands.
    current=torch.zeros(36,1,8,dtype=torch.float32,device='cpu')
    if context=='a':
        current[0,0,0]=5000.
    if context=='b':
        current[0,0,1]=5000.
    if cue:
        current[8,0,4]=5000.; current[24,0,4]=5000.; current[32,0,4]=5000.
    return current


LITERALS={
    'a':('376fb324986b8c469fc993c7d4e635f3d30136c352c447563849c593b59c8555',
                  '908d66a9f45b0dbc9a2f5ff417c9f126f4058f946756ce9b2f730e1d66646c2b'),
    'b':('9a3776fa26fde84a50f3af96605a5b7866ea74bc5a8756896e9d4ca87327d300',
                  'ec91d76e21a897fce566c7a036f82388192ef368a6dc1a7da6144091c7c7d661'),
    'cue_only':('12ddabb8f81a8ae9ce0460f54a7ff7306a11ab06e52fdb7a165f391ab457660b',
                  '58f4a5e3a44075c3f6c0eee12def81eb6f3a337de0d1f9e07ae94fef9caf1f77'),
    'no_drive':('4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33',
                  '24f032ed4ecd45ac554d3cc1770805de15da9bf59a1c744b9bb8ab6e7e113efb'),
}


class FeedbackActor(ManufacturedActor):
    """Independent synchronous manufactured buffer/receipt, not live authority."""
    def __init__(self,c,session,context,cue,mode):
        super().__init__(c,mode)
        self.context=context; self.cue=cue
        # Bind allowed scope and exact native genesis independently,
        # before any open, command, claim, commit or outcome.
        allowed={'schema':'receipt-bound-synthetic-v1','authority':AUTHORITY,
                 'session':session,'source':SOURCE_ID,'mapping':MAPPING,
                 'provenance':SYNTHETIC_SOURCE_SHA256,'config':self.c.fingerprint(),
                 'window':4,'dtype':'float32','device':'cpu','batch':1}
        self.scope=independent_hash(allowed)
        initial=initial_native(self.c); self.genesis=native_id(initial,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':initial}
        self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,4,self.genesis)

    def apply(self):
        assert self.status=='IDLE' and self.admission is None and self.record is not None
        n=len(self.record['ledger'])
        assert 0<=n<9
        targets=[]
        if n==0 and self.context is not None:
            targets.append(0 if self.context=='a' else 1)
        if n in (2,6,8) and self.cue:
            targets.append(4)
        # No relay, output, or inhibitory neuron direct drive. Actual
        # blank observations are independently acknowledged, not gaps.
        command=canonical(targets); applied=[]
        current=torch.zeros(4,1,8,dtype=torch.float32,device='cpu')
        for target in targets:
            current[0,0,target]=5000.
            applied.append(target)
        cd=tensor_id(current,(4,1,8),torch.float32)
        observed_ns=10*n+2
        obs=independent_hash({'schema':'closed-feedback-buffer-v1','source':SOURCE_ID,
                              'scope':self.scope,'sequence':n,'observed_ns':observed_ns,
                              'applied':applied,'current':cd})
        e=dict(schema='experience-v1',scope=self.scope,role='TRAIN',seq=n,step=n*4,
               native=native_id(self.record['native'],self.c,n*4),
               id=f'feedback-exp-{n}',action=f'feedback-act-{n}',
               requested=sha256(command).hexdigest(),applied=sha256(canonical(applied)).hexdigest(),
               ack=f'feedback-ack-{n}',ack_ns=10*n+1,observation=f'feedback-obs-{n}',
               observed_ns=observed_ns,observation_sha=obs,current=cd)
        o=None
        if n==3 and self.mode is not None:
            p=self.record['ledger'][-1]['experience']
            # Predeclared intervention bound to actually observed
            # t8..11 buffer; not a self-inferred or external task score.
            assert p['seq']==2
            o=dict(schema='outcome-v1',scope=self.scope,role='TRAIN',
                   id='feedback-outcome-2',prior_experience=independent_hash(p),
                   prior_action=p['action'],prior_observation_sha=p['observation_sha'],
                   issued_ns=observed_ns+1,target_experience=independent_hash(e),
                   value_bits=struct.pack('<f',self.mode).hex())
        assert e['requested']==e['applied']
        self.request=independent_hash({'schema':'admission-v1','anchor':self.anchor,
                                       'experience':e,'outcome':o,'current':cd})
        self.admission=object()
        return current,e,o,self.admission


def arm(label,monkeypatch,*,context='a',cue=True,mode=None,profile='closed'):
    c=manufactured_feedback_configuration(profile)
    session='feedback-'+label
    a=FeedbackActor(c,session,context,cue,mode)
    contract=TemporalContract(AUTHORITY,session,SOURCE_ID,SYNTHETIC_SOURCE_SHA256,c.fingerprint())
    l=ReceiptBoundLearningSession(c,synthetic_source_sha256=SYNTHETIC_SOURCE_SHA256,
        authority_id=AUTHORITY,session_id=session,source_id=SOURCE_ID,
        mapping_version=MAPPING,window_steps=4,actor=a)
    calls=[]; real=l._sim.simulate
    def counted(*args,**kwargs):
        calls.append(1)
        return real(*args,**kwargs)
    monkeypatch.setattr(l._sim,'simulate',counted)
    inputs=[]; results=[]; records=[]
    for seq in range(9):
        i,e,o,t=a.apply()
        assert l.describe_offer(i,e,o)==a.request
        h=l.propose(i,e,o,admission_token=t)
        grant=a.authorize(l.staged_record(h))
        read=commit_temporal_window(l,contract=contract,candidate_digest=h,grant=grant,
            sequence=seq,experience_digest=independent_hash(e),current_digest=e['current'])
        anchor,record=l.snapshot()
        assert anchor==read.native_anchor==h and read.logical_step==(seq+1)*4
        assert read.trace_digest==record['ledger'][-1]['trace']
        inputs.append(i); results.append(read); records.append(record)
    assert len(calls)==a.claims==a.commit_attempts==9 and a.abort_calls==0
    joined=torch.cat(inputs)
    identity_name=('no_drive' if not cue else ('cue_only' if context is None else context))
    raw,ident=LITERALS[identity_name]
    assert sha256(joined.numpy().tobytes(order='C')).hexdigest()==raw
    assert tensor_id(joined,(36,1,8),torch.float32)==ident
    assert exact(joined,literal_current(context,cue))
    trace={name:torch.cat([r.trace[name] for r in results]) for name in TRACE_FIELDS}
    return dict(config=c,current=joined,read=results,records=records,trace=trace)


def weights(case,n):
    return case['records'][n]['native'][CIRCUIT]['plasticity']['weights_nS']


def eligibility(case,n):
    return case['records'][n]['native'][CIRCUIT]['plasticity']['eligibility']


def pending_at_25(case):
    # Window 5 ended at logical step 24, before the first inhibitory
    # arrival; the delay-16 ring must contain the genuine t9 emission.
    circuit=case['records'][5]['native'][CIRCUIT]
    assert circuit['logical_step']==24
    return circuit['pending_inhibitory_nS'][25%16,0]


def test_endogenous_closed_inhibitory_feedback_changes_later_native_temporal_readout(monkeypatch):
    # Frozen TRAIN-only engineering controls, not a task benchmark.
    cases={
        'absent':arm('a-absent',monkeypatch),
        'zero':arm('a-zero',monkeypatch,mode=0.),
        'positive':arm('a-pos',monkeypatch,mode=1.),
        'wrong':arm('a-neg',monkeypatch,mode=-1.),
        'b':arm('b-zero',monkeypatch,context='b',mode=0.),
        'recurrence_cut':arm('a-recurrence-cut',monkeypatch,mode=0.,profile='recurrence-cut'),
        'inhibitory_cut':arm('a-inhibitory-cut',monkeypatch,mode=0.,profile='inhibitory-cut'),
        'feedforward':arm('a-feedforward',monkeypatch,mode=0.,profile='feedforward'),
        'cue_only':arm('cue-only',monkeypatch,context=None,mode=0.),
        'no_drive':arm('no-drive',monkeypatch,context=None,cue=False,mode=0.),
    }
    z=cases['zero']; pos=cases['positive']; neg=cases['wrong']
    other=cases['b']; cut=cases['inhibitory_cut']; ff=cases['feedforward']
    rec_cut=cases['recurrence_cut']
    # Exact actual graph, including both E -> I -> E closed paths.
    graph=z['config'].connectivity
    assert graph.pre_indices.tolist()==[0,1,2,3,0,1,4,4,2,3,7,7]
    assert graph.post_indices.tolist()==[2,3,0,1,5,6,5,6,7,7,2,3]
    assert graph.is_inhibitory.tolist()==[False]*10+[True,True]
    assert z['config'].delay_steps==(1,1,7,7,1,1,1,1,8,8,16,16)
    for case in (rec_cut,cut,ff):
        assert exact(case['config'].connectivity.pre_indices,graph.pre_indices)
        assert exact(case['config'].connectivity.is_inhibitory,graph.is_inhibitory)
        assert case['config'].delay_steps==z['config'].delay_steps
    assert exact(rec_cut['config'].connectivity.post_indices,graph.post_indices)
    assert exact(cut['config'].connectivity.post_indices,graph.post_indices)
    assert ff['config'].connectivity.post_indices.tolist()==[2,3,0,1,5,6,5,6,7,7,5,6]
    rc_weights=graph.weights_nS.clone(); rc_weights[2:4]=0.
    ic_weights=graph.weights_nS.clone(); ic_weights[10:]=0.
    assert exact(rec_cut['config'].connectivity.weights_nS,rc_weights)
    assert exact(cut['config'].connectivity.weights_nS,ic_weights)
    assert exact(ff['config'].connectivity.weights_nS,graph.weights_nS)
    for label in ('absent','positive','wrong','b','recurrence_cut','inhibitory_cut','feedforward','cue_only'):
        assert exact(z['current'][4:],cases[label]['current'][4:])
    for label in ('absent','positive','wrong','recurrence_cut','inhibitory_cut','feedforward'):
        assert exact(z['current'],cases[label]['current'])
    for case in cases.values():
        assert not bool(case['current'][:,:,[2,3,5,6,7]].any())
        s=case['trace']['spikes']
        assert not bool(s.all(dim=2).any())  # no population saturation
        assert exact(weights(case,8)[0,10:],case['config'].connectivity.weights_nS[10:])

    # Endogenous I cell with genuine preceding relay emission. First
    # excitation arrives after d8 and feedback after d16 more steps.
    for case,ctx,relay,out,other_out in ((z,0,2,5,6),(other,1,3,6,5)):
        s=case['trace']['spikes']
        assert bool(s[0,0,ctx]) and bool(s[1,0,relay])
        assert not bool(s[:9,0,7].any())
        assert bool(s[[9,17,25],0,7].all())  # no direct I drive
        for t in (8,16,24):
            assert not bool(case['current'][t,0,ctx]) and bool(s[t,0,ctx])
        for t in (9,17):
            assert bool(s[t,0,relay])  # actual prefeedback recurrence
        for t in (9,25):
            assert bool(s[t,0,out]) and not bool(s[t,0,other_out])
        assert not bool(s[[1,17],0,5:7].any())  # no cue coincidence
        assert not bool(s[25,0,relay])  # inhibition blocks expected relay emission
        assert not bool(s[32,0,ctx])
        assert not bool(s[33,0,5:7].any())
        assert not bool(case['trace']['inhibitory_current_pA'][:25].any())

    # Loop-cut vs inhibition-cut vs endogenous feedforward branch.
    # Exact analog/spike equality BEFORE inhibitory delivery; the
    # feedback-only topology difference cannot predate its arrival.
    for name in TRACE_FIELDS:
        assert exact(z['trace'][name][:25],cut['trace'][name][:25])
        assert exact(z['trace'][name][:25],ff['trace'][name][:25])
    assert exact(z['trace']['excitatory_current_pA'][25],
                 cut['trace']['excitatory_current_pA'][25])
    assert exact(z['trace']['excitatory_current_pA'][25],
                 ff['trace']['excitatory_current_pA'][25])

    for case,targets in ((z,[2,3]),(ff,[5,6]),(cut,[])):
        due=pending_at_25(case)
        expected_nonzero=torch.zeros(8,dtype=torch.bool)
        for target in targets:
            expected_nonzero[target]=True
        assert torch.equal(due>0.,expected_nonzero)
        # Prior inhibitory conductance is zero; exact current on the
        # actual due ring is g * (E_inh - V before integration). Use
        # the native actual prior voltage, not an invented value.
        before=case['trace']['voltage_mV'][24,0]
        expected=due*(case['config'].conductance.inhibitory_reversal_mV-before)
        assert exact(case['trace']['inhibitory_current_pA'][25,0],expected)
        if targets:
            assert bool((expected[targets]<0.).all())

    relay_prior=z['trace']['voltage_mV'][24,0,2]
    assert -75.<=float(relay_prior.item())<=-50.  # preregistered first-step margin domain
    assert z['trace']['inhibitory_current_pA'][25,0,2]<0.
    assert cut['trace']['inhibitory_current_pA'][25,0,2]==0.
    assert ff['trace']['inhibitory_current_pA'][25,0,2]==0.
    assert bool(cut['trace']['spikes'][25,0,2]) and bool(ff['trace']['spikes'][25,0,2])
    assert bool(cut['trace']['spikes'][32,0,0]) and bool(ff['trace']['spikes'][32,0,0])
    assert bool(cut['trace']['spikes'][33,0,5]) and not bool(cut['trace']['spikes'][33,0,6])
    # Feedforward inhibition suppresses an output directly but does not
    # stop relay recurrence. No claim of indefinite suppression.
    assert not bool(ff['trace']['spikes'][25,0,5])
    assert bool((ff['trace']['inhibitory_current_pA'][33,0,5:7]<0.).all())
    assert not exact(z['read'][8].features,cut['read'][8].features)
    assert not bool(rec_cut['trace']['spikes'][[8,16,24,32],0,0:2].any())
    assert not bool(rec_cut['trace']['spikes'][[9,25,33],0,5:7].any())
    assert not bool(cases['cue_only']['trace']['spikes'][:,0,7].any())
    assert not bool(cases['cue_only']['trace']['spikes'][[9,25,33],0,5:7].any())
    assert not bool(cases['no_drive']['trace']['spikes'].any())
    assert not bool(cases['no_drive']['trace']['inhibitory_current_pA'].any())

    # Local signed learning within the actual closed circuit, before
    # the first inhibitory delivery. The new inhibitory edges stay
    # fixed. Preserve the #659 chronological eligibility/weight order.
    for case in (z,pos,neg):
        assert eligibility(case,2)[0,2]<0.
        assert eligibility(case,2)[0,4]>0.
    assert weights(pos,3)[0,2]<weights(z,3)[0,2]<weights(neg,3)[0,2]
    assert weights(pos,3)[0,4]>weights(z,3)[0,4]>weights(neg,3)[0,4]
    for name in TRACE_FIELDS:
        assert exact(pos['trace'][name][:17],z['trace'][name][:17])
        assert exact(neg['trace'][name][:17],z['trace'][name][:17])
        assert exact(cases['absent']['trace'][name],z['trace'][name])
    fb=lambda c:c['trace']['excitatory_current_pA'][24,0,0]
    assert fb(pos)<fb(z)<fb(neg)  # learned t17 emission reaches t24
    assert exact(pos['trace']['spikes'][24:26],z['trace']['spikes'][24:26])
    assert exact(neg['trace']['spikes'][24:26],z['trace']['spikes'][24:26])
    assert exact(pending_at_25(pos),pending_at_25(z))
    assert exact(pending_at_25(neg),pending_at_25(z))  # fixed t9 I emission
    assert not exact(pos['read'][6].features,z['read'][6].features)
    assert not exact(neg['read'][6].features,z['read'][6].features)
    for label,case in cases.items():
        assert all(x['outcome'] is None for x in case['records'][-1]['ledger'] if x['experience']['seq']!=3)
        o=case['records'][-1]['ledger'][3]['outcome']
        if label=='absent':
            assert o is None
        else:
            expected={'positive':1.,'wrong':-1.}.get(label,0.)
            assert o['value_bits']==struct.pack('<f',expected).hex()
        if label not in ('positive','wrong'):
            assert exact(weights(case,8),case['config'].connectivity.weights_nS.unsqueeze(0))
    fixed=PreparedFixedCircuit(replace(z['config'],plasticity_parameters=None)).simulate(literal_current('a'))
    for name in TRACE_FIELDS:
        assert exact(getattr(fixed,name),z['trace'][name])

    # Actual frozen downstream ANN components, direct #659 native
    # features from identical later cue, matched initial ANN state.
    # Never run the existing ANN SSM in the native arm.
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
            raise AssertionError('ANN SSM entered native feedback path')
        guard.setattr(agent.oscillatory_ssm,'forward',forbidden)
        closed_state,closed_out=downstream(agent,z['read'][8].features)
        cut_state,cut_out=downstream(agent,cut['read'][8].features)
        assert not exact(closed_state,cut_state) and not exact(closed_out,cut_out)
    assert exact(agent.state_dict(),before)
