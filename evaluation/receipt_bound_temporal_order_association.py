"""Manufactured receipt-bound native temporal-order relay association; no live path."""
from copy import deepcopy
from dataclasses import replace
import struct
import math
import torch
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters, ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState
from core.execution.prepared_heterogeneous_circuit import PreparedLearningCircuit,PreparedFixedCircuit
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from core.execution.receipt_bound_learning import (ReceiptBoundLearningSession,canonical,fingerprint,tensor_id,native_id,
    initial_native,restored_native,checked_record,trace_id,trace_payload_id,CIRCUIT,NATIVE,check_precision)

ARMS=('fixed','zero','aligned','shuffled')
CELLS=('cue0','cue1','relay0','relay1','probe','out0','out1')
EDGES=((0,2,12.,16,False),(1,3,12.,16,False),
       (2,5,8.,1,False),(2,6,6.,1,False),(3,5,8.,1,False),(3,6,6.,1,False),
       (4,5,6.,1,False),(4,6,6.,1,False),(5,6,2.,1,True),(6,5,2.,1,True))
TRAIN=(0,1,0,1,1,0,1,0)
AMPLITUDES=(4000.,4250.,4500.,4750.)
EVAL=tuple((amp,cue) for amp in AMPLITUDES for cue in (0,1))
WINDOW=8;N=7;TRAIN_WINDOWS=32;ROLES=('cue','delay','probe','reward')
AUTHORITY='manufactured-stage5';SOURCE_ID='fixed-temporal-order-relay-buffer';MAPPING='stage5-v1'
CONTRACT={'schema':'manufactured-native-temporal-order-relay-v1','cells':CELLS,'edges':EDGES,'train':TRAIN,'eval':EVAL,
          'window':WINDOW,'roles':ROLES,'train_amp':5000.,'probe_amp':5000.,'cue_offsets':[0,2],'probe_offset':4,
          'input_label':'identity_of_first_of_two_equal_amplitude_cues','readout':'unique_earliest_emitted_probe_spike','relay_pair':[2,3],'output_pair':[5,6],
          'relay_admission_correct_min':6,'relay_admission_matched_min':2,
          'dt_ms':0.2,'substeps':1,'capacitance_pF':10.,'tau_plus_ms':20.,'tau_minus_ms':20.,
          'tau_eligibility_ms':10.,'a_plus':0.1,'a_minus':0.12,'learning_rate':1.,'bounds':[0.,20.],
          'held_init':'fresh-weight-only','secondary_init':None,'probe_only_amp':4500.}
SOURCE=fingerprint(CONTRACT)


def need(ok,label):
    if not ok:raise ValueError(label)

def config():
    p=AdExParameters(capacitance_pF=10.,leak_conductance_nS=10.,resting_potential_mV=-65.,slope_factor_mV=2.,
        exponential_threshold_mV=-50.,spike_cutoff_mV=0.,reset_potential_mV=-65.,adaptation_coupling_nS=2.,
        adaptation_time_constant_ms=100.,spike_adaptation_pA=20.)
    graph=SparseConnectivity(torch.tensor([e[0] for e in EDGES],dtype=torch.int64,device='cpu'),
        torch.tensor([e[1] for e in EDGES],dtype=torch.int64,device='cpu'),
        torch.tensor([e[2] for e in EDGES],dtype=torch.float32,device='cpu'),
        torch.tensor([e[4] for e in EDGES],dtype=torch.bool,device='cpu'),N,N)
    return HeterogeneousCircuitConfiguration(HeterogeneousAdExConfiguration(CELLS,(p,)*N),graph,
        tuple(e[3] for e in EDGES),.2,substeps=1,conductance=ConductanceSynapseParameters(
            excitatory_reversal_mV=0.,inhibitory_reversal_mV=-75.,excitatory_decay_ms=5.,inhibitory_decay_ms=10.),
        provenance_fingerprint=SOURCE,plasticity_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.,tau_minus_ms=20.,tau_eligibility_ms=10.,a_plus=.1,a_minus=.12,
            learning_rate=1.,weight_min=0.,weight_max=20.),excitatory_budget_nS=None)


def drive(kind,cue,amp):
    """Both cues receive equal amplitude; order only. No output/relay label injection."""
    need(type(kind) is str and kind in ROLES and (cue is None or type(cue) is int and cue in (0,1))
         and type(amp) is float and amp in AMPLITUDES+(5000.,),'drive contract')
    x=torch.zeros((WINDOW,1,N),dtype=torch.float32,device='cpu')
    if kind=='cue' and cue is not None:
        x[0,0,cue]=amp;x[2,0,1-cue]=amp
    if kind=='probe':x[4,0,4]=5000.
    return x


def _first_prediction(first):
    need(type(first) is tuple and len(first)==2 and all(t is None or type(t) is int and 0<=t<WINDOW for t in first),'first offsets')
    a,b=first
    if a==b:return None
    if a is None:return 1
    if b is None:return 0
    return int(b<a)


def decode_pair(spikes,pair):
    need(type(spikes) is torch.Tensor and spikes.dtype==torch.bool and spikes.device.type=='cpu' and spikes.shape==(WINDOW,1,N) and pair in ((2,3),(5,6)),'probe spikes')
    counts=tuple(int(spikes[:,0,j].sum()) for j in pair)
    offsets=[]
    for j in pair:
        ticks=spikes[:,0,j].nonzero(as_tuple=False).flatten()
        offsets.append(None if ticks.numel()==0 else int(ticks[0]))
    first=tuple(offsets)
    return _first_prediction(first),counts,first


def decode(spikes):return decode_pair(spikes,(5,6))


def reward_for(pred,cue,arm):
    need(arm in ARMS[1:] and type(cue) is int and cue in (0,1) and (pred is None or type(pred) is int and pred in (0,1)),'reward contract')
    if arm=='zero' or pred is None:return 0.
    target=1-cue if arm=='shuffled' else cue
    return 1. if pred==target else -1.


def _current_id(x):return tensor_id(x,(WINDOW,1,N),torch.float32)
def _weight_id(w):return tensor_id(w,(1,len(EDGES)),torch.float32)
def _weights(sections):return sections[CIRCUIT]['plasticity']['weights_nS']


def _physical(sections):
    a,c=sections[NATIVE],sections[CIRCUIT]
    keys1=('voltage_mV','adaptation_pA');keys2=('excitatory_nS','inhibitory_nS','pending_excitatory_nS','pending_inhibitory_nS')
    return fingerprint({'step':a['logical_step'],'neurons':a['neuron_ids'],
        'tensors':[(k,tensor_id(v[k],tuple(v[k].shape),torch.float32)) for v,ks in ((a,keys1),(c,keys2)) for k in ks]})


class FixtureActor:
    """Synchronous fixture authority; no concurrency/disk crash/authentication claim."""
    def __init__(self,c,arm):
        need(arm in ARMS[1:],'actor arm');self.arm=arm;self.c=deepcopy(c)
        self.scope=fingerprint({'schema':'receipt-bound-synthetic-v1','authority':AUTHORITY,'session':arm,'source':SOURCE_ID,'mapping':MAPPING,'provenance':SOURCE,'config':self.c.fingerprint(),'window':WINDOW,'dtype':'float32','device':'cpu','batch':1})
        init=initial_native(self.c);self.genesis=native_id(init,self.c,0)
        self.genesis_record={'scope':self.scope,'ledger':[],'native':init};self.expected_anchor,_,_=checked_record(self.genesis_record,self.scope,self.c,WINDOW,self.genesis)
        self.anchor=None;self.record=None;self.status='IDLE';self.token=None;self.grant=None;self.request=None;self.candidate=None;self.terminal=None
        self.observed=0;self.pending_reward=None;self.rewards=[];self.probes=[]
    def open(self,scope,anchor,genesis):
        need(scope==self.scope and anchor==self.expected_anchor and self.status=='IDLE' and self.token is None and self.grant is None,'foreign/busy open')
        actual,_,_=checked_record(genesis,scope,self.c,WINDOW,self.genesis)
        need(actual==anchor and not genesis['ledger'],'foreign genesis')
        if self.record is None:self.anchor=anchor;self.record=deepcopy(self.genesis_record)
        return self.read(scope)
    def read(self,scope):
        need(scope==self.scope and self.record is not None,'foreign read');return self.anchor,deepcopy(self.record)
    def apply(self):
        need(self.record is not None and self.status=='IDLE' and self.token is None and self.grant is None,'actor not idle')
        n=len(self.record['ledger']);need(n==self.observed and n<TRAIN_WINDOWS,'unobserved/terminal step')
        cue=TRAIN[n//4];kind=ROLES[n%4];x=drive(kind,cue,5000.);ch=_current_id(x)
        command=fingerprint({'kind':kind,'cue':cue,'current':ch,'step':n*WINDOW})
        e={'schema':'experience-v1','scope':self.scope,'role':'TRAIN','seq':n,'step':n*WINDOW,
           'native':native_id(self.record['native'],self.c,n*WINDOW),'id':f'exp-{n}','action':f'action-{n}',
           'requested':command,'applied':command,'ack':f'ack-{n}','ack_ns':10*n+1,'observation':f'obs-{n}',
           'observed_ns':10*n+2,'observation_sha':fingerprint({'applied':command,'current':ch}),'current':ch}
        o=None
        if kind=='reward':
            need(self.pending_reward is not None and self.pending_reward[0]==n-1,'missing/stale probe outcome')
            _,value,trace_hash=self.pending_reward;p=self.record['ledger'][-1]
            need(p['trace']==trace_hash,'probe trace changed')
            o={'schema':'outcome-v1','scope':self.scope,'role':'TRAIN','id':f'outcome-{n-1}',
               'prior_experience':fingerprint(p['experience']),'prior_action':p['experience']['action'],
               'prior_observation_sha':p['experience']['observation_sha'],'issued_ns':10*n+3,
               'target_experience':fingerprint(e),'value_bits':struct.pack('<f',value).hex()}
        else:need(self.pending_reward is None,'unexpected pending outcome')
        self.request=fingerprint({'schema':'admission-v1','anchor':self.anchor,'experience':e,'outcome':o,'current':ch})
        self.token=object();return x,e,o,self.token
    def admit(self,scope,token,anchor,request):
        if not (self.status=='IDLE' and scope==self.scope and token is self.token and token is not None and anchor==self.anchor and request==self.request):return False
        self.token=None;self.status='CLAIMED';return True
    def authorize(self,record):
        need(self.status=='CLAIMED' and self.grant is None,'grant phase')
        candidate,_,_=checked_record(record,self.scope,self.c,WINDOW,self.genesis)
        need(record['ledger'][:-1]==self.record['ledger'] and len(record['ledger'])==len(self.record['ledger'])+1,'ledger prefix')
        entry=record['ledger'][-1];e=entry['experience']
        need(fingerprint({'schema':'admission-v1','anchor':self.anchor,'experience':e,'outcome':entry['outcome'],'current':e['current']})==self.request,'grant request')
        self.candidate=candidate;self.grant=object();return self.grant
    def commit(self,scope,grant,anchor,request,candidate,record):
        if not (self.status=='CLAIMED' and scope==self.scope and grant is self.grant and grant is not None and anchor==self.anchor and request==self.request and candidate==self.candidate):return False
        actual,_,_=checked_record(record,self.scope,self.c,WINDOW,self.genesis);need(actual==candidate,'candidate drift')
        self.record,self.anchor=deepcopy(record),candidate;self.grant=None;self.status='IDLE';self.terminal=(request,'COMMITTED',candidate);return True
    def abort(self,scope,request):
        if scope!=self.scope or request!=self.request:return False
        if self.terminal==(request,'ABORTED',self.anchor):return True
        if self.status!='CLAIMED':return False
        self.status='ABORTED';self.grant=None;self.terminal=(request,'ABORTED',self.anchor);return True
    def resolve(self,scope,request):
        need(scope==self.scope,'foreign resolve')
        if self.terminal is not None and self.terminal[0]==request and self.terminal[2]==self.anchor:return self.terminal[1],self.anchor,deepcopy(self.record)
        return 'PENDING',self.anchor,deepcopy(self.record)
    def observe_committed(self,published):
        n=self.observed;need(len(self.record['ledger'])==n+1 and self.status=='IDLE','uncommitted observation')
        entry=self.record['ledger'][-1];h=trace_payload_id(published,WINDOW,N);need(h==entry['trace'],'committed trace mismatch')
        kind=ROLES[n%4];cue=TRAIN[n//4]
        if kind=='probe':
            need(entry['outcome'] is None,'probe cannot contain reward')
            need(self.pending_reward is None,'duplicate pending reward');pred,counts,first=decode(published['spikes'])
            self.pending_reward=(n,reward_for(pred,cue,self.arm),h);self.probes.append((cue,pred,counts,first))
        elif kind=='reward':
            need(self.pending_reward is not None and self.pending_reward[0]==n-1,'missing committed reward')
            value=self.pending_reward[1];need(entry['outcome']['value_bits']==struct.pack('<f',value).hex(),'reward bits mismatch')
            self.rewards.append(value);self.pending_reward=None
        else:need(entry['outcome'] is None,'unexpected reward')
        self.observed+=1


def train_learning(c,arm):
    actor=FixtureActor(c,arm);session=ReceiptBoundLearningSession(c,synthetic_source_sha256=SOURCE,
        authority_id=AUTHORITY,session_id=arm,source_id=SOURCE_ID,mapping_version=MAPPING,window_steps=WINDOW,actor=actor)
    physics=[];trace_hashes=[];currents=[]
    for _ in range(TRAIN_WINDOWS):
        x,e,o,token=actor.apply();currents.append(_current_id(x))
        candidate=session.propose(x,e,o,admission_token=token)
        grant=actor.authorize(session.staged_record(candidate));published=session.commit(grant,candidate)
        actor.observe_committed(published);anchor,record=session.snapshot();need(anchor==actor.anchor,'canonical actor anchor')
        physics.append(_physical(record['native']));trace_hashes.append(trace_payload_id(published,WINDOW,N))
    anchor,record=session.snapshot();actual,_,_=checked_record(record,actor.scope,c,WINDOW,actor.genesis)
    need(actual==anchor==actor.anchor and len(record['ledger'])==TRAIN_WINDOWS and actor.observed==TRAIN_WINDOWS and actor.pending_reward is None and len(actor.rewards)==len(TRAIN),'terminal train closure')
    return {'record':record,'anchor':anchor,'scope':actor.scope,'genesis':actor.genesis,'physics':tuple(physics),'traces':tuple(trace_hashes),'currents':tuple(currents),'rewards':tuple(actor.rewards),'probes':tuple(actor.probes)}


def train_fixed(c):
    fc=replace(c,plasticity_parameters=None);sim=PreparedFixedCircuit(fc,recheck_configuration=True);state=None
    physics=[];traces=[];currents=[]
    for n in range(TRAIN_WINDOWS):
        x=drive(ROLES[n%4],TRAIN[n//4],5000.);currents.append(_current_id(x))
        out=sim.simulate(x,initial_state=state);state=out.final_state
        need(state.neuron.logical_step==(n+1)*WINDOW,'fixed clock')
        physics.append(_physical(state.to_sections(fc)));traces.append(trace_id(out,WINDOW,N)[0])
    return {'config':fc,'sections':state.to_sections(fc),'physics':tuple(physics),'traces':tuple(traces),'currents':tuple(currents)}


def _fresh_from_weights(c,w):
    fresh=initial_native(c);genesis=native_id(fresh,c,0);initial=_weights(fresh).clone()
    _weight_id(w);fresh[CIRCUIT]['plasticity']['weights_nS']=w.detach().clone()
    probe=deepcopy(fresh);probe[CIRCUIT]['plasticity']['weights_nS']=initial.clone()
    need(native_id(probe,c,0)==genesis,'fresh nonweight physiology differs')
    state,h=restored_native(fresh,c,0);owned=state.to_sections(c)
    need(native_id(owned,c,0)==h and _weight_id(_weights(owned))==_weight_id(w),'fresh restore drift')
    return owned,h


def fresh_weight_only(c,trained=None):
    if trained is None:return _fresh_from_weights(c,_weights(initial_native(c)))
    r=trained['record'];anchor,_,terminal=checked_record(r,trained['scope'],c,WINDOW,trained['genesis'])
    need(anchor==trained['anchor'] and len(r['ledger'])==TRAIN_WINDOWS,'invalid terminal authority')
    terminal_state,before=restored_native(r['native'],c,TRAIN_WINDOWS*WINDOW);need(before==terminal,'terminal native drift')
    w=terminal_state.plasticity.weights_nS.detach().clone();need(_weight_id(w)==_weight_id(_weights(r['native'])),'weight copy mismatch')
    owned,h=_fresh_from_weights(c,w)
    need(native_id(r['native'],c,TRAIN_WINDOWS*WINDOW)==before and checked_record(r,trained['scope'],c,WINDOW,trained['genesis'])[0]==trained['anchor'],'terminal altered by fresh clone')
    return owned,h


def eval_trial(c,sections,cue,amp,*,start=0):
    """Each independent restore has frozen weights; no actor or label lookup."""
    state,_=restored_native(sections,c,start);sim=PreparedLearningCircuit(c,skip_zero_reward=True,recheck_configuration=True);weight_id=_weight_id(state.plasticity.weights_nS)
    current_ids=[];physical=[];probe=relay=None
    for k,kind in enumerate(ROLES[:3]):
        x=drive(kind,cue,amp);current_ids.append(_current_id(x))
        result=sim.simulate(x,initial_state=state,modulator=torch.zeros((WINDOW,1),dtype=torch.float32,device='cpu'))
        state=result.final_state;step=start+(k+1)*WINDOW;need(state.neuron.logical_step==step,'eval clock')
        sec=state.to_sections(c);state,_=restored_native(sec,c,step);need(_weight_id(state.plasticity.weights_nS)==weight_id,'eval weight mutation')
        physical.append(_physical(sec))
        if kind=='probe':probe=decode(result.spikes);relay=decode_pair(result.spikes,(2,3))
    return {'cue':cue,'amplitude':amp,'prediction':probe[0],'counts':probe[1],'first':probe[2],
            'relay_prediction':relay[0],'relay_counts':relay[1],'relay_first':relay[2],
            'currents':tuple(current_ids),'physics':tuple(physical),'start':start,'end':start+3*WINDOW,'weight_sha':weight_id}


def edge_report(initial,final):
    _weight_id(initial);_weight_id(final)
    out=[]
    for k,e in enumerate(EDGES):
        x,y=float(initial[0,k]),float(final[0,k]);need(math.isfinite(x) and math.isfinite(y),'weight nonfinite')
        same=bool(initial.view(torch.int32)[0,k]==final.view(torch.int32)[0,k]);kind='inhibitory' if e[4] else ('cue_to_relay' if e[0] in (0,1) else 'relay_to_out' if e[0] in (2,3) else 'probe')
        if kind=='inhibitory':need(same,'inhibition changed')
        out.append({'edge':k,'kind':kind,'before_nS':x,'after_nS':y,'delta_nS':y-x,'changed':not same})
    return tuple(out)


def score_trials(records,*,relay=False):
    need(type(relay) is bool and type(records) is tuple and tuple((r['amplitude'],r['cue']) for r in records)==EVAL,'held roster')
    prefix='relay_' if relay else '';pred=[];counts=[]
    for r in records:
        f=r[prefix+'first'];c=r[prefix+'counts'];p=r[prefix+'prediction']
        need(type(c) is tuple and len(c)==2 and all(type(v) is int and 0<=v<=WINDOW for v in c),'spike counts')
        need(p is None or type(p) is int and p in (0,1),'prediction type')
        need(_first_prediction(f)==p and all((t is None)==(n==0) for t,n in zip(f,c)),'first/count/prediction mismatch')
        pred.append(p);counts.append(c)
    correct=tuple(sum(int(p==c) for p,r in zip(pred,records) if r['cue']==c) for c in (0,1))
    abstain=sum(int(p is None) for p in pred);zero_count=sum(int(c==(0,0)) for c in counts)
    matched=sum(int(pred[j]==0 and pred[j+1]==1) for j in range(0,len(records),2))
    return {'denominator':8,'correct':sum(correct),'per_cue_correct':correct,'per_cue_denominator':(4,4),
            'abstain':abstain,'zero_count':zero_count,'simultaneous_first_tie':abstain-zero_count,'matched_correct_pairs':matched}


def decision(metrics,relay_metrics,edge_deltas,weights):
    # Both independent fixed and zero relay reports must attain admission.
    representation=all(relay_metrics[a]['correct']>=6 and relay_metrics[a]['matched_correct_pairs']>=2 for a in ('fixed','zero'))
    aligned=metrics['aligned'];controls=('fixed','zero','shuffled')
    pathway_changed=any(x['kind'] in ('cue_to_relay','relay_to_out') and x['changed'] for x in edge_deltas['aligned'])
    pathway_distinct=any(bool(weights['aligned'].view(torch.int32)[0,k]!=weights['shuffled'].view(torch.int32)[0,k]) for k in range(6))
    witness=representation and aligned['correct']>max(metrics[a]['correct'] for a in controls) and aligned['matched_correct_pairs']>0 and pathway_changed and pathway_distinct
    return ('MANUFACTURED_TEMPORAL_ORDER_WEIGHT_VECTOR_ASSOCIATION_WITNESS' if witness else 'INCONCLUSIVE'),representation


@torch.no_grad()
def run_fixture():
    """Separate preregistered task. Independent caller admission required."""
    check_precision();need(torch.get_default_device().type=='cpu' and torch.get_num_threads()==1 and torch.get_num_interop_threads()==1,'bounded CPU precision/threads')
    c=config();initial=_weights(initial_native(c));fixed=train_fixed(c)
    trained={a:train_learning(c,a) for a in ARMS[1:]}
    need(all(trained[a]['currents']==fixed['currents'] for a in ARMS[1:]),'TRAIN current mismatch')
    need(trained['zero']['physics']==fixed['physics'] and trained['zero']['traces']==fixed['traces'],'fixed/zero physical parity')
    weights={'fixed':initial.clone(),**{a:_weights(trained[a]['record']['native']).clone() for a in ARMS[1:]}}
    need(_weight_id(weights['zero'])==_weight_id(initial),'zero weights changed')
    deltas={a:edge_report(initial,weights[a]) for a in ARMS};reports={};relay_reports={};no_cue={};timing={};primary_currents=None;fixed_trials=None
    for a in ARMS:
        fresh,h=fresh_weight_only(c,None if a=='fixed' else trained[a]);need(_weight_id(_weights(fresh))==_weight_id(weights[a]),'fresh weight digest')
        trials=tuple(eval_trial(c,fresh,cue,amp) for amp,cue in EVAL)
        if a=='fixed':fixed_trials=trials
        if a=='zero':need(trials==fixed_trials,'fresh fixed/zero EVAL parity')
        need(native_id(fresh,c,0)==h,'fresh checkpoint mutated')
        roster=tuple(r['currents'] for r in trials)
        if primary_currents is None:primary_currents=roster
        else:need(roster==primary_currents,'EVAL current mismatch')
        need(all(trials[j]['currents'][1:]==trials[j+1]['currents'][1:] for j in range(0,8,2)),'paired probe/delay mismatch')
        reports[a]=score_trials(trials);relay_reports[a]=score_trials(trials,relay=True)
        timing[a]=tuple({k:r[k] for k in ('amplitude','cue','prediction','counts','first','relay_prediction','relay_counts','relay_first')} for r in trials)
        r=eval_trial(c,fresh,None,4500.);no_cue[a]={k:r[k] for k in ('prediction','counts','first','relay_prediction','relay_counts','relay_first')}
        if a=='zero':need(no_cue[a]==no_cue['fixed'],'fresh no-cue parity')
        need(native_id(fresh,c,0)==h,'no-cue checkpoint mutated')
        if a!='fixed':
            rec=trained[a]['record'];need(checked_record(rec,trained[a]['scope'],c,WINDOW,trained[a]['genesis'])[0]==trained[a]['anchor'],'TRAIN terminal state mutated')
    verdict,representation=decision(reports,relay_reports,deltas,weights)
    return {'scope':'manufactured-stage5-temporal-order-only','source_sha256':SOURCE,'status':verdict,'relay_representation_admitted':representation,
            'primary_fresh_weight_only':reports,'relay_order_diagnostic':relay_reports,'probe_timing_aggregate_by_trial':timing,'probe_only_unscored':no_cue,
            'all_edge_deltas':deltas,'train_rewards':{a:trained[a]['rewards'] for a in ARMS[1:]},
            'train_reward_counts':{a:{'negative':sum(v<0 for v in trained[a]['rewards']),'zero':sum(v==0 for v in trained[a]['rewards']),'positive':sum(v>0 for v in trained[a]['rewards'])} for a in ARMS[1:]},
            'native_window_calls_source_derived':236,'fixed_zero_physics_parity':True,'eval_weights_frozen':True,'teacher_label_current':False,
            'live_wiring':False,'biological_fit':False,'model_promotion':False}
