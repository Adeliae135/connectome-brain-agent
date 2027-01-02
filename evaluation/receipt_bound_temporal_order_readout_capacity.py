"""Distinct manufactured fixed readout capacity, not learned association."""
import torch
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters,ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.receipt_bound_learning import fingerprint,check_precision,tensor_id
from evaluation import receipt_bound_temporal_order_association as s5

ARMS=('symmetric','crossed','reverse')
ROWS={'symmetric':(8.,6.,8.,6.),'crossed':(10.,4.,6.,8.),'reverse':(6.,8.,10.,4.)}
CELLS=('cue0','cue1','relay0','relay1','probe','out0','out1')
BASE_EDGES=((0,2,12.,16,False),(1,3,12.,16,False),(2,5,8.,1,False),(2,6,6.,1,False),
            (3,5,8.,1,False),(3,6,6.,1,False),(4,5,6.,1,False),(4,6,6.,1,False),(5,6,2.,1,True),(6,5,2.,1,True))
AMPLITUDES=(4000.,4250.,4500.,4750.);ROSTER=tuple((amp,cue) for amp in AMPLITUDES for cue in (0,1))
WINDOW=8;N=7;ROLES=('cue','delay','probe');NO_CUE_AMP=4500.
STAGE5_SOURCE_SHA256='306b76e7358dd7f3170517bd4a1d52747505fc99d141387eee40d7ec9f30456b'
SCOPE='manufactured-stage6-fixed-readout-capacity-only'
CONTRACT={'schema':'manufactured-fixed-readout-capacity-v1','prior_stage5_source_sha256':STAGE5_SOURCE_SHA256,
          'cells':CELLS,'base_edges':BASE_EDGES,'weight_rows':ROWS,'arms':ARMS,'roster':ROSTER,'no_cue_amp':NO_CUE_AMP,
          'roles':ROLES,'window':WINDOW,'cue_offsets':(0,2),'probe_offset':4,'probe_amp':5000.,'dt_ms':.2,'substeps':1,
          'readout':'unique_earliest_emitted_probe_spike','relay_gate':(6,2),'output_gate':(6,2),'native_windows':81,
          'fixed_only':True,'no_training':True,'no_reward':True,'no_cue_silence_all_windows':True,'relay_spike_parity_all_windows':True}
SOURCE=fingerprint(CONTRACT)


def need(ok,label):
    if not ok:raise ValueError(label)


def edge_rows(arm):
    need(type(arm) is str and arm in ARMS,'arm')
    rows=ROWS[arm];need((rows[0]+rows[1],rows[2]+rows[3])==(14.,14.) and (rows[0]+rows[2],rows[1]+rows[3])==(16.,12.),'conductance totals')
    return tuple((pre,post,rows[k-2] if 2<=k<=5 else w,delay,inh) for k,(pre,post,w,delay,inh) in enumerate(BASE_EDGES))


def config(arm):
    edges=edge_rows(arm)
    p=AdExParameters(capacitance_pF=10.,leak_conductance_nS=10.,resting_potential_mV=-65.,slope_factor_mV=2.,
        exponential_threshold_mV=-50.,spike_cutoff_mV=0.,reset_potential_mV=-65.,adaptation_coupling_nS=2.,
        adaptation_time_constant_ms=100.,spike_adaptation_pA=20.)
    graph=SparseConnectivity(torch.tensor([e[0] for e in edges],dtype=torch.int64,device='cpu'),
        torch.tensor([e[1] for e in edges],dtype=torch.int64,device='cpu'),
        torch.tensor([e[2] for e in edges],dtype=torch.float32,device='cpu'),
        torch.tensor([e[4] for e in edges],dtype=torch.bool,device='cpu'),N,N)
    return HeterogeneousCircuitConfiguration(HeterogeneousAdExConfiguration(CELLS,(p,)*N),graph,
        tuple(e[3] for e in edges),.2,substeps=1,conductance=ConductanceSynapseParameters(
            excitatory_reversal_mV=0.,inhibitory_reversal_mV=-75.,excitatory_decay_ms=5.,inhibitory_decay_ms=10.),
        provenance_fingerprint=fingerprint({'scope':SOURCE,'arm':arm}),plasticity_parameters=None,excitatory_budget_nS=None)


def check_source_contract():
    need(s5.CELLS==CELLS and s5.EDGES==BASE_EDGES and s5.EVAL==ROSTER and s5.WINDOW==WINDOW and s5.N==N and s5.ROLES[:3]==ROLES,'prior literal contract')


def weight_id(c):return tensor_id(c.connectivity.weights_nS,(len(BASE_EDGES),),torch.float32)
def current_id(x):return tensor_id(x,(WINDOW,1,N),torch.float32)

def first_prediction(first):
    need(type(first) is tuple and len(first)==2 and all(t is None or type(t) is int and 0<=t<WINDOW for t in first),'first offsets')
    a,b=first
    if a==b:return None
    if a is None:return 1
    if b is None:return 0
    return int(b<a)


def decode_pair(spikes,pair):
    need(type(spikes) is torch.Tensor and spikes.dtype==torch.bool and spikes.device.type=='cpu' and spikes.shape==(WINDOW,1,N) and pair in ((2,3),(5,6)),'spike tensor')
    counts=tuple(int(spikes[:,0,j].sum()) for j in pair);times=[]
    for j in pair:
        ticks=spikes[:,0,j].nonzero(as_tuple=False).flatten();times.append(None if ticks.numel()==0 else int(ticks[0]))
    first=tuple(times);return first_prediction(first),counts,first


def _bytes(x):return bytes(x.to(dtype=torch.uint8).contiguous().reshape(-1).tolist())


def eval_trial(c,cue,amp):
    need(c.plasticity_parameters is None and c.excitatory_budget_nS is None,'fixed only')
    need(cue is None or type(cue) is int and cue in (0,1),'cue')
    need(type(amp) is float and ((cue is None and amp==NO_CUE_AMP) or (amp in AMPLITUDES and cue is not None)),'amplitude')
    cfg_sha=c.fingerprint();w_sha=weight_id(c);sim=PreparedFixedCircuit(c,recheck_configuration=True,projection_mode='dense',dynamics_mode='eager');state=None
    need(sim.config_fingerprint==cfg_sha,'prepared config')
    currents=[];relay_bytes=[];all_silent=True;probe=relay=None
    for k,kind in enumerate(ROLES):
        x=s5.drive(kind,cue,amp);need(not bool(x[:,:,2:4].any()) and not bool(x[:,:,5:].any()),'no direct relay/output drive');xid=current_id(x);currents.append(xid)
        result=sim.simulate(x,initial_state=state);state=result.final_state
        need(state.neuron.logical_step==(k+1)*WINDOW and state.config_fingerprint==cfg_sha and state.plasticity is None and current_id(x)==xid and c.fingerprint()==cfg_sha and weight_id(c)==w_sha and sim.config_fingerprint==cfg_sha,'fixed state/graph/current')
        p=result.spikes;need(p.dtype==torch.bool and p.device.type=='cpu' and p.shape==(WINDOW,1,N),'spike shape')
        relay_bytes.append(_bytes(p[:,:,2:4]));all_silent=all_silent and not bool(p[:,:,2:4].any()) and not bool(p[:,:,5:].any())
        if kind=='probe':probe=decode_pair(p,(5,6));relay=decode_pair(p,(2,3))
    need(probe is not None and relay is not None,'probe present')
    return {'cue':cue,'amplitude':amp,'prediction':probe[0],'counts':probe[1],'first':probe[2],'relay_prediction':relay[0],'relay_counts':relay[1],
            'relay_first':relay[2],'currents':tuple(currents),'relay_spike_bytes':tuple(relay_bytes),'relay_output_silent_all_windows':all_silent,'weight_sha256':w_sha,'configuration_sha256':cfg_sha,'end':3*WINDOW}


def score(records,*,reverse=False,relay=False):
    need(type(records) is tuple and tuple((r['amplitude'],r['cue']) for r in records)==ROSTER and type(reverse) is bool and type(relay) is bool and not (relay and reverse),'score roster')
    pred=[];counts=[]
    for r in records:
        p,c,f=(r['relay_prediction'],r['relay_counts'],r['relay_first']) if relay else (r['prediction'],r['counts'],r['first'])
        need(type(c) is tuple and len(c)==2 and all(type(n) is int and 0<=n<=WINDOW for n in c),'counts')
        need(p is None or type(p) is int and p in (0,1),'prediction')
        need(first_prediction(f)==p and all((t is None)==(n==0) for t,n in zip(f,c)),'timing/count consistency')
        pred.append(p);counts.append(c)
    targets=(1,0) if reverse else (0,1)
    correct=tuple(sum(int(p==targets[c]) for p,r in zip(pred,records) if r['cue']==c) for c in (0,1));abstain=sum(p is None for p in pred);zeros=sum(c==(0,0) for c in counts)
    matched=sum(pred[i]==targets[0] and pred[i+1]==targets[1] for i in range(0,8,2))
    return {'denominator':8,'correct':sum(correct),'per_cue_correct':correct,'per_cue_denominator':(4,4),'abstain':abstain,'zero_count':zeros,'simultaneous_first_tie':abstain-zeros,'matched_correct_pairs':matched,'target_by_cue':targets}


def decision(baseline_identity,baseline_reverse,crossed,reverse,relays,no_cue):
    need(set(relays)==set(ARMS) and set(no_cue)==set(ARMS) and all(type(x) is bool for x in no_cue.values()),'gate roster')
    gate=lambda r:r['correct']>=6 and r['matched_correct_pairs']>=2
    relay_pass=all(gate(r) for r in relays.values());silence=all(no_cue.values());baseline=max(baseline_identity['correct'],baseline_reverse['correct'])
    cross_pass=gate(crossed) and crossed['correct']>baseline;reverse_pass=gate(reverse) and reverse['correct']>baseline
    verdict='MANUFACTURED_FIXED_READOUT_CAPACITY_WITNESS' if relay_pass and silence and cross_pass and reverse_pass else 'INCONCLUSIVE'
    return verdict,{'relay_representation':relay_pass,'all_no_cue_silent':silence,'crossed_gate':cross_pass,'reverse_gate':reverse_pass}


@torch.no_grad()
def run_fixture():
    """One distinct preregistered fixture; no Stage5 run, training or runtime promotion."""
    check_precision();need(torch.get_default_device().type=='cpu' and torch.get_num_threads()==torch.get_num_interop_threads()==1,'bounded CPU')
    check_source_contract();results={};no_cue={};relays={};timing={};pins={};baseline=None
    for arm in ARMS:
        c=config(arm);trials=tuple(eval_trial(c,cue,amp) for amp,cue in ROSTER);blank=eval_trial(c,None,NO_CUE_AMP);all_trials=trials+(blank,)
        need(all(trials[i]['currents'][1:]==trials[i+1]['currents'][1:] for i in range(0,8,2)),'paired delay/probe mismatch')
        parity=tuple((r['currents'],r['relay_spike_bytes']) for r in all_trials)
        if baseline is None:baseline=parity
        else:need(parity==baseline,'exact all-window relay/current parity')
        w_sha=weight_id(c);c_sha=c.fingerprint();need(all(r['weight_sha256']==w_sha and r['configuration_sha256']==c_sha and r['end']==24 for r in all_trials),'trial graph/clock mismatch')
        pins[arm]={'weight_sha256':w_sha,'configuration_sha256':c_sha};relays[arm]=score(trials,relay=True);no_cue[arm]=blank['relay_output_silent_all_windows']
        timing[arm]=tuple({k:r[k] for k in ('cue','amplitude','prediction','counts','first','relay_prediction','relay_counts','relay_first')} for r in trials)
        results[arm]={'identity':score(trials),'reverse':score(trials,reverse=True)}
    verdict,gates=decision(results['symmetric']['identity'],results['symmetric']['reverse'],results['crossed']['identity'],results['reverse']['reverse'],relays,no_cue)
    return {'scope':SCOPE,'source_sha256':SOURCE,'status':verdict,'gates':gates,'all_arm_mapping_scores':results,'relay_order_diagnostic':relays,'no_cue_silence_all_three_windows':no_cue,
            'probe_timing_aggregate_by_trial':timing,'fixed_config_pins':pins,'exact_all_window_relay_current_parity':True,'native_window_calls_source_derived':81,
            'fixed_weight_only':True,'training_performed':False,'reward_applied':False,'learned_association':False,'teacher_label_current':False,'live_wiring':False,'biological_fit':False,'model_promotion':False}
