"""Manufactured receipt-bound local learning, not a live action authority."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import struct
import sys
from threading import RLock

import torch

from core.dynamics.adaptive_dynamics import ConductanceState
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron
from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState
from core.dynamics.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState
from core.execution.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters

NATIVE = 'heterogeneous_adex_runtime'
CIRCUIT = 'heterogeneous_adex_circuit'
EXP = frozenset('schema scope role seq step native id action requested applied ack ack_ns observation observed_ns observation_sha current'.split())
OUT = frozenset('schema scope role id prior_experience prior_action prior_observation_sha issued_ns target_experience value_bits'.split())


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def fingerprint(x):
    return sha256(canonical(x)).hexdigest()


def digest_ok(x):
    return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def identity(x):
    return type(x) is str and 0<len(x)<=80 and all(c in '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ._:-' for c in x)


def integer(x, lo, hi):
    return type(x) is int and lo<=x<=hi


def fields(x, names):
    need(type(x) is dict and all(type(k) is str for k in x) and x.keys()==names, 'field set')


def tensor_id(t, shape, dtype, spans=None):
    need(sys.byteorder=='little' and type(t) is torch.Tensor and t.dtype==dtype and t.device==torch.device('cpu') and t.layout==torch.strided and tuple(t.shape)==shape and t.is_contiguous() and t.storage_offset()==0 and not t.requires_grad and not t.is_conj() and not t.is_neg(), 'tensor boundary')
    n=t.numel()*t.element_size(); storage=t.untyped_storage(); start=storage.data_ptr()
    need(n>0 and storage.nbytes()==n and start!=0, 'bounded exact backing')
    if spans is not None:
        need(all(start+n<=a or b<=start for a,b in spans), 'tensor backing alias')
        spans.append((start,start+n))
    if dtype==torch.bool:
        need(bool((t.view(torch.uint8)<=1).all()), 'noncanonical bool')
    elif dtype==torch.float32:
        need(bool(torch.isfinite(t).all()), 'nonfinite tensor')
    return fingerprint({'dtype':str(dtype),'shape':list(shape),'raw_sha256':sha256(t.numpy().tobytes(order='C')).hexdigest()})


def validate_offer(e, o, *, scope, ledger, native, window, current):
    fields(e, EXP)
    n=len(ledger); need(0<=n<64 and integer(e['seq'],n,n) and integer(e['step'],n*window,n*window), 'sequence/clock')
    need(type(e['schema']) is str and e['schema']=='experience-v1' and type(e['role']) is str and e['role']=='TRAIN' and digest_ok(e['scope']) and e['scope']==scope, 'experience identity/role')
    for k in ('id','action','ack','observation'):
        need(identity(e[k]) and all(x['experience'][k]!=e[k] for x in ledger), 'experience identity replay')
    for k in ('scope','requested','applied','observation_sha','current','native'):
        need(digest_ok(e[k]), 'receipt digest')
    need(e['requested']==e['applied'] and e['native']==native and e['current']==current, 'command/state/current binding')
    lo=0 if not ledger else ledger[-1]['experience']['observed_ns']+1
    need(integer(e['ack_ns'],lo,2**63-1) and integer(e['observed_ns'],e['ack_ns']+1,2**63-1), 'observation ordering')
    if o is None:
        return 0.0
    fields(o, OUT)
    need(n>0 and type(o['schema']) is str and o['schema']=='outcome-v1' and type(o['role']) is str and o['role']=='TRAIN' and digest_ok(o['scope']) and o['scope']==scope, 'outcome identity/role')
    p=ledger[-1]['experience']
    need(identity(o['id']) and all(x['outcome'] is None or x['outcome']['id']!=o['id'] for x in ledger), 'outcome replay')
    for k in ('scope','prior_experience','prior_observation_sha','target_experience'):
        need(digest_ok(o[k]), 'outcome digest')
    need(o['prior_experience']==fingerprint(p) and identity(o['prior_action']) and o['prior_action']==p['action'] and o['prior_observation_sha']==p['observation_sha'] and o['target_experience']==fingerprint(e), 'expired/foreign/retargeted outcome')
    need(integer(o['issued_ns'],p['observed_ns']+1,2**63-1), 'outcome ordering')  # actor attests it was sealed before admission; no live clock
    b=o['value_bits']; need(type(b) is str and len(b)==8 and all(c in '0123456789abcdef' for c in b),'reward bit representation')
    v=struct.unpack('<f',bytes.fromhex(b))[0]; need(math.isfinite(v) and -1<=v<=1,'reward bound')
    return v


def checked_config_fingerprint(c, source, window):
    need(type(c) is HeterogeneousCircuitConfiguration and digest_ok(source) and c.provenance_fingerprint==source and integer(window,1,16),'synthetic configuration')
    need(type(c.connectivity) is SparseConnectivity and type(c.neurons) is HeterogeneousAdExConfiguration,'exact native configuration types')
    g=c.connectivity; n=g.n_pre; e=g.edge_count
    need(integer(n,1,16) and integer(g.n_post,n,n) and integer(e,1,256) and len(c.neurons.neuron_ids)==n and all(identity(i) for i in c.neurons.neuron_ids),'geometry')
    spans=[]
    for name,dtype in (('pre_indices',torch.int64),('post_indices',torch.int64),('weights_nS',torch.float32),('is_inhibitory',torch.bool)):
        tensor_id(getattr(g,name),(e,),dtype,spans)
    need(bool((~g.is_inhibitory).any()) and len(c.delay_steps)==e and all(integer(d,1,16) for d in c.delay_steps),'edge geometry')
    p=c.plasticity_parameters
    need(type(p) is ThreeFactorSTDPParameters and c.excitatory_budget_nS is None and type(c.dt_ms) in (int,float) and .05<=c.dt_ms<=1 and integer(c.substeps,1,8) and math.isfinite(p.learning_rate) and 0<p.learning_rate<=torch.finfo(torch.float32).max and 0<=p.weight_min<=p.weight_max<=torch.finfo(torch.float32).max,'reference learning scope')
    return c.fingerprint()


def checked_config(c,source,window):
    original=checked_config_fingerprint(c,source,window)
    clone=deepcopy(c)
    need(checked_config_fingerprint(c,source,window)==original==checked_config_fingerprint(clone,source,window),'configuration changed during copy')
    return clone


def check_precision():
    # Modern Torch selects the device explicitly; older supported versions
    # have a separate CPU predicate. All other errors fail closed.
    try:
        cpu_autocast=torch.is_autocast_enabled('cpu')
    except TypeError:
        cpu_autocast=torch.is_autocast_cpu_enabled()
    need(not cpu_autocast and not torch.is_autocast_enabled(),'ambient autocast')
    need(torch.get_default_dtype()==torch.float32 and torch.get_float32_matmul_precision()=='highest','precision environment')


def initial_native(c):
    g=c.connectivity; model=HeterogeneousAdExNeuron(c.neurons)
    neural=model.initial_state(1,device=g.device,dtype=g.dtype)
    runtime=HeterogeneousAdExRuntimeState.capture(neural,configuration=c.neurons,logical_step=0,dt_ms=c.dt_ms,substeps=c.substeps)
    z=g.weights_nS.new_zeros((1,g.n_pre)); q=g.weights_nS.new_zeros(c.pending_shape(1))
    result=HeterogeneousCircuitState(runtime,ConductanceState(z,z.clone()),q,q.clone(),c.fingerprint(),c.learner().initial_state(1))
    return result.to_sections(c)


def native_id(sections,c,step):
    fields(sections,{NATIVE,CIRCUIT}); a=sections[NATIVE]; b=sections[CIRCUIT]
    common={'schema_version','logical_step','config_fingerprint'}
    fields(a,common|{'neuron_ids','voltage_mV','adaptation_pA'})
    fields(b,common|{'excitatory_nS','inhibitory_nS','pending_excitatory_nS','pending_inhibitory_nS','plasticity'})
    p=b['plasticity']; fields(p,{'arrival_trace','post_trace','weights_nS','spike_history','eligibility'})
    for x,fp in ((a,c.neurons.fingerprint(dt_ms=c.dt_ms,substeps=c.substeps)),(b,c.fingerprint())):
        need(integer(x['schema_version'],1,1) and integer(x['logical_step'],step,step) and digest_ok(x['config_fingerprint']) and x['config_fingerprint']==fp,'native metadata')
    need(type(a['neuron_ids']) is list and all(identity(i) for i in a['neuron_ids']) and tuple(a['neuron_ids'])==c.neurons.neuron_ids,'ordered neurons')
    n=c.connectivity.n_pre; e=c.connectivity.edge_count; d=c.max_delay; spans=[]; h={}
    for obj,name,shape,dtype in (
        (a,'voltage_mV',(1,n),torch.float32),(a,'adaptation_pA',(1,n),torch.float32),
        (b,'excitatory_nS',(1,n),torch.float32),(b,'inhibitory_nS',(1,n),torch.float32),
        (b,'pending_excitatory_nS',(d,1,n),torch.float32),(b,'pending_inhibitory_nS',(d,1,n),torch.float32),
        (p,'arrival_trace',(1,e),torch.float32),(p,'post_trace',(1,n),torch.float32),(p,'weights_nS',(1,e),torch.float32),
        (p,'spike_history',(d,1,n),torch.bool),(p,'eligibility',(1,e),torch.float32)):
        h[name]=tensor_id(obj[name],shape,dtype,spans)
    return fingerprint({'step':step,'config':b['config_fingerprint'],'neuron_config':a['config_fingerprint'],'neurons':a['neuron_ids'],'sections':h})


def restored_native(sections,c,step):
    h=native_id(sections,c,step)  # strict shape/device/field guard before native copies
    state=HeterogeneousCircuitState.from_sections(sections,c,expected_logical_step=step)
    need(native_id(state.to_sections(c),c,step)==h,'native roundtrip')
    return state,h


TRACE_FIELDS=('voltage_mV','adaptation_pA','spikes','excitatory_current_pA','inhibitory_current_pA')


def trace_payload_id(payload,window,n):
    fields(payload,set(TRACE_FIELDS))
    shape=(window,1,n); spans=[]; digests={}
    for name in TRACE_FIELDS:
        digests[name]=tensor_id(payload[name],shape,torch.bool if name=='spikes' else torch.float32,spans)
    return fingerprint(digests)


def trace_id(trace,window,n):
    raw={name:getattr(trace,name) for name in TRACE_FIELDS}
    expected=trace_payload_id(raw,window,n)
    owned={name:t.detach().clone() for name,t in raw.items()}
    need(trace_payload_id(owned,window,n)==expected and trace_payload_id(raw,window,n)==expected,'trace changed during copy')
    return expected,owned


def checked_record(r,scope,c,window,genesis_native):
    fields(r,{'scope','ledger','native'}); need(digest_ok(r['scope']) and r['scope']==scope and type(r['ledger']) is list and len(r['ledger'])<=64,'record scope/ledger')
    ledger=[]; prev=genesis_native
    for x in r['ledger']:
        fields(x,{'experience','outcome','native_after','trace'})
        need(digest_ok(x['native_after']) and digest_ok(x['trace']),'ledger digest')
        ex=x['experience']; need(type(ex) is dict and digest_ok(ex.get('current')),'ledger current binding')
        validate_offer(ex,x['outcome'],scope=scope,ledger=ledger,native=prev,window=window,current=ex['current'])
        ledger.append(x); prev=x['native_after']
    state,h=restored_native(r['native'],c,len(ledger)*window)
    need(h==prev,'record native/ledger mismatch')
    return fingerprint({'scope':scope,'ledger':ledger,'native':h}),state,h


class ReceiptBoundLearningSession:
    """Opt-in FP32 CPU reference only. No default actor, action or scheduling.

    The trusted actor owns durable authority; False from admit means
    definitively unconsumed, and False from commit means definitively
    not committed. Exceptions and any other response are ambiguous.
    """
    def __init__(self, config, *, synthetic_source_sha256, authority_id, session_id, source_id, mapping_version, window_steps, actor):
        need(all(identity(x) for x in (authority_id,session_id,source_id,mapping_version)) and actor is not None,'explicit identity and independent actor required')
        check_precision()
        self._source=synthetic_source_sha256
        self._c=checked_config(config,self._source,window_steps)
        self._fp=self._c.fingerprint(); self._window=window_steps; self._actor=actor
        self._scope=fingerprint({'schema':'receipt-bound-synthetic-v1','authority':authority_id,'session':session_id,'source':source_id,'mapping':mapping_version,'provenance':self._source,'config':self._fp,'window':window_steps,'dtype':'float32','device':'cpu','batch':1})
        self._lock=RLock(); self._pending=None; self._attempt=None; self._phase='OPENING'
        native=initial_native(self._c); self._genesis=native_id(native,self._c,0)
        genesis={'scope':self.scope,'ledger':[],'native':native}
        g,_,_=checked_record(genesis,self.scope,self._c,self._window,self._genesis)
        self._sim=PreparedLearningCircuit(self._c,skip_zero_reward=True,recheck_configuration=True)
        self._config_guard()
        anchor,record=actor.open(self.scope,g,deepcopy(genesis))
        self._config_guard()
        self._install(self._checked_load(anchor,record))
        self._phase='IDLE'

    @property
    def scope(self):
        return self._scope

    def _config_guard(self):
        check_precision()
        # The owning reference preparation is pinned; its existing static
        # guard checks cached tensor identities, while both configs rehash.
        self._sim._check_static_graph()
        need(self._fp==checked_config_fingerprint(self._c,self._source,self._window)==self._sim.config_fingerprint==checked_config_fingerprint(self._sim._config,self._source,self._window),'configuration drift')

    def _checked_load(self,anchor,record):
        need(digest_ok(anchor),'external checkpoint anchor')
        h,_,_=checked_record(record,self.scope,self._c,self._window,self._genesis)
        need(h==anchor,'authoritative checkpoint mismatch')
        owned=deepcopy(record); h,_,native=checked_record(owned,self.scope,self._c,self._window,self._genesis)
        need(h==anchor,'checkpoint changed during copy')
        self._config_guard()
        return owned,anchor,native

    def _install(self,loaded):
        self._record,self._anchor,self._native=loaded

    def _state_guard(self):
        self._config_guard()
        h,_,native=checked_record(self._record,self.scope,self._c,self._window,self._genesis)
        need(h==self._anchor and native==self._native,'authoritative state drift')

    def _idle(self):
        need(self._phase=='IDLE' and self._pending is None and self._attempt is None,'not idle')
        self._state_guard()

    def _offer(self,current,experience,outcome):
        self._idle(); shape=(self._window,1,self._c.connectivity.n_pre)
        ch=tensor_id(current,shape,torch.float32)
        need(bool(((0<=current)&(current<=5000)).all()),'manufactured current cap')
        current=current.detach().clone(); need(tensor_id(current,shape,torch.float32)==ch,'current changed during copy')
        need(bool(((0<=current)&(current<=5000)).all()),'manufactured current cap after copy')
        validate_offer(experience,outcome,scope=self.scope,ledger=self._record['ledger'],native=self._native,window=self._window,current=ch)
        experience=deepcopy(experience); outcome=deepcopy(outcome)
        v=validate_offer(experience,outcome,scope=self.scope,ledger=self._record['ledger'],native=self._native,window=self._window,current=ch)
        request=fingerprint({'schema':'admission-v1','anchor':self._anchor,'experience':experience,'outcome':outcome,'current':ch})
        return request,current,experience,outcome,v

    def describe_offer(self,current,experience,outcome=None):
        """Preflight digest for actor review only; never authorizes or simulates."""
        with self._lock:
            return self._offer(current,experience,outcome)[0]

    def _terminal_abort(self,request):
        # Only called after a known admission and before commit invocation,
        # or after actor.commit explicitly guarantees no commit. The actor
        # abort is idempotent; even a successful response is reconciled by
        # authoritative record before releasing a terminal snapshot.
        self._phase='ABORTING'
        try:
            self._actor.abort(self.scope,request)
        except Exception:
            pass
        finally:
            self._phase='UNRESOLVED'

    def propose(self,current,experience,outcome=None,*,admission_token):
        with self._lock:
            req,i,e,o,v=self._offer(current,experience,outcome)
            anchor=self._anchor; self._attempt=req; self._phase='ADMITTING'
            try:
                response=self._actor.admit(self.scope,admission_token,anchor,req)
            except BaseException:
                self._phase='UNRESOLVED'
                raise  # admission outcome unknown; do not simulate or retry
            if response is False:
                # Explicit actor contract: False means no consumption.
                # Verify the callback did not drift the local base before idle.
                try:
                    self._state_guard()
                except BaseException:
                    self._phase='UNRESOLVED'
                    raise
                self._attempt=None; self._phase='IDLE'
                raise ValueError('admission refused before simulate')
            if response is not True:
                self._phase='UNRESOLVED'
                raise ValueError('ambiguous admission acknowledgment')
            self._phase='SIMULATING'
            try:
                self._state_guard()
                ch=tensor_id(i,(self._window,1,self._c.connectivity.n_pre),torch.float32)
                need(bool(((0<=i)&(i<=5000)).all()),'current cap after admission')
                v=validate_offer(e,o,scope=self.scope,ledger=self._record['ledger'],native=self._native,window=self._window,current=ch)
                need(anchor==self._anchor and self._attempt==req and req==fingerprint({'schema':'admission-v1','anchor':anchor,'experience':e,'outcome':o,'current':ch}),'admitted offer drift')
                prior,h=restored_native(self._record['native'],self._c,len(self._record['ledger'])*self._window)
                need(h==self._native,'native drift')
                m=i.new_zeros((self._window,1)); m[0,0]=v
                trace=self._sim.simulate(i,initial_state=prior,modulator=m)  # sole native invocation
                self._state_guard()
                trace_digest,output=trace_id(trace,self._window,self._c.connectivity.n_pre)
                native=trace.final_state.to_sections(self._c)
                _,after=restored_native(native,self._c,e['step']+self._window)
                before_w=self._record['native'][CIRCUIT]['plasticity']['weights_nS']
                after_w=native[CIRCUIT]['plasticity']['weights_nS']; inh=self._c.connectivity.is_inhibitory
                need(torch.equal(before_w.view(torch.int32)[:,inh],after_w.view(torch.int32)[:,inh]),'inhibition changed')
                if v==0.0:
                    need(torch.equal(before_w.view(torch.int32),after_w.view(torch.int32)),'zero reward changed weight words')
                ledger=deepcopy(self._record['ledger']); ledger.append({'experience':e,'outcome':o,'native_after':after,'trace':trace_digest})
                result={'scope':self.scope,'ledger':ledger,'native':native}
                candidate,_,_=checked_record(result,self.scope,self._c,self._window,self._genesis)
                self._pending=(req,candidate,result,output)
                self._phase='STAGED'
                return candidate
            except BaseException:
                self._terminal_abort(req)
                raise

    def staged_record(self,candidate_digest):
        """Copy for external review, not authoritative publication."""
        with self._lock:
            need(self._phase=='STAGED' and self._pending is not None and digest_ok(candidate_digest) and candidate_digest==self._pending[1],'no matching staged record')
            return deepcopy(self._pending[2])

    def _verify_stage(self,staged):
        self._state_guard()
        need(self._pending is staged and self._attempt==staged[0],'staged identity drift')
        req,candidate,record,output=staged
        h,_,_=checked_record(record,self.scope,self._c,self._window,self._genesis)
        need(h==candidate and record['ledger'][:-1]==self._record['ledger'] and len(record['ledger'])==len(self._record['ledger'])+1,'staged candidate drift')
        entry=record['ledger'][-1]; e=entry['experience']
        need(req==fingerprint({'schema':'admission-v1','anchor':self._anchor,'experience':e,'outcome':entry['outcome'],'current':e['current']}),'staged request drift')
        need(trace_payload_id(output,self._window,self._c.connectivity.n_pre)==entry['trace'],'owned trace drift')
        return entry['trace']

    def commit(self,grant,candidate_digest):
        with self._lock:
            need(self._phase=='STAGED' and self._pending is not None,'no staged candidate')
            staged=self._pending; req,candidate,record,output=staged
            # A digest mismatch is a non-consuming preflight refusal, prior
            # to any actor call. Caller may present the original digest later.
            need(digest_ok(candidate_digest) and candidate_digest==candidate,'candidate mismatch')
            self._phase='COMMIT_CHECK'
            try:
                trace_digest=self._verify_stage(staged)
                commit_record=deepcopy(record)
                h,_,_=checked_record(commit_record,self.scope,self._c,self._window,self._genesis)
                need(h==candidate,'commit copy drift')
            except BaseException:
                self._terminal_abort(req)  # nothing committed
                raise
            self._phase='COMMITTING'
            try:
                response=self._actor.commit(self.scope,grant,self._anchor,req,candidate,commit_record)
            except BaseException:
                self._phase='UNRESOLVED'
                raise  # commit may have been successful; never abort or rerun
            if response is False:
                self._terminal_abort(req)  # explicit no-commit guarantee
                raise ValueError('commit refused; terminal attempt')
            if response is not True:
                self._phase='UNRESOLVED'
                raise ValueError('ambiguous commit acknowledgment')
            self._phase='READING'
            try:
                anchor,canonical_record=self._actor.read(self.scope)
                need(anchor==candidate,'canonical commit record not visible')
                need(self._verify_stage(staged)==trace_digest,'trace changed during callback')
                loaded=self._checked_load(anchor,canonical_record)
                published={name:t.detach().clone() for name,t in output.items()}
                need(trace_payload_id(published,self._window,self._c.connectivity.n_pre)==trace_digest,'publication trace copy drift')
                self._verify_stage(staged)
                self._install(loaded)
            except BaseException:
                self._phase='UNRESOLVED'
                raise  # commit already acknowledged; read-only recovery only
            self._pending=None; self._attempt=None; self._phase='IDLE'
            return published

    def reconcile(self):
        """No numerical work or recovered trace publication; canonical state only."""
        with self._lock:
            need(self._phase=='UNRESOLVED' and self._attempt is not None,'no unresolved attempt')
            attempt=self._attempt; staged=self._pending; prior=self._anchor
            self._phase='RESOLVING'
            try:
                status,anchor,record=self._actor.resolve(self.scope,attempt)
                need(type(status) is str,'authority terminal status')
                if status=='COMMITTED':
                    # Even if in-process trace bytes changed or were lost,
                    # only the independently anchored canonical state is
                    # recovered. This method never returns a trace.
                    need(staged is not None and anchor==staged[1],'unknown committed candidate')
                    loaded=self._checked_load(anchor,record)
                    next_phase='IDLE'
                elif status=='ABORTED':
                    need(anchor==prior,'aborted result advanced anchor')
                    loaded=self._checked_load(anchor,record)
                    next_phase='TERMINAL'
                else:
                    raise ValueError('unresolved authority record')
                self._config_guard()
                self._install(loaded)
            except BaseException:
                self._phase='UNRESOLVED'
                raise
            self._pending=None; self._attempt=None; self._phase=next_phase
            return status

    def snapshot(self):
        with self._lock:
            need(self._phase in ('IDLE','TERMINAL') and self._pending is None and self._attempt is None,'pending grant cannot cross checkpoint')
            self._state_guard()
            return self._anchor,deepcopy(self._record)
