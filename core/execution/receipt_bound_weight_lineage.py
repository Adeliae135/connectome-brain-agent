"""Manufactured TRAIN weight lineage and separately authorized fixed evaluation.

No live actor, durable recovery, task generator, labels, scores or learner
HELD role. ReceiptBoundLearningSession and native numerical APIs unchanged.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,replace
from hashlib import sha256
import json
import struct
from threading import RLock

import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration,HeterogeneousCircuitState
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession,NATIVE,CIRCUIT,TRACE_FIELDS,
    canonical,fingerprint,need,fields,digest_ok,identity,integer,tensor_id,
    checked_config,checked_record,initial_native,native_id,trace_payload_id,check_precision,
)

MAX_EVAL_CASES=123
MAX_EVAL_CASE_STEPS=32
MAX_EVAL_TOTAL_STEPS=3936


@dataclass(frozen=True)
class TrainEpisode:
    plan_sha: str
    arm: str
    seed: str
    stage: str
    ordinal: int
    prior_export: str | None
    task_id: str
    authority_id: str
    session_id: str
    source_id: str
    mapping_version: str
    window_steps: int
    expected_windows: int
    kind: str='TRAIN_EPISODE'

    def validate(self):
        need(type(self) is TrainEpisode and digest_ok(self.plan_sha)
             and all(identity(x) for x in (self.arm,self.seed,self.task_id,self.authority_id,
                                           self.session_id,self.source_id,self.mapping_version))
             and type(self.stage) is str and self.stage in ('A','B') and integer(self.ordinal,0,63)
             and integer(self.window_steps,1,16)
             and ((self.ordinal==0 and self.prior_export is None)
                  or (self.ordinal>0 and digest_ok(self.prior_export))),
             'TRAIN episode identity')
        need(type(self.kind) is str and
             ((self.kind=='TRAIN_EPISODE' and integer(self.expected_windows,1,64))
              or (self.kind=='INITIAL_FIXED' and self.ordinal==0 and self.stage=='A'
                  and integer(self.expected_windows,0,0))),
             'episode kind/window bound')

    def scope(self,c):
        self.validate()
        need(type(c) is HeterogeneousCircuitConfiguration and digest_ok(c.provenance_fingerprint),
             'TRAIN configuration identity')
        return fingerprint({'schema':'receipt-bound-synthetic-v1','authority':self.authority_id,
                            'session':self.session_id,'source':self.source_id,'mapping':self.mapping_version,
                            'provenance':c.provenance_fingerprint,'config':c.fingerprint(),
                            'window':self.window_steps,'dtype':'float32','device':'cpu','batch':1})


@dataclass(frozen=True)
class WeightExport:
    # Immutable bytes, not a mutable model checkpoint or a grant.
    episode: TrainEpisode
    metadata: bytes
    weights: bytes
    digest: str


def _structure(c):
    """Ordered immutable dynamics/graph geometry, excluding weights/provenance/rule."""
    g=c.connectivity; spans=[]
    return fingerprint({'neurons':c.neurons.fingerprint(dt_ms=c.dt_ms,substeps=c.substeps),
                        'n_pre':g.n_pre,'n_post':g.n_post,'dt_ms':c.dt_ms,'substeps':c.substeps,
                        'conductance':asdict(c.conductance),'delays':list(c.delay_steps),
                        'pre':tensor_id(g.pre_indices,(g.edge_count,),torch.int64,spans),
                        'post':tensor_id(g.post_indices,(g.edge_count,),torch.int64,spans),
                        'polarity':tensor_id(g.is_inhibitory,(g.edge_count,),torch.bool,spans)})


def _rule(c):
    return fingerprint({'plasticity':asdict(c.plasticity_parameters),
                        'excitatory_budget_nS':c.excitatory_budget_nS})


def _owned_train(config,episode):
    need(type(config) is HeterogeneousCircuitConfiguration and type(episode) is TrainEpisode,
         'TRAIN configuration or episode type')
    episode.validate()
    return checked_config(config,config.provenance_fingerprint,episode.window_steps)


def _genesis(c,scope,window):
    native=initial_native(c)
    nh=native_id(native,c,0)
    anchor,_,_=checked_record({'scope':scope,'ledger':[],'native':native},scope,c,window,nh)
    return anchor,nh


def _checked_weights(weights,c):
    g=c.connectivity; e=g.edge_count
    wid=tensor_id(weights,(1,e),torch.float32)
    raw=weights.numpy().tobytes(order='C')
    p=c.plasticity_parameters
    need(bool(((weights[:,~g.is_inhibitory]>=p.weight_min)
               &(weights[:,~g.is_inhibitory]<=p.weight_max)).all())
         and torch.equal(weights.view(torch.int32)[0,g.is_inhibitory],
                         g.weights_nS.view(torch.int32)[g.is_inhibitory]),
         'learned weight bounds/inhibitory identity')
    raw_sha=sha256(raw).hexdigest()
    inh_sha=sha256(weights[0,g.is_inhibitory].contiguous().numpy().tobytes(order='C')).hexdigest()
    need(wid==fingerprint({'dtype':'torch.float32','shape':[1,e],'raw_sha256':raw_sha})
         and tensor_id(weights,(1,e),torch.float32)==wid,'weight copy drift')
    return raw,wid,raw_sha,inh_sha


def terminal_candidate(config,episode,anchor,record):
    """Pure candidate inspection. NO authority; actor must inspect its own record."""
    c=_owned_train(config,episode); scope=episode.scope(c)
    genesis,genesis_native=_genesis(c,scope,episode.window_steps)
    h,_,native=checked_record(record,scope,c,episode.window_steps,genesis_native)
    need(digest_ok(anchor) and h==anchor and len(record['ledger'])==episode.expected_windows,
         'terminal TRAIN anchor/window mismatch')
    w=record['native'][CIRCUIT]['plasticity']['weights_nS']
    raw,wid,raw_sha,inh_sha=_checked_weights(w,c)
    if episode.kind=='INITIAL_FIXED':
        need(anchor==genesis and native==genesis_native and
             raw==c.connectivity.weights_nS.numpy().tobytes(order='C'),
             'initial-fixed is not learned training')
    m={'schema':'train-weight-lineage-v1','episode':asdict(episode),'scope':scope,
       'source':c.provenance_fingerprint,'config':c.fingerprint(),'structure':_structure(c),
       'rule':_rule(c),'genesis':genesis,'genesis_native':genesis_native,
       'final_anchor':anchor,'final_native':native,'ledger':fingerprint(record['ledger']),
       'outcomes':fingerprint([e['outcome'] for e in record['ledger']]),
       'weight_tensor':wid,'weight_raw_sha':raw_sha,'inhibitory_sha':inh_sha}
    metadata=canonical(m)
    h2,_,native2=checked_record(record,scope,c,episode.window_steps,genesis_native)
    need(h2==anchor and native2==native and fingerprint(record['ledger'])==m['ledger']
         and fingerprint([e['outcome'] for e in record['ledger']])==m['outcomes']
         and tensor_id(record['native'][CIRCUIT]['plasticity']['weights_nS'],
                       (1,c.connectivity.edge_count),torch.float32)==wid
         and config.fingerprint()==c.fingerprint(),'terminal record/configuration copy drift')
    return WeightExport(episode,metadata,raw,sha256(metadata).hexdigest())


def export_terminal_weights(learner,config,episode,*,authority,terminal_token):
    """One-use independent closure of a settled canonical TRAIN episode.

    authority.close_train(token,candidate) must independently recompute the
    candidate from its actual receipt record and preauthorized plan, close
    the old scope (future admit/open refused), and return the authoritative
    (anchor,record). False/exception/unknown is not a terminal receipt.
    On any attempted closure failure retire the stream; no local retry.
    """
    need(type(learner) is ReceiptBoundLearningSession and authority is not None
         and terminal_token is not None,'explicit terminal authority')
    c=_owned_train(config,episode)
    need(learner.scope==episode.scope(c),'terminal learner scope mismatch')
    anchor,record=learner.snapshot()
    proposal=terminal_candidate(c,episode,anchor,record)
    closed=authority.close_train(terminal_token,proposal)
    need(type(closed) is tuple and len(closed)==2,'terminal closure not confirmed')
    need(terminal_candidate(c,episode,*closed)==proposal,'actor terminal record mismatch')
    need(terminal_candidate(c,episode,*learner.snapshot())==proposal
         and config.fingerprint()==c.fingerprint(),'terminal state drift during closure')
    return proposal


_META_FIELDS=frozenset('schema episode scope source config structure rule genesis genesis_native final_anchor final_native ledger outcomes weight_tensor weight_raw_sha inhibitory_sha'.split())


def _verify_export(seal,config):
    """Local structural verification only. Independent authority must know seal."""
    need(type(seal) is WeightExport and type(seal.metadata) is bytes and type(seal.weights) is bytes
         and 0<len(seal.metadata)<=16384 and digest_ok(seal.digest)
         and sha256(seal.metadata).hexdigest()==seal.digest,'immutable export metadata')
    c=_owned_train(config,seal.episode)
    m=json.loads(seal.metadata)
    fields(m,_META_FIELDS)
    need(canonical(m)==seal.metadata and m['schema']=='train-weight-lineage-v1'
         and m['episode']==asdict(seal.episode),'noncanonical export')
    genesis,gn=_genesis(c,seal.episode.scope(c),seal.episode.window_steps)
    need(m['scope']==seal.episode.scope(c) and m['source']==c.provenance_fingerprint
         and m['config']==c.fingerprint() and m['structure']==_structure(c) and m['rule']==_rule(c)
         and m['genesis']==genesis and m['genesis_native']==gn
         and all(digest_ok(m[k]) for k in ('final_anchor','final_native','ledger','outcomes',
                                           'weight_tensor','weight_raw_sha','inhibitory_sha')),
         'export/config identity mismatch')
    e=c.connectivity.edge_count
    need(len(seal.weights)==4*e and sha256(seal.weights).hexdigest()==m['weight_raw_sha'],
         'immutable weight bytes')
    w=torch.tensor(struct.unpack('<'+str(e)+'f',seal.weights),dtype=torch.float32,device='cpu').reshape(1,e)
    raw,wid,raw_sha,inh_sha=_checked_weights(w,c)
    need(raw==seal.weights and (wid,raw_sha,inh_sha)==(m['weight_tensor'],m['weight_raw_sha'],m['inhibitory_sha']),
         'export weight identity mismatch')
    if seal.episode.kind=='INITIAL_FIXED':
        need(m['final_anchor']==genesis and m['final_native']==gn
             and m['ledger']==fingerprint([]) and m['outcomes']==fingerprint([])
             and raw==c.connectivity.weights_nS.numpy().tobytes(order='C'),
             'initial-fixed export mismatch')
    return c,m,w


def _graph_with_weights(c,w):
    g=c.connectivity
    return SparseConnectivity(g.pre_indices.detach().clone(),g.post_indices.detach().clone(),
                              w[0].detach().clone(),g.is_inhibitory.detach().clone(),g.n_pre,g.n_post)


@dataclass(frozen=True)
class NextTrainProposal:
    episode: TrainEpisode
    previous_export: str
    source: str
    config_fingerprint: str
    scope: str
    genesis: str
    genesis_native: str
    digest: str


def derive_next_train_config(seal,config,next_episode):
    """Pure deterministic next-genesis proposal; not an admission."""
    c,m,w=_verify_export(seal,config); prev=seal.episode
    need(type(next_episode) is TrainEpisode,'next episode type'); next_episode.validate()
    need(prev.kind==next_episode.kind=='TRAIN_EPISODE'
         and next_episode.prior_export==seal.digest and next_episode.plan_sha==prev.plan_sha
         and next_episode.arm==prev.arm and next_episode.seed==prev.seed
         and next_episode.ordinal==prev.ordinal+1 and next_episode.task_id!=prev.task_id
         and (prev.stage=='A' or next_episode.stage=='B')
         and next_episode.authority_id==prev.authority_id and next_episode.session_id!=prev.session_id
         and next_episode.source_id==prev.source_id and next_episode.mapping_version==prev.mapping_version
         and next_episode.window_steps==prev.window_steps,'next lineage mismatch')
    source=fingerprint({'schema':'next-train-weight-source-v1','previous_export':seal.digest,
                        'episode':asdict(next_episode)})
    nxt=checked_config(replace(c,connectivity=_graph_with_weights(c,w),
                               provenance_fingerprint=source),source,next_episode.window_steps)
    need(_structure(nxt)==m['structure'] and _rule(nxt)==m['rule']
         and nxt.connectivity.weights_nS.numpy().tobytes(order='C')==seal.weights,
         'next configuration weight/structure drift')
    scope=next_episode.scope(nxt); genesis,gn=_genesis(nxt,scope,next_episode.window_steps)
    payload={'episode':asdict(next_episode),'previous_export':seal.digest,'source':source,
             'config_fingerprint':nxt.fingerprint(),'scope':scope,'genesis':genesis,'genesis_native':gn}
    return nxt,NextTrainProposal(next_episode,seal.digest,source,nxt.fingerprint(),scope,genesis,gn,
                                 fingerprint({'schema':'next-train-proposal-v1',**payload}))


@dataclass(frozen=True,eq=False)
class NextTrainSession:
    configuration: HeterogeneousCircuitConfiguration  # caller-owned, keep exact
    learner: ReceiptBoundLearningSession
    proposal: NextTrainProposal


def open_next_train(seal,config,next_episode,*,authority,next_token):
    """Act only on distinct external grant and fresh authorized native genesis.

    authorize_next_train must independently know the closed export, reject
    duplicate/reordered/foreign proposals, consume a one-use token and
    return a preauthorized receipt actor for the exact next scope/genesis.
    Existing ReceiptBoundLearningSession performs its normal open; no
    manually imported native checkpoint. Failure/uncertainty is HOLD.
    """
    need(authority is not None and next_token is not None,'explicit next TRAIN authority')
    nxt,proposal=derive_next_train_config(seal,config,next_episode)
    actor=authority.authorize_next_train(next_token,seal,proposal)
    need(actor is not None and all(callable(getattr(actor,k,None))
                                   for k in ('open','admit','commit','abort','read','resolve')),
         'next TRAIN grant not confirmed')
    verified,again=derive_next_train_config(seal,config,next_episode)
    need(again==proposal and verified.fingerprint()==nxt.fingerprint(),'next grant drift')
    l=ReceiptBoundLearningSession(nxt,synthetic_source_sha256=proposal.source,
        authority_id=next_episode.authority_id,session_id=next_episode.session_id,
        source_id=next_episode.source_id,mapping_version=next_episode.mapping_version,
        window_steps=next_episode.window_steps,actor=actor)
    anchor,record=l.snapshot()
    h,_,native=checked_record(record,proposal.scope,nxt,next_episode.window_steps,proposal.genesis_native)
    need(l.scope==proposal.scope and anchor==h==proposal.genesis and native==proposal.genesis_native
         and not record['ledger'],'next TRAIN fresh genesis mismatch')
    need(nxt.fingerprint()==proposal.config_fingerprint
         and nxt.connectivity.weights_nS.numpy().tobytes(order='C')==seal.weights,
         'next TRAIN weight copy')
    _,verified_after_open=derive_next_train_config(seal,config,next_episode)
    need(verified_after_open==proposal,'next genesis drift during open')
    return NextTrainSession(nxt,l,proposal)


@dataclass(frozen=True)
class FrozenEvalSpec:
    plan_sha: str
    eval_id: str
    arm: str
    seed: str
    stage: str
    export_digest: str
    manifest_sha: str
    readout_sha: str
    max_cases: int
    max_case_steps: int
    max_total_steps: int
    profile: str='fixed'
    cut_edges: tuple[int,...]=()

    def validate(self,seal,c):
        need(type(self) is FrozenEvalSpec and all(digest_ok(x) for x in
               (self.plan_sha,self.export_digest,self.manifest_sha,self.readout_sha))
             and all(identity(x) for x in (self.eval_id,self.arm,self.seed,self.stage))
             and self.plan_sha==seal.episode.plan_sha and self.seed==seal.episode.seed
             and self.stage==seal.episode.stage and self.export_digest==seal.digest
             and integer(self.max_cases,1,MAX_EVAL_CASES)
             and integer(self.max_case_steps,1,MAX_EVAL_CASE_STEPS)
             and integer(self.max_total_steps,1,min(MAX_EVAL_TOTAL_STEPS,self.max_cases*self.max_case_steps)),
             'frozen evaluation identity/resource scope')
        # Arm may differ from TRAIN arm for explicitly authorized ablation.
        need(type(self.profile) is str and self.profile in ('fixed','recurrence-cut','inhibitory-cut')
             and type(self.cut_edges) is tuple
             and all(integer(i,0,c.connectivity.edge_count-1) for i in self.cut_edges)
             and tuple(sorted(set(self.cut_edges)))==self.cut_edges
             and ((self.profile=='fixed' and not self.cut_edges) or
                  (self.profile!='fixed' and bool(self.cut_edges))),
             'frozen evaluation ablation')
        if self.cut_edges:
            expected_inhibitory=self.profile=='inhibitory-cut'
            need(all(bool(c.connectivity.is_inhibitory[i].item())==expected_inhibitory
                     for i in self.cut_edges),'frozen ablation polarity')


@dataclass(frozen=True)
class FrozenDescriptor:
    spec: FrozenEvalSpec
    source: str
    config_fingerprint: str
    structure: str
    weights: str
    digest: str


def derive_frozen_config(seal,config,spec):
    """Pure candidate derivation; plasticity removed, no learned state imported."""
    c,m,w=_verify_export(seal,config)
    need(type(spec) is FrozenEvalSpec,'frozen evaluation spec')
    spec.validate(seal,c)
    if spec.cut_edges:
        for edge in spec.cut_edges:
            w[0,edge]=0.
    source=fingerprint({'schema':'frozen-eval-source-v1','export':seal.digest,'spec':asdict(spec)})
    fixed=replace(c,connectivity=_graph_with_weights(c,w),plasticity_parameters=None,
                  excitatory_budget_nS=None,provenance_fingerprint=source)
    need(_structure(fixed)==m['structure'] and fixed.plasticity_parameters is None,
         'frozen evaluation structure')
    wid=tensor_id(fixed.connectivity.weights_nS,(fixed.connectivity.edge_count,),torch.float32)
    payload={'spec':asdict(spec),'source':source,'config_fingerprint':fixed.fingerprint(),
             'structure':m['structure'],'weights':wid}
    descriptor=FrozenDescriptor(spec,source,fixed.fingerprint(),m['structure'],wid,
                                fingerprint({'schema':'frozen-eval-descriptor-v1',**payload}))
    return fixed,descriptor


def evaluation_observation_id(spec,case_id,current_digest,steps,query_step):
    """Only input identity/clock; no label, answer, outcome or reward."""
    need(type(spec) is FrozenEvalSpec and identity(case_id) and digest_ok(current_digest)
         and integer(steps,1,spec.max_case_steps)
         and (query_step is None or integer(query_step,0,steps-1)),
         'evaluation observation identity')
    return fingerprint({'schema':'frozen-eval-observation-v1','manifest':spec.manifest_sha,
                        'case_id':case_id,'current':current_digest,'steps':steps,'query_step':query_step})


@dataclass(frozen=True)
class EvalQuery:
    role: str
    case_id: str
    observation_digest: str
    current_digest: str
    steps: int
    query_step: int | None

    def validate(self,spec):
        need(type(self) is EvalQuery and type(self.role) is str and self.role=='EVAL_ONLY'
             and identity(self.case_id) and digest_ok(self.observation_digest) and digest_ok(self.current_digest)
             and integer(self.steps,1,spec.max_case_steps)
             and (self.query_step is None or integer(self.query_step,0,self.steps-1)),
             'evaluation input-only query')
        need(self.observation_digest==evaluation_observation_id(
                 spec,self.case_id,self.current_digest,self.steps,self.query_step),
             'evaluation observation digest differs from input-only identity')


@dataclass(frozen=True)
class EvalRequest:
    descriptor_digest: str
    query: EvalQuery
    digest: str


def evaluation_request(descriptor,query):
    """Independent evaluator can construct the expected input-only request."""
    need(type(descriptor) is FrozenDescriptor and type(query) is EvalQuery,
         'evaluation request type')
    query.validate(descriptor.spec)
    return EvalRequest(descriptor.digest,query,
        fingerprint({'schema':'frozen-eval-request-v1','descriptor':descriptor.digest,'query':asdict(query)}))


@dataclass(frozen=True)
class EvalReceipt:
    request_digest: str
    descriptor_digest: str
    trace_digest: str
    fixed_state_digest: str
    steps: int
    digest: str


@dataclass(frozen=True,eq=False)
class FrozenCaseResult:
    receipt: EvalReceipt
    # Caller-owned mutable trace copies. No learned/native state or labels.
    trace: dict


def _fixed_state_digest(state,c,steps):
    need(type(state) is HeterogeneousCircuitState and state.plasticity is None
         and state.neuron.logical_step==steps,'fixed evaluation state')
    sections=state.to_sections(c)
    fields(sections,{NATIVE,CIRCUIT})
    a,b=sections[NATIVE],sections[CIRCUIT]
    common={'schema_version','logical_step','config_fingerprint'}
    fields(a,common|{'neuron_ids','voltage_mV','adaptation_pA'})
    fields(b,common|{'excitatory_nS','inhibitory_nS','pending_excitatory_nS','pending_inhibitory_nS'})
    need(integer(a['schema_version'],1,1) and integer(b['schema_version'],1,1)
         and integer(a['logical_step'],steps,steps) and integer(b['logical_step'],steps,steps)
         and a['config_fingerprint']==c.neurons.fingerprint(dt_ms=c.dt_ms,substeps=c.substeps)
         and b['config_fingerprint']==c.fingerprint()
         and tuple(a['neuron_ids'])==c.neurons.neuron_ids,'fixed state clock/config')
    n=c.connectivity.n_pre; d=c.max_delay; spans=[]
    digests={name:tensor_id(obj[name],shape,torch.float32,spans) for obj,name,shape in (
        (a,'voltage_mV',(1,n)),(a,'adaptation_pA',(1,n)),
        (b,'excitatory_nS',(1,n)),(b,'inhibitory_nS',(1,n)),
        (b,'pending_excitatory_nS',(d,1,n)),(b,'pending_inhibitory_nS',(d,1,n)))}
    return fingerprint({'schema':'fixed-eval-native-state-v1','step':steps,
                        'config':b['config_fingerprint'],'neuron_config':a['config_fingerprint'],
                        'neurons':a['neuron_ids'],'sections':digests})


class FrozenEvaluator:
    """Separate input-only fixed evaluation, not a TRAIN receipt session.

    Independent authority must know the closed TRAIN export, evaluator-only
    manifest and exact case/input/query. admit_eval(token,seal,descriptor,request)
    consumes one case only if independently permitted. complete_eval(request,
    receipt) confirms the normal result digest; it receives no response,
    target, score, or learning signal. No query retry or recovered trace on
    invalid/ambiguous/failed operation. Trusted synchronous in-process
    reference only; no production durability claim.
    """
    def __init__(self,seal,config,spec,*,authority):
        need(authority is not None,'explicit frozen evaluation authority')
        self._config,self._descriptor=derive_frozen_config(seal,config,spec)
        self._seal=seal; self._authority=authority
        self._export_digest=seal.digest
        self._descriptor_digest=self._descriptor.digest
        self._sim=PreparedFixedCircuit(self._config,recheck_configuration=True)
        self._lock=RLock(); self._phase='IDLE'; self._seen=set(); self._steps=0
        self._guard()

    @property
    def descriptor(self):
        return self._descriptor

    @property
    def phase(self):
        return self._phase

    def _guard(self):
        check_precision(); c=self._config; d=self._descriptor; seal=self._seal
        d.spec.validate(seal,c)
        need(type(seal.metadata) is bytes and 0<len(seal.metadata)<=16384
             and type(seal.weights) is bytes and 0<len(seal.weights)<=1024,
             'frozen export backing drift')
        fields_meta=json.loads(seal.metadata)
        fields(fields_meta,_META_FIELDS)
        need(seal.digest==self._export_digest==sha256(seal.metadata).hexdigest()
             and sha256(seal.weights).hexdigest()==fields_meta['weight_raw_sha']
             and d.digest==self._descriptor_digest==fingerprint({
                 'schema':'frozen-eval-descriptor-v1','spec':asdict(d.spec),'source':d.source,
                 'config_fingerprint':d.config_fingerprint,'structure':d.structure,'weights':d.weights})
             and c.plasticity_parameters is None and c.excitatory_budget_nS is None
             and c.fingerprint()==d.config_fingerprint==self._sim.config_fingerprint
             and _structure(c)==d.structure
             and tensor_id(c.connectivity.weights_nS,(c.connectivity.edge_count,),torch.float32)==d.weights,
             'frozen fixed configuration drift')

    def run_case(self,query,current,*,evaluation_token):
        with self._lock:
            need(self._phase=='IDLE','frozen evaluator not idle')
            self._phase='CHECKING'
            try:
                self._guard()
                need(type(query) is EvalQuery and evaluation_token is not None,'input-only evaluation')
                request=evaluation_request(self._descriptor,query); spec=self._descriptor.spec
                need(query.case_id not in self._seen and len(self._seen)<spec.max_cases
                     and self._steps+query.steps<=spec.max_total_steps,'frozen case replay or budget')
                n=self._config.connectivity.n_pre; shape=(query.steps,1,n)
                need(tensor_id(current,shape,torch.float32)==query.current_digest,'evaluation current identity')
                owned=current.detach().clone()
                need(tensor_id(owned,shape,torch.float32)==query.current_digest
                     and bool(((owned>=0.)&(owned<=5000.)).all()),'evaluation current copy/bounds')
                self._phase='ADMITTING'
                need(self._authority.admit_eval(evaluation_token,self._seal,self._descriptor,request) is True,
                     'frozen evaluation admission not confirmed')
                self._seen.add(query.case_id); self._steps+=query.steps
                self._guard()
                need(evaluation_request(self._descriptor,query)==request
                     and tensor_id(owned,shape,torch.float32)==query.current_digest,
                     'evaluation admitted input drift')
                self._phase='SIMULATING'
                # Sole numerical invocation, independent of any TRAIN actor.
                # No modulation, learner, historical state, label or outcome.
                trace=self._sim.simulate(owned,initial_state=None)
                raw={name:getattr(trace,name) for name in TRACE_FIELDS}
                td=trace_payload_id(raw,query.steps,n)
                copied={name:t.detach().clone() for name,t in raw.items()}
                need(trace_payload_id(copied,query.steps,n)==td,'frozen trace copy drift')
                sd=_fixed_state_digest(trace.final_state,self._config,query.steps)
                payload={'request_digest':request.digest,'descriptor_digest':self._descriptor.digest,
                         'trace_digest':td,'fixed_state_digest':sd,'steps':query.steps}
                receipt=EvalReceipt(**payload,digest=fingerprint({'schema':'frozen-eval-receipt-v1',**payload}))
                self._guard()
                self._phase='COMPLETING'
                need(self._authority.complete_eval(request,receipt) is True,'frozen result not confirmed')
                self._guard()
                need(evaluation_request(self._descriptor,query)==request
                     and asdict(receipt)=={**payload,'digest':fingerprint({'schema':'frozen-eval-receipt-v1',**payload})}
                     and tensor_id(owned,shape,torch.float32)==query.current_digest
                     and trace_payload_id(copied,query.steps,n)==td and trace_payload_id(raw,query.steps,n)==td
                     and _fixed_state_digest(trace.final_state,self._config,query.steps)==sd,
                     'frozen result drift after confirmation')
                self._phase='IDLE'
                return FrozenCaseResult(receipt,copied)
            except BaseException:
                self._phase='TERMINAL'
                raise
