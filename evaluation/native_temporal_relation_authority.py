"""Prospective external authority helpers for a fabricated relation task.

No actual task instances, renderer, receipt actor, durable service, labels
in native state, evaluator run or score on import. The independent owner
must provide/verify the actual actor and sealed manifests. Requires the
exact reviewed #661 lineage/fixed evaluator API, not a private native path.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import math
import struct
from threading import RLock

import torch

from core.execution.receipt_bound_learning import (
    canonical,fingerprint,digest_ok,identity,integer,fields,checked_config,initial_native,
    native_id,checked_record,tensor_id,trace_payload_id,validate_offer,
)
from core.execution.receipt_bound_weight_lineage import (
    TrainEpisode,WeightExport,NextTrainProposal,terminal_candidate,derive_next_train_config,
    FrozenEvalSpec,FrozenDescriptor,EvalRequest,EvalReceipt,FrozenCaseResult,EvalQuery,
    derive_frozen_config,evaluation_observation_id,evaluation_request,
)
from evaluation.native_temporal_relation_plan import (
    PROTOCOL,TRAIN_SEEDS,TRAIN_ARMS,ACTIONS,TrainSlot,validate_train_slots,
    InputCommitment,manifest_digest,EvaluatorRecipe,validate_commitments,
    validate_memoryless_commitments,validated_training_signatures,require,
)


@dataclass(frozen=True)
class TrainLanePlan:
    plan_sha: str
    arm: str
    seed: str
    authority_id: str
    source_id: str
    mapping_version: str
    initial_config_fingerprint: str
    initial_source_sha: str
    schedule_sha: str
    slots: tuple[TrainSlot,...]

    def validate(self):
        require(type(self) is TrainLanePlan and all(digest_ok(x) for x in
                    (self.plan_sha,self.initial_config_fingerprint,self.initial_source_sha,self.schedule_sha))
                and type(self.arm) is str and self.arm in TRAIN_ARMS
                and type(self.seed) is str and self.seed in TRAIN_SEEDS
                and all(identity(x) for x in (self.authority_id,self.source_id,self.mapping_version)),
                'TRAIN lane plan identity')
        validate_train_slots(self.slots,self.seed)
        require(self.schedule_sha==fingerprint({'schema':'relation-train-schedule-v1',
                    'protocol':PROTOCOL,'slots':[asdict(slot) for slot in self.slots]}),
                'independently sealed TRAIN schedule digest')

    def episode(self,ordinal,prior_export):
        self.validate()
        require(integer(ordinal,0,15) and ((ordinal==0 and prior_export is None)
                or (ordinal>0 and digest_ok(prior_export))),'TRAIN lineage ordinal')
        slot=self.slots[ordinal]
        session=fingerprint({'schema':'relation-train-session-v1','plan':self.plan_sha,
                             'arm':self.arm,'seed':self.seed,'ordinal':ordinal,
                             'prior_export':prior_export})
        return TrainEpisode(self.plan_sha,self.arm,self.seed,slot.phase,ordinal,prior_export,
            slot.task_id(),self.authority_id,session,self.source_id,self.mapping_version,
            8,slot.expected_windows)


def action_command_digest(task_id,answer):
    require(identity(task_id) and type(answer) is str and answer in ACTIONS,'typed applied answer')
    return fingerprint({'schema':'relation-action-command-v1','task_id':task_id,'answer':answer})


def quiet_reward_command_digest(task_id):
    require(identity(task_id),'reward buffer task identity')
    return fingerprint({'schema':'relation-reward-buffer-command-v1','task_id':task_id})


def observation_digest(task_id,experience):
    """Exact actor observation envelope. No label, scored outcome or answer field."""
    return fingerprint({'schema':'relation-train-observation-v1','task_id':task_id,
                        'scope':experience['scope'],'sequence':experience['seq'],
                        'action':experience['action'],'ack':experience['ack'],
                        'observed_ns':experience['observed_ns'],'applied':experience['applied'],
                        'current':experience['current']})


class PlannedTrainAuthority:
    """Independent in-process TRAIN plan/lineage registry.

    Actor factory is separately trusted, not supplied by the model per
    request. Actor must implement standard native receipt methods plus
    close_episode(scope,anchor,export_digest) -> authoritative (anchor,record),
    read_applied_choice(scope,action_id) -> (actual_answer,observed_current),
    read_reward_window(scope,action_id) -> (observed_target_experience,current,issued_ns).
    These must be independently actor-owned actual observations; the
    registry never accepts caller-declared reward or arbitrary native state.
    The task-specific actor/renderer is a remaining prerequisite.
    """
    def __init__(self,lane,configuration,*,actor_factory):
        require(type(lane) is TrainLanePlan and callable(actor_factory),'independent TRAIN plan/factory')
        lane.validate(); ep=lane.episode(0,None)
        self._config=checked_config(configuration,configuration.provenance_fingerprint,8)
        require(self._config.connectivity.n_pre==16 and self._config.connectivity.edge_count==30
                and self._config.fingerprint()==lane.initial_config_fingerprint
                and self._config.provenance_fingerprint==lane.initial_source_sha,
                'preregistered TRAIN relation configuration')
        self._lane=lane; self._factory=actor_factory; self._episode=ep
        self._actor=actor_factory(deepcopy(self._config),ep,lane.slots[0])
        self._check_actor(self._actor)
        self._lock=RLock(); self._phase='INITIAL'; self._closed=[]
        self._terminal_token=None; self._next_token=None; self._feedback=None; self._train_scores=[]

    @staticmethod
    def _check_actor(actor):
        require(actor is not None and all(callable(getattr(actor,k,None)) for k in
          ('open','admit','commit','abort','read','resolve','close_episode','read_applied_choice','read_reward_window')),
          'independently preauthorized receipt actor lacks task boundary')

    def initial(self):
        with self._lock:
            require(self._phase=='INITIAL','initial TRAIN scope already exposed')
            self._phase='ACTIVE'
            return deepcopy(self._config),self._episode,self._actor

    def _record(self):
        scope=self._episode.scope(self._config)
        a,r=self._actor.read(scope)
        gn=native_id(initial_native(self._config),self._config,0)
        h,_,native=checked_record(r,scope,self._config,8,gn)
        require(a==h,'actor canonical TRAIN record mismatch')
        return a,r,native

    def issue_feedback(self):
        """Consume once after an actual committed exploration action receipt.

        Returns only the #657 outcome envelope. True task feedback metadata
        stays in this independent actor registry, never native model state.
        No policy choice or target label is supplied by the model.
        """
        with self._lock:
            require(self._phase=='ACTIVE' and self._feedback is None,'feedback already issued or unavailable')
            self._phase='FEEDBACK_CHECK'
            try:
                ep=self._episode; slot=self._lane.slots[ep.ordinal]
                anchor,record,native=self._record()
                require(len(record['ledger'])==slot.action_sequence+1,
                        'feedback requires actual preceding committed action receipt')
                p=record['ledger'][-1]['experience']
                require(p['role']=='TRAIN' and p['seq']==slot.action_sequence,'TRAIN action receipt chronology')
                actual,action_current=self._actor.read_applied_choice(ep.scope(self._config),p['action'])
                require(type(actual) is str and actual==slot.exploration_action
                        and p['requested']==p['applied']==action_command_digest(ep.task_id,actual)
                        and p['observation_sha']==observation_digest(ep.task_id,p),
                        'actual applied exploration action/observation mismatch')
                aid=tensor_id(action_current,(8,1,16),torch.float32)
                require(aid==p['current'],'actual action effect current identity')
                # An observed applied-action efference pulse, NOT a target
                # label or query answer injected before prediction.
                target_node=13 if actual=='SAME' else 14
                require(float(action_current[0,0,target_node].item())==5000.
                        and int(torch.count_nonzero(action_current).item())==1,
                        'actual applied action observation not declared efference')
                true_value=1. if (actual==('SAME' if slot.context==slot.query else 'DIFFERENT')) else -1.
                mod={'signed':true_value,'zero':0.,'wrong':-true_value}[self._lane.arm]
                target,current,issued_ns=self._actor.read_reward_window(ep.scope(self._config),p['action'])
                require(type(target) is dict and target.get('seq')==slot.reward_sequence
                        and target.get('role')=='TRAIN'
                        and bool((current==0.).all())
                        and target['current']==tensor_id(current,(8,1,16),torch.float32)
                        and target['requested']==target['applied']==quiet_reward_command_digest(ep.task_id)
                        and target['observation_sha']==observation_digest(ep.task_id,target),
                        'independently observed quiet reward window mismatch')
                outcome=dict(schema='outcome-v1',scope=ep.scope(self._config),role='TRAIN',
                     id=fingerprint({'schema':'relation-feedback-id-v1','scope':ep.scope(self._config),
                                     'task_id':ep.task_id,'prior_action':p['action']}),
                     prior_experience=fingerprint(p),prior_action=p['action'],
                     prior_observation_sha=p['observation_sha'],issued_ns=issued_ns,
                     target_experience=fingerprint(target),value_bits=struct.pack('<f',mod).hex())
                validate_offer(target,outcome,scope=ep.scope(self._config),ledger=record['ledger'],
                    native=native,window=8,current=target['current'])
                require(self._record()[0]==anchor,'action authority drift before sealed feedback')
                self._feedback=canonical(outcome)
                self._train_scores.append((ep.task_id,actual,int(true_value),fingerprint(outcome)))
                self._phase='ACTIVE'
                return deepcopy(outcome)
            except BaseException:
                self._phase='HELD'
                raise

    def issue_terminal_token(self):
        with self._lock:
            require(self._phase=='ACTIVE' and self._feedback is not None and self._terminal_token is None,
                    'TRAIN feedback/terminal token boundary')
            a,r,_=self._record()
            require(len(r['ledger'])==self._episode.expected_windows
                    and canonical(r['ledger'][-1]['outcome'])==self._feedback
                    and all(x['outcome'] is None for x in r['ledger'][:-1]),
                    'complete actual reward receipt required')
            terminal_candidate(self._config,self._episode,a,r)
            self._terminal_token=object()
            return self._terminal_token

    def close_train(self,token,candidate):
        with self._lock:
            if (self._phase!='ACTIVE' or self._terminal_token is None
                    or token is not self._terminal_token or type(candidate) is not WeightExport):
                return False
            self._phase='CLOSING'; self._terminal_token=None
            try:
                a,r,_=self._record()
                expected=terminal_candidate(self._config,self._episode,a,r)
                require(expected==candidate and self._feedback is not None
                        and canonical(r['ledger'][-1]['outcome'])==self._feedback,
                        'independent terminal lineage mismatch')
                closed=self._actor.close_episode(self._episode.scope(self._config),a,expected.digest)
                require(type(closed) is tuple and len(closed)==2
                        and terminal_candidate(self._config,self._episode,*closed)==expected,
                        'external old scope closure not confirmed')
                self._closed.append(expected); self._phase='CLOSED'
                return closed
            except BaseException:
                self._phase='HELD'
                raise

    def issue_next_token(self):
        with self._lock:
            require(self._phase=='CLOSED' and self._episode.ordinal<15
                    and self._next_token is None,'next TRAIN token boundary')
            self._next_token=object()
            return self._next_token

    def authorize_next_train(self,token,seal,proposal):
        with self._lock:
            if (self._phase!='CLOSED' or self._next_token is None or token is not self._next_token
                    or type(seal) is not WeightExport or seal!=self._closed[-1]
                    or type(proposal) is not NextTrainProposal):
                return False
            self._phase='NEXT_CHECK'; self._next_token=None
            try:
                ep=self._lane.episode(self._episode.ordinal+1,seal.digest)
                c,expected=derive_next_train_config(self._closed[-1],self._config,ep)
                require(proposal==expected,'independent next scope/genesis mismatch')
                actor=self._factory(deepcopy(c),ep,self._lane.slots[ep.ordinal])
                self._check_actor(actor)
                self._episode=ep; self._config=c; self._actor=actor; self._feedback=None
                self._phase='ACTIVE'
                return actor
            except BaseException:
                self._phase='HELD'
                raise

    def completed_stage_exports(self):
        """External handoff only after both whole TRAIN stages have closed."""
        with self._lock:
            require(self._phase=='CLOSED' and len(self._closed)==16 and len(self._train_scores)==16,
                    'both TRAIN stages must be sealed before evaluation')
            return self._closed[7],self._closed[15]


@dataclass(frozen=True)
class FrozenLanePlan:
    """Independent input-only lane approval; no recipe/label rows."""
    export: WeightExport
    specification: FrozenEvalSpec
    commitments: tuple[InputCommitment,...]


def task_lane_id(seed,stage,arm):
    require(type(seed) is str and seed in TRAIN_SEEDS and stage in ('A','B')
            and arm in ('signed','zero','wrong','initial-fixed','recurrence-cut','inhibitory-cut','memoryless'),
            'registered evaluation lane identity')
    return f'relation-eval-{seed}-{stage}-{arm}'


def validate_signed_derivations(lanes):
    """Bind derived lanes to the exact immutable signed full export."""
    signed={}; derived=[]
    for lane in lanes:
        require(type(lane) is FrozenLanePlan and type(lane.export) is WeightExport
                and type(lane.specification) is FrozenEvalSpec
                and lane.specification.export_digest==lane.export.digest,
                'frozen lane immutable export digest')
        sp=lane.specification; key=(sp.seed,sp.stage)
        if sp.arm=='signed':
            require(key not in signed,'duplicate signed full evaluation lane')
            signed[key]=lane.export
        elif sp.arm in ('recurrence-cut','inhibitory-cut','memoryless'):
            derived.append((key,lane.export))
    for key,export in derived:
        require(key in signed and export.digest==signed[key].digest and export==signed[key],
                'derived lane must use exact signed full immutable export')


def validate_task_lanes(lanes,normal_rows,memoryless_rows):
    """Exact registered task lane set; initial-fixed result is scored once.

    Pure independent plan validation, no HELD generation. The identical
    initial-fixed comparator is referenced for B, never rerun to inflate
    evidence; 65 lanes are below the conservative 70-lane plan cap.
    """
    normal=manifest_digest(normal_rows)
    memoryless=validate_memoryless_commitments(normal_rows,memoryless_rows)
    require(len(normal_rows)==len(memoryless_rows)==123,'complete task input sets')
    expected={task_lane_id(seed,stage,arm) for seed in TRAIN_SEEDS for stage in ('A','B')
              for arm in ('signed','zero','wrong','recurrence-cut','inhibitory-cut','memoryless')}
    expected.update(task_lane_id(seed,'A','initial-fixed') for seed in TRAIN_SEEDS)
    require(type(lanes) is tuple and len(lanes)==len(expected),'complete frozen A/B lane plan')
    seen=set()
    for lane in lanes:
        require(type(lane) is FrozenLanePlan and type(lane.specification) is FrozenEvalSpec
                and type(lane.export) is WeightExport,'registered frozen lane')
        sp=lane.specification; ep=lane.export.episode
        require(sp.eval_id==task_lane_id(sp.seed,sp.stage,sp.arm) and sp.eval_id in expected
                and sp.eval_id not in seen and sp.seed==ep.seed and sp.stage==ep.stage,
                'frozen lane seed/stage/arm identity')
        seen.add(sp.eval_id)
        prior_arm=sp.arm if sp.arm in TRAIN_ARMS else 'signed'
        if sp.arm=='initial-fixed':
            require(ep.kind=='INITIAL_FIXED' and sp.stage=='A','initial-fixed baseline only once')
        else:
            require(ep.kind=='TRAIN_EPISODE' and ep.ordinal==(7 if sp.stage=='A' else 15)
                    and ep.arm==prior_arm,'independently sealed stage TRAIN export')
        if sp.arm=='recurrence-cut':
            require(sp.profile=='recurrence-cut' and sp.cut_edges==(2,3),'declared recurrence ablation only')
        elif sp.arm=='inhibitory-cut':
            require(sp.profile=='inhibitory-cut' and sp.cut_edges==(6,7),'declared inhibition ablation only')
        else:
            require(sp.profile=='fixed' and not sp.cut_edges,'no hidden frozen ablation')
        require(sp.manifest_sha==(memoryless if sp.arm=='memoryless' else normal)
                and manifest_digest(lane.commitments)==sp.manifest_sha and sp.max_cases==123,
                'matched evaluation inputs')
    require(seen==expected,'incomplete registered evaluation lanes')
    validate_signed_derivations(lanes)
    return tuple(sorted(expected))


@dataclass(frozen=True)
class FrozenLaneApproval:
    """Independent exact immutable export and derived descriptor."""
    export: WeightExport
    descriptor: FrozenDescriptor


def approved_export_pairs(approved_exports):
    require(type(approved_exports) is tuple and all(type(x) is tuple and len(x)==2
            and type(x[0]) is WeightExport for x in approved_exports),
            'independent approved export/config pairs')
    approved={s.digest:(s,c) for s,c in approved_exports}
    require(len(approved)==len(approved_exports),'duplicate closed export')
    return approved


def independent_lane_approvals(approved_exports,lanes,expected_lane_ids):
    """Independently derive expected descriptors before registry/queries."""
    approved=approved_export_pairs(approved_exports)
    approvals=[]
    for lane in lanes:
        require(type(lane) is FrozenLanePlan and type(lane.export) is WeightExport
                and type(lane.specification) is FrozenEvalSpec
                and lane.export.digest in approved
                and approved[lane.export.digest][0]==lane.export,
                'unknown independently closed TRAIN export')
        seal,c=approved[lane.export.digest]
        _,desc=derive_frozen_config(seal,c,lane.specification)
        approvals.append(FrozenLaneApproval(seal,desc))
    result=tuple(sorted(approvals,key=lambda x:x.descriptor.spec.eval_id))
    require(tuple(x.descriptor.spec.eval_id for x in result)==tuple(sorted(expected_lane_ids))
            and len(result)==len(set(expected_lane_ids)),
            'complete independent frozen configuration lock')
    return result


def frozen_configuration_digest(approvals):
    """Commit exact full export identity, specification and descriptor."""
    require(type(approvals) is tuple and 1<=len(approvals)<=70
            and all(type(x) is FrozenLaneApproval and type(x.export) is WeightExport
                and type(x.descriptor) is FrozenDescriptor
                and type(x.descriptor.spec) is FrozenEvalSpec
                and type(x.export.metadata) is bytes and type(x.export.weights) is bytes
                and x.descriptor.spec.export_digest==x.export.digest
                and digest_ok(x.export.digest) and digest_ok(x.descriptor.digest)
                for x in approvals),'exact immutable frozen configuration lock')
    ordered=tuple(sorted(approvals,key=lambda x:x.descriptor.spec.eval_id))
    require(len({x.descriptor.spec.eval_id for x in ordered})==len(ordered),
            'duplicate frozen configuration lock lane')
    return fingerprint({'schema':'relation-frozen-configuration-lock-v1',
                        'lanes':[{'episode':asdict(x.export.episode),
                                  'export_digest':x.export.digest,
                                  'metadata_sha':sha256(x.export.metadata).hexdigest(),
                                  'weights_sha':sha256(x.export.weights).hexdigest(),
                                  'descriptor':asdict(x.descriptor)} for x in ordered]})


def spec_digest(spec):
    require(type(spec) is FrozenEvalSpec,'exact frozen specification')
    return fingerprint({'schema':'relation-frozen-specification-v1','spec':asdict(spec)})


@dataclass(frozen=True)
class Prediction:
    case_id: str
    receipt_digest: str
    trace_digest: str
    choice: str
    conjunction_spikes: int
    current_margin_pA: float


def normal_prediction(query,receipt,trace,n):
    """Fixed predeclared relation readout, independent of all targets.

    Call only after exact completed evaluation receipt has been matched
    to independently permitted query. No numerical simulation here.
    """
    require(type(query) is EvalQuery and type(receipt) is EvalReceipt
            and n==16 and receipt.steps==query.steps
            and trace_payload_id(trace,query.steps,n)==receipt.trace_digest,
            'actual normal fixed trace/readout geometry')
    q=query.query_step
    if q is None:
        return Prediction(query.case_id,receipt.digest,receipt.trace_digest,'ABSTAIN',0,0.)
    require(q+3<query.steps,'complete declared query readout window')
    count=int(trace['spikes'][q+1:q+3,0,6:10].sum().item())
    a=float(trace['excitatory_current_pA'][q+2:q+4,0,10].mean().item())
    b=float(trace['excitatory_current_pA'][q+2:q+4,0,11].mean().item())
    margin=abs(a-b)
    require(math.isfinite(a) and math.isfinite(b) and math.isfinite(margin),'finite actual choice currents')
    answer='ABSTAIN' if count!=1 or max(a,b)<=0. or margin<1. else ('SAME' if a>b else 'DIFFERENT')
    return Prediction(query.case_id,receipt.digest,receipt.trace_digest,answer,count,margin)


@dataclass(frozen=True)
class SealedPredictions:
    payload: bytes
    digest: str


class IndependentEvalRegistry:
    """One-use input-only evaluation ledger; no label or score in this class.

    Independently approved exports/configs and all frozen lanes are supplied
    together, AFTER all TRAIN stages. No adding a lane after scoring starts.
    Caller/model may not create its own approval authority; actual authority
    and manifests must be independently reviewed and externally owned.
    """
    def __init__(self,approved_exports,lanes,expected_lane_ids,*,private_target_commitment,
                 require_private_score_lock=False):
        require(type(approved_exports) is tuple and type(lanes) is tuple and type(expected_lane_ids) is tuple
                and 1<=len(lanes)<=70 and len(lanes)==len(expected_lane_ids)
                and len(set(expected_lane_ids))==len(lanes)
                and all(identity(i) for i in expected_lane_ids)
                and digest_ok(private_target_commitment),'predeclared complete evaluation lane set')
        # Each allowed pair is a closed export and actor-owned original config.
        approved=approved_export_pairs(approved_exports)
        require(type(require_private_score_lock) is bool,'private score lock mode')
        self._requires_score_lock=require_private_score_lock
        self._score_claimed=False
        self._lanes={}; self._lock=RLock(); self._sealed=None; self._held=False
        self._private_target_commitment=private_target_commitment
        for lane in lanes:
            require(type(lane) is FrozenLanePlan and type(lane.export) is WeightExport
                    and type(lane.specification) is FrozenEvalSpec
                    and lane.export.digest in approved
                    and approved[lane.export.digest][0]==lane.export,'unknown independently closed TRAIN export')
            seal,c=approved[lane.export.digest]
            spec=lane.specification; eid=spec.eval_id
            require(eid in expected_lane_ids and eid not in self._lanes
                    and manifest_digest(lane.commitments)==spec.manifest_sha
                    and len(lane.commitments)==spec.max_cases
                    and sum(r.steps for r in lane.commitments)<=spec.max_total_steps,
                    'exact locked input manifest and case budget')
            fixed,desc=derive_frozen_config(seal,c,spec)
            queries={}
            for row in lane.commitments:
                obs=evaluation_observation_id(spec,row.case_id,row.current_digest,row.steps,row.query_step)
                q=EvalQuery('EVAL_ONLY',row.case_id,obs,row.current_digest,row.steps,row.query_step)
                queries[row.case_id]=evaluation_request(desc,q)
            self._lanes[eid]=dict(seal=seal,desc=desc,n=fixed.connectivity.n_pre,queries=queries,
                                  tokens={},active=None,completed={},predictions={},steps=0)
        require(sum(len(x['queries']) for x in self._lanes.values())<=8610
                and sum(x['desc'].spec.max_total_steps for x in self._lanes.values())<=275520,
                'global frozen task resource caps')

    @classmethod
    def for_relation_task(cls,approved_exports,lanes,normal_rows,memoryless_rows,*,private_target_commitment):
        # Only independent owner uses this exact preregistered lane gate.
        # Generic constructor also serves tiny non-task boundary tests.
        expected=validate_task_lanes(lanes,normal_rows,memoryless_rows)
        return cls(approved_exports,lanes,expected,private_target_commitment=private_target_commitment,
                   require_private_score_lock=True)

    @property
    def private_target_commitment(self):
        return self._private_target_commitment

    def configuration_lock(self):
        with self._lock:
            return tuple(FrozenLaneApproval(lane['seal'],lane['desc'])
                         for _,lane in sorted(self._lanes.items()))

    def designate_private_scoring(self,approvals,private_target_commitment):
        """One designated registry before any token or execution."""
        with self._lock:
            require(not self._score_claimed and not self._held and self._sealed is None
                    and private_target_commitment==self._private_target_commitment
                    and approvals==self.configuration_lock()
                    and all(not lane['tokens'] and lane['active'] is None
                            and not lane['completed'] and not lane['predictions'] and lane['steps']==0
                            for lane in self._lanes.values()),
                    'exact pre-evaluation configuration and registry designation required')
            self._score_claimed=True

    def confirmed_predictions(self):
        with self._lock:
            require(self._sealed is not None and not self._held,'complete prediction seal unavailable')
            return self._sealed

    def descriptor(self,eval_id):
        with self._lock:
            require(eval_id in self._lanes,'unknown evaluation lane')
            return self._lanes[eval_id]['desc']

    def issue_case_token(self,eval_id,case_id):
        with self._lock:
            require(self._sealed is None and not self._held and eval_id in self._lanes,
                    'evaluation registry held/closed or unknown lane')
            require(not self._requires_score_lock or self._score_claimed,
                    'pre-evaluation private score configuration not designated')
            lane=self._lanes[eval_id]
            require(case_id in lane['queries'] and case_id not in lane['tokens']
                    and case_id not in lane['completed'],'case token already issued or unknown')
            token=object(); lane['tokens'][case_id]=token
            return token,lane['queries'][case_id].query

    def admit_eval(self,token,seal,descriptor,request):
        with self._lock:
            if self._sealed is not None or self._held or token is None:
                return False
            # Locate one actually issued token by object identity, not
            # caller metadata. A malformed use of a known token consumes
            # it and holds the registry; never retry a held candidate.
            matching=[(eid,case) for eid,lane in self._lanes.items()
                      for case,issued in lane['tokens'].items() if issued is token]
            if len(matching)!=1:
                return False
            eid,case=matching[0]; lane=self._lanes[eid]; lane['tokens'][case]=None
            if (type(descriptor) is not FrozenDescriptor or type(request) is not EvalRequest
                    or type(request.query) is not EvalQuery or descriptor.spec.eval_id!=eid
                    or seal!=lane['seal'] or descriptor!=lane['desc'] or request.query.role!='EVAL_ONLY'
                    or lane['queries'].get(case)!=request or lane['active'] is not None
                    or case in lane['completed'] or lane['steps']+request.query.steps>descriptor.spec.max_total_steps):
                self._held=True
                return False
            lane['active']=request; lane['steps']+=request.query.steps
            return True

    def complete_eval(self,request,receipt):
        with self._lock:
            if self._sealed is not None or self._held:
                return False
            if type(request) is not EvalRequest or type(receipt) is not EvalReceipt:
                self._held=True
                return False
            matching=[lane for lane in self._lanes.values() if lane['active']==request]
            if len(matching)!=1:
                self._held=True
                return False
            lane=matching[0]; case=request.query.case_id
            payload=asdict(receipt); digest=payload.pop('digest')
            if (receipt.request_digest!=request.digest or receipt.descriptor_digest!=lane['desc'].digest
                    or receipt.steps!=request.query.steps
                    or not digest_ok(receipt.trace_digest) or not digest_ok(receipt.fixed_state_digest)
                    or digest!=fingerprint({'schema':'frozen-eval-receipt-v1',**payload})):
                self._held=True
                return False
            lane['active']=None; lane['completed'][case]=receipt
            return True

    def capture_prediction(self,eval_id,case_id,result):
        """Independent evaluator verifies actual returned trace, sees no labels."""
        with self._lock:
            require(self._sealed is None and not self._held,'evaluation registry held or sealed')
            try:
                require(eval_id in self._lanes and type(result) is FrozenCaseResult,
                        'normal evaluation result required')
                lane=self._lanes[eval_id]
                require(case_id in lane['completed'] and case_id not in lane['predictions']
                        and result.receipt==lane['completed'][case_id],'completed actual receipt mismatch')
                prediction=normal_prediction(lane['queries'][case_id].query,result.receipt,result.trace,lane['n'])
                lane['predictions'][case_id]=prediction
                return prediction
            except BaseException:
                self._held=True
                raise

    def seal_predictions(self):
        """No partial scoreboard or early label opening."""
        with self._lock:
            require(self._sealed is None and not self._held,'predictions already sealed or held')
            entries=[]
            for eid,lane in sorted(self._lanes.items()):
                require(lane['active'] is None and set(lane['predictions'])==set(lane['completed'])==set(lane['queries']),
                        'all planned lanes/cases/predictions must finish')
                entries.append({'eval_id':eid,'descriptor':lane['desc'].digest,
                                'export_digest':lane['seal'].digest,
                                'spec_digest':spec_digest(lane['desc'].spec),
                                'manifest_sha':lane['desc'].spec.manifest_sha,
                                'predictions':[asdict(v) for _,v in sorted(lane['predictions'].items())]})
            payload=canonical({'schema':'relation-sealed-predictions-v2',
                               'private_target_commitment':self._private_target_commitment,
                               'configuration_lock':frozen_configuration_digest(self.configuration_lock()),
                               'lanes':entries})
            self._sealed=SealedPredictions(payload,sha256(payload).hexdigest())
            return self._sealed


@dataclass(frozen=True)
class PrivateTarget:
    """Independent scorer only, never included in an input manifest or registry."""
    case_id: str
    query_family: str
    family: str
    target: str


def private_target(recipe):
    require(type(recipe) is EvaluatorRecipe,'private evaluator recipe')
    recipe.validate()
    target=('SAME' if recipe.context[0]==recipe.query else 'DIFFERENT') if len(recipe.context)==1 and recipe.query is not None else 'ABSTAIN'
    family=('A' if recipe.query==0 else 'B') if target!='ABSTAIN' else 'negative'
    return PrivateTarget(recipe.case_id(),family,recipe.family,target)


def private_commitment(targets,approvals):
    """Commit targets plus the independently approved exact configuration."""
    require(type(targets) is tuple and len(targets)==123 and all(type(x) is PrivateTarget for x in targets)
            and type(approvals) is tuple and len(approvals)==65,
            'complete independently sealed private score metadata')
    require(len({t.case_id for t in targets})==len(targets),'private target identity')
    return fingerprint({'schema':'relation-private-target-seal-v2',
                        'targets':[asdict(t) for t in sorted(targets,key=lambda t:t.case_id)],
                        'configuration_lock':frozen_configuration_digest(approvals)})


class PrivateScoreConfigurationLock:
    """Independently preapproved immutable configuration, no targets.

    The scorer designates exactly one registry before any case starts.
    This narrow helper is also used by non-task manufactured boundary
    tests; it neither opens private labels nor scores predictions.
    """
    def __init__(self,approvals,private_target_commitment):
        self._digest=frozen_configuration_digest(approvals)
        require(digest_ok(private_target_commitment),'private commitment identity')
        self._approvals=tuple(sorted(approvals,key=lambda x:x.descriptor.spec.eval_id))
        self._commitment=private_target_commitment
        self._registry=None
        self._lock=RLock()

    @property
    def digest(self):
        return self._digest

    def bind_registry(self,registry):
        with self._lock:
            require(self._registry is None and type(registry) is IndependentEvalRegistry
                    and registry.private_target_commitment==self._commitment
                    and registry.configuration_lock()==self._approvals,
                    'exact independently approved registry configuration required')
            registry.designate_private_scoring(self._approvals,self._commitment)
            self._registry=registry

    def verify_complete(self,registry,packet):
        with self._lock:
            require(type(registry) is IndependentEvalRegistry and registry is self._registry
                    and type(packet) is SealedPredictions
                    and registry.private_target_commitment==self._commitment
                    and registry.configuration_lock()==self._approvals
                    and frozen_configuration_digest(registry.configuration_lock())==self._digest
                    and registry.confirmed_predictions()==packet
                    and sha256(packet.payload).hexdigest()==packet.digest,
                    'designated exact independently approved prediction registry required')
            parsed=json.loads(packet.payload)
            fields(parsed,{'schema','private_target_commitment','configuration_lock','lanes'})
            expected={x.descriptor.spec.eval_id:x for x in self._approvals}
            require(parsed['schema']=='relation-sealed-predictions-v2'
                    and parsed['private_target_commitment']==self._commitment
                    and parsed['configuration_lock']==self._digest
                    and set(x['eval_id'] for x in parsed['lanes'])==set(expected)
                    and len(parsed['lanes'])==len(expected),
                    'complete independently locked score lanes')
            for lane in parsed['lanes']:
                fields(lane,{'eval_id','descriptor','export_digest','spec_digest','manifest_sha','predictions'})
                expected_lane=expected[lane['eval_id']]
                desc=expected_lane.descriptor
                require(lane['export_digest']==expected_lane.export.digest
                        and lane['descriptor']==desc.digest
                        and lane['spec_digest']==spec_digest(desc.spec)
                        and lane['manifest_sha']==desc.spec.manifest_sha,
                        'sealed lane descriptor, specification or export drift')
            return parsed


@dataclass(frozen=True)
class BaselineBarrier:
    """Independently verified non-native freeze/prediction roster requirement."""
    plan_sha: str
    private_target_commitment: str
    artifact_ids: tuple[str,...]
    prediction_manifests: tuple[tuple[str,str],...]
    case_ids_sha: str
    digest: str


def baseline_barrier(plan_sha,private_target_commitment,normal_manifest,memoryless_manifest,case_ids):
    require(all(digest_ok(x) for x in (plan_sha,private_target_commitment,normal_manifest,memoryless_manifest))
            and type(case_ids) is tuple and len(case_ids)==123 and len(set(case_ids))==123
            and all(identity(x) for x in case_ids),'complete non-native baseline freeze roster')
    artifacts=[]; predictions=[]
    for seed in TRAIN_SEEDS:
        # Actual ANN SSM fit A/B and replay-assisted B, plus same-feedback
        # trained table and query-only majority A/B. No held fit.
        names=('ann-fit-A','ann-fit-B','ann-replay-B','table-A','table-B',
               'query-majority-A','query-majority-B')
        artifacts.extend(f'{seed}-{x}' for x in names)
        predictions.extend((f'{seed}-{x}',normal_manifest) for x in names)
        predictions.extend((f'{seed}-{x}',memoryless_manifest) for x in ('ann-reset-A','ann-reset-B'))
        predictions.extend((f'{seed}-{x}',normal_manifest) for x in ('persistence','equality-oracle'))
    ids=tuple(sorted(artifacts)); manifests=tuple(sorted(predictions))
    cases=fingerprint({'schema':'relation-baseline-case-ids-v1','cases':sorted(case_ids)})
    payload={'plan_sha':plan_sha,'private_target_commitment':private_target_commitment,
             'artifact_ids':ids,'prediction_manifests':manifests,'case_ids_sha':cases}
    return BaselineBarrier(plan_sha,private_target_commitment,ids,manifests,cases,
                           fingerprint({'schema':'relation-baseline-barrier-v1',**payload}))


class IndependentPrivateScorer:
    """Evaluator-owner private targets, kept separate from registry/model.

    Construct before evaluation from independently validated recipes and
    exact frozen lane manifests. Only the commitment hash is exposed to
    registry. No task label or actual score is returned to a learner.
    """
    def __init__(self,recipes,normal_rows,train_schedules,lanes,memoryless_rows,*,approved_exports):
        train_signatures=validated_training_signatures(train_schedules)
        normal=validate_commitments(recipes,normal_rows,train_signatures)
        expected=validate_task_lanes(lanes,normal_rows,memoryless_rows)
        self._targets=tuple(private_target(r) for r in recipes)
        self._normal=normal
        approvals=independent_lane_approvals(approved_exports,lanes,expected)
        self._commitment=private_commitment(self._targets,approvals)
        self._configuration=PrivateScoreConfigurationLock(approvals,self._commitment)
        self._consumed=False
        plan_ids={lane.specification.plan_sha for lane in lanes}
        require(len(plan_ids)==1,'one independent task plan')
        self._baseline_barrier=baseline_barrier(next(iter(plan_ids)),self._commitment,normal,
            manifest_digest(memoryless_rows),tuple(t.case_id for t in self._targets))
        self._lock=RLock()

    @property
    def commitment(self):
        return self._commitment

    @property
    def required_baselines(self):
        return self._baseline_barrier

    def bind_registry(self,registry):
        """Pre-score designation must occur before any actual inquiry."""
        with self._lock:
            require(not self._consumed,'private scorer already consumed')
            self._configuration.bind_registry(registry)

    def score_once(self,registry,packet,*,baseline_authority,baseline_token):
        """External score-only operation after ALL native/non-native freezes.

        Independent baseline authority must verify actual sealed ANN/table/
        simple-control artifacts and complete input-only predictions against
        the exact roster, case manifests and TRAIN-only source plan, then
        consume its one-use pre-score token. Not a model-supplied digest,
        boolean assertion or actual baseline trainer in this module.
        """
        with self._lock:
            require(not self._consumed,'private scorer already consumed')
            parsed=self._configuration.verify_complete(registry,packet)
            require(baseline_authority is not None and baseline_token is not None,
                    'independent baseline freeze/prediction authority required')
            self._consumed=True  # no scoring retry after uncertain/failure
            require(baseline_authority.confirm_before_private_score(baseline_token,self._baseline_barrier) is True,
                    'complete actual baseline freeze/prediction barrier not confirmed')
            truth={t.case_id:t for t in self._targets}
            rows=[]
            for lane in parsed['lanes']:
                predictions=lane['predictions']
                require({p['case_id'] for p in predictions}==set(truth) and len(predictions)==len(truth),
                        'complete sealed predictions vs private targets')
                counts={}
                for p in predictions:
                    t=truth[p['case_id']]; key=(t.query_family,t.family,t.target)
                    require(p['choice'] in ACTIONS+('ABSTAIN',),'invalid sealed choice')
                    r=counts.setdefault(key,dict(n=0,correct=0,wrong=0,abstain=0,false_confident=0))
                    r['n']+=1
                    if p['choice']=='ABSTAIN':
                        r['abstain']+=1
                        if t.target=='ABSTAIN':
                            r['correct']+=1
                    elif t.target=='ABSTAIN':
                        r['false_confident']+=1; r['wrong']+=1
                    elif p['choice']==t.target:
                        r['correct']+=1
                    else:
                        r['wrong']+=1
                rows.append(dict(eval_id=lane['eval_id'],descriptor=lane['descriptor'],
                                 export_digest=lane['export_digest'],spec_digest=lane['spec_digest'],
                                 manifest_sha=lane['manifest_sha'],
                                 counts=[dict(query_family=k[0],family=k[1],target=k[2],**v)
                                         for k,v in sorted(counts.items())]))
            return {'schema':'relation-private-aggregate-v2','prediction_digest':packet.digest,
                     'configuration_lock':self._configuration.digest,
                    'private_target_commitment':self._commitment,'rows':rows}
