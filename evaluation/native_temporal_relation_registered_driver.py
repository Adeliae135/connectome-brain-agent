"""Prospective registered, externally role-gated delayed relation driver.

No task metadata/case materialization, graph construction, contacts,
grants, process launch, resources, training, inference or score on import.
No default external owner, fake authorization, or CLI that grants itself.
The actual owner must obtain independently authenticated durable task
registration and role permits plus a REAL external hard-resource
supervisor. This file only connects existing separately qualified APIs
under that authority. In-process reference, not a malicious-Python or
remote-process security boundary.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict,dataclass
from threading import RLock

from core.execution.receipt_bound_learning import ReceiptBoundLearningSession,fingerprint,digest_ok,identity
from core.execution.receipt_bound_weight_lineage import (
    WeightExport,FrozenEvalSpec,export_terminal_weights,open_next_train,
)
from evaluation.native_temporal_relation_plan import (
    PROTOCOL,TRAIN_SEEDS,TRAIN_ARMS,ACTIONS,TrainSlot,EvaluatorRecipe,
    validate_train_slots,validated_training_signatures,validate_eval_recipes,manifest_digest,require,
)
from evaluation.native_temporal_relation_authority import (
    TrainLanePlan,PlannedTrainAuthority,FrozenLanePlan,task_lane_id,validate_task_lanes,
)
from evaluation.native_temporal_relation_fixture import (
    WINDOW,relation_configuration,render_evaluator_case,verify_evaluator_case,memoryless_evaluator_case,
)
from evaluation.native_temporal_relation_receipts import (
    IndependentRelationActorFactory,NormalRelationTrainRunner,proposed_initial_fixed_export,
    TaskFrozenOrchestrator,
)
from evaluation.native_temporal_relation_baselines import (
    PREDICTION_NAMES,fit_actual_baselines,predict_baseline_packet,
)
from evaluation.native_temporal_relation_run_authority import (
    ExperimentApproval,IndependentActualTaskAuthority,native_lane_plan_digest,
    NATIVE_TRAIN_WINDOWS,NATIVE_TRAIN_STEPS,
)
from evaluation.native_temporal_relation_hard_resource import (
    HardScopeLease,HardScopeWatch,
)
from evaluation.native_temporal_relation_metrics import CombinedPrivateScore

ROLE_ORDER=('TRAIN_OWNER','EVALUATOR_OWNER','PRIVATE_SCORE_OWNER')


def _git_id(value):
    return type(value) is str and len(value)==40 and all(c in '0123456789abcdef' for c in value)


def semantic_scope_key(plan_sha):
    """Stable task scope, deliberately excludes source version, directory and run ID."""
    require(digest_ok(plan_sha),'registered fixed scientific plan identity')
    return fingerprint({'schema':'relation-registered-once-scope-v1','protocol':PROTOCOL,'plan_sha':plan_sha})


@dataclass(frozen=True)
class ExternalTaskRegistration:
    scope_key: str
    run_id: str
    plan_sha: str
    source_commit: str
    source_tree: str
    source_bundle_sha: str
    approval_digest: str
    environment_id: str
    owner_service_id: str
    owner_registration_receipt_sha: str
    hard_lease_digest: str
    digest: str

    def verify(self,approval,lease):
        require(type(approval) is ExperimentApproval and type(lease) is HardScopeLease,
                'independent registered task approval and hard scope')
        approval.verify(); lease.verify()
        require(self.scope_key==semantic_scope_key(approval.plan_sha)==lease.scope_key
                and self.run_id==approval.run_id==lease.run_id and self.plan_sha==approval.plan_sha
                and _git_id(self.source_commit) and _git_id(self.source_tree)
                and self.source_bundle_sha==approval.source_bundle_sha
                and self.approval_digest==approval.digest
                and self.environment_id==approval.environment_id==lease.environment_id
                and identity(self.owner_service_id) and digest_ok(self.owner_registration_receipt_sha)
                and self.hard_lease_digest==lease.digest,'exact external registered task/lease binding')
        payload=asdict(self); h=payload.pop('digest')
        require(h==fingerprint({'schema':'relation-external-task-registration-v1',**payload}),
                'exact externally registered task receipt digest')


@dataclass(frozen=True)
class RegisteredRunConfirmation:
    """Actual external authenticated registration claim, never self-issued."""
    registration_digest: str
    scope_key: str
    owner_service_id: str
    external_authority_binding_sha: str
    consumed_scope_receipt_sha: str
    source_closure_verified: bool
    durable_scope_consumed: bool
    source_owner_separate: bool
    role_isolation_verified: bool
    hard_supervisor_verified: bool
    digest: str

    def verify(self,registration):
        require(self.registration_digest==registration.digest and self.scope_key==registration.scope_key
                and self.owner_service_id==registration.owner_service_id
                and all(digest_ok(x) for x in (self.external_authority_binding_sha,self.consumed_scope_receipt_sha))
                and all(v is True for v in (self.source_closure_verified,self.durable_scope_consumed,
                    self.source_owner_separate,self.role_isolation_verified,self.hard_supervisor_verified)),
                'actual independent external registration/one-shot role proof')
        payload=asdict(self); h=payload.pop('digest')
        require(h==fingerprint({'schema':'relation-external-run-confirmation-v1',**payload}),
                'actual external registered run confirmation')


@dataclass(frozen=True)
class RegisteredRoleReceipt:
    scope_key: str
    registration_digest: str
    run_confirmation_digest: str
    role: str
    previous_completion_digest: str | None
    actual_external_permit_sha: str
    consumed_role_receipt_sha: str
    digest: str

    def verify(self,scope_key,registration_digest,run_confirmation_digest,role,previous):
        require(self.scope_key==scope_key and self.registration_digest==registration_digest
                and self.run_confirmation_digest==run_confirmation_digest
                and self.role==role and self.previous_completion_digest==previous
                and all(digest_ok(x) for x in (self.actual_external_permit_sha,self.consumed_role_receipt_sha)),
                'actual registered role receipt scope/order')
        payload=asdict(self); h=payload.pop('digest')
        require(h==fingerprint({'schema':'relation-registered-role-receipt-v1',**payload}),
                'actual registered role receipt digest')


@dataclass(frozen=True)
class RegisteredRoleCompletion:
    scope_key: str
    role: str
    role_receipt_digest: str
    result_digest: str
    external_completion_receipt_sha: str
    digest: str

    def verify(self,receipt,result_digest):
        require(type(receipt) is RegisteredRoleReceipt and self.scope_key==receipt.scope_key
                and self.role==receipt.role and self.role_receipt_digest==receipt.digest
                and self.result_digest==result_digest and digest_ok(result_digest)
                and digest_ok(self.external_completion_receipt_sha),'actual external role completion binding')
        payload=asdict(self); h=payload.pop('digest')
        require(h==fingerprint({'schema':'relation-registered-role-completion-v1',**payload}),
                'actual external role completion digest')


class RoleSequence:
    """Local exact role order, NOT external registration/authorization.

    Only accepts already externally verified receipts. Pure metadata
    guard also exercised by fabricated non-task tests.
    """
    def __init__(self,scope_key,registration_digest,run_confirmation_digest):
        require(all(digest_ok(x) for x in (scope_key,registration_digest,run_confirmation_digest)),
                'registered role sequence identity')
        self._scope=scope_key; self._registration=registration_digest; self._run=run_confirmation_digest
        self._index=0; self._active=None; self._previous=None; self._held=False
        self._permits=set(); self._receipts=set(); self._completions=set(); self._results=set()

    def next_role(self):
        require(not self._held and self._index<len(ROLE_ORDER) and self._active is None,
                'registered role sequence held, active or complete')
        return ROLE_ORDER[self._index],self._previous

    def accept_claim(self,receipt):
        try:
            role,prior=self.next_role()
            require(type(receipt) is RegisteredRoleReceipt,'actual registered role receipt')
            receipt.verify(self._scope,self._registration,self._run,role,prior)
            used=self._permits|self._receipts|self._completions|self._results
            require(receipt.actual_external_permit_sha not in used
                    and receipt.consumed_role_receipt_sha not in used
                    and receipt.actual_external_permit_sha!=receipt.consumed_role_receipt_sha,
                    'registered role permit/receipt reuse')
            self._permits.add(receipt.actual_external_permit_sha)
            self._receipts.add(receipt.consumed_role_receipt_sha); self._active=receipt
        except BaseException:
            self.retire()
            raise

    def accept_completion(self,completion,result_digest):
        try:
            require(not self._held and self._active is not None and type(completion) is RegisteredRoleCompletion,
                    'actual active registered role completion')
            completion.verify(self._active,result_digest)
            used=self._permits|self._receipts|self._completions|self._results
            require(completion.external_completion_receipt_sha not in used and result_digest not in used
                    and completion.external_completion_receipt_sha!=result_digest,
                    'registered role completion receipt reuse')
            self._completions.add(completion.external_completion_receipt_sha); self._results.add(result_digest)
            self._previous=completion.digest; self._active=None; self._index+=1
        except BaseException:
            self.retire()
            raise

    @property
    def active(self):
        require(not self._held and self._active is not None,'no active registered role')
        return self._active

    def retire(self):
        self._held=True


class RegisteredRoleGuard:
    """Requiring a real independently authenticated external service adapter.

    The service must actually validate the registered task and trusted
    authority object binding, durable globally consumed semantic scope,
    role-specific independently issued capabilities, actual owned hard
    supervisor and data-role isolation. Python duck typing/digests are
    not proof of service authentication. No implementation/default
    impersonation of that external service in this module.
    """
    def __init__(self,registration,approval,authority,hard_watch,external_owner,registration_token):
        require(type(registration) is ExternalTaskRegistration and type(approval) is ExperimentApproval
                and type(authority) is IndependentActualTaskAuthority and type(hard_watch) is HardScopeWatch
                and external_owner is not None and registration_token is not None
                and all(callable(getattr(external_owner,k,None)) for k in
                    ('claim_registered_run','consume_registered_role','complete_registered_role','park_registered_run')),
                'independently authenticated registered task owner required')
        registration.verify(approval,hard_watch.lease)
        self._registration=registration; self._hard=hard_watch; self._external=external_owner
        self._authority=authority; self._confirmation=None; self._roles=None; self._held=False
        self._claim_attempted=False; self._busy=False
        try:
            hard=hard_watch.check()
            self._claim_attempted=True
            confirmation=external_owner.claim_registered_run(registration_token,registration,approval,
                                                              authority,hard)
            require(type(confirmation) is RegisteredRunConfirmation,'actual externally claimed registered run')
            confirmation.verify(registration)
            self._confirmation=confirmation
            self._roles=RoleSequence(registration.scope_key,registration.digest,confirmation.digest)
        except BaseException:
            self.park()
            raise

    def claim(self,role,external_role_token):
        entered=False
        try:
            require(not self._held and not self._busy and external_role_token is not None,
                    'actual independent registered role permit/no reentrant claim')
            self._busy=True; entered=True
            expected,previous=self._roles.next_role()
            require(role==expected,'registered role order')
            hard=self._hard.check()
            require(not self._held,'registered role parked during hard check')
            receipt=self._external.consume_registered_role(self._confirmation,external_role_token,
                                                           expected,previous,hard)
            require(not self._held,'registered role parked during external claim')
            self._roles.accept_claim(receipt)
            return self._roles.active
        except BaseException:
            self.park()
            raise
        finally:
            if entered:self._busy=False

    def check_active(self,role):
        entered=False
        try:
            require(not self._held and not self._busy,'registered hard role held or reentrant')
            self._busy=True; entered=True
            require(self._roles.active.role==role,'actual active registered role')
            hard=self._hard.check()
            require(not self._held,'registered role parked during hard check')
            return hard
        except BaseException:
            self.park()
            raise
        finally:
            if entered:self._busy=False

    def complete(self,role,result):
        entered=False
        try:
            require(not self._held and not self._busy,'registered completion held or reentrant')
            self._busy=True; entered=True
            require(self._roles.active.role==role,'actual active registered completion role')
            if role=='TRAIN_OWNER':
                require(type(result) is TrainFrozenProof and result.scope_key==self._registration.scope_key,
                        'actual registered TRAIN freeze proof')
                result.verify()
            elif role=='EVALUATOR_OWNER':
                require(type(result) is EvaluatorFrozenProof and result.scope_key==self._registration.scope_key,
                        'actual registered evaluator freeze proof')
                result.verify()
            else:
                from hashlib import sha256
                require(type(result) is CombinedPrivateScore and type(result.payload) is bytes
                        and sha256(result.payload).hexdigest()==result.digest,
                        'actual registered private score proof')
            hard=self._hard.check()
            require(not self._held,'registered role parked during hard check')
            receipt=self._roles.active
            # Give the independent actual owner the immutable typed
            # result proof, not only a locally asserted result digest.
            # It must also verify its actual external artifact custody.
            completion=self._external.complete_registered_role(self._confirmation,receipt,result,hard)
            require(not self._held,'registered role parked during external completion')
            self._roles.accept_completion(completion,result.digest)
            return completion
        except BaseException:
            self.park()
            raise
        finally:
            if entered:self._busy=False

    def park(self):
        # Preserve external actual consumed scope and uncertainty.
        # No source write, child signal, rollback or retry.
        if self._held:return
        self._held=True; self._hard.retire()
        if self._roles is not None:self._roles.retire()
        try:self._authority.park_native()
        except BaseException:pass
        if self._claim_attempted:
            try:self._external.park_registered_run(self._registration,self._confirmation)
            except BaseException:pass


def propose_registered_train_plans(plan_sha,source_bundle_sha,authority_id,source_id,mapping_version):
    """External owner SOURCE-ONLY materializer/proposal, not actual admission.

    Called ONLY by separately authorized external plan owner before real
    registration, never on import or in learner. No evaluator recipes.
    Exact metadata generation is not an execution, actor or grant.
    """
    require(all(digest_ok(v) for v in (plan_sha,source_bundle_sha))
            and all(identity(v) for v in (authority_id,source_id,mapping_version)),
            'independent external TRAIN plan materialization identity')
    from evaluation.native_temporal_relation_fixture import initial_relation_source
    result=[]
    for seed in TRAIN_SEEDS:
        slots=[]
        for phase,query in (('A',0),('B',1)):
            rows=[(ctx,delay,action) for ctx in (0,1) for delay in (8,16) for action in ACTIONS]
            rows.sort(key=lambda row:fingerprint({'protocol':PROTOCOL,'seed':seed,'phase':phase,
                         'context':row[0],'query':query,'delay':row[1],'exploration_action':row[2]}))
            for context,delay,action in rows:
                slots.append(TrainSlot(seed,phase,len(slots),context,query,delay,action))
        slots=tuple(slots); validate_train_slots(slots,seed)
        schedule=fingerprint({'schema':'relation-train-schedule-v1','protocol':PROTOCOL,
                              'slots':[asdict(slot) for slot in slots]})
        for arm in TRAIN_ARMS:
            source=initial_relation_source(plan_sha,source_bundle_sha,seed,arm,source_id,mapping_version)
            c=relation_configuration(source)
            result.append(TrainLanePlan(plan_sha,arm,seed,authority_id,source_id,mapping_version,
                                        c.fingerprint(),source,schedule,slots))
    return tuple(result)  # not registration or execution authorization


@dataclass(frozen=True)
class TrainFrozenProof:
    scope_key: str
    native_export_digests: tuple[tuple[str,str],...]
    baseline_artifact_digests: tuple[tuple[str,str],...]
    native_windows: int
    native_outer_steps: int
    ann_optimizer_steps: int
    ann_contributions: int
    digest: str

    def verify(self):
        require(digest_ok(self.scope_key) and type(self.native_export_digests) is tuple
                and type(self.baseline_artifact_digests) is tuple
                and len(self.native_export_digests)==len(self.baseline_artifact_digests)==35
                and all(digest_ok(d) for _,d in self.native_export_digests+self.baseline_artifact_digests)
                and len({k for k,_ in self.native_export_digests})==35
                and len({k for k,_ in self.baseline_artifact_digests})==35
                and self.native_windows==1080 and self.native_outer_steps==8640
                and self.ann_optimizer_steps==1920 and self.ann_contributions==20480,
                'exact registered TRAIN freeze inventory')
        fields=asdict(self); h=fields.pop('digest')
        require(h==fingerprint({'schema':'relation-registered-train-frozen-v1',**fields}),
                'exact actual registered TRAIN freeze digest')


@dataclass(frozen=True)
class EvaluatorFrozenProof:
    scope_key: str
    train_frozen_digest: str
    normal_manifest: str
    memoryless_manifest: str
    baseline_packet_digests: tuple[tuple[str,str],...]
    native_completion_digest: str
    native_packet_digest: str
    native_custody_digest: str
    digest: str

    def verify(self):
        require(all(digest_ok(v) for v in (self.scope_key,self.train_frozen_digest,self.normal_manifest,
                    self.memoryless_manifest,self.native_completion_digest,self.native_packet_digest,
                    self.native_custody_digest)) and type(self.baseline_packet_digests) is tuple
                and len(self.baseline_packet_digests)==55
                and len({k for k,_ in self.baseline_packet_digests})==55
                and all(digest_ok(d) for _,d in self.baseline_packet_digests),
                'exact registered evaluator freeze inventory')
        fields=asdict(self); h=fields.pop('digest')
        require(h==fingerprint({'schema':'relation-registered-evaluator-frozen-v1',**fields}),
                'exact actual registered evaluator freeze digest')


def _evaluator_recipes(guard,train_proof,plans):
    """Actual evaluator-owner-only materialization of the fixed approved split.

    Never invoked on import, by TRAIN driver, or ordinary CI. No old
    task inputs, no recipe or private truth to trainer. Public protocol
    is not secrecy against malicious code; real role isolation external.
    """
    require(type(guard) is RegisteredRoleGuard and type(train_proof) is TrainFrozenProof,
            'registered evaluator materialization authority')
    guard.check_active('EVALUATOR_OWNER')
    rows=[]
    for query in (0,1):
        for context in (0,1):
            for cp in (4500,4750):
                for qp in (4500,4750):
                    for distractor in (3,11,19):
                        rows.append(EvaluatorRecipe('F1',(context,),query,24,cp,qp,distractor))
            for delay in (7,9,15,17,23,25):
                rows.append(EvaluatorRecipe('F2',(context,),query,delay,4750,4500,None))
            for delay in (8,16):
                for qp in (4500,4750):
                    for distractor in (3,5):
                        rows.append(EvaluatorRecipe('F3',(context,),query,delay,4750,qp,distractor))
        for delay in (8,16,24):
            rows.append(EvaluatorRecipe('cue-only',(),query,delay,0,5000,None))
            rows.append(EvaluatorRecipe('ambiguous',(0,1),query,delay,5000,5000,None))
    for context in (0,1):
        for delay in (8,16,24):
            rows.append(EvaluatorRecipe('context-only',(context,),None,delay,5000,0,None))
    rows.append(EvaluatorRecipe('no-drive',(),None,8,0,0,None))
    schedules=tuple((seed,plans[seed,'signed'].slots) for seed in TRAIN_SEEDS)
    recipes=tuple(sorted(rows,key=lambda r:r.case_id()))
    validate_eval_recipes(recipes,validated_training_signatures(schedules))
    return recipes


def _export_key(seal):
    ep=seal.episode
    return ep.seed,ep.arm,ep.stage


def _assert_export_pair(actual,expected):
    require(type(actual) is tuple and len(actual)==2 and type(expected) is tuple and len(expected)==2
            and type(actual[0]) is WeightExport and actual[0]==expected[0]
            and actual[1].fingerprint()==expected[1].fingerprint(),
            'exact independently closed registered export/config pair')


def _frozen_lanes(approval,exports,normal_rows,memoryless_rows):
    """Exact evaluator-owner proposals independently checked by authority."""
    indexed={_export_key(seal):(seal,c) for seal,c in exports}
    require(len(indexed)==len(exports)==35,'complete closed learned/initial-fixed exports')
    result=[]
    def lane(seed,stage,arm):
        actual_arm=arm if arm in TRAIN_ARMS+('initial-fixed',) else 'signed'
        seal,_=indexed[seed,actual_arm,stage]
        rows=memoryless_rows if arm=='memoryless' else normal_rows
        profile=arm if arm in ('recurrence-cut','inhibitory-cut') else 'fixed'
        cut=(2,3) if arm=='recurrence-cut' else (6,7) if arm=='inhibitory-cut' else ()
        spec=FrozenEvalSpec(approval.plan_sha,task_lane_id(seed,stage,arm),arm,seed,stage,seal.digest,
                            manifest_digest(rows),approval.native_readout_sha,123,
                            4 if arm=='memoryless' else 32,sum(row.steps for row in rows),profile,cut)
        return FrozenLanePlan(seal,spec,rows)
    for seed in TRAIN_SEEDS:
        for stage in ('A','B'):
            for arm in ('signed','zero','wrong','recurrence-cut','inhibitory-cut','memoryless'):
                result.append(lane(seed,stage,arm))
        result.append(lane(seed,'A','initial-fixed'))
    lanes=tuple(sorted(result,key=lambda x:x.specification.eval_id))
    validate_task_lanes(lanes,normal_rows,memoryless_rows)
    return lanes


class RegisteredRelationDriver:
    """Actual externally registered sequential role driver, no default owner.

    Application/worker is unregistered until independent external
    durable registration and live hard supervisor confirmation. Actual
    IndependentActualTaskAuthority supplied from outside; this driver
    never constructs that owner or fabricates tokens. In-process
    trusted owner roles only, real external task/role isolation required.
    """
    def __init__(self,registration,approval,authority,hard_watch,external_owner,registration_token):
        self._guard=RegisteredRoleGuard(registration,approval,authority,hard_watch,external_owner,registration_token)
        self._approval=approval; self._registration=registration; self._authority=authority
        self._plans=None; self._exports=None; self._train=None; self._evaluation=None
        self._orchestrator=None; self._combined=None
        self._lock=RLock()

    def run_train(self,external_role_token,native_owner_token):
        """TRAIN-owner role only: native 15 lanes, then actual 5 ANN/table fits."""
        with self._lock:
            active_actor=None
            try:
                require(self._train is None and self._evaluation is None and native_owner_token is not None,
                        'registered actual TRAIN role once')
                self._guard.claim('TRAIN_OWNER',external_role_token)
                offered=self._authority.begin_native(native_owner_token)
                require(type(offered) is tuple and len(offered)==15
                        and all(type(p) is TrainLanePlan and type(f) is IndependentRelationActorFactory
                                for p,f in offered),'independent actual native factory roster')
                by={(p.seed,p.arm):(p,f) for p,f in offered}
                require(len(by)==15 and set(by)=={(s,a) for s in TRAIN_SEEDS for a in TRAIN_ARMS}
                        and tuple(sorted((p.seed,p.arm,native_lane_plan_digest(p)) for p,_ in offered))
                            ==self._approval.lane_plan_sha,'registered exact actual native lane plan')
                self._plans={key:pair[0] for key,pair in by.items()}
                stage_pairs=[]; windows=outer=0
                for seed in TRAIN_SEEDS:
                    for arm in TRAIN_ARMS:
                        plan,factory=by[seed,arm]
                        self._guard.check_active('TRAIN_OWNER')
                        initial=relation_configuration(plan.initial_source_sha)
                        require(initial.fingerprint()==plan.initial_config_fingerprint,'registered initial graph')
                        lane=PlannedTrainAuthority(plan,initial,actor_factory=factory)
                        c,episode,actor=lane.initial(); active_actor=actor
                        learner=ReceiptBoundLearningSession(c,synthetic_source_sha256=c.provenance_fingerprint,
                            authority_id=episode.authority_id,session_id=episode.session_id,
                            source_id=episode.source_id,mapping_version=episode.mapping_version,
                            window_steps=episode.window_steps,actor=actor)
                        runner=NormalRelationTrainRunner(learner,actor,c)
                        own_seals=[]
                        for ordinal in range(16):
                            require(episode.ordinal==ordinal and actor is factory.current_actor(episode)
                                    and episode.task_id==plan.slots[ordinal].task_id(),
                                    'registered actual sequential TRAIN actor/scope')
                            for seq in range(episode.expected_windows):
                                self._guard.check_active('TRAIN_OWNER')
                                # Independently owned resource permit BEFORE
                                # actual observed command/reward/normal commit.
                                permit=self._authority.begin_native_window(seed,arm,episode,actor,c)
                                outcome=lane.issue_feedback() if seq==episode.expected_windows-1 else None
                                evidence=runner.run_next(outcome)
                                require(evidence.sequence==seq,'actual registered normal TRAIN window')
                                self._authority.complete_native_window(permit,evidence)
                                windows+=1; outer+=WINDOW
                            token=lane.issue_terminal_token()
                            seal=export_terminal_weights(learner,c,episode,authority=lane,terminal_token=token)
                            actual=actor.closed_export()
                            _assert_export_pair(actual,(seal,c))
                            own_seals.append(seal)
                            if ordinal in (7,15):
                                self._authority.record_stage_closed(seed,arm,episode.stage,actor)
                                stage_pairs.append(actual)
                            if ordinal<15:
                                next_episode=plan.episode(ordinal+1,seal.digest)
                                new_token=lane.issue_next_token()
                                nxt=open_next_train(seal,c,next_episode,authority=lane,next_token=new_token)
                                c=nxt.configuration; learner=nxt.learner; episode=next_episode
                                actor=factory.current_actor(episode); active_actor=actor
                                runner=NormalRelationTrainRunner(learner,actor,c)
                        a,b=lane.completed_stage_exports()
                        require(a==own_seals[7] and b==own_seals[15],'actual completed registered TRAIN A/B')
                        active_actor=None
                require(windows==NATIVE_TRAIN_WINDOWS and outer==NATIVE_TRAIN_STEPS and len(stage_pairs)==30,
                        'complete actual registered native training counts')
                self._authority.seal_all_native()
                # Separately reconstruct exact pure initial-fixed candidate
                # pairs expected independently by external actual authority.
                stage_pairs.extend(proposed_initial_fixed_export(self._plans[seed,'signed'],
                                self._approval.source_bundle_sha) for seed in TRAIN_SEEDS)
                self._exports=tuple(sorted(stage_pairs,key=lambda pair:_export_key(pair[0])))
                require(len(self._exports)==35 and len({_export_key(p[0]) for p in self._exports})==35,
                        'actual registered terminal export roster')
                artifact_ids=[]; opt_steps=contributions=0
                for seed in TRAIN_SEEDS:
                    self._guard.check_active('TRAIN_OWNER')
                    projection,token=self._authority.issue_baseline_fit(seed)
                    # Only actual signed TRAIN allowlisted projection, never
                    # full audit/native state/HELD data supplied to trainer.
                    bundle=fit_actual_baselines(projection,self._approval.plan_sha,
                                self._approval.source_bundle_sha,authority=self._authority,training_token=token)
                    bundle.verify(); opt_steps+=bundle.proposal.optimizer_steps
                    contributions+=bundle.proposal.episode_contributions
                    artifact_ids.extend((a.artifact_id,a.digest) for a in bundle.artifacts)
                require(len(artifact_ids)==35 and opt_steps==1920 and contributions==20480,
                        'actual complete registered ANN/table fit roster')
                fields=dict(scope_key=self._registration.scope_key,
                    native_export_digests=tuple(sorted(('/'.join(_export_key(s)),s.digest) for s,_ in self._exports)),
                    baseline_artifact_digests=tuple(sorted(artifact_ids)),native_windows=windows,
                    native_outer_steps=outer,ann_optimizer_steps=opt_steps,ann_contributions=contributions)
                result=TrainFrozenProof(**fields,digest=fingerprint({'schema':'relation-registered-train-frozen-v1',
                                                                       **fields}))
                # External service verifies ACTUAL terminal proofs/fit
                # artifacts before granting a different evaluator role.
                self._guard.complete('TRAIN_OWNER',result)
                self._train=result
                return result  # only immutable digest roster, no private evaluator inputs
            except BaseException:
                if active_actor is not None:
                    try:active_actor.park()
                    except BaseException:pass
                self._guard.park()
                raise

    def run_evaluator(self,external_role_token,evaluator_owner_token):
        """Evaluator-owner role only after confirmed complete TRAIN freeze."""
        with self._lock:
            try:
                require(type(self._train) is TrainFrozenProof and self._evaluation is None
                        and evaluator_owner_token is not None,'registered actual evaluator role once')
                self._guard.claim('EVALUATOR_OWNER',external_role_token)
                # First actual evaluator metadata/materialization only now.
                # Source fixed recipe protocol independently registered.
                recipes=_evaluator_recipes(self._guard,self._train,self._plans)
                normal=tuple(render_evaluator_case(r) for r in recipes)
                memoryless=tuple(memoryless_evaluator_case(r,x) for r,x in zip(recipes,normal))
                for r,x in zip(recipes,normal):
                    verify_evaluator_case(r,x)
                normal_rows=tuple(x.commitment for x in normal)
                memory_rows=tuple(x.commitment for x in memoryless)
                lanes=_frozen_lanes(self._approval,self._exports,normal_rows,memory_rows)
                self._authority.seal_evaluator(evaluator_owner_token,recipes,normal,memoryless,lanes)
                # Actual independently manifest-bound ANN/table/simple
                # packets; no private truth passed into predictor.
                packets=[]
                for seed in TRAIN_SEEDS:
                    for name in PREDICTION_NAMES:
                        self._guard.check_active('EVALUATOR_OWNER')
                        artifact,cases,token=self._authority.issue_baseline_packet(seed,name)
                        packet=predict_baseline_packet(seed,name,artifact,cases,self._approval.plan_sha,
                                   self._approval.source_bundle_sha,authority=self._authority,prediction_token=token)
                        packet.verify(); packets.append((packet.proposal.packet_id,packet.digest))
                require(len(packets)==55 and len({k for k,_ in packets})==55,
                        'actual complete registered baseline prediction roster')
                approved,actual_lanes,actual_normal,actual_memory,scorer,token=self._authority.issue_frozen_task()
                require(tuple(actual_lanes)==lanes and tuple(actual_normal)==normal and tuple(actual_memory)==memoryless
                        and len(approved)==len(self._exports)==35,'registered actual frozen task handoff')
                actual_pairs={_export_key(s):(s,c) for s,c in approved}
                require(len(actual_pairs)==35,'actual owner closed export roster')
                for pair in self._exports:
                    _assert_export_pair(actual_pairs[_export_key(pair[0])],pair)
                self._guard.check_active('EVALUATOR_OWNER')
                # No generic registry is supplied/created by the driver;
                # exact independently registered task orchestrator owns it.
                orchestrator=TaskFrozenOrchestrator(approved,actual_lanes,actual_normal,actual_memory,scorer,
                    run_id=self._approval.run_id,source_bundle_sha=self._approval.source_bundle_sha,
                    authority=self._authority,admission_token=token)
                completion=orchestrator.run_all()
                fields=dict(scope_key=self._registration.scope_key,train_frozen_digest=self._train.digest,
                    normal_manifest=manifest_digest(normal_rows),memoryless_manifest=manifest_digest(memory_rows),
                    baseline_packet_digests=tuple(sorted(packets)),native_completion_digest=completion.digest,
                    native_packet_digest=completion.packet_digest,native_custody_digest=completion.custody_digest)
                result=EvaluatorFrozenProof(**fields,digest=fingerprint({
                           'schema':'relation-registered-evaluator-frozen-v1',**fields}))
                self._guard.complete('EVALUATOR_OWNER',result)
                self._evaluation=result; self._orchestrator=orchestrator
                return result  # no private targets, packets or case inputs exposed to trainer
            except BaseException:
                self._guard.park()
                raise

    def run_private_score(self,external_role_token,private_score_owner_token):
        """External private score-owner role only, exact actual combined score."""
        with self._lock:
            try:
                require(type(self._evaluation) is EvaluatorFrozenProof and self._combined is None
                        and type(self._orchestrator) is TaskFrozenOrchestrator
                        and private_score_owner_token is not None,'registered actual private score role once')
                self._guard.claim('PRIVATE_SCORE_OWNER',external_role_token)
                export=self._authority.export_pre_score_evidence(private_score_owner_token)
                require(export.seal.artifact_digests==self._train.baseline_artifact_digests
                        and export.seal.prediction_digests==self._evaluation.baseline_packet_digests,
                        'exact registered baseline pre-score owner export')
                self._guard.check_active('PRIVATE_SCORE_OWNER')
                result=self._authority.score_combined(private_score_owner_token,self._orchestrator)
                from hashlib import sha256
                import json
                require(type(result) is CombinedPrivateScore and type(result.payload) is bytes
                        and sha256(result.payload).hexdigest()==result.digest,
                        'actual registered combined private report digest')
                report=json.loads(result.payload)
                require(report['native_packet']==self._evaluation.native_packet_digest
                        and report['baseline_evidence_seal']==export.seal.digest
                        and report['analysis_plan_sha']==self._approval.analysis_plan_sha
                        and report['mechanism_gate_sha']==self._approval.mechanism_gate_sha,
                        'actual combined score evidence scope')
                # Only after external owner confirms actual final role
                # completion may result be reported as a completed task.
                self._guard.complete('PRIVATE_SCORE_OWNER',result)
                self._combined=result
                return result  # private owner only, no model/training feedback
            except BaseException:
                self._guard.park()
                raise
