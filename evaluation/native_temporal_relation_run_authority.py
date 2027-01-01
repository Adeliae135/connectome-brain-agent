"""Prospective trusted external owner for one delayed-relation experiment.

No plans/cases instantiated, native/ANN execution, held recipes inspected,
score, resource probe or authorization on import. This is an in-process
reference for independently authorized owner-only orchestration; not a
security boundary against malicious Python or durable external service.
The actual owner must separately verify source pins, data access and
authorized no-paid CPU execution, mint distinct opaque role permits and
retain this registry outside the learner/trainer.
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
    canonical,fingerprint,digest_ok,identity,integer,checked_record,initial_native,native_id,trace_payload_id,
)
from core.execution.receipt_bound_weight_lineage import EvalQuery,evaluation_observation_id
from evaluation.native_temporal_relation_plan import (
    TRAIN_SEEDS,TRAIN_ARMS,manifest_digest,validated_training_signatures,validate_commitments,require,
)
from evaluation.native_temporal_relation_authority import (
    TrainLanePlan,validate_task_lanes,independent_lane_approvals,frozen_configuration_digest,
    private_target,private_commitment,IndependentPrivateScorer,SealedPredictions,normal_prediction,spec_digest,
)
from evaluation.native_temporal_relation_fixture import (
    N,WINDOW,RenderedCase,verify_relation_configuration,verify_evaluator_case,memoryless_evaluator_case,
)
from evaluation.native_temporal_relation_receipts import (
    IndependentRelationActorFactory,ManufacturedRelationReceiptActor,TrainWindowEvidence,
    proposed_initial_fixed_export,FrozenTaskAdmission,FrozenTaskCompletion,FrozenCaseEvidence,TaskFrozenOrchestrator,
)
from evaluation.native_temporal_relation_baselines import (
    PREDICTION_NAMES,observed_symbols,verify_training_projection,baseline_fit_proposal,BaselineFitBundle,
    verify_fit_custody,baseline_packet_proposal,BaselinePredictionPacket,verify_baseline_packet_custody,
)
from evaluation.native_temporal_relation_metrics import (
    BaselineEvidenceExport,make_baseline_seal,CombinedPrivateScore,combined_private_score,
)

MAX_WALL_NS=1800*10**9
MAX_RSS=1610612736  # 1.5 GiB, conservative peak RSS cap
NATIVE_TRAIN_WINDOWS=1080
NATIVE_TRAIN_STEPS=8640


@dataclass(frozen=True)
class ResourceSample:
    environment_id: str
    monotonic_ns: int
    peak_rss_bytes: int
    cpu_only_confirmed: bool


class OneShotResourceGate:
    """Shared owner gate; any denied/ambiguous sample permanently retires all lanes."""
    def __init__(self,environment_id,probe):
        require(identity(environment_id) and probe is not None and callable(getattr(probe,'sample',None)),
                'independent measured resource probe')
        self._environment_id=environment_id; self._probe=probe
        self.start_ns=None; self.latest_ns=None; self.peak_rss=0; self.held=False

    def check(self):
        require(not self.held,'all actual experiment lanes permanently held')
        try:
            sample=self._probe.sample()
            require(type(sample) is ResourceSample and sample.environment_id==self._environment_id
                    and sample.cpu_only_confirmed is True and type(sample.monotonic_ns) is int
                    and sample.monotonic_ns>0 and integer(sample.peak_rss_bytes,1,MAX_RSS),
                    'actual independent CPU/time/RSS measurement')
            if self.start_ns is None:
                self.start_ns=sample.monotonic_ns
            require((self.latest_ns is None or sample.monotonic_ns>=self.latest_ns)
                    and sample.monotonic_ns-self.start_ns<=MAX_WALL_NS,'actual total wall resource cap')
            self.latest_ns=sample.monotonic_ns; self.peak_rss=max(self.peak_rss,sample.peak_rss_bytes)
        except BaseException:
            self.retire()
            raise

    def retire(self):
        self.held=True


class ProcessPeakRSSProbe:
    """Actual standard-library Linux/macOS peak-resource probe, when invoked.

    External owner must independently authorize/attest the exact CPU-only
    process/environment. No GPU allocator, paid/shared resource, subprocess
    or fallback. Unsupported process/platform HOLD; a verified independent
    equivalent Windows probe would need review. ru_maxrss is conservative
    peak RSS rather than instantaneous sampled current RSS.
    """
    def __init__(self,environment_id,*,cpu_attestation):
        require(identity(environment_id) and cpu_attestation is not None
                and callable(getattr(cpu_attestation,'confirm_cpu_only',None)),'independent resource owner')
        import os
        self._environment_id=environment_id; self._cpu_attestation=cpu_attestation
        self._pid=os.getpid()

    def sample(self):
        import os,sys,time
        require(os.getpid()==self._pid and sys.platform in ('linux','darwin'),
                'unsupported actual process resource sample')
        import resource
        require(self._cpu_attestation.confirm_cpu_only(self._environment_id,self._pid) is True,
                'actual independently authorized CPU-only process required')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss=int(rss)*(1024 if sys.platform=='linux' else 1)
        require(rss>0,'actual process peak RSS unavailable')
        return ResourceSample(self._environment_id,time.monotonic_ns(),rss,True)


@dataclass(frozen=True)
class ExperimentApproval:
    run_id: str
    plan_sha: str
    source_bundle_sha: str
    native_readout_sha: str
    mechanism_gate_sha: str
    analysis_plan_sha: str
    environment_id: str
    lane_plan_sha: tuple[tuple[str,str,str],...]
    digest: str

    def verify(self):
        require(identity(self.run_id) and identity(self.environment_id)
                and all(digest_ok(v) for v in (self.plan_sha,self.source_bundle_sha,self.native_readout_sha,
                                              self.mechanism_gate_sha,self.analysis_plan_sha))
                and type(self.lane_plan_sha) is tuple and len(self.lane_plan_sha)==15
                and {(seed,arm) for seed,arm,_ in self.lane_plan_sha}==
                    {(seed,arm) for seed in TRAIN_SEEDS for arm in TRAIN_ARMS}
                and tuple(sorted(self.lane_plan_sha))==self.lane_plan_sha
                and all(digest_ok(h) for _,_,h in self.lane_plan_sha),'exact independently approved task plan')
        p=asdict(self); h=p.pop('digest')
        require(h==fingerprint({'schema':'relation-actual-experiment-approval-v1',**p}),
                'actual approval digest')


def native_lane_plan_digest(lane):
    require(type(lane) is TrainLanePlan,'preapproved native TRAIN lane')
    lane.validate()
    return fingerprint({'schema':'relation-external-native-lane-v1','lane':asdict(lane)})


def require_complete_custody_roster(expected_ids,packet_ids,custody_ids):
    """Pure exact packet/custody coverage guard (also non-task tests)."""
    require(type(expected_ids) is tuple and len(expected_ids)>0
            and type(packet_ids) is tuple and type(custody_ids) is tuple
            and len(set(expected_ids))==len(expected_ids)==len(packet_ids)==len(custody_ids)
            and set(expected_ids)==set(packet_ids)==set(custody_ids),
            'missing or duplicate actual packet/custody roster')


class IndependentActualTaskAuthority:
    """Actual trusted owner, not a model-issued authorization.

    Owner supplies exact independently reviewed approval, two distinct
    opaque role permits and measured resource probe. Native/ANN TRAIN
    drivers only receive their permitted actual observations/fit projections;
    evaluator manifests/private targets cannot be registered before all TRAIN
    and ANN fits freeze. Every later permit is one-use and exact. The
    external owner remains responsible for true process/data-role isolation,
    source/manifest verification, and no unauthorized allocation.
    """
    def __init__(self,approval,plans,*,native_owner_token,evaluator_owner_token,private_score_owner_token,resource_probe):
        require(type(approval) is ExperimentApproval and native_owner_token is not None
                and evaluator_owner_token is not None and private_score_owner_token is not None
                and native_owner_token is not evaluator_owner_token
                and private_score_owner_token is not native_owner_token
                and private_score_owner_token is not evaluator_owner_token
                and resource_probe is not None and callable(getattr(resource_probe,'sample',None))
                and type(plans) is tuple and len(plans)==15,'independent actual owner roles and plan')
        approval.verify()
        require(all(type(p) is TrainLanePlan and p.plan_sha==approval.plan_sha for p in plans)
                and tuple(sorted((p.seed,p.arm,native_lane_plan_digest(p)) for p in plans))==approval.lane_plan_sha,
                'exact independently approved native lane roster')
        indexed={(p.seed,p.arm):p for p in plans}
        require(len(indexed)==15 and all(indexed[seed,arm].slots==indexed[seed,'signed'].slots
                for seed in TRAIN_SEEDS for arm in TRAIN_ARMS),'same paired actual TRAIN schedule')
        self._approval=approval; self._plans=indexed
        self._native_owner_token=native_owner_token; self._eval_owner_token=evaluator_owner_token
        self._score_owner_token=private_score_owner_token
        self._resources=OneShotResourceGate(approval.environment_id,resource_probe)
        self._phase='PREAPPROVED'; self._lock=RLock()
        self._factories={}; self._native_seen=set(); self._native_active=None
        self._native_windows=0; self._native_steps=0; self._stage_exports={}
        self._projections={}; self._approved_exports=None
        self._fit_issued={}; self._fit_active=None; self._fit_progress=-1; self._fits={}
        self._fit_steps=0; self._fit_contributions=0
        self._normal=None; self._memoryless=None; self._lanes=None; self._approvals=None
        self._scorer=None; self._barrier=None; self._packet_issued={}; self._packet_active=None
        self._packet_progress=-1; self._packets={}; self._frozen_permit=None
        self._frozen_proposal=None; self._frozen_progress=0; self._frozen_prefix=None
        self._frozen_completion=None; self._frozen_packet=None; self._score_token=None; self._score_claimed=False
        self._private_targets=None; self._baseline_export=None; self._pre_score_exported=False
        self._combined=None

    def _resource_gate(self):
        try:
            self._resources.check()
        except BaseException:
            self._hold()
            raise

    def _hold(self):
        self._phase='HELD'; self._resources.retire()
        # No permit can authorize new work; do not roll back confirmed
        # canonical/native states, earlier artifacts/packets or uncertainty.
        self._native_owner_token=None; self._eval_owner_token=None; self._frozen_permit=None
        self._score_token=None; self._score_owner_token=None

    def begin_native(self,owner_token):
        """External actual native driver once; factories are owner-only."""
        with self._lock:
            require(self._phase=='PREAPPROVED' and owner_token is self._native_owner_token
                    and owner_token is not None,'independent actual native run admission')
            self._native_owner_token=None
            try:
                self._resource_gate()
                self._factories={key:IndependentRelationActorFactory(lane,self._approval.source_bundle_sha)
                                 for key,lane in self._plans.items()}
                self._phase='NATIVE_TRAIN'
                return tuple((self._plans[k],self._factories[k]) for k in sorted(self._plans))
            except BaseException:
                self._hold()
                raise

    def begin_native_window(self,seed,arm,episode,actor,configuration):
        """Required external resource permit BEFORE actual normal runner call."""
        with self._lock:
            require(self._phase=='NATIVE_TRAIN' and self._native_active is None
                    and (seed,arm) in self._factories and type(actor) is ManufacturedRelationReceiptActor
                    and self._factories[seed,arm].current_actor(episode) is actor,
                    'exact independently authorized actual native actor')
            try:
                c=verify_relation_configuration(configuration,configuration.provenance_fingerprint,
                                                 initial=episode.ordinal==0)
                require(episode.scope(c)==actor.scope,'actual native resource scope')
                anchor,r=actor.read(actor.scope); seq=len(r['ledger'])
                key=(seed,arm,episode.ordinal,seq)
                require(key not in self._native_seen and seq<episode.expected_windows
                        and self._native_windows<NATIVE_TRAIN_WINDOWS
                        and self._native_steps+WINDOW<=NATIVE_TRAIN_STEPS,'actual native window budget/replay')
                self._resource_gate()
                permit=object()
                self._native_active=(permit,key,actor,c,anchor)
                return permit
            except BaseException:
                self._hold()
                raise

    def complete_native_window(self,permit,evidence):
        """Only actual normal commit custody, no caller result/replay."""
        with self._lock:
            try:
                require(self._phase=='NATIVE_TRAIN' and self._native_active is not None
                        and permit is self._native_active[0] and permit is not None
                        and type(evidence) is TrainWindowEvidence,'actual native window resource permit')
                _,key,actor,c,prior=self._native_active
                anchor,r=actor.read(actor.scope); seq=key[3]
                gn=native_id(initial_native(c),c,0)
                h,_,_=checked_record(r,actor.scope,c,WINDOW,gn)
                require(anchor==h==evidence.anchor and evidence.normal.prior_anchor==prior
                        and evidence.sequence==seq and len(r['ledger'])==seq+1
                        and evidence.current.digest()==r['ledger'][seq]['experience']['current'],
                        'actual native canonical one-window advancement')
                evidence.normal.verify(c,actor.scope,r['ledger'],WINDOW,gn)
                self._resource_gate()
                self._native_seen.add(key); self._native_windows+=1; self._native_steps+=WINDOW
                self._native_active=None
            except BaseException:
                self._hold()
                raise

    def park_native(self):
        with self._lock:
            self._hold()

    def record_stage_closed(self,seed,arm,stage,actor):
        """Called by external owner at actual ordinal7/15 closure before successor."""
        with self._lock:
            try:
                require(self._phase=='NATIVE_TRAIN' and self._native_active is None
                        and (seed,arm) in self._factories and stage in ('A','B')
                        and type(actor) is ManufacturedRelationReceiptActor
                        and self._factories[seed,arm].current_actor(actor.episode) is actor,
                        'actual terminal stage actor')
                seal,c=actor.closed_export(); ep=seal.episode
                key=(seed,arm,stage)
                require(key not in self._stage_exports and ep.seed==seed and ep.arm==arm and ep.stage==stage
                        and ep.ordinal==(7 if stage=='A' else 15),'actual terminal A/B scope identity')
                require(all((seed,arm,ep.ordinal,seq) in self._native_seen
                            for seq in range(ep.expected_windows)),'actual resource-receipted terminal episode')
                self._stage_exports[key]=(seal,c)
            except BaseException:
                self._hold()
                raise

    def seal_all_native(self):
        """Require actual complete 15 independent lanes and all terminal audits."""
        with self._lock:
            try:
                require(self._phase=='NATIVE_TRAIN' and self._native_active is None
                        and self._native_windows==NATIVE_TRAIN_WINDOWS
                        and self._native_steps==NATIVE_TRAIN_STEPS and len(self._stage_exports)==30,
                        'complete actual native TRAIN resource and stage inventory')
                expected=set()
                for key,lane in self._plans.items():
                    audits=self._factories[key].completed_audits()
                    for audit,slot in zip(audits,lane.slots):
                        ep=audit.episode
                        require(ep.task_id==slot.task_id() and ep.expected_windows==slot.expected_windows,
                                'actual complete native audit lineage')
                        expected.update((key[0],key[1],ep.ordinal,i) for i in range(ep.expected_windows))
                        if ep.ordinal in (7,15):
                            require(self._stage_exports[key+(ep.stage,)][0].digest==audit.export_digest,
                                    'actual terminal actor export/audit mismatch')
                    if key[1]=='signed':
                        inputs,feedback=self._factories[key].completed_baseline_projection()
                        projection=verify_training_projection(key[0],inputs,feedback)
                        # External owner independently verifies actual TRUE
                        # feedback from the allowed observed TRAIN tuples.
                        # Trainer will infer targets only from the sealed
                        # applied choice and true feedback, not this truth.
                        for x,y in zip(inputs,feedback):
                            context,query,_=observed_symbols(x.current,x.query_step)
                            actual_truth='SAME' if context==query else 'DIFFERENT'
                            require(y.true_feedback==(1 if y.applied_choice==actual_truth else -1),
                                    'independent actual applied TRAIN feedback mismatch')
                        self._projections[key[0]]=projection
                require(self._native_seen==expected and len(self._projections)==5,
                        'exact actual completed native TRAIN inventory')
                exports=list(self._stage_exports[k] for k in sorted(self._stage_exports))
                # The separate trusted owner independently constructs and
                # approves the five explicitly INITIAL_FIXED baseline
                # candidates, no simulated TRAIN or reward.
                for seed in TRAIN_SEEDS:
                    exports.append(proposed_initial_fixed_export(self._plans[seed,'signed'],
                                                                  self._approval.source_bundle_sha))
                require(len(exports)==35 and len({x[0].digest for x in exports})==35,
                        'exact actual authorized learned/initial fixed exports')
                self._approved_exports=tuple(exports); self._resource_gate()
                self._phase='BASELINE_FIT'
            except BaseException:
                self._hold()
                raise

    def issue_baseline_fit(self,seed):
        """Only allowlisted actual signed TRAIN projection to baseline trainer."""
        with self._lock:
            require(self._phase=='BASELINE_FIT' and seed in TRAIN_SEEDS
                    and seed not in self._fit_issued and seed not in self._fits
                    and self._fit_active is None and all(t is None for t,_ in self._fit_issued.values()),
                    'one actual baseline fit per seed')
            projection=self._projections[seed]
            proposal=baseline_fit_proposal(projection,self._approval.plan_sha,self._approval.source_bundle_sha)
            token=object(); self._fit_issued[seed]=(token,proposal)
            return projection,token

    def admit_baseline_fit(self,token,proposal):
        with self._lock:
            if (self._phase!='BASELINE_FIT' or token is None or proposal.seed not in self._fit_issued
                    or self._fit_active is not None or proposal.seed in self._fits):
                return False
            actual,expected=self._fit_issued[proposal.seed]
            if token is not actual or proposal!=expected:
                return False
            self._fit_issued[proposal.seed]=(None,expected)
            self._fit_active=proposal; self._fit_progress=-1
            self._resource_gate()
            return True

    def allow_baseline_step(self,proposal,completed_steps,completed_contributions):
        with self._lock:
            require(self._phase=='BASELINE_FIT' and proposal==self._fit_active
                    and completed_steps==self._fit_progress+1 and integer(completed_steps,0,384),
                    'one-use actual ANN optimizer step sequence')
            expected=8*min(completed_steps,256)+16*max(0,completed_steps-256)
            require(completed_contributions==expected and self._fit_steps+completed_steps<=1920
                    and self._fit_contributions+expected<=20480,'actual ANN optimizer/contribution cap')
            self._resource_gate(); self._fit_progress=completed_steps
            return True

    def complete_baseline_fit(self,proposal,bundle):
        with self._lock:
            require(self._phase=='BASELINE_FIT' and proposal==self._fit_active and self._fit_progress==384
                    and type(bundle) is BaselineFitBundle and bundle.proposal==proposal
                    and proposal.seed not in self._fits,'complete actual one-use baseline fit')
            verify_fit_custody(bundle,self._projections[proposal.seed]); self._resource_gate()
            self._fits[proposal.seed]=bundle
            self._fit_steps+=384; self._fit_contributions+=4096; self._fit_active=None
            if len(self._fits)==5:
                require(self._fit_steps==1920 and self._fit_contributions==20480,
                        'exact actual frozen ANN fit budget')
                self._phase='BASELINE_FROZEN'
            return True

    def park_baseline_fit(self,proposal):
        with self._lock:
            self._hold()

    def seal_evaluator(self,owner_token,recipes,normal_cases,memoryless_cases,lanes):
        """Independent evaluator role ONLY after ALL actual TRAIN/ANN fits.

        This source accepts no HELD data from a trainer. Actual role owner
        may materialize/seal exact evaluator-only recipes once, afterward,
        under separately authorized execution. No task/held generation now.
        """
        with self._lock:
            require(self._phase=='BASELINE_FROZEN' and owner_token is self._eval_owner_token
                    and owner_token is not None and type(recipes) is tuple
                    and type(normal_cases) is tuple and type(memoryless_cases) is tuple
                    and len(normal_cases)==len(memoryless_cases)==123,
                    'independent evaluator role after complete actual fit freeze')
            self._eval_owner_token=None
            try:
                normal={x.commitment.case_id:x for x in normal_cases}
                memory={x.commitment.case_id:x for x in memoryless_cases}
                require(len(normal)==len(memory)==len(recipes)==123,'complete evaluator-only raw case roster')
                for recipe in recipes:
                    cid=recipe.case_id()
                    verify_evaluator_case(recipe,normal[cid])
                    require(memoryless_evaluator_case(recipe,normal[cid])==memory[cid],
                            'exact independent memoryless input suffix')
                normal_rows=tuple(x.commitment for x in normal_cases)
                memory_rows=tuple(x.commitment for x in memoryless_cases)
                schedules=tuple((seed,self._plans[seed,'signed'].slots) for seed in TRAIN_SEEDS)
                signatures=validated_training_signatures(schedules)
                validate_commitments(recipes,normal_rows,signatures)
                ids=validate_task_lanes(lanes,normal_rows,memory_rows)
                require(all(l.specification.plan_sha==self._approval.plan_sha
                            and l.specification.readout_sha==self._approval.native_readout_sha for l in lanes),
                            'exact independently approved predeclared native readout')
                approvals=independent_lane_approvals(self._approved_exports,lanes,ids)
                scorer=IndependentPrivateScorer(recipes,normal_rows,schedules,lanes,memory_rows,
                                                approved_exports=self._approved_exports)
                targets=tuple(private_target(r) for r in recipes)
                require(scorer.commitment==private_commitment(targets,approvals),
                        'independently sealed evaluator-only private target/configuration commitment')
                self._normal=normal_cases; self._memoryless=memoryless_cases; self._lanes=lanes
                self._approvals=approvals; self._scorer=scorer; self._barrier=scorer.required_baselines
                self._private_targets=targets  # external evaluator owner only
                self._resource_gate(); self._phase='BASELINE_PREDICT'
            except BaseException:
                self._hold()
                raise


    def _packet_inputs(self,seed,name):
        require(seed in TRAIN_SEEDS and name in PREDICTION_NAMES,'registered actual baseline packet')
        artifacts={a.mode:a for a in self._fits[seed].artifacts}
        expected='ann-fit-'+name[-1] if name.startswith('ann-reset-') else name
        artifact=artifacts.get(expected)
        cases=self._memoryless if name.startswith('ann-reset-') else self._normal
        proposal=baseline_packet_proposal(seed,name,artifact,cases,self._approval.plan_sha,
                                           self._approval.source_bundle_sha)
        require(dict(self._barrier.prediction_manifests).get(proposal.packet_id)==proposal.manifest_sha
                and proposal.case_ids_sha==self._barrier.case_ids_sha,'independent baseline packet barrier roster')
        return artifact,cases,proposal

    def issue_baseline_packet(self,seed,name):
        """Independent evaluator only; actual sealed input-only corpus."""
        with self._lock:
            require(self._phase=='BASELINE_PREDICT' and self._packet_active is None
                    and all(t is None for t,_ in self._packet_issued.values()),
                    'actual baseline evaluation after frozen TRAIN artifacts')
            artifact,cases,p=self._packet_inputs(seed,name)
            require(p.packet_id not in self._packet_issued and p.packet_id not in self._packets,
                    'actual baseline packet already issued')
            token=object(); self._packet_issued[p.packet_id]=(token,p)
            return artifact,cases,token

    def admit_baseline_packet(self,token,proposal):
        with self._lock:
            if (self._phase!='BASELINE_PREDICT' or token is None or self._packet_active is not None
                    or proposal.packet_id not in self._packet_issued or proposal.packet_id in self._packets):
                return False
            actual,expected=self._packet_issued[proposal.packet_id]
            if token is not actual or proposal!=expected:
                return False
            self._packet_issued[proposal.packet_id]=(None,expected)
            self._packet_active=proposal; self._packet_progress=-1
            self._resource_gate()
            return True

    def allow_baseline_prediction(self,proposal,completed_cases):
        with self._lock:
            require(self._phase=='BASELINE_PREDICT' and proposal==self._packet_active
                    and completed_cases==self._packet_progress+1 and integer(completed_cases,0,123),
                    'one-use complete actual baseline case sequence')
            self._resource_gate(); self._packet_progress=completed_cases
            return True

    def complete_baseline_packet(self,proposal,packet):
        with self._lock:
            require(self._phase=='BASELINE_PREDICT' and proposal==self._packet_active
                    and self._packet_progress==123 and type(packet) is BaselinePredictionPacket
                    and packet.proposal==proposal and proposal.packet_id not in self._packets,
                    'complete actual baseline input-only prediction packet')
            artifact,cases,expected=self._packet_inputs(proposal.seed,proposal.name)
            verify_baseline_packet_custody(packet,artifact,cases,self._approval.plan_sha,
                                           self._approval.source_bundle_sha)
            require(expected==proposal and {p.case_id:p.current_digest for p in packet.predictions}==
                    {item.commitment.case_id:item.commitment.current_digest for item in cases},
                    'exact independently manifested actual baseline case inputs')
            self._resource_gate()
            self._packets[proposal.packet_id]=packet; self._packet_active=None
            if len(self._packets)==55:
                require(set(self._packets)==set(dict(self._barrier.prediction_manifests)),
                        'complete actual all-baseline prediction roster')
                self._phase='FROZEN_READY'
            return True

    def park_baseline_packet(self,proposal):
        with self._lock:
            self._hold()

    def issue_frozen_task(self):
        """Independent evaluator owner only, distinct one-use actual task grant."""
        with self._lock:
            require(self._phase=='FROZEN_READY' and self._frozen_permit is None
                    and self._frozen_proposal is None,'one actual fixed-task admission')
            normal=tuple(x.commitment for x in self._normal)
            memoryless=tuple(x.commitment for x in self._memoryless)
            ids=validate_task_lanes(self._lanes,normal,memoryless)
            prefix=[0]
            for lane in sorted(self._lanes,key=lambda z:z.specification.eval_id):
                order_seed='relation-eval-v1-'+lane.specification.seed[-2:]
                rows=tuple(sorted(lane.commitments,key=lambda r:fingerprint({
                    'schema':'relation-eval-order-v1','seed':order_seed,'case_id':r.case_id})))
                for row in rows:
                    prefix.append(prefix[-1]+row.steps)
            require(len(prefix)-1==65*123 and prefix[-1]<=275520,'exact actual fixed task resource plan')
            fields=dict(run_id=self._approval.run_id,source_bundle_sha=self._approval.source_bundle_sha,
                        plan_sha=self._approval.plan_sha,private_target_commitment=self._scorer.commitment,
                        configuration_lock=frozen_configuration_digest(self._approvals),
                        normal_manifest=manifest_digest(normal),memoryless_manifest=manifest_digest(memoryless),
                        baseline_barrier_digest=self._barrier.digest,lane_count=len(ids),
                        case_count=len(prefix)-1,planned_steps=prefix[-1])
            self._frozen_proposal=FrozenTaskAdmission(**fields,digest=fingerprint({
                        'schema':'relation-frozen-task-admission-v1',**fields}))
            self._frozen_prefix=tuple(prefix); self._frozen_permit=object()
            self._resource_gate()
            # This handle belongs ONLY to the independent evaluator
            # orchestrator. Never give private_scorer to the trainer/model.
            return (self._approved_exports,self._lanes,self._normal,self._memoryless,
                    self._scorer,self._frozen_permit)

    def admit_frozen_task(self,token,proposal):
        with self._lock:
            if (self._phase!='FROZEN_READY' or token is None or token is not self._frozen_permit
                    or proposal!=self._frozen_proposal or len(self._fits)!=5 or len(self._packets)!=55):
                return False
            self._frozen_permit=None; self._frozen_progress=0
            self._resource_gate(); self._phase='FROZEN_RUNNING'
            return True

    def allow_frozen_resources(self,proposal,completed_cases,completed_steps):
        with self._lock:
            require(self._phase=='FROZEN_RUNNING' and proposal==self._frozen_proposal
                    and self._frozen_prefix is not None and completed_cases==self._frozen_progress
                    and integer(completed_cases,0,len(self._frozen_prefix)-1)
                    and completed_steps==self._frozen_prefix[completed_cases],
                    'one actual fixed-task case/resource sequence')
            self._resource_gate(); self._frozen_progress+=1
            return True

    def _verify_frozen_completion(self,proposal,completion,packet,custody):
        require(type(completion) is FrozenTaskCompletion and type(packet) is SealedPredictions
                and sha256(packet.payload).hexdigest()==packet.digest
                and completion.admission_digest==proposal.digest and completion.packet_digest==packet.digest
                and completion.cases==proposal.case_count and completion.outer_steps==proposal.planned_steps
                and type(custody) is tuple and len(custody)==65,'actual complete fixed-task evidence')
        fields=asdict(completion); h=fields.pop('digest')
        require(h==fingerprint({'schema':'relation-frozen-task-completion-v1',**fields}),
                'actual fixed completion digest')
        parsed=json.loads(packet.payload)
        require(parsed['schema']=='relation-sealed-predictions-v2'
                and parsed['private_target_commitment']==proposal.private_target_commitment
                and parsed['configuration_lock']==proposal.configuration_lock,'actual frozen scorer configuration')
        expected={a.descriptor.spec.eval_id:a for a in self._approvals}
        packets={x['eval_id']:x for x in parsed['lanes']}
        lanes={l.specification.eval_id:l for l in self._lanes}
        captured={eid:rows for eid,rows in custody}
        require(len(expected)==len(lanes)==65 and set(expected)==set(lanes)
                and len(parsed['lanes'])==65 and len(custody)==65,'actual fixed lane coverage')
        require_complete_custody_roster(tuple(expected),tuple(x['eval_id'] for x in parsed['lanes']),
                                        tuple(eid for eid,_ in custody))
        require(completion.custody_digest==fingerprint({'schema':'relation-fixed-custody-v1',
                    'registry_packet':packet.digest,'lanes':sorted(expected)}),'actual fixed custody commitment')
        for eid,approval in expected.items():
            d=approval.descriptor; sp=d.spec; lane=packets[eid]
            require(lane['descriptor']==d.digest and lane['export_digest']==approval.export.digest
                    and lane['spec_digest']==spec_digest(sp) and lane['manifest_sha']==sp.manifest_sha,
                    'actual exact fixed lane identity')
            expected_rows={r.case_id:r for r in lanes[eid].commitments}
            predictions={r['case_id']:r for r in lane['predictions']}
            records=captured[eid]
            require(type(records) is tuple and len(records)==len(lane['predictions'])==123
                    and all(type(r) is FrozenCaseEvidence for r in records),'actual fixed case custody')
            record_by_case={r.case_id:r for r in records}
            require(len(expected_rows)==123,'actual complete fixed case set')
            require_complete_custody_roster(tuple(expected_rows),tuple(x['case_id'] for x in lane['predictions']),
                                            tuple(x.case_id for x in records))
            for cid,row in expected_rows.items():
                ev=record_by_case[cid]; ev.verify(d,N)
                obs=evaluation_observation_id(sp,cid,row.current_digest,row.steps,row.query_step)
                q=EvalQuery('EVAL_ONLY',cid,obs,row.current_digest,row.steps,row.query_step)
                require(ev.query==q and ev.input_digest==row.current_digest,'actual fixed observation/clock')
                # Readout verification from independently captured ACTUAL
                # normal trace words, never a missing/recovered trace or
                # second native simulation. No private target data.
                trace={}
                for name,raw in ev.trace.fields:
                    dtype=torch.bool if name=='spikes' else torch.float32
                    values=list(raw) if name=='spikes' else struct.unpack('<'+str(row.steps*N)+'f',raw)
                    trace[name]=torch.tensor(values,dtype=dtype,device='cpu').reshape(row.steps,1,N).clone()
                require(trace_payload_id(trace,row.steps,N)==ev.trace.digest,'actual native custody raw identity')
                independently_checked=normal_prediction(q,ev.receipt,trace,N)
                require(asdict(independently_checked)==predictions[cid],'actual native fixed readout/custody mismatch')
            self._resource_gate()

    def complete_frozen_task(self,proposal,completion,packet,custody):
        with self._lock:
            try:
                require(self._phase=='FROZEN_RUNNING' and proposal==self._frozen_proposal
                        and self._frozen_progress==proposal.case_count+1
                        and self._frozen_completion is None,'actual completed one-shot fixed task')
                self._verify_frozen_completion(proposal,completion,packet,custody)
                self._resource_gate()
                self._frozen_completion=completion; self._frozen_packet=packet; self._phase='FROZEN_CONFIRMED'
                return True
            except BaseException:
                self._hold()
                raise

    def park_frozen_task(self,proposal):
        with self._lock:
            self._hold()

    def _verify_actual_baseline_export(self):
        require(len(self._fits)==5 and len(self._packets)==55 and self._barrier is not None,
                'all actual baseline artifacts and packets before private score')
        bundles=tuple(self._fits[seed] for seed in TRAIN_SEEDS)
        for bundle in bundles:
            verify_fit_custody(bundle,self._projections[bundle.proposal.seed])
            self._resource_gate()
        packets=tuple(self._packets[k] for k in sorted(self._packets))
        for packet in packets:
            p=packet.proposal; artifact,cases,expected=self._packet_inputs(p.seed,p.name)
            require(expected==p,'exact actual baseline packet admission at pre-score')
            verify_baseline_packet_custody(packet,artifact,cases,self._approval.plan_sha,
                                           self._approval.source_bundle_sha)
            self._resource_gate()
        lock=frozen_configuration_digest(self._approvals)
        sealed=BaselineEvidenceExport(make_baseline_seal(bundles,packets,self._barrier,lock),bundles,packets)
        sealed.verify(self._barrier,lock)
        return sealed

    def export_pre_score_evidence(self,owner_token):
        """Separate private score owner only; all actual 35+55 before score.

        Immutable actual raw ANN weights/optimizer/output words, counts
        and input-only predictions only, no private target/label/score.
        Exactly one export from completed actual native and baseline run.
        """
        with self._lock:
            require(self._phase=='FROZEN_CONFIRMED' and self._frozen_completion is not None
                    and owner_token is self._score_owner_token and owner_token is not None
                    and not self._pre_score_exported,'independent pre-score baseline evidence owner')
            try:
                self._baseline_export=self._verify_actual_baseline_export()
                self._pre_score_exported=True
                return self._baseline_export
            except BaseException:
                self._hold()
                raise

    def confirm_before_private_score(self,token,barrier):
        """Only internal combined-score invocation receives one barrier token."""
        with self._lock:
            if (self._phase!='COMBINED_SCORING' or token is None or token is not self._score_token
                    or self._score_claimed or barrier!=self._barrier or not self._pre_score_exported
                    or self._baseline_export is None):
                return False
            self._score_claimed=True; self._score_token=None
            try:
                require(self._verify_actual_baseline_export()==self._baseline_export,
                        'actual baseline artifact/packet custody changed before private score')
                self._resource_gate(); self._phase='SCORE_AUTHORIZED'
                return True
            except BaseException:
                self._hold()
                raise

    def _resource_receipt(self):
        return {'environment_id':self._approval.environment_id,'cpu_only':True,
                'wall_ns':self._resources.latest_ns-self._resources.start_ns,'peak_rss_bytes':self._resources.peak_rss,
                'native_train_windows':self._native_windows,'native_train_outer_steps':self._native_steps,
                'ann_optimizer_steps':self._fit_steps,'ann_train_contributions':self._fit_contributions,
                'baseline_prediction_packets':len(self._packets),'baseline_prediction_cases':len(self._packets)*123,
                'native_fixed_cases':self._frozen_completion.cases,
                'native_fixed_outer_steps':self._frozen_completion.outer_steps}

    def score_combined(self,owner_token,orchestrator):
        """One actual combined private score after owner-only pre-score export.

        Actual native scorer first verifies its designated registry and
        consumes this internal exact baseline token. Then independent
        private combined metrics check actual sealed native aggregate and
        exact actual baseline packets; no re-forward, rerun or training
        after admission. Any failure invalidates qualification permanently.
        """
        with self._lock:
            require(self._phase=='FROZEN_CONFIRMED' and type(orchestrator) is TaskFrozenOrchestrator
                    and self._pre_score_exported and self._baseline_export is not None
                    and self._frozen_packet is not None and self._private_targets is not None
                    and owner_token is self._score_owner_token and owner_token is not None
                    and not self._score_claimed and self._combined is None,
                    'independent one-use actual combined private score owner/custody')
            self._score_owner_token=None; self._score_token=object(); self._phase='COMBINED_SCORING'
            try:
                require(self._verify_actual_baseline_export()==self._baseline_export,
                        'actual immutable baseline export drift')
                token=self._score_token; self._resource_gate()
                native=orchestrator.score_once(baseline_authority=self,baseline_token=token)
                require(self._phase=='SCORE_AUTHORIZED' and self._score_claimed,
                        'actual native designated private scorer did not consume combined barrier')
                temporary=combined_private_score(self._private_targets,self._approvals,self._barrier,
                    self._baseline_export,self._frozen_packet,native,
                    analysis_plan_sha=self._approval.analysis_plan_sha,
                    mechanism_gate_sha=self._approval.mechanism_gate_sha,
                    resource_receipt=self._resource_receipt())
                self._resource_gate()
                # One metric computation; append independently measured
                # final resource counters to report, not rehash/replace
                # any actual artifact, prediction or score decision.
                report=json.loads(temporary.payload)
                report['resources']=self._resource_receipt()
                payload=canonical(report)
                self._combined=CombinedPrivateScore(payload,sha256(payload).hexdigest())
                self._phase='SCORED'
                return self._combined
            except BaseException:
                self._hold()
                raise
