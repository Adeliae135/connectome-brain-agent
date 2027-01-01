"""Prospective private combined baseline/native metrics for relation v1.

No actual cases, recipe/target inventory, score or task execution on
import. Only the separately authorized evaluator owner may call the
combined score after actual normal frozen native custody and all exact
baseline artifact/prediction packets are sealed. No training feedback.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from fractions import Fraction
from hashlib import sha256
import json

from core.execution.receipt_bound_learning import canonical,fingerprint,digest_ok
from evaluation.native_temporal_relation_plan import TRAIN_SEEDS,ACTIONS,require
from evaluation.native_temporal_relation_authority import (
    PrivateTarget,BaselineBarrier,SealedPredictions,private_commitment,
    frozen_configuration_digest,task_lane_id,
)
from evaluation.native_temporal_relation_baselines import BaselineFitBundle,BaselinePredictionPacket

GROUPS=('valid','A','B','F1','F2','F3','A/F1','A/F2','A/F3','B/F1','B/F2','B/F3',
        'negative','cue-only','ambiguous','context-only','no-drive')
CONTROL_ARMS=('initial-fixed','zero','wrong','memoryless','recurrence-cut')
STRONG_BASELINES=('ann-fit-B','ann-replay-B','table-B')
BOOTSTRAP_DOMAIN='relation-analysis-seed-bootstrap-v1'
RESAMPLES=2000


@dataclass(frozen=True)
class BaselineEvidenceSeal:
    plan_sha: str
    private_target_commitment: str
    configuration_lock: str
    barrier_digest: str
    artifact_digests: tuple[tuple[str,str],...]
    prediction_digests: tuple[tuple[str,str],...]
    digest: str


@dataclass(frozen=True)
class BaselineEvidenceExport:
    """Owner-only ALL actual immutable artifacts/packets, no private targets."""
    seal: BaselineEvidenceSeal
    bundles: tuple[BaselineFitBundle,...]
    packets: tuple[BaselinePredictionPacket,...]

    def verify(self,barrier,configuration_lock):
        require(self.seal==make_baseline_seal(self.bundles,self.packets,barrier,configuration_lock),
                'exact sealed actual baseline digest export')


def make_baseline_seal(bundles,packets,barrier,configuration_lock):
    require(type(barrier) is BaselineBarrier and digest_ok(configuration_lock)
            and type(bundles) is tuple and type(packets) is tuple
            and len(bundles)==5 and len(packets)==55
            and all(type(b) is BaselineFitBundle for b in bundles)
            and all(type(p) is BaselinePredictionPacket for p in packets),
            'complete actual baseline artifact/prediction seal')
    for b in bundles:
        b.verify()
    for p in packets:
        p.verify()
    artifacts=tuple(sorted((a.artifact_id,a.digest) for b in bundles for a in b.artifacts))
    predictions=tuple(sorted((p.proposal.packet_id,p.digest) for p in packets))
    require(len(artifacts)==35 and tuple(x for x,_ in artifacts)==barrier.artifact_ids
            and len({x for x,_ in predictions})==55
            and tuple(sorted((p.proposal.packet_id,p.proposal.manifest_sha) for p in packets))
                ==barrier.prediction_manifests
            and all(p.proposal.case_ids_sha==barrier.case_ids_sha and p.proposal.plan_sha==barrier.plan_sha
                    for p in packets) and all(b.proposal.plan_sha==barrier.plan_sha for b in bundles),
            'exact baseline barrier artifact/packet identities')
    payload=dict(plan_sha=barrier.plan_sha,private_target_commitment=barrier.private_target_commitment,
                 configuration_lock=configuration_lock,barrier_digest=barrier.digest,
                 artifact_digests=artifacts,prediction_digests=predictions)
    return BaselineEvidenceSeal(**payload,digest=fingerprint({'schema':'relation-baseline-evidence-seal-v1',
                                                              **payload}))


def private_metrics(targets,decisions):
    """Pure aggregate from complete exact private targets and actual choices.

    Tiny non-task fixtures may exercise this helper. No label export; forced
    primary counts actual abstention as wrong. Forced argmax is separate.
    decisions maps exact case id to (actual accepted choice, actual ANN
    forced argmax or None if no ANN normal output). Native and simple
    controls never acquire a fictitious forced-argmax diagnostic.
    """
    require(type(targets) is tuple and all(type(t) is PrivateTarget for t in targets)
            and len({t.case_id for t in targets})==len(targets)==len(decisions)
            and set(decisions)=={t.case_id for t in targets},'complete private decision/target identity')
    result={}
    for group in GROUPS:
        result[group]={'n':0,'accepted':0,'correct':0,'wrong':0,'abstain':0,
                       'argmax_n':0,'argmax_correct':0,'false_confident':0,
                       'confusion':{truth:{choice:0 for choice in ACTIONS+('ABSTAIN',)}
                                    for truth in ACTIONS+('ABSTAIN',)}}
    for t in targets:
        chosen,forced=decisions[t.case_id]
        require(t.target in ACTIONS+('ABSTAIN',) and chosen in ACTIONS+('ABSTAIN',)
                and (forced is None or forced in ACTIONS+('ABSTAIN',)),
                'exact typed private scored decision/optional actual ANN argmax')
        valid=t.target in ACTIONS
        if valid:
            require(t.query_family in ('A','B') and t.family in ('F1','F2','F3'),'registered valid target family')
            groups=('valid',t.query_family,t.family,t.query_family+'/'+t.family)
        else:
            require(t.query_family=='negative' and t.family in ('cue-only','ambiguous','context-only','no-drive'),
                    'registered negative target family')
            groups=('negative',t.family)
        for group in groups:
            r=result[group]; r['n']+=1; r['confusion'][t.target][chosen]+=1
            if chosen=='ABSTAIN':
                r['abstain']+=1
            else:
                r['accepted']+=1
            if chosen==t.target:
                r['correct']+=1
            elif chosen!='ABSTAIN':
                r['wrong']+=1
            if forced is not None:
                r['argmax_n']+=1
                if forced==t.target:
                    r['argmax_correct']+=1
            if not valid and chosen!='ABSTAIN':
                r['false_confident']+=1
    return result


def pool_metrics(rows):
    require(type(rows) is tuple and len(rows)>0,'nonempty private metric pool')
    result={}
    for group in GROUPS:
        r={k:sum(x[group][k] for x in rows)
           for k in ('n','accepted','correct','wrong','abstain','argmax_n','argmax_correct','false_confident')}
        r['confusion']={t:{c:sum(x[group]['confusion'][t][c] for x in rows)
                           for c in ACTIONS+('ABSTAIN',)} for t in ACTIONS+('ABSTAIN',)}
        result[group]=r
    return result


def ratio(row,field):
    require(row['n']>0,'required private metric denominator')
    return Fraction(row[field],row['n'])


def metric_report(metrics):
    def rate(a,b):
        return float(Fraction(a,b)) if b else None
    return {group:{**row,'forced_accuracy':rate(row['correct'],row['n']),
                   'coverage':rate(row['accepted'],row['n']),
                   'conditional_accepted_accuracy':rate(
                       row['correct']-row['confusion']['ABSTAIN']['ABSTAIN'],row['accepted']),
                   'forced_argmax_accuracy':rate(row['argmax_correct'],row['argmax_n']),
                   'false_confident_rate':rate(row['false_confident'],row['n'])}
            for group,row in metrics.items()}


def _native_aggregate_check(targets,packet,actual_aggregate):
    """Recompute exact existing private scorer aggregate, not resimulation."""
    payload=json.loads(packet.payload); truth={t.case_id:t for t in targets}; rows=[]
    for lane in payload['lanes']:
        predictions=lane['predictions']
        require(len(predictions)==len(truth)==123 and {x['case_id'] for x in predictions}==set(truth),
                'complete actual native private case inventory')
        counts={}
        for p in predictions:
            t=truth[p['case_id']]; key=(t.query_family,t.family,t.target); chosen=p['choice']
            require(chosen in ACTIONS+('ABSTAIN',),'actual typed native private choice')
            r=counts.setdefault(key,dict(n=0,correct=0,wrong=0,abstain=0,false_confident=0))
            r['n']+=1
            if chosen=='ABSTAIN':
                r['abstain']+=1
                if t.target=='ABSTAIN':
                    r['correct']+=1
            elif t.target=='ABSTAIN':
                r['false_confident']+=1; r['wrong']+=1
            elif chosen==t.target:
                r['correct']+=1
            else:
                r['wrong']+=1
        rows.append(dict(eval_id=lane['eval_id'],descriptor=lane['descriptor'],
                         export_digest=lane['export_digest'],spec_digest=lane['spec_digest'],
                         manifest_sha=lane['manifest_sha'],
                         counts=[dict(query_family=k[0],family=k[1],target=k[2],**v)
                                 for k,v in sorted(counts.items())]))
    require(actual_aggregate=={'schema':'relation-private-aggregate-v2','prediction_digest':packet.digest,
                'configuration_lock':payload['configuration_lock'],
                'private_target_commitment':payload['private_target_commitment'],'rows':rows},
                'actual native private aggregate differs from sealed actual choices')


def _bootstrap_seed_interval(differences,analysis_plan_sha):
    require(type(differences) is tuple and len(differences)==5
            and all(type(x) is Fraction for x in differences) and digest_ok(analysis_plan_sha),
            'exact seed-cluster paired differences')
    samples=[]
    # Fixed deterministic seed-cluster resampling. Rejection avoids
    # modulo bias; no case-level pseudo-replication or selected salt.
    limit=(2**64//5)*5
    for j in range(RESAMPLES):
        selected=[]
        for k in range(5):
            retry=0
            while True:
                raw=sha256(canonical({'domain':BOOTSTRAP_DOMAIN,'analysis_plan':analysis_plan_sha,
                                       'resample':j,'draw':k,'retry':retry})).digest()
                n=int.from_bytes(raw[:8],'little')
                if n<limit:
                    selected.append(differences[n%5]); break
                retry+=1
        samples.append(sum(selected,Fraction())/5)
    samples.sort()
    # Fixed nearest-rank 2.5% / 97.5% percentiles, 1-based ranks50,1950.
    return [float(samples[49]),float(samples[1949])]


def _primary(row,accuracy=Fraction(3,4),coverage=Fraction(9,10)):
    return ratio(row,'correct')>=accuracy and ratio(row,'accepted')>=coverage


def task_gate_report(native,baseline,analysis_plan_sha):
    """Exact predeclared gates; no default promotion or scientific rerun."""
    seeds=TRAIN_SEEDS
    def n(seed,stage,arm):
        return native[task_lane_id(seed,'A' if arm=='initial-fixed' else stage,arm)]
    def pooled_native(stage,arm):
        return pool_metrics(tuple(n(seed,stage,arm) for seed in seeds))
    def pooled_baseline(name):
        return pool_metrics(tuple(baseline[seed+'-'+name] for seed in seeds))
    final=pooled_native('B','signed'); first=pooled_native('A','signed')
    primary_groups=('A','B','F1','F2','F3')
    primary={g:_primary(final[g]) for g in primary_groups}
    seed_pass={seed:all(_primary(n(seed,'B','signed')[g]) for g in ('A','B')) for seed in seeds}
    seed_min={seed:all(_primary(n(seed,'B','signed')[g],Fraction(3,5),Fraction(4,5))
                       for g in ('A','B')) for seed in seeds}
    control_accuracy={arm:ratio(pooled_native('B',arm)['valid'],'correct') for arm in CONTROL_ARMS}
    strongest=max(control_accuracy.values())
    ties=tuple(arm for arm in CONTROL_ARMS if control_accuracy[arm]==strongest)
    paired={}
    for arm in CONTROL_ARMS+('inhibitory-cut',):
        diffs=tuple(ratio(n(seed,'B','signed')['valid'],'correct')-
                    ratio(n(seed,'B',arm)['valid'],'correct') for seed in seeds)
        pooled=ratio(final['valid'],'correct')-ratio(pooled_native('B',arm)['valid'],'correct')
        paired[arm]={'difference':float(pooled),'seed_differences':dict(zip(seeds,map(float,diffs))),
                     'positive_seeds':sum(x>0 for x in diffs),
                     'seed_cluster_interval':_bootstrap_seed_interval(diffs,analysis_plan_sha)}
    # If strongest pooled control ties, require the paired positive-seed
    # criterion for every tied strongest, no favorable post-score pick.
    gain_ok=(ratio(final['valid'],'correct')-strongest>=Fraction(1,10)
             and all(paired[arm]['positive_seeds']>=4 for arm in ties))
    negative={seed:{stage:ratio(n(seed,stage,'signed')['negative'],'false_confident')<=Fraction(1,20)
                    for stage in ('A','B')} for seed in seeds}
    retention_groups=('A','A/F1','A/F2','A/F3','B','B/F1','B/F2','B/F3')
    def change(after,before):
        return {g:{'accuracy':float(ratio(after[g],'correct')-ratio(before[g],'correct')),
                   'coverage':float(ratio(after[g],'accepted')-ratio(before[g],'accepted'))}
                for g in retention_groups}
    retention={'pooled':change(final,first),
               'per_seed':{seed:change(n(seed,'B','signed'),n(seed,'A','signed')) for seed in seeds}}
    retention_ok=(ratio(final['A'],'correct')-ratio(first['A'],'correct')>=-Fraction(1,20)
                  and ratio(final['A'],'accepted')-ratio(first['A'],'accepted')>=-Fraction(1,20)
                  and ratio(final['B'],'correct')-ratio(first['B'],'correct')>=Fraction(1,10))
    strong={name:pooled_baseline(name) for name in STRONG_BASELINES}
    noninferiority={}
    for g in ('valid',)+primary_groups:
        best_a=max(ratio(rows[g],'correct') for rows in strong.values())
        best_c=max(ratio(rows[g],'accepted') for rows in strong.values())
        da=ratio(final[g],'correct')-best_a; dc=ratio(final[g],'accepted')-best_c
        noninferiority[g]={'accuracy_difference':float(da),'coverage_difference':float(dc),
                          'pass':da>=-Fraction(1,20) and dc>=-Fraction(1,20)}
    task_ok=(all(primary.values()) and sum(seed_pass.values())>=4 and all(seed_min.values())
             and gain_ok and all(all(x.values()) for x in negative.values()) and retention_ok)
    return {'primary_group_gates':primary,'seed_old_new_gates':seed_pass,'seed_minimum_gates':seed_min,
            'strongest_matched_controls':ties,'paired_differences':paired,'gain_gate':gain_ok,
            'negative_snapshot_gates':negative,'retention':retention,'retention_gate':retention_ok,
            'strong_baseline_noninferiority':noninferiority,'minimal_task_gate':task_ok,
            'bounded_replacement_eligibility':task_ok and all(r['pass'] for r in noninferiority.values()),
            'default_promotion':False}


@dataclass(frozen=True)
class CombinedPrivateScore:
    """Actual private aggregate only, no private target/case-label export."""
    payload: bytes
    digest: str


def combined_private_score(targets,approvals,barrier,baseline_export,native_packet,native_aggregate,
                           *,analysis_plan_sha,mechanism_gate_sha,resource_receipt):
    """Pure private metrics once from actual already-sealed decisions.

    IndependentActualTaskAuthority owns the actual one-shot score claim;
    this helper never opens inputs, reruns inference or issues grants.
    """
    require(type(targets) is tuple and len(targets)==123 and len({t.case_id for t in targets})==123
            and all(type(t) is PrivateTarget for t in targets)
            and type(baseline_export) is BaselineEvidenceExport and type(native_packet) is SealedPredictions
            and digest_ok(analysis_plan_sha) and digest_ok(mechanism_gate_sha)
            and sha256(native_packet.payload).hexdigest()==native_packet.digest,
            'complete actual private native/baseline score evidence')
    lock=frozen_configuration_digest(approvals)
    baseline_export.verify(barrier,lock)
    require(private_commitment(targets,approvals)==barrier.private_target_commitment,
            'actual independently committed private targets')
    parsed=json.loads(native_packet.payload)
    require(parsed['configuration_lock']==lock
            and parsed['private_target_commitment']==barrier.private_target_commitment,
            'exact native actual frozen private score packet')
    _native_aggregate_check(targets,native_packet,native_aggregate)
    native={}
    for lane in parsed['lanes']:
        decisions={p['case_id']:(p['choice'],None) for p in lane['predictions']}
        native[lane['eval_id']]=private_metrics(targets,decisions)
    expected={task_lane_id(seed,stage,arm) for seed in TRAIN_SEEDS for stage in ('A','B')
              for arm in ('signed','zero','wrong','recurrence-cut','inhibitory-cut','memoryless')}
    expected.update(task_lane_id(seed,'A','initial-fixed') for seed in TRAIN_SEEDS)
    require(len(native)==len(expected)==65 and set(native)==expected,'complete paired native score lanes')
    baseline={}
    for packet in baseline_export.packets:
        decisions={p.case_id:(p.choice,p.forced_choice if p.ann_evidence is not None else None)
                   for p in packet.predictions}
        baseline[packet.proposal.packet_id]=private_metrics(targets,decisions)
    require(len(baseline)==55 and set(baseline)==set(dict(barrier.prediction_manifests)),
            'complete paired baseline score lanes')
    # Exact private cardinality ensures group denominators and balanced
    # class decisions. No pseudo independent repeated cases across seeds.
    for rows in tuple(native.values())+tuple(baseline.values()):
        require(rows['valid']['n']==104 and rows['A']['n']==rows['B']['n']==52
                and rows['F1']['n']==48 and rows['F2']['n']==24 and rows['F3']['n']==32
                and rows['negative']['n']==19
                and all(sum(rows[g]['confusion']['SAME'].values())==
                        sum(rows[g]['confusion']['DIFFERENT'].values()) for g in ('valid','A','B','F1','F2','F3')),
                'actual private paired balanced denominators')
    gates=task_gate_report(native,baseline,analysis_plan_sha)
    payload=canonical({'schema':'relation-combined-private-score-v1','native_packet':native_packet.digest,
        'baseline_evidence_seal':baseline_export.seal.digest,'private_target_commitment':barrier.private_target_commitment,
        'analysis_plan_sha':analysis_plan_sha,'mechanism_gate_sha':mechanism_gate_sha,
        'resources':resource_receipt,'native':{k:metric_report(v) for k,v in native.items()},
        'baseline':{k:metric_report(v) for k,v in baseline.items()},'gates':gates})
    return CombinedPrivateScore(payload,sha256(payload).hexdigest())
