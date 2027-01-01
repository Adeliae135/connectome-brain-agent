"""Prospective actual ANN/table comparison for delayed relation v1.

No case construction, fit, baseline prediction, task/held labels or score
on import. Trainer receives ONLY actor-owner's allowlisted signed TRAIN
input projection through q+3 and separate actual action/feedback receipts.
Evaluator has input-only rendered cases, never private truth.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import math
import struct

import torch
from torch import nn
from torch.nn import functional as F

from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.execution.receipt_bound_learning import canonical,fingerprint,digest_ok,integer,check_precision,tensor_id
from evaluation.native_temporal_relation_plan import (
    PROTOCOL,TRAIN_SEEDS,ACTIONS,manifest_digest,require,
)
from evaluation.native_temporal_relation_fixture import N,RawCurrent,RenderedCase
from evaluation.native_temporal_relation_receipts import BaselineTrainInput,BaselineTrainFeedback

STEPS_PER_FIT=128
ANN_NAMES=('ann-fit-A','ann-fit-B','ann-replay-B')
FIT_NAMES=ANN_NAMES+('table-A','table-B','query-majority-A','query-majority-B')
PREDICTION_NAMES=FIT_NAMES+('ann-reset-A','ann-reset-B','persistence','equality-oracle')
PARAMETER_GEOMETRY=(
    ('ssm.gamma_decay',(16,)),('ssm.theta_decay',(16,)),
    ('ssm.gamma_in.weight',(16,16)),('ssm.gamma_in.bias',(16,)),
    ('ssm.gamma_gate.weight',(16,16)),('ssm.gamma_gate.bias',(16,)),
    ('ssm.theta_in.weight',(16,16)),('ssm.theta_in.bias',(16,)),
    ('ssm.phase_coupling.weight',(16,32)),('ssm.phase_coupling.bias',(16,)),
    ('ssm.norm.weight',(16,)),('ssm.norm.bias',(16,)),
    ('head.weight',(2,16)),('head.bias',(2,)),
)


def cpu_guard():
    check_precision()
    require(torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled(),
            'actual strict deterministic CPU baseline environment required')


def ann_seed(seed):
    require(seed in TRAIN_SEEDS,'predeclared ANN seed')
    # Fixed domain separate from TRAIN schedule and evaluator order.
    return int.from_bytes(sha256(('relation-ann-init-v1:'+seed).encode('ascii')).digest()[:8],
                          'little')%(2**63)


def observed_symbols(current,query_step):
    """Non-neural observation extraction, no hidden labels or recipe metadata."""
    require(type(current) is RawCurrent,'owned input-only observation')
    current.digest()
    if query_step is None:
        return None,None,None
    require(type(query_step) is int and 0<=query_step<current.steps,
            'actual observation query marker')
    rows=struct.unpack('<'+str(current.steps*N)+'f',current.raw)
    queries=tuple(i for i in (0,1) if rows[query_step*N+4+i]>0.)
    query=queries[0] if len(queries)==1 else None
    present=set(); last=None
    for t in range(query_step):
        active=tuple(i for i in (0,1) if rows[t*N+i]>0.)
        present.update(active)
        if active:
            last=active[0] if len(active)==1 else None
    context=next(iter(present)) if len(present)==1 else None
    return context,query,last


@dataclass(frozen=True)
class VerifiedTrainingProjection:
    seed: str
    inputs: tuple[BaselineTrainInput,...]
    feedback: tuple[BaselineTrainFeedback,...]
    digest: str


def verify_training_projection(seed,inputs,feedback):
    """Check actual owner-projected TRAIN metadata, never form task cases."""
    require(seed in TRAIN_SEEDS and type(inputs) is tuple and type(feedback) is tuple
            and len(inputs)==len(feedback)==16,'actual complete signed TRAIN projection')
    rows=[]; groups={'A':set(),'B':set()}; orders={'A':[],'B':[]}
    for ordinal,(x,y) in enumerate(zip(inputs,feedback)):
        stage='A' if ordinal<8 else 'B'
        require(type(x) is BaselineTrainInput and type(y) is BaselineTrainFeedback
                and x.seed==y.seed==seed and x.stage==y.stage==stage
                and x.ordinal==y.ordinal==ordinal and x.task_id==y.task_id
                and digest_ok(x.task_id) and y.applied_choice in ACTIONS
                and type(y.true_feedback) is int and y.true_feedback in (-1,1)
                and all(digest_ok(z) for z in (y.outcome_digest,y.action_experience_digest,
                                              y.terminal_export_digest))
                and type(x.current) is RawCurrent and x.query_step in (8,16)
                and x.current.steps==x.query_step+4,'actual TRAIN input/feedback chronology')
        context,query,_=observed_symbols(x.current,x.query_step)
        require(context in (0,1) and query==(0 if stage=='A' else 1),'actual observed TRAIN symbols')
        raw=bytearray(x.current.steps*N*4)
        struct.pack_into('<f',raw,4*context,5000.)
        struct.pack_into('<f',raw,4*(x.query_step*N+4+query),5000.)
        require(x.current.raw==bytes(raw),'actual allowed TRAIN input through query+3 only')
        meta=dict(seed=seed,phase=stage,ordinal=ordinal,context=context,query=query,
                  delay=x.query_step,exploration_action=y.applied_choice)
        task=fingerprint({'schema':'relation-train-task-v1','protocol':PROTOCOL,**meta})
        order=fingerprint({'protocol':PROTOCOL,'seed':seed,'phase':stage,'context':context,
                           'query':query,'delay':x.query_step,'exploration_action':y.applied_choice})
        require(task==x.task_id,'actual TRAIN task provenance')
        groups[stage].add((context,x.query_step,y.applied_choice)); orders[stage].append(order)
        rows.append({'task':task,'current':x.current.digest(),'query_step':x.query_step,
                     'feedback':asdict(y)})
    expected={(ctx,delay,act) for ctx in (0,1) for delay in (8,16) for act in ACTIONS}
    require(all(groups[stage]==expected and orders[stage]==sorted(orders[stage])
                for stage in ('A','B')),'same actual balanced TRAIN observation/exploration schedule')
    require(len({x.task_id for x in inputs})==16,'unique actual TRAIN task IDs')
    digest=fingerprint({'schema':'relation-baseline-train-projection-v1','seed':seed,'rows':rows})
    return VerifiedTrainingProjection(seed,inputs,feedback,digest)


def _target_index(feedback):
    # Actual applied binary answer plus true environment sign is the
    # baseline's disclosed supervised label inference. TRAIN only.
    require(type(feedback) is BaselineTrainFeedback and feedback.applied_choice in ACTIONS
            and type(feedback.true_feedback) is int and feedback.true_feedback in (-1,1),
            'actual TRAIN feedback label inference')
    answer=ACTIONS.index(feedback.applied_choice)
    return answer if feedback.true_feedback==1 else 1-answer


class ActualANNBaseline(nn.Module):
    """Pinned real SSM, no synthetic substitute and no native SNN weights."""
    def __init__(self):
        super().__init__()
        self.ssm=MultiTimescaleOscillatorySSM(hidden_dim=16,theta_period=8)
        self.head=nn.Linear(16,2)

    def forward(self,observed):
        require(type(observed) is torch.Tensor and observed.device==torch.device('cpu')
                and observed.dtype==torch.float32 and observed.ndim==3
                and observed.shape[0]==1 and observed.shape[2]==16
                and 1<=observed.shape[1]<=32,'actual CPU FP32 observed ANN input')
        values,_=self.ssm(observed,prev_states=None)
        return self.head(values[:,-1,:])


def seeded_cpu_model(seed_value):
    """Generic exact model constructor, also used by non-task controls."""
    cpu_guard(); require(integer(seed_value,0,2**63-1),'bounded deterministic CPU seed')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed_value)  # CPU generator only
        result=ActualANNBaseline().cpu()
    params=dict(result.named_parameters())
    require(set(params)=={name for name,_ in PARAMETER_GEOMETRY}
            and all(tuple(params[name].shape)==shape for name,shape in PARAMETER_GEOMETRY)
            and sum(t.numel() for t in result.parameters())==1442
            and all(t.device==torch.device('cpu') and t.dtype==torch.float32 for t in result.parameters()),
            'exact pinned ANN SSM/head parameter geometry')
    return result


def _model(seed):
    return seeded_cpu_model(ann_seed(seed))


def _ann_input(current):
    require(type(current) is RawCurrent,'exact observed ANN input')
    # q+3 already enforced by caller; input only, no native state, future
    # action pulse/reward or label. One sequence, no padding leakage.
    return (current.tensor().transpose(0,1).contiguous()/5000.).contiguous()


def _optimizer(model):
    # Fixed CPU implementation, AdamW default betas/eps, no clipping or tune.
    return torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0.,foreach=False,fused=False)


def fp32_raw_digest(raw,shape):
    require(type(raw) is bytes and type(shape) is tuple
            and all(type(n) is int and n>0 for n in shape)
            and len(raw)==4*math.prod(shape)
            and all(math.isfinite(x) for x in struct.unpack('<'+str(math.prod(shape))+'f',raw)),
            'exact finite FP32 raw custody')
    return fingerprint({'dtype':'torch.float32','shape':list(shape),
                        'raw_sha256':sha256(raw).hexdigest()})


@dataclass(frozen=True)
class AdamWMoment:
    name: str
    shape: tuple[int,...]
    step_raw: bytes
    exp_avg_raw: bytes
    exp_avg_sq_raw: bytes
    step_digest: str
    avg_digest: str
    avg_sq_digest: str

    def verify(self,name,shape,expected_steps):
        require((self.name,self.shape)==(name,shape)
                and self.step_digest==fp32_raw_digest(self.step_raw,())
                and self.avg_digest==fp32_raw_digest(self.exp_avg_raw,shape)
                and self.avg_sq_digest==fp32_raw_digest(self.exp_avg_sq_raw,shape)
                and struct.unpack('<f',self.step_raw)[0]==float(expected_steps)
                and all(v>=0. for v in struct.unpack('<'+str(math.prod(shape))+'f',self.exp_avg_sq_raw)),
                'actual ordered AdamW raw moment/step custody')


def _verify_adam_group(group):
    require(type(group) is dict and group['lr']==.003 and group['weight_decay']==0.
            and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
            and all(group[k] is False for k in
                ('amsgrad','maximize','foreach','fused','capturable','differentiable'))
            and tuple(group['params'])==tuple(range(len(PARAMETER_GEOMETRY))),
            'exact actual AdamW parameter group')


@dataclass(frozen=True)
class AdamWStateEvidence:
    """Compact actual ordered moment FP32 bytes, not held model features."""
    group: bytes  # exact canonical parameter-group metadata
    steps: int
    moments: tuple[AdamWMoment,...]
    digest: str

    def verify(self,expected_steps):
        require(type(self.group) is bytes and integer(self.steps,1,256)
                and self.steps==expected_steps and type(self.moments) is tuple
                and len(self.moments)==len(PARAMETER_GEOMETRY)
                and all(type(m) is AdamWMoment for m in self.moments),
                'actual AdamW raw evidence geometry')
        group=json.loads(self.group)
        _verify_adam_group(group)
        require(canonical(group)==self.group,'actual AdamW canonical group')
        for m,(name,shape) in zip(self.moments,PARAMETER_GEOMETRY):
            m.verify(name,shape,expected_steps)
        require(self.digest==optimizer_evidence_digest(self),'actual AdamW raw evidence digest')


def optimizer_evidence_digest(evidence):
    return fingerprint({'schema':'relation-actual-adamw-state-v2',
                        'group':json.loads(evidence.group),'steps':evidence.steps,
                        'moments':[(m.name,m.shape,m.step_digest,m.avg_digest,m.avg_sq_digest)
                                   for m in evidence.moments]})


def capture_actual_optimizer(optimizer,expected_steps):
    """Archive actual A128 / B256 / replay256 or tiny non-task moments."""
    state=optimizer.state_dict(); groups=state['param_groups']
    require(len(groups)==1,'single actual ANN AdamW group')
    group=groups[0]; _verify_adam_group(group)
    require(set(state['state'])==set(group['params']),'exact actual AdamW moment inventory')
    moments=[]
    for index,(name,shape) in zip(group['params'],PARAMETER_GEOMETRY):
        value=state['state'][index]
        require(set(value)=={'step','exp_avg','exp_avg_sq'},'actual AdamW state fields')
        step=value['step'].detach().clone()
        m=value['exp_avg'].detach().contiguous().clone()
        v=value['exp_avg_sq'].detach().contiguous().clone()
        moments.append(AdamWMoment(name,shape,step.numpy().tobytes(order='C'),
                            m.numpy().tobytes(order='C'),v.numpy().tobytes(order='C'),
                            tensor_id(step,(),torch.float32),tensor_id(m,shape,torch.float32),
                            tensor_id(v,shape,torch.float32)))
    fields=dict(group=canonical(group),steps=expected_steps,moments=tuple(moments))
    result=AdamWStateEvidence(**fields,digest=optimizer_evidence_digest(AdamWStateEvidence(**fields,digest='')))
    result.verify(expected_steps)
    return result


@dataclass(frozen=True)
class AnnWord:
    name: str
    shape: tuple[int,...]
    raw: bytes
    digest: str

    def verify(self,name,shape):
        require((self.name,self.shape)==(name,shape) and type(self.raw) is bytes
                and len(self.raw)==4*math.prod(shape)
                and all(math.isfinite(v) for v in struct.unpack('<'+str(math.prod(shape))+'f',self.raw))
                and self.digest==fingerprint({'dtype':'torch.float32','shape':list(shape),
                                             'raw_sha256':sha256(self.raw).hexdigest()}),
                'immutable actual ANN parameter words')


@dataclass(frozen=True)
class AnnArtifact:
    artifact_id: str
    seed: str
    mode: str
    phase: str
    plan_sha: str
    source_bundle_sha: str
    projection_digest: str
    init_seed: int
    parent_digest: str | None
    optimizer_parent_digest: str | None
    optimizer_digest: str
    optimizer_evidence: AdamWStateEvidence
    lineage_steps: int
    words: tuple[AnnWord,...]
    digest: str

    def verify(self):
        require(self.seed in TRAIN_SEEDS and self.mode in ANN_NAMES
                and self.artifact_id==self.seed+'-'+self.mode
                and self.phase==('A' if self.mode=='ann-fit-A' else 'B')
                and all(digest_ok(x) for x in (self.plan_sha,self.source_bundle_sha,self.projection_digest))
                and self.init_seed==ann_seed(self.seed)
                and self.lineage_steps==(128 if self.mode=='ann-fit-A' else 256)
                and digest_ok(self.optimizer_digest) and type(self.optimizer_evidence) is AdamWStateEvidence
                and self.optimizer_digest==self.optimizer_evidence.digest
                and ((self.parent_digest is None and self.optimizer_parent_digest is None)
                     if self.mode=='ann-fit-A' else (digest_ok(self.parent_digest) and digest_ok(self.optimizer_parent_digest)))
                and type(self.words) is tuple and len(self.words)==len(PARAMETER_GEOMETRY)
                and all(type(x) is AnnWord for x in self.words),'exact ANN artifact scope')
        for word,(name,shape) in zip(self.words,PARAMETER_GEOMETRY):
            word.verify(name,shape)
        self.optimizer_evidence.verify(self.lineage_steps)
        require(self.digest==ann_artifact_digest(self),'immutable ANN artifact digest')


def ann_artifact_digest(a):
    return fingerprint({'schema':'relation-ann-artifact-v1','artifact_id':a.artifact_id,'seed':a.seed,
        'mode':a.mode,'phase':a.phase,'plan_sha':a.plan_sha,'source_bundle_sha':a.source_bundle_sha,
        'projection_digest':a.projection_digest,'init_seed':a.init_seed,'parent_digest':a.parent_digest,
        'optimizer_parent_digest':a.optimizer_parent_digest,'optimizer_digest':a.optimizer_digest,
        'lineage_steps':a.lineage_steps,'words':[(x.name,x.shape,x.digest) for x in a.words]})


def capture_ann_words(model):
    """Exact actual CPU parameter custody, generic non-task compatible."""
    words=[]; state=model.state_dict()
    require(set(state)=={name for name,_ in PARAMETER_GEOMETRY},'exact ANN parameter identity')
    for k,shape in PARAMETER_GEOMETRY:
        owned=state[k].detach().contiguous().clone()
        h=tensor_id(owned,shape,torch.float32)
        words.append(AnnWord(k,shape,owned.numpy().tobytes(order='C'),h))
    return tuple(words)


def _freeze_ann(model,optimizer,projection,proposal,name,parent=None):
    words=capture_ann_words(model)
    stage='A' if name=='ann-fit-A' else 'B'
    lineage_steps=128 if stage=='A' else 256
    opt_evidence=capture_actual_optimizer(optimizer,lineage_steps)
    fields=dict(artifact_id=projection.seed+'-'+name,seed=projection.seed,mode=name,phase=stage,
                plan_sha=proposal.plan_sha,source_bundle_sha=proposal.source_bundle_sha,
                projection_digest=projection.digest,init_seed=proposal.init_seed,
                parent_digest=None if parent is None else parent.digest,
                optimizer_parent_digest=None if parent is None else parent.optimizer_digest,
                optimizer_digest=opt_evidence.digest,optimizer_evidence=opt_evidence,
                lineage_steps=lineage_steps,words=words)
    provisional=AnnArtifact(**fields,digest='')
    result=AnnArtifact(**fields,digest=ann_artifact_digest(provisional))
    result.verify()
    return result


def load_ann_words(model,words):
    require(type(words) is tuple and len(words)==len(PARAMETER_GEOMETRY)
            and all(type(w) is AnnWord for w in words),'exact frozen ANN raw word inventory')
    values={}
    for word,(name,shape) in zip(words,PARAMETER_GEOMETRY):
        word.verify(name,shape)
        values[word.name]=torch.tensor(struct.unpack('<'+str(math.prod(word.shape))+'f',word.raw),
                                       dtype=torch.float32,device='cpu').reshape(word.shape).clone()
    model.load_state_dict(values,strict=True); model.eval()
    assert_ann_words(model,words)
    return model


def _thaw_ann(artifact):
    artifact.verify(); return load_ann_words(_model(artifact.seed),artifact.words)


def assert_ann_words(model,words):
    require(type(words) is tuple and len(words)==len(PARAMETER_GEOMETRY),'exact frozen ANN words')
    values=model.state_dict()
    require(set(values)=={word.name for word in words},'frozen ANN state geometry')
    for word,(name,shape) in zip(words,PARAMETER_GEOMETRY):
        word.verify(name,shape)
        owned=values[word.name].detach().contiguous().clone()
        require(tensor_id(owned,word.shape,torch.float32)==word.digest
                and owned.numpy().tobytes(order='C')==word.raw,'frozen ANN parameter drift')


def _assert_ann_words(model,artifact):
    artifact.verify(); assert_ann_words(model,artifact.words)


@dataclass(frozen=True)
class CountArtifact:
    artifact_id: str
    seed: str
    mode: str
    phase: str
    plan_sha: str
    source_bundle_sha: str
    projection_digest: str
    parent_digest: str | None
    counts: tuple[tuple[int,...],...]
    digest: str

    def verify(self):
        require(self.seed in TRAIN_SEEDS and self.mode in FIT_NAMES[3:]
                and self.artifact_id==self.seed+'-'+self.mode and self.phase==self.mode[-1]
                and all(digest_ok(x) for x in (self.plan_sha,self.source_bundle_sha,self.projection_digest))
                and ((self.parent_digest is None) if self.phase=='A' else digest_ok(self.parent_digest))
                and type(self.counts) is tuple and tuple(sorted(self.counts))==self.counts,'exact count artifact')
        width=4 if self.mode.startswith('table') else 3
        require(all(type(r) is tuple and len(r)==width and all(type(v) is int and v>=0 for v in r)
                    and all(v in (0,1) for v in r[:-2]) for r in self.counts)
                and len({r[:-2] for r in self.counts})==len(self.counts)
                and sum(sum(r[-2:]) for r in self.counts)==(8 if self.phase=='A' else 16),
                'exact actual TRAIN count inventory')
        require(self.digest==count_artifact_digest(self),'immutable count artifact digest')


def count_artifact_digest(a):
    payload=asdict(a); payload.pop('digest')
    return fingerprint({'schema':'relation-count-artifact-v1',**payload})


def accumulate_count_rows(pairs,prior=()):
    """Pure deterministic counts from independently observed key/label pairs."""
    require(type(pairs) is tuple and type(prior) is tuple,'exact count accumulator inputs')
    counts={}
    for row in prior:
        require(type(row) is tuple and len(row) in (3,4)
                and all(type(x) is int and x>=0 for x in row)
                and all(x in (0,1) for x in row[:-2])
                and row[:-2] not in counts,'exact retained count rows')
        counts[row[:-2]]=list(row[-2:])
    for key,label in pairs:
        require(type(key) is tuple and len(key) in (1,2)
                and all(type(x) is int and x in (0,1) for x in key)
                and type(label) is int and label in (0,1),'observed count input key/label')
        counts.setdefault(key,[0,0])[label]+=1
    return tuple(sorted(key+tuple(value) for key,value in counts.items()))


def _fit_counts(projection,proposal,name,parent=None):
    is_a=name.endswith('-A')
    if is_a:
        require(parent is None,'fresh A count artifact')
        prior=(); begin,end=0,8
    else:
        require(type(parent) is CountArtifact and parent.mode==name[:-1]+'A'
                and parent.seed==projection.seed and parent.projection_digest==projection.digest,
                'actual retained A count artifact')
        parent.verify()
        prior=parent.counts; begin,end=8,16
    # B updates retained counts with only new B observations, never
    # revisits A episodes, no held fit or implicit equality oracle.
    pairs=[]
    for x,y in zip(projection.inputs[begin:end],projection.feedback[begin:end]):
        context,query,_=observed_symbols(x.current,x.query_step)
        key=(context,query) if name.startswith('table-') else (query,)
        pairs.append((key,_target_index(y)))
    rows=accumulate_count_rows(tuple(pairs),prior)
    fields=dict(artifact_id=projection.seed+'-'+name,seed=projection.seed,mode=name,phase=name[-1],
                plan_sha=proposal.plan_sha,source_bundle_sha=proposal.source_bundle_sha,
                projection_digest=projection.digest,parent_digest=None if parent is None else parent.digest,
                counts=rows)
    result=CountArtifact(**fields,digest=count_artifact_digest(CountArtifact(**fields,digest='')))
    result.verify()
    return result


@dataclass(frozen=True)
class BaselineFitProposal:
    seed: str
    plan_sha: str
    source_bundle_sha: str
    projection_digest: str
    init_seed: int
    optimizer_steps: int
    episode_contributions: int
    digest: str


@dataclass(frozen=True)
class BaselineFitBundle:
    proposal: BaselineFitProposal
    artifacts: tuple[AnnArtifact|CountArtifact,...]
    digest: str

    def verify(self):
        p=self.proposal
        require(type(p) is BaselineFitProposal and p.seed in TRAIN_SEEDS
                and all(digest_ok(x) for x in (p.plan_sha,p.source_bundle_sha,p.projection_digest))
                and p.init_seed==ann_seed(p.seed) and p.optimizer_steps==384 and p.episode_contributions==4096
                and type(self.artifacts) is tuple and len(self.artifacts)==7,'actual baseline fit bundle')
        fields=asdict(p); digest=fields.pop('digest')
        require(digest==fingerprint({'schema':'relation-baseline-fit-proposal-v1',**fields}),
                'exact baseline fit proposal')
        ids=tuple(x.artifact_id for x in self.artifacts)
        require(ids==tuple(sorted(p.seed+'-'+name for name in FIT_NAMES)),'complete frozen baseline artifacts')
        artifacts={x.mode:x for x in self.artifacts}
        for a in self.artifacts:
            require(type(a) in (AnnArtifact,CountArtifact) and a.plan_sha==p.plan_sha
                    and a.source_bundle_sha==p.source_bundle_sha and a.projection_digest==p.projection_digest,
                    'actual baseline artifact source/training projection')
            a.verify()
        require(artifacts['ann-fit-B'].parent_digest==artifacts['ann-fit-A'].digest
                and artifacts['ann-replay-B'].parent_digest==artifacts['ann-fit-A'].digest
                and artifacts['ann-fit-B'].optimizer_parent_digest==artifacts['ann-fit-A'].optimizer_digest
                and artifacts['ann-replay-B'].optimizer_parent_digest==artifacts['ann-fit-A'].optimizer_digest
                and artifacts['table-B'].parent_digest==artifacts['table-A'].digest
                and artifacts['query-majority-B'].parent_digest==artifacts['query-majority-A'].digest,
                'actual frozen A/B baseline lineage')
        require(self.digest==fingerprint({'schema':'relation-baseline-fit-bundle-v1','proposal':p.digest,
                    'artifacts':[(x.artifact_id,x.digest) for x in self.artifacts]}),'baseline fit bundle digest')


def require_exact_count_artifacts(actual,expected):
    """Reject locally rehashed wrong deterministic count rows."""
    require(type(actual) is tuple and type(expected) is tuple and len(actual)==len(expected)
            and all(type(x) is CountArtifact for x in actual+expected),
            'exact deterministic count artifact custody')
    for item in actual+expected:
        item.verify()
    require(actual==expected,'actual deterministic count artifact differs from sealed TRAIN projection')


def verify_fit_custody(bundle,projection):
    """External owner recomputes exact count artifacts, no ANN fit rerun."""
    require(type(bundle) is BaselineFitBundle and type(projection) is VerifiedTrainingProjection,
            'actual baseline fit custody inputs')
    bundle.verify()
    checked=verify_training_projection(projection.seed,projection.inputs,projection.feedback)
    require(checked==projection and bundle.proposal.projection_digest==projection.digest
            and bundle.proposal.seed==projection.seed,'exact sealed actual training projection')
    p=bundle.proposal; actual={x.mode:x for x in bundle.artifacts}
    table_a=_fit_counts(projection,p,'table-A')
    table_b=_fit_counts(projection,p,'table-B',table_a)
    query_a=_fit_counts(projection,p,'query-majority-A')
    query_b=_fit_counts(projection,p,'query-majority-B',query_a)
    expected=(table_a,table_b,query_a,query_b)
    require_exact_count_artifacts(tuple(actual[x.mode] for x in expected),expected)
    # Actual ANN raw weights and optimizer evidence are checked, not
    # reconstructed. Numerical fit provenance is the trusted admitted
    # source and actual normal complete fit, no cryptographic proof
    # against arbitrary malicious Python and no repeated fit.
    for name in ANN_NAMES:
        actual[name].verify()


def baseline_fit_proposal(projection,plan_sha,source_bundle_sha):
    require(type(projection) is VerifiedTrainingProjection and digest_ok(plan_sha)
            and digest_ok(source_bundle_sha),'actual baseline TRAIN plan/source')
    checked=verify_training_projection(projection.seed,projection.inputs,projection.feedback)
    require(checked==projection,'exact actual TRAIN projection')
    fields=dict(seed=projection.seed,plan_sha=plan_sha,source_bundle_sha=source_bundle_sha,
                projection_digest=projection.digest,init_seed=ann_seed(projection.seed),
                optimizer_steps=384,episode_contributions=4096)
    return BaselineFitProposal(**fields,digest=fingerprint({'schema':'relation-baseline-fit-proposal-v1',**fields}))


def fit_actual_baselines(projection,plan_sha,source_bundle_sha,*,authority,training_token):
    """Exactly one independently authorized actual TRAIN baseline fit per seed.

    No evaluator cases, labels or predictions. Full-batch loss across real
    unpadded variable-length sequences. A optimizer moments carried to
    B-only; replay-assisted B independently starts from exact A weights
    AND same A optimizer moments. 128 updates each, no held model selection.
    """
    proposal=baseline_fit_proposal(projection,plan_sha,source_bundle_sha)
    require(authority is not None and training_token is not None
            and all(callable(getattr(authority,k,None)) for k in
               ('admit_baseline_fit','allow_baseline_step','complete_baseline_fit','park_baseline_fit')),
            'independent actual TRAIN baseline authority')
    steps=0; contributions=0
    try:
        require(authority.admit_baseline_fit(training_token,proposal) is True,'actual baseline fit admission')
        cpu_guard(); model=_model(projection.seed); opt=_optimizer(model)
        def fit(m,optimizer,indices):
            nonlocal steps,contributions
            m.train()
            for _ in range(STEPS_PER_FIT):
                cpu_guard()
                require(steps<proposal.optimizer_steps
                        and contributions+len(indices)<=proposal.episode_contributions
                        and authority.allow_baseline_step(proposal,steps,contributions) is True,
                        'actual baseline TRAIN resource gate')
                optimizer.zero_grad(set_to_none=True)
                logits=torch.cat([m(_ann_input(projection.inputs[i].current)) for i in indices],dim=0)
                targets=torch.tensor([_target_index(projection.feedback[i]) for i in indices],
                                     dtype=torch.long,device='cpu')
                loss=F.cross_entropy(logits,targets,reduction='mean')
                require(bool(torch.isfinite(loss)),'nonfinite actual baseline TRAIN loss')
                loss.backward()
                require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters()),
                        'nonfinite or absent actual baseline gradients')
                optimizer.step()
                require(all(bool(torch.isfinite(p).all()) for p in m.parameters()),'nonfinite baseline parameters')
                steps+=1; contributions+=len(indices)
        fit(model,opt,tuple(range(8)))
        art_a=_freeze_ann(model,opt,projection,proposal,'ann-fit-A')
        a_state=deepcopy(model.state_dict()); a_opt=deepcopy(opt.state_dict())
        require(capture_actual_optimizer(opt,128)==art_a.optimizer_evidence,'exact actual A optimizer state')
        fit(model,opt,tuple(range(8,16)))
        art_b=_freeze_ann(model,opt,projection,proposal,'ann-fit-B',art_a)
        replay=_model(projection.seed); replay.load_state_dict(a_state,strict=True)
        replay_opt=_optimizer(replay); replay_opt.load_state_dict(a_opt)
        _assert_ann_words(replay,art_a)
        require(capture_actual_optimizer(replay_opt,128)==art_a.optimizer_evidence,'exact replay A optimizer state')
        fit(replay,replay_opt,tuple(range(16)))
        art_r=_freeze_ann(replay,replay_opt,projection,proposal,'ann-replay-B',art_a)
        table_a=_fit_counts(projection,proposal,'table-A')
        table_b=_fit_counts(projection,proposal,'table-B',table_a)
        query_a=_fit_counts(projection,proposal,'query-majority-A')
        query_b=_fit_counts(projection,proposal,'query-majority-B',query_a)
        require(steps==proposal.optimizer_steps and contributions==proposal.episode_contributions
                and authority.allow_baseline_step(proposal,steps,contributions) is True,
                'actual complete baseline TRAIN budget')
        artifacts=tuple(sorted((art_a,art_b,art_r,table_a,table_b,query_a,query_b),key=lambda x:x.artifact_id))
        bundle=BaselineFitBundle(proposal,artifacts,fingerprint({'schema':'relation-baseline-fit-bundle-v1',
                        'proposal':proposal.digest,'artifacts':[(x.artifact_id,x.digest) for x in artifacts]}))
        verify_fit_custody(bundle,projection)
        require(authority.complete_baseline_fit(proposal,bundle) is True,'actual baseline fit closure')
        verify_fit_custody(bundle,projection)
        return bundle
    except BaseException:
        try:
            authority.park_baseline_fit(proposal)
        except BaseException:
            pass
        raise


@dataclass(frozen=True)
class AnnNormalEvidence:
    """Actual normal ANN output words, bound to frozen artifact/input."""
    artifact_digest: str
    case_id: str
    input_digest: str
    query_step: int
    logits_raw: bytes
    probability_raw: bytes
    digest: str

    def payload(self):
        return {'artifact_digest':self.artifact_digest,'case_id':self.case_id,
                'input_digest':self.input_digest,'query_step':self.query_step,
                'logits_hex':self.logits_raw.hex(),'probability_hex':self.probability_raw.hex()}

    def verify_digest(self):
        require(all(digest_ok(v) for v in (self.artifact_digest,self.case_id,self.input_digest))
                and integer(self.query_step,0,31),'actual normal ANN output scope')
        fp32_raw_digest(self.logits_raw,(1,2)); fp32_raw_digest(self.probability_raw,(1,2))
        require(self.digest==fingerprint({'schema':'relation-ann-normal-output-v1',**self.payload()}),
                'actual normal ANN output digest')

    def verify_choice(self,case,artifact_digest):
        """Readout audit from ACTUAL output words only, no repeated forward."""
        self.verify_digest(); case.validate(); row=case.commitment
        require(self.artifact_digest==artifact_digest and self.case_id==row.case_id
                and self.input_digest==row.current_digest and self.query_step==row.query_step
                and row.steps==row.query_step+4,'actual ANN normal artifact/input/deadline binding')
        cpu_guard()
        logits=torch.tensor(struct.unpack('<2f',self.logits_raw),dtype=torch.float32,device='cpu').reshape(1,2)
        expected=torch.softmax(logits,dim=-1)
        require(expected.numpy().tobytes(order='C')==self.probability_raw,
                'actual ANN probability words disagree with independently checked softmax')
        a,b=struct.unpack('<2f',self.probability_raw)
        require(0.<=a<=1. and 0.<=b<=1.,'actual finite ANN probability range')
        confidence=max(a,b)
        forced='ABSTAIN' if a==b else ('SAME' if a>b else 'DIFFERENT')
        return (forced if confidence>=.75 else 'ABSTAIN'),forced,confidence


def capture_ann_normal(logits,probabilities,case,artifact_digest):
    """Capture real normal forward output; never generate or rerun logits."""
    case.validate(); row=case.commitment
    require(row.query_step is not None and row.steps==row.query_step+4 and digest_ok(artifact_digest),
            'actual normal ANN query observation')
    lh=tensor_id(logits,(1,2),torch.float32); ph=tensor_id(probabilities,(1,2),torch.float32)
    lr=logits.detach().clone().numpy().tobytes(order='C')
    pr=probabilities.detach().clone().numpy().tobytes(order='C')
    require(lh==fp32_raw_digest(lr,(1,2)) and ph==fp32_raw_digest(pr,(1,2))
            and tensor_id(logits,(1,2),torch.float32)==lh
            and tensor_id(probabilities,(1,2),torch.float32)==ph,'normal ANN output changed during copy')
    fields=dict(artifact_digest=artifact_digest,case_id=row.case_id,input_digest=row.current_digest,
                query_step=row.query_step,logits_raw=lr,probability_raw=pr)
    provisional=AnnNormalEvidence(**fields,digest='')
    ev=AnnNormalEvidence(**fields,digest=fingerprint({'schema':'relation-ann-normal-output-v1',
                                                       **provisional.payload()}))
    ev.verify_choice(case,artifact_digest)
    return ev


@dataclass(frozen=True)
class BaselinePrediction:
    case_id: str
    current_digest: str
    choice: str
    forced_choice: str
    confidence: float | None
    ann_evidence: AnnNormalEvidence | None=None

    def verify(self):
        require(digest_ok(self.case_id) and digest_ok(self.current_digest)
                and self.choice in ACTIONS+('ABSTAIN',) and self.forced_choice in ACTIONS+('ABSTAIN',)
                and (self.confidence is None or (type(self.confidence) is float
                     and math.isfinite(self.confidence) and 0.<=self.confidence<=1.))
                and (self.ann_evidence is None or type(self.ann_evidence) is AnnNormalEvidence),
                'sealed input-only baseline prediction')
        if self.ann_evidence is not None:
            self.ann_evidence.verify_digest()
            require(self.ann_evidence.case_id==self.case_id
                    and self.ann_evidence.input_digest==self.current_digest,'actual ANN output prediction binding')

    def payload(self):
        return {'case_id':self.case_id,'current_digest':self.current_digest,
                'choice':self.choice,'forced_choice':self.forced_choice,'confidence':self.confidence,
                'ann_evidence':(None if self.ann_evidence is None else
                                 {**self.ann_evidence.payload(),'digest':self.ann_evidence.digest})}


def _ann_prediction(model,case,artifact_digest):
    row=case.commitment
    if row.query_step is None:
        return 'ABSTAIN','ABSTAIN',None,None  # explicit absence; no forward
    require(row.steps==row.query_step+4,'same actual decision deadline')
    with torch.no_grad():
        logits=model(_ann_input(case.current))
        require(tuple(logits.shape)==(1,2) and bool(torch.isfinite(logits).all()),
                'finite actual ANN prediction')
        probabilities=torch.softmax(logits,dim=-1)
    evidence=capture_ann_normal(logits,probabilities,case,artifact_digest)
    return (*evidence.verify_choice(case,artifact_digest),evidence)


def majority_choice(a,b):
    require(type(a) is int and type(b) is int and a>=0 and b>=0,'observed majority counts')
    if a+b==0:
        return 'ABSTAIN','ABSTAIN',None
    confidence=float(max(a,b)/(a+b))
    answer='ABSTAIN' if a==b else ('SAME' if a>b else 'DIFFERENT')
    return answer,answer,confidence


def _count_prediction(artifact,case):
    context,query,_=observed_symbols(case.current,case.commitment.query_step)
    if query is None or (artifact.mode.startswith('table-') and context is None):
        return 'ABSTAIN','ABSTAIN',None
    key=(context,query) if artifact.mode.startswith('table-') else (query,)
    counts={r[:-2]:r[-2:] for r in artifact.counts}
    a,b=counts.get(key,(0,0))
    return majority_choice(a,b)


def _algorithmic_prediction(name,case):
    context,query,last=observed_symbols(case.current,case.commitment.query_step)
    # Pure last observed symbol memory vs transparent explicit equality
    # rule. These may agree on this task, but are not independent samples
    # and neither is learned neural cognition.
    chosen=last if name=='persistence' else context
    if query is None or chosen is None:
        return 'ABSTAIN','ABSTAIN',None
    answer='SAME' if chosen==query else 'DIFFERENT'
    return answer,answer,1.


def verify_ann_prediction_words(prediction,case,artifact_digest):
    """Generic single normal-output custody, not actual task admission."""
    require(type(prediction) is BaselinePrediction and type(case) is RenderedCase
            and digest_ok(artifact_digest),'exact ANN single-case custody')
    prediction.verify(); case.validate(); row=case.commitment
    require(prediction.case_id==row.case_id and prediction.current_digest==row.current_digest,
            'actual ANN observed input binding')
    if row.query_step is None:
        require(prediction.ann_evidence is None,'no actual ANN forward for absent query')
        expected=('ABSTAIN','ABSTAIN',None)
    else:
        require(type(prediction.ann_evidence) is AnnNormalEvidence,'actual normal ANN output evidence required')
        expected=prediction.ann_evidence.verify_choice(case,artifact_digest)
    require((prediction.choice,prediction.forced_choice,prediction.confidence)==expected,
            'actual baseline output choice/forced/confidence contradicts exact custody')


def verify_baseline_case(prediction,name,artifact,case,artifact_digest):
    """Independent exact single-case custody; also usable non-task tests.

    ANN checks real raw output, never reruns model. Deterministic table
    and simple controls recompute directly from sealed observed input.
    """
    require(type(prediction) is BaselinePrediction and type(case) is RenderedCase
            and name in PREDICTION_NAMES and digest_ok(artifact_digest),'exact baseline case custody')
    prediction.verify(); case.validate(); row=case.commitment
    require(prediction.case_id==row.case_id and prediction.current_digest==row.current_digest,
            'actual baseline observed input binding')
    if name in ANN_NAMES+('ann-reset-A','ann-reset-B'):
        expected_mode='ann-fit-'+name[-1] if name.startswith('ann-reset-') else name
        require(type(artifact) is AnnArtifact and artifact.digest==artifact_digest
                and artifact.mode==expected_mode,'exact frozen actual ANN artifact')
        artifact.verify(); verify_ann_prediction_words(prediction,case,artifact_digest)
        return
    elif name in FIT_NAMES[3:]:
        require(type(artifact) is CountArtifact and artifact.digest==artifact_digest
                and artifact.mode==name and prediction.ann_evidence is None,'exact deterministic count artifact')
        artifact.verify()
        expected=_count_prediction(artifact,case)
    else:
        require(artifact is None and prediction.ann_evidence is None,'exact explicit non-learned baseline')
        expected=_algorithmic_prediction(name,case)
    require((prediction.choice,prediction.forced_choice,prediction.confidence)==expected,
            'actual baseline output choice/forced/confidence contradicts exact custody')


@dataclass(frozen=True)
class BaselinePacketProposal:
    packet_id: str
    seed: str
    name: str
    plan_sha: str
    source_bundle_sha: str
    artifact_digest: str
    manifest_sha: str
    case_ids_sha: str
    order_digest: str
    digest: str


def baseline_order_digest(seed,case_ids):
    require(seed in TRAIN_SEEDS and type(case_ids) is tuple
            and len(set(case_ids))==len(case_ids),'exact baseline order inventory')
    order_seed='relation-eval-v1-'+seed[-2:]
    ordered=sorted(case_ids,key=lambda cid:fingerprint({
        'schema':'relation-eval-order-v1','seed':order_seed,'case_id':cid}))
    return fingerprint({'schema':'relation-baseline-actual-order-v1','seed':order_seed,'case_ids':ordered})


def baseline_packet_proposal(seed,name,artifact,case_inputs,plan_sha,source_bundle_sha):
    require(seed in TRAIN_SEEDS and name in PREDICTION_NAMES and digest_ok(plan_sha)
            and digest_ok(source_bundle_sha) and type(case_inputs) is tuple and len(case_inputs)==123
            and all(type(x) is RenderedCase for x in case_inputs),'actual baseline input-only packet plan')
    for item in case_inputs:
        item.validate()
    rows=tuple(i.commitment for i in case_inputs)
    manifest=manifest_digest(rows)
    if name in ANN_NAMES+('ann-reset-A','ann-reset-B'):
        require(type(artifact) is AnnArtifact,'exact actual ANN frozen artifact')
        artifact.verify()
        expected='ann-fit-'+name[-1] if name.startswith('ann-reset-') else name
    elif name in FIT_NAMES[3:]:
        require(type(artifact) is CountArtifact,'exact actual count frozen artifact')
        artifact.verify(); expected=name
    else:
        require(artifact is None,'explicit non-learned algorithm no fitted artifact')
        expected=None
    if expected is not None:
        require(artifact.seed==seed and artifact.mode==expected and artifact.plan_sha==plan_sha
                and artifact.source_bundle_sha==source_bundle_sha,'exact approved baseline artifact lineage')
        digest=artifact.digest
    else:
        digest=fingerprint({'schema':'relation-nonlearned-algorithm-v1','name':name,
                            'plan_sha':plan_sha,'source_bundle_sha':source_bundle_sha})
    cases=fingerprint({'schema':'relation-baseline-case-ids-v1','cases':sorted(r.case_id for r in rows)})
    payload=dict(packet_id=seed+'-'+name,seed=seed,name=name,plan_sha=plan_sha,source_bundle_sha=source_bundle_sha,
                 artifact_digest=digest,manifest_sha=manifest,case_ids_sha=cases,
                 order_digest=baseline_order_digest(seed,tuple(r.case_id for r in rows)))
    return BaselinePacketProposal(**payload,digest=fingerprint({'schema':'relation-baseline-packet-proposal-v1',
                                                               **payload}))


@dataclass(frozen=True)
class BaselinePredictionPacket:
    proposal: BaselinePacketProposal
    predictions: tuple[BaselinePrediction,...]
    digest: str

    def verify(self):
        p=self.proposal
        require(type(p) is BaselinePacketProposal and p.seed in TRAIN_SEEDS and p.name in PREDICTION_NAMES
                and p.packet_id==p.seed+'-'+p.name and type(self.predictions) is tuple
                and len(self.predictions)==123 and all(type(x) is BaselinePrediction for x in self.predictions),
                'exact complete input-only baseline packet')
        fields=asdict(p); h=fields.pop('digest')
        require(h==fingerprint({'schema':'relation-baseline-packet-proposal-v1',**fields})
                and all(digest_ok(x) for x in (p.plan_sha,p.source_bundle_sha,p.artifact_digest,p.manifest_sha,
                                              p.case_ids_sha,p.order_digest)),'baseline packet proposal digest')
        for prediction in self.predictions:
            prediction.verify()
        ids=tuple(x.case_id for x in self.predictions)
        require(ids==tuple(sorted(set(ids))) and p.case_ids_sha==fingerprint(
                    {'schema':'relation-baseline-case-ids-v1','cases':list(ids)})
                and p.order_digest==baseline_order_digest(p.seed,ids),
                    'complete unique fixed case inventory and predeclared order')
        require(self.digest==fingerprint({'schema':'relation-baseline-prediction-packet-v1',
                       'proposal':p.digest,'predictions':[x.payload() for x in self.predictions]}),
                       'immutable baseline packet digest')


def verify_baseline_packet_custody(packet,artifact,case_inputs,plan_sha,source_bundle_sha):
    require(type(packet) is BaselinePredictionPacket,'actual complete baseline packet custody')
    packet.verify(); p=packet.proposal
    expected=baseline_packet_proposal(p.seed,p.name,artifact,case_inputs,plan_sha,source_bundle_sha)
    require(p==expected,'exact actual baseline packet proposal')
    cases={case.commitment.case_id:case for case in case_inputs}
    require(len(cases)==len(packet.predictions)==123 and set(cases)=={x.case_id for x in packet.predictions},
            'complete exact actual baseline cases')
    for prediction in packet.predictions:
        verify_baseline_case(prediction,p.name,artifact,cases[prediction.case_id],p.artifact_digest)


def predict_baseline_packet(seed,name,artifact,case_inputs,plan_sha,source_bundle_sha,
                            *,authority,prediction_token):
    """Externally authorized evaluator-only baseline prediction, no scores.

    All actual TRAIN and ANN artifacts and both input-only manifests must
    have been independently sealed before this token. No task labels or
    recipe data are accepted here. No retry after unknown or resource fail.
    """
    proposal=baseline_packet_proposal(seed,name,artifact,case_inputs,plan_sha,source_bundle_sha)
    require(authority is not None and prediction_token is not None
            and all(callable(getattr(authority,k,None)) for k in
               ('admit_baseline_packet','allow_baseline_prediction','complete_baseline_packet','park_baseline_packet')),
            'independent actual baseline prediction authority')
    try:
        require(authority.admit_baseline_packet(prediction_token,proposal) is True,'actual baseline packet admission')
        model=_thaw_ann(artifact) if type(artifact) is AnnArtifact else None
        order_seed='relation-eval-v1-'+seed[-2:]
        ordered=tuple(sorted(case_inputs,key=lambda x:fingerprint({
            'schema':'relation-eval-order-v1','seed':order_seed,'case_id':x.commitment.case_id})))
        require(proposal.order_digest==baseline_order_digest(seed,tuple(x.commitment.case_id for x in ordered)),
                'actual frozen baseline order commitment')
        results=[]
        for item in ordered:
            require(authority.allow_baseline_prediction(proposal,len(results)) is True,
                    'actual baseline prediction resource gate')
            item.validate()
            ann_evidence=None
            if model is not None:
                cpu_guard(); _assert_ann_words(model,artifact)
                chosen,forced,conf,ann_evidence=_ann_prediction(model,item,artifact.digest)
                _assert_ann_words(model,artifact)
            elif type(artifact) is CountArtifact:
                artifact.verify()
                chosen,forced,conf=_count_prediction(artifact,item)
            else:
                chosen,forced,conf=_algorithmic_prediction(name,item)
            p=BaselinePrediction(item.commitment.case_id,item.commitment.current_digest,chosen,forced,conf,ann_evidence)
            verify_baseline_case(p,name,artifact,item,proposal.artifact_digest); results.append(p)
        require(len(results)==123 and authority.allow_baseline_prediction(proposal,len(results)) is True,
                'complete actual baseline prediction resource gate')
        predictions=tuple(sorted(results,key=lambda x:x.case_id))
        packet=BaselinePredictionPacket(proposal,predictions,fingerprint({
            'schema':'relation-baseline-prediction-packet-v1','proposal':proposal.digest,
            'predictions':[x.payload() for x in predictions]}))
        verify_baseline_packet_custody(packet,artifact,case_inputs,plan_sha,source_bundle_sha)
        require(authority.complete_baseline_packet(proposal,packet) is True,'actual baseline packet closure')
        verify_baseline_packet_custody(packet,artifact,case_inputs,plan_sha,source_bundle_sha)
        return packet
    except BaseException:
        try:
            authority.park_baseline_packet(proposal)
        except BaseException:
            pass
        raise
