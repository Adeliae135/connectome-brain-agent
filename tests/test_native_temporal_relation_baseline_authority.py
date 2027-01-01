"""Prospective small NON-TASK baseline/authority custody tests.

No registered TRAIN slot, relation recipe, HELD corpus, 65x123 registry,
actual fit/task/score or resource allocation. Actual tiny unrelated model
operations below are future ordinary CI controls only; none executed here.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import struct

import pytest
import torch
from torch.nn import functional as F

from core.execution.receipt_bound_learning import fingerprint
from evaluation.native_temporal_relation_plan import InputCommitment,TRAIN_SEEDS
from evaluation.native_temporal_relation_authority import PrivateTarget
from evaluation.native_temporal_relation_fixture import literal_observation,RenderedCase
from evaluation.native_temporal_relation_baselines import (
    PARAMETER_GEOMETRY,cpu_guard,seeded_cpu_model,_optimizer,capture_actual_optimizer,
    capture_ann_words,load_ann_words,assert_ann_words,fp32_raw_digest,
    capture_ann_normal,BaselinePrediction,verify_ann_prediction_words,
    accumulate_count_rows,majority_choice,CountArtifact,count_artifact_digest,
    require_exact_count_artifacts,verify_baseline_case,
)
from evaluation.native_temporal_relation_metrics import private_metrics,metric_report
from evaluation.native_temporal_relation_run_authority import (
    ResourceSample,OneShotResourceGate,MAX_RSS,require_complete_custody_roster,
)


@pytest.fixture
def exact_cpu_environment():
    old_deterministic=torch.are_deterministic_algorithms_enabled()
    old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
    old_dtype=torch.get_default_dtype(); old_precision=torch.get_float32_matmul_precision()
    try:
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision('highest')
        yield
    finally:
        torch.use_deterministic_algorithms(old_deterministic,warn_only=old_warn)
        torch.set_default_dtype(old_dtype); torch.set_float32_matmul_precision(old_precision)


def test_cpu_guard_refuses_warn_only_determinism(exact_cpu_environment):
    cpu_guard()
    torch.use_deterministic_algorithms(True,warn_only=True)
    with pytest.raises(ValueError,match='strict deterministic CPU'):
        cpu_guard()
    torch.use_deterministic_algorithms(True,warn_only=False)
    cpu_guard()


def unrelated_gradient_step(model,opt):
    # Arbitrary 3/5-tick dense CPU input, not registered observed pulses,
    # cue/answer schedule, TRAIN task or held example.
    x3=torch.arange(48,dtype=torch.float32).reshape(1,3,16)/97.
    x5=torch.arange(80,dtype=torch.float32).reshape(1,5,16)/127.
    model.train(); opt.zero_grad(set_to_none=True)
    logits=torch.cat((model(x3),model(x5)),dim=0)
    loss=F.cross_entropy(logits,torch.tensor([0,1],dtype=torch.long))
    loss.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert any(bool((p.grad!=0.).any()) for p in model.parameters())
    opt.step()


def test_actual_pinned_ann_geometry_gradients_seeded_generic_clone_and_raw_moments(exact_cpu_environment):
    model=seeded_cpu_model(971); other=seeded_cpu_model(971)
    assert tuple((name,tuple(t.shape)) for name,t in model.named_parameters())==PARAMETER_GEOMETRY
    assert sum(p.numel() for p in model.parameters())==1442
    assert sum(p.numel() for p in model.ssm.parameters())==1408
    assert sum(p.numel() for p in model.head.parameters())==34
    assert capture_ann_words(model)==capture_ann_words(other)
    opt=_optimizer(model)
    unrelated_gradient_step(model,opt)  # prospective actual non-task optimizer step1
    words=capture_ann_words(model); state=capture_actual_optimizer(opt,1)
    state.verify(1)
    assert all(m.step_raw==struct.pack('<f',1.) for m in state.moments)
    assert all(len(m.exp_avg_raw)==len(m.exp_avg_sq_raw)==4*math_product(m.shape)
               for m in state.moments)
    # Generic actual clone from *these* actual raw words and optimizer
    # moments, not any registered A/B task or held snapshot.
    clone=load_ann_words(other,words); clone_opt=_optimizer(clone)
    clone_opt.load_state_dict(deepcopy(opt.state_dict()))
    assert capture_actual_optimizer(clone_opt,1)==state
    unrelated_gradient_step(model,opt); unrelated_gradient_step(clone,clone_opt)
    assert capture_ann_words(model)==capture_ann_words(clone)
    assert capture_actual_optimizer(opt,2)==capture_actual_optimizer(clone_opt,2)
    # Rehashing a different step word cannot pass actual expected step2.
    actual=capture_actual_optimizer(opt,2); moment=actual.moments[0]
    forged_raw=struct.pack('<f',3.)
    forged=replace(moment,step_raw=forged_raw,step_digest=fp32_raw_digest(forged_raw,()))
    with pytest.raises(ValueError,match='raw moment/step custody'):
        forged.verify(moment.name,moment.shape,2)


def math_product(shape):
    result=1
    for n in shape:
        result*=n
    return result


def test_frozen_generic_ann_word_readback_invalid_and_actual_mutation(exact_cpu_environment):
    model=seeded_cpu_model(314); words=capture_ann_words(model)
    clone=load_ann_words(seeded_cpu_model(159),words)
    assert_ann_words(clone,words)
    with torch.no_grad():
        clone.ssm.gamma_decay[0]+=1.
    with pytest.raises(ValueError,match='frozen ANN parameter drift'):
        assert_ann_words(clone,words)
    w=words[0]; malformed=struct.pack('<f',float('inf'))+w.raw[4:]
    hash_of_invalid=fingerprint({'dtype':'torch.float32','shape':list(w.shape),
                                'raw_sha256':sha256(malformed).hexdigest()})
    changed=replace(w,raw=malformed,digest=hash_of_invalid)
    with pytest.raises(ValueError,match='parameter words'):
        changed.verify(w.name,w.shape)


def dummy_case(tag,events,query=1,steps=5):
    # q1 is outside all registered TRAIN and valid HELD delays.
    current=literal_observation(steps,tuple(events))
    cid=sha256(('non-task-case:'+tag).encode()).hexdigest()
    row=InputCommitment(cid,sha256(('non-task-observation:'+tag).encode()).hexdigest(),
                        current.digest(),steps,query)
    return RenderedCase(row,current)


def test_generic_single_case_actual_ann_normal_words_threshold_tie_and_rehash_refusal(exact_cpu_environment):
    case=dummy_case('direct-unrelated',((0,7,4500),(1,9,4750),(4,12,5000)))
    model=seeded_cpu_model(88); model.eval()
    artifact_digest=fingerprint({'unit':'generic actual ANN weights',
                                  'words':[w.digest for w in capture_ann_words(model)]})
    with torch.no_grad():
        logits=model(case.current.tensor().transpose(0,1).contiguous()/5000.)
        probability=torch.softmax(logits,dim=-1)
    ev=capture_ann_normal(logits,probability,case,artifact_digest)
    chosen,forced,conf=ev.verify_choice(case,artifact_digest)
    p=BaselinePrediction(case.commitment.case_id,case.commitment.current_digest,chosen,forced,conf,ev)
    verify_ann_prediction_words(p,case,artifact_digest)
    wrong_forced='DIFFERENT' if forced=='SAME' else 'SAME'
    with pytest.raises(ValueError,match='contradicts exact custody'):
        verify_ann_prediction_words(replace(p,forced_choice=wrong_forced),case,artifact_digest)
    other=struct.pack('<2f',.8,.2)
    if other==ev.probability_raw:
        other=struct.pack('<2f',.1,.9)
    fake=replace(ev,probability_raw=other)
    fake=replace(fake,digest=fingerprint({'schema':'relation-ann-normal-output-v1',**fake.payload()}))
    with pytest.raises(ValueError,match='disagree with independently checked softmax'):
        verify_ann_prediction_words(replace(p,ann_evidence=fake),case,artifact_digest)
    with pytest.raises(ValueError,match='artifact/input/deadline binding'):
        verify_ann_prediction_words(p,case,'f'*64)
    # Explicit fabricated readout tie, not claimed model output.
    tied=torch.zeros(1,2,dtype=torch.float32); probs=torch.full((1,2),.5,dtype=torch.float32)
    tie=capture_ann_normal(tied,probs,case,artifact_digest)
    assert tie.verify_choice(case,artifact_digest)==('ABSTAIN','ABSTAIN',.5)


def fake_count_artifact(rows):
    fields=dict(artifact_id=TRAIN_SEEDS[0]+'-table-A',seed=TRAIN_SEEDS[0],mode='table-A',
                phase='A',plan_sha='a'*64,source_bundle_sha='b'*64,projection_digest='c'*64,
                parent_digest=None,counts=rows)
    item=CountArtifact(**fields,digest='')
    item=replace(item,digest=count_artifact_digest(item)); item.verify()
    return item


def test_invented_deterministic_counts_ties_unseen_and_simple_contradictions():
    invented=(((0,0),0),((0,0),1),((0,0),0),((0,0),1),
              ((1,0),0),((1,0),0),((1,0),0),((1,0),1))
    rows=accumulate_count_rows(invented)
    assert rows==((0,0,2,2),(1,0,3,1))
    assert majority_choice(2,2)==('ABSTAIN','ABSTAIN',.5)
    assert majority_choice(0,0)==('ABSTAIN','ABSTAIN',None)
    assert majority_choice(3,1)==('SAME','SAME',.75)
    expected=fake_count_artifact(rows)
    wrong=fake_count_artifact(((0,0,3,1),(1,0,2,2)))
    # Self-hashed counts structurally valid, not actual deterministic custody.
    with pytest.raises(ValueError,match='differs from sealed TRAIN projection'):
        require_exact_count_artifacts((wrong,),(expected,))
    known=dummy_case('invented-table-tie',((0,0,4500),(1,4,4750)))
    p=BaselinePrediction(known.commitment.case_id,known.commitment.current_digest,'ABSTAIN','ABSTAIN',.5)
    verify_baseline_case(p,'table-A',expected,known,expected.digest)
    with pytest.raises(ValueError,match='contradicts exact custody'):
        verify_baseline_case(replace(p,choice='SAME'),'table-A',expected,known,expected.digest)
    unseen=dummy_case('invented-unseen',((0,0,4500),(1,5,4750)))
    abstain=BaselinePrediction(unseen.commitment.case_id,unseen.commitment.current_digest,'ABSTAIN','ABSTAIN',None)
    verify_baseline_case(abstain,'table-A',expected,unseen,expected.digest)
    diff=replace(abstain,choice='DIFFERENT',forced_choice='DIFFERENT',confidence=1.)
    verify_baseline_case(diff,'persistence',None,unseen,'e'*64)
    verify_baseline_case(diff,'equality-oracle',None,unseen,'f'*64)
    with pytest.raises(ValueError,match='contradicts exact custody'):
        verify_baseline_case(replace(diff,choice='SAME'),'equality-oracle',None,unseen,'f'*64)


def test_tiny_invented_private_counts_abstain_is_not_a_correct_valid_choice():
    labels=(PrivateTarget('a'*64,'A','F1','SAME'),PrivateTarget('b'*64,'B','F2','DIFFERENT'),
            PrivateTarget('c'*64,'negative','cue-only','ABSTAIN'))
    native={'a'*64:('ABSTAIN',None),'b'*64:('DIFFERENT',None),'c'*64:('SAME',None)}
    result=private_metrics(labels,native)
    assert result['valid']['n']==2 and result['valid']['correct']==1
    assert result['valid']['accepted']==1 and result['valid']['abstain']==1
    assert result['valid']['argmax_n']==0 and result['negative']['false_confident']==1
    assert result['A']['confusion']['SAME']['ABSTAIN']==1
    assert metric_report(result)['valid']['forced_argmax_accuracy'] is None
    # Same accepted choices, but only actual ANN normal outputs receive
    # a forced-argmax diagnostic (none for absent-query negative).
    ann={'a'*64:('ABSTAIN','SAME'),'b'*64:('DIFFERENT','DIFFERENT'),'c'*64:('SAME',None)}
    ann_result=private_metrics(labels,ann)
    assert ann_result['valid']['correct']==result['valid']['correct']==1
    assert ann_result['valid']['argmax_n']==ann_result['valid']['argmax_correct']==2
    assert metric_report(ann_result)['valid']['forced_argmax_accuracy']==1.
    assert metric_report(ann_result)['negative']['forced_argmax_accuracy'] is None


class DummyProbe:
    def __init__(self,samples):
        self.samples=list(samples); self.calls=0
    def sample(self):
        self.calls+=1
        return self.samples.pop(0)


def test_fake_resource_probe_one_shot_shared_all_lane_hold():
    probe=DummyProbe((ResourceSample('unit-env',10,1024,True),
                      ResourceSample('unit-env',20,MAX_RSS+1,True)))
    gate=OneShotResourceGate('unit-env',probe); gate.check()
    with pytest.raises(ValueError,match='CPU/time/RSS'):
        gate.check()
    assert gate.held and probe.calls==2
    # A different lane cannot resume the same owner gate or sample again.
    with pytest.raises(ValueError,match='all actual experiment lanes permanently held'):
        gate.check()
    assert probe.calls==2


def test_missing_or_duplicate_generic_packet_custody_roster_refused():
    roster=('unit-a','unit-b')
    require_complete_custody_roster(roster,roster,roster)
    with pytest.raises(ValueError,match='missing or duplicate'):
        require_complete_custody_roster(roster,('unit-a',),roster)
    with pytest.raises(ValueError,match='missing or duplicate'):
        require_complete_custody_roster(roster,roster,('unit-a','unit-a'))
